"""Compression formats, packed tensor representations, and recipe constructions.

This module defines the closed-form and pinned weight-compression formats of the donor
compiler (INH 7a Task 8, with Amendments A and I):

* :data:`TensorFormat` frozen union: :class:`Keep`, :class:`Cast`, :class:`Int8Channel`,
  :class:`Int8Group`, :class:`Int4Group`, :class:`LowRank`, :class:`Drop`, and
  :class:`AliasOf`. Every variant carries ``method_class`` (``"closed_form"``,
  ``"calibrated"``, or ``"fitted"``), ``pinned``, and ``compute_dtype`` (Amendment A:
  ``None`` means exact float64 dequantization; setting ``compute_dtype`` rounds the
  dequantized weight via :func:`~arah.recipe._cast.cast_exact` into the dtype that
  runtime kernels actually multiply).
* :class:`PackedTensors`, :func:`pack`, :func:`unpack`, and :func:`bytes_of`: exact
  packing/unpacking (including 2-nibble-per-byte low-nibble-first INT4 packing for both
  symmetric and asymmetric group quantization, and clean tail-group handling for
  non-divisible last dimensions) and exact packed byte accounting.
* Recipe constructions (registered with :func:`~arah.recipe.base.register`):
  :class:`QuantRTN`, :class:`Dequant`, and :class:`LowRankConstruction`. All three are
  portable (not transcendental, not user_code) and bit-reproducible across runs and
  canonical JSON round-trips.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import torch
import torch.nn.functional as F

from arah._exact import (
    MATMUL_MAX_INNER,
    Dyadic,
    _two_sum,
    matmul_exact,
)
from arah._fpenv import check_dgemm, exact_fp
from arah._util import MAX_DIM
from arah.errors import ArahError, CanonicalFormError, CompressionError, RecipeError
from arah.recipe._cast import CAST_CHUNK_ELEMENTS, cast_exact
from arah.recipe.base import (
    MAX_RANK,
    Construction,
    FieldError,
    ParamReader,
    Shape,
    _try_shape,
    check_child,
    check_shape,
    register,
    to_json,
)
from arah.recipe.cost import EvalCost
from arah.recipe.external import Imported
from arah.tensor_id import TensorSpec, dtype_from_name, dtype_name

__all__ = [
    "AliasOf",
    "Cast",
    "CastDtype",
    "ComputeDtype",
    "Dequant",
    "Drop",
    "GPTQBlockResult",
    "GroupSize",
    "Int4Group",
    "Int8Channel",
    "Int8Group",
    "Keep",
    "LowRank",
    "LowRankConstruction",
    "MethodClass",
    "PackedTensors",
    "QuantRTN",
    "ScaleDtype",
    "TensorFormat",
    "bytes_of",
    "format_from_json",
    "gptq_compensate_block",
    "pack",
    "unpack",
]

CastDtype = Literal["float16", "bfloat16"]
ScaleDtype = Literal["float16", "bfloat16", "float32"]
ComputeDtype = Literal["float16", "bfloat16", "float32", "float64"]
GroupSize = Literal[32, 64, 128]
MethodClass = Literal["closed_form", "calibrated", "fitted"]

_CAST_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16"})
_SCALE_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32"})
_COMPUTE_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32", "float64"})
_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})
_BF16_MATMUL_TILE = 256


# --------------------------------------------------------------------------------------
# Shared validation helpers


def _err(message: str, code: str = "compress.format", hint: str | None = None) -> CompressionError:
    return CompressionError(message, code=code, hint=hint)


def _normalize_dtype_choice(
    value: object,
    allowed: frozenset[str],
    what: str,
    *,
    allow_none: bool = False,
    strict_json: bool = False,
) -> Any:
    if value is None:
        if allow_none:
            return None
        msg = f"{what} must be one of {sorted(allowed)}, got None"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    if not strict_json and isinstance(value, torch.dtype):
        try:
            name = dtype_name(value)
        except RecipeError as exc:
            raise _err(f"{what}: {exc}") from None
    elif type(value) is str:
        name = value
    else:
        msg = f"{what} must be one of {sorted(allowed)}, got {value!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    if name not in allowed:
        msg = f"{what} must be one of {sorted(allowed)}, got {name!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    return name


def _check_group(value: object, *, strict_json: bool = False) -> GroupSize:
    if type(value) is not int or value not in _GROUP_SIZES:
        msg = f"group must be one of {sorted(_GROUP_SIZES)} (plain int), got {value!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    return value  # type: ignore[return-value]


def _check_axis(value: object, *, strict_json: bool = False) -> int:
    if type(value) is not int or value < 0 or value >= MAX_RANK:
        msg = f"axis must be an int in [0, {MAX_RANK - 1}], got {value!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    return value


def _check_rank(value: object, *, strict_json: bool = False) -> int:
    if type(value) is not int or value < 1 or value > MATMUL_MAX_INNER:
        msg = f"rank must be an int in [1, {MATMUL_MAX_INNER}], got {value!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    return value


def _check_nonempty_utf8(value: object, what: str, *, strict_json: bool = False) -> str:
    if type(value) is not str or not value or "\x00" in value:
        msg = f"{what} must be a non-empty string without NUL bytes, got {value!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format")
        raise _err(msg)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        msg = f"{what} contains a lone surrogate; must be valid UTF-8"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.format") from None
        raise _err(msg) from None
    return value


def _check_real_float_tensor(t: object, what: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise _err(f"{what} needs a torch.Tensor, got {type(t).__name__}", "compress.input")
    if t.layout != torch.strided:
        raise _err(f"{what} needs a dense (strided) tensor, got {t.layout}", "compress.input")
    if t.device.type == "meta":
        raise _err(f"{what} cannot operate on a meta tensor", "compress.input")
    if t.is_quantized:
        raise _err(f"{what} cannot operate on a torch quantized tensor", "compress.input")
    try:
        dtype_name(t.dtype)
    except RecipeError as exc:
        raise _err(f"{what}: {exc}", "compress.input") from None
    if not t.dtype.is_floating_point:
        raise _err(f"{what} needs a real float tensor, got {t.dtype}", "compress.input")
    x = t.detach()
    if x.is_conj():
        x = x.resolve_conj()
    return x.resolve_neg()


def _check_keep_tensor(t: object, what: str, *, compute_dtype: ComputeDtype | None) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise _err(f"{what} needs a torch.Tensor, got {type(t).__name__}", "compress.input")
    if t.layout != torch.strided:
        raise _err(f"{what} needs a dense (strided) tensor, got {t.layout}", "compress.input")
    if t.device.type == "meta":
        raise _err(f"{what} cannot operate on a meta tensor", "compress.input")
    if t.is_quantized:
        raise _err(f"{what} cannot operate on a torch quantized tensor", "compress.input")
    try:
        dtype_name(t.dtype)
    except RecipeError as exc:
        raise _err(f"{what}: {exc}", "compress.input") from None
    if t.dtype.is_complex:
        raise _err(f"{what} cannot operate on complex tensor {t.dtype}", "compress.input")
    if t.dtype.is_floating_point:
        x = t.detach()
        if x.is_conj():
            x = x.resolve_conj()
        x = x.resolve_neg()
        _refuse_nonfinite_tensor(x, what)
        return x
    if compute_dtype is not None:
        raise _err(
            f"{what}: Keep(compute_dtype={compute_dtype!r}) requires a real float tensor, "
            f"got {dtype_name(t.dtype)}",
            "compress.input",
        )
    return t.detach().resolve_neg()


def _unravel(pos: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for d in reversed(shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _refuse_nonfinite_tensor(t: torch.Tensor, what: str) -> None:
    if t.numel() == 0 or not t.dtype.is_floating_point:
        return
    flat = t.reshape(-1)
    bad = ~flat.isfinite()
    if bool(bad.any()):
        idx = int(bad.nonzero()[0, 0])
        val = float(flat[idx].to(torch.float64).item())
        raise _err(
            f"{what}: element {_unravel(idx, tuple(t.shape))} is {val!r}; "
            "compression requires finite values",
            "compress.nonfinite",
            "find and fix the NaN or infinity before compressing",
        )


def _cast_exact_compress(t64: torch.Tensor, dtype: torch.dtype, what: str) -> torch.Tensor:
    if t64.numel() > 0 and not bool(t64.isfinite().all()):
        raise _err(
            f"{what}: non-finite value before cast to {dtype_name(dtype)}",
            "compress.overflow",
        )
    try:
        out = cast_exact(t64, dtype)
    except RecipeError as exc:
        raise _err(f"{what}: {exc}", "compress.overflow") from None
    if out.numel() > 0 and out.dtype.is_floating_point and not bool(out.isfinite().all()):
        raise _err(
            f"{what}: cast to {dtype_name(dtype)} produced non-finite value",
            "compress.overflow",
        )
    return out


# --------------------------------------------------------------------------------------
# TensorFormat frozen union


@dataclass(frozen=True, slots=True)
class Keep:
    """Keep the donor tensor verbatim (optionally rounded to ``compute_dtype`` at runtime)."""

    kind: ClassVar[str] = "keep"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Keep.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "compute_dtype": self.compute_dtype}

    @classmethod
    def from_json(cls, d: object) -> Keep:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class Cast:
    """Cast the donor tensor once with :func:`~arah.recipe._cast.cast_exact` to fp16 or bf16."""

    kind: ClassVar[str] = "cast"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    dtype: CastDtype
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        dt = _normalize_dtype_choice(self.dtype, _CAST_DTYPES, "Cast.dtype")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Cast.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "dtype", dt)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "dtype": self.dtype, "compute_dtype": self.compute_dtype}

    @classmethod
    def from_json(cls, d: object) -> Cast:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class Int8Channel:
    """Symmetric per-channel INT8 RTN quantization along ``axis`` (one scale per index on ``axis``).

    For a 2-D matrix ``(out_features, in_features)`` with ``axis=0``, each output channel
    ``i`` gets ``scale[i] = cast_exact(max_j |W[i, j]| / 127, scale_dtype)`` and
    ``q[i, j] = round_half_even(W[i, j] / scale[i]).clamp(-127, 127)`` (with ``q = 0``
    whenever ``scale == 0``).
    """

    kind: ClassVar[str] = "int8_channel"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    axis: int = 0
    scale_dtype: ScaleDtype = "float16"
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        ax = _check_axis(self.axis)
        sd = _normalize_dtype_choice(self.scale_dtype, _SCALE_DTYPES, "Int8Channel.scale_dtype")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Int8Channel.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "axis", ax)
        object.__setattr__(self, "scale_dtype", sd)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "axis": self.axis,
            "scale_dtype": self.scale_dtype,
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_json(cls, d: object) -> Int8Channel:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class Int8Group:
    """Symmetric group-wise INT8 RTN quantization along the last dimension (Amendment I).

    Each contiguous block of ``group`` elements along ``dim=-1`` shares one scale
    ``cast_exact(amax / 127, scale_dtype)``. When ``shape[-1]`` is not divisible by
    ``group``, the final partial group holds only the remaining ``shape[-1] % group``
    elements (no wasted padding bytes in ``q``; ``scale`` has shape
    ``(*shape[:-1], ceil(shape[-1] / group))``).
    """

    kind: ClassVar[str] = "int8_group"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    group: GroupSize = 64
    scale_dtype: ScaleDtype = "float16"
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        grp = _check_group(self.group)
        sd = _normalize_dtype_choice(self.scale_dtype, _SCALE_DTYPES, "Int8Group.scale_dtype")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Int8Group.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "group", grp)
        object.__setattr__(self, "scale_dtype", sd)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "group": self.group,
            "scale_dtype": self.scale_dtype,
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_json(cls, d: object) -> Int8Group:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class Int4Group:
    """Group-wise INT4 RTN quantization along the last dimension (symmetric or asymmetric).

    Two 4-bit nibbles are packed per ``uint8`` along ``dim=-1``, low nibble first
    (``lo | (hi << 4)``; an odd last dimension pads the final high nibble with ``0``).
    When ``shape[-1]`` is not divisible by ``group``, the final partial group covers only
    the remaining real elements (never pulling asymmetric ``w_min`` toward zero).

    * ``sym=True``: signed range ``[-7, 7]`` encoded in 4-bit two's complement,
      ``scale = cast_exact(amax / 7, scale_dtype)``, ``w_hat = q * scale``.
    * ``sym=False``: unsigned range ``[0, 15]``,
      ``scale = cast_exact((w_max - w_min) / 15, scale_dtype)``,
      ``zero_point = cast_exact(w_min, scale_dtype)``, ``w_hat = q * scale + zero_point``.
    """

    kind: ClassVar[str] = "int4_group"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    group: GroupSize = 64
    sym: bool = True
    scale_dtype: ScaleDtype = "float16"
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        grp = _check_group(self.group)
        if type(self.sym) is not bool:
            raise _err(f"Int4Group.sym must be a bool, got {self.sym!r}")
        sd = _normalize_dtype_choice(self.scale_dtype, _SCALE_DTYPES, "Int4Group.scale_dtype")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Int4Group.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "group", grp)
        object.__setattr__(self, "scale_dtype", sd)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "group": self.group,
            "sym": self.sym,
            "scale_dtype": self.scale_dtype,
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_json(cls, d: object) -> Int4Group:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class LowRank:
    """Truncated-SVD low-rank factorization ``U @ V`` pinned as imported blobs.

    Marked ``method_class = "fitted"`` and ``pinned = True`` because factors are fitted
    by SVD and pinned by digest rather than derived by a closed-form elementwise rule.
    """

    kind: ClassVar[str] = "low_rank"
    method_class: ClassVar[MethodClass] = "fitted"
    pinned: ClassVar[bool] = True
    rank: int
    factor_dtype: CastDtype = "float16"
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        r = _check_rank(self.rank)
        fd = _normalize_dtype_choice(self.factor_dtype, _CAST_DTYPES, "LowRank.factor_dtype")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "LowRank.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "rank", r)
        object.__setattr__(self, "factor_dtype", fd)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rank": self.rank,
            "factor_dtype": self.factor_dtype,
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_json(cls, d: object) -> LowRank:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class Drop:
    """Drop an unreached tensor from the compiled artifact (0 stored bytes)."""

    kind: ClassVar[str] = "drop"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    reason: Literal["unreached"] = "unreached"
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        if type(self.reason) is not str or self.reason != "unreached":
            raise _err(f"Drop.reason must be 'unreached', got {self.reason!r}")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "Drop.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason, "compute_dtype": self.compute_dtype}

    @classmethod
    def from_json(cls, d: object) -> Drop:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


@dataclass(frozen=True, slots=True)
class AliasOf:
    """Deduplicated alias referencing another canonical tensor ``name`` (0 extra bytes)."""

    kind: ClassVar[str] = "alias_of"
    method_class: ClassVar[MethodClass] = "closed_form"
    pinned: ClassVar[bool] = False
    name: str
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        nm = _check_nonempty_utf8(self.name, "AliasOf.name")
        cd = _normalize_dtype_choice(
            self.compute_dtype, _COMPUTE_DTYPES, "AliasOf.compute_dtype", allow_none=True
        )
        object.__setattr__(self, "name", nm)
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "compute_dtype": self.compute_dtype}

    @classmethod
    def from_json(cls, d: object) -> AliasOf:
        fmt = format_from_json(d)
        if not isinstance(fmt, cls):
            raise CanonicalFormError(
                f"expected format kind {cls.kind!r}, got {fmt.kind!r}", code="compress.format"
            )
        return fmt


TensorFormat = Keep | Cast | Int8Channel | Int8Group | Int4Group | LowRank | Drop | AliasOf
QuantScheme = Int8Channel | Int8Group | Int4Group
ClosedFormScheme = Keep | Cast | Int8Channel | Int8Group | Int4Group

_FORMAT_KINDS = frozenset(
    {"keep", "cast", "int8_channel", "int8_group", "int4_group", "low_rank", "drop", "alias_of"}
)


def format_from_json(d: object) -> TensorFormat:
    """Strict inverse of ``TensorFormat.to_json()``.

    Requires exact key sets, exact JSON types (``bool`` is not ``int``), and canonical
    dtype strings; anything else raises :class:`~arah.errors.CanonicalFormError`.
    """
    if not isinstance(d, Mapping):
        raise CanonicalFormError(
            f"TensorFormat JSON must be an object, got {type(d).__name__}",
            code="compress.format",
        )
    if "kind" not in d or type(d["kind"]) is not str:
        raise CanonicalFormError(
            f"TensorFormat JSON must contain string 'kind', got {d!r:.200}",
            code="compress.format",
        )
    kind = d["kind"]
    if kind not in _FORMAT_KINDS:
        raise CanonicalFormError(
            f"unknown TensorFormat kind {kind!r}; expected one of {sorted(_FORMAT_KINDS)}",
            code="compress.format",
        )

    def check_keys(expected: set[str]) -> None:
        if set(d) != expected:
            raise CanonicalFormError(
                f"TensorFormat {kind!r} requires exact keys {sorted(expected)}, "
                f"got {sorted(map(str, d))}",
                code="compress.format",
            )

    if kind == "keep":
        check_keys({"kind", "compute_dtype"})
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Keep.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Keep(compute_dtype=cd)

    if kind == "cast":
        check_keys({"kind", "dtype", "compute_dtype"})
        dt = _normalize_dtype_choice(d["dtype"], _CAST_DTYPES, "Cast.dtype", strict_json=True)
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Cast.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Cast(dtype=dt, compute_dtype=cd)

    if kind == "int8_channel":
        check_keys({"kind", "axis", "scale_dtype", "compute_dtype"})
        ax = _check_axis(d["axis"], strict_json=True)
        sd = _normalize_dtype_choice(
            d["scale_dtype"], _SCALE_DTYPES, "Int8Channel.scale_dtype", strict_json=True
        )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Int8Channel.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Int8Channel(axis=ax, scale_dtype=sd, compute_dtype=cd)

    if kind == "int8_group":
        check_keys({"kind", "group", "scale_dtype", "compute_dtype"})
        grp = _check_group(d["group"], strict_json=True)
        sd = _normalize_dtype_choice(
            d["scale_dtype"], _SCALE_DTYPES, "Int8Group.scale_dtype", strict_json=True
        )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Int8Group.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Int8Group(group=grp, scale_dtype=sd, compute_dtype=cd)

    if kind == "int4_group":
        check_keys({"kind", "group", "sym", "scale_dtype", "compute_dtype"})
        grp = _check_group(d["group"], strict_json=True)
        sym = d["sym"]
        if type(sym) is not bool:
            raise CanonicalFormError(
                f"Int4Group.sym must be a bool, got {sym!r}", code="compress.format"
            )
        sd = _normalize_dtype_choice(
            d["scale_dtype"], _SCALE_DTYPES, "Int4Group.scale_dtype", strict_json=True
        )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Int4Group.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Int4Group(group=grp, sym=sym, scale_dtype=sd, compute_dtype=cd)

    if kind == "low_rank":
        check_keys({"kind", "rank", "factor_dtype", "compute_dtype"})
        r = _check_rank(d["rank"], strict_json=True)
        fd = _normalize_dtype_choice(
            d["factor_dtype"], _CAST_DTYPES, "LowRank.factor_dtype", strict_json=True
        )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "LowRank.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return LowRank(rank=r, factor_dtype=fd, compute_dtype=cd)

    if kind == "drop":
        check_keys({"kind", "reason", "compute_dtype"})
        reason = d["reason"]
        if type(reason) is not str or reason != "unreached":
            raise CanonicalFormError(
                f"Drop.reason must be 'unreached', got {reason!r}", code="compress.format"
            )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "Drop.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        return Drop(reason="unreached", compute_dtype=cd)

    assert kind == "alias_of"
    check_keys({"kind", "name", "compute_dtype"})
    nm = _check_nonempty_utf8(d["name"], "AliasOf.name", strict_json=True)
    cd = _normalize_dtype_choice(
        d["compute_dtype"],
        _COMPUTE_DTYPES,
        "AliasOf.compute_dtype",
        allow_none=True,
        strict_json=True,
    )
    return AliasOf(name=nm, compute_dtype=cd)


# --------------------------------------------------------------------------------------
# PackedTensors container


class PackedTensors(Mapping[str, torch.Tensor]):
    """Immutable, validated mapping from tensor suffix (e.g. ``"q"``, ``"scale"``) to CPU tensor.

    Stores detached, contiguous CPU copies so callers cannot mutate packed blobs through
    aliased tensors.
    """

    __slots__ = ("_tensors",)

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        if not isinstance(tensors, Mapping):
            raise _err(
                f"PackedTensors expects a mapping of str -> Tensor, got {type(tensors).__name__}",
                "compress.input",
            )
        clean: dict[str, torch.Tensor] = {}
        for key, value in tensors.items():
            k = _check_nonempty_utf8(key, "PackedTensors key")
            if not isinstance(value, torch.Tensor):
                raise _err(
                    f"PackedTensors[{k!r}] must be a torch.Tensor, got {type(value).__name__}",
                    "compress.input",
                )
            if value.layout != torch.strided:
                raise _err(
                    f"PackedTensors[{k!r}] must be a dense tensor, got {value.layout}",
                    "compress.input",
                )
            if value.device.type == "meta":
                raise _err(f"PackedTensors[{k!r}] cannot be a meta tensor", "compress.input")
            if value.is_quantized:
                raise _err(
                    f"PackedTensors[{k!r}] cannot be a torch quantized tensor", "compress.input"
                )
            try:
                dtype_name(value.dtype)
            except RecipeError as exc:
                raise _err(f"PackedTensors[{k!r}]: {exc}", "compress.input") from None
            t = value.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
            if t.is_conj():
                t = t.resolve_conj()
            t = t.resolve_neg().contiguous()
            clean[k] = t
        self._tensors: Mapping[str, torch.Tensor] = MappingProxyType(clean)

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._tensors[key].clone()

    def _borrow(self, key: str) -> torch.Tensor:
        """Internal zero-copy read-only borrow of a stored CPU tensor."""
        return self._tensors[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    @property
    def nbytes(self) -> int:
        """Total raw storage bytes across every packed tensor."""
        return sum(t.numel() * t.element_size() for t in self._tensors.values())

    @property
    def specs(self) -> dict[str, TensorSpec]:
        """``{suffix: TensorSpec}`` of every stored tensor."""
        return {k: TensorSpec(tuple(t.shape), t.dtype) for k, t in self._tensors.items()}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PackedTensors):
            return NotImplemented
        if set(self._tensors) != set(other._tensors):
            return False
        for k, a in self._tensors.items():
            b = other._tensors[k]
            if a.dtype != b.dtype or a.shape != b.shape:
                return False
            if a.numel() == 0:
                continue
            ab = a.view(-1).view(torch.uint8)
            bb = b.view(-1).view(torch.uint8)
            if not torch.equal(ab, bb):
                return False
        return True

    def __repr__(self) -> str:
        parts = [
            f"{k}: {dtype_name(t.dtype)}{tuple(t.shape)}" for k, t in sorted(self._tensors.items())
        ]
        return f"PackedTensors({{{', '.join(parts)}}}, nbytes={self.nbytes})"


# --------------------------------------------------------------------------------------
# Exact quantization, packing, unpacking, and exact matmul helpers


def _check_format(fmt: object) -> TensorFormat:
    if not isinstance(fmt, (Keep, Cast, Int8Channel, Int8Group, Int4Group, LowRank, Drop, AliasOf)):
        raise _err(f"expected a TensorFormat, got {type(fmt).__name__}", "compress.format")
    return fmt


def _check_spec(spec: object) -> TensorSpec:
    if not isinstance(spec, TensorSpec):
        raise _err(f"expected a TensorSpec, got {type(spec).__name__}", "compress.input")
    return spec


def _round_to_odd_f64(hi: torch.Tensor, sticky_sign: torch.Tensor) -> torch.Tensor:
    """Adjust ``hi`` (nearest float64 to exact ``S``) to round-to-odd in float64 using
    ``sticky_sign`` (``-1``, ``0``, or ``+1`` giving ``sign(S - hi)``).

    By Boldo & Melquiond (2005), casting a float64 round-to-odd value via
    :func:`~arah.recipe._cast.cast_exact` into float32, float16, or bfloat16 produces the
    single correctly rounded value of ``S`` with zero double rounding.
    """
    inexact = sticky_sign != 0
    if not bool(inexact.any()):
        return hi
    bits = hi.view(torch.int64)
    even = (bits & 1) == 0
    fix = inexact & even
    if not bool(fix.any()):
        return hi
    toward = torch.where(sticky_sign > 0, float("inf"), float("-inf"))
    return torch.where(fix, torch.nextafter(hi, toward), hi)


def _apply_compute_dtype(
    val_f64: torch.Tensor,
    compute_dtype: ComputeDtype | None,
    *,
    return_f64: bool,
    sticky_sign: torch.Tensor | None = None,
) -> torch.Tensor:
    if compute_dtype is None:
        return val_f64.contiguous()
    target = dtype_from_name(compute_dtype)
    if target == torch.float64:
        return val_f64.contiguous()
    src = val_f64 if sticky_sign is None else _round_to_odd_f64(val_f64, sticky_sign)
    rounded = _cast_exact_compress(src, target, f"compute_dtype={compute_dtype}")
    return rounded.to(torch.float64, copy=True) if return_f64 else rounded


def _int8_channel_bcast_shape(shape: Shape, axis: int) -> tuple[int, ...]:
    bcast = [1] * len(shape)
    bcast[axis] = shape[axis]
    return tuple(bcast)


def _quantize_int8_channel(
    w64: torch.Tensor, fmt: Int8Channel
) -> tuple[torch.Tensor, torch.Tensor]:
    if fmt.axis >= w64.ndim:
        raise _err(
            f"Int8Channel axis={fmt.axis} out of range for shape {tuple(w64.shape)}",
            "compress.format",
        )
    scale_td = dtype_from_name(fmt.scale_dtype)
    shape = tuple(w64.shape)
    c_len = shape[fmt.axis]
    if c_len == 0:
        return (
            torch.empty(shape, dtype=torch.int8),
            torch.empty((0,), dtype=scale_td),
        )
    reduce_dims = tuple(d for d in range(w64.ndim) if d != fmt.axis)
    if not reduce_dims:
        amax = w64.abs()
    elif w64.numel() == 0:
        amax = torch.zeros((c_len,), dtype=torch.float64)
    else:
        amax = w64.abs().amax(dim=reduce_dims)
    scale = _cast_exact_compress(amax / 127.0, scale_td, "Int8Channel scale")
    scale_b = scale.to(torch.float64).reshape(_int8_channel_bcast_shape(shape, fmt.axis))
    nonzero = scale_b != 0
    safe_scale = torch.where(nonzero, scale_b, 1.0)
    scaled = torch.where(nonzero, w64 / safe_scale, 0.0)
    q = torch.round(scaled).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.contiguous()


def _quantize_int8_group(w64: torch.Tensor, fmt: Int8Group) -> tuple[torch.Tensor, torch.Tensor]:
    if w64.ndim < 1:
        raise _err(
            f"Int8Group requires rank >= 1, got shape {tuple(w64.shape)}",
            "compress.format",
        )
    scale_td = dtype_from_name(fmt.scale_dtype)
    shape = tuple(w64.shape)
    leading = shape[:-1]
    d = shape[-1]
    g = fmt.group
    n_groups = (d + g - 1) // g
    if d == 0 or w64.numel() == 0:
        return (
            torch.empty(shape, dtype=torch.int8),
            torch.empty((*leading, n_groups), dtype=scale_td),
        )
    pad = n_groups * g - d
    abs_w = w64.abs()
    if pad > 0:
        abs_w = F.pad(abs_w, (0, pad), value=0.0)
    amax = abs_w.reshape(*leading, n_groups, g).amax(dim=-1)
    scale = _cast_exact_compress(amax / 127.0, scale_td, "Int8Group scale")
    scale_full = scale.to(torch.float64).repeat_interleave(g, dim=-1)
    if pad > 0:
        scale_full = scale_full[..., :d]
    nonzero = scale_full != 0
    safe_scale = torch.where(nonzero, scale_full, 1.0)
    scaled = torch.where(nonzero, w64 / safe_scale, 0.0)
    q = torch.round(scaled).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.contiguous()


def _pack_nibbles(nibbles_u8: torch.Tensor) -> torch.Tensor:
    """Pack low 4 bits of each element in ``nibbles_u8`` two per uint8 along ``dim=-1``,
    low nibble first (``lo | (hi << 4)``). Odd last dimensions zero-pad the final high nibble."""
    d = nibbles_u8.shape[-1]
    if d == 0:
        return torch.empty(nibbles_u8.shape, dtype=torch.uint8)
    work = nibbles_u8 & 0x0F
    if d % 2 == 1:
        work = F.pad(work, (0, 1), value=0)
    lo = work[..., 0::2]
    hi = work[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def _unpack_nibbles(q_packed: torch.Tensor, d: int, *, signed: bool) -> torch.Tensor:
    """Unpack ``q_packed`` (uint8) back to length ``d`` along ``dim=-1`` as int8 (``signed=True``)
    or uint8 (``signed=False``)."""
    leading = tuple(q_packed.shape[:-1])
    packed_d = q_packed.shape[-1]
    if d == 0:
        return torch.empty((*leading, 0), dtype=torch.int8 if signed else torch.uint8)
    lo = q_packed & 0x0F
    hi = (q_packed >> 4) & 0x0F
    u = torch.stack((lo, hi), dim=-1).reshape(*leading, 2 * packed_d)
    if d < 2 * packed_d:
        u = u[..., :d]
    if signed:
        return ((u.to(torch.int16) ^ 8) - 8).to(torch.int8).contiguous()
    return u.contiguous()


def _quantize_int4_group(
    w64: torch.Tensor, fmt: Int4Group
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if w64.ndim < 1:
        raise _err(
            f"Int4Group requires rank >= 1, got shape {tuple(w64.shape)}",
            "compress.format",
        )
    scale_td = dtype_from_name(fmt.scale_dtype)
    shape = tuple(w64.shape)
    leading = shape[:-1]
    d = shape[-1]
    g = fmt.group
    n_groups = (d + g - 1) // g
    packed_d = (d + 1) // 2
    if d == 0 or w64.numel() == 0:
        q_empty = torch.empty((*leading, packed_d), dtype=torch.uint8)
        s_empty = torch.empty((*leading, n_groups), dtype=scale_td)
        zp_empty = None if fmt.sym else torch.empty((*leading, n_groups), dtype=scale_td)
        return q_empty, s_empty, zp_empty
    pad = n_groups * g - d
    if fmt.sym:
        abs_w = w64.abs()
        if pad > 0:
            abs_w = F.pad(abs_w, (0, pad), value=0.0)
        amax = abs_w.reshape(*leading, n_groups, g).amax(dim=-1)
        scale = _cast_exact_compress(amax / 7.0, scale_td, "Int4Group scale")
        scale_full = scale.to(torch.float64).repeat_interleave(g, dim=-1)
        if pad > 0:
            scale_full = scale_full[..., :d]
        nonzero = scale_full != 0
        safe_scale = torch.where(nonzero, scale_full, 1.0)
        scaled = torch.where(nonzero, w64 / safe_scale, 0.0)
        q_signed = torch.round(scaled).clamp(-7.0, 7.0).to(torch.int16)
        nibbles = (q_signed & 0x0F).to(torch.uint8)
        return _pack_nibbles(nibbles), scale.contiguous(), None

    # Asymmetric: compute min and max strictly over the real elements of each group.
    if pad == 0:
        grouped = w64.reshape(*leading, n_groups, g)
        w_min = grouped.amin(dim=-1)
        w_max = grouped.amax(dim=-1)
    elif n_groups == 1:
        w_min = w64.amin(dim=-1, keepdim=True)
        w_max = w64.amax(dim=-1, keepdim=True)
    else:
        split = (n_groups - 1) * g
        full_g = w64[..., :split].reshape(*leading, n_groups - 1, g)
        tail = w64[..., split:]
        w_min = torch.cat((full_g.amin(dim=-1), tail.amin(dim=-1, keepdim=True)), dim=-1)
        w_max = torch.cat((full_g.amax(dim=-1), tail.amax(dim=-1, keepdim=True)), dim=-1)

    span = w_max - w_min
    if not bool(span.isfinite().all()):
        raise _err(
            "Int4Group asymmetric range w_max - w_min overflows float64", "compress.overflow"
        )
    scale = _cast_exact_compress(span / 15.0, scale_td, "Int4Group scale")
    zp = _cast_exact_compress(w_min, scale_td, "Int4Group zero_point")
    scale_full = scale.to(torch.float64).repeat_interleave(g, dim=-1)
    zp_full = zp.to(torch.float64).repeat_interleave(g, dim=-1)
    if pad > 0:
        scale_full = scale_full[..., :d]
        zp_full = zp_full[..., :d]
    nonzero = scale_full != 0
    safe_scale = torch.where(nonzero, scale_full, 1.0)
    diff = w64 - zp_full
    if not bool(diff.isfinite().all()):
        raise _err("Int4Group asymmetric W - zero_point overflows float64", "compress.overflow")
    scaled = torch.where(nonzero, diff / safe_scale, 0.0)
    q_u8 = torch.round(scaled).clamp(0.0, 15.0).to(torch.uint8)
    return _pack_nibbles(q_u8), scale.contiguous(), zp.contiguous()


def _validate_quant_blobs(
    scheme: QuantScheme,
    q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    shape: Shape,
) -> None:
    scale_td = dtype_from_name(scheme.scale_dtype)
    if scale.dtype != scale_td:
        raise _err(
            f"{scheme.kind}: expected scale dtype {scheme.scale_dtype}, "
            f"got {dtype_name(scale.dtype)}",
            "compress.input",
        )
    _refuse_nonfinite_tensor(scale, f"{scheme.kind} (scale)")
    if scale.numel() > 0 and bool(torch.signbit(scale).any()):
        raise _err(
            f"{scheme.kind}: scale values must be non-negative (negative or -0.0 found)",
            "compress.packed",
        )
    if isinstance(scheme, Int8Channel):
        if zero_point is not None:
            raise _err("Int8Channel does not accept zero_point", "compress.input")
        if q.dtype != torch.int8:
            raise _err(
                f"Int8Channel: expected q dtype int8, got {dtype_name(q.dtype)}", "compress.input"
            )
        if scheme.axis >= len(shape):
            raise _err(
                f"Int8Channel axis={scheme.axis} out of range for shape {shape}", "compress.format"
            )
        if tuple(q.shape) != shape:
            raise _err(
                f"Int8Channel: expected q shape {shape}, got {tuple(q.shape)}", "compress.input"
            )
        want_ch = (shape[scheme.axis],)
        if tuple(scale.shape) != want_ch:
            raise _err(
                f"Int8Channel: expected scale shape {want_ch}, got {tuple(scale.shape)}",
                "compress.input",
            )
        if q.numel() > 0 and bool((q == -128).any()):
            raise _err(
                "Int8Channel: symmetric quantized values must be in [-127, 127] (found -128)",
                "compress.packed",
            )
        return

    if len(shape) < 1:
        raise _err(f"{scheme.kind} requires rank >= 1, got shape {shape}", "compress.format")
    leading = shape[:-1]
    d = shape[-1]
    n_groups = (d + scheme.group - 1) // scheme.group
    want_s: tuple[int, ...] = (*leading, n_groups)
    if tuple(scale.shape) != want_s:
        raise _err(
            f"{scheme.kind}: expected scale shape {want_s}, got {tuple(scale.shape)}",
            "compress.input",
        )

    if isinstance(scheme, Int8Group):
        if zero_point is not None:
            raise _err("Int8Group does not accept zero_point", "compress.input")
        if q.dtype != torch.int8:
            raise _err(
                f"Int8Group: expected q dtype int8, got {dtype_name(q.dtype)}", "compress.input"
            )
        if tuple(q.shape) != shape:
            raise _err(
                f"Int8Group: expected q shape {shape}, got {tuple(q.shape)}", "compress.input"
            )
        if q.numel() > 0 and bool((q == -128).any()):
            raise _err(
                "Int8Group: symmetric quantized values must be in [-127, 127] (found -128)",
                "compress.packed",
            )
        return

    assert isinstance(scheme, Int4Group)
    if q.dtype != torch.uint8:
        raise _err(
            f"Int4Group: expected q dtype uint8, got {dtype_name(q.dtype)}", "compress.input"
        )
    want_q = (*leading, (d + 1) // 2)
    if tuple(q.shape) != want_q:
        raise _err(
            f"Int4Group: expected packed q shape {want_q} for target shape {shape}, "
            f"got {tuple(q.shape)}",
            "compress.input",
        )
    if d % 2 == 1 and q.numel() > 0 and not bool(((q[..., -1] >> 4) == 0).all()):
        raise _err(
            "Int4Group: odd-length packed tensor has non-zero padding high nibble",
            "compress.packed",
        )
    if scheme.sym:
        if zero_point is not None:
            raise _err("Int4Group(sym=True) does not accept zero_point", "compress.input")
        if q.numel() > 0 and (bool(((q & 0x0F) == 8).any()) or bool(((q >> 4) == 8).any())):
            raise _err(
                "Int4Group(sym=True): quantized nibbles must be in [-7, 7] (found -8 / 0x8)",
                "compress.packed",
            )
    else:
        if zero_point is None:
            raise _err("Int4Group(sym=False) requires zero_point", "compress.input")
        if zero_point.dtype != scale_td or tuple(zero_point.shape) != want_s:
            raise _err(
                f"Int4Group(sym=False): expected zero_point {scheme.scale_dtype}{want_s}, "
                f"got {dtype_name(zero_point.dtype)}{tuple(zero_point.shape)}",
                "compress.input",
            )
        _refuse_nonfinite_tensor(zero_point, "int4_group (zero_point)")


def _dequantize_split(
    scheme: QuantScheme,
    q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    shape: Shape,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact float64 dequantization returning ``(hi, lo)`` where ``hi + lo`` is exact.

    For ``Int8Channel``, ``Int8Group``, and ``Int4Group(sym=True)``, ``q * scale`` has at
    most 31 significand bits, so ``lo`` is ``None`` and ``hi`` is exact. For
    ``Int4Group(sym=False)``, ``q * scale + zero_point`` is computed with TwoSum so even
    float32 scales and zero points separated by >29 binary orders of magnitude stay exact.
    """
    _validate_quant_blobs(scheme, q, scale, zero_point, shape)
    if math.prod(shape) == 0:
        return torch.empty(shape, dtype=torch.float64), None
    if isinstance(scheme, Int8Channel):
        scale_b = scale.to(torch.float64).reshape(_int8_channel_bcast_shape(shape, scheme.axis))
        return (q.to(torch.float64) * scale_b).contiguous(), None
    d = shape[-1]
    g = scheme.group
    scale_full = scale.to(torch.float64).repeat_interleave(g, dim=-1)
    if scale_full.shape[-1] > d:
        scale_full = scale_full[..., :d]
    if isinstance(scheme, Int8Group):
        return (q.to(torch.float64) * scale_full).contiguous(), None
    assert isinstance(scheme, Int4Group)
    if scheme.sym:
        q_int = _unpack_nibbles(q, d, signed=True)
        return (q_int.to(torch.float64) * scale_full).contiguous(), None
    assert zero_point is not None
    q_u8 = _unpack_nibbles(q, d, signed=False)
    zp_full = zero_point.to(torch.float64).repeat_interleave(g, dim=-1)
    if zp_full.shape[-1] > d:
        zp_full = zp_full[..., :d]
    prod = q_u8.to(torch.float64) * scale_full  # exact (<= 28 significand bits)
    hi, lo = _two_sum(prod, zp_full)
    if bool((lo != 0).any()):
        return hi.contiguous(), lo.contiguous()
    return hi.contiguous(), None


def _dequantize(
    scheme: QuantScheme,
    q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    shape: Shape,
    *,
    return_f64: bool,
) -> torch.Tensor:
    with exact_fp(user_code=False):
        hi, lo = _dequantize_split(scheme, q, scale, zero_point, shape)
        sticky = None if lo is None else torch.sign(lo)
        return _apply_compute_dtype(
            hi, scheme.compute_dtype, return_f64=return_f64, sticky_sign=sticky
        )


# --------------------------------------------------------------------------------------
# Exact bfloat16 matrix multiplication via Shewchuk expansion (used when factor_dtype=bf16)


def _sweep_expansion(exp: list[torch.Tensor]) -> list[torch.Tensor]:
    """One top-down + one bottom-up TwoSum sweep preserving ``sum(exp)`` exactly while
    bubbling dominant terms to ``exp[-1]`` and pruning identically-zero layers."""
    m = len(exp)
    if m <= 1:
        return exp
    for i in range(m - 2, -1, -1):
        s, e = _two_sum(exp[i + 1], exp[i])
        exp[i + 1], exp[i] = s, e
    for i in range(m - 1):
        s, e = _two_sum(exp[i + 1], exp[i])
        exp[i + 1], exp[i] = s, e
    out = [t for t in exp[:-1] if bool((t != 0).any())]
    out.append(exp[-1])
    return out


def _grow_expansion(exp: list[torch.Tensor], term: torch.Tensor) -> list[torch.Tensor]:
    """Add ``term`` into exact float64 expansion ``exp`` preserving ``sum(exp)`` exactly."""
    q = term
    out: list[torch.Tensor] = []
    for e in exp:
        q, h = _two_sum(q, e)
        if bool((h != 0).any()):
            out.append(h)
    out.append(q)
    if len(out) > 12:
        out = _sweep_expansion(out)
    return out


def _matmul_exact_bf16_tile(u64_tile: torch.Tensor, v64_tile: torch.Tensor) -> list[torch.Tensor]:
    """Exact non-overlapping-swept float64 expansion of ``u64_tile @ v64_tile`` for bfloat16
    factors upcast to float64.

    Every scalar product ``u[i, k] * v[k, j]`` has at most 16 significand bits and
    magnitude in ``[2**-266, 2**256]`` (or 0), so each outer product is exact in float64.
    Must be called under :func:`arah._fpenv.exact_fp`.
    """
    m, r = u64_tile.shape
    n = v64_tile.shape[1]
    if r == 0 or m == 0 or n == 0:
        return [torch.zeros((m, n), dtype=torch.float64)]
    exp: list[torch.Tensor] = [u64_tile[:, 0:1] * v64_tile[0:1, :]]
    for k in range(1, r):
        prod = u64_tile[:, k : k + 1] * v64_tile[k : k + 1, :]
        exp = _grow_expansion(exp, prod)
    return _sweep_expansion(exp)


def _round_expansion_nearest_and_sticky(
    exp: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(hi, sticky_sign)`` where ``hi`` is the exact nearest float64 (ties to even)
    to ``sum(exp)`` and ``sticky_sign`` in ``{-1, 0, +1}`` is ``sign(sum(exp) - hi)``."""
    top = exp[-1].clone()
    sticky = torch.zeros_like(top)
    if len(exp) == 1:
        return top, sticky
    rest = exp[:-1]
    rest_abs = torch.zeros_like(top)
    for t in rest:
        rest_abs = rest_abs + t.abs()
    has_rest = rest_abs != 0
    if not bool(has_rest.any()):
        return top, sticky

    # Check which elements are guaranteed to have top as exact nearest float64:
    # for powers of two, the lower rounding midpoint is at 0.25*ulp(top). Requiring
    # rest_abs < 0.125*ulp(top) leaves 2x headroom against float64 summation rounding in
    # rest_abs; ~ulp_est.isfinite() guards |top| == F64_MAX where nextafter hits inf; and
    # subnormals / tiny normals where 0.125*ulp_est underflows to 0 fall back to exact Dyadic.
    ulp_est = (torch.nextafter(top.abs(), torch.full_like(top, float("inf"))) - top.abs()).abs()
    if len(rest) == 1:
        need_exact = has_rest & ((rest_abs >= 0.125 * ulp_est) | (top == 0) | (~ulp_est.isfinite()))
        fast = has_rest & ~need_exact
        if bool(fast.any()):
            sticky = torch.where(fast, torch.sign(rest[0]), sticky)
    else:
        deeper_abs = torch.zeros_like(top)
        for t in rest[:-1]:
            deeper_abs = deeper_abs + t.abs()
        need_exact = has_rest & (
            (rest_abs >= 0.125 * ulp_est)
            | (top == 0)
            | (~ulp_est.isfinite())
            | (rest[-1].abs() <= 2.0 * deeper_abs)
            | (~deeper_abs.isfinite())
        )
        fast = has_rest & ~need_exact
        if bool(fast.any()):
            sticky = torch.where(fast, torch.sign(rest[-1]), sticky)

    if bool(need_exact.any()):
        flat_idx = need_exact.reshape(-1).nonzero().view(-1).tolist()
        flat_layers = [layer.reshape(-1) for layer in exp]
        top_flat = top.reshape(-1)
        sticky_flat = sticky.reshape(-1)
        for pos in flat_idx:
            total = Dyadic(0, 0)
            for layer in flat_layers:
                v = float(layer[pos].item())
                if v != 0.0:
                    total = total + Dyadic.from_float(v)
            nearest = total.round_nearest()
            top_flat[pos] = nearest
            if math.isfinite(nearest):
                diff = total - Dyadic.from_float(nearest)
                sticky_flat[pos] = 1.0 if diff.num > 0 else (-1.0 if diff.num < 0 else 0.0)
    return top, sticky


def _matmul_exact_bf16_eval(
    u_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    compute_dtype: ComputeDtype | None,
    *,
    return_f64: bool,
) -> torch.Tensor:
    _refuse_nonfinite_tensor(u_bf16, "low_rank (u)")
    _refuse_nonfinite_tensor(v_bf16, "low_rank (v)")
    m, r = u_bf16.shape
    n = v_bf16.shape[1]
    if r > MATMUL_MAX_INNER:
        raise _err(
            f"low_rank inner dimension {r} exceeds {MATMUL_MAX_INNER}",
            "compress.input",
        )
    out_dtype = (
        torch.float64 if (return_f64 or compute_dtype is None) else dtype_from_name(compute_dtype)
    )
    out = torch.empty((m, n), dtype=out_dtype)
    if m == 0 or n == 0:
        return out
    u64 = u_bf16.to(torch.float64)
    v64 = v_bf16.to(torch.float64)
    tile = _BF16_MATMUL_TILE
    with exact_fp(user_code=False):
        for i0 in range(0, m, tile):
            i1 = min(m, i0 + tile)
            for j0 in range(0, n, tile):
                j1 = min(n, j0 + tile)
                exp = _matmul_exact_bf16_tile(u64[i0:i1], v64[:, j0:j1])
                hi, sticky = _round_expansion_nearest_and_sticky(exp)
                out[i0:i1, j0:j1] = _apply_compute_dtype(
                    hi, compute_dtype, return_f64=return_f64, sticky_sign=sticky
                )
    return out


def _eval_low_rank_factors(
    u: torch.Tensor,
    v: torch.Tensor,
    compute_dtype: ComputeDtype | None,
    *,
    return_f64: bool,
) -> torch.Tensor:
    if u.dtype == torch.float16:
        hi, lo = matmul_exact(u, v)
        with exact_fp(user_code=False):
            sticky = torch.sign(lo)
            return _apply_compute_dtype(
                hi, compute_dtype, return_f64=return_f64, sticky_sign=sticky
            )
    assert u.dtype == torch.bfloat16
    return _matmul_exact_bf16_eval(u, v, compute_dtype, return_f64=return_f64)


# --------------------------------------------------------------------------------------
# Public pack / unpack / bytes_of


def bytes_of(fmt: TensorFormat, spec: TensorSpec) -> int:
    """Exact packed storage bytes for ``spec`` under ``fmt`` (including scales & zero points)."""
    fmt = _check_format(fmt)
    spec = _check_spec(spec)
    shape = spec.shape
    numel = math.prod(shape)

    if isinstance(fmt, Keep):
        if spec.dtype.is_complex:
            raise _err(
                f"Keep cannot operate on complex dtype {dtype_name(spec.dtype)}",
                "compress.input",
            )
        if fmt.compute_dtype is not None and not spec.dtype.is_floating_point:
            raise _err(
                f"Keep(compute_dtype={fmt.compute_dtype!r}) requires a real float dtype, "
                f"got {dtype_name(spec.dtype)}",
                "compress.input",
            )
        return numel * spec.dtype.itemsize
    if isinstance(fmt, Cast):
        return numel * dtype_from_name(fmt.dtype).itemsize
    if isinstance(fmt, Int8Channel):
        if fmt.axis >= len(shape):
            raise _err(
                f"Int8Channel axis={fmt.axis} out of range for shape {shape}",
                "compress.format",
            )
        scale_bytes = shape[fmt.axis] * dtype_from_name(fmt.scale_dtype).itemsize
        return numel + scale_bytes
    if isinstance(fmt, Int8Group):
        if len(shape) < 1:
            raise _err(f"Int8Group requires rank >= 1, got shape {shape}", "compress.format")
        d = shape[-1]
        leading = math.prod(shape[:-1])
        n_groups = (d + fmt.group - 1) // fmt.group
        scale_bytes = leading * n_groups * dtype_from_name(fmt.scale_dtype).itemsize
        return numel + scale_bytes
    if isinstance(fmt, Int4Group):
        if len(shape) < 1:
            raise _err(f"Int4Group requires rank >= 1, got shape {shape}", "compress.format")
        d = shape[-1]
        leading = math.prod(shape[:-1])
        packed_d = (d + 1) // 2
        n_groups = (d + fmt.group - 1) // fmt.group
        q_bytes = leading * packed_d
        scale_bytes = leading * n_groups * dtype_from_name(fmt.scale_dtype).itemsize
        zp_bytes = 0 if fmt.sym else scale_bytes
        return q_bytes + scale_bytes + zp_bytes
    if isinstance(fmt, LowRank):
        if len(shape) != 2:
            raise _err(f"LowRank requires a 2-D tensor, got shape {shape}", "compress.format")
        m, n = shape
        if fmt.rank > min(m, n):
            raise _err(
                f"LowRank rank {fmt.rank} exceeds min(shape)={min(m, n)} for shape {shape}",
                "compress.format",
            )
        itemsize = dtype_from_name(fmt.factor_dtype).itemsize
        return (m * fmt.rank + fmt.rank * n) * itemsize
    if isinstance(fmt, (Drop, AliasOf)):
        return 0
    raise AssertionError(f"unhandled TensorFormat {fmt!r}")  # pragma: no cover


def pack(fmt: TensorFormat, w: torch.Tensor) -> PackedTensors:
    """Pack ``w`` into its compressed :class:`PackedTensors` representation under ``fmt``."""
    fmt = _check_format(fmt)
    if isinstance(fmt, Keep):
        t = _check_keep_tensor(w, "pack(Keep)", compute_dtype=fmt.compute_dtype)
        return PackedTensors({"weight": t})

    if isinstance(fmt, (Drop, AliasOf)):
        x = _check_real_float_tensor(w, f"pack({fmt.kind})")
        _refuse_nonfinite_tensor(x, f"pack({fmt.kind})")
        return PackedTensors({})

    x = _check_real_float_tensor(w, f"pack({fmt.kind})")
    _refuse_nonfinite_tensor(x, f"pack({fmt.kind})")
    w64 = x.to("cpu", dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)

    with exact_fp(user_code=False):
        if isinstance(fmt, Cast):
            casted = _cast_exact_compress(w64, dtype_from_name(fmt.dtype), f"Cast({fmt.dtype})")
            return PackedTensors({"weight": casted})
        if isinstance(fmt, Int8Channel):
            q, scale = _quantize_int8_channel(w64, fmt)
            return PackedTensors({"q": q, "scale": scale})
        if isinstance(fmt, Int8Group):
            q, scale = _quantize_int8_group(w64, fmt)
            return PackedTensors({"q": q, "scale": scale})
        if isinstance(fmt, Int4Group):
            q, scale, zp = _quantize_int4_group(w64, fmt)
            blobs: dict[str, torch.Tensor] = {"q": q, "scale": scale}
            if zp is not None:
                blobs["zero_point"] = zp
            return PackedTensors(blobs)
        assert isinstance(fmt, LowRank)
        if w64.ndim != 2:
            raise _err(
                f"LowRank requires a 2-D tensor, got shape {tuple(w64.shape)}",
                "compress.format",
            )
        m, n = w64.shape
        if fmt.rank > min(m, n):
            raise _err(
                f"LowRank rank {fmt.rank} exceeds min(shape)={min(m, n)} for shape {(m, n)}",
                "compress.format",
            )
        check_dgemm("cpu")
        try:
            u_svd, s_svd, vh_svd = torch.linalg.svd(w64, full_matrices=False)
        except RuntimeError as exc:
            raise _err(f"LowRank SVD failed: {exc}", "compress.svd") from None
        if not (
            bool(s_svd.isfinite().all())
            and bool(u_svd.isfinite().all())
            and bool(vh_svd.isfinite().all())
        ):
            raise _err(
                "LowRank SVD produced non-finite singular values or vectors",
                "compress.overflow",
            )
        r = fmt.rank
        sqrt_s = torch.sqrt(s_svd[:r].clamp(min=0.0))
        u64 = u_svd[:, :r] * sqrt_s.unsqueeze(0)
        v64 = sqrt_s.unsqueeze(1) * vh_svd[:r, :]
        if not (bool(u64.isfinite().all()) and bool(v64.isfinite().all())):
            raise _err(
                "LowRank factor scaling produced non-finite values",
                "compress.overflow",
            )
        ft = dtype_from_name(fmt.factor_dtype)
        u_f = _cast_exact_compress(u64, ft, "LowRank U")
        v_f = _cast_exact_compress(v64, ft, "LowRank V")
        return PackedTensors({"u": u_f, "v": v_f})


def unpack(fmt: TensorFormat, packed: PackedTensors, spec: TensorSpec) -> torch.Tensor:
    """Dequantize ``packed`` back into ``fmt.compute_dtype`` (or ``torch.float64`` when
    ``compute_dtype is None``; non-floating-point integer/bool buffers under
    ``Keep(compute_dtype=None)`` are returned in their exact original dtype).

    Bit-identical to :class:`Dequant` / :class:`LowRankConstruction` (upcast to float64 when
    ``compute_dtype`` is set). Refuses :class:`Drop` and :class:`AliasOf`.
    """
    fmt = _check_format(fmt)
    spec = _check_spec(spec)
    if not isinstance(packed, PackedTensors):
        raise _err(
            f"unpack needs a PackedTensors, got {type(packed).__name__}",
            "compress.input",
        )
    if isinstance(fmt, Drop):
        raise _err(
            f"cannot unpack a dropped tensor (reason={fmt.reason!r})",
            "compress.dropped",
        )
    if isinstance(fmt, AliasOf):
        raise _err(
            f"cannot unpack AliasOf({fmt.name!r}) directly; unpack its canonical target instead",
            "compress.alias",
        )

    if isinstance(fmt, Keep):
        if spec.dtype.is_complex:
            raise _err(
                f"unpack(Keep) cannot operate on complex dtype {dtype_name(spec.dtype)}",
                "compress.input",
            )
        if fmt.compute_dtype is not None and not spec.dtype.is_floating_point:
            raise _err(
                f"unpack(Keep(compute_dtype={fmt.compute_dtype!r})) requires a real float dtype, "
                f"got {dtype_name(spec.dtype)}",
                "compress.input",
            )
        if set(packed) != {"weight"}:
            raise _err(
                f"Keep expects packed key 'weight', got {sorted(packed)}",
                "compress.input",
            )
        w = packed._borrow("weight")
        if tuple(w.shape) != spec.shape or w.dtype != spec.dtype:
            raise _err(
                f"Keep packed weight has {dtype_name(w.dtype)}{tuple(w.shape)}, "
                f"expected {dtype_name(spec.dtype)}{spec.shape}",
                "compress.input",
            )
        if not w.dtype.is_floating_point:
            return w.clone()
        _refuse_nonfinite_tensor(w, "unpack(Keep)")
        if fmt.compute_dtype is None:
            return w.to(torch.float64, copy=True)
        with exact_fp(user_code=False):
            return _apply_compute_dtype(w.to(torch.float64), fmt.compute_dtype, return_f64=False)

    if isinstance(fmt, Cast):
        if set(packed) != {"weight"}:
            raise _err(
                f"Cast expects packed key 'weight', got {sorted(packed)}",
                "compress.input",
            )
        w = packed._borrow("weight")
        want_dt = dtype_from_name(fmt.dtype)
        if tuple(w.shape) != spec.shape or w.dtype != want_dt:
            raise _err(
                f"Cast({fmt.dtype}) packed weight has {dtype_name(w.dtype)}{tuple(w.shape)}, "
                f"expected {fmt.dtype}{spec.shape}",
                "compress.input",
            )
        _refuse_nonfinite_tensor(w, f"unpack(Cast({fmt.dtype}))")
        if fmt.compute_dtype is None:
            return w.to(torch.float64, copy=True)
        with exact_fp(user_code=False):
            return _apply_compute_dtype(w.to(torch.float64), fmt.compute_dtype, return_f64=False)

    if isinstance(fmt, (Int8Channel, Int8Group, Int4Group)):
        want_keys = (
            {"q", "scale", "zero_point"}
            if (isinstance(fmt, Int4Group) and not fmt.sym)
            else {"q", "scale"}
        )
        if set(packed) != want_keys:
            raise _err(
                f"{fmt.kind} expects packed keys {sorted(want_keys)}, got {sorted(packed)}",
                "compress.input",
            )
        q = packed._borrow("q")
        s = packed._borrow("scale")
        zp = packed._borrow("zero_point") if "zero_point" in want_keys else None
        return _dequantize(fmt, q, s, zp, spec.shape, return_f64=False)

    assert isinstance(fmt, LowRank)
    if set(packed) != {"u", "v"}:
        raise _err(
            f"LowRank expects packed keys ['u', 'v'], got {sorted(packed)}",
            "compress.input",
        )
    if len(spec.shape) != 2:
        raise _err(f"LowRank requires a 2-D spec, got {spec.shape}", "compress.format")
    m, n = spec.shape
    if fmt.rank > min(m, n):
        raise _err(
            f"LowRank rank {fmt.rank} exceeds min(shape)={min(m, n)} for shape {spec.shape}",
            "compress.format",
        )
    ft = dtype_from_name(fmt.factor_dtype)
    u = packed._borrow("u")
    v = packed._borrow("v")
    if (
        u.dtype != ft
        or v.dtype != ft
        or tuple(u.shape) != (m, fmt.rank)
        or tuple(v.shape)
        != (
            fmt.rank,
            n,
        )
    ):
        raise _err(
            f"LowRank(rank={fmt.rank}, factor_dtype={fmt.factor_dtype!r}) expects u "
            f"{fmt.factor_dtype}{(m, fmt.rank)} and v {fmt.factor_dtype}{(fmt.rank, n)}, "
            f"got {dtype_name(u.dtype)}{tuple(u.shape)} and {dtype_name(v.dtype)}{tuple(v.shape)}",
            "compress.input",
        )
    return _eval_low_rank_factors(u, v, fmt.compute_dtype, return_f64=False)


# --------------------------------------------------------------------------------------
# Recipe Constructions (@register)


def _check_closed_form_scheme(scheme: object) -> ClosedFormScheme:
    if not isinstance(scheme, (Keep, Cast, Int8Channel, Int8Group, Int4Group)):
        raise FieldError(
            "scheme",
            "QuantRTN scheme must be Keep, Cast, Int8Channel, Int8Group, or Int4Group "
            f"(not fitted/meta format {type(scheme).__name__})",
        )
    return scheme


def _check_quant_scheme(scheme: object) -> QuantScheme:
    if not isinstance(scheme, (Int8Channel, Int8Group, Int4Group)):
        raise FieldError(
            "scheme",
            "Dequant scheme must be Int8Channel, Int8Group, or Int4Group, "
            f"got {type(scheme).__name__}",
        )
    return scheme


def _check_shape_for_scheme(shape: Shape, scheme: ClosedFormScheme) -> None:
    if isinstance(scheme, Int8Channel) and scheme.axis >= len(shape):
        raise RecipeError(f"Int8Channel axis={scheme.axis} is out of range for shape {shape}")
    if isinstance(scheme, (Int8Group, Int4Group)) and len(shape) < 1:
        raise RecipeError(f"{scheme.kind} requires rank >= 1, got shape {shape}")


@register
@dataclass(frozen=True, eq=False)
class QuantRTN(Construction):
    """Closed-form RTN quantization (or cast) of a source construction, evaluating to its
    exact dequantized float64 value (rounded into ``scheme.compute_dtype`` if set).

    Portable and bit-reproducible across runs and canonical JSON round-trips.
    """

    kind: ClassVar[str] = "quant_rtn"
    src: Construction
    scheme: ClosedFormScheme

    def __post_init__(self) -> None:
        check_child(self.src, "src")
        _check_closed_form_scheme(self.scheme)
        s = self.src._shape(None)
        if s is not None:
            _check_shape_for_scheme(s, self.scheme)

    def _shape(self, expected: Shape | None) -> Shape | None:
        s = _try_shape(self.src, expected)
        if s is not None:
            _check_shape_for_scheme(s, self.scheme)
        return s

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        w = self.src.evaluate(shape)
        _refuse_nonfinite_tensor(w, f"QuantRTN({self.scheme.kind})")
        scheme = self.scheme
        if isinstance(scheme, Keep):
            return _apply_compute_dtype(w, scheme.compute_dtype, return_f64=True)
        if isinstance(scheme, Cast):
            casted = _cast_exact_compress(w, dtype_from_name(scheme.dtype), f"Cast({scheme.dtype})")
            return _apply_compute_dtype(
                casted.to(torch.float64), scheme.compute_dtype, return_f64=True
            )
        if isinstance(scheme, Int8Channel):
            q, s = _quantize_int8_channel(w, scheme)
            return _dequantize(scheme, q, s, None, shape, return_f64=True)
        if isinstance(scheme, Int8Group):
            q, s = _quantize_int8_group(w, scheme)
            return _dequantize(scheme, q, s, None, shape, return_f64=True)
        assert isinstance(scheme, Int4Group)
        q, s, zp = _quantize_int4_group(w, scheme)
        return _dequantize(scheme, q, s, zp, shape, return_f64=True)

    def _cost(self, shape: Shape) -> EvalCost:
        child = self.src._node_cost(shape)
        n = math.prod(shape)
        packed = bytes_of(self.scheme, TensorSpec(shape, torch.float64))
        cast_scratch = min(n, CAST_CHUNK_ELEMENTS) * 8
        peak = max(child.peak_bytes, 24 * n + packed + cast_scratch)
        ops = child.element_ops + 8 * n
        return EvalCost(peak, ops)

    def params(self) -> dict[str, Any]:
        return {"src": to_json(self.src), "scheme": self.scheme.to_json()}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        src = r.child("src")
        raw_scheme = r.raw("scheme")
        try:
            scheme = format_from_json(raw_scheme)
        except ArahError as exc:
            raise r.error("scheme", str(exc)) from None
        return {"src": src, "scheme": scheme}


@register
@dataclass(frozen=True, eq=False)
class Dequant(Construction):
    """Dequantize pinned packed blobs (``q``, ``scale``, optional ``zero_point``) under
    ``scheme``, rebuilding bit-identically to :class:`QuantRTN`.

    For odd-length :class:`Int4Group` tensors, pass ``target_shape`` so ``shape(None)`` is
    unambiguous (or pass the expected shape to :meth:`shape` / :meth:`evaluate`).
    """

    kind: ClassVar[str] = "dequant"
    q: Imported
    scale: Imported
    scheme: QuantScheme
    zero_point: Imported | None = None
    target_shape: Shape | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.q, Imported):
            raise FieldError("q", f"Dequant.q must be an Imported, got {type(self.q).__name__}")
        if not isinstance(self.scale, Imported):
            raise FieldError(
                "scale", f"Dequant.scale must be an Imported, got {type(self.scale).__name__}"
            )
        scheme = _check_quant_scheme(self.scheme)
        if self.zero_point is not None and not isinstance(self.zero_point, Imported):
            raise FieldError(
                "zero_point",
                f"Dequant.zero_point must be an Imported or None, "
                f"got {type(self.zero_point).__name__}",
            )
        ts: Shape | None = None
        if self.target_shape is not None:
            ts = check_shape(self.target_shape, "target_shape")
            object.__setattr__(self, "target_shape", ts)

        # Validate specs statically against the scheme.
        scale_td = dtype_from_name(scheme.scale_dtype)
        if self.scale.spec.dtype != scale_td:
            raise FieldError(
                "scale",
                f"{scheme.kind}: expected scale dtype {scheme.scale_dtype}, "
                f"got {dtype_name(self.scale.spec.dtype)}",
            )

        if isinstance(scheme, Int8Channel):
            if self.zero_point is not None:
                raise FieldError("zero_point", "Int8Channel does not take zero_point")
            if self.q.spec.dtype != torch.int8:
                raise FieldError(
                    "q", f"Int8Channel expects int8 q, got {dtype_name(self.q.spec.dtype)}"
                )
            q_shape = self.q.spec.shape
            if scheme.axis >= len(q_shape):
                raise FieldError(
                    "scheme", f"Int8Channel axis={scheme.axis} out of range for q shape {q_shape}"
                )
            if self.scale.spec.shape != (q_shape[scheme.axis],):
                raise FieldError(
                    "scale",
                    f"Int8Channel expects scale shape {(q_shape[scheme.axis],)}, "
                    f"got {self.scale.spec.shape}",
                )
            if ts is not None and ts != q_shape:
                raise FieldError(
                    "target_shape", f"target_shape {ts} disagrees with q shape {q_shape}"
                )
            return

        q_shape = self.q.spec.shape
        if len(q_shape) < 1:
            raise FieldError("q", f"{scheme.kind} requires rank >= 1, got q shape {q_shape}")
        leading = q_shape[:-1]

        if isinstance(scheme, Int8Group):
            if self.zero_point is not None:
                raise FieldError("zero_point", "Int8Group does not take zero_point")
            if self.q.spec.dtype != torch.int8:
                raise FieldError(
                    "q", f"Int8Group expects int8 q, got {dtype_name(self.q.spec.dtype)}"
                )
            d = q_shape[-1]
            want_s = (*leading, (d + scheme.group - 1) // scheme.group)
            if self.scale.spec.shape != want_s:
                raise FieldError(
                    "scale",
                    f"Int8Group expects scale shape {want_s}, got {self.scale.spec.shape}",
                )
            if ts is not None and ts != q_shape:
                raise FieldError(
                    "target_shape", f"target_shape {ts} disagrees with q shape {q_shape}"
                )
            return

        assert isinstance(scheme, Int4Group)
        if self.q.spec.dtype != torch.uint8:
            raise FieldError(
                "q", f"Int4Group expects uint8 packed q, got {dtype_name(self.q.spec.dtype)}"
            )
        packed_d = q_shape[-1]
        if ts is not None:
            if len(ts) != len(q_shape) or ts[:-1] != leading or (ts[-1] + 1) // 2 != packed_d:
                raise FieldError(
                    "target_shape",
                    f"Int4Group target_shape {ts} incompatible with packed q shape {q_shape}",
                )
            want_s = (*leading, (ts[-1] + scheme.group - 1) // scheme.group)
            if self.scale.spec.shape != want_s:
                raise FieldError(
                    "scale",
                    f"Int4Group expects scale shape {want_s} for target_shape {ts}, "
                    f"got {self.scale.spec.shape}",
                )
        else:
            if len(self.scale.spec.shape) != len(q_shape) or self.scale.spec.shape[:-1] != leading:
                raise FieldError(
                    "scale",
                    f"Int4Group scale leading dims {self.scale.spec.shape[:-1]} disagree with "
                    f"q leading dims {leading}",
                )
            valid_g = {
                (d_cand + scheme.group - 1) // scheme.group
                for d_cand in ((0,) if packed_d == 0 else (2 * packed_d - 1, 2 * packed_d))
            }
            if self.scale.spec.shape[-1] not in valid_g:
                raise FieldError(
                    "scale",
                    f"Int4Group scale groups {self.scale.spec.shape[-1]} incompatible with "
                    f"packed q shape {q_shape} and group={scheme.group}",
                )

        if scheme.sym:
            if self.zero_point is not None:
                raise FieldError("zero_point", "Int4Group(sym=True) does not take zero_point")
        else:
            if self.zero_point is None:
                raise FieldError("zero_point", "Int4Group(sym=False) requires zero_point")
            if self.zero_point.spec != self.scale.spec:
                raise FieldError(
                    "zero_point",
                    f"Int4Group(sym=False) zero_point spec {self.zero_point.spec.to_json()} "
                    f"must equal scale spec {self.scale.spec.to_json()}",
                )

    def _shape(self, expected: Shape | None) -> Shape | None:
        if self.target_shape is not None:
            return self.target_shape
        if not isinstance(self.scheme, Int4Group):
            return self.q.spec.shape
        q_shape = self.q.spec.shape
        leading = q_shape[:-1]
        packed_d = q_shape[-1]
        if expected is not None:
            if (
                len(expected) != len(q_shape)
                or expected[:-1] != leading
                or (expected[-1] + 1) // 2 != packed_d
            ):
                raise RecipeError(
                    f"dequant: expected shape {expected} is incompatible with packed int4 q "
                    f"shape {q_shape}"
                )
            want_g = (expected[-1] + self.scheme.group - 1) // self.scheme.group
            if want_g != self.scale.spec.shape[-1]:
                raise RecipeError(
                    f"dequant: expected shape {expected} requires {want_g} scale groups, "
                    f"but scale has {self.scale.spec.shape[-1]}"
                )
            return expected
        even_d = 2 * packed_d
        if (even_d + self.scheme.group - 1) // self.scheme.group == self.scale.spec.shape[-1]:
            return (*leading, even_d)
        return (*leading, max(0, even_d - 1))

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        zp = None if self.zero_point is None else self.zero_point._stored()
        return _dequantize(
            self.scheme,
            self.q._stored(),
            self.scale._stored(),
            zp,
            shape,
            return_f64=True,
        )

    def _cost(self, shape: Shape) -> EvalCost:
        n = math.prod(shape)
        qc = self.q._node_cost(self.q.spec.shape)
        sc = self.scale._node_cost(self.scale.spec.shape)
        zp_ops = 0
        zp_bytes = 0
        if self.zero_point is not None:
            zpc = self.zero_point._node_cost(self.zero_point.spec.shape)
            zp_ops = zpc.element_ops
            zp_bytes = math.prod(self.zero_point.spec.shape) * self.zero_point.spec.dtype.itemsize
        packed_bytes = (
            math.prod(self.q.spec.shape) * self.q.spec.dtype.itemsize
            + math.prod(self.scale.spec.shape) * self.scale.spec.dtype.itemsize
            + zp_bytes
        )
        peak = max(qc.peak_bytes, sc.peak_bytes, 16 * n + packed_bytes)
        ops = qc.element_ops + sc.element_ops + zp_ops + 4 * n
        return EvalCost(peak, ops)

    def params(self) -> dict[str, Any]:
        return {
            "q": to_json(self.q),
            "scale": to_json(self.scale),
            "scheme": self.scheme.to_json(),
            "zero_point": None if self.zero_point is None else to_json(self.zero_point),
            "target_shape": None if self.target_shape is None else list(self.target_shape),
        }

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        q = r.child("q")
        scale = r.child("scale")
        raw_scheme = r.raw("scheme")
        try:
            scheme = format_from_json(raw_scheme)
        except ArahError as exc:
            raise r.error("scheme", str(exc)) from None
        raw_zp = r.raw("zero_point")
        zp = None if raw_zp is None else r.child_at(raw_zp, "zero_point")
        ts_list = r.get_optional_shape("target_shape")
        return {
            "q": q,
            "scale": scale,
            "scheme": scheme,
            "zero_point": zp,
            "target_shape": None if ts_list is None else tuple(ts_list),
        }


@register
@dataclass(frozen=True, eq=False)
class LowRankConstruction(Construction):
    """Exact low-rank product ``U @ V`` from hash-pinned fp16 or bf16 factor blobs.

    For fp16 factors, evaluates via :func:`arah._exact.matmul_exact` (``hi + lo == U @ V``
    exact; returns ``hi``, or exact single-rounded ``compute_dtype`` cast via round-to-odd).
    For bf16 factors, evaluates via exact float64 outer-product Shewchuk expansion.
    """

    kind: ClassVar[str] = "low_rank"
    u: Imported
    v: Imported
    compute_dtype: ComputeDtype | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.u, Imported):
            raise FieldError(
                "u", f"LowRankConstruction.u must be an Imported, got {type(self.u).__name__}"
            )
        if not isinstance(self.v, Imported):
            raise FieldError(
                "v", f"LowRankConstruction.v must be an Imported, got {type(self.v).__name__}"
            )
        if self.u.spec.dtype not in (torch.float16, torch.bfloat16):
            raise FieldError(
                "u",
                f"LowRankConstruction.u must be float16 or bfloat16, "
                f"got {dtype_name(self.u.spec.dtype)}",
            )
        if self.v.spec.dtype != self.u.spec.dtype:
            raise FieldError(
                "v",
                f"LowRankConstruction.v dtype {dtype_name(self.v.spec.dtype)} must match "
                f"u dtype {dtype_name(self.u.spec.dtype)}",
            )
        if len(self.u.spec.shape) != 2:
            raise FieldError(
                "u", f"LowRankConstruction.u must be 2-D, got shape {self.u.spec.shape}"
            )
        if len(self.v.spec.shape) != 2:
            raise FieldError(
                "v", f"LowRankConstruction.v must be 2-D, got shape {self.v.spec.shape}"
            )
        if self.u.spec.shape[1] != self.v.spec.shape[0]:
            raise FieldError(
                "v",
                f"LowRankConstruction inner dims disagree: u {self.u.spec.shape} @ "
                f"v {self.v.spec.shape}",
            )
        r = self.u.spec.shape[1]
        if r < 1 or r > MATMUL_MAX_INNER:
            raise FieldError(
                "u",
                f"LowRankConstruction rank must be in [1, {MATMUL_MAX_INNER}], got {r}",
            )
        out_n = self.u.spec.shape[0] * self.v.spec.shape[1]
        if out_n > MAX_DIM:
            raise FieldError("u", "LowRankConstruction output exceeds int64 element limit")
        try:
            cd = _normalize_dtype_choice(
                self.compute_dtype,
                _COMPUTE_DTYPES,
                "LowRankConstruction.compute_dtype",
                allow_none=True,
            )
        except CompressionError as exc:
            raise FieldError("compute_dtype", str(exc)) from None
        object.__setattr__(self, "compute_dtype", cd)

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (self.u.spec.shape[0], self.v.spec.shape[1])

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return _eval_low_rank_factors(
            self.u._stored(),
            self.v._stored(),
            self.compute_dtype,
            return_f64=True,
        )

    def _cost(self, shape: Shape) -> EvalCost:
        m, n = shape
        r = self.u.spec.shape[1]
        factor_bytes = (m * r + r * n) * self.u.spec.dtype.itemsize
        tile_scratch = 32 * min(m, 512) * min(n, 512)
        peak = 16 * m * n + factor_bytes + tile_scratch
        ops = 2 * m * n * r + 2 * m * n
        return EvalCost(peak, ops)

    def params(self) -> dict[str, Any]:
        return {
            "u": to_json(self.u),
            "v": to_json(self.v),
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        u = r.child("u")
        v = r.child("v")
        raw_cd = r.raw("compute_dtype")
        try:
            cd = _normalize_dtype_choice(
                raw_cd,
                _COMPUTE_DTYPES,
                "LowRankConstruction.compute_dtype",
                allow_none=True,
                strict_json=True,
            )
        except CanonicalFormError as exc:
            raise r.error("compute_dtype", str(exc)) from None
        return {"u": u, "v": v, "compute_dtype": cd}


# --------------------------------------------------------------------------------------
# Exact Schur-complement OBQ / GPTQ column compensation


@dataclass(frozen=True, slots=True)
class GPTQBlockResult:
    """Result of exact Schur-complement OBQ/GPTQ column compensation with quadratic loss cert."""

    quantized_weight: torch.Tensor
    rtn_weight: torch.Tensor
    gptq_quadratic_loss: float
    rtn_quadratic_loss: float
    loss_reduction: float
    loss_ratio: float | None
    obq_certificate_residual: float
    block_size: int

    def to_json(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "gptq_quadratic_loss": self.gptq_quadratic_loss,
            "loss_ratio": self.loss_ratio,
            "loss_reduction": self.loss_reduction,
            "obq_certificate_residual": self.obq_certificate_residual,
            "rtn_quadratic_loss": self.rtn_quadratic_loss,
            "shape": list(self.quantized_weight.shape),
        }


def _broadcast_gptq_steps(
    step_sizes: float | torch.Tensor | Sequence[float],
    d_row: int,
    d_col: int,
) -> torch.Tensor:
    if isinstance(step_sizes, bool):
        raise _err("step_sizes must not be bool", "compress.gptq")
    if isinstance(step_sizes, (int, float)):
        try:
            sv = float(step_sizes)
        except OverflowError as exc:
            raise _err("step_sizes overflows float64", "compress.overflow") from exc
        if not math.isfinite(sv) or sv < 0.0:
            raise _err(f"step_sizes must be finite and >= 0, got {step_sizes!r}", "compress.gptq")
        return torch.full((d_row, d_col), sv, dtype=torch.float64)
    if isinstance(step_sizes, torch.Tensor):
        if step_sizes.dtype == torch.bool or step_sizes.is_complex():
            raise _err(f"step_sizes must be real numeric, got {step_sizes.dtype}", "compress.gptq")
        s = step_sizes.detach().to("cpu", dtype=torch.float64)
    elif isinstance(step_sizes, (str, bytes, bytearray)) or not isinstance(step_sizes, Sequence):
        raise _err(
            f"step_sizes must be float, sequence, or tensor, got {type(step_sizes).__name__}",
            "compress.gptq",
        )
    else:
        vals: list[float] = []
        for i, item in enumerate(step_sizes):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise _err(
                    f"step_sizes[{i}] must be a real number, got {type(item).__name__}",
                    "compress.gptq",
                )
            try:
                vals.append(float(item))
            except OverflowError as exc:
                raise _err(f"step_sizes[{i}] overflows float64", "compress.overflow") from exc
        s = torch.tensor(vals, dtype=torch.float64)

    if not bool(torch.isfinite(s).all().item()) or bool((s < 0.0).any().item()):
        raise _err("step_sizes must be finite and >= 0", "compress.gptq")

    if s.ndim == 0:
        return s.expand(d_row, d_col).clone()
    if s.ndim == 1:
        if s.shape[0] == d_row:
            return s.unsqueeze(1).expand(d_row, d_col).clone()
        if s.shape[0] == d_col:
            return s.unsqueeze(0).expand(d_row, d_col).clone()
        raise _err(
            f"1-D step_sizes length {s.shape[0]} matches neither d_row={d_row} nor d_col={d_col}",
            "compress.gptq",
        )
    if s.ndim == 2:
        try:
            return torch.broadcast_to(s, (d_row, d_col)).clone()
        except RuntimeError as exc:
            raise _err(
                f"2-D step_sizes shape {tuple(s.shape)} cannot broadcast to ({d_row}, {d_col})",
                "compress.gptq",
            ) from exc
    raise _err(
        f"step_sizes must be scalar, 1-D, or 2-D, got {s.ndim}-D shape {tuple(s.shape)}",
        "compress.gptq",
    )


def _quantize_grid_f64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    pos = s > 0.0
    safe_s = torch.where(pos, s, torch.ones_like(s))
    q = torch.round(w / safe_s) * safe_s
    return torch.where(pos, q, w)


def gptq_compensate_block(
    weight: torch.Tensor,
    hessian_inv_chol: torch.Tensor,
    step_sizes: float | torch.Tensor | Sequence[float],
    *,
    block_size: int = 64,
) -> GPTQBlockResult:
    """Exact Schur-complement OBQ/GPTQ column compensation with quadratic loss certificate.

    Given weight matrix ``W`` of shape ``(d_row, d_col)`` and a Cholesky factor of ``H^{-1}``
    (either upper-triangular ``U`` with ``H^{-1} = U^T U`` as in GPTQ Algorithm 1, or
    lower-triangular ``L`` with ``H^{-1} = L L^T``), quantizes columns sequentially in blocks
    of ``block_size`` applying the exact OBQ/GPTQ Schur-complement update

        ``delta_F* = -(delta_q / [H^{-1}]_{qq}) [H^{-1}]_{q,F}``

    and certifies the exact quadratic loss ``(1/2) tr((W_hat - W) H (W_hat - W)^T)`` against
    naive round-to-nearest (RTN).
    """
    if not isinstance(weight, torch.Tensor):
        raise _err(f"weight must be a torch.Tensor, got {type(weight).__name__}", "compress.gptq")
    if weight.ndim != 2 or weight.shape[0] < 1 or weight.shape[1] < 1:
        raise _err(
            f"weight must be non-empty 2-D, got shape {tuple(weight.shape)}",
            "compress.gptq",
        )
    if not weight.dtype.is_floating_point or weight.is_complex():
        raise _err(
            f"weight must be a real floating-point tensor, got {weight.dtype}",
            "compress.gptq",
        )
    if not isinstance(hessian_inv_chol, torch.Tensor):
        raise _err(
            f"hessian_inv_chol must be a torch.Tensor, got {type(hessian_inv_chol).__name__}",
            "compress.gptq",
        )
    if not hessian_inv_chol.dtype.is_floating_point or hessian_inv_chol.is_complex():
        raise _err(
            f"hessian_inv_chol must be a real floating-point tensor, got {hessian_inv_chol.dtype}",
            "compress.gptq",
        )
    if type(block_size) is not int or block_size < 1:
        raise _err(f"block_size must be an int >= 1, got {block_size!r}", "compress.gptq")

    d_row, d_col = int(weight.shape[0]), int(weight.shape[1])
    if tuple(hessian_inv_chol.shape) != (d_col, d_col):
        raise _err(
            f"hessian_inv_chol must have shape ({d_col}, {d_col}), "
            f"got {tuple(hessian_inv_chol.shape)}",
            "compress.gptq",
        )

    w64 = weight.detach().to("cpu", dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(w64).all().item()):
        raise _err("weight contains non-finite values", "compress.gptq")

    chol = hessian_inv_chol.detach().to("cpu", dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(chol).all().item()):
        raise _err("hessian_inv_chol contains non-finite values", "compress.gptq")

    strict_lower_zero = bool((torch.tril(chol, diagonal=-1) == 0.0).all().item())
    strict_upper_zero = bool((torch.triu(chol, diagonal=1) == 0.0).all().item())
    if strict_lower_zero:
        u_mat = chol
    elif strict_upper_zero:
        u_mat = chol.T.contiguous()
    else:
        raise _err(
            "hessian_inv_chol must be an upper- or lower-triangular Cholesky factor of H^{-1}",
            "compress.gptq",
        )

    diag = torch.diagonal(u_mat)
    if bool((diag <= 0.0).any().item()):
        raise _err(
            "hessian_inv_chol diagonal entries must be strictly positive",
            "compress.gptq",
        )

    steps = _broadcast_gptq_steps(step_sizes, d_row, d_col)

    with torch.no_grad():
        rtn_w = _quantize_grid_f64(w64, steps)
        w_work = w64.clone()
        q_out = torch.empty_like(w64)
        err_all = torch.zeros_like(w64)

        for i1 in range(0, d_col, block_size):
            i2 = min(d_col, i1 + block_size)
            blk_len = i2 - i1
            err_blk = torch.zeros((d_row, blk_len), dtype=torch.float64)
            for j in range(blk_len):
                col = i1 + j
                w_col = w_work[:, col]
                s_col = steps[:, col]
                q_col = _quantize_grid_f64(w_col, s_col)
                q_out[:, col] = q_col
                d_val = u_mat[col, col]
                err_col = (w_col - q_col) / d_val
                err_blk[:, j] = err_col
                if col + 1 < i2:
                    w_work[:, col + 1 : i2] -= err_col.unsqueeze(1) * u_mat[
                        col, col + 1 : i2
                    ].unsqueeze(0)
            err_all[:, i1:i2] = err_blk
            if i2 < d_col:
                w_work[:, i2:] -= err_blk @ u_mat[i1:i2, i2:]

        if not (
            bool(torch.isfinite(q_out).all().item())
            and bool(torch.isfinite(rtn_w).all().item())
            and bool(torch.isfinite(err_all).all().item())
        ):
            raise _err("GPTQ column compensation overflowed float64", "compress.overflow")

        # Exact quadratic loss: 0.5 * tr(Delta H Delta^T) = 0.5 * ||U^{-T} Delta^T||_F^2
        # since H^{-1} = U^T U => H = U^{-1} U^{-T}.
        u_t = u_mat.T.contiguous()
        delta_gptq = q_out - w64
        delta_rtn = rtn_w - w64
        try:
            z_gptq = torch.linalg.solve_triangular(u_t, delta_gptq.T, upper=False)
            z_rtn = torch.linalg.solve_triangular(u_t, delta_rtn.T, upper=False)
        except RuntimeError as exc:
            raise _err(
                f"GPTQ triangular solve failed: {exc}",
                "compress.gptq",
            ) from exc

        gptq_loss = float(0.5 * torch.sum(z_gptq * z_gptq).item())
        rtn_loss = float(0.5 * torch.sum(z_rtn * z_rtn).item())
        obq_sum_loss = float(0.5 * torch.sum(err_all * err_all).item())

    if not (math.isfinite(gptq_loss) and math.isfinite(rtn_loss) and math.isfinite(obq_sum_loss)):
        raise _err("GPTQ quadratic loss computation overflowed float64", "compress.overflow")

    gptq_loss = 0.0 if gptq_loss == 0.0 else gptq_loss
    rtn_loss = 0.0 if rtn_loss == 0.0 else rtn_loss
    reduction = rtn_loss - gptq_loss
    cert_res = abs(gptq_loss - obq_sum_loss)
    if not (math.isfinite(reduction) and math.isfinite(cert_res)):
        raise _err("GPTQ loss summary overflowed float64", "compress.overflow")
    reduction = 0.0 if reduction == 0.0 else reduction
    cert_res = 0.0 if cert_res == 0.0 else cert_res
    ratio: float | None
    if rtn_loss > 0.0:
        raw_ratio = gptq_loss / rtn_loss
        ratio = None if not math.isfinite(raw_ratio) else (0.0 if raw_ratio == 0.0 else raw_ratio)
    elif gptq_loss == 0.0:
        ratio = 1.0
    else:
        ratio = None

    return GPTQBlockResult(
        quantized_weight=q_out,
        rtn_weight=rtn_w,
        gptq_quadratic_loss=gptq_loss,
        rtn_quadratic_loss=rtn_loss,
        loss_reduction=reduction,
        loss_ratio=ratio,
        obq_certificate_residual=cert_res,
        block_size=block_size,
    )
