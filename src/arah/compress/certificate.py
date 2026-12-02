"""Weight partition certificates and streaming certification (:func:`certify`).

:class:`PartitionCertificate` certifies a weight-only compression plan (Binding Amendment D):

* Every donor parameter is accounted for in an exact integer partition identity
  (``donor_total_params == sum(params across all classes) == accounted_params``) with
  ``unaccounted == ()``.
* Every active tensor carries its :data:`~arah.compress.formats.TensorFormat`, exact dyadic
  :class:`~arah.compress.error.ExactError` (reflecting any targeted recipe overlays; an alias
  carries the error of the canonical tensor it reads), canonical recipe digest, alias target
  (if any), exact packed byte count, and the digests of its packed blobs and overlay blocks
  (so a compiled artifact can be checked against the certificate without the donor).
* Per-module relative Frobenius error summaries (mean, median, p95, max) aggregate the
  conservative upper enclosure ``rel_fro[1]`` across each module prefix.
* Amendment D fields: ``theorem_links: tuple[str, ...] = ()`` and
  ``runtime_effective: bool = False`` (set when bit-for-bit runtime verification passes).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from arah import tensor_id
from arah._canonical import canonical_digest, canonical_dumps
from arah._exact import (
    _PRODUCT_EXP,
    _PRODUCT_POSITIONS,
    _SINGLE_EXP,
    _SINGLE_POSITIONS,
    GROUP_LIMIT,
    Dyadic,
    ExactNorms,
    _Accumulator,
    exact_diff_norms,
    exact_sum_sq,
    matmul_exact,
)
from arah._fpenv import exact_fp
from arah._util import HEX64_RE
from arah.compress.error import (
    ExactError,
    _accumulate_expansion_tile,
    _exact_diff_norms_split,
    _rel_fro_enclosure,
    exact_error,
)
from arah.compress.formats import (
    _BF16_MATMUL_TILE,
    AliasOf,
    Cast,
    Drop,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    LowRankConstruction,
    PackedTensors,
    QuantRTN,
    TensorFormat,
    _apply_compute_dtype,
    _check_format,
    _dequantize_split,
    _matmul_exact_bf16_tile,
    _refuse_nonfinite_tensor,
    bytes_of,
    format_from_json,
    pack,
    unpack,
)
from arah.compress.plan import CompressionPlan, _check_embedded_unchanged
from arah.donor.lazy import ImportedLazy, _clear_exc_frames
from arah.errors import (
    ArahError,
    CanonicalFormError,
    CertificateError,
    CompressionError,
)
from arah.module import UNSPECIFIED_AUTHOR
from arah.recipe import Overlay, Recipe, imported
from arah.recipe.base import MAX_RANK
from arah.tensor_id import TensorSpec, dtype_from_name, dtype_name

__all__ = [
    "CERT_FORMAT",
    "UNACCOUNTED_SAMPLE_LIMIT",
    "ModuleErrorSummary",
    "PackedBlobSpec",
    "PartitionCertificate",
    "TensorCertEntry",
    "certify",
    "expected_packed_keys",
    "overlay_stored_value",
    "overlay_values",
]

CERT_FORMAT = "arah-partition-cert-v1"
"""Canonical ``format`` tag for :class:`PartitionCertificate` JSON."""

UNACCOUNTED_SAMPLE_LIMIT = 32
"""Maximum unaccounted names listed directly in a :class:`CertificateError` message."""

_ZERO = Dyadic(0, 0)

_BLOB_SPEC_KEYS = frozenset({"dtype", "shape", "digest"})
_TENSOR_ENTRY_KEYS = frozenset(
    {
        "format",
        "error",
        "recipe_digest",
        "aliases_target",
        "packed_bytes",
        "blobs",
        "numel",
        "shape",
        "dtype",
        "overlay_values",
        "overlays_digest",
    }
)
_MODULE_SUMMARY_KEYS = frozenset(
    {
        "module_prefix",
        "tensor_count",
        "param_count",
        "mean_rel_fro",
        "median_rel_fro",
        "p95_rel_fro",
        "max_rel_fro",
    }
)
_CERT_KEYS = frozenset(
    {
        "format",
        "sources",
        "excluded_roots",
        "classes",
        "per_tensor",
        "per_module",
        "donor_total_params",
        "accounted_params",
        "partition_exact",
        "unaccounted",
        "theorem_links",
        "runtime_effective",
    }
)
_CLASS_NAMES = frozenset(
    {
        "alias",
        "cast_bfloat16",
        "cast_float16",
        "drop",
        "excluded",
        "int4_group",
        "int8_channel",
        "int8_group",
        "keep",
        "low_rank",
    }
)


# --------------------------------------------------------------------------------------
# Validation helpers


def _cert_err(
    message: str,
    *,
    code: str = "compress.certificate",
    path: str | None = None,
    hint: str | None = None,
) -> CertificateError:
    return CertificateError(message, code=code, path=path, hint=hint)


def _check_nonneg_int(v: object, what: str, *, strict_json: bool) -> int:
    if type(v) is not int or v < 0:
        msg = f"{what} must be a non-negative int, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    return v


def _check_pos_int(v: object, what: str, *, strict_json: bool) -> int:
    if type(v) is not int or v < 1:
        msg = f"{what} must be a positive int, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    return v


def _check_nonneg_float(v: object, what: str, *, strict_json: bool) -> float:
    if type(v) is not float or math.isnan(v) or v < 0.0:
        msg = f"{what} must be a non-negative non-NaN float, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    if v == 0.0 and math.copysign(1.0, v) < 0.0:
        msg = f"{what} cannot be negative zero (-0.0)"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    return v


def _check_hex64(v: object, what: str, *, strict_json: bool) -> str:
    if type(v) is not str or not HEX64_RE.fullmatch(v):
        msg = f"{what} must be 64 lowercase hex characters, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    return v


def _check_utf8_str(v: object, what: str, *, nonempty: bool, strict_json: bool) -> str:
    if type(v) is not str or "\x00" in v or (nonempty and not v.strip()):
        kind = "a non-empty string" if nonempty else "a string"
        msg = f"{what} must be {kind} without NUL bytes, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate")
        raise _cert_err(msg, path=what)
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        msg = f"{what} contains a lone surrogate; must be valid UTF-8"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.certificate") from None
        raise _cert_err(msg, path=what) from None
    return v


def _class_name_for(fmt: TensorFormat) -> str:
    if isinstance(fmt, Keep):
        return "keep"
    if isinstance(fmt, Cast):
        return f"cast_{fmt.dtype}"
    if isinstance(fmt, Int8Channel):
        return "int8_channel"
    if isinstance(fmt, Int8Group):
        return "int8_group"
    if isinstance(fmt, Int4Group):
        return "int4_group"
    if isinstance(fmt, LowRank):
        return "low_rank"
    if isinstance(fmt, Drop):
        return "drop"
    assert isinstance(fmt, AliasOf)
    return "alias"


def _module_prefix_of(name: str) -> str:
    return name.rsplit(".", 1)[0] if "." in name else ""


def _resolve_alias_entry(
    name: str, entries: Mapping[str, TensorCertEntry]
) -> tuple[str, TensorCertEntry]:
    """Follow ``AliasOf`` links from ``name`` to the canonical (materialized) entry, refusing
    cycles, missing targets and dropped targets."""
    seen = {name}
    cur = name
    while True:
        fmt = entries[cur].format
        if not isinstance(fmt, AliasOf):
            if isinstance(fmt, Drop):
                raise _cert_err(
                    f"AliasOf chain from {name!r} ends at dropped tensor {cur!r}", path=name
                )
            return cur, entries[cur]
        nxt = fmt.name
        if nxt in seen:
            raise _cert_err(f"circular AliasOf chain involving {name!r} -> {nxt!r}", path=name)
        if nxt not in entries:
            raise _cert_err(
                f"AliasOf({nxt!r}) reached from {name!r} targets a tensor outside the "
                "certified partition",
                path=name,
            )
        seen.add(nxt)
        cur = nxt


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile on a non-empty sorted list of non-negative floats."""
    n = len(sorted_vals)
    if n == 1:
        v = sorted_vals[0]
        return 0.0 if v == 0.0 else v
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    a = sorted_vals[lo]
    b = sorted_vals[hi]
    if lo == hi or a == b:
        return 0.0 if a == 0.0 else a
    if math.isinf(a) or math.isinf(b):
        return math.inf
    frac = pos - lo
    res = a + (b - a) * frac
    return 0.0 if res == 0.0 else res


# --------------------------------------------------------------------------------------
# Certificate dataclasses


def expected_packed_keys(fmt: TensorFormat) -> frozenset[str]:
    """The exact :class:`PackedTensors` keys :func:`~arah.compress.formats.pack` emits for
    ``fmt`` (empty for :class:`Drop` and :class:`AliasOf`)."""
    if isinstance(fmt, (Keep, Cast)):
        return frozenset({"weight"})
    if isinstance(fmt, (Int8Channel, Int8Group)):
        return frozenset({"q", "scale"})
    if isinstance(fmt, Int4Group):
        return frozenset({"q", "scale"}) if fmt.sym else frozenset({"q", "scale", "zero_point"})
    if isinstance(fmt, LowRank):
        return frozenset({"u", "v"})
    assert isinstance(fmt, (Drop, AliasOf))
    return frozenset()


def expected_packed_specs(
    fmt: TensorFormat, spec: TensorSpec
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The exact expected ``{suffix: (dtype_name, shape)}`` for every packed blob of
    ``fmt`` on ``spec`` (empty for :class:`Drop` and :class:`AliasOf`)."""
    shape = spec.shape
    if isinstance(fmt, Keep):
        return {"weight": (dtype_name(spec.dtype), shape)}
    if isinstance(fmt, Cast):
        return {"weight": (fmt.dtype, shape)}
    if isinstance(fmt, Int8Channel):
        return {
            "q": ("int8", shape),
            "scale": (fmt.scale_dtype, (shape[fmt.axis],)),
        }
    if isinstance(fmt, Int8Group):
        leading = shape[:-1]
        d = shape[-1]
        n_groups = (d + fmt.group - 1) // fmt.group
        return {
            "q": ("int8", shape),
            "scale": (fmt.scale_dtype, (*leading, n_groups)),
        }
    if isinstance(fmt, Int4Group):
        leading = shape[:-1]
        d = shape[-1]
        packed_d = (d + 1) // 2
        n_groups = (d + fmt.group - 1) // fmt.group
        out: dict[str, tuple[str, tuple[int, ...]]] = {
            "q": ("uint8", (*leading, packed_d)),
            "scale": (fmt.scale_dtype, (*leading, n_groups)),
        }
        if not fmt.sym:
            out["zero_point"] = (fmt.scale_dtype, (*leading, n_groups))
        return out
    if isinstance(fmt, LowRank):
        m, n = shape
        return {
            "u": (fmt.factor_dtype, (m, fmt.rank)),
            "v": (fmt.factor_dtype, (fmt.rank, n)),
        }
    assert isinstance(fmt, (Drop, AliasOf))
    return {}


def _overlays_digest_of(overlays: Sequence[Overlay]) -> str | None:
    """Canonical SHA-256 digest of ``[ov.to_json() for ov in overlays]``, or ``None`` if empty."""
    if not overlays:
        return None
    return canonical_digest([ov.to_json() for ov in overlays])


def overlay_stored_value(value: torch.Tensor, donor_dtype: torch.dtype) -> torch.Tensor:
    """The tensor a compiled artifact stores for one evaluated overlay block.

    Overlay constructions evaluate in float64. The block is stored in the donor's dtype when
    every value round-trips through it bit-exactly (the usual case: rows copied from the
    donor with ``imported_lazy``), else in float64, so ``stored.to(float64)`` always equals
    the certified block exactly.
    """
    v64 = value.detach().to("cpu", dtype=torch.float64).contiguous()
    if donor_dtype.is_floating_point and donor_dtype != torch.float64 and v64.numel() > 0:
        narrow = v64.to(donor_dtype)
        # A float cast keeps the sign of zero, so value equality is bit equality here.
        if torch.equal(narrow.to(torch.float64), v64):
            return narrow
    return v64


@dataclass(frozen=True, slots=True)
class PackedBlobSpec:
    """dtype, shape and :func:`arah.tensor_id.digest` of one stored blob (a packed tensor
    or an overlay value). Binds a certificate to the exact bytes it certifies."""

    dtype: str
    shape: tuple[int, ...]
    digest: str

    def __post_init__(self) -> None:
        if type(self.dtype) is not str:
            raise _cert_err(f"PackedBlobSpec.dtype must be a string, got {self.dtype!r}")
        try:
            td = dtype_from_name(self.dtype)
        except ArahError as exc:
            raise _cert_err(f"PackedBlobSpec.dtype: {exc}", path="dtype") from None
        if dtype_name(td) != self.dtype:
            raise _cert_err(f"PackedBlobSpec.dtype {self.dtype!r} is not canonical", path="dtype")
        if type(self.shape) is not tuple or len(self.shape) > MAX_RANK:
            raise _cert_err(
                f"PackedBlobSpec.shape must be a tuple of at most {MAX_RANK} ints", path="shape"
            )
        for d in self.shape:
            _check_nonneg_int(d, "PackedBlobSpec.shape", strict_json=False)
        _check_hex64(self.digest, "PackedBlobSpec.digest", strict_json=False)

    @classmethod
    def of(cls, t: torch.Tensor) -> PackedBlobSpec:
        """The spec of tensor ``t`` (digest streamed by :func:`arah.tensor_id.digest`)."""
        return cls(dtype=dtype_name(t.dtype), shape=tuple(t.shape), digest=tensor_id.digest(t))

    @property
    def torch_dtype(self) -> torch.dtype:
        return dtype_from_name(self.dtype)

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.torch_dtype.itemsize

    def to_json(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": list(self.shape), "digest": self.digest}

    @classmethod
    def from_json(cls, d: object) -> PackedBlobSpec:
        """Strict inverse of :meth:`to_json`; raises :class:`CanonicalFormError`."""
        if type(d) is not dict or set(d) != _BLOB_SPEC_KEYS:
            raise CanonicalFormError(
                f"PackedBlobSpec JSON requires exact keys {sorted(_BLOB_SPEC_KEYS)}, "
                f"got {d!r:.200}",
                code="compress.certificate",
            )
        raw_shape = d["shape"]
        if type(raw_shape) is not list or len(raw_shape) > MAX_RANK:
            raise CanonicalFormError(
                f"PackedBlobSpec.shape must be a list of at most {MAX_RANK} ints",
                code="compress.certificate",
            )
        shape = tuple(
            _check_nonneg_int(dim, "PackedBlobSpec.shape", strict_json=True) for dim in raw_shape
        )
        try:
            return cls(dtype=d["dtype"], shape=shape, digest=d["digest"])
        except CertificateError as exc:
            raise CanonicalFormError(str(exc), code="compress.certificate") from None


@dataclass(frozen=True, slots=True)
class TensorCertEntry:
    """Certified compression record for one active physical donor tensor.

    ``blobs`` binds the entry to the exact packed bytes (``suffix -> PackedBlobSpec``) and
    ``overlay_values`` to the exact evaluated overlay blocks (one per overlay, in order), so
    a compiled artifact can be checked against the certificate without the donor.
    """

    format: TensorFormat
    error: ExactError
    recipe_digest: str
    aliases_target: str | None
    packed_bytes: int
    blobs: Mapping[str, PackedBlobSpec]
    numel: int
    shape: tuple[int, ...]
    dtype: str
    overlay_values: tuple[PackedBlobSpec, ...] = ()
    overlays_digest: str | None = None

    @property
    def overlays_count(self) -> int:
        """Number of targeted overlays applied on top of the format's reconstruction."""
        return len(self.overlay_values)

    def __post_init__(self) -> None:
        try:
            fmt = _check_format(self.format)
        except CompressionError as exc:
            raise _cert_err(str(exc), path="format") from None
        if not isinstance(self.error, ExactError):
            raise _cert_err(
                f"TensorCertEntry.error must be an ExactError, got {type(self.error).__name__}",
                path="error",
            )
        _check_hex64(self.recipe_digest, "TensorCertEntry.recipe_digest", strict_json=False)
        if isinstance(fmt, AliasOf):
            if self.aliases_target != fmt.name:
                raise _cert_err(
                    f"TensorCertEntry.aliases_target ({self.aliases_target!r}) must equal "
                    f"AliasOf.name ({fmt.name!r})",
                    path="aliases_target",
                )
        elif self.aliases_target is not None:
            raise _cert_err(
                f"TensorCertEntry.aliases_target must be None for {fmt.kind!r}, "
                f"got {self.aliases_target!r}",
                path="aliases_target",
            )
        pb = _check_nonneg_int(self.packed_bytes, "TensorCertEntry.packed_bytes", strict_json=False)
        if isinstance(fmt, (AliasOf, Drop)) and pb != 0:
            raise _cert_err(
                f"TensorCertEntry.packed_bytes must be 0 for {fmt.kind!r}, got {pb}",
                path="packed_bytes",
            )
        numel = _check_nonneg_int(self.numel, "TensorCertEntry.numel", strict_json=False)
        if type(self.shape) is not tuple or len(self.shape) > MAX_RANK:
            raise _cert_err(
                f"TensorCertEntry.shape must be a tuple of at most {MAX_RANK} non-negative ints",
                path="shape",
            )
        for d in self.shape:
            _check_nonneg_int(d, "TensorCertEntry.shape", strict_json=False)
        if math.prod(self.shape) != numel:
            raise _cert_err(
                f"TensorCertEntry.numel ({numel}) disagrees with "
                f"prod(shape)={math.prod(self.shape)}",
                path="numel",
            )
        if self.error.numel != numel:
            raise _cert_err(
                f"TensorCertEntry.error.numel ({self.error.numel}) disagrees with numel ({numel})",
                path="error",
            )
        if type(self.dtype) is not str:
            raise _cert_err(
                f"TensorCertEntry.dtype must be a dtype string, got {self.dtype!r}",
                path="dtype",
            )
        try:
            td = dtype_from_name(self.dtype)
        except ArahError as exc:
            raise _cert_err(f"TensorCertEntry.dtype: {exc}", path="dtype") from None
        if dtype_name(td) != self.dtype:
            raise _cert_err(
                f"TensorCertEntry.dtype {self.dtype!r} is not canonical ({dtype_name(td)!r})",
                path="dtype",
            )
        try:
            want_bytes = bytes_of(fmt, TensorSpec(self.shape, td))
        except ArahError as exc:
            raise _cert_err(f"TensorCertEntry: {exc}", path="format") from None
        if pb != want_bytes:
            raise _cert_err(
                f"TensorCertEntry.packed_bytes ({pb}) disagrees with bytes_of(format, spec) "
                f"= {want_bytes}",
                path="packed_bytes",
            )
        if not isinstance(self.blobs, Mapping):
            raise _cert_err("TensorCertEntry.blobs must be a mapping", path="blobs")
        clean_blobs: dict[str, PackedBlobSpec] = {}
        for suf, spec in sorted(self.blobs.items()):
            if not isinstance(spec, PackedBlobSpec):
                raise _cert_err(
                    f"TensorCertEntry.blobs[{suf!r}] must be a PackedBlobSpec, "
                    f"got {type(spec).__name__}",
                    path="blobs",
                )
            clean_blobs[suf] = spec
        want_keys = expected_packed_keys(fmt)
        if set(clean_blobs) != want_keys:
            raise _cert_err(
                f"TensorCertEntry.blobs has keys {sorted(clean_blobs)}, {fmt.kind!r} packs "
                f"{sorted(want_keys)}",
                path="blobs",
            )
        want_specs = expected_packed_specs(fmt, TensorSpec(self.shape, td))
        for suf, blob_spec in clean_blobs.items():
            want_dt, want_sh = want_specs[suf]
            if (blob_spec.dtype, blob_spec.shape) != (want_dt, want_sh):
                raise _cert_err(
                    f"TensorCertEntry.blobs[{suf!r}] is {blob_spec.dtype}{blob_spec.shape}, "
                    f"{fmt.kind!r} on {self.dtype}{self.shape} expects {want_dt}{want_sh}",
                    path="blobs",
                )
        blob_total = sum(s.nbytes for s in clean_blobs.values())
        if blob_total != pb:
            raise _cert_err(
                f"TensorCertEntry.blobs hold {blob_total} bytes, packed_bytes says {pb}",
                path="blobs",
            )
        if type(self.overlay_values) is not tuple:
            raise _cert_err("TensorCertEntry.overlay_values must be a tuple", path="overlays")
        for ov in self.overlay_values:
            if not isinstance(ov, PackedBlobSpec):
                raise _cert_err(
                    "TensorCertEntry.overlay_values must hold PackedBlobSpec items",
                    path="overlays",
                )
        if self.overlay_values and isinstance(fmt, (AliasOf, Drop)):
            raise _cert_err(
                f"TensorCertEntry: {fmt.kind!r} tensors cannot carry overlays", path="overlays"
            )
        if not self.overlay_values:
            if self.overlays_digest is not None:
                raise _cert_err(
                    "TensorCertEntry.overlays_digest must be None when overlay_values is empty",
                    path="overlays_digest",
                )
        else:
            _check_hex64(self.overlays_digest, "TensorCertEntry.overlays_digest", strict_json=False)
        object.__setattr__(self, "blobs", MappingProxyType(clean_blobs))

    def to_json(self) -> dict[str, Any]:
        return {
            "format": self.format.to_json(),
            "error": self.error.to_json(),
            "recipe_digest": self.recipe_digest,
            "aliases_target": self.aliases_target,
            "packed_bytes": self.packed_bytes,
            "blobs": {k: v.to_json() for k, v in self.blobs.items()},
            "numel": self.numel,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "overlay_values": [v.to_json() for v in self.overlay_values],
            "overlays_digest": self.overlays_digest,
        }

    @classmethod
    def from_json(cls, d: object) -> TensorCertEntry:
        """Strict inverse of :meth:`to_json`; raises :class:`CanonicalFormError`."""
        if type(d) is not dict or set(d) != _TENSOR_ENTRY_KEYS:
            raise CanonicalFormError(
                f"TensorCertEntry JSON requires exact keys {sorted(_TENSOR_ENTRY_KEYS)}, "
                f"got {d!r:.200}",
                code="compress.certificate",
            )
        fmt = format_from_json(d["format"])
        err = ExactError.from_json(d["error"])
        rd = _check_hex64(d["recipe_digest"], "TensorCertEntry.recipe_digest", strict_json=True)
        at = d["aliases_target"]
        if at is not None:
            _check_utf8_str(at, "TensorCertEntry.aliases_target", nonempty=True, strict_json=True)
        pb = _check_nonneg_int(d["packed_bytes"], "TensorCertEntry.packed_bytes", strict_json=True)
        raw_blobs = d["blobs"]
        if type(raw_blobs) is not dict:
            raise CanonicalFormError(
                "TensorCertEntry.blobs must be a JSON object", code="compress.certificate"
            )
        blobs = {
            _check_utf8_str(k, "TensorCertEntry.blobs key", nonempty=True, strict_json=True): (
                PackedBlobSpec.from_json(v)
            )
            for k, v in raw_blobs.items()
        }
        numel = _check_nonneg_int(d["numel"], "TensorCertEntry.numel", strict_json=True)
        raw_shape = d["shape"]
        if type(raw_shape) is not list or len(raw_shape) > MAX_RANK:
            raise CanonicalFormError(
                f"TensorCertEntry.shape must be a list of at most {MAX_RANK} ints",
                code="compress.certificate",
            )
        shape = tuple(
            _check_nonneg_int(dim, "TensorCertEntry.shape", strict_json=True) for dim in raw_shape
        )
        dt = d["dtype"]
        if type(dt) is not str:
            raise CanonicalFormError(
                f"TensorCertEntry.dtype must be a string, got {dt!r}",
                code="compress.certificate",
            )
        raw_ov = d["overlay_values"]
        if type(raw_ov) is not list:
            raise CanonicalFormError(
                "TensorCertEntry.overlay_values must be a JSON list", code="compress.certificate"
            )
        ovs = tuple(PackedBlobSpec.from_json(v) for v in raw_ov)
        od = d["overlays_digest"]
        if od is not None:
            _check_hex64(od, "TensorCertEntry.overlays_digest", strict_json=True)
        try:
            return cls(
                format=fmt,
                error=err,
                recipe_digest=rd,
                aliases_target=at,
                packed_bytes=pb,
                blobs=blobs,
                numel=numel,
                shape=shape,
                dtype=dt,
                overlay_values=ovs,
                overlays_digest=od,
            )
        except CertificateError as exc:
            raise CanonicalFormError(str(exc), code="compress.certificate") from None


@dataclass(frozen=True, slots=True)
class ModuleErrorSummary:
    """Aggregate relative Frobenius error statistics for one module prefix."""

    module_prefix: str
    tensor_count: int
    param_count: int
    mean_rel_fro: float
    median_rel_fro: float
    p95_rel_fro: float
    max_rel_fro: float

    def __post_init__(self) -> None:
        _check_utf8_str(
            self.module_prefix,
            "ModuleErrorSummary.module_prefix",
            nonempty=False,
            strict_json=False,
        )
        _check_pos_int(self.tensor_count, "ModuleErrorSummary.tensor_count", strict_json=False)
        _check_nonneg_int(self.param_count, "ModuleErrorSummary.param_count", strict_json=False)
        mean_v = _check_nonneg_float(
            self.mean_rel_fro, "ModuleErrorSummary.mean_rel_fro", strict_json=False
        )
        med_v = _check_nonneg_float(
            self.median_rel_fro, "ModuleErrorSummary.median_rel_fro", strict_json=False
        )
        p95_v = _check_nonneg_float(
            self.p95_rel_fro, "ModuleErrorSummary.p95_rel_fro", strict_json=False
        )
        max_v = _check_nonneg_float(
            self.max_rel_fro, "ModuleErrorSummary.max_rel_fro", strict_json=False
        )
        if med_v > p95_v or p95_v > max_v:
            raise _cert_err(
                f"ModuleErrorSummary({self.module_prefix!r}) quantile ordering violated: "
                f"median={med_v}, p95={p95_v}, max={max_v}",
                path=self.module_prefix,
            )
        if mean_v > max_v and not math.isclose(mean_v, max_v, rel_tol=1e-12, abs_tol=0.0):
            raise _cert_err(
                f"ModuleErrorSummary({self.module_prefix!r}) mean_rel_fro ({mean_v}) "
                f"exceeds max_rel_fro ({max_v})",
                path=self.module_prefix,
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "module_prefix": self.module_prefix,
            "tensor_count": self.tensor_count,
            "param_count": self.param_count,
            "mean_rel_fro": self.mean_rel_fro,
            "median_rel_fro": self.median_rel_fro,
            "p95_rel_fro": self.p95_rel_fro,
            "max_rel_fro": self.max_rel_fro,
        }

    @classmethod
    def from_json(cls, d: object) -> ModuleErrorSummary:
        """Strict inverse of :meth:`to_json`; raises :class:`CanonicalFormError`."""
        if type(d) is not dict or set(d) != _MODULE_SUMMARY_KEYS:
            raise CanonicalFormError(
                f"ModuleErrorSummary JSON requires exact keys {sorted(_MODULE_SUMMARY_KEYS)}, "
                f"got {d!r:.200}",
                code="compress.certificate",
            )
        mp = _check_utf8_str(
            d["module_prefix"], "ModuleErrorSummary.module_prefix", nonempty=False, strict_json=True
        )
        tc = _check_pos_int(d["tensor_count"], "ModuleErrorSummary.tensor_count", strict_json=True)
        pc = _check_nonneg_int(d["param_count"], "ModuleErrorSummary.param_count", strict_json=True)
        mean_v = _check_nonneg_float(
            d["mean_rel_fro"], "ModuleErrorSummary.mean_rel_fro", strict_json=True
        )
        med_v = _check_nonneg_float(
            d["median_rel_fro"], "ModuleErrorSummary.median_rel_fro", strict_json=True
        )
        p95_v = _check_nonneg_float(
            d["p95_rel_fro"], "ModuleErrorSummary.p95_rel_fro", strict_json=True
        )
        max_v = _check_nonneg_float(
            d["max_rel_fro"], "ModuleErrorSummary.max_rel_fro", strict_json=True
        )
        try:
            return cls(
                module_prefix=mp,
                tensor_count=tc,
                param_count=pc,
                mean_rel_fro=mean_v,
                median_rel_fro=med_v,
                p95_rel_fro=p95_v,
                max_rel_fro=max_v,
            )
        except CertificateError as exc:
            raise CanonicalFormError(str(exc), code="compress.certificate") from None


@dataclass(frozen=True, slots=True)
class PartitionCertificate:
    """Weight-only partition certificate for a :class:`CompressionPlan` (Amendment D).

    Every donor parameter belongs to exactly one class in :attr:`classes` (including
    ``"alias"`` for deduplicated tensors and ``"excluded"`` for explicitly excluded roots),
    so ``sum(params for _, params in classes.values()) == accounted_params == donor_total_params``
    holds as an exact integer identity and :attr:`unaccounted` is empty.

    Amendment D fields:
    * :attr:`theorem_links`: optional identifiers linking weight bounds to formal theorems.
    * :attr:`runtime_effective`: ``True`` only after bit-for-bit runtime verification passes.
    """

    sources: tuple[str, ...]
    excluded_roots: Mapping[str, str]
    classes: Mapping[str, tuple[int, int]]
    per_tensor: Mapping[str, TensorCertEntry]
    per_module: Mapping[str, ModuleErrorSummary]
    donor_total_params: int
    accounted_params: int
    partition_exact: bool
    unaccounted: tuple[str, ...]
    theorem_links: tuple[str, ...] = ()
    runtime_effective: bool = False

    def __post_init__(self) -> None:
        if type(self.sources) is not tuple or not self.sources:
            raise _cert_err(
                "PartitionCertificate.sources must be a non-empty tuple of 64-hex digests",
                path="sources",
            )
        for s in self.sources:
            _check_hex64(s, "PartitionCertificate.sources", strict_json=False)
        if list(self.sources) != sorted(set(self.sources)):
            raise _cert_err(
                "PartitionCertificate.sources must be sorted and unique",
                path="sources",
            )

        if not isinstance(self.excluded_roots, Mapping):
            raise _cert_err(
                f"PartitionCertificate.excluded_roots must be a mapping, "
                f"got {type(self.excluded_roots).__name__}",
                path="excluded_roots",
            )
        clean_ex: dict[str, str] = {}
        for k, v in sorted(self.excluded_roots.items()):
            kk = _check_utf8_str(
                k, "PartitionCertificate.excluded_roots key", nonempty=False, strict_json=False
            )
            vv = _check_utf8_str(
                v, f"PartitionCertificate.excluded_roots[{kk!r}]", nonempty=True, strict_json=False
            )
            clean_ex[kk] = vv

        if not isinstance(self.classes, Mapping):
            raise _cert_err(
                f"PartitionCertificate.classes must be a mapping, "
                f"got {type(self.classes).__name__}",
                path="classes",
            )
        clean_classes: dict[str, tuple[int, int]] = {}
        for k, pair in sorted(self.classes.items()):
            if type(k) is not str or k not in _CLASS_NAMES:
                raise _cert_err(
                    f"PartitionCertificate.classes has unknown class {k!r}; "
                    f"expected one of {sorted(_CLASS_NAMES)}",
                    path="classes",
                )
            if type(pair) is not tuple or len(pair) != 2:
                raise _cert_err(
                    f"PartitionCertificate.classes[{k!r}] must be (tensor_count, param_count)",
                    path=f"classes[{k!r}]",
                )
            tc = _check_pos_int(pair[0], f"classes[{k!r}][0]", strict_json=False)
            pc = _check_nonneg_int(pair[1], f"classes[{k!r}][1]", strict_json=False)
            clean_classes[k] = (tc, pc)
        if ("excluded" in clean_classes) != bool(clean_ex):
            if "excluded" in clean_classes:
                raise _cert_err(
                    "PartitionCertificate.classes has 'excluded' entries without excluded_roots",
                    path="excluded_roots",
                )
            raise _cert_err(
                "PartitionCertificate.excluded_roots is non-empty without an 'excluded' class",
                path="excluded_roots",
            )

        if not isinstance(self.per_tensor, Mapping):
            raise _cert_err(
                f"PartitionCertificate.per_tensor must be a mapping, "
                f"got {type(self.per_tensor).__name__}",
                path="per_tensor",
            )
        clean_pt: dict[str, TensorCertEntry] = {}
        for name, entry in sorted(self.per_tensor.items()):
            nm = _check_utf8_str(name, "per_tensor key", nonempty=False, strict_json=False)
            if not isinstance(entry, TensorCertEntry):
                raise _cert_err(
                    f"per_tensor[{nm!r}] must be a TensorCertEntry, got {type(entry).__name__}",
                    path=f"per_tensor[{nm!r}]",
                )
            clean_pt[nm] = entry

        if not isinstance(self.per_module, Mapping):
            raise _cert_err(
                f"PartitionCertificate.per_module must be a mapping, "
                f"got {type(self.per_module).__name__}",
                path="per_module",
            )
        clean_pm: dict[str, ModuleErrorSummary] = {}
        for pref, summary in sorted(self.per_module.items()):
            pf = _check_utf8_str(pref, "per_module key", nonempty=False, strict_json=False)
            if not isinstance(summary, ModuleErrorSummary):
                raise _cert_err(
                    f"per_module[{pf!r}] must be a ModuleErrorSummary, "
                    f"got {type(summary).__name__}",
                    path=f"per_module[{pf!r}]",
                )
            if summary.module_prefix != pf:
                raise _cert_err(
                    f"per_module[{pf!r}].module_prefix ({summary.module_prefix!r}) "
                    "disagrees with key",
                    path=f"per_module[{pf!r}]",
                )
            clean_pm[pf] = summary

        total_p = _check_nonneg_int(
            self.donor_total_params, "PartitionCertificate.donor_total_params", strict_json=False
        )
        acc_p = _check_nonneg_int(
            self.accounted_params, "PartitionCertificate.accounted_params", strict_json=False
        )
        if type(self.partition_exact) is not bool:
            raise _cert_err(
                f"PartitionCertificate.partition_exact must be a bool, "
                f"got {self.partition_exact!r}",
                path="partition_exact",
            )
        if type(self.unaccounted) is not tuple:
            raise _cert_err(
                f"PartitionCertificate.unaccounted must be a tuple, "
                f"got {type(self.unaccounted).__name__}",
                path="unaccounted",
            )
        if len(self.unaccounted) != 0:
            raise _cert_err(
                f"PartitionCertificate.unaccounted must be empty, "
                f"got {len(self.unaccounted)} item(s)",
                path="unaccounted",
            )

        class_params_sum = sum(pc for _, pc in clean_classes.values())
        if acc_p != class_params_sum:
            raise _cert_err(
                f"PartitionCertificate.accounted_params ({acc_p}) does not equal "
                f"sum of class params ({class_params_sum})",
                path="accounted_params",
            )
        expected_exact = total_p == acc_p and len(self.unaccounted) == 0
        if self.partition_exact != expected_exact:
            raise _cert_err(
                f"PartitionCertificate.partition_exact is {self.partition_exact!r}, "
                f"but donor_total_params={total_p} vs accounted_params={acc_p}",
                path="partition_exact",
            )
        if not self.partition_exact:
            raise _cert_err(
                f"PartitionCertificate partition identity failed: "
                f"donor_total_params={total_p} != accounted_params={acc_p}",
                path="partition_exact",
            )

        # Verify per_tensor counts match non-excluded classes.
        non_ex_counts: dict[str, list[int]] = {}
        for entry in clean_pt.values():
            cname = _class_name_for(entry.format)
            acc = non_ex_counts.get(cname)
            if acc is None:
                non_ex_counts[cname] = [1, entry.numel]
            else:
                acc[0] += 1
                acc[1] += entry.numel
        expected_non_ex = {k: (v[0], v[1]) for k, v in sorted(non_ex_counts.items())}
        actual_non_ex = {k: v for k, v in clean_classes.items() if k != "excluded"}
        if actual_non_ex != expected_non_ex:
            raise _cert_err(
                f"PartitionCertificate.classes {actual_non_ex} disagrees with "
                f"per_tensor aggregation {expected_non_ex}",
                path="classes",
            )
        for nm, entry in clean_pt.items():
            if isinstance(entry.format, AliasOf):
                canon, canon_entry = _resolve_alias_entry(nm, clean_pt)
                if (canon_entry.shape, canon_entry.dtype) != (entry.shape, entry.dtype):
                    raise _cert_err(
                        f"per_tensor[{nm!r}] aliases {canon!r} of a different shape or dtype",
                        path=f"per_tensor[{nm!r}]",
                    )
                if entry.error != canon_entry.error:
                    raise _cert_err(
                        f"per_tensor[{nm!r}] must carry the error of its canonical tensor "
                        f"{canon!r} (an alias reads the canonical's reconstruction)",
                        path=f"per_tensor[{nm!r}]",
                    )

        expected_pm = _module_summaries(clean_pt)
        if clean_pm != expected_pm:
            raise _cert_err(
                "PartitionCertificate.per_module disagrees with per_tensor error aggregation",
                path="per_module",
            )

        if type(self.theorem_links) is not tuple:
            raise _cert_err(
                f"PartitionCertificate.theorem_links must be a tuple of strings, "
                f"got {type(self.theorem_links).__name__}",
                path="theorem_links",
            )
        seen_links: set[str] = set()
        for link in self.theorem_links:
            ln = _check_utf8_str(
                link, "PartitionCertificate.theorem_links", nonempty=True, strict_json=False
            )
            if ln in seen_links:
                raise _cert_err(
                    f"PartitionCertificate.theorem_links contains duplicate {ln!r}",
                    path="theorem_links",
                )
            seen_links.add(ln)
        if type(self.runtime_effective) is not bool:
            raise _cert_err(
                f"PartitionCertificate.runtime_effective must be a bool, "
                f"got {self.runtime_effective!r}",
                path="runtime_effective",
            )

        object.__setattr__(self, "excluded_roots", MappingProxyType(clean_ex))
        object.__setattr__(self, "classes", MappingProxyType(clean_classes))
        object.__setattr__(self, "per_tensor", MappingProxyType(clean_pt))
        object.__setattr__(self, "per_module", MappingProxyType(clean_pm))

    @property
    def active_tensors(self) -> tuple[str, ...]:
        """Sorted names of non-dropped tensors in :attr:`per_tensor`."""
        return tuple(
            name for name, entry in self.per_tensor.items() if not isinstance(entry.format, Drop)
        )

    @property
    def dropped_tensors(self) -> tuple[str, ...]:
        """Sorted names of ``Drop`` tensors in :attr:`per_tensor`."""
        return tuple(
            name for name, entry in self.per_tensor.items() if isinstance(entry.format, Drop)
        )

    def to_json(self) -> dict[str, Any]:
        """Serialize to canonical-JSON-compatible dict."""
        return {
            "format": CERT_FORMAT,
            "sources": list(self.sources),
            "excluded_roots": dict(self.excluded_roots),
            "classes": {k: [v[0], v[1]] for k, v in self.classes.items()},
            "per_tensor": {k: v.to_json() for k, v in self.per_tensor.items()},
            "per_module": {k: v.to_json() for k, v in self.per_module.items()},
            "donor_total_params": self.donor_total_params,
            "accounted_params": self.accounted_params,
            "partition_exact": self.partition_exact,
            "unaccounted": list(self.unaccounted),
            "theorem_links": list(self.theorem_links),
            "runtime_effective": self.runtime_effective,
        }

    @classmethod
    def from_json(cls, d: object) -> PartitionCertificate:
        """Strict inverse of :meth:`to_json`; raises :class:`CanonicalFormError`."""
        if type(d) is not dict or set(d) != _CERT_KEYS:
            raise CanonicalFormError(
                f"PartitionCertificate JSON requires exact keys {sorted(_CERT_KEYS)}, "
                f"got {d!r:.200}",
                code="compress.certificate",
            )
        if type(d["format"]) is not str or d["format"] != CERT_FORMAT:
            raise CanonicalFormError(
                f"PartitionCertificate.format must be {CERT_FORMAT!r}, got {d['format']!r}",
                code="compress.certificate",
            )
        raw_sources = d["sources"]
        if type(raw_sources) is not list or not raw_sources:
            raise CanonicalFormError(
                "PartitionCertificate.sources must be a non-empty list of 64-hex digests",
                code="compress.certificate",
            )
        sources = tuple(
            _check_hex64(s, "PartitionCertificate.sources", strict_json=True) for s in raw_sources
        )
        raw_ex = d["excluded_roots"]
        if type(raw_ex) is not dict:
            raise CanonicalFormError(
                "PartitionCertificate.excluded_roots must be a JSON object",
                code="compress.certificate",
            )
        excluded_roots: dict[str, str] = {}
        for k, v in raw_ex.items():
            kk = _check_utf8_str(k, "excluded_roots key", nonempty=False, strict_json=True)
            vv = _check_utf8_str(v, f"excluded_roots[{kk!r}]", nonempty=True, strict_json=True)
            excluded_roots[kk] = vv

        raw_classes = d["classes"]
        if type(raw_classes) is not dict:
            raise CanonicalFormError(
                "PartitionCertificate.classes must be a JSON object",
                code="compress.certificate",
            )
        classes: dict[str, tuple[int, int]] = {}
        for k, pair in raw_classes.items():
            if type(k) is not str or k not in _CLASS_NAMES:
                raise CanonicalFormError(
                    f"PartitionCertificate.classes has unknown class {k!r}",
                    code="compress.certificate",
                )
            if type(pair) is not list or len(pair) != 2:
                raise CanonicalFormError(
                    f"PartitionCertificate.classes[{k!r}] must be a 2-element list",
                    code="compress.certificate",
                )
            tc = _check_pos_int(pair[0], f"classes[{k!r}][0]", strict_json=True)
            pc = _check_nonneg_int(pair[1], f"classes[{k!r}][1]", strict_json=True)
            classes[k] = (tc, pc)

        raw_pt = d["per_tensor"]
        if type(raw_pt) is not dict:
            raise CanonicalFormError(
                "PartitionCertificate.per_tensor must be a JSON object",
                code="compress.certificate",
            )
        per_tensor: dict[str, TensorCertEntry] = {}
        for name, entry in raw_pt.items():
            nm = _check_utf8_str(name, "per_tensor key", nonempty=False, strict_json=True)
            per_tensor[nm] = TensorCertEntry.from_json(entry)

        raw_pm = d["per_module"]
        if type(raw_pm) is not dict:
            raise CanonicalFormError(
                "PartitionCertificate.per_module must be a JSON object",
                code="compress.certificate",
            )
        per_module: dict[str, ModuleErrorSummary] = {}
        for pref, summary in raw_pm.items():
            pf = _check_utf8_str(pref, "per_module key", nonempty=False, strict_json=True)
            per_module[pf] = ModuleErrorSummary.from_json(summary)

        total_p = _check_nonneg_int(
            d["donor_total_params"], "PartitionCertificate.donor_total_params", strict_json=True
        )
        acc_p = _check_nonneg_int(
            d["accounted_params"], "PartitionCertificate.accounted_params", strict_json=True
        )
        pe = d["partition_exact"]
        if type(pe) is not bool:
            raise CanonicalFormError(
                f"PartitionCertificate.partition_exact must be a bool, got {pe!r}",
                code="compress.certificate",
            )
        raw_unacc = d["unaccounted"]
        if type(raw_unacc) is not list:
            raise CanonicalFormError(
                "PartitionCertificate.unaccounted must be a JSON list",
                code="compress.certificate",
            )
        unacc = tuple(
            _check_utf8_str(x, "PartitionCertificate.unaccounted", nonempty=True, strict_json=True)
            for x in raw_unacc
        )
        raw_links = d["theorem_links"]
        if type(raw_links) is not list:
            raise CanonicalFormError(
                "PartitionCertificate.theorem_links must be a JSON list",
                code="compress.certificate",
            )
        links = tuple(
            _check_utf8_str(
                x, "PartitionCertificate.theorem_links", nonempty=True, strict_json=True
            )
            for x in raw_links
        )
        re_flag = d["runtime_effective"]
        if type(re_flag) is not bool:
            raise CanonicalFormError(
                f"PartitionCertificate.runtime_effective must be a bool, got {re_flag!r}",
                code="compress.certificate",
            )

        try:
            cert = cls(
                sources=sources,
                excluded_roots=excluded_roots,
                classes=classes,
                per_tensor=per_tensor,
                per_module=per_module,
                donor_total_params=total_p,
                accounted_params=acc_p,
                partition_exact=pe,
                unaccounted=unacc,
                theorem_links=links,
                runtime_effective=re_flag,
            )
        except CertificateError as exc:
            raise CanonicalFormError(str(exc), code="compress.certificate") from None
        if canonical_dumps(cert.to_json()) != canonical_dumps(d):
            raise CanonicalFormError(
                "PartitionCertificate JSON is not in canonical form",
                code="compress.certificate",
            )
        return cert

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical JSON of this certificate."""
        return canonical_digest(self.to_json())


# --------------------------------------------------------------------------------------
# certify()


def _recipe_digest_for(
    *,
    plan: CompressionPlan,
    name: str,
    spec: TensorSpec,
    w_digest: str,
    fmt: TensorFormat,
    packed: PackedTensors,
    why: str,
    overlays: tuple[Overlay, ...],
) -> str:
    """Compute the deterministic canonical digest of the recipe describing ``name``."""
    donor = plan.donor
    if isinstance(fmt, (Drop, AliasOf)):
        return canonical_digest(
            {
                "format": "arah-compress-meta-v1",
                "donor": donor.digest,
                "name": name,
                "spec": spec.to_json(),
                "tensor_format": fmt.to_json(),
                "why": why,
            }
        )
    if isinstance(fmt, LowRank):
        u_imp = imported(packed._borrow("u"), source=f"donor:{donor.digest[:12]}/{name}:low_rank:u")
        v_imp = imported(packed._borrow("v"), source=f"donor:{donor.digest[:12]}/{name}:low_rank:v")
        base_lr = LowRankConstruction(u=u_imp, v=v_imp, compute_dtype=fmt.compute_dtype)
        rec = Recipe(spec=spec, base=base_lr, why=why, author=UNSPECIFIED_AUTHOR, overlays=overlays)
        return rec.json_digest()

    lazy_src = ImportedLazy(
        donor_digest=donor.digest,
        name=name,
        region=None,
        tensor_digest=w_digest,
        spec=spec,
        donor=donor,
    )
    if isinstance(fmt, Keep) and not spec.dtype.is_floating_point:
        rec = Recipe(
            spec=spec, base=lazy_src, why=why, author=UNSPECIFIED_AUTHOR, overlays=overlays
        )
        return rec.json_digest()
    assert isinstance(fmt, (Keep, Cast, Int8Channel, Int8Group, Int4Group))
    rec = Recipe(
        spec=spec,
        base=QuantRTN(src=lazy_src, scheme=fmt),
        why=why,
        author=UNSPECIFIED_AUTHOR,
        overlays=overlays,
    )
    return rec.json_digest()


def _overlay_blocks(
    overlays: tuple[Overlay, ...], shape: tuple[int, ...], donor_dtype: torch.dtype
) -> list[torch.Tensor]:
    """Evaluate every overlay construction once, as the blocks a compiled artifact stores
    (:func:`overlay_stored_value`). Callers hold an :func:`~arah._fpenv.exact_fp` guard.

    Refuses any non-finite value (NaN or +/-inf) in each individual overlay block before it
    can be overwritten by a later ``set`` overlay or persisted into ``weights.safetensors``.
    """
    blocks: list[torch.Tensor] = []
    for idx, ov in enumerate(overlays):
        raw = ov.construction.evaluate(ov.region.shape(shape))
        _refuse_nonfinite_tensor(raw, f"overlay[{idx}]")
        stored = overlay_stored_value(raw, donor_dtype)
        _refuse_nonfinite_tensor(stored, f"overlay[{idx}]")
        blocks.append(stored)
    return blocks


def overlay_values(plan: CompressionPlan, name: str) -> list[torch.Tensor]:
    """The stored overlay blocks of ``name`` under ``plan``, bit-identical to the ones
    :func:`certify` bound into ``TensorCertEntry.overlay_values``."""
    info = plan.donor.info(name)
    ovs = plan.overlays_for(name)
    user_code = any(ov.construction.contains_user_code for ov in ovs)
    with exact_fp(user_code=user_code):
        try:
            return _overlay_blocks(ovs, info.shape, info.dtype)
        except BaseException as exc:
            _clear_exc_frames(exc)
            raise


def _apply_overlays_f64(
    base_val: torch.Tensor,
    overlays: tuple[Overlay, ...],
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    """Apply ``overlays`` with their evaluated ``blocks`` in float64 to a copy of
    ``base_val`` (the order and semantics of ``Recipe._materialize``)."""
    buf = base_val.to(torch.float64, copy=True, memory_format=torch.contiguous_format)
    for ov, block in zip(overlays, blocks, strict=True):
        idx = ov.region.apply(buf)
        val = block.to(torch.float64)
        if ov.op == "set":
            buf[idx] = val
        elif ov.op == "add":
            buf[idx] = buf[idx] + val
        else:
            buf[idx] = buf[idx] * val
    return buf


def _exact_error_with_overlays(
    *,
    donor_view: torch.Tensor,
    fmt: TensorFormat,
    approx_overlaid: torch.Tensor,
) -> ExactError:
    """Exact :class:`ExactError` of an overlaid float approximation against ``donor_view``."""
    donor_cpu = donor_view.detach().to("cpu").resolve_conj().resolve_neg()
    _refuse_nonfinite_tensor(donor_cpu, "certify (donor)")
    _refuse_nonfinite_tensor(approx_overlaid, "certify (overlaid approximation)")
    norms = exact_diff_norms(donor_cpu, approx_overlaid)
    ref_fro_sq = exact_sum_sq(donor_cpu)
    return ExactError(
        norms=norms,
        rel_fro=_rel_fro_enclosure(norms.fro_sq, ref_fro_sq),
        numel=donor_cpu.numel(),
        method_class=fmt.method_class,
        compute_dtype=fmt.compute_dtype,
    )


def _exact_error_with_overlays_split(
    *,
    donor_view: torch.Tensor,
    fmt: TensorFormat,
    hi: torch.Tensor,
    lo: torch.Tensor,
) -> ExactError:
    """Exact :class:`ExactError` of an overlaid ``(hi, lo)`` split approximation against
    ``donor_view`` (preserving exact split precision on untouched coordinates)."""
    donor_cpu = donor_view.detach().to("cpu").resolve_conj().resolve_neg()
    _refuse_nonfinite_tensor(donor_cpu, "certify (donor)")
    _refuse_nonfinite_tensor(hi, "certify (overlaid approximation)")
    _refuse_nonfinite_tensor(lo, "certify (overlaid split residual)")
    norms = _exact_diff_norms_split(donor_cpu, hi, lo)
    ref_fro_sq = exact_sum_sq(donor_cpu)
    return ExactError(
        norms=norms,
        rel_fro=_rel_fro_enclosure(norms.fro_sq, ref_fro_sq),
        numel=donor_cpu.numel(),
        method_class=fmt.method_class,
        compute_dtype=fmt.compute_dtype,
    )


def _exact_diff_norms_bf16_lowrank_overlaid(
    ref: torch.Tensor,
    u_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    overlaid: torch.Tensor,
    overlaid_vals: torch.Tensor,
) -> ExactNorms:
    """Exact norms of an overlaid bfloat16 ``LowRank(compute_dtype=None)`` approximation,
    preserving the exact Shewchuk expansion ``U @ V`` on every untouched coordinate."""
    m, n = ref.shape
    if m == 0 or n == 0:
        return ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO)
    _refuse_nonfinite_tensor(u_bf16, "certify (u)")
    _refuse_nonfinite_tensor(v_bf16, "certify (v)")
    r64 = ref.to(torch.float64)
    u64 = u_bf16.to(torch.float64)
    v64 = v_bf16.to(torch.float64)
    device = torch.device("cpu")
    fro_acc = _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP, device)
    fro_extra = [_ZERO]
    max_abs_ref = [_ZERO]
    hold_cols = n <= GROUP_LIMIT
    col_acc = _Accumulator(n, _SINGLE_POSITIONS, _SINGLE_EXP, device) if hold_cols else None
    col_extra: dict[int, Dyadic] = {}
    max_row = _ZERO
    max_col = _ZERO
    tile = _BF16_MATMUL_TILE

    def _tile_exp(i0: int, i1: int, j0: int, j1: int) -> list[torch.Tensor]:
        exp = _matmul_exact_bf16_tile(u64[i0:i1], v64[:, j0:j1])
        ov_tile = overlaid[i0:i1, j0:j1]
        if bool(ov_tile.any()):
            exp = [layer.masked_fill(ov_tile, 0.0) for layer in exp[:-1]] + [
                torch.where(ov_tile, overlaid_vals[i0:i1, j0:j1], exp[-1])
            ]
        exp.append(-r64[i0:i1, j0:j1])
        return exp

    with exact_fp(user_code=False):
        r_block = min(GROUP_LIMIT, m)
        for rb0 in range(0, m, r_block):
            rb1 = min(m, rb0 + r_block)
            row_acc = _Accumulator(rb1 - rb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
            row_extra: dict[int, Dyadic] = {}
            for i0 in range(rb0, rb1, tile):
                i1 = min(rb1, i0 + tile)
                for j0 in range(0, n, tile):
                    j1 = min(n, j0 + tile)
                    _accumulate_expansion_tile(
                        _tile_exp(i0, i1, j0, j1),
                        i0 - rb0,
                        j0,
                        row_acc,
                        col_acc,
                        fro_acc,
                        row_extra,
                        col_extra,
                        fro_extra,
                        max_abs_ref,
                        track_fro_and_max=True,
                    )
            for idx, val in enumerate(row_acc.results()):
                total = val + row_extra.get(idx, _ZERO)
                if total > max_row:
                    max_row = total

        if col_acc is not None:
            for idx, val in enumerate(col_acc.results()):
                total = val + col_extra.get(idx, _ZERO)
                if total > max_col:
                    max_col = total
        else:
            for cb0 in range(0, n, GROUP_LIMIT):
                cb1 = min(n, cb0 + GROUP_LIMIT)
                c_acc = _Accumulator(cb1 - cb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
                c_extra: dict[int, Dyadic] = {}
                for i0 in range(0, m, tile):
                    i1 = min(m, i0 + tile)
                    for j0 in range(cb0, cb1, tile):
                        j1 = min(cb1, j0 + tile)
                        _accumulate_expansion_tile(
                            _tile_exp(i0, i1, j0, j1),
                            0,
                            j0 - cb0,
                            None,
                            c_acc,
                            None,
                            {},
                            c_extra,
                            fro_extra,
                            max_abs_ref,
                            track_fro_and_max=False,
                        )
                for idx, val in enumerate(c_acc.results()):
                    total = val + c_extra.get(idx, _ZERO)
                    if total > max_col:
                        max_col = total

    fro_sq = fro_acc.results()[0] + fro_extra[0]
    return ExactNorms.from_norms(fro_sq, max_abs_ref[0], max_col, max_row)


def _exact_error_with_overlays_bf16_lr(
    *,
    donor_view: torch.Tensor,
    fmt: LowRank,
    u_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    overlaid: torch.Tensor,
    overlaid_vals: torch.Tensor,
) -> ExactError:
    """Exact :class:`ExactError` for an overlaid bfloat16 ``LowRank(compute_dtype=None)``."""
    donor_cpu = donor_view.detach().to("cpu").resolve_conj().resolve_neg()
    _refuse_nonfinite_tensor(donor_cpu, "certify (donor)")
    _refuse_nonfinite_tensor(overlaid_vals, "certify (overlaid approximation)")
    norms = _exact_diff_norms_bf16_lowrank_overlaid(
        donor_cpu, u_bf16, v_bf16, overlaid, overlaid_vals
    )
    ref_fro_sq = exact_sum_sq(donor_cpu)
    return ExactError(
        norms=norms,
        rel_fro=_rel_fro_enclosure(norms.fro_sq, ref_fro_sq),
        numel=donor_cpu.numel(),
        method_class=fmt.method_class,
        compute_dtype=fmt.compute_dtype,
    )


def _raise_unaccounted(items: list[str]) -> None:
    ordered = tuple(sorted(set(items)))
    if not ordered:
        return
    total = len(ordered)
    sample = list(ordered[:UNACCOUNTED_SAMPLE_LIMIT])
    more = total - len(sample)
    suffix = f" (+{more} more)" if more > 0 else ""
    raise _cert_err(
        f"cannot certify plan: {total} unaccounted donor item(s) "
        f"(first {len(sample)}: {sample}{suffix})",
        path="unaccounted",
        hint="assign every active tensor, exclude unwanted roots with reasons, "
        "or convert/resolve opaque donor storages",
    )


def _check_alias_graph(plan: CompressionPlan, assignments: Mapping[str, TensorFormat]) -> None:
    """Refuse overlays on Drop/AliasOf/non-float tensors and any alias chain that cycles,
    leaves the active partition, or ends at a dropped tensor; then confirm each alias's
    donor bytes really equal its target's (never trusting names)."""
    donor = plan.donor
    active_set = frozenset(plan.active_names)
    for name in plan.active_names:
        fmt = assignments[name]
        ovs = plan.overlays_for(name)
        if ovs and isinstance(fmt, (Drop, AliasOf)):
            raise _cert_err(
                f"tensor {name!r} is assigned {fmt.kind!r} but has {len(ovs)} overlay(s)",
                path=name,
            )
        if ovs and not donor.info(name).dtype.is_floating_point:
            raise _cert_err(
                f"tensor {name!r} is not floating point; overlays apply to float tensors only",
                path=name,
            )
        if not isinstance(fmt, AliasOf):
            continue
        visited: set[str] = {name}
        cur = fmt.name
        while True:
            if cur in visited:
                raise _cert_err(f"circular AliasOf chain involving {name!r} -> {cur!r}", path=name)
            if cur not in active_set:
                raise _cert_err(
                    f"AliasOf({fmt.name!r}) for {name!r} targets missing or excluded tensor "
                    f"{cur!r}",
                    path=name,
                )
            visited.add(cur)
            target_fmt = assignments[cur]
            if isinstance(target_fmt, Drop):
                raise _cert_err(
                    f"AliasOf({fmt.name!r}) for {name!r} points to dropped tensor {cur!r}",
                    path=name,
                )
            if not isinstance(target_fmt, AliasOf):
                break
            cur = target_fmt.name
        if not donor._tensors_bytes_equal(name, fmt.name):
            raise _cert_err(
                f"AliasOf({fmt.name!r}) for {name!r} failed byte-equality verification: "
                "donor tensors do not have identical shape, dtype, and bytes",
                path=name,
                hint="use plan.dedup_exact() to discover true shared-storage / equal-content "
                "aliases",
            )


def _certify_materialized(
    plan: CompressionPlan, name: str, fmt: TensorFormat, why: str
) -> tuple[TensorCertEntry, PackedTensors]:
    """Pack and certify one non-alias tensor, holding at most one donor view at a time."""
    donor = plan.donor
    info = donor.info(name)
    spec = TensorSpec(info.shape, info.dtype)
    ovs = plan.overlays_for(name)
    w = donor.view(name)
    try:
        w_digest = tensor_id.digest(w)
        packed = pack(fmt, w)
        err = None if ovs else exact_error(w, fmt, packed)
    except BaseException as exc:
        del w
        _clear_exc_frames(exc)
        raise
    else:
        del w
    overlay_specs: tuple[PackedBlobSpec, ...] = ()
    if ovs:
        # The donor view is released before the overlays evaluate, so an imported_lazy
        # overlay never stacks against the whole tensor's resident budget.
        try:
            blocks = _overlay_blocks(ovs, spec.shape, spec.dtype)
        except BaseException as exc:
            _clear_exc_frames(exc)
            raise
        overlay_specs = tuple(PackedBlobSpec.of(b) for b in blocks)
        overlaid = torch.zeros(spec.shape, dtype=torch.bool)
        for ov in ovs:
            overlaid[ov.region.apply(overlaid)] = True
        lo_split: torch.Tensor | None = None
        use_bf16_lr_split = (
            isinstance(fmt, LowRank)
            and fmt.compute_dtype is None
            and fmt.factor_dtype == "bfloat16"
        )
        if isinstance(fmt, Int4Group) and not fmt.sym and fmt.compute_dtype is None:
            hi_base, lo_split = _dequantize_split(
                fmt,
                packed._borrow("q"),
                packed._borrow("scale"),
                packed._borrow("zero_point"),
                spec.shape,
            )
            buf_f64 = _apply_overlays_f64(hi_base, ovs, blocks)
            del hi_base, blocks
        elif (
            isinstance(fmt, LowRank) and fmt.compute_dtype is None and fmt.factor_dtype == "float16"
        ):
            hi_base, lo_split = matmul_exact(packed._borrow("u"), packed._borrow("v"))
            buf_f64 = _apply_overlays_f64(hi_base, ovs, blocks)
            del hi_base, blocks
        else:
            approx_base = unpack(fmt, packed, spec)
            buf_f64 = _apply_overlays_f64(approx_base, ovs, blocks)
            del approx_base, blocks
        _refuse_nonfinite_tensor(buf_f64, f"certify overlay on {name!r}")
        if lo_split is not None:
            lo_split = lo_split.masked_fill(overlaid, 0.0)
        approx_final = (
            buf_f64
            if (lo_split is not None or use_bf16_lr_split)
            else _apply_compute_dtype(buf_f64, fmt.compute_dtype, return_f64=False)
        )
        if approx_final is not buf_f64:
            del buf_f64
        w2 = donor.view(name)
        try:
            if use_bf16_lr_split:
                assert isinstance(fmt, LowRank)
                err = _exact_error_with_overlays_bf16_lr(
                    donor_view=w2,
                    fmt=fmt,
                    u_bf16=packed._borrow("u"),
                    v_bf16=packed._borrow("v"),
                    overlaid=overlaid,
                    overlaid_vals=approx_final,
                )
            elif lo_split is not None:
                err = _exact_error_with_overlays_split(
                    donor_view=w2, fmt=fmt, hi=approx_final, lo=lo_split
                )
            else:
                err = _exact_error_with_overlays(
                    donor_view=w2, fmt=fmt, approx_overlaid=approx_final
                )
        except BaseException as exc:
            del w2, approx_final, lo_split, overlaid
            _clear_exc_frames(exc)
            raise
        else:
            del w2, approx_final, lo_split, overlaid
    assert err is not None
    entry = TensorCertEntry(
        format=fmt,
        error=err,
        recipe_digest=_recipe_digest_for(
            plan=plan,
            name=name,
            spec=spec,
            w_digest=w_digest,
            fmt=fmt,
            packed=packed,
            why=why,
            overlays=ovs,
        ),
        aliases_target=None,
        packed_bytes=packed.nbytes,
        blobs={suf: PackedBlobSpec.of(packed._borrow(suf)) for suf in packed},
        numel=math.prod(info.shape),
        shape=info.shape,
        dtype=dtype_name(info.dtype),
        overlay_values=overlay_specs,
        overlays_digest=_overlays_digest_of(ovs),
    )
    return entry, packed


def _module_summaries(per_tensor: Mapping[str, TensorCertEntry]) -> dict[str, ModuleErrorSummary]:
    module_errors: dict[str, list[tuple[int, float]]] = {}
    for name, entry in per_tensor.items():
        module_errors.setdefault(_module_prefix_of(name), []).append(
            (entry.numel, entry.error.rel_fro[1])
        )
    per_module: dict[str, ModuleErrorSummary] = {}
    for mp in sorted(module_errors):
        items = module_errors[mp]
        t_count = len(items)
        vals = sorted(r for _, r in items)
        mean_v = math.inf if any(math.isinf(x) for x in vals) else math.fsum(vals) / t_count
        per_module[mp] = ModuleErrorSummary(
            module_prefix=mp,
            tensor_count=t_count,
            param_count=sum(p for p, _ in items),
            mean_rel_fro=0.0 if mean_v == 0.0 else mean_v,
            median_rel_fro=_quantile(vals, 0.5),
            p95_rel_fro=_quantile(vals, 0.95),
            max_rel_fro=0.0 if vals[-1] == 0.0 else vals[-1],
        )
    return per_module


def certify(
    plan: CompressionPlan, *, keep_packed: bool = True
) -> tuple[PartitionCertificate, dict[str, PackedTensors]]:
    """Certify ``plan``; return ``(PartitionCertificate, packed_tensors)``.

    * Refuses (``CertificateError``, code ``compress.certificate``, listing the first
      :data:`UNACCOUNTED_SAMPLE_LIMIT` names and the total) when anything is unaccounted:
      ``donor.unaccounted`` storages, sibling roots or out-of-root tensors not excluded, and
      active tensors with no assigned format.
    * Validates every :class:`AliasOf` against the donor bytes, then streams one donor tensor
      at a time through :meth:`~arah.donor.Donor.view` under one outer
      :func:`~arah._fpenv.exact_fp` guard, so ``donor.resident_bytes()`` stays within
      ``donor.budget_bytes`` and returns to 0 afterwards.
    * Each entry carries the exact dyadic error (overlays included), the canonical recipe
      digest, and the digests of its packed blobs and overlay blocks. An alias carries the
      error of the canonical tensor it reads at runtime, and 0 packed bytes.
    * Proves the exact integer identity ``donor_total_params == sum(class params)``.

    ``keep_packed=False`` returns an empty mapping instead of holding every packed tensor in
    memory; :func:`~arah.compress.artifact.write_compiled` then re-packs tensor by tensor and
    checks each blob against the certificate's digests.
    """
    if not isinstance(plan, CompressionPlan):
        raise _cert_err(
            f"certify() requires a CompressionPlan, got {type(plan).__name__}", path="plan"
        )
    if type(keep_packed) is not bool:
        raise _cert_err(f"keep_packed must be a bool, got {keep_packed!r}", path="keep_packed")
    donor = plan.donor
    donor._check_open()

    # Re-verify embedded modules so post-embed re-authoring or drift cannot slip through.
    for emb_entry in plan._embedded_entries().values():
        _check_embedded_unchanged(emb_entry)

    assignments = plan.assignments
    reasons = plan.assignment_reasons
    unaccounted: list[str] = list(donor.unaccounted)
    unaccounted.extend(f"root:{r}" for r in plan._unaccounted_sibling_roots)
    unaccounted.extend(plan._out_of_root_unaccounted)
    unaccounted.extend(n for n in plan.active_names if n not in assignments)
    _raise_unaccounted(unaccounted)

    _check_alias_graph(plan, assignments)

    any_user_code = any(
        ov.construction.contains_user_code
        for name in plan.active_names
        for ov in plan.overlays_for(name)
    )
    entries: dict[str, TensorCertEntry] = {}
    packed_map: dict[str, PackedTensors] = {}
    alias_names: list[str] = []
    with exact_fp(user_code=any_user_code):
        for name in plan.active_names:
            fmt = assignments[name]
            if isinstance(fmt, AliasOf):
                alias_names.append(name)
                continue
            entry, packed = _certify_materialized(plan, name, fmt, reasons[name])
            entries[name] = entry
            if keep_packed:
                packed_map[name] = packed
            del packed

    for name in alias_names:
        fmt = assignments[name]
        assert isinstance(fmt, AliasOf)
        info = donor.info(name)
        spec = TensorSpec(info.shape, info.dtype)
        canon = fmt.name
        while True:  # acyclic and Drop-free: checked by _check_alias_graph
            target_fmt = assignments[canon]
            if not isinstance(target_fmt, AliasOf):
                break
            canon = target_fmt.name
        canon_entry = entries[canon]
        if fmt.compute_dtype is not None and fmt.compute_dtype != canon_entry.error.compute_dtype:
            raise _cert_err(
                f"AliasOf({fmt.name!r}, compute_dtype={fmt.compute_dtype!r}) for {name!r} "
                f"disagrees with its canonical tensor {canon!r} "
                f"(compute_dtype={canon_entry.error.compute_dtype!r})",
                path=name,
                hint="leave AliasOf.compute_dtype unset; an alias reads its canonical tensor",
            )
        entries[name] = TensorCertEntry(
            format=fmt,
            error=canon_entry.error,
            recipe_digest=_recipe_digest_for(
                plan=plan,
                name=name,
                spec=spec,
                w_digest="0" * 64,
                fmt=fmt,
                packed=PackedTensors({}),
                why=reasons[name],
                overlays=(),
            ),
            aliases_target=fmt.name,
            packed_bytes=0,
            blobs={},
            numel=math.prod(info.shape),
            shape=info.shape,
            dtype=dtype_name(info.dtype),
        )
        if keep_packed:
            packed_map[name] = PackedTensors({})

    per_tensor = {name: entries[name] for name in plan.active_names}
    class_counts: dict[str, list[int]] = {}
    for entry in per_tensor.values():
        acc = class_counts.setdefault(_class_name_for(entry.format), [0, 0])
        acc[0] += 1
        acc[1] += entry.numel

    excluded_tensors = 0
    excluded_params = 0
    for ex_name in plan.excluded_names:
        excluded_tensors += 1
        excluded_params += math.prod(donor.info(ex_name).shape)
    all_roots = donor.roots()
    for sibling_root in plan._excluded_sibling_roots:
        rs = all_roots[sibling_root]
        excluded_tensors += rs.tensors
        excluded_params += rs.params
    if excluded_tensors > 0:
        class_counts["excluded"] = [excluded_tensors, excluded_params]
    classes = {k: (v[0], v[1]) for k, v in sorted(class_counts.items())}

    if donor.root is None:
        donor_total_params = sum(math.prod(donor.info(n).shape) for n in donor._physical_names)
    else:
        donor_total_params = sum(r.params for r in all_roots.values())
    accounted_params = sum(pc for _, pc in classes.values())
    if donor_total_params != accounted_params:
        raise _cert_err(
            f"partition identity failed: donor_total_params={donor_total_params} != "
            f"accounted_params={accounted_params}",
            path="partition_exact",
        )

    cert = PartitionCertificate(
        sources=(donor.digest,),
        excluded_roots=plan.exclude,
        classes=classes,
        per_tensor=per_tensor,
        per_module=_module_summaries(per_tensor),
        donor_total_params=donor_total_params,
        accounted_params=accounted_params,
        partition_exact=True,
        unaccounted=(),
        theorem_links=(),
        runtime_effective=False,
    )
    return cert, packed_map
