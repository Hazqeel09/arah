"""Runtime model construction and bit-exact dequantizing linear modules (INH 7a Task 10).

Implements Amendments A, D, and I:

* **Amendment I** native and packed linear runtime modules (each carrying
  ``kernel: Literal["dequant"] = "dequant"`` and storing ONLY packed buffers with zero
  persistent full-matrix float32 dequantized weight):
  :class:`BF16Linear`, :class:`FP16Linear`, :class:`Int8ChannelLinear`,
  :class:`Int8GroupLinear`, :class:`Int4GroupLinear`, and :class:`LowRankLinear`.
* **Amendment A** bit-for-bit certified runtime weight equality: every module's
  :meth:`dequant_block` reproduces Task 8's certified :func:`~arah.compress.formats.unpack`
  value (including any Task 9 overlays) **bit-for-bit** on both CPU and CUDA using the exact
  same single-rounding semantics as :func:`~arah.recipe._cast.cast_exact`.
* **Amendment D** runtime verification: :func:`verify_runtime_effective` verifies every
  compressed layer, non-linear tensor, tie group, and dropped tensor against a
  :class:`~arah.compress.artifact.CompiledArtifact`.
* :class:`DroppedParameter`: keeps ``Drop`` tensors on the ``"meta"`` device (zero RAM/VRAM)
  so any forward read or tensor operation raises
  :class:`~arah.errors.CompressionError` with ``code="compress.dropped_read"``.
* :func:`build_runtime` and :func:`load_compiled`: construct the model skeleton under
  ``with torch.device("meta"):``, swap quantized/low-rank/cast linear submodules, load
  packed tensors directly onto the target device with ``assign=True``, restore and verify
  every alias/tie group by ``is`` identity (``code="compress.tie"``), wrap dropped tensors,
  and verify complete parameter and persistent-buffer accounting.
"""

from __future__ import annotations

import bisect
import hmac
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from arah._exact import _two_sum, matmul_exact
from arah._fpenv import check_gradual_underflow, exact_fp
from arah.compress.formats import (
    _BF16_MATMUL_TILE,
    _CAST_DTYPES,
    _COMPUTE_DTYPES,
    _SCALE_DTYPES,
    AliasOf,
    Cast,
    CastDtype,
    ComputeDtype,
    Drop,
    GroupSize,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    ScaleDtype,
    TensorFormat,
    _apply_compute_dtype,
    _check_group,
    _check_rank,
    _matmul_exact_bf16_tile,
    _normalize_dtype_choice,
    _refuse_nonfinite_tensor,
    _round_expansion_nearest_and_sticky,
    unpack,
)
from arah.errors import ArahError, CheckpointError, CompressionError
from arah.recipe.recipe import OVERLAY_OPS, OverlayOp
from arah.region import Index, Region, Slice
from arah.tensor_id import TensorSpec, digest, dtype_from_name, dtype_name

if TYPE_CHECKING:
    from arah.compress.artifact import ArtifactWeightsHandle, CompiledArtifact
    from arah.compress.certificate import TensorCertEntry
    from arah.donor.handle import Donor
    from arah.donor.lazy import DonorResolver
    from arah.recipe import EvalBudget

__all__ = [
    "DEFAULT_BLOCK_BYTES",
    "BF16Linear",
    "DroppedParameter",
    "FP16Linear",
    "Int4GroupLinear",
    "Int8ChannelLinear",
    "Int8GroupLinear",
    "LowRankLinear",
    "build_runtime",
    "load_compiled",
    "verify_runtime_effective",
]

DEFAULT_BLOCK_BYTES: int = 64 * 1024 * 1024
"""Default maximum transient weight-block allocation during row-blocked dequantization (64 MiB)."""

_VALID_RUNTIME_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)
_PACKED_OVERLAY_PREFIX = "_overlay_"


# --------------------------------------------------------------------------------------
# Validation & exact device-portable rounding helpers


def _rt_err(
    message: str,
    *,
    code: str = "compress.runtime",
    path: str | None = None,
    hint: str | None = None,
) -> CompressionError:
    return CompressionError(message, code=code, path=path, hint=hint)


def _check_positive_int(value: object, what: str, *, allow_zero: bool = False) -> int:
    lo = 0 if allow_zero else 1
    if type(value) is not int or value < lo:
        bound = ">= 0" if allow_zero else ">= 1"
        raise _rt_err(f"{what} must be an int {bound}, got {value!r}")
    return value


def _check_block_bytes(block_bytes: object) -> int:
    return _check_positive_int(block_bytes, "block_bytes", allow_zero=False)


def _normalize_compute_dtype(
    value: object, what: str
) -> tuple[ComputeDtype | None, torch.dtype | None]:
    name: ComputeDtype | None = _normalize_dtype_choice(
        value, _COMPUTE_DTYPES, what, allow_none=True
    )
    return name, (None if name is None else dtype_from_name(name))


_INF_PAIR_LOCK = threading.Lock()
_INF_PAIR_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _inf_pair(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(+inf, -inf)`` 0-D scalar tensors on ``device`` with ``dtype``."""
    key = (device, dtype)
    pair = _INF_PAIR_CACHE.get(key)
    if pair is not None:
        return pair
    with _INF_PAIR_LOCK:
        pair = _INF_PAIR_CACHE.get(key)
        if pair is None:
            with torch.inference_mode(False), torch.no_grad():
                inf_pos = torch.tensor(float("inf"), dtype=dtype, device=device)
                inf_neg = torch.tensor(float("-inf"), dtype=dtype, device=device)
            pair = (inf_pos, inf_neg)
            _INF_PAIR_CACHE[key] = pair
        return pair


def _round_to_odd_f64_device(hi: torch.Tensor, sticky_sign: torch.Tensor) -> torch.Tensor:
    """Device-portable round-to-odd adjustment in float64 (matches ``formats._round_to_odd_f64``)."""  # noqa: E501
    inexact = sticky_sign != 0
    bits = hi.view(torch.int64)
    fix = inexact & ((bits & 1) == 0)
    inf_pos, inf_neg = _inf_pair(hi.device, torch.float64)
    toward = torch.where(sticky_sign > 0, inf_pos, inf_neg)
    return torch.where(fix, torch.nextafter(hi, toward), hi)


def _round_to_odd_f32_device(x: torch.Tensor) -> torch.Tensor:
    """Device-portable float64 -> float32 round-to-odd (Boldo & Melquiond 2005).

    Rounding the resulting float32 to float16 or bfloat16 is bit-identical to
    :func:`arah.recipe._cast.cast_exact` on both CPU and CUDA with zero double rounding.
    """
    y = x.to(torch.float32)
    y64 = y.to(torch.float64)
    fix = (y64 != x) & ((y.view(torch.int32) & 1) == 0) & x.isfinite()
    inf_pos, inf_neg = _inf_pair(x.device, torch.float32)
    toward = torch.where(x > y64, inf_pos, inf_neg)
    return torch.where(fix, torch.nextafter(y, toward), y)


def _cast_exact_device(t64: torch.Tensor, target: torch.dtype) -> torch.Tensor:
    """Single-rounded cast from float64 to ``target`` matching :func:`cast_exact` bit-for-bit."""
    if target == torch.float64:
        return t64
    if target == torch.float32:
        return t64.to(torch.float32)
    assert target in (torch.float16, torch.bfloat16)
    return _round_to_odd_f32_device(t64).to(target)


def _apply_compute_dtype_device(
    val_f64: torch.Tensor,
    compute_dtype: torch.dtype | None,
    *,
    sticky_sign: torch.Tensor | None = None,
) -> torch.Tensor:
    if compute_dtype is None or compute_dtype == torch.float64:
        return val_f64
    src = val_f64 if sticky_sign is None else _round_to_odd_f64_device(val_f64, sticky_sign)
    return _cast_exact_device(src, compute_dtype)


def _scale_group_mul_inplace(q64: torch.Tensor, s64: torch.Tensor, group_size: int) -> torch.Tensor:
    """Multiply 2-D ``q64 (rows, d)`` in place by per-group ``s64 (rows, n_groups)`` without
    allocating a full ``scale_full`` tensor."""
    rows, d = q64.shape
    if rows == 0 or d == 0:
        return q64
    n_groups = s64.shape[1]
    full_cols = (d // group_size) * group_size
    if full_cols == d:
        q64.view(rows, n_groups, group_size).mul_(s64.unsqueeze(-1))
        return q64
    if full_cols > 0:
        q64[:, :full_cols].view(rows, n_groups - 1, group_size).mul_(s64[:, :-1].unsqueeze(-1))
    q64[:, full_cols:].mul_(s64[:, -1:])
    return q64


def _two_sum_group(
    prod: torch.Tensor, zp64: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact TwoSum of 2-D ``prod (rows, d)`` with per-group ``zp64 (rows, n_groups)`` without
    allocating a full ``zp_full`` tensor."""
    rows, d = prod.shape
    if rows == 0 or d == 0:
        return prod, torch.zeros_like(prod)
    n_groups = zp64.shape[1]
    full_cols = (d // group_size) * group_size
    if full_cols == d:
        hi_v, lo_v = _two_sum(prod.view(rows, n_groups, group_size), zp64.unsqueeze(-1))
        return hi_v.reshape(rows, d), lo_v.reshape(rows, d)
    hi = torch.empty_like(prod)
    lo = torch.empty_like(prod)
    if full_cols > 0:
        h_f, l_f = _two_sum(
            prod[:, :full_cols].view(rows, n_groups - 1, group_size),
            zp64[:, :-1].unsqueeze(-1),
        )
        hi[:, :full_cols] = h_f.reshape(rows, full_cols)
        lo[:, :full_cols] = l_f.reshape(rows, full_cols)
    h_t, l_t = _two_sum(prod[:, full_cols:], zp64[:, -1:])
    hi[:, full_cols:] = h_t
    lo[:, full_cols:] = l_t
    return hi, lo


def _unpack_nibbles_2d(q_packed: torch.Tensor, in_features: int, *, signed: bool) -> torch.Tensor:
    """Unpack 2-D ``q_packed (rows, packed_d)`` uint8 nibbles (low nibble first)."""
    rows = q_packed.shape[0]
    if rows == 0 or in_features == 0:
        return torch.empty(
            (rows, in_features),
            dtype=torch.int8 if signed else torch.uint8,
            device=q_packed.device,
        )
    lo = q_packed & 0x0F
    hi = (q_packed >> 4) & 0x0F
    u = torch.stack((lo, hi), dim=-1).reshape(rows, 2 * q_packed.shape[1])
    if in_features < u.shape[1]:
        u = u[:, :in_features]
    if signed:
        return ((u.to(torch.int16) ^ 8) - 8).to(torch.int8)
    return u


# --------------------------------------------------------------------------------------
# Row-block overlay helpers


def _row_axis_intersection(
    row_axis: Slice | Index, row_start: int, row_end: int
) -> tuple[slice, slice | list[int]] | None:
    """Compute intersection of ``row_axis`` with ``[row_start, row_end)``.

    Returns ``(ov_row_slice, local_row_selector)`` where ``ov_row_slice`` indexes axis 0 of the
    stored overlay block and ``local_row_selector`` indexes axis 0 of the ``[row_start, row_end)``
    slice, or ``None`` if disjoint.
    """
    if row_axis.count == 0 or row_start >= row_end:
        return None
    if isinstance(row_axis, Slice):
        if row_axis.last < row_start or row_axis.start >= row_end:
            return None
        k0 = (
            0
            if row_start <= row_axis.start
            else (row_start - row_axis.start + row_axis.step - 1) // row_axis.step
        )
        k1 = min(row_axis.count, (row_end - 1 - row_axis.start) // row_axis.step + 1)
        if k0 >= k1:
            return None
        first_local = row_axis.start + k0 * row_axis.step - row_start
        last_local = row_axis.start + (k1 - 1) * row_axis.step - row_start
        return slice(k0, k1), slice(first_local, last_local + 1, row_axis.step)
    vals = row_axis.values
    k0 = bisect.bisect_left(vals, row_start)
    k1 = bisect.bisect_left(vals, row_end)
    if k0 >= k1:
        return None
    return slice(k0, k1), [vals[k] - row_start for k in range(k0, k1)]


def _row_block_intersects_overlays(
    specs: Sequence[tuple[Region, OverlayOp]], row_start: int, row_end: int
) -> bool:
    for reg, _ in specs:
        if (
            len(reg.axes) == 2
            and reg.axes[1].count > 0
            and _row_axis_intersection(reg.axes[0], row_start, row_end) is not None
        ):
            return True
    return False


def _apply_2d_overlays_to_row_block(
    buf_f64: torch.Tensor,
    row_start: int,
    row_end: int,
    specs: Sequence[tuple[Region, OverlayOp]],
    blocks: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Apply ordered 2-D overlays intersecting ``[row_start, row_end)`` in float64."""
    for (reg, op), block in zip(specs, blocks, strict=True):
        if len(reg.axes) != 2:
            raise _rt_err(
                f"2-D linear overlay expected 2 axes, got {len(reg.axes)}",
                code="compress.overlay",
            )
        row_axis, col_axis = reg.axes
        if col_axis.count == 0:
            continue
        inter = _row_axis_intersection(row_axis, row_start, row_end)
        if inter is None:
            continue
        ov_rows, local_rows = inter
        val = block[ov_rows].to(device=buf_f64.device, dtype=torch.float64)
        if isinstance(local_rows, slice) and isinstance(col_axis, Slice):
            idx: tuple[Any, Any] = (
                local_rows,
                slice(col_axis.start, col_axis.stop, col_axis.step),
            )
        else:
            if isinstance(local_rows, slice):
                r_t = torch.arange(
                    local_rows.start,
                    local_rows.stop,
                    local_rows.step,
                    dtype=torch.long,
                    device=buf_f64.device,
                )
            else:
                r_t = torch.tensor(local_rows, dtype=torch.long, device=buf_f64.device)
            if isinstance(col_axis, Slice):
                c_t = torch.arange(
                    col_axis.start,
                    col_axis.stop,
                    col_axis.step,
                    dtype=torch.long,
                    device=buf_f64.device,
                )
            else:
                c_t = torch.tensor(col_axis.values, dtype=torch.long, device=buf_f64.device)
            idx = (r_t.unsqueeze(1), c_t.unsqueeze(0))
        if op == "set":
            buf_f64[idx] = val
        elif op == "add":
            buf_f64[idx] = buf_f64[idx] + val
        else:
            buf_f64[idx] = buf_f64[idx] * val
    return buf_f64


def _apply_overlays_full_f64(
    base_val: torch.Tensor,
    specs: Sequence[tuple[Region, OverlayOp]],
    blocks: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Apply arbitrary-rank overlays in float64 to a full tensor (matches ``certificate.py``)."""
    buf = base_val.to("cpu", dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)
    for (reg, op), block in zip(specs, blocks, strict=True):
        idx = reg.apply(buf)
        val = block.to("cpu", dtype=torch.float64)
        if op == "set":
            buf[idx] = val
        elif op == "add":
            buf[idx] = buf[idx] + val
        else:
            buf[idx] = buf[idx] * val
    return buf


def _parse_overlay_specs(
    ov_dicts: Sequence[Mapping[str, Any]],
) -> tuple[tuple[Region, OverlayOp], ...]:
    out: list[tuple[Region, OverlayOp]] = []
    for item in ov_dicts:
        reg = Region.from_json(item["region"])
        op = item["op"]
        if op not in OVERLAY_OPS:
            raise _rt_err(f"unsupported overlay op {op!r}", code="compress.overlay")
        out.append((reg, op))
    return tuple(out)


# --------------------------------------------------------------------------------------
# DroppedParameter


_DROPPED_SAFE_GETTER_NAMES: tuple[str, ...] = (
    "shape",
    "dtype",
    "device",
    "ndim",
    "layout",
    "is_meta",
    "requires_grad",
    "grad_fn",
    "grad",
    "is_leaf",
    "is_sparse",
    "is_quantized",
    "is_complex",
)
_DROPPED_SAFE_FUNCS: frozenset[Any] = frozenset(
    [getattr(torch.Tensor, _attr).__get__ for _attr in _DROPPED_SAFE_GETTER_NAMES]
    + [
        torch.Tensor.is_floating_point,
        torch.Tensor.size,
        torch.Tensor.numel,
        torch.Tensor.dim,
        torch.Tensor.ndimension,
        torch.Tensor.element_size,
        torch.Tensor.is_contiguous,
        torch.Tensor.__repr__,
    ]
)


def _find_dropped_name(obj: object) -> str | None:
    if isinstance(obj, DroppedParameter):
        return obj._dropped_name
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = _find_dropped_name(item)
            if found is not None:
                return found
    elif isinstance(obj, Mapping):
        for item in obj.values():
            found = _find_dropped_name(item)
            if found is not None:
                return found
    return None


class DroppedParameter(nn.Parameter):
    """Meta-device sentinel for a :class:`~arah.compress.formats.Drop` tensor (0 bytes allocated).

    Stays on ``"meta"`` device so it consumes zero RAM or VRAM while keeping metadata
    (``shape``, ``dtype``, ``device``, ``numel()``) inspectable. Any forward read, indexing,
    materialization, ``.data`` access, or PyTorch operation raises
    :class:`~arah.errors.CompressionError` with ``code="compress.dropped_read"`` and
    ``path=<tensor_name>``.
    """

    _dropped_name: str

    def __new__(
        cls,
        name: str,
        shape: Sequence[int],
        dtype: torch.dtype,
    ) -> DroppedParameter:
        if type(name) is not str or not name or "\x00" in name:
            raise _rt_err(
                f"DroppedParameter name must be a non-empty string, got {name!r}",
                code="compress.dropped",
            )
        if not isinstance(dtype, torch.dtype):
            raise _rt_err(
                f"DroppedParameter dtype must be a torch.dtype, got {type(dtype).__name__}",
                code="compress.dropped",
            )
        if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes, bytearray)):
            raise _rt_err(
                f"DroppedParameter shape must be a sequence of ints, got {type(shape).__name__}",
                code="compress.dropped",
            )
        dims = tuple(
            _check_positive_int(d, "DroppedParameter shape dim", allow_zero=True) for d in shape
        )
        meta = torch.empty(dims, dtype=dtype, device="meta")
        obj = torch.Tensor._make_subclass(cls, meta, require_grad=False)
        obj._dropped_name = name
        return obj

    @property
    def dropped_name(self) -> str:
        """Qualified name of the dropped tensor."""
        return self._dropped_name

    @property
    def data(self) -> torch.Tensor:
        raise CompressionError(
            f"attempted to read dropped tensor {self._dropped_name!r} via .data",
            code="compress.dropped_read",
            path=self._dropped_name,
            hint="this tensor was marked Drop('unreached'); remove Drop from the compression plan "
            "if the forward pass reads it",
        )

    @data.setter
    def data(self, value: torch.Tensor) -> None:
        raise CompressionError(
            f"attempted to mutate dropped tensor {self._dropped_name!r} via .data",
            code="compress.dropped_read",
            path=self._dropped_name,
            hint="this tensor was marked Drop('unreached'); remove Drop from the compression plan "
            "if the model uses it",
        )

    def __repr__(self) -> str:  # type: ignore[override]
        return (
            f"DroppedParameter({self._dropped_name!r}, "
            f"shape={tuple(self.shape)}, dtype={self.dtype})"
        )

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func in _DROPPED_SAFE_FUNCS:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **(kwargs or {}))
        name = _find_dropped_name(args) or _find_dropped_name(kwargs) or "<unknown>"
        raise CompressionError(
            f"attempted to read dropped tensor {name!r} in {getattr(func, '__name__', func)!r}",
            code="compress.dropped_read",
            path=name,
            hint="this tensor was marked Drop('unreached'); remove Drop from the compression plan "
            "if the forward pass reads it",
        )


# --------------------------------------------------------------------------------------
# Runtime linear modules (Amendments A & I)


class _CompressedLinearBase(nn.Module):
    """Shared base for packed / native-cast runtime linear layers."""

    kernel: ClassVar[Literal["dequant"]] = "dequant"
    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = _check_positive_int(in_features, "in_features", allow_zero=True)
        self.out_features = _check_positive_int(out_features, "out_features", allow_zero=True)
        if type(bias) is not bool:
            raise _rt_err(f"bias must be a bool, got {bias!r}")
        self._compute_dtype_name, self.compute_dtype = _normalize_compute_dtype(
            compute_dtype, f"{type(self).__name__}.compute_dtype"
        )
        if runtime_dtype is not None and runtime_dtype not in _VALID_RUNTIME_DTYPES:
            raise _rt_err(
                f"{type(self).__name__}.runtime_dtype must be a real float dtype or None, "
                f"got {runtime_dtype!r}"
            )
        self._runtime_dtype: torch.dtype | None = runtime_dtype
        self.block_bytes = _check_block_bytes(block_bytes)

        if len(overlay_specs) != len(overlay_shapes):
            raise _rt_err(
                "overlay_specs and overlay_shapes must have equal length",
                code="compress.overlay",
            )
        self._overlay_specs: tuple[tuple[Region, OverlayOp], ...] = tuple(overlay_specs)
        for idx, (ov_shape, ov_dtype) in enumerate(overlay_shapes):
            self.register_buffer(
                f"{_PACKED_OVERLAY_PREFIX}{idx}",
                torch.empty(ov_shape, dtype=ov_dtype, device=device),
            )

        if bias:
            b_dt = self.compute_dtype or runtime_dtype or torch.float32
            self.register_buffer(
                "bias", torch.empty((self.out_features,), dtype=b_dt, device=device)
            )
        else:
            self.register_buffer("bias", None)

    def _overlay_blocks(self) -> tuple[torch.Tensor, ...]:
        if not self._overlay_specs:
            return ()
        return tuple(
            getattr(self, f"{_PACKED_OVERLAY_PREFIX}{i}") for i in range(len(self._overlay_specs))
        )

    def _check_row_bounds(self, row_start: int, row_end: int) -> None:
        if (
            type(row_start) is not int
            or type(row_end) is not int
            or row_start < 0
            or row_end < row_start
            or row_end > self.out_features
        ):
            raise _rt_err(
                f"invalid row range [{row_start}, {row_end}) for out_features={self.out_features}",
                code="compress.runtime",
            )

    def _rows_per_block(self) -> int:
        # Float64 dequantization working buffer uses 8 bytes per weight element; sizing blocks
        # against 8 bytes/element guarantees every transient tensor in dequant_block stays
        # <= max(block_bytes, 1 row).
        row_bytes = max(1, self.in_features) * 8
        return max(1, self.block_bytes // row_bytes)

    def _default_module_dtype(self) -> torch.dtype:
        return torch.float32

    @property
    def dtype(self) -> torch.dtype:
        """Read-only effective floating-point dtype of this compressed linear module."""
        if self.compute_dtype is not None:
            return self.compute_dtype
        if self._runtime_dtype is not None:
            return self._runtime_dtype
        return self._default_module_dtype()

    def _exec_dtype(self, x: torch.Tensor) -> torch.dtype:
        if self.compute_dtype is not None:
            return self.compute_dtype
        if self._runtime_dtype is not None:
            return self._runtime_dtype
        return x.dtype

    def _finalize_block_with_overlays(
        self,
        base_block: torch.Tensor,
        row_start: int,
        row_end: int,
    ) -> torch.Tensor:
        if not self._overlay_specs:
            return base_block
        if not _row_block_intersects_overlays(self._overlay_specs, row_start, row_end):
            return base_block
        buf_f64 = base_block.to(torch.float64, copy=True)
        _apply_2d_overlays_to_row_block(
            buf_f64, row_start, row_end, self._overlay_specs, self._overlay_blocks()
        )
        return _apply_compute_dtype_device(buf_f64, self.compute_dtype)

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        """Return rows ``[row_start:row_end]`` of the certified effective weight matrix.

        Bit-for-bit identical to Task 8's :func:`~arah.compress.formats.unpack` (plus any
        overlays) in ``compute_dtype`` (or ``torch.float64`` when ``compute_dtype is None``).
        """
        raise NotImplementedError  # pragma: no cover

    def _forward_blocked(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise _rt_err(
                f"{type(self).__name__}.forward expected a torch.Tensor, got {type(x).__name__}",
                code="compress.runtime",
            )
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise _rt_err(
                f"{type(self).__name__} expected input last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}",
                code="compress.runtime",
            )
        exec_dtype = self._exec_dtype(x)
        x_in = x if x.dtype == exec_dtype else x.to(exec_dtype)
        if self.out_features == 0:
            return torch.empty((*x.shape[:-1], 0), dtype=x.dtype, device=x.device)
        rows_per_block = self._rows_per_block()
        out = torch.empty((*x.shape[:-1], self.out_features), dtype=exec_dtype, device=x.device)
        bias = self.bias
        for r0 in range(0, self.out_features, rows_per_block):
            r1 = min(self.out_features, r0 + rows_per_block)
            w_block = self.dequant_block(r0, r1)
            if w_block.dtype != exec_dtype:
                w_block = (
                    _cast_exact_device(w_block, exec_dtype)
                    if w_block.dtype == torch.float64
                    else w_block.to(exec_dtype)
                )
            if bias is None:
                b_slice = None
            else:
                b_slice = bias[r0:r1]
                if b_slice.dtype != exec_dtype:
                    b_slice = b_slice.to(exec_dtype)
            out[..., r0:r1] = F.linear(x_in, w_block, b_slice)
            del w_block
        return out if out.dtype == x.dtype else out.to(x.dtype)


class _NativeCastLinear(_CompressedLinearBase):
    """Base for native :class:`BF16Linear` and :class:`FP16Linear` (Amendment I)."""

    _weight_dtype: ClassVar[torch.dtype]
    weight: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device=device,
        )
        self.register_buffer(
            "weight",
            torch.empty(
                (self.out_features, self.in_features), dtype=self._weight_dtype, device=device
            ),
        )

    def _default_module_dtype(self) -> torch.dtype:
        return self.weight.dtype

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        self._check_row_bounds(row_start, row_end)
        w_slice = self.weight[row_start:row_end]
        if self.compute_dtype is None:
            base = w_slice.to(torch.float64)
        elif self.compute_dtype == w_slice.dtype:
            base = w_slice
        else:
            base = _apply_compute_dtype_device(w_slice.to(torch.float64), self.compute_dtype)
        return self._finalize_block_with_overlays(base, row_start, row_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise _rt_err(
                f"{type(self).__name__}.forward expected a torch.Tensor, got {type(x).__name__}",
                code="compress.runtime",
            )
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise _rt_err(
                f"{type(self).__name__} expected input last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}",
                code="compress.runtime",
            )
        if not self._overlay_specs and (
            self.compute_dtype == self.weight.dtype
            or (
                self.compute_dtype is None
                and (self._runtime_dtype is None or self._runtime_dtype == self.weight.dtype)
            )
        ):
            exec_dtype = self.weight.dtype
            x_in = x if x.dtype == exec_dtype else x.to(exec_dtype)
            bias = self.bias
            b_in = (
                None
                if bias is None
                else (bias if bias.dtype == exec_dtype else bias.to(exec_dtype))
            )
            out = F.linear(x_in, self.weight, b_in)
            return out if out.dtype == x.dtype else out.to(x.dtype)
        return self._forward_blocked(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype={dtype_name(self._weight_dtype)}, "
            f"compute_dtype={self._compute_dtype_name}, kernel={self.kernel!r}"
        )


class BF16Linear(_NativeCastLinear):
    """Native ``bfloat16`` linear module executing Tensor Core ``F.linear`` (Amendment I)."""

    _weight_dtype: ClassVar[torch.dtype] = torch.bfloat16


class FP16Linear(_NativeCastLinear):
    """Native ``float16`` linear module executing Tensor Core ``F.linear`` (Amendment I)."""

    _weight_dtype: ClassVar[torch.dtype] = torch.float16


class Int8ChannelLinear(_CompressedLinearBase):
    """Per-channel symmetric INT8 linear module with row-blocked dequantization."""

    qweight: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        axis: int = 0,
        scale_dtype: ScaleDtype | torch.dtype = "float16",
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        if type(axis) is not int or axis not in (0, 1):
            raise _rt_err(f"Int8ChannelLinear axis must be 0 or 1, got {axis!r}")
        sd_name: ScaleDtype = _normalize_dtype_choice(
            scale_dtype, _SCALE_DTYPES, "Int8ChannelLinear.scale_dtype"
        )
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device=device,
        )
        self.axis = axis
        self.scale_dtype: ScaleDtype = sd_name
        scale_len = self.out_features if axis == 0 else self.in_features
        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((scale_len,), dtype=dtype_from_name(sd_name), device=device),
        )

    def _default_module_dtype(self) -> torch.dtype:
        return self.scale.dtype

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        self._check_row_bounds(row_start, row_end)
        rows = row_end - row_start
        if rows == 0 or self.in_features == 0:
            out_dt = self.compute_dtype or torch.float64
            return torch.empty((rows, self.in_features), dtype=out_dt, device=self.qweight.device)
        # Exact FP32 fast path: int8 (<= 7 mantissa bits) * fp16/bf16 (<= 11 mantissa bits)
        # fits in <= 18 mantissa bits and is mathematically exact in float32 (24 mantissa bits),
        # so casting directly to float16/bfloat16/float32 is bit-identical to FP64 reference.
        if self.scale.dtype in (torch.float16, torch.bfloat16) and self.compute_dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            w32 = self.qweight[row_start:row_end].to(torch.float32)
            if self.axis == 0:
                s32 = self.scale[row_start:row_end].to(torch.float32).unsqueeze(1)
            else:
                s32 = self.scale.to(torch.float32).unsqueeze(0)
            w32.mul_(s32)
            base = w32 if self.compute_dtype == torch.float32 else w32.to(self.compute_dtype)
            return self._finalize_block_with_overlays(base, row_start, row_end)
        w64 = self.qweight[row_start:row_end].to(torch.float64)
        if self.axis == 0:
            s64 = self.scale[row_start:row_end].to(torch.float64).unsqueeze(1)
        else:
            s64 = self.scale.to(torch.float64).unsqueeze(0)
        w64.mul_(s64)
        base = _apply_compute_dtype_device(w64, self.compute_dtype)
        return self._finalize_block_with_overlays(base, row_start, row_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_blocked(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"axis={self.axis}, scale_dtype={self.scale_dtype!r}, bias={self.bias is not None}, "
            f"compute_dtype={self._compute_dtype_name}, kernel={self.kernel!r}"
        )


class Int8GroupLinear(_CompressedLinearBase):
    """Group-wise symmetric INT8 linear module with row-blocked dequantization (Amendment I)."""

    qweight: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: GroupSize = 64,
        scale_dtype: ScaleDtype | torch.dtype = "float16",
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        grp = _check_group(group_size)
        sd_name: ScaleDtype = _normalize_dtype_choice(
            scale_dtype, _SCALE_DTYPES, "Int8GroupLinear.scale_dtype"
        )
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device=device,
        )
        self.group_size: GroupSize = grp
        self.scale_dtype: ScaleDtype = sd_name
        n_groups = (self.in_features + grp - 1) // grp
        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty(
                (self.out_features, n_groups), dtype=dtype_from_name(sd_name), device=device
            ),
        )

    def _default_module_dtype(self) -> torch.dtype:
        return self.scale.dtype

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        self._check_row_bounds(row_start, row_end)
        rows = row_end - row_start
        if rows == 0 or self.in_features == 0:
            out_dt = self.compute_dtype or torch.float64
            return torch.empty((rows, self.in_features), dtype=out_dt, device=self.qweight.device)
        w64 = self.qweight[row_start:row_end].to(torch.float64)
        s64 = self.scale[row_start:row_end].to(torch.float64)
        _scale_group_mul_inplace(w64, s64, self.group_size)
        base = _apply_compute_dtype_device(w64, self.compute_dtype)
        return self._finalize_block_with_overlays(base, row_start, row_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_blocked(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, scale_dtype={self.scale_dtype!r}, "
            f"bias={self.bias is not None}, compute_dtype={self._compute_dtype_name}, "
            f"kernel={self.kernel!r}"
        )


class Int4GroupLinear(_CompressedLinearBase):
    """Group-wise INT4 (symmetric or asymmetric) linear module with row-blocked dequantization."""

    qweight: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: GroupSize = 64,
        sym: bool = True,
        scale_dtype: ScaleDtype | torch.dtype = "float16",
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        grp = _check_group(group_size)
        if type(sym) is not bool:
            raise _rt_err(f"Int4GroupLinear.sym must be a bool, got {sym!r}")
        sd_name: ScaleDtype = _normalize_dtype_choice(
            scale_dtype, _SCALE_DTYPES, "Int4GroupLinear.scale_dtype"
        )
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device=device,
        )
        self.group_size: GroupSize = grp
        self.sym = sym
        self.scale_dtype: ScaleDtype = sd_name
        packed_d = (self.in_features + 1) // 2
        n_groups = (self.in_features + grp - 1) // grp
        sd_torch = dtype_from_name(sd_name)
        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, packed_d), dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((self.out_features, n_groups), dtype=sd_torch, device=device),
        )
        if sym:
            self.register_buffer("zero_point", None)
        else:
            self.register_buffer(
                "zero_point",
                torch.empty((self.out_features, n_groups), dtype=sd_torch, device=device),
            )

    def _default_module_dtype(self) -> torch.dtype:
        return self.scale.dtype

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        self._check_row_bounds(row_start, row_end)
        rows = row_end - row_start
        if rows == 0 or self.in_features == 0:
            out_dt = self.compute_dtype or torch.float64
            return torch.empty((rows, self.in_features), dtype=out_dt, device=self.qweight.device)
        q_slice = self.qweight[row_start:row_end]
        s64 = self.scale[row_start:row_end].to(torch.float64)
        if self.sym:
            q_int = _unpack_nibbles_2d(q_slice, self.in_features, signed=True)
            w64 = q_int.to(torch.float64)
            _scale_group_mul_inplace(w64, s64, self.group_size)
            base = _apply_compute_dtype_device(w64, self.compute_dtype)
            return self._finalize_block_with_overlays(base, row_start, row_end)
        assert self.zero_point is not None
        q_u8 = _unpack_nibbles_2d(q_slice, self.in_features, signed=False)
        prod = q_u8.to(torch.float64)
        _scale_group_mul_inplace(prod, s64, self.group_size)
        zp64 = self.zero_point[row_start:row_end].to(torch.float64)
        hi, lo = _two_sum_group(prod, zp64, self.group_size)
        sticky = torch.sign(lo)
        base = _apply_compute_dtype_device(hi, self.compute_dtype, sticky_sign=sticky)
        return self._finalize_block_with_overlays(base, row_start, row_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_blocked(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, sym={self.sym}, scale_dtype={self.scale_dtype!r}, "
            f"bias={self.bias is not None}, compute_dtype={self._compute_dtype_name}, "
            f"kernel={self.kernel!r}"
        )


class LowRankLinear(_CompressedLinearBase):
    """Factorized ``U @ V`` linear module computing ``(x @ V.T) @ U.T`` without dense weight."""

    u: torch.Tensor
    v: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        factor_dtype: CastDtype | torch.dtype = "float16",
        bias: bool = True,
        compute_dtype: ComputeDtype | torch.dtype | None = None,
        runtime_dtype: torch.dtype | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        overlay_specs: Sequence[tuple[Region, OverlayOp]] = (),
        overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]] = (),
        device: torch.device | str | None = None,
    ) -> None:
        r = _check_rank(rank)
        fd_name: CastDtype = _normalize_dtype_choice(
            factor_dtype, _CAST_DTYPES, "LowRankLinear.factor_dtype"
        )
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device=device,
        )
        if r > min(self.out_features, self.in_features):
            raise _rt_err(
                f"LowRankLinear rank {r} exceeds min(out_features, in_features)="
                f"{min(self.out_features, self.in_features)}"
            )
        self.rank = r
        self.factor_dtype: CastDtype = fd_name
        fd_torch = dtype_from_name(fd_name)
        self.register_buffer(
            "u",
            torch.empty((self.out_features, r), dtype=fd_torch, device=device),
        )
        self.register_buffer(
            "v",
            torch.empty((r, self.in_features), dtype=fd_torch, device=device),
        )

    def _default_module_dtype(self) -> torch.dtype:
        return self.u.dtype

    def _dequant_block_core(self, row_start: int, row_end: int) -> torch.Tensor:
        """Dequantize rows ``[row_start:row_end]`` without triggering ``exact_fp``'s pool probe.

        Callers must ensure gradual underflow has been verified (via
        :func:`arah._fpenv.check_gradual_underflow` or an enclosing :func:`arah._fpenv.exact_fp`).
        """
        self._check_row_bounds(row_start, row_end)
        rows = row_end - row_start
        dev = self.u.device
        if rows == 0 or self.in_features == 0:
            out_dt = self.compute_dtype or torch.float64
            return torch.empty((rows, self.in_features), dtype=out_dt, device=dev)
        u_cpu = self.u[row_start:row_end].detach().to("cpu")
        v_cpu = self.v.detach().to("cpu")
        if u_cpu.dtype == torch.float16:
            hi, lo = matmul_exact(u_cpu, v_cpu)
            sticky = torch.sign(lo)
            base_cpu = _apply_compute_dtype_device(hi, self.compute_dtype, sticky_sign=sticky)
        else:
            assert u_cpu.dtype == torch.bfloat16
            _refuse_nonfinite_tensor(u_cpu, "low_rank (u)")
            _refuse_nonfinite_tensor(v_cpu, "low_rank (v)")
            out_dt = self.compute_dtype or torch.float64
            base_cpu = torch.empty((rows, self.in_features), dtype=out_dt, device="cpu")
            j_tile = min(_BF16_MATMUL_TILE, max(1, self.block_bytes // (max(1, self.rank) * 8)))
            for i0 in range(0, rows, _BF16_MATMUL_TILE):
                i1 = min(rows, i0 + _BF16_MATMUL_TILE)
                u64_tile = u_cpu[i0:i1].to(torch.float64)
                for j0 in range(0, self.in_features, j_tile):
                    j1 = min(self.in_features, j0 + j_tile)
                    v64_tile = v_cpu[:, j0:j1].to(torch.float64)
                    exp = _matmul_exact_bf16_tile(u64_tile, v64_tile)
                    hi, sticky = _round_expansion_nearest_and_sticky(exp)
                    base_cpu[i0:i1, j0:j1] = _apply_compute_dtype_device(
                        hi, self.compute_dtype, sticky_sign=sticky
                    )
        base = base_cpu.to(dev) if dev.type != "cpu" else base_cpu
        return self._finalize_block_with_overlays(base, row_start, row_end)

    def dequant_block(self, row_start: int, row_end: int) -> torch.Tensor:
        check_gradual_underflow(pool=False)
        return self._dequant_block_core(row_start, row_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise _rt_err(
                f"LowRankLinear.forward expected a torch.Tensor, got {type(x).__name__}",
                code="compress.runtime",
            )
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise _rt_err(
                f"LowRankLinear expected input last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}",
                code="compress.runtime",
            )
        exec_dtype = self._exec_dtype(x)
        x_in = x if x.dtype == exec_dtype else x.to(exec_dtype)
        v_in = self.v if self.v.dtype == exec_dtype else self.v.to(exec_dtype)
        u_in = self.u if self.u.dtype == exec_dtype else self.u.to(exec_dtype)
        bias = self.bias
        b_in = None if bias is None else (bias if bias.dtype == exec_dtype else bias.to(exec_dtype))
        hidden = F.linear(x_in, v_in)
        out = F.linear(hidden, u_in, b_in)
        if self._overlay_specs and self.out_features > 0:
            check_gradual_underflow(pool=False)
            rows_per_block = self._rows_per_block()
            for r0 in range(0, self.out_features, rows_per_block):
                r1 = min(self.out_features, r0 + rows_per_block)
                if not _row_block_intersects_overlays(self._overlay_specs, r0, r1):
                    continue
                w_block = self._dequant_block_core(r0, r1)
                if w_block.dtype != exec_dtype:
                    w_block = (
                        _cast_exact_device(w_block, exec_dtype)
                        if w_block.dtype == torch.float64
                        else w_block.to(exec_dtype)
                    )
                b_slice = None if b_in is None else b_in[r0:r1]
                out[..., r0:r1] = F.linear(x_in, w_block, b_slice)
                del w_block
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, factor_dtype={self.factor_dtype!r}, "
            f"bias={self.bias is not None}, compute_dtype={self._compute_dtype_name}, "
            f"kernel={self.kernel!r}"
        )


CompressedLinear = (
    BF16Linear | FP16Linear | Int8ChannelLinear | Int8GroupLinear | Int4GroupLinear | LowRankLinear
)
_COMPRESSED_LINEAR_TYPES = (
    BF16Linear,
    FP16Linear,
    Int8ChannelLinear,
    Int8GroupLinear,
    Int4GroupLinear,
    LowRankLinear,
)


# --------------------------------------------------------------------------------------
# Model inspection, namespace mapping, and slot helpers


def _collect_persistent_slots(model: nn.Module) -> dict[str, tuple[nn.Module, str, bool]]:
    """Return ``{qualified_name: (owner_module, attr_name, is_param)}`` for every parameter and
    persistent buffer in ``model``, WITHOUT deduplicating shared/tied objects."""
    slots: dict[str, tuple[nn.Module, str, bool]] = {}
    for mod_path, mod in model.named_modules():
        prefix = f"{mod_path}." if mod_path else ""
        for attr, param in mod._parameters.items():
            if param is not None:
                slots[prefix + attr] = (mod, attr, True)
        non_pers = mod._non_persistent_buffers_set
        for attr, buf in mod._buffers.items():
            if buf is not None and attr not in non_pers:
                slots[prefix + attr] = (mod, attr, False)
    return slots


def _collect_non_persistent_buffers(model: nn.Module) -> dict[str, tuple[nn.Module, str]]:
    """Return ``{qualified_name: (owner_module, attr_name)}`` for every non-persistent buffer."""
    bufs: dict[str, tuple[nn.Module, str]] = {}
    for mod_path, mod in model.named_modules():
        prefix = f"{mod_path}." if mod_path else ""
        for attr in mod._non_persistent_buffers_set:
            buf = mod._buffers.get(attr)
            if buf is not None:
                bufs[prefix + attr] = (mod, attr)
    return bufs


def _get_slot_tensor(model: nn.Module, name: str) -> torch.Tensor:
    if "." in name:
        mod_path, attr = name.rsplit(".", 1)
        owner = model.get_submodule(mod_path)
    else:
        owner = model
        attr = name
    param = owner._parameters.get(attr)
    if param is not None:
        return param
    buf = owner._buffers.get(attr)
    if buf is not None:
        return buf
    val = getattr(owner, attr, None)
    if isinstance(val, torch.Tensor):
        return val
    raise _rt_err(f"tensor slot {name!r} not found on runtime model", path=name)


def _set_submodule(root: nn.Module, mod_path: str, replacement: nn.Module) -> nn.Module:
    if not mod_path:
        return replacement
    if "." in mod_path:
        parent_path, attr = mod_path.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent = root
        attr = mod_path
    setattr(parent, attr, replacement)
    return root


def _build_name_mapping(
    artifact: CompiledArtifact,
    model_slots: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map artifact active donor tensor names <-> model parameter/buffer names.

    Automatically strips ``compile_record["root"] + "."`` when the artifact was compiled from
    an unscoped donor with ``CompressionPlan(donor, root=...)`` while ``factory()`` produces
    the unscoped model hierarchy.
    """
    per_tensor = artifact.certificate.per_tensor
    root = artifact.compile_record.get("root")
    strip_prefix = ""
    if isinstance(root, str) and root:
        cand = root + "."
        if (
            per_tensor
            and all(n.startswith(cand) for n in per_tensor)
            and not any(k == root or k.startswith(cand) for k in model_slots)
        ):
            strip_prefix = cand

    art_to_model: dict[str, str] = {}
    model_to_art: dict[str, str] = {}
    for art_name in per_tensor:
        m_name = art_name[len(strip_prefix) :] if strip_prefix else art_name
        art_to_model[art_name] = m_name
        model_to_art[m_name] = art_name
    return art_to_model, model_to_art


def _resolve_canonical_art_name(artifact: CompiledArtifact, art_name: str) -> str:
    cur = art_name
    seen: set[str] = {cur}
    while True:
        fmt = artifact.certificate.per_tensor[cur].format
        if not isinstance(fmt, AliasOf):
            return cur
        nxt = fmt.name
        if nxt in seen or nxt not in artifact.certificate.per_tensor:
            raise _rt_err(
                f"invalid AliasOf chain from {art_name!r} to {nxt!r}",
                code="compress.tie",
                path=art_name,
            )
        seen.add(nxt)
        cur = nxt


def _compressed_linear_for_format(
    fmt: TensorFormat,
    *,
    in_features: int,
    out_features: int,
    bias: bool,
    runtime_dtype: torch.dtype | None,
    block_bytes: int,
    overlay_specs: Sequence[tuple[Region, OverlayOp]],
    overlay_shapes: Sequence[tuple[tuple[int, ...], torch.dtype]],
) -> CompressedLinear | None:
    """Return the replacement compressed linear module (on ``meta``) or ``None`` for Keep/Drop."""
    if isinstance(fmt, (Keep, Drop)):
        return None
    if isinstance(fmt, Cast):
        cls: type[BF16Linear] | type[FP16Linear] = (
            BF16Linear if fmt.dtype == "bfloat16" else FP16Linear
        )
        return cls(
            in_features,
            out_features,
            bias=bias,
            compute_dtype=fmt.compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device="meta",
        )
    if isinstance(fmt, Int8Channel):
        return Int8ChannelLinear(
            in_features,
            out_features,
            axis=fmt.axis,
            scale_dtype=fmt.scale_dtype,
            bias=bias,
            compute_dtype=fmt.compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device="meta",
        )
    if isinstance(fmt, Int8Group):
        return Int8GroupLinear(
            in_features,
            out_features,
            group_size=fmt.group,
            scale_dtype=fmt.scale_dtype,
            bias=bias,
            compute_dtype=fmt.compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device="meta",
        )
    if isinstance(fmt, Int4Group):
        return Int4GroupLinear(
            in_features,
            out_features,
            group_size=fmt.group,
            sym=fmt.sym,
            scale_dtype=fmt.scale_dtype,
            bias=bias,
            compute_dtype=fmt.compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device="meta",
        )
    if isinstance(fmt, LowRank):
        return LowRankLinear(
            in_features,
            out_features,
            rank=fmt.rank,
            factor_dtype=fmt.factor_dtype,
            bias=bias,
            compute_dtype=fmt.compute_dtype,
            runtime_dtype=runtime_dtype,
            block_bytes=block_bytes,
            overlay_specs=overlay_specs,
            overlay_shapes=overlay_shapes,
            device="meta",
        )
    raise AssertionError(f"unexpected canonical format {fmt!r}")  # pragma: no cover


def _packed_suffix_to_attr(fmt: TensorFormat) -> dict[str, str]:
    """Map artifact packed blob suffix -> compressed linear buffer attribute name."""
    if isinstance(fmt, Cast):
        return {"weight": "weight"}
    if isinstance(fmt, (Int8Channel, Int8Group)):
        return {"q": "qweight", "scale": "scale"}
    if isinstance(fmt, Int4Group):
        if fmt.sym:
            return {"q": "qweight", "scale": "scale"}
        return {"q": "qweight", "scale": "scale", "zero_point": "zero_point"}
    if isinstance(fmt, LowRank):
        return {"u": "u", "v": "v"}
    raise AssertionError(f"no packed linear attrs for {fmt!r}")  # pragma: no cover


def _canonical_device(device: str | torch.device) -> torch.device:
    if not isinstance(device, (str, torch.device)):
        raise _rt_err(f"device must be str or torch.device, got {type(device).__name__}")
    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise _rt_err(f"invalid target device {device!r}: {exc}") from None
    if dev.type == "meta":
        raise _rt_err(
            "build_runtime() cannot target the 'meta' device; choose 'cpu' or a real accelerator"
        )
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


# --------------------------------------------------------------------------------------
# build_runtime & load_compiled


def build_runtime(
    factory: Callable[[], nn.Module],
    artifact: CompiledArtifact,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    init_buffers: Callable[[nn.Module, torch.device], None] | None = None,
) -> nn.Module:
    """Build a runtime ``nn.Module`` from a verified :class:`~arah.compress.CompiledArtifact`.

    1. Runs ``factory()`` under ``with torch.device("meta"):`` so zero full FP32 weights are
       ever allocated on CPU or GPU.
    2. Verifies exact 1-to-1 coverage between the model's parameters + persistent buffers and
       the artifact's active donor tensors + embedded modules (missing or extra raises
       :class:`~arah.errors.CompressionError`).
    3. Swaps quantized / low-rank / bf16 / fp16 ``nn.Linear`` submodules by qualified name to
       :class:`Int8ChannelLinear`, :class:`Int8GroupLinear`, :class:`Int4GroupLinear`,
       :class:`LowRankLinear`, :class:`BF16Linear`, or :class:`FP16Linear`.
    4. Loads packed blobs directly onto ``device`` via
       ``load_state_dict(assign=True, strict=True)``.
    5. Optionally invokes ``init_buffers(model, target_device)`` so models with non-persistent
       buffers (RoPE tables, causal masks, etc.) can materialize them directly on ``device``.
    6. Restores every alias/tie group as the exact same Parameter/Tensor object and verifies by
       ``is`` identity (raising ``CompressionError(code="compress.tie")`` on any mismatch).
    7. Wraps ``Drop`` tensors in :class:`DroppedParameter` on ``"meta"`` so any read raises
       ``CompressionError(code="compress.dropped_read", path=name)``.
    8. Verifies zero uninitialized ``"meta"`` parameters or buffers (including non-persistent
       buffers) remain.
    """
    from arah.compress.artifact import (
        _OVERLAY_PREFIX,
        WEIGHTS_FILE,
        _open_artifact_dir_ro,
        _open_reg_in_dir,
        _read_tensor_from_fd,
    )
    from arah.compress.artifact import (
        CompiledArtifact as _CompiledArtifact,
    )
    from arah.donor._safetensors import read_safetensors_header

    if not callable(factory):
        raise _rt_err(f"factory must be callable, got {type(factory).__name__}")
    if not isinstance(artifact, _CompiledArtifact):
        raise _rt_err(f"artifact must be a CompiledArtifact, got {type(artifact).__name__}")
    if artifact.path is None:
        raise _rt_err("CompiledArtifact has no directory path on disk; write it before loading")
    target_device = _canonical_device(device)
    if dtype is not None and (
        not isinstance(dtype, torch.dtype) or dtype not in _VALID_RUNTIME_DTYPES
    ):
        raise _rt_err(
            f"dtype must be None or one of float16/bfloat16/float32/float64, got {dtype!r}"
        )
    blk_bytes = _check_block_bytes(block_bytes)
    if init_buffers is not None and not callable(init_buffers):
        raise _rt_err(f"init_buffers must be callable or None, got {type(init_buffers).__name__}")

    # 1. Construct skeleton on meta device (zero full-weight RAM/VRAM allocation).
    with torch.device("meta"):
        try:
            model = factory()
        except ArahError:
            raise
        except Exception as exc:
            raise _rt_err(
                f"factory() raised {type(exc).__name__}: {exc}",
                code="compress.runtime",
            ) from exc
    if not isinstance(model, nn.Module):
        raise _rt_err(f"factory() must return an torch.nn.Module, got {type(model).__name__}")

    # 2. Collect pre-swap parameters & persistent buffers and validate exact coverage.
    pre_slots = _collect_persistent_slots(model)
    art_to_model, model_to_art = _build_name_mapping(artifact, pre_slots)

    # Map embedded module slots (both canonical and internal aliases).
    embedded_slot_to_key: dict[
        str, tuple[str, str, str]
    ] = {}  # slot -> (prefix, canon_param, st_key)
    embedded_ties: list[tuple[str, str]] = []  # (alias_slot, canon_slot)
    for prefix, mod_spec in sorted(artifact.embedded_modules.items()):
        for param_name, schema in sorted(mod_spec.parameter_schema.items()):
            canon_slot = f"{prefix}.{param_name}"
            tm = mod_spec.tensors[param_name]
            embedded_slot_to_key[canon_slot] = (prefix, param_name, tm.key)
            for alias_param in schema["aliases"]:
                alias_slot = f"{prefix}.{alias_param}"
                embedded_slot_to_key[alias_slot] = (prefix, param_name, tm.key)
                embedded_ties.append((alias_slot, canon_slot))

    artifact_slots = set(model_to_art) | set(embedded_slot_to_key)
    model_slot_names = set(pre_slots)

    missing = sorted(model_slot_names - artifact_slots)
    if missing:
        raise _rt_err(
            f"runtime model has {len(missing)} parameter(s)/buffer(s) missing from compiled "
            f"artifact: {missing[:16]}",
            code="compress.missing",
            path=missing[0],
            hint="ensure factory() matches the compiled donor architecture and embedded modules",
        )
    extra = sorted(artifact_slots - model_slot_names)
    if extra:
        raise _rt_err(
            f"compiled artifact has {len(extra)} tensor(s) not present in runtime model: "
            f"{extra[:16]}",
            code="compress.extra",
            path=extra[0],
            hint="ensure factory() matches the compiled donor architecture and root",
        )

    # Resolve canonical artifact tensor for every active donor tensor and build tie groups.
    canon_art_of: dict[str, str] = {}
    tie_groups_art: dict[str, list[str]] = {}  # canon_art -> [member_model_names]
    donor_ties: list[tuple[str, str]] = []  # (alias_model_name, canon_model_name)
    for art_name in sorted(artifact.certificate.per_tensor):
        canon_art = _resolve_canonical_art_name(artifact, art_name)
        canon_art_of[art_name] = canon_art
        m_name = art_to_model[art_name]
        tie_groups_art.setdefault(canon_art, []).append(m_name)
        if art_name != canon_art:
            donor_ties.append((m_name, art_to_model[canon_art]))

    # 3. Identify nn.Linear submodules to swap to compressed/cast runtime modules.
    linear_swaps: list[tuple[str, nn.Linear, str, str]] = []  # (mod_path, lin, w_model, canon_art)
    swapped_weight_to_mod: dict[
        str, tuple[str, TensorFormat]
    ] = {}  # w_model -> (mod_path, canon_fmt)
    for mod_path, submod in list(model.named_modules()):
        if not isinstance(submod, nn.Linear):
            continue
        w_model = f"{mod_path}.weight" if mod_path else "weight"
        if w_model not in model_to_art:
            continue
        art_name = model_to_art[w_model]
        canon_art = canon_art_of[art_name]
        canon_entry = artifact.certificate.per_tensor[canon_art]
        canon_fmt = canon_entry.format
        want_shape = (submod.out_features, submod.in_features)
        if canon_entry.shape != want_shape:
            raise _rt_err(
                f"Linear {mod_path!r} expects weight shape {want_shape}, artifact has "
                f"{canon_entry.shape}",
                code="compress.shape_mismatch",
                path=w_model,
            )
        if not isinstance(canon_fmt, (Keep, Drop)):
            linear_swaps.append((mod_path, submod, w_model, canon_art))
            swapped_weight_to_mod[w_model] = (mod_path, canon_fmt)

    # Refuse quantized/low-rank formats on non-Linear tensors (no silent FP32 materialization).
    for art_name, entry in sorted(artifact.certificate.per_tensor.items()):
        m_name = art_to_model[art_name]
        canon_art = canon_art_of[art_name]
        canon_fmt = artifact.certificate.per_tensor[canon_art].format
        if m_name in swapped_weight_to_mod:
            continue
        if isinstance(canon_fmt, (Int8Channel, Int8Group, Int4Group, LowRank)):
            raise _rt_err(
                f"tensor {m_name!r} uses format {canon_fmt.kind!r} but is not an nn.Linear weight",
                code="compress.unsupported_layer",
                path=m_name,
                hint="use Keep or Cast for non-Linear tensors (e.g. Embedding, LayerNorm, Conv)",
            )
        # Validate shape of non-swapped slots against pre_slots.
        owner_pre, attr_pre, is_param_pre = pre_slots[m_name]
        pre_t = owner_pre._parameters[attr_pre] if is_param_pre else owner_pre._buffers[attr_pre]
        if pre_t is not None and tuple(pre_t.shape) != entry.shape:
            raise _rt_err(
                f"tensor {m_name!r} has model shape {tuple(pre_t.shape)}, artifact has "
                f"{entry.shape}",
                code="compress.shape_mismatch",
                path=m_name,
            )

    # Identify mixed Cast tie groups (swapped BF16Linear/FP16Linear + non-swapped e.g. Embedding).
    mixed_cast_canons: set[str] = set()
    for canon_art, members in sorted(tie_groups_art.items()):
        canon_entry = artifact.certificate.per_tensor[canon_art]
        canon_fmt = canon_entry.format
        if not isinstance(canon_fmt, Cast):
            continue
        any_sw = any(m in swapped_weight_to_mod for m in members)
        all_sw = all(m in swapped_weight_to_mod for m in members)
        if any_sw and not all_sw:
            if canon_fmt.compute_dtype is not None and canon_fmt.compute_dtype != canon_fmt.dtype:
                non_sw = [m for m in members if m not in swapped_weight_to_mod]
                raise _rt_err(
                    f"mixed tied Cast({canon_fmt.dtype!r}, "
                    f"compute_dtype={canon_fmt.compute_dtype!r}) group {members} cannot share "
                    f"one tensor between compressed nn.Linear and non-Linear slot {non_sw[0]!r} "
                    "with different effective dtypes",
                    code="compress.unsupported_layer",
                    path=non_sw[0],
                    hint=f"set compute_dtype={canon_fmt.dtype!r} (matching Cast.dtype) for tied "
                    "Cast Linear + non-Linear groups, or untie the weights",
                )
            mixed_cast_canons.add(canon_art)

    # Perform module swaps (all new modules live on meta device until load_state_dict).
    for mod_path, lin, _w_model, canon_art in linear_swaps:
        canon_entry = artifact.certificate.per_tensor[canon_art]
        canon_fmt = canon_entry.format
        if canon_art in mixed_cast_canons:
            # Mixed Cast tie groups bake overlays into shared_w (or refuse lossy
            # compute_dtype=None overlays in Step 4), preserving the Tensor Core fast path.
            ov_specs: tuple[tuple[Region, OverlayOp], ...] = ()
            ov_shapes: tuple[tuple[tuple[int, ...], torch.dtype], ...] = ()
        else:
            ov_dicts = artifact.overlays.get(canon_art, ())
            ov_specs = _parse_overlay_specs(ov_dicts) if ov_dicts else ()
            ov_shapes = tuple((s.shape, s.torch_dtype) for s in canon_entry.overlay_values)
        replacement = _compressed_linear_for_format(
            canon_fmt,
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=lin.bias is not None,
            runtime_dtype=dtype,
            block_bytes=blk_bytes,
            overlay_specs=ov_specs,
            overlay_shapes=ov_shapes,
        )
        assert replacement is not None
        model = _set_submodule(model, mod_path, replacement)

    # Inspect post-swap slots to know which slots are Parameters vs persistent Buffers.
    post_slots = _collect_persistent_slots(model)

    # 4. Stream packed blobs from weights.safetensors directly onto target_device (zero FP32 spike).
    verify_digests = artifact.verified == "full"
    state_dict: dict[str, torch.Tensor] = {}
    dropped_slots: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    dir_fd = _open_artifact_dir_ro(artifact.path)
    try:
        wfd = _open_reg_in_dir(dir_fd, WEIGHTS_FILE, WEIGHTS_FILE)
        try:
            try:
                header = read_safetensors_header(wfd, file=0)
            except ArahError as exc:
                raise CheckpointError(
                    f"{WEIGHTS_FILE}: invalid safetensors header: {exc}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                ) from None

            def _load_blob_cpu(
                st_key: str, want_dtype: torch.dtype, want_shape: tuple[int, ...], want_digest: str
            ) -> torch.Tensor:
                info = header.get(st_key)
                if info is None:
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: missing tensor {st_key!r}",
                        code="checkpoint.invalid",
                        path=st_key,
                    )
                if info.dtype != want_dtype or info.shape != want_shape:
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: {st_key!r} is {dtype_name(info.dtype)}{info.shape}, "
                        f"manifest expects {dtype_name(want_dtype)}{want_shape}",
                        code="checkpoint.invalid",
                        path=st_key,
                    )
                t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{st_key!r}]")
                if verify_digests:
                    got = digest(t)
                    if not hmac.compare_digest(got, want_digest):
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: {st_key!r} hashes to {got}, manifest expects "
                            f"{want_digest}",
                            code="checkpoint.invalid",
                            path=st_key,
                        )
                return t

            # Load each canonical active donor tensor once and share across its tie group.
            for canon_art, members in sorted(tie_groups_art.items()):
                entry = artifact.certificate.per_tensor[canon_art]
                fmt = entry.format
                if isinstance(fmt, Drop):
                    dt_t = dtype_from_name(entry.dtype)
                    for m_name in members:
                        dropped_slots[m_name] = (entry.shape, dt_t)
                        # Meta placeholder so strict load_state_dict validates every key
                        # without allocating any bytes.
                        state_dict[m_name] = torch.empty(entry.shape, dtype=dt_t, device="meta")
                    continue

                blobs_meta = artifact.packed_tensors[canon_art]
                ov_dicts = artifact.overlays.get(canon_art, ())
                ov_specs = _parse_overlay_specs(ov_dicts) if ov_dicts else ()

                # Check whether all members are multi-buffer compressed linears (Int8/Int4/LowRank),
                # Cast linears / non-linear tensors, or Keep tensors.
                any_swapped = any(m in swapped_weight_to_mod for m in members)
                if any_swapped and isinstance(fmt, (Int8Channel, Int8Group, Int4Group, LowRank)):
                    suf_to_attr = _packed_suffix_to_attr(fmt)
                    dev_blobs: dict[str, torch.Tensor] = {}
                    for suf, attr in suf_to_attr.items():
                        bm = blobs_meta[suf]
                        t_cpu = _load_blob_cpu(
                            bm.key, dtype_from_name(bm.dtype), bm.shape, bm.digest
                        )
                        dev_blobs[attr] = t_cpu.to(device=target_device)
                        del t_cpu
                    dev_overlays: list[torch.Tensor] = []
                    for idx, ov_spec in enumerate(entry.overlay_values):
                        ov_key = f"{_OVERLAY_PREFIX}{canon_art}/{idx}"
                        ov_cpu = _load_blob_cpu(
                            ov_key, ov_spec.torch_dtype, ov_spec.shape, ov_spec.digest
                        )
                        dev_overlays.append(ov_cpu.to(device=target_device))
                        del ov_cpu
                    for m_name in members:
                        mod_path, _ = swapped_weight_to_mod[m_name]
                        prefix = f"{mod_path}." if mod_path else ""
                        for attr, t_dev in dev_blobs.items():
                            state_dict[prefix + attr] = t_dev
                        for idx, ov_dev in enumerate(dev_overlays):
                            state_dict[f"{prefix}{_PACKED_OVERLAY_PREFIX}{idx}"] = ov_dev
                    continue

                # Single-tensor formats: Keep or Cast (including BF16Linear/FP16Linear and ties
                # between BF16Linear/FP16Linear and nn.Embedding!).
                assert isinstance(fmt, (Keep, Cast))
                bm = blobs_meta["weight"]
                t_cpu = _load_blob_cpu(bm.key, dtype_from_name(bm.dtype), bm.shape, bm.digest)

                if canon_art in mixed_cast_canons:
                    assert isinstance(fmt, Cast)
                    if ov_specs:
                        ov_blocks_cpu = [
                            _load_blob_cpu(
                                f"{_OVERLAY_PREFIX}{canon_art}/{idx}",
                                ov_spec.torch_dtype,
                                ov_spec.shape,
                                ov_spec.digest,
                            )
                            for idx, ov_spec in enumerate(entry.overlay_values)
                        ]
                        with exact_fp(user_code=False):
                            buf_f64 = _apply_overlays_full_f64(t_cpu, ov_specs, ov_blocks_cpu)
                            if fmt.compute_dtype == fmt.dtype:
                                t_cpu = _apply_compute_dtype(buf_f64, fmt.dtype, return_f64=False)
                            else:
                                # fmt.compute_dtype is None: bake only if overlays round-trip
                                # bit-exactly through fmt.dtype; otherwise refuse explicitly.
                                cand = _cast_exact_device(buf_f64, t_cpu.dtype)
                                if bool(cand.isfinite().all()) and _tensors_bit_equal(
                                    cand.to(torch.float64), buf_f64
                                ):
                                    t_cpu = cand
                                else:
                                    non_sw = [m for m in members if m not in swapped_weight_to_mod]
                                    raise _rt_err(
                                        f"mixed tied Cast({fmt.dtype!r}, compute_dtype=None) "
                                        f"group {members} has overlays that do not round-trip "
                                        f"bit-exactly through {fmt.dtype!r}; compressed nn.Linear "
                                        f"and non-Linear slot {non_sw[0]!r} cannot share two "
                                        "different effective values/dtypes",
                                        code="compress.unsupported_layer",
                                        path=non_sw[0],
                                        hint=f"set compute_dtype={fmt.dtype!r} to round overlays "
                                        f"into {fmt.dtype!r}, or untie the weights",
                                    )
                        del ov_blocks_cpu
                    t_dev = t_cpu.to(device=target_device)
                    del t_cpu
                    needs_param = any(post_slots[m][2] for m in members if m in post_slots)
                    shared_w: torch.Tensor = (
                        nn.Parameter(t_dev, requires_grad=False) if needs_param else t_dev
                    )
                    for m_name in members:
                        state_dict[m_name] = shared_w
                elif any_swapped:
                    # Purely swapped Cast linear(s) (BF16Linear / FP16Linear): native tensor +
                    # overlay buffers.
                    dev_overlays = []
                    for idx, ov_spec in enumerate(entry.overlay_values):
                        ov_key = f"{_OVERLAY_PREFIX}{canon_art}/{idx}"
                        ov_cpu = _load_blob_cpu(
                            ov_key, ov_spec.torch_dtype, ov_spec.shape, ov_spec.digest
                        )
                        dev_overlays.append(ov_cpu.to(device=target_device))
                        del ov_cpu
                    t_dev = t_cpu.to(device=target_device)
                    del t_cpu
                    needs_param = any(post_slots[m][2] for m in members if m in post_slots)
                    shared_w = nn.Parameter(t_dev, requires_grad=False) if needs_param else t_dev
                    for m_name in members:
                        state_dict[m_name] = shared_w
                        mod_path, _ = swapped_weight_to_mod[m_name]
                        prefix = f"{mod_path}." if mod_path else ""
                        for idx, ov_dev in enumerate(dev_overlays):
                            state_dict[f"{prefix}{_PACKED_OVERLAY_PREFIX}{idx}"] = ov_dev
                else:
                    # Non-swapped Keep / non-linear Cast: apply overlays & compute_dtype on CPU.
                    if ov_specs:
                        ov_blocks_cpu = [
                            _load_blob_cpu(
                                f"{_OVERLAY_PREFIX}{canon_art}/{idx}",
                                ov_spec.torch_dtype,
                                ov_spec.shape,
                                ov_spec.digest,
                            )
                            for idx, ov_spec in enumerate(entry.overlay_values)
                        ]
                        with exact_fp(user_code=False):
                            if fmt.compute_dtype is not None:
                                base_val = _apply_compute_dtype(
                                    t_cpu.to(torch.float64), fmt.compute_dtype, return_f64=False
                                )
                            else:
                                base_val = t_cpu
                            buf_f64 = _apply_overlays_full_f64(base_val, ov_specs, ov_blocks_cpu)
                            if fmt.compute_dtype is not None:
                                t_cpu = _apply_compute_dtype(
                                    buf_f64, fmt.compute_dtype, return_f64=False
                                )
                            elif t_cpu.dtype in (torch.float16, torch.bfloat16, torch.float32):
                                cand = _cast_exact_device(buf_f64, t_cpu.dtype)
                                if bool(cand.isfinite().all()) and _tensors_bit_equal(
                                    cand.to(torch.float64), buf_f64
                                ):
                                    t_cpu = cand
                                else:
                                    t_cpu = buf_f64
                            else:
                                t_cpu = buf_f64
                        del ov_blocks_cpu
                    elif fmt.compute_dtype is not None and t_cpu.dtype.is_floating_point:
                        want_cd = dtype_from_name(fmt.compute_dtype)
                        if t_cpu.dtype != want_cd:
                            with exact_fp(user_code=False):
                                t_cpu = _apply_compute_dtype(
                                    t_cpu.to(torch.float64), fmt.compute_dtype, return_f64=False
                                )
                    t_dev = t_cpu.to(device=target_device)
                    del t_cpu
                    needs_param = any(post_slots[m][2] for m in members if m in post_slots)
                    shared_t: torch.Tensor = (
                        nn.Parameter(t_dev, requires_grad=False) if needs_param else t_dev
                    )
                    for m_name in members:
                        state_dict[m_name] = shared_t

            # Load embedded module tensors onto target_device and bind internal aliases.
            for prefix, mod_spec in sorted(artifact.embedded_modules.items()):
                for param_name, schema in sorted(mod_spec.parameter_schema.items()):
                    tm = mod_spec.tensors[param_name]
                    want_dt = dtype_from_name(schema["dtype"])
                    want_sh = tuple(schema["shape"])
                    t_cpu = _load_blob_cpu(tm.key, want_dt, want_sh, tm.digest)
                    t_dev = t_cpu.to(device=target_device)
                    del t_cpu
                    group_slots = [f"{prefix}.{param_name}"] + [
                        f"{prefix}.{a}" for a in schema["aliases"]
                    ]
                    needs_param = any(post_slots[s][2] for s in group_slots if s in post_slots)
                    shared_emb: torch.Tensor = (
                        nn.Parameter(t_dev, requires_grad=False) if needs_param else t_dev
                    )
                    for slot in group_slots:
                        state_dict[slot] = shared_emb
        finally:
            os.close(wfd)
    finally:
        os.close(dir_fd)

    # 5. Assign loaded tensors directly onto the model without allocating FP32 copies.
    # Temporarily suspend arah.Module overwrite guards on embedded modules so
    # load_state_dict(..., assign=True, strict=True) validates and assigns the whole tree,
    # then restore and rebaseline their WeightRecords against the loaded tensors.
    from arah.module import _RECORDS

    saved_arah_recs: list[tuple[nn.Module, dict[str, Any]]] = []
    if artifact.embedded_modules:
        for prefix in sorted(artifact.embedded_modules):
            emb_root = model.get_submodule(prefix)
            for sub in emb_root.modules():
                recs = sub.__dict__.get(_RECORDS)
                if isinstance(recs, dict) and recs:
                    saved_arah_recs.append((sub, dict(recs)))
                    recs.clear()
    loaded_ok = False
    try:
        model.load_state_dict(state_dict, assign=True, strict=True)
        loaded_ok = True
    except RuntimeError as exc:
        raise _rt_err(
            f"failed to load compiled state_dict into runtime model: {exc}",
            code="compress.load",
        ) from exc
    finally:
        for sub, orig_recs in saved_arah_recs:
            recs = sub.__dict__.get(_RECORDS)
            if isinstance(recs, dict):
                if loaded_ok:
                    for attr_name, rec in orig_recs.items():
                        cur_t: torch.Tensor | None = sub._parameters.get(attr_name)
                        if cur_t is None:
                            cur_t = sub._buffers.get(attr_name)
                        if cur_t is not None:
                            recs[attr_name] = rec.rebaselined(
                                cur_t, digest(cur_t.detach().to("cpu"))
                            )
                        else:
                            recs[attr_name] = rec
                else:
                    recs.update(orig_recs)
        state_dict.clear()

    # 6. Install DroppedParameter sentinels for every Drop tensor (stays on meta, 0 bytes).
    for m_name, (sh, dt_t) in dropped_slots.items():
        owner, attr, is_param = post_slots[m_name]
        dp = DroppedParameter(m_name, sh, dt_t)
        if is_param:
            owner._parameters[attr] = dp
        else:
            owner._buffers[attr] = dp

    # 6b. Optionally materialize non-persistent buffers (RoPE tables, causal masks, etc.).
    if init_buffers is not None:
        try:
            init_buffers(model, target_device)
        except ArahError:
            raise
        except Exception as exc:
            raise _rt_err(
                f"init_buffers() raised {type(exc).__name__}: {exc}",
                code="compress.runtime",
            ) from exc

    # 7. Verify EVERY tie/alias group by exact `is` object identity.
    _verify_ties_internal(
        model,
        artifact,
        donor_ties=donor_ties,
        embedded_ties=embedded_ties,
        swapped_weight_to_mod=swapped_weight_to_mod,
        canon_art_of=canon_art_of,
        model_to_art=model_to_art,
    )

    # 8. Verify zero leftover meta tensors (except DroppedParameter) and exact device placement,
    # including ALL non-persistent buffers.
    final_slots = _collect_persistent_slots(model)
    for slot_name, (owner, attr, is_param) in sorted(final_slots.items()):
        t = owner._parameters[attr] if is_param else owner._buffers[attr]
        assert t is not None
        if isinstance(t, DroppedParameter):
            if slot_name not in dropped_slots:
                raise _rt_err(
                    f"unexpected DroppedParameter at {slot_name!r}",
                    code="compress.uninitialized",
                    path=slot_name,
                )
            if t.device.type != "meta":
                raise _rt_err(
                    f"DroppedParameter {slot_name!r} is on {t.device}, expected 'meta'",
                    code="compress.dropped",
                    path=slot_name,
                )
            continue
        if t.device.type == "meta":
            raise _rt_err(
                f"runtime tensor {slot_name!r} remained uninitialized on 'meta' device",
                code="compress.uninitialized",
                path=slot_name,
            )
        if t.device != target_device:
            raise _rt_err(
                f"runtime tensor {slot_name!r} is on {t.device}, expected {target_device}",
                code="compress.device",
                path=slot_name,
            )

    non_pers_bufs = _collect_non_persistent_buffers(model)
    for buf_name, (owner, attr) in sorted(non_pers_bufs.items()):
        buf = owner._buffers[attr]
        assert buf is not None
        if buf.device.type == "meta":
            raise _rt_err(
                f"non-persistent buffer {buf_name!r} remained uninitialized on 'meta' device",
                code="compress.uninitialized",
                path=buf_name,
                hint="pass init_buffers=lambda model, device: ... to build_runtime() or "
                "load_compiled() to materialize non-persistent buffers on the target device, "
                "or construct them on an explicit device inside factory()",
            )
        if buf.device != target_device:
            raise _rt_err(
                f"non-persistent buffer {buf_name!r} is on {buf.device}, expected {target_device}",
                code="compress.device",
                path=buf_name,
                hint="materialize non-persistent buffers on target_device inside init_buffers()",
            )

    return model


def _verify_ties_internal(
    model: nn.Module,
    artifact: CompiledArtifact,
    *,
    donor_ties: Sequence[tuple[str, str]],
    embedded_ties: Sequence[tuple[str, str]],
    swapped_weight_to_mod: Mapping[str, tuple[str, TensorFormat]],
    canon_art_of: Mapping[str, str],
    model_to_art: Mapping[str, str],
) -> None:
    """Verify every alias/tie pair shares the exact same Parameter/Tensor object(s) by ``is``."""
    group_members: dict[str, set[str]] = {}
    for alias_m, canon_m in donor_ties:
        grp = group_members.setdefault(canon_m, {canon_m})
        grp.add(alias_m)
    baked_mixed_cast_canons: set[str] = set()
    for canon_m, grp in group_members.items():
        canon_art = canon_art_of[model_to_art[canon_m]]
        canon_entry = artifact.certificate.per_tensor[canon_art]
        if (
            isinstance(canon_entry.format, Cast)
            and canon_entry.overlays_count > 0
            and any(m in swapped_weight_to_mod for m in grp)
            and not all(m in swapped_weight_to_mod for m in grp)
        ):
            baked_mixed_cast_canons.add(canon_art)

    for alias_m, canon_m in donor_ties:
        canon_art = canon_art_of[model_to_art[canon_m]]
        canon_entry = artifact.certificate.per_tensor[canon_art]
        canon_fmt = canon_entry.format
        alias_swapped = alias_m in swapped_weight_to_mod
        canon_swapped = canon_m in swapped_weight_to_mod
        if alias_swapped and canon_swapped:
            a_mod_path, _ = swapped_weight_to_mod[alias_m]
            c_mod_path, _ = swapped_weight_to_mod[canon_m]
            a_mod = model if not a_mod_path else model.get_submodule(a_mod_path)
            c_mod = model if not c_mod_path else model.get_submodule(c_mod_path)
            if type(a_mod) is not type(c_mod):
                raise _rt_err(
                    f"tied linear modules {a_mod_path!r} ({type(a_mod).__name__}) and "
                    f"{c_mod_path!r} ({type(c_mod).__name__}) have mismatched runtime types",
                    code="compress.tie",
                    path=alias_m,
                )
            ov_count = 0 if canon_art in baked_mixed_cast_canons else canon_entry.overlays_count
            attrs = list(_packed_suffix_to_attr(canon_fmt).values()) + [
                f"{_PACKED_OVERLAY_PREFIX}{i}" for i in range(ov_count)
            ]
            for attr in attrs:
                a_t = getattr(a_mod, attr, None)
                c_t = getattr(c_mod, attr, None)
                if a_t is None or c_t is None or a_t is not c_t:
                    raise _rt_err(
                        f"tie identity broken on {alias_m!r} (buffer {attr!r}) vs canonical "
                        f"{canon_m!r}",
                        code="compress.tie",
                        path=alias_m,
                        hint="tied tensors must reference the exact same Tensor/Parameter object",
                    )
        elif alias_swapped != canon_swapped and not isinstance(canon_fmt, Cast):
            raise _rt_err(
                f"tie identity broken between {alias_m!r} and canonical {canon_m!r}: "
                "one member is a packed compressed linear and the other is not",
                code="compress.tie",
                path=alias_m,
                hint="tied quantized/low-rank layers must share the same compressed linear type",
            )
        else:
            a_t = _get_slot_tensor(model, alias_m)
            c_t = _get_slot_tensor(model, canon_m)
            if a_t is not c_t:
                raise _rt_err(
                    f"tie identity broken between {alias_m!r} and canonical {canon_m!r}",
                    code="compress.tie",
                    path=alias_m,
                    hint="tied tensors must reference the exact same Parameter/Tensor object",
                )

    for alias_s, canon_s in embedded_ties:
        a_t = _get_slot_tensor(model, alias_s)
        c_t = _get_slot_tensor(model, canon_s)
        if a_t is not c_t:
            raise _rt_err(
                f"embedded module tie identity broken between {alias_s!r} and {canon_s!r}",
                code="compress.tie",
                path=alias_s,
            )


def load_compiled(
    dest_dir: str | os.PathLike[str],
    factory: Callable[[], nn.Module],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    verify: Literal["full", "header"] = "full",
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None = None,
    budget: EvalBudget | None = None,
    init_buffers: Callable[[nn.Module, torch.device], None] | None = None,
) -> nn.Module:
    """Read a compiled artifact from ``dest_dir`` and construct its runtime ``nn.Module``."""
    from arah.compress.artifact import read_compiled

    if init_buffers is not None and not callable(init_buffers):
        raise _rt_err(f"init_buffers must be callable or None, got {type(init_buffers).__name__}")
    artifact = read_compiled(dest_dir, verify=verify, donors=donors, budget=budget)
    return build_runtime(
        factory,
        artifact,
        device=device,
        dtype=dtype,
        block_bytes=block_bytes,
        init_buffers=init_buffers,
    )


# --------------------------------------------------------------------------------------
# Amendment A & D verification: verify_runtime_effective


def _tensors_bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact bit-for-bit equality check on two CPU tensors (distinguishes -0.0 and +0.0)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    ab = a.detach().to("cpu").contiguous().view(-1).view(torch.uint8)
    bb = b.detach().to("cpu").contiguous().view(-1).view(torch.uint8)
    return torch.equal(ab, bb)


def _certified_reference_tensor(
    artifact: CompiledArtifact,
    art_name: str,
    *,
    weights_handle: ArtifactWeightsHandle | None = None,
) -> torch.Tensor:
    """Reconstruct Task 8's exact certified weight tensor (including Task 9 overlays)."""
    entry = artifact.certificate.per_tensor[art_name]
    fmt = entry.format
    spec = TensorSpec(entry.shape, dtype_from_name(entry.dtype))
    if weights_handle is not None:
        packed = artifact.load_packed_from_handle(weights_handle, art_name, verify_digest=True)
    else:
        packed = artifact.load_packed(art_name, verify_digest=True)
    ref = unpack(fmt, packed, spec)
    if entry.overlays_count > 0:
        ov_specs = _parse_overlay_specs(artifact.overlays[art_name])
        if weights_handle is not None:
            ov_blocks = artifact.load_overlays_from_handle(
                weights_handle, art_name, verify_digest=True
            )
        else:
            ov_blocks = artifact.load_overlays(art_name, verify_digest=True)
        with exact_fp(user_code=False):
            buf_f64 = _apply_overlays_full_f64(ref, ov_specs, ov_blocks)
            ref = _apply_compute_dtype(buf_f64, fmt.compute_dtype, return_f64=False)
    return ref


def _expected_compressed_linear_cls(fmt: TensorFormat) -> type[_CompressedLinearBase] | None:
    if isinstance(fmt, Cast):
        return BF16Linear if fmt.dtype == "bfloat16" else FP16Linear
    if isinstance(fmt, Int8Channel):
        return Int8ChannelLinear
    if isinstance(fmt, Int8Group):
        return Int8GroupLinear
    if isinstance(fmt, Int4Group):
        return Int4GroupLinear
    if isinstance(fmt, LowRank):
        return LowRankLinear
    return None


def _verify_compressed_linear_config(
    mod: CompressedLinear,
    fmt: TensorFormat,
    entry: TensorCertEntry,
    expected_ov_specs: tuple[tuple[Region, OverlayOp], ...],
    m_name: str,
) -> str | None:
    """Verify a runtime compressed linear module's type, shape, format config, and overlays."""
    expected_cls = _expected_compressed_linear_cls(fmt)
    if expected_cls is None or type(mod) is not expected_cls:
        want_name = "non-compressed" if expected_cls is None else expected_cls.__name__
        return (
            f"runtime layer {m_name!r} has type {type(mod).__name__}, "
            f"certificate format {fmt.kind!r} expects {want_name}"
        )
    if (mod.out_features, mod.in_features) != entry.shape:
        return (
            f"runtime layer {m_name!r} has shape {(mod.out_features, mod.in_features)}, "
            f"certificate has {entry.shape}"
        )
    want_cd = None if fmt.compute_dtype is None else dtype_from_name(fmt.compute_dtype)
    if mod.compute_dtype != want_cd or mod._compute_dtype_name != fmt.compute_dtype:
        return (
            f"runtime layer {m_name!r} has compute_dtype="
            f"({mod._compute_dtype_name!r}, {mod.compute_dtype}), "
            f"certificate expects ({fmt.compute_dtype!r}, {want_cd})"
        )
    if isinstance(fmt, Int8Channel):
        assert isinstance(mod, Int8ChannelLinear)
        if mod.axis != fmt.axis or mod.scale_dtype != fmt.scale_dtype:
            return (
                f"runtime layer {m_name!r} has Int8Channel(axis={mod.axis}, "
                f"scale_dtype={mod.scale_dtype!r}), certificate expects "
                f"(axis={fmt.axis}, scale_dtype={fmt.scale_dtype!r})"
            )
    elif isinstance(fmt, Int8Group):
        assert isinstance(mod, Int8GroupLinear)
        if mod.group_size != fmt.group or mod.scale_dtype != fmt.scale_dtype:
            return (
                f"runtime layer {m_name!r} has Int8Group(group_size={mod.group_size}, "
                f"scale_dtype={mod.scale_dtype!r}), certificate expects "
                f"(group_size={fmt.group}, scale_dtype={fmt.scale_dtype!r})"
            )
    elif isinstance(fmt, Int4Group):
        assert isinstance(mod, Int4GroupLinear)
        if mod.group_size != fmt.group or mod.sym != fmt.sym or mod.scale_dtype != fmt.scale_dtype:
            return (
                f"runtime layer {m_name!r} has Int4Group(group_size={mod.group_size}, "
                f"sym={mod.sym}, scale_dtype={mod.scale_dtype!r}), certificate expects "
                f"(group_size={fmt.group}, sym={fmt.sym}, scale_dtype={fmt.scale_dtype!r})"
            )
    elif isinstance(fmt, LowRank):
        assert isinstance(mod, LowRankLinear)
        if mod.rank != fmt.rank or mod.factor_dtype != fmt.factor_dtype:
            return (
                f"runtime layer {m_name!r} has LowRank(rank={mod.rank}, "
                f"factor_dtype={mod.factor_dtype!r}), certificate expects "
                f"(rank={fmt.rank}, factor_dtype={fmt.factor_dtype!r})"
            )
    if mod._overlay_specs != expected_ov_specs:
        return (
            f"runtime layer {m_name!r} has {len(mod._overlay_specs)} overlay spec(s) that do not "
            f"match certificate ({len(expected_ov_specs)} expected)"
        )
    for i in range(len(expected_ov_specs)):
        buf = mod._buffers.get(f"{_PACKED_OVERLAY_PREFIX}{i}")
        if buf is None:
            return f"runtime layer {m_name!r} is missing overlay buffer {_PACKED_OVERLAY_PREFIX}{i}"
    extra_ov = f"{_PACKED_OVERLAY_PREFIX}{len(expected_ov_specs)}"
    if extra_ov in mod._buffers and mod._buffers[extra_ov] is not None:
        return f"runtime layer {m_name!r} has unexpected extra overlay buffer {extra_ov!r}"
    return None


def verify_runtime_effective(
    model: nn.Module,
    artifact: CompiledArtifact,
    *,
    raise_on_mismatch: bool = True,
) -> bool:
    """Verify Amendment A bit-for-bit runtime weight equality and tie/drop invariants (Amendment D).

    Checks EVERY tensor in ``artifact.certificate.per_tensor`` (including every ``AliasOf``
    member):

    * Every compressed linear layer (:class:`BF16Linear`, :class:`FP16Linear`,
      :class:`Int8ChannelLinear`, :class:`Int8GroupLinear`, :class:`Int4GroupLinear`,
      :class:`LowRankLinear`) is checked for exact format configuration, reconstructed row-block
      by row-block via :meth:`dequant_block`, and compared **bit-for-bit** against Task 8's
      certified :func:`~arah.compress.formats.unpack` tensor (with any Task 9 overlays applied).
    * Every non-linear materialized tensor matches its certified value bit-for-bit.
    * Every ``AliasOf`` tie group maintains exact ``is`` object identity AND passes full config /
      bit-for-bit verification on every alias member.
    * Every ``Drop`` tensor is a :class:`DroppedParameter` staying on ``"meta"``.

    Returns ``True`` when every check passes. When a mismatch is detected, raises
    :class:`~arah.errors.CompressionError` (``code="compress.runtime_mismatch"`` or
    ``"compress.tie"``) if ``raise_on_mismatch=True`` (default), or returns ``False`` if
    ``raise_on_mismatch=False``.
    """
    from arah.compress.artifact import CompiledArtifact as _CompiledArtifact

    if not isinstance(model, nn.Module):
        raise _rt_err(f"model must be an torch.nn.Module, got {type(model).__name__}")
    if not isinstance(artifact, _CompiledArtifact):
        raise _rt_err(f"artifact must be a CompiledArtifact, got {type(artifact).__name__}")
    if artifact.path is None:
        raise _rt_err("CompiledArtifact has no directory path on disk")
    if type(raise_on_mismatch) is not bool:
        raise _rt_err(f"raise_on_mismatch must be a bool, got {raise_on_mismatch!r}")

    def _fail(
        msg: str, *, code: str = "compress.runtime_mismatch", path: str | None = None
    ) -> bool:
        if raise_on_mismatch:
            raise _rt_err(msg, code=code, path=path)
        return False

    # Build module-level map of compressed linear modules and name mapping.
    compressed_mods: dict[str, CompressedLinear] = {}
    for mod_path, submod in model.named_modules():
        if isinstance(submod, _COMPRESSED_LINEAR_TYPES):
            w_name = f"{mod_path}.weight" if mod_path else "weight"
            compressed_mods[w_name] = submod

    slots = _collect_persistent_slots(model)
    slot_keys_for_map: dict[str, Any] = dict(slots)
    for w_name in compressed_mods:
        slot_keys_for_map.setdefault(w_name, None)

    art_to_model, model_to_art = _build_name_mapping(artifact, slot_keys_for_map)

    canon_art_of: dict[str, str] = {}
    members_by_canon: dict[str, list[str]] = {}
    donor_ties: list[tuple[str, str]] = []
    swapped_weight_to_mod: dict[str, tuple[str, TensorFormat]] = {}
    for art_name in sorted(artifact.certificate.per_tensor):
        canon_art = _resolve_canonical_art_name(artifact, art_name)
        canon_art_of[art_name] = canon_art
        members_by_canon.setdefault(canon_art, []).append(art_name)
        m_name = art_to_model[art_name]
        if art_name != canon_art:
            donor_ties.append((m_name, art_to_model[canon_art]))
        if m_name in compressed_mods:
            mod_path = m_name[: -len(".weight")] if m_name.endswith(".weight") else ""
            swapped_weight_to_mod[m_name] = (
                mod_path,
                artifact.certificate.per_tensor[canon_art].format,
            )

    embedded_ties: list[tuple[str, str]] = []
    for prefix, mod_spec in sorted(artifact.embedded_modules.items()):
        for param_name, schema in sorted(mod_spec.parameter_schema.items()):
            canon_slot = f"{prefix}.{param_name}"
            for alias_param in schema["aliases"]:
                embedded_ties.append((f"{prefix}.{alias_param}", canon_slot))

    # 1. Verify ties.
    try:
        _verify_ties_internal(
            model,
            artifact,
            donor_ties=donor_ties,
            embedded_ties=embedded_ties,
            swapped_weight_to_mod=swapped_weight_to_mod,
            canon_art_of=canon_art_of,
            model_to_art=model_to_art,
        )
    except CompressionError:
        if raise_on_mismatch:
            raise
        return False

    # 2. Verify EVERY active donor tensor (including every AliasOf member) against Task 8's
    # certified value bit-for-bit under torch.no_grad(), one single outer exact_fp guard, and
    # one shared weights.safetensors handle (O(T) header parses instead of O(T^2)).
    with torch.no_grad(), exact_fp(user_code=False), artifact.open_weights() as weights_handle:
        for canon_art, art_members in sorted(members_by_canon.items()):
            canon_entry = artifact.certificate.per_tensor[canon_art]
            canon_fmt = canon_entry.format
            if isinstance(canon_fmt, Drop):
                for art_name in art_members:
                    m_name = art_to_model[art_name]
                    try:
                        t = _get_slot_tensor(model, m_name)
                    except CompressionError as exc:
                        return _fail(str(exc), path=m_name)
                    if not isinstance(t, DroppedParameter) or t.device.type != "meta":
                        return _fail(
                            f"dropped tensor {m_name!r} must be a DroppedParameter on 'meta', "
                            f"got {type(t).__name__} on {t.device}",
                            code="compress.dropped",
                            path=m_name,
                        )
                continue

            model_members = [art_to_model[a] for a in art_members]
            is_baked_mixed_cast = (
                isinstance(canon_fmt, Cast)
                and canon_entry.overlays_count > 0
                and any(m in compressed_mods for m in model_members)
                and not all(m in compressed_mods for m in model_members)
            )
            expected_ov_specs: tuple[tuple[Region, OverlayOp], ...] = (
                ()
                if is_baked_mixed_cast or canon_entry.overlays_count == 0
                else _parse_overlay_specs(artifact.overlays[canon_art])
            )

            # Fast direct path for Keep / native Cast tensors with zero overlays and native
            # compute_dtype (or None): verify disk blob digest once via weights_handle and
            # compare runtime tensors directly via streaming digest(t) without promoting to
            # FP64 on CUDA.
            bm_weight = (
                artifact.packed_tensors[canon_art].get("weight")
                if isinstance(canon_fmt, (Keep, Cast))
                else None
            )
            native_direct = (
                bm_weight is not None
                and canon_entry.overlays_count == 0
                and (canon_fmt.compute_dtype is None or canon_fmt.compute_dtype == bm_weight.dtype)
            )
            if native_direct:
                assert bm_weight is not None
                want_dt = dtype_from_name(bm_weight.dtype)
                want_sh = bm_weight.shape
                want_dg = bm_weight.digest
                # Verify disk blob integrity once against manifest digest without keeping an FP64
                # copy resident.
                packed_disk = artifact.load_packed_from_handle(
                    weights_handle, canon_art, verify_digest=True
                )
                ref_lazy: torch.Tensor | None = None
                for art_name in art_members:
                    m_name = art_to_model[art_name]
                    if m_name in compressed_mods:
                        mod = compressed_mods[m_name]
                        cfg_err = _verify_compressed_linear_config(
                            mod, canon_fmt, canon_entry, expected_ov_specs, m_name
                        )
                        if cfg_err is not None:
                            return _fail(cfg_err, path=m_name)
                        assert isinstance(mod, _NativeCastLinear)
                        w_live = mod.weight
                        if w_live.device.type == "meta":
                            return _fail(
                                f"runtime layer {m_name!r} weight is on 'meta' device",
                                path=m_name,
                            )
                        if w_live.dtype != want_dt or tuple(w_live.shape) != want_sh:
                            return _fail(
                                f"Amendment A bit-for-bit mismatch on {m_name!r} "
                                f"(runtime {dtype_name(w_live.dtype)}{tuple(w_live.shape)} vs "
                                f"certified {bm_weight.dtype}{want_sh})",
                                path=m_name,
                            )
                        if not hmac.compare_digest(digest(w_live), want_dg):
                            return _fail(
                                f"Amendment A bit-for-bit mismatch on {m_name!r} "
                                f"(runtime weight digest disagrees with certified packed blob)",
                                path=m_name,
                            )
                    else:
                        try:
                            actual = _get_slot_tensor(model, m_name)
                        except CompressionError as exc:
                            return _fail(str(exc), path=m_name)
                        if actual.device.type == "meta":
                            return _fail(
                                f"runtime tensor {m_name!r} is on 'meta' device",
                                path=m_name,
                            )
                        if actual.dtype == want_dt and tuple(actual.shape) == want_sh:
                            if not hmac.compare_digest(digest(actual), want_dg):
                                return _fail(
                                    f"Amendment A bit-for-bit mismatch on non-linear tensor "
                                    f"{m_name!r} (runtime digest disagrees with certified blob)",
                                    path=m_name,
                                )
                        else:
                            if ref_lazy is None:
                                spec_k = TensorSpec(
                                    canon_entry.shape, dtype_from_name(canon_entry.dtype)
                                )
                                ref_lazy = unpack(canon_fmt, packed_disk, spec_k)
                            actual_cpu = actual.detach().to("cpu")
                            if (
                                canon_fmt.compute_dtype is None
                                and ref_lazy.dtype == torch.float64
                                and actual_cpu.dtype.is_floating_point
                            ):
                                cmp_actual = actual_cpu.to(torch.float64)
                            else:
                                cmp_actual = actual_cpu
                            if not _tensors_bit_equal(cmp_actual, ref_lazy):
                                return _fail(
                                    f"Amendment A bit-for-bit mismatch on non-linear tensor "
                                    f"{m_name!r} (runtime "
                                    f"{dtype_name(cmp_actual.dtype)}{tuple(cmp_actual.shape)} vs "
                                    f"certified {dtype_name(ref_lazy.dtype)}"
                                    f"{tuple(ref_lazy.shape)})",
                                    path=m_name,
                                )
                del packed_disk
                del ref_lazy
                continue

            ref = _certified_reference_tensor(artifact, canon_art, weights_handle=weights_handle)
            for art_name in art_members:
                m_name = art_to_model[art_name]
                if m_name in compressed_mods:
                    mod = compressed_mods[m_name]
                    cfg_err = _verify_compressed_linear_config(
                        mod, canon_fmt, canon_entry, expected_ov_specs, m_name
                    )
                    if cfg_err is not None:
                        return _fail(cfg_err, path=m_name)
                    if mod.out_features == 0:
                        blk = mod.dequant_block(0, 0)
                        if blk.device.type == "meta" or not _tensors_bit_equal(blk, ref):
                            return _fail(
                                f"runtime layer {m_name!r} empty block mismatch "
                                f"({blk.dtype}{tuple(blk.shape)} vs {ref.dtype}{tuple(ref.shape)})",
                                path=m_name,
                            )
                        continue
                    step = mod._rows_per_block()
                    for r0 in range(0, mod.out_features, step):
                        r1 = min(mod.out_features, r0 + step)
                        blk = mod.dequant_block(r0, r1)
                        if blk.device.type == "meta":
                            return _fail(
                                f"runtime layer {m_name!r} produced a 'meta' block at [{r0}:{r1}]",
                                path=m_name,
                            )
                        ref_slice = ref[r0:r1]
                        if not _tensors_bit_equal(blk, ref_slice):
                            return _fail(
                                f"Amendment A bit-for-bit mismatch on {m_name!r} rows [{r0}:{r1}] "
                                f"(runtime {dtype_name(blk.dtype)}{tuple(blk.shape)} vs certified "
                                f"{dtype_name(ref_slice.dtype)}{tuple(ref_slice.shape)})",
                                path=m_name,
                            )
                        del blk
                else:
                    if isinstance(canon_fmt, (Int8Channel, Int8Group, Int4Group, LowRank)):
                        return _fail(
                            f"tensor {m_name!r} uses format {canon_fmt.kind!r} but is not a "
                            "compressed linear module",
                            path=m_name,
                        )
                    try:
                        actual = _get_slot_tensor(model, m_name)
                    except CompressionError as exc:
                        return _fail(str(exc), path=m_name)
                    if actual.device.type == "meta":
                        return _fail(
                            f"runtime tensor {m_name!r} is on 'meta' device",
                            path=m_name,
                        )
                    actual_cpu = actual.detach().to("cpu")
                    if (
                        canon_fmt.compute_dtype is None
                        and ref.dtype == torch.float64
                        and actual_cpu.dtype.is_floating_point
                    ):
                        cmp_actual = actual_cpu.to(torch.float64)
                    else:
                        cmp_actual = actual_cpu
                    if not _tensors_bit_equal(cmp_actual, ref):
                        return _fail(
                            f"Amendment A bit-for-bit mismatch on non-linear tensor {m_name!r} "
                            f"(runtime {dtype_name(cmp_actual.dtype)}{tuple(cmp_actual.shape)} vs "
                            f"certified {dtype_name(ref.dtype)}{tuple(ref.shape)})",
                            path=m_name,
                        )
            del ref

        # 3. Verify embedded module tensors against manifest digests (streaming, no full GPU copy).
        for prefix, mod_spec in sorted(artifact.embedded_modules.items()):
            for param_name, tm in sorted(mod_spec.tensors.items()):
                slot = f"{prefix}.{param_name}"
                try:
                    actual = _get_slot_tensor(model, slot)
                except CompressionError as exc:
                    return _fail(str(exc), path=slot)
                if actual.device.type == "meta":
                    return _fail(
                        f"embedded tensor {slot!r} is on 'meta' device",
                        path=slot,
                    )
                got_dg = digest(actual)
                if not hmac.compare_digest(got_dg, tm.digest):
                    return _fail(
                        f"embedded tensor {slot!r} hashes to {got_dg}, "
                        f"manifest expects {tm.digest}",
                        path=slot,
                    )

    return True
