"""Exact, single-rounding cast of a float64 tensor to any supported dtype.

:func:`cast_exact` is the only rounding step between float64 evaluation and a stored weight.
Rules (nothing is rounded or clamped silently; a refusal raises
:class:`~arah.errors.RecipeError` naming the first offending element, row-major, and its
value):

* float targets are correctly rounded (round to nearest, ties to even). torch's own float64
  to float16/bfloat16/float8 cast rounds twice (through float32), so float64 is first rounded
  to odd in float32; rounding that to any format with at least two fewer significand bits is
  then exact (Boldo and Melquiond, "When double rounding is odd", 2005);
* a finite value whose round-to-nearest leaves the finite range of the target overflows and
  is refused (for example ``1e5`` into float16). Values that round down to the largest
  finite value are fine. torch saturates some float8 casts, so the limit is computed
  explicitly: ``fmax + ulp(fmax) / 2``, where a tie at the limit overflows only if ``fmax``
  has an odd significand;
* an infinity is kept for dtypes that have infinities and refused for those that do not
  (``float8_e4m3fn``, ``float8_e4m3fnuz``, ``float8_e5m2fnuz``);
* integer and bool targets need every value to be exactly representable: finite, integral,
  in range; bool takes only 0.0 and 1.0;
* every NaN in a float result is the canonical NaN of its dtype
  (:data:`arah._nan.CANONICAL_NAN_BITS`).

Correct rounding needs gradual underflow; :func:`cast_exact` refuses to run with subnormals
flushed (:mod:`arah._fpenv`).
"""

from __future__ import annotations

import math

import torch

from arah._fpenv import exact_fp
from arah._nan import canonical_nan, canonicalize_nan
from arah.errors import RecipeError
from arah.tensor_id import dtype_name

__all__ = ["CAST_CHUNK_ELEMENTS", "CAST_SCRATCH_BYTES", "cast_exact"]

# Float dtypes that have no infinity: an infinite value cannot be stored in them.
_NO_INF = frozenset(
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
)
# Float dtypes whose float64 cast torch rounds twice (through float32).
_NARROW = frozenset(
    {torch.float16, torch.bfloat16}
    | {
        getattr(torch, n)
        for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
        if hasattr(torch, n)
    }
)


CAST_CHUNK_ELEMENTS = 1 << 20
"""Elements cast per chunk: the cast's scratch memory is bounded by a few bytes per element
of one chunk, whatever the tensor size (the output itself is allocated once)."""

CAST_SCRATCH_BYTES = 48 * CAST_CHUNK_ELEMENTS
"""Upper bound of the cast's per-chunk scratch memory (used by the cost estimate)."""


def _unravel(pos: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for d in reversed(shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _refuse(
    piece: torch.Tensor,
    mask: torch.Tensor,
    dtype: torch.dtype,
    why: str,
    offset: int,
    shape: tuple[int, ...],
) -> None:
    """Raise for the first True of ``mask`` (a flat chunk starting at ``offset``)."""
    hits = mask.nonzero()
    if hits.numel() == 0:
        return
    local = int(hits[0, 0])
    v = float(piece[local].item())
    idx = _unravel(offset + local, shape)
    raise RecipeError(
        f"element {idx} = {v.hex()} ({v!r}) {why} {dtype_name(dtype)}; arah never rounds or "
        "saturates silently: change the authored value or choose another dtype"
    )


def _overflow_mask(buf: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Finite values that round to nearest beyond the largest finite value of ``dtype``."""
    fmax = torch.finfo(dtype).max
    _, e = math.frexp(fmax)
    ulp = math.ldexp(torch.finfo(dtype).eps, e - 1)
    limit = fmax + ulp / 2  # exact in float64 for every supported dtype
    mag = buf.abs()
    over = mag > limit
    if (fmax / ulp) % 2 == 1:  # a tie at the limit goes to the even neighbour beyond fmax
        over |= mag == limit
    return over & buf.isfinite()


def _round_to_odd_f32(x: torch.Tensor) -> torch.Tensor:
    """float64 -> float32 rounding to odd (inexact results get an odd last bit)."""
    y = x.to(torch.float32)
    inexact = x.isfinite() & (y.double() != x)
    fix = inexact & ((y.view(torch.int32) & 1) == 0)
    if bool(fix.any()):
        toward = torch.where(x > y.double(), float("inf"), float("-inf")).to(torch.float32)
        y = torch.where(fix, torch.nextafter(y, toward), y)
    return y


def _cast_piece(
    piece: torch.Tensor, dtype: torch.dtype, offset: int, shape: tuple[int, ...]
) -> torch.Tensor:
    """Cast one flat float64 chunk (refusals name their index in ``shape``)."""
    if dtype == torch.bool:
        bad = ~((piece == 0) | (piece == 1))
        _refuse(piece, bad, dtype, "is not exactly representable in", offset, shape)
        return piece.to(dtype)
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        lo, hi_excl = float(info.min), float(info.max) + 1.0  # powers of two: exact
        ok = piece.isfinite() & (piece == piece.trunc()) & (piece >= lo) & (piece < hi_excl)
        _refuse(piece, ~ok, dtype, "is not exactly representable in", offset, shape)
        return piece.to(dtype)
    _refuse(piece, _overflow_mask(piece, dtype), dtype, "would overflow", offset, shape)
    if dtype in _NO_INF:
        _refuse(
            piece, piece.isinf(), dtype, "is an infinity, which cannot be stored in", offset, shape
        )
    out = _round_to_odd_f32(piece).to(dtype) if dtype in _NARROW else piece.to(dtype)
    return canonicalize_nan(out)


def cast(buf: torch.Tensor, dtype: torch.dtype, *, copy: bool) -> torch.Tensor:
    """:func:`cast_exact` without input checks or FTZ probe (call it inside
    :func:`arah._fpenv.exact_fp`); ``copy=False`` lets a float64 target alias ``buf`` (for
    callers that already own it: its NaNs are then canonicalized in place).

    Works in flat chunks of :data:`CAST_CHUNK_ELEMENTS`, so besides the output it needs at
    most :data:`CAST_SCRATCH_BYTES` of scratch. Every operation is elementwise, so chunking
    changes no bit, and chunks run in row-major order, so a refusal still names the first
    offending element.
    """
    shape = tuple(buf.shape)
    if dtype == torch.float64:
        out = buf.clone(memory_format=torch.contiguous_format) if copy else buf.contiguous()
        dst = out.view(-1)
        canon = canonical_nan(torch.float64)
        for start in range(0, dst.numel(), CAST_CHUNK_ELEMENTS):
            piece = dst[start : start + CAST_CHUNK_ELEMENTS]
            nan = piece.isnan()
            if bool(nan.any()):
                piece[nan] = canon
        return out
    flat = buf.reshape(-1)  # a view of a contiguous buffer (a copy otherwise)
    out = torch.empty(shape, dtype=dtype, device="cpu")
    dst = out.view(-1)
    for start in range(0, flat.numel(), CAST_CHUNK_ELEMENTS):
        piece = flat[start : start + CAST_CHUNK_ELEMENTS]
        dst[start : start + piece.numel()] = _cast_piece(piece, dtype, start, shape)
    return out


def cast_exact(t64: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a float64 CPU tensor to ``dtype`` under the module's rules.

    Returns a new tensor that never shares storage with ``t64``. Raises
    :class:`~arah.errors.RecipeError` for a refused value, a non-float64 or non-CPU input,
    or a complex or unsupported target dtype.
    """
    if not isinstance(t64, torch.Tensor) or t64.dtype != torch.float64:
        raise RecipeError(
            f"cast_exact needs a float64 tensor, got {getattr(t64, 'dtype', type(t64).__name__)}"
        )
    if t64.device.type != "cpu":
        raise RecipeError(f"cast_exact runs on CPU; move the tensor first (got {t64.device})")
    if not isinstance(dtype, torch.dtype):
        raise RecipeError(f"cast_exact needs a torch.dtype, got {type(dtype).__name__}")
    dtype_name(dtype)  # unsupported dtypes raise
    if dtype.is_complex:
        raise RecipeError(f"cast_exact cannot cast real values to complex dtype {dtype}")
    with exact_fp(user_code=False):
        return cast(t64.detach(), dtype, copy=True)
