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
from arah._nan import canonicalize_nan
from arah.errors import RecipeError
from arah.tensor_id import dtype_name

__all__ = ["cast_exact"]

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


def _first(mask: torch.Tensor) -> tuple[int, ...] | None:
    """Row-major index of the first True element of ``mask``, or None."""
    hits = mask.reshape(-1).nonzero()
    if hits.numel() == 0:
        return None
    pos = int(hits[0, 0])
    out: list[int] = []
    for d in reversed(mask.shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _refuse(buf: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype, why: str) -> None:
    idx = _first(mask)
    if idx is None:
        return
    v = float(buf[idx].item())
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


def cast(buf: torch.Tensor, dtype: torch.dtype, *, copy: bool) -> torch.Tensor:
    """:func:`cast_exact` without input checks or FTZ probe (call it inside
    :func:`arah._fpenv.exact_fp`); ``copy=False`` lets a float64 target alias
    ``buf`` (for callers that already own it)."""
    if dtype == torch.bool:
        _refuse(buf, ~((buf == 0) | (buf == 1)), dtype, "is not exactly representable in")
        return buf.to(dtype)
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        lo, hi_excl = float(info.min), float(info.max) + 1.0  # powers of two: exact
        ok = buf.isfinite() & (buf == buf.trunc()) & (buf >= lo) & (buf < hi_excl)
        _refuse(buf, ~ok, dtype, "is not exactly representable in")
        return buf.to(dtype)
    if dtype == torch.float64:
        return canonicalize_nan(buf.clone() if copy else buf)
    _refuse(buf, _overflow_mask(buf, dtype), dtype, "would overflow")
    if dtype in _NO_INF:
        _refuse(buf, buf.isinf(), dtype, "is an infinity, which cannot be stored in")
    out = _round_to_odd_f32(buf).to(dtype) if dtype in _NARROW else buf.to(dtype)
    return canonicalize_nan(out)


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
    with exact_fp():
        return cast(t64.detach(), dtype, copy=True)
