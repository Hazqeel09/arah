"""Exact change statistics for one tensor edit, and the sparse high-magnitude diff alarm.

:func:`delta_stats` compares two tensors of the same shape and dtype and returns
:class:`DeltaStats`: how many elements changed (bitwise), the largest finite change, the
RMS of the old finite values and the non-finite counts. It streams both tensors in matching
row-major chunks of :data:`arah.tensor_id.CHUNK_BYTES` (copied to the CPU one chunk at a
time) and never materialises a full float64 copy, so its extra memory is bounded by a few
chunks whatever the tensor size.

**Determinism.** Every statistic is independent of chunking, strides and device: counts and
maxima are order-free, and the old RMS is an *exact* sum (each float64 square rounded once,
then summed exactly in integer arithmetic), so a commit's statistics, and therefore its
``Changes`` id, are reproducible.

**Non-finite values.** arah canonicalises NaN bits, so a NaN that stays a NaN is unchanged.
NaN and inf never make a statistic NaN (the store refuses NaN) and never make
:func:`delta_stats` fail: ``max_abs_delta`` and ``old_rms`` use finite elements only, and
the non-finite elements are counted instead (``nonfinite_old``, ``nonfinite_new`` and
``nonfinite_introduced``). Repairing a NaN (old non-finite, new finite) is counted as
changed but is neither "introduced" nor part of ``max_abs_delta``.

**Flush-to-zero.** Every public entry refuses to compute with subnormals flushed to zero
(:mod:`arah._fpenv`): :func:`delta_stats` and :func:`build_changes` run under ``exact_fp``,
and the cheap float checks (``DeltaStats``, ``AlarmPolicy``, :func:`modified_change`) probe
the calling thread. A flushed environment raises ``UnsupportedPlatformError``
(``fp.flush_to_zero``), never a wrong statistic.

:class:`AlarmPolicy` flags a sparse, high-magnitude edit (see its docstring and the
backdoor-edit research it follows). :func:`build_changes` packs per-tensor
:class:`~arah.store.objects.TensorChange` records into the ``Changes`` parts of a commit,
each under the store's size cap.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah._fpenv import check_gradual_underflow, exact_fp
from arah.errors import TransactionError
from arah.store.objects import (
    CHANGES_FORMAT,
    FORMAT_MAX_BYTES,
    Changes,
    TensorChange,
    change_stats_problem,
    changes_parts_problem,
)

__all__ = [
    "AlarmPolicy",
    "DeltaStats",
    "build_changes",
    "delta_stats",
    "enforce_alarms",
    "modified_change",
]

_CODE = "edit.stats"

_SUB_ELEMENTS = 1 << 18
"""Elements converted to float64 at a time (2 MiB per float64 array): bounds the temporaries
and keeps the exact sum's per-bucket float partial sums below 2**53."""

_EMIN = -2147
"""Smallest binary exponent of a float64 square in :func:`_sum_squares` (2**-1074 squared)."""

_SCALE = _EMIN - 53
"""The exact sum of squares is an integer times 2**_SCALE."""

_NP_DTYPES: dict[torch.dtype, Any] = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
    torch.int8: np.int8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.uint8: np.uint8,
    torch.uint16: np.uint16,
    torch.uint32: np.uint32,
    torch.uint64: np.uint64,
    torch.bool: np.uint8,
}
_BITS: dict[int, Any] = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _bad(message: str, *, hint: str | None = None) -> TransactionError:
    return TransactionError(message, code=_CODE, hint=hint)


def _count(v: object, where: str) -> int:
    if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
        raise _bad(f"DeltaStats.{where} must be an int, got {type(v).__name__}")
    n = int(v)
    if n < 0:
        raise _bad(f"DeltaStats.{where} must be >= 0, got {n}")
    return n


def _nonneg_float(v: object, where: str) -> float:
    if isinstance(v, bool | np.bool_) or not isinstance(v, float | int | np.floating | np.integer):
        raise _bad(f"DeltaStats.{where} must be a float, got {type(v).__name__}")
    x = float(v)
    if math.isnan(x) or x < 0:
        raise _bad(f"DeltaStats.{where} must be a non-negative float (not NaN), got {x!r}")
    return x + 0.0  # -0.0 -> 0.0: one canonical zero


# --------------------------------------------------------------------------- DeltaStats


@dataclass(frozen=True)
class DeltaStats:
    """Exact statistics of one tensor edit (see :func:`delta_stats`); the same fields, and
    the same consistency rules (:func:`~arah.store.objects.change_stats_problem`), as a
    stored :class:`~arah.store.objects.TensorChange`.

    * ``numel``: the element count; ``changed``: elements whose bits differ;
    * ``max_abs_delta``: the largest ``|new - old|`` in float64 over changed elements that
      are finite on both sides (``0.0`` if there are none; ``inf`` only if a finite float64
      difference overflows);
    * ``old_rms``: the RMS in float64 of the finite old values (``0.0`` if there are none);
    * ``nonfinite_old`` / ``nonfinite_new``: non-finite elements of the old / new tensor;
    * ``nonfinite_introduced``: changed elements whose new value is non-finite, except a
      NaN replaced by another NaN (so finite -> NaN/inf, NaN -> inf and inf -> -inf count);
    * ``changed_finite``: changed elements finite on both sides (the ones
      ``max_abs_delta`` is taken over).

    Invalid or inconsistent values raise :class:`~arah.errors.TransactionError` (code
    ``edit.stats``).
    """

    numel: int
    changed: int
    max_abs_delta: float
    old_rms: float
    nonfinite_old: int
    nonfinite_new: int
    nonfinite_introduced: int
    changed_finite: int

    def __post_init__(self) -> None:
        check_gradual_underflow(pool=False)  # the float checks below must see subnormals
        values: dict[str, int | float] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("max_abs_delta", "old_rms"):
                values[f.name] = _nonneg_float(v, f.name)
            else:
                values[f.name] = _count(v, f.name)
        problem = change_stats_problem(
            int(values["numel"]),
            int(values["changed"]),
            float(values["max_abs_delta"]),
            float(values["old_rms"]),
            int(values["nonfinite_old"]),
            int(values["nonfinite_new"]),
            int(values["nonfinite_introduced"]),
            int(values["changed_finite"]),
        )
        if problem is not None:
            raise _bad(f"DeltaStats is inconsistent: {problem}")
        for name, value in values.items():
            object.__setattr__(self, name, value)


# --------------------------------------------------------------------------- streaming


def _aligned(old: torch.Tensor, new: torch.Tensor) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Equal-length byte pieces (whole elements) of ``old`` and ``new`` in row-major order.

    The two sides may be walked in different chunk shapes (different strides or devices),
    so pieces are re-aligned here; at most about one chunk of each side is held at a time.
    """
    it_a, it_b = tensor_id.byte_chunks(old), tensor_id.byte_chunks(new)
    empty = np.empty(0, dtype=np.uint8)
    a, b = empty, empty
    while True:
        if a.size == 0:
            a = np.frombuffer(next(it_a, b""), dtype=np.uint8)
        if b.size == 0:
            b = np.frombuffer(next(it_b, b""), dtype=np.uint8)
        if a.size == 0 or b.size == 0:
            if a.size or b.size:  # equal shapes and dtypes make this unreachable
                raise _bad("internal error: the two tensors streamed different byte counts")
            return
        m = min(a.size, b.size)
        yield a[:m], b[:m]
        a, b = a[m:], b[m:]


def _values(raw: np.ndarray, dtype: torch.dtype) -> np.ndarray:
    """The elements of ``raw`` (little-endian bytes) of a floating or complex dtype as
    float64 (complex128 if complex); widening is exact."""
    np_dtype = _NP_DTYPES.get(dtype)
    if np_dtype is not None:
        wide = np.complex128 if dtype.is_complex else np.float64
        v: np.ndarray = raw.view(np_dtype).astype(wide)
        return v
    # bfloat16 and float8 have no numpy dtype: convert through torch (exact widening)
    t = torch.from_numpy(raw.copy()).view(dtype)
    out: np.ndarray = t.to(torch.float64).numpy()
    return out


def _int_values(raw: np.ndarray, dtype: torch.dtype) -> np.ndarray:
    """The elements of an integer or bool dtype, exactly: int64 if signed, else uint64."""
    unsigned = dtype == torch.bool or not dtype.is_signed
    v: np.ndarray = raw.view(_NP_DTYPES[dtype]).astype(np.uint64 if unsigned else np.int64)
    return v


def _int_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact ``|a - b|`` as uint64 (it is below 2**64 for any two int64 or uint64 values):
    the larger minus the smaller, in modular uint64 arithmetic."""
    au, bu = a.astype(np.uint64), b.astype(np.uint64)  # int64 -> uint64 is mod 2**64
    d: np.ndarray = np.where(a >= b, au - bu, bu - au)
    return d


def _int_magnitude(a: np.ndarray) -> np.ndarray:
    """Exact ``|a|`` as uint64 (``|int64 min|`` is 2**63, which fits)."""
    if a.dtype == np.uint64:
        return a
    au = a.astype(np.uint64)
    m: np.ndarray = np.where(a < 0, ~au + np.uint64(1), au)
    return m


def _int_sum_squares(m: np.ndarray) -> int:
    """Exact ``sum(m * m)`` of a uint64 array as a Python int: each value is split into four
    16-bit limbs, and each limb-product sum (below 2**32 * ``_SUB_ELEMENTS``) fits uint64."""
    limbs = [(m >> np.uint64(16 * i)) & np.uint64(0xFFFF) for i in range(4)]
    live = [i for i in range(4) if limbs[i].any()]
    total = 0
    for x, i in enumerate(live):
        for j in live[x:]:
            s = int(np.sum(limbs[i] * limbs[j], dtype=np.uint64))
            total += (s if i == j else 2 * s) << (16 * (i + j))
    return total


def _sum_squares(v: np.ndarray) -> int:
    """Exact sum of ``x * x`` (each square rounded once to float64, without overflow or
    underflow) over the finite float64 array ``v``, as an integer times 2**_SCALE.

    Each ``x = f * 2**e`` (``0.5 <= |f| < 1``); ``f * f`` is rounded to ``g * 2**e2`` with a
    53-bit integer significand ``m``; so ``x * x = m * 2**(2e + e2 - 53)``. Significands are
    split into 27- and 26-bit halves and summed per exponent with float64 bincounts (exact:
    at most ``_SUB_ELEMENTS`` terms below 2**27 each), then combined as Python integers.
    The squares of float32 and narrower values are exact, so their sum is too.
    """
    v = v[v != 0]
    if v.size == 0:
        return 0
    f, e = np.frexp(v)
    g, e2 = np.frexp(f * f)
    m = np.ldexp(g, 53).astype(np.int64)
    bucket = 2 * e.astype(np.int64) + e2.astype(np.int64) - _EMIN
    hi = np.bincount(bucket, weights=(m >> 26).astype(np.float64))
    lo = np.bincount(bucket, weights=(m & ((1 << 26) - 1)).astype(np.float64))
    total = 0
    for i in np.flatnonzero(hi):
        total += ((int(hi[i]) << 26) + int(lo[i])) << int(i)
    return total


def _sqrt_ratio(num: int, den: int, e2: int = 0) -> float:
    """``sqrt(num / den) * 2**e2``, correctly rounded to a float (inf if it overflows).

    The integer square root is taken with about 65 bits, and a sticky bit records an inexact
    root, so the final rounding (Python's correctly rounded int division) never meets a
    false tie. Host-independent: integer arithmetic only.
    """
    if num == 0:
        return 0.0
    p = (130 - (num.bit_length() - den.bit_length())) // 2
    big, small = (num << (2 * p), den) if p >= 0 else (num, den << (-2 * p))
    r = math.isqrt(big // small)
    r2 = (r << 1) | (r * r * small != big)  # sqrt(num/den) * 2**(p + 1), sticky last bit
    shift = p + 1 - e2
    try:
        return r2 / (1 << shift) if shift >= 0 else float(r2 << -shift)
    except OverflowError:
        return math.inf


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a + b == s + e`` exactly (Knuth's TwoSum), unless ``s`` overflows."""
    s = a + b
    bv = s - a
    av = s - bv
    e = (a - av) + (b - bv)
    return s, e


def _two_diff(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a - b == s + e`` exactly (Knuth's TwoSum), unless ``s`` overflows."""
    s = a - b
    bv = s - a
    av = s - bv
    e = (a - av) + (-b - bv)
    return s, e


@dataclass
class _Acc:
    changed: int = 0
    changed_finite: int = 0
    max_delta: float = 0.0
    max_int_delta: int = 0
    max_complex_sq: Fraction = Fraction(0)
    nonfinite_old: int = 0
    nonfinite_new: int = 0
    introduced: int = 0
    finite_old: int = 0
    squares: int = 0
    int_squares: int = 0


def _neq(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    if size > 8:  # complex128: two 64-bit words per element
        out: np.ndarray = (
            (a.view(np.uint64) != b.view(np.uint64)).reshape(-1, size // 8).any(axis=1)
        )
        return out
    bits: np.ndarray = a.view(_BITS[size]) != b.view(_BITS[size])
    return bits


def _int_block(a: np.ndarray, b: np.ndarray, dtype: torch.dtype, acc: _Acc) -> None:
    """Integer and bool dtypes: every value is finite; deltas and squares are exact."""
    xo, xn = _int_values(a, dtype), _int_values(b, dtype)
    acc.finite_old += xo.shape[0]
    acc.int_squares += _int_sum_squares(_int_magnitude(xo))
    neq = xo != xn
    n_changed = int(np.count_nonzero(neq))
    if n_changed:
        acc.changed += n_changed
        acc.changed_finite += n_changed
        acc.max_int_delta = max(acc.max_int_delta, int(_int_abs_diff(xo[neq], xn[neq]).max()))


_SPLITTER = float(2**27 + 1)


def _two_product(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``x * y == p + q`` exactly (Dekker's TwoProduct with Veltkamp's split), provided
    nothing underflows or overflows (here ``|x|, |y| < 2`` and the caller accounts for
    underflow)."""
    c = _SPLITTER * x
    xh = c - (c - x)
    xl = x - xh
    c = _SPLITTER * y
    yh = c - (c - y)
    yl = y - yh
    p = x * y
    q = ((xh * yh - p) + xh * yl + xl * yh) + xl * yl
    return p, q


def _exact_max_sq(sr: np.ndarray, er: np.ndarray, si: np.ndarray, ei: np.ndarray) -> Fraction:
    """The exact largest ``(sr + er)**2 + (si + ei)**2`` over the given (finite) rows.

    Every value is ``m * 2**q`` with an integer ``m`` of at most 53 bits (numpy frexp), so
    all four columns are put on one common exponent ``q0`` (the smallest ``q`` among the
    non-zero values) as Python integers, ``X = dr*dr + di*di`` is an exact integer times
    ``2**(2*q0)``, and only the largest is turned into a fraction. This runs in Python per
    row: about 0.5 us per row (measured), against about 4-24 us with fractions."""
    mants: list[list[int]] = []
    exps: list[np.ndarray] = []
    nonzero: list[np.ndarray] = []
    for col in (sr, er, si, ei):
        f, e = np.frexp(col)
        mants.append(np.ldexp(f, 53).astype(np.int64).tolist())
        q = e.astype(np.int64) - 53
        exps.append(q)
        nonzero.append(q[col != 0])
    present = [q for q in nonzero if q.size]
    if not present:
        return Fraction(0)
    q0 = int(min(int(q.min()) for q in present))
    shifts = [(q - q0).clip(min=0).tolist() for q in exps]  # zero values have mantissa 0
    best = 0
    for m_sr, s_sr, m_er, s_er, m_si, s_si, m_ei, s_ei in zip(
        mants[0],
        shifts[0],
        mants[1],
        shifts[1],
        mants[2],
        shifts[2],
        mants[3],
        shifts[3],
        strict=True,
    ):
        dr = (m_sr << s_sr) + (m_er << s_er)
        di = (m_si << s_si) + (m_ei << s_ei)
        x = dr * dr + di * di
        if x > best:
            best = x
    return Fraction(best) * Fraction(2) ** (2 * q0)


_SUM2_BOUND = 2.0**-96
"""Relative bound on Sum2's error over the 12 product terms (gamma_10 * gamma_11 < 2**-99,
with margin for the rounding of the absolute sum and of the comparison itself)."""

_UNDERFLOW_SLACK = 2.0**-1000
"""Absolute bound, in block-scaled units, on everything underflow can perturb: scaled
inputs, Dekker error terms and Sum2 partial errors (each below a few times 2**-1074)."""


def _complex_max_sq(xo: np.ndarray, xn: np.ndarray) -> Fraction | None:
    """The exact largest ``|xn - xo|**2`` over the block (``None`` if a difference
    overflows), vectorised, with exact rational arithmetic only for the provable contenders.

    **Method and proof.**

    1. *Exact differences.* TwoSum gives ``xn.real - xo.real == sr + er`` exactly (likewise
       ``si + ei``) whenever ``sr`` is finite (Knuth; Shewchuk 1997, Theorem 7; exact also
       under gradual underflow). An infinite ``sr`` or ``si`` means the difference overflows
       and the block maximum is ``inf``.
    2. *Exact scaling.* All four arrays are multiplied by ``2**-E``, with ``E`` the binary
       exponent of the block's largest ``|sr|, |si|``, so every scaled value is below 1.
       Scaling by a power of two is exact except where a result falls below 2**-1022.
    3. *Exact products.* With ``a, b, c, d`` the scaled ``sr, er, si, ei``,
       ``X = a*a + (2a)*b + b*b + c*c + (2c)*d + d*d``. Dekker's TwoProduct (Dekker 1971;
       Shewchuk 1997, Theorem 18) writes each product exactly as two doubles. It needs no
       overflow (all factors are below 2) and no underflow, so ``X`` is the exact sum of 12
       doubles up to an absolute error below :data:`_UNDERFLOW_SLACK`.
    4. *Tight enclosure.* Sum2 (Ogita, Rump and Oishi 2005, Proposition 4.5 and Lemma
       4.4), a chain of TwoSums with the errors summed separately, gives an unevaluated
       pair ``(s, sigma)`` with ``|X - (s + sigma)| <= gamma_10 * gamma_11 * sum(|t|)``,
       which is below ``2**-99 * sum(|t|)``. The bound ``B = 2**-96 * sum(|t|) + slack``
       covers it, the rounding of ``sum(|t|)``, and underflow. (``sigma`` starts at 0 and
       the first term seeds ``s``, so the 12 terms take 11 TwoSums whose errors are summed
       with 10 roundings: hence ``gamma_10 * gamma_11``.)
    5. *Filter that cannot drop the maximum.* Take any ``j`` with the largest ``s``. For an
       element with ``X_i >= X_j``: ``s_i >= s_j / 2`` (both are within a factor
       ``1 +- 2**-90`` of their ``X``), so ``s_i - s_j`` is exact (Sterbenz), and the
       computed ``(s_i - s_j) + (sigma_i - sigma_j)`` is at least ``-(B_i + B_j)`` minus its
       own rounding (below ``2**-100 * s_j``, folded into the tolerance). Every element
       failing the test therefore has ``X_i < X_j <= max X``, and the survivors contain
       every maximiser.
    6. *Exact decision.* Survivors (``X`` within about ``2**-95`` of the maximum: in
       practice equal values, deduplicated with one lexsort) are evaluated exactly as integers
       on one common exponent (:func:`_exact_max_sq`); their maximum is the exact block
       maximum.

    **Cost.** Steps 1-5 are vectorised. Step 6 is linear in the distinct survivors, at
    about 0.5 us each (measured; about 4-24 us each with fractions, as before). Values that
    differ from the maximum only below about ``2**-95`` relative all survive, for example
    the differences ``1 + k * 2**-120``: 20,000 of them take about 0.01 s and 200,000 about
    0.1 s (``test_adversarial_survivors_linear_and_pinned`` pins the survivor count).

    A lexicographic sort of non-overlapping expansions (as first proposed) does **not**
    order them exactly. For example, ``(1, 2**-60)`` and ``(1 + 2**-52, 2**-60 - 2**-52)``
    are both non-overlapping and have the same value, yet compare unequal. So the
    enclosure above, whose proof only needs Sterbenz and the Sum2 bound, is used instead.

    Verification: the TwoSum, Sterbenz and scaling facts were re-derived here. The
    TwoProduct (Dekker 1971, Shewchuk 1997 Thm. 18) and Sum2 (Ogita-Rump-Oishi 2005) bounds
    are cited from those papers and not re-proved. All of them are exercised against exact
    ``Fraction`` references in the tests: phase rotations, parts 600 orders of magnitude
    apart, exact ties ``x**2 + y**2 = N``, and subnormal differences.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        sr, er = _two_diff(xn.real, xo.real)
        si, ei = _two_diff(xn.imag, xo.imag)
    if not (np.isfinite(sr).all() and np.isfinite(si).all()):
        return None
    top = max(float(np.abs(sr).max()), float(np.abs(si).max()))
    if top == 0.0:
        return Fraction(0)  # sr == si == 0 implies er == ei == 0
    k = -math.frexp(top)[1]
    with np.errstate(under="ignore"):
        a, b = np.ldexp(sr, k), np.ldexp(er, k)
        c, d = np.ldexp(si, k), np.ldexp(ei, k)
        terms = (
            *_two_product(a, a),
            *_two_product(2 * a, b),
            *_two_product(b, b),
            *_two_product(c, c),
            *_two_product(2 * c, d),
            *_two_product(d, d),
        )
        s = terms[0]
        sigma = np.zeros_like(s)
        mag = np.abs(s)
        for t in terms[1:]:
            s, e = _two_sum(s, t)
            sigma += e
            mag += np.abs(t)
    tol = _SUM2_BOUND * mag + _UNDERFLOW_SLACK
    j = int(np.argmax(s))
    keep = (s >= s[j] / 2) & ((s - s[j]) + (sigma - sigma[j]) >= -(tol + tol[j] + 2.0**-100 * s[j]))
    cols = (sr[keep], er[keep], si[keep], ei[keep])
    if all(bool((col == col[0]).all()) for col in cols):
        return _exact_max_sq(*(col[:1] for col in cols))  # all survivors are one value
    order = np.lexsort(cols)
    ordered = [col[order] for col in cols]
    new_row = np.ones(order.size, dtype=bool)
    new_row[1:] = np.any([col[1:] != col[:-1] for col in ordered], axis=0)
    return _exact_max_sq(*(col[new_row] for col in ordered))


def _float_block(a: np.ndarray, b: np.ndarray, dtype: torch.dtype, size: int, acc: _Acc) -> None:
    neq = _neq(a, b, size)
    n_changed = int(np.count_nonzero(neq))
    xo, xn = _values(a, dtype), _values(b, dtype)
    fo, fn = np.isfinite(xo), np.isfinite(xn)
    n = xo.shape[0]
    n_fo = int(np.count_nonzero(fo))
    acc.finite_old += n_fo
    acc.nonfinite_old += n - n_fo
    acc.nonfinite_new += n - int(np.count_nonzero(fn))
    if n_fo:
        finite = xo[fo] if n_fo < n else xo
        if dtype.is_complex:
            acc.squares += _sum_squares(finite.real) + _sum_squares(finite.imag)
        else:
            acc.squares += _sum_squares(finite)
    if not n_changed:
        return
    acc.changed += n_changed
    both = neq & fo & fn
    n_both = int(np.count_nonzero(both))
    acc.changed_finite += n_both
    if n_both and dtype.is_complex:
        if acc.max_delta != math.inf:  # once a difference overflowed, the max is inf
            sq = _complex_max_sq(xo[both], xn[both])
            if sq is None:
                acc.max_delta = math.inf
            else:
                acc.max_complex_sq = max(acc.max_complex_sq, sq)
    elif n_both:
        with np.errstate(over="ignore", invalid="ignore"):
            d = np.abs(xn[both] - xo[both])  # one correctly rounded subtraction each
        acc.max_delta = max(acc.max_delta, float(d.max()))
    if n_both < n_changed:
        intro = neq & ~fn & ~(np.isnan(xo) & np.isnan(xn))
        acc.introduced += int(np.count_nonzero(intro))


def delta_stats(old: torch.Tensor, new: torch.Tensor) -> DeltaStats:
    """Exact change statistics from ``old`` to ``new`` (see :class:`DeltaStats`).

    Both tensors must have the same shape and dtype (any device and strides). They are
    walked together in row-major chunks of :data:`arah.tensor_id.CHUNK_BYTES`, copied to the
    CPU one chunk at a time, so no full float64 copy is ever made. ``changed`` counts **bit**
    differences (elements compared as unsigned integers of the element size), so canonical
    NaNs equal NaNs and ``-0.0`` differs from ``+0.0``.

    Every statistic is host-independent, and each float is one rounding of an exact value:

    * floating dtypes: ``max_abs_delta`` is the largest correctly rounded ``|new - old|``
      (float64 subtraction), and ``old_rms`` the correctly rounded root of the exact mean of
      the float64 squares (each rounded once; exact for float32 and narrower);
    * integer and bool dtypes: deltas and squares are exact integers at every width
      (int64 and uint64 included), each statistic rounded once;
    * complex dtypes: ``max_abs_delta`` is the correctly rounded root of the exact largest
      ``re**2 + im**2`` of the exact differences (never libm ``hypot``), and a square is
      ``re**2 + im**2``.

    Non-finite values never make a statistic NaN and never raise (see the module docstring).

    Raises :class:`~arah.errors.TransactionError` (code ``edit.stats``) for a shape or dtype
    mismatch and :class:`~arah.errors.RecipeError` for a tensor that cannot be read as
    plain bytes (meta, sparse, quantized or a subclass).

    Runs under :func:`arah._fpenv.exact_fp`: with subnormals flushed to zero (FTZ/DAZ, on
    this thread or torch's worker pool) it raises
    :class:`~arah.errors.UnsupportedPlatformError` (code ``fp.flush_to_zero``) instead of
    returning wrong statistics. A caller computing many tensors can wrap its loop in one
    ``exact_fp`` so the pool is probed once, not per tensor.
    """
    with exact_fp(user_code=False):
        return _delta_stats(old, new)


def _delta_stats(old: torch.Tensor, new: torch.Tensor) -> DeltaStats:
    if old.shape != new.shape or old.dtype != new.dtype:
        raise _bad(
            f"delta_stats needs equal shapes and dtypes, got {tuple(old.shape)} {old.dtype} "
            f"and {tuple(new.shape)} {new.dtype}",
            hint="compare a tensor with its own previous value; a shape or dtype change is "
            "reported as a schema change, not as statistics",
        )
    for t in (old, new):
        tensor_id._check_supported(t)
    dtype = old.dtype
    tensor_id.dtype_name(dtype)  # unsupported dtypes raise RecipeError
    integral = not (dtype.is_floating_point or dtype.is_complex)
    size = old.element_size()
    step = _SUB_ELEMENTS * size
    acc = _Acc()
    for a, b in _aligned(old, new):
        for i in range(0, a.size, step):
            if integral:
                _int_block(a[i : i + step], b[i : i + step], dtype, acc)
            else:
                _float_block(a[i : i + step], b[i : i + step], dtype, size, acc)
    if integral:
        max_delta = float(acc.max_int_delta)  # below 2**64: one correct rounding
        rms = _sqrt_ratio(acc.int_squares, acc.finite_old) if acc.finite_old else 0.0
    else:
        max_delta = acc.max_delta
        if dtype.is_complex and max_delta != math.inf and acc.max_complex_sq:
            sq = acc.max_complex_sq
            max_delta = _sqrt_ratio(sq.numerator, sq.denominator)
        rms = _sqrt_ratio(acc.squares, acc.finite_old, _SCALE // 2) if acc.finite_old else 0.0
    return DeltaStats(
        numel=old.numel(),
        changed=acc.changed,
        max_abs_delta=max_delta,
        old_rms=rms,
        nonfinite_old=acc.nonfinite_old,
        nonfinite_new=acc.nonfinite_new,
        nonfinite_introduced=acc.introduced,
        changed_finite=acc.changed_finite,
    )


# --------------------------------------------------------------------------- the alarm


@dataclass(frozen=True)
class AlarmPolicy:
    """The diff alarm: flags an edit that changes few elements by a large amount.

    It fires when the edit is both

    * **sparse**: ``0 < changed <= max(max_changed_elements,
      floor(max_changed_fraction * numel))``; and
    * **high**: it introduces non-finite values (``nonfinite_introduced > 0``), or
      ``max_abs_delta > magnitude_ratio * old_rms``. On an old tensor with ``old_rms == 0``
      (all zeros, or no finite value) that means any change of non-zero finite magnitude.

    Three semantics are deliberate:

    * ``max_abs_delta`` covers only changed elements that are **finite on both sides**. A
      change to or from NaN/inf has no finite magnitude; a non-finite value written by the
      edit is caught by ``nonfinite_introduced`` instead, so it is never hidden and never
      turns a statistic into NaN.
    * **A NaN repair never raises the alarm.** An element that was non-finite and is now
      finite is counted in ``changed``, but it is neither introduced nor part of
      ``max_abs_delta``, so it alone never makes the edit "high" (an all-NaN old tensor has
      ``old_rms == 0`` but ``max_abs_delta == 0``). So a NaN in the old value can never
      fire the alarm, and never block a commit under ``on_alarm="block"``.
    * **A zero-magnitude change never raises the alarm**: a ``-0.0``/``+0.0`` flip or a
      NaN payload change alters bits (it is counted in ``changed``) but has
      ``max_abs_delta == 0`` and introduces nothing, even on an all-zero tensor.

    The defaults follow the backdoor-edit research the roadmap cites: backdoors implanted by
    changing 6 parameters, or 0.02% of the weights (arXiv 2611.17395; the figures are
    quoted from the roadmap and not re-checked here). Sparse edits are often legitimate (a
    one-hot lookup table, a single routing weight), so the alarm is a **flag, not a
    verdict**: by default it is only recorded in the commit, and a transaction blocks on it
    only with ``on_alarm="block"`` (see :func:`enforce_alarms`).

    Invalid fields (negative, bool, NaN or inf, a fraction above 1) raise
    :class:`~arah.errors.TransactionError` with code ``edit.stats``.
    """

    max_changed_elements: int = 64
    max_changed_fraction: float = 2e-4
    magnitude_ratio: float = 8.0

    def __post_init__(self) -> None:
        check_gradual_underflow(pool=False)  # the float checks below must see subnormals
        n = self.max_changed_elements
        if isinstance(n, bool | np.bool_) or not isinstance(n, int | np.integer) or n < 0:
            raise _bad(f"AlarmPolicy.max_changed_elements must be an int >= 0, got {n!r}")
        for name, hi in (("max_changed_fraction", 1.0), ("magnitude_ratio", math.inf)):
            v = getattr(self, name)
            ok = not isinstance(v, bool | np.bool_) and isinstance(
                v, float | int | np.floating | np.integer
            )
            if not ok or not math.isfinite(float(v)) or not 0 <= float(v) <= hi:
                limit = "in [0, 1]" if hi == 1.0 else "finite and >= 0"
                raise _bad(f"AlarmPolicy.{name} must be a float {limit}, got {v!r}")
            object.__setattr__(self, name, float(v))
        object.__setattr__(self, "max_changed_elements", int(n))

    def fires(self, s: DeltaStats) -> bool:
        """Whether the alarm fires for ``s`` (sparse and high, see the class docstring)."""
        check_gradual_underflow(pool=False)  # DAZ would read a subnormal statistic as 0
        limit = max(self.max_changed_elements, math.floor(self.max_changed_fraction * s.numel))
        sparse = 0 < s.changed <= limit
        high = s.nonfinite_introduced > 0 or s.max_abs_delta > self.magnitude_ratio * s.old_rms
        return sparse and high


def enforce_alarms(alarms: Iterable[str], on_alarm: Literal["record", "block"]) -> None:
    """Apply ``on_alarm`` to the names whose alarm fired: ``"record"`` (the default in a
    transaction) does nothing here, as the alarms are recorded in the commit;
    ``"block"`` raises :class:`~arah.errors.TransactionError` with code ``edit.alarm``
    when any fired. ``alarms`` must be an iterable of tensor names (a bare string is
    refused, as it would be read as its characters): else code ``edit.stats``."""
    if on_alarm not in ("record", "block"):
        raise _bad(f"on_alarm must be 'record' or 'block', got {on_alarm!r}")
    if isinstance(alarms, str | bytes) or not isinstance(alarms, Iterable):
        raise _bad(f"alarms must be an iterable of tensor names, got {type(alarms).__name__}")
    names = list(alarms)
    if not all(isinstance(n, str) for n in names):
        raise _bad("alarms must hold tensor names (str) only")
    names.sort()
    if on_alarm == "block" and names:
        shown = ", ".join(names[:10]) + (f", ... (+{len(names) - 10})" if len(names) > 10 else "")
        raise TransactionError(
            f"the diff alarm fired for {len(names)} tensor(s): {shown}",
            code="edit.alarm",
            hint="a sparse, high-magnitude edit; check it is intended, then commit with "
            "on_alarm='record' (the alarm is kept in the commit) or pass a looser AlarmPolicy",
        )


# --------------------------------------------------------------------------- store records


def modified_change(stats: DeltaStats, *, alarm: bool, overlays: Mapping[str, int]) -> TensorChange:
    """The :class:`~arah.store.objects.TensorChange` of a tensor present before and after.

    ``modified`` with every statistic when any bit changed; ``record_only`` (no statistics,
    no alarm) when the value is bit-identical. Raises
    :class:`~arah.errors.TransactionError` for an alarm on an unchanged value.
    """
    check_gradual_underflow(pool=False)
    if stats.changed == 0:
        if alarm:
            raise _bad("an alarm cannot fire for a tensor whose value did not change")
        return TensorChange("record_only", stats.numel, *(None,) * 7, False, overlays)
    return TensorChange(
        "modified",
        stats.numel,
        stats.changed,
        stats.max_abs_delta,
        stats.old_rms,
        stats.nonfinite_old,
        stats.nonfinite_new,
        stats.nonfinite_introduced,
        stats.changed_finite,
        alarm,
        overlays,
    )


_EMPTY_BYTES = len(canonical_dumps({"format": CHANGES_FORMAT, "tensors": {}}).encode("utf-8"))


def build_changes(
    tensors: Mapping[str, TensorChange], *, max_bytes: int = FORMAT_MAX_BYTES[CHANGES_FORMAT]
) -> tuple[Changes, ...]:
    """Pack per-tensor changes into the ``Changes`` parts of one commit, each at most
    ``max_bytes``.

    Names are sorted and packed greedily, so each part holds a contiguous range of sorted
    names, the parts come in strict name order (as :attr:`Commit.changes
    <arah.store.objects.Commit.changes>` lists them), and the result depends only on
    ``tensors`` (not on its iteration order). No tensor change gives no parts (``()``).
    Most commits fit in one part; a root commit of a model with more than about 80,000
    tensors needs several, up to :data:`~arah.store.objects.CHANGES_MAX_PARTS`. The parts
    are checked with :func:`~arah.store.objects.changes_parts_problem` before they are
    returned. ``max_bytes`` (default and maximum: the store's ``arah-changes-v1`` cap)
    exists for tests. Raises :class:`~arah.errors.TransactionError` (``edit.stats``) for a
    bad entry, a bad ``max_bytes``, one entry larger than ``max_bytes`` or too many parts.
    """
    with exact_fp(user_code=False):
        return _build_changes(tensors, max_bytes)


def _build_changes(tensors: Mapping[str, TensorChange], max_bytes: int) -> tuple[Changes, ...]:
    cap = FORMAT_MAX_BYTES[CHANGES_FORMAT]
    base = _EMPTY_BYTES
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not base <= max_bytes <= cap
    ):
        raise _bad(f"build_changes max_bytes must be an int in [{base}, {cap}], got {max_bytes!r}")
    for name, c in tensors.items():
        if not isinstance(name, str) or not isinstance(c, TensorChange):
            raise _bad(
                f"build_changes needs str names and TensorChange values, got {name!r}: "
                f"{type(c).__name__}"
            )
    parts: list[Changes] = []
    current: dict[str, TensorChange] = {}
    size = base
    for name in sorted(tensors):
        c = tensors[name]
        entry = len(canonical_dumps({name: c.to_json()}).encode("utf-8")) - 2  # without {}
        if base + entry > max_bytes:
            raise _bad(f"the change of {name!r} alone is {entry} bytes, more than {max_bytes}")
        extra = entry + (1 if current else 0)  # the comma between entries
        if current and size + extra > max_bytes:
            parts.append(Changes(current))
            current, size, extra = {}, base, entry
        current[name] = c
        size += extra
    if current:
        parts.append(Changes(current))
    problem = changes_parts_problem(parts)
    if problem is not None:
        raise _bad(
            f"the changes cannot be stored in one commit: {problem}",
            hint="split the edit into several commits",
        )
    return tuple(parts)
