"""Exact dyadic arithmetic: exact sums, norms and products of float tensors.

The donor compiler reports each compressed tensor's error exactly, so it never trusts a
float reduction (whose result depends on summation order, thread count and the BLAS in
use). Every finite binary float is a *dyadic rational* ``num * 2**exp2``; sums and products
of dyadics are dyadics, so they can be computed with no rounding at all and rounded once,
in a stated direction, at the very end.

Method (an integer form of exact summation by splitting; see the references below):

* a float64 is decoded **from its bits** (no float operation, so the result does not depend
  on flush-to-zero): ``|x| = M * 2**(F - 1074)`` with an integer significand ``M < 2**53`` and
  ``0 <= F <= 2045`` (subnormals have ``F = 0``);
* ``M`` is split into three 18-bit limbs; ``F = 18 q + r`` places limb ``k``, shifted left by
  ``r < 18`` (so below ``2**36``), at digit position ``q + k`` of a base-``2**18`` grid. A
  product of two floats becomes six 18-bit digits (limb products are below ``2**36``, and
  are carry-propagated) at position ``(Fx + Fy) // 18``;
* those values are summed per (group, position) bucket in int64 with ``scatter_add_``. A
  bucket receives at most one value below ``2**36`` per term, and an accumulator
  normalizes before more than ``2**26`` terms have been added since its last
  normalization, so no bucket can exceed ``2**62``: int64 never overflows. Normalization
  propagates carries so every digit but the top one is back in ``[0, 2**18)`` (the top
  positions are headroom that only ever receives carries);
* the digits are combined into one Python integer per group at the end.

Nothing is rounded, so the result is the same for every chunk size and summation order.

Rounding a :class:`Dyadic` to float64 is done in integer arithmetic and assembled from bits,
so it is also independent of the floating-point environment. :func:`exact_diff` and
:func:`matmul_exact` use float operations (an exact upcast, TwoSum) and run under
:func:`arah._fpenv.exact_fp`, which refuses to compute with subnormals flushed.

Non-finite values (NaN, infinities) are refused with a
:class:`~arah.errors.CompressionError` (code ``compress.nonfinite``) naming the first
offending element; they are never summed, skipped or counted silently.

References: T. Ogita, S. M. Rump, S. Oishi, "Accurate sum and dot product", SIAM J. Sci.
Comput. 26(6), 2005 (error-free transformations TwoSum/TwoProduct); S. M. Rump, T. Ogita,
S. Oishi, "Accurate floating-point summation part I: faithful rounding", SIAM J. Sci.
Comput. 31(1), 2008 (exact summation by splitting into aligned pieces); K. Ozaki, T. Ogita,
S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast
routines of matrix multiplication and its applications", Numer. Algorithms 59, 2012
(splitting into slices whose products are exact); D. E. Knuth, TAOCP vol. 2, sec. 4.2.2
(TwoSum).
"""

from __future__ import annotations

import math
import operator
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import total_ordering
from typing import Any, Literal

import torch

from arah._fpenv import exact_fp
from arah.errors import CanonicalFormError, CompressionError, RecipeError
from arah.tensor_id import dtype_name

__all__ = [
    "DYADIC_MAX_BITS",
    "DYADIC_MAX_EXP2",
    "EXACT_CHUNK_ELEMENTS",
    "GROUP_LIMIT",
    "MATMUL_MAX_INNER",
    "Dyadic",
    "ExactNorms",
    "exact_abs_sums",
    "exact_diff",
    "exact_diff_norms",
    "exact_sum",
    "exact_sum_sq",
    "matmul_exact",
]

EXACT_CHUNK_ELEMENTS = 1 << 18
"""Elements processed per chunk, at most ``2**24``. It bounds scratch memory (a few dozen
int64 temporaries of this length) and was chosen for cache-friendly throughput; results
never depend on it."""

GROUP_LIMIT = 1 << 16
"""Most groups (rows or columns) whose sums are held at once (``GROUP_LIMIT`` x 120 int64
digits, 63 MiB); larger row counts are streamed in blocks, and more columns than this
take a second pass over the transpose."""

MATMUL_MAX_INNER = 1 << 22
"""Largest inner dimension :func:`matmul_exact` accepts (keeps every int64 product sum below
``2**62``)."""

DYADIC_MAX_BITS = 1 << 16
"""Largest numerator bit length :meth:`Dyadic.from_json` accepts (exact norms of any real
tensor need a few thousand bits)."""

DYADIC_MAX_EXP2 = 1 << 16
"""Largest ``|exp2|`` :meth:`Dyadic.from_json` accepts."""

_DIGIT_BITS = 18
_DIGIT_MASK = (1 << _DIGIT_BITS) - 1
_MAX_TERMS = 1 << 26  # terms between normalizations: 2**26 * 2**36 = 2**62 < 2**63
_SINGLE_EXP = -1074  # exponent of digit position 0 for single floats
_PRODUCT_EXP = 2 * _SINGLE_EXP  # ... and for products of two floats
_SINGLE_POSITIONS = 2045 // _DIGIT_BITS + 3 + 4  # + 3 limbs, + 4 carry positions
_PRODUCT_POSITIONS = (2 * 2045) // _DIGIT_BITS + 6 + 4  # + 6 digits, + 4 carry positions
_F64_FRAC_MASK = (1 << 52) - 1
_F64_MAX = struct.unpack("<d", struct.pack("<Q", 0x7FEFFFFFFFFFFFFF))[0]


def _err(message: str, code: str, hint: str | None = None) -> CompressionError:
    return CompressionError(message, code=code, hint=hint)


# --------------------------------------------------------------------------------------
# Dyadic rationals


def _as_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        raise _err(
            f"Dyadic {what} must be an int (not bool), got {type(value).__name__}",
            "compress.dyadic",
        )
    return operator.index(value)


def _bits_to_float(bits: int) -> float:
    value: float = struct.unpack("<d", struct.pack("<Q", bits))[0]
    return value


def _round_pos(n: int, d: int, e: int, mode: Literal["nearest", "up", "down"]) -> float | None:
    """Round ``n / d * 2**e`` (``n, d > 0``) to float64; None means it overflows in ``mode``
    (the caller decides between infinity, the largest float, and a refusal)."""
    k = n.bit_length() - d.bit_length()  # n / d is in [2**(k-1), 2**(k+1))
    at_least = n >= (d << k) if k >= 0 else (n << -k) >= d
    b = k + e + (1 if at_least else 0)  # 2**(b-1) <= value < 2**b
    if b > 1024:
        return None if mode != "down" else _F64_MAX
    if b <= -1075:  # value < 2**-1075, half the smallest subnormal
        return _bits_to_float(1) if mode == "up" else 0.0
    q = max(b - 53, -1074)  # exponent of the result's last significand bit
    shift = e - q  # bounded by the operands' bit lengths (b is within range here)
    num, den = (n << shift, d) if shift >= 0 else (n, d << -shift)
    m, rem = divmod(num, den)
    if rem:
        if mode == "up":
            m += 1
        elif mode == "nearest":
            twice = 2 * rem
            if twice > den or (twice == den and m & 1):
                m += 1
    if m >= 1 << 52:  # normal: m in [2**52, 2**53]
        if m == 1 << 53:
            m, q = 1 << 52, q + 1
        biased = q + 1075
        if biased >= 2047:
            return None if mode != "down" else _F64_MAX
        return _bits_to_float((biased << 52) | (m - (1 << 52)))
    return _bits_to_float(m)  # subnormal (q == -1074)


def _round(n: int, d: int, e: int, mode: Literal["nearest", "up", "down"], what: str) -> float:
    """Round ``n / d * 2**e`` (``d > 0``); IEEE directed-rounding semantics, except that only
    rounding up returns an infinity: an overflow when rounding to nearest, or a negative
    overflow when rounding down, raises."""
    if n == 0:
        return 0.0
    neg = n < 0
    flipped: Literal["nearest", "up", "down"] = (
        mode if mode == "nearest" or not neg else ("down" if mode == "up" else "up")
    )
    out = _round_pos(-n if neg else n, d, e, flipped)
    if out is None:
        if mode == "up" and not neg:
            return math.inf
        raise _err(
            f"{what} overflows float64 when rounded {mode}",
            "compress.overflow",
            "keep the exact Dyadic (to_json) instead of a float",
        )
    return -out if neg else out


@total_ordering
@dataclass(frozen=True, slots=True)
class Dyadic:
    """The exact dyadic rational ``num * 2**exp2``.

    Always normalized: ``num`` is odd, or ``num == 0`` and ``exp2 == 0`` (construction
    normalizes), so equal values compare equal field by field. Supports ``+``, ``-``,
    ``*``, ordering, exact conversion to :class:`fractions.Fraction`, and rounding to
    float64 in a stated direction.
    """

    num: int
    exp2: int

    def __post_init__(self) -> None:
        num = _as_int(self.num, "num")
        exp2 = _as_int(self.exp2, "exp2")
        if num == 0:
            exp2 = 0
        else:
            tz = (num & -num).bit_length() - 1
            num >>= tz
            exp2 += tz
        object.__setattr__(self, "num", num)
        object.__setattr__(self, "exp2", exp2)

    @classmethod
    def from_float(cls, x: float) -> Dyadic:
        """The exact value of a finite float (decoded from its bits)."""
        if not isinstance(x, float) or not math.isfinite(x):
            raise _err(f"Dyadic.from_float needs a finite float, got {x!r}", "compress.nonfinite")
        bits = struct.unpack("<Q", struct.pack("<d", x))[0]
        biased = (bits >> 52) & 0x7FF
        frac = bits & _F64_FRAC_MASK
        m = frac | (1 << 52) if biased else frac
        return cls(-m if bits >> 63 else m, max(biased, 1) - 1075)

    def to_fraction(self) -> Fraction:
        """The exact value as a :class:`fractions.Fraction`."""
        if self.exp2 >= 0:
            return Fraction(self.num << self.exp2)
        return Fraction(self.num, 1 << -self.exp2)

    def as_integer_ratio(self) -> tuple[int, int]:
        """``(numerator, denominator)`` in lowest terms, denominator positive."""
        f = self.to_fraction()
        return f.numerator, f.denominator

    def is_zero(self) -> bool:
        """Whether the value is zero."""
        return self.num == 0

    def __neg__(self) -> Dyadic:
        return Dyadic(-self.num, self.exp2)

    def __abs__(self) -> Dyadic:
        return Dyadic(abs(self.num), self.exp2)

    def __add__(self, other: Dyadic) -> Dyadic:
        if not isinstance(other, Dyadic):
            return NotImplemented
        if self.num == 0:
            return other
        if other.num == 0:
            return self
        e = min(self.exp2, other.exp2)
        return Dyadic((self.num << (self.exp2 - e)) + (other.num << (other.exp2 - e)), e)

    def __sub__(self, other: Dyadic) -> Dyadic:
        if not isinstance(other, Dyadic):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other: Dyadic) -> Dyadic:
        if not isinstance(other, Dyadic):
            return NotImplemented
        return Dyadic(self.num * other.num, self.exp2 + other.exp2)

    def __lt__(self, other: Dyadic) -> bool:
        if not isinstance(other, Dyadic):
            return NotImplemented
        return (self - other).num < 0

    def round_nearest(self) -> float:
        """The nearest float64 (ties to even); raises ``compress.overflow`` when the value
        rounds beyond the largest finite float64."""
        return self._round("nearest")

    def round_up(self) -> float:
        """The smallest float64 ``>= self``: ``inf`` when ``self`` exceeds the largest finite
        float64 (check :attr:`round_up_overflows` to record that)."""
        return self._round("up")

    def round_down(self) -> float:
        """The largest float64 ``<= self``; raises ``compress.overflow`` when ``self`` is below
        the most negative finite float64."""
        return self._round("down")

    @property
    def round_up_overflows(self) -> bool:
        """Whether :meth:`round_up` is ``inf`` (the value exceeds the largest finite float64)."""
        return math.isinf(self.round_up())

    def _round(self, mode: Literal["nearest", "up", "down"]) -> float:
        return _round(self.num, 1, self.exp2, mode, f"Dyadic {self.to_json()}")

    def ratio(self, other: Dyadic) -> tuple[float, float]:
        """``self / other`` rounded to nearest and rounded up, both from the exact quotient.

        Raises ``compress.zero_division`` when ``other`` is zero, and ``compress.overflow``
        when the nearest float64 overflows.
        """
        if not isinstance(other, Dyadic):
            raise _err(
                f"Dyadic.ratio needs a Dyadic, got {type(other).__name__}", "compress.dyadic"
            )
        if other.num == 0:
            raise _err(
                f"Dyadic.ratio divides by zero ({self.to_json()} / 0)",
                "compress.zero_division",
                "a relative error is undefined for an all-zero reference; report the absolute "
                "error instead",
            )
        n, d = (self.num, other.num) if other.num > 0 else (-self.num, -other.num)
        what = f"Dyadic ratio {self.to_json()} / {other.to_json()}"
        e = self.exp2 - other.exp2
        return _round(n, d, e, "nearest", what), _round(n, d, e, "up", what)

    def to_json(self) -> dict[str, Any]:
        """``{"num": hex string, "exp2": int}``, the canonical exact form."""
        return {"num": hex(self.num), "exp2": self.exp2}

    @classmethod
    def from_json(cls, d: object) -> Dyadic:
        """Strict inverse of :meth:`to_json`: exact keys, exact types (bool is not int), the
        canonical lowercase hex of a normalized value, and bounded sizes
        (:data:`DYADIC_MAX_BITS`, :data:`DYADIC_MAX_EXP2`); anything else raises
        :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != {"num", "exp2"}:
            raise CanonicalFormError(
                f"a Dyadic is exactly {{'num', 'exp2'}}, got {d!r:.200}", code="compress.dyadic"
            )
        num_s, exp2 = d["num"], d["exp2"]
        if type(exp2) is not int or abs(exp2) > DYADIC_MAX_EXP2:
            raise CanonicalFormError(
                f"Dyadic exp2 must be an int (not bool) with |exp2| <= {DYADIC_MAX_EXP2}, "
                f"got {exp2!r:.100}",
                code="compress.dyadic",
            )
        if type(num_s) is not str or len(num_s) > DYADIC_MAX_BITS // 4 + 3:
            raise CanonicalFormError(
                f"Dyadic num must be a hex string of at most {DYADIC_MAX_BITS} bits, "
                f"got {num_s!r:.100}",
                code="compress.dyadic",
            )
        try:
            num = int(num_s, 16)
        except ValueError:
            num = None
        if num is None or hex(num) != num_s or num.bit_length() > DYADIC_MAX_BITS:
            raise CanonicalFormError(
                f"Dyadic num {num_s!r:.100} is not canonical hex (like '0x1f' or '-0x3', at most "
                f"{DYADIC_MAX_BITS} bits)",
                code="compress.dyadic",
            )
        out = cls(num, exp2)
        if out.num != num or out.exp2 != exp2:
            raise CanonicalFormError(
                f"Dyadic {num_s}*2**{exp2} is not normalized (num odd, or 0 with exp2 0); "
                f"write {out.to_json()}",
                code="compress.dyadic",
            )
        return out


_ZERO = Dyadic(0, 0)


def _ceil_sqrt(d: Dyadic) -> Dyadic:
    """A dyadic upper bound of ``sqrt(d)`` within a relative ``2**-63`` (``d >= 0``)."""
    if d.num < 0:
        raise _err(f"square root of a negative Dyadic {d.to_json()}", "compress.dyadic")
    if d.num == 0:
        return _ZERO
    n, e = d.num, d.exp2
    if e % 2:
        n, e = n << 1, e - 1
    s = max(0, (130 - n.bit_length()) // 2)  # at least 128 bits, so the root has >= 64
    n, e = n << (2 * s), e - 2 * s
    r = math.isqrt(n)
    if r * r < n:
        r += 1
    return Dyadic(r, e // 2)


# --------------------------------------------------------------------------------------
# Bit decoding and integer digit accumulation

_Locate = Callable[[int], tuple[int, ...]]


def _check_tensor(t: object, what: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise _err(f"{what} needs a torch.Tensor, got {type(t).__name__}", "compress.input")
    if t.layout != torch.strided:
        raise _err(f"{what} needs a dense (strided) tensor, got {t.layout}", "compress.input")
    if t.device.type != "cpu":
        raise _err(f"{what} runs on CPU; move the tensor first (got {t.device})", "compress.input")
    return t.detach().resolve_neg()


def _check_f64(t: object, what: str) -> torch.Tensor:
    out = _check_tensor(t, what)
    if out.dtype != torch.float64:
        raise _err(
            f"{what} needs a float64 tensor, got {out.dtype}; upcast exactly with "
            "t.to(torch.float64) first",
            "compress.input",
        )
    return out


def _unravel(pos: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for d in reversed(shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _flat_locate(start: int, shape: tuple[int, ...]) -> _Locate:
    return lambda i: _unravel(start + i, shape)


def _refuse_nonfinite(bad: torch.Tensor, piece: torch.Tensor, locate: _Locate, what: str) -> None:
    """Raise ``compress.nonfinite`` for the first True of ``bad`` (flat, aligned with
    ``piece``); ``locate`` maps a position in the piece to the element's index."""
    hits = bad.nonzero()
    if hits.numel() == 0:
        return
    local = int(hits[0, 0])
    v = float(piece[local].item())
    raise _err(
        f"{what}: element {locate(local)} is {v!r}; exact sums and norms are defined only "
        "for finite values",
        "compress.nonfinite",
        "find and fix the NaN or infinity in the source tensor; arah never skips or zeroes "
        "non-finite values",
    )


def _decode(
    x: torch.Tensor, locate: _Locate | None, what: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat float64 -> ``(neg, M, F)`` with ``|x| = M * 2**(F - 1074)``, from the bits
    (``locate`` None: the caller already knows every value is finite)."""
    bits = x.view(torch.int64)
    biased = (bits >> 52) & 0x7FF
    if locate is not None:
        _refuse_nonfinite(biased == 0x7FF, x, locate, what)
    frac = bits & _F64_FRAC_MASK
    m = torch.where(biased > 0, frac | (1 << 52), frac)
    f = (biased - 1).clamp_(min=0)
    return bits < 0, m, f


def _limbs(m: torch.Tensor) -> list[torch.Tensor]:
    return [m & _DIGIT_MASK, (m >> _DIGIT_BITS) & _DIGIT_MASK, m >> (2 * _DIGIT_BITS)]


def _product_digits(mx: torch.Tensor, my: torch.Tensor) -> list[torch.Tensor]:
    """Six 18-bit digits of ``mx * my`` (both below ``2**53``, so the product is below
    ``2**106``); every limb product is below ``2**36`` and every digit sum below ``2**38``."""
    x = _limbs(mx)
    if my is mx:  # a square: six limb products instead of nine
        sums = [
            x[0] * x[0],
            (x[0] * x[1]) << 1,
            ((x[0] * x[2]) << 1) + x[1] * x[1],
            (x[1] * x[2]) << 1,
            x[2] * x[2],
        ]
    else:
        y = _limbs(my)
        sums = [
            x[0] * y[0],
            x[0] * y[1] + x[1] * y[0],
            x[0] * y[2] + x[1] * y[1] + x[2] * y[0],
            x[1] * y[2] + x[2] * y[1],
            x[2] * y[2],
        ]
    digits: list[torch.Tensor] = []
    carry = torch.zeros_like(mx)
    for s in sums:
        t = s + carry
        digits.append(t & _DIGIT_MASK)
        carry = t >> _DIGIT_BITS
    digits.append(carry)  # below 2**16
    return digits


class _Accumulator:
    """Exact per-group sums on a base-``2**18`` digit grid (int64 buckets; see the module
    docstring for why no bucket can overflow)."""

    def __init__(self, groups: int, positions: int, exp2: int) -> None:
        self.groups = groups
        self.positions = positions
        self.exp2 = exp2
        self.acc = torch.zeros(groups * positions, dtype=torch.int64)
        self.pending = 0  # terms added since the last normalization

    def add(
        self,
        digits: Sequence[torch.Tensor],
        place: tuple[torch.Tensor, torch.Tensor],
        group: torch.Tensor | None,
    ) -> None:
        """Add ``sign * sum_k digits[k] * 2**(18 k + f)`` per element to its group, with
        ``place = _place(f, neg)`` (every digit below ``2**18``)."""
        q, scale = place
        n = q.numel()
        if n == 0:
            return
        if self.pending + n > _MAX_TERMS:
            self.normalize()
        self.pending += n
        base = q if group is None else group * self.positions + q
        for k, digit in enumerate(digits):
            # digit k lands at position q + k: index the buffer shifted by k (the top
            # positions are headroom, so q + k stays inside its group's row)
            self.acc[k:].scatter_add_(0, base, digit * scale)  # |.| < 2**18 * 2**17

    def normalize(self) -> None:
        """Propagate carries: every digit except the top one ends in ``[0, 2**18)``."""
        a = self.acc.view(self.groups, self.positions)
        for p in range(self.positions - 1):
            col = a[:, p]
            carry = col >> _DIGIT_BITS
            if bool(carry.any()):
                col.bitwise_and_(_DIGIT_MASK)
                a[:, p + 1] += carry
        self.pending = 0

    def _value(self, row: Sequence[int]) -> Dyadic:
        total = 0
        for digit in reversed(row):
            total = (total << _DIGIT_BITS) + digit
        return Dyadic(total, self.exp2)

    def results(self) -> list[Dyadic]:
        """The exact sum of every group."""
        self.normalize()
        return [self._value(row) for row in self.acc.view(self.groups, self.positions).tolist()]

    def max_result(self) -> Dyadic:
        """The largest group sum, found without converting every group: once normalized,
        values compare lexicographically from the top (signed) digit down."""
        self.normalize()
        if self.groups == 0:
            return _ZERO
        a = self.acc.view(self.groups, self.positions)
        cand = torch.arange(self.groups)
        for p in range(self.positions - 1, -1, -1):
            col = a[cand, p]
            cand = cand[col == col.max()]
            if cand.numel() == 1:
                break
        return self._value(a[int(cand[0])].tolist())


def _place(f: torch.Tensor, neg: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` with ``f = 18 q + r`` and ``scale = (-1)**neg * 2**r`` (``r < 18``)."""
    q = torch.div(f, _DIGIT_BITS, rounding_mode="floor")
    scale = 1 << (f - q * _DIGIT_BITS)
    if neg is not None:
        scale = torch.where(neg, -scale, scale)
    return q, scale


def _chunk_elements() -> int:
    if not 1 <= EXACT_CHUNK_ELEMENTS <= 1 << 24:
        raise _err(
            f"EXACT_CHUNK_ELEMENTS must be in [1, 2**24], got {EXACT_CHUNK_ELEMENTS}",
            "compress.input",
        )
    return EXACT_CHUNK_ELEMENTS


# --------------------------------------------------------------------------------------
# Whole-tensor sums


def exact_sum(t: torch.Tensor) -> Dyadic:
    """The exact sum of a float64 CPU tensor (any shape; empty sums to zero).

    Raises ``compress.nonfinite`` for a NaN or infinity, ``compress.input`` for a non-float64
    or non-CPU input.
    """
    t = _check_f64(t, "exact_sum")
    shape, flat, step = tuple(t.shape), t.reshape(-1), _chunk_elements()
    acc = _Accumulator(1, _SINGLE_POSITIONS, _SINGLE_EXP)
    for start in range(0, flat.numel(), step):
        neg, m, f = _decode(flat[start : start + step], _flat_locate(start, shape), "exact_sum")
        acc.add(_limbs(m), _place(f, neg), None)
    return acc.results()[0]


def exact_sum_sq(t: torch.Tensor) -> Dyadic:
    """The exact sum of squares of a float64 CPU tensor (the squared Frobenius norm).

    Squares are formed from limb products, so no 106-bit product is ever rounded.
    """
    t = _check_f64(t, "exact_sum_sq")
    shape, flat, step = tuple(t.shape), t.reshape(-1), _chunk_elements()
    acc = _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP)
    for start in range(0, flat.numel(), step):
        _, m, f = _decode(flat[start : start + step], _flat_locate(start, shape), "exact_sum_sq")
        acc.add(_product_digits(m, m), _place(2 * f, None), None)
    return acc.results()[0]


# --------------------------------------------------------------------------------------
# Row-wise passes (absolute row sums of a tensor or of an exact difference)


@dataclass
class _RowPass:
    """One streaming pass over the rows of a 2-D view ``a`` (or of ``a - b``).

    Rows are summed in blocks of at most :data:`GROUP_LIMIT` rows, read in tiles of about
    :data:`EXACT_CHUNK_ELEMENTS` elements (a row longer than a chunk is read in column
    pieces), so memory stays bounded whatever the shape. Optionally also accumulates the
    squared Frobenius norm, the exact maximum ``|.|`` and, for at most :data:`GROUP_LIMIT`
    columns, the absolute column sums.
    """

    a: torch.Tensor
    b: torch.Tensor | None
    index: Callable[[int, int], tuple[int, ...]]
    what: str
    keep_rows: bool = False
    fro: _Accumulator | None = None
    cols: _Accumulator | None = None
    track_max: bool = False
    row_sums: list[Dyadic] = field(default_factory=list)
    max_row: Dyadic = field(default_factory=lambda: _ZERO)
    max_abs: Dyadic = field(default_factory=lambda: _ZERO)

    def run(self) -> None:
        rows, cols = self.a.shape
        if rows == 0:
            return
        chunk = _chunk_elements()
        block = min(GROUP_LIMIT, rows)
        for r0 in range(0, rows, block):
            r1 = min(rows, r0 + block)
            acc = _Accumulator(r1 - r0, _SINGLE_POSITIONS, _SINGLE_EXP)
            if 0 < cols <= chunk:  # tiles of whole rows
                step = max(1, chunk // cols)
                for t0 in range(r0, r1, step):
                    self._tile(acc, r0, t0, min(r1, t0 + step), 0, cols)
            elif cols:  # rows longer than a chunk: column pieces of one row
                for t0 in range(r0, r1):
                    for c0 in range(0, cols, chunk):
                        self._tile(acc, r0, t0, t0 + 1, c0, min(cols, c0 + chunk))
            if self.keep_rows:
                self.row_sums.extend(acc.results())
            else:
                self.max_row = max(self.max_row, acc.max_result())

    def _tile(self, acc: _Accumulator, r0: int, t0: int, t1: int, c0: int, c1: int) -> None:
        """Rows ``t0:t1`` and columns ``c0:c1``, in a block whose first row is ``r0``."""
        w = c1 - c0
        index = self.index

        def locate(i: int) -> tuple[int, ...]:
            return index(t0 + i // w, c0 + i % w)

        x = self.a[t0:t1, c0:c1].reshape(-1)
        local = torch.arange(x.numel(), dtype=torch.int64)
        g_row = torch.div(local, w, rounding_mode="floor")
        g_col = local - g_row * w + c0 if self.cols is not None else None
        if t0 > r0:
            g_row += t0 - r0
        if self.b is None:
            _, m, f = _decode(x, locate, self.what)
            acc.add(_limbs(m), _place(f, None), g_row)
            return
        hi, lo = _diff_piece(x, self.b[t0:t1, c0:c1].reshape(-1), locate, self.what)
        neg_h, m_h, f_h = _decode(hi, None, self.what)
        limbs_h, place_h = _limbs(m_h), _place(f_h, None)
        # |D| = |hi| + sign(hi) lo: TwoSum's lo never flips the sign of hi (hi == 0 only
        # when D == 0); lo is zero wherever the difference is exact in float64.
        acc.add(limbs_h, place_h, g_row)
        if self.cols is not None:
            self.cols.add(limbs_h, place_h, g_col)
        if self.fro is not None:  # D**2 = hi**2 + 2 hi lo + lo**2
            self.fro.add(_product_digits(m_h, m_h), _place(2 * f_h, None), None)
        if self.track_max:
            self.max_abs = max(self.max_abs, _max_abs_piece(hi, lo))
        nz = (lo != 0).nonzero().view(-1)
        if nz.numel() == 0:
            return
        neg_l, m_l, f_l = _decode(lo[nz], None, self.what)
        h_m, h_f = m_h[nz], f_h[nz]
        cross_neg = neg_l ^ neg_h[nz]
        limbs_l, place_l = _limbs(m_l), _place(f_l, cross_neg)
        acc.add(limbs_l, place_l, g_row[nz])
        if self.cols is not None and g_col is not None:
            self.cols.add(limbs_l, place_l, g_col[nz])
        if self.fro is not None:
            self.fro.add(_product_digits(h_m, m_l), _place(h_f + f_l + 1, cross_neg), None)
            self.fro.add(_product_digits(m_l, m_l), _place(2 * f_l, None), None)


def exact_abs_sums(t2d: torch.Tensor, dim: int) -> list[Dyadic]:
    """Exact sums of absolute values of a 2-D float64 CPU tensor, reducing over ``dim``
    (as in ``t.abs().sum(dim)``): ``dim=1`` gives one sum per row (their max is the
    infinity norm), ``dim=0`` one per column (their max is the 1-norm)."""
    t = _check_f64(t2d, "exact_abs_sums")
    if t.dim() != 2 or isinstance(dim, bool) or dim not in (0, 1):
        raise _err(
            f"exact_abs_sums needs a 2-D tensor and dim 0 or 1, got shape {tuple(t.shape)} "
            f"and dim {dim!r}",
            "compress.input",
        )
    if dim == 1:
        p = _RowPass(t, None, lambda r, c: (r, c), "exact_abs_sums", keep_rows=True)
    else:
        p = _RowPass(t.t(), None, lambda r, c: (c, r), "exact_abs_sums", keep_rows=True)
    p.run()
    return p.row_sums


# --------------------------------------------------------------------------------------
# Exact differences and their norms


def _check_float(t: object, what: str) -> torch.Tensor:
    out = _check_tensor(t, what)
    if not out.dtype.is_floating_point:
        raise _err(f"{what} needs a float tensor, got {out.dtype}", "compress.input")
    try:
        dtype_name(out.dtype)
    except RecipeError as exc:
        raise _err(f"{what}: {exc}", "compress.input") from None
    return out


def _two_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """TwoSum of ``a + (-b)``: ``hi = fl(a - b)`` and ``lo = (a - b) - hi`` exactly (Knuth;
    needs round to nearest and gradual underflow, and no overflow, which callers check)."""
    nb = -b
    hi = a + nb
    bv = hi - a
    av = hi - bv
    lo = (a - av) + (nb - bv)
    return hi, lo


def _diff_piece(
    a: torch.Tensor, b: torch.Tensor, locate: _Locate, what: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)`` of ``a - b`` for flat pieces (call under :func:`exact_fp`)."""
    a64 = a.to(torch.float64)  # exact for every supported float dtype (gradual underflow held)
    b64 = b.to(torch.float64)
    hi, lo = _two_diff(a64, b64)
    bad = ~(hi.isfinite() & lo.isfinite())  # a NaN or infinity in a or b propagates here
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        for t, which in ((a64, "first"), (b64, "second")):
            _refuse_nonfinite(
                ~t[i : i + 1].isfinite(),
                t[i : i + 1],
                lambda _: locate(i),
                f"{what} ({which} tensor)",
            )
        raise _err(
            f"{what}: the difference at element {locate(i)} overflows float64 "
            f"({float(a64[i])!r} - {float(b64[i])!r})",
            "compress.overflow",
        )
    return hi, lo


def _check_pair(a: object, b: object, what: str) -> tuple[torch.Tensor, torch.Tensor]:
    a_t, b_t = _check_float(a, what), _check_float(b, what)
    if a_t.shape != b_t.shape:
        raise _err(
            f"{what} needs equal shapes, got {tuple(a_t.shape)} and {tuple(b_t.shape)}",
            "compress.input",
        )
    return a_t, b_t


def exact_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)``, float64 tensors of ``a``'s shape with ``hi + lo == a - b`` exactly and
    ``hi`` the float64 nearest ``a - b``.

    ``a`` and ``b`` are CPU tensors of any supported float dtype (upcast exactly). Raises
    ``compress.nonfinite`` for a NaN or infinity in either, and ``compress.overflow`` when a
    float64 difference overflows.
    """
    a_t, b_t = _check_pair(a, b, "exact_diff")
    shape, step = tuple(a_t.shape), _chunk_elements()
    fa, fb = a_t.reshape(-1), b_t.reshape(-1)
    hi = torch.empty(shape, dtype=torch.float64)
    lo = torch.empty(shape, dtype=torch.float64)
    hv, lv = hi.view(-1), lo.view(-1)
    with exact_fp(user_code=False):
        for s in range(0, fa.numel(), step):
            e = s + step
            hv[s:e], lv[s:e] = _diff_piece(fa[s:e], fb[s:e], _flat_locate(s, shape), "exact_diff")
    return hi, lo


@dataclass(frozen=True, slots=True)
class ExactNorms:
    """Exact norms of a difference ``D`` viewed as a matrix (see :func:`exact_diff_norms`).

    * ``fro_sq``: ``sum(D**2)``, the squared Frobenius norm;
    * ``max_abs``: ``max |D|``;
    * ``l1``: the matrix 1-norm, the largest column sum of ``|D|``;
    * ``linf``: the matrix infinity-norm, the largest row sum of ``|D|``;
    * ``spectral_upper``: an upper bound of the spectral norm, ``sqrt(l1 * linf)`` rounded
      up to a dyadic within a relative ``2**-63`` (``||D||_2**2 <= ||D||_1 ||D||_inf``).

    All are exact non-negative :class:`Dyadic` values; round them with
    :meth:`Dyadic.round_up` and friends.
    """

    fro_sq: Dyadic
    max_abs: Dyadic
    l1: Dyadic
    linf: Dyadic
    spectral_upper: Dyadic

    def __post_init__(self) -> None:
        for name in _NORM_KEYS:
            value = getattr(self, name)
            if not isinstance(value, Dyadic) or value.num < 0:
                raise _err(
                    f"ExactNorms.{name} must be a non-negative Dyadic, got {value!r:.100}",
                    "compress.dyadic",
                )

    def to_json(self) -> dict[str, Any]:
        """Every field as its :meth:`Dyadic.to_json` form."""
        return {name: getattr(self, name).to_json() for name in _NORM_KEYS}

    @classmethod
    def from_json(cls, d: object) -> ExactNorms:
        """Strict inverse of :meth:`to_json` (exact key set; raises
        :class:`~arah.errors.CanonicalFormError`)."""
        if not isinstance(d, Mapping) or set(d) != set(_NORM_KEYS):
            raise CanonicalFormError(
                f"ExactNorms is exactly {list(_NORM_KEYS)}, got {d!r:.200}",
                code="compress.dyadic",
            )
        values = {name: Dyadic.from_json(d[name]) for name in _NORM_KEYS}
        try:
            return cls(**values)
        except CompressionError as exc:
            raise CanonicalFormError(str(exc), code="compress.dyadic") from None


_NORM_KEYS = ("fro_sq", "max_abs", "l1", "linf", "spectral_upper")


def _matrix_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return shape[0], 1
    return shape[0], math.prod(shape[1:])


def exact_diff_norms(ref: torch.Tensor, approx: torch.Tensor) -> ExactNorms:
    """Exact norms of ``D = approx - ref`` (CPU tensors of any supported float dtype, equal
    shapes), computed from the exact :func:`exact_diff` pair in a streaming pass.

    ``D`` is viewed as a matrix: a 0-d tensor as 1x1, a 1-d tensor as a column, and an
    n-d tensor as ``(shape[0], prod(shape[1:]))`` (the convention of ``nn.Linear`` and
    convolution weights). Raises like :func:`exact_diff`.
    """
    r_t, a_t = _check_pair(ref, approx, "exact_diff_norms")
    shape = tuple(r_t.shape)
    rows, cols = _matrix_shape(shape)
    what = "exact_diff_norms"
    fro = _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP)
    with exact_fp(user_code=False):
        if rows <= 1 or cols <= 1:  # a vector: one pass for its single row or column sum
            n = rows * cols
            flat_a, flat_r = a_t.reshape(1, n), r_t.reshape(1, n)
            p = _RowPass(flat_a, flat_r, lambda _r, c: _unravel(c, shape), what, fro=fro)
            p.track_max = True
            p.run()
            total, best = p.max_row, p.max_abs
            l1, linf = (total, best) if cols == 1 else (best, total)
        else:
            a2, r2 = a_t.reshape(rows, cols), r_t.reshape(rows, cols)

            def index(r: int, c: int) -> tuple[int, ...]:
                return _unravel(r * cols + c, shape)

            col_acc = (
                _Accumulator(cols, _SINGLE_POSITIONS, _SINGLE_EXP) if cols <= GROUP_LIMIT else None
            )
            p = _RowPass(a2, r2, index, what, fro=fro, cols=col_acc, track_max=True)
            p.run()
            linf, best = p.max_row, p.max_abs
            if col_acc is not None:
                l1 = col_acc.max_result()
            else:  # too many columns to hold at once: a second pass over the transpose
                q = _RowPass(a2.t(), r2.t(), lambda c, r: index(r, c), what)
                q.run()
                l1 = q.max_row
    return ExactNorms(fro.results()[0], best, l1, linf, _ceil_sqrt(l1 * linf))


def _max_abs_piece(hi: torch.Tensor, lo: torch.Tensor) -> Dyadic:
    """Exact ``max |hi + lo|`` over a piece. Rounding to nearest is monotonic, so the
    maximum is attained where ``|hi|`` is largest; there ``|hi + lo| = |hi| + sign(hi) lo``."""
    if hi.numel() == 0:
        return _ZERO
    mag = hi.abs()
    top = mag.max()
    at = (mag == top).nonzero().view(-1)
    signed_lo = torch.where(hi[at] < 0, -lo[at], lo[at])
    return Dyadic.from_float(float(top)) + Dyadic.from_float(float(signed_lo.max()))


# --------------------------------------------------------------------------------------
# Exact fp16 matrix product


def _f16_scaled(t: torch.Tensor, what: str) -> torch.Tensor:
    """float16 -> int64 ``t * 2**24`` exactly (``|.| < 2**40``), decoded from the bits."""
    bits = t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    biased = (bits >> 10) & 0x1F
    flat_bits = biased.reshape(-1)
    bad = flat_bits == 0x1F
    if bool(bad.any()):
        _refuse_nonfinite(
            bad, t.reshape(-1).to(torch.float64), _flat_locate(0, tuple(t.shape)), what
        )
    frac = bits & 0x3FF
    m = torch.where(biased > 0, frac | 0x400, frac)
    v = m << (biased - 1).clamp_(min=0)
    return torch.where(bits >> 15 == 1, -v, v)


def _split20(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mag = v.abs()
    hi, lo = mag >> 20, mag & ((1 << 20) - 1)
    neg = v < 0
    return torch.where(neg, -hi, hi), torch.where(neg, -lo, lo)


def matmul_exact(u_f16: torch.Tensor, v_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)``, float64 tensors with ``hi + lo == U @ V`` exactly and ``hi`` the float64
    nearest ``U @ V``, for float16 CPU matrices ``U`` (m x r) and ``V`` (r x n).

    Each fp16 value times ``2**24`` is an integer below ``2**40``; it is split into two
    20-bit limbs, and four int64 matmuls of limbs (exact: ``r <= 2**22`` keeps every sum
    below ``2**62``) are carry-combined into the exact product (Ozaki-style splitting).
    Raises ``compress.nonfinite`` for NaN or infinity and ``compress.input`` for bad
    shapes, dtypes or ``r > MATMUL_MAX_INNER``.
    """
    u = _check_tensor(u_f16, "matmul_exact")
    v = _check_tensor(v_f16, "matmul_exact")
    if u.dtype != torch.float16 or v.dtype != torch.float16:
        raise _err(
            f"matmul_exact needs float16 factors, got {u.dtype} and {v.dtype}", "compress.input"
        )
    if u.dim() != 2 or v.dim() != 2 or u.shape[1] != v.shape[0]:
        raise _err(
            f"matmul_exact needs (m, r) @ (r, n), got {tuple(u.shape)} @ {tuple(v.shape)}",
            "compress.input",
        )
    if u.shape[1] > MATMUL_MAX_INNER:
        raise _err(
            f"matmul_exact inner dimension {u.shape[1]} exceeds {MATMUL_MAX_INNER}",
            "compress.input",
            "split the factors along the inner dimension and add the exact parts",
        )
    u1, u0 = _split20(_f16_scaled(u, "matmul_exact (U)"))
    v1, v0 = _split20(_f16_scaled(v, "matmul_exact (V)"))
    a, b1, b2, c = u1 @ v1, u1 @ v0, u0 @ v1, u0 @ v0  # each |.| <= r * 2**40 <= 2**62
    mask20 = (1 << 20) - 1
    d0, carry = c & mask20, c >> 20
    t = b1 + carry
    d1a, c1 = t & mask20, t >> 20
    t = b2 + d1a
    d1, c2 = t & mask20, t >> 20
    top = a + c1 + c2  # U @ V * 2**48 == top * 2**40 + d1 * 2**20 + d0
    hi_int = top >> 10  # below 2**53 in magnitude: exact in float64
    lo_int = ((top & 1023) << 40) | (d1 << 20) | d0  # in [0, 2**50): exact in float64
    with exact_fp(user_code=False):
        hi_f = hi_int.to(torch.float64) * 4.0  # * 2**50 * 2**-48, exact
        lo_f = lo_int.to(torch.float64) * 2.0**-48
        hi, lo = _two_diff(hi_f, -lo_f)  # renormalize: hi = fl(U @ V), lo exact remainder
    return hi, lo
