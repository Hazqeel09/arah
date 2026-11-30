"""Exact dyadic arithmetic: arah's single module for exact sums, norms, maxima, square roots
and products of tensors.

Float reductions depend on summation order, thread count, device and BLAS, so arah never
trusts one where a value must be reproducible. Every finite binary float, and every
integer, is a *dyadic rational* ``num * 2**exp2``; sums and products of dyadics are
dyadics, so they are computed with no rounding at all and rounded once, in a stated
direction, at the very end.

Method (an integer form of exact summation by splitting; see the references below):

* a float of any supported format is decoded **from its bits** (no float operation, so the
  result does not depend on flush-to-zero or on the device): ``|x| = M * 2**(F - 1074)``
  with an integer significand ``M < 2**53`` and ``0 <= F <= 2045`` (one grid for every
  format: float64 subnormals have ``F = 0``). An integer ``x`` is ``x * 2**0`` (``F = 1074``);
* ``M`` is split into 18-bit limbs (three for floats, four for 64-bit integers);
  ``F = 18 q + r`` places limb ``k``, times ``2**r`` (``r < 18``, so below ``2**36``), at digit
  position ``q + k`` of a base-``2**18`` grid. A product of two values becomes 18-bit digits
  (limb products are below ``2**36``; their per-position sums, below ``2**38``, are
  carry-propagated) on a second grid whose position 0 is ``2**-2148``;
* those values are summed per (group, position) bucket in int64 with ``scatter_add_``, on
  the input's device. A bucket receives at most one value below ``2**36`` per term, and an
  accumulator normalizes before more than ``2**26`` terms have been added since its last
  normalization, so no bucket can exceed ``2**62``: int64 never overflows. Integer addition
  is associative, so the buckets are the same on CPU and CUDA, whatever the order of the
  (atomic) additions. Normalization propagates carries so every digit but the top one is
  back in ``[0, 2**18)`` (the top positions are headroom that only ever receives carries);
* the digits are combined into one Python integer per group at the end.

Nothing is rounded, so results are the same for every chunk size, stride, summation order
and device. Inputs are read in row-major chunks of :data:`EXACT_CHUNK_ELEMENTS` taken over
the tensor's own strides: a non-contiguous tensor is never copied whole.

Rounding a :class:`Dyadic` (and its square root) to float64 is done in integer arithmetic
and assembled from bits, so it is independent of the floating-point environment too.
:func:`exact_diff` and :func:`exact_diff_norms` use float operations (an exact upcast,
TwoSum); on CPU they run under :func:`arah._fpenv.exact_fp`, which refuses to compute with
subnormals flushed. :func:`matmul_exact` uses float64 GEMMs on integers only, which no
flush mode can change, after :func:`arah._fpenv.check_dgemm` has verified that the DGEMM is
IEEE (cuBLAS can silently emulate it).

Non-finite values (NaN, infinities) are refused by default with a
:class:`~arah.errors.CompressionError` (code ``compress.nonfinite``) naming the first
offending element. The reductions that take ``nonfinite="exclude"`` instead leave them out
and return how many were left out; they are never summed, skipped or counted silently.

References (none re-read for this module; its exactness rests on the bounds stated in each
docstring and on tests against :class:`fractions.Fraction`):

* T. Ogita, S. M. Rump, S. Oishi, "Accurate sum and dot product", SIAM J. Sci. Comput.
  26(6), 2005 (error-free transformations; TwoSum);
* S. M. Rump, T. Ogita, S. Oishi, "Accurate floating-point summation part I: faithful
  rounding", SIAM J. Sci. Comput. 31(1), 2008 (summation by splitting into aligned pieces);
* K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix
  multiplication by using fast routines of matrix multiplication and its applications",
  Numer. Algorithms 59, 2012 (splitting factors into slices whose floating-point products
  are exact: the Ozaki scheme);
* H. Ootomo, K. Ozaki, R. Yokota, "DGEMM on integer matrix multiplication unit", IJHPCA,
  2024, and K. Ozaki, Y. Uchino, T. Imamura, "Ozaki Scheme II: a GEMM-oriented emulation of
  floating-point matrix multiplication using an integer modular technique", 2025 (integer
  slices on fast matrix units);
* D. E. Knuth, TAOCP vol. 2, sec. 4.2.2 (TwoSum).
"""

from __future__ import annotations

import contextlib
import math
import numbers
import operator
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import total_ordering
from typing import Any, Literal, overload

import torch

from arah._fpenv import check_dgemm, dgemm, exact_fp
from arah.errors import CanonicalFormError, CompressionError, RecipeError
from arah.tensor_id import dtype_name

__all__ = [
    "DYADIC_MAX_BITS",
    "DYADIC_MAX_EXP2",
    "EXACT_CHUNK_ELEMENTS",
    "GROUP_LIMIT",
    "MATMUL_INNER_CHUNK",
    "MATMUL_MAX_INNER",
    "MATMUL_TILE",
    "Dyadic",
    "ExactNorms",
    "ExactSum",
    "ExactSumSq",
    "exact_abs_sums",
    "exact_diff",
    "exact_diff_norms",
    "exact_max_abs",
    "exact_sum",
    "exact_sum_sq",
    "matmul_exact",
    "sqrt_ratio",
]

EXACT_CHUNK_ELEMENTS = 1 << 18
"""Elements processed per chunk, at most ``2**24``. It bounds scratch memory (a few dozen
int64 temporaries of this length; a non-contiguous input is copied at most three chunks at
a time) and was chosen for cache-friendly throughput; results never depend on it."""

GROUP_LIMIT = 1 << 16
"""Most groups (rows or columns) whose sums are held at once (``GROUP_LIMIT`` x 120 int64
digits, 63 MiB); larger row counts are streamed in blocks, and more columns than this are
summed in column blocks by further passes."""

MATMUL_MAX_INNER = 1 << 22
"""Largest inner dimension :func:`matmul_exact` accepts (keeps every int64 sum of partial
products below ``2**62``)."""

MATMUL_INNER_CHUNK = 1 << 13
"""Largest inner-dimension slice of each float64 GEMM in :func:`matmul_exact` (keeps every
partial sum below ``2**53``, so the GEMM is exact)."""

MATMUL_TILE = 512
"""Output rows and columns per tile of :func:`matmul_exact`; with inner slices of at most
``2**19 / MATMUL_TILE`` it bounds the scratch memory to about 100 MiB, whatever the
sizes."""

DYADIC_MAX_BITS = 1 << 16
"""Largest numerator bit length of a :class:`Dyadic` (exact norms of any real tensor need a
few thousand bits). Bounding it keeps every operation's memory and time bounded."""

DYADIC_MAX_EXP2 = 1 << 16
"""Largest ``|exp2|`` of a :class:`Dyadic`."""

_DIGIT_BITS = 18
_DIGIT_MASK = (1 << _DIGIT_BITS) - 1
_MAX_TERMS = 1 << 26  # terms between normalizations: 2**26 * 2**36 = 2**62 < 2**63
_SINGLE_EXP = -1074  # exponent of digit position 0 for single values
_PRODUCT_EXP = 2 * _SINGLE_EXP  # ... and for products of two values
_INT_F = -_SINGLE_EXP  # grid index F of the integer exponent 0
_SINGLE_POSITIONS = 2045 // _DIGIT_BITS + 3 + 4  # + 3 limbs, + 4 carry positions
_PRODUCT_POSITIONS = (2 * 2045) // _DIGIT_BITS + 6 + 4  # + 6 digits, + 4 carry positions
_F64_FRAC_MASK = (1 << 52) - 1
_F64_MAX = struct.unpack("<d", struct.pack("<Q", 0x7FEFFFFFFFFFFFFF))[0]
_INT64_MIN = -(1 << 63)

Mode = Literal["nearest", "up", "down"]
NonFinite = Literal["refuse", "exclude"]


def _err(message: str, code: str, hint: str | None = None) -> CompressionError:
    return CompressionError(message, code=code, hint=hint)


# --------------------------------------------------------------------------------------
# Correct rounding of rationals and of their square roots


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


def _round_pos(n: int, d: int, e: int, mode: Mode) -> float:
    """Round ``n / d * 2**e`` (``n, d > 0``) to float64 with IEEE semantics: beyond the
    finite range, rounding to nearest or up gives ``inf`` and rounding down the largest
    finite float64."""
    k = n.bit_length() - d.bit_length()  # n / d is in [2**(k-1), 2**(k+1))
    at_least = n >= (d << k) if k >= 0 else (n << -k) >= d
    b = k + e + (1 if at_least else 0)  # 2**(b-1) <= value < 2**b
    if b > 1024:
        return math.inf if mode != "down" else _F64_MAX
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
            return math.inf if mode != "down" else _F64_MAX
        return _bits_to_float((biased << 52) | (m - (1 << 52)))
    return _bits_to_float(m)  # subnormal (q == -1074)


def _round(n: int, d: int, e: int, mode: Mode) -> float:
    """Round ``n / d * 2**e`` (``d > 0``) to float64 with IEEE semantics (``-0.0`` for a
    negative value that rounds to zero)."""
    if n == 0:
        return 0.0
    if n > 0:
        return _round_pos(n, d, e, mode)
    flipped: Mode = mode if mode == "nearest" else ("down" if mode == "up" else "up")
    return -_round_pos(-n, d, e, flipped)


def _sqrt_round(n: int, d: int, e: int, mode: Mode) -> float:
    """``sqrt(n / d * 2**e)`` (``n >= 0``, ``d > 0``) correctly rounded to float64.

    With ``e`` made even, ``t = sqrt(n * 4**p / d)`` for a ``p`` that makes ``t >= 2**66`` and
    its unit at most ``2**-1080`` of the result. ``r = isqrt(n * 4**p // d)`` is
    ``floor(t)``; the sticky value ``r2 = 2 r + (t != r)`` equals ``2 t`` when the root is
    exact and lies strictly inside ``(2 r, 2 r + 2)`` otherwise. Float64 values and rounding
    midpoints are multiples of at least 4 units of ``r2`` there, so no boundary falls
    strictly inside that interval: rounding ``r2`` in any mode gives the rounding of ``2 t``.
    """
    if n == 0:
        return 0.0
    if e % 2:
        n, e = n << 1, e - 1
    half = e // 2
    p_rel = (136 - (n.bit_length() - d.bit_length())) // 2
    p = max(p_rel, half + 1080)
    big, small = (n << (2 * p), d) if p >= 0 else (n, d << (-2 * p))
    r = math.isqrt(big // small)  # == floor(sqrt(big / small))
    r2 = (r << 1) | (r * r * small != big)
    return _round(r2, 1, half - p - 1, mode)


def _check_mode(mode: object) -> Mode:
    if mode not in ("nearest", "up", "down"):
        raise _err(
            f"rounding mode must be 'nearest', 'up' or 'down', got {mode!r}", "compress.input"
        )
    return mode


# --------------------------------------------------------------------------------------
# Dyadic rationals


@total_ordering
@dataclass(frozen=True, slots=True, eq=False)
class Dyadic:
    """The exact dyadic rational ``num * 2**exp2``.

    Always normalized: ``num`` is odd, or ``num == 0`` and ``exp2 == 0`` (construction
    normalizes), so equal values have equal fields. ``num`` has at most
    :data:`DYADIC_MAX_BITS` bits and ``|exp2| <= DYADIC_MAX_EXP2`` after normalization
    (``compress.dyadic`` otherwise), so no operation can exhaust memory.

    Supports ``+``, ``-``, ``*``, ordering, ``==`` with ints and other rationals
    (:class:`fractions.Fraction`; it is not registered as :class:`numbers.Rational`),
    exact conversion to :class:`fractions.Fraction`, and correctly rounded float64 values
    of itself and of its square root.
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
        if num.bit_length() > DYADIC_MAX_BITS or abs(exp2) > DYADIC_MAX_EXP2:
            raise _err(
                f"Dyadic out of range: a {num.bit_length()}-bit numerator times 2**{exp2} "
                f"(limits: {DYADIC_MAX_BITS} bits, |exp2| <= {DYADIC_MAX_EXP2})",
                "compress.dyadic",
            )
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

    def _bitlen(self) -> int:
        """``b`` with ``2**(b-1) <= |self| < 2**b`` (self nonzero)."""
        return self.num.bit_length() + self.exp2  # int.bit_length ignores the sign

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
        e = min(self.exp2, other.exp2)  # gaps are bounded by DYADIC_MAX_EXP2
        return Dyadic((self.num << (self.exp2 - e)) + (other.num << (other.exp2 - e)), e)

    def __sub__(self, other: Dyadic) -> Dyadic:
        if not isinstance(other, Dyadic):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other: Dyadic) -> Dyadic:
        if not isinstance(other, Dyadic):
            return NotImplemented
        return Dyadic(self.num * other.num, self.exp2 + other.exp2)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Dyadic):
            return self.num == other.num and self.exp2 == other.exp2
        if isinstance(other, int):  # bool included, as for Fraction
            return self.exp2 >= 0 and (self.num << self.exp2) == other if self.num else other == 0
        if isinstance(other, numbers.Rational):
            return self.to_fraction() == Fraction(int(other.numerator), int(other.denominator))
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.to_fraction())  # equal to the hash of an equal int or Fraction

    def __lt__(self, other: Dyadic) -> bool:
        if not isinstance(other, Dyadic):
            return NotImplemented
        sa, sb = (self.num > 0) - (self.num < 0), (other.num > 0) - (other.num < 0)
        if sa != sb or sa == 0:
            return sa < sb
        # same nonzero sign: compare magnitudes by bit length first (no large shifts)
        ba, bb = self._bitlen(), other._bitlen()
        if ba != bb:
            return (ba < bb) if sa > 0 else (ba > bb)
        e = min(self.exp2, other.exp2)  # equal bit lengths: the shift is below either's size
        return (self.num << (self.exp2 - e)) < (other.num << (other.exp2 - e))

    def round_nearest(self) -> float:
        """The nearest float64 (ties to even); ``±inf`` beyond the finite range (IEEE)."""
        return _round(self.num, 1, self.exp2, "nearest")

    def round_up(self) -> float:
        """The smallest float64 ``>= self`` (``inf`` above the largest finite float64)."""
        return _round(self.num, 1, self.exp2, "up")

    def round_down(self) -> float:
        """The largest float64 ``<= self`` (``-inf`` below the most negative finite one)."""
        return _round(self.num, 1, self.exp2, "down")

    def round(self, mode: Mode) -> float:
        """:meth:`round_nearest`, :meth:`round_up` or :meth:`round_down` by name."""
        return _round(self.num, 1, self.exp2, _check_mode(mode))

    @property
    def round_up_overflows(self) -> bool:
        """Whether :meth:`round_up` is ``inf`` (the value exceeds the largest finite float64);
        record it wherever a rounded bound is stored."""
        return math.isinf(self.round_up())

    def sqrt(self, mode: Mode = "nearest") -> float:
        """``sqrt(self)`` correctly rounded to float64 in ``mode`` (``self >= 0``)."""
        return sqrt_ratio(self, 1, mode)

    def ratio(self, other: Dyadic) -> tuple[float, float]:
        """``self / other`` rounded to nearest and rounded up, both from the exact quotient,
        with IEEE overflow semantics (both are ``inf`` when the quotient exceeds the largest
        finite float64).

        Raises ``compress.zero_division`` when ``other`` is zero.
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
        e = self.exp2 - other.exp2
        return _round(n, d, e, "nearest"), _round(n, d, e, "up")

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


def sqrt_ratio(num: Dyadic, den: int | Dyadic, mode: Mode = "nearest") -> float:
    """``sqrt(num / den)`` correctly rounded to float64 in ``mode`` (``num >= 0``,
    ``den > 0``): integer square root with a sticky bit, then one rounding, so it never meets
    a false tie (see :func:`_sqrt_round`). An RMS is ``sqrt_ratio(sum_sq, count)``."""
    mode = _check_mode(mode)
    if not isinstance(num, Dyadic):
        raise _err(
            f"sqrt_ratio needs a Dyadic numerator, got {type(num).__name__}", "compress.input"
        )
    if isinstance(den, bool) or not isinstance(den, int | Dyadic):
        raise _err(
            f"sqrt_ratio needs an int or Dyadic denominator, got {den!r:.80}", "compress.input"
        )
    d = den if isinstance(den, Dyadic) else Dyadic(den, 0)
    if d.num <= 0 or num.num < 0:
        raise _err(
            f"sqrt_ratio needs num >= 0 and den > 0, got {num.to_json()} / {d.to_json()}",
            "compress.input",
        )
    return _sqrt_round(num.num, d.num, num.exp2 - d.exp2, mode)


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
# Inputs: checks, strided row-major chunks, bit decoding

_Locate = Callable[[int], tuple[int, ...]]

# float formats: (integer view dtype, bit width, exponent bits, mantissa bits, bias, kind);
# kind "ieee" has inf/NaN at the top exponent, "fn" only NaN at all-ones, "fnuz" only NaN
# at the bare sign bit (and no -0).
_FLOAT_FORMATS: dict[torch.dtype, tuple[torch.dtype, int, int, int, int, str]] = {
    torch.float64: (torch.int64, 64, 11, 52, 1023, "ieee"),
    torch.float32: (torch.int32, 32, 8, 23, 127, "ieee"),
    torch.float16: (torch.int16, 16, 5, 10, 15, "ieee"),
    torch.bfloat16: (torch.int16, 16, 8, 7, 127, "ieee"),
    torch.float8_e5m2: (torch.uint8, 8, 5, 2, 15, "ieee"),
    torch.float8_e4m3fn: (torch.uint8, 8, 4, 3, 7, "fn"),
    torch.float8_e5m2fnuz: (torch.uint8, 8, 5, 2, 16, "fnuz"),
    torch.float8_e4m3fnuz: (torch.uint8, 8, 4, 3, 8, "fnuz"),
}
_UNSIGNED_64 = {torch.uint64}


def _check_tensor(t: object, what: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise _err(f"{what} needs a torch.Tensor, got {type(t).__name__}", "compress.input")
    if t.layout != torch.strided:
        raise _err(f"{what} needs a dense (strided) tensor, got {t.layout}", "compress.input")
    if t.device.type not in ("cpu", "cuda"):
        raise _err(f"{what} runs on CPU or CUDA, got {t.device}", "compress.input")
    try:
        dtype_name(t.dtype)
    except RecipeError as exc:
        raise _err(f"{what}: {exc}", "compress.input") from None
    x = t.detach()
    if x.is_conj():
        x = x.resolve_conj()
    return x.resolve_neg()


def _check_float(t: object, what: str) -> torch.Tensor:
    out = _check_tensor(t, what)
    if out.dtype not in _FLOAT_FORMATS:
        raise _err(f"{what} needs a real float tensor, got {out.dtype}", "compress.input")
    return out


def _check_nonfinite(nonfinite: object) -> NonFinite:
    if nonfinite not in ("refuse", "exclude"):
        raise _err(f"nonfinite must be 'refuse' or 'exclude', got {nonfinite!r}", "compress.input")
    return nonfinite


def _unravel(pos: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for d in reversed(shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _flat_locate(start: int, shape: tuple[int, ...]) -> _Locate:
    return lambda i: _unravel(start + i, shape)


def _walk(x: torch.Tensor, lo: int, hi: int) -> Iterator[torch.Tensor]:
    """1-D pieces covering ``[lo, hi)`` of ``x``'s row-major order, read over its own strides:
    at most about ``3 (hi - lo)`` elements are copied (none for a contiguous tensor)."""
    if lo >= hi:
        return
    if x.dim() == 0 or x.is_contiguous():
        yield x.reshape(-1)[lo:hi]
        return
    inner = x.numel() // x.shape[0]
    i0, i1 = lo // inner, -(-hi // inner)
    if inner <= hi - lo:  # whole leading slices: copy at most hi - lo + 2 inner elements
        block = x[i0:i1].reshape(-1)
        yield block[lo - i0 * inner : hi - i0 * inner]
        return
    for i in range(i0, i1):  # the range spans at most two leading slices
        base = i * inner
        yield from _walk(x[i], max(lo - base, 0), min(hi - base, inner))


def _flat_range(x: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """Elements ``[lo, hi)`` of ``x`` in row-major order, as one 1-D tensor."""
    parts = list(_walk(x, lo, hi))
    if not parts:
        return x.new_empty(0)
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def _float_bits(x: torch.Tensor) -> torch.Tensor:
    """The bit patterns of a flat float tensor as non-negative int64 (float64: the raw int64)."""
    view, width = _FLOAT_FORMATS[x.dtype][:2]
    bits = x.view(view).to(torch.int64)
    return bits if width == 64 else bits & ((1 << width) - 1)


def _nonfinite_mask(bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    _, width, eb, mb, _, kind = _FLOAT_FORMATS[dtype]
    if kind == "fnuz":
        return bits == 1 << (width - 1)
    if kind == "fn":
        return (bits & ((1 << (width - 1)) - 1)) == (1 << (width - 1)) - 1
    top = (1 << eb) - 1
    return ((bits >> mb) & top) == top


def _decode_bits(
    bits: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float bits -> ``(neg, M, F)`` with ``|x| = M * 2**(F - 1074)`` (non-finite patterns give
    garbage: mask them first)."""
    _, width, eb, mb, bias, _ = _FLOAT_FORMATS[dtype]
    biased = (bits >> mb) & ((1 << eb) - 1)
    frac = bits & ((1 << mb) - 1)
    m = torch.where(biased > 0, frac | (1 << mb), frac)
    f = biased.clamp(min=1) + (1074 - bias - mb)
    neg = (bits >> (width - 1)) & 1 == 1 if width < 64 else bits < 0
    return neg, m, f


def _decode(
    x: torch.Tensor, locate: _Locate | None, what: str, nonfinite: NonFinite = "refuse"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Flat float tensor -> ``(neg, M, F, excluded)``. Non-finite values are refused (when
    ``locate`` is given) or, with ``nonfinite="exclude"``, zeroed and counted; ``locate``
    None means the caller already knows every value is finite."""
    bits = _float_bits(x)
    excluded = 0
    if locate is not None:
        bad = _nonfinite_mask(bits, x.dtype)
        if nonfinite == "refuse":
            _refuse_nonfinite(bad, x, locate, what)
        else:
            excluded = int(bad.sum())
            if excluded:
                bits = bits.masked_fill(bad, 0)
    neg, m, f = _decode_bits(bits, x.dtype)
    return neg, m, f, excluded


def _refuse_nonfinite(bad: torch.Tensor, piece: torch.Tensor, locate: _Locate, what: str) -> None:
    """Raise ``compress.nonfinite`` for the first True of ``bad`` (flat, aligned with
    ``piece``); ``locate`` maps a position in the piece to the element's index."""
    if not bool(bad.any()):
        return
    local = int(bad.nonzero()[0, 0])
    value = piece[local]
    v = value.item() if value.is_complex() else float(value.to(torch.float64).item())
    raise _err(
        f"{what}: element {locate(local)} is {v!r}; exact sums and norms are defined only "
        "for finite values",
        "compress.nonfinite",
        "find and fix the NaN or infinity in the source tensor, or pass nonfinite='exclude' "
        "where it is offered; arah never skips or zeroes non-finite values silently",
    )


def _float_limbs(m: torch.Tensor) -> list[torch.Tensor]:
    return [m & _DIGIT_MASK, (m >> _DIGIT_BITS) & _DIGIT_MASK, m >> (2 * _DIGIT_BITS)]


def _int64_view(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """An integer or bool tensor as int64 (``uint64`` as its raw bits) and whether it is
    unsigned 64-bit."""
    if x.dtype in _UNSIGNED_64:
        return x.view(torch.int64), True
    return x.to(torch.int64), False


def _int_sum_digits(v: torch.Tensor, unsigned: bool) -> list[torch.Tensor]:
    """Base-``2**18`` digits of int64 values (``v = sum_k d_k 2**(18 k)``); the top digit is
    signed for signed values (arithmetic shift), unsigned for uint64 bits."""
    top = v >> (3 * _DIGIT_BITS)
    return [
        v & _DIGIT_MASK,
        (v >> _DIGIT_BITS) & _DIGIT_MASK,
        (v >> (2 * _DIGIT_BITS)) & _DIGIT_MASK,
        top & 0x3FF if unsigned else top,
    ]


def _int_magnitude_limbs(v: torch.Tensor, unsigned: bool) -> list[torch.Tensor]:
    """18-bit limbs of ``|v|`` (below ``2**64``; ``|int64 min|`` included, via its bits)."""
    mag = v if unsigned else torch.where(v < 0, -v, v)  # -(-2**63) wraps to the bits of 2**63
    return [
        mag & _DIGIT_MASK,
        (mag >> _DIGIT_BITS) & _DIGIT_MASK,
        (mag >> (2 * _DIGIT_BITS)) & _DIGIT_MASK,
        (mag >> (3 * _DIGIT_BITS)) & 0x3FF,
    ]


def _product_digits(
    x: Sequence[torch.Tensor], y: Sequence[torch.Tensor] | None
) -> list[torch.Tensor]:
    """18-bit digits of ``X * Y`` from limbs (``y`` None: a square). Every limb product is
    below ``2**36`` and every per-position sum, of at most four products, below ``2**38``;
    the carry chain leaves each digit below ``2**18``."""
    ny = len(x) if y is None else len(y)
    sums: list[torch.Tensor] = []
    for k in range(len(x) + ny - 1):
        s: torch.Tensor | None = None
        for i in range(max(0, k - ny + 1), min(k, len(x) - 1) + 1):
            j = k - i
            if y is None:
                if j < i:
                    continue
                term = x[i] * x[j] if i == j else (x[i] * x[j]) << 1
            else:
                term = x[i] * y[j]
            s = term if s is None else s + term
        assert s is not None
        sums.append(s)
    digits: list[torch.Tensor] = []
    carry: torch.Tensor | None = None
    for s in sums:
        t = s if carry is None else s + carry
        digits.append(t & _DIGIT_MASK)
        carry = t >> _DIGIT_BITS
    assert carry is not None
    digits.append(carry)
    return digits


def _place(f: torch.Tensor, neg: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` with ``f = 18 q + r`` and ``scale = (-1)**neg * 2**r`` (``r < 18``)."""
    q = torch.div(f, _DIGIT_BITS, rounding_mode="floor")
    scale = 1 << (f - q * _DIGIT_BITS)
    if neg is not None:
        scale = torch.where(neg, -scale, scale)
    return q, scale


def _const_place(f: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, r = divmod(f, _DIGIT_BITS)
    return torch.full_like(like, q, dtype=torch.int64), torch.full_like(
        like, 1 << r, dtype=torch.int64
    )


class _Accumulator:
    """Exact per-group sums on a base-``2**18`` digit grid (int64 buckets on one device; see
    the module docstring for why no bucket can overflow)."""

    def __init__(self, groups: int, positions: int, exp2: int, device: torch.device) -> None:
        self.groups = groups
        self.positions = positions
        self.exp2 = exp2
        self.acc = torch.zeros(groups * positions, dtype=torch.int64, device=device)
        self.pending = 0  # terms added since the last normalization

    def add(
        self,
        digits: Sequence[torch.Tensor],
        place: tuple[torch.Tensor, torch.Tensor],
        group: torch.Tensor | None,
    ) -> None:
        """Add ``sign * sum_k digits[k] * 2**(18 k + f)`` per element to its group, with
        ``place = _place(f, neg)`` (every digit below ``2**18`` in magnitude)."""
        q, scale = place
        n = q.numel()
        if n == 0:
            return
        if self.pending + n > _MAX_TERMS:
            self.normalize()
        self.pending += n
        base = q if group is None else group * self.positions + q
        for k, digit in enumerate(digits):
            # digit k lands at position q + k: scatter into the buffer shifted by k (the top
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
        cand = torch.arange(self.groups, device=a.device)
        for p in range(self.positions - 1, -1, -1):
            col = a[cand, p]
            cand = cand[col == col.max()]
            if cand.numel() == 1:
                break
        return self._value(a[int(cand[0])].tolist())


def _chunk_elements() -> int:
    if not 1 <= EXACT_CHUNK_ELEMENTS <= 1 << 24:
        raise _err(
            f"EXACT_CHUNK_ELEMENTS must be in [1, 2**24], got {EXACT_CHUNK_ELEMENTS}",
            "compress.input",
        )
    return EXACT_CHUNK_ELEMENTS


def _pair_step() -> int:
    """A chunk length in float components of a complex tensor: even, so no element splits."""
    step = _chunk_elements()
    return max(2, step - step % 2)


def _fp_guard(device: torch.device) -> contextlib.AbstractContextManager[None]:
    """:func:`exact_fp` for CPU float work (CUDA float64 always keeps subnormals)."""
    return exact_fp(user_code=False) if device.type == "cpu" else contextlib.nullcontext()


# --------------------------------------------------------------------------------------
# Streaming accumulators and whole-tensor reductions


class _Streaming:
    """Shared state of :class:`ExactSum` and :class:`ExactSumSq`."""

    _positions: int
    _exp2: int
    _name: str

    def __init__(self, *, nonfinite: NonFinite = "refuse") -> None:
        self._nonfinite = _check_nonfinite(nonfinite)
        self._acc: _Accumulator | None = None
        self.excluded = 0
        """Non-finite elements left out so far (always 0 with ``nonfinite="refuse"``)."""
        self.count = 0
        """Elements added so far (excluded ones included)."""

    def _accumulator(self, device: torch.device) -> _Accumulator:
        if self._acc is None:
            self._acc = _Accumulator(1, self._positions, self._exp2, device)
        elif self._acc.acc.device != device:
            raise _err(
                f"{self._name}: chunks must stay on one device (started on "
                f"{self._acc.acc.device}, got {device})",
                "compress.input",
            )
        return self._acc

    def add(self, chunk: torch.Tensor) -> None:
        """Add every element of ``chunk`` (any shape and strides, on CPU or CUDA)."""
        x = self._check(chunk)
        acc = self._accumulator(x.device)
        shape, step = tuple(x.shape), _chunk_elements()
        if x.is_complex():
            flat = torch.view_as_real(x)
            n = flat.numel()
            for lo in range(0, n, _pair_step()):
                piece = _flat_range(flat, lo, min(n, lo + _pair_step()))
                self._add_complex(acc, piece, lo // 2, shape)
        else:
            n = x.numel()
            for lo in range(0, n, step):
                piece = _flat_range(x, lo, min(n, lo + step))
                if x.dtype in _FLOAT_FORMATS:
                    self._add_float(acc, piece, lo, shape)
                else:
                    self._add_int(acc, piece)
        self.count += x.numel()

    def _check(self, chunk: object) -> torch.Tensor:
        return _check_tensor(chunk, f"{self._name}.add")

    def _decode_piece(
        self, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        neg, m, f, excluded = _decode(
            piece, lambda i: _unravel(lo + i, shape), self._name, self._nonfinite
        )
        self.excluded += excluded
        return neg, m, f

    def _add_complex(
        self, acc: _Accumulator, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> None:
        raise NotImplementedError

    def _add_float(
        self, acc: _Accumulator, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> None:
        raise NotImplementedError

    def _add_int(self, acc: _Accumulator, piece: torch.Tensor) -> None:
        raise NotImplementedError

    def result(self) -> Dyadic:
        """The exact total so far (zero when nothing was added)."""
        return _ZERO if self._acc is None else self._acc.results()[0]


class ExactSum(_Streaming):
    """Exact streaming sum: ``s = ExactSum(); s.add(chunk); ...; s.result() -> Dyadic``.

    Chunks may be real float tensors of any supported dtype, integer or bool tensors, of any
    shape and strides, all on one device (CPU or CUDA: the result is bit-identical). With
    ``nonfinite="exclude"``, NaN and infinities are left out and counted in
    :attr:`excluded`; by default they are refused (``compress.nonfinite``).
    """

    _positions = _SINGLE_POSITIONS
    _exp2 = _SINGLE_EXP
    _name = "ExactSum"

    def _check(self, chunk: object) -> torch.Tensor:
        x = super()._check(chunk)
        if x.is_complex():
            raise _err(
                "ExactSum adds real values, not complex ones; sum the real and imaginary parts "
                "separately "
                "(torch.view_as_real)",
                "compress.input",
            )
        return x

    def _add_float(
        self, acc: _Accumulator, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> None:
        neg, m, f = self._decode_piece(piece, lo, shape)
        acc.add(_float_limbs(m), _place(f, neg), None)

    def _add_int(self, acc: _Accumulator, piece: torch.Tensor) -> None:
        v, unsigned = _int64_view(piece)
        acc.add(_int_sum_digits(v, unsigned), _const_place(_INT_F, v), None)


class ExactSumSq(_Streaming):
    """Exact streaming sum of squares (``|z|**2`` for complex): ``.add(chunk)``, then
    ``.result() -> Dyadic``. Accepts float, complex, integer and bool chunks; squares come
    from limb products, so no square is ever rounded (an RMS is then
    ``sqrt_ratio(result, count)``). Non-finite handling as in :class:`ExactSum` (a complex
    element counts once when either part is non-finite).
    """

    _positions = _PRODUCT_POSITIONS
    _exp2 = _PRODUCT_EXP
    _name = "ExactSumSq"

    def _add_float(
        self, acc: _Accumulator, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> None:
        _, m, f = self._decode_piece(piece, lo, shape)
        acc.add(_product_digits(_float_limbs(m), None), _place(2 * f, None), None)

    def _add_complex(
        self, acc: _Accumulator, piece: torch.Tensor, lo: int, shape: tuple[int, ...]
    ) -> None:
        bits = _float_bits(piece)
        bad = _nonfinite_mask(bits, piece.dtype).view(-1, 2).any(dim=1)
        if self._nonfinite == "refuse":
            _refuse_nonfinite(
                bad,
                torch.view_as_complex(piece.view(-1, 2)),
                lambda i: _unravel(lo + i, shape),
                self._name,
            )
        else:
            n_bad = int(bad.sum())
            if n_bad:
                self.excluded += n_bad
                bits = bits.masked_fill(bad.repeat_interleave(2), 0)
        _, m, f = _decode_bits(bits, piece.dtype)
        acc.add(_product_digits(_float_limbs(m), None), _place(2 * f, None), None)

    def _add_int(self, acc: _Accumulator, piece: torch.Tensor) -> None:
        v, unsigned = _int64_view(piece)
        digits = _product_digits(_int_magnitude_limbs(v, unsigned), None)
        acc.add(digits, _const_place(2 * _INT_F, v), None)


def _with_excluded(acc: _Streaming, nonfinite: NonFinite) -> Dyadic | tuple[Dyadic, int]:
    result = acc.result()
    return (result, acc.excluded) if nonfinite == "exclude" else result


@overload
def exact_sum(t: torch.Tensor, *, nonfinite: Literal["refuse"] = "refuse") -> Dyadic: ...
@overload
def exact_sum(t: torch.Tensor, *, nonfinite: Literal["exclude"]) -> tuple[Dyadic, int]: ...
def exact_sum(t: torch.Tensor, *, nonfinite: NonFinite = "refuse") -> Dyadic | tuple[Dyadic, int]:
    """The exact sum of a real float, integer or bool tensor (any shape, strides and
    supported device; empty sums to zero). With ``nonfinite="exclude"`` returns
    ``(sum, n_excluded)``. Raises ``compress.nonfinite`` (refused NaN or infinity) or
    ``compress.input``."""
    acc = ExactSum(nonfinite=nonfinite)
    acc._name = "exact_sum"
    acc.add(t)
    return _with_excluded(acc, nonfinite)


@overload
def exact_sum_sq(t: torch.Tensor, *, nonfinite: Literal["refuse"] = "refuse") -> Dyadic: ...
@overload
def exact_sum_sq(t: torch.Tensor, *, nonfinite: Literal["exclude"]) -> tuple[Dyadic, int]: ...
def exact_sum_sq(
    t: torch.Tensor, *, nonfinite: NonFinite = "refuse"
) -> Dyadic | tuple[Dyadic, int]:
    """The exact sum of squares (``|z|**2`` for complex) of a tensor: the squared Frobenius
    norm. As :func:`exact_sum` otherwise."""
    acc = ExactSumSq(nonfinite=nonfinite)
    acc._name = "exact_sum_sq"
    acc.add(t)
    return _with_excluded(acc, nonfinite)


def _decode_scalar_bits(bits: int, dtype: torch.dtype) -> Dyadic:
    """The value of one finite bit pattern of a float format."""
    _, width, eb, mb, bias, _ = _FLOAT_FORMATS[dtype]
    biased = (bits >> mb) & ((1 << eb) - 1)
    frac = bits & ((1 << mb) - 1)
    m = frac | (1 << mb) if biased else frac
    sign = -1 if (bits >> (width - 1)) & 1 else 1
    return Dyadic(sign * m, max(biased, 1) - bias - mb)


def _magnitude_bits(bits: torch.Tensor, width: int) -> torch.Tensor:
    """Float bits with the sign cleared: integer order equals magnitude order."""
    return bits & ((1 << (width - 1)) - 1)


@overload
def exact_max_abs(
    t: torch.Tensor, *, squared: bool = False, nonfinite: Literal["refuse"] = "refuse"
) -> Dyadic: ...
@overload
def exact_max_abs(
    t: torch.Tensor, *, squared: bool = False, nonfinite: Literal["exclude"]
) -> tuple[Dyadic, int]: ...
def exact_max_abs(
    t: torch.Tensor, *, squared: bool = False, nonfinite: NonFinite = "refuse"
) -> Dyadic | tuple[Dyadic, int]:
    """The exact ``max |x|`` (``max |x|**2`` with ``squared=True``) over a float, complex,
    integer or bool tensor; zero for an empty tensor.

    Real floats compare their sign-cleared bit patterns, whose integer order is the order of
    magnitudes, so no float comparison (and no flush mode) is involved. A complex ``|z|`` is
    generally irrational, so complex tensors need ``squared=True``: the exact
    ``max(re**2 + im**2)``, found by exact digit sums over the provable contenders (those
    whose larger part is at least ``max / sqrt(2)``); take its root with
    :meth:`Dyadic.sqrt`. With ``nonfinite="exclude"`` returns ``(value, n_excluded)``.
    """
    nonfinite = _check_nonfinite(nonfinite)
    x = _check_tensor(t, "exact_max_abs")
    if x.is_complex() and not squared:
        raise _err(
            "exact_max_abs of a complex tensor needs squared=True (|z| is not dyadic)",
            "compress.input",
            "call exact_max_abs(t, squared=True).sqrt(mode) for a correctly rounded |z|",
        )
    step = _chunk_elements()
    shape = tuple(x.shape)
    excluded = 0
    if x.is_complex():
        best, excluded = _complex_max_sq(x, nonfinite, _pair_step())
        return (best, excluded) if nonfinite == "exclude" else best
    n = x.numel()
    top: int | None = None
    if x.dtype in _FLOAT_FORMATS:
        width = _FLOAT_FORMATS[x.dtype][1]
        for lo in range(0, n, step):
            piece = _flat_range(x, lo, min(n, lo + step))
            bits = _float_bits(piece)
            bad = _nonfinite_mask(bits, x.dtype)
            if nonfinite == "refuse":
                _refuse_nonfinite(bad, piece, _flat_locate(lo, shape), "exact_max_abs")
            else:
                excluded += int(bad.sum())
                bits = bits.masked_fill(bad, 0)
            if bits.numel():
                cand = int(_magnitude_bits(bits, width).max())
                top = cand if top is None else max(top, cand)
        best = _ZERO if top is None else _decode_scalar_bits(top, x.dtype)
    else:
        for lo in range(0, n, step):
            v, unsigned = _int64_view(_flat_range(x, lo, min(n, lo + step)))
            if v.numel() == 0:
                continue
            if unsigned:  # max of uint64 bits: flip the top bit to compare as signed
                cand = int((v ^ _INT64_MIN).max()) + (1 << 63)
            elif bool((v == _INT64_MIN).any()):
                cand = 1 << 63
            else:
                cand = int(v.abs().max())
            top = cand if top is None else max(top, cand)
        best = _ZERO if top is None else Dyadic(top, 0)
    if squared:
        best = best * best
    return (best, excluded) if nonfinite == "exclude" else best


def _complex_max_sq(x: torch.Tensor, nonfinite: NonFinite, step: int) -> tuple[Dyadic, int]:
    """Exact ``max |z|**2`` of a complex tensor (see :func:`exact_max_abs`)."""
    real = torch.view_as_real(x)
    part = real.dtype
    width = _FLOAT_FORMATS[part][1]
    shape = tuple(x.shape)
    n = real.numel()

    def parts(lo: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(element magnitude bits of both parts as (k, 2), element-level non-finite mask)."""
        piece = _flat_range(real, lo, min(n, lo + step))
        bits = _float_bits(piece)
        bad = _nonfinite_mask(bits, part).view(-1, 2).any(dim=1)
        if nonfinite == "refuse":
            _refuse_nonfinite(
                bad,
                torch.view_as_complex(piece.view(-1, 2)),
                lambda i: _unravel(lo // 2 + i, shape),
                "exact_max_abs",
            )
        return bits.view(-1, 2).masked_fill(bad.unsqueeze(1), 0), bad

    # pass 1: the largest part magnitude M (exact, from bits)
    top = 0
    excluded = 0
    for lo in range(0, n, step):
        bits, bad = parts(lo)
        excluded += int(bad.sum())
        if bits.numel():
            top = max(top, int(_magnitude_bits(bits, width).max()))
    if top == 0:
        return _ZERO, excluded
    big = _decode_scalar_bits(top, part)
    # contenders: max(|re|, |im|) >= M / sqrt(2); others have |z|**2 < 2 (M/sqrt 2)**2 = M**2
    # <= max |z|**2. A threshold rounded down keeps every contender.
    threshold = _largest_bits_at_most(big.to_fraction() ** 2 / 2, part)
    best = _ZERO
    for lo in range(0, n, step):
        bits, _ = parts(lo)
        mag = _magnitude_bits(bits, width)
        keep = (mag.max(dim=1).values >= threshold).nonzero().view(-1)
        for c0 in range(0, keep.numel(), GROUP_LIMIT):
            sel = mag[keep[c0 : c0 + GROUP_LIMIT]]
            acc = _Accumulator(sel.shape[0], _PRODUCT_POSITIONS, _PRODUCT_EXP, x.device)
            group = torch.arange(sel.shape[0], device=x.device)
            for k in range(2):
                _, m, f = _decode_bits(sel[:, k], part)
                acc.add(_product_digits(_float_limbs(m), None), _place(2 * f, None), group)
            best = max(best, acc.max_result())
    return best, excluded


def _largest_bits_at_most(sq_bound: Fraction, dtype: torch.dtype) -> int:
    """The largest non-negative bit pattern of ``dtype`` whose value ``v`` has
    ``v**2 <= sq_bound`` (binary search over the monotone magnitude bits)."""
    width = _FLOAT_FORMATS[dtype][1]
    lo, hi = 0, (1 << (width - 1)) - 1  # value(lo) = 0 qualifies
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _nonfinite_mask(torch.tensor([mid]), dtype).item():
            hi = mid - 1
            continue
        v = _decode_scalar_bits(mid, dtype).to_fraction()
        if v * v <= sq_bound:
            lo = mid
        else:
            hi = mid - 1
    return lo


# --------------------------------------------------------------------------------------
# Matrix passes (absolute row/column sums of a tensor or of an exact difference)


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
    a: torch.Tensor, b: torch.Tensor, names: tuple[str, str], locate: _Locate, what: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)`` of ``a - b`` for flat pieces (call under :func:`_fp_guard`); ``names``
    label ``a`` and ``b`` in messages."""
    a64 = a.to(torch.float64)  # exact for every supported float dtype (gradual underflow held)
    b64 = b.to(torch.float64)
    hi, lo = _two_diff(a64, b64)
    bad = ~(hi.isfinite() & lo.isfinite())  # a NaN or infinity in a or b propagates here
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        for t, name in ((a, names[0]), (b, names[1])):
            one = t[i : i + 1]
            _refuse_nonfinite(
                _nonfinite_mask(_float_bits(one), one.dtype),
                one,
                lambda _: locate(i),
                f"{what} ({name})",
            )
        raise _err(
            f"{what}: {names[0]} - {names[1]} at element {locate(i)} overflows float64 "
            f"({float(a64[i])!r} - {float(b64[i])!r})",
            "compress.overflow",
        )
    return hi, lo


@dataclass
class _MatrixPass:
    """Streaming passes over a tensor (or the exact difference ``a - b``) viewed as a
    ``rows x cols`` matrix in row-major order, read over the tensors' own strides.

    Row sums are summed in blocks of at most :data:`GROUP_LIMIT` rows from tiles of about
    :data:`EXACT_CHUNK_ELEMENTS` elements (a row longer than a chunk is read in pieces);
    column sums are held for at most :data:`GROUP_LIMIT` columns at once (more columns take
    one more pass per block of columns). Optionally also the squared Frobenius norm and the
    exact maximum ``|.|``.
    """

    a: torch.Tensor
    b: torch.Tensor | None
    rows: int
    cols: int
    names: tuple[str, str]
    what: str
    rows_mode: Literal["all", "max"] | None = None
    cols_mode: Literal["all", "max"] | None = None
    fro: bool = False
    track_max: bool = False
    row_sums: list[Dyadic] = field(default_factory=list)
    col_sums: list[Dyadic] = field(default_factory=list)
    max_row: Dyadic = field(default_factory=lambda: _ZERO)
    max_col: Dyadic = field(default_factory=lambda: _ZERO)
    max_abs: Dyadic = field(default_factory=lambda: _ZERO)
    fro_sq: Dyadic = field(default_factory=lambda: _ZERO)

    def __post_init__(self) -> None:
        self.shape = tuple(self.a.shape)
        self.device = self.a.device
        self._fro = (
            _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP, self.device) if self.fro else None
        )

    def _new(self, groups: int) -> _Accumulator:
        return _Accumulator(groups, _SINGLE_POSITIONS, _SINGLE_EXP, self.device)

    def run(self) -> None:
        rows, cols, chunk = self.rows, self.cols, _chunk_elements()
        hold_cols = self.cols_mode is not None and cols <= GROUP_LIMIT
        col_acc = self._new(cols) if hold_cols else None
        need_rows = self.rows_mode is not None or self.fro or self.track_max or hold_cols
        if need_rows and rows and cols:
            block = min(GROUP_LIMIT, rows)
            for r0 in range(0, rows, block):
                r1 = min(rows, r0 + block)
                acc = self._new(r1 - r0) if self.rows_mode is not None else None
                if cols <= chunk:  # tiles of whole rows
                    step = max(1, chunk // cols)
                    for t0 in range(r0, r1, step):
                        t1 = min(r1, t0 + step)
                        self._tile(t0 * cols, t1 * cols, cols, t0 - r0, 0, acc, col_acc)
                else:  # rows longer than a chunk: pieces of one row
                    for t in range(r0, r1):
                        for c0 in range(0, cols, chunk):
                            c1 = min(cols, c0 + chunk)
                            self._tile(
                                t * cols + c0, t * cols + c1, c1 - c0, t - r0, c0, acc, col_acc
                            )
                if acc is not None:
                    if self.rows_mode == "all":
                        self.row_sums.extend(acc.results())
                    else:
                        self.max_row = max(self.max_row, acc.max_result())
        if self.rows_mode == "all" and not cols:
            self.row_sums = [_ZERO] * rows
        if self._fro is not None:
            self.fro_sq = self._fro.results()[0]
        if self.cols_mode is None:
            return
        if col_acc is not None:
            self._finish_cols([col_acc])
            return
        accs: list[_Accumulator] = []
        for c0 in range(0, cols, GROUP_LIMIT):  # column blocks: one more pass each
            c1 = min(cols, c0 + GROUP_LIMIT)
            acc = self._new(c1 - c0)
            for r in range(rows):
                for p0 in range(c0, c1, chunk):
                    p1 = min(c1, p0 + chunk)
                    self._tile(
                        r * cols + p0, r * cols + p1, p1 - p0, 0, p0 - c0, None, acc, by_col=True
                    )
            if self.cols_mode == "all":
                accs.append(acc)
            else:
                self.max_col = max(self.max_col, acc.max_result())
        self._finish_cols(accs)

    def _finish_cols(self, accs: list[_Accumulator]) -> None:
        if self.cols_mode == "all":
            for acc in accs:
                self.col_sums.extend(acc.results())
        elif accs:
            self.max_col = max([self.max_col, *(acc.max_result() for acc in accs)])

    def _tile(
        self,
        lo: int,
        hi: int,
        width: int,
        row0: int,
        col0: int,
        row_acc: _Accumulator | None,
        col_acc: _Accumulator | None,
        *,
        by_col: bool = False,
    ) -> None:
        """Flat elements ``[lo, hi)``: whole rows of ``width`` columns (first row ``row0`` of
        the block, first column ``col0``), or one row's piece."""
        shape = self.shape

        def locate(i: int) -> tuple[int, ...]:
            return _unravel(lo + i, shape)

        x = _flat_range(self.a, lo, hi)
        local = torch.arange(x.numel(), dtype=torch.int64, device=self.device)
        g_row = torch.div(local, width, rounding_mode="floor")
        g_col = local - g_row * width + col0 if col_acc is not None else None
        if row0:
            g_row += row0
        if self.b is None:
            _, m, f, _ = _decode(x, locate, self.what)
            limbs, place = _float_limbs(m), _place(f, None)
            if row_acc is not None:
                row_acc.add(limbs, place, g_row)
            if col_acc is not None:
                col_acc.add(limbs, place, g_col)
            return
        y = _flat_range(self.b, lo, hi)
        hi_, lo_ = _diff_piece(x, y, self.names, locate, self.what)
        neg_h, m_h, f_h, _ = _decode(hi_, None, self.what)
        limbs_h, place_h = _float_limbs(m_h), _place(f_h, None)
        # |D| = |hi| + sign(hi) lo: TwoSum's lo never flips the sign of hi (hi == 0 only
        # when D == 0); lo is zero wherever the difference is exact in float64.
        if row_acc is not None:
            row_acc.add(limbs_h, place_h, g_row)
        if col_acc is not None:
            col_acc.add(limbs_h, place_h, g_col)
        if by_col:  # a column pass: everything else was done by the row pass
            fro = None
        else:
            fro = self._fro
            if self.track_max:
                self.max_abs = max(self.max_abs, _max_abs_piece(hi_, lo_))
        if fro is not None:  # D**2 = hi**2 + 2 hi lo + lo**2
            fro.add(_product_digits(limbs_h, None), _place(2 * f_h, None), None)
        nz = (lo_ != 0).nonzero().view(-1)
        if nz.numel() == 0:
            return
        neg_l, m_l, f_l, _ = _decode(lo_[nz], None, self.what)
        cross_neg = neg_l ^ neg_h[nz]
        limbs_l, place_l = _float_limbs(m_l), _place(f_l, cross_neg)
        if row_acc is not None:
            row_acc.add(limbs_l, place_l, g_row[nz])
        if col_acc is not None and g_col is not None:
            col_acc.add(limbs_l, place_l, g_col[nz])
        if fro is not None:
            limbs_hn = [limb[nz] for limb in limbs_h]
            fro.add(_product_digits(limbs_hn, limbs_l), _place(f_h[nz] + f_l + 1, cross_neg), None)
            fro.add(_product_digits(limbs_l, None), _place(2 * f_l, None), None)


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


def exact_abs_sums(t2d: torch.Tensor, dim: int) -> list[Dyadic]:
    """Exact sums of absolute values of a 2-D real float tensor (any strides, CPU or CUDA),
    reducing over ``dim`` (as in ``t.abs().sum(dim)``): ``dim=1`` gives one sum per row
    (their max is the infinity norm), ``dim=0`` one per column (their max is the 1-norm)."""
    t = _check_float(t2d, "exact_abs_sums")
    if t.dim() != 2 or isinstance(dim, bool) or dim not in (0, 1):
        raise _err(
            f"exact_abs_sums needs a 2-D tensor and dim 0 or 1, got shape {tuple(t.shape)} "
            f"and dim {dim!r}",
            "compress.input",
        )
    rows, cols = t.shape
    p = _MatrixPass(
        t,
        None,
        rows,
        cols,
        ("t", ""),
        "exact_abs_sums",
        rows_mode="all" if dim == 1 else None,
        cols_mode="all" if dim == 0 else None,
    )
    p.run()
    return p.row_sums if dim == 1 else p.col_sums


# --------------------------------------------------------------------------------------
# Exact differences and their norms


def _check_pair(
    a: object, b: object, names: tuple[str, str], what: str
) -> tuple[torch.Tensor, torch.Tensor]:
    a_t, b_t = _check_float(a, f"{what} ({names[0]})"), _check_float(b, f"{what} ({names[1]})")
    if a_t.shape != b_t.shape:
        raise _err(
            f"{what} needs equal shapes, got {names[0]} {tuple(a_t.shape)} and {names[1]} "
            f"{tuple(b_t.shape)}",
            "compress.input",
        )
    if a_t.device != b_t.device:
        raise _err(
            f"{what} needs both tensors on one device, got {names[0]} on {a_t.device} and "
            f"{names[1]} on {b_t.device}",
            "compress.input",
        )
    return a_t, b_t


def exact_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)``, float64 tensors of ``a``'s shape with ``hi + lo == a - b`` exactly and
    ``hi`` the float64 nearest ``a - b``.

    ``a`` and ``b`` are tensors of any supported real float dtype on one device (upcast
    exactly; any strides). Raises ``compress.nonfinite`` for a NaN or infinity in either,
    and ``compress.overflow`` when a float64 difference overflows.
    """
    names = ("a", "b")
    a_t, b_t = _check_pair(a, b, names, "exact_diff")
    shape, step, n = tuple(a_t.shape), _chunk_elements(), a_t.numel()
    hi = torch.empty(shape, dtype=torch.float64, device=a_t.device)
    lo = torch.empty(shape, dtype=torch.float64, device=a_t.device)
    hv, lv = hi.view(-1), lo.view(-1)
    with _fp_guard(a_t.device):
        for s in range(0, n, step):
            e = min(n, s + step)
            hv[s:e], lv[s:e] = _diff_piece(
                _flat_range(a_t, s, e),
                _flat_range(b_t, s, e),
                names,
                _flat_locate(s, shape),
                "exact_diff",
            )
    return hi, lo


@dataclass(frozen=True, slots=True)
class ExactNorms:
    """Exact norms of a difference ``D`` viewed as a matrix (see :func:`exact_diff_norms`).

    * ``fro_sq``: ``sum(D**2)``, the squared Frobenius norm;
    * ``max_abs``: ``max |D|``;
    * ``l1``: the matrix 1-norm, the largest column sum of ``|D|``;
    * ``linf``: the matrix infinity-norm, the largest row sum of ``|D|``;
    * ``spectral_upper``: a :class:`Dyadic` upper bound of the spectral norm, the smaller of
      two bounds, each a square root rounded up to a dyadic within a relative ``2**-63``:
      ``sqrt(l1 * linf)`` (Schur: ``||D||_2**2 <= ||D||_1 ||D||_inf``) and ``sqrt(fro_sq)``
      (``||D||_2 <= ||D||_F``). On quantization error the Frobenius bound is often several
      times tighter. It is a Dyadic, not a float: use ``spectral_upper.round_up()`` for a
      float that is still an upper bound (rounding it to nearest could fall below it);
    * ``spectral_bound``: which bound gave ``spectral_upper``, ``"schur"`` or ``"frobenius"``
      (``"frobenius"`` on a tie).

    All norms are exact non-negative :class:`Dyadic` values. A sharper ``D^T D`` bound needs
    floating-point evidence of a different kind and is not offered here.
    """

    fro_sq: Dyadic
    max_abs: Dyadic
    l1: Dyadic
    linf: Dyadic
    spectral_upper: Dyadic
    spectral_bound: Literal["schur", "frobenius"]

    def __post_init__(self) -> None:
        for name in _NORM_KEYS:
            value = getattr(self, name)
            if not isinstance(value, Dyadic) or value.num < 0:
                raise _err(
                    f"ExactNorms.{name} must be a non-negative Dyadic, got {value!r:.100}",
                    "compress.dyadic",
                )
        if self.spectral_bound not in ("schur", "frobenius"):
            raise _err(
                f"ExactNorms.spectral_bound must be 'schur' or 'frobenius', got "
                f"{self.spectral_bound!r:.100}",
                "compress.dyadic",
            )
        # the norms of any matrix satisfy these; a stored record that does not was tampered
        # with or computed wrongly, and its spectral bound might not be a bound
        if self.max_abs * self.max_abs > self.fro_sq:
            raise _err("ExactNorms: max_abs**2 exceeds fro_sq", "compress.dyadic")
        if self.max_abs > self.l1 or self.max_abs > self.linf:
            raise _err("ExactNorms: max_abs exceeds l1 or linf", "compress.dyadic")
        upper, bound = _spectral_bound(self.fro_sq, self.l1, self.linf)
        if self.spectral_upper != upper or self.spectral_bound != bound:
            raise _err(
                f"ExactNorms: spectral_upper {self.spectral_upper.to_json()} "
                f"({self.spectral_bound}) is not min(ceil_sqrt(l1 * linf), ceil_sqrt(fro_sq)) "
                f"= {upper.to_json()} ({bound})",
                "compress.dyadic",
                "build ExactNorms with ExactNorms.from_norms",
            )

    @classmethod
    def from_norms(cls, fro_sq: Dyadic, max_abs: Dyadic, l1: Dyadic, linf: Dyadic) -> ExactNorms:
        """The norms with ``spectral_upper`` the smaller of the Schur and Frobenius bounds."""
        upper, bound = _spectral_bound(fro_sq, l1, linf)
        return cls(fro_sq, max_abs, l1, linf, upper, bound)

    def to_json(self) -> dict[str, Any]:
        """Every norm as its :meth:`Dyadic.to_json` form, plus ``spectral_bound``."""
        out: dict[str, Any] = {name: getattr(self, name).to_json() for name in _NORM_KEYS}
        out["spectral_bound"] = self.spectral_bound
        return out

    @classmethod
    def from_json(cls, d: object) -> ExactNorms:
        """Strict inverse of :meth:`to_json` (exact key set; raises
        :class:`~arah.errors.CanonicalFormError`)."""
        keys = {*_NORM_KEYS, "spectral_bound"}
        if not isinstance(d, Mapping) or set(d) != keys:
            raise CanonicalFormError(
                f"ExactNorms is exactly {sorted(keys)}, got {d!r:.200}",
                code="compress.dyadic",
            )
        values = {name: Dyadic.from_json(d[name]) for name in _NORM_KEYS}
        bound = d["spectral_bound"]
        if type(bound) is not str:
            raise CanonicalFormError(
                f"ExactNorms.spectral_bound must be a string, got {bound!r:.80}",
                code="compress.dyadic",
            )
        try:
            return cls(**values, spectral_bound=bound)  # type: ignore[arg-type]
        except CompressionError as exc:
            raise CanonicalFormError(str(exc), code="compress.dyadic") from None


_NORM_KEYS = ("fro_sq", "max_abs", "l1", "linf", "spectral_upper")


def _spectral_bound(
    fro_sq: Dyadic, l1: Dyadic, linf: Dyadic
) -> tuple[Dyadic, Literal["schur", "frobenius"]]:
    """The smaller of the Schur and Frobenius bounds of the spectral norm (Frobenius on a
    tie), each an exact dyadic ceiling of a square root."""
    schur, frob = _ceil_sqrt(l1 * linf), _ceil_sqrt(fro_sq)
    return (schur, "schur") if schur < frob else (frob, "frobenius")


def _matrix_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return shape[0], 1
    return shape[0], math.prod(shape[1:])


def exact_diff_norms(ref: torch.Tensor, approx: torch.Tensor) -> ExactNorms:
    """Exact norms of ``D = approx - ref`` (tensors of any supported real float dtype, equal
    shapes, one device, any strides), from the exact :func:`exact_diff` pair in streaming
    passes; messages name the tensors ``ref`` and ``approx``.

    ``D`` is viewed as a matrix: a 0-d tensor as 1x1, a 1-d tensor as a column, and an
    n-d tensor as ``(shape[0], prod(shape[1:]))`` (the convention of ``nn.Linear`` and
    convolution weights). Raises like :func:`exact_diff`.
    """
    names = ("approx", "ref")
    a_t, r_t = _check_pair(approx, ref, names, "exact_diff_norms")
    rows, cols = _matrix_shape(tuple(r_t.shape))
    what = "exact_diff_norms"
    with _fp_guard(a_t.device):
        if rows <= 1 or cols <= 1:  # a vector: one pass for its single row or column sum
            p = _MatrixPass(a_t, r_t, 1, rows * cols, names, what, rows_mode="max", fro=True)
            p.track_max = True
            p.run()
            total, best = p.max_row, p.max_abs
            l1, linf = (total, best) if cols == 1 else (best, total)
        else:
            p = _MatrixPass(
                a_t,
                r_t,
                rows,
                cols,
                names,
                what,
                rows_mode="max",
                cols_mode="max",
                fro=True,
                track_max=True,
            )
            p.run()
            linf, l1, best = p.max_row, p.max_col, p.max_abs
    return ExactNorms.from_norms(p.fro_sq, best, l1, linf)


# --------------------------------------------------------------------------------------
# Exact fp16 matrix product


def _refuse_f16_nonfinite(t: torch.Tensor, what: str) -> None:
    """Refuse a NaN or infinity in a float16 matrix, chunk by chunk over its strides."""
    shape, n, step = tuple(t.shape), t.numel(), _chunk_elements()
    for lo in range(0, n, step):
        piece = _flat_range(t, lo, min(n, lo + step))
        bad = _nonfinite_mask(_float_bits(piece), torch.float16)
        _refuse_nonfinite(bad, piece, _flat_locate(lo, shape), what)


def _f16_scaled(t: torch.Tensor, what: str, *, check: bool = True) -> torch.Tensor:
    """float16 -> int64 ``t * 2**24`` exactly (``|.| < 2**40``), decoded from the bits."""
    if check:
        _refuse_f16_nonfinite(t, what)
    bits = t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    biased = (bits >> 10) & 0x1F
    frac = bits & 0x3FF
    m = torch.where(biased > 0, frac | 0x400, frac)
    v = m << (biased - 1).clamp_(min=0)
    return torch.where(bits >> 15 == 1, -v, v)


def _split20(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed 20-bit limbs: ``v == hi * 2**20 + lo`` with ``|hi|, |lo| < 2**20``."""
    mag = v.abs()
    hi, lo = mag >> 20, mag & ((1 << 20) - 1)
    neg = v < 0
    return torch.where(neg, -hi, hi), torch.where(neg, -lo, lo)


def _check_matmul(u_f16: object, v_f16: object) -> tuple[torch.Tensor, torch.Tensor]:
    u = _check_tensor(u_f16, "matmul_exact (U)")
    v = _check_tensor(v_f16, "matmul_exact (V)")
    if u.dtype != torch.float16 or v.dtype != torch.float16:
        raise _err(
            f"matmul_exact needs float16 factors, got {u.dtype} and {v.dtype}", "compress.input"
        )
    if u.dim() != 2 or v.dim() != 2 or u.shape[1] != v.shape[0]:
        raise _err(
            f"matmul_exact needs (m, r) @ (r, n), got {tuple(u.shape)} @ {tuple(v.shape)}",
            "compress.input",
        )
    if u.device != v.device:
        raise _err(
            f"matmul_exact needs U and V on one device ({u.device}, {v.device})", "compress.input"
        )
    if u.shape[1] > MATMUL_MAX_INNER:
        raise _err(
            f"matmul_exact inner dimension {u.shape[1]} exceeds {MATMUL_MAX_INNER}",
            "compress.input",
            "split the factors along the inner dimension and add the exact parts",
        )
    return u, v


def _combine(
    a: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)`` of ``(a 2**40 + (b1 + b2) 2**20 + c) * 2**-48`` for int64 matrices with
    every entry below ``2**62`` in magnitude."""
    mask20 = (1 << 20) - 1
    d0, carry = c & mask20, c >> 20
    t = b1 + carry
    d1a, c1 = t & mask20, t >> 20
    t = b2 + d1a
    d1, c2 = t & mask20, t >> 20
    top = a + c1 + c2  # U @ V * 2**48 == top * 2**40 + d1 * 2**20 + d0, |top| < 2**62 + 2**44
    hi_int = top >> 10  # below 2**53 in magnitude: exact in float64
    lo_int = ((top & 1023) << 40) | (d1 << 20) | d0  # in [0, 2**50): exact in float64
    # integers times powers of two that stay far above the subnormal range: exact under any
    # flush mode, and TwoSum on such values is exact too
    hi_f = hi_int.to(torch.float64) * 4.0  # * 2**50 * 2**-48
    lo_f = lo_int.to(torch.float64) * 2.0**-48
    return _two_diff(hi_f, -lo_f)  # renormalize: hi = fl(U @ V), lo the exact remainder


def _matmul_limbs(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    u1, u0 = _split20(_f16_scaled(u, "matmul_exact (U)"))
    v1, v0 = _split20(_f16_scaled(v, "matmul_exact (V)"))
    return u1, u0, v1, v0


def _matmul_exact_int64(
    u_f16: torch.Tensor, v_f16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The int64-matmul form of :func:`matmul_exact` (CPU only: CUDA has no int64 matmul);
    kept as the test oracle."""
    u, v = _check_matmul(u_f16, v_f16)
    u1, u0, v1, v0 = _matmul_limbs(u, v)
    return _combine(u1 @ v1, u1 @ v0, u0 @ v1, u0 @ v0)  # each |.| <= r * 2**40 <= 2**62


def _f64_limbs(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The two signed 20-bit limbs of a (checked) float16 block, as exact float64."""
    hi, lo = _split20(_f16_scaled(t, "", check=False))
    return hi.to(torch.float64), lo.to(torch.float64)


def matmul_exact(u_f16: torch.Tensor, v_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(hi, lo)``, float64 tensors with ``hi + lo == U @ V`` exactly and ``hi`` the float64
    nearest ``U @ V``, for float16 matrices ``U`` (m x r) and ``V`` (r x n) on CPU or CUDA
    (identical results).

    Ozaki-style splitting into exact float64 GEMMs (Ozaki et al. 2012):

    * each fp16 value times ``2**24`` is an integer ``w`` with ``|w| < 2**40`` (the largest
      fp16, 65504, is below ``2**16``; the smallest subnormal is ``2**-24``);
    * ``w = w1 * 2**20 + w0`` with signed limbs ``|w1|, |w0| <= 2**20 - 1``, so every limb
      product is an integer of magnitude below ``2**40``;
    * the inner dimension is cut into slices of at most :data:`MATMUL_INNER_CHUNK`
      ``= 2**13``: each entry of a slice's float64 GEMM is a sum of at most ``2**13`` such
      products, so every partial sum, in any order and with or without fused multiply-add,
      is an integer below ``2**53`` and therefore exact in float64, provided the GEMM is an
      IEEE float64 GEMM. That is checked, not assumed: every product goes through
      :func:`arah._fpenv.dgemm`, which refuses emulated or non-IEEE DGEMMs
      (``fp.dgemm_emulation``, ``fp.dgemm_not_ieee``);
    * the slices' results are converted to int64 exactly and summed: whatever the slicing,
      each sum is at most ``r (2**20 - 1)**2 < 2**62`` (``r <= MATMUL_MAX_INNER = 2**22``);
    * the four limb products are carry-combined into the exact ``U @ V * 2**48`` and split
      into two exact float64 values, renormalized with TwoSum.

    The output is computed in tiles of :data:`MATMUL_TILE` rows and columns, decoding the
    factors slice by slice, so scratch memory stays bounded whatever the sizes (besides the
    two float64 outputs). Raises ``compress.nonfinite`` for NaN or infinity and
    ``compress.input`` for bad shapes, dtypes, devices or ``r > MATMUL_MAX_INNER``.
    """
    u, v = _check_matmul(u_f16, v_f16)
    check_dgemm(u.device)  # before any work on the device
    _refuse_f16_nonfinite(u, "matmul_exact (U)")
    _refuse_f16_nonfinite(v, "matmul_exact (V)")
    m, r, n = u.shape[0], u.shape[1], v.shape[1]
    hi = torch.empty(m, n, dtype=torch.float64, device=u.device)
    lo = torch.empty(m, n, dtype=torch.float64, device=u.device)
    tile = max(1, MATMUL_TILE)
    inner = max(1, min(MATMUL_INNER_CHUNK, (1 << 19) // tile))
    for i0 in range(0, m, tile):
        i1 = min(m, i0 + tile)
        for j0 in range(0, n, tile):
            j1 = min(n, j0 + tile)
            sums = [
                torch.zeros(i1 - i0, j1 - j0, dtype=torch.int64, device=u.device) for _ in range(4)
            ]
            for k0 in range(0, r, inner):
                k1 = min(r, k0 + inner)
                u1, u0 = _f64_limbs(u[i0:i1, k0:k1])
                v1, v0 = _f64_limbs(v[k0:k1, j0:j1])
                pairs = ((u1, v1), (u1, v0), (u0, v1), (u0, v0))
                for acc, (x, y) in zip(sums, pairs, strict=True):
                    acc += dgemm(x, y).to(torch.int64)  # integral and below 2**53: exact
            hi[i0:i1, j0:j1], lo[i0:i1, j0:j1] = _combine(*sums)
    return hi, lo
