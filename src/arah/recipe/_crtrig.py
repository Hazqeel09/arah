"""Correctly rounded float64 cosine and sine, in pure Python.

Platform math libraries (glibc, SVML, SLEEF...) do not agree bit for bit on cos/sin, so
weights built from them would differ across machines. These functions return the float64
nearest to the true value (round half to even), which is unique, so every machine gets the
same bits.

Method (Ziv's strategy): at a working precision of ``p`` decimal digits, compute an
approximation ``v`` with a rigorous bound ``e`` on ``|v - true|`` (pi by Machin's formula,
exact argument reduction, Taylor series; every truncation and rounding error is bounded
explicitly). If both ends of ``[v - e, v + e]`` (rounded outward) round to the same float64,
that float is the correctly rounded result, because rounding is monotonic. Otherwise ``p``
doubles and the computation repeats. Values that would make this loop forever (results
exactly halfway between two floats) cannot occur: cos/sin of a nonzero float64 are
transcendental, and of a rational multiple of pi are algebraic, and the only dyadic
rationals among those (0, +-1/2, +-1) are representable, not halfway points. Exact zeros
are handled by exact symmetry.

Decimal-to-float conversion uses ``float(str(d))``, which Python rounds correctly.
"""

from __future__ import annotations

import decimal
import math
import os
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Context, Decimal, localcontext
from functools import lru_cache

from arah.errors import RecipeError

__all__ = ["cr_cos_sin", "cr_cos_sin_turns"]

START_DIGITS = 40
"""Initial working precision (decimal digits); about 23 more than float64 needs."""

MAX_DIGITS = 40960
"""Precision cap. Unreachable in practice (see the module docstring); exceeding it raises."""

_REDUCE_BOUND = Decimal("0.785")  # below pi/4 = 0.78539..., so |x| <= this needs no reduction


def _ctx(prec: int, rounding: str = ROUND_HALF_EVEN) -> Context:
    return Context(
        prec=prec,
        rounding=rounding,
        Emin=-(10**7),
        Emax=10**7,
        traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
    )


def _u(prec: int) -> Decimal:
    """``10**(1 - prec)``: at least twice the relative rounding error of one operation."""
    return Decimal(10) ** (1 - prec)


def _atan_inv(x: int, ctx: Context) -> tuple[Decimal, Decimal]:
    """``atan(1/x)`` for an integer ``x >= 2`` and a bound on its absolute error."""
    # Plain operators here compute error bounds: round them up, whatever the caller's
    # context is.
    with localcontext(_ctx(ctx.prec, ROUND_CEILING)):
        u = _u(ctx.prec)
        x2 = Decimal(x * x)
        power = ctx.divide(Decimal(1), Decimal(x))  # 1/x**(2k+1), relative error <= (k+1)u/2
        total = power
        k = 0
        while True:
            k += 1
            power = ctx.divide(power, x2)
            term = ctx.divide(power, Decimal(2 * k + 1))
            if term < u:
                break
            total = ctx.subtract(total, term) if k % 2 else ctx.add(total, term)
        # Alternating series with decreasing terms: truncation <= first omitted term <= 2*term
        # (its computed value is within a factor (1 + (k+2)u) of the true one). Term errors sum
        # to < u (terms are <= x**-(2j+1)); each of the k additions adds <= u/2 (|total| < 1).
        return total, 2 * term + (k + 2) * u


def _pi_uncached(prec: int) -> tuple[Decimal, Decimal]:
    """``pi`` at ``prec`` digits (Machin: 16 atan(1/5) - 4 atan(1/239)) and its error bound."""
    # Plain operators here compute error bounds: round them up, whatever the caller's
    # context is.
    with localcontext(_ctx(prec, ROUND_CEILING)):
        ctx = _ctx(prec)
        a5, e5 = _atan_inv(5, ctx)
        a239, e239 = _atan_inv(239, ctx)
        pi = ctx.subtract(ctx.multiply(16, a5), ctx.multiply(4, a239))
        # Two multiplications and a subtraction with results below 4: each rounds by <= 2u.
        return pi, 16 * e5 + 4 * e239 + 8 * _u(prec)


_pi = lru_cache(maxsize=32)(_pi_uncached)


def _taylor(y: Decimal, ctx: Context) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """``(cos y, sin y)`` for ``0 < y <= 1`` with absolute error bounds (y taken as exact)."""
    # Plain operators here compute error bounds: round them up, whatever the caller's
    # context is.
    with localcontext(_ctx(ctx.prec, ROUND_CEILING)):
        u = _u(ctx.prec)
        y2 = ctx.multiply(y, y)
        # sin: terms y**(2k+1)/(2k+1)!, each step one multiply and one divide (plus y2's error):
        # term k has relative error <= 1.5 k u; sum of those errors < 0.3 y u. Each addition
        # rounds by <= y u / 2. Truncation <= first omitted term (alternating, decreasing).
        term, s, k = y, y, 0
        thr = ctx.multiply(y, u)
        while True:
            k += 1
            term = ctx.divide(ctx.multiply(term, y2), Decimal((2 * k) * (2 * k + 1)))
            if term < thr:
                break
            s = ctx.subtract(s, term) if k % 2 else ctx.add(s, term)
        es = 2 * term + (3 * k + 4) * y * u
        # cos: the same analysis with terms y**(2k)/(2k)! <= 1.
        term, c, k = Decimal(1), Decimal(1), 0
        while True:
            k += 1
            term = ctx.divide(ctx.multiply(term, y2), Decimal((2 * k - 1) * (2 * k)))
            if term < u:
                break
            c = ctx.subtract(c, term) if k % 2 else ctx.add(c, term)
        ec = 2 * term + (3 * k + 4) * u
        return c, s, ec, es


def _round(v: Decimal, e: Decimal, prec: int) -> float | None:
    """The float64 every point of ``[v - e, v + e]`` rounds to, or None if they differ."""
    lo = _ctx(prec + 2, ROUND_FLOOR).subtract(v, e)
    hi = _ctx(prec + 2, ROUND_CEILING).add(v, e)
    flo, fhi = float(str(lo)), float(str(hi))
    return flo if flo == fhi else None


def _too_precise() -> RecipeError:
    return RecipeError(
        f"correctly rounded cos/sin did not converge within {MAX_DIGITS} digits; this "
        "should be impossible, please report it"
    )


def _neg(v: float) -> float:
    """``-v`` without producing -0.0 (used where the true value is an exact +0)."""
    return 0.0 - v


def _cos_sin_reduced_turn_uncached(a: int, b: int) -> tuple[float, float]:
    """Correctly rounded ``(cos, sin)`` of ``2*pi*a/b`` for ``0 < a/b <= 1/8`` (reduced)."""
    prec = START_DIGITS
    while prec <= MAX_DIGITS:
        # Plain operators below compute error bounds: round them up (never down).
        with localcontext(_ctx(prec, ROUND_CEILING)):
            ctx = _ctx(prec)
            u = _u(prec)
            pi, epi = _pi(prec)
            y = ctx.divide(ctx.multiply(ctx.multiply(2, pi), a), Decimal(b))
            # |y - 2 pi a/b| <= 2 (a/b) epi (1 + 2u) + three roundings (<= 1.5 u y).
            ey = 3 * epi * Decimal(a) / Decimal(b) + 2 * u * y
            c, s, ec, es = _taylor(y, ctx)
            fc = _round(c, ec + ey, prec)
            fs = _round(s, es + ey, prec)
        if fc is not None and fs is not None:
            return fc, fs
        prec *= 2
    raise _too_precise()


_cos_sin_reduced_turn = lru_cache(maxsize=1 << 16)(_cos_sin_reduced_turn_uncached)


def _after_fork_in_child() -> None:
    """Replace the C lru_cache wrappers in a forked child so an internal C lock held by
    another thread in the parent can never deadlock the child."""
    global _pi, _cos_sin_reduced_turn
    _pi = lru_cache(maxsize=32)(_pi_uncached)
    _cos_sin_reduced_turn = lru_cache(maxsize=1 << 16)(_cos_sin_reduced_turn_uncached)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def cr_cos_sin_turns(r: int, n: int) -> tuple[float, float]:
    """Correctly rounded ``(cos, sin)`` of ``2*pi*r/n`` for integers ``r`` and ``n >= 1``.

    Exact symmetries come first: ``r`` is reduced mod ``n`` and the angle folded into the
    first octant by quarter turns and reflection (all exact in integers), so zero turns
    give exactly ``(1.0, 0.0)`` and quarter turns exact zeros and ones (never ``-0.0``).
    """
    if type(n) is not int or type(r) is not int or n < 1:
        raise RecipeError(f"cr_cos_sin_turns needs integers r and n >= 1, got r={r!r}, n={n!r}")
    r %= n
    quarter = (4 * r) // n
    g = 4 * r - quarter * n  # the remaining angle is 2*pi*g/(4n), 0 <= g < n
    if g == 0:
        c, s = 1.0, 0.0
    elif 2 * g <= n:
        d = math.gcd(g, 4 * n)
        c, s = _cos_sin_reduced_turn(g // d, 4 * n // d)
    else:  # reflect: 2*pi*g/(4n) = pi/2 - 2*pi*(n - g)/(4n)
        h = n - g
        d = math.gcd(h, 4 * n)
        s, c = _cos_sin_reduced_turn(h // d, 4 * n // d)
    if quarter == 1:
        c, s = _neg(s), c
    elif quarter == 2:
        c, s = _neg(c), _neg(s)
    elif quarter == 3:
        c, s = s, _neg(c)
    return c, s


def cr_cos_sin(x: float) -> tuple[float, float]:
    """Correctly rounded ``(cos x, sin x)`` for a finite float64 ``x`` in radians.

    ``x`` is taken exactly (``Decimal(x)``) and reduced modulo pi/2 with enough digits of pi
    for its magnitude, so huge arguments are exact too. ``sin(-0.0)`` is ``-0.0``.
    """
    if type(x) is not float or not math.isfinite(x):
        raise RecipeError(f"cr_cos_sin needs a finite float, got {x!r}")
    if x == 0.0:
        return 1.0, x
    ax = Decimal(abs(x))
    neg_x = x < 0
    prec = START_DIGITS
    while prec <= MAX_DIGITS:
        # Plain operators below compute error bounds: round them up (never down).
        with localcontext(_ctx(prec, ROUND_CEILING)):
            got = _cos_sin_attempt(ax, prec)
        if got is not None:
            fc, fs = got
            return fc, (-fs if neg_x else fs)
        prec *= 2
    raise _too_precise()


def _cos_sin_attempt(ax: Decimal, prec: int) -> tuple[float, float] | None:
    """One Ziv step for ``(cos, sin)`` of ``ax > 0`` at ``prec`` digits (None: retry)."""
    ctx = _ctx(prec)
    if ax <= _REDUCE_BOUND:
        k, y, ey = 0, ax, Decimal(0)
    else:
        pr = prec + max(0, ax.adjusted()) + 10  # enough digits of pi for k = x / (pi/2)
        rctx = _ctx(pr)
        upr = _u(pr)
        pi, epi = _pi(pr)
        half = rctx.divide(pi, 2)
        k = int(rctx.divide(ax, half).to_integral_value(rounding=ROUND_HALF_EVEN))
        y = rctx.subtract(ax, rctx.multiply(k, half))
        # half has error <= epi/2 + u; k*half and the subtraction round by <= u*ax each.
        ey = Decimal(k) * (epi + 4 * upr) + 2 * upr * ax
    neg_y = y < 0
    y = y.copy_abs()  # exact (abs() would round to the context)
    if y == 0 or ey >= y:  # not enough digits to locate the reduced angle
        return None
    c, s, ec, es = _taylor(y, ctx)
    fc = _round(c, ec + ey, prec)
    fs = _round(s, es + ey, prec)
    if fc is None or fs is None:
        return None
    if neg_y:
        fs = -fs
    q = k % 4  # x = k*pi/2 + y
    if q == 1:
        fc, fs = -fs, fc
    elif q == 2:
        fc, fs = -fc, -fs
    elif q == 3:
        fc, fs = fs, -fc
    return fc, fs
