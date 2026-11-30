"""Correctly rounded cos/sin against an independent high-precision reference (mpmath)."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from arah.errors import RecipeError
from arah.recipe import dft
from arah.recipe._crtrig import cr_cos_sin, cr_cos_sin_turns

REF_DPS = 90  # ~300 bits of reference precision; float64 needs 53
_TINY = mpmath.mpf(2) ** -1022  # smallest normal float64


def _cr(v: mpmath.mpf) -> float:
    """Round an mpmath value to the nearest float64 (one rounding, no string path).

    ``float(mpf)`` rounds to nearest at 53 bits; below the normal range that would round
    twice (to 53 bits, then to the subnormal grid), so tiny values go through the exact
    rational, which ``float(Fraction)`` rounds correctly.
    """
    if abs(v) >= _TINY:
        return float(v)
    man, exp = abs(v).man_exp  # man_exp drops the sign
    q = Fraction(int(man)) * Fraction(2) ** int(exp)
    return float(-q if v < 0 else q)


def _ref_turns(r: int, n: int) -> tuple[float, float]:
    r %= n
    if (4 * r) % n == 0:  # quarter turns: exact
        q = 4 * r // n
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][q]
    with mpmath.workdps(REF_DPS):
        a = 2 * mpmath.pi * r / n
        return _cr(mpmath.cos(a)), _cr(mpmath.sin(a))


def _ref(x: float) -> tuple[float, float]:
    with mpmath.workdps(REF_DPS):
        m = mpmath.mpf(x)  # exact
        return _cr(mpmath.cos(m)), _cr(mpmath.sin(m))


def test_turns_correctly_rounded() -> None:
    rng = random.Random(5)
    pairs = [(r, n) for n in range(1, 41) for r in range(n)]
    pairs += [(rng.randint(-(10**9), 10**9), rng.randint(1, 10**6)) for _ in range(2500)]
    for r, n in pairs:
        assert cr_cos_sin_turns(r, n) == _ref_turns(r, n), (r, n)


def test_turns_exact_cases() -> None:
    for n in (1, 2, 4, 8, 12, 100, 4096):
        assert cr_cos_sin_turns(0, n) == (1.0, 0.0)
        assert cr_cos_sin_turns(n, n) == (1.0, 0.0)
    assert cr_cos_sin_turns(1, 4) == (0.0, 1.0)
    assert cr_cos_sin_turns(2, 4) == (-1.0, 0.0)
    assert cr_cos_sin_turns(3, 4) == (0.0, -1.0)
    for v in cr_cos_sin_turns(1, 4) + cr_cos_sin_turns(3, 4):
        assert math.copysign(1.0, v) == 1.0 or v != 0.0  # never -0.0
    assert cr_cos_sin_turns(1, 12)[1] == 0.5  # sin 30 degrees, exact
    assert cr_cos_sin_turns(1, 6)[0] == 0.5
    with pytest.raises(RecipeError):
        cr_cos_sin_turns(1, 0)


def test_angles_correctly_rounded() -> None:
    rng = random.Random(7)
    xs = [1.0, 0.5, 3.0, -2.5, math.pi, math.pi / 2, math.pi / 4, 0.785, 0.7853981633974483]
    xs += [1e300, -1e300, 1.7976931348623157e308, 1e22, 6381956970095103.0 * 2.0**797]
    xs += [5e-324, -5e-324, 2.2250738585072014e-308, 1e-310, 1e-160, 1e-8]
    xs += [rng.uniform(-10, 10) for _ in range(1500)]
    xs += [
        math.ldexp(rng.random(), rng.randint(-1074, 1023)) * rng.choice([1, -1])
        for _ in range(1500)
    ]
    for x in xs:
        assert cr_cos_sin(x) == _ref(x), x


def test_signed_zero_and_errors() -> None:
    c, s = cr_cos_sin(-0.0)
    assert c == 1.0
    assert math.copysign(1.0, s) == -1.0
    assert cr_cos_sin(0.0) == (1.0, 0.0)
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(RecipeError):
            cr_cos_sin(bad)
    with pytest.raises(RecipeError):
        cr_cos_sin(1)  # type: ignore[arg-type]


def test_within_one_ulp_of_libm() -> None:
    rng = random.Random(9)
    for _ in range(2000):
        x = rng.uniform(-100, 100)
        c, s = cr_cos_sin(x)
        assert abs(c - math.cos(x)) <= math.ulp(c)
        assert abs(s - math.sin(x)) <= math.ulp(s)


@pytest.mark.parametrize("norm", ["backward", "ortho"])
def test_dft_matches_numpy_fft_1_to_64(norm: str) -> None:
    eps = float(np.finfo(np.float64).eps)
    for n in range(1, 65):
        re = dft(n, "real", norm).evaluate((n, n)).numpy()  # type: ignore[arg-type]
        im = dft(n, "imag", norm).evaluate((n, n)).numpy()  # type: ignore[arg-type]
        ref = np.fft.fft(np.eye(n), axis=0, norm=norm)
        np.testing.assert_allclose(re + 1j * im, ref, rtol=0, atol=8 * n * eps)


def test_dft_trig_is_per_residue_not_per_entry() -> None:
    """dft computes one correctly rounded cos/sin per reduced residue, never per entry: an
    operation count (a per-entry regression would make n * n calls and take minutes)."""
    from arah.recipe import _crtrig

    n = 1024
    _crtrig._cos_sin_reduced_turn.cache_clear()
    dft(n, "real").evaluate((n, n))
    info = _crtrig._cos_sin_reduced_turn.cache_info()
    assert info.misses <= n
    assert info.hits + info.misses <= n
