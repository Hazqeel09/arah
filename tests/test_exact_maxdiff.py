"""arah._exact: exact maxima of differences (:class:`ExactMaxAbsDiff`), the Sum2-filtered
exact complex maximum, and the exponent-binned sums behind :class:`ExactSumSq`."""

from __future__ import annotations

import math
import time
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.test_exact import FORMATS, decode, finite_bits, random_f64, tensor_from_bits

from arah import _exact
from arah._exact import (
    Dyadic,
    ExactMaxAbsDiff,
    ExactSumSq,
    exact_max_abs,
    exact_max_abs_diff,
    exact_sum_sq,
)
from arah.errors import CompressionError, UnsupportedPlatformError

F64_MAX = 1.7976931348623157e308
TINY = 5e-324
HAS_CUDA = torch.cuda.is_available()


def _frac_max_abs_diff(a: list[Fraction | None], b: list[Fraction | None]) -> Fraction:
    best = Fraction(0)
    for x, y in zip(a, b, strict=True):
        if x is not None and y is not None:
            best = max(best, abs(x - y))
    return best


def _complex_ref(a: torch.Tensor, b: torch.Tensor | None) -> Fraction:
    best = Fraction(0)
    bl = [0j] * a.numel() if b is None else b.reshape(-1).tolist()
    for x, y in zip(a.reshape(-1).tolist(), bl, strict=True):
        if all(math.isfinite(v) for v in (x.real, x.imag, y.real, y.imag)):
            dr = Fraction(x.real) - Fraction(y.real)
            di = Fraction(x.imag) - Fraction(y.imag)
            best = max(best, dr * dr + di * di)
    return best


# --------------------------------------------------------------------------------------
# Real floats and integers


@settings(max_examples=40, deadline=None)
@given(st.data(), st.sampled_from(list(FORMATS)), st.integers(0, 30))
def test_max_abs_diff_floats_vs_fraction(data: st.DataObject, dtype: torch.dtype, n: int) -> None:
    width = 8 * torch.empty((), dtype=dtype).element_size()
    any_bits = st.integers(0, (1 << width) - 1)
    a_bits = data.draw(st.lists(any_bits, min_size=n, max_size=n))
    b_bits = data.draw(st.lists(any_bits, min_size=n, max_size=n))
    a, b = tensor_from_bits(a_bits, dtype), tensor_from_bits(b_bits, dtype)
    av, bv = [decode(x, dtype) for x in a_bits], [decode(x, dtype) for x in b_bits]
    got, excluded = exact_max_abs_diff(a, b, nonfinite="exclude")
    assert got.to_fraction() == _frac_max_abs_diff(av, bv)
    assert excluded == sum(x is None or y is None for x, y in zip(av, bv, strict=True))
    sq, _ = exact_max_abs_diff(a, b, squared=True, nonfinite="exclude")
    assert sq == got * got


def test_max_abs_diff_float64_overflow_is_exact() -> None:
    a = torch.tensor([F64_MAX, 1.0, -F64_MAX, TINY], dtype=torch.float64)
    b = torch.tensor([-F64_MAX, 2.0, 1e308, -F64_MAX], dtype=torch.float64)
    got = exact_max_abs_diff(a, b)
    assert got.to_fraction() == 2 * Fraction(F64_MAX)
    assert got.round_nearest() == math.inf
    # Multiple distinct overflowing differences in _overflow_max
    c = torch.tensor([F64_MAX, F64_MAX], dtype=torch.float64)
    d = torch.tensor([-(2.0**970), -(2.0**971)], dtype=torch.float64)
    assert exact_max_abs_diff(c, d).to_fraction() == Fraction(F64_MAX) + Fraction(2.0**971)
    # Near-F64_MAX finite difference where Knuth TwoSum's intermediate bv = hi - a overflows
    u = 2.0**970
    for xa, xb in (
        (-3.0 * u, -F64_MAX),
        (3.0 * u, F64_MAX),
        (-F64_MAX, -3.0 * u),
        (F64_MAX, 3.0 * u),
    ):
        ta = torch.tensor([xa, 1.0], dtype=torch.float64)
        tb = torch.tensor([xb, 0.0], dtype=torch.float64)
        assert exact_max_abs_diff(ta, tb).to_fraction() == abs(Fraction(xa) - Fraction(xb))
        hi, lo = _exact.exact_diff(ta, tb)
        assert Fraction(float(hi[0])) + Fraction(float(lo[0])) == Fraction(xa) - Fraction(xb)
    # Paired with an even larger finite difference (hi = F64_MAX)
    ta2 = torch.tensor([-3.0 * u, F64_MAX], dtype=torch.float64)
    tb2 = torch.tensor([-F64_MAX, 0.0], dtype=torch.float64)
    assert exact_max_abs_diff(ta2, tb2).to_fraction() == Fraction(F64_MAX)
    # Complex variant of the TwoSum intermediate overflow band
    ca = torch.tensor([complex(1.0, 0.0), complex(-3.0 * u, 0.0)], dtype=torch.complex128)
    cb = torch.tensor([complex(0.0, 0.0), complex(-F64_MAX, 0.0)], dtype=torch.complex128)
    assert exact_max_abs_diff(ca, cb, squared=True) == _complex_ref(ca, cb)
    assert exact_max_abs_diff(cb, ca, squared=True) == _complex_ref(cb, ca)


INT_CASES = [
    (torch.int8, [-128, 127, 0, 5]),
    (torch.uint8, [0, 255, 7, 1]),
    (torch.int16, [-(2**15), 2**15 - 1, 3, 0]),
    (torch.int32, [-(2**31), 2**31 - 1, 3, 0]),
    (torch.int64, [-(2**63), 2**63 - 1, 2**62, -1]),
    (torch.uint16, [0, 2**16 - 1, 9, 2]),
    (torch.uint32, [0, 2**32 - 1, 9, 2]),
    (torch.uint64, [0, 2**64 - 1, 2**63, 2**63 - 1]),
]


@pytest.mark.parametrize(("dtype", "vals"), INT_CASES)
def test_max_abs_diff_integers_exact(dtype: torch.dtype, vals: list[int]) -> None:
    def t(xs: list[int]) -> torch.Tensor:
        if dtype == torch.uint64:
            return torch.tensor([x - 2**64 if x >= 2**63 else x for x in xs]).view(torch.uint64)
        return torch.tensor(xs, dtype=torch.int64).to(dtype)

    rev = list(reversed(vals))
    want = max(abs(x - y) for x, y in zip(vals, rev, strict=True))
    assert exact_max_abs_diff(t(vals), t(rev)) == want
    assert exact_max_abs_diff(t(rev), t(vals)) == want
    assert exact_max_abs_diff(t(vals), t(vals)) == 0
    assert exact_max_abs_diff(t(vals), t(rev), squared=True) == want * want
    b = torch.tensor([True, False, True])
    assert exact_max_abs_diff(b, torch.tensor([False, False, True])) == 1


def test_max_abs_diff_int64_random_vs_python() -> None:
    rng = np.random.default_rng(5)
    a = rng.integers(-(2**63), 2**63 - 1, 5000, dtype=np.int64, endpoint=True)
    b = rng.integers(-(2**63), 2**63 - 1, 5000, dtype=np.int64, endpoint=True)
    want = max(abs(int(x) - int(y)) for x, y in zip(a, b, strict=True))
    got = exact_max_abs_diff(torch.from_numpy(a), torch.from_numpy(b))
    assert got == want


# --------------------------------------------------------------------------------------
# Complex: the Sum2 filter and the exact decision


def _rotated_units(n: int, seed: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    old = torch.polar(torch.ones(n, dtype=torch.float64), phase).to(dtype)
    rot = torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=dtype)
    return old, old * rot


def test_complex_diff_phase_rotation_exact() -> None:
    for dtype in (torch.complex64, torch.complex128):
        old, new = _rotated_units(5000, 11, dtype)
        assert exact_max_abs_diff(new, old, squared=True) == _complex_ref(new, old), dtype
        assert exact_max_abs(old, squared=True) == _complex_ref(old, None)


def test_complex_diff_far_apart_parts_exact() -> None:
    g = torch.Generator().manual_seed(12)
    n = 2000
    re = (torch.rand(n, generator=g, dtype=torch.float64) + 0.5) * 1e300
    im = (torch.rand(n, generator=g, dtype=torch.float64) + 0.5) * 1e-300
    old = torch.complex(re, im)
    rot = torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=torch.complex128)
    new = old * rot
    assert exact_max_abs_diff(new, old, squared=True) == _complex_ref(new, old)
    new2 = torch.complex(re, im * 3)
    assert exact_max_abs_diff(new2, old, squared=True) == _complex_ref(new2, old)
    a = torch.tensor([complex(1e300, 1e-300)], dtype=torch.complex128)
    b = torch.tensor([complex(-1e-300, 3e-300)], dtype=torch.complex128)
    assert exact_max_abs_diff(b, a, squared=True) == _complex_ref(b, a)


def test_complex_diff_ties_and_subnormals() -> None:
    reps = [(4, 33), (9, 32), (12, 31), (23, 24), (33, 4), (-24, 23), (31, -12)]
    near = [(33, 3), (32, 8), (1, 33)]
    pairs = reps + near
    for scale in (1.0, 2.0**-1074, 2.0**500, 0.1):
        old = torch.zeros(len(pairs), dtype=torch.complex128)
        new = torch.tensor(
            [complex(x * scale, y * scale) for x, y in pairs], dtype=torch.complex128
        )
        assert exact_max_abs_diff(new, old, squared=True) == _complex_ref(new, old), scale
        assert exact_max_abs(new, squared=True) == _complex_ref(new, None), scale
    t = 2.0**-1074
    a = torch.tensor([complex(5 * t, 3 * t), complex(2 * t, 2 * t)], dtype=torch.complex128)
    b = torch.tensor(
        [complex(2.4 * 2**-1070, -t), complex(-t, 2.6 * 2**-1070)], dtype=torch.complex128
    )
    assert exact_max_abs_diff(a, b, squared=True) == _complex_ref(a, b)


def test_complex_diff_overflow_is_exact() -> None:
    c = torch.tensor([complex(1.5e308, 1.5e308), complex(1.0, 2.0)], dtype=torch.complex128)
    d = torch.tensor([complex(-1.5e308, 0.0), complex(-1.0, TINY)], dtype=torch.complex128)
    got = exact_max_abs_diff(c, d, squared=True)
    assert got == _complex_ref(c, d)
    assert got.sqrt() == math.inf
    # an overflowing part need not hold the maximum: here |d|**2 of the second is larger
    e = torch.tensor(
        [complex(F64_MAX, 0.0), complex(F64_MAX / 2 + 1e300, F64_MAX)], dtype=torch.complex128
    )
    f = torch.tensor(
        [complex(-1e300, 0.0), complex(-F64_MAX / 2, -F64_MAX / 4)], dtype=torch.complex128
    )
    assert exact_max_abs_diff(e, f, squared=True) == _complex_ref(e, f)


def test_complex_diff_nonfinite_and_refusals() -> None:
    a = torch.tensor([complex(1, 2), complex(math.nan, 0), complex(3, 4)], dtype=torch.complex64)
    b = torch.tensor([complex(0, 0), complex(9, 9), complex(3, math.inf)], dtype=torch.complex64)
    got, n = exact_max_abs_diff(a, b, squared=True, nonfinite="exclude")
    assert (got, n) == (Dyadic(5, 0), 2)
    with pytest.raises(CompressionError, match=r"\(1,\)") as e:
        exact_max_abs_diff(a, b, squared=True)
    assert e.value.code == "compress.nonfinite"
    with pytest.raises(CompressionError, match="squared=True"):
        exact_max_abs_diff(a, b)
    with pytest.raises(CompressionError, match="dtype"):
        exact_max_abs_diff(torch.ones(2), torch.ones(2, dtype=torch.float64))
    with pytest.raises(CompressionError, match="shape"):
        exact_max_abs_diff(torch.ones(2), torch.ones(3))


def test_complex_survivors_linear_and_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Differences 1 + k * 2**-120 lie within 2**-95 of each other, so all survive the filter
    and reach the exact decision, which stays linear and fast per survivor."""
    n = 20_000
    seen: list[int] = []
    real = _exact._exact_max_sq

    def spy(*cols: torch.Tensor) -> Dyadic:
        seen.append(len(cols[0]))
        return real(*cols)

    monkeypatch.setattr(_exact, "_exact_max_sq", spy)
    e = (torch.arange(n, dtype=torch.float64) + 1) * 2.0**-120
    old = torch.complex(-e, torch.zeros(n, dtype=torch.float64))
    new = torch.ones(n, dtype=torch.complex128)
    start = time.perf_counter()
    got = exact_max_abs_diff(new, old, squared=True)
    elapsed = time.perf_counter() - start
    assert sum(seen) == n
    assert got == _complex_ref(new[-5:], old[-5:])
    assert elapsed < 2.0, elapsed


def test_complex_rotation_max_is_fast() -> None:
    old, new = _rotated_units(1_000_000, 13, torch.complex128)
    for fn in (
        lambda: exact_max_abs_diff(new, old, squared=True),
        lambda: exact_max_abs(old, squared=True),
    ):
        best = math.inf
        for _ in range(2):
            start = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - start)
        assert best < 2.0, best  # about 0.3 s on a desktop CPU; generous for a loaded host


# --------------------------------------------------------------------------------------
# Streaming and chunking


def test_streaming_max_diff_equals_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    a = random_f64(31, 600).reshape(20, 30)
    b = random_f64(32, 600).reshape(20, 30)
    whole = exact_max_abs_diff(a, b)
    acc = ExactMaxAbsDiff()
    for i in range(0, 20, 7):
        acc.add(a[i : i + 7], b[i : i + 7])
    assert acc.result() == whole
    assert acc.count == 600
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 7)
    assert exact_max_abs_diff(a.t(), b.t()) == whole
    z = torch.complex(a, b)
    w = torch.complex(b, a.flip(0))
    zw = exact_max_abs_diff(z, w, squared=True)
    assert zw == _complex_ref(z, w)
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 1 << 18)
    assert exact_max_abs_diff(z.t(), w.t(), squared=True) == zw
    with pytest.raises(CompressionError, match="CPU or CUDA"):
        ExactMaxAbsDiff().add(torch.ones(2), torch.ones(2, device="meta"))


def test_max_abs_diff_refuses_flush_to_zero() -> None:
    a = torch.tensor([3 * TINY, 1.0], dtype=torch.float64)
    b = torch.zeros(2, dtype=torch.float64)
    assert exact_max_abs_diff(a, b) == Dyadic(1, 0)
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        for call in (
            lambda: exact_max_abs_diff(a, b),
            lambda: exact_max_abs_diff(torch.complex(a, b), torch.complex(b, a), squared=True),
        ):
            with pytest.raises(UnsupportedPlatformError):
                call()
    finally:
        torch.set_flush_denormal(False)


# --------------------------------------------------------------------------------------
# Exponent-binned sums of squares


@settings(max_examples=30, deadline=None)
@given(st.data(), st.sampled_from(list(FORMATS)), st.integers(0, 40))
def test_sum_sq_every_format_vs_fraction(data: st.DataObject, dtype: torch.dtype, n: int) -> None:
    bits = data.draw(st.lists(finite_bits(dtype), min_size=n, max_size=n))
    t = tensor_from_bits(bits, dtype)
    want = sum((decode(b, dtype) ** 2 for b in bits), Fraction(0))  # type: ignore[operator]
    assert exact_sum_sq(t).to_fraction() == want


def test_sum_sq_folds_mid_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    t = random_f64(33, 500)
    want = exact_sum_sq(t)
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 13)
    monkeypatch.setattr(_exact, "_MAX_TERMS", 20)
    acc = ExactSumSq()
    for i in range(0, 500, 37):
        acc.add(t[i : i + 37])
        acc.result()  # reading mid-stream must not disturb the total
    assert acc.result() == want
    assert want.to_fraction() == sum((Fraction(v) ** 2 for v in t.tolist()), Fraction(0))


@pytest.mark.cuda
def test_cuda_max_diff_and_sum_sq_equal_cpu() -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    a = random_f64(34, 3000).reshape(50, 60)
    b = random_f64(35, 3000).reshape(50, 60)
    assert exact_max_abs_diff(a.cuda(), b.cuda()) == exact_max_abs_diff(a, b)
    z, w = torch.complex(a, b), torch.complex(b * 0.5, a)
    want = exact_max_abs_diff(z, w, squared=True)
    assert exact_max_abs_diff(z.cuda(), w.cuda(), squared=True) == want
    old, new = _rotated_units(10_000, 3, torch.complex64)
    assert exact_max_abs_diff(new.cuda(), old.cuda(), squared=True) == exact_max_abs_diff(
        new, old, squared=True
    )
    ints = torch.from_numpy(np.random.default_rng(6).integers(-(2**63), 2**62, (40, 30)))
    assert exact_max_abs_diff(ints.cuda(), ints.flip(0).cuda()) == exact_max_abs_diff(
        ints, ints.flip(0)
    )
    for t in (a, a.float(), z, ints, a.to(torch.bfloat16)):
        assert exact_sum_sq(t.cuda(), nonfinite="exclude") == exact_sum_sq(t, nonfinite="exclude")
    # Knuth TwoSum intermediate overflow on CUDA (real and complex)
    u = 2.0**970
    ta = torch.tensor([-3.0 * u, 1.0], dtype=torch.float64)
    tb = torch.tensor([-F64_MAX, 0.0], dtype=torch.float64)
    assert exact_max_abs_diff(ta.cuda(), tb.cuda()) == exact_max_abs_diff(ta, tb)
    ca = torch.tensor([complex(1.0, 0.0), complex(-3.0 * u, 0.0)], dtype=torch.complex128)
    cb = torch.tensor([complex(0.0, 0.0), complex(-F64_MAX, 0.0)], dtype=torch.complex128)
    assert exact_max_abs_diff(ca.cuda(), cb.cuda(), squared=True) == exact_max_abs_diff(
        ca, cb, squared=True
    )
