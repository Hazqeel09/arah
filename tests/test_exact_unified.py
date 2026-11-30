"""arah._exact as the single exact-arithmetic module: streaming accumulators, integer and
complex inputs, exact maxima, correctly rounded square roots, strided inputs with bounded
memory, the float64-GEMM exact matmul and CPU/CUDA agreement."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from decimal import Context, Decimal
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.test_exact import FORMATS, decode, finite_bits, random_f64, tensor_from_bits

from arah import _exact, _fpenv
from arah._exact import (
    Dyadic,
    ExactNorms,
    ExactSum,
    ExactSumSq,
    exact_abs_sums,
    exact_diff,
    exact_diff_norms,
    exact_max_abs,
    exact_sum,
    exact_sum_sq,
    matmul_exact,
    sqrt_ratio,
)
from arah.errors import CanonicalFormError, CompressionError, UnsupportedPlatformError

F64_MAX = 1.7976931348623157e308
TINY = 5e-324
HAS_CUDA = torch.cuda.is_available()

# --------------------------------------------------------------------------------------
# Tensor names in messages


def test_messages_name_ref_and_approx() -> None:
    ok = torch.ones(2, 3)
    bad = ok.clone()
    bad[1, 2] = math.nan
    with pytest.raises(CompressionError, match=r"\(ref\).*\(1, 2\)") as e:
        exact_diff_norms(bad, ok)
    assert "approx" not in str(e.value).split(";")[0]
    with pytest.raises(CompressionError, match=r"\(approx\).*\(1, 2\)"):
        exact_diff_norms(ok, bad)
    with pytest.raises(CompressionError, match=r"\(a\)"):
        exact_diff(bad, ok)
    with pytest.raises(CompressionError, match=r"\(b\)"):
        exact_diff(ok, bad)
    big = torch.full((2,), F64_MAX, dtype=torch.float64)
    with pytest.raises(CompressionError, match="approx - ref") as e:
        exact_diff_norms(-big, big)
    assert e.value.code == "compress.overflow"
    with pytest.raises(CompressionError, match=r"ref \(2,\) and approx \(3,\)|approx \(3,\)"):
        exact_diff_norms(torch.ones(2), torch.ones(3))


# --------------------------------------------------------------------------------------
# Dyadic: bounds, comparison, equality with rationals, square roots


def test_dyadic_construction_is_bounded() -> None:
    lim = _exact.DYADIC_MAX_EXP2
    Dyadic(1, lim)
    Dyadic(-1, -lim)
    for bad in [(1, lim + 1), (1, -lim - 1), (1 << (lim + 1), 0)]:
        with pytest.raises(CompressionError):
            Dyadic(*bad)
    with pytest.raises(CompressionError):
        Dyadic((1 << _exact.DYADIC_MAX_BITS) + 1, 0)
    with pytest.raises(CompressionError):
        Dyadic(1, lim) * Dyadic(1, lim)


def test_compare_with_huge_gaps_is_cheap() -> None:
    lim = _exact.DYADIC_MAX_EXP2
    a, b = Dyadic(3, lim - 2), Dyadic(1, -lim)
    assert b < a
    assert -a < -b
    assert -a < b
    assert not a < a
    assert Dyadic(5, 0) < Dyadic(3, 1)  # equal bit lengths: aligned comparison
    assert Dyadic(-5, 0) > Dyadic(-3, 1)
    assert max([Dyadic(0, 0), b, a]) == a


def test_equality_with_rationals() -> None:
    assert Dyadic(3, -1) == Fraction(3, 2)
    assert Fraction(3, 2) == Dyadic(3, -1)
    assert Dyadic(1, 2) == 4
    assert 4 == Dyadic(1, 2)  # noqa: SIM300 (reflected equality is the point)
    assert Dyadic(0, 0) == 0
    assert Dyadic(1, -1) != 0
    assert Dyadic(1, -1) != 1
    assert Dyadic(1, 0) == True  # noqa: E712 (bool is an int, as for Fraction)
    assert Dyadic(1, -1) != 0.5  # not equal to floats: convert with Dyadic.from_float
    assert Dyadic(3, 0) != Fraction(1, 3)
    for d in (Dyadic(3, -1), Dyadic(1, 2), Dyadic(0, 0), Dyadic(-7, -20)):
        assert hash(d) == hash(d.to_fraction())
    assert len({Dyadic(1, 2), 4, Fraction(4)}) == 1


def _float_sqrt_bounds(q: Fraction) -> tuple[float, float]:
    """(largest float d with d*d <= q, smallest float u with u*u >= q), exact; q >= 0."""
    if q == 0:
        return 0.0, 0.0
    ctx = Context(prec=80, Emin=-999999, Emax=999999)
    guess = ctx.sqrt(ctx.divide(Decimal(q.numerator), Decimal(q.denominator)))
    g = float(guess) if guess < Decimal(F64_MAX) else F64_MAX
    while g > 0 and Fraction(g) ** 2 > q:
        g = math.nextafter(g, 0.0)
    while g < F64_MAX and Fraction(math.nextafter(g, math.inf)) ** 2 <= q:
        g = math.nextafter(g, math.inf)
    if Fraction(g) ** 2 == q:
        return g, g
    return g, math.nextafter(g, math.inf)


def _sqrt_oracle(q: Fraction, mode: str) -> float:
    down, up = _float_sqrt_bounds(q)
    if mode == "down" or down == up:
        return down
    if mode == "up":
        return up
    mid = (Fraction(down) + (Fraction(up) if math.isfinite(up) else Fraction(2) ** 1024)) / 2
    if q < mid * mid:
        return down
    if q > mid * mid:
        return up
    bits = np.float64(down).view(np.uint64)
    return down if int(bits) % 2 == 0 else up


small_dyadics = st.builds(Dyadic, st.integers(0, 2**200), st.integers(-2300, 1700))


@settings(max_examples=300, deadline=None)
@given(small_dyadics, st.sampled_from(["nearest", "up", "down"]))
def test_dyadic_sqrt_correctly_rounded(d: Dyadic, mode: str) -> None:
    assert d.sqrt(mode) == _sqrt_oracle(d.to_fraction(), mode)  # type: ignore[arg-type]


@settings(max_examples=300, deadline=None)
@given(
    small_dyadics,
    st.one_of(
        st.integers(1, 2**80), st.builds(Dyadic, st.integers(1, 2**90), st.integers(-400, 400))
    ),
    st.sampled_from(["nearest", "up", "down"]),
)
def test_sqrt_ratio_correctly_rounded(num: Dyadic, den: int | Dyadic, mode: str) -> None:
    d = den.to_fraction() if isinstance(den, Dyadic) else Fraction(den)
    q = num.to_fraction() / d
    if q > Fraction(F64_MAX) ** 2:
        return
    assert sqrt_ratio(num, den, mode) == _sqrt_oracle(q, mode)  # type: ignore[arg-type]


@given(st.floats(min_value=0.0, allow_infinity=False, allow_nan=False))
def test_sqrt_matches_ieee_sqrt(x: float) -> None:
    assert Dyadic.from_float(x).sqrt() == math.sqrt(x)


def test_sqrt_edges() -> None:
    mid = Fraction(1) + Fraction(1, 2**53)  # halfway between 1 and its successor
    d = Dyadic(*mid.as_integer_ratio()[:1], 0)  # placeholder replaced below
    d = Dyadic((2**53 + 1) ** 2, -106)  # exactly mid**2
    assert d.to_fraction() == mid * mid
    assert d.sqrt("nearest") == 1.0  # tie to even
    assert d.sqrt("up") == math.nextafter(1.0, 2.0)
    assert d.sqrt("down") == 1.0
    assert Dyadic(1, -2148).sqrt() == TINY
    assert Dyadic(1, -2150).sqrt() == 0.0  # 2**-1075: a tie between 0 and TINY
    assert Dyadic(1, -2150).sqrt("up") == TINY
    assert Dyadic(1, 2050).sqrt() == math.inf
    assert Dyadic(1, 2050).sqrt("down") == F64_MAX
    assert Dyadic(9, 0).sqrt() == 3.0
    assert sqrt_ratio(Dyadic(50, 0), 2) == 5.0
    assert sqrt_ratio(Dyadic(0, 0), Dyadic(3, -5)) == 0.0
    for bad_num, bad_den in [(Dyadic(-1, 0), 1), (Dyadic(1, 0), 0), (Dyadic(1, 0), Dyadic(-1, 0))]:
        with pytest.raises(CompressionError):
            sqrt_ratio(bad_num, bad_den)
    with pytest.raises(CompressionError):
        sqrt_ratio(Dyadic(1, 0), True)  # type: ignore[arg-type]
    with pytest.raises(CompressionError):
        sqrt_ratio(Dyadic(1, 0), 1, "sideways")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Streaming accumulators, integers, complex, non-finite exclusion


INT_DTYPES = [
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.bool,
]


def _int_values(dtype: torch.dtype, rng: np.random.Generator, n: int) -> list[int]:
    if dtype == torch.bool:
        return [int(v) for v in rng.integers(0, 2, n)]
    info = torch.iinfo(dtype)
    vals = [info.min, info.max, 0, 1, -1 if info.min < 0 else 2]
    vals += [
        int(v)
        for v in rng.integers(
            info.min,
            info.max,
            n,
            dtype=np.uint64 if dtype == torch.uint64 else np.int64,
            endpoint=True,
        )
    ]
    return vals


def _int_tensor(vals: list[int], dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.uint64:
        return torch.tensor(
            [v - (1 << 64) if v >= 1 << 63 else v for v in vals], dtype=torch.int64
        ).view(torch.uint64)
    return torch.tensor(vals, dtype=dtype)


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_integer_sums_and_squares_exact(dtype: torch.dtype) -> None:
    vals = _int_values(dtype, np.random.default_rng(3), 300)
    t = _int_tensor(vals, dtype)
    assert exact_sum(t) == sum(vals)
    assert exact_sum_sq(t) == sum(v * v for v in vals)
    assert exact_max_abs(t) == max(abs(v) for v in vals)
    assert exact_max_abs(t, squared=True) == max(v * v for v in vals)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 7)
        mp.setattr(_exact, "_MAX_TERMS", 5)
        assert exact_sum(t) == sum(vals)
        assert exact_sum_sq(t) == sum(v * v for v in vals)


def test_int64_min_square_and_extreme_counts() -> None:
    t = torch.full((1000,), -(2**63), dtype=torch.int64)
    assert exact_sum(t) == -1000 * 2**63
    assert exact_sum_sq(t) == 1000 * 2**126
    assert exact_max_abs(t) == 2**63
    u = _int_tensor([2**64 - 1] * 1000, torch.uint64)
    assert exact_sum(u) == 1000 * (2**64 - 1)
    assert exact_sum_sq(u) == 1000 * (2**64 - 1) ** 2
    assert exact_max_abs(u) == 2**64 - 1


@pytest.mark.parametrize("dtype", [d for d in FORMATS if d not in (torch.float64, torch.float32)])
def test_every_bit_pattern_of_narrow_formats(dtype: torch.dtype) -> None:
    width = 8 * torch.empty((), dtype=dtype).element_size()
    patterns = list(range(1 << width))
    t = tensor_from_bits(patterns, dtype)
    vals = [decode(b, dtype) for b in patterns]
    finite = [v for v in vals if v is not None]
    n_bad = len(vals) - len(finite)
    total, excl = exact_sum(t, nonfinite="exclude")
    assert (total.to_fraction(), excl) == (sum(finite, Fraction(0)), n_bad)
    sq, excl = exact_sum_sq(t, nonfinite="exclude")
    assert (sq.to_fraction(), excl) == (sum((v * v for v in finite), Fraction(0)), n_bad)
    top, excl = exact_max_abs(t, nonfinite="exclude")
    assert (top.to_fraction(), excl) == (max(abs(v) for v in finite), n_bad)
    with pytest.raises(CompressionError) as e:
        exact_sum(t)
    assert e.value.code == "compress.nonfinite"


@settings(max_examples=60, deadline=None)
@given(st.data(), st.sampled_from(list(FORMATS)), st.integers(0, 60))
def test_max_abs_float_vs_fraction(data: st.DataObject, dtype: torch.dtype, n: int) -> None:
    bits = data.draw(st.lists(finite_bits(dtype), min_size=n, max_size=n))
    t = tensor_from_bits(bits, dtype)
    want = max((abs(decode(b, dtype)) for b in bits), default=Fraction(0))  # type: ignore[arg-type]
    assert exact_max_abs(t).to_fraction() == want
    assert exact_max_abs(t, squared=True).to_fraction() == want * want


def test_nonfinite_exclude_counts_and_refuses_by_default() -> None:
    t = torch.tensor([1.5, math.nan, -math.inf, 2.0, math.inf], dtype=torch.float32)
    assert exact_sum(t, nonfinite="exclude") == (Dyadic(7, -1), 3)
    assert exact_sum_sq(t, nonfinite="exclude") == (Dyadic(25, -2), 3)
    assert exact_max_abs(t, nonfinite="exclude") == (Dyadic(1, 1), 3)
    s = ExactSum(nonfinite="exclude")
    s.add(t)
    s.add(t[:2])
    assert (s.result(), s.excluded, s.count) == (Dyadic(5, 0), 4, 7)
    for f in (exact_sum, exact_sum_sq, exact_max_abs):
        with pytest.raises(CompressionError) as e:
            f(t)
        assert e.value.code == "compress.nonfinite"
        assert "(1,)" in str(e.value)
    with pytest.raises(CompressionError):
        ExactSum(nonfinite="skip")  # type: ignore[arg-type]


def test_streaming_mixed_chunks_equal_whole() -> None:
    rng = np.random.default_rng(11)
    f64 = random_f64(5, 600).reshape(20, 30)
    f32 = torch.from_numpy(rng.standard_normal((40, 7)).astype(np.float32))
    ints = torch.from_numpy(rng.integers(-(2**40), 2**40, 50))
    chunks = [f64.t(), f32[::3], ints, torch.tensor([True, False, True]), f32.half().t()]
    s, sq = ExactSum(), ExactSumSq()
    want = Fraction(0)
    want_sq = Fraction(0)
    for c in chunks:
        s.add(c)
        sq.add(c)
        vals = [Fraction(v) for v in c.reshape(-1).tolist()]
        want += sum(vals, Fraction(0))
        want_sq += sum((v * v for v in vals), Fraction(0))
    assert s.result().to_fraction() == want
    assert sq.result().to_fraction() == want_sq
    assert s.count == sum(c.numel() for c in chunks)
    assert ExactSum().result() == 0
    with pytest.raises(CompressionError, match="complex"):
        ExactSum().add(torch.ones(2, dtype=torch.complex64))


def test_complex_squares_and_max() -> None:
    rng = np.random.default_rng(2)
    re = random_f64(1, 400) * 2.0**-600
    im = random_f64(2, 400) * 2.0**-600
    z = torch.complex(re, im)
    vals = [
        Fraction(a) ** 2 + Fraction(b) ** 2 for a, b in zip(re.tolist(), im.tolist(), strict=True)
    ]
    assert exact_sum_sq(z).to_fraction() == sum(vals, Fraction(0))
    assert exact_max_abs(z, squared=True).to_fraction() == max(vals)
    with pytest.raises(CompressionError, match="squared=True"):
        exact_max_abs(z)
    # many equal |z| (every element is a contender) and tiny limits: blocked exact maxima
    unit = torch.polar(
        torch.ones(300, dtype=torch.float64), torch.from_numpy(rng.uniform(0, 6.3, 300))
    )
    uvals = [Fraction(c.real) ** 2 + Fraction(c.imag) ** 2 for c in unit.tolist()]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 9)
        mp.setattr(_exact, "GROUP_LIMIT", 4)
        assert exact_max_abs(unit, squared=True).to_fraction() == max(uvals)
        assert exact_sum_sq(unit.conj()).to_fraction() == sum(uvals, Fraction(0))
    bad = z.clone()
    bad[3] = complex(1.0, math.nan)
    got, n = exact_sum_sq(bad, nonfinite="exclude")
    assert n == 1
    assert got.to_fraction() == sum(vals, Fraction(0)) - vals[3]
    got, n = exact_max_abs(bad, squared=True, nonfinite="exclude")
    assert n == 1
    with pytest.raises(CompressionError, match=r"\(3,\)"):
        exact_sum_sq(bad)


# --------------------------------------------------------------------------------------
# Strided inputs: same results, bounded memory


def test_strided_inputs_match_contiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    base = random_f64(9, 4 * 6 * 5).reshape(4, 6, 5) * 0.25
    other = random_f64(10, 4 * 6 * 5).reshape(4, 6, 5) * 0.25
    views = [base.permute(2, 0, 1), base[:, ::2, 1:], base.transpose(0, 2)[1:, :, ::3]]
    others = [other.permute(2, 0, 1), other[:, ::2, 1:], other.transpose(0, 2)[1:, :, ::3]]
    for chunk in (1, 2, 5, 7, 1 << 18):
        monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", chunk)
        monkeypatch.setattr(_exact, "GROUP_LIMIT", 3)
        for v, o in zip(views, others, strict=True):
            c, oc = v.contiguous(), o.contiguous()
            assert exact_sum(v) == exact_sum(c)
            assert exact_sum_sq(v) == exact_sum_sq(c)
            assert exact_max_abs(v) == exact_max_abs(c)
            assert exact_diff_norms(v, o) == exact_diff_norms(c, oc)
            hi, lo = exact_diff(v, o)
            hic, loc = exact_diff(c, oc)
            assert torch.equal(hi, hic)
            assert torch.equal(lo, loc)
        m = base[:, :, 0].t()
        assert exact_abs_sums(m, 0) == exact_abs_sums(m.contiguous(), 0)
        assert exact_abs_sums(m, 1) == exact_abs_sums(m.contiguous(), 1)


_MEMORY_PROBE = textwrap.dedent(
    """
    import sys, torch
    from arah import _exact

    def hwm_mb():
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        raise SystemExit("no VmHWM")

    def reset():
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")

    device = sys.argv[1]
    a = torch.empty(10000, 10000).normal_()  # 400 MB of float32
    b = torch.empty(10000, 10000).normal_().mul_(1e-3).add_(a)
    at, bt = a.t(), b.t()  # transposed views: never contiguous
    if device == "cuda":
        at, bt = a.cuda().t(), b.cuda().t()
        torch.cuda.reset_peak_memory_stats()
    _exact.exact_sum(at[:2, :2])  # warm up imports and allocators
    reset()
    base = hwm_mb()
    out = []
    out.append(_exact.exact_diff_norms(bt, at))
    out.append(_exact.exact_sum(at))
    out.append(_exact.exact_sum_sq(at))
    out.append(_exact.exact_max_abs(at))
    host = hwm_mb() - base
    gpu = torch.cuda.max_memory_allocated() / 2**20 - 800 if device == "cuda" else 0.0
    print(f"{host:.0f} {gpu:.0f}")
    """
)


def _probe(device: str) -> tuple[float, float]:
    out = subprocess.run(
        [sys.executable, "-c", _MEMORY_PROBE, device], capture_output=True, text=True, timeout=1800
    )
    assert out.returncode == 0, out.stderr
    host, gpu = out.stdout.split()
    return float(host), float(gpu)


def test_transposed_400mb_view_bounded_memory() -> None:
    host, _ = _probe("cpu")
    assert host < 200, f"peak RSS grew by {host} MB on a 400 MB transposed view"


@pytest.mark.cuda
def test_transposed_400mb_view_bounded_memory_cuda() -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    _, gpu = _probe("cuda")
    assert gpu < 200, f"CUDA memory grew by {gpu} MB on a 400 MB transposed view"


# --------------------------------------------------------------------------------------
# Exact matmul: float64 GEMMs against the int64 oracle


def _f16(seed: int, shape: tuple[int, int]) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 1 << 16, size=shape)
    t = torch.from_numpy(bits.astype(np.int16)).view(torch.float16)
    return torch.where(t.isfinite(), t, torch.full_like(t, 65504.0))


@pytest.mark.parametrize(("m", "r", "n"), [(5, 3, 4), (3, 8191, 2), (2, 8193, 3), (4, 20000, 5)])
def test_matmul_gemm_matches_int64_oracle(m: int, r: int, n: int) -> None:
    u, v = _f16(m * r, (m, r)), _f16(r * n + 1, (r, n))
    hi, lo = matmul_exact(u, v)
    hi_o, lo_o = _exact._matmul_exact_int64(u, v)
    assert torch.equal(hi, hi_o)
    assert torch.equal(lo, lo_o)


def test_matmul_small_inner_chunk_matches_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_exact, "MATMUL_INNER_CHUNK", 3)
    u, v = _f16(1, (6, 17)), _f16(2, (17, 5))
    assert all(
        torch.equal(x, y)
        for x, y in zip(matmul_exact(u, v), _exact._matmul_exact_int64(u, v), strict=True)
    )


def test_matmul_worst_case_inner_2_22() -> None:
    r = _exact.MATMUL_MAX_INNER
    u = torch.full((1, r), 65504.0, dtype=torch.float16)
    v = torch.full((r, 2), -65504.0, dtype=torch.float16)
    v[::2, 1] = 2.0**-24  # mix the largest and the smallest magnitudes
    hi, lo = matmul_exact(u, v)
    want0 = -r * Fraction(65504) ** 2
    want1 = (r // 2) * (Fraction(65504) * Fraction(1, 2**24) - Fraction(65504) ** 2)
    assert Fraction(float(hi[0, 0])) + Fraction(float(lo[0, 0])) == want0
    assert Fraction(float(hi[0, 1])) + Fraction(float(lo[0, 1])) == want1
    hi_o, lo_o = _exact._matmul_exact_int64(u, v)
    assert torch.equal(hi, hi_o)
    assert torch.equal(lo, lo_o)
    w = _f16(7, (2, r))
    x = _f16(8, (r, 3))
    assert all(
        torch.equal(a, b)
        for a, b in zip(matmul_exact(w, x), _exact._matmul_exact_int64(w, x), strict=True)
    )


# --------------------------------------------------------------------------------------
# CUDA: bit-identical to CPU


def _cuda_cases() -> list[torch.Tensor]:
    return [
        random_f64(21, 3000).reshape(50, 60),
        (random_f64(22, 3000).reshape(60, 50) * 2.0**-900).t(),
        torch.randn(70, 33).to(torch.bfloat16),
        tensor_from_bits(list(range(256)), torch.float8_e4m3fnuz).reshape(16, 16),
    ]


@pytest.mark.cuda
def test_cuda_reductions_equal_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    for chunk in (1 << 18, 37):
        monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", chunk)
        for t in _cuda_cases():
            g = t.cuda()
            assert exact_sum(g, nonfinite="exclude") == exact_sum(t, nonfinite="exclude")
            assert exact_sum_sq(g, nonfinite="exclude") == exact_sum_sq(t, nonfinite="exclude")
            assert exact_max_abs(g, nonfinite="exclude") == exact_max_abs(t, nonfinite="exclude")
        ints = torch.from_numpy(np.random.default_rng(4).integers(-(2**62), 2**62, (40, 30)))
        assert exact_sum(ints.cuda()) == exact_sum(ints)
        assert exact_sum_sq(ints.cuda().t()) == exact_sum_sq(ints)
        ref = torch.randn(40, 60, dtype=torch.float64) * 2.0 ** torch.randint(-120, 120, (40, 60))
        approx = (ref + 1e-3 * torch.randn(40, 60, dtype=torch.float64)).float()
        assert exact_diff_norms(ref.cuda(), approx.cuda()) == exact_diff_norms(ref, approx)
        for dim in (0, 1):
            assert exact_abs_sums(ref.cuda().t(), dim) == exact_abs_sums(ref.t(), dim)
        hi, lo = exact_diff(approx.cuda(), ref.cuda())
        hc, lc = exact_diff(approx, ref)
        assert torch.equal(hi.cpu(), hc)
        assert torch.equal(lo.cpu(), lc)
        z = torch.complex(ref, ref.flip(0))
        assert exact_max_abs(z.cuda(), squared=True) == exact_max_abs(z, squared=True)
    s = ExactSum()
    s.add(torch.ones(2, device="cuda"))
    with pytest.raises(CompressionError, match="one device"):
        s.add(torch.ones(2))


@pytest.mark.cuda
def test_cuda_matmul_equals_cpu_and_oracle() -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    for m, r, n in [(5, 3, 4), (64, 9000, 48)]:
        u, v = _f16(m + r, (m, r)), _f16(r + n, (r, n))
        hi, lo = matmul_exact(u.cuda(), v.cuda())
        hi_o, lo_o = _exact._matmul_exact_int64(u, v)
        assert torch.equal(hi.cpu(), hi_o)
        assert torch.equal(lo.cpu(), lo_o)


# --------------------------------------------------------------------------------------
# Fix round 2: DGEMM environment, ExactNorms invariants, bounded matmul memory


def test_matmul_tiles_match_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_exact, "MATMUL_TILE", 3)
    u, v = _f16(3, (7, 40)), _f16(4, (40, 8))
    hi, lo = matmul_exact(u.t().contiguous().t(), v)  # strided input too
    hi_o, lo_o = _exact._matmul_exact_int64(u, v)
    assert torch.equal(hi, hi_o)
    assert torch.equal(lo, lo_o)


def test_inexact_dgemm_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def float32_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a.float() @ b.float()).double()  # loses bits like an emulated DGEMM

    monkeypatch.setattr(_fpenv, "_DGEMM_OK", set())
    monkeypatch.setattr(_fpenv, "_raw_dgemm", float32_gemm)
    for call in (
        lambda: _fpenv.check_dgemm("cpu"),
        lambda: matmul_exact(_f16(1, (2, 3)), _f16(2, (3, 2))),
    ):
        with pytest.raises(UnsupportedPlatformError) as e:
            call()
        assert e.value.code == "fp.dgemm_not_ieee"
        assert "CUBLAS_EMULATE_DOUBLE_PRECISION" in str(e.value)
    assert not _fpenv._DGEMM_OK  # a failure is never cached


def _counting_gemm(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = _fpenv._raw_dgemm

    def counting(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        calls.append(str(a.device))
        return real(a, b)

    monkeypatch.setattr(_fpenv, "_DGEMM_OK", set())
    monkeypatch.setattr(_fpenv, "_raw_dgemm", counting)
    return calls


def test_dgemm_self_check_runs_once_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _counting_gemm(monkeypatch)
    n_cases = len(_fpenv._dgemm_cases())
    _fpenv.check_dgemm("cpu")
    _fpenv.check_dgemm(torch.device("cpu"))
    assert len(calls) == n_cases
    u, v = _f16(1, (2, 3)), _f16(2, (3, 2))
    matmul_exact(u, v)
    matmul_exact(u, v)
    assert len(calls) == n_cases + 2 * 4  # no new self-check: four limb GEMMs per call


@pytest.mark.cuda
def test_dgemm_self_check_runs_once_per_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    calls = _counting_gemm(monkeypatch)
    n_cases = len(_fpenv._dgemm_cases())
    _fpenv.check_dgemm("cpu")
    _fpenv.check_dgemm("cuda")
    _fpenv.check_dgemm("cuda:0")
    _fpenv.check_dgemm(torch.device("cuda", 0))
    assert len(calls) == 2 * n_cases
    assert sum(c.startswith("cuda") for c in calls) == n_cases


_EMULATION_PROBE = textwrap.dedent(
    """
    import sys, torch
    from arah import _exact, _fpenv
    from arah.errors import UnsupportedPlatformError

    u = torch.randn(16, 9000).half().cuda()
    v = torch.randn(9000, 16).half().cuda()
    codes = []
    for fast_path in (True, False):
        if not fast_path:  # the self-check alone must still catch the emulation
            _fpenv.DGEMM_EMULATION_ENV_PREFIXES = ()
        try:
            _exact.matmul_exact(u, v)
            codes.append("computed")
        except UnsupportedPlatformError as e:
            codes.append(e.code)
    print(" ".join(codes))
    """
)


@pytest.mark.cuda
def test_cublas_emulation_is_refused() -> None:
    if not HAS_CUDA:
        pytest.skip("CUDA unavailable")
    env = dict(os.environ)
    env.update(
        CUBLAS_EMULATE_DOUBLE_PRECISION="1",
        CUBLAS_EMULATION_STRATEGY="eager",  # "performant" does not engage on this GPU
        CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT="24",
    )
    out = subprocess.run(
        [sys.executable, "-c", _EMULATION_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr
    fast, slow = out.stdout.split()
    assert fast == "fp.dgemm_emulation"
    # cuBLAS honours the variables only where it implements the emulation; where it does
    # (this RTX 3090 with cuBLAS 13 does), the self-check refuses, and it must never compute
    # a wrong product either way
    assert slow in ("fp.dgemm_not_ieee", "computed")
    if slow == "computed":
        pytest.skip("this cuBLAS ignores the emulation variables")


def test_low_precision_matmul_flags() -> None:
    _fpenv.check_low_precision_matmul(torch.float64)  # never affected
    saved = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            _fpenv.check_low_precision_matmul(dtype)
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(UnsupportedPlatformError, match=r"cudnn\.allow_tf32") as e:
            _fpenv.check_low_precision_matmul(torch.float32)
        assert e.value.code == "fp.low_precision_matmul"
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("high")
        with pytest.raises(UnsupportedPlatformError, match="'high'"):
            _fpenv.check_low_precision_matmul(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        with pytest.raises(UnsupportedPlatformError, match="bf16"):
            _fpenv.check_low_precision_matmul(torch.bfloat16)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        with pytest.raises(UnsupportedPlatformError, match="fp16"):
            _fpenv.check_low_precision_matmul(torch.float16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]
        torch.set_float32_matmul_precision(saved[2])
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = saved[3]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved[4]


def test_exact_norms_refuse_tampering() -> None:
    gen = torch.Generator().manual_seed(5)
    ref = torch.randn(6, 9, generator=gen)
    norms = exact_diff_norms(ref, ref.to(torch.bfloat16))
    good = norms.to_json()
    assert ExactNorms.from_json(good) == norms
    other = "schur" if norms.spectral_bound == "frobenius" else "frobenius"
    half = (norms.spectral_upper * Dyadic(1, -1)).to_json()
    tampered = [
        {**good, "spectral_upper": half},  # not a bound any more
        {**good, "spectral_bound": other},  # wrong label
        {**good, "max_abs": (norms.l1 + Dyadic(1, 0)).to_json()},  # max_abs > l1
        {**good, "fro_sq": Dyadic(0, 0).to_json()},  # max_abs**2 > fro_sq
        {**good, "l1": Dyadic(0, 0).to_json()},
    ]
    for bad in tampered:
        with pytest.raises(CanonicalFormError):
            ExactNorms.from_json(bad)
    with pytest.raises(CompressionError, match="from_norms"):
        ExactNorms(norms.fro_sq, norms.max_abs, norms.l1, norms.linf, Dyadic(1, -2000), "schur")


_MATMUL_MEMORY_PROBE = textwrap.dedent(
    """
    import sys, torch
    from arah import _exact

    def hwm_mb():
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        raise SystemExit("no VmHWM")

    n = int(sys.argv[1])
    u = torch.randn(n, n).half()
    v = torch.randn(n, n).half()
    _exact.matmul_exact(u[:2, :2], v[:2, :2])  # warm up
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    base = hwm_mb()
    hi, lo = _exact.matmul_exact(u, v)
    outputs = 2 * n * n * 8 / 2**20
    print(f"{hwm_mb() - base - outputs:.0f}")
    """
)


def test_matmul_memory_is_bounded() -> None:
    n = 2048
    out = subprocess.run(
        [sys.executable, "-c", _MATMUL_MEMORY_PROBE, str(n)],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert out.returncode == 0, out.stderr
    extra = float(out.stdout)
    # the inputs are 8 MiB each; int64 limbs of both factors alone would be 128 MiB
    assert extra < 250, f"matmul_exact used {extra} MiB of scratch beyond its outputs"


def test_dgemm_probe_uses_the_production_tile() -> None:
    tile = _exact.MATMUL_TILE
    inner = min(_exact.MATMUL_INNER_CHUNK, (1 << 19) // tile)
    assert (tile, inner, tile) == _fpenv.DGEMM_PROBE_TILE
    a, b, want = _fpenv._dgemm_cases()[-1]
    assert (a.shape[0], a.shape[1], b.shape[1]) == _fpenv.DGEMM_PROBE_TILE
    assert want.abs().max() >= 2.0**52  # entries need all 53 bits
    assert bool((want.remainder(2) != 0).any())


def test_size_gated_emulation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real = _fpenv._raw_dgemm

    def gated(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.shape[0] * b.shape[1] >= 512 * 512:  # emulate only at large shapes
            hi = (a @ b).to(torch.float32).to(torch.float64)
            return hi
        return real(a, b)

    monkeypatch.setattr(_fpenv, "_DGEMM_OK", set())
    monkeypatch.setattr(_fpenv, "_raw_dgemm", gated)
    with pytest.raises(UnsupportedPlatformError) as e:
        _fpenv.check_dgemm("cpu")
    assert e.value.code == "fp.dgemm_not_ieee"
