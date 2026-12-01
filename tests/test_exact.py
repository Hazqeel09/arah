"""Exact dyadic arithmetic: every result is checked against fractions.Fraction."""

from __future__ import annotations

import math
import struct
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from arah import _exact
from arah._exact import (
    Dyadic,
    ExactNorms,
    exact_abs_sums,
    exact_diff,
    exact_diff_norms,
    exact_sum,
    exact_sum_sq,
    matmul_exact,
)
from arah.errors import (
    ArahError,
    BudgetError,
    CanonicalFormError,
    CertificateError,
    CompressionError,
    DonorDigestError,
    DonorError,
    ForwardBudgetError,
    ResidentBudgetError,
    RoleError,
    UnsafeFormatError,
    UnsupportedPlatformError,
)

F64_MAX = 1.7976931348623157e308
TINY = 5e-324
SPECIALS = [0.0, -0.0, TINY, -TINY, 2.0**-1022, -(2.0**-1022), 2.0**-1022 - TINY, F64_MAX]
SPECIALS += [-F64_MAX, 1.0, -1.0, 2.0**1023, 2.0**-1074 * 3]

# --------------------------------------------------------------------------------------
# Oracles and strategies


def _bits_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


# Float formats as (exponent bits, mantissa bits, bias, kind); kind "ieee" has inf/NaN at
# the top exponent, "fn" only NaN at all-ones, "fnuz" only NaN at 0x80 (no -0).
FORMATS: dict[torch.dtype, tuple[int, int, int, str]] = {
    torch.float64: (11, 52, 1023, "ieee"),
    torch.float32: (8, 23, 127, "ieee"),
    torch.float16: (5, 10, 15, "ieee"),
    torch.bfloat16: (8, 7, 127, "ieee"),
    torch.float8_e5m2: (5, 2, 15, "ieee"),
    torch.float8_e4m3fn: (4, 3, 7, "fn"),
    torch.float8_e5m2fnuz: (5, 2, 16, "fnuz"),
    torch.float8_e4m3fnuz: (4, 3, 8, "fnuz"),
}
INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def decode(bits: int, dtype: torch.dtype) -> Fraction | None:
    """Independent pure-Python decoder: the exact value of a bit pattern, None if not finite."""
    eb, mb, bias, kind = FORMATS[dtype]
    width = 1 + eb + mb
    bits &= (1 << width) - 1
    sign, e, m = bits >> (width - 1), (bits >> mb) & ((1 << eb) - 1), bits & ((1 << mb) - 1)
    top = (1 << eb) - 1
    if kind == "ieee" and e == top:
        return None
    if kind == "fn" and e == top and m == (1 << mb) - 1:
        return None
    if kind == "fnuz" and bits == 1 << (width - 1):
        return None
    mag = (
        Fraction(m, 1 << mb) * Fraction(2) ** (1 - bias)
        if e == 0
        else ((1 + Fraction(m, 1 << mb)) * Fraction(2) ** (e - bias))
    )
    return -mag if sign else mag


def tensor_from_bits(bits: list[int], dtype: torch.dtype) -> torch.Tensor:
    size = torch.empty((), dtype=dtype).element_size()
    width = 8 * size
    signed = [b - (1 << width) if size > 1 and b >= 1 << (width - 1) else b for b in bits]
    return torch.tensor(signed, dtype=INT_VIEW[size]).view(dtype)


def finite_bits(dtype: torch.dtype) -> st.SearchStrategy[int]:
    width = 8 * torch.empty((), dtype=dtype).element_size()
    return st.integers(0, (1 << width) - 1).filter(lambda b: decode(b, dtype) is not None)


f64_values = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False),
    st.sampled_from(SPECIALS),
    st.integers(0, (1 << 64) - 1).map(_bits_f64).filter(math.isfinite),
    st.integers(0, (1 << 52) - 1).map(_bits_f64),  # subnormals
)


def frac_sum(values: list[float]) -> Fraction:
    return sum(map(Fraction, values), Fraction(0))


def random_f64(seed: int, n: int) -> torch.Tensor:
    """n finite float64 with uniformly random bit patterns (exponents span the full range)."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2**63, size=n, dtype=np.int64)
    bits |= rng.integers(0, 2, size=n, dtype=np.int64) << 63
    t = torch.from_numpy(bits).view(torch.float64)
    return torch.where(t.isfinite(), t, torch.zeros_like(t))


@pytest.fixture
def tiny_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 7)
    monkeypatch.setattr(_exact, "GROUP_LIMIT", 3)
    monkeypatch.setattr(_exact, "_MAX_TERMS", 5)


# --------------------------------------------------------------------------------------
# Dyadic


@given(st.integers(-(2**300), 2**300), st.integers(-1300, 1300))
def test_dyadic_is_normalized_and_exact(num: int, exp2: int) -> None:
    d = Dyadic(num, exp2)
    assert d.to_fraction() == Fraction(num) * Fraction(2) ** exp2
    assert (d.num % 2 == 1) or (d.num == 0 and d.exp2 == 0)
    assert Dyadic.from_json(d.to_json()) == d


def test_dyadic_construction_types() -> None:
    assert Dyadic(4, 0) == Dyadic(1, 2)
    assert Dyadic(0, 9) == Dyadic(0, 0)
    assert Dyadic(np.int64(6), np.int32(1)) == Dyadic(3, 2)
    assert type(Dyadic(np.int64(6), 1).num) is int
    for bad in [(True, 0), (1, False), (1.0, 0), (1, "2")]:
        with pytest.raises(CompressionError):
            Dyadic(*bad)  # type: ignore[arg-type]


@given(f64_values)
def test_dyadic_from_float_round_trips(x: float) -> None:
    d = Dyadic.from_float(x)
    assert d.to_fraction() == Fraction(x)
    assert d.round_nearest() == x
    assert d.round_up() == x
    assert d.round_down() == x


def test_dyadic_from_float_refuses_nonfinite() -> None:
    for x in (math.nan, math.inf, -math.inf):
        with pytest.raises(CompressionError) as e:
            Dyadic.from_float(x)
        assert e.value.code == "compress.nonfinite"


dyadics = st.builds(Dyadic, st.integers(-(2**200), 2**200), st.integers(-1400, 1100))


def _float_or_none(f: Fraction) -> float | None:
    try:
        return float(f)  # Python rounds int / int correctly (ties to even)
    except OverflowError:
        return None


@given(dyadics)
def test_round_nearest_matches_fraction(d: Dyadic) -> None:
    exact = d.to_fraction()
    expected = _float_or_none(exact)
    got = d.round_nearest()
    if expected is None:  # IEEE: beyond the finite range rounds to a signed infinity
        assert got == (math.inf if exact > 0 else -math.inf)
        assert d.round("nearest") == got
    else:
        assert got == expected
        assert math.copysign(1.0, got) == math.copysign(1.0, expected)


@given(dyadics)
def test_round_up_never_below(d: Dyadic) -> None:
    exact = d.to_fraction()
    up = d.round_up()
    if math.isinf(up):
        assert up > 0
        assert exact > Fraction(F64_MAX)
        assert d.round_up_overflows
        return
    assert not d.round_up_overflows
    assert Fraction(up) >= exact
    below = math.nextafter(up, -math.inf)
    assert math.isinf(below) or Fraction(below) < exact  # the smallest such float


@given(dyadics)
def test_round_down_never_above(d: Dyadic) -> None:
    exact = d.to_fraction()
    if exact < -Fraction(F64_MAX):
        assert d.round_down() == -math.inf
        return
    down = d.round_down()
    assert Fraction(down) <= exact
    above = math.nextafter(down, math.inf)
    assert math.isinf(above) or Fraction(above) > exact


def test_rounding_edges() -> None:
    half_tiny = Dyadic(1, -1075)
    assert half_tiny.round_nearest() == 0.0  # tie to even (0)
    assert Dyadic(3, -1076).round_nearest() == TINY
    assert half_tiny.round_up() == TINY
    assert half_tiny.round_down() == 0.0
    assert (-half_tiny).round_nearest() == 0.0
    assert math.copysign(1.0, (-half_tiny).round_nearest()) == -1.0
    assert (-half_tiny).round_down() == -TINY
    assert Dyadic(1, 1024).round_up() == math.inf
    assert Dyadic(1, 1024).round_down() == F64_MAX
    assert Dyadic(-1, 1024).round_up() == -F64_MAX
    assert Dyadic(-1, 1024).round_down() == -math.inf
    assert Dyadic(1, 1024).round_nearest() == math.inf
    assert Dyadic(-1, 1024).round_nearest() == -math.inf
    assert Dyadic(1, 1024).round_up_overflows
    # just below the overflow threshold fmax + ulp/2 rounds to fmax; the tie overflows
    assert (Dyadic.from_float(F64_MAX) + Dyadic(1, 970) - Dyadic(1, 0)).round_nearest() == F64_MAX
    assert (Dyadic.from_float(F64_MAX) + Dyadic(1, 970)).round_nearest() == math.inf
    big = Dyadic(1, _exact.DYADIC_MAX_EXP2)
    assert big.round_up() == math.inf
    assert big.round_down() == F64_MAX
    assert Dyadic(1, -_exact.DYADIC_MAX_EXP2).round_up() == TINY
    with pytest.raises(CompressionError):
        Dyadic(1, 0).round("sideways")  # type: ignore[arg-type]


@given(dyadics, dyadics)
def test_dyadic_arithmetic_and_order(a: Dyadic, b: Dyadic) -> None:
    fa, fb = a.to_fraction(), b.to_fraction()
    assert (a + b).to_fraction() == fa + fb
    assert (a - b).to_fraction() == fa - fb
    assert (a * b).to_fraction() == fa * fb
    assert (-a).to_fraction() == -fa
    assert abs(a).to_fraction() == abs(fa)
    assert (a < b) == (fa < fb)
    assert (a <= b) == (fa <= fb)
    assert (a > b) == (fa > fb)
    assert (a == b) == (fa == fb)
    assert a.as_integer_ratio() == (fa.numerator, fa.denominator)


@given(dyadics, dyadics)
def test_ratio_matches_fraction(a: Dyadic, b: Dyadic) -> None:
    if b.is_zero():
        with pytest.raises(CompressionError) as e:
            a.ratio(b)
        assert e.value.code == "compress.zero_division"
        return
    q = a.to_fraction() / b.to_fraction()
    expected = _float_or_none(q)
    nearest, up = a.ratio(b)
    if expected is None:  # IEEE: the quotient overflows to a signed infinity
        assert nearest == (math.inf if q > 0 else -math.inf)
        assert up == (math.inf if q > 0 else -F64_MAX)
        return
    assert nearest == expected
    assert math.isinf(up) or Fraction(up) >= q
    assert math.isinf(up) or up == nearest or math.nextafter(up, -math.inf) == nearest


def test_ratio_non_dyadic_refused() -> None:
    with pytest.raises(CompressionError):
        Dyadic(1, 0).ratio(1)  # type: ignore[arg-type]


def test_dyadic_json_strict() -> None:
    good = {"num": "0x3", "exp2": -2}
    assert Dyadic.from_json(good) == Dyadic(3, -2)
    assert Dyadic(-5, 7).to_json() == {"num": "-0x5", "exp2": 7}
    assert Dyadic.from_json({"num": "0x0", "exp2": 0}) == Dyadic(0, 0)
    bad: list[object] = [
        {"num": "0x3", "exp2": -2, "extra": 1},
        {"num": "0x3"},
        {"num": "0x3", "exp2": True},
        {"num": "0x3", "exp2": 1.0},
        {"num": 3, "exp2": 0},
        {"num": "0X3", "exp2": 0},
        {"num": "0x03", "exp2": 0},
        {"num": "0xA", "exp2": 0},
        {"num": " 0x3", "exp2": 0},
        {"num": "3", "exp2": 0},
        {"num": "0x1_1", "exp2": 0},
        {"num": "+0x3", "exp2": 0},
        {"num": "-0x0", "exp2": 0},
        {"num": "zz", "exp2": 0},
        {"num": "0x2", "exp2": 0},  # not normalized
        {"num": "0x0", "exp2": 1},  # not normalized
        {"num": "0x1", "exp2": _exact.DYADIC_MAX_EXP2 + 1},
        {"num": "0x" + "f" * (_exact.DYADIC_MAX_BITS // 4 + 1), "exp2": 0},
        ["0x3", 0],
        None,
    ]
    for d in bad:
        with pytest.raises(CanonicalFormError):
            Dyadic.from_json(d)


# --------------------------------------------------------------------------------------
# Exact sums


@settings(max_examples=150, deadline=None)
@given(st.lists(f64_values, max_size=300))
def test_exact_sum_matches_fraction(values: list[float]) -> None:
    t = torch.tensor(values, dtype=torch.float64)
    assert exact_sum(t).to_fraction() == frac_sum(values)


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(0, 5000))
def test_exact_sum_matches_fraction_long(seed: int, n: int) -> None:
    t = random_f64(seed, n)
    values = t.tolist()
    assert exact_sum(t).to_fraction() == frac_sum(values)
    assert exact_sum_sq(t).to_fraction() == sum((Fraction(v) ** 2 for v in values), Fraction(0))


@settings(max_examples=150, deadline=None)
@given(st.lists(f64_values, max_size=300))
def test_exact_sum_sq_matches_fraction(values: list[float]) -> None:
    t = torch.tensor(values, dtype=torch.float64)
    expected = sum((Fraction(v) ** 2 for v in values), Fraction(0))
    assert exact_sum_sq(t).to_fraction() == expected


def test_exact_sum_cancellation_and_shapes() -> None:
    t = torch.tensor([F64_MAX, F64_MAX, -F64_MAX, TINY, -F64_MAX, -0.0], dtype=torch.float64)
    assert exact_sum(t) == Dyadic(1, -1074)
    assert exact_sum(torch.zeros(0, dtype=torch.float64)) == Dyadic(0, 0)
    assert exact_sum(torch.tensor(2.5, dtype=torch.float64)) == Dyadic(5, -1)
    m = torch.arange(12, dtype=torch.float64).reshape(3, 4).t()  # non-contiguous
    assert exact_sum(m) == Dyadic(66, 0)


def test_exact_sum_near_int64_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2**24 copies of an all-ones significand aligned at shift 17: every bucket nears 2**59
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 1 << 24)
    x = _bits_f64((1 << 63) | ((17 + 1 + 18 * 40) << 52) | ((1 << 52) - 1))
    t = torch.full((1 << 24,), x, dtype=torch.float64)
    assert exact_sum(t).to_fraction() == (1 << 24) * Fraction(x)
    assert exact_sum_sq(t).to_fraction() == (1 << 24) * Fraction(x) ** 2


def _abs_sums_oracle(rows: list[list[float]], ncols: int, dim: int) -> list[Fraction]:
    if dim == 1:
        return [sum((abs(Fraction(v)) for v in r), Fraction(0)) for r in rows]
    return [sum((abs(Fraction(r[c])) for r in rows), Fraction(0)) for c in range(ncols)]


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(0, 9), st.integers(0, 9), st.booleans())
def test_abs_sums_rows_cols(seed: int, rows: int, cols: int, tiny: bool) -> None:
    t = random_f64(seed, rows * cols).reshape(rows, cols)
    values = t.tolist()
    with pytest.MonkeyPatch.context() as mp:
        if tiny:
            mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 4)
            mp.setattr(_exact, "GROUP_LIMIT", 2)
        for dim in (0, 1):
            got = [d.to_fraction() for d in exact_abs_sums(t, dim)]
            assert got == _abs_sums_oracle(values, cols, dim)


def test_abs_sums_input_checks() -> None:
    t = torch.ones(2, 2, dtype=torch.float64)
    for bad_dim in (2, -1, True):
        with pytest.raises(CompressionError):
            exact_abs_sums(t, bad_dim)
    with pytest.raises(CompressionError):
        exact_abs_sums(torch.ones(2, dtype=torch.float64), 0)


def test_chunking_invariant(tiny_chunks: None) -> None:
    t = random_f64(7, 211).reshape(211)
    m = random_f64(8, 120).reshape(12, 10)
    ref = random_f64(9, 120).reshape(12, 10)
    small = (exact_sum(t), exact_sum_sq(t), exact_abs_sums(m, 0), exact_abs_sums(m, 1))
    small_norms = exact_diff_norms(ref, m)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 1 << 22)
        mp.setattr(_exact, "GROUP_LIMIT", 1 << 16)
        mp.setattr(_exact, "_MAX_TERMS", 1 << 26)
        big = (exact_sum(t), exact_sum_sq(t), exact_abs_sums(m, 0), exact_abs_sums(m, 1))
        big_norms = exact_diff_norms(ref, m)
    assert small == big
    assert small_norms == big_norms
    assert small[0].to_fraction() == frac_sum(t.tolist())


def test_chunk_size_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_exact, "EXACT_CHUNK_ELEMENTS", (1 << 24) + 1)
    with pytest.raises(CompressionError, match="EXACT_CHUNK_ELEMENTS"):
        exact_sum(torch.ones(3, dtype=torch.float64))


# --------------------------------------------------------------------------------------
# Non-finite values and input checks


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_refused_everywhere(bad: float) -> None:
    t = torch.tensor([[1.0, 2.0], [3.0, bad]], dtype=torch.float64)
    ok = torch.ones(2, 2, dtype=torch.float64)
    calls = [
        lambda: exact_sum(t),
        lambda: exact_sum_sq(t),
        lambda: exact_abs_sums(t, 0),
        lambda: exact_abs_sums(t, 1),
        lambda: exact_diff(t, ok),
        lambda: exact_diff(ok, t),
        lambda: exact_diff_norms(t, ok),
        lambda: exact_diff_norms(ok, t.float()),
        lambda: matmul_exact(t.half(), ok.half()),
        lambda: matmul_exact(ok.half(), t.half()),
    ]
    for call in calls:
        with pytest.raises(CompressionError) as e:
            call()
        assert e.value.code == "compress.nonfinite"
        assert "(1, 1)" in str(e.value)


def test_difference_overflow_refused() -> None:
    a = torch.tensor([F64_MAX], dtype=torch.float64)
    with pytest.raises(CompressionError) as e:
        exact_diff(a, -a)
    assert e.value.code == "compress.overflow"
    with pytest.raises(CompressionError):
        exact_diff_norms(-a, a)


def test_input_checks() -> None:
    with pytest.raises(CompressionError):
        exact_sum(torch.ones(2, dtype=torch.complex64))
    with pytest.raises(CompressionError):
        exact_sum([1.0])  # type: ignore[arg-type]
    with pytest.raises(CompressionError):
        exact_diff(torch.ones(2), torch.ones(3))
    with pytest.raises(CompressionError):
        exact_diff(torch.ones(2, dtype=torch.int64), torch.ones(2, dtype=torch.int64))
    with pytest.raises(CompressionError):
        exact_diff(torch.ones(2, dtype=torch.complex64), torch.ones(2, dtype=torch.complex64))
    with pytest.raises(CompressionError):
        exact_sum(torch.ones(2, dtype=torch.float64).to_sparse())
    with pytest.raises(CompressionError):
        exact_sum(torch.ones(2, dtype=torch.float64, device="meta"))


def test_flush_to_zero_refused_for_float_paths() -> None:
    t = torch.tensor([TINY, 1.0], dtype=torch.float64)
    want = Fraction(TINY) + 1  # Python float arithmetic flushes too: compute first
    want_mm = Fraction(1, 2**48) + 1
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        # bit-level reductions never use float arithmetic: still exact under FTZ
        assert exact_sum(t).to_fraction() == want
        with pytest.raises(UnsupportedPlatformError):
            exact_diff(t, t)
        # matmul works on integers only (no subnormal ever arises): exact under FTZ too
        u = torch.tensor([[2.0**-24, 1.0]], dtype=torch.float16)
        hi, lo = matmul_exact(u, u.t().contiguous())
        assert Fraction(float(hi)) + Fraction(float(lo)) == want_mm
    finally:
        torch.set_flush_denormal(False)


# --------------------------------------------------------------------------------------
# Exact differences and norms, over every supported float dtype


@settings(max_examples=40, deadline=None)
@given(st.data(), st.sampled_from(list(FORMATS)), st.integers(0, 40))
def test_exact_diff_is_exact(data: st.DataObject, dtype: torch.dtype, n: int) -> None:
    a_bits = data.draw(st.lists(finite_bits(dtype), min_size=n, max_size=n))
    b_vals = data.draw(st.lists(f64_values, min_size=n, max_size=n))
    a = tensor_from_bits(a_bits, dtype)
    b = torch.tensor(b_vals, dtype=torch.float64)
    a_exact = [decode(x, dtype) for x in a_bits]
    assert [Fraction(v) for v in a.double().tolist()] == a_exact  # torch upcast is exact
    if dtype == torch.float64 and any(
        _float_or_none(x - Fraction(y)) is None  # rounds beyond the largest float64
        for x, y in zip(a_exact, b_vals, strict=True)
        if x is not None
    ):
        with pytest.raises(CompressionError):
            exact_diff(a, b)
        return
    hi, lo = exact_diff(a, b)
    for h, low, x, y in zip(hi.tolist(), lo.tolist(), a_exact, b_vals, strict=True):
        assert x is not None
        assert Fraction(h) + Fraction(low) == x - Fraction(y)
        assert h == float(x - Fraction(y))  # hi is the nearest float64


def _norms_oracle(ref: list[Fraction], approx: list[Fraction], shape: tuple[int, ...]) -> dict:
    rows, cols = _exact._matrix_shape(shape)
    d = [a - r for a, r in zip(approx, ref, strict=True)]
    mat = [d[i * cols : (i + 1) * cols] for i in range(rows)]
    row_sums = [sum((abs(x) for x in row), Fraction(0)) for row in mat]
    col_sums = [sum((abs(mat[i][j]) for i in range(rows)), Fraction(0)) for j in range(cols)]
    return {
        "fro_sq": sum((x * x for x in d), Fraction(0)),
        "max_abs": max((abs(x) for x in d), default=Fraction(0)),
        "linf": max(row_sums, default=Fraction(0)),
        "l1": max(col_sums, default=Fraction(0)),
    }


def _check_norms(got: ExactNorms, want: dict) -> None:
    for key, value in want.items():
        assert getattr(got, key).to_fraction() == value, key
    schur, frob = want["l1"] * want["linf"], want["fro_sq"]
    bound = min(schur, frob)
    su = got.spectral_upper.to_fraction()
    assert su * su >= bound
    assert su * su <= bound * (1 + Fraction(1, 2**59))
    assert got.spectral_bound == ("schur" if schur < frob else "frobenius") or schur == frob


SHAPES = [(), (0,), (5,), (1, 6), (6, 1), (3, 4), (2, 3, 2), (4, 0), (0, 3)]


@settings(max_examples=80, deadline=None)
@given(
    st.data(),
    st.sampled_from(list(FORMATS)),
    st.sampled_from(list(FORMATS)),
    st.sampled_from(SHAPES),
    st.booleans(),
)
def test_exact_diff_norms_vs_fraction(
    data: st.DataObject,
    ref_dtype: torch.dtype,
    approx_dtype: torch.dtype,
    shape: tuple[int, ...],
    tiny: bool,
) -> None:
    n = math.prod(shape)
    r_bits = data.draw(st.lists(finite_bits(ref_dtype), min_size=n, max_size=n))
    a_bits = data.draw(st.lists(finite_bits(approx_dtype), min_size=n, max_size=n))
    ref = tensor_from_bits(r_bits, ref_dtype).reshape(shape)
    approx = tensor_from_bits(a_bits, approx_dtype).reshape(shape)
    r_exact = [decode(b, ref_dtype) for b in r_bits]
    a_exact = [decode(b, approx_dtype) for b in a_bits]
    diffs = [x - y for x, y in zip(a_exact, r_exact, strict=True)]  # type: ignore[operator]
    if any(_float_or_none(x) is None for x in diffs):
        with pytest.raises(CompressionError):
            exact_diff_norms(ref, approx)
        return
    with pytest.MonkeyPatch.context() as mp:
        if tiny:
            mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 3)
            mp.setattr(_exact, "GROUP_LIMIT", 2)
            mp.setattr(_exact, "_MAX_TERMS", 4)
        got = exact_diff_norms(ref, approx)
    _check_norms(got, _norms_oracle(r_exact, a_exact, shape))  # type: ignore[arg-type]
    assert ExactNorms.from_json(got.to_json()) == got


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**32 - 1), st.sampled_from([(7, 5), (40,), (3, 2, 4)]), st.booleans())
def test_exact_diff_norms_wide_f64(seed: int, shape: tuple[int, ...], tiny: bool) -> None:
    # random full-range float64 pairs, halved so differences cannot overflow: lo != 0 often
    n = math.prod(shape)
    ref = (random_f64(seed, n) * 0.5).reshape(shape)
    approx = (random_f64(seed + 1, n) * 0.5).reshape(shape)
    approx[..., 0] = ref[..., 0] + 2.0**-1070  # tiny gaps
    with pytest.MonkeyPatch.context() as mp:
        if tiny:
            mp.setattr(_exact, "EXACT_CHUNK_ELEMENTS", 3)
            mp.setattr(_exact, "GROUP_LIMIT", 2)
        got = exact_diff_norms(ref, approx)
    want = _norms_oracle(
        [Fraction(v) for v in ref.reshape(-1).tolist()],
        [Fraction(v) for v in approx.reshape(-1).tolist()],
        shape,
    )
    _check_norms(got, want)


# torch.linalg.matrix_norm(ord=2) in float64 returns the largest singular value computed by
# a backward-stable SVD: sigma_hat = sigma (1 + delta) with |delta| far below 1e-10 for these
# sizes (a small multiple of n * 2**-53). An exact upper bound B >= sigma therefore satisfies
# B (1 + 1e-10) >= sigma (1 + 1e-10) >= sigma_hat. The margin only ever enlarges the bound
# side, so a test failure still proves B < sigma_hat / (1 + 1e-10) <= sigma: a wrong bound.
SVD_MARGIN = 1 + 1e-10


def test_spectral_upper_bounds_true_norm() -> None:
    gen = torch.Generator().manual_seed(1234)
    won = {"schur": 0, "frobenius": 0}
    for i in range(200):
        rows, cols = (
            int(torch.randint(1, 12, (1,), generator=gen)),
            int(torch.randint(1, 12, (1,), generator=gen)),
        )
        ref = torch.randn(rows, cols, generator=gen)
        approx = (ref + 0.01 * torch.randn(rows, cols, generator=gen)).to(
            torch.bfloat16 if i % 2 else torch.float16
        )
        norms = exact_diff_norms(ref, approx)
        delta = approx.double() - ref.double()  # exact: the operands' exponents are close
        true = torch.linalg.matrix_norm(delta, ord=2).item()
        assert norms.spectral_upper.round_up() * SVD_MARGIN >= true
        won[norms.spectral_bound] += 1
        assert norms.fro_sq.round_nearest() == pytest.approx(float((delta**2).sum()), rel=1e-12)
    assert won["frobenius"] > 0  # random quantization error: Frobenius is usually tighter
    # tight cases: a single nonzero (both bounds exact) and an all-equal matrix (Schur exact)
    one = torch.zeros(4, 5, dtype=torch.float64)
    one[2, 3] = 0.75
    n = exact_diff_norms(torch.zeros_like(one), one)
    assert n.spectral_upper == Fraction(3, 4)
    assert n.spectral_bound == "frobenius"
    flat = torch.full((3, 4), 0.5, dtype=torch.float64)
    n = exact_diff_norms(torch.zeros_like(flat), flat)
    true = torch.linalg.matrix_norm(flat, ord=2).item()
    assert n.spectral_upper.round_up() * SVD_MARGIN >= true
    su2 = n.spectral_upper.to_fraction() ** 2  # both bounds are sqrt(3), the true norm
    assert 3 <= su2 <= 3 * (1 + Fraction(1, 2**59))


def test_exact_norms_validation() -> None:
    z = Dyadic(0, 0)
    with pytest.raises(CompressionError):
        ExactNorms(Dyadic(-1, 0), z, z, z, z, "schur")
    with pytest.raises(CompressionError):
        ExactNorms(z, z, z, z, 0, "schur")  # type: ignore[arg-type]
    with pytest.raises(CompressionError):
        ExactNorms(z, z, z, z, z, "spectral")  # type: ignore[arg-type]
    good = ExactNorms(z, z, z, z, z, "frobenius").to_json()
    assert ExactNorms.from_json(good) == ExactNorms(z, z, z, z, z, "frobenius")
    for bad in [
        {**good, "x": good["l1"]},
        {k: v for k, v in good.items() if k != "l1"},
        {k: v for k, v in good.items() if k != "spectral_bound"},
        {**good, "spectral_bound": "svd"},
        {**good, "spectral_bound": 1},
    ]:
        with pytest.raises(CanonicalFormError):
            ExactNorms.from_json(bad)
    with pytest.raises(CanonicalFormError):
        ExactNorms.from_json({**good, "l1": {"num": "-0x1", "exp2": 0}})


# --------------------------------------------------------------------------------------
# Exact fp16 matmul


def _matmul_oracle(u: list[list[Fraction]], v: list[list[Fraction]]) -> list[list[Fraction]]:
    return [
        [sum((u[i][k] * v[k][j] for k in range(len(v))), Fraction(0)) for j in range(len(v[0]))]
        for i in range(len(u))
    ]


def _f16_matrix(bits: list[int], rows: int, cols: int) -> tuple[torch.Tensor, list[list[Fraction]]]:
    t = tensor_from_bits(bits, torch.float16).reshape(rows, cols)
    vals = [decode(b, torch.float16) for b in bits]
    return t, [vals[i * cols : (i + 1) * cols] for i in range(rows)]  # type: ignore[misc]


f16_interesting = st.one_of(
    finite_bits(torch.float16),
    st.sampled_from([0x7BFF, 0xFBFF, 0x0001, 0x8001, 0x03FF, 0x0400, 0x0000, 0x8000, 0x7BFE]),
)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(f16_interesting, min_size=15, max_size=15),
    st.lists(f16_interesting, min_size=12, max_size=12),
)
def test_matmul_exact_vs_fraction(u_bits: list[int], v_bits: list[int]) -> None:
    u, uf = _f16_matrix(u_bits, 5, 3)
    v, vf = _f16_matrix(v_bits, 3, 4)
    hi, lo = matmul_exact(u, v)
    want = _matmul_oracle(uf, vf)
    for i in range(5):
        for j in range(4):
            h, low = float(hi[i, j]), float(lo[i, j])
            assert Fraction(h) + Fraction(low) == want[i][j]
            assert h == float(want[i][j])


def test_matmul_exact_extremes() -> None:
    big = torch.full((2, 64), 65504.0, dtype=torch.float16)
    hi, lo = matmul_exact(big, -big.t())
    assert (hi == -64 * 65504.0**2).all()
    assert (lo == 0).all()
    sub = torch.tensor([[2.0**-24, 65504.0]], dtype=torch.float16)
    vec = torch.tensor([[65504.0], [2.0**-24]], dtype=torch.float16)
    hi, lo = matmul_exact(sub, vec)
    assert Fraction(float(hi)) + Fraction(float(lo)) == 2 * Fraction(65504) * Fraction(1, 2**24)
    hi, lo = matmul_exact(torch.ones(3, 0, dtype=torch.float16), torch.ones(0, 2).half())
    assert hi.shape == (3, 2)
    assert not hi.any()
    assert not lo.any()
    # a sum that needs more than 53 bits: lo carries the remainder
    u = torch.tensor([[2048.0, 2.0**-24]], dtype=torch.float16)
    v = torch.tensor([[2048.0], [2.0**-24]], dtype=torch.float16)
    hi, lo = matmul_exact(u, v)
    assert float(hi) == 2048.0**2
    assert float(lo) == 2.0**-48


def test_matmul_exact_input_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    h = torch.ones(2, 2, dtype=torch.float16)
    with pytest.raises(CompressionError):
        matmul_exact(h.float(), h)
    with pytest.raises(CompressionError):
        matmul_exact(h, torch.ones(3, 2, dtype=torch.float16))
    with pytest.raises(CompressionError):
        matmul_exact(h[0], h)
    monkeypatch.setattr(_exact, "MATMUL_MAX_INNER", 1)
    with pytest.raises(CompressionError, match="inner dimension"):
        matmul_exact(h, h)


# --------------------------------------------------------------------------------------
# Errors


def test_error_hierarchy() -> None:
    assert issubclass(ResidentBudgetError, BudgetError)
    assert issubclass(ResidentBudgetError, DonorError)
    assert issubclass(UnsafeFormatError, DonorError)
    assert issubclass(DonorDigestError, DonorError)
    assert issubclass(CertificateError, CompressionError)
    assert issubclass(ForwardBudgetError, BudgetError)
    for cls in (DonorError, CompressionError, RoleError):
        assert issubclass(cls, ArahError)
    codes = {
        DonorError: "donor.error",
        UnsafeFormatError: "donor.unsafe_format",
        DonorDigestError: "donor.digest",
        ResidentBudgetError: "donor.resident_budget",
        CompressionError: "compress.error",
        CertificateError: "compress.certificate",
        ForwardBudgetError: "budget.forward",
        RoleError: "role.error",
    }
    for cls, code in codes.items():
        assert cls("x").code == code
        assert cls("x", code="custom").code == "custom"
