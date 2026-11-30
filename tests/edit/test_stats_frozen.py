"""The ported :mod:`arah.edit.stats` against its frozen pre-port copy (float32 and narrower,
integers, bool, complex64: bit-identical) and against exact Fraction references (float64,
whose sums of squares the old code rounded once per square)."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.edit.frozen_stats import frozen_delta_stats

from arah import tensor_id
from arah.edit.stats import DeltaStats, delta_stats

NARROW = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.complex64,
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
_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _from_bits(bits: list[int], dtype: torch.dtype) -> torch.Tensor:
    size = torch.empty((), dtype=dtype).element_size()
    if dtype == torch.bool:
        return torch.tensor([b & 1 for b in bits], dtype=torch.uint8).view(torch.bool)
    lane = min(size, 8)
    width = 8 * lane
    lanes = size // lane
    flat = [(b >> (width * k)) & ((1 << width) - 1) for b in bits for k in range(lanes)]
    signed = [x - (1 << width) if lane > 1 and x >= 1 << (width - 1) else x for x in flat]
    return torch.tensor(signed, dtype=_INT_VIEW[lane]).view(dtype)


def _fields(s: DeltaStats) -> tuple[object, ...]:
    return (
        s.numel,
        s.changed,
        s.max_abs_delta,
        s.old_rms,
        s.nonfinite_old,
        s.nonfinite_new,
        s.nonfinite_introduced,
        s.changed_finite,
    )


@st.composite
def _pairs(draw: st.DrawFn, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    size = torch.empty((), dtype=dtype).element_size()
    width = 8 * size
    n = draw(st.integers(0, 40))
    # random bit patterns (NaN, inf, subnormals and extremes included), plus small edits
    pattern = st.one_of(
        st.integers(0, (1 << width) - 1),
        st.sampled_from([0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 1)) - 1]),
    )
    old = draw(st.lists(pattern, min_size=n, max_size=n))
    edits = draw(st.lists(st.one_of(st.none(), pattern), min_size=n, max_size=n))
    new = [o if e is None else e for o, e in zip(old, edits, strict=True)]
    return _from_bits(old, dtype), _from_bits(new, dtype)


@settings(max_examples=60, deadline=None)
@given(st.data(), st.sampled_from(NARROW))
def test_narrow_stats_equal_frozen_copy(data: st.DataObject, dtype: torch.dtype) -> None:
    old, new = data.draw(_pairs(dtype))
    got = _fields(delta_stats(old, new))
    want = frozen_delta_stats(old, new)
    assert got == want, (dtype, old, new)


def test_narrow_stats_equal_frozen_copy_on_large_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(21)
    cases = []
    for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.complex64):
        old = (torch.randn(3001, generator=g) * 2.0 ** torch.randint(-60, 60, (3001,))).to(dtype)
        new = old.clone()
        new[::5] = new[::5] * 1.5
        new[7] = float("inf")
        old[9] = float("nan")
        cases.append((old, new))
    ints = torch.randint(-(2**63), 2**63 - 1, (3001,), generator=g, dtype=torch.int64)
    cases.append((ints, ints.flip(0)))
    for old, new in cases:
        assert _fields(delta_stats(old, new)) == frozen_delta_stats(old, new), old.dtype
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 96)
    for old, new in cases:
        assert _fields(delta_stats(old, new)) == frozen_delta_stats(old, new), old.dtype


def _sqrt_fraction(q: Fraction) -> float:
    """Correctly rounded square root of a non-negative Fraction (see test_stats.py)."""
    import decimal

    if q <= Fraction(1, 2**2150):  # sqrt(q) <= 2**-1075: ties to even round it to 0
        return 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = 200
        root = (decimal.Decimal(q.numerator) / decimal.Decimal(q.denominator)).sqrt()
    x = float(root)
    for c in (math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)):
        if c <= 0:
            continue
        lo = (Fraction(math.nextafter(c, 0.0)) + Fraction(c)) / 2
        hi = (Fraction(c) + Fraction(math.nextafter(c, math.inf))) / 2
        even = math.frexp(c)[0] * 2**53 % 2 == 0 if c >= 2.0**-1022 else (c / 2.0**-1074) % 2 == 0
        if lo * lo < q < hi * hi or (q in (lo * lo, hi * hi) and even):
            return c
    raise AssertionError(f"no correctly rounded root found near {x!r}")


@settings(max_examples=60, deadline=None)
@given(st.data(), st.sampled_from([torch.float64, torch.complex128]))
def test_wide_stats_equal_fraction_reference(data: st.DataObject, dtype: torch.dtype) -> None:
    old, new = data.draw(_pairs(dtype))
    s = delta_stats(old, new)
    frozen = frozen_delta_stats(old, new)
    # everything but old_rms was already exact; old_rms is now exact too
    assert _fields(s)[:3] + _fields(s)[4:] == frozen[:3] + frozen[4:]
    vals = old.reshape(-1).tolist()
    parts = [(v.real, v.imag) if dtype.is_complex else (v,) for v in vals]
    finite = [p for p in parts if all(math.isfinite(x) for x in p)]
    if finite:
        ms = sum((Fraction(x) ** 2 for p in finite for x in p), Fraction(0)) / len(finite)
        assert s.old_rms == _sqrt_fraction(ms)
    else:
        assert s.old_rms == 0.0


def test_delta_stats_twosum_intermediate_overflow() -> None:
    """Near +-F64_MAX where Knuth TwoSum's intermediate bv = hi - a overflows while hi is
    finite, delta_stats stays exact for both real float64 and complex128."""
    fmax = 1.7976931348623157e308
    u = 2.0**970
    a = torch.tensor([-3.0 * u, 1.0], dtype=torch.float64)
    b = torch.tensor([-fmax, 0.0], dtype=torch.float64)
    for old, new in ((b, a), (a, b), (-b, -a), (-a, -b)):
        s = delta_stats(old, new)
        want = frozen_delta_stats(old, new)
        assert s.max_abs_delta == want[2]
    ca = torch.tensor([complex(1.0, 0.0), complex(-3.0 * u, 0.0)], dtype=torch.complex128)
    cb = torch.tensor([complex(0.0, 0.0), complex(-fmax, 0.0)], dtype=torch.complex128)
    exact_delta = _sqrt_fraction((Fraction(-3.0 * u) - Fraction(-fmax)) ** 2)
    for old, new in ((cb, ca), (ca, cb)):
        s = delta_stats(old, new)
        assert s.max_abs_delta == exact_delta
