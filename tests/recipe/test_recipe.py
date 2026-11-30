"""Tests for Recipe and Overlay: ordered overlays, blame, exact single-rounding materialize."""

from __future__ import annotations

import bisect
import dataclasses
import itertools
import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from arah import _fpenv
from arah._canonical import canonical_digest
from arah._nan import CANONICAL_NAN_BITS
from arah.errors import (
    ArahError,
    AuthoringError,
    RecipeError,
    RegionError,
    UnsupportedPlatformError,
)
from arah.recipe import (
    Add,
    Overlay,
    Recipe,
    eye,
    from_function,
    full,
    imported,
    literal,
    weight_function,
    zeros,
)
from arah.recipe._cast import cast_exact
from arah.region import Region, compress
from arah.tensor_id import TensorSpec, digest

from . import _funcs
from .strategies import import_resolver

F64 = torch.float64

NARROW_FLOATS = [torch.float16, torch.bfloat16] + [
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
]
FLOATS = [torch.float64, torch.float32, *NARROW_FLOATS]
_UINT = {1: torch.uint8, 2: torch.int16}


def ov(
    key: Any, shape: tuple[int, ...], c: Any, why: str = "edit", author: str = "test"
) -> Overlay:
    return Overlay(Region.parse(key, shape), c, why, author)


def rec(
    shape: tuple[int, ...], base: Any = None, dtype: torch.dtype = F64, overlays: Any = ()
) -> Recipe:
    return Recipe(
        TensorSpec(shape, dtype),
        zeros() if base is None else base,
        "base",
        "test",
        tuple(overlays),
    )


def one(value: float, dtype: torch.dtype) -> torch.Tensor:
    return rec((1,), full(value), dtype).materialize()


# --------------------------------------------------------------------------- authoring


def test_overlay_last_wins() -> None:
    s = (3, 3)
    r = rec(s, overlays=[ov((slice(0, 2), slice(0, 2)), s, full(1.0)), ov((1, 1), s, full(2.0))])
    out = r.materialize()
    expect = torch.zeros(3, 3, dtype=F64)
    expect[0:2, 0:2] = 1.0
    expect[1, 1] = 2.0
    assert torch.equal(out, expect)
    assert r.blame((1, 1)) == (1, r.overlays[1])
    assert r.blame((0, 1)) == (0, r.overlays[0])
    assert r.blame((2, 2)) is None
    assert r.blame((-2, -2)) == (1, r.overlays[1])


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_why_raises(bad: str) -> None:
    s = (2,)
    with pytest.raises(AuthoringError, match="why"):
        Recipe(TensorSpec(s, F64), zeros(), bad, "me")
    with pytest.raises(AuthoringError, match="author"):
        Recipe(TensorSpec(s, F64), zeros(), "why", bad)
    with pytest.raises(AuthoringError, match="why"):
        ov(0, s, full(1.0), why=bad)
    with pytest.raises(AuthoringError, match="author"):
        ov(0, s, full(1.0), author=bad)


def test_why_and_author_stored_verbatim_and_typed() -> None:
    r = Recipe(TensorSpec((1,), F64), zeros(), "  spaced why ", " a ")
    assert r.why == "  spaced why "
    assert r.author == " a "
    with pytest.raises(AuthoringError):
        Recipe(TensorSpec((1,), F64), zeros(), 3, "a")  # type: ignore[arg-type]
    with pytest.raises(AuthoringError):
        Overlay(Region.parse(0, (1,)), full(1.0), "w", None)  # type: ignore[arg-type]


def test_field_types_validated() -> None:
    with pytest.raises(RecipeError, match="TensorSpec"):
        Recipe((2,), zeros(), "w", "a")  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="Construction"):
        Recipe(TensorSpec((2,), F64), 1.0, "w", "a")  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="Overlay"):
        Recipe(TensorSpec((2,), F64), zeros(), "w", "a", ("x",))  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="Region"):
        Overlay((0,), full(1.0), "w", "a")  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="Construction"):
        Overlay(Region.parse(0, (1,)), 1.0, "w", "a")  # type: ignore[arg-type]
    r = Recipe(TensorSpec((2,), F64), zeros(), "w", "a", [ov(0, (2,), full(1.0))])  # type: ignore[arg-type]
    assert isinstance(r.overlays, tuple)


def test_overlay_shape_mismatch_fails_at_construction() -> None:
    s = (4, 4)
    with pytest.raises(RecipeError, match=r"overlay 0"):
        rec(s, overlays=[ov((slice(0, 2), slice(0, 2)), s, full(1.0, (3, 3)))])
    with pytest.raises(RecipeError, match=r"overlay 1"):
        rec(s, overlays=[ov(0, s, full(1.0)), ov((slice(0, 2), 0), s, eye(2))])
    # out-of-bounds region for this spec (region built against a bigger shape)
    with pytest.raises(RegionError, match=r"overlay 0"):
        rec((2, 2), overlays=[ov((3, 3), (5, 5), full(1.0))])
    # base shape must match the spec
    with pytest.raises(RecipeError):
        rec((3, 3), base=eye(2))


def test_complex_spec_rejected() -> None:
    with pytest.raises(RecipeError, match="complex"):
        rec((2,), dtype=torch.complex64)


def test_with_overlay_returns_new_recipe() -> None:
    r = rec((2,))
    o = ov(1, (2,), full(5.0))
    r2 = r.with_overlay(o)
    assert r.overlays == ()
    assert r2.overlays == (o,)
    assert torch.equal(r2.materialize(), torch.tensor([0.0, 5.0], dtype=F64))
    with pytest.raises(RecipeError, match="overlay 0"):
        r.with_overlay(ov(slice(0, 2), (2,), full(1.0, (3,))))
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.why = "x"  # type: ignore[misc]


def test_flags_and_portable() -> None:
    plain = rec((2, 2), base=eye(2))
    assert plain.flags == frozenset()
    assert plain.portable
    user = plain.with_overlay(ov(0, (2, 2), from_function(_funcs.constant, (1, 2), value=1.0)))
    assert user.flags == frozenset({"user_code"})
    assert not user.portable
    assert not rec((2,), base=from_function(_funcs.constant, (2,), value=1.0)).portable


def test_recipe_of_infers_shape_and_imported_dtype() -> None:
    t = torch.arange(6, dtype=torch.int32).reshape(2, 3)
    r = Recipe.of(imported(t, "blob:x"), why="w", author="a")
    assert r.spec == TensorSpec((2, 3), torch.int32)
    assert torch.equal(r.materialize(), t)
    r2 = Recipe.of(eye(3), why="w", author="a", dtype=torch.float32)
    assert r2.spec == TensorSpec((3, 3), torch.float32)
    assert Recipe.of(zeros(), why="w", author="a", dtype=F64, shape=(2,)).spec.shape == (2,)
    assert Recipe.of(eye(3), why="w", author="a").spec == TensorSpec((3, 3), torch.float32)
    with pytest.raises(RecipeError, match="shape"):
        Recipe.of(zeros(), why="w", author="a", dtype=F64)
    with pytest.raises(RecipeError):
        Recipe.of(eye(3), why="w", author="a", dtype=F64, shape=(2, 2))
    with pytest.raises(AuthoringError):
        Recipe.of(eye(3), why="", author="a", dtype=F64)


def test_equality_and_hash_follow_canonical_json() -> None:
    a = rec((2,), overlays=[ov(0, (2,), full(1.0))])
    b = rec((2,), overlays=[ov(0, (2,), full(1.0))])
    c = rec((2,), overlays=[ov(0, (2,), full(-0.0))])
    assert a == b
    assert hash(a) == hash(b)
    assert a != c
    assert a.overlays[0] == b.overlays[0]
    assert hash(a.overlays[0]) == hash(b.overlays[0])
    assert a != "x"
    assert {a, b} == {a}


# --------------------------------------------------------------------------- blame / shadowed


@st.composite
def regions(draw: Any, shape: tuple[int, ...]) -> Region:
    key: list[Any] = []
    for d in shape:
        if draw(st.booleans()):
            start = draw(st.none() | st.integers(-d - 1, d + 1))
            stop = draw(st.none() | st.integers(-d - 1, d + 1))
            step = draw(st.none() | st.integers(1, 3))
            key.append(slice(start, stop, step))
        else:
            key.append(draw(st.lists(st.integers(0, max(d - 1, 0)), unique=True)) if d else [])
    return Region.parse(tuple(key), shape)


@st.composite
def recipes_with_overlays(draw: Any) -> Recipe:
    shape = tuple(draw(st.lists(st.integers(0, 4), min_size=0, max_size=3)))
    n = draw(st.integers(0, 6))
    overlays = [
        Overlay(draw(regions(shape)), full(float(i + 1)), f"edit {i}", "test") for i in range(n)
    ]
    return rec(shape, overlays=overlays)


def _elements(region: Region, shape: tuple[int, ...]) -> set[tuple[int, ...]]:
    return {i for i in itertools.product(*(range(d) for d in shape)) if region.contains(i)}


@given(recipes_with_overlays())
@settings(max_examples=200, deadline=None)
def test_blame_matches_bruteforce(r: Recipe) -> None:
    shape = r.spec.shape
    out = r.materialize()
    for idx in itertools.product(*(range(d) for d in shape)):
        owners = [k for k, o in enumerate(r.overlays) if o.region.contains(idx)]
        got = r.blame(idx)
        if owners:
            assert got == (owners[-1], r.overlays[owners[-1]])
            assert got[1] is r.overlays[owners[-1]]
            assert out[idx].item() == float(owners[-1] + 1)
        else:
            assert got is None
            assert out[idx].item() == 0.0
        neg = tuple(i - d for i, d in zip(idx, shape, strict=True))
        assert r.blame(neg) == got
    sets = [_elements(o.region, shape) for o in r.overlays]
    pairs = [(i, j) for i, j in itertools.combinations(range(len(sets)), 2) if sets[i] & sets[j]]
    assert r.shadowed() == pairs
    dead = [i for i, s in enumerate(sets) if s <= set().union(*sets[i + 1 :])]
    assert r.shadowed_fully() == dead


def test_shadowed_reports_overlap() -> None:
    s = (4, 4)
    r = rec(
        s,
        overlays=[
            ov((slice(0, 2), slice(None)), s, full(1.0)),
            ov((slice(2, 4), slice(None)), s, full(2.0)),
            ov((1, 1), s, full(3.0)),
            ov((slice(0, 4), slice(0, 4)), s, full(4.0)),
        ],
    )
    assert r.shadowed() == [(0, 2), (0, 3), (1, 3), (2, 3)]
    assert r.shadowed_fully() == [0, 1, 2]
    assert rec(s).shadowed() == []
    assert rec(s).shadowed_fully() == []


def test_shadowed_fully_exact_on_huge_regions() -> None:
    n = 10**12
    s = (n, 7)
    base = [ov((slice(None), slice(None)), s, full(1.0))]
    thirds = [ov((slice(k, None, 3), slice(None)), s, full(2.0)) for k in range(3)]
    assert rec(s, overlays=base + thirds).shadowed_fully() == [0]
    gap = [ov((slice(k, None, 3), slice(None)), s, full(2.0)) for k in range(2)]
    assert rec(s, overlays=base + gap).shadowed_fully() == []
    # one missing element in the last row of a coprime-step cover
    cover = [
        ov((slice(0, n, 2), slice(None)), s, full(2.0)),
        ov((slice(1, n - 1, 2), slice(None)), s, full(2.0)),
    ]
    assert rec(s, overlays=base + cover).shadowed_fully() == []
    fix = ov(([n - 1], slice(None)), s, full(3.0))
    assert rec(s, overlays=[*base, *cover, fix]).shadowed_fully() == [0]
    # coprime steps 5 and 7 plus explicit leftovers
    m = 35
    s2 = (m,)
    leftovers = sorted(set(range(m)) - set(range(0, m, 5)) - set(range(0, m, 7)))
    r = rec(
        s2,
        overlays=[
            ov(slice(None), s2, full(1.0)),
            ov(slice(0, None, 5), s2, full(2.0)),
            ov(slice(0, None, 7), s2, full(2.0)),
            ov(leftovers, s2, full(2.0)),
        ],
    )
    assert r.shadowed_fully() == [0]


def test_empty_region_overlay_is_dead() -> None:
    s = (3,)
    r = rec(s, overlays=[ov([], s, full(1.0)), ov(0, s, full(2.0))])
    assert r.shadowed_fully() == [0]
    assert r.shadowed() == []


def test_blame_validates_index() -> None:
    r = rec((2, 3))
    for bad in [(2, 0), (0, 3), (-3, 0), (0,), (0, 0, 0)]:
        with pytest.raises(RegionError):
            r.blame(bad)
    with pytest.raises(RegionError):
        r.blame([0, 0])  # type: ignore[arg-type]
    with pytest.raises(RegionError):
        r.blame((True, 0))
    assert rec(()).blame(()) is None


# --------------------------------------------------------------------------- materialize


def test_materialize_deterministic_bytes() -> None:
    s = (5, 6)
    r = rec(
        s,
        base=eye(5, 6) * (1 / 3),
        dtype=torch.bfloat16,
        overlays=[
            ov((slice(1, 4), [0, 5]), s, full(0.1)),
            ov((4, slice(None, None, 2)), s, full(7.0)),
        ],
    )
    a, b = r.materialize(), r.materialize()
    assert digest(a) == digest(b)
    assert a.dtype == torch.bfloat16
    assert a.device.type == "cpu"
    assert not a.requires_grad
    assert tuple(a.shape) == s


def test_materialize_returns_independent_tensor() -> None:
    t = torch.arange(4, dtype=F64)
    r = Recipe.of(imported(t, "blob:x"), why="w", author="a")
    a = r.materialize()
    a.fill_(9.0)
    assert torch.equal(r.materialize(), t)
    r2 = r.with_overlay(ov(0, (4,), full(5.0)))
    b = r2.materialize()
    b.fill_(9.0)
    assert torch.equal(r2.materialize(), torch.tensor([5.0, 1.0, 2.0, 3.0], dtype=F64))
    assert torch.equal(r.materialize(), t)


def test_zero_size_spec() -> None:
    s = (0, 3)
    r = rec(s, dtype=torch.float16, overlays=[ov((slice(None), 1), s, full(2.0))])
    out = r.materialize()
    assert out.shape == (0, 3)
    assert out.dtype == torch.float16
    assert r.shadowed() == []
    assert r.shadowed_fully() == [0]
    with pytest.raises(RegionError):
        r.blame((0, 0))
    assert rec(s, dtype=torch.int8).materialize().shape == (0, 3)
    scalar = rec((), base=full(2.5), overlays=[ov((), (), full(4.0))])
    assert scalar.materialize().item() == 4.0
    assert scalar.blame(()) == (0, scalar.overlays[0])


def _f64_bits(x: float) -> int:
    return int(torch.tensor(x, dtype=F64).view(torch.int64).item())


@pytest.mark.parametrize(
    ("dtype", "x", "want"),
    [
        # Just above the halfway point; rounding via float32 lands exactly on the tie.
        (torch.bfloat16, 1 + 2**-8 + 2**-30, 1 + 2**-7),
        (torch.bfloat16, -(1 + 2**-8 + 2**-30), -(1 + 2**-7)),
        (torch.float16, 1 + 2**-11 + 2**-40, 1 + 2**-10),
        (torch.float16, 2**-25 + 2**-60, 2**-24),  # above half of the smallest subnormal
    ],
)
def test_single_rounding_where_double_rounding_differs(
    dtype: torch.dtype, x: float, want: float
) -> None:
    got = one(x, dtype)
    assert got.item() == want
    via_f32 = torch.tensor(x, dtype=F64).to(torch.float32).to(dtype).item()
    assert via_f32 != want  # the case really does distinguish single from double rounding


def test_bf16_cast_single_rounding() -> None:
    got = rec((2, 2), base=full(1 / 3), dtype=torch.bfloat16).materialize()
    want = _round_nearest_even(1 / 3, torch.bfloat16)
    assert torch.equal(got.double(), torch.full((2, 2), want, dtype=F64))
    assert torch.equal(got, torch.full((2, 2), 1 / 3, dtype=F64).to(torch.bfloat16))


def _finite_values(dtype: torch.dtype) -> list[float]:
    """Every finite value of a <=16-bit float dtype, ascending, one zero."""
    bits = 8 * dtype.itemsize
    raw = torch.arange(2**bits, dtype=torch.int64).to(_UINT[dtype.itemsize])
    vals = raw.view(dtype).double()
    vals = vals[torch.isfinite(vals)]
    return sorted(set(vals.tolist()))


def _bits_even(v: float, dtype: torch.dtype) -> bool:
    t = torch.tensor(v, dtype=F64).to(dtype)
    return int(t.view(_UINT[dtype.itemsize]).item()) % 2 == 0


def _round_nearest_even(x: float, dtype: torch.dtype) -> float:
    vals = _finite_values(dtype)
    i = bisect.bisect_left(vals, x)
    if i < len(vals) and vals[i] == x:
        return x
    lo, hi = vals[i - 1], vals[i]
    if x - lo < hi - x:
        return lo
    if hi - x < x - lo:
        return hi
    return lo if _bits_even(lo, dtype) else hi


@pytest.mark.parametrize("dtype", NARROW_FLOATS, ids=str)
def test_narrow_cast_is_correctly_rounded_at_every_midpoint(dtype: torch.dtype) -> None:
    vals = torch.tensor(_finite_values(dtype), dtype=F64)
    lo, hi = vals[:-1], vals[1:]
    mid = (lo + hi) / 2  # exact: adjacent narrow floats are far apart in float64
    tiny = (hi - lo) * 2.0**-30
    up = torch.nextafter(mid, torch.full_like(mid, math.inf))  # one float64 ulp off the tie
    down = torch.nextafter(mid, torch.full_like(mid, -math.inf))
    xs = torch.cat([mid, mid + tiny, mid - tiny, up, down, lo, hi])
    uint = _UINT[dtype.itemsize]
    lo_even = (lo.to(dtype).view(uint).to(torch.int64) % 2) == 0
    tie = torch.where(lo_even, lo, hi)
    want = torch.cat([tie, hi, lo, hi, lo, lo, hi])
    # A result of zero keeps the sign of the input (formats without -0 have one zero).
    want = torch.where(want == 0, torch.copysign(torch.zeros_like(want), xs), want)
    want_bits = want.to(dtype).view(uint)  # exact: every wanted value is representable
    r = Recipe.of(imported(xs, "test"), why="w", author="a", dtype=dtype)
    got_bits = r.materialize().view(uint)
    bad = (got_bits != want_bits).nonzero()
    assert bad.numel() == 0, [
        (xs[i].item(), int(got_bits[i]), int(want_bits[i])) for i in bad[:5, 0].tolist()
    ]


@given(st.floats(allow_nan=False, allow_infinity=False, min_value=-6e4, max_value=6e4))
@settings(max_examples=300, deadline=None)
def test_f16_bf16_single_rounding_random(x: float) -> None:
    for dtype in (torch.float16, torch.bfloat16):
        assert one(x, dtype).item() == _round_nearest_even(x, dtype)


def test_f32_and_f64_casts() -> None:
    x = 1 / 3
    assert one(x, torch.float64).item() == x
    assert one(x, torch.float32).item() == torch.tensor(x, dtype=F64).float().item()
    with pytest.raises(RecipeError, match="overflow"):
        one(1e39, torch.float32)
    assert one(float("-inf"), torch.float32).item() == float("-inf")


@pytest.mark.parametrize(
    ("dtype", "ok", "bad"),
    [
        (torch.float16, [65504.0, 65519.99, -65519.99], [1e5, 65520.0, -65520.0, 1e300]),
        (torch.bfloat16, [3.3e38], [1e39, -1e39]),
        *(
            [
                (torch.float8_e4m3fn, [448.0, 464.0], [464.0001, 1e5]),
                (torch.float8_e5m2, [57344.0, 61439.0], [61440.0]),
                (torch.float8_e4m3fnuz, [240.0, 247.99], [248.0]),
                (torch.float8_e5m2fnuz, [57344.0, 61439.0], [61440.0]),
            ]
            if hasattr(torch, "float8_e4m3fnuz")
            else []
        ),
    ],
    ids=str,
)
def test_overflow_to_inf_refused(dtype: torch.dtype, ok: list[float], bad: list[float]) -> None:
    fmax = torch.finfo(dtype).max
    for v in ok:
        got = one(v, dtype).item()
        assert math.isfinite(got)
        assert abs(got) <= fmax
    for v in bad:
        r = rec((2, 3), dtype=dtype, overlays=[ov((1, 2), (2, 3), full(v))])
        with pytest.raises(RecipeError, match=r"\(1, 2\).*overflow") as ei:
            r.materialize()
        assert float.hex(v) in str(ei.value)


def test_infinity_passes_only_where_representable() -> None:
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        assert one(float("inf"), dtype).item() == float("inf")
    for name in ("float8_e5m2",):
        assert one(float("-inf"), getattr(torch, name)).item() == float("-inf")
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        with pytest.raises(RecipeError, match="infinity"):
            one(float("inf"), getattr(torch, name))


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_nan_canonical_bits_after_cast(dtype: torch.dtype) -> None:
    s = (3,)
    r = rec(s, base=full(float("nan")), dtype=dtype, overlays=[ov(1, s, literal([-float("nan")]))])
    out = r.materialize()
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize]
    bits = [int(b) & (2 ** (8 * dtype.itemsize) - 1) for b in out.view(ints).tolist()]
    assert bits == [CANONICAL_NAN_BITS[dtype]] * 3


@pytest.mark.parametrize(
    ("dtype", "ok", "bad"),
    [
        (torch.int8, [-128.0, 127.0, -0.0], [128.0, -129.0, 1.5]),
        (torch.uint8, [0.0, 255.0], [-1.0, 256.0, 0.25]),
        (torch.int32, [-(2.0**31), 2.0**31 - 1], [2.0**31, 1e-300]),
        (torch.int64, [-(2.0**63), 2.0**62], [2.0**63, 1e300]),
        (torch.bool, [0.0, 1.0, -0.0], [2.0, 0.5, -1.0]),
        *(
            [(torch.uint64, [2.0**63, 2.0**64 - 2048], [2.0**64, -1.0])]
            if hasattr(torch, "uint64")
            else []
        ),
    ],
    ids=str,
)
def test_int_cast_inexact_raises(dtype: torch.dtype, ok: list[float], bad: list[float]) -> None:
    for v in ok:
        got = one(v, dtype)
        assert got.dtype == dtype
        assert float(got.item()) == v
    for v in [*bad, float("nan"), float("inf"), float("-inf")]:
        r = rec((2, 2), dtype=dtype, overlays=[ov((1, 0), (2, 2), full(v))])
        with pytest.raises(RecipeError, match=r"\(1, 0\)") as ei:
            r.materialize()
        assert float.hex(v) in str(ei.value)


def test_int_cast_exact_values() -> None:
    r = rec((3, 3), base=eye(3) * 3.0, dtype=torch.int16, overlays=[ov((0, 2), (3, 3), full(-7.0))])
    assert torch.equal(
        r.materialize(), torch.tensor([[3, 0, -7], [0, 3, 0], [0, 0, 3]], dtype=torch.int16)
    )


# --------------------------------------------------------------------------- JSON


def _sample() -> Recipe:
    s = (3, 4)
    return rec(
        s,
        base=eye(3, 4) * 0.5,
        dtype=torch.float32,
        overlays=[
            ov((slice(0, 3, 2), [1, 3]), s, full(-0.0), why="zero corners", author="alice"),
            ov((1, slice(None)), s, literal([[1.0, 2.0, 3.0, float("nan")]]), author="bob"),
        ],
    )


def test_recipe_json_shape_and_digest() -> None:
    r = _sample()
    d = r.to_json()
    assert set(d) == {"format", "spec", "base", "why", "author", "overlays"}
    assert d["format"] == "arah-recipe-v1"
    assert set(d["overlays"][0]) == {
        "region",
        "construction",
        "why",
        "author",
        "op",
        "claims",
        "basis",
        "citation",
        "derivation",
    }
    assert r.json_digest() == canonical_digest(d)
    back = Recipe.from_json(d)
    assert back == r
    assert back.json_digest() == r.json_digest()
    assert digest(back.materialize()) == digest(r.materialize())


def test_recipe_json_roundtrip_with_imported() -> None:
    t = torch.tensor([[1.5, float("nan")], [-2.0, 4.0]], dtype=torch.bfloat16)
    base = imported(t, "blob:weights")
    o = ov(0, (2, 2), imported(torch.tensor([[7.0, 8.0]], dtype=F64), "blob:row"))
    r = Recipe.of(base, why="from upstream", author="carol").with_overlay(o)
    assert r.spec.dtype == torch.bfloat16
    d = r.to_json()
    with pytest.raises(RecipeError):
        Recipe.from_json(d)  # no resolver: imported bytes cannot be fetched
    store = {**_store(base), **_store(o.construction)}
    back = Recipe.from_json(d, resolve_import=store.__getitem__)
    assert back == r
    assert digest(back.materialize()) == digest(r.materialize())


def _store(c: Any) -> dict[str, torch.Tensor]:
    resolve = import_resolver(c)
    return {c.tensor_digest: resolve(c.tensor_digest)}


def _mutations() -> list[tuple[str, Any]]:
    good = _sample().to_json()
    out: list[tuple[str, Any]] = []

    def m(name: str, f: Any) -> None:
        d = _deep(good)
        f(d)
        out.append((name, d))

    m("extra key", lambda d: d.update(extra=1))
    m("missing key", lambda d: d.pop("why"))
    m("bad format", lambda d: d.update(format="arah-recipe-v2"))
    m("format type", lambda d: d.update(format=1))
    m("why int", lambda d: d.update(why=3))
    m("why empty", lambda d: d.update(why=" "))
    m("author none", lambda d: d.update(author=None))
    m("overlays tuple-ish", lambda d: d.update(overlays={"0": d["overlays"][0]}))
    m("overlay not dict", lambda d: d["overlays"].append([1]))
    m("overlay extra key", lambda d: d["overlays"][0].update(extra=1))
    m("overlay missing key", lambda d: d["overlays"][0].pop("author"))
    m("overlay why empty", lambda d: d["overlays"][0].update(why=""))
    m("region malformed", lambda d: d["overlays"][0].update(region={"axes": [{"slice": [0]}]}))
    m("region bool", lambda d: d["overlays"][0]["region"]["axes"][1].update(index=[True]))
    m(
        "region out of bounds",
        lambda d: d["overlays"][0].update(region={"axes": [{"index": [9]}, {"index": [0]}]}),
    )
    m("region rank", lambda d: d["overlays"][0].update(region={"axes": [{"index": [0]}]}))
    m(
        "construction shape",
        lambda d: d["overlays"][1].update(construction={"kind": "zeros", "params": {"shape": [9]}}),
    )
    m(
        "construction kind",
        lambda d: d["overlays"][0].update(construction={"kind": "nope", "params": {}}),
    )
    m("spec bool", lambda d: d["spec"].update(shape=[True, 4]))
    m("spec dtype", lambda d: d["spec"].update(dtype="float128"))
    m("spec complex", lambda d: d["spec"].update(dtype="complex64"))
    m("base not dict", lambda d: d.update(base=[]))
    m("float as int", lambda d: d["base"]["params"].update(c=1))
    return out


def _deep(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _deep(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_deep(v) for v in x]
    return x


@pytest.mark.parametrize(("name", "d"), _mutations(), ids=[n for n, _ in _mutations()])
def test_hostile_json_rejected(name: str, d: Any) -> None:
    with pytest.raises(RecipeError):
        Recipe.from_json(d)


@pytest.mark.parametrize("d", [None, [], "x", 1, {"format": "arah-recipe-v1"}])
def test_hostile_json_non_objects(d: Any) -> None:
    with pytest.raises(RecipeError):
        Recipe.from_json(d)


def test_from_json_errors_are_arah_errors_only() -> None:
    weird: list[Any] = [
        {**_sample().to_json(), "overlays": [None]},
        {**_sample().to_json(), "spec": {"shape": [2**70], "dtype": "float32"}},
        {**_sample().to_json(), "why": "\ud800"},
    ]
    for d in weird:
        with pytest.raises(ArahError):
            Recipe.from_json(d)


def test_overlay_json_roundtrip_and_strict() -> None:
    o = ov((1, slice(0, 4, 2)), (3, 4), full(0.25), why="tune", author="dana")
    assert Overlay.from_json(o.to_json()) == o
    with pytest.raises(RecipeError):
        Overlay.from_json({**o.to_json(), "extra": 1})
    with pytest.raises(RecipeError):
        Overlay.from_json({**o.to_json(), "why": ""})


def test_recipe_of_rejects_malformed_shape() -> None:
    for bad in (5, "ab", (2, -1), (True,), [1.5]):
        with pytest.raises(RecipeError):
            Recipe.of(zeros(), why="w", author="a", dtype=F64, shape=bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- shadowed_fully scale


def test_shadowed_fully_thousand_chained_slices() -> None:
    n = 1200
    s = (n + 1,)
    overlays = [ov(slice(i, i + 2), s, full(float(i))) for i in range(n)]
    r = rec(s, overlays=overlays)
    assert r.shadowed_fully() == []
    # Every overlay is then rewritten by one covering edit.
    assert r.with_overlay(ov(slice(None), s, full(0.0))).shadowed_fully() == list(range(n))


def test_shadowed_fully_overlapping_rectangles_fast() -> None:
    s = (64, 64)
    overlays = [
        ov((slice(i, i + 24), slice(63 - i - 24, 63 - i)), s, full(float(i))) for i in range(40)
    ]
    r = rec(s, overlays=overlays)
    dead = r.shadowed_fully()
    sets = [_elements(o.region, s) for o in r.overlays]
    assert dead == [i for i, x in enumerate(sets) if x <= set().union(*sets[i + 1 :])]


def test_shadowed_fully_grid_cap() -> None:
    n = 10**12
    s = (n,)
    overlays = [ov(slice(0, None, p), s, full(1.0)) for p in (1009, 1013, 1019)]
    with pytest.raises(RecipeError, match=r"axis 0 splits into \d+ atoms.*overlays \[0, 1, 2\]"):
        rec(s, overlays=overlays).shadowed_fully()


def test_shadowed_fully_residues_within_short_interval() -> None:
    s = (10,)
    r = rec(
        s,
        overlays=[
            ov(slice(1, 9, 4), s, full(1.0)),  # 1, 5
            ov(slice(1, 10, 2), s, full(2.0)),  # 1, 3, 5, 7, 9
            ov(slice(0, 10, 3), s, full(3.0)),  # 0, 3, 6, 9
        ],
    )
    assert r.shadowed_fully() == [0]


# --------------------------------------------------------------------------- environment


def test_flush_to_zero_refused() -> None:
    r = rec((2,), base=full(2.0**-1060), dtype=torch.float32)
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        with pytest.raises(UnsupportedPlatformError, match=r"set_flush_denormal\(False\)"):
            r.materialize()
        with pytest.raises(UnsupportedPlatformError, match="Ofast"):
            full(1.0).evaluate((2,))
        with pytest.raises(UnsupportedPlatformError):
            cast_exact(torch.zeros(2, dtype=F64), torch.float16)
    finally:
        torch.set_flush_denormal(False)
    assert r.materialize().tolist() == [0.0, 0.0]


def test_cast_exact_contract() -> None:
    t = torch.tensor([1.0, float("nan"), 1 + 2**-8 + 2**-30], dtype=F64)
    out = cast_exact(t, torch.float64)
    assert out.data_ptr() != t.data_ptr()
    assert cast_exact(t, torch.bfloat16)[2].item() == 1 + 2**-7
    for bad_t in (t.float(), [1.0]):
        with pytest.raises(RecipeError, match="float64"):
            cast_exact(bad_t, torch.float16)  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="complex"):
        cast_exact(t, torch.complex64)
    with pytest.raises(RecipeError):
        cast_exact(t, "float16")  # type: ignore[arg-type]


def test_shadowed_fully_large_index_regions_merge() -> None:
    s = (32000, 4096)
    rows = list(range(0, 30000, 10))  # 3000 values
    cols = [c for c in range(4096) if c % 4 != 0][:3000]
    single = rec(s, overlays=[ov((rows, cols), s, full(1.0))])
    assert single.shadowed_fully() == []
    by_row = ov((rows, slice(None)), s, full(1.0))
    by_col = ov((slice(None), cols), s, full(2.0))
    assert rec(s, overlays=[by_row, by_col]).shadowed_fully() == []
    assert rec(s, overlays=[by_row, by_col, ov((rows, cols), s, full(3.0))]).shadowed_fully() == []
    everything = ov((slice(None), slice(None)), s, full(4.0))
    assert rec(s, overlays=[by_row, by_col, everything]).shadowed_fully() == [0, 1]
    grid, _ = compress([by_row.region, by_col.region], s, max_cells=2**24)
    assert grid == (2, 2)


def test_shadowed_fully_skips_untouched() -> None:
    s = (10, 10)
    r = rec(s, overlays=[ov((i, i), s, full(1.0)) for i in range(10)])
    assert r.shadowed_fully() == []
    single = rec(s, overlays=[ov([], s, full(1.0)), ov(0, s, full(1.0))])
    assert single.shadowed_fully() == [0]


@given(st.data())
@settings(max_examples=150, deadline=None)
def test_shadowed_fully_index_heavy_bruteforce(data: st.DataObject) -> None:
    shape = (data.draw(st.integers(1, 9)), data.draw(st.integers(1, 9)))
    n = data.draw(st.integers(2, 8))
    overlays = []
    for i in range(n):
        key = tuple(
            data.draw(st.lists(st.integers(0, d - 1), unique=True, min_size=1))
            if data.draw(st.booleans())
            else slice(data.draw(st.integers(0, d - 1)), None, data.draw(st.integers(1, 3)))
            for d in shape
        )
        overlays.append(ov(key, shape, full(float(i))))
    r = rec(shape, overlays=overlays)
    sets = [_elements(o.region, shape) for o in r.overlays]
    assert r.shadowed_fully() == [i for i, x in enumerate(sets) if x <= set().union(*sets[i + 1 :])]


# --------------------------------------------------------------------------- FTZ probe scope


@weight_function
def _enables_ftz(shape: tuple[int, ...]) -> torch.Tensor:
    """Test helper: a weight function that turns flush-to-zero on (and leaves it on)."""
    torch.set_flush_denormal(True)
    return torch.zeros(shape, dtype=torch.float64)


def _count_probes(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"thread": 0, "pool": 0}
    real_thread, real_pool = _fpenv._thread_ok, _fpenv._pool_ok

    def thread() -> bool:
        calls["thread"] += 1
        return real_thread()

    def pool() -> bool:
        calls["pool"] += 1
        return real_pool()

    monkeypatch.setattr(_fpenv, "_thread_ok", thread)
    monkeypatch.setattr(_fpenv, "_pool_ok", pool)
    return calls


def test_ftz_enabled_by_weight_function_caught_on_exit() -> None:
    if not torch.set_flush_denormal(False):
        pytest.skip("this CPU cannot flush denormals")
    c = from_function(_enables_ftz, (2,))
    try:
        with pytest.raises(UnsupportedPlatformError):
            c.evaluate((2,))
        torch.set_flush_denormal(False)
        with pytest.raises(UnsupportedPlatformError):
            rec((2, 2), overlays=[ov(0, (2, 2), from_function(_enables_ftz, (1, 2)))]).materialize()
    finally:
        torch.set_flush_denormal(False)


def test_nested_evaluate_probes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outermost entry probes thread and pool; exit probes the thread, and the pool again
    only when user code ran. Nested evaluations never probe; nothing is cached."""
    calls = _count_probes(monkeypatch)
    big = Add(tuple(full(float(i)) for i in range(1000)))
    out = big.evaluate((3,))
    assert out[0].item() == sum(range(1000))
    assert calls == {"thread": 2, "pool": 1}
    big.evaluate((3,))
    assert calls == {"thread": 4, "pool": 2}  # every call probes afresh
    calls.update(thread=0, pool=0)
    r = rec(
        (4, 4), base=big, overlays=[ov(i, (4, 4), Add((full(1.0), eye(1, 4)))) for i in range(4)]
    )
    r.materialize()
    assert calls == {"thread": 2, "pool": 1}
    calls.update(thread=0, pool=0)
    cast_exact(torch.zeros(3, dtype=F64), torch.bfloat16)
    assert calls == {"thread": 2, "pool": 1}
    calls.update(thread=0, pool=0)
    from_function(_funcs_ramp(), (3,)).evaluate((3,))
    assert calls == {"thread": 2, "pool": 2}  # user code: the exit re-checks the pool


def _funcs_ramp() -> Any:
    from ._funcs import ramp

    return ramp


def test_usage_errors_are_not_platform_errors() -> None:
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        with pytest.raises(RecipeError):
            full(1.0).evaluate(None)  # type: ignore[arg-type]
        with pytest.raises(RecipeError):
            eye(2).evaluate((3, 3))
    finally:
        torch.set_flush_denormal(False)
