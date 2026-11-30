"""Overlay operations (set/add/mul), overlay provenance, shadowing rules, scaling, summary."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import arah.recipe.recipe as recipe_mod
from arah.basis import Basis
from arah.claims import Claim, Exactness, Status, exact
from arah.errors import AuthoringError, RecipeError
from arah.recipe import (
    OVERLAY_OPS,
    Overlay,
    Recipe,
    Region,
    eye,
    full,
    literal,
    zeros,
)
from arah.region import Index, Slice
from arah.tensor_id import digest

F64 = torch.float64


def _base(shape: tuple[int, ...] = (2, 3), dtype: torch.dtype = F64) -> Recipe:
    return (
        Recipe.of(literal([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), why="base", author="a", dtype=dtype)
        if shape == (2, 3)
        else Recipe.of(zeros(), why="base", author="a", dtype=dtype, shape=shape)
    )


# --------------------------------------------------------------------------- ops


def test_ops_apply_in_float64_in_order() -> None:
    r = _base()
    r = r.overlay((0, slice(None)), full(10.0), why="shift", author="b", op="add")
    r = r.overlay((slice(None), 1), full(0.5), why="halve", author="b", op="mul")
    r = r.overlay((1, 2), full(-1.0), why="pin", author="b")
    want = torch.tensor([[11.0, 6.0, 13.0], [4.0, 2.5, -1.0]], dtype=F64)
    assert torch.equal(r.materialize(), want)
    # order matters: mul then add differs from add then mul
    s = _base().overlay((0, 0), full(0.5), why="m", author="b", op="mul")
    s = s.overlay((0, 0), full(10.0), why="a", author="b", op="add")
    assert s.materialize()[0, 0].item() == 10.5
    t = _base().overlay((0, 0), full(10.0), why="a", author="b", op="add")
    t = t.overlay((0, 0), full(0.5), why="m", author="b", op="mul")
    assert t.materialize()[0, 0].item() == 5.5


def test_add_and_mul_round_once_per_op_in_float64() -> None:
    base = Recipe.of(full(1.0), why="one", author="a", dtype=torch.float32, shape=(1,))
    tiny = 2.0**-30  # below float32 precision of 1.0: lost if each op rounded to float32
    r = base.overlay((0,), full(tiny), why="t", author="b", op="add")
    r = r.overlay((0,), full(tiny), why="t", author="b", op="add")
    r = r.overlay((0,), full(-1.0), why="back", author="b", op="add")
    assert r.materialize().item() == 2 * tiny  # float64 keeps both, one final cast
    m = Recipe.of(full(1.0 / 3), why="third", author="a", dtype=F64, shape=(1,))
    m = m.overlay((0,), full(3.0), why="x3", author="b", op="mul")
    assert m.materialize().item() == (1.0 / 3) * 3.0  # exactly one IEEE rounding


def test_ops_on_index_regions() -> None:
    r = Recipe.of(eye(4), why="id", author="a", dtype=F64)
    r = r.overlay(([0, 2], [1, 3]), full(2.0), why="add", author="b", op="add")
    r = r.overlay(([0, 3], [0, 3]), full(-1.0), why="flip", author="b", op="mul")
    want = torch.eye(4, dtype=F64)
    want[0, 1] = want[0, 3] = want[2, 1] = want[2, 3] = 2.0
    want[0, 3] *= -1
    want[0, 0] *= -1
    want[3, 3] *= -1
    want[3, 0] *= -1
    assert torch.equal(r.materialize(), want)


@pytest.mark.parametrize("op", ["add", "mul"])
def test_nan_and_inf_follow_ieee(op: str) -> None:
    base = Recipe.of(
        literal([math.inf, -math.inf, 0.0, math.nan, 1.0]), why="b", author="a", dtype=F64
    )
    other = (
        [-math.inf, -math.inf, math.inf, 1.0, math.nan]
        if op == "add"
        else [
            0.0,
            2.0,
            math.inf,
            1.0,
            -1.0,
        ]
    )
    r = base.overlay((slice(None),), literal(other), why="e", author="b", op=op)  # type: ignore[arg-type]
    x = torch.tensor([math.inf, -math.inf, 0.0, math.nan, 1.0], dtype=F64)
    y = torch.tensor(other, dtype=F64)
    want = x + y if op == "add" else x * y
    got = r.materialize()
    assert torch.equal(got.isnan(), want.isnan())
    assert torch.equal(got[~got.isnan()], want[~want.isnan()])
    assert int(got[got.isnan()].view(torch.int64)[0]) == 0x7FF8000000000000  # canonical


def test_op_validation_and_json_round_trip() -> None:
    assert OVERLAY_OPS == ("set", "add", "mul")
    with pytest.raises(RecipeError, match="op must be one of"):
        Overlay(Region.parse(0, (2,)), full(1.0), "w", "a", op="sub")  # type: ignore[arg-type]
    r = _base().overlay((0, 0), full(2.0), why="m", author="b", op="mul")
    d = r.to_json()
    assert d["overlays"][0]["op"] == "mul"
    back = Recipe.from_json(d)
    assert back == r
    assert digest(back.materialize()) == digest(r.materialize())
    bad = r.to_json()
    bad["overlays"][0]["op"] = "div"
    with pytest.raises(RecipeError, match="op"):
        Recipe.from_json(bad)


# --------------------------------------------------------------------------- provenance


def test_overlay_provenance_defaults_and_rules() -> None:
    o = Overlay(Region.parse(0, (2,)), full(1.0), "w", "a")
    assert (o.op, o.claims, o.basis, o.citation, o.derivation) == (
        "set",
        (),
        Basis.author_choice,
        None,
        None,
    )
    with pytest.raises(AuthoringError, match="citation"):
        Overlay(Region.parse(0, (2,)), full(1.0), "w", "a", basis=Basis.published_constant)
    with pytest.raises(AuthoringError, match="derivation"):
        Overlay(Region.parse(0, (2,)), full(1.0), "w", "a", basis=Basis.derived)
    with pytest.raises(AuthoringError, match="neither"):
        Overlay(Region.parse(0, (2,)), full(1.0), "w", "a", citation="x")
    with pytest.raises(AuthoringError, match="claims"):
        Overlay(Region.parse(0, (2,)), full(1.0), "w", "a", claims=[1])  # type: ignore[list-item]
    p = Overlay(
        Region.parse(0, (2,)),
        full(1.0),
        "w",
        "a",
        basis="published_constant",  # type: ignore[arg-type]
        citation="CODATA 2018",
        claims=[exact("is the constant")],
    )
    assert p.basis is Basis.published_constant
    assert isinstance(p.claims, tuple)


def test_overlay_does_not_inherit_record_citation() -> None:
    base = Recipe.of(full(3.0), why="pi-ish", author="a", shape=(2,))
    r = base.overlay((0,), full(4.0), why="tweak", author="b")
    assert r.overlays[0].basis is Basis.author_choice
    assert r.overlays[0].citation is None


def test_overlay_claims_json_downgrade_verified() -> None:
    verified = Claim._from_verified(
        "s", Exactness.exact, Status.checked, [{"proof": "p"}], None, _verifier_token()
    )
    r = _base().overlay(
        (0, 0),
        full(1.0),
        why="w",
        author="a",
        claims=[verified],
        basis=Basis.derived,
        derivation="from claim c1",
    )
    d = r.to_json()
    assert d["overlays"][0]["claims"][0]["status"] == "checked"
    back = Recipe.from_json(d)
    (c,) = back.overlays[0].claims
    assert c.status is Status.heuristic  # never trusted from a file
    assert c.evidence[0]["unverified_since_load"]["status"] == "checked"
    assert back.overlays[0].derivation == "from claim c1"


def _verifier_token() -> object:
    from arah import claims

    return claims._VERIFIER_TOKEN


# --------------------------------------------------------------------------- blame


def test_blame_and_chain() -> None:
    r = _base()
    r = r.overlay((0, slice(None)), full(1.0), why="set row", author="b")
    r = r.overlay((0, 1), full(2.0), why="add", author="c", op="add")
    r = r.overlay((slice(None), 1), full(3.0), why="mul", author="d", op="mul")
    pos, o = r.blame((0, 1))  # type: ignore[misc]
    assert (pos, o.author) == (2, "d")
    assert [p for p, _ in r.blame_chain((0, 1))] == [0, 1, 2]
    assert [p for p, _ in r.blame_chain((1, 1))] == [2]  # base, then the mul
    assert r.blame_chain((1, 0)) == []
    assert r.blame((1, 0)) is None


# --------------------------------------------------------------------------- shadowing


def _elements(region: Region, shape: tuple[int, ...]) -> set[tuple[int, ...]]:
    return {i for i in itertools.product(*(range(d) for d in shape)) if region.contains(i)}


def _brute_dead(r: Recipe) -> list[int]:
    shape = r.spec.shape
    sets = [_elements(o.region, shape) for o in r.overlays]
    dead = []
    for i, s in enumerate(sets):
        later_sets = set().union(
            *(sets[j] for j in range(i + 1, len(sets)) if r.overlays[j].op == "set")
        )
        if s <= later_sets:
            dead.append(i)
    return dead


def test_add_and_mul_never_shadow_kill() -> None:
    r = _base()
    r = r.overlay((0, slice(None)), full(1.0), why="set", author="b")
    r = r.overlay((0, slice(None)), full(1.0), why="add", author="b", op="add")
    r = r.overlay((0, slice(None)), full(2.0), why="mul", author="b", op="mul")
    assert r.shadowed_fully() == []
    assert r.shadowed() == []
    r = r.overlay((slice(None), slice(None)), full(0.0), why="reset", author="b")
    assert r.shadowed_fully() == [0, 1, 2]  # a later set covers every element of each
    assert r.shadowed() == [(0, 3), (1, 3), (2, 3)]


def test_shadowed_fully_matches_bruteforce_with_ops() -> None:
    shape = (4, 5)
    keys = [
        (slice(0, 2), slice(None)),
        (1, slice(0, 3)),
        ([0, 3], [1, 4]),
        (slice(None), 2),
        (slice(0, 4, 2), slice(1, 5, 2)),
        (0, 0),
        (slice(None), slice(None)),
    ]
    for ops in itertools.product(OVERLAY_OPS, repeat=4):
        r = Recipe.of(zeros(), why="b", author="a", dtype=F64, shape=shape)
        for k, key in enumerate(keys[:4] + keys[4 + (sum(map(len, ops)) % 3) :]):
            r = r.overlay(key, full(1.0), why="e", author="a", op=ops[k % 4])
        assert r.shadowed_fully() == _brute_dead(r), ops
        sets = [_elements(o.region, shape) for o in r.overlays]
        assert r.shadowed() == [
            (i, j)
            for i, j in itertools.combinations(range(len(sets)), 2)
            if sets[i] & sets[j] and r.overlays[j].op == "set"
        ]


# --------------------------------------------------------------------------- scaling


def test_with_overlay_validates_only_the_new_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The review probe: K appends validated O(K^2) overlays; now exactly K."""
    calls = [0]
    real = recipe_mod._check_overlay

    def counted(i: int, o: object, shape: tuple[int, ...]) -> None:
        calls[0] += 1
        real(i, o, shape)

    monkeypatch.setattr(recipe_mod, "_check_overlay", counted)
    d = 4096
    r = Recipe.of(eye(d), why="b", author="a")
    for k in range(10_000):
        r = r.with_overlay(
            Overlay(Region.parse(((k * 7) % d, (k * 13) % d), (d, d)), full(0.5), "e", "a")
        )
    assert calls[0] == 10_000
    assert len(r.overlays) == 10_000
    calls[0] = 0
    batch = [Overlay(Region.parse((k, k), (d, d)), full(1.0), "e", "a") for k in range(100)]
    assert r.with_overlays(batch).overlays[-100:] == tuple(batch)
    assert calls[0] == 100
    calls[0] = 0
    assert Recipe(r.spec, r.base, r.why, r.author, r.overlays[:50]) == Recipe.from_json(
        Recipe(r.spec, r.base, r.why, r.author, r.overlays[:50]).to_json()
    )


def test_point_overlays_shadow_analysis_is_sparse(monkeypatch: pytest.MonkeyPatch) -> None:
    exact_tests = [0]
    real = Region.overlaps

    def counted(self: Region, other: Region) -> bool:
        exact_tests[0] += 1
        return real(self, other)

    d = 4096
    r = Recipe.of(eye(d), why="b", author="a")
    r = r.with_overlays(
        Overlay(Region.parse(((k * 7) % d, (k * 13) % d), (d, d)), full(0.5), "e", "a")
        for k in range(d)
    )
    monkeypatch.setattr(Region, "overlaps", counted)
    assert r.shadowed_fully() == []  # distinct points: no pair even shares a box
    assert exact_tests[0] == 0


def test_near_disjoint_slices_sweep_is_linear() -> None:
    """5000 adjacent row slices: bounding boxes touch but never overlap. The sweep tests
    no box pair at all (all pairs would be 12.5 million)."""
    n, d = 5000, 64
    regions = [Region((Slice(k, k + 1, 1), Slice(0, d, 1))) for k in range(n)]
    lo, hi = recipe_mod._bounds(regions)
    _, ends = recipe_mod._sweep(lo, hi)
    assert int((ends - range(n) - 1).sum()) == 0
    r = Recipe.of(zeros(), why="b", author="a", shape=(n, d)).with_overlays(
        Overlay(reg, full(1.0), "row", "a") for reg in regions
    )
    assert r.shadowed_fully() == []
    assert r.shadowed() == []


def test_sweep_handles_interleaved_and_tiles() -> None:
    # stepped slices whose boxes all overlap but which are exactly disjoint
    regions = [Region((Slice(k, k + 4 * 9 + 1, 4),)) for k in range(4)]
    assert recipe_mod._overlap_pairs(regions) == []
    # 2-D tiles: boxes overlap on one axis only
    tiles = [
        Region((Slice(8 * a, 8 * a + 8, 1), Slice(8 * b, 8 * b + 8, 1)))
        for a in range(10)
        for b in range(10)
    ]
    assert recipe_mod._overlap_pairs(tiles) == []
    tiles.append(Region((Slice(4, 12, 1), Slice(4, 12, 1))))
    assert sorted(recipe_mod._overlap_pairs(tiles)) == [(0, 100), (1, 100), (10, 100), (11, 100)]
    idx = [Region((Index((1, 5, 9)),)), Region((Index((2, 6)),)), Region((Index((9,)),))]
    assert recipe_mod._overlap_pairs(idx) == [(0, 2)]
    scalars = [Region(()), Region(()), Region(())]
    assert sorted(recipe_mod._overlap_pairs(scalars)) == [(0, 1), (0, 2), (1, 2)]


# --------------------------------------------------------------------------- summary


def test_recipe_summary_is_bounded_and_deterministic() -> None:
    r = Recipe.of(eye(64), why="identity " * 50, author="a")
    for k in range(500):
        r = r.overlay((k % 64, slice(0, 8)), full(1.0), why=f"edit {k}", author="llm", op="add")
    s = r.summary(max_chars=1000)
    assert len(s) <= 1000
    assert s == r.summary(max_chars=1000)
    lines = s.splitlines()
    assert lines[0] == "recipe [64, 64] float32 portable=True"
    assert lines[2] == "overlays: 500 (set=0 add=500 mul=0)"
    assert lines[3].startswith("[0] add [{0}, 0:8] <- full by llm (author_choice): edit 0")
    assert lines[-1].startswith("...(+")
    assert lines[-1].endswith(" more overlays)")
    shown = sum(1 for x in lines if x.startswith("["))
    assert lines[-1] == f"...(+{500 - shown} more overlays)"
    full_text = r.summary(max_chars=10**6)
    assert len(full_text.splitlines()) == 503
    with pytest.raises(RecipeError):
        r.summary(max_chars=10)
    short = Recipe.of(eye(2), why="w", author="a").summary()
    assert short.splitlines()[2] == "overlays: 0 (set=0 add=0 mul=0)"
