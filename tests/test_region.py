"""Tests for arah.region."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from arah.errors import RegionError
from arah.region import Index, Region, Slice, compress


def test_negative_indices_normalized() -> None:
    r = Region.parse((-1, [-2, 0], slice(-3, None)), (4, 5, 6))
    assert r.axes == (Index((3,)), Index((0, 3)), Slice(3, 6, 1))
    assert r.shape((4, 5, 6)) == (1, 2, 3)


@pytest.mark.parametrize(
    ("key", "shape"),
    [(5, (5,)), (-6, (5,)), ([0, 5], (5,)), ([-6], (5,)), ((0, 3), (2, 3))],
)
def test_out_of_bounds_raises(key: object, shape: tuple[int, ...]) -> None:
    with pytest.raises(RegionError):
        Region.parse(key, shape)


def test_slices_clamp_like_python() -> None:
    r = Region.parse(slice(-100, 100), (4,))
    assert r.axes == (Slice(0, 4, 1),)


def test_empty_slice_ok_zero_size_region() -> None:
    r = Region.parse((slice(3, 1), slice(None)), (5, 2))
    assert r.axes[0] == Slice(0, 0, 1)
    assert r.shape((5, 2)) == (0, 2)
    assert r == Region.parse((slice(0, 0), slice(None)), (5, 2))
    t = torch.zeros(5, 2)
    assert t[r.apply(t)].shape == (0, 2)
    assert not r.overlaps(Region.parse(slice(None), (5, 2)))


def test_duplicate_index_raises() -> None:
    with pytest.raises(RegionError, match="duplicate"):
        Region.parse([1, 1], (4,))
    with pytest.raises(RegionError, match="duplicate"):
        Region.parse([1, -3], (4,))


def test_bool_and_bad_types_raise() -> None:
    for key in (True, [True, False], slice(0.5, None), "a", 1.5):
        with pytest.raises(RegionError):
            Region.parse(key, (4,))  # type: ignore[arg-type]


def test_int_axis_is_size_one_and_index_sorted() -> None:
    assert Region.parse(2, (4, 3)).axes == (Index((2,)), Slice(0, 3, 1))
    assert Region.parse([3, 1], (4,)).axes == (Index((1, 3)),)
    assert Region.parse(np.int64(1), (4,)).axes == (Index((1,)),)


def test_step_slices() -> None:
    r = Region.parse(slice(1, 10, 3), (10,))
    assert r.axes == (Slice(1, 8, 3),)  # stop normalized to last element + 1
    assert r == Region.parse(slice(1, 8, 3), (10,))
    assert Region.parse(slice(2, 3, 5), (10,)).axes == (Slice(2, 3, 1),)
    with pytest.raises(RegionError, match="step"):
        Region.parse(slice(None, None, -1), (4,))
    with pytest.raises(RegionError, match="step"):
        Region.parse(slice(None, None, 0), (4,))


def test_ellipsis_expands() -> None:
    assert Region.parse((..., 0), (2, 3, 4)) == Region.parse(
        (slice(None), slice(None), 0), (2, 3, 4)
    )
    assert Region.parse((0, ...), (2, 3)) == Region.parse((0, slice(None)), (2, 3))
    assert Region.parse(..., (2, 3)) == Region.parse((slice(None), slice(None)), (2, 3))
    assert Region.parse((0, ..., 1), (2, 3)) == Region.parse((0, 1), (2, 3))
    with pytest.raises(RegionError, match="Ellipsis"):
        Region.parse((..., ...), (2, 3))


def test_missing_trailing_axes_full() -> None:
    assert Region.parse(0, (2, 3)).shape((2, 3)) == (1, 3)


def test_too_many_axes_raises() -> None:
    with pytest.raises(RegionError, match="axes"):
        Region.parse((0, 0, 0), (2, 3))


def test_shape_validates_base_shape() -> None:
    r = Region.parse(slice(0, 8), (8,))
    assert r.shape((8,)) == (8,)
    with pytest.raises(RegionError):
        r.shape((4,))
    with pytest.raises(RegionError):
        r.shape((8, 1))
    with pytest.raises(RegionError):
        Region.parse([7], (8,)).shape((7,))
    t = torch.zeros(4)
    with pytest.raises(RegionError):
        r.apply(t)


def test_multiple_index_axes_are_outer_product() -> None:
    """Two Index axes select the cartesian block (np.ix_), not zipped pairs."""
    t = torch.arange(20.0).reshape(4, 5)
    r = Region.parse(([0, 2], [1, 3, 4]), (4, 5))
    block = t[r.apply(t)]
    assert block.shape == (2, 3)
    assert torch.equal(block, t[[0, 2]][:, [1, 3, 4]])
    t[r.apply(t)] = -1.0
    assert (t == -1).sum().item() == 6


def test_pure_slice_apply_is_view() -> None:
    t = torch.zeros(4, 6)
    r = Region.parse((slice(1, 3), slice(None, None, 2)), (4, 6))
    assert all(isinstance(k, slice) for k in r.apply(t))
    v = t[r.apply(t)]
    v.fill_(1.0)
    assert t.sum().item() == 6.0


def test_json_roundtrip() -> None:
    r = Region.parse((1, [0, 2], slice(1, 9, 4), slice(3, 3)), (3, 3, 10, 4))
    d = r.to_json()
    assert d == {
        "axes": [
            {"index": [1]},
            {"index": [0, 2]},
            {"slice": [1, 6, 4]},
            {"slice": [0, 0, 1]},
        ]
    }
    assert Region.from_json(d) == r


@pytest.mark.parametrize(
    "d",
    [
        {},
        {"axes": [{"slice": [0, 4, 0]}]},
        {"axes": [{"slice": [0, 4]}]},
        {"axes": [{"slice": [0, 6, 2]}]},  # non-canonical stop
        {"axes": [{"slice": [3, 3, 1]}]},  # non-canonical empty
        {"axes": [{"index": [2, 1]}]},
        {"axes": [{"index": [1, 1]}]},
        {"axes": [{"index": [-1]}]},
        {"axes": [{"index": [True]}]},
        {"axes": [{"slice": [0, 1, 1], "index": [0]}]},
        {"axes": [{"foo": []}]},
    ],
)
def test_from_json_rejects_malformed(d: dict[str, object]) -> None:
    with pytest.raises(RegionError):
        Region.from_json(d)


def test_huge_dims_exact_without_allocating() -> None:
    n = 2**40
    a = Region.parse(slice(0, None, 3), (n,))
    b = Region.parse(slice(1, None, 3), (n,))
    c = Region.parse(slice(2, None, 6), (n,))
    assert not a.overlaps(b)
    assert a.overlaps(a)
    assert not b.overlaps(Region.parse(slice(0, None, 3), (n,)))
    assert c.overlaps(b) is False
    assert Region.parse(slice(0, None, 4), (n,)).overlaps(Region.parse(slice(2, None, 6), (n,)))
    assert a.contains((3 * 12345,))
    assert not a.contains((3 * 12345 + 1,))
    assert a.shape((n,)) == ((n + 2) // 3,)


def test_overlaps_rank_mismatch_raises() -> None:
    with pytest.raises(RegionError):
        Region.parse(0, (2,)).overlaps(Region.parse((0, 0), (2, 2)))


def test_contains_rank_mismatch_raises() -> None:
    with pytest.raises(RegionError):
        Region.parse(0, (2,)).contains((0, 0))


# ---- hypothesis oracles -------------------------------------------------


@st.composite
def _axis_key(draw: st.DrawFn, dim: int) -> object:
    kind = draw(st.sampled_from(["int", "slice", "list"] if dim else ["slice"]))
    if kind == "int":
        return draw(st.integers(-dim, dim - 1))
    if kind == "list":
        return draw(st.lists(st.integers(-dim, dim - 1), unique_by=lambda i: i % dim, max_size=dim))
    bound = st.one_of(st.none(), st.integers(-dim - 3, dim + 3))
    return slice(draw(bound), draw(bound), draw(st.one_of(st.none(), st.integers(1, 5))))


@st.composite
def _shape_key(draw: st.DrawFn) -> tuple[tuple[int, ...], tuple[object, ...]]:
    shape = tuple(draw(st.lists(st.integers(0, 6), min_size=0, max_size=3)))
    return shape, tuple(draw(_axis_key(d)) for d in shape)


def _mask(key: tuple[object, ...], shape: tuple[int, ...]) -> np.ndarray:
    """Independent oracle: per-axis boolean vectors combined by outer AND."""
    m = np.ones(shape, dtype=bool)
    for ax, (k, d) in enumerate(zip(key, shape, strict=True)):
        v = np.zeros(d, dtype=bool)
        if isinstance(k, int):
            v[k] = True
        elif isinstance(k, list):
            for i in k:
                v[i] = True
        else:
            assert isinstance(k, slice)
            v[np.arange(d)[k]] = True
        sh = [1] * len(shape)
        sh[ax] = d
        m &= v.reshape(sh)
    return m


@settings(max_examples=300, deadline=None)
@given(_shape_key(), _shape_key())
def test_overlaps_matches_bruteforce(a: tuple[object, ...], b: tuple[object, ...]) -> None:
    (sa, ka), (sb, kb) = a, b
    # Align on a common shape: reuse a's shape, clamp b's key by reparsing on it.
    if sa != sb:
        sb, kb = sa, tuple(slice(None) for _ in sa)
    ra, rb = Region.parse(ka, sa), Region.parse(kb, sa)  # type: ignore[arg-type]
    expected = bool((_mask(ka, sa) & _mask(kb, sa)).any())  # type: ignore[arg-type]
    assert ra.overlaps(rb) == expected
    assert rb.overlaps(ra) == expected


@settings(max_examples=300, deadline=None)
@given(_shape_key(), _shape_key())
def test_overlaps_independent_keys(
    a: tuple[tuple[int, ...], tuple[object, ...]], b: tuple[tuple[int, ...], tuple[object, ...]]
) -> None:
    shape, ka = a
    kb = tuple(
        slice(None) if i >= len(b[1]) or b[0][i] != shape[i] else b[1][i] for i in range(len(shape))
    )
    ra, rb = Region.parse(ka, shape), Region.parse(kb, shape)
    expected = bool((_mask(ka, shape) & _mask(kb, shape)).any())
    assert ra.overlaps(rb) == expected


@settings(max_examples=300, deadline=None)
@given(_shape_key())
def test_contains_and_shape_match_bruteforce(
    sk: tuple[tuple[int, ...], tuple[object, ...]],
) -> None:
    shape, key = sk
    r = Region.parse(key, shape)
    m = _mask(key, shape)
    assert r.shape(shape) == tuple(
        int(v.sum()) for v in (_axis_vec(k, d) for k, d in zip(key, shape, strict=True))
    )
    for idx in np.ndindex(*shape):
        assert r.contains(idx) == bool(m[idx])
    if shape:
        assert not r.contains(tuple(shape))


def _axis_vec(k: object, d: int) -> np.ndarray:
    v = np.zeros(d, dtype=bool)
    if isinstance(k, int):
        v[k] = True
    elif isinstance(k, list):
        for i in k:
            v[i] = True
    else:
        assert isinstance(k, slice)
        v[np.arange(d)[k]] = True
    return v


@settings(max_examples=300, deadline=None)
@given(_shape_key(), st.integers(0, 2**31))
def test_apply_assign_matches_numpy(
    sk: tuple[tuple[int, ...], tuple[object, ...]], seed: int
) -> None:
    shape, key = sk
    r = Region.parse(key, shape)
    n = int(np.prod(shape))
    base = np.arange(n, dtype=np.float64).reshape(shape)
    t = torch.from_numpy(base.copy())
    rng = np.random.default_rng(seed)
    bshape = r.shape(shape)
    # read
    assert tuple(t[r.apply(t)].shape) == bshape
    vecs = [np.flatnonzero(_axis_vec(k, d)) for k, d in zip(key, shape, strict=True)]
    assert np.array_equal(t[r.apply(t)].numpy(), base[np.ix_(*vecs)])
    # write
    val = rng.standard_normal(bshape)
    t[r.apply(t)] = torch.from_numpy(val)
    expect = base.copy()
    expect[np.ix_(*vecs)] = val
    assert np.array_equal(t.numpy(), expect)


def test_huge_counts_do_not_overflow() -> None:
    with pytest.raises(RegionError):
        Region.from_json({"axes": [{"slice": [0, 2**70, 1]}]}).shape((10,))
    r = Region.from_json({"axes": [{"slice": [0, 2**70, 1]}]})
    assert r.shape((2**70,)) == (2**70,)
    assert Region.parse(slice(None), (2**70,)).axes == (Slice(0, 2**70, 1),)


def test_numpy_ints_coerced_to_plain() -> None:
    r = Region((Slice(np.int64(1), np.int64(4), np.int64(1)), Index((np.int64(1), np.int32(3)))))  # type: ignore[arg-type]
    s = json.dumps(r.to_json())
    assert Region.from_json(json.loads(s)) == r
    assert all(type(v) is int for v in r.axes[1].values)  # type: ignore[union-attr]


def test_from_json_rejects_extra_keys() -> None:
    with pytest.raises(RegionError):
        Region.from_json({"axes": [], "x": 1})
    with pytest.raises(RegionError):
        Region.from_json({"axes": [{"index": [0], "extra": 1}]})


def test_region_axes_must_be_tuple_of_selectors() -> None:
    with pytest.raises(RegionError):
        Region([Index((0,))])  # type: ignore[arg-type]
    with pytest.raises(RegionError):
        Region((1,))  # type: ignore[arg-type]


def test_rank0_region() -> None:
    r = Region.parse((), ())
    t = torch.tensor(3.0)
    assert r.shape(()) == ()
    assert r.contains(())
    assert r.overlaps(r)
    t[r.apply(t)] = 5.0
    assert t.item() == 5.0


@pytest.mark.parametrize("steps", [(6, 10), (10, 15), (6, 15), (15, 6), (10, 6)])
def test_crt_non_coprime_steps_bruteforce(steps: tuple[int, int]) -> None:
    dim = 200
    ka, kb = steps
    for sa in range(0, 16):
        for sb in range(0, 16):
            a = Region.parse(slice(sa, None, ka), (dim,))
            b = Region.parse(slice(sb, None, kb), (dim,))
            expected = bool(set(range(sa, dim, ka)) & set(range(sb, dim, kb)))
            assert a.overlaps(b) == expected, (sa, sb, steps)


@st.composite
def _shape_keys(draw: st.DrawFn, n: int = 2) -> tuple[tuple[int, ...], list[tuple[object, ...]]]:
    shape = tuple(draw(st.lists(st.integers(0, 6), min_size=0, max_size=3)))
    k = draw(st.integers(1, n))
    return shape, [tuple(draw(_axis_key(d)) for d in shape) for _ in range(k)]


@settings(max_examples=400, deadline=None)
@given(_shape_keys(2))
def test_intersection_and_issubset_match_bruteforce(
    sk: tuple[tuple[int, ...], list[tuple[object, ...]]],
) -> None:
    shape, keys = sk
    ka, kb = keys[0], keys[-1]
    ra, rb = Region.parse(ka, shape), Region.parse(kb, shape)
    ma, mb = _mask(ka, shape), _mask(kb, shape)
    meet = ra.intersection(rb)
    assert meet.shape(shape) is not None
    assert np.array_equal(_region_mask(meet, shape), ma & mb)
    assert meet.size == int((ma & mb).sum())
    assert ra.size == int(ma.sum())
    assert ra.issubset(rb) == bool((~ma | mb).all())
    assert rb.issubset(ra) == bool((~mb | ma).all())
    assert ra.issubset(ra)


def _region_mask(r: Region, shape: tuple[int, ...]) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    for idx in np.ndindex(*shape):
        m[idx] = r.contains(idx)
    return m


def test_box_algebra_huge_and_rank_checks() -> None:
    n = 10**15
    a = Region.parse(slice(0, None, 6), (n,))
    b = Region.parse(slice(3, None, 4), (n,))
    meet = a.intersection(b)
    assert meet.size == 0  # even and odd progressions never meet
    assert not a.overlaps(b)
    c = Region.parse(slice(0, None, 12), (n,))
    assert c.issubset(a)
    assert not a.issubset(c)
    assert a.intersection(c) == c
    big_index = Region.parse(list(range(0, 2000, 2)), (n,))
    assert big_index.issubset(a) is False
    assert Region.parse(list(range(0, 2000, 6)), (n,)).issubset(a)
    with pytest.raises(RegionError):
        a.intersection(Region.parse((0, 0), (2, 2)))
    with pytest.raises(RegionError):
        a.issubset("x")  # type: ignore[arg-type]


@settings(max_examples=300, deadline=None)
@given(_shape_keys(5))
def test_compress_atoms_are_exact(sk: tuple[tuple[int, ...], list[tuple[object, ...]]]) -> None:
    shape, keys = sk
    regions = [Region.parse(k, shape) for k in keys]
    grid, members = compress(regions, shape, max_cells=10**6)
    assert len(grid) == len(shape)
    for mem in members:
        assert all(a.ndim == 1 and (a < g).all() for a, g in zip(mem, grid, strict=True))
    masks = [_mask(k, shape) for k in keys]
    for i, j in itertools.product(range(len(regions)), repeat=2):
        cells_i = [set(a.tolist()) for a in members[i]]
        cells_j = [set(a.tolist()) for a in members[j]]
        overlap = all(x & y for x, y in zip(cells_i, cells_j, strict=True))
        assert overlap == bool((masks[i] & masks[j]).any())
        empty_i = not masks[i].any()
        sub = empty_i or all(x <= y for x, y in zip(cells_i, cells_j, strict=True))
        assert sub == bool((~masks[i] | masks[j]).all())


def test_compress_cap_and_bounds() -> None:
    n = 10**12
    regions = [Region.parse(slice(0, None, p), (n,)) for p in (1009, 1013, 1019)]
    with pytest.raises(RegionError, match="atoms"):
        compress(regions, (n,), max_cells=10**6)
    with pytest.raises(RegionError, match="cells"):
        compress([Region.parse((i, i, i), (3, 3, 3)) for i in range(3)], (3, 3, 3), max_cells=20)
    with pytest.raises(RegionError):
        compress([Region.parse(5, (6,))], (3,), max_cells=10)
    grid, members = compress([Region(())], (), max_cells=1)
    assert grid == ()
    assert members == [()]
