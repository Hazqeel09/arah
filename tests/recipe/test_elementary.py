"""Tests for arah.recipe.elementary against independent numpy references."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from arah.errors import RecipeError
from arah.recipe import (
    LITERAL_MAX_ELEMENTS,
    diag,
    eye,
    from_json,
    full,
    literal,
    one_hot,
    permutation,
    to_json,
    zeros,
)

sizes = st.integers(0, 6)
finite = st.floats(allow_nan=False, allow_infinity=False, width=64)


def _np(c: object, shape: tuple[int, ...]) -> np.ndarray:
    from arah.recipe import Construction

    assert isinstance(c, Construction)
    return c.evaluate(shape).numpy()


@settings(max_examples=60, deadline=None)
@given(
    n=sizes,
    m=sizes,
    k=st.integers(-8, 8),
    vals=st.lists(finite, min_size=0, max_size=6),
    data=st.data(),
)
def test_elementary_match_numpy(
    n: int, m: int, k: int, vals: list[float], data: st.DataObject
) -> None:
    # eye
    np.testing.assert_array_equal(_np(eye(n, m, k), (n, m)), np.eye(n, m, k))
    np.testing.assert_array_equal(_np(eye(n), (n, n)), np.eye(n))
    # diag
    np.testing.assert_array_equal(_np(diag(vals), (len(vals),) * 2), np.diag(vals))
    # zeros / full
    np.testing.assert_array_equal(_np(zeros((n, m)), (n, m)), np.zeros((n, m)))
    np.testing.assert_array_equal(_np(zeros(), (m, n, 2)), np.zeros((m, n, 2)))
    v = data.draw(finite)
    np.testing.assert_array_equal(_np(full(v, (n,)), (n,)), np.full((n,), v))
    np.testing.assert_array_equal(_np(full(v), (n, m)), np.full((n, m), v))
    # one_hot
    if n > 0:
        idx = data.draw(st.integers(0, n - 1))
        ref = np.zeros(n)
        ref[idx] = 1.0
        np.testing.assert_array_equal(_np(one_hot(n, idx), (n,)), ref)
    # permutation: P[i, perm[i]] = 1, i.e. np.eye(n)[perm]
    perm = data.draw(st.permutations(range(n)))
    np.testing.assert_array_equal(_np(permutation(perm), (n, n)), np.eye(n)[list(perm)])
    # literal
    arr = np.array(
        data.draw(st.lists(finite, min_size=n * m, max_size=n * m)), dtype=np.float64
    ).reshape(n, m)
    if n > 0:  # nested lists cannot express a zero-length leading axis of a 2-D array
        np.testing.assert_array_equal(_np(literal(arr.tolist()), (n, m)), arr)


def test_eye_large_k_is_empty_diagonal() -> None:
    np.testing.assert_array_equal(_np(eye(3, 4, 2**63 - 1), (3, 4)), np.zeros((3, 4)))
    np.testing.assert_array_equal(_np(eye(3, 4, -(2**63 - 1)), (3, 4)), np.zeros((3, 4)))
    for k in (2**63, -(2**63), 10**30):
        with pytest.raises(RecipeError, match="offset"):
            eye(3, 4, k)


def test_literal_shapes() -> None:
    assert literal(2.5).shape(None) == ()
    assert literal(3).evaluate(()).item() == 3.0
    assert literal([]).shape(None) == (0,)
    assert literal([[]]).shape(None) == (1, 0)
    assert literal([[], []]).shape(None) == (2, 0)
    assert literal([[1, 2, 3]]).shape(None) == (1, 3)
    assert literal(((1, 2), (3, 4))) == literal([[1.0, 2.0], [3.0, 4.0]])
    assert literal([np.float32(0.5), np.int64(2)]) == literal([0.5, 2.0])
    np.testing.assert_array_equal(
        _np(literal([[-math.inf, 1.0]]), (1, 2)), np.array([[-math.inf, 1.0]])
    )


@pytest.mark.parametrize(
    "bad",
    [
        [[1.0], [2.0, 3.0]],
        [[1.0], 2.0],
        [1.0, [2.0]],
        [[[1.0]], [[2.0], [3.0]]],
        [True],
        [1.0, "a"],
        [None],
        {"a": 1},
        "abc",
        [np.bool_(True)],
        [2**53 + 1],
    ],
)
def test_literal_ragged_or_bad_raises(bad: object) -> None:
    with pytest.raises(RecipeError):
        literal(bad)  # type: ignore[arg-type]


def test_literal_max_elements() -> None:
    assert LITERAL_MAX_ELEMENTS == 4096
    assert literal([0.0] * 4096).shape(None) == (4096,)
    assert literal([[0.0] * 64] * 64).shape(None) == (64, 64)
    with pytest.raises(RecipeError, match="4096"):
        literal([0.0] * 4097)
    with pytest.raises(RecipeError, match="4096"):
        literal([[0.0] * 65] * 64)


def test_literal_rank_limit() -> None:
    v: object = 1.0
    for _ in range(200):
        v = [v]
    with pytest.raises(RecipeError, match="rank"):
        literal(v)  # type: ignore[arg-type]


def test_bool_and_nan_params_rejected() -> None:
    with pytest.raises(RecipeError):
        full(True)
    with pytest.raises(RecipeError):
        full(np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        full("1.0")  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        eye(True)
    with pytest.raises(RecipeError):
        eye(2, k=False)
    with pytest.raises(RecipeError):
        eye(2.0)  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        one_hot(3, True)
    with pytest.raises(RecipeError):
        diag([1.0, True])
    with pytest.raises(RecipeError):
        permutation([0, True])
    with pytest.raises(RecipeError):
        zeros((2, True))
    c = full(math.nan, (2,))
    back = from_json(to_json(c))
    assert back == c
    assert torch.isnan(back.evaluate((2,))).all()
    assert full(-math.inf).evaluate((1,)).item() == -math.inf


def test_numpy_scalars_coerced() -> None:
    e = eye(np.int64(3), np.int32(2), np.int8(-1))
    assert e == eye(3, 2, -1)
    assert (type(e.n), type(e.m), type(e.k)) == (int, int, int)
    f = full(np.float64(0.25), (np.int64(2),))
    assert type(f.value) is float
    assert f.fixed_shape == (2,)
    assert type(full(3).value) is float
    assert type(permutation(np.array([1, 0])).perm[0]) is int


def test_int_values_must_be_exact_as_float() -> None:
    with pytest.raises(RecipeError, match="exactly"):
        full(2**53 + 1)
    with pytest.raises(RecipeError):
        full(10**400)
    with pytest.raises(RecipeError):
        full(np.longdouble(1) + np.finfo(np.longdouble).eps)


@pytest.mark.parametrize(
    ("factory", "args"),
    [
        (eye, (-1,)),
        (eye, (2, -1)),
        (one_hot, (0, 0)),
        (one_hot, (3, 3)),
        (one_hot, (3, -1)),
        (permutation, ([0, 0],)),
        (permutation, ([1, 2],)),
        (permutation, ([-1, 0],)),
        (diag, ([[1.0]],)),
        (diag, (1.0,)),
        (zeros, ((-1,),)),
        (zeros, (3,)),
        (zeros, ((2**62, 2**62),)),
    ],
)
def test_invalid_params_raise(factory: object, args: tuple[object, ...]) -> None:
    assert callable(factory)
    with pytest.raises(RecipeError):
        factory(*args)


def test_intrinsic_shapes() -> None:
    assert eye(2, 5).shape(None) == (2, 5)
    assert diag([1.0, 2.0, 3.0]).shape(None) == (3, 3)
    assert one_hot(4, 0).shape(None) == (4,)
    assert permutation([2, 0, 1]).shape(None) == (3, 3)
    assert zeros((0, 3)).shape(None) == (0, 3)
    with pytest.raises(RecipeError):
        one_hot(4, 0).shape((4, 1))
    with pytest.raises(RecipeError):
        zeros((2,)).shape((3,))
    with pytest.raises(RecipeError, match="cannot infer"):
        zeros().shape(None)
