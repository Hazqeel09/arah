"""Tests for arah.recipe.composite (block, kron, givens, dft) against independent references."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from arah.errors import RecipeError
from arah.recipe import (
    Block,
    Dft,
    Givens,
    Kron,
    block,
    dft,
    diag,
    eye,
    from_json,
    full,
    givens,
    kron,
    literal,
    one_hot,
    to_json,
    zeros,
)
from arah.recipe._crtrig import cr_cos_sin, cr_cos_sin_turns

EPS = float(np.finfo(np.float64).eps)
finite = st.floats(-1e100, 1e100, width=64)  # products stay finite


def _ev(c: object) -> np.ndarray:
    from arah.recipe import Construction

    assert isinstance(c, Construction)
    return c.evaluate(c.shape(None)).numpy()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int64)


# --------------------------------------------------------------------------- block


def test_block_inferred_zeros() -> None:
    # The spec example: a 2-D one-hot (a 4x4 with a single 1 at (2, 2)) via diag.
    oh = diag([0.0, 0.0, 1.0, 0.0])
    c = block([[eye(4), 0], [0, oh]])
    assert c.shape(None) == (8, 8)
    expected = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), np.diag([0, 0, 1, 0])]])
    np.testing.assert_array_equal(_ev(c), expected)
    # Non-square blocks, a 1-D one-hot made 2-D with literal.
    lit = literal([[float(x) for x in one_hot(3, 1).evaluate((3,)).tolist()]])  # (1, 3)
    c2 = block([[eye(2, 5), 0], [0, lit]])
    assert c2.shape(None) == (3, 8)
    exp2 = np.block([[np.eye(2, 5), np.zeros((2, 3))], [np.zeros((1, 5)), np.array([[0, 1, 0]])]])
    np.testing.assert_array_equal(_ev(c2), exp2)


def test_block_shape_free_children_take_row_and_column_sizes() -> None:
    c = block([[eye(2), full(3.0)], [zeros(), literal([[1.0, 2.0, 3.0]])]])
    assert c.shape(None) == (3, 5)
    exp = np.block([[np.eye(2), np.full((2, 3), 3.0)], [np.zeros((1, 2)), np.array([[1.0, 2, 3]])]])
    np.testing.assert_array_equal(_ev(c), exp)


def test_block_inconsistent_raises() -> None:
    with pytest.raises(RecipeError, match="height"):
        block([[eye(2), eye(3)]]).shape(None)
    with pytest.raises(RecipeError, match="width"):
        block([[eye(2)], [eye(3)]])
    with pytest.raises(RecipeError, match="row 1"):
        block([[eye(2), 0], [0, 0]])
    with pytest.raises(RecipeError, match="column 1"):
        block([[eye(2), 0], [eye(2), 0]])
    with pytest.raises(RecipeError, match="row 0"):
        block([[full(1.0)], [eye(2)]])
    with pytest.raises(RecipeError, match="ragged"):
        block([[eye(2), 0], [eye(2)]])
    with pytest.raises(RecipeError, match="2-D"):
        block([[one_hot(3, 0)]])
    with pytest.raises(RecipeError, match="only the int 0"):
        block([[eye(2), 1]])
    with pytest.raises(RecipeError, match="only the int 0"):
        block([[eye(2), False]])
    with pytest.raises(RecipeError, match="at least one"):
        block([])
    with pytest.raises(RecipeError, match="at least one"):
        block([[]])
    with pytest.raises(RecipeError, match="expected"):
        block([[eye(2)]]).shape((3, 3))


def test_block_json_roundtrip_and_strict() -> None:
    c = block([[eye(2), 0], [0, full(2.0, (1, 1))]])
    d = to_json(c)
    assert d["params"]["rows"][0][1] is None
    assert from_json(d) == c
    assert isinstance(from_json(d), Block)
    bad = to_json(c)
    bad["params"]["rows"][0][1] = 0
    with pytest.raises(RecipeError, match=r"params\.rows\[0\]\[1\]"):
        from_json(bad)
    bad = to_json(c)
    bad["params"]["rows"][1][1]["params"]["value"] = 2
    with pytest.raises(RecipeError, match=r"params\.rows\[1\]\[1\]\.params\.value"):
        from_json(bad)
    bad = to_json(c)
    bad["params"]["rows"] = [[None]]
    with pytest.raises(RecipeError, match="row 0"):
        from_json(bad)
    with pytest.raises(RecipeError, match="list"):
        from_json({"kind": "block", "params": {"rows": "x"}})
    assert c.children() == (eye(2), full(2.0, (1, 1)))


# --------------------------------------------------------------------------- kron


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_kron_matches_numpy(data: st.DataObject) -> None:
    rank = data.draw(st.integers(0, 3))
    sa = tuple(data.draw(st.lists(st.integers(0, 3), min_size=rank, max_size=rank)))
    sb = tuple(data.draw(st.lists(st.integers(0, 3), min_size=rank, max_size=rank)))
    a = np.array(data.draw(st.lists(finite, min_size=math.prod(sa), max_size=math.prod(sa))))
    b = np.array(data.draw(st.lists(finite, min_size=math.prod(sb), max_size=math.prod(sb))))
    a, b = a.reshape(sa), b.reshape(sb)

    def lit(x: np.ndarray) -> object:
        if 0 in x.shape[:-1]:
            return zeros(x.shape)  # nested lists cannot express it; values are all zero
        return literal(x.tolist())

    if 0 in sa[:-1]:
        a = np.zeros(sa)
    if 0 in sb[:-1]:
        b = np.zeros(sb)
    c = kron(lit(a), lit(b))  # type: ignore[arg-type]
    expected = np.kron(a, b) if rank else np.asarray(a * b)
    got = _ev(c)
    assert got.shape == expected.shape
    # Exact: a single IEEE multiply per element, the same as numpy's outer product.
    np.testing.assert_array_equal(got, expected)


def test_kron_validation() -> None:
    with pytest.raises(RecipeError, match="rank"):
        kron(eye(2), one_hot(2, 0))
    with pytest.raises(RecipeError, match="intrinsic shape"):
        kron(full(1.0), eye(2))
    c = kron(eye(2), full(3.0, (1, 2)))
    assert c.shape(None) == (2, 4)
    assert from_json(to_json(c)) == c
    assert isinstance(c, Kron)


# --------------------------------------------------------------------------- givens


@pytest.mark.parametrize(
    ("n", "i", "j", "angle"),
    [(2, 0, 1, 0.3), (5, 3, 1, -2.0), (4, 0, 3, math.pi), (3, 2, 0, 1e-300), (6, 1, 4, 100.0)],
)
def test_givens_orthogonal(n: int, i: int, j: int, angle: float) -> None:
    g = givens(n, i, j, angle).evaluate((n, n))
    gram = (g.T @ g).numpy()
    np.testing.assert_allclose(gram, np.eye(n), rtol=0, atol=4 * EPS)
    c, s = cr_cos_sin(angle)  # correctly rounded (checked against mpmath in test_crtrig)
    assert abs(c - math.cos(angle)) <= math.ulp(c)
    assert abs(s - math.sin(angle)) <= math.ulp(s)
    ref = torch.zeros((n, n), dtype=torch.float64)
    for r in range(n):
        for k in range(n):
            if (r, k) in ((i, i), (j, j)):
                ref[r, k] = c
            elif (r, k) == (i, j):
                ref[r, k] = -s
            elif (r, k) == (j, i):
                ref[r, k] = s
            elif r == k:
                ref[r, k] = 1.0
    assert torch.equal(_bits(g), _bits(ref))


def test_givens_validation_and_json() -> None:
    for args in [(3, 1, 1, 0.5), (3, 0, 3, 0.5), (3, -1, 0, 0.5), (3, 0, 1, math.inf)]:
        with pytest.raises(RecipeError):
            givens(*args)
    with pytest.raises(RecipeError):
        givens(3, 0, 1, math.nan)
    c = givens(3, 0, 2, 0.25)
    assert from_json(to_json(c)) == c
    assert c.free_constants() == (0.25,)
    assert isinstance(c, Givens)


# --------------------------------------------------------------------------- dft


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 16, 33])
@pytest.mark.parametrize("norm", ["backward", "ortho"])
def test_dft_matches_numpy_fft(n: int, norm: str) -> None:
    re = dft(n, "real", norm)  # type: ignore[arg-type]
    im = dft(n, "imag", norm)  # type: ignore[arg-type]
    assert re.shape(None) == (n, n)
    if n == 0:
        assert re.evaluate((0, 0)).shape == (0, 0)
        return
    m = _ev(re) + 1j * _ev(im)
    ref = np.fft.fft(np.eye(n), axis=0, norm=norm)
    np.testing.assert_allclose(m, ref, rtol=0, atol=8 * n * EPS)
    x = np.random.default_rng(n).standard_normal(n)
    np.testing.assert_allclose(m @ x, np.fft.fft(x, norm=norm), rtol=0, atol=8 * n * EPS * 8)


def test_dft_angle_reduction_exact() -> None:
    n = 10**4
    re = dft(n, "real", "backward").evaluate((n, n))
    im = dft(n, "imag", "backward").evaluate((n, n))
    rng = np.random.default_rng(0)
    entries = [(n - 1, n - 1), (9999, 9998), (5000, 2), (1, 1), (0, 7), (7, 0), (2500, 1)]
    entries += [tuple(int(v) for v in rng.integers(0, n, 2)) for _ in range(200)]
    for j, k in entries:
        res = (j * k) % n  # the exact integer residue, never a float j*k
        c, s = cr_cos_sin_turns(res, n)
        assert re[j, k].item() == c
        assert im[j, k].item() == 0.0 - s
        ref = 2 * math.pi * res / n
        assert abs(c - math.cos(ref)) <= 4 * math.ulp(1.0)
    assert im[2500, 1].item() == -1.0  # quarter turn: exact
    assert re[2500, 1].item() == 0.0
    # Entries with equal residues are bit-identical (the matrix is exactly symmetric).
    assert torch.equal(_bits(re), _bits(re.T))
    del re, im


def test_dft_validation_and_json() -> None:
    with pytest.raises(RecipeError):
        dft(3, "both", "backward")  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        dft(3, "real", "forward")  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        dft(-1, "real", "backward")
    c = dft(5, "imag", "ortho")
    assert from_json(to_json(c)) == c
    assert c.free_constants() == ()
    assert isinstance(c, Dft)
    one = dft(1, "real", "ortho").evaluate((1, 1))
    assert one.item() == 1.0


def test_dft_ortho_single_scale() -> None:
    n = 6
    back = dft(n, "real", "backward").evaluate((n, n))
    ortho = dft(n, "real", "ortho").evaluate((n, n))
    scale = 1 / math.sqrt(n)
    assert torch.equal(_bits(ortho), _bits(back * scale))


def test_transcendental_flags() -> None:
    from arah.recipe import FromFunction, Imported

    # Correctly rounded in pure Python: portable, so not transcendental.
    assert Givens.transcendental is False
    assert Dft.transcendental is False
    assert givens(3, 0, 1, 0.5).rebuild_bit_exact
    assert dft(4, "imag").rebuild_bit_exact
    assert Block.transcendental is False
    assert Kron.transcendental is False
    assert Imported.transcendental is False
    assert FromFunction.user_code is True
