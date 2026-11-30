"""Tests for arah.recipe.base: the construction algebra, registry and JSON form."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from hypothesis import find, given, settings

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import RecipeError
from arah.recipe import (
    Add,
    Construction,
    Neg,
    Scale,
    Transpose,
    base,
    diag,
    eye,
    from_json,
    full,
    literal,
    one_hot,
    permutation,
    register,
    registered_kinds,
    to_json,
    zeros,
)

from .strategies import covered_kinds, import_resolver, shaped_constructions


def assert_same_tensor(a: torch.Tensor, b: torch.Tensor) -> None:
    """Bitwise equal (evaluate canonicalizes every NaN, so NaNs compare exactly too)."""
    assert a.shape == b.shape
    assert a.dtype == b.dtype == torch.float64
    assert torch.equal(a.view(torch.int64), b.view(torch.int64))


def test_strategies_cover_every_registered_kind() -> None:
    assert covered_kinds() == frozenset(registered_kinds())


def _kinds(c: Construction) -> set[str]:
    out = {c.kind}
    for ch in c.children():
        out |= _kinds(ch)
    return out


@pytest.mark.parametrize("kind", registered_kinds())
def test_strategy_draws_kind(kind: str) -> None:
    find(
        shaped_constructions(),
        lambda p: kind in _kinds(p[0]),
        settings=settings(database=None, max_examples=500, derandomize=True),
    )


@settings(max_examples=300, deadline=None)
@given(shaped_constructions())
def test_json_roundtrip_all(pair: tuple[Construction, tuple[int, ...]]) -> None:
    c, shape = pair
    d = to_json(c)
    resolve = import_resolver(c)
    back = from_json(d, resolve_import=resolve)
    assert back == c
    assert hash(back) == hash(c)
    # Through canonical text as well (new NaN objects, exact floats).
    text = canonical_dumps(d)
    again = from_json(canonical_loads(text), resolve_import=resolve)
    assert again == c
    assert canonical_dumps(to_json(again)) == text
    assert c.shape(shape) == shape
    v = c.evaluate(shape)
    assert_same_tensor(back.evaluate(shape), v)
    assert_same_tensor(again.evaluate(shape), v)


@settings(max_examples=100, deadline=None)
@given(shaped_constructions())
def test_evaluate_is_float64_cpu(pair: tuple[Construction, tuple[int, ...]]) -> None:
    c, shape = pair
    v = c.evaluate(shape)
    assert v.dtype == torch.float64
    assert v.device.type == "cpu"
    assert tuple(v.shape) == shape
    assert v.is_contiguous()
    assert not v.requires_grad


def test_shape_inference_errors() -> None:
    with pytest.raises(RecipeError, match="cannot infer"):
        full(1.0).shape(None)
    with pytest.raises(RecipeError, match="cannot infer"):
        (zeros() + full(2.0)).shape(None)
    with pytest.raises(RecipeError):
        eye(3).shape((4, 4))
    with pytest.raises(RecipeError):
        eye(3).evaluate((4, 4))
    assert eye(3).shape(None) == (3, 3)
    assert full(1.0).shape((2, 5)) == (2, 5)
    assert (zeros() + eye(2)).shape(None) == (2, 2)
    assert (eye(2) + zeros()).shape(None) == (2, 2)


def test_bad_expected_shape_raises() -> None:
    for bad in [(-1,), (True,), (1.0,), "ab", 3]:
        with pytest.raises(RecipeError):
            zeros().shape(bad)  # type: ignore[arg-type]


def test_scalar_only_multiplication() -> None:
    with pytest.raises(TypeError):
        eye(2) * eye(2)  # type: ignore[operator]
    with pytest.raises(TypeError):
        eye(2) * True  # type: ignore[operator]
    with pytest.raises(TypeError):
        eye(2) + 1.0  # type: ignore[operator]
    assert 2 * eye(2) == Scale(2.0, eye(2))
    assert eye(2) * np.float32(0.5) == Scale(0.5, eye(2))
    assert eye(2) * np.int64(3) == Scale(3.0, eye(2))
    assert torch.equal((eye(2) * 3).evaluate((2, 2)), 3 * torch.eye(2, dtype=torch.float64))


def test_multiplication_by_inexact_int_raises() -> None:
    with pytest.raises(RecipeError, match="exactly"):
        eye(2) * (2**53 + 1)
    with pytest.raises(RecipeError):
        eye(2) * (10**400)


def test_operators() -> None:
    a, b = eye(2), full(1.5, (2, 2))
    assert a + b == Add((a, b))
    assert a - b == Add((a, Neg(b)))
    assert -a == Neg(a)
    m = literal([[1, 2, 3], [4, 5, 6]])
    assert Transpose(m, (1, 0)) == m.T
    assert m.T.shape(None) == (3, 2)
    np.testing.assert_array_equal(
        m.T.evaluate((3, 2)).numpy(), np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64).T
    )
    np.testing.assert_array_equal(
        (a - b).evaluate((2, 2)).numpy(), np.eye(2) - np.full((2, 2), 1.5)
    )
    assert zeros().T.shape((3, 4)) == (3, 4)


def test_transpose_2d_only() -> None:
    with pytest.raises(RecipeError, match="2-D"):
        _ = one_hot(3, 1).T
    with pytest.raises(RecipeError, match="2-D"):
        _ = zeros((2, 2, 2)).T


def test_transpose_dims_validated() -> None:
    with pytest.raises(RecipeError):
        Transpose(eye(2), (0, 0))
    with pytest.raises(RecipeError):
        Transpose(eye(2), (0, 1, 2)).shape(None)
    with pytest.raises(RecipeError):
        Transpose(zeros(), (1, 0)).shape((2, 2, 2))
    t = Transpose(literal([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]), (2, 0, 1))
    ref = np.array([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]).transpose(2, 0, 1)
    assert t.shape(None) == ref.shape
    np.testing.assert_array_equal(t.evaluate(ref.shape).numpy(), ref)


def test_add_shape_mismatch_raises() -> None:
    with pytest.raises(RecipeError):
        (eye(2) + eye(3)).shape(None)
    with pytest.raises(RecipeError):
        (eye(2) + eye(2)).shape((3, 3))
    with pytest.raises(RecipeError):
        (zeros((2,)) + zeros()).evaluate((3,))


def test_free_constants() -> None:
    c = 0.5 * eye(2) + full(1.5, (2, 2))
    assert c.free_constants() == (0.5, 1.5)
    assert eye(3, 4, 1).free_constants() == ()
    assert one_hot(3, 1).free_constants() == ()
    assert literal([[1, 2], [3, 4]]).free_constants() == (1.0, 2.0, 3.0, 4.0)
    assert diag([1.0, -2.0]).free_constants() == (1.0, -2.0)
    nc = full(math.nan).free_constants()
    assert len(nc) == 1
    assert math.isnan(nc[0])
    assert full(-math.inf).free_constants() == (-math.inf,)


def test_children() -> None:
    a, b = eye(2), full(1.0)
    assert Add((a, b)).children() == (a, b)
    assert Scale(2.0, a).children() == (a,)
    assert Neg(a).children() == (a,)
    assert a.children() == ()


def test_equality_and_hash() -> None:
    assert eye(3) == eye(3, 3) == eye(3, 3, 0)
    assert hash(eye(3)) == hash(eye(3, 3))
    assert eye(3) != eye(3, k=1)
    assert full(0.0) != full(-0.0)  # bit-different authored values
    assert full(math.nan) == full(float("nan"))
    assert hash(full(math.nan)) == hash(full(float("nan")))
    assert full(1.0) != zeros()
    assert len({eye(2), eye(2), 2 * eye(2), 2 * eye(2)}) == 2
    assert eye(2) != "eye"


def test_unknown_kind_raises() -> None:
    with pytest.raises(RecipeError, match="unknown"):
        from_json({"kind": "nope", "params": {}})


def test_duplicate_register_raises() -> None:
    with pytest.raises(RecipeError, match="already registered"):

        @register
        @dataclass(frozen=True, eq=False)
        class Dup(Construction):
            kind: ClassVar[str] = "zeros"

            def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
                return expected

            def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
                return torch.zeros(shape, dtype=torch.float64)

            def params(self) -> dict[str, Any]:
                return {}


@pytest.mark.parametrize("kind", ["Bad", "1x", "", "a-b", "a b"])
def test_register_rejects_bad_kind(kind: str) -> None:
    bad_kind = kind
    with pytest.raises(RecipeError, match="snake_case"):

        @register
        @dataclass(frozen=True, eq=False)
        class Bad(Construction):
            kind: ClassVar[str] = bad_kind

            def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
                return expected

            def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
                return torch.zeros(shape, dtype=torch.float64)

            def params(self) -> dict[str, Any]:
                return {}


def test_register_requires_frozen_dataclass_with_base_eq() -> None:
    class NotDC(Construction):
        kind: ClassVar[str] = "not_dc_kind"

    with pytest.raises(RecipeError, match="frozen=True"):
        register(NotDC)

    @dataclass(frozen=True)  # eq=True would override structural equality
    class EqDC(Construction):
        kind: ClassVar[str] = "eq_dc_kind"

    with pytest.raises(RecipeError, match="eq=False"):
        register(EqDC)
    assert "not_dc_kind" not in registered_kinds()
    assert "eq_dc_kind" not in registered_kinds()


def test_evaluate_contract_enforced() -> None:
    @dataclass(frozen=True, eq=False)
    class Wrong(Construction):
        kind: ClassVar[str] = "wrong_unregistered"
        mode: str = "dtype"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return expected

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            if self.mode == "dtype":
                return torch.zeros(shape, dtype=torch.float32)
            if self.mode == "shape":
                return torch.zeros((1, *shape), dtype=torch.float64)
            if self.mode == "contig":
                return torch.zeros((shape[1], shape[0]), dtype=torch.float64).t()
            return torch.zeros(shape, dtype=torch.float64, requires_grad=True)

        def params(self) -> dict[str, Any]:
            return {"mode": self.mode}

    for mode in ["dtype", "shape", "contig", "grad"]:
        with pytest.raises(RecipeError):
            Wrong(mode).evaluate((2, 3))


@pytest.mark.parametrize(
    ("d", "path"),
    [
        ("eye", "<root>"),
        ({"kind": "eye"}, "<root>"),
        ({"kind": "eye", "params": {"n": 2, "m": 2, "k": 0}, "x": 1}, "<root>"),
        ({"kind": 3, "params": {}}, "kind"),
        ({"kind": "eye", "params": []}, "params"),
        ({"kind": "eye", "params": {"n": 2, "m": 2}}, "params"),
        ({"kind": "eye", "params": {"n": 2, "m": 2, "k": 0, "z": 0}}, "params"),
        ({"kind": "eye", "params": {"n": True, "m": 2, "k": 0}}, "params.n"),
        ({"kind": "eye", "params": {"n": 2.0, "m": 2, "k": 0}}, "params.n"),
        ({"kind": "eye", "params": {"n": -1, "m": 2, "k": 0}}, "params.n"),
        ({"kind": "full", "params": {"value": 1, "shape": None}}, "params.value"),
        ({"kind": "full", "params": {"value": True, "shape": None}}, "params.value"),
        ({"kind": "full", "params": {"value": 1.0, "shape": [2, -1]}}, "params.shape[1]"),
        ({"kind": "full", "params": {"value": 1.0, "shape": (2,)}}, "params.shape"),
        ({"kind": "one_hot", "params": {"length": 3, "index": 3}}, "params.index"),
        ({"kind": "permutation", "params": {"perm": [0, 0]}}, "params.perm"),
        ({"kind": "literal", "params": {"values": [[1.0], [2.0, 3.0]]}}, "params.values"),
        ({"kind": "literal", "params": {"values": [1, 2]}}, "params.values[0]"),
        ({"kind": "literal", "params": {"values": [1.0, "x"]}}, "params.values[1]"),
        ({"kind": "diag", "params": {"values": [1.0, 2]}}, "params.values[1]"),
        (
            {"kind": "scale", "params": {"c": 2.0, "x": {"kind": "full", "params": {}}}},
            "params.x.params",
        ),
        (
            {
                "kind": "add",
                "params": {
                    "terms": [
                        {"kind": "scale", "params": {"c": "2", "x": None}},
                        {"kind": "zeros", "params": {"shape": None}},
                    ]
                },
            },
            "params.terms[0].params.c",
        ),
        (
            {
                "kind": "add",
                "params": {
                    "terms": [
                        {"kind": "zeros", "params": {"shape": None}},
                        {"kind": "bogus", "params": {}},
                    ]
                },
            },
            "params.terms[1].kind",
        ),
        (
            {"kind": "add", "params": {"terms": [{"kind": "zeros", "params": {"shape": None}}]}},
            "params.terms",
        ),
        (
            {"kind": "add", "params": {"terms": {"kind": "zeros"}}},
            "params.terms",
        ),
        (
            {"kind": "eye", "params": {"n": 2, "m": 2, "k": 0, 1: 2}},
            "params",
        ),
        (
            {
                "kind": "transpose",
                "params": {
                    "x": {"kind": "eye", "params": {"n": 2, "m": 2, "k": 0}},
                    "dims": [1, 1],
                },
            },
            "params.dims",
        ),
    ],
)
def test_from_json_strict_with_path(d: Any, path: str) -> None:
    with pytest.raises(RecipeError) as ei:
        from_json(d)
    assert str(ei.value).startswith(path + ":"), str(ei.value)


def test_from_json_rejects_noncanonical_eye() -> None:
    # A JSON dict must be exactly what to_json would produce (m is always explicit).
    with pytest.raises(RecipeError):
        from_json({"kind": "eye", "params": {"n": 2, "m": None, "k": 0}})


def test_from_json_deep_nesting_is_recipe_error() -> None:
    d: dict[str, Any] = {"kind": "zeros", "params": {"shape": None}}
    for _ in range(5000):
        d = {"kind": "neg", "params": {"x": d}}
    with pytest.raises(RecipeError, match="deep"):
        from_json(d)


def test_max_depth_bounds_python_built_trees() -> None:
    c: Construction = eye(2)
    for _ in range(base.MAX_DEPTH - 1):
        c = -c
    assert base.depth(c) == base.MAX_DEPTH
    # Every recursive walk works at the limit.
    assert torch.equal(c.evaluate((2, 2)), -torch.eye(2, dtype=torch.float64))
    assert from_json(to_json(c)) == c
    assert hash(c) == hash(from_json(to_json(c)))
    assert c.free_constants() == ()
    with pytest.raises(RecipeError, match="MAX_DEPTH"):
        -c  # noqa: B018
    with pytest.raises(RecipeError, match="MAX_DEPTH"):
        c + eye(2)
    deeper = {"kind": "neg", "params": {"x": to_json(c)}}
    with pytest.raises(RecipeError, match="deep"):
        from_json(deeper)


def test_resolve_import_threaded_to_children(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    @dataclass(frozen=True, eq=False)
    class Probe(Construction):
        kind: ClassVar[str] = "probe"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return expected

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64)

        def params(self) -> dict[str, Any]:
            return {}

        @classmethod
        def _from_params(cls, r: base.ParamReader) -> dict[str, Any]:
            seen.append(r.resolve_import)
            return {}

    monkeypatch.setitem(base._REGISTRY, "probe", Probe)

    def resolver(key: str) -> torch.Tensor:
        raise AssertionError("never called")

    c = Add((Neg(Probe()), Scale(3.0, Transpose(Probe(), (1, 0)))))
    assert from_json(to_json(c), resolve_import=resolver) == c
    assert seen == [resolver, resolver]
    seen.clear()
    from_json(to_json(c))
    assert seen == [None, None]


def test_to_json_is_canonical_able() -> None:
    c = Add((Scale(0.1, Transpose(literal([[1.0, math.inf]]), (1, 0))), diag([math.nan, -0.0])))
    text = canonical_dumps(to_json(c))
    assert from_json(canonical_loads(text)) == c


# --------------------------------------------------------------------------- n-ary add


def test_thousand_term_sum_is_left_deep_bitwise() -> None:
    rng = np.random.default_rng(0)
    vals = [float(x) for x in rng.standard_normal(1000) * 10.0 ** rng.integers(-8, 8, 1000)]
    terms = [full(v, (3,)) for v in vals]
    c = terms[0]
    for t in terms[1:]:
        c = c + t
    assert isinstance(c, Add)
    assert len(c.terms) == 1000
    assert base.depth(c) == 2
    assert sum(terms) == c
    ref = vals[0]
    for v in vals[1:]:
        ref = ref + v
    out = c.evaluate((3,))
    assert torch.equal(
        out.view(torch.int64), torch.full((3,), ref, dtype=torch.float64).view(torch.int64)
    )
    assert from_json(canonical_loads(canonical_dumps(to_json(c)))) == c


def test_add_only_flattens_leading_add() -> None:
    a, b, c = full(1.0), full(1e16), full(-1e16)
    left = a + b + c
    right = a + (b + c)
    assert left == Add((a, b, c))
    assert right == Add((a, Add((b, c))))
    assert left != right
    assert Add((Add((a, b)), c)) == left  # canonicalized in __post_init__
    # Rounding differs, which is why the right-hand Add must stay nested.
    assert left.evaluate((1,)).item() == 0.0
    assert right.evaluate((1,)).item() == 1.0
    assert a - b - c == Add((a, Neg(b), Neg(c)))
    nested = {"kind": "add", "params": {"terms": [to_json(Add((a, b))), to_json(c)]}}
    with pytest.raises(RecipeError, match="canonical"):
        from_json(nested)


def test_radd_accepts_only_int_zero() -> None:
    assert 0 + eye(2) == eye(2)
    for bad in (1, 0.0, False, None):
        with pytest.raises(TypeError):
            bad + eye(2)  # type: ignore[operator]


def test_add_term_shapes() -> None:
    assert Add((zeros(), full(1.0), eye(2))).shape(None) == (2, 2)
    with pytest.raises(RecipeError, match="differ"):
        Add((eye(2), zeros(), eye(3))).shape(None)
    with pytest.raises(RecipeError):
        Add((eye(2),))
    with pytest.raises(RecipeError):
        Add((eye(2), 3.0))  # type: ignore[arg-type]


def test_max_nodes_counts_shared_subtrees() -> None:
    c: Construction = eye(2)
    while base.node_count(c) * 2 + 1 <= base.MAX_NODES:
        c = c + c  # same object twice: a DAG, its tree size doubles
    assert base.depth(c) < 40
    with pytest.raises(RecipeError, match="MAX_NODES"):
        c + c


# --------------------------------------------------------------------------- NaN policy

_CANON_NAN = 0x7FF8000000000000


def _bits(t: torch.Tensor) -> list[int]:
    return [int(x) & 0xFFFFFFFFFFFFFFFF for x in t.reshape(-1).view(torch.int64).tolist()]


def test_nan_canonicalized_everywhere() -> None:
    neg_nan = -math.nan
    payload = np.frombuffer(np.uint64(0x7FF0000000000123).tobytes(), dtype=np.float64)[0]
    assert math.isnan(payload)
    cases = [
        full(neg_nan, (2,)),
        full(float(payload), (2,)),
        literal([neg_nan, float(payload)]),
        diag([neg_nan, float(payload)]).T,
        full(math.inf, (2,)) + full(-math.inf, (2,)),
        -full(math.nan, (2,)),
        Scale(neg_nan, eye(2)),
    ]
    for c in cases:
        s = c.shape(None)
        for d in (c, from_json(canonical_loads(canonical_dumps(to_json(c))))):
            bits = _bits(d.evaluate(s))
            nan_bits = [
                b
                for b in bits
                if (b & 0x7FF0000000000000) == 0x7FF0000000000000 and b & 0xFFFFFFFFFFFFF
            ]
            assert nan_bits, c
            assert all(b == _CANON_NAN for b in nan_bits), (c, [hex(b) for b in nan_bits])
    for v in full(neg_nan).free_constants() + literal([float(payload)]).free_constants():
        assert np.float64(v).view(np.uint64) == _CANON_NAN


# --------------------------------------------------------------------------- generic hooks


def test_overriding_evaluate_or_shape_rejected() -> None:
    with pytest.raises(RecipeError, match="overrides evaluate"):

        @dataclass(frozen=True, eq=False)
        class OverEval(Construction):
            kind: ClassVar[str] = "over_eval"

            def evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:  # type: ignore[misc]
                return torch.zeros(shape)

    with pytest.raises(RecipeError, match="overrides shape"):

        @dataclass(frozen=True, eq=False)
        class OverShape(Construction):
            kind: ClassVar[str] = "over_shape"

            def shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...]:  # type: ignore[misc]
                return ()

    @dataclass(frozen=True, eq=False)
    class Patched(Construction):
        kind: ClassVar[str] = "patched_kind"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return expected

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64)

        def params(self) -> dict[str, Any]:
            return {}

    Patched.evaluate = lambda self, shape: torch.zeros(shape)  # type: ignore[method-assign]
    with pytest.raises(RecipeError, match="overrides evaluate"):
        register(Patched)
    assert "patched_kind" not in registered_kinds()


@dataclass(frozen=True, eq=False)
class _Parts(Construction):
    """Unregistered test composite holding children in a tuple of tuples."""

    kind: ClassVar[str] = "parts_test"
    parts: tuple[tuple[Construction, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", tuple(tuple(p) for p in self.parts))

    def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
        return expected

    def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.float64)

    def params(self) -> dict[str, Any]:
        return {"parts": [[to_json(c) for c in p] for p in self.parts]}


def test_tuple_children_flattened_and_bounded_generically() -> None:
    a, b, c = eye(2), full(1.0), zeros()
    p = _Parts(((a, b), (c,)))
    assert p.children() == (a, b, c)
    assert base.depth(p) == 2
    assert base.node_count(p) == 4
    assert (0.5 * _Parts(((full(2.0),),))).free_constants() == (0.5, 2.0)
    deep: Construction = eye(2)
    for _ in range(base.MAX_DEPTH - 1):
        deep = -deep
    with pytest.raises(RecipeError, match="MAX_DEPTH") as ei:
        _Parts(((a,), (b, deep)))
    assert isinstance(ei.value, base.FieldError)
    assert ei.value.field == "parts[1][1]"
    big = Add(tuple(full(float(i)) for i in range(base.MAX_NODES // 2)))
    with pytest.raises(RecipeError, match="MAX_NODES"):
        _Parts(((big, big, big),))


# --------------------------------------------------------------------------- devices / typing


def test_evaluate_ignores_default_device() -> None:
    c = Add((0.5 * eye(3, 4, 1), literal([[1.0, 2.0, 3.0, 4.0]] * 3), full(1.0), zeros()))
    expected = c.evaluate((3, 4))
    with torch.device("meta"):  # scoped: leaves no function mode behind
        cases = [
            c,
            diag([1.0, 2.0]),
            permutation([1, 0]),
            one_hot(3, 1),
            eye(2, 3, -1).T,
            full(math.nan, (2,)),
        ]
        outs = [x.evaluate(x.shape((3, 4)) if x is c else x.shape(None)) for x in cases]
    for o in outs:
        assert o.device.type == "cpu"
    assert torch.equal(outs[0], expected)


def test_evaluate_requires_shape() -> None:
    with pytest.raises(RecipeError, match="resolved shape"):
        eye(2).evaluate(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- fix round 2


def test_builtin_sum_is_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each ``+`` reads the tree stats of its two operands only (no re-walk of the sum so
    far): an operation count, not a timing."""
    terms = [one_hot(4, i % 4) for i in range(20000)]
    reads = [0]
    real = base._tree_stats

    def counted(c: Construction) -> tuple[int, int]:
        reads[0] += 1
        return real(c)

    monkeypatch.setattr(base, "_tree_stats", counted)
    s = sum(terms)
    monkeypatch.undo()
    assert reads[0] <= 2 * len(terms)
    direct = Add(tuple(terms))
    assert s == direct
    assert base.node_count(s) == base.node_count(direct) == 20001
    assert base.depth(s) == 2
    assert torch.equal(s.evaluate((4,)).view(torch.int64), direct.evaluate((4,)).view(torch.int64))


def test_incremental_add_still_bounded() -> None:
    deep: Construction = eye(2)
    for _ in range(base.MAX_DEPTH - 1):
        deep = -deep
    with pytest.raises(RecipeError, match="MAX_DEPTH") as ei:
        (eye(2) + eye(2)) + deep
    assert isinstance(ei.value, base.FieldError)
    assert ei.value.field == "terms[2]"
    big = Add(tuple(full(float(i)) for i in range(base.MAX_NODES - 2)))
    assert base.node_count(big) == base.MAX_NODES - 1
    big = big + full(1.0)
    assert base.node_count(big) == base.MAX_NODES
    with pytest.raises(RecipeError, match="MAX_NODES"):
        big + full(1.0)


_SHARED = torch.tensor([-math.nan, 1.0], dtype=torch.float64)


def test_evaluate_never_mutates_shared_storage() -> None:
    @dataclass(frozen=True, eq=False)
    class Shared(Construction):
        kind: ClassVar[str] = "shared_test"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return (2,)

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return _SHARED

        def params(self) -> dict[str, Any]:
            return {}

    before = _SHARED.view(torch.int64).clone()
    out = Shared().evaluate((2,))
    assert torch.equal(_SHARED.view(torch.int64), before)
    assert int(out.view(torch.int64)[0]) == _CANON_NAN
    assert out.data_ptr() != _SHARED.data_ptr()


def test_child_list_length_checked_before_children() -> None:
    d = {"kind": "add", "params": {"terms": [None] * (base.MAX_NODES + 1)}}
    with pytest.raises(RecipeError, match=r"^params\.terms: .*MAX_NODES"):
        from_json(d)


def test_register_rejects_replaced_post_init() -> None:
    @dataclass(frozen=True, eq=False)
    class Replaced(Construction):
        kind: ClassVar[str] = "replaced_post_init"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return expected

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64)

        def params(self) -> dict[str, Any]:
            return {}

    Replaced.__post_init__ = lambda self: None  # type: ignore[method-assign]
    with pytest.raises(RecipeError, match="__post_init__"):
        register(Replaced)
    assert "replaced_post_init" not in registered_kinds()


def test_bounds_api_exported() -> None:
    import arah.recipe as r

    assert r.MAX_NODES == base.MAX_NODES
    assert r.node_count is base.node_count
    assert r.depth is base.depth
    assert r.MAX_DEPTH == base.MAX_DEPTH


def test_add_mismatch_message_names_terms() -> None:
    with pytest.raises(RecipeError, match=r"terms\[2\] has shape \(3, 3\) but terms\[0\]"):
        Add((eye(2), zeros(), eye(3))).shape(None)
