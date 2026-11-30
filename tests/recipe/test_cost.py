"""Static evaluation cost, the evaluation budget, and Add's O(1)-buffer accumulation."""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap

import pytest
import torch

import arah
import arah.recipe.cost as cost_mod
from arah.errors import BudgetError, RecipeError
from arah.recipe import (
    Add,
    Construction,
    EvalBudget,
    EvalCost,
    Neg,
    Overlay,
    Recipe,
    Region,
    block,
    dft,
    diag,
    eye,
    from_function,
    full,
    givens,
    imported,
    kron,
    literal,
    one_hot,
    permutation,
    zeros,
)
from arah.tensor_id import digest

from ._funcs import ramp

F64 = torch.float64


def _nested(depth: int) -> Construction:
    """``0.5 + (0.5 + (... + 1.0))``: right-nested, so each Add stays its own node."""
    c: Construction = full(1.0)
    for _ in range(depth):
        c = Add((full(0.5), c))
    return c


# --------------------------------------------------------------------------- Add memory


def test_nested_add_cost_does_not_grow_with_depth() -> None:
    shape = (1000,)
    peaks = {d: _nested(d).cost(shape).peak_bytes for d in (1, 10, 100)}
    assert peaks[1] == peaks[10] == peaks[100]
    assert peaks[100] <= 4 * 8 * 1000  # a few float64 buffers, never ~depth of them


_RSS_PROBE = textwrap.dedent(
    """
    import resource, torch, arah
    from arah.recipe import Add, EvalBudget, full
    n = 1_000_000                      # 8 MB per float64 buffer
    c = full(1.0)
    for _ in range(100):
        c = Add((full(0.5), c))
    r = arah.Recipe.of(c, why="x", author="y", dtype=torch.float32, shape=(n,))
    torch.ones(4) + 1                  # warm up the allocator
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    v = r.materialize(budget=EvalBudget.unlimited())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert v[0].item() == 51.0
    print((peak - base) // 1024)
    """
)


def test_nested_add_memory_is_constant_in_a_subprocess() -> None:
    """The review probe: depth-100 right-nested Add over 1M elements used ~785 MB (one
    buffer per level). Now it needs O(1) buffers: well under 20 of them (160 MB)."""
    out = subprocess.run(
        [sys.executable, "-c", _RSS_PROBE], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr
    assert int(out.stdout.strip()) < 160


def _left_to_right(values: list[torch.Tensor]) -> torch.Tensor:
    acc = values[0]
    for v in values[1:]:
        acc = acc + v
    return acc


@pytest.mark.parametrize("heavy_at", [0, 1, 2, 4])
def test_add_rounds_left_to_right_whichever_term_is_heaviest(heavy_at: int) -> None:
    # Values chosen so that every association rounds differently.
    vals = [1e16, 1.0, -1e16, 3.0, 2.0**-30]
    terms: list[Construction] = [full(v) for v in vals]
    # Make one term the heaviest (a nested sum whose value is still vals[heavy_at]).
    terms[heavy_at] = Add((full(vals[heavy_at]), Neg(Add((zeros(), zeros())))))
    c = Add(tuple(terms)) if heavy_at != 0 else Add((Neg(Neg(terms[0])), *terms[1:]))
    assert isinstance(c, Add)
    assert len(c.terms) == 5
    costs = [t.cost((3,)).peak_bytes for t in c.terms]
    assert max(costs) == costs[heavy_at] > min(costs)
    got = c.evaluate((3,))
    want = _left_to_right([torch.full((3,), v, dtype=F64) for v in vals])
    assert digest(got) == digest(want)


def test_add_does_not_mutate_shared_term_storage() -> None:
    t = torch.arange(4, dtype=torch.float32)
    imp = imported(t, "x")
    c = Add((imp, imp, imp))
    assert torch.equal(c.evaluate((4,)), 3 * t.double())
    assert torch.equal(imp.tensor, t)  # the private copy is untouched
    assert torch.equal(c.evaluate((4,)), 3 * t.double())


# --------------------------------------------------------------------------- cost


@pytest.mark.parametrize(
    "c",
    [
        zeros((7, 3)),
        full(2.0, (5,)),
        eye(6, 4, 1),
        diag([1.0, 2.0, 3.0]),
        one_hot(9, 2),
        permutation([2, 0, 1]),
        literal([[1.0, 2.0], [3.0, 4.0]]),
        givens(5, 0, 3, 0.25),
        dft(12, "imag", "ortho"),
        kron(eye(3), full(0.5, (2, 2))),
        block([[eye(2), 0], [0, full(1.0, (3, 3))]]),
        eye(4).T,
        -eye(3),
        0.5 * eye(3) + eye(3),
        imported(torch.ones(3, 2), "src"),
        from_function(ramp, (2, 3)),
    ],
    ids=lambda c: c.kind,
)
def test_cost_covers_the_output_and_is_structural(c: Construction) -> None:
    shape = c.shape(None)
    cost = c.cost()
    n = math.prod(shape)
    assert isinstance(cost, EvalCost)
    assert cost.peak_bytes >= 2 * 8 * n  # output plus NaN-canonicalization headroom
    assert cost.element_ops >= n
    assert c.cost() is cost  # cached per shape


def test_cost_needs_a_shape_for_shape_free() -> None:
    with pytest.raises(RecipeError, match="intrinsic shape"):
        zeros().cost()
    assert zeros().cost((2, 2)).element_ops >= 4
    with pytest.raises(RecipeError):
        eye(2).cost((3, 3))


def test_cost_does_not_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    for cls in (type(eye(1)), type(full(1.0)), Add):
        real = cls._evaluate
        monkeypatch.setattr(
            cls, "_evaluate", lambda self, s, _r=real: calls.append(s) or _r(self, s)
        )
    r = Recipe.of(eye(50) + full(1.0), why="x", author="y", dtype=torch.float32)
    r.cost()
    r.check_budget()
    assert calls == []


def test_cost_override_is_refused() -> None:
    with pytest.raises(RecipeError, match=r"overrides cost\(\)"):

        class Bad(Construction):
            def cost(self, shape: object = None) -> EvalCost:  # type: ignore[override]
                return EvalCost(0, 0)


def test_eval_types_validate() -> None:
    with pytest.raises(BudgetError):
        EvalCost(-1, 0)
    with pytest.raises(BudgetError):
        EvalCost(True, 0)  # bool is not an int count
    with pytest.raises(BudgetError):
        EvalBudget(peak_bytes=1.5)  # type: ignore[arg-type]
    assert EvalBudget().limits(10) == (4 * 8 * 10 + 256 * 2**20, 10**10)
    assert EvalBudget().limits(10**9)[1] == 64 * 10**9 + 1_000_000
    assert EvalBudget(peak_bytes=5).limits(10) == (5, 10**10)
    assert EvalBudget.unlimited().limits(10) == (2**63 - 1, 2**63 - 1)


# --------------------------------------------------------------------------- budget


def _heavy_sum(terms: int) -> Construction:
    return Add(tuple(zeros() for _ in range(terms)))


def test_default_budget_refuses_before_evaluating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost_mod, "DEFAULT_OPS_FLOOR", 0)  # exercise the ops limit itself
    r = Recipe.of(_heavy_sum(60), why="x", author="y", dtype=torch.float32, shape=(512, 512))
    calls: list[object] = []
    real = type(zeros())._evaluate
    monkeypatch.setattr(type(zeros()), "_evaluate", lambda s, sh: calls.append(sh) or real(s, sh))
    with pytest.raises(BudgetError, match="element operations > limit") as info:
        r.materialize()
    assert calls == []
    e = info.value
    assert isinstance(e, RecipeError)
    assert e.code == "budget.exceeded"
    assert "EvalBudget(" in (e.hint or "")
    assert "nothing was evaluated" in str(e)
    out = r.materialize(budget=EvalBudget.unlimited())
    assert calls
    assert bool((out == 0).all())


def test_peak_budget_is_checked() -> None:
    r = Recipe.of(eye(64), why="x", author="y", dtype=torch.float32)
    with pytest.raises(BudgetError, match="peak memory"):
        r.materialize(budget=EvalBudget(peak_bytes=1000))
    with pytest.raises(RecipeError, match="EvalBudget or None"):
        r.materialize(budget=123)  # type: ignore[arg-type]


def test_legit_recipes_pass_the_default_budget() -> None:
    d = 1000
    for c in (
        eye(d),
        full(0.01, (d, d)),
        kron(eye(d // 10), full(0.5, (10, 10))),
        dft(256, "real", "ortho"),
        sum((full(float(i), (d, d)) for i in range(10)), zeros((d, d))),
        block([[eye(500), 0], [0, givens(500, 0, 1, 0.5)]]),
    ):
        r = Recipe.of(c, why="x", author="y", dtype=torch.float32)
        r = r.with_overlay(
            Overlay(Region.parse((slice(0, 10), slice(0, 10)), (d, d)), full(1.0), "patch", "z")
        )
        r.check_budget()
        r.materialize()


def test_authoring_takes_a_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost_mod, "DEFAULT_OPS_FLOOR", 0)
    m = arah.Module()
    with pytest.raises(BudgetError) as info:
        m.w = arah.weight(_heavy_sum(60), why="x", shape=(512, 512))
    assert info.value.path == "records['w'].recipe"
    assert "w" not in arah.records(m)
    m.w = arah.weight(_heavy_sum(60), why="x", shape=(512, 512), budget=EvalBudget.unlimited())
    assert "w" in arah.records(m)
    with pytest.raises(arah.errors.AuthoringError, match="EvalBudget"):
        arah.weight(eye(2), why="x", budget=5)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- chunked cast


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_chunked_cast_is_bit_identical(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    from arah.recipe import _cast

    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 37, generator=g, dtype=F64) * 1000
    x[1, 3] = math.nan
    x[2, 4] = -math.inf
    x[3, 5] = 2.0**-1070
    whole = _cast.cast_exact(x, dtype)
    monkeypatch.setattr(_cast, "CAST_CHUNK_ELEMENTS", 7)
    chunked = _cast.cast_exact(x, dtype)
    assert digest(chunked) == digest(whole)
    assert chunked.shape == x.shape


def test_chunked_cast_refusal_names_the_first_element(monkeypatch: pytest.MonkeyPatch) -> None:
    from arah.recipe import _cast

    monkeypatch.setattr(_cast, "CAST_CHUNK_ELEMENTS", 4)
    x = torch.zeros(3, 5, dtype=F64)
    x[1, 2] = 0.5  # flat index 7: the second chunk
    x[2, 4] = 0.25
    with pytest.raises(RecipeError, match=r"element \(1, 2\) = 0x1\.0+p-1"):
        _cast.cast_exact(x, torch.int8)
    y = torch.zeros(2, 3, dtype=F64)
    y[1, 1] = 1e6  # overflows float16
    with pytest.raises(RecipeError, match=r"element \(1, 1\).*would overflow"):
        _cast.cast_exact(y, torch.float16)
    assert _cast.cast_exact(torch.tensor(3.0, dtype=F64), torch.int8).shape == ()


# --------------------------------------------------------------------------- ruled default


def test_ordinary_heavy_recipes_pass_the_default_budget() -> None:
    """The re-review's examples: wide sums and many full-tensor add overlays are ordinary
    work (hundreds of millions of cheap ops) and pass the default budget."""
    d = 1000
    big_sum = Recipe.of(
        sum((full(float(i), (d, d)) for i in range(100)), zeros((d, d))), why="x", author="y"
    )
    assert big_sum.cost().element_ops > 64 * d * d + 1_000_000  # the old default refused it
    big_sum.check_budget()
    assert big_sum.materialize()[0, 0].item() == float(sum(range(100)))
    edits = Recipe.of(zeros(), why="x", author="y", shape=(d, d)).with_overlays(
        Overlay(Region.parse(..., (d, d)), full(1.0), "bump", "z", op="add") for _ in range(100)
    )
    edits.check_budget()
    assert bool((edits.materialize() == 100.0).all())
    scaled = Recipe.of(
        sum((float(i) * eye(d) for i in range(10)), zeros((d, d))), why="x", author="y"
    )
    scaled.check_budget()
    m = arah.Module()
    m.w = arah.weight(Add(tuple(full(1.0) for _ in range(40))), why="x", shape=(300_000,))
    assert m.w[0].item() == 40.0


def test_add_falls_back_to_written_order_when_a_cost_raises() -> None:
    from dataclasses import dataclass
    from typing import Any, ClassVar

    @dataclass(frozen=True, eq=False)
    class Flaky(Construction):
        kind: ClassVar[str] = "flaky_cost_probe"

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return expected

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.full(shape, 2.0, dtype=F64)

        def params(self) -> dict[str, Any]:
            return {}

        def _cost(self, shape: tuple[int, ...]) -> EvalCost:
            raise ZeroDivisionError("a user's estimate is broken")

    c = Add((full(1.0), Flaky(), full(3.0)))
    assert c._first_term((2,)) == 0  # written order
    assert torch.equal(c.evaluate((2,)), torch.full((2,), 6.0, dtype=F64))
