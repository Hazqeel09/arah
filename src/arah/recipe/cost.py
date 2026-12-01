"""Static evaluation cost of a construction or recipe, and the budget it is checked against.

:meth:`Construction.cost <arah.recipe.base.Construction.cost>` and
:meth:`Recipe.cost <arah.recipe.Recipe.cost>` estimate, from the tree's structure alone
(nothing is evaluated), an upper bound on

* ``peak_bytes``: the largest amount of tensor memory evaluation holds at once, counting
  the float64 output, every intermediate the tree keeps alive, index scratch and the
  final cast;
* ``element_ops``: the number of elementwise operations (one per element each node
  writes, adds, copies or casts), plus a weighted count for pure-Python work such as the
  correctly rounded cosines of ``dft``.

The estimates are conservative for every built-in kind. They do not cover what a user
function (``from_function``) does internally beyond returning its output, nor the CPU
allocator's own overhead.

:class:`EvalBudget` bounds both numbers. :meth:`Recipe.materialize
<arah.recipe.Recipe.materialize>`, :func:`arah.load` and :func:`arah.verify` check the
estimate against the budget before evaluating anything and raise
:class:`~arah.errors.BudgetError` when it is exceeded. The default budget is relative to the
recipe's output: ``peak_bytes <= 4 * output_float64_bytes + 256 MiB`` and
``element_ops <= max(64 * numel + 1_000_000, 1e10)``. Memory is the hard limit; the ops
limit only stops runaway work (1e10 elementwise passes are seconds). :func:`arah.load` and
:func:`arah.verify` also cap the summed ops of all records (:func:`aggregate_ops_limit`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from arah.errors import BudgetError

__all__ = [
    "AGGREGATE_OPS_FLOOR",
    "AGGREGATE_OPS_PER_ELEMENT",
    "DEFAULT_OPS_FLOOR",
    "DEFAULT_OPS_PER_ELEMENT",
    "DEFAULT_OPS_SLACK",
    "DEFAULT_PEAK_FACTOR",
    "DEFAULT_PEAK_SLACK_BYTES",
    "EvalBudget",
    "EvalCost",
    "aggregate_ops_limit",
    "check_count",
]

DEFAULT_PEAK_FACTOR = 4
"""Default ``peak_bytes`` limit: this many float64 copies of the output, plus slack."""
DEFAULT_PEAK_SLACK_BYTES = 256 * 1024 * 1024
"""Default ``peak_bytes`` slack (covers small tensors and bounded scratch)."""
DEFAULT_OPS_PER_ELEMENT = 64
"""Default ``element_ops`` limit: this many operations per output element, plus slack."""
DEFAULT_OPS_SLACK = 1_000_000
"""Default ``element_ops`` slack."""
DEFAULT_OPS_FLOOR = 10**10
"""The default ``element_ops`` limit is never below this (elementwise passes are cheap:
about 1e10 of them is seconds of work, not a memory risk)."""
AGGREGATE_OPS_PER_ELEMENT = 64
"""Aggregate cap of :func:`arah.load` / :func:`arah.verify` with the default budget: this many
operations per element over all records, plus the floor below."""
AGGREGATE_OPS_FLOOR = 10**11
"""The aggregate cap is never below this."""

_MAX = 2**63 - 1


def check_count(value: object, what: str) -> int:
    """Return ``value`` if it is a non-negative int (bool is not an int); otherwise raise
    :class:`~arah.errors.BudgetError` naming ``what``. Shared by every budget argument."""
    if type(value) is not int or value < 0:
        raise BudgetError(f"{what} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class EvalCost:
    """A static evaluation estimate (see the module docstring); both fields are ints >= 0."""

    peak_bytes: int
    element_ops: int

    def __post_init__(self) -> None:
        check_count(self.peak_bytes, "EvalCost.peak_bytes")
        check_count(self.element_ops, "EvalCost.element_ops")

    def __str__(self) -> str:
        return f"peak {_mib(self.peak_bytes)} and {self.element_ops:,} element operations"

    @staticmethod
    def leaf(numel: int, *, extra_bytes: int = 0, extra_ops: int = 0) -> EvalCost:
        """A node that allocates one float64 output of ``numel`` elements, plus extras."""
        return EvalCost(8 * numel + extra_bytes, numel + extra_ops)


def _mib(n: int) -> str:
    return f"{n / 2**20:,.1f} MiB"


@dataclass(frozen=True)
class EvalBudget:
    """Limits for one evaluation. A field left ``None`` takes its default for the output.

    The defaults are ``peak_bytes = 4 * 8 * numel + 256 MiB`` and
    ``element_ops = max(64 * numel + 1_000_000, 1e10)``, where ``numel`` is the element
    count of the recipe's output (see :meth:`limits`). Pass explicit ints to raise (or
    lower) a limit, or :meth:`unlimited` to disable both.
    """

    peak_bytes: int | None = None
    element_ops: int | None = None

    def __post_init__(self) -> None:
        if self.peak_bytes is not None:
            check_count(self.peak_bytes, "EvalBudget.peak_bytes")
        if self.element_ops is not None:
            check_count(self.element_ops, "EvalBudget.element_ops")

    @classmethod
    def unlimited(cls) -> EvalBudget:
        """A budget nothing exceeds (both limits at ``2**63 - 1``)."""
        return cls(_MAX, _MAX)

    def limits(self, numel: int) -> tuple[int, int]:
        """``(peak_bytes, element_ops)`` limits for an output of ``numel`` elements."""
        peak = (
            self.peak_bytes
            if self.peak_bytes is not None
            else DEFAULT_PEAK_FACTOR * 8 * numel + DEFAULT_PEAK_SLACK_BYTES
        )
        ops = (
            self.element_ops
            if self.element_ops is not None
            else max(DEFAULT_OPS_PER_ELEMENT * numel + DEFAULT_OPS_SLACK, DEFAULT_OPS_FLOOR)
        )
        return peak, ops

    def check(self, cost: EvalCost, shape: tuple[int, ...], what: str) -> None:
        """Raise :class:`~arah.errors.BudgetError` if ``cost`` exceeds the limits for
        ``shape``; ``what`` names the evaluation in the message (and is its ``path``)."""
        numel = math.prod(shape)
        peak, ops = self.limits(numel)
        over = []
        if cost.peak_bytes > peak:
            over.append(f"peak memory {_mib(cost.peak_bytes)} > limit {_mib(peak)}")
        if cost.element_ops > ops:
            over.append(f"{cost.element_ops:,} element operations > limit {ops:,}")
        if over:
            raise BudgetError(
                f"{what} would exceed its evaluation budget ({'; '.join(over)}) for an output "
                f"of shape {shape}; nothing was evaluated",
                code="budget.exceeded",
                path=what,
                hint=f"if this recipe is intended, pass budget=arah.recipe.EvalBudget("
                f"peak_bytes={max(cost.peak_bytes, peak)}, "
                f"element_ops={max(cost.element_ops, ops)}) (or EvalBudget.unlimited()) to "
                "materialize, weight/buffer, load or verify; otherwise simplify the recipe",
            )


def aggregate_ops_limit(total_numel: int) -> int:
    """The cap on the summed ``element_ops`` of every record that :func:`arah.load` or
    :func:`arah.verify` rebuilds under the default budget:
    ``max(64 * total_numel, 1e11)``, so many records within their own limits cannot add up
    to an unbounded amount of work."""
    return max(AGGREGATE_OPS_PER_ELEMENT * total_numel, AGGREGATE_OPS_FLOOR)
