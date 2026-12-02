"""``arah-bench`` tasks, immutable pre-registered scorecards, external WSP adapter, and
harness evaluator (``arah.bench``).

Uses PEP 562 lazy exports so importing ``arah.bench`` never eagerly loads submodules,
``arah.store``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.bench.harness import (
        BenchmarkSuiteReport,
        HarnessOutput,
        HoldoutVerdict,
        TaskRunRecord,
        run_benchmark_suite,
    )
    from arah.bench.scorecard import (
        COMPARATORS,
        TIER_KINDS,
        Comparator,
        GateCriterion,
        GateOutcome,
        PreRegisteredScorecard,
        ScorecardReport,
        TierKind,
        evaluate_scorecard,
    )
    from arah.bench.tasks import (
        EXTERNAL_WSP_KEYS,
        BenchTask,
        ExpectedVerdict,
        ExternalWSPTask,
        SplitName,
        TaskCategory,
        load_external_wsp_tasks,
        make_default_benchmark_suite,
        make_impossible_rank_task,
        make_interacting_fault_task,
        make_memorisable_tiny_task,
        make_null_noise_task,
        make_repairable_linear_task,
    )

__all__ = [
    "COMPARATORS",
    "EXTERNAL_WSP_KEYS",
    "TIER_KINDS",
    "BenchTask",
    "BenchmarkSuiteReport",
    "Comparator",
    "ExpectedVerdict",
    "ExternalWSPTask",
    "GateCriterion",
    "GateOutcome",
    "HarnessOutput",
    "HoldoutVerdict",
    "PreRegisteredScorecard",
    "ScorecardReport",
    "SplitName",
    "TaskCategory",
    "TaskRunRecord",
    "TierKind",
    "evaluate_scorecard",
    "load_external_wsp_tasks",
    "make_default_benchmark_suite",
    "make_impossible_rank_task",
    "make_interacting_fault_task",
    "make_memorisable_tiny_task",
    "make_null_noise_task",
    "make_repairable_linear_task",
    "run_benchmark_suite",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # tasks
    "EXTERNAL_WSP_KEYS": ("arah.bench.tasks", "EXTERNAL_WSP_KEYS"),
    "BenchTask": ("arah.bench.tasks", "BenchTask"),
    "ExpectedVerdict": ("arah.bench.tasks", "ExpectedVerdict"),
    "ExternalWSPTask": ("arah.bench.tasks", "ExternalWSPTask"),
    "SplitName": ("arah.bench.tasks", "SplitName"),
    "TaskCategory": ("arah.bench.tasks", "TaskCategory"),
    "load_external_wsp_tasks": ("arah.bench.tasks", "load_external_wsp_tasks"),
    "make_default_benchmark_suite": ("arah.bench.tasks", "make_default_benchmark_suite"),
    "make_impossible_rank_task": ("arah.bench.tasks", "make_impossible_rank_task"),
    "make_interacting_fault_task": ("arah.bench.tasks", "make_interacting_fault_task"),
    "make_memorisable_tiny_task": ("arah.bench.tasks", "make_memorisable_tiny_task"),
    "make_null_noise_task": ("arah.bench.tasks", "make_null_noise_task"),
    "make_repairable_linear_task": ("arah.bench.tasks", "make_repairable_linear_task"),
    # scorecard
    "COMPARATORS": ("arah.bench.scorecard", "COMPARATORS"),
    "TIER_KINDS": ("arah.bench.scorecard", "TIER_KINDS"),
    "Comparator": ("arah.bench.scorecard", "Comparator"),
    "GateCriterion": ("arah.bench.scorecard", "GateCriterion"),
    "GateOutcome": ("arah.bench.scorecard", "GateOutcome"),
    "PreRegisteredScorecard": ("arah.bench.scorecard", "PreRegisteredScorecard"),
    "ScorecardReport": ("arah.bench.scorecard", "ScorecardReport"),
    "TierKind": ("arah.bench.scorecard", "TierKind"),
    "evaluate_scorecard": ("arah.bench.scorecard", "evaluate_scorecard"),
    # harness
    "BenchmarkSuiteReport": ("arah.bench.harness", "BenchmarkSuiteReport"),
    "HarnessOutput": ("arah.bench.harness", "HarnessOutput"),
    "HoldoutVerdict": ("arah.bench.harness", "HoldoutVerdict"),
    "TaskRunRecord": ("arah.bench.harness", "TaskRunRecord"),
    "run_benchmark_suite": ("arah.bench.harness", "run_benchmark_suite"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
