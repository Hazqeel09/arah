"""Epoch-like authoring runner, exploratory branches, deterministic bounded LLM brief, and
behavioral ``git-bisect`` over commit history (``arah.run``).

Uses PEP 562 lazy exports so importing ``arah.run`` never eagerly loads submodules,
``arah.store``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.run.bisect import (
        BisectResult,
        BisectStep,
        NoisyBisectBudgetReport,
        bisect_regression,
        bisect_store_commits,
        noisy_bisect_budget,
    )
    from arah.run.brief import (
        BriefAction,
        EpochBrief,
        build_epoch_brief,
    )
    from arah.run.loop import (
        DEFAULT_EDIT_FAMILIES,
        ActionRecommendation,
        AuthoringRun,
        EditFamilyPrior,
        EpochAction,
        EpochRecord,
        NextAction,
        ParetoCommitMode,
        Pathway,
        RunLimits,
        RunSummary,
        UCB1EditPrior,
        UCB1RegretReport,
        submodular_greedy_bound,
    )
    from arah.src_comp.mcp_server import run_authoring_loop

__all__ = [
    "DEFAULT_EDIT_FAMILIES",
    "ActionRecommendation",
    "AuthoringRun",
    "BisectResult",
    "BisectStep",
    "BriefAction",
    "EditFamilyPrior",
    "EpochAction",
    "EpochBrief",
    "EpochRecord",
    "NextAction",
    "NoisyBisectBudgetReport",
    "ParetoCommitMode",
    "Pathway",
    "RunLimits",
    "RunSummary",
    "UCB1EditPrior",
    "UCB1RegretReport",
    "bisect_regression",
    "bisect_store_commits",
    "build_epoch_brief",
    "noisy_bisect_budget",
    "run_authoring_loop",
    "submodular_greedy_bound",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # loop
    "DEFAULT_EDIT_FAMILIES": ("arah.run.loop", "DEFAULT_EDIT_FAMILIES"),
    "ActionRecommendation": ("arah.run.loop", "ActionRecommendation"),
    "AuthoringRun": ("arah.run.loop", "AuthoringRun"),
    "EditFamilyPrior": ("arah.run.loop", "EditFamilyPrior"),
    "EpochAction": ("arah.run.loop", "EpochAction"),
    "EpochRecord": ("arah.run.loop", "EpochRecord"),
    "NextAction": ("arah.run.loop", "NextAction"),
    "ParetoCommitMode": ("arah.run.loop", "ParetoCommitMode"),
    "Pathway": ("arah.run.loop", "Pathway"),
    "RunLimits": ("arah.run.loop", "RunLimits"),
    "RunSummary": ("arah.run.loop", "RunSummary"),
    "UCB1EditPrior": ("arah.run.loop", "UCB1EditPrior"),
    "UCB1RegretReport": ("arah.run.loop", "UCB1RegretReport"),
    "run_authoring_loop": ("arah.src_comp.mcp_server", "run_authoring_loop"),
    "submodular_greedy_bound": ("arah.run.loop", "submodular_greedy_bound"),
    # brief
    "BriefAction": ("arah.run.brief", "BriefAction"),
    "EpochBrief": ("arah.run.brief", "EpochBrief"),
    "build_epoch_brief": ("arah.run.brief", "build_epoch_brief"),
    # bisect
    "BisectResult": ("arah.run.bisect", "BisectResult"),
    "BisectStep": ("arah.run.bisect", "BisectStep"),
    "NoisyBisectBudgetReport": ("arah.run.bisect", "NoisyBisectBudgetReport"),
    "bisect_regression": ("arah.run.bisect", "bisect_regression"),
    "bisect_store_commits": ("arah.run.bisect", "bisect_store_commits"),
    "noisy_bisect_budget": ("arah.run.bisect", "noisy_bisect_budget"),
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
