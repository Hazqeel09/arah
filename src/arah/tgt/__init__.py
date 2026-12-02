"""Hardware target profiling, roofline ceilings, exact DAG live-buffer scheduling, and
step-aware mixed-precision planning (TGT).

Uses PEP 562 lazy exports so importing ``arah.tgt`` never eagerly loads submodules,
``arah.store``, ``torch``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.tgt.profile import (
        TARGET_PRESETS,
        BottleneckKind,
        ModelProfileReport,
        ModuleProfile,
        PreflightBudgetReport,
        TargetProfile,
        get_target_preset,
        preflight_budget,
        profile_model_on_target,
    )
    from arah.tgt.roofline import (
        AmdahlBound,
        RooflineBottleneck,
        RooflineResult,
        SpeculativeDecodingPlan,
        SuccessiveHalvingPlan,
        SuccessiveHalvingRound,
        amdahl_speedup_bound,
        roofline_analysis,
        speculative_decoding_plan,
        successive_halving_budget,
    )
    from arah.tgt.schedule import (
        DTYPE_UNIT_ROUNDOFF,
        DAGNode,
        DAGScheduleResult,
        StepPrecisionSchedule,
        StepPrecisionSpec,
        minimum_live_buffer_schedule,
        plan_step_aware_precision,
    )

__all__ = [
    "DTYPE_UNIT_ROUNDOFF",
    "TARGET_PRESETS",
    "AmdahlBound",
    "BottleneckKind",
    "DAGNode",
    "DAGScheduleResult",
    "ModelProfileReport",
    "ModuleProfile",
    "PreflightBudgetReport",
    "RooflineBottleneck",
    "RooflineResult",
    "SpeculativeDecodingPlan",
    "StepPrecisionSchedule",
    "StepPrecisionSpec",
    "SuccessiveHalvingPlan",
    "SuccessiveHalvingRound",
    "TargetProfile",
    "amdahl_speedup_bound",
    "get_target_preset",
    "minimum_live_buffer_schedule",
    "plan_step_aware_precision",
    "preflight_budget",
    "profile_model_on_target",
    "roofline_analysis",
    "speculative_decoding_plan",
    "successive_halving_budget",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # profile
    "TARGET_PRESETS": ("arah.tgt.profile", "TARGET_PRESETS"),
    "BottleneckKind": ("arah.tgt.profile", "BottleneckKind"),
    "ModelProfileReport": ("arah.tgt.profile", "ModelProfileReport"),
    "ModuleProfile": ("arah.tgt.profile", "ModuleProfile"),
    "PreflightBudgetReport": ("arah.tgt.profile", "PreflightBudgetReport"),
    "TargetProfile": ("arah.tgt.profile", "TargetProfile"),
    "get_target_preset": ("arah.tgt.profile", "get_target_preset"),
    "preflight_budget": ("arah.tgt.profile", "preflight_budget"),
    "profile_model_on_target": ("arah.tgt.profile", "profile_model_on_target"),
    # roofline
    "AmdahlBound": ("arah.tgt.roofline", "AmdahlBound"),
    "RooflineBottleneck": ("arah.tgt.roofline", "RooflineBottleneck"),
    "RooflineResult": ("arah.tgt.roofline", "RooflineResult"),
    "SpeculativeDecodingPlan": ("arah.tgt.roofline", "SpeculativeDecodingPlan"),
    "SuccessiveHalvingPlan": ("arah.tgt.roofline", "SuccessiveHalvingPlan"),
    "SuccessiveHalvingRound": ("arah.tgt.roofline", "SuccessiveHalvingRound"),
    "amdahl_speedup_bound": ("arah.tgt.roofline", "amdahl_speedup_bound"),
    "roofline_analysis": ("arah.tgt.roofline", "roofline_analysis"),
    "speculative_decoding_plan": ("arah.tgt.roofline", "speculative_decoding_plan"),
    "successive_halving_budget": ("arah.tgt.roofline", "successive_halving_budget"),
    # schedule
    "DTYPE_UNIT_ROUNDOFF": ("arah.tgt.schedule", "DTYPE_UNIT_ROUNDOFF"),
    "DAGNode": ("arah.tgt.schedule", "DAGNode"),
    "DAGScheduleResult": ("arah.tgt.schedule", "DAGScheduleResult"),
    "StepPrecisionSchedule": ("arah.tgt.schedule", "StepPrecisionSchedule"),
    "StepPrecisionSpec": ("arah.tgt.schedule", "StepPrecisionSpec"),
    "minimum_live_buffer_schedule": ("arah.tgt.schedule", "minimum_live_buffer_schedule"),
    "plan_step_aware_precision": ("arah.tgt.schedule", "plan_step_aware_precision"),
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
