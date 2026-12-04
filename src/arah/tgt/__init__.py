"""Hardware target profiling, roofline ceilings, exact DAG live-buffer & real-time anytime
scheduling, step-aware mixed-precision planning, and formal tensor-kernel verification (TGT).

Uses PEP 562 lazy exports so importing ``arah.tgt`` never eagerly loads submodules,
``arah.store``, ``torch``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.tgt.kernel_verify import (
        FORMAT_SPECS,
        ArchKernelReadinessReport,
        ConcurrencyViolation,
        FloatFormatSpec,
        FootprintViolation,
        IndexArithmeticCertificate,
        IndexRange,
        IndexViolation,
        KernelGeometrySpec,
        KernelNumericsCertificate,
        NonFiniteEncoding,
        NumericsViolation,
        PipelineDRFDLFCertificate,
        ScaleUpcastAudit,
        SeverityLevel,
        TileAction,
        TileActionKind,
        TileFootprintCertificate,
        TileMemorySpace,
        TileMemorySpec,
        audit_arch_kernel_readiness,
        certify_index_arithmetic,
        certify_kernel_numerics,
        certify_tile_memory_footprint,
        resolve_float_format,
        verify_pipeline_drf_dlf,
    )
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
        AnytimeLockstepReport,
        DAGNode,
        DAGScheduleResult,
        StepPrecisionSchedule,
        StepPrecisionSpec,
        minimum_live_buffer_schedule,
        plan_step_aware_precision,
        realtime_anytime_schedule,
    )

__all__ = [
    "DTYPE_UNIT_ROUNDOFF",
    "FORMAT_SPECS",
    "TARGET_PRESETS",
    "AmdahlBound",
    "AnytimeLockstepReport",
    "ArchKernelReadinessReport",
    "BottleneckKind",
    "ConcurrencyViolation",
    "DAGNode",
    "DAGScheduleResult",
    "FloatFormatSpec",
    "FootprintViolation",
    "IndexArithmeticCertificate",
    "IndexRange",
    "IndexViolation",
    "KernelGeometrySpec",
    "KernelNumericsCertificate",
    "ModelProfileReport",
    "ModuleProfile",
    "NonFiniteEncoding",
    "NumericsViolation",
    "PipelineDRFDLFCertificate",
    "PreflightBudgetReport",
    "RooflineBottleneck",
    "RooflineResult",
    "ScaleUpcastAudit",
    "SeverityLevel",
    "SpeculativeDecodingPlan",
    "StepPrecisionSchedule",
    "StepPrecisionSpec",
    "SuccessiveHalvingPlan",
    "SuccessiveHalvingRound",
    "TargetProfile",
    "TileAction",
    "TileActionKind",
    "TileFootprintCertificate",
    "TileMemorySpace",
    "TileMemorySpec",
    "amdahl_speedup_bound",
    "audit_arch_kernel_readiness",
    "certify_index_arithmetic",
    "certify_kernel_numerics",
    "certify_tile_memory_footprint",
    "get_target_preset",
    "minimum_live_buffer_schedule",
    "plan_step_aware_precision",
    "preflight_budget",
    "profile_model_on_target",
    "realtime_anytime_schedule",
    "resolve_float_format",
    "roofline_analysis",
    "speculative_decoding_plan",
    "successive_halving_budget",
    "verify_pipeline_drf_dlf",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # kernel_verify
    "FORMAT_SPECS": ("arah.tgt.kernel_verify", "FORMAT_SPECS"),
    "ArchKernelReadinessReport": ("arah.tgt.kernel_verify", "ArchKernelReadinessReport"),
    "ConcurrencyViolation": ("arah.tgt.kernel_verify", "ConcurrencyViolation"),
    "FloatFormatSpec": ("arah.tgt.kernel_verify", "FloatFormatSpec"),
    "FootprintViolation": ("arah.tgt.kernel_verify", "FootprintViolation"),
    "IndexArithmeticCertificate": ("arah.tgt.kernel_verify", "IndexArithmeticCertificate"),
    "IndexRange": ("arah.tgt.kernel_verify", "IndexRange"),
    "IndexViolation": ("arah.tgt.kernel_verify", "IndexViolation"),
    "KernelGeometrySpec": ("arah.tgt.kernel_verify", "KernelGeometrySpec"),
    "KernelNumericsCertificate": ("arah.tgt.kernel_verify", "KernelNumericsCertificate"),
    "NonFiniteEncoding": ("arah.tgt.kernel_verify", "NonFiniteEncoding"),
    "NumericsViolation": ("arah.tgt.kernel_verify", "NumericsViolation"),
    "PipelineDRFDLFCertificate": ("arah.tgt.kernel_verify", "PipelineDRFDLFCertificate"),
    "ScaleUpcastAudit": ("arah.tgt.kernel_verify", "ScaleUpcastAudit"),
    "SeverityLevel": ("arah.tgt.kernel_verify", "SeverityLevel"),
    "TileAction": ("arah.tgt.kernel_verify", "TileAction"),
    "TileActionKind": ("arah.tgt.kernel_verify", "TileActionKind"),
    "TileFootprintCertificate": ("arah.tgt.kernel_verify", "TileFootprintCertificate"),
    "TileMemorySpace": ("arah.tgt.kernel_verify", "TileMemorySpace"),
    "TileMemorySpec": ("arah.tgt.kernel_verify", "TileMemorySpec"),
    "audit_arch_kernel_readiness": ("arah.tgt.kernel_verify", "audit_arch_kernel_readiness"),
    "certify_index_arithmetic": ("arah.tgt.kernel_verify", "certify_index_arithmetic"),
    "certify_kernel_numerics": ("arah.tgt.kernel_verify", "certify_kernel_numerics"),
    "certify_tile_memory_footprint": ("arah.tgt.kernel_verify", "certify_tile_memory_footprint"),
    "resolve_float_format": ("arah.tgt.kernel_verify", "resolve_float_format"),
    "verify_pipeline_drf_dlf": ("arah.tgt.kernel_verify", "verify_pipeline_drf_dlf"),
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
    "AnytimeLockstepReport": ("arah.tgt.schedule", "AnytimeLockstepReport"),
    "DAGNode": ("arah.tgt.schedule", "DAGNode"),
    "DAGScheduleResult": ("arah.tgt.schedule", "DAGScheduleResult"),
    "StepPrecisionSchedule": ("arah.tgt.schedule", "StepPrecisionSchedule"),
    "StepPrecisionSpec": ("arah.tgt.schedule", "StepPrecisionSpec"),
    "minimum_live_buffer_schedule": ("arah.tgt.schedule", "minimum_live_buffer_schedule"),
    "plan_step_aware_precision": ("arah.tgt.schedule", "plan_step_aware_precision"),
    "realtime_anytime_schedule": ("arah.tgt.schedule", "realtime_anytime_schedule"),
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
