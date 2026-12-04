"""Capacity diagnostics, controlled capacity-vs-data scaling, 3-axis measurement-noise scaling,
and diagnostic experiment planning.

Uses PEP 562 lazy exports so importing ``arah.cap`` never eagerly loads submodules,
``arah.store``, ``arah.meter``, ``torch``, or POSIX-only modules (off-POSIX safe, zero
import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.cap import noise_scaling
    from arah.cap.diagnose import (
        CapacityDiagnosis,
        CapacityVerdict,
        compute_editability_score,
        diagnose_capacity,
    )
    from arah.cap.noise_scaling import (
        ComputeMultiplierReport,
        NoiseKind,
        NoiseRegime,
        NoiseRobustnessComparison,
        NoiseScalingFit,
        NoiseScalingPoint,
        PowerLawLossFit,
        SamplingVerdict,
        StochasticSamplingDiagnosis,
        ThreeAxisAction,
        ThreeAxisBottleneck,
        ThreeAxisDiagnosis,
        ThreeAxisMallowsReport,
        compare_architecture_noise_robustness,
        compute_multiplier_report,
        diagnose_stochastic_sampling,
        diagnose_three_axis_bottleneck,
        fit_noise_scaling_law,
        probe_noise_scaling,
        three_axis_mallows_audit,
    )
    from arah.cap.planner import (
        DiagnosticExperiment,
        ExperimentRecommendation,
        Hypothesis,
        PlannerAction,
        plan_diagnostic_experiment,
    )
    from arah.cap.scaling import (
        BottleneckKind,
        PowerLawFit,
        ScalingPoint,
        ScalingReport,
        analyze_scaling,
        power_law_extrapolation,
    )

__all__ = [
    "BottleneckKind",
    "CapacityDiagnosis",
    "CapacityVerdict",
    "ComputeMultiplierReport",
    "DiagnosticExperiment",
    "ExperimentRecommendation",
    "Hypothesis",
    "NoiseKind",
    "NoiseRegime",
    "NoiseRobustnessComparison",
    "NoiseScalingFit",
    "NoiseScalingPoint",
    "PlannerAction",
    "PowerLawFit",
    "PowerLawLossFit",
    "SamplingVerdict",
    "ScalingPoint",
    "ScalingReport",
    "StochasticSamplingDiagnosis",
    "ThreeAxisAction",
    "ThreeAxisBottleneck",
    "ThreeAxisDiagnosis",
    "ThreeAxisMallowsReport",
    "analyze_scaling",
    "compare_architecture_noise_robustness",
    "compute_editability_score",
    "compute_multiplier_report",
    "diagnose_capacity",
    "diagnose_stochastic_sampling",
    "diagnose_three_axis_bottleneck",
    "fit_noise_scaling_law",
    "noise_scaling",
    "plan_diagnostic_experiment",
    "power_law_extrapolation",
    "probe_noise_scaling",
    "three_axis_mallows_audit",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # diagnose
    "CapacityDiagnosis": ("arah.cap.diagnose", "CapacityDiagnosis"),
    "CapacityVerdict": ("arah.cap.diagnose", "CapacityVerdict"),
    "compute_editability_score": ("arah.cap.diagnose", "compute_editability_score"),
    "diagnose_capacity": ("arah.cap.diagnose", "diagnose_capacity"),
    # scaling
    "BottleneckKind": ("arah.cap.scaling", "BottleneckKind"),
    "PowerLawFit": ("arah.cap.scaling", "PowerLawFit"),
    "ScalingPoint": ("arah.cap.scaling", "ScalingPoint"),
    "ScalingReport": ("arah.cap.scaling", "ScalingReport"),
    "analyze_scaling": ("arah.cap.scaling", "analyze_scaling"),
    "power_law_extrapolation": ("arah.cap.scaling", "power_law_extrapolation"),
    # planner
    "DiagnosticExperiment": ("arah.cap.planner", "DiagnosticExperiment"),
    "ExperimentRecommendation": ("arah.cap.planner", "ExperimentRecommendation"),
    "Hypothesis": ("arah.cap.planner", "Hypothesis"),
    "PlannerAction": ("arah.cap.planner", "PlannerAction"),
    "plan_diagnostic_experiment": ("arah.cap.planner", "plan_diagnostic_experiment"),
    # noise_scaling
    "noise_scaling": ("arah.cap.noise_scaling", None),
    "ComputeMultiplierReport": ("arah.cap.noise_scaling", "ComputeMultiplierReport"),
    "NoiseKind": ("arah.cap.noise_scaling", "NoiseKind"),
    "NoiseRegime": ("arah.cap.noise_scaling", "NoiseRegime"),
    "NoiseRobustnessComparison": ("arah.cap.noise_scaling", "NoiseRobustnessComparison"),
    "NoiseScalingFit": ("arah.cap.noise_scaling", "NoiseScalingFit"),
    "NoiseScalingPoint": ("arah.cap.noise_scaling", "NoiseScalingPoint"),
    "PowerLawLossFit": ("arah.cap.noise_scaling", "PowerLawLossFit"),
    "SamplingVerdict": ("arah.cap.noise_scaling", "SamplingVerdict"),
    "StochasticSamplingDiagnosis": ("arah.cap.noise_scaling", "StochasticSamplingDiagnosis"),
    "ThreeAxisAction": ("arah.cap.noise_scaling", "ThreeAxisAction"),
    "ThreeAxisBottleneck": ("arah.cap.noise_scaling", "ThreeAxisBottleneck"),
    "ThreeAxisDiagnosis": ("arah.cap.noise_scaling", "ThreeAxisDiagnosis"),
    "ThreeAxisMallowsReport": ("arah.cap.noise_scaling", "ThreeAxisMallowsReport"),
    "compare_architecture_noise_robustness": (
        "arah.cap.noise_scaling",
        "compare_architecture_noise_robustness",
    ),
    "compute_multiplier_report": ("arah.cap.noise_scaling", "compute_multiplier_report"),
    "diagnose_stochastic_sampling": ("arah.cap.noise_scaling", "diagnose_stochastic_sampling"),
    "diagnose_three_axis_bottleneck": (
        "arah.cap.noise_scaling",
        "diagnose_three_axis_bottleneck",
    ),
    "fit_noise_scaling_law": ("arah.cap.noise_scaling", "fit_noise_scaling_law"),
    "probe_noise_scaling": ("arah.cap.noise_scaling", "probe_noise_scaling"),
    "three_axis_mallows_audit": ("arah.cap.noise_scaling", "three_axis_mallows_audit"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value: Any = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
