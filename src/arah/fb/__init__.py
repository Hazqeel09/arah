"""Located feedback, closed-form gradient-free weight solvers, Walsh-Hadamard epistasis
decomposition, Kiefer-Wolfowitz D-optimal active probes, and multi-finding e-BH selection.

Uses PEP 562 lazy exports so importing ``arah.fb`` never eagerly loads submodules, ``torch``,
``arah.store``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.fb.ablation import (
        AblationMode,
        DriverClass,
        EditPreview,
        LocationConstructionReport,
        LocationReport,
        ReachedStatus,
        RegionFinding,
        ULPSpectrumEntry,
        ULPSpectrumReport,
        decompose_location_construction,
        locate_causal_regions,
        preview_edit,
        ulp_stability_spectrum,
    )
    from arah.fb.construct import (
        ActivationKind,
        FilterMethod,
        PatchFilterBank,
        ProjectionKind,
        ResidualBlockSolution,
        SolvedResidualBlock,
        construct_whitened_patch_filters,
        solve_residual_block,
    )
    from arah.fb.epistasis import (
        ActiveProbePlan,
        EpistasisReport,
        FindingSelectionResult,
        PortfolioBoundResult,
        correlated_portfolio_bounds,
        select_active_probes_d_optimal,
        select_significant_findings,
        walsh_hadamard_epistasis,
    )
    from arah.fb.failure_analysis import (
        CheatingScreenReport,
        DetectorKind,
        FailureAnalysisReport,
        FailureDetector,
        FailureMode,
        FailureSlice,
        TaskKind,
        analyze_failures,
        preflight_cheating_screen,
    )
    from arah.fb.solvers import (
        ConditionalLogitResult,
        ConfounderCenteringResult,
        ExactRationalFitResult,
        JamesSteinResult,
        LedoitWolfResult,
        MultinomialIRLSResult,
        NullSpaceFitResult,
        PriorAnchoredMAPResult,
        RidgeFitResult,
        RLDAFitResult,
        exact_rational_ridge_fit,
        james_stein_shrink,
        ledoit_wolf_covariance,
        matched_pair_conditional_logit_fit,
        multinomial_irls_fit,
        null_space_confounder_center,
        null_space_fit,
        prior_anchored_map_fit,
        ridge_fit,
        rlda_fit,
        rlda_from_sufficient_stats,
        stream_ridge_fit,
    )

__all__ = [
    "AblationMode",
    "ActivationKind",
    "ActiveProbePlan",
    "CheatingScreenReport",
    "ConditionalLogitResult",
    "ConfounderCenteringResult",
    "DetectorKind",
    "DriverClass",
    "EditPreview",
    "EpistasisReport",
    "ExactRationalFitResult",
    "FailureAnalysisReport",
    "FailureDetector",
    "FailureMode",
    "FailureSlice",
    "FilterMethod",
    "FindingSelectionResult",
    "JamesSteinResult",
    "LedoitWolfResult",
    "LocationConstructionReport",
    "LocationReport",
    "MultinomialIRLSResult",
    "NullSpaceFitResult",
    "PatchFilterBank",
    "PortfolioBoundResult",
    "PriorAnchoredMAPResult",
    "ProjectionKind",
    "RLDAFitResult",
    "ReachedStatus",
    "RegionFinding",
    "ResidualBlockSolution",
    "RidgeFitResult",
    "SolvedResidualBlock",
    "TaskKind",
    "ULPSpectrumEntry",
    "ULPSpectrumReport",
    "analyze_failures",
    "construct_whitened_patch_filters",
    "correlated_portfolio_bounds",
    "decompose_location_construction",
    "exact_rational_ridge_fit",
    "james_stein_shrink",
    "ledoit_wolf_covariance",
    "locate_causal_regions",
    "matched_pair_conditional_logit_fit",
    "multinomial_irls_fit",
    "null_space_confounder_center",
    "null_space_fit",
    "preflight_cheating_screen",
    "preview_edit",
    "prior_anchored_map_fit",
    "ridge_fit",
    "rlda_fit",
    "rlda_from_sufficient_stats",
    "select_active_probes_d_optimal",
    "select_significant_findings",
    "solve_residual_block",
    "stream_ridge_fit",
    "ulp_stability_spectrum",
    "walsh_hadamard_epistasis",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # ablation
    "AblationMode": ("arah.fb.ablation", "AblationMode"),
    "DriverClass": ("arah.fb.ablation", "DriverClass"),
    "EditPreview": ("arah.fb.ablation", "EditPreview"),
    "LocationConstructionReport": ("arah.fb.ablation", "LocationConstructionReport"),
    "LocationReport": ("arah.fb.ablation", "LocationReport"),
    "ReachedStatus": ("arah.fb.ablation", "ReachedStatus"),
    "RegionFinding": ("arah.fb.ablation", "RegionFinding"),
    "ULPSpectrumEntry": ("arah.fb.ablation", "ULPSpectrumEntry"),
    "ULPSpectrumReport": ("arah.fb.ablation", "ULPSpectrumReport"),
    "decompose_location_construction": ("arah.fb.ablation", "decompose_location_construction"),
    "locate_causal_regions": ("arah.fb.ablation", "locate_causal_regions"),
    "preview_edit": ("arah.fb.ablation", "preview_edit"),
    "ulp_stability_spectrum": ("arah.fb.ablation", "ulp_stability_spectrum"),
    # construct
    "ActivationKind": ("arah.fb.construct", "ActivationKind"),
    "FilterMethod": ("arah.fb.construct", "FilterMethod"),
    "PatchFilterBank": ("arah.fb.construct", "PatchFilterBank"),
    "ProjectionKind": ("arah.fb.construct", "ProjectionKind"),
    "ResidualBlockSolution": ("arah.fb.construct", "ResidualBlockSolution"),
    "SolvedResidualBlock": ("arah.fb.construct", "SolvedResidualBlock"),
    "construct_whitened_patch_filters": ("arah.fb.construct", "construct_whitened_patch_filters"),
    "solve_residual_block": ("arah.fb.construct", "solve_residual_block"),
    # failure_analysis
    "CheatingScreenReport": ("arah.fb.failure_analysis", "CheatingScreenReport"),
    "DetectorKind": ("arah.fb.failure_analysis", "DetectorKind"),
    "FailureAnalysisReport": ("arah.fb.failure_analysis", "FailureAnalysisReport"),
    "FailureDetector": ("arah.fb.failure_analysis", "FailureDetector"),
    "FailureMode": ("arah.fb.failure_analysis", "FailureMode"),
    "FailureSlice": ("arah.fb.failure_analysis", "FailureSlice"),
    "TaskKind": ("arah.fb.failure_analysis", "TaskKind"),
    "analyze_failures": ("arah.fb.failure_analysis", "analyze_failures"),
    "preflight_cheating_screen": ("arah.fb.failure_analysis", "preflight_cheating_screen"),
    # solvers
    "ConditionalLogitResult": ("arah.fb.solvers", "ConditionalLogitResult"),
    "ConfounderCenteringResult": ("arah.fb.solvers", "ConfounderCenteringResult"),
    "ExactRationalFitResult": ("arah.fb.solvers", "ExactRationalFitResult"),
    "JamesSteinResult": ("arah.fb.solvers", "JamesSteinResult"),
    "LedoitWolfResult": ("arah.fb.solvers", "LedoitWolfResult"),
    "MultinomialIRLSResult": ("arah.fb.solvers", "MultinomialIRLSResult"),
    "NullSpaceFitResult": ("arah.fb.solvers", "NullSpaceFitResult"),
    "PriorAnchoredMAPResult": ("arah.fb.solvers", "PriorAnchoredMAPResult"),
    "RLDAFitResult": ("arah.fb.solvers", "RLDAFitResult"),
    "RidgeFitResult": ("arah.fb.solvers", "RidgeFitResult"),
    "exact_rational_ridge_fit": ("arah.fb.solvers", "exact_rational_ridge_fit"),
    "james_stein_shrink": ("arah.fb.solvers", "james_stein_shrink"),
    "ledoit_wolf_covariance": ("arah.fb.solvers", "ledoit_wolf_covariance"),
    "matched_pair_conditional_logit_fit": (
        "arah.fb.solvers",
        "matched_pair_conditional_logit_fit",
    ),
    "multinomial_irls_fit": ("arah.fb.solvers", "multinomial_irls_fit"),
    "null_space_confounder_center": ("arah.fb.solvers", "null_space_confounder_center"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "prior_anchored_map_fit": ("arah.fb.solvers", "prior_anchored_map_fit"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
    "rlda_fit": ("arah.fb.solvers", "rlda_fit"),
    "rlda_from_sufficient_stats": ("arah.fb.solvers", "rlda_from_sufficient_stats"),
    "stream_ridge_fit": ("arah.fb.solvers", "stream_ridge_fit"),
    # epistasis
    "ActiveProbePlan": ("arah.fb.epistasis", "ActiveProbePlan"),
    "EpistasisReport": ("arah.fb.epistasis", "EpistasisReport"),
    "FindingSelectionResult": ("arah.fb.epistasis", "FindingSelectionResult"),
    "PortfolioBoundResult": ("arah.fb.epistasis", "PortfolioBoundResult"),
    "correlated_portfolio_bounds": ("arah.fb.epistasis", "correlated_portfolio_bounds"),
    "select_active_probes_d_optimal": ("arah.fb.epistasis", "select_active_probes_d_optimal"),
    "select_significant_findings": ("arah.fb.epistasis", "select_significant_findings"),
    "walsh_hadamard_epistasis": ("arah.fb.epistasis", "walsh_hadamard_epistasis"),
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
