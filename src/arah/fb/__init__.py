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
    from arah.fb.solvers import (
        ExactRationalFitResult,
        NullSpaceFitResult,
        RidgeFitResult,
        exact_rational_ridge_fit,
        null_space_fit,
        ridge_fit,
    )

__all__ = [
    "AblationMode",
    "ActiveProbePlan",
    "DriverClass",
    "EditPreview",
    "EpistasisReport",
    "ExactRationalFitResult",
    "FindingSelectionResult",
    "LocationConstructionReport",
    "LocationReport",
    "NullSpaceFitResult",
    "PortfolioBoundResult",
    "ReachedStatus",
    "RegionFinding",
    "RidgeFitResult",
    "ULPSpectrumEntry",
    "ULPSpectrumReport",
    "correlated_portfolio_bounds",
    "decompose_location_construction",
    "exact_rational_ridge_fit",
    "locate_causal_regions",
    "null_space_fit",
    "preview_edit",
    "ridge_fit",
    "select_active_probes_d_optimal",
    "select_significant_findings",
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
    # solvers
    "ExactRationalFitResult": ("arah.fb.solvers", "ExactRationalFitResult"),
    "NullSpaceFitResult": ("arah.fb.solvers", "NullSpaceFitResult"),
    "RidgeFitResult": ("arah.fb.solvers", "RidgeFitResult"),
    "exact_rational_ridge_fit": ("arah.fb.solvers", "exact_rational_ridge_fit"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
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
