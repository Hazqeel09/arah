"""Evidence-gated claims: artifact binding, two-layer certificates, e-BH certification,
capability registry, and report guard (CLAIM.1--CLAIM.5).

Uses PEP 562 lazy exports so importing ``arah.claim`` never eagerly loads heavy or
platform-specific dependencies (off-POSIX safe, zero ``arah.store`` or ``fcntl`` imports).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.claim.artifact import (
        ArtifactClaim,
        bind_artifact_claim,
        verify_artifact_claim,
    )
    from arah.claim.certify import (
        FamilyCertificationResult,
        FamilyCertItem,
        certify_claim_family,
    )
    from arah.claim.registry import (
        DEFAULT_MIN_E_VALUE,
        AssumptionSpec,
        CapabilityEntry,
        CapabilityRegistry,
        CapabilityRevalidation,
        CapabilityState,
        PromotionRecord,
        RevalidationPlan,
        plan_revalidation,
    )
    from arah.claim.report import (
        WSP12_REQUIRED_ITEMS,
        LedgerRecord,
        RenderedReport,
        ReportGuard,
        WSP12AuditResult,
        wsp12_checklist,
    )
    from arah.claim.two_layer import (
        FloatLayer,
        MarginCertificate,
        RealLayer,
        SubULPReport,
        TwoLayerClaim,
        WeightGapCertificate,
        certify_real_layer,
        certify_topk_margin,
        check_sub_ulp_stagnation,
        double_rounding_bound,
        higham_gamma,
        hybrid_precision_drift,
        verify_weight_gap,
    )

__all__ = [
    "DEFAULT_MIN_E_VALUE",
    "WSP12_REQUIRED_ITEMS",
    "ArtifactClaim",
    "AssumptionSpec",
    "CapabilityEntry",
    "CapabilityRegistry",
    "CapabilityRevalidation",
    "CapabilityState",
    "FamilyCertItem",
    "FamilyCertificationResult",
    "FloatLayer",
    "LedgerRecord",
    "MarginCertificate",
    "PromotionRecord",
    "RealLayer",
    "RenderedReport",
    "ReportGuard",
    "RevalidationPlan",
    "SubULPReport",
    "TwoLayerClaim",
    "WSP12AuditResult",
    "WeightGapCertificate",
    "bind_artifact_claim",
    "certify_claim_family",
    "certify_real_layer",
    "certify_topk_margin",
    "check_sub_ulp_stagnation",
    "double_rounding_bound",
    "higham_gamma",
    "hybrid_precision_drift",
    "plan_revalidation",
    "verify_artifact_claim",
    "verify_weight_gap",
    "wsp12_checklist",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ArtifactClaim": ("arah.claim.artifact", "ArtifactClaim"),
    "bind_artifact_claim": ("arah.claim.artifact", "bind_artifact_claim"),
    "verify_artifact_claim": ("arah.claim.artifact", "verify_artifact_claim"),
    "FamilyCertItem": ("arah.claim.certify", "FamilyCertItem"),
    "FamilyCertificationResult": ("arah.claim.certify", "FamilyCertificationResult"),
    "certify_claim_family": ("arah.claim.certify", "certify_claim_family"),
    "DEFAULT_MIN_E_VALUE": ("arah.claim.registry", "DEFAULT_MIN_E_VALUE"),
    "AssumptionSpec": ("arah.claim.registry", "AssumptionSpec"),
    "CapabilityEntry": ("arah.claim.registry", "CapabilityEntry"),
    "CapabilityRegistry": ("arah.claim.registry", "CapabilityRegistry"),
    "CapabilityRevalidation": ("arah.claim.registry", "CapabilityRevalidation"),
    "CapabilityState": ("arah.claim.registry", "CapabilityState"),
    "PromotionRecord": ("arah.claim.registry", "PromotionRecord"),
    "RevalidationPlan": ("arah.claim.registry", "RevalidationPlan"),
    "plan_revalidation": ("arah.claim.registry", "plan_revalidation"),
    "WSP12_REQUIRED_ITEMS": ("arah.claim.report", "WSP12_REQUIRED_ITEMS"),
    "LedgerRecord": ("arah.claim.report", "LedgerRecord"),
    "RenderedReport": ("arah.claim.report", "RenderedReport"),
    "ReportGuard": ("arah.claim.report", "ReportGuard"),
    "WSP12AuditResult": ("arah.claim.report", "WSP12AuditResult"),
    "wsp12_checklist": ("arah.claim.report", "wsp12_checklist"),
    "FloatLayer": ("arah.claim.two_layer", "FloatLayer"),
    "MarginCertificate": ("arah.claim.two_layer", "MarginCertificate"),
    "RealLayer": ("arah.claim.two_layer", "RealLayer"),
    "SubULPReport": ("arah.claim.two_layer", "SubULPReport"),
    "TwoLayerClaim": ("arah.claim.two_layer", "TwoLayerClaim"),
    "WeightGapCertificate": ("arah.claim.two_layer", "WeightGapCertificate"),
    "certify_real_layer": ("arah.claim.two_layer", "certify_real_layer"),
    "certify_topk_margin": ("arah.claim.two_layer", "certify_topk_margin"),
    "check_sub_ulp_stagnation": ("arah.claim.two_layer", "check_sub_ulp_stagnation"),
    "double_rounding_bound": ("arah.claim.two_layer", "double_rounding_bound"),
    "higham_gamma": ("arah.claim.two_layer", "higham_gamma"),
    "hybrid_precision_drift": ("arah.claim.two_layer", "hybrid_precision_drift"),
    "verify_weight_gap": ("arah.claim.two_layer", "verify_weight_gap"),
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
    return sorted(set(globals()) | set(__all__))
