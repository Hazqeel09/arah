"""Evidence-gated claims: artifact binding, two-layer certificates, e-BH certification,
capability registry, report guard, formal theorem adapters, provenance interop, and
experimental protocol verification (CLAIM.1--CLAIM.7).

Uses PEP 562 lazy exports so importing ``arah.claim`` never eagerly loads heavy or
platform-specific dependencies (off-POSIX safe, zero ``arah.store`` or ``fcntl`` imports).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.claim import interop, protocol, theorems
    from arah.claim.artifact import (
        ArtifactClaim,
        bind_artifact_claim,
        check_artifact_claim,
        verify_artifact_claim,
    )
    from arah.claim.certify import (
        FamilyCertificationResult,
        FamilyCertItem,
        certify_claim_family,
    )
    from arah.claim.interop import (
        ARAH_CLAIM_GRAPH_SCHEMA,
        ARAH_MANIFEST_PREDICATE_TYPE,
        CYCLONEDX_SPEC_VERSION,
        DSSE_IN_TOTO_PAYLOAD_TYPE,
        IN_TOTO_STATEMENT_TYPE,
        dsse_pae,
        export_claim_graph,
        export_cyclonedx_ml_bom,
        export_hf_model_card,
        export_in_toto_statement,
        verify_dsse_envelope,
        wrap_dsse_envelope,
    )
    from arah.claim.protocol import (
        ActorRole,
        GuaranteeType,
        InfoChannel,
        ProtocolComplianceCertificate,
        ProtocolKind,
        ProtocolSpec,
        ProtocolStep,
        ProtocolViolation,
        compile_and_verify_protocol,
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
    from arah.claim.theorems import (
        ALLOWED_STANDARD_AXIOMS,
        DEFAULT_MAX_FILE_BYTES,
        LeanTheoremAdapter,
        TheoremAuditReceipt,
        TheoremLinkStatus,
        TheoremRef,
        TorchLeanAdapter,
        promote_formal_claim,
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
    from arah.claims import Claim, Exactness, Status

__all__ = [
    "ALLOWED_STANDARD_AXIOMS",
    "ARAH_CLAIM_GRAPH_SCHEMA",
    "ARAH_MANIFEST_PREDICATE_TYPE",
    "CYCLONEDX_SPEC_VERSION",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MIN_E_VALUE",
    "DSSE_IN_TOTO_PAYLOAD_TYPE",
    "IN_TOTO_STATEMENT_TYPE",
    "WSP12_REQUIRED_ITEMS",
    "ActorRole",
    "ArtifactClaim",
    "AssumptionSpec",
    "CapabilityEntry",
    "CapabilityRegistry",
    "CapabilityRevalidation",
    "CapabilityState",
    "Claim",
    "Exactness",
    "FamilyCertItem",
    "FamilyCertificationResult",
    "FloatLayer",
    "GuaranteeType",
    "InfoChannel",
    "LeanTheoremAdapter",
    "LedgerRecord",
    "MarginCertificate",
    "PromotionRecord",
    "ProtocolComplianceCertificate",
    "ProtocolKind",
    "ProtocolSpec",
    "ProtocolStep",
    "ProtocolViolation",
    "RealLayer",
    "RenderedReport",
    "ReportGuard",
    "RevalidationPlan",
    "Status",
    "SubULPReport",
    "TheoremAuditReceipt",
    "TheoremLinkStatus",
    "TheoremRef",
    "TorchLeanAdapter",
    "TwoLayerClaim",
    "WSP12AuditResult",
    "WeightGapCertificate",
    "bind_artifact_claim",
    "certify_claim_family",
    "certify_real_layer",
    "certify_topk_margin",
    "check_artifact_claim",
    "check_sub_ulp_stagnation",
    "compile_and_verify_protocol",
    "double_rounding_bound",
    "dsse_pae",
    "export_claim_graph",
    "export_cyclonedx_ml_bom",
    "export_hf_model_card",
    "export_in_toto_statement",
    "higham_gamma",
    "hybrid_precision_drift",
    "interop",
    "plan_revalidation",
    "promote_formal_claim",
    "protocol",
    "theorems",
    "verify_artifact_claim",
    "verify_dsse_envelope",
    "verify_weight_gap",
    "wrap_dsse_envelope",
    "wsp12_checklist",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "Claim": ("arah.claims", "Claim"),
    "Exactness": ("arah.claims", "Exactness"),
    "Status": ("arah.claims", "Status"),
    "ArtifactClaim": ("arah.claim.artifact", "ArtifactClaim"),
    "bind_artifact_claim": ("arah.claim.artifact", "bind_artifact_claim"),
    "check_artifact_claim": ("arah.claim.artifact", "check_artifact_claim"),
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
    # theorems (CLAIM 6)
    "theorems": ("arah.claim.theorems", None),
    "ALLOWED_STANDARD_AXIOMS": ("arah.claim.theorems", "ALLOWED_STANDARD_AXIOMS"),
    "DEFAULT_MAX_FILE_BYTES": ("arah.claim.theorems", "DEFAULT_MAX_FILE_BYTES"),
    "LeanTheoremAdapter": ("arah.claim.theorems", "LeanTheoremAdapter"),
    "TheoremAuditReceipt": ("arah.claim.theorems", "TheoremAuditReceipt"),
    "TheoremLinkStatus": ("arah.claim.theorems", "TheoremLinkStatus"),
    "TheoremRef": ("arah.claim.theorems", "TheoremRef"),
    "TorchLeanAdapter": ("arah.claim.theorems", "TorchLeanAdapter"),
    "promote_formal_claim": ("arah.claim.theorems", "promote_formal_claim"),
    # interop (CLAIM 7)
    "interop": ("arah.claim.interop", None),
    "ARAH_CLAIM_GRAPH_SCHEMA": ("arah.claim.interop", "ARAH_CLAIM_GRAPH_SCHEMA"),
    "ARAH_MANIFEST_PREDICATE_TYPE": ("arah.claim.interop", "ARAH_MANIFEST_PREDICATE_TYPE"),
    "CYCLONEDX_SPEC_VERSION": ("arah.claim.interop", "CYCLONEDX_SPEC_VERSION"),
    "DSSE_IN_TOTO_PAYLOAD_TYPE": ("arah.claim.interop", "DSSE_IN_TOTO_PAYLOAD_TYPE"),
    "IN_TOTO_STATEMENT_TYPE": ("arah.claim.interop", "IN_TOTO_STATEMENT_TYPE"),
    "dsse_pae": ("arah.claim.interop", "dsse_pae"),
    "export_claim_graph": ("arah.claim.interop", "export_claim_graph"),
    "export_cyclonedx_ml_bom": ("arah.claim.interop", "export_cyclonedx_ml_bom"),
    "export_hf_model_card": ("arah.claim.interop", "export_hf_model_card"),
    "export_in_toto_statement": ("arah.claim.interop", "export_in_toto_statement"),
    "verify_dsse_envelope": ("arah.claim.interop", "verify_dsse_envelope"),
    "wrap_dsse_envelope": ("arah.claim.interop", "wrap_dsse_envelope"),
    # protocol
    "protocol": ("arah.claim.protocol", None),
    "ActorRole": ("arah.claim.protocol", "ActorRole"),
    "GuaranteeType": ("arah.claim.protocol", "GuaranteeType"),
    "InfoChannel": ("arah.claim.protocol", "InfoChannel"),
    "ProtocolComplianceCertificate": ("arah.claim.protocol", "ProtocolComplianceCertificate"),
    "ProtocolKind": ("arah.claim.protocol", "ProtocolKind"),
    "ProtocolSpec": ("arah.claim.protocol", "ProtocolSpec"),
    "ProtocolStep": ("arah.claim.protocol", "ProtocolStep"),
    "ProtocolViolation": ("arah.claim.protocol", "ProtocolViolation"),
    "compile_and_verify_protocol": ("arah.claim.protocol", "compile_and_verify_protocol"),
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
