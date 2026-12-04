"""Cross-model representation geometry & compressed-sensing NSP audits, spectrally whitened
trajectory Procrustes, Platonic bridges & Plato's Key interoperability, dark memory unlocking,
reusable causal interfaces, sequential Woodbury null-space imprinting, post-freeze strict-absence
verification, multi-donor joint-null-space imprinting, exact RMSNorm orthogonal gauge rotation,
and zero-hook readout diagnosis / rank-1 self-gated folding.

Uses PEP 562 lazy exports so importing ``arah.xfer`` never eagerly loads submodules,
``torch``, ``arah.store``, or POSIX-only modules (off-POSIX safe, zero import-time side
effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.xfer import dark_fold, manifolds, platonic
    from arah.xfer.dark_fold import (
        FoldedAmplificationResult,
        ReadoutDiagnosis,
        ReadoutVerdict,
        TransferredProbeResult,
        compute_auroc,
        diagnose_readout_vs_reasoning,
        fold_self_gated_amplification,
        transfer_linear_probe,
    )
    from arah.xfer.geometry import (
        GeometricCleanlinessReport,
        NSPCertificate,
        audit_compressed_sensing_nsp,
        audit_geometric_cleanliness,
    )
    from arah.xfer.imprint import (
        DonorImprintSpec,
        DonorStepRecord,
        FreshFactSpec,
        ImprintResult,
        LayerImprintRecord,
        MultiDonorImprintResult,
        PreservationPlasticityCurve,
        PreservationPlasticityPoint,
        ShuffledControlResult,
        StrictAbsenceReport,
        SubspaceImprintReport,
        audit_subspace_imprint_interference,
        generate_post_freeze_facts,
        imprint_multi_donor_joint_null_space,
        imprint_trajectory_into_layers,
        preservation_plasticity_curve,
        run_shuffled_imprint_control,
        verify_strict_absence_transfer,
    )
    from arah.xfer.manifolds import (
        ConceptManifold,
        ManifoldProjectionResult,
        SpectralInitResult,
        build_concept_manifold,
        project_to_concept_manifold,
        spectral_initialize_student,
    )
    from arah.xfer.platonic import (
        AnchorActiveSelectionResult,
        AnchorCeilingReport,
        ChainedKeyReport,
        DarkMemoryUnlockReport,
        PlatonicBridge,
        PlatonicViewSearchResult,
        PlatosKeyMap,
        ViewSearchScore,
        audit_anchor_alignment_ceiling,
        chain_platos_keys,
        fit_platonic_bridge,
        fit_platos_key,
        platonic_view_search,
        select_anchor_labeling_samples,
        unlock_dark_memories,
    )
    from arah.xfer.procrustes import (
        CausalABI,
        CausalCapabilityModule,
        CausalCompositionReport,
        CausalInterface,
        ContrastiveAlignmentReport,
        CycleConsistencyReport,
        LayerAlignmentEntry,
        ProcrustesMap,
        SharedCanonicalProbe,
        SharedProbeTransferResult,
        TrajectoryAlignment,
        apply_procrustes_map,
        audit_contrastive_alignment_uniformity,
        check_n_model_cycle_consistency,
        compose_via_causal_interface,
        fit_causal_interface,
        fit_procrustes_map,
        fit_shared_canonical_probe,
        fit_trajectory_maps,
    )
    from arah.xfer.rotate import (
        ResidualRotationResult,
        rotate_residual_block,
    )

__all__ = [
    "AnchorActiveSelectionResult",
    "AnchorCeilingReport",
    "CausalABI",
    "CausalCapabilityModule",
    "CausalCompositionReport",
    "CausalInterface",
    "ChainedKeyReport",
    "ConceptManifold",
    "ContrastiveAlignmentReport",
    "CycleConsistencyReport",
    "DarkMemoryUnlockReport",
    "DonorImprintSpec",
    "DonorStepRecord",
    "FoldedAmplificationResult",
    "FreshFactSpec",
    "GeometricCleanlinessReport",
    "ImprintResult",
    "LayerAlignmentEntry",
    "LayerImprintRecord",
    "ManifoldProjectionResult",
    "MultiDonorImprintResult",
    "NSPCertificate",
    "PlatonicBridge",
    "PlatonicViewSearchResult",
    "PlatosKeyMap",
    "PreservationPlasticityCurve",
    "PreservationPlasticityPoint",
    "ProcrustesMap",
    "ReadoutDiagnosis",
    "ReadoutVerdict",
    "ResidualRotationResult",
    "SharedCanonicalProbe",
    "SharedProbeTransferResult",
    "ShuffledControlResult",
    "SpectralInitResult",
    "StrictAbsenceReport",
    "SubspaceImprintReport",
    "TrajectoryAlignment",
    "TransferredProbeResult",
    "ViewSearchScore",
    "apply_procrustes_map",
    "audit_anchor_alignment_ceiling",
    "audit_compressed_sensing_nsp",
    "audit_contrastive_alignment_uniformity",
    "audit_geometric_cleanliness",
    "audit_subspace_imprint_interference",
    "build_concept_manifold",
    "chain_platos_keys",
    "check_n_model_cycle_consistency",
    "compose_via_causal_interface",
    "compute_auroc",
    "dark_fold",
    "diagnose_readout_vs_reasoning",
    "fit_causal_interface",
    "fit_platonic_bridge",
    "fit_platos_key",
    "fit_procrustes_map",
    "fit_shared_canonical_probe",
    "fit_trajectory_maps",
    "fold_self_gated_amplification",
    "generate_post_freeze_facts",
    "imprint_multi_donor_joint_null_space",
    "imprint_trajectory_into_layers",
    "manifolds",
    "platonic",
    "platonic_view_search",
    "preservation_plasticity_curve",
    "project_to_concept_manifold",
    "rotate_residual_block",
    "run_shuffled_imprint_control",
    "select_anchor_labeling_samples",
    "spectral_initialize_student",
    "transfer_linear_probe",
    "unlock_dark_memories",
    "verify_strict_absence_transfer",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # geometry
    "GeometricCleanlinessReport": ("arah.xfer.geometry", "GeometricCleanlinessReport"),
    "NSPCertificate": ("arah.xfer.geometry", "NSPCertificate"),
    "audit_compressed_sensing_nsp": ("arah.xfer.geometry", "audit_compressed_sensing_nsp"),
    "audit_geometric_cleanliness": ("arah.xfer.geometry", "audit_geometric_cleanliness"),
    # procrustes
    "CausalABI": ("arah.xfer.procrustes", "CausalABI"),
    "CausalCapabilityModule": ("arah.xfer.procrustes", "CausalCapabilityModule"),
    "CausalCompositionReport": ("arah.xfer.procrustes", "CausalCompositionReport"),
    "CausalInterface": ("arah.xfer.procrustes", "CausalInterface"),
    "ContrastiveAlignmentReport": ("arah.xfer.procrustes", "ContrastiveAlignmentReport"),
    "CycleConsistencyReport": ("arah.xfer.procrustes", "CycleConsistencyReport"),
    "LayerAlignmentEntry": ("arah.xfer.procrustes", "LayerAlignmentEntry"),
    "ProcrustesMap": ("arah.xfer.procrustes", "ProcrustesMap"),
    "SharedCanonicalProbe": ("arah.xfer.procrustes", "SharedCanonicalProbe"),
    "SharedProbeTransferResult": ("arah.xfer.procrustes", "SharedProbeTransferResult"),
    "TrajectoryAlignment": ("arah.xfer.procrustes", "TrajectoryAlignment"),
    "apply_procrustes_map": ("arah.xfer.procrustes", "apply_procrustes_map"),
    "audit_contrastive_alignment_uniformity": (
        "arah.xfer.procrustes",
        "audit_contrastive_alignment_uniformity",
    ),
    "check_n_model_cycle_consistency": ("arah.xfer.procrustes", "check_n_model_cycle_consistency"),
    "compose_via_causal_interface": ("arah.xfer.procrustes", "compose_via_causal_interface"),
    "fit_causal_interface": ("arah.xfer.procrustes", "fit_causal_interface"),
    "fit_procrustes_map": ("arah.xfer.procrustes", "fit_procrustes_map"),
    "fit_shared_canonical_probe": ("arah.xfer.procrustes", "fit_shared_canonical_probe"),
    "fit_trajectory_maps": ("arah.xfer.procrustes", "fit_trajectory_maps"),
    # manifolds
    "manifolds": ("arah.xfer.manifolds", None),
    "ConceptManifold": ("arah.xfer.manifolds", "ConceptManifold"),
    "ManifoldProjectionResult": ("arah.xfer.manifolds", "ManifoldProjectionResult"),
    "SpectralInitResult": ("arah.xfer.manifolds", "SpectralInitResult"),
    "build_concept_manifold": ("arah.xfer.manifolds", "build_concept_manifold"),
    "project_to_concept_manifold": ("arah.xfer.manifolds", "project_to_concept_manifold"),
    "spectral_initialize_student": ("arah.xfer.manifolds", "spectral_initialize_student"),
    # platonic
    "platonic": ("arah.xfer.platonic", None),
    "AnchorActiveSelectionResult": ("arah.xfer.platonic", "AnchorActiveSelectionResult"),
    "AnchorCeilingReport": ("arah.xfer.platonic", "AnchorCeilingReport"),
    "ChainedKeyReport": ("arah.xfer.platonic", "ChainedKeyReport"),
    "DarkMemoryUnlockReport": ("arah.xfer.platonic", "DarkMemoryUnlockReport"),
    "PlatonicBridge": ("arah.xfer.platonic", "PlatonicBridge"),
    "PlatonicViewSearchResult": ("arah.xfer.platonic", "PlatonicViewSearchResult"),
    "PlatosKeyMap": ("arah.xfer.platonic", "PlatosKeyMap"),
    "ViewSearchScore": ("arah.xfer.platonic", "ViewSearchScore"),
    "audit_anchor_alignment_ceiling": ("arah.xfer.platonic", "audit_anchor_alignment_ceiling"),
    "chain_platos_keys": ("arah.xfer.platonic", "chain_platos_keys"),
    "fit_platonic_bridge": ("arah.xfer.platonic", "fit_platonic_bridge"),
    "fit_platos_key": ("arah.xfer.platonic", "fit_platos_key"),
    "platonic_view_search": ("arah.xfer.platonic", "platonic_view_search"),
    "select_anchor_labeling_samples": ("arah.xfer.platonic", "select_anchor_labeling_samples"),
    "unlock_dark_memories": ("arah.xfer.platonic", "unlock_dark_memories"),
    # imprint
    "DonorImprintSpec": ("arah.xfer.imprint", "DonorImprintSpec"),
    "DonorStepRecord": ("arah.xfer.imprint", "DonorStepRecord"),
    "FreshFactSpec": ("arah.xfer.imprint", "FreshFactSpec"),
    "ImprintResult": ("arah.xfer.imprint", "ImprintResult"),
    "LayerImprintRecord": ("arah.xfer.imprint", "LayerImprintRecord"),
    "MultiDonorImprintResult": ("arah.xfer.imprint", "MultiDonorImprintResult"),
    "PreservationPlasticityCurve": ("arah.xfer.imprint", "PreservationPlasticityCurve"),
    "PreservationPlasticityPoint": ("arah.xfer.imprint", "PreservationPlasticityPoint"),
    "ShuffledControlResult": ("arah.xfer.imprint", "ShuffledControlResult"),
    "StrictAbsenceReport": ("arah.xfer.imprint", "StrictAbsenceReport"),
    "SubspaceImprintReport": ("arah.xfer.imprint", "SubspaceImprintReport"),
    "audit_subspace_imprint_interference": (
        "arah.xfer.imprint",
        "audit_subspace_imprint_interference",
    ),
    "generate_post_freeze_facts": ("arah.xfer.imprint", "generate_post_freeze_facts"),
    "imprint_multi_donor_joint_null_space": (
        "arah.xfer.imprint",
        "imprint_multi_donor_joint_null_space",
    ),
    "imprint_trajectory_into_layers": ("arah.xfer.imprint", "imprint_trajectory_into_layers"),
    "preservation_plasticity_curve": ("arah.xfer.imprint", "preservation_plasticity_curve"),
    "run_shuffled_imprint_control": ("arah.xfer.imprint", "run_shuffled_imprint_control"),
    "verify_strict_absence_transfer": ("arah.xfer.imprint", "verify_strict_absence_transfer"),
    # rotate
    "ResidualRotationResult": ("arah.xfer.rotate", "ResidualRotationResult"),
    "rotate_residual_block": ("arah.xfer.rotate", "rotate_residual_block"),
    # dark_fold
    "dark_fold": ("arah.xfer.dark_fold", None),
    "FoldedAmplificationResult": ("arah.xfer.dark_fold", "FoldedAmplificationResult"),
    "ReadoutDiagnosis": ("arah.xfer.dark_fold", "ReadoutDiagnosis"),
    "ReadoutVerdict": ("arah.xfer.dark_fold", "ReadoutVerdict"),
    "TransferredProbeResult": ("arah.xfer.dark_fold", "TransferredProbeResult"),
    "compute_auroc": ("arah.xfer.dark_fold", "compute_auroc"),
    "diagnose_readout_vs_reasoning": ("arah.xfer.dark_fold", "diagnose_readout_vs_reasoning"),
    "fold_self_gated_amplification": ("arah.xfer.dark_fold", "fold_self_gated_amplification"),
    "transfer_linear_probe": ("arah.xfer.dark_fold", "transfer_linear_probe"),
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
