"""Cross-model representation geometry audit, spectrally whitened trajectory Procrustes,
reusable causal interfaces, sequential Woodbury null-space imprinting, post-freeze
strict-absence verification, multi-donor joint-null-space imprinting, exact RMSNorm
orthogonal gauge rotation, and zero-hook readout diagnosis / rank-1 self-gated folding.

Uses PEP 562 lazy exports so importing ``arah.xfer`` never eagerly loads submodules,
``torch``, ``arah.store``, or POSIX-only modules (off-POSIX safe, zero import-time side
effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.xfer import dark_fold, manifolds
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
    from arah.xfer.procrustes import (
        CausalABI,
        CausalCapabilityModule,
        CausalCompositionReport,
        CausalInterface,
        CycleConsistencyReport,
        LayerAlignmentEntry,
        ProcrustesMap,
        SharedCanonicalProbe,
        SharedProbeTransferResult,
        TrajectoryAlignment,
        apply_procrustes_map,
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
    "CausalABI",
    "CausalCapabilityModule",
    "CausalCompositionReport",
    "CausalInterface",
    "ConceptManifold",
    "CycleConsistencyReport",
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
    "TrajectoryAlignment",
    "TransferredProbeResult",
    "apply_procrustes_map",
    "audit_geometric_cleanliness",
    "build_concept_manifold",
    "check_n_model_cycle_consistency",
    "compose_via_causal_interface",
    "compute_auroc",
    "dark_fold",
    "diagnose_readout_vs_reasoning",
    "fit_causal_interface",
    "fit_procrustes_map",
    "fit_shared_canonical_probe",
    "fit_trajectory_maps",
    "fold_self_gated_amplification",
    "generate_post_freeze_facts",
    "imprint_multi_donor_joint_null_space",
    "imprint_trajectory_into_layers",
    "manifolds",
    "preservation_plasticity_curve",
    "project_to_concept_manifold",
    "rotate_residual_block",
    "run_shuffled_imprint_control",
    "spectral_initialize_student",
    "transfer_linear_probe",
    "verify_strict_absence_transfer",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # geometry
    "GeometricCleanlinessReport": ("arah.xfer.geometry", "GeometricCleanlinessReport"),
    "audit_geometric_cleanliness": ("arah.xfer.geometry", "audit_geometric_cleanliness"),
    # procrustes
    "CausalABI": ("arah.xfer.procrustes", "CausalABI"),
    "CausalCapabilityModule": ("arah.xfer.procrustes", "CausalCapabilityModule"),
    "CausalCompositionReport": ("arah.xfer.procrustes", "CausalCompositionReport"),
    "CausalInterface": ("arah.xfer.procrustes", "CausalInterface"),
    "CycleConsistencyReport": ("arah.xfer.procrustes", "CycleConsistencyReport"),
    "LayerAlignmentEntry": ("arah.xfer.procrustes", "LayerAlignmentEntry"),
    "ProcrustesMap": ("arah.xfer.procrustes", "ProcrustesMap"),
    "SharedCanonicalProbe": ("arah.xfer.procrustes", "SharedCanonicalProbe"),
    "SharedProbeTransferResult": ("arah.xfer.procrustes", "SharedProbeTransferResult"),
    "TrajectoryAlignment": ("arah.xfer.procrustes", "TrajectoryAlignment"),
    "apply_procrustes_map": ("arah.xfer.procrustes", "apply_procrustes_map"),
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
