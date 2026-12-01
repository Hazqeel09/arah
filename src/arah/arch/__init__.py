"""Compositional multimodal DAG architecture specs, typed structural operations, attention
geometry barrier diagnostics, certified shortcut routing, and matched-capacity shootouts (ARCH).

Uses PEP 562 lazy exports so importing ``arah.arch`` never eagerly loads submodules,
``arah.store``, ``torch``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.arch.diagnostics import (
        DobrushinResult,
        HeadPruningBound,
        LinearAttentionWallResult,
        LSELipschitzResult,
        WindowTruncationResult,
        dobrushin_rank_collapse_diagnostic,
        linear_attention_rank_wall,
        lse_lipschitz_check,
        multihead_pruning_bound,
        sliding_window_truncation_bound,
    )
    from arah.arch.ops import (
        CertifiedShortcutRouter,
        GLUMorphResult,
        KQCompressResult,
        MLAConversionResult,
        ShortcutDecision,
        ShortcutRoutingReport,
        add_ridge_skip,
        attach_exact_branch,
        attach_retrieval_memory_track,
        evaluate_certified_shortcut,
        ffn_to_glu,
        insert_pocs_circuit,
        kq_svd_compress,
        matched_random_arch_op,
        mha_to_mla,
    )
    from arah.arch.shootout import (
        EQUIVALENCE_CLASSES,
        PROVENANCE_PATHWAYS,
        ArchitectureShootoutResult,
        EquivalenceClass,
        LifecycleCostBreakdown,
        ParetoArchive,
        ParetoCandidate,
        ProvenancePathway,
        ShootoutVerdict,
        classify_equivalence_class,
        make_bert_encoder_spec,
        propose_better_bert_spec,
        run_architecture_shootout,
    )
    from arah.arch.spec import (
        MODALITY_KINDS,
        OP_KINDS,
        ArchSpec,
        BlockSpec,
        DAGModule,
        ModalityKind,
        ModalitySpec,
        OpKind,
        build_module,
    )

__all__ = [
    "EQUIVALENCE_CLASSES",
    "MODALITY_KINDS",
    "OP_KINDS",
    "PROVENANCE_PATHWAYS",
    "ArchSpec",
    "ArchitectureShootoutResult",
    "BlockSpec",
    "CertifiedShortcutRouter",
    "DAGModule",
    "DobrushinResult",
    "EquivalenceClass",
    "GLUMorphResult",
    "HeadPruningBound",
    "KQCompressResult",
    "LSELipschitzResult",
    "LifecycleCostBreakdown",
    "LinearAttentionWallResult",
    "MLAConversionResult",
    "ModalityKind",
    "ModalitySpec",
    "OpKind",
    "ParetoArchive",
    "ParetoCandidate",
    "ProvenancePathway",
    "ShootoutVerdict",
    "ShortcutDecision",
    "ShortcutRoutingReport",
    "WindowTruncationResult",
    "add_ridge_skip",
    "attach_exact_branch",
    "attach_retrieval_memory_track",
    "build_module",
    "classify_equivalence_class",
    "dobrushin_rank_collapse_diagnostic",
    "evaluate_certified_shortcut",
    "ffn_to_glu",
    "insert_pocs_circuit",
    "kq_svd_compress",
    "linear_attention_rank_wall",
    "lse_lipschitz_check",
    "make_bert_encoder_spec",
    "matched_random_arch_op",
    "mha_to_mla",
    "multihead_pruning_bound",
    "propose_better_bert_spec",
    "run_architecture_shootout",
    "sliding_window_truncation_bound",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # spec
    "MODALITY_KINDS": ("arah.arch.spec", "MODALITY_KINDS"),
    "OP_KINDS": ("arah.arch.spec", "OP_KINDS"),
    "ArchSpec": ("arah.arch.spec", "ArchSpec"),
    "BlockSpec": ("arah.arch.spec", "BlockSpec"),
    "DAGModule": ("arah.arch.spec", "DAGModule"),
    "ModalityKind": ("arah.arch.spec", "ModalityKind"),
    "ModalitySpec": ("arah.arch.spec", "ModalitySpec"),
    "OpKind": ("arah.arch.spec", "OpKind"),
    "build_module": ("arah.arch.spec", "build_module"),
    # ops
    "CertifiedShortcutRouter": ("arah.arch.ops", "CertifiedShortcutRouter"),
    "GLUMorphResult": ("arah.arch.ops", "GLUMorphResult"),
    "KQCompressResult": ("arah.arch.ops", "KQCompressResult"),
    "MLAConversionResult": ("arah.arch.ops", "MLAConversionResult"),
    "ShortcutDecision": ("arah.arch.ops", "ShortcutDecision"),
    "ShortcutRoutingReport": ("arah.arch.ops", "ShortcutRoutingReport"),
    "add_ridge_skip": ("arah.arch.ops", "add_ridge_skip"),
    "attach_exact_branch": ("arah.arch.ops", "attach_exact_branch"),
    "attach_retrieval_memory_track": ("arah.arch.ops", "attach_retrieval_memory_track"),
    "evaluate_certified_shortcut": ("arah.arch.ops", "evaluate_certified_shortcut"),
    "ffn_to_glu": ("arah.arch.ops", "ffn_to_glu"),
    "insert_pocs_circuit": ("arah.arch.ops", "insert_pocs_circuit"),
    "kq_svd_compress": ("arah.arch.ops", "kq_svd_compress"),
    "matched_random_arch_op": ("arah.arch.ops", "matched_random_arch_op"),
    "mha_to_mla": ("arah.arch.ops", "mha_to_mla"),
    # diagnostics
    "DobrushinResult": ("arah.arch.diagnostics", "DobrushinResult"),
    "HeadPruningBound": ("arah.arch.diagnostics", "HeadPruningBound"),
    "LSELipschitzResult": ("arah.arch.diagnostics", "LSELipschitzResult"),
    "LinearAttentionWallResult": ("arah.arch.diagnostics", "LinearAttentionWallResult"),
    "WindowTruncationResult": ("arah.arch.diagnostics", "WindowTruncationResult"),
    "dobrushin_rank_collapse_diagnostic": (
        "arah.arch.diagnostics",
        "dobrushin_rank_collapse_diagnostic",
    ),
    "linear_attention_rank_wall": ("arah.arch.diagnostics", "linear_attention_rank_wall"),
    "lse_lipschitz_check": ("arah.arch.diagnostics", "lse_lipschitz_check"),
    "multihead_pruning_bound": ("arah.arch.diagnostics", "multihead_pruning_bound"),
    "sliding_window_truncation_bound": (
        "arah.arch.diagnostics",
        "sliding_window_truncation_bound",
    ),
    # shootout
    "EQUIVALENCE_CLASSES": ("arah.arch.shootout", "EQUIVALENCE_CLASSES"),
    "PROVENANCE_PATHWAYS": ("arah.arch.shootout", "PROVENANCE_PATHWAYS"),
    "ArchitectureShootoutResult": ("arah.arch.shootout", "ArchitectureShootoutResult"),
    "EquivalenceClass": ("arah.arch.shootout", "EquivalenceClass"),
    "LifecycleCostBreakdown": ("arah.arch.shootout", "LifecycleCostBreakdown"),
    "ParetoArchive": ("arah.arch.shootout", "ParetoArchive"),
    "ParetoCandidate": ("arah.arch.shootout", "ParetoCandidate"),
    "ProvenancePathway": ("arah.arch.shootout", "ProvenancePathway"),
    "ShootoutVerdict": ("arah.arch.shootout", "ShootoutVerdict"),
    "classify_equivalence_class": ("arah.arch.shootout", "classify_equivalence_class"),
    "make_bert_encoder_spec": ("arah.arch.shootout", "make_bert_encoder_spec"),
    "propose_better_bert_spec": ("arah.arch.shootout", "propose_better_bert_spec"),
    "run_architecture_shootout": ("arah.arch.shootout", "run_architecture_shootout"),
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
