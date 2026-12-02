"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state. Store, edit, history,
donor, compression, metering, reach, certification, located feedback, capacity, runner,
benchmark, hardware target, architecture search, cross-model transfer, formal verification,
and compiled-source exports are loaded lazily on first attribute access so ``import arah``
does not import POSIX-only modules at import time.

* authoring: :class:`Module`, :func:`weight`, :func:`buffer`, :func:`author`
* inspection: :func:`records`, :func:`aliases`, :func:`audit`, :class:`AuditReport`,
  :class:`WeightRecord`, :class:`Basis`, :func:`drift`, :func:`drift_report`,
  :class:`DriftEntry`, :func:`cast`
* evaluation: :class:`EvalBudget` (limits checked before any recipe is evaluated)
* checkpoints: :func:`save`, :func:`load`, :func:`verify`, :class:`Manifest`,
  :class:`VerifyReport`
* claims & formal interop: :class:`Claim`, :func:`exact`, :func:`approximate`,
  :func:`empirical`, :func:`speculative`, :class:`Status`, :class:`Exactness`,
  :class:`LeanTheoremAdapter`, :func:`compile_and_verify_protocol`,
  :func:`export_cyclonedx_ml_bom`, :func:`export_in_toto_statement`
* history & transactions: :class:`Store`, :class:`Harness`, :class:`AlarmPolicy`,
  :class:`CommitLimits`, :class:`Transaction`, :func:`track`, :func:`untrack`, :func:`edit`,
  :func:`checkout`, :func:`switch`, :func:`revert`, :func:`compose_patches`
* donor compilation, streaming dissection & certification: :func:`with_budget`,
  :func:`trace_reach`, :func:`certify_training_free`, :func:`stream_layers`,
  :func:`stream_moe_block`, :func:`ground_donors`, :func:`compare_donors`,
  :func:`certify_standalone_subprocess`
* evaluation & evidence-gated claims: :func:`check_contract`,
  :func:`verify_contract_claim`, :class:`HoldoutGuard`, :func:`compare_arms`,
  :class:`CapabilityRegistry`, :class:`ReportGuard`
* located feedback, capacity & authoring runner: :func:`locate_causal_regions`,
  :func:`preview_edit`, :func:`ulp_stability_spectrum`, :func:`ridge_fit`,
  :func:`null_space_fit`, :func:`exact_rational_ridge_fit`, :func:`diagnose_capacity`,
  :func:`probe_noise_scaling`, :func:`diagnose_three_axis_bottleneck`,
  :class:`AuthoringRun`, :class:`RunLimits`, :func:`bisect_regression`
* benchmarks & hardware targets: :class:`BenchError`, :class:`TargetError`,
  :class:`PreRegisteredScorecard`, :func:`run_benchmark_suite`,
  :func:`profile_model_on_target`, :func:`minimum_live_buffer_schedule`,
  :func:`plan_step_aware_precision`
* architecture search, cross-model transfer & compiled sources: :class:`ArchError`,
  :class:`XferError`, :class:`SourceError`, :class:`ArchSpec`,
  :func:`run_architecture_shootout`, :class:`CertifiedShortcutRouter`,
  :class:`ParetoArchive`, :func:`fit_procrustes_map`, :func:`fit_causal_interface`,
  :func:`imprint_trajectory_into_layers`, :func:`rotate_residual_block`,
  :func:`diagnose_readout_vs_reasoning`, :func:`fold_self_gated_amplification`,
  :func:`run_cegis`, :func:`decompile_mod_add_circuit`, :class:`ProcedureLibrary`,
  :func:`run_authoring_loop`, :class:`ArahMCPServer`
* subpackages: :mod:`arah.recipe`, :mod:`arah.donor`, :mod:`arah.compress`,
  :mod:`arah.eval`, :mod:`arah.claim`, :mod:`arah.fb`, :mod:`arah.cap`, :mod:`arah.run`,
  :mod:`arah.bench`, :mod:`arah.tgt`, :mod:`arah.arch`, :mod:`arah.xfer`,
  :mod:`arah.src_comp`, :mod:`arah.store`, :mod:`arah.edit`, :mod:`arah.history`,
  and module :mod:`arah.errors`
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "1.1.0"

from arah import errors, recipe
from arah.checkpoint import Manifest, VerifyReport, load, save, verify
from arah.claims import (
    Claim,
    Exactness,
    Status,
    approximate,
    empirical,
    exact,
    speculative,
)
from arah.drift import DriftEntry, cast, drift, drift_report
from arah.module import (
    AuditReport,
    Basis,
    BufferDecl,
    Module,
    WeightDecl,
    WeightRecord,
    aliases,
    audit,
    author,
    buffer,
    records,
    weight,
)
from arah.recipe import EvalBudget, Overlay, Recipe, Region
from arah.tensor_id import digest

if TYPE_CHECKING:
    from arah import (
        arch,
        bench,
        cap,
        claim,
        compress,
        donor,
        eval,
        fb,
        run,
        src_comp,
        tgt,
        trace,
        xfer,
    )
    from arah.arch.diagnostics import (
        audit_loop_self_correction,
        diagnose_architecture_bottlenecks,
        ssm_stability_diagnostic,
    )
    from arah.arch.ops import (
        CertifiedShortcutRouter,
        LosslessSpeculativeDecoder,
        TRMPBlock,
        carve_sublayers,
        propose_architecture_mutations,
    )
    from arah.arch.shootout import ParetoArchive, run_architecture_shootout
    from arah.arch.spec import ArchSpec
    from arah.bench.harness import run_benchmark_suite
    from arah.bench.scorecard import PreRegisteredScorecard
    from arah.cap.diagnose import diagnose_capacity
    from arah.cap.noise_scaling import (
        compute_multiplier_report,
        diagnose_stochastic_sampling,
        diagnose_three_axis_bottleneck,
        probe_noise_scaling,
    )
    from arah.claim.artifact import check_artifact_claim
    from arah.claim.interop import export_cyclonedx_ml_bom, export_in_toto_statement
    from arah.claim.protocol import compile_and_verify_protocol
    from arah.claim.registry import CapabilityRegistry
    from arah.claim.report import ReportGuard
    from arah.claim.theorems import LeanTheoremAdapter
    from arah.compress.artifact import (
        build_composite_runtime,
        export_plain_safetensors,
        read_composite,
        write_composite,
    )
    from arah.compress.formats import gptq_compensate_block
    from arah.compress.pareto import water_filling_bit_allocation
    from arah.donor.dissect import compare_donors, ground_donors
    from arah.donor.merge import (
        audit_task_vector_merge,
        certify_standalone_subprocess,
        fit_bezier_simplex,
        optimal_correlated_fusion,
        reweight_subset_mass,
    )
    from arah.donor.stream import (
        moe_routing_capacity_audit,
        stream_layers,
        stream_moe_block,
    )
    from arah.edit.algebra import LowRankUpdateOp, compose_patches
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
    from arah.errors import ArchError, BenchError, SourceError, TargetError, XferError
    from arah.eval.compare import compare_arms, compare_payoff_matrix, fit_bradley_terry
    from arah.eval.contracts import (
        LyapunovStabilityContract,
        check_contract,
        lyapunov_stability_analysis,
    )
    from arah.eval.controls import stress_test_regimes
    from arah.eval.oracles import verify_contract_claim
    from arah.eval.panels import fit_temperature_oof
    from arah.eval.sequential import self_normalized_eprocess
    from arah.eval.tiers import HoldoutGuard, LadderGate
    from arah.fb.ablation import locate_causal_regions, preview_edit, ulp_stability_spectrum
    from arah.fb.construct import construct_whitened_patch_filters, solve_residual_block
    from arah.fb.failure_analysis import analyze_failures, preflight_cheating_screen
    from arah.fb.solvers import (
        exact_rational_ridge_fit,
        multinomial_irls_fit,
        null_space_fit,
        ridge_fit,
        rlda_fit,
        stream_ridge_fit,
    )
    from arah.history.checkout import checkout, revert, switch
    from arah.meter import DatasetRef, ExposureLedger, item_digest, items_digest, with_budget
    from arah.reach import trace_reach
    from arah.run.bisect import bisect_regression
    from arah.run.loop import AuthoringRun, RunLimits, UCB1EditPrior
    from arah.src_comp.cegis import run_cegis
    from arah.src_comp.circuits import LQRCircuit, compile_lqr_circuit, decompile_mod_add_circuit
    from arah.src_comp.mcp_server import ArahMCPServer, run_authoring_loop
    from arah.src_comp.procedures import ProcedureLibrary
    from arah.store.objects import Harness
    from arah.store.repo import Store
    from arah.tgt.profile import preflight_budget, profile_model_on_target
    from arah.tgt.roofline import speculative_decoding_plan
    from arah.tgt.schedule import minimum_live_buffer_schedule, plan_step_aware_precision
    from arah.trace import TraceEvent, TraceSession, read_trace, trace_calls
    from arah.training_free import certify_training_free
    from arah.xfer.dark_fold import (
        diagnose_readout_vs_reasoning,
        fold_self_gated_amplification,
    )
    from arah.xfer.imprint import imprint_trajectory_into_layers
    from arah.xfer.manifolds import (
        build_concept_manifold,
        project_to_concept_manifold,
        spectral_initialize_student,
    )
    from arah.xfer.procrustes import (
        fit_causal_interface,
        fit_procrustes_map,
        fit_shared_canonical_probe,
    )
    from arah.xfer.rotate import rotate_residual_block

_LAZY: dict[str, tuple[str, str | None]] = {
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "ArahMCPServer": ("arah.src_comp.mcp_server", "ArahMCPServer"),
    "ArchError": ("arah.errors", "ArchError"),
    "ArchSpec": ("arah.arch.spec", "ArchSpec"),
    "AuthoringRun": ("arah.run.loop", "AuthoringRun"),
    "BenchError": ("arah.errors", "BenchError"),
    "CapabilityRegistry": ("arah.claim.registry", "CapabilityRegistry"),
    "CertifiedShortcutRouter": ("arah.arch.ops", "CertifiedShortcutRouter"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "DatasetRef": ("arah.meter", "DatasetRef"),
    "ExposureLedger": ("arah.meter", "ExposureLedger"),
    "Harness": ("arah.store.objects", "Harness"),
    "HoldoutGuard": ("arah.eval.tiers", "HoldoutGuard"),
    "LQRCircuit": ("arah.src_comp.circuits", "LQRCircuit"),
    "LadderGate": ("arah.eval.tiers", "LadderGate"),
    "LeanTheoremAdapter": ("arah.claim.theorems", "LeanTheoremAdapter"),
    "LosslessSpeculativeDecoder": ("arah.arch.ops", "LosslessSpeculativeDecoder"),
    "LowRankUpdateOp": ("arah.edit.algebra", "LowRankUpdateOp"),
    "LyapunovStabilityContract": ("arah.eval.contracts", "LyapunovStabilityContract"),
    "ParetoArchive": ("arah.arch.shootout", "ParetoArchive"),
    "PreRegisteredScorecard": ("arah.bench.scorecard", "PreRegisteredScorecard"),
    "ProcedureLibrary": ("arah.src_comp.procedures", "ProcedureLibrary"),
    "ReportGuard": ("arah.claim.report", "ReportGuard"),
    "RunLimits": ("arah.run.loop", "RunLimits"),
    "SourceError": ("arah.errors", "SourceError"),
    "Store": ("arah.store.repo", "Store"),
    "TRMPBlock": ("arah.arch.ops", "TRMPBlock"),
    "TargetError": ("arah.errors", "TargetError"),
    "TraceEvent": ("arah.trace", "TraceEvent"),
    "TraceSession": ("arah.trace", "TraceSession"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "UCB1EditPrior": ("arah.run.loop", "UCB1EditPrior"),
    "XferError": ("arah.errors", "XferError"),
    "analyze_failures": ("arah.fb.failure_analysis", "analyze_failures"),
    "arch": ("arah.arch", None),
    "audit_loop_self_correction": ("arah.arch.diagnostics", "audit_loop_self_correction"),
    "audit_task_vector_merge": ("arah.donor.merge", "audit_task_vector_merge"),
    "bench": ("arah.bench", None),
    "bisect_regression": ("arah.run.bisect", "bisect_regression"),
    "build_composite_runtime": ("arah.compress.artifact", "build_composite_runtime"),
    "build_concept_manifold": ("arah.xfer.manifolds", "build_concept_manifold"),
    "cap": ("arah.cap", None),
    "carve_sublayers": ("arah.arch.ops", "carve_sublayers"),
    "certify_standalone_subprocess": ("arah.donor.merge", "certify_standalone_subprocess"),
    "certify_training_free": ("arah.training_free", "certify_training_free"),
    "check_artifact_claim": ("arah.claim.artifact", "check_artifact_claim"),
    "check_contract": ("arah.eval.contracts", "check_contract"),
    "checkout": ("arah.history.checkout", "checkout"),
    "claim": ("arah.claim", None),
    "compare_arms": ("arah.eval.compare", "compare_arms"),
    "compare_donors": ("arah.donor.dissect", "compare_donors"),
    "compare_payoff_matrix": ("arah.eval.compare", "compare_payoff_matrix"),
    "compile_and_verify_protocol": ("arah.claim.protocol", "compile_and_verify_protocol"),
    "compile_lqr_circuit": ("arah.src_comp.circuits", "compile_lqr_circuit"),
    "compose_patches": ("arah.edit.algebra", "compose_patches"),
    "compress": ("arah.compress", None),
    "compute_multiplier_report": ("arah.cap.noise_scaling", "compute_multiplier_report"),
    "construct_whitened_patch_filters": (
        "arah.fb.construct",
        "construct_whitened_patch_filters",
    ),
    "decompile_mod_add_circuit": ("arah.src_comp.circuits", "decompile_mod_add_circuit"),
    "diagnose_architecture_bottlenecks": (
        "arah.arch.diagnostics",
        "diagnose_architecture_bottlenecks",
    ),
    "diagnose_capacity": ("arah.cap.diagnose", "diagnose_capacity"),
    "diagnose_readout_vs_reasoning": (
        "arah.xfer.dark_fold",
        "diagnose_readout_vs_reasoning",
    ),
    "diagnose_stochastic_sampling": ("arah.cap.noise_scaling", "diagnose_stochastic_sampling"),
    "diagnose_three_axis_bottleneck": (
        "arah.cap.noise_scaling",
        "diagnose_three_axis_bottleneck",
    ),
    "donor": ("arah.donor", None),
    "edit": ("arah.edit", None),
    "eval": ("arah.eval", None),
    "exact_rational_ridge_fit": ("arah.fb.solvers", "exact_rational_ridge_fit"),
    "export_cyclonedx_ml_bom": ("arah.claim.interop", "export_cyclonedx_ml_bom"),
    "export_in_toto_statement": ("arah.claim.interop", "export_in_toto_statement"),
    "export_plain_safetensors": ("arah.compress.artifact", "export_plain_safetensors"),
    "fb": ("arah.fb", None),
    "fit_bezier_simplex": ("arah.donor.merge", "fit_bezier_simplex"),
    "fit_bradley_terry": ("arah.eval.compare", "fit_bradley_terry"),
    "fit_causal_interface": ("arah.xfer.procrustes", "fit_causal_interface"),
    "fit_procrustes_map": ("arah.xfer.procrustes", "fit_procrustes_map"),
    "fit_shared_canonical_probe": ("arah.xfer.procrustes", "fit_shared_canonical_probe"),
    "fit_temperature_oof": ("arah.eval.panels", "fit_temperature_oof"),
    "fold_self_gated_amplification": (
        "arah.xfer.dark_fold",
        "fold_self_gated_amplification",
    ),
    "gptq_compensate_block": ("arah.compress.formats", "gptq_compensate_block"),
    "ground_donors": ("arah.donor.dissect", "ground_donors"),
    "imprint_trajectory_into_layers": ("arah.xfer.imprint", "imprint_trajectory_into_layers"),
    "item_digest": ("arah.meter", "item_digest"),
    "items_digest": ("arah.meter", "items_digest"),
    "locate_causal_regions": ("arah.fb.ablation", "locate_causal_regions"),
    "lyapunov_stability_analysis": ("arah.eval.contracts", "lyapunov_stability_analysis"),
    "minimum_live_buffer_schedule": ("arah.tgt.schedule", "minimum_live_buffer_schedule"),
    "moe_routing_capacity_audit": ("arah.donor.stream", "moe_routing_capacity_audit"),
    "multinomial_irls_fit": ("arah.fb.solvers", "multinomial_irls_fit"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "optimal_correlated_fusion": ("arah.donor.merge", "optimal_correlated_fusion"),
    "plan_step_aware_precision": ("arah.tgt.schedule", "plan_step_aware_precision"),
    "preflight_budget": ("arah.tgt.profile", "preflight_budget"),
    "preflight_cheating_screen": ("arah.fb.failure_analysis", "preflight_cheating_screen"),
    "preview_edit": ("arah.fb.ablation", "preview_edit"),
    "probe_noise_scaling": ("arah.cap.noise_scaling", "probe_noise_scaling"),
    "profile_model_on_target": ("arah.tgt.profile", "profile_model_on_target"),
    "project_to_concept_manifold": ("arah.xfer.manifolds", "project_to_concept_manifold"),
    "propose_architecture_mutations": ("arah.arch.ops", "propose_architecture_mutations"),
    "read_composite": ("arah.compress.artifact", "read_composite"),
    "read_trace": ("arah.trace", "read_trace"),
    "revert": ("arah.history.checkout", "revert"),
    "reweight_subset_mass": ("arah.donor.merge", "reweight_subset_mass"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
    "rlda_fit": ("arah.fb.solvers", "rlda_fit"),
    "rotate_residual_block": ("arah.xfer.rotate", "rotate_residual_block"),
    "run": ("arah.run", None),
    "run_architecture_shootout": ("arah.arch.shootout", "run_architecture_shootout"),
    "run_authoring_loop": ("arah.src_comp.mcp_server", "run_authoring_loop"),
    "run_benchmark_suite": ("arah.bench.harness", "run_benchmark_suite"),
    "run_cegis": ("arah.src_comp.cegis", "run_cegis"),
    "self_normalized_eprocess": ("arah.eval.sequential", "self_normalized_eprocess"),
    "solve_residual_block": ("arah.fb.construct", "solve_residual_block"),
    "spectral_initialize_student": ("arah.xfer.manifolds", "spectral_initialize_student"),
    "speculative_decoding_plan": ("arah.tgt.roofline", "speculative_decoding_plan"),
    "src_comp": ("arah.src_comp", None),
    "ssm_stability_diagnostic": ("arah.arch.diagnostics", "ssm_stability_diagnostic"),
    "stream_layers": ("arah.donor.stream", "stream_layers"),
    "stream_moe_block": ("arah.donor.stream", "stream_moe_block"),
    "stream_ridge_fit": ("arah.fb.solvers", "stream_ridge_fit"),
    "stress_test_regimes": ("arah.eval.controls", "stress_test_regimes"),
    "switch": ("arah.history.checkout", "switch"),
    "tgt": ("arah.tgt", None),
    "trace": ("arah.trace", None),
    "trace_calls": ("arah.trace", "trace_calls"),
    "trace_reach": ("arah.reach", "trace_reach"),
    "track": ("arah.edit.tracking", "track"),
    "ulp_stability_spectrum": ("arah.fb.ablation", "ulp_stability_spectrum"),
    "untrack": ("arah.edit.tracking", "untrack"),
    "verify_contract_claim": ("arah.eval.oracles", "verify_contract_claim"),
    "water_filling_bit_allocation": ("arah.compress.pareto", "water_filling_bit_allocation"),
    "with_budget": ("arah.meter", "with_budget"),
    "write_composite": ("arah.compress.artifact", "write_composite"),
    "xfer": ("arah.xfer", None),
}

__all__ = [
    "AlarmPolicy",
    "ArahMCPServer",
    "ArchError",
    "ArchSpec",
    "AuditReport",
    "AuthoringRun",
    "Basis",
    "BenchError",
    "BufferDecl",
    "CapabilityRegistry",
    "CertifiedShortcutRouter",
    "Claim",
    "CommitLimits",
    "DatasetRef",
    "DriftEntry",
    "EvalBudget",
    "Exactness",
    "ExposureLedger",
    "Harness",
    "HoldoutGuard",
    "LQRCircuit",
    "LadderGate",
    "LeanTheoremAdapter",
    "LosslessSpeculativeDecoder",
    "LowRankUpdateOp",
    "LyapunovStabilityContract",
    "Manifest",
    "Module",
    "Overlay",
    "ParetoArchive",
    "PreRegisteredScorecard",
    "ProcedureLibrary",
    "Recipe",
    "Region",
    "ReportGuard",
    "RunLimits",
    "SourceError",
    "Status",
    "Store",
    "TRMPBlock",
    "TargetError",
    "TraceEvent",
    "TraceSession",
    "Transaction",
    "UCB1EditPrior",
    "VerifyReport",
    "WeightDecl",
    "WeightRecord",
    "XferError",
    "__version__",
    "aliases",
    "analyze_failures",
    "approximate",
    "arch",
    "audit",
    "audit_loop_self_correction",
    "audit_task_vector_merge",
    "author",
    "bench",
    "bisect_regression",
    "buffer",
    "build_composite_runtime",
    "build_concept_manifold",
    "cap",
    "carve_sublayers",
    "cast",
    "certify_standalone_subprocess",
    "certify_training_free",
    "check_artifact_claim",
    "check_contract",
    "checkout",
    "claim",
    "compare_arms",
    "compare_donors",
    "compare_payoff_matrix",
    "compile_and_verify_protocol",
    "compile_lqr_circuit",
    "compose_patches",
    "compress",
    "compute_multiplier_report",
    "construct_whitened_patch_filters",
    "decompile_mod_add_circuit",
    "diagnose_architecture_bottlenecks",
    "diagnose_capacity",
    "diagnose_readout_vs_reasoning",
    "diagnose_stochastic_sampling",
    "diagnose_three_axis_bottleneck",
    "digest",
    "donor",
    "drift",
    "drift_report",
    "edit",
    "empirical",
    "errors",
    "eval",
    "exact",
    "exact_rational_ridge_fit",
    "export_cyclonedx_ml_bom",
    "export_in_toto_statement",
    "export_plain_safetensors",
    "fb",
    "fit_bezier_simplex",
    "fit_bradley_terry",
    "fit_causal_interface",
    "fit_procrustes_map",
    "fit_shared_canonical_probe",
    "fit_temperature_oof",
    "fold_self_gated_amplification",
    "gptq_compensate_block",
    "ground_donors",
    "imprint_trajectory_into_layers",
    "item_digest",
    "items_digest",
    "load",
    "locate_causal_regions",
    "lyapunov_stability_analysis",
    "minimum_live_buffer_schedule",
    "moe_routing_capacity_audit",
    "multinomial_irls_fit",
    "null_space_fit",
    "optimal_correlated_fusion",
    "plan_step_aware_precision",
    "preflight_budget",
    "preflight_cheating_screen",
    "preview_edit",
    "probe_noise_scaling",
    "profile_model_on_target",
    "project_to_concept_manifold",
    "propose_architecture_mutations",
    "read_composite",
    "read_trace",
    "recipe",
    "records",
    "revert",
    "reweight_subset_mass",
    "ridge_fit",
    "rlda_fit",
    "rotate_residual_block",
    "run",
    "run_architecture_shootout",
    "run_authoring_loop",
    "run_benchmark_suite",
    "run_cegis",
    "save",
    "self_normalized_eprocess",
    "solve_residual_block",
    "spectral_initialize_student",
    "speculative",
    "speculative_decoding_plan",
    "src_comp",
    "ssm_stability_diagnostic",
    "stream_layers",
    "stream_moe_block",
    "stream_ridge_fit",
    "stress_test_regimes",
    "switch",
    "tgt",
    "trace",
    "trace_calls",
    "trace_reach",
    "track",
    "ulp_stability_spectrum",
    "untrack",
    "verify",
    "verify_contract_claim",
    "water_filling_bit_allocation",
    "weight",
    "with_budget",
    "write_composite",
    "xfer",
]


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value: Any = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)
