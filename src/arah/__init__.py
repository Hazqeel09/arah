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

__version__ = "0.1.0"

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
    from arah import arch, bench, cap, claim, compress, donor, eval, fb, run, src_comp, tgt, xfer
    from arah.arch.ops import CertifiedShortcutRouter
    from arah.arch.shootout import ParetoArchive, run_architecture_shootout
    from arah.arch.spec import ArchSpec
    from arah.bench.harness import run_benchmark_suite
    from arah.bench.scorecard import PreRegisteredScorecard
    from arah.cap.diagnose import diagnose_capacity
    from arah.cap.noise_scaling import diagnose_three_axis_bottleneck, probe_noise_scaling
    from arah.claim.interop import export_cyclonedx_ml_bom, export_in_toto_statement
    from arah.claim.protocol import compile_and_verify_protocol
    from arah.claim.registry import CapabilityRegistry
    from arah.claim.report import ReportGuard
    from arah.claim.theorems import LeanTheoremAdapter
    from arah.donor.dissect import compare_donors, ground_donors
    from arah.donor.merge import certify_standalone_subprocess
    from arah.donor.stream import stream_layers, stream_moe_block
    from arah.edit.algebra import compose_patches
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
    from arah.errors import ArchError, BenchError, SourceError, TargetError, XferError
    from arah.eval.compare import compare_arms
    from arah.eval.contracts import check_contract
    from arah.eval.oracles import verify_contract_claim
    from arah.eval.tiers import HoldoutGuard
    from arah.fb.ablation import locate_causal_regions, preview_edit, ulp_stability_spectrum
    from arah.fb.solvers import exact_rational_ridge_fit, null_space_fit, ridge_fit
    from arah.history.checkout import checkout, revert, switch
    from arah.meter import with_budget
    from arah.reach import trace_reach
    from arah.run.bisect import bisect_regression
    from arah.run.loop import AuthoringRun, RunLimits
    from arah.src_comp.cegis import run_cegis
    from arah.src_comp.circuits import decompile_mod_add_circuit
    from arah.src_comp.mcp_server import ArahMCPServer, run_authoring_loop
    from arah.src_comp.procedures import ProcedureLibrary
    from arah.store.objects import Harness
    from arah.store.repo import Store
    from arah.tgt.profile import profile_model_on_target
    from arah.tgt.schedule import minimum_live_buffer_schedule, plan_step_aware_precision
    from arah.training_free import certify_training_free
    from arah.xfer.dark_fold import (
        diagnose_readout_vs_reasoning,
        fold_self_gated_amplification,
    )
    from arah.xfer.imprint import imprint_trajectory_into_layers
    from arah.xfer.procrustes import fit_causal_interface, fit_procrustes_map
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
    "Harness": ("arah.store.objects", "Harness"),
    "HoldoutGuard": ("arah.eval.tiers", "HoldoutGuard"),
    "LeanTheoremAdapter": ("arah.claim.theorems", "LeanTheoremAdapter"),
    "ParetoArchive": ("arah.arch.shootout", "ParetoArchive"),
    "PreRegisteredScorecard": ("arah.bench.scorecard", "PreRegisteredScorecard"),
    "ProcedureLibrary": ("arah.src_comp.procedures", "ProcedureLibrary"),
    "ReportGuard": ("arah.claim.report", "ReportGuard"),
    "RunLimits": ("arah.run.loop", "RunLimits"),
    "SourceError": ("arah.errors", "SourceError"),
    "Store": ("arah.store.repo", "Store"),
    "TargetError": ("arah.errors", "TargetError"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "XferError": ("arah.errors", "XferError"),
    "arch": ("arah.arch", None),
    "bench": ("arah.bench", None),
    "bisect_regression": ("arah.run.bisect", "bisect_regression"),
    "cap": ("arah.cap", None),
    "certify_standalone_subprocess": ("arah.donor.merge", "certify_standalone_subprocess"),
    "certify_training_free": ("arah.training_free", "certify_training_free"),
    "check_contract": ("arah.eval.contracts", "check_contract"),
    "checkout": ("arah.history.checkout", "checkout"),
    "claim": ("arah.claim", None),
    "compare_arms": ("arah.eval.compare", "compare_arms"),
    "compare_donors": ("arah.donor.dissect", "compare_donors"),
    "compile_and_verify_protocol": ("arah.claim.protocol", "compile_and_verify_protocol"),
    "compose_patches": ("arah.edit.algebra", "compose_patches"),
    "compress": ("arah.compress", None),
    "decompile_mod_add_circuit": ("arah.src_comp.circuits", "decompile_mod_add_circuit"),
    "diagnose_capacity": ("arah.cap.diagnose", "diagnose_capacity"),
    "diagnose_readout_vs_reasoning": (
        "arah.xfer.dark_fold",
        "diagnose_readout_vs_reasoning",
    ),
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
    "fb": ("arah.fb", None),
    "fit_causal_interface": ("arah.xfer.procrustes", "fit_causal_interface"),
    "fit_procrustes_map": ("arah.xfer.procrustes", "fit_procrustes_map"),
    "fold_self_gated_amplification": (
        "arah.xfer.dark_fold",
        "fold_self_gated_amplification",
    ),
    "ground_donors": ("arah.donor.dissect", "ground_donors"),
    "imprint_trajectory_into_layers": ("arah.xfer.imprint", "imprint_trajectory_into_layers"),
    "locate_causal_regions": ("arah.fb.ablation", "locate_causal_regions"),
    "minimum_live_buffer_schedule": ("arah.tgt.schedule", "minimum_live_buffer_schedule"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "plan_step_aware_precision": ("arah.tgt.schedule", "plan_step_aware_precision"),
    "preview_edit": ("arah.fb.ablation", "preview_edit"),
    "probe_noise_scaling": ("arah.cap.noise_scaling", "probe_noise_scaling"),
    "profile_model_on_target": ("arah.tgt.profile", "profile_model_on_target"),
    "revert": ("arah.history.checkout", "revert"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
    "rotate_residual_block": ("arah.xfer.rotate", "rotate_residual_block"),
    "run": ("arah.run", None),
    "run_architecture_shootout": ("arah.arch.shootout", "run_architecture_shootout"),
    "run_authoring_loop": ("arah.src_comp.mcp_server", "run_authoring_loop"),
    "run_benchmark_suite": ("arah.bench.harness", "run_benchmark_suite"),
    "run_cegis": ("arah.src_comp.cegis", "run_cegis"),
    "src_comp": ("arah.src_comp", None),
    "stream_layers": ("arah.donor.stream", "stream_layers"),
    "stream_moe_block": ("arah.donor.stream", "stream_moe_block"),
    "switch": ("arah.history.checkout", "switch"),
    "tgt": ("arah.tgt", None),
    "trace_reach": ("arah.reach", "trace_reach"),
    "track": ("arah.edit.tracking", "track"),
    "ulp_stability_spectrum": ("arah.fb.ablation", "ulp_stability_spectrum"),
    "untrack": ("arah.edit.tracking", "untrack"),
    "verify_contract_claim": ("arah.eval.oracles", "verify_contract_claim"),
    "with_budget": ("arah.meter", "with_budget"),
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
    "DriftEntry",
    "EvalBudget",
    "Exactness",
    "Harness",
    "HoldoutGuard",
    "LeanTheoremAdapter",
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
    "TargetError",
    "Transaction",
    "VerifyReport",
    "WeightDecl",
    "WeightRecord",
    "XferError",
    "__version__",
    "aliases",
    "approximate",
    "arch",
    "audit",
    "author",
    "bench",
    "bisect_regression",
    "buffer",
    "cap",
    "cast",
    "certify_standalone_subprocess",
    "certify_training_free",
    "check_contract",
    "checkout",
    "claim",
    "compare_arms",
    "compare_donors",
    "compile_and_verify_protocol",
    "compose_patches",
    "compress",
    "decompile_mod_add_circuit",
    "diagnose_capacity",
    "diagnose_readout_vs_reasoning",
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
    "fb",
    "fit_causal_interface",
    "fit_procrustes_map",
    "fold_self_gated_amplification",
    "ground_donors",
    "imprint_trajectory_into_layers",
    "load",
    "locate_causal_regions",
    "minimum_live_buffer_schedule",
    "null_space_fit",
    "plan_step_aware_precision",
    "preview_edit",
    "probe_noise_scaling",
    "profile_model_on_target",
    "recipe",
    "records",
    "revert",
    "ridge_fit",
    "rotate_residual_block",
    "run",
    "run_architecture_shootout",
    "run_authoring_loop",
    "run_benchmark_suite",
    "run_cegis",
    "save",
    "speculative",
    "src_comp",
    "stream_layers",
    "stream_moe_block",
    "switch",
    "tgt",
    "trace_reach",
    "track",
    "ulp_stability_spectrum",
    "untrack",
    "verify",
    "verify_contract_claim",
    "weight",
    "with_budget",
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
