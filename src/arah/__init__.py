"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state. Store, edit, history,
donor, compression, metering, reach, certification, located feedback, capacity, runner,
benchmark, and hardware target exports are loaded lazily on first attribute access so
``import arah`` does not import POSIX-only modules at import time.

* authoring: :class:`Module`, :func:`weight`, :func:`buffer`, :func:`author`
* inspection: :func:`records`, :func:`aliases`, :func:`audit`, :class:`AuditReport`,
  :class:`WeightRecord`, :class:`Basis`, :func:`drift`, :func:`drift_report`,
  :class:`DriftEntry`, :func:`cast`
* evaluation: :class:`EvalBudget` (limits checked before any recipe is evaluated)
* checkpoints: :func:`save`, :func:`load`, :func:`verify`, :class:`Manifest`,
  :class:`VerifyReport`
* claims: :class:`Claim`, :func:`exact`, :func:`approximate`, :func:`empirical`,
  :func:`speculative`, :class:`Status`, :class:`Exactness`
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
  :class:`AuthoringRun`, :class:`RunLimits`, :func:`bisect_regression`
* benchmarks & hardware targets: :class:`BenchError`, :class:`TargetError`,
  :class:`PreRegisteredScorecard`, :func:`run_benchmark_suite`,
  :func:`profile_model_on_target`, :func:`minimum_live_buffer_schedule`,
  :func:`plan_step_aware_precision`
* subpackages: :mod:`arah.recipe` (construction algebra), :mod:`arah.donor` (lazy,
  digest-pinned donor handles, layouts, conversion, descriptive inspection, out-of-core
  streaming, static/comparative dissection, controlled selection, surgical transplant,
  float-exact growth and multi-parent merges), :mod:`arah.compress` (weight compression
  plans, partition certificates, runtime loading and Pareto format search),
  :mod:`arah.eval` (contracts, oracle gates, sequential testing, isolated tiers, shift
  barriers, panels, controls and comparisons), :mod:`arah.claim` (artifact-bound claims,
  two-layer certificates, e-BH certification, capability registry and report guard),
  :mod:`arah.fb` (forward-only causal attribution, counterfactual edit previews, ULP
  stability spectra, closed-form ridge/null-space/exact rational solvers, epistasis and
  D-optimal active probes), :mod:`arah.cap` (scoped capacity diagnostics, controlled
  capacity-vs-data scaling and VoI/Smith experiment planning), :mod:`arah.run` (epoch-like
  authoring runner, exploratory branches, bounded epoch briefs and behavioral git-bisect),
  :mod:`arah.bench` (pre-registered scorecards, built-in and external WSP benchmark tasks
  and harness evaluator), :mod:`arah.tgt` (hardware target profiling, roofline/Amdahl
  bounds, exact DAG live-buffer scheduling and step-aware mixed-precision planning),
  :mod:`arah.store` (content-addressed commit DAG and ``fsck``), :mod:`arah.edit`
  (tracking, diff alarms, commit checks, transactions and rebuildable edit algebra),
  :mod:`arah.history` (``log``, ``show``, ``diff``, ``blame``, ``checkout``, ``switch``,
  ``revert``, ``verify_commit``), and module :mod:`arah.errors`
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
    from arah import bench, cap, claim, compress, donor, eval, fb, run, tgt
    from arah.bench.harness import run_benchmark_suite
    from arah.bench.scorecard import PreRegisteredScorecard
    from arah.cap.diagnose import diagnose_capacity
    from arah.claim.registry import CapabilityRegistry
    from arah.claim.report import ReportGuard
    from arah.donor.dissect import compare_donors, ground_donors
    from arah.donor.merge import certify_standalone_subprocess
    from arah.donor.stream import stream_layers, stream_moe_block
    from arah.edit.algebra import compose_patches
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
    from arah.errors import BenchError, TargetError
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
    from arah.store.objects import Harness
    from arah.store.repo import Store
    from arah.tgt.profile import profile_model_on_target
    from arah.tgt.schedule import minimum_live_buffer_schedule, plan_step_aware_precision
    from arah.training_free import certify_training_free

_LAZY: dict[str, tuple[str, str | None]] = {
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "AuthoringRun": ("arah.run.loop", "AuthoringRun"),
    "BenchError": ("arah.errors", "BenchError"),
    "CapabilityRegistry": ("arah.claim.registry", "CapabilityRegistry"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "Harness": ("arah.store.objects", "Harness"),
    "HoldoutGuard": ("arah.eval.tiers", "HoldoutGuard"),
    "PreRegisteredScorecard": ("arah.bench.scorecard", "PreRegisteredScorecard"),
    "ReportGuard": ("arah.claim.report", "ReportGuard"),
    "RunLimits": ("arah.run.loop", "RunLimits"),
    "Store": ("arah.store.repo", "Store"),
    "TargetError": ("arah.errors", "TargetError"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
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
    "compose_patches": ("arah.edit.algebra", "compose_patches"),
    "compress": ("arah.compress", None),
    "diagnose_capacity": ("arah.cap.diagnose", "diagnose_capacity"),
    "donor": ("arah.donor", None),
    "edit": ("arah.edit", None),
    "eval": ("arah.eval", None),
    "exact_rational_ridge_fit": ("arah.fb.solvers", "exact_rational_ridge_fit"),
    "fb": ("arah.fb", None),
    "ground_donors": ("arah.donor.dissect", "ground_donors"),
    "locate_causal_regions": ("arah.fb.ablation", "locate_causal_regions"),
    "minimum_live_buffer_schedule": ("arah.tgt.schedule", "minimum_live_buffer_schedule"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "plan_step_aware_precision": ("arah.tgt.schedule", "plan_step_aware_precision"),
    "preview_edit": ("arah.fb.ablation", "preview_edit"),
    "profile_model_on_target": ("arah.tgt.profile", "profile_model_on_target"),
    "revert": ("arah.history.checkout", "revert"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
    "run": ("arah.run", None),
    "run_benchmark_suite": ("arah.bench.harness", "run_benchmark_suite"),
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
}

__all__ = [
    "AlarmPolicy",
    "AuditReport",
    "AuthoringRun",
    "Basis",
    "BenchError",
    "BufferDecl",
    "CapabilityRegistry",
    "Claim",
    "CommitLimits",
    "DriftEntry",
    "EvalBudget",
    "Exactness",
    "Harness",
    "HoldoutGuard",
    "Manifest",
    "Module",
    "Overlay",
    "PreRegisteredScorecard",
    "Recipe",
    "Region",
    "ReportGuard",
    "RunLimits",
    "Status",
    "Store",
    "TargetError",
    "Transaction",
    "VerifyReport",
    "WeightDecl",
    "WeightRecord",
    "__version__",
    "aliases",
    "approximate",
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
    "compose_patches",
    "compress",
    "diagnose_capacity",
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
    "fb",
    "ground_donors",
    "load",
    "locate_causal_regions",
    "minimum_live_buffer_schedule",
    "null_space_fit",
    "plan_step_aware_precision",
    "preview_edit",
    "profile_model_on_target",
    "recipe",
    "records",
    "revert",
    "ridge_fit",
    "run",
    "run_benchmark_suite",
    "save",
    "speculative",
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
