"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state. Store, edit, history,
donor, compression, metering, reach, certification, located feedback, capacity, and runner
exports are loaded lazily on first attribute access so ``import arah`` does not import
POSIX-only modules at import time.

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
  :func:`checkout`, :func:`switch`, :func:`revert`
* donor compilation & certification: :func:`with_budget`, :func:`trace_reach`,
  :func:`certify_training_free`
* evaluation & evidence-gated claims: :func:`check_contract`,
  :func:`verify_contract_claim`, :class:`HoldoutGuard`, :func:`compare_arms`,
  :class:`CapabilityRegistry`, :class:`ReportGuard`
* located feedback, capacity & authoring runner: :func:`locate_causal_regions`,
  :func:`preview_edit`, :func:`ulp_stability_spectrum`, :func:`ridge_fit`,
  :func:`null_space_fit`, :func:`exact_rational_ridge_fit`, :func:`diagnose_capacity`,
  :class:`AuthoringRun`, :class:`RunLimits`, :func:`bisect_regression`
* subpackages: :mod:`arah.recipe` (construction algebra), :mod:`arah.donor` (lazy,
  digest-pinned donor handles, layouts, conversion and descriptive inspection),
  :mod:`arah.compress` (weight compression plans, partition certificates, runtime loading
  and Pareto format search), :mod:`arah.eval` (contracts, oracle gates, sequential
  testing, isolated tiers, shift barriers, panels, controls and comparisons),
  :mod:`arah.claim` (artifact-bound claims, two-layer certificates, e-BH certification,
  capability registry and report guard), :mod:`arah.fb` (forward-only causal attribution,
  counterfactual edit previews, ULP stability spectra, closed-form ridge/null-space/exact
  rational solvers, epistasis and D-optimal active probes), :mod:`arah.cap` (scoped
  capacity diagnostics, controlled capacity-vs-data scaling and VoI/Smith experiment
  planning), :mod:`arah.run` (epoch-like authoring runner, exploratory branches, bounded
  epoch briefs and behavioral git-bisect), :mod:`arah.store` (content-addressed commit DAG
  and ``fsck``), :mod:`arah.edit` (tracking, diff alarms, commit checks and
  transactions), :mod:`arah.history` (``log``, ``show``, ``diff``, ``blame``,
  ``checkout``, ``switch``, ``revert``, ``verify_commit``), and module :mod:`arah.errors`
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
    from arah import cap, claim, compress, donor, eval, fb, run
    from arah.cap.diagnose import diagnose_capacity
    from arah.claim.registry import CapabilityRegistry
    from arah.claim.report import ReportGuard
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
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
    from arah.training_free import certify_training_free

_LAZY: dict[str, tuple[str, str | None]] = {
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "AuthoringRun": ("arah.run.loop", "AuthoringRun"),
    "CapabilityRegistry": ("arah.claim.registry", "CapabilityRegistry"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "Harness": ("arah.store.objects", "Harness"),
    "HoldoutGuard": ("arah.eval.tiers", "HoldoutGuard"),
    "ReportGuard": ("arah.claim.report", "ReportGuard"),
    "RunLimits": ("arah.run.loop", "RunLimits"),
    "Store": ("arah.store.repo", "Store"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "bisect_regression": ("arah.run.bisect", "bisect_regression"),
    "cap": ("arah.cap", None),
    "certify_training_free": ("arah.training_free", "certify_training_free"),
    "check_contract": ("arah.eval.contracts", "check_contract"),
    "checkout": ("arah.history.checkout", "checkout"),
    "claim": ("arah.claim", None),
    "compare_arms": ("arah.eval.compare", "compare_arms"),
    "compress": ("arah.compress", None),
    "diagnose_capacity": ("arah.cap.diagnose", "diagnose_capacity"),
    "donor": ("arah.donor", None),
    "edit": ("arah.edit", None),
    "eval": ("arah.eval", None),
    "exact_rational_ridge_fit": ("arah.fb.solvers", "exact_rational_ridge_fit"),
    "fb": ("arah.fb", None),
    "locate_causal_regions": ("arah.fb.ablation", "locate_causal_regions"),
    "null_space_fit": ("arah.fb.solvers", "null_space_fit"),
    "preview_edit": ("arah.fb.ablation", "preview_edit"),
    "revert": ("arah.history.checkout", "revert"),
    "ridge_fit": ("arah.fb.solvers", "ridge_fit"),
    "run": ("arah.run", None),
    "switch": ("arah.history.checkout", "switch"),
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
    "Recipe",
    "Region",
    "ReportGuard",
    "RunLimits",
    "Status",
    "Store",
    "Transaction",
    "VerifyReport",
    "WeightDecl",
    "WeightRecord",
    "__version__",
    "aliases",
    "approximate",
    "audit",
    "author",
    "bisect_regression",
    "buffer",
    "cap",
    "cast",
    "certify_training_free",
    "check_contract",
    "checkout",
    "claim",
    "compare_arms",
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
    "load",
    "locate_causal_regions",
    "null_space_fit",
    "preview_edit",
    "recipe",
    "records",
    "revert",
    "ridge_fit",
    "run",
    "save",
    "speculative",
    "switch",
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
