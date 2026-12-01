"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state. Store, edit, history,
donor, compression, metering, reach, and certification exports are loaded lazily on first
attribute access so ``import arah`` does not import POSIX-only modules at import time.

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
* subpackages: :mod:`arah.recipe` (construction algebra), :mod:`arah.donor` (lazy,
  digest-pinned donor handles, layouts, conversion and descriptive inspection),
  :mod:`arah.compress` (weight compression plans, partition certificates, runtime loading
  and Pareto format search), :mod:`arah.store` (content-addressed commit DAG and ``fsck``),
  :mod:`arah.edit` (tracking, diff alarms, commit checks and transactions),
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
    from arah import compress, donor
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
    from arah.history.checkout import checkout, revert, switch
    from arah.meter import with_budget
    from arah.reach import trace_reach
    from arah.store.objects import Harness
    from arah.store.repo import Store
    from arah.training_free import certify_training_free

_LAZY: dict[str, tuple[str, str | None]] = {
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "Harness": ("arah.store.objects", "Harness"),
    "Store": ("arah.store.repo", "Store"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "certify_training_free": ("arah.training_free", "certify_training_free"),
    "checkout": ("arah.history.checkout", "checkout"),
    "compress": ("arah.compress", None),
    "donor": ("arah.donor", None),
    "edit": ("arah.edit", None),
    "revert": ("arah.history.checkout", "revert"),
    "switch": ("arah.history.checkout", "switch"),
    "trace_reach": ("arah.reach", "trace_reach"),
    "track": ("arah.edit.tracking", "track"),
    "untrack": ("arah.edit.tracking", "untrack"),
    "with_budget": ("arah.meter", "with_budget"),
}

__all__ = [
    "AlarmPolicy",
    "AuditReport",
    "Basis",
    "BufferDecl",
    "Claim",
    "CommitLimits",
    "DriftEntry",
    "EvalBudget",
    "Exactness",
    "Harness",
    "Manifest",
    "Module",
    "Overlay",
    "Recipe",
    "Region",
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
    "buffer",
    "cast",
    "certify_training_free",
    "checkout",
    "compress",
    "digest",
    "donor",
    "drift",
    "drift_report",
    "edit",
    "empirical",
    "errors",
    "exact",
    "load",
    "recipe",
    "records",
    "revert",
    "save",
    "speculative",
    "switch",
    "trace_reach",
    "track",
    "untrack",
    "verify",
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
