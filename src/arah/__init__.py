"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state. Store, edit and history
exports are loaded lazily on first attribute access so ``import arah`` does not import
POSIX-only store modules at import time.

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
* subpackages: :mod:`arah.recipe` (construction algebra), :mod:`arah.store` (content-addressed
  commit DAG and ``fsck``), :mod:`arah.edit` (tracking, diff alarms, commit checks and
  transactions), :mod:`arah.history` (``log``, ``show``, ``diff``, ``blame``, ``checkout``,
  ``switch``, ``revert``, ``verify_commit``), and module :mod:`arah.errors`
"""

from __future__ import annotations

import importlib
import sys
import types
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
    from arah.edit.checks import CommitLimits
    from arah.edit.stats import AlarmPolicy
    from arah.edit.tracking import track, untrack
    from arah.edit.transaction import Transaction, edit
    from arah.history.checkout import checkout, revert, switch
    from arah.store.objects import Harness
    from arah.store.repo import Store

_LAZY: dict[str, tuple[str, str]] = {
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "Harness": ("arah.store.objects", "Harness"),
    "Store": ("arah.store.repo", "Store"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "checkout": ("arah.history.checkout", "checkout"),
    "edit": ("arah.edit.transaction", "edit"),
    "revert": ("arah.history.checkout", "revert"),
    "switch": ("arah.history.checkout", "switch"),
    "track": ("arah.edit.tracking", "track"),
    "untrack": ("arah.edit.tracking", "untrack"),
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
    "checkout",
    "digest",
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
    "track",
    "untrack",
    "verify",
    "weight",
]


class _ArahModule(types.ModuleType):
    """Module subclass that keeps ``arah.edit`` bound to the public function rather than
    letting ``import arah.edit.*`` overwrite it with the ``arah.edit`` subpackage."""

    def __setattr__(self, name: str, value: object) -> None:
        if name == "edit" and isinstance(value, types.ModuleType) and value.__name__ == "arah.edit":
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)


sys.modules[__name__].__class__ = _ArahModule
