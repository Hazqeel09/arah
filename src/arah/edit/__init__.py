"""Editing a tracked model: tracking (:mod:`arah.edit.tracking`), change statistics and the
diff alarm (:mod:`arah.edit.stats`), commit checks (:mod:`arah.edit.checks`) and
transactions (:mod:`arah.edit.transaction`)."""

from __future__ import annotations

import sys
import types
from typing import Any

from arah.edit.checks import (
    ClaimVerifier,
    CommitLimits,
    VerifierResult,
    VerifyContext,
    structural_claims,
)
from arah.edit.stats import (
    AlarmPolicy,
    DeltaStats,
    build_changes,
    delta_stats,
    enforce_alarms,
    modified_change,
)
from arah.edit.transaction import StagedChange, Transaction, edit

__all__ = [
    "AlarmPolicy",
    "ClaimVerifier",
    "CommitLimits",
    "DeltaStats",
    "StagedChange",
    "Transaction",
    "VerifierResult",
    "VerifyContext",
    "build_changes",
    "delta_stats",
    "edit",
    "enforce_alarms",
    "modified_change",
    "structural_claims",
]

__wrapped__ = edit


class _CallableEditModule(types.ModuleType):
    """Module subclass making :mod:`arah.edit` callable as :func:`arah.edit.transaction.edit`."""

    def __call__(self, *args: Any, **kwargs: Any) -> Transaction:
        return edit(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableEditModule
