"""Editing a tracked model and rebuildable edit algebra: tracking
(:mod:`arah.edit.tracking`), change statistics and the diff alarm (:mod:`arah.edit.stats`),
commit checks (:mod:`arah.edit.checks`), transactions (:mod:`arah.edit.transaction`), and
typed edit algebra & behavioral patch composition (:mod:`arah.edit.algebra`).

Uses PEP 562 lazy exports so importing ``arah.edit`` never eagerly loads submodules,
``arah.store``, ``torch``, or POSIX-only modules (off-POSIX safe, zero import-time side
effects) while preserving callable ``arah.edit(...)`` transaction semantics.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.edit import algebra
    from arah.edit.algebra import (
        ALGEBRA_FORMAT,
        AddOp,
        BehavioralPatch,
        CompositionResult,
        CompositionStatus,
        ConflictDiagnosis,
        EditApplicationResult,
        EditOp,
        IndividualPatchResult,
        LowRankUpdateOp,
        ProjectOutOp,
        PruneMaskOp,
        Rank1CrossInterference,
        Rank1UpdateOp,
        ScaleOp,
        WriteKeyOp,
        apply_edit_op,
        apply_edit_op_certified,
        compile_edit_recipe,
        compose_patches,
        edit_op_from_json,
        verify_edit_weight_gap,
    )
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
    "ALGEBRA_FORMAT",
    "AddOp",
    "AlarmPolicy",
    "BehavioralPatch",
    "ClaimVerifier",
    "CommitLimits",
    "CompositionResult",
    "CompositionStatus",
    "ConflictDiagnosis",
    "DeltaStats",
    "EditApplicationResult",
    "EditOp",
    "IndividualPatchResult",
    "LowRankUpdateOp",
    "ProjectOutOp",
    "PruneMaskOp",
    "Rank1CrossInterference",
    "Rank1UpdateOp",
    "ScaleOp",
    "StagedChange",
    "Transaction",
    "VerifierResult",
    "VerifyContext",
    "WriteKeyOp",
    "algebra",
    "apply_edit_op",
    "apply_edit_op_certified",
    "build_changes",
    "compile_edit_recipe",
    "compose_patches",
    "delta_stats",
    "edit",
    "edit_op_from_json",
    "enforce_alarms",
    "modified_change",
    "structural_claims",
    "verify_edit_weight_gap",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Internal callable-module compatibility & submodules
    "__wrapped__": ("arah.edit.transaction", "edit"),
    "algebra": ("arah.edit.algebra", None),
    "checks": ("arah.edit.checks", None),
    "stats": ("arah.edit.stats", None),
    "tracking": ("arah.edit.tracking", None),
    "transaction": ("arah.edit.transaction", None),
    # checks
    "ClaimVerifier": ("arah.edit.checks", "ClaimVerifier"),
    "CommitLimits": ("arah.edit.checks", "CommitLimits"),
    "VerifierResult": ("arah.edit.checks", "VerifierResult"),
    "VerifyContext": ("arah.edit.checks", "VerifyContext"),
    "structural_claims": ("arah.edit.checks", "structural_claims"),
    # stats
    "AlarmPolicy": ("arah.edit.stats", "AlarmPolicy"),
    "DeltaStats": ("arah.edit.stats", "DeltaStats"),
    "build_changes": ("arah.edit.stats", "build_changes"),
    "delta_stats": ("arah.edit.stats", "delta_stats"),
    "enforce_alarms": ("arah.edit.stats", "enforce_alarms"),
    "modified_change": ("arah.edit.stats", "modified_change"),
    # transaction
    "StagedChange": ("arah.edit.transaction", "StagedChange"),
    "Transaction": ("arah.edit.transaction", "Transaction"),
    "edit": ("arah.edit.transaction", "edit"),
    # algebra (CORE 2b)
    "ALGEBRA_FORMAT": ("arah.edit.algebra", "ALGEBRA_FORMAT"),
    "AddOp": ("arah.edit.algebra", "AddOp"),
    "BehavioralPatch": ("arah.edit.algebra", "BehavioralPatch"),
    "CompositionResult": ("arah.edit.algebra", "CompositionResult"),
    "CompositionStatus": ("arah.edit.algebra", "CompositionStatus"),
    "ConflictDiagnosis": ("arah.edit.algebra", "ConflictDiagnosis"),
    "EditApplicationResult": ("arah.edit.algebra", "EditApplicationResult"),
    "EditOp": ("arah.edit.algebra", "EditOp"),
    "IndividualPatchResult": ("arah.edit.algebra", "IndividualPatchResult"),
    "LowRankUpdateOp": ("arah.edit.algebra", "LowRankUpdateOp"),
    "ProjectOutOp": ("arah.edit.algebra", "ProjectOutOp"),
    "PruneMaskOp": ("arah.edit.algebra", "PruneMaskOp"),
    "Rank1CrossInterference": ("arah.edit.algebra", "Rank1CrossInterference"),
    "Rank1UpdateOp": ("arah.edit.algebra", "Rank1UpdateOp"),
    "ScaleOp": ("arah.edit.algebra", "ScaleOp"),
    "WriteKeyOp": ("arah.edit.algebra", "WriteKeyOp"),
    "apply_edit_op": ("arah.edit.algebra", "apply_edit_op"),
    "apply_edit_op_certified": ("arah.edit.algebra", "apply_edit_op_certified"),
    "compile_edit_recipe": ("arah.edit.algebra", "compile_edit_recipe"),
    "compose_patches": ("arah.edit.algebra", "compose_patches"),
    "edit_op_from_json": ("arah.edit.algebra", "edit_op_from_json"),
    "verify_edit_weight_gap": ("arah.edit.algebra", "verify_edit_weight_gap"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)


class _CallableEditModule(types.ModuleType):
    """Module subclass making :mod:`arah.edit` callable as :func:`arah.edit.transaction.edit`."""

    def __call__(self, *args: Any, **kwargs: Any) -> Transaction:
        from arah.edit.transaction import edit as _edit

        return _edit(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableEditModule
