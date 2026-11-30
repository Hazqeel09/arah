"""Transactions: stage edits to a tracked model, check them, and commit them atomically.

::

    with model.edit("strengthen class-2 read-out", author="claude") as tx:
        tx.overlay("head.weight", (2, slice(0, 4)), full(0.5), why="...")
    tx.commit_id  # the new commit on the tracked branch

:func:`edit` (also :meth:`arah.Module.edit`) opens a :class:`Transaction` on a model tracked
with :func:`arah.edit.tracking.track`. Inside the ``with`` block the staging methods
(:meth:`~Transaction.overlay`, :meth:`~Transaction.replace`, :meth:`~Transaction.author`,
:meth:`~Transaction.delete`) validate eagerly and never write. On a clean exit the whole edit
is applied, checked and committed as one immutable commit, or refused with nothing changed.

**The exit pipeline.**

1. Entry checks: the model is tracked, not ``dirty``, and its records still equal the
   committed ones (``edit.out_of_band`` names an ``author``, re-declaration or delete made
   outside the transaction, including inside its body). On an unborn branch the records
   are compared with those at entry instead, and every record counts as added.
2. The staged operations become write plans; nothing staged on a born branch is
   ``edit.empty`` (unless ``allow_empty``).
3. Every evaluation budget is checked, then every value is materialised.
4. The plans are applied atomically (:func:`arah.module._atomic`). From here any failure,
   including ``KeyboardInterrupt``, rolls the model back bit-exactly and re-raises; if the
   rollback itself fails, :class:`~arah.errors.RollbackError` is raised and the tracker is
   marked ``dirty`` (every later edit is refused with ``edit.dirty``).
5. Checks, in order: :func:`arah.audit` (``edit.audit``), :func:`arah.drift.drift_report`
   (``edit.drift``: a value written outside its recipe, in the body or before), the live
   records against committed plus staged (``edit.out_of_band``), each verifier
   (``edit.claims``), the :class:`~arah.edit.checks.CommitLimits` (``edit.limits``) and the
   diff alarm (``edit.alarm`` with ``on_alarm="block"``; by default alarms are recorded).
6. The commit's objects are built: changed records (pinned per the store's pin rule),
   value and imported blobs, trees, ``Changes`` parts and the commit.
7. They are written (blobs, records, trees, changes, commit: children first).
8. The branch moves by compare-and-swap under the store lock. If another writer moved it,
   :class:`~arah.errors.StoreConflictError` (``store.conflict``, naming both ids) is raised
   and the model is rolled back; the objects already written stay unreferenced (fsck lists
   them).
9. The tracker records the new head and committed state, resets its gradient counters and
   re-syncs its hooks.

**Floating point.** Steps 3 to 6 run under one :func:`arah._fpenv.exact_fp` guard, so a
commit probes torch's worker pool for flush-to-zero once (plus once more on exit when user
code ran: a ``from_function`` recipe or a verifier other than the default), whatever the
number of tensors. The guard closes before anything is written to the store.

**Cost.** With the default ``drift_check="full"`` a commit walks the whole model (audit,
records, a digest of every tensor, every tree level). With ``drift_check="fast"`` and a model
that still matches the fingerprint its last commit left (:mod:`arah.edit._index`: one pass
of identity and tuple comparisons, about 40 ms at 90,000 tensors), the work is
proportional to the staged tensors: their values and statistics, their records, the trees
on their paths (rebuilt from the parent's with :func:`~arah.store.objects.update_trees`) and
two small objects; untouched tensors are never re-digested, re-audited or re-serialised.
See :meth:`Transaction._check_and_build_fast` for why that stays sound, and what only
``"full"`` sees (writes through ``.data`` or numpy, which bump no version counter). A model
that changed since its last commit, a root commit, or a delete of one name of a tie take
the whole-model path. Either way a commit holds every new value and a CPU copy of every
overwritten value at once.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from operator import attrgetter, is_
from types import MappingProxyType
from typing import Any, Literal

import torch
from torch import nn

from arah import _io, tensor_id
from arah._canonical import canonical_loads
from arah._fpenv import exact_fp
from arah.basis import Basis, check_basis, check_claims, check_text
from arah.claims import Claim
from arah.drift import drift_report
from arah.edit._index import ModelIndex
from arah.edit.checks import (
    ClaimVerifier,
    CommitLimits,
    VerifierResult,
    VerifyContext,
    dropped_claims,
    structural_claims,
)
from arah.edit.stats import AlarmPolicy, build_changes, delta_stats, enforce_alarms, modified_change
from arah.edit.tracking import (
    Tracker,
    assert_matches_committed,
    gradient_info,
    record_oid,
    tracker_of,
)
from arah.errors import (
    ArahError,
    RollbackError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    TransactionError,
)
from arah.module import (
    _RECORDS,
    UNSPECIFIED_AUTHOR,
    BufferDecl,
    Kind,
    WeightDecl,
    WeightRecord,
    _Atomic,
    _atomic,
    _groups,
    _Plan,
    _plan,
    _plan_decl,
    _resolve,
    _slot,
    _slot_index,
    _SlotIndex,
    _unwrap,
    audit,
    records,
)
from arah.recipe import Construction, EvalBudget, Imported, Recipe
from arah.recipe.recipe import OverlayOp
from arah.store.objects import (
    Changes,
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    TensorChange,
    TreeEntry,
    TreeObject,
    VerifierOutcome,
    build_trees,
    check_extensions,
    update_trees,
)
from arah.store.repo import AUTHOR_MAX, MESSAGE_MAX, Store

__all__ = ["PREVIEW_MAX_CHARS", "StagedChange", "Transaction", "edit"]

PREVIEW_MAX_CHARS = 2000
"""Default size bound of :meth:`Transaction.preview`."""

_SUBJECT_CUT = " [cut: the commit holds the full text]"
"""Appended to a reflog subject that had to be shortened (never cut silently)."""

_NO_OVERLAYS: Mapping[str, int] = MappingProxyType({"kept": 0, "added": 0, "removed": 0})
_is_none = partial(is_, None)
_grad = attrgetter("grad")

Op = Literal["overlay", "replace", "author", "delete"]


def _invalid(message: str, path: str | None = None, hint: str | None = None) -> TransactionError:
    return TransactionError(message, code="edit.invalid", path=path, hint=hint)


def _staging(message: str, name: str | None = None, hint: str | None = None) -> TransactionError:
    return TransactionError(message, code="edit.staging", path=name, hint=hint)


def _shown(names: Sequence[str], limit: int = 20) -> str:
    out = ", ".join(repr(n) for n in names[:limit])
    return out + (f" and {len(names) - limit} more" if len(names) > limit else "")


@dataclass(frozen=True)
class StagedChange:
    """One staged operation, in staging order: ``op`` (``overlay``, ``replace``,
    ``author`` or ``delete``), the ``name`` it targets and a one-line ``summary``."""

    op: Op
    name: str
    summary: str


@dataclass
class _Pending:
    """The staged state of one written tensor (every op on a name folds into it)."""

    name: str
    owner: nn.Module
    local: str
    tensor_id: int
    kind: Kind
    recipe: Recipe
    claims: tuple[Claim, ...]
    basis: Basis
    citation: str | None
    derivation: str | None
    requires_grad: bool | None = None
    budget: EvalBudget | None = None
    values: torch.Tensor | None = None
    expected_digest: str | None = None


@dataclass
class _Prepared:
    """Everything a checked commit writes (built under the floating-point guard), and the
    tracker state it leads to."""

    blobs: dict[str, torch.Tensor]
    objects: list[RecordObject | TreeObject | Changes]
    commit: Commit
    parts: tuple[Changes, ...]
    committed: Mapping[str, tuple[WeightRecord, str]]
    index: ModelIndex
    """The model's fingerprint after the commit (the next commit's fast path)."""
    sync: bool
    """Whether the gradient hooks need a re-sync (parameters or requires_grad changed)."""


def _check_attached(model: nn.Module, tracker: Tracker) -> str:
    """Return ``tracker.branch`` if attached, else refuse detached HEAD with ``edit.untracked``."""
    if tracker.branch is None:
        raise TransactionError(
            f"{type(model).__name__} is in detached HEAD state at commit {tracker.head}; "
            "edits require a branch",
            code="edit.untracked",
            hint="switch to a branch with arah.switch(model, branch) before editing",
        )
    return tracker.branch


def _model_class(model: nn.Module) -> str:
    cls = type(model)
    return f"{cls.__module__}:{cls.__qualname__}"


def _overlay_counts(old: Recipe | None, new: Recipe | None) -> dict[str, int]:
    """``{"kept", "added", "removed"}``: the overlays both recipes share as a prefix (on the
    same base), the new ones after it and the old ones after it."""
    if new is None:
        return dict(_NO_OVERLAYS)
    if old is None or old.base != new.base or old.spec != new.spec:
        return {
            "kept": 0,
            "added": len(new.overlays),
            "removed": 0 if old is None else len(old.overlays),
        }
    kept = 0
    for a, b in zip(old.overlays, new.overlays, strict=False):
        if a != b:
            break
        kept += 1
    return {"kept": kept, "added": len(new.overlays) - kept, "removed": len(old.overlays) - kept}


def _deleted_change(prev: WeightRecord) -> TensorChange:
    return TensorChange(
        "deleted", math.prod(prev.recipe.spec.shape), *(None,) * 7, False, _NO_OVERLAYS
    )


def _subject(why: str, root: bool) -> str:
    """The reflog line's message: the first non-blank line of ``why``, prefixed like git,
    at most :data:`~arah.store.repo.MESSAGE_MAX` characters (a cut is marked)."""
    line = next(ln.strip() for ln in why.splitlines() if ln.strip())
    text = f"{'commit (initial)' if root else 'commit'}: {line}"
    if len(text) > MESSAGE_MAX:
        text = text[: MESSAGE_MAX - len(_SUBJECT_CUT)] + _SUBJECT_CUT
    return text


def _rollback_failed(e: BaseException) -> bool:
    """Whether ``e`` (or what it is chained to) reports a failed rollback."""
    seen: set[int] = set()
    stack: list[BaseException | None] = [e]
    while stack:
        x = stack.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, RollbackError):
            return True
        if any(n.startswith("RollbackError") for n in getattr(x, "__notes__", ())):
            return True
        stack.extend((x.__cause__, x.__context__))
    return False


class Transaction:
    """One edit of a tracked model: stage inside ``with``, commit on a clean exit.

    Create it with :func:`edit` (or :meth:`arah.Module.edit`). See the module docstring for
    what the exit does. Staging methods raise :class:`~arah.errors.TransactionError` with
    code ``edit.staging`` (a bad name, region, shape, kind, or a name that was deleted),
    before anything is written. An exception in the body leaves the model and the store
    untouched and propagates.

    After a successful exit, :attr:`commit_id` is the new commit's id, :attr:`changes`
    maps every added, modified, deleted or record-only tensor to its
    :class:`~arah.store.TensorChange`, and :attr:`change_parts` holds the commit's
    ``Changes`` objects (several only for very large commits).
    """

    def __init__(
        self,
        model: nn.Module,
        tracker: Tracker,
        why: str,
        *,
        author: str,
        message: str | None,
        gradient_note: str | None,
        harness: Harness,
        verifiers: tuple[ClaimVerifier, ...],
        limits: CommitLimits,
        budget: EvalBudget | None,
        drift_check: Literal["full", "fast"],
        alarm: AlarmPolicy,
        on_alarm: Literal["record", "block"],
        allow_empty: bool,
        extensions_json: str,
        clock: Callable[[], int],
    ) -> None:
        self.model = model
        self.tracker = tracker
        self._branch = _check_attached(model, tracker)
        self.why = why
        self.author_name = author
        self.message = message
        self.gradient_note = gradient_note
        self.harness = harness
        self.verifiers = verifiers
        self.limits = limits
        self.budget = budget
        self.drift_check = drift_check
        self.alarm = alarm
        self.on_alarm = on_alarm
        self.allow_empty = allow_empty
        self._extensions_json = extensions_json
        self._clock = clock
        self._state: Literal["new", "open", "committed", "failed"] = "new"
        self._pending: dict[str, _Pending] = {}
        self._deleted: dict[str, tuple[nn.Module, str, int]] = {}
        self._withdraw: dict[str, str] = {}
        self._by_tensor: dict[int, str] = {}
        self._staged: list[StagedChange] = []
        self._fp: ModelIndex | None = None
        self._index: _SlotIndex | None = None
        self._entry: dict[str, WeightRecord] = {}
        self._commit_id: str | None = None
        self._changes: Mapping[str, TensorChange] | None = None
        self._parts: tuple[Changes, ...] = ()
        self._notes: list[str] = []

    def __repr__(self) -> str:
        return (
            f"Transaction(why={self.why[:40]!r}, branch={self.tracker.branch!r}, "
            f"state={self._state}, staged={len(self._staged)})"
        )

    @property
    def extensions(self) -> dict[str, Any]:
        """The validated commit extensions (a fresh copy: mutating it never changes the commit)."""
        return dict(canonical_loads(self._extensions_json))

    # ---- results

    @property
    def state(self) -> str:
        """``new``, ``open`` (inside ``with``), ``committed`` or ``failed``."""
        return self._state

    @property
    def commit_id(self) -> str:
        """The new commit's id (after a successful exit; else ``edit.invalid``)."""
        if self._commit_id is None:
            raise _invalid(f"the transaction has no commit (it is {self._state})")
        return self._commit_id

    @property
    def changes(self) -> Mapping[str, TensorChange]:
        """``{tensor name: TensorChange}`` of the commit, sorted by name (read-only)."""
        if self._changes is None:
            raise _invalid(f"the transaction has no commit (it is {self._state})")
        return self._changes

    @property
    def change_parts(self) -> tuple[Changes, ...]:
        """The commit's ``Changes`` objects in name order (``()`` when nothing changed)."""
        self.commit_id  # noqa: B018  # raises before a commit
        return self._parts

    @property
    def notes(self) -> tuple[str, ...]:
        """What went wrong after the commit point without undoing the commit (for example
        re-syncing the gradient hooks failed; each note is also issued as a
        ``RuntimeWarning``)."""
        return tuple(self._notes)

    # ---- context manager

    def __enter__(self) -> Transaction:
        if self._state != "new":
            raise _invalid("a transaction can be entered only once; open a new one with edit()")
        self._fp = self._entry_checks(at_enter=True)
        if self.tracker.head is None:  # an unborn branch compares with the entry state
            self._entry = records(self.model)
        self._state = "open"
        return self

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        if self._state != "open":
            return
        try:
            if exc is not None:
                self._state = "failed"  # nothing was written; exc propagates
                return
            try:
                self._commit()
            except BaseException:
                # Past the commit point the commit stands, whatever was raised after it.
                self._state = "failed" if self._commit_id is None else "committed"
                raise
            self._state = "committed"
        finally:
            self._entry.clear()
            self._fp = None
            self._index = None

    # ---- staging

    def _require_open(self) -> None:
        if self._state != "open":
            raise _staging(
                f"staging needs an open transaction (it is {self._state}); stage inside "
                "`with model.edit(...) as tx:`"
            )

    def _slots_of(self, tid: int) -> list[tuple[nn.Module, str]]:
        """The ``(module, local_name)`` slots for tensor ``tid`` during staging: O(ties)
        from the committed fingerprint when matched (no model walk), else one walk. Staging
        only validates; the exit resolves every plan again."""
        if self._index is not None:
            return self._index.get(tid, [])
        if self._fp is None:
            fp = self.tracker.state.index
            if fp is not None and fp.matches(self.model):
                self._fp = fp
            else:
                self._index = _slot_index(self.model)
                return self._index.get(tid, [])
        return self._fp.slots_for(tid)

    def _target(self, name: object) -> tuple[str, nn.Module, str, torch.Tensor, Kind]:
        self._require_open()
        if not isinstance(name, str) or not name:
            raise _staging(f"a tensor name must be a non-empty string, got {name!r:.80}")
        if name in self._deleted:
            raise _staging(f"{name!r} is deleted in this transaction", name)
        try:
            owner, local = _resolve(self.model, name)
        except ArahError as e:
            raise _staging(f"{name!r}: {e}", name) from None
        slot = _slot(owner, local)
        if slot is None:
            raise _staging(f"the model has no parameter or buffer {name!r}", name)
        kind, t = slot
        other = self._by_tensor.get(id(t))
        if other is not None and other != name:
            raise _staging(
                f"{name!r} and {other!r} are the same tensor (tied); stage it under {other!r}",
                name,
            )
        return name, owner, local, t, kind

    def _record_of(self, owner: nn.Module, local: str, t: torch.Tensor) -> WeightRecord | None:
        rec: WeightRecord | None = owner.__dict__.get(_RECORDS, {}).get(local)
        if rec is not None:
            return rec
        for mod, n in self._slots_of(id(t)):  # a tie: the record may be elsewhere
            rec = mod.__dict__.get(_RECORDS, {}).get(n)
            if rec is not None:
                return rec
        return None

    def _pending_for(self, name: object) -> _Pending:
        """The staged state of an authored ``name``, started from its live record."""
        n, owner, local, t, kind = self._target(name)
        pend = self._pending.get(n)
        if pend is not None:
            return pend
        rec = self._record_of(owner, local, t)
        if rec is None or rec.kind != kind:
            raise _staging(
                f"{n!r} is not authored, so it has no recipe to change",
                n,
                hint="author it first with tx.author(name, weight(...))",
            )
        return _Pending(
            n,
            owner,
            local,
            id(t),
            kind,
            rec.recipe,
            rec.claims,
            rec.basis,
            rec.citation,
            rec.derivation,
        )

    def _stage(self, pend: _Pending, op: Op, summary: str) -> None:
        self._pending[pend.name] = pend
        self._by_tensor[pend.tensor_id] = pend.name
        self._staged.append(StagedChange(op, pend.name, summary))

    def current(self, name: str) -> Recipe:
        """The recipe ``name`` will have when the transaction commits: the staged one, else
        the live record's. ``edit.staging`` for an unauthored or deleted name."""
        n = name if isinstance(name, str) else ""
        if n in self._pending:
            self._require_open()
            return self._pending[n].recipe
        return self._pending_for(name).recipe

    def overlay(
        self,
        name: str,
        key: object,
        construction: Construction,
        *,
        why: str,
        author: str | None = None,
        op: OverlayOp = "set",
        claims: Sequence[Claim] = (),
        basis: Basis = Basis.author_choice,
        citation: str | None = None,
        derivation: str | None = None,
    ) -> None:
        """Stage one more overlay on ``name``'s current recipe (:meth:`Recipe.overlay
        <arah.recipe.Recipe.overlay>`: ``key`` is a region of the tensor, ``op`` one of
        ``set``, ``add`` or ``mul``). ``author=None`` is the transaction's author. The name
        must be authored; the record keeps its own claims and basis."""
        pend = self._pending_for(name)
        try:
            new = pend.recipe.overlay(
                key,
                construction,
                why=why,
                author=self.author_name if author is None else author,
                op=op,
                claims=claims,
                basis=basis,
                citation=citation,
                derivation=derivation,
            )
        except ArahError as e:
            raise _staging(f"overlay on {pend.name!r}: {e}", pend.name) from None
        pend.recipe = new
        o = new.overlays[-1]
        self._stage(pend, "overlay", f"{o.op} {o.region} <- {type(construction).__name__}")

    def replace(
        self,
        name: str,
        recipe: Recipe,
        *,
        claims: Sequence[Claim] | None = None,
        basis: Basis | None = None,
        citation: str | None = None,
        derivation: str | None = None,
    ) -> None:
        """Stage ``recipe`` as the whole new recipe of the authored ``name`` (same shape and
        dtype as the tensor). ``claims=None`` keeps the current claims; ``basis=None``
        keeps the current basis with its citation and derivation (a citation or derivation
        given explicitly replaces the kept one)."""
        pend = self._pending_for(name)
        if not isinstance(recipe, Recipe):
            raise _staging(f"replace takes a Recipe, got {type(recipe).__name__}", pend.name)
        t = self._target(pend.name)[3]
        if recipe.spec.shape != tuple(t.shape) or recipe.spec.dtype != t.dtype:
            raise _staging(
                f"{pend.name!r} is {tuple(t.shape)} {t.dtype} but the recipe writes "
                f"{recipe.spec.shape} {recipe.spec.dtype}",
                pend.name,
            )
        try:
            new_claims = pend.claims if claims is None else check_claims(claims)
            if basis is None:
                b, c, d = check_basis(
                    pend.basis,
                    pend.citation if citation is None else citation,
                    pend.derivation if derivation is None else derivation,
                )
            else:
                b, c, d = check_basis(basis, citation, derivation)
        except ArahError as e:
            raise _staging(f"replace {pend.name!r}: {e}", pend.name) from None
        pend.recipe, pend.claims = recipe, new_claims
        pend.basis, pend.citation, pend.derivation = b, c, d
        self._stage(pend, "replace", f"recipe {recipe.spec.shape} {recipe.spec.dtype}")

    def _stage_restore(
        self,
        name: str,
        recipe: Recipe,
        *,
        claims: Sequence[Claim],
        basis: Basis,
        citation: str | None,
        derivation: str | None,
        requires_grad: bool | None = None,
        values: torch.Tensor | None = None,
        expected_digest: str | None = None,
    ) -> None:
        """Internal: stage restoring ``name`` to a committed parent record (used by
        :func:`~arah.history.checkout.revert`). Supports restoring ``requires_grad`` on both
        parameters and floating-point buffers atomically, and supplying verified pinned
        values without re-evaluating unverified user functions."""
        pend = self._pending_for(name)
        if not isinstance(recipe, Recipe):
            raise _staging(f"restore takes a Recipe, got {type(recipe).__name__}", pend.name)
        t = self._target(pend.name)[3]
        if recipe.spec.shape != tuple(t.shape) or recipe.spec.dtype != t.dtype:
            raise _staging(
                f"{pend.name!r} is {tuple(t.shape)} {t.dtype} but the recipe writes "
                f"{recipe.spec.shape} {recipe.spec.dtype}",
                pend.name,
            )
        if requires_grad is not None:
            if type(requires_grad) is not bool:
                raise _staging(
                    f"restore {pend.name!r}: requires_grad must be a bool, got {requires_grad!r}",
                    pend.name,
                )
            if requires_grad and not t.dtype.is_floating_point:
                raise _staging(
                    f"restore {pend.name!r}: a {t.dtype} tensor cannot have requires_grad=True",
                    pend.name,
                )
        try:
            new_claims = check_claims(claims)
            b, c, d = check_basis(basis, citation, derivation)
        except ArahError as e:
            raise _staging(f"restore {pend.name!r}: {e}", pend.name) from None
        pend.recipe, pend.claims = recipe, new_claims
        pend.basis, pend.citation, pend.derivation = b, c, d
        pend.requires_grad = requires_grad
        pend.values = values
        pend.expected_digest = expected_digest
        self._stage(pend, "replace", f"recipe {recipe.spec.shape} {recipe.spec.dtype}")

    def author(
        self,
        name: str | Mapping[str, WeightDecl | BufferDecl],
        decl: WeightDecl | BufferDecl | None = None,
    ) -> None:
        """Stage declarations for any parameter or buffer, authored or not: the forms of
        :func:`arah.author` (one name and a declaration, or a mapping). A later stage of the
        same name replaces this one's recipe and provenance."""
        self._require_open()
        if isinstance(name, Mapping):
            if decl is not None:
                raise _staging("the mapping form tx.author({name: decl}) takes no third argument")
            entries = list(name.items())
        elif isinstance(name, str):
            if decl is None:
                raise _staging(f"tx.author({name!r}, decl) needs a declaration", name)
            entries = [(name, decl)]
        else:
            raise _staging(
                f"tx.author takes a name and a declaration, or a mapping; got {type(name).__name__}"
            )
        staged: list[_Pending] = []
        for n, d in entries:
            n, owner, local, t, kind = self._target(n)
            try:
                p = _plan_decl({id(t): self._slots_of(id(t))}, self.model, n, d)
            except ArahError as e:
                raise _staging(f"author {n!r}: {e}", n) from None
            staged.append(
                _Pending(
                    n,
                    owner,
                    local,
                    id(t),
                    kind,
                    p.recipe,
                    p.claims,
                    p.basis,
                    p.citation,
                    p.derivation,
                    p.requires_grad,
                    p.budget,
                )
            )
        ids = [s.tensor_id for s in staged]
        if len(set(ids)) != len(ids):
            raise _staging("one tx.author call names the same tensor twice (a name or a tie)")
        for s in staged:
            self._stage(s, "author", f"{s.kind} {s.recipe.spec.shape} {s.recipe.spec.dtype}")

    def delete(self, name: str, *, withdraw: str | None = None) -> None:
        """Stage removing the parameter or buffer ``name`` and its record from its module.

        A record with claims that are not withdrawn (its own or its overlays') needs
        ``withdraw``, the reason its claims go with it (recorded in the commit's verifier
        findings); without it the commit is refused (``edit.claims``). Staging anything on
        ``name`` afterwards raises ``edit.staging``; so does deleting a name with staged
        changes."""
        n, owner, local, t, kind = self._target(name)
        if withdraw is not None:
            try:
                withdraw = check_text(withdraw, "withdraw")
            except ArahError as e:
                raise _staging(f"delete {n!r}: {e}", n) from None
        if n in self._pending:
            raise _staging(f"{n!r} has staged changes; it cannot also be deleted", n)
        self._deleted[n] = (owner, local, id(t))
        if withdraw is not None:
            self._withdraw[n] = withdraw
        self._by_tensor[id(t)] = n
        self._staged.append(StagedChange("delete", n, f"remove the {kind}"))

    @property
    def staged(self) -> tuple[StagedChange, ...]:
        """Every staged operation, in order."""
        return tuple(self._staged)

    def preview(self, max_chars: int = PREVIEW_MAX_CHARS) -> str:
        """A short text of the transaction and its staged operations, at most
        ``max_chars`` characters (operations that do not fit are counted)."""
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 80:
            raise _invalid(f"max_chars must be an int >= 80, got {max_chars!r}")
        head = self.tracker.head or "(unborn)"
        lines = [
            f"edit on {self.tracker.branch!r} at {head} by {self.author_name!r}: "
            f"{len(self._staged)} staged",
            f"why: {self.why}",
        ]
        lines = [ln if len(ln) <= max_chars else ln[: max_chars - 3] + "..." for ln in lines]
        size = sum(len(ln) + 1 for ln in lines)
        for i, s in enumerate(self._staged):
            line = f"  {s.op} {s.name}: {s.summary}"
            rest = len(self._staged) - i
            tail = f"  ... (+{rest} more)"
            if size + len(line) + 1 + len(tail) > max_chars and rest > 1:
                lines.append(tail)
                break
            if size + len(line) > max_chars:
                lines.append(f"  ... (+{rest} more)")
                break
            lines.append(line)
            size += len(line) + 1
        return "\n".join(lines)[:max_chars]

    # ---- the commit

    def _entry_checks(self, *, at_enter: bool = False) -> ModelIndex | None:
        """Refuse a dirty or diverged model. Returns the committed fingerprint when the
        model still matches it (at ``__enter__``, exact modules, tensors and records,
        proving ``assert_matches_committed``; on exit, the full fingerprint including
        versions, pointers, dtypes, shapes, devices, strides, ``requires_grad`` and loose
        tensors), else None after the full record comparison."""
        t = self.tracker
        t._require(self.model)
        branch = _check_attached(self.model, t)
        if branch != self._branch:
            raise TransactionError(
                f"the model switched from branch {self._branch!r} to {branch!r} while this "
                "transaction was open",
                code="edit.out_of_band",
                hint="open a new transaction after switching branches",
            )
        if t.dirty:
            raise TransactionError(
                "a failed rollback left this model in an unknown state",
                code="edit.dirty",
                hint="restore it (arah.checkout, or a checkpoint) before editing",
            )
        if t.needs_sync:  # a hook re-sync failed after the last commit: retry it first
            t.sync_hooks(self.model)
            t.needs_sync = False
        if t.head is None:
            return None
        index = t.state.index
        if index is not None:
            if at_enter and index.matches_records(self.model):
                return index
            if not at_enter and index.matches(self.model):
                return index  # the very committed tensors and records, unchanged
        assert_matches_committed(t, self.model)
        return None

    def _entry_records(self) -> dict[str, WeightRecord]:
        """The records the edit starts from (committed, or at entry on an unborn branch)."""
        if self.tracker.head is not None:
            return {n: r for n, (r, _) in self.tracker.committed.items()}
        return dict(self._entry)

    def _check_unborn_entry(self) -> None:
        live = records(self.model)
        diff = sorted(
            n
            for n in set(live) | set(self._entry)
            if n not in live or n not in self._entry or live[n] != self._entry[n]
        )
        if diff:
            raise TransactionError(
                f"the model's records changed outside the transaction since it was opened: "
                f"{_shown(diff)}",
                code="edit.out_of_band",
                hint="stage changes with tx.author / tx.overlay / tx.replace / tx.delete",
            )

    def _plans(self, index: _SlotIndex) -> tuple[list[_Plan], list[tuple[nn.Module, str]]]:
        plans: list[_Plan] = []
        for pend in self._pending.values():
            try:
                p = _plan(
                    index,
                    self.model,
                    pend.owner,
                    pend.local,
                    pend.recipe,
                    pend.claims,
                    pend.kind,
                    pend.basis,
                    pend.citation,
                    pend.derivation,
                )
            except ArahError as e:
                raise _staging(f"{pend.name!r} can no longer be written: {e}", pend.name) from None
            p.requires_grad = pend.requires_grad
            p.budget = pend.budget if pend.budget is not None else self.budget
            p.name = pend.name
            p.values = pend.values
            plans.append(p)
        return plans, [(owner, local) for owner, local, _ in self._deleted.values()]

    def _gradient(self, fast: bool) -> GradientInfo:
        """The gradient label. On the fast path the ``.grad`` scan runs over the
        fingerprinted parameters, and names are collected only when one is found."""
        t, note = self.tracker, self.gradient_note
        if fast and t.hook_events == 0:
            index = t.state.index
            assert index is not None
            if all(all(map(_is_none, map(_grad, f.ptensors))) for f in index.modules):
                label = "declared" if note is not None else "unknown"
                return GradientInfo(label, 0, (), 0, note, t.hooked > 0)  # type: ignore[arg-type]
        return gradient_info(t, self.model, declared_note=note)

    def _commit(self) -> None:
        model, tracker = self.model, self.tracker
        store = tracker.store
        # 1. entry checks (the fast path needs a matching fingerprint and drift_check="fast")
        matched = self._entry_checks()
        head = tracker.head
        fast = matched if self.drift_check == "fast" else None
        if fast is not None and any(
            len(fast.slots_for(tid)) != 1 for _, _, tid in self._deleted.values()
        ):
            fast = None  # deleting one name of a tie re-checks the whole model
        if head is None:
            self._check_unborn_entry()
        entry = self._entry_records() if fast is None else {}
        parent = entry if head is not None else {}
        # 2. plans
        if fast is not None:
            slot_index: _SlotIndex = {
                pend.tensor_id: fast.slots_for(pend.tensor_id) for pend in self._pending.values()
            }
        else:
            slot_index = _slot_index(model)
        if fast is None and self._deleted:
            by_tid = {
                id(g.first.tensor): g.names[0] for g in _groups(model) if g.record is not None
            }
            deleted_canon = {n: by_tid.get(tid, n) for n, (_, _, tid) in self._deleted.items()}
        else:
            deleted_canon = {}
        plans, deletes = self._plans(slot_index)
        if not plans and not deletes and head is not None and not self.allow_empty:
            raise TransactionError(
                "nothing is staged, so there is nothing to commit",
                code="edit.empty",
                hint="stage a change, or pass allow_empty=True to record an empty commit",
            )
        # 3. budgets first, then values (one floating-point guard to the end of step 6)
        pending_list = list(self._pending.values())
        for p in plans:
            if p.values is None:
                p.recipe.check_budget(p.budget, what=f"records[{p.name!r}].recipe")
        user = any("user_code" in p.recipe.flags for p in plans if p.values is None) or any(
            v is not structural_claims for v in self.verifiers
        )
        gradient = self._gradient(fast is not None)
        rg_before = [p.t.requires_grad for p in plans]
        try:
            with ExitStack() as stack:
                with exact_fp(user_code=user):
                    for p, pend in zip(plans, pending_list, strict=True):
                        if p.values is None:
                            p.values = p.recipe.materialize(budget=p.budget)
                            if pend.expected_digest is not None:
                                got_digest = tensor_id.digest(p.values)
                                if got_digest != pend.expected_digest:
                                    raise StoreCorruptError(
                                        f"records[{p.name!r}]: recipe rebuilt to digest "
                                        f"{got_digest}, expected {pend.expected_digest}",
                                        path=p.name,
                                        hint="the store object is damaged or inconsistent; "
                                        "run fsck",
                                    )
                    # 4. apply (rolled back by the stack on any failure from here on)
                    at = stack.enter_context(_atomic(plans, deletes, name="edit"))
                    if fast is not None and head is not None:
                        prepared = self._check_and_build_fast(
                            store, plans, at.records, at.old_values(), head, gradient, fast,
                            rg_before,
                        )  # fmt: skip
                    else:
                        prepared = self._check_and_build(
                            store, plans, at.records, at.old_values(), entry, parent, head,
                            gradient, slot_index, deleted_canon,
                        )  # fmt: skip
                # 7. write, children first
                for t in prepared.blobs.values():
                    store.put_tensor(t)
                for obj in prepared.objects:
                    store.put_json(obj)
                commit_oid = store.put_json(prepared.commit)
                ref_moved = [False]
                # From here a failure may come after the ref moved: the guard (run first
                # when the stack unwinds) checks whether the ref moved and keeps the commit if so.
                stack.push(self._ref_guard(at, commit_oid, prepared, head, ref_moved))
                # 8. move the branch (a conflict propagates: the stack rolls the model back)
                store.update_ref(
                    self._branch,
                    commit_oid,
                    expected=head,
                    author=self.author_name,
                    message=_subject(self.why, head is None),
                )
                ref_moved[0] = True
                at.keep()  # THE COMMIT POINT: the model keeps the new state from here on
                # 9. the tracker, then the transaction's results
                self._finish(commit_oid, prepared)
        except BaseException as e:
            if self._commit_id is None and _rollback_failed(e):
                tracker.dirty = True
            raise

    def _ref_did_move(self, store: Store, branch: str, head: str | None, commit_oid: str) -> bool:
        """Whether ``store.update_ref(branch, commit_oid, expected=head)`` moved ``branch``
        before an interruption inside it, even if another writer advanced ``branch`` since."""
        tip = store.branches().get(branch)
        if tip == commit_oid:
            return True
        # Another writer may have moved branch from commit_oid -> commit_B after our rename:
        # check the reflog for our transition followed by a newer transition away from commit_oid.
        entries = store.reflog(branch, limit=50)
        for i, entry in enumerate(entries):
            if (
                entry.new == commit_oid
                and entry.old == head
                and i > 0
                and entries[i - 1].old == commit_oid
            ):
                return True
        # Or >50 commits may have landed since: walk first-parents from tip, stopping at head.
        if tip is not None and tip != head:
            cur: str | None = tip
            for _ in range(1000):
                if cur is None or cur == head:
                    break
                if cur == commit_oid:
                    return True
                parents = store.commit(cur).parents
                cur = parents[0] if parents else None
        return False

    def _ref_guard(
        self,
        at: _Atomic,
        commit_oid: str,
        prepared: _Prepared,
        head: str | None,
        ref_moved: list[bool],
    ) -> Callable[[type[BaseException] | None, BaseException | None, object], bool]:
        """An exit callback for the failure paths after the commit's objects are written.

        If the ref moved before the failure (already past ``at.keep()``, ``update_ref``
        returned, ``store.durability`` after rename, or an interrupt after rename — even if
        another writer advanced the branch since), the commit happened: keep the model's new
        state, finish the bookkeeping idempotently, and let the error propagate (with a
        note). Otherwise the stack rolls the model back. If the branch cannot be read before
        the commit point, the model's state is unknown and the tracker is marked ``dirty``."""
        tracker, store = self.tracker, self.tracker.store

        def guard(
            exc_type: type[BaseException] | None, exc: BaseException | None, tb: object
        ) -> bool:
            if exc is None:
                return False
            if at.state == "closed":
                # Already past at.keep(): never re-read the store (an I/O failure there must
                # not mark a committed tracker dirty); just ensure idempotent completion.
                self._finish(commit_oid, prepared)
                exc.add_note(f"arah: commit {commit_oid} is recorded; the model keeps it")
                return False
            if isinstance(exc, StoreConflictError):
                return False
            if ref_moved[0] or (isinstance(exc, StoreError) and exc.code == "store.durability"):
                moved = True
            else:
                try:
                    moved = self._ref_did_move(store, self._branch, head, commit_oid)
                except Exception:
                    tracker.dirty = True  # the rollback below may undo a commit that happened
                    return False
            if not moved:
                return False
            at.keep()
            self._finish(commit_oid, prepared)
            if isinstance(exc, StoreError) and exc.code == "store.durability":
                exc.add_note(
                    f"arah: commit {commit_oid} is recorded (the branch points at it and the "
                    "model and tracker keep it), but it may not be durable until the store's "
                    "directories are synced"
                )
            else:
                exc.add_note(f"arah: commit {commit_oid} is recorded; the model keeps it")
            return False

        return guard

    def _finish(self, commit_oid: str, prepared: _Prepared) -> None:
        """After the commit point (idempotent per step): first the tracker's new state (and
        counters/hooks, whose failure after the state update is a note/warning, never a
        failed commit), then the transaction's results."""
        if self.tracker.head != commit_oid:
            try:
                self.tracker.mark_committed(
                    self.model,
                    commit_oid,
                    prepared.committed,
                    index=prepared.index,
                    sync=prepared.sync,
                )
            except Exception as e:
                if self.tracker.head != commit_oid:
                    raise
                note = (
                    f"commit {commit_oid} is recorded, but updating the tracker's gradient "
                    f"counters or hooks failed ({type(e).__name__}: {e}); they are re-synced at "
                    "the next edit"
                )
                self._notes.append(note)
                warnings.warn(note, RuntimeWarning, stacklevel=4)
        if self._commit_id is None:
            merged: dict[str, TensorChange] = {}
            for part in prepared.parts:
                merged.update(part.tensors)
            self._changes = MappingProxyType(merged)
            self._parts = prepared.parts
            self._commit_id = commit_oid

    def _check_and_build(
        self,
        store: Store,
        plans: list[_Plan],
        new_records: list[WeightRecord],
        old_values: list[torch.Tensor | None],
        entry: dict[str, WeightRecord],
        parent: dict[str, WeightRecord],
        head: str | None,
        gradient: GradientInfo,
        slot_index: _SlotIndex,
        deleted_canon: dict[str, str],
    ) -> _Prepared:
        """Steps 5 and 6 with every check over the whole model (the root commit, a model
        that changed since the last commit, or ``drift_check="full"``)."""
        model = self.model
        # 5a. audit
        report = audit(model)
        if not report.ok:
            bad = [*report.unauthored, *report.unchecked_state]
            raise TransactionError(
                f"audit is not ok after the edit: unauthored {report.unauthored or '-'}, "
                f"unchecked state {report.unchecked_state or '-'}",
                code="edit.audit",
                path=", ".join(bad[:20]),
                hint="author every parameter and persistent buffer (tx.author) and remove "
                "plain tensor attributes, or register them as authored buffers",
            )
        # 5b. drift
        drifted = drift_report(model, full=self.drift_check == "full")
        if drifted:
            names = [f"{d.name} ({d.reason})" for d in drifted]
            raise TransactionError(
                f"values were written outside their recipes: {_shown(names)}",
                code="edit.drift",
                path=", ".join(d.name for d in drifted[:20]),
                hint="stage every change through the transaction; a value written in place "
                "(no_grad, .data, an optimizer step) is not a recipe",
            )
        # 5c. live records = entry records + staged. Compared by value: the full drift
        # check above re-baselines records, which replaces the record objects.
        groups = [g for g in _groups(model) if g.record is not None]
        live = {g.names[0]: g.record for g in groups if g.record is not None}
        group_of = {id(g.first.tensor): g for g in groups}
        expected: dict[str, WeightRecord] = dict(entry)
        for n, (_, _, tid) in self._deleted.items():
            canon = deleted_canon.get(n, n)
            prev_rec = expected.pop(canon, None)
            surviving = group_of.get(tid)
            if prev_rec is not None and surviving is not None:
                # Deleting one slot of a tie (or the canonical slot of a tie whose record
                # sits on another slot): the tensor survives under its new canonical name.
                expected[surviving.names[0]] = prev_rec
        bad_names: list[str] = []
        written: dict[str, tuple[_Plan, torch.Tensor | None]] = {}
        for p, r, old in zip(plans, new_records, old_values, strict=True):
            g = group_of.get(id(p.t))
            if g is None:
                bad_names.append(str(p.name))
                continue
            for alias in g.names[1:]:
                expected.pop(alias, None)
            expected[g.names[0]] = r
            written[g.names[0]] = (p, old)
        bad_names += [
            n
            for n in set(live) | set(expected)
            if n not in live or n not in expected or live[n] != expected[n]
        ]
        if bad_names:
            raise TransactionError(
                f"the model's records differ from the committed state plus the staged "
                f"changes: {_shown(sorted(set(bad_names)))}",
                code="edit.out_of_band",
                hint="stage changes with tx.author / tx.overlay / tx.replace / tx.delete",
            )
        # change statistics, in one pass (inside the caller's single exact_fp guard)
        alarms: list[str] = []
        changes: dict[str, TensorChange] = {}
        for name, rec in live.items():
            w = written.get(name)
            ch = self._change(name, parent.get(name), rec, w, alarms)
            if ch is not None:
                changes[name] = ch
        for name, prev in parent.items():
            if name not in live:
                changes[name] = _deleted_change(prev)
        # Fingerprint post-apply state before verifiers to catch verifier mutations.
        if self._deleted:
            built_index = ModelIndex.build(model)
        else:
            built_index = ModelIndex.build(
                model,
                slots=slot_index,
                names={id(g.first.tensor): list(g.names) for g in groups},
            )
        # 5d. claims, then verifiers
        changed: dict[str, WeightRecord | None] = {}
        previous: dict[str, WeightRecord | None] = {}
        for g_name, (p, _) in written.items():
            n = str(p.name)
            changed[n], previous[n] = live[g_name], self._previous(n, written, entry)
        for n, (_, _, tid) in self._deleted.items():
            canon = deleted_canon.get(n, n)
            surviving = group_of.get(tid)
            if surviving is not None:
                # The tensor survived on another tied slot, keeping its record and claims.
                g_name = surviving.names[0]
                prev_rec = entry.get(canon)
                changed[g_name], previous[g_name] = live[g_name], prev_rec
            else:
                changed[n], previous[n] = None, entry.get(canon)
        outcomes = self._claims_and_verifiers(changed, previous, built_index)
        # 6. objects
        committed_oids = self.tracker.committed if head is not None else {}
        oid_of: dict[str, str] = {}
        blobs: dict[str, torch.Tensor] = {}
        records_out: dict[str, RecordObject] = {}
        tensor_of = {g.names[0]: g.first.tensor for g in groups}
        for name, rec in live.items():
            known = committed_oids.get(name)
            if known is not None and (rec is known[0] or rec == known[0]) and name in parent:
                oid_of[name] = known[1]
                continue
            w = written.get(name)
            values = w[0].values if w is not None else None
            source = values if values is not None else tensor_of[name]
            oid_of[name] = self._record_object(store, rec, source, records_out, blobs)
        schema, _ = _io.model_schema(groups, fail=_schema_fail)
        flat = {
            n: TreeEntry(
                oid_of[n],
                s["kind"],
                tuple(s["shape"]),
                s["dtype"],
                tuple(s["aliases"]),
                s["requires_grad"],
            )
            for n, s in schema.items()
        }
        root, trees = build_trees(flat)
        committed = {n: (rec, oid_of[n]) for n, rec in live.items()}
        return self._prepare(
            store, records_out, blobs, trees, root, changes, alarms, outcomes, head, gradient,
            MappingProxyType(committed), built_index, True,
        )  # fmt: skip

    def _check_and_build_fast(
        self,
        store: Store,
        plans: list[_Plan],
        new_records: list[WeightRecord],
        old_values: list[torch.Tensor | None],
        head: str,
        gradient: GradientInfo,
        index: ModelIndex,
        rg_before: list[bool],
    ) -> _Prepared:
        """Steps 5 and 6 for a model that matched its committed fingerprint at step 1
        (``drift_check="fast"``): the work is proportional to the staged tensors.

        Why skipping the whole-model checks stays sound: at step 1, after the body ran,
        every module held the very tensors and record objects of the last commit, with the
        same ``_version``, ``data_ptr``, ``requires_grad``, ``dtype``, ``shape``, ``device``
        and ``stride`` and no new loose tensor (see :mod:`arah.edit._index`). That commit
        passed audit, drift and the out-of-band check, so they still hold for every
        untouched tensor; the apply then wrote only the staged slots, each from its recipe
        with a fresh drift baseline, and dropped only the records of their tie aliases.
        Deletes reach here only for an untied tensor, so no slot is left unauthored. What
        the fingerprint cannot see (a write through ``.data``, numpy or a raw pointer) is
        what ``drift_check="full"`` is for."""
        model = self.model
        structure = index.structure()
        committed = self.tracker.committed
        alarms: list[str] = []
        changes: dict[str, TensorChange] = {}
        changed: dict[str, WeightRecord | None] = {}
        previous: dict[str, WeightRecord | None] = {}
        tree_changes: dict[str, TreeEntry | None] = {}
        records_out: dict[str, RecordObject] = {}
        blobs: dict[str, torch.Tensor] = {}
        updates: dict[str, tuple[WeightRecord, str] | None] = {}
        touched: list[nn.Module] = []
        for p, rec, old in zip(plans, new_records, old_values, strict=True):
            names = structure.names[id(p.t)]
            g = names[0]
            known = committed.get(g)
            prev = None if known is None else known[0]
            changed[str(p.name)], previous[str(p.name)] = rec, prev
            ch = self._change(g, prev, rec, (p, old), alarms)
            if ch is not None:
                changes[g] = ch
            touched.extend(m for m, _ in index.slots_for(id(p.t)))
            if known is not None and (rec is known[0] or rec == known[0]):
                oid = known[1]
            else:
                source = p.values if p.values is not None else p.t
                oid = self._record_object(store, rec, source, records_out, blobs)
            updates[g] = (rec, oid)
            tree_changes[g] = TreeEntry(
                oid,
                p.kind,
                tuple(p.t.shape),
                tensor_id.dtype_name(p.t.dtype),
                tuple(names[1:]),
                bool(p.t.requires_grad),
            )
        for n, (_, _, tid) in self._deleted.items():
            g = structure.names[tid][0]
            prev = committed[g][0] if g in committed else None
            changed[n], previous[n] = None, prev
            if prev is not None:
                changes[g] = _deleted_change(prev)
            updates[g] = None
            tree_changes[g] = None
        new_index = ModelIndex.build(model) if self._deleted else index.updated(touched)
        outcomes = self._claims_and_verifiers(changed, previous, new_index)
        root, trees = update_trees(store.tree, store.commit(head).tree, tree_changes)
        new_committed = dict(committed)
        for g, u in updates.items():
            if u is None:
                new_committed.pop(g, None)
            else:
                new_committed[g] = u
        sync = bool(self._deleted) or any(
            p.t.requires_grad != rg for p, rg in zip(plans, rg_before, strict=True)
        )
        return self._prepare(
            store, records_out, blobs, trees, root, changes, alarms, outcomes, head, gradient,
            MappingProxyType(new_committed), new_index, sync,
        )  # fmt: skip

    def _change(
        self,
        name: str,
        prev: WeightRecord | None,
        rec: WeightRecord,
        written: tuple[_Plan, torch.Tensor | None] | None,
        alarms: list[str],
    ) -> TensorChange | None:
        """The change of one live tensor from ``prev`` (None: added), or None when its
        record is unchanged. The statistics compare the snapshot's old values with the new
        ones; a fired alarm is appended to ``alarms``."""
        if prev is None:
            ov = _overlay_counts(None, rec.recipe)
            return TensorChange("added", math.prod(rec.recipe.spec.shape), *(None,) * 7, False, ov)
        if rec is prev or rec == prev:
            return None
        old = None if written is None else written[1]
        new_values = None if written is None else written[0].values
        if old is None or new_values is None:
            raise TransactionError(
                f"{name!r} has a new record but no value to compare it with",
                code="edit.out_of_band",
                path=name,
            )
        stats = delta_stats(old, new_values)
        fired = self.alarm.fires(stats)
        if fired:
            alarms.append(name)
        ov = _overlay_counts(prev.recipe, rec.recipe)
        return modified_change(stats, alarm=fired, overlays=ov)

    def _claims_and_verifiers(
        self,
        changed: dict[str, WeightRecord | None],
        previous: dict[str, WeightRecord | None],
        post_index: ModelIndex,
    ) -> list[VerifierOutcome]:
        """No claim disappears unless withdrawn with a reason (whatever the verifiers),
        then each verifier runs. If any non-default verifier ran, the model must still
        match its post-apply fingerprint (a verifier must not mutate the model)."""
        dropped = [
            problem
            for n in sorted(changed)
            for problem in dropped_claims(n, previous[n], changed[n], self._withdraw.get(n))
        ]
        if dropped:
            more = len(dropped) - 10
            raise TransactionError(
                "claims would be dropped without being withdrawn: "
                + "; ".join(dropped[:10])
                + (f" (+{more} more)" if more > 0 else ""),
                code="edit.claims",
                path="claims",
            )
        ctx = VerifyContext(
            self.model,
            MappingProxyType(changed),
            MappingProxyType(previous),
            MappingProxyType(dict(self._withdraw)),
        )
        outcomes = self._run_verifiers(ctx)
        if any(v is not structural_claims for v in self.verifiers) and not post_index.matches(
            self.model
        ):
            raise TransactionError(
                "a verifier mutated the model during commit checks",
                code="edit.out_of_band",
                hint="verifiers must inspect the model without modifying its tensors, "
                "records or modules",
            )
        return outcomes

    def _record_object(
        self,
        store: Store,
        rec: WeightRecord,
        value: torch.Tensor,
        records_out: dict[str, RecordObject],
        blobs: dict[str, torch.Tensor],
    ) -> str:
        """The record object id of ``rec``; queue the object, its pinned value (``value``:
        the materialised values, or the live tensor) and its imported blobs when the store
        does not have them."""
        oid = record_oid(store, rec)
        if oid in records_out or store.has_json(oid):
            return oid
        pin = rec.value_digest if (rec.origin != "authored" or store.pin == "all") else None
        records_out[oid] = RecordObject(rec.to_json(), pin)
        if pin is not None and pin not in blobs and not store.has_tensor(pin):
            blobs[pin] = value
        for node in rec.recipe.nodes():
            if isinstance(node, Imported):
                dg = node.tensor_digest
                if dg not in blobs and not store.has_tensor(dg):
                    blobs[dg] = node._stored()
        return oid

    def _previous(
        self,
        name: str,
        written: Mapping[str, tuple[_Plan, torch.Tensor | None]],
        entry: Mapping[str, WeightRecord],
    ) -> WeightRecord | None:
        if name in entry:
            return entry[name]
        for g, (p, _) in written.items():  # staged under an alias of a tie
            if p.name == name:
                return entry.get(g)
        return None

    def _run_verifiers(self, ctx: VerifyContext) -> list[VerifierOutcome]:
        outcomes: list[VerifierOutcome] = []
        for v in self.verifiers:
            result = v(ctx)
            if not isinstance(result, VerifierResult):
                raise _invalid(
                    f"verifier {v.name!r} returned {type(result).__name__}, not a VerifierResult",
                    v.name,
                )
            kind = getattr(v, "kind", "structural")
            try:
                outcome = VerifierOutcome(v.name, v.version, kind, result.status, result.findings)
            except StoreError as e:
                raise _invalid(f"verifier {v.name!r}: {e}", v.name) from None
            if result.status == "fail":
                shown = "; ".join(result.findings[:10]) or "(no findings)"
                more = len(result.findings) - 10
                raise TransactionError(
                    f"verifier {v.name!r} failed: {shown}"
                    + (f" (+{more} more)" if more > 0 else ""),
                    code="edit.claims",
                    path=v.name,
                )
            outcomes.append(outcome)
        return outcomes

    def _prepare(
        self,
        store: Store,
        records_out: dict[str, RecordObject],
        blobs: dict[str, torch.Tensor],
        trees: list[TreeObject],
        root: str,
        changes: Mapping[str, TensorChange],
        alarms: list[str],
        outcomes: list[VerifierOutcome],
        head: str | None,
        gradient: GradientInfo,
        committed: Mapping[str, tuple[WeightRecord, str]],
        index: ModelIndex,
        sync: bool,
    ) -> _Prepared:
        """The commit object and the list of new objects; then 5e (limits) and 5f (the
        alarm)."""
        parts = build_changes(changes)
        try:
            commit = Commit(
                [head] if head is not None else [],
                root,
                _model_class(self.model),
                self.why,
                self.message,
                self.author_name,
                self._clock(),
                _io.environment(),
                store.genesis,
                gradient,
                self.harness,
                CheckResults(
                    True, self.drift_check, tuple(outcomes), tuple(sorted(alarms)), self.on_alarm
                ),
                [p.oid for p in parts],
                (),
                self.extensions,
            )
        except StoreError as e:
            raise _invalid(f"the commit cannot be built: {e}", e.path) from None
        objects: list[RecordObject | TreeObject | Changes] = list(records_out.values())
        objects += [t for t in trees if not store.has_json(t.oid)]
        objects += [p for p in parts if not store.has_json(p.oid)]
        prepared = _Prepared(blobs, objects, commit, parts, committed, index, sync)
        self._check_limits(prepared, len(changes))
        enforce_alarms(alarms, self.on_alarm)
        return prepared

    def _check_limits(self, prepared: _Prepared, n_changes: int) -> None:
        lim = self.limits
        problems: list[str] = []
        for obj in [*prepared.objects, prepared.commit]:
            size = len(obj.to_bytes())
            if size > lim.max_json_object_bytes:
                problems.append(
                    f"{type(obj).__name__} {obj.oid} is {size} bytes (max_json_object_bytes "
                    f"{lim.max_json_object_bytes})"
                )
        blob_bytes = sum(t.numel() * t.element_size() for t in prepared.blobs.values())
        if lim.max_new_blob_bytes is not None and blob_bytes > lim.max_new_blob_bytes:
            problems.append(
                f"new blobs total {blob_bytes} bytes (max_new_blob_bytes {lim.max_new_blob_bytes})"
            )
        if lim.max_changed_tensors is not None and n_changes > lim.max_changed_tensors:
            problems.append(
                f"{n_changes} tensors change (max_changed_tensors {lim.max_changed_tensors})"
            )
        if problems:
            raise TransactionError(
                f"the commit exceeds its limits: {'; '.join(problems[:10])}",
                code="edit.limits",
                hint="split the edit into smaller commits, or pass looser CommitLimits",
            )


def _schema_fail(where: str, message: str) -> TransactionError:
    return TransactionError(f"{where}: {message}", code="edit.invalid", path=where)


# --------------------------------------------------------------------------- edit()


def _check_verifiers(verifiers: object) -> tuple[ClaimVerifier, ...]:
    if isinstance(verifiers, str | bytes) or not isinstance(verifiers, Iterable):
        raise _invalid(
            f"verifiers must be a sequence of ClaimVerifier, got {type(verifiers).__name__}"
        )
    out = tuple(verifiers)
    names: set[str] = set()
    for v in out:
        name, version = getattr(v, "name", None), getattr(v, "version", None)
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            raise _invalid(
                f"a verifier needs a non-empty str name and version, got {v!r:.80}",
                hint="implement arah.edit.checks.ClaimVerifier",
            )
        if not callable(v):
            raise _invalid(f"verifier {name!r} is not callable", name)
        if name in names:
            raise _invalid(f"verifier name {name!r} appears twice", name)
        names.add(name)
    return out


def edit(
    model: nn.Module,
    why: str,
    *,
    author: str = UNSPECIFIED_AUTHOR,
    message: str | None = None,
    gradient_note: str | None = None,
    harness: Harness | None = None,
    verifiers: Sequence[ClaimVerifier] = (structural_claims,),
    limits: CommitLimits | None = None,
    budget: EvalBudget | None = None,
    drift_check: Literal["full", "fast"] = "full",
    alarm: AlarmPolicy | None = None,
    on_alarm: Literal["record", "block"] = "record",
    allow_empty: bool = False,
    extensions: Mapping[str, Any] | None = None,
    clock: Callable[[], int] = time.time_ns,
) -> Transaction:
    """Open a :class:`Transaction` on the tracked ``model``: ``with edit(model, why) as tx:``.

    * ``why`` (required free text: there is no default rationale), ``author`` (at most
      :data:`~arah.store.repo.AUTHOR_MAX` characters; also the default author of staged
      overlays) and an optional longer ``message`` are recorded in the commit; the reflog
      line holds the first line of ``why``;
    * ``gradient_note``: say how gradients were used; the commit's label is ``detected``
      when arah saw gradients, else ``declared`` with a note, else ``unknown``;
    * ``harness`` (what the editing harness allowed and spent) and ``extensions``
      (``{"ns.key": JSON}``) are stored as given;
    * ``verifiers`` run on the changed records (default: :data:`structural_claims`),
      ``limits`` bound the commit (:class:`~arah.edit.checks.CommitLimits`), ``budget``
      bounds evaluating each staged recipe (a declaration's own budget wins);
    * ``drift_check``: ``full`` (the default) checks the whole model and digests every
      tensor; ``fast`` trusts torch's version counters, so a small edit of an unchanged
      model costs only its staged tensors (see "Cost" in the module docstring; recorded in
      the commit). Run a ``full`` commit now and then, as a periodic deep check;
    * ``alarm`` (:class:`~arah.edit.stats.AlarmPolicy`) and ``on_alarm``: the diff alarm
      is recorded (``record``, the default) or refuses the commit (``block``);
    * ``allow_empty``: commit even when nothing is staged (a root commit always may);
    * ``clock``: the commit time source, in ns since the epoch (a seam for tests).

    Raises :class:`~arah.errors.TransactionError` ``edit.untracked`` for a model without a
    tracker (:func:`arah.edit.tracking.track`), ``edit.invalid`` for a bad argument, and
    :class:`~arah.errors.AuthoringError` for a blank ``why``.
    """
    model = _unwrap(model)
    tracker = tracker_of(model)
    _check_attached(model, tracker)
    why = check_text(why, "why")
    author = check_text(author, "author")
    if len(author) > AUTHOR_MAX:
        raise _invalid(
            f"author must be at most {AUTHOR_MAX} characters, got {len(author)}", "author"
        )
    if message is not None:
        message = check_text(message, "message")
    if gradient_note is not None and (type(gradient_note) is not str or not gradient_note.strip()):
        raise _invalid(
            f"gradient_note must be a non-empty string or None, got {gradient_note!r:.80}"
        )
    if harness is None:
        harness = Harness()
    elif not isinstance(harness, Harness):
        raise _invalid(f"harness must be an arah Harness or None, got {type(harness).__name__}")
    if limits is None:
        limits = CommitLimits()
    elif not isinstance(limits, CommitLimits):
        raise _invalid(f"limits must be a CommitLimits or None, got {type(limits).__name__}")
    if budget is not None and not isinstance(budget, EvalBudget):
        raise _invalid(f"budget must be an EvalBudget or None, got {type(budget).__name__}")
    if type(drift_check) is not str or drift_check not in ("full", "fast"):
        raise _invalid(f"drift_check must be 'full' or 'fast', got {drift_check!r}")
    if alarm is None:
        alarm = AlarmPolicy()
    elif not isinstance(alarm, AlarmPolicy):
        raise _invalid(f"alarm must be an AlarmPolicy or None, got {type(alarm).__name__}")
    if type(on_alarm) is not str or on_alarm not in ("record", "block"):
        raise _invalid(f"on_alarm must be 'record' or 'block', got {on_alarm!r}")
    if type(allow_empty) is not bool:
        raise _invalid(f"allow_empty must be a bool, got {allow_empty!r}")
    if extensions is None:
        extensions = {}
    elif not isinstance(extensions, Mapping):
        raise _invalid(f"extensions must be a mapping or None, got {type(extensions).__name__}")
    try:
        extensions_json = check_extensions(extensions)
    except StoreError as e:
        raise _invalid(str(e), e.path) from None
    if not callable(clock):
        raise _invalid("clock must be callable")
    return Transaction(
        model,
        tracker,
        why,
        author=author,
        message=message,
        gradient_note=gradient_note,
        harness=harness,
        verifiers=_check_verifiers(verifiers),
        limits=limits,
        budget=budget,
        drift_check=drift_check,
        alarm=alarm,
        on_alarm=on_alarm,
        allow_empty=allow_empty,
        extensions_json=extensions_json,
        clock=clock,
    )
