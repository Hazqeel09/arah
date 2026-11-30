"""In-place checkout, branch switching, reverting and commit verification.

* :func:`checkout` restores a model's tensors and records in place from a store revision
  without replacing ``nn.Parameter`` objects (so optimizers and compiled graphs stay valid),
  rebuilding only changed records and applying everything in one atomic batch.
* :func:`switch` optionally creates a branch, checks it out, and attaches the model's tracker
  to that branch (leaving ``.arah/HEAD`` untouched so concurrent models/processes stay
  isolated).
* :func:`revert` undoes a single-parent commit through a normal :func:`~arah.edit.edit`
  transaction, refusing schema changes and conflicts and withdrawing any claims introduced by
  the reverted commit.
* :func:`verify_commit` checks every record of a commit (pinned blobs and full recipe
  rebuilds) and returns a :class:`StoreVerifyReport`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

from arah import _io, checkpoint
from arah._fpenv import exact_fp
from arah.claims import Claim
from arah.drift import _live, _record_sites, drift_report
from arah.edit._index import ModelIndex
from arah.edit.checks import _carried, all_claims
from arah.edit.tracking import (
    _TRACKER,
    Tracker,
    _attach_tracker,
    _same_store,
    assert_matches_committed,
    tracker_of,
)
from arah.edit.transaction import _check_attached, _model_class, _rollback_failed, edit
from arah.errors import (
    ArahError,
    BudgetError,
    RecipeError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    TransactionError,
)
from arah.module import (
    UNSPECIFIED_AUTHOR,
    WeightRecord,
    _atomic,
    _groups,
    _Plan,
    _plan,
    _slot_index,
    _unwrap,
    audit,
    records,
)
from arah.recipe import EvalBudget, FromFunction, ImportCache, Recipe
from arah.recipe.external import _allow_unverified_functions
from arah.store.objects import RecordObject, TreeEntry
from arah.store.repo import AUTHOR_MAX, Store, _field, check_branch
from arah.tensor_id import TensorSpec, digest, dtype_from_name

__all__ = [
    "StoreVerifyReport",
    "checkout",
    "revert",
    "switch",
    "verify_commit",
]


@dataclass(frozen=True)
class StoreVerifyReport:
    """Result of :func:`verify_commit` for one commit.

    * ``commit_id``: the resolved 64-hex commit id;
    * ``mismatched``: sorted tensor names whose recipe rebuild disagreed with
      ``value_digest`` (or whose registered ``from_function`` changed source / failed);
    * ``pinned_only``: sorted tensor names verified only against their pinned value blob
      (because a ``from_function`` they use is not registered in this process);
    * ``not_portable``: sorted tensor names whose recipe carries ``user_code`` or
      ``transcendental`` flags;
    * ``missing_functions``: sorted ``"module:qualname"`` keys of ``from_function`` nodes
      not registered in this process.
    """

    commit_id: str
    mismatched: tuple[str, ...]
    pinned_only: tuple[str, ...]
    not_portable: tuple[str, ...]
    missing_functions: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True iff every record matched its recipe and no weight function was missing."""
        return not self.mismatched and not self.missing_functions


# --------------------------------------------------------------------------- helpers


def _invalid(message: str, path: str | None = None, hint: str | None = None) -> StoreError:
    return StoreError(message, code="store.invalid", path=path, hint=hint)


def _corrupt(message: str, path: str | None = None) -> StoreCorruptError:
    return StoreCorruptError(
        message,
        path=path,
        hint="the store object is damaged or inconsistent; run fsck",
    )


def _checkout_mismatch(message: str, *, path: str, hint: str | None = None) -> StoreError:
    return StoreError(message, code="checkout.mismatch", path=path, hint=hint)


def _checkout_mismatch_io(where: str, message: str) -> StoreError:
    return StoreError(
        f"{where}: {message}" if where else message,
        code="checkout.mismatch",
        path=where or None,
    )


_EDIT_KWARGS: frozenset[str] = frozenset(
    name
    for name, param in inspect.signature(edit).parameters.items()
    if param.kind is inspect.Parameter.KEYWORD_ONLY and name != "author"
)


def _resolve_model_store(model: nn.Module, store: Store | None) -> tuple[Store, Tracker | None]:
    """Return ``(store, existing_tracker)`` for ``model`` (already unwrapped)."""
    raw = model.__dict__.get(_TRACKER)
    existing: Tracker | None = raw if isinstance(raw, Tracker) and raw.model() is model else None
    if store is not None:
        if not isinstance(store, Store):
            raise _invalid(f"store must be an arah Store, got {type(store).__name__}", "store")
        with store._rootfd():
            pass
    if existing is not None:
        tracked_store = existing.store
        if store is None:
            with tracked_store._rootfd():
                pass
            return tracked_store, existing
        if not _same_store(tracked_store, store):
            raise TransactionError(
                f"{type(model).__name__} is already tracked on another store ({tracked_store!r})",
                code="edit.tracked",
                hint="arah.untrack(model) first",
            )
        with tracked_store._rootfd():
            pass
        return tracked_store, existing
    if store is None:
        # Raises TransactionError(code="edit.untracked") with the right hint (untracked vs copy).
        tracker_of(model)
        raise AssertionError("unreachable")  # pragma: no cover
    return store, None


def _resolved_branch(store: Store, rev: str, commit_id: str) -> str | None:
    """The branch name ``rev`` resolved through directly, else None (detached)."""
    if rev == "HEAD":
        h = store.head()
        if h.branch is not None and h.commit == commit_id:
            return h.branch
        return None
    if "~" in rev:
        return None
    branches = store.branches()
    if branches.get(rev) == commit_id:
        return rev
    return None


def _check_budget_arg(budget: object) -> EvalBudget | None:
    if budget is not None and not isinstance(budget, EvalBudget):
        raise _invalid(
            f"budget must be an arah.recipe.EvalBudget or None, got {type(budget).__name__}",
            "budget",
        )
    return budget


def _tree_schema(tree: dict[str, TreeEntry]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "kind": e.kind,
            "shape": list(e.shape),
            "dtype": e.dtype,
            "aliases": list(e.aliases),
            "requires_grad": e.requires_grad,
        }
        for name, e in tree.items()
    }


def _check_uncommitted(
    model: nn.Module,
    store: Store,
    tracker: Tracker,
    *,
    for_revert: bool = False,
) -> dict[str, TreeEntry]:
    """Refuse dirty trackers or uncommitted model changes.

    Returns ``head_tree`` when ``tracker.head is not None``, else ``{}``.
    """
    dirty_hint = (
        "restore it (arah.checkout(..., force=True)) before reverting"
        if for_revert
        else "pass force=True to discard the dirty state and restore from the commit"
    )
    oob_hint = (
        "commit or restore your changes before reverting"
        if for_revert
        else "commit or restore your changes first, or pass force=True to discard them"
    )
    if tracker.dirty:
        raise TransactionError(
            "a failed rollback left this model in an unknown state",
            code="edit.dirty",
            hint=dirty_hint,
        )
    if tracker.head is None:
        drifted = drift_report(model, full=True)
        if drifted:
            shown = ", ".join(f"{d.name} ({d.reason})" for d in drifted[:20])
            more = f" and {len(drifted) - 20} more" if len(drifted) > 20 else ""
            raise TransactionError(
                f"the model on unborn branch {tracker.branch!r} has uncommitted value drift: "
                f"{shown}{more}",
                code="edit.out_of_band",
                path=drifted[0].name,
                hint=oob_hint,
            )
        live = records(model)
        if live:
            names = sorted(live)
            shown = ", ".join(repr(n) for n in names[:20])
            more = f" and {len(names) - 20} more" if len(names) > 20 else ""
            raise TransactionError(
                f"the model on unborn branch {tracker.branch!r} has uncommitted authored "
                f"records: {shown}{more}",
                code="edit.out_of_band",
                path=names[0],
                hint=oob_hint,
            )
        if tracker.hook_events > 0 or any(p.grad is not None for p in model.parameters()):
            raise TransactionError(
                f"the model on unborn branch {tracker.branch!r} has uncommitted gradient activity",
                code="edit.out_of_band",
                hint=oob_hint,
            )
        return {}

    try:
        assert_matches_committed(tracker, model)
    except TransactionError as exc:
        raise TransactionError(
            exc.args[0],
            code="edit.out_of_band",
            path=exc.path,
            hint=oob_hint,
        ) from None

    stale = [name for name, o, local, rec in _record_sites(model) if _live(o, local, rec) is None]
    if stale:
        raise TransactionError(
            f"the model has records for tensors that no longer exist: {stale}",
            code="edit.out_of_band",
            path=stale[0],
            hint=oob_hint,
        )

    head_tree = store.flat_tree(store.commit(tracker.head).tree)
    head_named = frozenset(n for k, e in head_tree.items() for n in (k, *e.aliases))

    def _oob_io(where: str, message: str) -> TransactionError:
        return TransactionError(
            f"{where}: {message}" if where else message,
            code="edit.out_of_band",
            path=where or None,
            hint=oob_hint,
        )

    def _oob_schema(message: str, *, path: str, hint: str | None = None) -> TransactionError:
        return TransactionError(
            message,
            code="edit.out_of_band",
            path=path,
            hint=oob_hint,
        )

    live_schema, live_groups = _io.model_schema(_groups(model), head_named, fail=_oob_io)
    _io.compare_schema(
        _tree_schema(head_tree),
        live_schema,
        source="HEAD commit",
        fail=_oob_schema,
    )

    if for_revert:
        report = audit(model)
        if not report.ok:
            bad = [*report.unauthored, *report.unchecked_state]
            raise TransactionError(
                f"the model has uncommitted unauthored or unchecked state: "
                f"unauthored {report.unauthored or '-'}, "
                f"unchecked state {report.unchecked_state or '-'}",
                code="edit.out_of_band",
                path=bad[0] if bad else None,
                hint=oob_hint,
            )

    drifted = drift_report(model, full=True)
    if drifted:
        shown = ", ".join(f"{d.name} ({d.reason})" for d in drifted[:20])
        more = f" and {len(drifted) - 20} more" if len(drifted) > 20 else ""
        raise TransactionError(
            f"the model has uncommitted value drift: {shown}{more}",
            code="edit.out_of_band",
            path=drifted[0].name,
            hint=oob_hint,
        )

    rg_changed = [
        name
        for name, entry in head_tree.items()
        if name in live_groups
        and bool(live_groups[name].first.tensor.requires_grad) != entry.requires_grad
    ]
    if rg_changed:
        raise TransactionError(
            f"the model has uncommitted requires_grad changes on {rg_changed[:20]}",
            code="edit.out_of_band",
            path=rg_changed[0],
            hint=oob_hint,
        )

    return head_tree


def _load_record_meta(
    store: Store,
    name: str,
    entry: TreeEntry,
    cache: ImportCache,
) -> tuple[RecordObject, WeightRecord]:
    """Load and validate ``entry``'s record object and :class:`WeightRecord`.

    * Pinned records (``ro.pin is not None``) allow unverified ``FromFunction`` nodes and
      verify ``ro.pin == rec.value_digest`` (caller loads the verified pinned blob).
    * Unpinned records (``ro.pin is None``) with a missing or source-changed ``FromFunction``
      raise :class:`~arah.errors.RecipeError` rather than :class:`~arah.errors.StoreCorruptError`.
    """
    ro = store.record(entry.record)
    if ro.record["kind"] != entry.kind:
        raise _corrupt(
            f"record {entry.record} for {name!r} has kind {ro.record['kind']!r}, "
            f"but tree entry says {entry.kind!r}",
            entry.record,
        )
    want_spec = TensorSpec(entry.shape, dtype_from_name(entry.dtype))
    with _allow_unverified_functions():
        rec = store.load_record(entry.record, cache)
    if rec.recipe.spec != want_spec:
        raise _corrupt(
            f"record {entry.record} for {name!r} writes {rec.recipe.spec.to_json()}, "
            f"but tree entry says {want_spec.to_json()}",
            entry.record,
        )
    if ro.pin is not None:
        if ro.pin != rec.value_digest:
            raise _corrupt(
                f"record {entry.record} for {name!r}: pin {ro.pin} "
                f"differs from value_digest {rec.value_digest}",
                entry.record,
            )
        return ro, rec
    for node in rec.recipe.nodes():
        if isinstance(node, FromFunction) and node.__dict__.get("_pinned_status") is not None:
            reason: str = node.__dict__.get(
                "_pinned_reason",
                f"from_function {node._name()} is unavailable for unpinned record {entry.record}",
            )
            raise RecipeError(reason)
    return ro, rec


def _load_pinned_blob(
    store: Store,
    name: str,
    pin: str,
    expected_spec: TensorSpec,
) -> torch.Tensor:
    """Load and verify a pinned tensor blob against its digest and expected spec."""
    val = store.get_tensor(pin, verify=True)
    got_spec = TensorSpec(tuple(val.shape), val.dtype)
    if got_spec != expected_spec:
        raise _corrupt(
            f"pinned blob {pin} for {name!r} has spec {got_spec.to_json()}, "
            f"expected {expected_spec.to_json()}",
            pin,
        )
    return val


def _checkout_commit(
    model: nn.Module,
    store: Store,
    existing_tracker: Tracker | None,
    commit_id: str,
    target_branch: str | None,
    *,
    force: bool,
    budget: EvalBudget | None,
    op_name: str,
    before_keep: Callable[[], object] | None = None,
) -> str:
    """Core in-place checkout pipeline shared by :func:`checkout` and :func:`switch`."""
    commit = store.commit(commit_id)
    have_class = _model_class(model)
    if commit.model_class != have_class:
        raise StoreError(
            f"commit {commit_id[:12]} holds a {commit.model_class} but the model class is "
            f"{have_class}; check it out into an instance of the class that committed it",
            code="checkout.mismatch",
            path="model_class",
        )
    target_tree = store.flat_tree(commit.tree)
    saved_schema = _tree_schema(target_tree)
    named = frozenset(n for k, e in target_tree.items() for n in (k, *e.aliases))
    live_schema, groups = _io.model_schema(_groups(model), named, fail=_checkout_mismatch_io)
    _io.compare_schema(saved_schema, live_schema, source="commit", fail=_checkout_mismatch)

    stale = [name for name, o, local, rec in _record_sites(model) if _live(o, local, rec) is None]
    if stale:
        raise StoreError(
            f"the model has records for tensors that no longer exist: {stale} (deleted, "
            "set to None, or re-registered as another kind)",
            code="checkout.mismatch",
            path=stale[0],
            hint="re-create or delete those attributes on the module before checking out",
        )

    if existing_tracker is not None and not force:
        _check_uncommitted(model, store, existing_tracker, for_revert=False)

    # Determine which tensors can be skipped vs rebuilt/loaded vs requires_grad-only.
    can_reuse = (
        existing_tracker is not None
        and existing_tracker.head is not None
        and not existing_tracker.dirty
    )
    drifted_names: set[str] = set()
    live_recs: dict[str, WeightRecord] = {}
    if can_reuse:
        assert existing_tracker is not None
        if force:
            drifted_names = {d.name for d in drift_report(model, full=True)}
            live_recs = records(model)
        else:
            live_recs = {n: r for n, (r, _) in existing_tracker.committed.items()}

    to_update: list[tuple[str, TreeEntry]] = []
    rg_only: list[tuple[str, TreeEntry, WeightRecord]] = []
    for name, entry in target_tree.items():
        if can_reuse:
            assert existing_tracker is not None
            known = existing_tracker.committed.get(name)
            if (
                known is not None
                and known[1] == entry.record
                and name not in drifted_names
                and live_recs.get(name) == known[0]
            ):
                if bool(groups[name].first.tensor.requires_grad) != entry.requires_grad:
                    rg_only.append((name, entry, known[0]))
                continue
        to_update.append((name, entry))

    # 1. Load every needed record and build validated write plans (nothing evaluated yet).
    cache = store.import_cache()
    slot_index = _slot_index(model)
    loaded: list[tuple[str, RecordObject, WeightRecord, _Plan]] = []
    for name, entry in to_update:
        ro, rec = _load_record_meta(store, name, entry, cache)
        g = groups[name]
        try:
            p = _plan(
                slot_index,
                model,
                g.first.owner,
                g.first.local,
                rec.recipe,
                rec.claims,
                entry.kind,
                rec.basis,
                rec.citation,
                rec.derivation,
            )
        except ArahError as exc:
            raise _checkout_mismatch(str(exc), path=name) from None
        p.requires_grad = entry.requires_grad
        p.budget = budget
        p.name = name
        loaded.append((name, ro, rec, p))

    # 2. Check ALL evaluation budgets and aggregate ops cap BEFORE evaluating anything.
    unpinned_items = [
        (f"records[{name!r}].recipe", p.recipe) for name, ro, _, p in loaded if ro.pin is None
    ]
    checkpoint._check_budgets(unpinned_items, budget)

    # 3. Obtain and verify every value under a single exact_fp guard BEFORE any write.
    has_user_code = any("user_code" in p.recipe.flags for _, ro, _, p in loaded if ro.pin is None)
    with exact_fp(user_code=has_user_code):
        for name, ro, rec, p in loaded:
            if ro.pin is not None:
                p.values = _load_pinned_blob(store, name, ro.pin, rec.recipe.spec)
            else:
                val = p.recipe.materialize(budget=budget)
                got_digest = digest(val)
                if got_digest != rec.value_digest:
                    raise _corrupt(
                        f"records[{name!r}]: recipe rebuilt to digest {got_digest}, "
                        f"expected {rec.value_digest}",
                        name,
                    )
                p.values = val

    all_plans: list[_Plan] = [p for _, _, _, p in loaded]
    for name, entry, rec in rg_only:
        g = groups[name]
        p = _plan(
            slot_index,
            model,
            g.first.owner,
            g.first.local,
            rec.recipe,
            rec.claims,
            entry.kind,
            rec.basis,
            rec.citation,
            rec.derivation,
        )
        p.requires_grad = entry.requires_grad
        p.name = name
        p.values = g.first.tensor.detach().to("cpu", copy=True)
        all_plans.append(p)

    # 4. Single atomic batch apply (with optional branch creation before committing the apply).
    try:
        with _atomic(all_plans, name=op_name) as at:
            if before_keep is not None:
                before_keep()
            at.keep()
    except BaseException as exc:
        if existing_tracker is not None and _rollback_failed(exc):
            existing_tracker.dirty = True
        raise

    # 5. Update / attach tracker with fresh committed state and ModelIndex.
    live_after = records(model)
    new_committed = {name: (live_after[name], entry.record) for name, entry in target_tree.items()}
    new_index = ModelIndex.build(model)
    _attach_tracker(
        model,
        store,
        branch=target_branch,
        head=commit_id,
        committed=new_committed,
        index=new_index,
    )
    return commit_id


# --------------------------------------------------------------------------- public API


def checkout(
    model: nn.Module,
    rev: str,
    *,
    store: Store | None = None,
    force: bool = False,
    budget: EvalBudget | None = None,
) -> str:
    """Check out revision ``rev`` into ``model`` in place and return its commit id.

    ``model``'s class and parameter schema (names, kinds, shapes, dtypes and tied aliases)
    must match the commit, else :class:`~arah.errors.StoreError` (``checkout.mismatch``).
    Parameter objects and devices are kept in place so optimizers stay valid.

    Without ``force=True``, a tracked model must match its committed state with no drift,
    else :class:`~arah.errors.TransactionError` (``edit.out_of_band`` or ``edit.dirty``).
    Only changed records are rebuilt (or all records for an untracked/dirty model, plus any
    drifted/modified tensors under ``force=True``). Pinned records are loaded from their
    verified tensor blobs without re-running user code.

    All records, budgets and digests are verified before anything is written; writes run in
    one atomic batch that rolls back cleanly on mid-batch failure. Afterwards the tracker
    keeps its branch only if ``rev`` resolved directly through that branch (or attaches to
    ``rev``'s branch for an untracked model); otherwise the tracker becomes detached
    (``branch=None``) and edits require :func:`switch`.
    """
    model = _unwrap(model)
    if type(force) is not bool:
        raise _invalid(f"force must be a bool, got {force!r}", "force")
    budget = _check_budget_arg(budget)
    resolved_store, existing = _resolve_model_store(model, store)
    commit_id = resolved_store.resolve(rev)
    res_branch = _resolved_branch(resolved_store, rev, commit_id)
    if existing is not None:
        target_branch = (
            existing.branch
            if existing.branch is not None and res_branch == existing.branch
            else None
        )
    else:
        target_branch = res_branch
    return _checkout_commit(
        model,
        resolved_store,
        existing,
        commit_id,
        target_branch,
        force=force,
        budget=budget,
        op_name="checkout",
    )


def switch(
    model: nn.Module,
    branch: str,
    *,
    store: Store | None = None,
    create: bool = False,
    start: str | None = None,
    force: bool = False,
    budget: EvalBudget | None = None,
    author: str = UNSPECIFIED_AUTHOR,
) -> str:
    """Switch ``model`` to ``branch`` (creating it when ``create=True``) and return its commit id.

    With ``create=True``, creates ``branch`` at ``start`` (defaulting to the model's current
    committed head, or ``"HEAD"`` if untracked/unborn) via :meth:`~arah.store.Store.create_branch`
    atomically with the in-place checkout, then attaches ``model``'s tracker to ``branch``.
    With ``create=False``, checks out the existing ``branch`` and attaches the tracker to it.

    Does not modify ``.arah/HEAD`` (which is the CLI default only), keeping multiple live
    models and processes isolated on their own branches.
    """
    model = _unwrap(model)
    branch = check_branch(branch)
    if type(create) is not bool:
        raise _invalid(f"create must be a bool, got {create!r}", "create")
    if type(force) is not bool:
        raise _invalid(f"force must be a bool, got {force!r}", "force")
    if not create and start is not None:
        raise _invalid("start= may only be passed with create=True", "start")
    budget = _check_budget_arg(budget)
    author = _field(author, "author", AUTHOR_MAX)
    resolved_store, existing = _resolve_model_store(model, store)

    if create:
        if resolved_store.branches().get(branch) is not None:
            raise StoreConflictError(
                f"branch {branch!r} already exists",
                path=branch,
                hint="switch to it without create=True, or choose another branch name",
            )
        if start is not None:
            start_rev = start
        elif existing is not None and existing.head is not None:
            start_rev = existing.head
        else:
            start_rev = "HEAD"
        commit_id = resolved_store.resolve(start_rev)
        return _checkout_commit(
            model,
            resolved_store,
            existing,
            commit_id,
            branch,
            force=force,
            budget=budget,
            op_name="switch",
            before_keep=lambda: resolved_store.create_branch(branch, commit_id, author=author),
        )

    branches = resolved_store.branches()
    tip = branches.get(branch)
    if tip is None:
        if branch in branches:
            raise StoreError(
                f"branch {branch!r} is unborn (has no commit yet)",
                code="store.unborn",
                path=branch,
                hint="commit first, or track the model on that branch with arah.track",
            )
        raise StoreError(
            f"branch {branch!r} does not exist",
            code="store.not_found",
            path=branch,
            hint="pass create=True to create it",
        )
    return _checkout_commit(
        model,
        resolved_store,
        existing,
        tip,
        branch,
        force=force,
        budget=budget,
        op_name="switch",
    )


def _canonical_claim(c: Claim) -> Claim:
    """Normalize ``c`` through its JSON round-trip (demoting live checked/formal claims)."""
    return Claim.from_json(c.to_json())


def _revert_claims(
    prev_rec: WeightRecord,
    parent_rec: WeightRecord,
    target_oid: str,
    why: str,
) -> tuple[Recipe, tuple[Claim, ...]]:
    """Restore ``parent_rec``'s recipe and claims, preserving live verified claims inherited
    from ``parent_rec`` and explicitly withdrawing non-withdrawn claims introduced by ``rev``.

    Live ``checked``/``formal`` claims in ``prev_rec`` compare against ``parent_rec`` (which
    was loaded from JSON and therefore demoted to ``heuristic``) via their JSON-normalized
    form so inherited verified claims stay active without spurious withdrawal or duplication.
    """
    live_by_canon: dict[Claim, Claim] = {}
    for _, c in all_claims(prev_rec):
        if not c.is_withdrawn:
            canon = _canonical_claim(c)
            prev_live = live_by_canon.get(canon)
            if prev_live is None or (c != canon and prev_live == canon):
                live_by_canon[canon] = c

    restored_rec_claims = tuple(live_by_canon.get(c, c) for c in parent_rec.claims)
    parent_recipe = parent_rec.recipe
    if parent_recipe.overlays:
        changed_ov = False
        new_overlays = []
        for ov in parent_recipe.overlays:
            new_ov_claims = tuple(live_by_canon.get(c, c) for c in ov.claims)
            if new_ov_claims != ov.claims:
                changed_ov = True
                new_overlays.append(replace(ov, claims=new_ov_claims))
            else:
                new_overlays.append(ov)
        if changed_ov:
            parent_recipe = replace(parent_recipe, overlays=tuple(new_overlays))

    parent_all: list[Claim] = list(restored_rec_claims)
    for ov in parent_recipe.overlays:
        parent_all.extend(ov.claims)

    extra: list[Claim] = []
    reason = f"reverted commit {target_oid[:12]}: {why}"
    for _, c in all_claims(prev_rec):
        if c.is_withdrawn or _carried(c, parent_all):
            continue
        withdrawn = c.withdraw(reason)
        if withdrawn not in extra and withdrawn not in restored_rec_claims:
            extra.append(withdrawn)
    return parent_recipe, (*restored_rec_claims, *extra)


def revert(
    model: nn.Module,
    rev: str,
    why: str,
    *,
    author: str = UNSPECIFIED_AUTHOR,
    **edit_kwargs: Any,
) -> str:
    """Revert commit ``rev`` on ``model`` through a normal :func:`~arah.edit.edit` transaction
    and return the new commit id.

    * ``model`` must be tracked on a branch (not detached, not dirty, and not unborn) and
      match its committed HEAD with no out-of-band value, record, schema, or
      ``requires_grad`` changes.
    * ``rev`` must have exactly one parent (root and merge commits raise ``revert.invalid``).
    * Any tensor added or deleted by ``rev``, or whose kind/shape/dtype/aliases changed,
      raises ``revert.schema`` (schema changes need code).
    * Every tensor modified by ``rev`` must still match ``rev`` at HEAD (both record id and
      ``requires_grad``), else ``revert.conflict``.
    * Restores each modified tensor's parent record (and ``requires_grad`` on both parameters
      and floating-point buffers when it changed), loading verified pinned blobs without
      re-evaluating unverified user functions, and withdrawing any non-withdrawn claims
      introduced by ``rev`` so no claim is dropped silently. All standard transaction checks
      (audit, drift, verifiers, limits, alarms) run.
    """
    unexpected = sorted(set(edit_kwargs) - _EDIT_KWARGS)
    if unexpected:
        raise TransactionError(
            f"revert() got unexpected keyword argument(s): "
            f"{', '.join(repr(k) for k in unexpected)}",
            code="edit.invalid",
            path=unexpected[0],
            hint=f"accepted edit kwargs: {', '.join(sorted(_EDIT_KWARGS))}",
        )
    model = _unwrap(model)
    tracker = tracker_of(model)
    _check_attached(model, tracker)
    if tracker.dirty:
        raise TransactionError(
            "a failed rollback left this model in an unknown state",
            code="edit.dirty",
            hint="restore it (arah.checkout(..., force=True)) before reverting",
        )
    if tracker.head is None:
        raise StoreError(
            "cannot revert on an unborn branch (there is no HEAD commit yet)",
            code="revert.invalid",
            path=tracker.branch,
        )
    # Validate why, author, and all edit_kwargs up front before reading the store or mutating.
    tx = edit(model, why, author=author, **edit_kwargs)

    store = tracker.store
    head_tree = _check_uncommitted(model, store, tracker, for_revert=True)

    target_oid = store.resolve(rev)
    target = store.commit(target_oid)
    if len(target.parents) != 1:
        desc = (
            "a root commit (no parent)"
            if not target.parents
            else f"a merge commit ({len(target.parents)} parents)"
        )
        raise StoreError(
            f"cannot revert {target_oid[:12]}: it is {desc}; only single-parent commits can be "
            "reverted",
            code="revert.invalid",
            path=target_oid,
        )

    parent_oid = target.parents[0]
    parent_tree = store.flat_tree(store.commit(parent_oid).tree)
    target_tree = store.flat_tree(target.tree)

    schema_diff = sorted(set(target_tree) ^ set(parent_tree))
    if schema_diff:
        name = schema_diff[0]
        action = "added" if name not in parent_tree else "deleted"
        raise StoreError(
            f"cannot revert {target_oid[:12]}: {name!r} was {action} by this commit; "
            "schema changes need code",
            code="revert.schema",
            path=name,
        )

    to_revert: list[tuple[str, TreeEntry, TreeEntry]] = []
    for name in sorted(target_tree):
        t_entry = target_tree[name]
        p_entry = parent_tree[name]
        if t_entry == p_entry:
            continue
        if (
            t_entry.kind != p_entry.kind
            or t_entry.shape != p_entry.shape
            or t_entry.dtype != p_entry.dtype
            or set(t_entry.aliases) != set(p_entry.aliases)
        ):
            raise StoreError(
                f"cannot revert {target_oid[:12]}: {name!r} changed schema "
                "(kind, shape, dtype or tied aliases); schema changes need code",
                code="revert.schema",
                path=name,
            )
        h_entry = head_tree.get(name)
        if h_entry is None:
            raise StoreError(
                f"cannot revert {target_oid[:12]}: {name!r} no longer exists at HEAD "
                f"({tracker.head[:12]})",
                code="revert.conflict",
                path=name,
            )
        if (
            h_entry.kind != t_entry.kind
            or h_entry.shape != t_entry.shape
            or h_entry.dtype != t_entry.dtype
            or set(h_entry.aliases) != set(t_entry.aliases)
            or h_entry.record != t_entry.record
            or h_entry.requires_grad != t_entry.requires_grad
        ):
            raise StoreError(
                f"cannot revert {target_oid[:12]}: {name!r} was modified by a later commit "
                f"(HEAD record {h_entry.record[:12]} != target {t_entry.record[:12]})",
                code="revert.conflict",
                path=name,
            )
        to_revert.append((name, p_entry, t_entry))

    cache = store.import_cache()
    loaded_parents: list[tuple[str, TreeEntry, TreeEntry, WeightRecord, torch.Tensor | None]] = []
    for name, p_entry, t_entry in to_revert:
        ro, p_rec = _load_record_meta(store, name, p_entry, cache)
        pinned_val = (
            _load_pinned_blob(store, name, ro.pin, p_rec.recipe.spec)
            if ro.pin is not None
            else None
        )
        loaded_parents.append((name, p_entry, t_entry, p_rec, pinned_val))

    with tx:
        for name, p_entry, t_entry, p_rec, pinned_val in loaded_parents:
            prev_pair = tracker.committed.get(name)
            if prev_pair is not None:
                recipe, claims = _revert_claims(prev_pair[0], p_rec, target_oid, tx.why)
            else:
                recipe, claims = p_rec.recipe, p_rec.claims
            rg = p_entry.requires_grad if p_entry.requires_grad != t_entry.requires_grad else None
            tx._stage_restore(
                name,
                recipe,
                claims=claims,
                basis=p_rec.basis,
                citation=p_rec.citation,
                derivation=p_rec.derivation,
                requires_grad=rg,
                values=pinned_val,
                expected_digest=None if pinned_val is not None else p_rec.value_digest,
            )
    return tx.commit_id


def verify_commit(
    store: Store,
    rev: str = "HEAD",
    *,
    budget: EvalBudget | None = None,
) -> StoreVerifyReport:
    """Verify every record in commit ``rev`` of ``store``.

    * Pinned records are verified against their tensor blobs (digest, layout, spec, and
      match to ``value_digest``); corrupted or missing blobs raise
      :class:`~arah.errors.StoreCorruptError` / :class:`~arah.errors.StoreError`.
    * Every record whose weight functions are registered and match their recorded source
      hashes is also rebuilt (after checking all budgets and the aggregate ops cap, under one
      :func:`~arah._fpenv.exact_fp` guard) and compared against ``value_digest``.
    * A registered ``from_function`` whose source hash changed (or whose rebuilt value
      differs from ``value_digest``) is reported in ``mismatched``.
    * An unregistered ``from_function`` is reported in ``missing_functions`` (and its pinned
      tensor in ``pinned_only``); ``report.ok`` is ``False`` whenever ``mismatched`` or
      ``missing_functions`` is non-empty.
    """
    if not isinstance(store, Store):
        raise _invalid(f"store must be an arah Store, got {type(store).__name__}", "store")
    budget = _check_budget_arg(budget)
    commit_id = store.resolve(rev)
    commit = store.commit(commit_id)
    flat = store.flat_tree(commit.tree)

    cache = store.import_cache()
    mismatched: set[str] = set()
    pinned_only: set[str] = set()
    not_portable: set[str] = set()
    missing_functions: set[str] = set()
    to_rebuild: list[tuple[str, WeightRecord]] = []

    for name, entry in flat.items():
        ro = store.record(entry.record)
        if ro.record["kind"] != entry.kind:
            raise _corrupt(
                f"record {entry.record} for {name!r} has kind {ro.record['kind']!r}, "
                f"but tree entry says {entry.kind!r}",
                entry.record,
            )
        want_spec = TensorSpec(entry.shape, dtype_from_name(entry.dtype))
        if ro.pin is not None:
            if ro.pin != ro.record["value_digest"]:
                raise _corrupt(
                    f"record {entry.record} for {name!r}: pin {ro.pin} differs from "
                    f"value_digest {ro.record['value_digest']}",
                    entry.record,
                )
            blob = store.get_tensor(ro.pin, verify=True)
            got_spec = TensorSpec(tuple(blob.shape), blob.dtype)
            del blob
            if got_spec != want_spec:
                raise _corrupt(
                    f"pinned blob {ro.pin} for {name!r} has spec {got_spec.to_json()}, "
                    f"but tree entry says {want_spec.to_json()}",
                    ro.pin,
                )

        with _allow_unverified_functions():
            rec = store.load_record(entry.record, cache)

        if rec.recipe.spec != want_spec:
            raise _corrupt(
                f"record {entry.record} for {name!r} writes {rec.recipe.spec.to_json()}, "
                f"but tree entry says {want_spec.to_json()}",
                entry.record,
            )
        if not rec.recipe.portable:
            not_portable.add(name)

        has_missing = False
        has_changed = False
        for node in rec.recipe.nodes():
            if isinstance(node, FromFunction):
                status = node.__dict__.get("_pinned_status")
                if status == "missing":
                    missing_functions.add(node._name())
                    has_missing = True
                elif status == "changed":
                    has_changed = True

        if has_changed:
            mismatched.add(name)
        elif has_missing:
            if ro.pin is not None:
                pinned_only.add(name)
        else:
            to_rebuild.append((name, rec))

    # Check ALL budgets and aggregate ops cap BEFORE evaluating anything.
    checkpoint._check_budgets(
        [(f"records[{name!r}].recipe", rec.recipe) for name, rec in to_rebuild],
        budget,
    )

    has_user_code = any("user_code" in rec.recipe.flags for _, rec in to_rebuild)
    with exact_fp(user_code=has_user_code):
        for name, rec in to_rebuild:
            try:
                val = rec.recipe.materialize(budget=budget)
            except BudgetError:
                raise
            except RecipeError:
                if "user_code" in rec.recipe.flags:
                    mismatched.add(name)
                    continue
                raise
            if digest(val) != rec.value_digest:
                mismatched.add(name)
            del val

    return StoreVerifyReport(
        commit_id=commit_id,
        mismatched=tuple(sorted(mismatched)),
        pinned_only=tuple(sorted(pinned_only)),
        not_portable=tuple(sorted(not_portable)),
        missing_functions=tuple(sorted(missing_functions)),
    )
