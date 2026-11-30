"""Tracking a model against a store branch, and the measured gradient label of a commit.

:func:`track` ties a model to a branch of a :class:`~arah.store.Store`. The
:class:`Tracker` lives in ``model.__dict__["_arah_tracker"]`` (a plain attribute, never a
``state_dict`` key) and holds the model only weakly.

**The gradient label.** Weights are written, not trained, but training is allowed: it is
labelled, never hidden. :func:`gradient_info` gives one of three values, never "none":

* ``detected``: arah saw gradient activity itself: a hook fired, or a parameter has a
  ``.grad``;
* ``declared``: no evidence, but the editor says gradients were used (a note is required);
* ``unknown``: no evidence and no declaration. Absence of evidence is not proof of no
  training, so this is the default, never "clean".

**What is measured.** Per parameter that requires grad, and only on the tracked model's
own parameter objects (nothing global, nothing at import time), two hooks:

* ``register_post_accumulate_grad_hook``: fires when ``backward()`` accumulates into
  ``.grad`` (counted in :attr:`Tracker.accumulate_events`);
* ``register_hook`` (a tensor hook): fires whenever autograd computes the parameter's
  gradient, which also covers ``torch.autograd.grad(..., inputs=params)``, where nothing
  is accumulated and post-accumulate hooks stay silent (:attr:`Tracker.tensor_hook_events`).

``backward()`` fires both; :attr:`Tracker.hook_events` is their sum. On top of the hooks,
:func:`gradient_info` checks every parameter for a ``.grad``, which catches a manual
``p.grad = ...`` and parameters that had no hooks (``requires_grad=False`` at the last
sync). arah never clears ``.grad`` (see :data:`STALE_GRAD_HINT`), and the counters reset
only after a successful commit (:meth:`Tracker.mark_committed`).

**Not detected** (the label then stays ``unknown`` unless declared):

* ``torch.func.functional_call`` with *copies* of the parameters, and ``torch.func.grad``
  / ``vjp`` / ``jacrev`` even on the model's own parameters: they differentiate other
  tensor objects (functorch wrappers), so no hook of the model's parameters fires and no
  ``.grad`` appears;
* gradients computed in another process, or on a copy of the model;
* gradients taken while a parameter had no hooks (it was added or got ``requires_grad``
  after the last sync) whose ``.grad`` was cleared before the label was read.

``functional_call`` with the model's own parameter objects is ordinary autograd and is
detected.

**Copies.** ``copy.deepcopy``, ``copy.copy`` and pickling give a model whose tracker does
not hold the copy (torch does not copy tensor hooks either), so every use raises
``edit.untracked``: call :func:`track` on the copy.

**Threads.** Hooks run on autograd's threads (for CUDA, a per-device thread); the counters
are updated under a lock.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from arah._io import model_schema
from arah.drift import drift_report
from arah.errors import ArahError, StoreError, TransactionError
from arah.module import WeightRecord, _groups, _unwrap, records
from arah.store.objects import GRAD_PRESENT_MAX, GradientInfo, RecordObject, TreeEntry
from arah.store.repo import Store, check_branch

__all__ = [
    "STALE_GRAD_HINT",
    "Tracker",
    "assert_matches_committed",
    "gradient_info",
    "live_state",
    "live_tree_entries",
    "record_oid",
    "track",
    "tracker_of",
    "untrack",
]

_TRACKER = "_arah_tracker"

STALE_GRAD_HINT = (
    "arah never clears .grad: a .grad left from earlier gradient work keeps the label "
    "'detected'; call model.zero_grad(set_to_none=True) once that work is meant to be over"
)
"""How to clear the ``.grad`` evidence that keeps a label ``detected``."""

_COPY_HINT = "call arah.track on the copy"
_DIVERGED_HINT = "arah.checkout(model, branch) to load it, or track a new branch"

_ModelRef = Callable[[], nn.Module | None]
_Register = Callable[[Callable[[torch.Tensor], None]], RemovableHandle]


def _dead() -> nn.Module | None:
    """The model reference of a copied tracker: it holds no model."""
    return None


def _names(names: list[str], limit: int = 20) -> str:
    shown = ", ".join(repr(n) for n in names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


class Tracker:
    """A model's link to a store branch (see the module docstring).

    * ``store`` and ``branch``: where commits go; ``head``: the branch's commit the model
      last matched (None while the branch is unborn);
    * ``committed``: ``{name: (record, record object id)}`` as of ``head``;
    * ``dirty``: set when a failed rollback left the model in an unknown state;
    * ``model``: a weak reference; call it to get the model (None or another object for a
      copy, see :func:`tracker_of`);
    * gradient counters: :attr:`accumulate_events`, :attr:`tensor_hook_events` and their
      sum :attr:`hook_events`, updated from autograd threads under a lock.

    Create with :func:`track`; never construct directly.
    """

    branch: str
    head: str | None
    committed: dict[str, tuple[WeightRecord, str]]
    dirty: bool
    model: _ModelRef

    def __init__(
        self,
        store: Store | None,
        branch: str,
        head: str | None,
        committed: dict[str, tuple[WeightRecord, str]],
        model: _ModelRef,
    ) -> None:
        self._store = store
        self.branch = branch
        self.head = head
        self.committed = committed
        self.dirty = False
        self.model = model
        self._lock = threading.Lock()
        self._accumulate = 0
        self._tensor = 0
        # id(param) -> (weak reference to the param, its two hook handles)
        self._hooks: dict[int, tuple[weakref.ref[torch.Tensor], list[RemovableHandle]]] = {}

    def __reduce__(self) -> tuple[Any, ...]:
        # copy.copy, copy.deepcopy and pickle all come here: a copy keeps branch, head,
        # committed and dirty, but holds no store, no model and no hooks (see tracker_of).
        return (_unpickle, (self.branch, self.head, dict(self.committed), self.dirty))

    def __del__(self) -> None:
        # Parameters may outlive the model (an optimizer holds them): leave no hook behind.
        hooks = getattr(self, "_hooks", None)
        if hooks:
            self._remove_hooks()

    def __repr__(self) -> str:
        return f"Tracker(branch={self.branch!r}, head={self.head!r}, dirty={self.dirty})"

    # ---- fields

    @property
    def store(self) -> Store:
        """The store (``edit.untracked`` for a tracker that came with a copied model)."""
        if self._store is None:
            raise TransactionError(
                "this tracker came with a copied model and is linked to no store",
                code="edit.untracked",
                hint=_COPY_HINT,
            )
        return self._store

    @property
    def accumulate_events(self) -> int:
        """Post-accumulate-grad hook calls since the last commit (``backward()``)."""
        with self._lock:
            return self._accumulate

    @property
    def tensor_hook_events(self) -> int:
        """Tensor-hook calls since the last commit (``backward()`` and ``autograd.grad``)."""
        with self._lock:
            return self._tensor

    @property
    def hook_events(self) -> int:
        """Every gradient hook call since the last commit (both kinds)."""
        with self._lock:
            return self._accumulate + self._tensor

    @property
    def hooked(self) -> int:
        """How many parameters carry this tracker's hooks."""
        return len(self._hooks)

    # ---- hooks

    def _bump_accumulate(self) -> None:
        with self._lock:
            self._accumulate += 1

    def _bump_tensor(self) -> None:
        with self._lock:
            self._tensor += 1

    def sync_hooks(self, model: nn.Module) -> None:
        """Hook every parameter of ``model`` that requires grad and has no hooks yet, and
        unhook parameters no longer in ``model``. Idempotent; called by :func:`track` and
        :meth:`mark_committed`."""
        model = self._require(model)
        live: dict[int, nn.Parameter] = {id(p): p for p in model.parameters()}
        for pid in list(self._hooks):
            ref, handles = self._hooks[pid]
            if live.get(pid) is not ref():
                for h in handles:
                    h.remove()
                del self._hooks[pid]
        me = weakref.ref(self)
        for pid, p in live.items():
            if pid in self._hooks or not p.requires_grad:
                continue
            self._hooks[pid] = (weakref.ref(p), _install(p, me))

    def _remove_hooks(self) -> None:
        for _ref, handles in self._hooks.values():
            for h in handles:
                h.remove()
        self._hooks.clear()

    # ---- state

    def _require(self, model: nn.Module) -> nn.Module:
        model = _unwrap(model)
        if self.model() is not model:
            raise TransactionError(
                "this tracker does not belong to this model (it came with a copy, or with "
                "another model)",
                code="edit.untracked",
                hint=_COPY_HINT,
            )
        return model

    def reset_gradient_counters(self) -> None:
        """Zero the hook counters (only after a successful commit; ``.grad`` is kept)."""
        with self._lock:
            self._accumulate = 0
            self._tensor = 0

    def mark_committed(
        self,
        model: nn.Module,
        head: str | None,
        committed: Mapping[str, tuple[WeightRecord, str]],
    ) -> None:
        """Record a successful commit: the new ``head`` and ``committed`` state, ``dirty``
        cleared, counters reset, and hooks re-synced for parameters added since."""
        model = self._require(model)
        self.head = head
        self.committed = dict(committed)
        self.dirty = False
        self.reset_gradient_counters()
        self.sync_hooks(model)


def _install(p: nn.Parameter, tracker: weakref.ref[Tracker]) -> list[RemovableHandle]:
    """Hook ``p`` for ``tracker``; the hooks hold the tracker weakly (they never keep the
    model or tracker alive) and never change the gradient."""

    def on_accumulate(_p: torch.Tensor) -> None:
        t = tracker()
        if t is not None:
            t._bump_accumulate()

    def on_grad(_g: torch.Tensor) -> None:
        t = tracker()
        if t is not None:
            t._bump_tensor()

    # torch leaves both registration methods unannotated; pin the types here.
    on_acc = cast(_Register, p.register_post_accumulate_grad_hook)
    on_tensor = cast(_Register, p.register_hook)
    return [on_acc(on_accumulate), on_tensor(on_grad)]


def _unpickle(
    branch: str,
    head: str | None,
    committed: dict[str, tuple[WeightRecord, str]],
    dirty: bool,
) -> Tracker:
    t = Tracker(None, branch, head, committed, _dead)
    t.dirty = dirty
    return t


# --------------------------------------------------------------------------- state


def live_state(model: nn.Module) -> dict[str, WeightRecord]:
    """The model's live records (exactly :func:`arah.records`)."""
    return records(model)


def record_oid(store: Store, rec: WeightRecord) -> str:
    """The id of the record object a commit to ``store`` stores for ``rec``: its value is
    pinned unless it is authored and the store's pin mode is ``auto``."""
    pin = rec.value_digest if (rec.origin != "authored" or store.pin == "all") else None
    return RecordObject(rec.to_json(), pin).oid


def live_tree_entries(store: Store, model: nn.Module) -> dict[str, TreeEntry]:
    """``{name: TreeEntry}`` of every authored tensor of ``model``, as a commit to
    ``store`` records it (record id, kind, shape, dtype, aliases, ``requires_grad``)."""
    model = _unwrap(model)
    recorded = [g for g in _groups(model) if g.record is not None]
    schema, groups = model_schema(recorded, fail=_schema_fail)
    out: dict[str, TreeEntry] = {}
    for name, s in schema.items():
        rec = groups[name].record
        assert rec is not None
        out[name] = TreeEntry(
            record_oid(store, rec),
            s["kind"],
            tuple(s["shape"]),
            s["dtype"],
            tuple(s["aliases"]),
            s["requires_grad"],
        )
    return out


def _schema_fail(where: str, message: str) -> TransactionError:
    return TransactionError(f"{where}: {message}", code="edit.invalid", path=where)


def assert_matches_committed(tracker: Tracker, model: nn.Module) -> None:
    """Raise ``edit.out_of_band``, naming the differing names, when ``model``'s live
    records differ from ``tracker.committed`` (an ``author``, a re-declaration or a delete
    outside an edit). Values written past their record are :func:`arah.drift`'s concern."""
    model = tracker._require(model)
    live = live_state(model)
    committed = tracker.committed
    diff = sorted(
        n
        for n in set(live) | set(committed)
        if n not in live or n not in committed or live[n] != committed[n][0]
    )
    if diff:
        raise TransactionError(
            f"the model's records changed outside an edit since commit {tracker.head}: "
            f"{_names(diff)}",
            code="edit.out_of_band",
            hint=_DIVERGED_HINT,
        )


# --------------------------------------------------------------------------- the label


def gradient_info(tracker: Tracker, model: nn.Module, *, declared_note: str | None) -> GradientInfo:
    """The measured gradient label of ``model`` now (see the module docstring).

    ``detected`` when a hook fired since the last commit or any parameter has a ``.grad``
    (their names are recorded: at most :data:`~arah.store.objects.GRAD_PRESENT_MAX`, plus
    the total); else ``declared`` when ``declared_note`` is given; else ``unknown``. The
    note is kept in every case. Reading the label resets nothing.
    """
    model = tracker._require(model)
    if declared_note is not None and (type(declared_note) is not str or not declared_note):
        raise TransactionError(
            f"declared_note must be a non-empty string or None, got {declared_note!r:.80}",
            code="edit.invalid",
            path="declared_note",
            hint="describe how gradients were used, or pass None",
        )
    present = sorted(n for n, p in model.named_parameters() if p.grad is not None)
    events = tracker.hook_events
    if events > 0 or present:
        label = "detected"
    elif declared_note is not None:
        label = "declared"
    else:
        label = "unknown"
    try:
        return GradientInfo(
            label,  # type: ignore[arg-type]
            events,
            tuple(present[:GRAD_PRESENT_MAX]),
            len(present),
            declared_note,
            tracker.hooked > 0 or events > 0,
        )
    except StoreError as e:
        raise TransactionError(
            f"the gradient label cannot be recorded: {e}", code="edit.invalid"
        ) from None


# --------------------------------------------------------------------------- track


def tracker_of(model: nn.Module) -> Tracker:
    """The tracker of ``model``: ``edit.untracked`` if it has none, or if its tracker came
    with a copy (``copy.deepcopy``, ``copy.copy`` or pickling) and so holds another model."""
    model = _unwrap(model)
    t = model.__dict__.get(_TRACKER)
    if not isinstance(t, Tracker):
        raise TransactionError(
            f"{type(model).__name__} is not tracked",
            code="edit.untracked",
            hint="call arah.track(model, store) first",
        )
    t._require(model)
    return t


def _same_store(a: Store, b: Store) -> bool:
    return a is b or (a.genesis == b.genesis and a.root == b.root)


def track(model: nn.Module, store: Store, *, branch: str = "main") -> Tracker:
    """Track ``model`` on ``branch`` of ``store`` and hook its parameters' gradients.

    An unborn branch is accepted as is: the first edit writes its root commit with the full
    state. An existing branch requires the model to equal its head: the same authored names
    with the same records, schema (kind, shape, dtype, aliases, ``requires_grad``) and live
    values (a full digest of every authored tensor), else ``edit.out_of_band``.

    Tracking again with the same store and branch returns the existing tracker; another
    store or branch raises ``edit.tracked`` (untrack first). A copied model's tracker (see
    :func:`tracker_of`) is replaced. ``torch.compile`` wrappers are unwrapped.
    """
    model = _unwrap(model)
    if not isinstance(store, Store):
        raise TransactionError(
            f"store must be an arah Store, got {type(store).__name__}", code="edit.invalid"
        )
    check_branch(branch)
    old = model.__dict__.get(_TRACKER)
    if isinstance(old, Tracker) and old.model() is model:
        if old._store is not None and _same_store(old._store, store) and old.branch == branch:
            old.sync_hooks(model)
            return old
        raise TransactionError(
            f"{type(model).__name__} is already tracked on branch {old.branch!r} of {old._store!r}",
            code="edit.tracked",
            hint="arah.untrack(model) first",
        )
    head = store.branches().get(branch)
    committed: dict[str, tuple[WeightRecord, str]] = {}
    if head is not None:
        committed = _check_head(store, model, head)
    t = Tracker(store, branch, head, committed, weakref.ref(model))
    t.sync_hooks(model)
    object.__setattr__(model, _TRACKER, t)  # a plain attribute: never a state_dict key
    return t


def _check_head(store: Store, model: nn.Module, head: str) -> dict[str, tuple[WeightRecord, str]]:
    """The committed state at ``head`` if ``model`` equals it, else ``edit.out_of_band``."""
    want = store.flat_tree(store.commit(head).tree)
    live = live_tree_entries(store, model)
    diff = {n for n in set(want) | set(live) if want.get(n) != live.get(n)}
    try:
        drifted = {e.name for e in drift_report(model, full=True)}
    except ArahError as e:
        raise TransactionError(
            f"the model's values cannot be checked: {e}", code="edit.out_of_band"
        ) from None
    diff |= drifted & set(live)
    if diff:
        raise TransactionError(
            f"the model differs from branch head {head} in {_names(sorted(diff))}",
            code="edit.out_of_band",
            hint=_DIVERGED_HINT,
        )
    recs = live_state(model)
    return {n: (recs[n], e.record) for n, e in live.items()}


def untrack(model: nn.Module) -> None:
    """Remove every gradient hook of ``model``'s tracker and the tracker itself. A tracker
    that came with a copy (it holds no hooks) is dropped too; ``edit.untracked`` if
    ``model`` has no tracker."""
    model = _unwrap(model)
    t = model.__dict__.get(_TRACKER)
    if not isinstance(t, Tracker):
        raise TransactionError(
            f"{type(model).__name__} is not tracked", code="edit.untracked", path="model"
        )
    if t.model() is model:
        t._remove_hooks()
    del model.__dict__[_TRACKER]
