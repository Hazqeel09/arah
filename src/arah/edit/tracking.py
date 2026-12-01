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

``backward()`` fires both. A commit records :attr:`Tracker.hook_events`, the tensor-hook
count: one per parameter per gradient computation, for ``backward()`` and
``autograd.grad`` alike; the post-accumulate count is kept in memory for diagnostics only.

On top of the hooks, :func:`gradient_info` checks every parameter for a ``.grad`` that is
still there when the label is read: a manual ``p.grad = ...`` left in place, or a
``.grad`` on a parameter without hooks. arah never clears ``.grad`` (see
:data:`STALE_GRAD_HINT`), and the counters reset only after a successful commit
(:meth:`Tracker.mark_committed`).

**Hook sync.** :func:`track` and every commit hook new parameters and unhook departed
ones. A forward pre-hook on the tracked root module (per instance, removed by
:func:`untrack`) re-syncs before a forward whose parameters changed: a re-declared weight
(a new ``Parameter``) or a ``requires_grad`` toggle. When nothing changed, its cost is one
pass over the parameters, about 0.4 us per parameter on grad-enabled forwards. With grad
off (``torch.no_grad()``, ``inference_mode``) it returns at once, and inside
``torch.compile`` it does nothing. It hooks only ``nn.Parameter`` objects, so the caller's
tensors that ``torch.func.functional_call`` swaps in are left alone.

The pre-hook fires only on ``model(...)`` (``nn.Module.__call__``). A direct
``model.forward(...)``, a call to another method of the model, or a call on a submodule
alone is covered only by the commit-time sync.

The pre-hook never unhooks. A parameter that left the model (it was replaced or deleted)
but is still referenced elsewhere, for example by an optimizer, keeps its hooks until the
next commit prunes it. Gradients on it until then label the edit ``detected``, which errs
toward detection. There is at most one stale entry per departed parameter.

**Not detected** (the label then stays ``unknown`` unless declared):

* ``torch.func.functional_call`` with *copies* of the parameters, and ``torch.func.grad``
  / ``vjp`` / ``jacrev`` even on the model's own parameters: they differentiate other
  tensor objects (functorch wrappers), so no hook of the model's parameters fires and no
  ``.grad`` appears;
* a manual ``p.grad = g`` (for example, then ``optimizer.step()``) that is cleared again
  (``p.grad = None``, ``zero_grad()``) before the label is read: no hook fires for an
  assignment;
* gradients taken on a parameter that had no hooks yet, because it was added or got
  ``requires_grad`` after the last sync and was used without a forward through the
  tracked root (a direct functional use), whose ``.grad`` was cleared before the label
  was read;
* gradients computed in another process, or on a copy of the model.

``functional_call`` with the model's own parameter objects is ordinary autograd and is
detected. Writes under ``torch.no_grad()`` or through ``.data`` are not gradients, so they
do not change the label (``unknown``). They are authoring outside a recipe:
:func:`arah.drift` reports them.

**torch interplay.** With ``torch.__future__.set_swap_module_params_on_conversion(True)``,
:meth:`arah.Module._apply` releases drift baseline weak references and temporarily detaches
and re-syncs an attached tracker around conversion so ``module.to(...)`` succeeds while
keeping records and gradient hooks. Plain ``nn.Module`` instances tracked with :func:`track`
are refused by torch ("Couldn't swap ..."): untrack first, convert, then track again. The
default ``.to()`` converts in place and keeps the hooks.

**Copies.** ``copy.deepcopy``, ``copy.copy`` and pickling give a model whose tracker does
not hold the copy (torch does not copy tensor hooks either), so every use raises
``edit.untracked``: call :func:`track` on the copy.

**Threads.** Hooks run on autograd's threads (for CUDA, a per-device thread); the counters
are updated under a lock.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from arah._io import model_schema
from arah.drift import drift_report
from arah.edit._index import ModelIndex
from arah.errors import ArahError, StoreError, TransactionError
from arah.module import _RECORDS, WeightRecord, _groups, _unwrap, records
from arah.store.objects import GRAD_PRESENT_MAX, GradientInfo, RecordObject, TreeEntry
from arah.store.repo import Store, check_branch

__all__ = [
    "STALE_GRAD_HINT",
    "CommittedState",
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

# For the at-fork hook: registered lazily by the first Tracker created in the process.
_LIVE: weakref.WeakSet[Tracker] = weakref.WeakSet()
_fork_hook_installed = False


def _after_fork_in_child() -> None:
    """In a forked child (only the forking thread survives): replace every live Tracker's
    thread locks so a lock held by another thread in the parent can never deadlock the child."""
    for t in list(_LIVE):
        t._after_fork()


def _install_fork_hook() -> None:
    """Register the at-fork hook once (lock-free, guarded for non-POSIX platforms)."""
    global _fork_hook_installed
    if not _fork_hook_installed and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork_in_child)
        _fork_hook_installed = True


@dataclass(frozen=True)
class CommittedState:
    """What a tracker knows about its branch, replaced whole by every commit.

    * ``head``: the commit the model last matched (None while the branch is unborn);
    * ``committed``: ``{name: (record, record object id)}`` at ``head`` (read-only);
    * ``index``: the model's fingerprint right after that commit
      (:class:`~arah.edit._index.ModelIndex`), or None when it is not known (after
      :func:`track`, or a copy), which makes the next commit check everything.
    """

    head: str | None
    committed: Mapping[str, tuple[WeightRecord, str]]
    index: ModelIndex | None = None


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


_HookDict = dict[int, Any]
_Entries = dict[int, list[tuple[_HookDict, int]]]
"""``id(param) -> [(torch's hook dict, hook id), ...]``: what removes a parameter's hooks."""


class _GradCounts:
    """Gradient-hook counters, updated from autograd threads under a lock.

    The one counting sink of arah's gradient detection: :class:`Tracker` is one (counts
    since the last commit), and :func:`arah.training_free.certify_training_free` uses a
    bare one for the duration of a single call. :func:`_install` hooks a parameter into
    either kind."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._accumulate = 0
        self._tensor = 0

    @property
    def accumulate_events(self) -> int:
        """Post-accumulate-grad hook calls since the last commit (``backward()`` only;
        diagnostics, never recorded)."""
        with self._lock:
            return self._accumulate

    @property
    def tensor_hook_events(self) -> int:
        """Tensor-hook calls since the last commit: one per parameter per gradient
        computation (``backward()`` and ``autograd.grad``)."""
        with self._lock:
            return self._tensor

    def _bump_accumulate(self) -> None:
        with self._lock:
            self._accumulate += 1

    def _bump_tensor(self) -> None:
        with self._lock:
            self._tensor += 1

    def reset_gradient_counters(self) -> None:
        """Zero the hook counters (only after a successful commit; ``.grad`` is kept)."""
        with self._lock:
            self._accumulate = 0
            self._tensor = 0


def _present_grads(model: nn.Module) -> list[str]:
    """Sorted names of ``model``'s parameters that have a ``.grad`` now: the second half of
    the gradient evidence (next to the hooks), shared by :func:`gradient_info` and
    :func:`arah.training_free.certify_training_free`."""
    return sorted(n for n, p in model.named_parameters() if p.grad is not None)


class Tracker(_GradCounts):
    """A model's link to a store branch (see the module docstring).

    * ``store`` and ``branch``: where commits go; ``head``: the branch's commit the model
      last matched (None while the branch is unborn);
    * ``committed``: ``{name: (record, record object id)}`` as of ``head``;
    * ``dirty``: set when a failed rollback left the model in an unknown state;
    * ``model``: a weak reference; call it to get the model (None or another object for a
      copy, see :func:`tracker_of`);
    * gradient counters, updated from autograd threads under a lock:
      :attr:`hook_events` (tensor-hook calls: the number a commit records) and
      :attr:`accumulate_events` (post-accumulate calls, kept in memory for diagnostics).

    Create with :func:`track`; never construct directly.
    """

    branch: str | None
    dirty: bool
    needs_sync: bool
    model: _ModelRef

    def __init__(
        self,
        store: Store | None,
        branch: str | None,
        head: str | None,
        committed: Mapping[str, tuple[WeightRecord, str]],
        model: _ModelRef,
    ) -> None:
        super().__init__()  # the counters and their lock
        self._store = store
        self.branch = branch
        self._state = CommittedState(head, MappingProxyType(dict(committed)))
        self.dirty = False
        self.needs_sync = False
        """Set when re-syncing the gradient hooks failed after a commit; the next edit
        re-syncs them first."""
        self.model = model
        self._sync_lock = threading.Lock()  # the hook tables (forward may run in threads)
        # id(param) -> weak reference to the hooked param
        self._params: dict[int, weakref.ref[torch.Tensor]] = {}
        # id(param) -> where its hooks live; shared with the model's finalizer, which holds
        # these dicts strongly (cyclic GC clears the handles' weak references first).
        self._entries: _Entries = {}
        # (param, requires_grad) of every parameter at the last sync, held weakly.
        self._seen: list[tuple[weakref.ref[torch.Tensor], bool]] = []
        self._finalizer: weakref.finalize[Any, Any] | None = None
        self._prehook: RemovableHandle | None = None
        _install_fork_hook()
        _LIVE.add(self)

    def _after_fork(self) -> None:
        if self._sync_lock.locked():
            self.needs_sync = True
            self._seen = []
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()

    def __reduce__(self) -> tuple[Any, ...]:
        # copy.copy, copy.deepcopy and pickle all come here: a copy keeps branch, head,
        # committed and dirty, but holds no store, no model and no hooks (see tracker_of).
        return (_unpickle, (self.branch, self.head, dict(self.committed), self.dirty))

    def __repr__(self) -> str:
        return f"Tracker(branch={self.branch!r}, head={self.head!r}, dirty={self.dirty})"

    @property
    def state(self) -> CommittedState:
        """The committed state (head, records and model index), one immutable object:
        a commit replaces it in a single assignment, so readers never see a head with
        another commit's records."""
        return self._state

    @property
    def head(self) -> str | None:
        """The branch's commit the model last matched (None while the branch is unborn)."""
        return self._state.head

    @property
    def committed(self) -> Mapping[str, tuple[WeightRecord, str]]:
        """``{name: (record, record object id)}`` as of :attr:`head` (read-only)."""
        return self._state.committed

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
    def hook_events(self) -> int:
        """What a commit records as ``hook_events``: :attr:`tensor_hook_events`."""
        return self.tensor_hook_events

    @property
    def hooked(self) -> int:
        """How many live parameters carry this tracker's hooks."""
        with self._sync_lock:
            return sum(1 for ref in self._params.values() if ref() is not None)

    # ---- hooks

    def sync_hooks(self, model: nn.Module, *, prune: bool = True) -> None:
        """Hook every ``nn.Parameter`` of ``model`` that requires grad and has no hooks
        yet, and (``prune``) unhook parameters no longer in ``model``. Idempotent; called by
        :func:`track` and :meth:`mark_committed`, and with ``prune=False`` before a forward
        of the tracked root module whose parameters changed.

        Plain tensors standing in a parameter slot are never hooked: they are the caller's
        tensors swapped in by ``torch.func.functional_call`` for one call (which is also why
        the forward path never prunes: the model's own parameters come back after it)."""
        model = self._require(model)
        with self._sync_lock:
            params = list(model.parameters())
            live: dict[int, nn.Parameter] = {
                id(p): p for p in params if isinstance(p, nn.Parameter)
            }
            for pid in list(self._entries):
                ref_p = self._params[pid]()
                if ref_p is None or (prune and live.get(pid) is not ref_p):
                    _remove_entries({pid: self._entries.pop(pid)})
                    del self._params[pid]
            me: weakref.ref[_GradCounts] = weakref.ref(self)
            for pid, p in live.items():
                if not p.requires_grad:
                    continue
                if pid in self._entries:
                    if self._params[pid]() is p:
                        continue
                    # A dead parameter's id reused by a new one: its old hooks are gone.
                    _remove_entries({pid: self._entries.pop(pid)})
                handles = _install(p, me)
                self._entries[pid] = _hook_entries(p, handles)
                self._params[pid] = weakref.ref(p)
            self._seen = [(weakref.ref(p), p.requires_grad) for p in params]
            self.needs_sync = False

    def _changed(self, model: nn.Module) -> bool:
        """Whether ``model``'s parameters (objects, order, ``requires_grad``) differ from
        the last sync (one pass over the parameters, no allocation per unchanged one)."""
        seen = self._seen
        i = -1
        for i, p in enumerate(model.parameters()):
            if i >= len(seen):
                return True
            ref, rg = seen[i]
            if ref() is not p or p.requires_grad != rg:
                return True
        return i + 1 != len(seen)

    def _covers(self, mod_ids: set[int], param_ids: set[int]) -> nn.Module | None:
        """Return this tracker's root module if its model overlaps ``mod_ids`` or any of its
        parameters (hooked, seen, or frozen) overlap ``param_ids``, else None."""
        root = self.model()
        if root is None:
            return None
        if id(root) in mod_ids:
            return root
        if any(id(m) in mod_ids for m in root.modules()):
            return root
        with self._sync_lock:
            if any(pid in self._params for pid in param_ids):
                return root
            if any((p := ref()) is not None and id(p) in param_ids for ref, _ in self._seen):
                return root
        if any(id(p) in param_ids for p in root.parameters()):
            return root
        return None

    def _detach_for_swap(self) -> None:
        """Temporarily drop parameter hooks and weakrefs before ``torch.utils.swap_tensors``
        (which refuses parameters with live weakrefs and swaps in a fresh C++ TensorImpl
        whose AutogradMeta has no registered hook dict). Resetting empty hook dicts to None
        ensures :meth:`sync_hooks` re-registers C++ autograd hooks on the swapped TensorImpl."""
        with self._sync_lock:
            live_params = [p for ref in self._params.values() if (p := ref()) is not None]
            _remove_entries(self._entries)
            for p in live_params:
                if getattr(p, "_backward_hooks", None) == {}:
                    p._backward_hooks = None
                if getattr(p, "_post_accumulate_grad_hooks", None) == {}:
                    p._post_accumulate_grad_hooks = None  # type: ignore[assignment]
            self._params.clear()
            self._seen = []
        root = self.model()
        if root is not None:
            for mod in root.modules():
                recs = mod.__dict__.get(_RECORDS)
                if recs:
                    for rec in recs.values():
                        base = rec._baseline
                        if base is not None and base.ref is not None:
                            object.__setattr__(base, "ref", None)
        for rec, _ in self._state.committed.values():
            base = rec._baseline
            if base is not None and base.ref is not None:
                object.__setattr__(base, "ref", None)
        if self._state.index is not None:
            for mod_fp in self._state.index.modules:
                for rec in mod_fp.recs:
                    base = rec._baseline
                    if base is not None and base.ref is not None:
                        object.__setattr__(base, "ref", None)

    def _remove_hooks(self) -> None:
        with self._sync_lock:
            _remove_entries(self._entries)
            self._params.clear()
            self._seen = []
            if self._prehook is not None:
                self._prehook.remove()
                self._prehook = None
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None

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

    def mark_committed(
        self,
        model: nn.Module,
        head: str | None,
        committed: Mapping[str, tuple[WeightRecord, str]],
        *,
        index: ModelIndex | None = None,
        sync: bool = True,
    ) -> None:
        """Record a successful commit.

        First, in one assignment, the new :class:`CommittedState` (``head``, ``committed``
        and the model ``index`` the next commit compares against); ``dirty`` is cleared.
        Then the gradient counters are reset and (``sync``) the hooks re-synced for
        parameters added since. Those two steps come after the commit is recorded: if one
        fails, :attr:`needs_sync` is set (the next edit re-syncs first) and the error
        propagates, but the new state stays.
        """
        model = self._require(model)
        frozen = (
            committed
            if isinstance(committed, MappingProxyType)
            else MappingProxyType(dict(committed))
        )
        self._state = CommittedState(head, frozen, index)
        try:
            self.dirty = False
            self.reset_gradient_counters()
            if sync:
                self.sync_hooks(model)
        except BaseException:
            self.needs_sync = True
            raise
        self.needs_sync = False


class _SyncHook:
    """The root module's forward pre-hook: re-syncs the tracker's parameter hooks when the
    parameters changed since the last sync (a re-declared weight, a ``requires_grad``
    toggle), so a forward-then-backward is hooked. Holds the tracker weakly; a copied or
    pickled model gets an inert one."""

    def __init__(self, tracker: weakref.ref[Tracker] | None) -> None:
        self._tracker = tracker

    def __call__(self, module: nn.Module, _args: object) -> None:
        # No autograd graph without grad mode: nothing to hook for, so inference pays nothing.
        if not torch.is_grad_enabled() or self._tracker is None or torch.compiler.is_compiling():
            return
        t = self._tracker()
        if t is not None and t.model() is module and (t.needs_sync or t._changed(module)):
            t.sync_hooks(module, prune=False)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_SyncHook, (None,))


def _install(p: nn.Parameter, tracker: weakref.ref[_GradCounts]) -> list[RemovableHandle]:
    """Hook ``p`` for ``tracker`` (post-accumulate hook, then tensor hook); the hooks hold
    the counters weakly (they never keep the model or tracker alive) and never change the
    gradient. ``tracker`` is a :class:`Tracker` or a bare :class:`_GradCounts`."""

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


def _hook_entries(p: nn.Parameter, handles: list[RemovableHandle]) -> list[tuple[_HookDict, int]]:
    """``[(hook dict, hook id)]`` for the handles :func:`_install` returned.

    The only place arah reads torch's private hook storage (``_post_accumulate_grad_hooks``
    and ``_backward_hooks``): torch has no public way to remove a hook once the handle's
    weak reference is gone, which the cyclic GC does before any finalizer runs. A change in
    torch raises here, at tracking time, never silently."""
    dicts: tuple[object, object]
    try:
        dicts = (p._post_accumulate_grad_hooks, p._backward_hooks)
    except AttributeError:
        dicts = (None, None)
    out: list[tuple[_HookDict, int]] = []
    for d, h in zip(dicts, handles, strict=True):
        if not isinstance(d, dict) or h.id not in d:
            raise TransactionError(
                f"torch {torch.__version__} no longer stores tensor hooks where arah removes "
                "them from (Tensor._post_accumulate_grad_hooks / _backward_hooks)",
                code="edit.error",
                hint="use a torch version arah supports, or report this to arah",
            )
        out.append((d, h.id))
    return out


def _remove_entries(entries: _Entries) -> None:
    """Pop every listed hook from torch's hook dicts (the model's finalizer, and
    untrack/sync). Holds no model and no parameter."""
    for lst in entries.values():
        for d, hid in lst:
            d.pop(hid, None)
    entries.clear()


def _unpickle(
    branch: str | None,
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
    present = _present_grads(model)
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
        where = f"detached at commit {old.head}" if old.branch is None else f"branch {old.branch!r}"
        raise TransactionError(
            f"{type(model).__name__} is already tracked ({where}) of {old._store!r}",
            code="edit.tracked",
            hint="arah.untrack(model) first",
        )
    head = store.branches().get(branch)
    committed: dict[str, tuple[WeightRecord, str]] = {}
    if head is not None:
        committed = _check_head(store, model, head)
    t = Tracker(store, branch, head, committed, weakref.ref(model))
    # When the model is collected (cyclic GC included), pop every parameter hook: the
    # finalizer holds torch's hook dicts and ids, never the model or a parameter.
    t._finalizer = weakref.finalize(model, _remove_entries, t._entries)
    t._finalizer.atexit = False
    t.sync_hooks(model)
    t._prehook = model.register_forward_pre_hook(_SyncHook(weakref.ref(t)))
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


def _attach_tracker(
    model: nn.Module,
    store: Store,
    *,
    branch: str | None,
    head: str | None,
    committed: Mapping[str, tuple[WeightRecord, str]],
    index: ModelIndex | None = None,
) -> Tracker:
    """Attach or update ``model``'s tracker after :func:`~arah.history.checkout.checkout` or
    :func:`~arah.history.checkout.switch` (``branch=None`` for detached HEAD)."""
    model = _unwrap(model)
    if branch is not None:
        check_branch(branch)
    old = model.__dict__.get(_TRACKER)
    if isinstance(old, Tracker) and old.model() is model:
        if old._store is None or not _same_store(old._store, store):
            raise TransactionError(
                f"{type(model).__name__} is already tracked on another store ({old._store!r})",
                code="edit.tracked",
                hint="arah.untrack(model) first",
            )
        old.branch = branch
        old.mark_committed(model, head, committed, index=index, sync=True)
        return old
    t = Tracker(store, branch, head, committed, weakref.ref(model))
    t._finalizer = weakref.finalize(model, _remove_entries, t._entries)
    t._finalizer.atexit = False
    t._prehook = model.register_forward_pre_hook(_SyncHook(weakref.ref(t)))
    object.__setattr__(model, _TRACKER, t)
    t.mark_committed(model, head, committed, index=index, sync=True)
    return t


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
