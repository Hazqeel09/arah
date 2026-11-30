"""Tracking a model against a store branch, and the measured three-valued gradient label."""

from __future__ import annotations

import copy
import gc
import pickle
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.func import functional_call
from torch.func import grad as func_grad

import arah
from arah import _io, author, weight
from arah.claims import exact
from arah.edit import tracking
from arah.edit.tracking import (
    Tracker,
    assert_matches_committed,
    gradient_info,
    live_state,
    live_tree_entries,
    record_oid,
    track,
    tracker_of,
    untrack,
)
from arah.errors import TransactionError
from arah.recipe import eye, full, zeros
from arah.store import (
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    Store,
    build_trees,
)
from arah.store.objects import GRAD_PRESENT_MAX

# --------------------------------------------------------------------------- helpers


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a", claims=[exact("is I")])
        self.b = weight(zeros([3]), why="no offset", author="a")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b


class Frozen(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a", requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w


def new_store(tmp_path: Path, **kw: object) -> Store:
    project = tmp_path / "proj"
    project.mkdir()
    return Store.init(project, **kw)  # type: ignore[arg-type]


def commit_model(store: Store, model: nn.Module, branch: str = "main") -> str:
    """Write the model's live state as a commit on ``branch`` (what Task 7's edit will do)."""
    entries = live_tree_entries(store, model)
    for name, rec in live_state(model).items():
        pin = rec.value_digest if (rec.origin != "authored" or store.pin == "all") else None
        oid = store.put_json(RecordObject(rec.to_json(), pin))
        assert oid == entries[name].record
    root, trees = build_trees(entries)
    for t in trees:
        store.put_json(t)
    c = Commit(
        (),
        root,
        "tests:Net",
        "root",
        None,
        "a",
        1_700_000_000_000_000_000,
        _io.environment(),
        store.genesis,
        GradientInfo("unknown", 0, (), 0, None, True),
        Harness(),
        CheckResults(True, "full", (), (), "record"),
        (),  # nothing changed: a commit with no tensor changes lists no changes parts
        (),
        {},
    )
    oid = store.put_json(c)
    store.update_ref(branch, oid, expected=None, author="a", message="root")
    return oid


def hook_counts(p: torch.Tensor) -> tuple[int, int]:
    """(post-accumulate hooks, tensor hooks) currently registered on ``p``."""
    acc = p._post_accumulate_grad_hooks
    tensor = p._backward_hooks
    return (len(acc) if acc else 0, len(tensor) if tensor else 0)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return new_store(tmp_path)


X = torch.ones(2, 3)


# --------------------------------------------------------------------------- the label


def test_backward_marks_detected(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m(X).sum().backward()
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 2  # the unit: one per parameter per gradient computation
    assert g.grad_present == ("b", "w")
    assert g.grad_present_total == 2
    assert g.tracked is True
    assert t.accumulate_events == 2
    assert t.tensor_hook_events == 2
    # A declared note never hides evidence.
    g2 = gradient_info(t, m, declared_note="fine-tuned on purpose")
    assert g2.label == "detected"
    assert g2.declared_note == "fine-tuned on purpose"


def test_no_backward_is_unknown_never_clean(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m(X)  # a forward pass alone is no gradient activity
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "unknown"
    assert g.label not in ("none", "clean")
    assert (g.hook_events, g.grad_present, g.grad_present_total) == (0, (), 0)
    assert g.tracked is True


def test_declared_needs_note(store: Store) -> None:
    m = Net()
    t = track(m, store)
    assert gradient_info(t, m, declared_note=None).label == "unknown"
    g = gradient_info(t, m, declared_note="LoRA warm start, then hand-edited")
    assert g.label == "declared"
    assert g.declared_note == "LoRA warm start, then hand-edited"
    with pytest.raises(TransactionError) as ei:
        gradient_info(t, m, declared_note="")
    assert ei.value.code == "edit.invalid"
    with pytest.raises(TransactionError):
        gradient_info(t, m, declared_note=3)  # type: ignore[arg-type]


def test_autograd_grad_detected_by_tensor_hook_only(store: Store) -> None:
    """``torch.autograd.grad`` accumulates nothing, so post-accumulate hooks stay silent and
    no ``.grad`` appears: only the tensor hook (``register_hook``) sees it."""
    m = Net()
    t = track(m, store)
    torch.autograd.grad(m(X).sum(), [m.w])
    assert t.accumulate_events == 0
    assert t.tensor_hook_events == 1
    assert m.w.grad is None
    assert m.b.grad is None
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 1
    assert g.grad_present_total == 0


def test_backward_with_inputs_detected(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m(X).sum().backward(inputs=[m.b])
    assert (t.accumulate_events, t.tensor_hook_events) == (1, 1)
    assert gradient_info(t, m, declared_note=None).grad_present == ("b",)


def test_manual_grad_assignment_detected(store: Store) -> None:
    """No hook fires for ``p.grad = ...``; the ``.grad``-presence check catches it."""
    m = Net()
    t = track(m, store)
    m.w.grad = torch.zeros(3, 3)
    assert t.hook_events == 0
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 0
    assert g.grad_present == ("w",)


def test_grad_on_frozen_parameter_detected(store: Store) -> None:
    """A parameter without requires_grad gets no hooks, but a ``.grad`` on it still counts."""
    m = Frozen()
    t = track(m, store)
    assert hook_counts(m.w) == (0, 0)
    g0 = gradient_info(t, m, declared_note=None)
    assert g0.label == "unknown"
    assert g0.tracked is False
    m.w.grad = torch.zeros(3, 3)
    assert gradient_info(t, m, declared_note=None).label == "detected"


def test_functional_call_yields_unknown(store: Store) -> None:
    """Documented limit: ``torch.func.functional_call`` on copies of the parameters, and
    ``torch.func.grad`` even on the model's own parameters, bypass the module's parameters.
    No hook fires and no ``.grad`` appears, so the label is ``unknown`` (never clean) unless
    the editor declares it."""
    m = Net()
    t = track(m, store)
    copies = {k: v.detach().clone().requires_grad_() for k, v in m.named_parameters()}
    functional_call(m, copies, (X,)).sum().backward()
    # The forward pre-hook saw the swapped-in copies: it hooks none of them and keeps
    # the model's own parameters hooked.
    assert all(hook_counts(c) == (0, 0) for c in copies.values())
    assert all(hook_counts(p) == (1, 1) for p in m.parameters())
    assert copies["w"].grad is not None  # gradients did happen, outside the model
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "unknown"
    assert (g.hook_events, g.grad_present_total) == (0, 0)

    grads = func_grad(lambda ps: functional_call(m, ps, (X,)).sum())(dict(m.named_parameters()))
    assert set(grads) == {"w", "b"}
    assert gradient_info(t, m, declared_note=None).label == "unknown"
    assert gradient_info(t, m, declared_note="used torch.func.grad").label == "declared"


def test_functional_call_on_own_parameters_detected(store: Store) -> None:
    """``functional_call`` with the model's own parameter objects runs ordinary autograd on
    them, so it is detected."""
    m = Net()
    t = track(m, store)
    functional_call(m, dict(m.named_parameters()), (X,)).sum().backward()
    assert gradient_info(t, m, declared_note=None).label == "detected"


def test_stale_grad_marks_detected_until_cleared(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m(X).sum().backward()
    t.reset_gradient_counters()  # what a successful commit does
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 0
    assert g.grad_present == ("b", "w")
    # arah never clears .grad; the user does.
    assert m.w.grad is not None
    assert "zero_grad(set_to_none=True)" in tracking.STALE_GRAD_HINT
    m.zero_grad()  # set_to_none=True is torch's default
    assert gradient_info(t, m, declared_note=None).label == "unknown"


def test_counters_reset_only_by_commit(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m(X).sum().backward()
    m.zero_grad()
    gradient_info(t, m, declared_note=None)
    gradient_info(t, m, declared_note=None)
    assert t.hook_events == 2  # reading the label resets nothing
    t.mark_committed(m, "a" * 64, t.committed)
    assert t.hook_events == 0
    assert t.head == "a" * 64
    assert t.dirty is False


def test_grad_present_capped(store: Store) -> None:
    class Many(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            for i in range(GRAD_PRESENT_MAX + 8):
                setattr(self, f"p{i:02d}", weight(zeros([1]), why="slot", author="a"))

    m = Many()
    t = track(m, store)
    for p in m.parameters():
        p.grad = torch.zeros(1)
    g = gradient_info(t, m, declared_note=None)
    assert g.grad_present_total == GRAD_PRESENT_MAX + 8
    assert len(g.grad_present) == GRAD_PRESENT_MAX
    assert list(g.grad_present) == sorted(g.grad_present)
    assert GradientInfo.from_json(g.to_json()) == g


def test_tied_parameter_counted_once(store: Store) -> None:
    class Tied(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Module()
            self.c = nn.Module()
            self.a.w = nn.Parameter(torch.ones(2))
            self.c.w = self.a.w

    m = Tied()
    author(m, "a.w", weight(full(1.0, [2]), why="ones", author="a"))
    t = track(m, store)
    assert hook_counts(m.a.w) == (1, 1)
    (m.a.w * 2).sum().backward()
    g = gradient_info(t, m, declared_note=None)
    assert g.grad_present == ("a.w",)
    assert g.hook_events == 1


# --------------------------------------------------------------------------- hooks


def test_untrack_removes_hooks(store: Store) -> None:
    m = Net()
    track(m, store)
    for p in m.parameters():
        assert hook_counts(p) == (1, 1)
    untrack(m)
    for p in m.parameters():
        assert not p._post_accumulate_grad_hooks
        assert not p._backward_hooks
    assert "_arah_tracker" not in m.__dict__
    with pytest.raises(TransactionError) as ei:
        tracker_of(m)
    assert ei.value.code == "edit.untracked"
    with pytest.raises(TransactionError):
        untrack(m)  # nothing to untrack


def test_hooks_survive_author_in_place(store: Store) -> None:
    m = Net()
    t = track(m, store)
    w = m.w
    author(m, "w", weight(full(2.0, [3, 3]), why="twos", author="a"))
    assert m.w is w
    assert hook_counts(w) == (1, 1)
    m(X).sum().backward()
    assert t.accumulate_events == 2


def test_hooks_resynced_for_new_parameters(store: Store) -> None:
    m = Net()
    t = track(m, store)
    old = m.w
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")  # a new Parameter object
    assert hook_counts(m.w) == (0, 0)
    t.sync_hooks(m)
    assert hook_counts(m.w) == (1, 1)
    assert hook_counts(old) == (0, 0)  # the dropped parameter keeps nothing
    m(X).sum().backward()
    assert t.accumulate_events == 2
    # mark_committed re-syncs too.
    m.extra = weight(zeros([1]), why="slot", author="a")
    t.mark_committed(m, None, {})
    assert hook_counts(m.extra) == (1, 1)
    # Syncing is idempotent: never a second hook on one parameter.
    t.sync_hooks(m)
    assert all(hook_counts(p) == (1, 1) for p in m.parameters())


def test_hooks_hold_tracker_weakly_and_gc_leaves_nothing(store: Store) -> None:
    m = Net()
    t = track(m, store)
    params = list(m.parameters())  # outlive the model, as an optimizer would keep them
    t_ref = weakref.ref(t)
    m_ref = weakref.ref(m)
    del m, t
    gc.collect()
    assert m_ref() is None
    assert t_ref() is None
    for p in params:
        assert not p._post_accumulate_grad_hooks
        assert not p._backward_hooks


def test_cyclic_gc_leaves_no_hooks(store: Store) -> None:
    """A model in a reference cycle is collected by the cyclic GC, which clears the
    handles' weak references first; the finalizer still removes every hook."""
    m = Net()
    m.selfref = [m]  # a cycle, as a parent back-reference or a bound method makes
    track(m, store)
    params = list(m.parameters())
    assert all(hook_counts(p) == (1, 1) for p in params)
    m_ref = weakref.ref(m)
    del m
    gc.collect()
    assert m_ref() is None
    for p in params:
        assert hook_counts(p) == (0, 0)


def test_untrack_in_cycle(store: Store) -> None:
    m = Net()
    m.selfref = [m]
    pre = len(m._forward_pre_hooks)
    track(m, store)
    assert len(m._forward_pre_hooks) == pre + 1
    params = list(m.parameters())
    untrack(m)
    assert len(m._forward_pre_hooks) == pre
    assert all(hook_counts(p) == (0, 0) for p in params)
    t = track(m, store)  # tracking again works and hooks once
    assert all(hook_counts(p) == (1, 1) for p in params)
    del m, t
    gc.collect()
    assert all(hook_counts(p) == (0, 0) for p in params)


def test_hook_storage_is_torchs() -> None:
    """arah removes hooks through torch's private per-tensor hook dicts (no public API
    gives them). This fails loudly if torch renames or restructures them."""
    p = nn.Parameter(torch.ones(2))
    handles = tracking._install(p, weakref.ref(Tracker(None, "main", None, {}, lambda: None)))
    entries = tracking._hook_entries(p, handles)
    assert entries[0][0] is p._post_accumulate_grad_hooks
    assert entries[1][0] is p._backward_hooks
    assert all(hid in d for d, hid in entries)
    with pytest.raises(TransactionError) as ei:
        tracking._hook_entries(object(), handles)  # type: ignore[arg-type]
    assert "hook" in str(ei.value)
    with pytest.raises(TransactionError):
        tracking._hook_entries(nn.Parameter(torch.ones(2)), handles)  # ids not there


def _train_step(m: nn.Module) -> None:
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    m(X).sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_redeclared_weight_then_training_detected(store: Store) -> None:
    """A weight re-declared after tracking (a new Parameter object, as inside an edit
    body) is hooked by the forward pre-hook before the forward that trains it."""
    m = Net()
    t = track(m, store)
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    _train_step(m)
    assert m.w.grad is None
    assert hook_counts(m.w) == (1, 1)
    assert t.tensor_hook_events == 2  # w (hooked by the pre-hook) and b
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 2


def test_requires_grad_toggle_then_training_detected(store: Store) -> None:
    m = Frozen()
    t = track(m, store)
    m.w.requires_grad_(True)
    _train_step(m)
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 1


def test_backward_without_forward_after_redeclare_undetected(store: Store) -> None:
    """Documented limit: a parameter added since the last sync and used without a forward
    through the tracked root (a direct functional use) has no hooks yet; once its .grad is
    cleared the label is unknown."""
    m = Net()
    t = track(m, store)
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    (m.w * 2).sum().backward()
    m.w.grad = None
    assert gradient_info(t, m, declared_note=None).label == "unknown"


def test_forward_presync_cheap_and_idempotent(store: Store) -> None:
    m = Net()
    t = track(m, store)
    calls: list[int] = []
    real = t.sync_hooks

    def counting(model: nn.Module, *, prune: bool = True) -> None:
        calls.append(1)
        real(model, prune=prune)

    t.sync_hooks = counting  # type: ignore[method-assign]
    m(X)
    m(X)
    assert calls == []  # nothing changed: no re-sync
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    m(X)
    m(X)
    assert calls == [1]
    m.b.requires_grad_(False)
    m(X)
    assert calls == [1, 1]


def test_copied_forward_prehook_is_inert(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m2 = copy.deepcopy(m)
    m2.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    m2(X).sum().backward()  # the copy's pre-hook neither hooks nor counts for m
    assert hook_counts(m2.w) == (0, 0)
    assert t.hook_events == 0
    m3 = pickle.loads(pickle.dumps(m))
    m3(X).sum().backward()
    assert t.hook_events == 0


def test_hooks_do_not_keep_model_alive(store: Store) -> None:
    m = Net()
    track(m, store)
    m_ref = weakref.ref(m)
    del m
    gc.collect()
    assert m_ref() is None


def test_no_global_side_effects(store: Store) -> None:
    import torch.nn.modules.module as M

    names = [n for n in dir(M) if n.startswith("_global_") and n.endswith("_hooks")]
    assert names
    before = {n: dict(getattr(M, n)) for n in names}
    m = Net()
    t = track(m, store)
    m(X).sum().backward()
    gradient_info(t, m, declared_note=None)
    untrack(m)
    assert {n: dict(getattr(M, n)) for n in names} == before


def test_import_has_no_global_side_effects() -> None:
    code = (
        "import torch.nn.modules.module as M\n"
        "names = [n for n in dir(M) if n.startswith('_global_') and n.endswith('_hooks')]\n"
        "before = {n: len(getattr(M, n)) for n in names}\n"
        "import arah.edit.tracking\n"
        "after = {n: len(getattr(M, n)) for n in names}\n"
        "assert names and before == after, (before, after)\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("ok")


# --------------------------------------------------------------------------- copies


def test_deepcopy_untracked(store: Store) -> None:
    m = Net()
    t = track(m, store)
    m2 = copy.deepcopy(m)
    t2 = m2.__dict__["_arah_tracker"]
    assert isinstance(t2, Tracker)
    assert t2 is not t
    assert t2.model() is not m2
    for p in m2.parameters():
        assert hook_counts(p) == (0, 0)  # torch does not copy tensor hooks
    with pytest.raises(TransactionError) as ei:
        tracker_of(m2)
    assert ei.value.code == "edit.untracked"
    assert ei.value.hint == "call arah.track on the copy"
    with pytest.raises(TransactionError) as ei:
        gradient_info(t2, m2, declared_note=None)
    assert ei.value.code == "edit.untracked"
    with pytest.raises(TransactionError) as ei:
        _ = t2.store
    assert ei.value.code == "edit.untracked"
    # Gradients on the copy never count on the original.
    m2(X).sum().backward()
    assert t.hook_events == 0
    # The original is untouched, and the copy can be tracked anew.
    assert tracker_of(m) is t
    t3 = track(m2, store)
    assert tracker_of(m2) is t3
    assert t3.model() is m2
    m2.zero_grad()
    m2(X).sum().backward()
    assert t3.hook_events == 2
    assert t.hook_events == 0


def test_shallow_copy_untracked(store: Store) -> None:
    m = Net()
    track(m, store)
    m2 = copy.copy(m)
    with pytest.raises(TransactionError) as ei:
        tracker_of(m2)
    assert ei.value.code == "edit.untracked"


def test_pickle_untracked(store: Store) -> None:
    m = Net()
    track(m, store)
    m2 = pickle.loads(pickle.dumps(m))
    t2 = m2.__dict__["_arah_tracker"]
    assert t2.model() is None
    with pytest.raises(TransactionError) as ei:
        tracker_of(m2)
    assert ei.value.code == "edit.untracked"


def test_wrong_model_untracked(store: Store) -> None:
    m, other = Net(), Net()
    t = track(m, store)
    with pytest.raises(TransactionError) as ei:
        gradient_info(t, other, declared_note=None)
    assert ei.value.code == "edit.untracked"


# --------------------------------------------------------------------------- track


def test_track_unborn_branch(store: Store) -> None:
    m = Net()
    t = track(m, store)
    assert t.branch == "main"
    assert t.head is None
    assert t.committed == {}
    assert t.dirty is False
    assert t.store is store
    assert tracker_of(m) is t
    assert "_arah_tracker" not in m.state_dict()
    assert all("_arah_tracker" not in k for k in m.state_dict())


def test_track_existing_branch(store: Store) -> None:
    m = Net()
    head = commit_model(store, m)
    m2 = Net()
    t = track(m2, store)
    assert t.head == head
    assert set(t.committed) == {"w", "b"}
    rec, oid = t.committed["w"]
    assert rec == m2._arah_records["w"]
    assert oid == record_oid(store, rec)
    assert_matches_committed(t, m2)


def test_track_refuses_divergent_model(store: Store) -> None:
    commit_model(store, Net())
    m = Net()
    author(m, "w", weight(full(2.0, [3, 3]), why="twos", author="a"))
    with pytest.raises(TransactionError) as ei:
        track(m, store)
    e = ei.value
    assert e.code == "edit.out_of_band"
    assert e.hint == "arah.checkout(model, branch) to load it, or track a new branch"
    assert "'w'" in str(e)
    assert "_arah_tracker" not in m.__dict__
    assert all(not p._post_accumulate_grad_hooks for p in m.parameters())
    # A new branch is fine.
    assert track(m, store, branch="other").head is None


def test_track_refuses_value_drift(store: Store) -> None:
    commit_model(store, Net())
    m = Net()
    with torch.no_grad():
        m.b.data += 1  # the record is unchanged; the value is not
    with pytest.raises(TransactionError) as ei:
        track(m, store)
    assert ei.value.code == "edit.out_of_band"
    assert "'b'" in str(ei.value)


def test_track_refuses_missing_and_extra_names(store: Store) -> None:
    commit_model(store, Net())
    m = Net()
    del m.b
    with pytest.raises(TransactionError) as ei:
        track(m, store)
    assert "'b'" in str(ei.value)
    m2 = Net()
    m2.extra = weight(zeros([1]), why="slot", author="a")
    with pytest.raises(TransactionError) as ei:
        track(m2, store)
    assert "'extra'" in str(ei.value)


def test_track_refuses_requires_grad_change(store: Store) -> None:
    commit_model(store, Net())
    m = Net()
    m.w.requires_grad_(False)
    with pytest.raises(TransactionError) as ei:
        track(m, store)
    assert ei.value.code == "edit.out_of_band"
    assert "'w'" in str(ei.value)


def test_track_twice(store: Store, tmp_path: Path) -> None:
    m = Net()
    t = track(m, store)
    assert track(m, store) is t  # same store and branch: the same tracker
    assert all(hook_counts(p) == (1, 1) for p in m.parameters())
    with pytest.raises(TransactionError) as ei:
        track(m, store, branch="other")
    assert ei.value.code == "edit.tracked"
    other_project = tmp_path / "other"
    other_project.mkdir()
    with pytest.raises(TransactionError) as ei:
        track(m, Store.init(other_project))
    assert ei.value.code == "edit.tracked"
    assert tracker_of(m) is t


def test_track_validates_arguments(store: Store) -> None:
    with pytest.raises(TransactionError):
        track(Net(), "not a store")  # type: ignore[arg-type]
    with pytest.raises(arah.errors.StoreError) as ei:
        track(Net(), store, branch="bad..name")
    assert ei.value.code == "store.invalid_name"
    with pytest.raises(arah.errors.AuthoringError):
        track("not a model", store)  # type: ignore[arg-type]


def test_track_unwraps_compiled(store: Store) -> None:
    m = Net()
    cm = torch.compile(m)
    t = track(cm, store)
    assert t.model() is m
    assert tracker_of(cm) is t
    assert tracker_of(m) is t


# --------------------------------------------------------------------------- committed state


def test_live_state_equals_records(store: Store) -> None:
    m = Net()
    assert live_state(m) == arah.records(m)


def test_assert_matches_committed(store: Store) -> None:
    commit_model(store, Net())
    m = Net()
    t = track(m, store)
    assert_matches_committed(t, m)
    author(m, "b", weight(full(1.0, [3]), why="ones", author="a"))
    with pytest.raises(TransactionError) as ei:
        assert_matches_committed(t, m)
    assert ei.value.code == "edit.out_of_band"
    assert "'b'" in str(ei.value)
    assert "'w'" not in str(ei.value)


def test_record_oid_pins(tmp_path: Path) -> None:
    s = new_store(tmp_path, pin="all")
    m = Net()
    rec = m._arah_records["w"]
    assert record_oid(s, rec) == RecordObject(rec.to_json(), rec.value_digest).oid
    s.close()


# --------------------------------------------------------------------------- threads


def _concurrent_backward(model: Net, device: str, threads: int, steps: int) -> None:
    x = X.to(device)
    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            if device == "cuda":
                torch.cuda.set_device(0)  # a CUDA context for this thread's forward
            barrier.wait()
            for _ in range(steps):
                model(x).sum().backward()
                torch.autograd.grad(model(x).sum(), [model.w])
        except BaseException as e:  # reported below
            errors.append(e)

    ts = [threading.Thread(target=work) for _ in range(threads)]
    for th in ts:
        th.start()
    for th in ts:
        th.join()
    assert not errors, errors


def test_counters_thread_safe_cpu(store: Store) -> None:
    m = Net()
    t = track(m, store)
    _concurrent_backward(m, "cpu", threads=8, steps=50)
    n = 8 * 50
    assert t.accumulate_events == 2 * n
    assert t.tensor_hook_events == 2 * n + n
    assert gradient_info(t, m, declared_note=None).hook_events == 3 * n


@pytest.mark.cuda
def test_counters_thread_safe_cuda(store: Store) -> None:
    """Exact counts with hooks on CUDA's autograd device thread. Under the GIL this test
    does not catch a removed lock; test_counters_thread_safe_cpu is the one that guards it
    (mutation-checked: a non-atomic increment fails there)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m = Net().cuda()
    t = track(m, store)
    _concurrent_backward(m, "cuda", threads=8, steps=50)
    torch.cuda.synchronize()
    n = 8 * 50
    assert t.accumulate_events == 2 * n
    assert t.tensor_hook_events == 3 * n
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 3 * n
    assert g.grad_present == ("b", "w")


@pytest.mark.cuda
def test_hooks_fire_on_cuda_autograd_thread(store: Store) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m = Net().cuda()
    t = track(m, store)
    seen: list[int] = []
    m.w.register_post_accumulate_grad_hook(lambda _p: seen.append(threading.get_ident()))
    m(X.cuda()).sum().backward()
    assert seen
    assert seen[0] != threading.get_ident()
    assert t.accumulate_events == 2
    m.w.grad = None
    m.b.grad = None


def test_swap_on_conversion_refuses_tracked_params(store: Store) -> None:
    """Documented torch interplay: with swap_module_params_on_conversion, torch refuses
    ``.to()`` on tracked parameters (they carry hooks and weak references); untrack,
    convert, track again. The default ``.to()`` converts in place and keeps the hooks."""
    m = nn.Linear(3, 2)
    track(m, store)
    m.to(torch.float32)
    assert all(hook_counts(p) == (1, 1) for p in m.parameters())
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        with pytest.raises(RuntimeError, match="swap"):
            m.to(torch.float64)
        untrack(m)
        gc.collect()
        m.to(torch.float64)
        assert m.weight.dtype == torch.float64
    finally:
        torch.__future__.set_swap_module_params_on_conversion(False)


def test_no_grad_forward_skips_sync(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inference under no_grad pays nothing: the pre-hook returns before comparing the
    parameters. A grad-enabled forward still re-syncs."""
    m = Net()
    t = track(m, store)
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    calls: list[int] = []
    real = Tracker._changed

    def counting(self: Tracker, model: nn.Module) -> bool:
        calls.append(1)
        return real(self, model)

    monkeypatch.setattr(Tracker, "_changed", counting)
    with torch.no_grad():
        m(X)
    with torch.inference_mode():
        m(X)
    assert calls == []
    assert hook_counts(m.w) == (0, 0)
    m(X)
    assert calls == [1]
    assert hook_counts(m.w) == (1, 1)
    assert t.hooked == 2


def test_departed_parameter_errs_toward_detected(store: Store) -> None:
    """A parameter replaced in the model but still referenced elsewhere (an optimizer)
    keeps its hooks until the next commit prunes it, so gradients on it label the edit
    detected until then; after the commit its gradients are no longer counted."""
    m = Net()
    t = track(m, store)
    old = m.w
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    m(X)  # the pre-hook hooks the new w and does not prune the old one
    assert hook_counts(old) == (1, 1)
    assert t.hooked == 3  # bounded: one stale entry per departed parameter
    (old * 2).sum().backward()
    old.grad = None
    g = gradient_info(t, m, declared_note=None)
    assert g.label == "detected"
    assert g.hook_events == 1
    t.mark_committed(m, None, {})
    assert hook_counts(old) == (0, 0)
    assert t.hooked == 2
    (old * 2).sum().backward()
    old.grad = None
    assert gradient_info(t, m, declared_note=None).label == "unknown"


def test_hooked_deterministic_when_replaced_param_address_not_reused(store: Store) -> None:
    """Replacing a parameter when the allocator does NOT reuse the freed Parameter's address
    still reports exact t.hooked and prunes the dead entry during prune=False sync."""
    m = Net()
    t = track(m, store)
    old = m.w
    old_id = id(old)
    # Replace while old is still alive so the new Parameter is guaranteed a distinct id,
    # then drop old so its weakref dies before forward sync.
    m.w = weight(full(2.0, [3, 3]), why="twos", author="a")
    assert id(m.w) != old_id
    del old
    # Before forward sync, only the surviving live parameter m.b is hooked.
    assert t.hooked == 1
    m(X)  # pre-hook runs sync_hooks(prune=False): prunes dead old_id, hooks new m.w
    assert hook_counts(m.w) == (1, 1)
    assert t.hooked == 2
    assert len(t._entries) == 2


def test_sync_hook_resyncs_when_needs_sync_even_if_seen_matches(store: Store) -> None:
    """When t.needs_sync is True (e.g. after fork mid-_detach_for_swap), the forward
    pre-hook must re-sync hooks even if t._seen still matches the model's parameters."""
    from arah.edit.tracking import _remove_entries

    class OneParam(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.0, [2, 2]), why="w", author="a")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w

    m = OneParam()
    t = track(m, store)
    assert t.hooked == 1

    # Simulate hooks detached while _seen is still intact and needs_sync=True.
    _remove_entries(t._entries)
    t._params.clear()
    t.needs_sync = True
    assert t.hooked == 0
    assert not t._changed(m)

    # Forward triggers _SyncHook -> re-syncs despite _changed(m) being False.
    out = m(torch.ones(1, 2))
    assert t.needs_sync is False
    assert t.hooked == 1

    torch.autograd.grad(out.sum(), (m.w,))
    assert t.hook_events > 0
    assert gradient_info(t, m, declared_note=None).label == "detected"


def test_after_fork_with_held_sync_lock_clears_seen_and_resyncs_on_forward(store: Store) -> None:
    """Tracker._after_fork() clears _seen and sets needs_sync=True when _sync_lock was
    held at fork time, so the next forward in the child immediately re-syncs."""

    class OneParam(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.0, [2, 2]), why="w", author="a")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w

    m = OneParam()
    t = track(m, store)
    assert t.hooked == 1
    assert not t._changed(m)

    # Simulate fork occurring while another thread held _sync_lock.
    assert t._sync_lock.acquire(blocking=False)
    t._after_fork()
    assert t.needs_sync is True
    assert t._seen == []
    assert t._changed(m)

    out = m(torch.ones(1, 2))
    assert t.needs_sync is False
    assert t.hooked == 1
    torch.autograd.grad(out.sum(), (m.w,))
    assert t.hook_events > 0
