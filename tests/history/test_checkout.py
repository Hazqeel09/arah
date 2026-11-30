"""Tests for arah.history.checkout: checkout, switch, revert and verify_commit."""

from __future__ import annotations

import copy
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from torch import nn

import arah
from arah import _fpenv
from arah import module as module_mod
from arah.claims import exact
from arah.drift import drift
from arah.edit.tracking import track, tracker_of
from arah.edit.transaction import edit
from arah.errors import (
    BudgetError,
    CheckpointBudgetError,
    RollbackError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    TransactionError,
)
from arah.history import StoreVerifyReport, checkout, revert, switch, verify_commit
from arah.module import author, buffer, records, weight
from arah.recipe import EvalBudget, Recipe, eye, from_function, full, imported, zeros
from arah.recipe import base as recipe_base
from arah.recipe import external as ext
from arah.recipe.cost import EvalCost
from arah.store.objects import (
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    TreeEntry,
    build_trees,
)
from arah.store.repo import Store
from arah.tensor_id import digest
from recipe import _funcs


class TinyNet(arah.Module):
    """Authored parameters, buffers (persistent, non-persistent, int), and a tied pair."""

    def __init__(self) -> None:
        super().__init__()
        self.a = weight(eye(3), why="identity", author="alice")
        self.b = weight(full(2.0), why="two", author="alice", shape=(3,))
        self.c = weight(full(3.0), why="three", author="alice", shape=(2, 2), requires_grad=False)
        self.scale = buffer(full(0.5), why="half", author="alice", shape=(3,))
        self.idx = buffer(zeros((2,)), why="indices", author="alice", dtype=torch.int64)
        self.cache = buffer(full(1.0), why="cache", author="alice", shape=(2,), persistent=False)
        self.lin = nn.Linear(3, 3)
        self.head = nn.Linear(3, 3, bias=False)
        self.head.weight = self.lin.weight  # tied
        author(
            self,
            {
                "lin.weight": weight(eye(3), why="lin w", author="alice"),
                "lin.bias": weight(zeros((3,)), why="lin b", author="alice"),
            },
        )


class OtherNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = weight(eye(3), why="identity", author="alice")


class FnNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = weight(eye(2), why="id", author="alice")
        self.r = weight(
            from_function(_funcs.ramp, (2, 3), step=2.0),
            why="ramp",
            author="alice",
        )


def _init_linear_history(tmp_path: Path) -> tuple[Store, TinyNet, str, str, str]:
    """Create store + TinyNet with 3 commits: c0 (root), c1 (overlay a), c2 (overlay b)."""
    store = Store.init(tmp_path)
    m = TinyNet()
    track(m, store, branch="main")
    with edit(m, "initial weights", author="alice") as tx0:
        pass
    with edit(m, "tweak a[0,0]", author="alice") as tx1:
        tx1.overlay("a", (0, 0), full(5.0), why="boost a00")
    with edit(m, "tweak b[1]", author="alice") as tx2:
        tx2.overlay("b", (1,), full(9.0), why="boost b1")
    return store, m, tx0.commit_id, tx1.commit_id, tx2.commit_id


# --------------------------------------------------------------------------- checkout


def test_checkout_in_place_keeps_parameter_objects_and_optimizer(tmp_path: Path) -> None:
    _store, m, c0, c1, c2 = _init_linear_history(tmp_path)
    param_ids = {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)}
    opt = torch.optim.SGD(m.parameters(), lr=0.1)

    assert checkout(m, c0) == c0
    assert {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)} == param_ids
    assert m.a[0, 0].item() == 1.0
    assert m.b[1].item() == 2.0
    assert drift(m) == []
    assert tracker_of(m).head == c0
    assert tracker_of(m).branch is None  # detached by oid

    # Optimizer built before checkout still holds the live Parameter objects and steps cleanly.
    loss = m.a.sum() + m.b.sum() + m.lin.weight.sum()
    loss.backward()
    opt.step()
    assert m.a[0, 0].item() != 1.0

    # Force checkout back to c2 restores values while still keeping Parameter identities.
    assert checkout(m, c2, force=True) == c2
    assert {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)} == param_ids
    assert m.a[0, 0].item() == 5.0
    assert m.b[1].item() == 9.0
    assert drift(m) == []

    # Checkout c1 via ~1 from main
    assert checkout(m, "main~1") == c1
    assert m.a[0, 0].item() == 5.0
    assert m.b[1].item() == 2.0


def test_checkout_rebuilds_only_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _store, m, c0, c1, c2 = _init_linear_history(tmp_path)
    calls: list[str] = []
    orig = Recipe.materialize

    def spy(self: Recipe, *, budget: EvalBudget | None = None) -> torch.Tensor:
        calls.append(self.why)
        return orig(self, budget=budget)

    monkeypatch.setattr(Recipe, "materialize", spy)

    # c2 -> c1 changed only 'b' (1 tensor out of 8).
    assert checkout(m, c1) == c1
    assert len(calls) == 1
    assert m.b[1].item() == 2.0

    # c1 -> c0 changed only 'a' (1 tensor out of 8).
    calls.clear()
    assert checkout(m, c0) == c0
    assert len(calls) == 1
    assert m.a[0, 0].item() == 1.0

    # c0 -> c0 (clean, same commit) rebuilds 0 tensors.
    calls.clear()
    assert checkout(m, c0) == c0
    assert len(calls) == 0

    # c0 -> main (c2) changed 'a' and 'b' (2 tensors out of 8).
    calls.clear()
    assert checkout(m, "main") == c2
    assert len(calls) == 2


def test_checkout_fresh_model_full_rebuild_verifies_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, m, _c0, _c1, c2 = _init_linear_history(tmp_path)

    # Fresh untracked model with different live values and no records on a plain nn.Module-like
    # subclass: here a fresh TinyNet with zeroed values and stripped records.
    fresh = TinyNet()
    with torch.no_grad():
        for p in fresh.parameters():
            p.zero_()
        for b in fresh.buffers():
            b.zero_()
    for mod in fresh.modules():
        mod.__dict__.pop("_arah_records", None)

    calls = 0
    orig = Recipe.materialize

    def spy(self: Recipe, *, budget: EvalBudget | None = None) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig(self, budget=budget)

    monkeypatch.setattr(Recipe, "materialize", spy)

    got = checkout(fresh, "main", store=store)
    assert got == c2
    assert calls == len(store.flat_tree(store.commit(c2).tree))
    assert drift(fresh) == []
    for (n1, t1), (n2, t2) in zip(
        m.named_parameters(remove_duplicate=False),
        fresh.named_parameters(remove_duplicate=False),
        strict=True,
    ):
        assert n1 == n2
        assert torch.equal(t1, t2)
    assert tracker_of(fresh).branch == "main"
    assert tracker_of(fresh).head == c2


def test_checkout_refuses_class_or_schema_mismatch(tmp_path: Path) -> None:
    store, _m, _c0, _c1, c2 = _init_linear_history(tmp_path)

    # 1. Wrong model_class
    other = OtherNet()
    with pytest.raises(StoreError) as exc_info:
        checkout(other, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"
    assert exc_info.value.path == "model_class"

    # 2. Missing tensor
    missing = TinyNet()
    del missing._parameters["b"]
    missing.__dict__["_arah_records"].pop("b", None)
    with pytest.raises(StoreError) as exc_info:
        checkout(missing, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"

    # 3. Shape mismatch
    bad_shape = TinyNet()
    bad_shape._parameters["b"] = nn.Parameter(torch.zeros(5))
    with pytest.raises(StoreError) as exc_info:
        checkout(bad_shape, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"
    assert exc_info.value.path == "b"

    # 4. Dtype mismatch
    bad_dtype = TinyNet()
    bad_dtype._parameters["b"] = nn.Parameter(torch.zeros(3, dtype=torch.float64))
    with pytest.raises(StoreError) as exc_info:
        checkout(bad_dtype, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"
    assert exc_info.value.path == "b"

    # 5. Kind mismatch (parameter vs buffer)
    bad_kind = TinyNet()
    del bad_kind._buffers["scale"]
    bad_kind.__dict__["_arah_records"].pop("scale", None)
    bad_kind._parameters["scale"] = nn.Parameter(torch.full((3,), 0.5))
    with pytest.raises(StoreError) as exc_info:
        checkout(bad_kind, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"
    assert exc_info.value.path == "scale"

    # 6. Tied aliases mismatch (untied head.weight)
    untied = TinyNet()
    untied.head.weight = nn.Parameter(untied.lin.weight.detach().clone())
    with pytest.raises(StoreError) as exc_info:
        checkout(untied, c2, store=store)
    assert exc_info.value.code == "checkout.mismatch"


def test_checkout_refuses_uncommitted_without_force(tmp_path: Path) -> None:
    _store, m, c0, c1, c2 = _init_linear_history(tmp_path)

    # Case 1: in-place value drift (.data write)
    m.a.data[0, 0] = 999.0
    with pytest.raises(TransactionError) as exc_info:
        checkout(m, c0)
    assert exc_info.value.code == "edit.out_of_band"
    assert "force=True" in str(exc_info.value)
    assert m.a[0, 0].item() == 999.0

    # force=True to the SAME commit c2 MUST restore the drifted tensor even though oid matches!
    assert checkout(m, "main", force=True) == c2
    assert m.a[0, 0].item() == 5.0
    assert drift(m) == []
    assert tracker_of(m).branch == "main"

    # Case 2: out-of-band arah.author
    author(m, "b", weight(full(42.0), why="oob", author="bob", shape=(3,)))
    with pytest.raises(TransactionError) as exc_info:
        checkout(m, c1)
    assert exc_info.value.code == "edit.out_of_band"
    assert "force=True" in str(exc_info.value)

    assert checkout(m, "main", force=True) == c2
    assert m.b[1].item() == 9.0
    assert drift(m) == []

    # Case 3: out-of-band requires_grad change
    m.c.requires_grad_(True)
    with pytest.raises(TransactionError) as exc_info:
        checkout(m, c0)
    assert exc_info.value.code == "edit.out_of_band"
    assert checkout(m, "main", force=True) == c2
    assert m.c.requires_grad is False

    # Case 4: dirty tracker (after a simulated failed rollback)
    tracker_of(m).dirty = True
    m.a.data[0, 0] = -123.0
    with pytest.raises(TransactionError) as exc_info:
        checkout(m, c0)
    assert exc_info.value.code == "edit.dirty"
    assert "force=True" in str(exc_info.value)

    assert checkout(m, "main", force=True) == c2
    assert tracker_of(m).dirty is False
    assert m.a[0, 0].item() == 5.0
    assert drift(m) == []


def test_checkout_pinned_computed_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store.init(tmp_path)
    m = FnNet()
    track(m, store, branch="main")
    with edit(m, "root with from_function", author="alice") as tx0:
        pass
    c0 = tx0.commit_id
    expected_r = m.r.detach().clone()

    with edit(m, "overlay a", author="alice") as tx1:
        tx1.overlay("a", (0, 0), full(7.0), why="bump a")
    c1 = tx1.commit_id

    # Verify clean commit before changing function source.
    rep_ok = verify_commit(store, c0)
    assert rep_ok.ok
    assert rep_ok.mismatched == ()
    assert rep_ok.missing_functions == ()
    assert rep_ok.pinned_only == ()
    assert rep_ok.not_portable == ("r",)

    # Build fresh models before changing/unregistering the weight function.
    fresh = FnNet()
    fresh2 = FnNet()
    for fm in (fresh, fresh2):
        with torch.no_grad():
            fm.r.zero_()
            fm.a.zero_()
        for mod in fm.modules():
            mod.__dict__.pop("_arah_records", None)

    # 1. Re-register the function with a DIFFERENT source hash (and different output).
    key = f"{_funcs.__name__}:ramp"
    changed_sha = hashlib.sha256(b"def ramp(shape, step=1.0): return 99\n").hexdigest()
    monkeypatch.setitem(ext._FUNCTIONS, key, (_funcs.constant, changed_sha))

    # Checkout on a fresh model MUST still succeed from the verified pinned blob without rebuild!
    orig_eval = ext.FromFunction._evaluate

    def forbid_eval(self: ext.FromFunction, shape: tuple[int, ...]) -> torch.Tensor:
        raise AssertionError("checkout must not rebuild a pinned computed record")

    monkeypatch.setattr(ext.FromFunction, "_evaluate", forbid_eval)
    assert checkout(fresh, c0, store=store) == c0
    assert torch.equal(fresh.r, expected_r)
    assert drift(fresh) == []
    # Editing an unrelated tensor still works cleanly without rebuilding 'r'!
    switch(fresh, "main", force=True)
    assert fresh.a[0, 0].item() == 7.0
    assert torch.equal(fresh.r, expected_r)
    with edit(fresh, "edit a while r function changed", author="alice") as tx2:
        tx2.overlay("a", (1, 1), full(3.0), why="bump a11")
    assert tx2.commit_id != c1
    monkeypatch.setattr(ext.FromFunction, "_evaluate", orig_eval)

    # verify_commit MUST report the mismatch honestly!
    rep_changed = verify_commit(store, c0)
    assert not rep_changed.ok
    assert rep_changed.mismatched == ("r",)
    assert rep_changed.not_portable == ("r",)
    assert rep_changed.missing_functions == ()

    # 2. Unregister the function completely -> checkout from blob STILL succeeds!
    monkeypatch.delitem(ext._FUNCTIONS, key)
    assert checkout(fresh2, c0, store=store) == c0
    assert torch.equal(fresh2.r, expected_r)
    assert drift(fresh2) == []

    # verify_commit reports missing_functions and pinned_only, with ok=False.
    rep_missing = verify_commit(store, c0)
    assert not rep_missing.ok
    assert rep_missing.mismatched == ()
    assert rep_missing.pinned_only == ("r",)
    assert rep_missing.not_portable == ("r",)
    assert rep_missing.missing_functions == (key,)


def test_checkout_mid_failure_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _store, m, c0, _c1, c2 = _init_linear_history(tmp_path)
    before_a = m.a.detach().clone()
    before_b = m.b.detach().clone()
    before_records = records(m)
    before_param_ids = {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)}
    tracker = tracker_of(m)
    assert tracker.branch == "main"
    assert tracker.head == c2

    # Inject failure on the 2nd write during checkout c2 -> c0 (which writes 'a' and 'b').
    orig_write = module_mod._write_values
    writes = 0

    def fail_on_second(t: torch.Tensor, values: torch.Tensor) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise RuntimeError("simulated mid-batch copy failure")
        orig_write(t, values)

    monkeypatch.setattr(module_mod, "_write_values", fail_on_second)
    with pytest.raises(RuntimeError, match="simulated mid-batch copy failure"):
        checkout(m, c0)

    # Everything rolled back bit-exactly; tracker unchanged!
    assert torch.equal(m.a, before_a)
    assert torch.equal(m.b, before_b)
    assert records(m) == before_records
    assert {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)} == before_param_ids
    assert tracker.branch == "main"
    assert tracker.head == c2
    assert tracker.dirty is False
    assert drift(m) == []

    # If rollback ITSELF fails, RollbackError is raised and tracker is marked dirty.
    def fail_apply_and_restore(t: torch.Tensor, values: torch.Tensor) -> None:
        nonlocal writes
        writes += 1
        if writes >= 2:
            raise RuntimeError("write and restore failed")
        orig_write(t, values)

    writes = 0
    monkeypatch.setattr(module_mod, "_write_values", fail_apply_and_restore)
    with pytest.raises(RollbackError):
        checkout(m, c0)
    assert tracker.dirty is True


def test_checkout_detached_refuses_edit_with_switch_hint(tmp_path: Path) -> None:
    _store, m, _c0, c1, c2 = _init_linear_history(tmp_path)

    # Checking out via commit id detaches the tracker.
    assert checkout(m, c1) == c1
    assert tracker_of(m).branch is None
    assert tracker_of(m).head == c1

    with pytest.raises(TransactionError) as exc_info:
        edit(m, "try editing detached", author="alice")
    assert exc_info.value.code == "edit.untracked"
    assert exc_info.value.hint is not None
    assert "switch to a branch" in exc_info.value.hint

    # revert() also refuses detached trackers with edit.untracked + switch hint.
    with pytest.raises(TransactionError) as exc_info:
        revert(m, c1, "try reverting detached", author="alice")
    assert exc_info.value.code == "edit.untracked"
    assert exc_info.value.hint is not None
    assert "switch to a branch" in exc_info.value.hint

    # Switching back to 'main' re-attaches and allows editing again.
    assert switch(m, "main") == c2
    assert tracker_of(m).branch == "main"
    assert tracker_of(m).head == c2
    with edit(m, "edit after re-attaching", author="alice") as tx3:
        tx3.overlay("a", (1, 1), full(4.0), why="ok")
    assert tracker_of(m).head == tx3.commit_id


def test_switch_and_branch_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, m1, c0, c1, c2 = _init_linear_history(tmp_path)
    head_before = store.head()

    # Create a new branch 'exp' from c1 on m1.
    assert switch(m1, "exp", create=True, start=c1) == c1
    assert tracker_of(m1).branch == "exp"
    assert tracker_of(m1).head == c1
    assert m1.a[0, 0].item() == 5.0
    assert m1.b[1].item() == 2.0
    # Store HEAD is CLI-default only and stays untouched!
    assert store.head() == head_before

    # Edit on 'exp' advances 'exp' only; 'main' stays at c2.
    with edit(m1, "exp edit", author="alice") as tx_exp:
        tx_exp.overlay("b", (2,), full(77.0), why="exp change")
    c_exp = tx_exp.commit_id
    assert store.branches()["exp"] == c_exp
    assert store.branches()["main"] == c2

    # A second independent model m2 on 'main' is isolated from m1 on 'exp'.
    m2 = TinyNet()
    assert checkout(m2, "main", store=store) == c2
    assert tracker_of(m2).branch == "main"
    assert m2.b[1].item() == 9.0
    assert m2.b[2].item() == 2.0
    with edit(m2, "main edit", author="bob") as tx_main:
        tx_main.overlay("a", (2, 2), full(88.0), why="main change")
    assert store.branches()["main"] == tx_main.commit_id
    assert store.branches()["exp"] == c_exp

    # Switching m1 back to 'main' loads tx_main and attaches to 'main'.
    assert switch(m1, "main") == tx_main.commit_id
    assert tracker_of(m1).branch == "main"
    assert m1.a[2, 2].item() == 88.0
    assert m1.b[2].item() == 2.0

    # Error cases:
    # - create=True on existing branch raises StoreConflictError without mutating model
    with pytest.raises(StoreConflictError):
        switch(m1, "exp", create=True, start=c0)
    assert m1.a[2, 2].item() == 88.0
    assert tracker_of(m1).branch == "main"

    # - start= without create=True raises store.invalid
    with pytest.raises(StoreError) as exc_info:
        switch(m1, "exp", start=c0)
    assert exc_info.value.code == "store.invalid"

    # - non-existent branch without create=True raises store.not_found
    with pytest.raises(StoreError) as exc_info:
        switch(m1, "nope")
    assert exc_info.value.code == "store.not_found"

    # - create=True on an uncommitted/drifted model refuses without creating the branch!
    m1.a.data[0, 0] = -999.0
    with pytest.raises(TransactionError) as exc_info_t:
        switch(m1, "never_created", create=True)
    assert exc_info_t.value.code == "edit.out_of_band"
    assert "never_created" not in store.branches()
    checkout(m1, "main", force=True)

    # 4. Concurrent race in store.create_branch inside switch(..., create=True, start=c0)
    # MUST roll back the in-place model update from c0 back to tx_main!
    orig_create = store.create_branch
    before_a22 = m1.a[2, 2].item()

    def race_conflict(name: str, start: str | None = None, *, author: str) -> str:
        raise StoreConflictError("simulated concurrent branch creation", path=name)

    monkeypatch.setattr(store, "create_branch", race_conflict)
    with pytest.raises(StoreConflictError):
        switch(m1, "raced_branch", create=True, start=c0)
    monkeypatch.setattr(store, "create_branch", orig_create)
    assert m1.a[2, 2].item() == before_a22
    assert tracker_of(m1).branch == "main"
    assert tracker_of(m1).head == tx_main.commit_id
    assert drift(m1) == []

    # 5. Symbolic HEAD vs detached HEAD branch attachment rules on checkout:
    assert checkout(m1, "HEAD") == tx_main.commit_id
    assert tracker_of(m1).branch == "main"  # HEAD is symbolic 'main' == tracker.branch
    store.set_head(c0)  # detach store HEAD
    assert checkout(m1, "HEAD") == c0
    assert tracker_of(m1).branch is None  # store HEAD was detached -> tracker detaches
    assert switch(m1, "main") == tx_main.commit_id
    assert tracker_of(m1).branch == "main"

    # - unborn store branch cannot be switched to
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_store = Store.init(empty_dir)
    m_empty = TinyNet()
    with pytest.raises(StoreError) as exc_info:
        switch(m_empty, "main", store=empty_store)
    assert exc_info.value.code == "store.unborn"


# --------------------------------------------------------------------------- revert


def test_revert_creates_commit_and_restores_values(tmp_path: Path) -> None:
    store, m, _c0, c1, c2 = _init_linear_history(tmp_path)

    # 1. Revert an EARLIER non-conflicting commit (c1 touched 'a', c2 touched 'b').
    rev_c1 = revert(m, c1, "undo a[0,0] boost", author="alice")
    assert rev_c1 != c2
    assert store.commit(rev_c1).parents == (c2,)
    assert m.a[0, 0].item() == 1.0  # restored to c0
    assert m.b[1].item() == 9.0  # c2's change preserved!
    assert drift(m) == []
    assert verify_commit(store, rev_c1).ok

    # 2. Revert a commit that withdrew a parent's active claim -> active claim is restored!
    active_c = exact("b[2] equals 2")
    with edit(m, "add active claim on b", author="alice") as tx_ac:
        tx_ac.replace("b", records(m)["b"].recipe, claims=[active_c])
    with edit(m, "withdraw claim and replace b", author="alice") as tx_wd:
        tx_wd.replace(
            "b",
            Recipe.of(full(20.0, (3,)), why="twenty", author="alice"),
            claims=[active_c.withdraw("changing to 20")],
        )
    c_wd = tx_wd.commit_id
    assert records(m)["b"].claims[0].is_withdrawn
    rev_wd = revert(m, c_wd, "restore original b and its active claim", author="alice")
    assert m.b[2].item() == 2.0
    assert any(not cl.is_withdrawn and cl == active_c for cl in records(m)["b"].claims)
    assert verify_commit(store, rev_wd).ok

    # 3. Revert a commit that changed requires_grad AND added claims on record/overlay.
    claim_added = exact("c[0,0] equals 11")
    with edit(m, "toggle c requires_grad and add claim", author="alice") as tx_rg:
        tx_rg.author(
            "c",
            weight(
                full(11.0),
                why="eleven",
                author="alice",
                shape=(2, 2),
                claims=[claim_added],
                requires_grad=True,
            ),
        )
    c_rg = tx_rg.commit_id
    assert m.c.requires_grad is True
    assert m.c[0, 0].item() == 11.0

    rev_rg = revert(m, c_rg, "revert c change", author="alice")
    assert m.c.requires_grad is False
    assert m.c[0, 0].item() == 3.0
    # The claim introduced by c_rg must be explicitly withdrawn (never silently dropped).
    c_claims = records(m)["c"].claims
    assert any(cl.is_withdrawn and cl.statement == claim_added.statement for cl in c_claims)
    assert drift(m) == []
    assert verify_commit(store, rev_rg).ok

    # 3. Revert a commit that added an overlay with a claim.
    ov_claim = exact("b[0] is 12")
    with edit(m, "overlay b with claim", author="alice") as tx_ov:
        tx_ov.overlay("b", (0,), full(12.0), why="set b0", claims=[ov_claim])
    c_ov = tx_ov.commit_id
    rev_ov = revert(m, c_ov, "undo b0 overlay", author="alice")
    assert m.b[0].item() == 2.0
    assert any(
        cl.is_withdrawn and cl.statement == ov_claim.statement for cl in records(m)["b"].claims
    )
    assert verify_commit(store, rev_ov).ok


def test_revert_conflict(tmp_path: Path) -> None:
    _store, m, _c0, c1, _c2 = _init_linear_history(tmp_path)
    # Modify 'a' again in c3 so reverting c1 conflicts on 'a'.
    with edit(m, "edit a again", author="alice") as tx3:
        tx3.overlay("a", (0, 1), full(6.0), why="second edit on a")
    c3 = tx3.commit_id

    with pytest.raises(StoreError) as exc_info:
        revert(m, c1, "try reverting c1", author="alice")
    assert exc_info.value.code == "revert.conflict"
    assert exc_info.value.path == "a"
    assert tracker_of(m).head == c3
    assert m.a[0, 1].item() == 6.0


def test_revert_delete_or_add_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, m, c0, _c1, c2 = _init_linear_history(tmp_path)

    # 1. Root commit cannot be reverted -> revert.invalid
    with pytest.raises(StoreError) as exc_info:
        revert(m, c0, "cannot revert root", author="alice")
    assert exc_info.value.code == "revert.invalid"

    # 2. Merge commit (2 parents, future format) cannot be reverted -> revert.invalid
    orig_commit = store.commit
    c2_obj = orig_commit(c2)

    class _FakeMerge:
        parents = (c0, c2)
        tree = c2_obj.tree

    def fake_commit(oid: str) -> Any:
        return _FakeMerge() if oid == c2 else orig_commit(oid)

    monkeypatch.setattr(store, "commit", fake_commit)
    with pytest.raises(StoreError) as exc_info:
        revert(m, c2, "cannot revert merge", author="alice")
    assert exc_info.value.code == "revert.invalid"
    monkeypatch.setattr(store, "commit", orig_commit)

    # 3. Delete commit cannot be reverted -> revert.schema
    with edit(m, "delete cache", author="alice") as tx_del:
        tx_del.delete("cache")
    c_del = tx_del.commit_id
    with pytest.raises(StoreError) as exc_info:
        revert(m, c_del, "try reverting delete", author="alice")
    assert exc_info.value.code == "revert.schema"
    assert exc_info.value.path == "cache"

    # 4. Synthetic add commit cannot be reverted -> revert.schema
    # Create a commit whose tree adds 'extra' relative to its parent c_del.
    base_tree = store.flat_tree(store.commit(c_del).tree)
    base_tree["extra"] = base_tree["b"]
    new_root, new_trees = build_trees(base_tree)
    for t_obj in new_trees:
        store.put_json(t_obj)
    add_commit = Commit(
        [c_del],
        new_root,
        store.commit(c_del).model_class,
        "synthetic add",
        None,
        "alice",
        123456790,
        store.commit(c_del).environment,
        store.genesis,
        GradientInfo("unknown", 0, (), 0, None, False),
        Harness(),
        CheckResults(True, "full", (), (), "record"),
        [],
        (),
        {},
    )
    add_oid = store.put_json(add_commit)
    with pytest.raises(StoreError) as exc_info:
        revert(m, add_oid, "try reverting add", author="alice")
    assert exc_info.value.code == "revert.schema"
    assert exc_info.value.path == "extra"

    # 5. Synthetic schema change (dtype/shape/alias change) -> revert.schema
    changed_tree = store.flat_tree(store.commit(c_del).tree)
    b_entry = changed_tree["b"]
    changed_tree["b"] = TreeEntry(
        b_entry.record,
        b_entry.kind,
        (4,),  # different shape
        b_entry.dtype,
        b_entry.aliases,
        b_entry.requires_grad,
    )
    sh_root, sh_trees = build_trees(changed_tree)
    for t_obj in sh_trees:
        store.put_json(t_obj)
    sh_commit = Commit(
        [c_del],
        sh_root,
        store.commit(c_del).model_class,
        "synthetic shape change",
        None,
        "alice",
        123456791,
        store.commit(c_del).environment,
        store.genesis,
        GradientInfo("unknown", 0, (), 0, None, False),
        Harness(),
        CheckResults(True, "full", (), (), "record"),
        [],
        (),
        {},
    )
    sh_oid = store.put_json(sh_commit)
    with pytest.raises(StoreError) as exc_info:
        revert(m, sh_oid, "try reverting shape change", author="alice")
    assert exc_info.value.code == "revert.schema"
    assert exc_info.value.path == "b"


# --------------------------------------------------------------------------- verify_commit


def test_verify_detects_tampered_record_blob(tmp_path: Path) -> None:
    store = Store.init(tmp_path)
    m = FnNet()
    track(m, store, branch="main")
    with edit(m, "root", author="alice") as tx0:
        pass
    c0 = tx0.commit_id
    assert verify_commit(store, c0).ok

    # 1. Tamper with the pinned tensor blob on disk -> StoreCorruptError on verify & checkout!
    r_entry = store.flat_tree(store.commit(c0).tree)["r"]
    ro = store.record(r_entry.record)
    assert ro.pin is not None
    blob_path = store.root / "objects" / "tensor" / ro.pin[:2] / f"{ro.pin[2:]}.safetensors"
    orig_bytes = blob_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    blob_path.chmod(0o644)
    blob_path.write_bytes(bytes(tampered))

    with pytest.raises(StoreCorruptError):
        verify_commit(store, c0)

    fresh = FnNet()
    with pytest.raises(StoreCorruptError):
        checkout(fresh, c0, store=store)

    # Missing blob -> StoreError(store.not_found)
    blob_path.unlink()
    with pytest.raises(StoreError) as exc_info:
        verify_commit(store, c0)
    assert exc_info.value.code == "store.not_found"

    # Restore intact blob
    blob_path.write_bytes(orig_bytes)
    assert verify_commit(store, c0).ok

    # 2. Forged unpinned record whose value_digest disagrees with materialize() -> mismatched!
    a_entry = store.flat_tree(store.commit(c0).tree)["a"]
    a_ro = store.record(a_entry.record)
    bad_rec_json = a_ro.record
    bad_rec_json["value_digest"] = "f" * 64
    bad_ro = RecordObject(bad_rec_json, None)
    bad_rec_oid = store.put_json(bad_ro)
    bad_flat = store.flat_tree(store.commit(c0).tree)
    bad_flat["a"] = TreeEntry(
        bad_rec_oid,
        a_entry.kind,
        a_entry.shape,
        a_entry.dtype,
        a_entry.aliases,
        a_entry.requires_grad,
    )
    bad_root, bad_trees = build_trees(bad_flat)
    for t_obj in bad_trees:
        store.put_json(t_obj)
    c0_obj = store.commit(c0)
    bad_commit = Commit(
        [c0],
        bad_root,
        c0_obj.model_class,
        "forged digest",
        None,
        "alice",
        123456792,
        c0_obj.environment,
        store.genesis,
        c0_obj.gradient,
        c0_obj.harness,
        c0_obj.checks,
        [],
        (),
        {},
    )
    bad_cid = store.put_json(bad_commit)
    rep = verify_commit(store, bad_cid)
    assert isinstance(rep, StoreVerifyReport)
    assert not rep.ok
    assert rep.mismatched == ("a",)
    assert rep.missing_functions == ()
    assert rep.not_portable == ("r",)

    # Checkout of the forged commit refuses with StoreCorruptError before writing anything!
    before_a = fresh.a.detach().clone()
    with pytest.raises(StoreCorruptError):
        checkout(fresh, bad_cid, store=store)
    assert torch.equal(fresh.a, before_a)

    # 3. Tampered JSON record object on disk -> StoreCorruptError on fresh Store!
    a_json_path = store.root / "objects" / "json" / a_entry.record[:2] / a_entry.record[2:]
    orig_json = a_json_path.read_bytes()
    tampered_json = bytearray(orig_json)
    tampered_json[-1] ^= 0xFF
    a_json_path.chmod(0o644)
    a_json_path.write_bytes(bytes(tampered_json))
    with Store.open(tmp_path) as fresh_store:
        with pytest.raises(StoreCorruptError):
            verify_commit(fresh_store, c0)
        with pytest.raises(StoreCorruptError):
            checkout(fresh, c0, store=fresh_store)
    a_json_path.write_bytes(orig_json)


def test_verify_missing_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store.init(tmp_path)
    m = FnNet()
    track(m, store, branch="main")
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id

    key = f"{_funcs.__name__}:ramp"
    monkeypatch.delitem(ext._FUNCTIONS, key)
    rep = verify_commit(store, c0)
    assert not rep.ok
    assert rep.commit_id == c0
    assert rep.mismatched == ()
    assert rep.pinned_only == ("r",)
    assert rep.not_portable == ("r",)
    assert rep.missing_functions == (key,)


# --------------------------------------------------------------------------- edge cases


def test_checkout_tied_tensors_and_buffers_requires_grad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store, m, c0, _c1, _c2 = _init_linear_history(tmp_path)
    # Commit c3: change ONLY requires_grad on 'c' (same recipe, same values) + edit tied weight.
    with edit(m, "flip c requires_grad and edit tied weight", author="alice") as tx3:
        tx3.author("c", weight(records(m)["c"].recipe, requires_grad=True))
        tx3.overlay("lin.weight", (0, 0), full(10.0), why="bump tied")
    c3 = tx3.commit_id
    assert m.c.requires_grad is True
    assert m.head.weight is m.lin.weight
    assert m.head.weight[0, 0].item() == 10.0

    # Commit c4: change ONLY requires_grad on 'c' back to False (0 value changes!).
    with edit(m, "flip c requires_grad back", author="alice") as tx4:
        tx4.author("c", weight(records(m)["c"].recipe, requires_grad=False))
    assert m.c.requires_grad is False

    # Checkout c4 -> c3 changes ONLY requires_grad on 'c' -> 0 Recipe.materialize() calls!
    calls = 0
    orig = Recipe.materialize

    def spy(self: Recipe, *, budget: EvalBudget | None = None) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig(self, budget=budget)

    monkeypatch.setattr(Recipe, "materialize", spy)
    assert checkout(m, c3) == c3
    assert calls == 0
    assert m.c.requires_grad is True

    # Checkout back to c0 restores tied weight, integer buffer, non-persistent buffer, requires_grad
    assert checkout(m, c0) == c0
    assert m.c.requires_grad is False
    assert m.head.weight is m.lin.weight
    assert m.lin.weight[0, 0].item() == 1.0
    assert m.idx.dtype == torch.int64
    assert torch.equal(m.cache, torch.ones(2))
    assert m.cache.requires_grad is False
    assert drift(m) == []

    # Non-persistent floating buffer with requires_grad=True committed on a branch,
    # then checked out back to c0 restores buffer.requires_grad=False!
    switch(m, "buf_rg", create=True, start=c0)
    m.cache.requires_grad_(True)
    with edit(m, "commit non-persistent buffer with requires_grad=True", author="alice") as tx_b:
        tx_b.overlay("cache", (0,), full(4.0), why="set cache[0]")
    c_buf = tx_b.commit_id
    assert m.cache.requires_grad is True
    assert checkout(m, c0) == c0
    assert m.cache.requires_grad is False
    assert checkout(m, c_buf) == c_buf
    assert m.cache.requires_grad is True
    assert m.cache[0].item() == 4.0


def test_checkout_budget_refused_before_eval_and_single_exact_fp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _m, _c0, _c1, c2 = _init_linear_history(tmp_path)
    fresh = TinyNet()
    with torch.no_grad():
        fresh.a.zero_()
    before_a = fresh.a.detach().clone()

    # Tiny budget refused BEFORE any materialize() call!
    eval_calls = 0
    orig_mat = Recipe.materialize

    def spy_mat(self: Recipe, *, budget: EvalBudget | None = None) -> torch.Tensor:
        nonlocal eval_calls
        eval_calls += 1
        return orig_mat(self, budget=budget)

    monkeypatch.setattr(Recipe, "materialize", spy_mat)
    tiny = EvalBudget(element_ops=1)
    with pytest.raises((CheckpointBudgetError, BudgetError)):
        checkout(fresh, c2, store=store, budget=tiny)
    assert eval_calls == 0
    assert torch.equal(fresh.a, before_a)

    with pytest.raises((CheckpointBudgetError, BudgetError)):
        verify_commit(store, c2, budget=tiny)
    assert eval_calls == 0

    # Single exact_fp guard for the whole checkout AND for the whole verify_commit.
    fp_entries = 0
    orig_fp = _fpenv.exact_fp

    def spy_fp(*, user_code: bool = False) -> Any:
        nonlocal fp_entries
        fp_entries += 1
        return orig_fp(user_code=user_code)

    checkout_mod = sys.modules["arah.history.checkout"]
    monkeypatch.setattr(checkout_mod, "exact_fp", spy_fp)
    monkeypatch.setattr(Recipe, "materialize", orig_mat)

    assert checkout(fresh, c2, store=store) == c2
    assert fp_entries == 1

    fp_entries = 0
    assert verify_commit(store, c2).ok
    assert fp_entries == 1


def test_verify_transcendental_and_pin_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Register a temporary custom transcendental construction kind.
    @dataclass(frozen=True, eq=False)
    class _FakeTrans(recipe_base.Construction):
        kind: ClassVar[str] = "test_fake_trans"
        transcendental: ClassVar[bool] = True
        n: int

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...]:
            return (self.n,)

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.full(shape, 1.25, dtype=torch.float64)

        def _cost(self, shape: tuple[int, ...]) -> EvalCost:
            return EvalCost(8 * self.n, self.n)

        def params(self) -> dict[str, Any]:
            return {"n": self.n}

        @classmethod
        def _from_params(cls, r: recipe_base.ParamReader) -> dict[str, Any]:
            return {"n": r.get_int("n")}

    monkeypatch.setitem(recipe_base._REGISTRY, _FakeTrans.kind, _FakeTrans)

    class TransNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.t = weight(_FakeTrans(4), why="trans", author="alice")
            self.imp = weight(
                imported(torch.tensor([1.0, 2.0]), "donor"), why="imp", author="alice"
            )

    store = Store.init(tmp_path, pin="all")
    m = TransNet()
    track(m, store, branch="main")
    with edit(m, "pin-all root", author="alice") as tx:
        pass
    c0 = tx.commit_id

    # Both records are pinned (pin="all"), and both are rebuilt & verified by verify_commit.
    rep = verify_commit(store, c0)
    assert rep.ok
    assert rep.mismatched == ()
    assert rep.pinned_only == ()
    assert rep.missing_functions == ()
    assert rep.not_portable == ("t",)


def test_checkout_untracked_store_validation_and_fast_edit_after_checkout(tmp_path: Path) -> None:
    store, m, c0, _c1, c2 = _init_linear_history(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_store = Store.init(other_dir)

    # Untracked model without store= raises edit.untracked
    fresh = TinyNet()
    with pytest.raises(TransactionError) as exc_info:
        checkout(fresh, c2)
    assert exc_info.value.code == "edit.untracked"

    # Deep-copied model without store= raises edit.untracked
    copied = copy.deepcopy(m)
    with pytest.raises(TransactionError) as exc_info:
        checkout(copied, c2)
    assert exc_info.value.code == "edit.untracked"

    # Tracked model with a different store= raises edit.tracked
    with pytest.raises(TransactionError) as exc_info:
        checkout(m, c0, store=other_store)
    assert exc_info.value.code == "edit.tracked"

    # After checkout, tracker has a fresh ModelIndex so drift_check="fast" succeeds!
    assert checkout(fresh, "main", store=store) == c2
    assert tracker_of(fresh).state.index is not None
    assert tracker_of(fresh).state.index.matches(fresh)
    with edit(fresh, "fast edit after checkout", author="alice", drift_check="fast") as tx:
        tx.overlay("b", (0,), full(3.5), why="fast")
    assert tx.commit_id != c2
    assert fresh.b[0].item() == 3.5
    assert drift(fresh) == []


@pytest.mark.cuda
def test_checkout_cuda_preserves_device_and_parameter_identity(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    store = Store.init(tmp_path)
    m = TinyNet().cuda()
    track(m, store, branch="main")
    with edit(m, "cuda root", author="alice") as tx0:
        pass
    c0 = tx0.commit_id
    with edit(m, "cuda overlay", author="alice") as tx1:
        tx1.overlay("a", (0, 0), full(9.5), why="cuda bump")
    c1 = tx1.commit_id

    param_ids = {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)}
    opt = torch.optim.SGD(m.parameters(), lr=0.01)

    assert checkout(m, c0) == c0
    assert {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)} == param_ids
    for p in m.parameters():
        assert p.device.type == "cuda"
    for b in m.buffers():
        assert b.device.type == "cuda"
    assert m.a[0, 0].item() == 1.0
    assert digest(m.a) == records(m)["a"].value_digest
    assert drift(m) == []

    # Optimizer still works on the CUDA parameters.
    (m.a.sum() + m.b.sum()).backward()
    opt.step()
    assert checkout(m, c1, force=True) == c1
    assert m.a[0, 0].item() == 9.5
    assert m.a.device.type == "cuda"

    # Switch to main & revert c1 on CUDA.
    assert switch(m, "main") == c1
    rev_id = revert(m, c1, "revert cuda overlay", author="alice")
    assert m.a[0, 0].item() == 1.0
    assert m.a.device.type == "cuda"
    assert {n: id(p) for n, p in m.named_parameters(remove_duplicate=False)} == param_ids
    assert verify_commit(store, rev_id).ok
