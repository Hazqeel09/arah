"""Transactions: staging, the checks a commit passes, atomic rollback and one immutable commit."""

from __future__ import annotations

import dataclasses
import gc
import subprocess
import sys
import textwrap
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.recipe._funcs import ramp
from torch import nn

import arah
from arah import _fpenv, author, buffer, weight
from arah.claims import exact
from arah.drift import drift
from arah.edit import tracking, transaction
from arah.edit.checks import (
    CommitLimits,
    VerifierResult,
    VerifyContext,
    structural_claims,
)
from arah.edit.stats import AlarmPolicy
from arah.edit.tracking import track, tracker_of
from arah.edit.transaction import edit
from arah.errors import (
    AuthoringError,
    RollbackError,
    StoreConflictError,
    StoreError,
    TransactionError,
)
from arah.recipe import from_function as from_fn
from arah.recipe import full, imported, zeros
from arah.store import Harness, Store, build_trees
from arah.store.objects import check_extensions
from arah.store.repo import MESSAGE_MAX

# --------------------------------------------------------------------------- helpers


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(full(1.0, [4, 4]), why="ones", author="a", claims=[exact("all ones")])
        self.b = weight(zeros([4]), why="no offset", author="a")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b


def new_store(tmp_path: Path, **kw: Any) -> Store:
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    return Store.init(project, **kw)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    s = new_store(tmp_path)
    yield s
    s.close()


def tracked(store: Store, model: nn.Module | None = None, *, root: bool = True) -> nn.Module:
    m = Net() if model is None else model
    track(m, store)
    if root:
        with edit(m, "root commit", author="a"):
            pass
    return m


def object_files(store: Store) -> set[str]:
    base = store.root / "objects"
    return {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()}


def model_state(model: nn.Module) -> dict[str, Any]:
    """Every tensor object with its bits, ``requires_grad``, dtype and device, and the
    records. Records compare by value: a full drift check re-baselines a record by
    replacing it with an equal one, so identity is not kept for untouched tensors."""
    out: dict[str, Any] = {}
    for name, t in [*model.named_parameters(), *model.named_buffers()]:
        out[name] = (id(t), t.detach().cpu().clone(), t.requires_grad, t.dtype, t.device)
    out["records"] = arah.records(model)
    return out


def assert_state(model: nn.Module, before: dict[str, Any]) -> None:
    after = model_state(model)
    assert after.keys() == before.keys()
    for k, v in before.items():
        if k == "records":
            assert after[k] == v
            continue
        obj, t, rg, dtype, device = after[k]
        assert (obj, rg, dtype, device) == (v[0], v[2], v[3], v[4]), k
        assert torch.equal(t.view(torch.uint8), v[1].view(torch.uint8)), k


def assert_refused(
    store: Store, model: nn.Module, run: Callable[[], object], code: str
) -> TransactionError:
    """Run a transaction that must be refused: the error code, the model bit-identical with
    the same record objects, the ref unchanged and no object left behind."""
    before = model_state(model)
    files = object_files(store)
    head = store.branches()["main"]
    with pytest.raises(TransactionError) as e:
        run()
    assert e.value.code == code, e.value
    assert_state(model, before)
    assert object_files(store) == files
    assert store.branches()["main"] == head
    assert tracker_of(model).head == head
    assert not tracker_of(model).dirty
    return e.value


# --------------------------------------------------------------------------- commits


def test_root_commit_contains_full_state(store: Store) -> None:
    m = tracked(store, root=False)
    with edit(m, "first state of the net", author="alice", clock=lambda: 123) as tx:
        pass
    c = store.commit(tx.commit_id)
    assert c.parents == ()
    assert c.why == "first state of the net"
    assert c.author == "alice"
    assert c.time_ns == 123
    assert c.model_class == f"{Net.__module__}:{Net.__qualname__}"
    assert c.store_genesis == store.genesis
    assert c.checks.audit_ok
    assert c.checks.drift_check == "full"
    assert [v.name for v in c.checks.verifiers] == ["structural_claims"]
    assert c.gradient.label == "unknown"
    flat = store.flat_tree(c.tree)
    assert sorted(flat) == ["b", "w"]
    for name, rec in arah.records(m).items():
        assert store.load_record(flat[name].record, store.import_cache()) == rec
    assert {n: ch.change for n, ch in tx.changes.items()} == {"b": "added", "w": "added"}
    assert tx.changes["w"].numel == 16
    assert len(c.changes) == 1
    assert store.changes(c.changes[0]).tensors == tx.changes
    assert store.branches()["main"] == tx.commit_id
    t = tracker_of(m)
    assert t.head == tx.commit_id
    assert {n: oid for n, (_, oid) in t.committed.items()} == {n: e.record for n, e in flat.items()}
    (entry,) = store.reflog("main")
    assert entry.message == "commit (initial): first state of the net"
    assert entry.author == "alice"


class Deep(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Module()
        self.a.b = nn.Module()
        for i in range(200):
            self.a.b.register_parameter(f"w{i}", nn.Parameter(torch.zeros(3)))
        author(
            self,
            {
                f"a.b.w{i}": weight(full(float(i), [3]), why=f"value {i}", author="a")
                for i in range(200)
            },
        )


def test_overlay_commit_writes_one_record_and_depth_trees(store: Store) -> None:
    m = tracked(store, Deep())
    parent = tracker_of(m).head
    before = object_files(store)
    with m.edit("bump one element", author="a") as tx:  # type: ignore[operator]
        tx.overlay("a.b.w7", (1,), full(70.0), why="raise it")
    new = object_files(store) - before
    assert all(f.startswith("json/") for f in new), new  # no tensor objects
    kinds = sorted(type(store.get_json(f[5:7] + f[8:])).__name__ for f in new)
    assert kinds == ["Changes", "Commit", "RecordObject", "TreeObject", "TreeObject", "TreeObject"]
    ch = tx.changes["a.b.w7"]
    assert ch.change == "modified"
    assert (ch.numel, ch.changed, ch.max_abs_delta) == (3, 1, 63.0)
    assert dict(ch.overlays) == {"kept": 0, "added": 1, "removed": 0}
    assert list(tx.changes) == ["a.b.w7"]
    assert m.a.b.w7.tolist() == [7.0, 70.0, 7.0]
    assert store.commit(tx.commit_id).parents == (parent,)


def test_overlay_counts_kept_added_removed(store: Store) -> None:
    m = tracked(store)
    with m.edit("one", author="a") as tx:
        tx.overlay("w", (0, 0), full(2.0), why="first")
    assert dict(tx.changes["w"].overlays) == {"kept": 0, "added": 1, "removed": 0}
    with m.edit("two", author="a") as tx:
        tx.overlay("w", (0, 1), full(3.0), why="second")
        tx.overlay("w", (0, 2), full(4.0), why="third")
    assert dict(tx.changes["w"].overlays) == {"kept": 1, "added": 2, "removed": 0}
    with m.edit("drop", author="a") as tx:
        base = tx.current("w")
        assert len(base.overlays) == 3
        tx.replace("w", dataclasses.replace(base, overlays=base.overlays[:1]))
    assert dict(tx.changes["w"].overlays) == {"kept": 1, "added": 0, "removed": 2}
    assert tx.changes["w"].changed == 2


class Mixed(arah.Module):
    def __init__(self, donor: torch.Tensor) -> None:
        super().__init__()
        self.c = weight(from_fn(ramp, [5]), why="ramp", author="a")
        self.i = weight(imported(donor, "donor"), why="donor", author="a")


def test_computed_record_pinned_and_imported_blob_stored_once(store: Store) -> None:
    donor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    m = tracked(store, Mixed(donor))
    recs = arah.records(m)
    dg = arah.digest(donor)
    tensors = {f for f in object_files(store) if f.startswith("tensor/")}
    assert tensors == {f"tensor/{d[:2]}/{d[2:]}.safetensors" for d in (dg, recs["c"].value_digest)}
    flat = store.flat_tree(store.commit(tracker_of(m).head or "").tree)
    assert store.record(flat["c"].record).pin == recs["c"].value_digest
    assert store.record(flat["i"].record).pin == recs["i"].value_digest  # imported: pinned
    with m.edit("adjust the donor", author="a") as tx:
        tx.overlay("i", (0, 0), full(9.0), why="fix")
    after = {f for f in object_files(store) if f.startswith("tensor/")}
    assert sum(1 for f in after if f.startswith(f"tensor/{dg[:2]}/{dg[2:]}")) == 1
    new_pin = arah.records(m)["i"].value_digest
    assert after == tensors | {f"tensor/{new_pin[:2]}/{new_pin[2:]}.safetensors"}
    assert torch.equal(store.get_tensor(new_pin), m.i.detach())
    assert tx.changes["i"].change == "modified"


def test_pin_all_store_pins_authored_values(tmp_path: Path) -> None:
    s = new_store(tmp_path, pin="all")
    m = tracked(s)
    flat = s.flat_tree(s.commit(tracker_of(m).head or "").tree)
    for name, rec in arah.records(m).items():
        assert s.record(flat[name].record).pin == rec.value_digest
        assert s.has_tensor(rec.value_digest)
    s.close()


def test_exception_in_body_changes_nothing(store: Store) -> None:
    m = tracked(store)

    def run() -> None:
        with m.edit("will fail", author="a") as tx:
            tx.overlay("w", (0, 0), full(5.0), why="x")
            raise TransactionError("the body failed", code="edit.error")

    e = assert_refused(store, m, run, "edit.error")
    assert "the body failed" in str(e)


def test_interrupt_in_body_propagates_and_changes_nothing(store: Store) -> None:
    m = tracked(store)
    before, files = model_state(m), object_files(store)
    with pytest.raises(KeyboardInterrupt), m.edit("interrupted", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (0, 0), full(5.0), why="x")
        raise KeyboardInterrupt
    assert_state(m, before)
    assert object_files(store) == files
    assert tx.state == "failed"


# --------------------------------------------------------------------------- refused checks


def test_audit_failure_rolls_back(store: Store) -> None:
    m = tracked(store)

    def run() -> None:
        with m.edit("adds loose state", author="a") as tx:
            tx.overlay("w", (0, 0), full(5.0), why="x")
            m.junk = torch.zeros(2)  # plain tensor state: escapes the records

    before, files, head = model_state(m), object_files(store), store.branches()["main"]
    with pytest.raises(TransactionError) as err:
        run()
    assert err.value.code == "edit.audit"
    assert "junk" in str(err.value)
    del m.junk  # the test's own loose tensor (not the transaction's to remove)
    assert_state(m, before)
    assert object_files(store) == files
    assert store.branches()["main"] == head


def test_drift_failure_rolls_back(store: Store) -> None:
    m = tracked(store)
    before, files, head = model_state(m), object_files(store), store.branches()["main"]
    with pytest.raises(TransactionError) as e, m.edit("writes in place", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (0, 0), full(5.0), why="x")
        with torch.no_grad():
            m.b.add_(1.0)  # an out-of-band value write inside the body
    assert e.value.code == "edit.drift"
    assert "'b (value)'" in str(e.value)
    with torch.no_grad():
        m.b.sub_(1.0)  # the test's own write, undone (exact: 0 + 1 - 1)
    assert_state(m, before)
    assert object_files(store) == files
    assert store.branches()["main"] == head


def test_claims_failure_rolls_back(store: Store) -> None:
    m = tracked(store)

    def run() -> None:
        with m.edit("re-author without its claim", author="a") as tx:
            tx.author("w", weight(full(2.0, [4, 4]), why="twos", author="a"))

    e = assert_refused(store, m, run, "edit.claims")
    assert "carry it in claims= or pass claim.withdraw(reason)" in str(e)
    assert e.path == "claims"  # enforced by the transaction, whatever the verifiers


def test_dropped_claim_refused_withdraw_accepted(store: Store) -> None:
    m = tracked(store)
    (claim,) = arah.records(m)["w"].claims
    with m.edit("keep the claim", author="a") as tx:
        tx.author("w", weight(full(1.0, [4, 4]), why="still ones", author="a", claims=[claim]))
    assert tx.changes["w"].change == "record_only"
    with pytest.raises(TransactionError, match="dropped"), m.edit("drop it", author="a") as tx:
        tx.replace("w", tx.current("w"), claims=[])
    gone = claim.withdraw("superseded")
    with m.edit("withdraw it", author="a") as tx:
        tx.replace("w", tx.current("w"), claims=[gone])
    assert arah.records(m)["w"].claims == (gone,)
    with m.edit("withdrawn claims may go", author="a") as tx:
        tx.replace("w", tx.current("w"), claims=[])
    assert arah.records(m)["w"].claims == ()


def test_limits_failure_rolls_back(store: Store) -> None:
    m = tracked(store)

    def run(limits: CommitLimits) -> Callable[[], None]:
        def go() -> None:
            with m.edit("too big", author="a", limits=limits) as tx:
                tx.overlay("w", (0, 0), full(5.0), why="x")

        return go

    e = assert_refused(store, m, run(CommitLimits(max_changed_tensors=0)), "edit.limits")
    assert "max_changed_tensors 0" in str(e)
    e = assert_refused(store, m, run(CommitLimits(max_json_object_bytes=100)), "edit.limits")
    assert "max_json_object_bytes 100" in str(e)


def test_blob_limit(store: Store) -> None:
    m = tracked(store)
    donor = torch.ones(8)

    def go() -> None:
        with m.edit("import", author="a", limits=CommitLimits(max_new_blob_bytes=15)) as tx:
            tx.replace("b", arah.Recipe.of(imported(donor[:4], "d"), why="d", author="a"))

    e = assert_refused(store, m, go, "edit.limits")
    assert "max_new_blob_bytes 15" in str(e)


class Wide(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(full(1.0, [1000]), why="ones", author="a")
        self.v = weight(full(1.0, [1000]), why="ones", author="a")


def test_alarm_block_rolls_back(store: Store) -> None:
    m = tracked(store, Wide())

    def run() -> None:
        with m.edit("sparse spike", author="a", on_alarm="block") as tx:
            tx.overlay("w", (3,), full(1000.0), why="spike")

    e = assert_refused(store, m, run, "edit.alarm")
    assert "w" in str(e)


def test_alarm_recorded_by_default(store: Store) -> None:
    m = tracked(store, Wide())
    with m.edit("sparse spike", author="a") as tx:
        tx.overlay("w", (3,), full(1000.0), why="spike")
        tx.overlay("v", slice(0, 1000), full(2.0), why="dense, small")
    c = store.commit(tx.commit_id)
    assert c.checks.alarms == ("w",)
    assert c.checks.on_alarm == "record"
    assert tx.changes["w"].alarm
    assert not tx.changes["v"].alarm
    with m.edit("custom policy", author="a", alarm=AlarmPolicy(magnitude_ratio=1e9)) as tx:
        tx.overlay("w", (4,), full(1000.0), why="spike")
    assert store.commit(tx.commit_id).checks.alarms == ()


def test_mid_batch_copy_failure_rolls_back(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    m = tracked(store)
    real = arah.module._write_values
    calls = {"n": 0}

    def flaky(t: torch.Tensor, values: torch.Tensor) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the second plan's copy_ fails, after the first one wrote
            raise RuntimeError("copy_ failed")
        real(t, values)

    before, files = model_state(m), object_files(store)
    monkeypatch.setattr(arah.module, "_write_values", flaky)
    with pytest.raises(RuntimeError, match="copy_ failed"), m.edit("two", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (0, 0), full(5.0), why="x")
        tx.overlay("b", (0,), full(5.0), why="y")
    monkeypatch.undo()
    assert_state(m, before)
    assert object_files(store) == files
    assert not tracker_of(m).dirty


def test_interrupt_in_checks_rolls_back_and_reraises(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = tracked(store)

    def interrupted(model: nn.Module) -> object:
        raise KeyboardInterrupt

    before, files = model_state(m), object_files(store)
    monkeypatch.setattr(transaction, "audit", interrupted)
    with pytest.raises(KeyboardInterrupt), m.edit("x", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    assert_state(m, before)
    assert object_files(store) == files


def test_failed_rollback_marks_tracker_dirty(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    m = tracked(store)

    def broken_audit(model: nn.Module) -> object:
        raise ValueError("audit crashed")

    def broken_restore(s: object) -> None:
        raise RuntimeError("cannot restore")

    monkeypatch.setattr(transaction, "audit", broken_audit)
    monkeypatch.setattr(arah.module, "_restore_record", broken_restore)
    with pytest.raises(RollbackError), m.edit("x", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    monkeypatch.undo()
    assert tracker_of(m).dirty
    with pytest.raises(TransactionError) as e, m.edit("next", author="a"):
        pass
    assert e.value.code == "edit.dirty"


def test_cas_conflict_rolls_back_model(store: Store) -> None:
    m = tracked(store)
    first = store.branches()["main"]
    with m.edit("second", author="a") as tx:
        tx.overlay("w", (0, 0), full(2.0), why="x")
    second = tx.commit_id
    before, head = model_state(m), store.branches()["main"]
    assert head == second
    with pytest.raises(StoreConflictError) as e, m.edit("third", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (1, 1), full(3.0), why="y")
        assert first is not None
        store.update_ref("main", first, expected=second, author="other", message="reset")
    assert e.value.code == "store.conflict"
    assert first in str(e.value)
    assert second in str(e.value)
    assert_state(m, before)
    assert tracker_of(m).head == second
    assert store.branches()["main"] == first


def test_out_of_band_author_inside_body_refused(store: Store) -> None:
    m = tracked(store)
    with pytest.raises(TransactionError) as e, m.edit("x", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (0, 0), full(5.0), why="x")
        author(m, "b", weight(full(3.0, [4]), why="sneaky", author="a"))
    assert e.value.code == "edit.out_of_band"
    assert "'b'" in str(e.value)
    assert m.w[0, 0].item() == 1.0  # the staged overlay was never applied


def test_out_of_band_on_unborn_branch_refused(store: Store) -> None:
    m = tracked(store, root=False)
    with pytest.raises(TransactionError) as e, m.edit("root", author="a"):
        author(m, "b", weight(full(3.0, [4]), why="sneaky", author="a"))
    assert e.value.code == "edit.out_of_band"
    assert store.branches()["main"] is None


def test_empty_refused_allow_empty_ok(store: Store) -> None:
    m = tracked(store)
    files = object_files(store)
    with pytest.raises(TransactionError) as e, m.edit("nothing", author="a"):
        pass
    assert e.value.code == "edit.empty"
    assert object_files(store) == files
    with m.edit("a marker commit", author="a", allow_empty=True) as tx:
        pass
    c = store.commit(tx.commit_id)
    assert c.changes == ()
    assert dict(tx.changes) == {}
    assert tx.change_parts == ()
    assert c.tree == store.commit(c.parents[0]).tree


def test_harness_and_extensions_recorded(store: Store) -> None:
    m = tracked(store)
    h = Harness(tools_allowed=("eval", "python"), forward_passes=3, eval_queries=2)
    ext = {"phase8.ledger": {"step": 1, "ok": True}}
    with m.edit(
        "with metadata",
        author="a",
        message="a longer\nmessage",
        harness=h,
        extensions=ext,
        allow_empty=True,
    ) as tx:
        pass
    c = store.commit(tx.commit_id)
    assert c.harness == h
    assert c.extensions == ext
    assert c.message == "a longer\nmessage"


def test_bad_extensions_refused_before_anything_is_written(store: Store) -> None:
    m = tracked(store)
    for bad in ({"nodots": 1}, {"a.b": object()}, {"a.b": "x" * 70_000}):
        with pytest.raises(TransactionError) as e:
            m.edit("bad ext", author="a", extensions=bad)  # refused when opened
        assert e.value.code == "edit.invalid"
        assert str(e.value.path).startswith("extensions")
    check_extensions({"phase8.ledger": [1, 2]})
    with pytest.raises(StoreError) as err:
        check_extensions({"Bad.Key": 1})
    assert err.value.code == "store.invalid"


def test_delete_commit_changes_schema(store: Store) -> None:
    m = tracked(store)
    with m.edit("drop the bias", author="a") as tx:
        tx.delete("b")
        with pytest.raises(TransactionError) as e:
            tx.overlay("b", (0,), full(1.0), why="x")
        assert e.value.code == "edit.staging"
    assert "b" not in dict(m.named_parameters())
    c = store.commit(tx.commit_id)
    assert sorted(store.flat_tree(c.tree)) == ["w"]
    ch = tx.changes["b"]
    assert (ch.change, ch.numel, ch.changed) == ("deleted", 4, None)
    assert dict(ch.overlays) == {"kept": 0, "added": 0, "removed": 0}
    assert set(tracker_of(m).committed) == {"w"}


def test_fast_drift_recorded_in_commit(store: Store) -> None:
    m = tracked(store)
    with m.edit("fast", author="a", drift_check="fast") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    assert store.commit(tx.commit_id).checks.drift_check == "fast"


class Tied(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(3, 3, bias=False)
        self.dec = nn.Linear(3, 3, bias=False)
        self.dec.weight = self.enc.weight
        author(self, "enc.weight", weight(full(0.5, [3, 3]), why="tied", author="a"))


def test_tied_weights_single_record_in_tree(store: Store) -> None:
    m = tracked(store, Tied())
    flat = store.flat_tree(store.commit(tracker_of(m).head or "").tree)
    assert list(flat) == ["enc.weight"]
    assert flat["enc.weight"].aliases == ("dec.weight",)
    with m.edit("tied edit", author="a") as tx:
        tx.overlay("enc.weight", (0, 0), full(2.0), why="x")
        with pytest.raises(TransactionError, match="tied"):
            tx.overlay("dec.weight", (1, 1), full(2.0), why="x")
    assert list(tx.changes) == ["enc.weight"]
    assert m.dec.weight[0, 0].item() == 2.0
    flat = store.flat_tree(store.commit(tx.commit_id).tree)
    assert list(flat) == ["enc.weight"]
    assert flat["enc.weight"].aliases == ("dec.weight",)


def test_author_unauthored_slot_and_buffer(store: Store) -> None:
    class Half(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2, bias=False)
            self.register_buffer("scale", torch.zeros(2))
            author(self, "lin.weight", weight(full(1.0, [2, 2]), why="x", author="a"))

    m = Half()
    track(m, store)
    with pytest.raises(TransactionError) as e, m.edit("root", author="a"):
        pass
    assert e.value.code == "edit.audit"  # the buffer is unauthored
    assert store.branches()["main"] is None
    with m.edit("root", author="a") as tx:
        tx.author({"scale": buffer(full(3.0, [2]), why="scale", author="a")})
    assert tx.changes["scale"].change == "added"
    assert m.scale.tolist() == [3.0, 3.0]


# --------------------------------------------------------------------------- staging


def test_staging_validates_eagerly(store: Store) -> None:
    m = tracked(store)
    with m.edit("staging", author="a", allow_empty=True) as tx:
        for bad, run in [
            ("no slot", lambda: tx.overlay("nope", (0,), full(1.0), why="x")),
            ("region", lambda: tx.overlay("w", (9, 9), full(1.0), why="x")),
            ("blank why", lambda: tx.overlay("w", (0, 0), full(1.0), why=" ")),
            ("shape", lambda: tx.replace("w", arah.Recipe.of(zeros([3]), why="x", author="a"))),
            ("kind", lambda: tx.author("w", buffer(zeros([4, 4]), why="x", author="a"))),
            ("not a recipe", lambda: tx.replace("w", zeros([4, 4]))),  # type: ignore[arg-type]
            ("name", lambda: tx.current("")),
        ]:
            with pytest.raises(TransactionError) as e:
                run()
            assert e.value.code == "edit.staging", bad
        assert tx.staged == ()
        tx.overlay("w", (0, 0), full(7.0), why="ok")
        tx.overlay("w", (0, 1), full(8.0), author="bob", why="ok")
        assert [o.author for o in tx.current("w").overlays] == ["a", "bob"]
        assert [s.op for s in tx.staged] == ["overlay", "overlay"]
        assert m.w[0, 0].item() == 1.0  # staging never writes
        with pytest.raises(TransactionError, match="staged changes"):
            tx.delete("w")
    with pytest.raises(TransactionError) as e:
        tx.overlay("w", (0, 0), full(1.0), why="late")
    assert e.value.code == "edit.staging"
    assert tx.state == "committed"


def test_preview_is_bounded(store: Store) -> None:
    m = tracked(store, Deep())
    with m.edit("many", author="a") as tx:
        for i in range(200):
            tx.overlay(f"a.b.w{i}", (0,), full(-1.0), why="x")
        text = tx.preview(400)
        assert len(text) <= 400
        assert "more)" in text
        assert "overlay a.b.w0" in text
        assert len(tx.preview()) <= transaction.PREVIEW_MAX_CHARS
    with pytest.raises(TransactionError):
        tx.preview(10)


def test_module_edit_delegates_and_arguments_are_checked(store: Store) -> None:
    m = Net()
    with pytest.raises(TransactionError) as e:
        m.edit("untracked")
    assert e.value.code == "edit.untracked"
    track(m, store)
    with pytest.raises(AuthoringError):
        m.edit("  ")
    for kw in [
        {"author": "x" * 2000},
        {"drift_check": "slow"},
        {"on_alarm": "panic"},
        {"allow_empty": 1},
        {"limits": 3},
        {"harness": {}},
        {"verifiers": [object()]},
        {"verifiers": [structural_claims, structural_claims]},
        {"gradient_note": ""},
    ]:
        with pytest.raises(TransactionError) as e:
            m.edit("x", **kw)
        assert e.value.code == "edit.invalid", kw
    tx = m.edit("ok", author="a")
    assert isinstance(tx, transaction.Transaction)
    with pytest.raises(TransactionError):
        tx.commit_id  # noqa: B018


# --------------------------------------------------------------------------- verifiers


class Recorder:
    name = "recorder"
    version = "2"
    kind = "sampled"

    def __init__(self, status: str = "pass") -> None:
        self.status = status
        self.seen: list[VerifyContext] = []

    def __call__(self, ctx: VerifyContext) -> VerifierResult:
        self.seen.append(ctx)
        return VerifierResult(self.status, ("looked",))  # type: ignore[arg-type]


def test_custom_verifier_sees_changed_and_previous(store: Store) -> None:
    m = tracked(store)
    old = arah.records(m)["w"]
    v = Recorder()
    with m.edit("checked", author="a", verifiers=[structural_claims, v]) as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
        tx.delete("b")
    (ctx,) = v.seen
    assert ctx.model is m
    assert ctx.changed["w"] is arah.records(m)["w"]
    assert ctx.changed["b"] is None
    assert ctx.previous["w"] is old
    out = store.commit(tx.commit_id).checks.verifiers
    assert [(o.name, o.version, o.kind, o.status) for o in out] == [
        ("structural_claims", "2", "structural", "pass"),
        ("recorder", "2", "sampled", "pass"),
    ]
    m2_store = store
    fail = Recorder("fail")

    def run() -> None:
        with m.edit("refused", author="a", verifiers=[fail]) as tx:
            tx.overlay("w", (0, 1), full(5.0), why="x")

    e = assert_refused(m2_store, m, run, "edit.claims")
    assert "looked" in str(e)


def test_verifier_result_is_validated() -> None:
    with pytest.raises(TransactionError):
        VerifierResult("maybe")  # type: ignore[arg-type]
    with pytest.raises(TransactionError):
        VerifierResult("pass", ("",))
    assert VerifierResult("pass", ["a"]).findings == ("a",)  # type: ignore[arg-type]
    with pytest.raises(TransactionError):
        CommitLimits(max_json_object_bytes=0)
    with pytest.raises(TransactionError):
        CommitLimits(max_changed_tensors=-1)


# --------------------------------------------------------------------------- the label


def test_gradient_label_from_the_tracker(store: Store) -> None:
    m = tracked(store)
    assert store.commit(tracker_of(m).head or "").gradient.label == "unknown"
    with m.edit("declared", author="a", gradient_note="nudged by one SGD step offline") as tx:
        tx.overlay("w", (0, 0), full(2.0), why="x")
    g = store.commit(tx.commit_id).gradient
    assert (g.label, g.declared_note) == ("declared", "nudged by one SGD step offline")
    m(torch.ones(1, 4)).sum().backward()
    with m.edit("after backward", author="a") as tx:
        tx.overlay("w", (0, 1), full(2.0), why="x")
    g = store.commit(tx.commit_id).gradient
    assert g.label == "detected"
    assert g.hook_events > 0
    assert g.grad_present == ("b", "w")
    assert tracker_of(m).hook_events == 0  # reset by the commit
    m.zero_grad(set_to_none=True)
    with m.edit("clean again", author="a") as tx:
        tx.overlay("w", (0, 2), full(2.0), why="x")
    assert store.commit(tx.commit_id).gradient.label == "unknown"


# --------------------------------------------------------------------------- reflog


def test_reflog_subject_bounded_full_why_kept(store: Store) -> None:
    m = tracked(store)
    why = "\n  " + "x" * 10_000 + "\nsecond line"
    with m.edit(why, author="a") as tx:
        tx.overlay("w", (0, 0), full(2.0), why="x")
    assert store.commit(tx.commit_id).why == why
    entry = store.reflog("main")[0]
    assert len(entry.message) <= MESSAGE_MAX
    assert entry.message.startswith("commit: xxx")
    assert entry.message.endswith(transaction._SUBJECT_CUT)
    assert "second line" not in entry.message


# --------------------------------------------------------------------------- floating point


def test_commit_probes_the_pool_once(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    m = tracked(store, Deep())
    counts = {"pool": 0}
    real = _fpenv._pool_ok

    def pool() -> bool:
        counts["pool"] += 1
        return real()

    with m.edit("many modified tensors", author="a") as tx:
        for i in range(50):
            tx.overlay(f"a.b.w{i}", (0,), full(-1.0), why="x")
        monkeypatch.setattr(_fpenv, "_pool_ok", pool)
    monkeypatch.undo()
    assert sum(c.change == "modified" for c in tx.changes.values()) == 50
    assert counts["pool"] == 1


# --------------------------------------------------------------------------- scale


def test_root_commit_of_90k_tensors_has_several_changes_parts(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = nn.Module()
    decls = {}
    for i in range(300):
        sub = nn.Module()
        for j in range(300):
            sub.register_parameter(f"p{j}", nn.Parameter(torch.zeros(1)))
            decls[f"m{i}.p{j}"] = None
        root.add_module(f"m{i}", sub)
    one = weight(zeros([1]), why="zero", author="a")
    author(root, dict.fromkeys(decls, one))
    track(root, store)
    with edit(root, "a very wide model", author="a", drift_check="fast") as tx:
        pass
    c = store.commit(tx.commit_id)
    assert len(c.changes) >= 2
    assert len(tx.changes) == 90_000
    names = [n for oid in c.changes for n in store.changes(oid).tensors]
    assert names == sorted(names)
    assert len(names) == 90_000
    assert len(tracker_of(root).committed) == 90_000

    # A 1-tensor fast commit touches only O(changed) objects and never walks the whole model.
    def obj_files() -> int:
        return sum(1 for p in (store.root / "objects").rglob("*") if p.is_file())

    before = obj_files()
    _no_whole_model_work(monkeypatch)
    with edit(root, "one tensor fast", author="a", drift_check="fast") as tx2:
        tx2.overlay("m150.p150", (0,), full(3.5), why="tune one")
    with edit(root, "second tensor fast", author="a", drift_check="fast") as tx3:
        tx3.overlay("m150.p150", (0,), full(4.5), why="tune again")
    monkeypatch.undo()
    assert list(tx2.changes) == ["m150.p150"]
    assert tx2.changes["m150.p150"].max_abs_delta == 3.5
    assert list(tx3.changes) == ["m150.p150"]
    assert tx3.changes["m150.p150"].max_abs_delta == 1.0
    # Two 1-tensor commits write exactly 2 * (1 record + 2 trees + 1 changes + 1 commit) = 10 files.
    assert obj_files() - before == 10
    sub_oid = store.tree(store.commit(tx3.commit_id).tree).entries["m150"]
    assert isinstance(sub_oid, str)
    leaf = store.tree(sub_oid).entries["p150"]
    assert not isinstance(leaf, str)
    assert leaf.record == tracker_of(root).committed["m150.p150"][1]


# --------------------------------------------------------------------------- concurrency

_RACER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    import torch
    import arah
    from arah import weight
    from arah.claims import exact
    from arah.edit.tracking import track
    from arah.errors import StoreConflictError
    from arah.recipe import full, zeros
    from arah.store import Store

    class Net(arah.Module):
        def __init__(self):
            super().__init__()
            self.w = weight(full(1.0, [4, 4]), why="ones", author="a", claims=[exact("all ones")])
            self.b = weight(zeros([4]), why="no offset", author="a")

    proj, me, other = sys.argv[1:4]
    store = Store.open(proj)
    m = Net()
    track(m, store)
    before = m.w.detach().clone()
    try:
        with m.edit("racer " + me, author=me) as tx:
            tx.overlay("w", (0, 0), full(float(len(me))), why="race")
            Path(proj, "ready-" + me).touch()
            deadline = time.monotonic() + 120
            while not Path(proj, "ready-" + other).exists():
                assert time.monotonic() < deadline, "the other racer never arrived"
                time.sleep(0.01)
        print("WON", tx.commit_id)
    except StoreConflictError as e:
        same = torch.equal(m.w, before) and arah.records(m)["w"].recipe.overlays == ()
        print("CONFLICT", e.code, same)
    """
)


def test_two_processes_racing_on_one_branch(store: Store) -> None:
    m = tracked(store)
    del m
    proj = str(store.root.parent)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _RACER, proj, me, other],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for me, other in (("one", "three"), ("three", "one"))
    ]
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=300)
        assert p.returncode == 0, err
        outs.append(out.split())
    won = [o for o in outs if o[0] == "WON"]
    lost = [o for o in outs if o[0] == "CONFLICT"]
    assert (len(won), len(lost)) == (1, 1), outs
    assert lost[0][1:] == ["store.conflict", "True"]
    assert store.branches()["main"] == won[0][1]


# --------------------------------------------------------------------------- cuda


@pytest.mark.cuda
def test_cuda_model_commit(store: Store) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    m = Net().to("cuda")
    tracked(store, m)
    with m.edit("on the gpu", author="a") as tx:
        tx.overlay("w", (0, 0), full(4.0), why="x")
    assert m.w.device.type == "cuda"
    assert m.w[0, 0].item() == 4.0
    ch = tx.changes["w"]
    assert (ch.change, ch.changed, ch.max_abs_delta) == ("modified", 1, 3.0)
    assert drift(m) == []
    before = model_state(m)

    def run() -> None:
        with m.edit("refused", author="a", limits=CommitLimits(max_changed_tensors=0)) as tx:
            tx.overlay("w", (1, 1), full(4.0), why="x")

    with pytest.raises(TransactionError):
        run()
    assert_state(m, before)


# --------------------------------------------------------------------------- the commit point


def _assert_committed(store: Store, m: nn.Module, value: float) -> None:
    """The model kept the new bits, the tracker follows the branch, and editing goes on."""
    assert m.w[0, 0].item() == value
    head = store.branches()["main"]
    assert tracker_of(m).head == head
    assert not tracker_of(m).dirty
    assert (
        store.flat_tree(store.commit(head or "").tree)["w"].record
        == (tracker_of(m).committed["w"][1])
    )
    with m.edit("next", author="a") as tx:
        tx.overlay("w", (3, 3), full(9.0), why="go on")
    assert store.branches()["main"] == tx.commit_id


@pytest.mark.parametrize("failure", ["durability", "interrupt"])
def test_failure_after_the_ref_moved_keeps_the_commit(
    store: Store, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    m = tracked(store)
    real = Store.update_ref

    def moved_then_failed(self: Store, *a: Any, **k: Any) -> None:
        real(self, *a, **k)
        if failure == "durability":
            raise StoreError("simulated directory fsync failure", code="store.durability")
        raise KeyboardInterrupt

    monkeypatch.setattr(Store, "update_ref", moved_then_failed)
    expected = StoreError if failure == "durability" else KeyboardInterrupt
    with pytest.raises(expected) as e, m.edit("x", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    monkeypatch.undo()
    assert tx.state == "committed"
    assert tx.commit_id == store.branches()["main"]
    if failure == "durability":
        assert any("recorded" in n and "durable" in n for n in e.value.__notes__)
    _assert_committed(store, m, 5.0)


def _interrupt_after_update_ref(m: nn.Module, k: int, value: float) -> tuple[bool, Any]:
    """Commit one overlay, raising KeyboardInterrupt at the ``k``-th line event of
    ``Transaction._commit``, ``Transaction._finish`` or ``Tracker.mark_committed`` after
    ``update_ref`` returned. Returns (fired, tx)."""
    real = Store.update_ref
    codes = {
        transaction.Transaction._commit.__code__,
        transaction.Transaction._finish.__code__,
        tracking.Tracker.mark_committed.__code__,
    }
    state = {"returned": False, "seen": 0, "fired": False}

    def tracing_update_ref(self: Store, *a: Any, **kw: Any) -> None:
        real(self, *a, **kw)
        state["returned"] = True

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code not in codes:
            return None
        if event == "line" and state["returned"] and not state["fired"]:
            if state["seen"] == k:
                state["fired"] = True
                raise KeyboardInterrupt
            state["seen"] += 1
        return tracer

    Store.update_ref = tracing_update_ref  # type: ignore[method-assign]
    sys.settrace(tracer)
    try:
        with m.edit(f"line {k}", author="a") as tx:
            tx.overlay("w", (0, 0), full(value), why="x")
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
        Store.update_ref = real  # type: ignore[method-assign]
    assert state["returned"]
    return bool(state["fired"]), tx


def test_interrupt_at_every_line_after_update_ref(store: Store) -> None:
    m = tracked(store)
    k = 0
    while True:
        fired, tx = _interrupt_after_update_ref(m, k, float(10 + k))
        commit = tx.commit_id
        assert tx.state == "committed", k
        assert commit == store.branches()["main"], k
        assert m.w[0, 0].item() == float(10 + k), k
        assert tracker_of(m).head == commit, k
        assert not tracker_of(m).dirty, k
        assert list(tx.changes) == ["w"], k
        assert len(tx.change_parts) == 1, k
        assert (
            store.flat_tree(store.commit(commit).tree)["w"].record
            == tracker_of(m).committed["w"][1]
        ), k
        if not fired:
            break
        k += 1
    assert k >= 10  # commit point, _finish, and every line of Tracker.mark_committed
    _assert_committed(store, m, float(10 + k))


def test_interrupt_in_sync_hooks_does_not_reread_store_or_mark_dirty(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once past at.keep(), _ref_guard never re-reads store.branches(), so an I/O error
    there cannot mark a committed tracker dirty."""
    m = tracked(store)

    def interrupt_sync(self: Any, model: nn.Module, *, prune: bool = True) -> None:
        raise KeyboardInterrupt

    def broken_branches(self: Store) -> dict[str, str | None]:
        raise StoreError("simulated I/O error on branches()", code="store.io")

    with pytest.raises(KeyboardInterrupt), m.edit("x", author="a") as tx:  # noqa: PT012
        tx.overlay("w", (0, 0), full(5.0), why="x")
        monkeypatch.setattr(tracking.Tracker, "sync_hooks", interrupt_sync)
        monkeypatch.setattr(Store, "branches", broken_branches)
    monkeypatch.undo()
    assert tx.state == "committed"
    assert tx.commit_id == store.branches()["main"]
    assert tracker_of(m).head == tx.commit_id
    assert not tracker_of(m).dirty
    assert tracker_of(m).needs_sync
    _assert_committed(store, m, 5.0)


@pytest.mark.parametrize("mode", ["durability", "interrupt_reflog", "interrupt_ancestry"])
def test_race_another_writer_advances_branch_after_update_ref_keeps_commit(
    store: Store, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Process A moves head0 -> commit_A, Process B advances commit_A -> commit_B, then A's
    update_ref fails with store.durability or KeyboardInterrupt: A must keep commit_A."""
    m = tracked(store)
    head0 = store.branches()["main"]
    assert head0 is not None
    real = Store.update_ref
    seen: dict[str, str] = {}

    def push_other_commit(parent_oid: str, idx: int) -> str:
        parent = store.commit(parent_oid)
        c = arah.store.Commit(
            (parent_oid,),
            parent.tree,
            parent.model_class,
            f"other writer {idx}",
            None,
            "other",
            parent.time_ns + idx + 1,
            parent.environment,
            store.genesis,
            parent.gradient,
            parent.harness,
            parent.checks,
            (),
            (),
            {},
        )
        oid = store.put_json(c)
        real(
            store, "main", oid, expected=parent_oid, author="other", message=f"commit: other {idx}"
        )
        return oid

    def raced_update_ref(
        self: Store, branch: str, new: str, *, expected: str | None, author: str, message: str
    ) -> None:
        real(self, branch, new, expected=expected, author=author, message=message)
        seen["commit_A"] = new
        n_ahead = 55 if mode == "interrupt_ancestry" else 1
        cur = new
        for i in range(n_ahead):
            cur = push_other_commit(cur, i)
        seen["commit_B"] = cur
        if mode == "durability":
            raise StoreError("simulated dir fsync failure", code="store.durability")
        raise KeyboardInterrupt

    monkeypatch.setattr(Store, "update_ref", raced_update_ref)
    expected_exc = StoreError if mode == "durability" else KeyboardInterrupt
    with pytest.raises(expected_exc) as e, m.edit("raced commit", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    monkeypatch.undo()
    assert tx.state == "committed"
    assert tx.commit_id == seen["commit_A"]
    assert m.w[0, 0].item() == 5.0
    assert tracker_of(m).head == seen["commit_A"]
    assert not tracker_of(m).dirty
    assert store.branches()["main"] == seen["commit_B"]
    assert any("recorded" in n for n in e.value.__notes__)


def test_interrupt_before_ref_rename_still_rolls_back(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If KeyboardInterrupt fires inside update_ref BEFORE os.replace, the model rolls back."""
    m = tracked(store)
    head0 = store.branches()["main"]
    before = model_state(m)

    def interrupt_before_rename(self: Store, *a: Any, **kw: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Store, "update_ref", interrupt_before_rename)
    with pytest.raises(KeyboardInterrupt), m.edit("interrupted before rename", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x")
    monkeypatch.undo()
    assert tx.state == "failed"
    assert_state(m, before)
    assert tracker_of(m).head == head0
    assert store.branches()["main"] == head0
    assert not tracker_of(m).dirty


def test_hook_sync_failure_after_the_commit_is_a_note(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = tracked(store)

    def broken(self: Any, model: nn.Module, *, prune: bool = True) -> None:
        raise RuntimeError("hooks are broken")

    with pytest.warns(RuntimeWarning, match="hooks are broken"), m.edit("x", author="a") as tx:  # noqa: PT031
        tx.overlay("w", (0, 0), full(5.0), why="x")
        tx.author("b", weight(zeros([4]), why="frozen now", author="a", requires_grad=False))
        monkeypatch.setattr(tracking.Tracker, "sync_hooks", broken)  # after the entry checks
    monkeypatch.undo()
    assert tx.state == "committed"
    assert any("hooks are broken" in n for n in tx.notes)
    assert tracker_of(m).head == tx.commit_id == store.branches()["main"]
    assert tracker_of(m).needs_sync
    with m.edit("next", author="a") as tx2:
        tx2.overlay("w", (1, 1), full(5.0), why="x")
    assert not tracker_of(m).needs_sync
    assert tx2.notes == ()


# --------------------------------------------------------------------------- claims carried


def _with_overlay_claim(store: Store) -> tuple[nn.Module, Any]:
    m = tracked(store)
    c = exact("w[0,0] is five")
    with m.edit("claimed overlay", author="a") as tx:
        tx.overlay("w", (0, 0), full(5.0), why="x", claims=[c])
    return m, c


def test_replace_dropping_an_overlay_claim_refused_withdraw_accepted(store: Store) -> None:
    m, c = _with_overlay_claim(store)

    def drop() -> None:
        with m.edit("drop the overlay", author="a") as tx:
            tx.replace("w", dataclasses.replace(tx.current("w"), overlays=()))

    e = assert_refused(store, m, drop, "edit.claims")
    assert "w[0,0] is five" in str(e)
    assert "(overlay 0)" in str(e)
    (own,) = arah.records(m)["w"].claims
    with m.edit("drop it, withdrawing its claim", author="a") as tx:
        tx.replace(
            "w",
            dataclasses.replace(tx.current("w"), overlays=()),
            claims=[own, c.withdraw("the overlay is gone")],
        )
    assert arah.records(m)["w"].recipe.overlays == ()
    assert m.w[0, 0].item() == 1.0


def test_redeclaration_dropping_an_overlay_claim_refused(store: Store) -> None:
    m, _ = _with_overlay_claim(store)
    (own,) = arah.records(m)["w"].claims

    def redeclare() -> None:
        with m.edit("re-declare", author="a") as tx:
            tx.author("w", weight(full(1.0, [4, 4]), why="ones", author="a", claims=[own]))

    assert_refused(store, m, redeclare, "edit.claims")


def test_dropped_claims_refused_even_without_verifiers(store: Store) -> None:
    m, _ = _with_overlay_claim(store)

    def drop() -> None:
        with m.edit("no verifiers", author="a", verifiers=()) as tx:
            tx.replace("w", dataclasses.replace(tx.current("w"), overlays=()))

    assert_refused(store, m, drop, "edit.claims")


def test_delete_with_claims_needs_a_withdraw_reason(store: Store) -> None:
    m = tracked(store)

    def plain_delete() -> None:
        with m.edit("delete", author="a") as tx:
            tx.delete("w")

    e = assert_refused(store, m, plain_delete, "edit.claims")
    assert "withdraw=reason" in str(e)
    with m.edit("drop the bias", author="a") as tx:  # no claims: no reason needed
        tx.delete("b")
    with pytest.raises(TransactionError) as err, m.edit("blank", author="a") as tx:
        tx.delete("w", withdraw=" ")
    assert err.value.code == "edit.staging"
    with m.edit("delete w", author="a") as tx:
        tx.delete("w", withdraw="replaced by a learned-free lookup")
    (outcome,) = store.commit(tx.commit_id).checks.verifiers
    assert outcome.status == "pass"
    assert outcome.findings == (
        "w: deleted, withdrawing 1 claim(s): replaced by a learned-free lookup",
    )


# --------------------------------------------------------------------------- the fast path


def _as_a_full_rebuild(store: Store, m: nn.Module) -> None:
    """The branch head's tree and the tracker are exactly what a full rebuild gives."""
    live = tracking.live_tree_entries(store, m)
    want, _ = build_trees(live)
    assert store.commit(store.branches()["main"] or "").tree == want
    t = tracker_of(m)
    assert {n: oid for n, (_, oid) in t.committed.items()} == {n: e.record for n, e in live.items()}
    assert t.state.index is not None
    assert t.state.index.matches(m)


def _no_whole_model_work(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*a: object, **k: object) -> object:
        raise AssertionError("the fast path walked the whole model")

    for name in ("audit", "drift_report", "_groups", "records", "_slot_index", "build_trees"):
        monkeypatch.setattr(transaction, name, forbidden)
    monkeypatch.setattr(tracking, "live_state", forbidden)
    monkeypatch.setattr(tracking.Tracker, "sync_hooks", forbidden)


def test_fast_commit_does_no_whole_model_work(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = tracked(store, Deep())
    _no_whole_model_work(monkeypatch)
    with m.edit("fast one", author="a", drift_check="fast") as tx:
        tx.overlay("a.b.w7", (1,), full(70.0), why="x")
    with m.edit("fast two", author="a", drift_check="fast") as tx2:
        tx2.overlay("a.b.w7", (2,), full(71.0), why="x")
        tx2.replace("a.b.w8", arah.Recipe.of(full(8.5, [3]), why="y", author="a"))
    monkeypatch.undo()
    assert m.a.b.w7.tolist() == [7.0, 70.0, 71.0]
    ch = tx2.changes["a.b.w7"]
    assert (ch.change, ch.changed, dict(ch.overlays)) == (
        "modified",
        1,
        {"kept": 1, "added": 1, "removed": 0},
    )
    assert store.commit(tx2.commit_id).checks.drift_check == "fast"
    _as_a_full_rebuild(store, m)


def test_fast_delete_and_requires_grad_change(store: Store) -> None:
    m = tracked(store, Deep())
    with m.edit("fast delete", author="a", drift_check="fast") as tx:
        tx.delete("a.b.w3")
        tx.author("a.b.w4", weight(full(4.0, [3]), why="frozen", author="a", requires_grad=False))
    assert tx.changes["a.b.w3"].change == "deleted"
    assert not m.a.b.w4.requires_grad
    _as_a_full_rebuild(store, m)
    flat = store.flat_tree(store.commit(tx.commit_id).tree)
    assert "a.b.w3" not in flat
    assert flat["a.b.w4"].requires_grad is False


def test_fast_tied_and_tie_delete(store: Store) -> None:
    m = tracked(store, Tied())
    with m.edit("fast tied", author="a", drift_check="fast") as tx:
        tx.overlay("enc.weight", (0, 0), full(2.0), why="x")
    _as_a_full_rebuild(store, m)
    assert store.flat_tree(store.commit(tx.commit_id).tree)["enc.weight"].aliases == ("dec.weight",)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("half a tie", author="a", drift_check="fast") as tx,
    ):
        tx.delete("enc.weight")  # the whole-model checks run: dec.weight is left unauthored
    assert e.value.code == "edit.audit"


def test_fast_path_falls_back_when_the_model_changed(store: Store) -> None:
    m = tracked(store)

    def fast_edit() -> None:
        with m.edit("fast", author="a", drift_check="fast") as tx:
            tx.overlay("w", (0, 0), full(5.0), why="x")

    with torch.no_grad():
        m.b.add_(1.0)  # a counted in-place write between commits
    assert_refused(store, m, fast_edit, "edit.drift")
    with torch.no_grad():
        m.b.sub_(1.0)
    m.junk = torch.zeros(1)  # loose state between commits
    assert_refused(store, m, fast_edit, "edit.audit")
    del m.junk
    m.w.requires_grad_(False)  # changes the tree entry: the full path records it
    fast_edit()
    _as_a_full_rebuild(store, m)
    assert store.flat_tree(store.commit(store.branches()["main"] or "").tree)[
        "w"
    ].requires_grad is (False)


def test_fast_path_does_not_see_data_writes_full_does(store: Store) -> None:
    """The documented contract: a write through ``.data`` bumps no version counter, so only
    ``drift_check="full"`` (a digest of every tensor) sees it."""
    m = tracked(store)
    m.b.data[0] = 3.0

    def full_edit() -> None:
        with m.edit("full", author="a", drift_check="full") as tx:
            tx.overlay("w", (0, 0), full(5.0), why="x")

    assert_refused(store, m, full_edit, "edit.drift")
    m.b.data[0] = 0.0


def test_fast_path_after_a_refused_commit(store: Store) -> None:
    m = tracked(store, Wide())

    def spike() -> None:
        with m.edit("spike", author="a", on_alarm="block", drift_check="fast") as tx:
            tx.overlay("w", (3,), full(1000.0), why="spike")

    assert_refused(store, m, spike, "edit.alarm")
    with m.edit("small", author="a", drift_check="fast") as tx:  # rolled back: full path
        tx.overlay("w", slice(0, 1000), full(2.0), why="dense")
    with m.edit("small again", author="a", drift_check="fast") as tx:
        tx.overlay("v", slice(0, 1000), full(2.0), why="dense")
    _as_a_full_rebuild(store, m)


def test_fast_path_gradient_label(store: Store) -> None:
    m = tracked(store)
    m(torch.ones(1, 4)).sum().backward()
    with m.edit("after backward", author="a", drift_check="fast") as tx:
        tx.overlay("w", (0, 1), full(2.0), why="x")
    assert store.commit(tx.commit_id).gradient.label == "detected"
    m.zero_grad(set_to_none=True)
    with m.edit("clean", author="a", drift_check="fast", gradient_note="none, honestly") as tx:
        tx.overlay("w", (0, 2), full(2.0), why="x")
    g = store.commit(tx.commit_id).gradient
    assert (g.label, g.hook_events, g.grad_present_total) == ("declared", 0, 0)
    p = next(iter(m.parameters()))
    p.grad = torch.zeros_like(p)  # a manual .grad, no hook fires
    with m.edit("manual grad", author="a", drift_check="fast") as tx:
        tx.overlay("w", (0, 3), full(2.0), why="x")
    assert store.commit(tx.commit_id).gradient.label == "detected"


def test_fast_tied_staged_under_alias_and_empty_commit(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = tracked(store, Tied())
    _no_whole_model_work(monkeypatch)
    with m.edit("alias overlay", author="a", drift_check="fast") as tx:
        tx.overlay("dec.weight", (0, 0), full(3.0), why="via alias")
    with m.edit("alias replace", author="a", drift_check="fast") as tx2:
        tx2.replace(
            "dec.weight",
            arah.Recipe.of(full(4.0, [3, 3]), why="replaced via alias", author="a"),
        )
    with m.edit("empty fast", author="a", drift_check="fast", allow_empty=True) as tx3:
        pass
    monkeypatch.undo()
    assert list(tx.changes) == ["enc.weight"]
    assert list(tx2.changes) == ["enc.weight"]
    assert dict(tx3.changes) == {}
    assert store.commit(tx3.commit_id).tree == store.commit(tx2.commit_id).tree
    _as_a_full_rebuild(store, m)
    assert store.flat_tree(store.commit(tx3.commit_id).tree)["enc.weight"].aliases == (
        "dec.weight",
    )


# --------------------------------------------------------------------------- fix round 2


def test_full_commit_syncs_hooks_for_unfrozen_and_new_parameters(store: Store) -> None:
    """C3: full-path commits must always sync hooks for parameters unfrozen or added
    before the commit."""

    class Frozen(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.0, [4]), why="frozen", author="a", requires_grad=False)

    m = Frozen()
    t = track(m, store)
    assert t.hooked == 0
    with m.edit("root", author="a"):
        pass
    assert t.hooked == 0

    # Case A: parameter unfrozen before commit (rg_before is already True).
    m.w.requires_grad_(True)
    with m.edit("unfrozen", author="a", allow_empty=True):
        pass
    assert t.hooked == 1
    # autograd.grad does not populate .grad, so only the hook detects it.
    torch.autograd.grad(m.w.sum(), (m.w,))
    assert m.w.grad is None
    with m.edit("after grad on unfrozen", author="a") as tx:
        tx.overlay("w", (0,), full(2.0), why="x")
    g = store.commit(tx.commit_id).gradient
    assert g.label == "detected"
    assert g.hook_events > 0

    # Case B: newly registered parameter authored in commit.
    m.register_parameter("extra", nn.Parameter(torch.zeros(2)))
    with m.edit("add extra", author="a") as tx2:
        tx2.author("extra", weight(full(3.0, [2]), why="new param", author="a"))
    assert t.hooked == 2
    torch.autograd.grad(m.extra.sum(), (m.extra,))
    assert m.extra.grad is None
    with m.edit("after grad on extra", author="a") as tx3:
        tx3.overlay("extra", (0,), full(4.0), why="y")
    g2 = store.commit(tx3.commit_id).gradient
    assert g2.label == "detected"
    assert g2.hook_events > 0


def test_model_index_detects_buffer_grad_zero_elem_dtype_and_data_view_swaps(
    store: Store,
) -> None:
    """I1: ModelIndex must detect buffer requires_grad, 0-element dtype changes, and
    same-data_ptr .data view/reshape/transpose swaps."""

    class Rich(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(from_fn(ramp, [4, 4]), why="non-symmetric 4x4", author="a")
            self.buf = buffer(full(1.0, [4]), why="buf", author="a")
            self.empty = weight(zeros([0]), why="zero-elem", author="a")

    m = tracked(store, Rich())
    idx = tracker_of(m).state.index
    assert idx is not None
    assert idx.matches(m)

    # 1. Buffer requires_grad_(True)
    m.buf.requires_grad_(True)
    assert not idx.matches(m)
    with m.edit("buf requires grad", author="a", drift_check="fast", allow_empty=True) as tx:
        pass
    assert store.flat_tree(store.commit(tx.commit_id).tree)["buf"].requires_grad is True
    _as_a_full_rebuild(store, m)
    idx = tracker_of(m).state.index
    assert idx is not None

    # 2. 0-element tensor dtype conversion via .double() (data_ptr() == 0 before and after)
    assert m.empty.data_ptr() == 0
    m.empty.data = m.empty.data.to(torch.float64)
    assert m.empty.data_ptr() == 0
    assert not idx.matches(m)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("fast after 0-elem dtype", author="a", drift_check="fast", allow_empty=True),
    ):
        pass
    assert e.value.code == "edit.drift"
    m.empty.data = m.empty.data.to(torch.float32)
    assert idx.matches(m)

    # Also test m_zero.double() directly on a 0-element model
    class ZeroOnly(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.z = weight(zeros([0]), why="zero-elem", author="a")

    s_z_dir = store.root.parent / "proj_zero_double"
    s_z_dir.mkdir(exist_ok=True)
    with Store.init(s_z_dir) as s_z:
        mz = tracked(s_z, ZeroOnly())
        z_idx = tracker_of(mz).state.index
        assert z_idx is not None
        assert z_idx.matches(mz)
        assert mz.z.data_ptr() == 0
        mz.double()
        assert mz.z.data_ptr() == 0
        assert not z_idx.matches(mz)
        with (
            pytest.raises(TransactionError) as ez,
            mz.edit("after double", author="a", drift_check="fast", allow_empty=True),
        ):
            pass
        assert ez.value.code == "edit.drift"

    # 3. Same-data_ptr .data view(int32) on a non-grad tensor and view(float16) on a grad param
    m.buf.requires_grad_(False)
    with m.edit("buf grad off", author="a", drift_check="fast", allow_empty=True):
        pass
    idx = tracker_of(m).state.index
    assert idx is not None
    buf_ptr = m.buf.data_ptr()
    orig_buf = m.buf.data
    m.buf.data = orig_buf.view(torch.int32)
    assert m.buf.data_ptr() == buf_ptr
    assert not idx.matches(m)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("fast after int32 view", author="a", drift_check="fast", allow_empty=True),
    ):
        pass
    assert e.value.code == "edit.drift"
    m.buf.data = orig_buf
    assert idx.matches(m)

    ptr_before = m.w.data_ptr()
    orig_data = m.w.data
    m.w.data = orig_data.view(torch.float16)
    assert m.w.data_ptr() == ptr_before
    assert not idx.matches(m)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("fast after float16 view", author="a", drift_check="fast", allow_empty=True),
    ):
        pass
    assert e.value.code == "edit.drift"
    m.w.data = orig_data
    assert idx.matches(m)

    # 4. Same-data_ptr .data reshape(2, 8)
    m.w.data = orig_data.reshape(2, 8)
    assert m.w.data_ptr() == ptr_before
    assert not idx.matches(m)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("fast after reshape", author="a", drift_check="fast", allow_empty=True),
    ):
        pass
    assert e.value.code == "edit.drift"
    m.w.data = orig_data
    assert idx.matches(m)

    # 5. Same-data_ptr, same-shape .data transpose (.T)
    m.w.data = orig_data.T
    assert m.w.data_ptr() == ptr_before
    assert m.w.shape == orig_data.shape
    assert not idx.matches(m)
    with (
        pytest.raises(TransactionError) as e,
        m.edit("fast after transpose", author="a", drift_check="fast", allow_empty=True),
    ):
        pass
    assert e.value.code == "edit.drift"
    m.w.data = orig_data
    assert idx.matches(m)


def test_model_index_does_not_leak_tracked_model(store: Store) -> None:
    """I2: ModelIndex._structure must never hold strong nn.Module references."""
    m = Net()
    t = track(m, store)
    with m.edit("root", author="a"):
        pass
    with m.edit("fast", author="a", drift_check="fast") as tx:
        tx.overlay("w", (0, 0), full(2.0), why="x")
    assert t.state.index is not None
    mref = weakref.ref(m)
    del m, tx
    gc.collect()
    assert mref() is None
    assert t.head is not None


def test_extensions_nested_mutation_in_body_does_not_affect_commit(store: Store) -> None:
    """I3: mutating caller's nested extensions dict or tx.extensions inside with cannot
    corrupt the validated snapshot."""
    m = tracked(store)
    ext: dict[str, Any] = {"phase8.ledger": {"steps": [1, 2]}}
    with m.edit("ext snapshot", author="a", extensions=ext, allow_empty=True) as tx:
        ext["phase8.ledger"]["steps"].append(object())
        ext["badkey"] = 1
        tx.extensions["phase8.ledger"]["steps"].append(999)
    assert tx.extensions == {"phase8.ledger": {"steps": [1, 2]}}
    assert store.commit(tx.commit_id).extensions == {"phase8.ledger": {"steps": [1, 2]}}


def test_out_of_band_record_edit_fails_immediately_on_enter(store: Store) -> None:
    """M2: pre-existing out-of-band record edits must fail on __enter__ consistently both
    before and after a commit (when ModelIndex is populated)."""
    # After a commit (tracker.state.index is not None)
    m = tracked(store)
    assert tracker_of(m).state.index is not None
    author(m, "b", weight(full(2.0, [4]), why="oob", author="a"))
    entered = False
    with pytest.raises(TransactionError) as e, m.edit("should fail on enter", author="a"):
        entered = True
    assert not entered
    assert e.value.code == "edit.out_of_band"

    # After fresh track on existing branch (tracker.state.index is None)
    m2 = Net()
    track(m2, store)
    assert tracker_of(m2).state.index is None
    author(m2, "b", weight(full(2.0, [4]), why="oob", author="a"))
    entered2 = False
    with pytest.raises(TransactionError) as e2, m2.edit("should fail on enter", author="a"):
        entered2 = True
    assert not entered2
    assert e2.value.code == "edit.out_of_band"


@pytest.mark.parametrize("drift_check", ["full", "fast"])
def test_custom_verifier_mutating_model_refused_and_rolled_back(
    store: Store, drift_check: str
) -> None:
    """M3: if a custom verifier mutates the model, the commit is refused (edit.out_of_band)
    and staged changes are rolled back."""

    class MutatingVerifier:
        name = "mutator"
        version = "1"

        def __init__(self, target: str) -> None:
            self.target = target

        def __call__(self, ctx: VerifyContext) -> VerifierResult:
            t = getattr(ctx.model, self.target)
            with torch.no_grad():
                t.add_(1.0)
            return VerifierResult("pass")

    m = tracked(store)
    head = store.branches()["main"]
    files = object_files(store)

    # Mutating an untouched tensor (m.b)
    with (
        pytest.raises(TransactionError) as e,
        m.edit(
            "bad verifier",
            author="a",
            drift_check=drift_check,  # type: ignore[arg-type]
            verifiers=[structural_claims, MutatingVerifier("b")],
        ) as tx,
    ):
        tx.overlay("w", (0, 0), full(5.0), why="x")
    assert e.value.code == "edit.out_of_band"
    assert m.w[0, 0].item() == 1.0  # staged overlay rolled back
    assert object_files(store) == files
    assert store.branches()["main"] == head
    assert not tracker_of(m).dirty
    with torch.no_grad():
        m.b.sub_(1.0)  # undo the verifier's own mutation to m.b

    # Mutating a staged tensor (m.w): rolled back completely by _atomic
    before = model_state(m)
    with (
        pytest.raises(TransactionError) as e2,
        m.edit(
            "bad verifier on staged",
            author="a",
            drift_check=drift_check,  # type: ignore[arg-type]
            verifiers=[structural_claims, MutatingVerifier("w")],
        ) as tx2,
    ):
        tx2.overlay("w", (0, 0), full(5.0), why="x")
    assert e2.value.code == "edit.out_of_band"
    assert_state(m, before)
    assert object_files(store) == files
    assert store.branches()["main"] == head


@pytest.mark.parametrize("drift_check", ["full", "fast"])
def test_tied_tensor_delete_both_directions(store: Store, drift_check: str) -> None:
    """M4: deleting the non-owning slot of a tie succeeds in both directions (whether the
    canonical slot or an alias slot owns the record), preserving claims and updating schema."""

    # Direction 1: enc owns the record (with a claim); delete dec.weight.
    class TiedEncOwns(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(3, 3, bias=False)
            self.dec = nn.Linear(3, 3, bias=False)
            self.dec.weight = self.enc.weight
            author(
                self,
                "enc.weight",
                weight(full(0.5, [3, 3]), why="tied", author="a", claims=[exact("tied half")]),
            )

    m1 = tracked(store, TiedEncOwns())
    with m1.edit("drop dec alias", author="a", drift_check=drift_check) as tx1:  # type: ignore[arg-type]
        tx1.delete("dec.weight")
    assert "dec.weight" not in dict(m1.named_parameters())
    assert "enc.weight" in dict(m1.named_parameters())
    flat1 = store.flat_tree(store.commit(tx1.commit_id).tree)
    assert list(flat1) == ["enc.weight"]
    assert flat1["enc.weight"].aliases == ()
    assert len(arah.records(m1)["enc.weight"].claims) == 1
    _as_a_full_rebuild(store, m1)
    # Subsequent fast edit works cleanly.
    with m1.edit("after tie delete 1", author="a", drift_check="fast") as tx1b:
        tx1b.overlay("enc.weight", (0, 0), full(2.0), why="x")
    _as_a_full_rebuild(store, m1)

    # Direction 2: dec owns the record (with a claim), enc is canonical; delete enc.weight.
    class TiedDecOwns(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(3, 3, bias=False)
            self.dec = nn.Linear(3, 3, bias=False)
            self.dec.weight = self.enc.weight
            author(
                self,
                "dec.weight",
                weight(full(0.5, [3, 3]), why="tied", author="a", claims=[exact("tied half")]),
            )

    s2_dir = store.root.parent / f"proj2_{drift_check}"
    s2_dir.mkdir(exist_ok=True)
    with Store.init(s2_dir) as s2:
        m2 = tracked(s2, TiedDecOwns())
        head_tree = s2.flat_tree(s2.commit(tracker_of(m2).head or "").tree)
        assert list(head_tree) == ["enc.weight"]
        assert head_tree["enc.weight"].aliases == ("dec.weight",)

        # Deleting the owning slot (dec.weight) leaves enc.weight unauthored -> edit.audit.
        with (
            pytest.raises(TransactionError) as ea,
            m2.edit("drop owner", author="a", drift_check=drift_check) as tx_bad,  # type: ignore[arg-type]
        ):
            tx_bad.delete("dec.weight")
        assert ea.value.code == "edit.audit"

        # Deleting enc.weight leaves dec.weight authored; canonical name shifts to dec.weight.
        with m2.edit("drop enc canonical", author="a", drift_check=drift_check) as tx2:  # type: ignore[arg-type]
            tx2.delete("enc.weight")
        assert "enc.weight" not in dict(m2.named_parameters())
        assert "dec.weight" in dict(m2.named_parameters())
        flat2 = s2.flat_tree(s2.commit(tx2.commit_id).tree)
        assert list(flat2) == ["dec.weight"]
        assert flat2["dec.weight"].aliases == ()
        assert tx2.changes["enc.weight"].change == "deleted"
        assert tx2.changes["dec.weight"].change == "added"
        assert len(arah.records(m2)["dec.weight"].claims) == 1
        _as_a_full_rebuild(s2, m2)
        # Subsequent fast edit on dec.weight works cleanly.
        with m2.edit("after tie delete 2", author="a", drift_check="fast") as tx2b:
            tx2b.overlay("dec.weight", (0, 0), full(3.0), why="y")
        _as_a_full_rebuild(s2, m2)


@pytest.mark.parametrize("drift_check", ["full", "fast"])
def test_shared_submodule_non_canonical_alias_delete(store: Store, drift_check: str) -> None:
    """Deleting a non-canonical alias of a shared submodule (self.b = self.a) behaves
    identically on drift_check='full' and drift_check='fast', including claim withdrawal."""

    class Shared(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(2, 2, bias=False)
            self.b = self.a  # shared submodule: a.weight is canonical, b.weight is alias
            self.other = weight(full(1.0, [2, 2]), why="other", author="a")
            author(
                self,
                "a.weight",
                weight(full(0.5, [2, 2]), why="shared", author="a", claims=[exact("shared half")]),
            )

    m = tracked(store, Shared())
    head_tree = store.flat_tree(store.commit(tracker_of(m).head or "").tree)
    assert head_tree["a.weight"].aliases == ("b.weight",)

    # Deleting via non-canonical alias without withdraw= is refused on both full and fast.
    with (
        pytest.raises(TransactionError) as ec,
        m.edit("drop shared no withdraw", author="a", drift_check=drift_check) as tx_no_w,  # type: ignore[arg-type]
    ):
        tx_no_w.delete("b.weight")
    assert ec.value.code == "edit.claims"

    # Deleting via non-canonical alias with withdraw= removes the shared parameter cleanly.
    with m.edit("drop shared via alias", author="a", drift_check=drift_check) as tx:  # type: ignore[arg-type]
        tx.delete("b.weight", withdraw="removed shared submodule parameter")
    assert "a.weight" not in dict(m.named_parameters())
    assert "b.weight" not in dict(m.named_parameters())
    assert tx.changes["a.weight"].change == "deleted"
    flat = store.flat_tree(store.commit(tx.commit_id).tree)
    assert list(flat) == ["other"]
    _as_a_full_rebuild(store, m)

    # Subsequent fast edit on remaining weight works cleanly.
    with m.edit("after shared alias delete", author="a", drift_check="fast") as tx2:
        tx2.overlay("other", (0, 0), full(2.0), why="bump")
    _as_a_full_rebuild(store, m)

    # Shared submodule combined with a distinct-module tie whose distinct slot owns the record:
    # deleting via the shared submodule's non-canonical alias leaves the distinct slot intact.
    class SharedAndTied(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(2, 2, bias=False)
            self.b = self.a
            self.c = nn.Linear(2, 2, bias=False)
            self.c.weight = self.a.weight
            author(
                self,
                "c.weight",
                weight(full(0.5, [2, 2]), why="tied3", author="a", claims=[exact("kept")]),
            )

    s2_dir = store.root.parent / f"shared_tied_{drift_check}"
    s2_dir.mkdir(exist_ok=True)
    with Store.init(s2_dir) as s2:
        m2 = tracked(s2, SharedAndTied())
        with m2.edit("drop shared pair", author="a", drift_check=drift_check) as tx3:  # type: ignore[arg-type]
            tx3.delete("b.weight")
        assert list(s2.flat_tree(s2.commit(tx3.commit_id).tree)) == ["c.weight"]
        assert s2.flat_tree(s2.commit(tx3.commit_id).tree)["c.weight"].aliases == ()
        assert len(arah.records(m2)["c.weight"].claims) == 1
        _as_a_full_rebuild(s2, m2)
