"""Concurrency and end-to-end tests for the arah store, transactions, and history."""

from __future__ import annotations

import itertools
import multiprocessing
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import arah
from arah.errors import StoreConflictError, TransactionError
from arah.history import verify_commit
from arah.recipe import eye, full, literal, zeros
from arah.tensor_id import digest


class SharedNet(arah.Module):
    """Small model used by spawned worker processes."""

    def __init__(self, rows: int = 8, cols: int = 4) -> None:
        super().__init__()
        self.w = arah.weight(full(0.0, (rows, cols)), why="zero base", author="init")


class LoopNet(arah.Module):
    """Multi-layer model for the full end-to-end history loop."""

    def __init__(self, *, with_aux: bool = True) -> None:
        super().__init__()
        self.hidden = nn.Linear(3, 3)
        self.out = nn.Linear(3, 1)
        if with_aux:
            self.aux = arah.buffer(eye(2), why="auxiliary identity", author="alice")
        arah.author(
            self,
            {
                "hidden.weight": arah.weight(eye(3), why="identity hidden", author="alice"),
                "hidden.bias": arah.weight(zeros(), why="zero bias", author="alice", shape=(3,)),
                "out.weight": arah.weight(
                    literal([[1.0, 1.0, 1.0]]), why="sum features", author="alice"
                ),
                "out.bias": arah.weight(zeros(), why="no offset", author="alice", shape=(1,)),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


# --------------------------------------------------------------------------- spawn workers


def _race_worker(
    proj_dir: str,
    worker_id: int,
    barrier: Barrier,
    result_queue: Any,
) -> None:
    try:
        with arah.Store.open(proj_dir) as store:
            model = SharedNet(rows=4, cols=4)
            arah.checkout(model, "main", store=store)
            base_digest = digest(model.w)
            base_records = arah.records(model)
            try:
                with model.edit(f"race worker {worker_id}", author=f"w{worker_id}") as tx:
                    tx.overlay(
                        "w",
                        (worker_id, slice(None)),
                        full(float(worker_id + 1)),
                        why=f"set row {worker_id}",
                    )
                    barrier.wait(timeout=30.0)
                result_queue.put(("ok", worker_id, tx.commit_id, None, True))
            except StoreConflictError as exc:
                rolled_back = (
                    digest(model.w) == base_digest
                    and arah.records(model) == base_records
                    and arah.drift(model) == []
                )
                result_queue.put(
                    (
                        "conflict",
                        worker_id,
                        exc.code,
                        (exc.path, str(exc)),
                        rolled_back,
                    )
                )
    except BaseException as exc:  # pragma: no cover - surfaced to parent assertion
        result_queue.put(("error", worker_id, type(exc).__name__, repr(exc), False))


def _serialised_worker(
    proj_dir: str,
    worker_id: int,
    barrier: Barrier,
    result_queue: Any,
) -> None:
    try:
        with arah.Store.open(proj_dir) as store:
            model = SharedNet(rows=8, cols=4)
            arah.switch(model, "main", store=store)
            barrier.wait(timeout=30.0)
            for attempt in range(64):
                try:
                    with model.edit(
                        f"worker {worker_id} attempt {attempt}",
                        author=f"worker{worker_id}",
                    ) as tx:
                        tx.overlay(
                            "w",
                            (worker_id, slice(None)),
                            full(float(worker_id + 1)),
                            why=f"write row {worker_id}",
                        )
                    result_queue.put(("ok", worker_id, tx.commit_id))
                    return
                except StoreConflictError:
                    arah.switch(model, "main")
            result_queue.put(("exhausted", worker_id, "too many conflicts"))
    except BaseException as exc:  # pragma: no cover - surfaced to parent assertion
        result_queue.put(("error", worker_id, f"{type(exc).__name__}: {exc}"))


# --------------------------------------------------------------------------- tests


def test_two_processes_one_wins(tmp_path: Path) -> None:
    with arah.Store.init(tmp_path) as store:
        base_model = SharedNet(rows=4, cols=4)
        arah.track(base_model, store)
        with base_model.edit("base commit", author="init") as tx:
            pass
        base_id = tx.commit_id

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_race_worker, args=(str(tmp_path), i, barrier, queue)) for i in range(2)
    ]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60.0)
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5.0)

    results = [queue.get(timeout=5.0) for _ in range(2)]
    winners = [r for r in results if r[0] == "ok"]
    losers = [r for r in results if r[0] == "conflict"]
    assert len(winners) == 1, results
    assert len(losers) == 1, results

    winner_id = winners[0][2]
    _, _, err_code, err_detail, rolled_back = losers[0]
    assert err_code == "store.conflict"
    assert err_detail[0] == "main"
    assert winner_id in err_detail[1]
    assert base_id in err_detail[1]
    assert rolled_back is True

    with arah.Store.open(tmp_path) as store:
        assert store.resolve("main") == winner_id
        assert store.commit(winner_id).parents == (base_id,)
        report = store.fsck()
        assert report.ok, report.summary()


def test_many_processes_serialised_commits(tmp_path: Path) -> None:
    n_workers = 8
    with arah.Store.init(tmp_path) as store:
        base_model = SharedNet(rows=n_workers, cols=4)
        arah.track(base_model, store)
        with base_model.edit("root", author="init") as tx:
            pass
        root_id = tx.commit_id

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(n_workers)
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_serialised_worker, args=(str(tmp_path), i, barrier, queue))
        for i in range(n_workers)
    ]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120.0)
            assert p.exitcode == 0, f"worker {p.name} exited with {p.exitcode}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5.0)

    results = [queue.get(timeout=5.0) for _ in range(n_workers)]
    assert all(r[0] == "ok" for r in results), results
    worker_commits = {r[2] for r in results}
    assert len(worker_commits) == n_workers

    with arah.Store.open(tmp_path) as store:
        history = list(store.commits("main"))
        assert len(history) == n_workers + 1
        assert history[-1].oid == root_id
        assert {c.oid for c in history[:-1]} == worker_commits
        for child, parent in itertools.pairwise(history):
            assert child.parents == (parent.oid,)

        fresh = SharedNet(rows=n_workers, cols=4)
        arah.checkout(fresh, "main", store=store)
        for row in range(n_workers):
            assert torch.equal(fresh.w[row], torch.full((4,), float(row + 1)))

        assert verify_commit(store, "main").ok
        report = store.fsck()
        assert report.ok, report.summary()


def test_end_to_end_loop(tmp_path: Path) -> None:
    store_dir = tmp_path / "repo"
    store_dir.mkdir()
    ckpt_dir = tmp_path / "ckpt"

    with arah.Store.init(store_dir) as store:
        model = LoopNet()
        orig_param = model.hidden.weight
        arah.track(model, store)

        # Root commit
        with model.edit("initial weights", author="alice") as tx_root:
            pass
        c_root = tx_root.commit_id

        # Edit 1: overlay with harness + limits
        with model.edit(
            "strengthen feature 1",
            author="alice",
            harness=arah.Harness(tools_allowed=("inspect",), forward_passes=2, eval_queries=1),
            limits=arah.CommitLimits(max_changed_tensors=4),
        ) as tx1:
            tx1.overlay("hidden.weight", (0, 1), full(0.5), why="read feature 1")
        c_overlay = tx1.commit_id
        assert model.hidden.weight[0, 1] == 0.5

        # Edit 2: whole-recipe replace
        new_bias = arah.Recipe.of(literal([0.25, 0.0, 0.0]), why="bias unit 0", author="alice")
        with model.edit("replace hidden bias", author="alice") as tx2:
            tx2.replace("hidden.bias", new_bias)
        c_replace = tx2.commit_id
        assert model.hidden.bias[0] == 0.25

        # Edit 3: re-author an existing slot via tx.author
        with model.edit("author output offset", author="alice") as tx3:
            tx3.author("out.bias", arah.weight(full(0.25, (1,)), why="add offset", author="alice"))
        c_author = tx3.commit_id
        assert model.out.bias[0] == 0.25

        # Edit 4: delete the auxiliary tensor
        with model.edit("remove auxiliary buffer", author="alice") as tx4:
            tx4.delete("aux")
        c_delete = tx4.commit_id
        assert not hasattr(model, "aux")

        # Edit 5: blocked sparse high-magnitude alarm -> rolled back, HEAD unchanged
        pre_alarm_digest = digest(model.hidden.weight)
        with (
            pytest.raises(TransactionError) as exc_info,
            model.edit(
                "suspicious spike",
                author="bob",
                alarm=arah.AlarmPolicy(max_changed_elements=4, magnitude_ratio=2.0),
                on_alarm="block",
            ) as tx5,
        ):
            tx5.overlay("hidden.weight", (2, 0), full(100.0), why="huge spike")
        assert exc_info.value.code == "edit.alarm"
        assert digest(model.hidden.weight) == pre_alarm_digest
        assert store.resolve("main") == c_delete

        # History inspection: log, diff, blame
        log_text = store.log("main")
        for cid in (c_delete, c_author, c_replace, c_overlay, c_root):
            assert cid[:12] in log_text
        assert "suspicious spike" not in log_text

        d = store.diff(c_root, c_overlay)
        assert len(d.tensors) == 1
        assert d.tensors[0].name == "hidden.weight"
        assert d.tensors[0].stats is not None
        assert d.tensors[0].stats.changed == 1

        b = store.blame("hidden.weight", (0, 1))
        assert b.introduced_by == c_overlay
        assert b.overlay_position == 0

        # Revert the overlay commit -> creates a new commit restoring root value 0.0
        c_revert = arah.revert(model, c_overlay, "undo feature 1 tweak", author="alice")
        assert model.hidden.weight[0, 1] == 0.0
        assert model.hidden.weight is orig_param
        assert store.resolve("main") == c_revert

        # Checkout back to c_delete in place (same Parameter object, restoring 0.5)
        assert arah.checkout(model, c_delete) == c_delete
        assert model.hidden.weight is orig_param
        assert model.hidden.weight[0, 1] == 0.5
        assert model.hidden.bias[0] == 0.25

        # Checkout pre-delete commit c_overlay into a matching model instance
        fresh_with_aux = LoopNet(with_aux=True)
        assert arah.checkout(fresh_with_aux, c_overlay, store=store) == c_overlay
        assert fresh_with_aux.hidden.weight[0, 1] == 0.5
        assert fresh_with_aux.hidden.bias[0] == 0.0

        # Save/load via checkpoint and verify
        arah.save(model, ckpt_dir)
        fresh = LoopNet(with_aux=False)
        arah.load(fresh, ckpt_dir)
        assert arah.verify(fresh).ok
        assert torch.equal(fresh.hidden.weight, model.hidden.weight)

        # Verify commits and fsck
        assert verify_commit(store, "main").ok
        assert verify_commit(store, c_overlay).ok
        assert store.fsck().ok


def test_store_fsck_quick_flag_and_conflicts(tmp_path: Path) -> None:
    import os

    from arah.errors import StoreError
    from arah.recipe import imported

    class BlobNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            blob = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            self.w = arah.weight(imported(blob, "test-source"), why="imported blob", author="alice")

    with arah.Store.init(tmp_path) as store:
        model = BlobNet()
        arah.track(model, store)
        with model.edit("initial imported blob", author="alice"):
            pass

        assert store.fsck().ok
        assert store.fsck(quick=True).ok
        assert store.fsck(quick=False).ok
        assert store.fsck(full=True, quick=False).ok
        assert store.fsck(full=False, quick=True).ok

        # Conflicting quick/full combinations are rejected.
        with pytest.raises(StoreError) as exc_both_true:
            store.fsck(full=True, quick=True)
        assert exc_both_true.value.code == "store.invalid"

        with pytest.raises(StoreError) as exc_both_false:
            store.fsck(full=False, quick=False)
        assert exc_both_false.value.code == "store.invalid"

        with pytest.raises(StoreError) as exc_bad_type:
            store.fsck(quick=1)  # type: ignore[arg-type]
        assert exc_bad_type.value.code == "store.invalid"

        # Flip one payload byte inside the stored tensor safetensors file:
        # quick=True skips payload re-hashing, full/quick=False catches the mismatch.
        tensor_root = tmp_path / ".arah" / "objects" / "tensor"
        blobs = list(tensor_root.rglob("*.safetensors"))
        assert len(blobs) >= 1
        target = blobs[0]
        raw = bytearray(target.read_bytes())
        raw[-1] ^= 0xFF
        os.chmod(target, 0o600)
        target.write_bytes(bytes(raw))
        os.chmod(target, 0o444)

        assert store.fsck(quick=True).ok
        assert store.fsck(full=False).ok
        bad_full = store.fsck(quick=False)
        assert not bad_full.ok
        bad_default = store.fsck()
        assert not bad_default.ok
