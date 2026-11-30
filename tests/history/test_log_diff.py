"""Tests for arah.history (commits, log, show, diff) and Store thin history methods."""

from __future__ import annotations

import gc
import importlib
import math
import subprocess
import sys
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.recipe._funcs import ramp
from torch import nn

import arah
from arah import _fpenv, buffer, weight
from arah.claims import exact
from arah.edit.stats import AlarmPolicy, build_changes, delta_stats, modified_change
from arah.edit.tracking import track
from arah.edit.transaction import edit
from arah.errors import BudgetError, StoreCorruptError, StoreError
from arah.history import Diff, TensorDiff, commits, diff, log, show
from arah.recipe import EvalBudget, Recipe, full, imported, zeros
from arah.recipe import from_function as from_fn
from arah.store import (
    Commit,
    Harness,
    RecordObject,
    Store,
    TensorChange,
    TreeEntry,
    build_trees,
)

# --------------------------------------------------------------------------- helpers


class SmallNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(full(1.0, [8, 8]), why="ones", author="alice")
        self.b = weight(zeros([8]), why="zero bias", author="alice")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b


class ManyNet(arah.Module):
    def __init__(self, n: int = 12, size: int = 8) -> None:
        super().__init__()
        for i in range(n):
            setattr(
                self,
                f"w{i:03d}",
                weight(full(float(i + 1), [size, size]), why=f"init {i}", author="alice"),
            )


def new_store(tmp_path: Path, name: str = "proj", **kw: Any) -> Store:
    project = tmp_path / name
    project.mkdir(exist_ok=True)
    return Store.init(project, **kw)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    s = new_store(tmp_path)
    yield s
    s.close()


def make_clock(start_sec: int = 1_700_000_000, step_sec: int = 60) -> Any:
    """Deterministic monotonic UTC clock (in ns)."""
    state = [start_sec]

    def tick() -> int:
        val = state[0] * 1_000_000_000
        state[0] += step_sec
        return val

    return tick


def make_multipart_commit(store: Store, parent_oid: str, n_tensors: int = 60) -> str:
    """Write a commit whose Changes span multiple parts (via small max_bytes) and update main."""
    parent = store.commit(parent_oid)
    changes_map = {
        f"layer_{i:03d}.weight": TensorChange(
            "modified",
            100,
            1,
            10.0,
            1.0,
            0,
            0,
            0,
            1,
            i == 0,
            {"kept": 0, "added": 1, "removed": 0},
        )
        for i in range(n_tensors)
    }
    # Force many small parts (~2-3 entries per part).
    parts = build_changes(changes_map, max_bytes=600)
    assert len(parts) >= 3
    for p in parts:
        store.put_json(p)
    c = Commit(
        [parent_oid],
        parent.tree,
        parent.model_class,
        "multi-part update",
        None,
        "alice",
        parent.time_ns + 60_000_000_000,
        dict(parent.environment),
        store.genesis,
        parent.gradient,
        parent.harness,
        arah.store.CheckResults(
            True,
            "full",
            parent.checks.verifiers,
            ("layer_000.weight",),
            "record",
        ),
        [p.oid for p in parts],
        (),
        {},
    )
    oid = store.put_json(c)
    store.update_ref("main", oid, expected=parent_oid, author="alice", message="multi-part")
    return oid


# --------------------------------------------------------------------------- commits & log


def test_commits_walk_and_errors(store: Store) -> None:
    # Unborn HEAD raises StoreError eagerly (even before iterating).
    with pytest.raises(StoreError) as exc:
        commits(store, "HEAD")
    assert exc.value.code == "store.unborn"

    model = SmallNet()
    track(model, store)
    clock = make_clock()
    ids: list[str] = []
    with edit(model, "root", author="alice", clock=clock) as tx:
        pass
    ids.append(tx.commit_id)
    for i in range(1, 5):
        with edit(model, f"step {i}", author="alice", clock=clock) as tx:
            tx.overlay("w", (0, 0), full(float(i)), why=f"v{i}")
        ids.append(tx.commit_id)

    all_commits = list(commits(store, "HEAD"))
    assert [c.oid for c in all_commits] == list(reversed(ids))
    assert [c.oid for c in commits(store, "HEAD", limit=2)] == [ids[-1], ids[-2]]
    assert list(commits(store, "HEAD", limit=0)) == []
    assert [c.oid for c in commits(store, ids[2], limit=2)] == [ids[2], ids[1]]


def test_log_bounded_and_deterministic(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    # 2026-11-30T00:00:00Z = 1795996800
    clock = make_clock(start_sec=1_795_996_800, step_sec=60)

    # First 3 commits: verify exact golden format.
    with edit(model, "initial weights", author="alice", clock=clock) as tx0:
        pass
    with edit(
        model,
        "sparse bump\nwith newline\tand\x1b[31mctrl",
        author="bob\nsecond",
        gradient_note="no grads used",
        clock=clock,
    ) as tx1:
        tx1.overlay("w", (0, 0), full(100.0), why="spike")
    with edit(model, "y" * 150, author="a" * 60, clock=clock) as tx2:
        tx2.overlay("w", (1, 1), full(1.5), why="small tweak")

    golden = log(store, "HEAD", max_commits=10, max_chars=4000)
    expected_author_long = "a" * 37 + "..."
    expected_why_long = "y" * 117 + "..."
    expected = "\n".join(
        [
            f"{tx2.commit_id[:12]} 2026-11-30T00:02:00Z {expected_author_long} "
            f"grad=unknown alarms=0 changed=1: {expected_why_long}",
            f"{tx1.commit_id[:12]} 2026-11-30T00:01:00Z bob second "
            f"grad=declared alarms=1 changed=1: sparse bump with newline and?[31mctrl",
            f"{tx0.commit_id[:12]} 2026-11-30T00:00:00Z alice "
            f"grad=unknown alarms=0 changed=2: initial weights",
        ]
    )
    assert golden == expected
    # Strictly deterministic across calls.
    assert log(store, "HEAD", max_commits=10, max_chars=4000) == golden

    # Multi-part Changes count accurate.
    mp_oid = make_multipart_commit(store, tx2.commit_id, n_tensors=60)
    mp_log = log(store, mp_oid, max_commits=1, max_chars=4000)
    assert f"{mp_oid[:12]} " in mp_log
    assert "changed=60:" in mp_log
    assert "alarms=1" in mp_log
    assert mp_log.endswith("\n...(older commits not shown)")

    # Build 100 commits on a fresh branch from tx0 and test max_commits & max_chars bounds.
    store.create_branch("many", tx0.commit_id, author="alice")
    model2 = SmallNet()
    track(model2, store, branch="many")
    for i in range(99):
        with edit(model2, f"edit #{i}", author="alice", clock=clock, drift_check="fast") as tx:
            tx.overlay("b", (i % 8,), full(float(i + 1)), why=f"v{i}")

    for cap in (4000, 1000, 300, 100, 20):
        out1 = log(store, "many", max_commits=100, max_chars=cap)
        out2 = log(store, "many", max_commits=100, max_chars=cap)
        assert out1 == out2
        assert len(out1) <= cap
        if cap >= 40:
            assert "...(older commits not shown)" in out1

    out_mc = log(store, "many", max_commits=5, max_chars=4000)
    lines = out_mc.splitlines()
    assert len(lines) == 6
    assert lines[-1] == "...(older commits not shown)"


# --------------------------------------------------------------------------- show


def test_show_lists_alarm(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock(start_sec=1_795_996_800, step_sec=60)

    with edit(model, "root", author="alice", clock=clock):
        pass

    # Trigger an alarm and nonfinite introduction, with message, gradient note, and harness.
    harness = Harness(tools_allowed=("edit", "inspect"), forward_passes=3, eval_queries=7)
    with edit(
        model,
        "trigger alarm",
        author="bob",
        message="detailed explanation\nwith line 2",
        gradient_note="analytical only",
        harness=harness,
        clock=clock,
    ) as tx:
        tx.overlay("w", (0, 0), full(1000.0), why="huge spike")
        tx.overlay("b", (0,), full(math.nan), why="inject nan")

    text = show(store, tx.commit_id, max_chars=4000)
    assert show(store, tx.commit_id, max_chars=4000) == text
    assert len(text) <= 4000
    assert tx.commit_id in text
    assert "2026-11-30T00:01:00Z" in text
    assert "bob" in text
    assert "SmallNet" in text
    assert "trigger alarm" in text
    assert "detailed explanation with line 2" in text
    assert "audit_ok=True" in text
    assert "drift_check=full" in text
    assert "on_alarm=record" in text
    assert "structural_claims" in text
    assert "grad" in text.lower()
    assert "declared" in text
    assert "analytical only" in text
    assert "forward_passes=3" in text
    assert "eval_queries=7" in text
    assert "edit, inspect" in text
    assert "ALARM" in text
    assert "w:" in text
    assert "b:" in text
    assert "nonfinite" in text

    # >50 changed tensors (multi-part Changes) truncates at 50 with ...(+N).
    mp_oid = make_multipart_commit(store, tx.commit_id, n_tensors=65)
    mp_show = show(store, mp_oid, max_chars=10_000)
    assert "changes (65 tensors):" in mp_show
    assert "layer_000.weight:" in mp_show
    assert "layer_049.weight:" in mp_show
    assert "layer_050.weight:" not in mp_show
    assert "...(+15)" in mp_show

    # Tight max_chars caps output deterministically.
    for cap in (800, 300, 120, 40, 10):
        bounded = show(store, mp_oid, max_chars=cap)
        assert len(bounded) <= cap
        assert show(store, mp_oid, max_chars=cap) == bounded


# --------------------------------------------------------------------------- diff: adjacent


def test_diff_adjacent_uses_changes_without_materialize(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "moderate edit", author="alice", clock=clock) as tx1:
        # 1 element of 64 changed by +2.0 (old_rms=1.0, ratio=2.0 < default 8.0 => no alarm)
        tx1.overlay("w", (0, 0), full(3.0), why="bump by 2")

    calls = 0
    real_mat = Recipe.materialize

    def counted(self: Recipe, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return real_mat(self, *args, **kwargs)

    monkeypatch.setattr(Recipe, "materialize", counted)

    # Default alarm=None uses stored Changes directly without materializing.
    d = diff(store, tx0.commit_id, tx1.commit_id)
    assert calls == 0
    assert d.a == tx0.commit_id
    assert d.b == tx1.commit_id
    assert len(d.tensors) == 1
    td = d.tensors[0]
    assert td.name == "w"
    assert td.status == "modified"
    assert td.kind_shape_dtype_changed is False
    assert td.overlays == (0, 1, 0)
    assert td.stats is not None
    assert td.stats.changed == 1
    assert td.stats.max_abs_delta == 2.0
    assert td.stats.old_rms == 1.0
    assert td.alarm is False

    # Custom stricter alarm recomputes alarm.fires(stats) without materializing.
    strict_policy = AlarmPolicy(max_changed_elements=64, magnitude_ratio=1.5)
    d_strict = diff(store, tx0.commit_id, tx1.commit_id, alarm=strict_policy)
    assert calls == 0
    assert len(d_strict.tensors) == 1
    assert d_strict.tensors[0].alarm is True

    # Multi-part adjacent commit merges all parts without materializing.
    mp_oid = make_multipart_commit(store, tx1.commit_id, n_tensors=60)
    d_mp = diff(store, tx1.commit_id, mp_oid)
    assert calls == 0
    assert len(d_mp.tensors) == 60
    assert [t.name for t in d_mp.tensors] == sorted(t.name for t in d_mp.tensors)
    assert d_mp.tensors[0].alarm is True
    assert d_mp.tensors[1].alarm is False


# --------------------------------------------------------------------------- diff: distant


def test_diff_distant_counts_and_max_delta(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ManyNet(n=12, size=8)
    # Add non-trivial dtypes (bfloat16, float16, int32) and NaN handling.
    model.bf = weight(full(1.0, [4, 4]), why="bf", author="alice", dtype=torch.bfloat16)
    model.f16 = weight(full(2.0, [4, 4]), why="f16", author="alice", dtype=torch.float16)
    model.i32 = buffer(full(10.0, [4]), why="i32", author="alice", dtype=torch.int32)
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass

    with edit(model, "step 1", author="alice", clock=clock) as tx1:
        for i in range(12):
            tx1.overlay(f"w{i:03d}", (0, 0), full(float(i + 1 + 50)), why="spike")
        tx1.overlay("bf", (0, 0), full(math.nan), why="nan")
        tx1.overlay("f16", (0, 0), full(5.0), why="delta 3")
        tx1.overlay("i32", (0,), full(17.0), why="int +7")

    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        for i in range(12):
            tx2.overlay(f"w{i:03d}", (0, 1), full(float(i + 1 + 100)), why="bigger spike")
        tx2.overlay("bf", (0, 1), full(math.inf), why="inf")

    # Count pool probes across all 15 changed tensors in distant diff (c0 -> c2).
    pool_probes = 0
    real_pool_ok = _fpenv._pool_ok

    def counted_pool() -> bool:
        nonlocal pool_probes
        pool_probes += 1
        return real_pool_ok()

    monkeypatch.setattr(_fpenv, "_pool_ok", counted_pool)

    d = diff(store, tx0.commit_id, tx2.commit_id)
    assert pool_probes == 1, f"expected 1 pool probe across all tensors, got {pool_probes}"

    by_name = {td.name: td for td in d.tensors}
    assert len(by_name) == 15
    for i in range(12):
        td = by_name[f"w{i:03d}"]
        assert td.status == "modified"
        assert td.kind_shape_dtype_changed is False
        assert td.overlays == (0, 2, 0)
        assert td.stats is not None
        assert td.stats.changed == 2
        assert td.stats.max_abs_delta == 100.0
        assert td.stats.old_rms == float(i + 1)
        assert td.alarm is (8.0 * float(i + 1) < 100.0)

    bf = by_name["bf"]
    assert bf.stats is not None
    assert bf.stats.changed == 2
    assert bf.stats.nonfinite_old == 0
    assert bf.stats.nonfinite_new == 2
    assert bf.stats.nonfinite_introduced == 2
    assert bf.alarm is True

    f16 = by_name["f16"]
    assert f16.stats is not None
    assert f16.stats.changed == 1
    assert f16.stats.max_abs_delta == 3.0
    assert f16.stats.old_rms == 2.0
    assert f16.alarm is False

    i32 = by_name["i32"]
    assert i32.stats is not None
    assert i32.stats.changed == 1
    assert i32.stats.max_abs_delta == 7.0
    assert i32.stats.old_rms == 10.0

    # NaN -> NaN stays unchanged; NaN -> finite is repair (no alarm).
    with edit(model, "repair nan", author="alice", clock=clock) as tx3:
        tx3.overlay("bf", (0, 0), full(1.0), why="repair")
        tx3.overlay("bf", (0, 1), full(math.inf), why="still inf")

    d_repair = diff(store, tx1.commit_id, tx3.commit_id)
    bf_r = {td.name: td for td in d_repair.tensors}["bf"]
    assert bf_r.stats is not None
    assert bf_r.stats.nonfinite_old == 1
    assert bf_r.stats.nonfinite_new == 1
    assert bf_r.stats.nonfinite_introduced == 1  # (0, 1) became inf
    assert bf_r.stats.changed == 2


@pytest.mark.cuda
def test_diff_distant_cuda(store: Store) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    m = SmallNet()
    m.half_w = weight(full(2.0, [4, 4]), why="fp16", author="alice", dtype=torch.float16)
    m = m.to("cuda")
    track(m, store)
    clock = make_clock()
    with edit(m, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(m, "step 1", author="alice", clock=clock, allow_empty=True):
        pass
    with edit(m, "step 2", author="alice", clock=clock) as tx2:
        tx2.overlay("half_w", (0, 0), full(20.0), why="cuda spike")
        tx2.overlay("w", (1, 1), full(math.nan), why="cuda nan")

    d = diff(store, tx0.commit_id, tx2.commit_id)
    by_name = {td.name: td for td in d.tensors}
    assert by_name["half_w"].stats is not None
    assert by_name["half_w"].stats.max_abs_delta == 18.0
    assert by_name["half_w"].alarm is True
    assert by_name["w"].stats is not None
    assert by_name["w"].stats.nonfinite_introduced == 1
    assert by_name["w"].alarm is True


# --------------------------------------------------------------------------- diff: values=False


def test_diff_values_false_skips_materialize(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "step 1", author="alice", clock=clock) as tx1:
        tx1.overlay("w", (0, 0), full(5.0), why="change value")
    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        # Record-only change on b (add a claim without changing value).
        cur_b = tx2.current("b")
        tx2.replace("b", cur_b, claims=[exact("zero bias")])
        tx2.overlay("w", (0, 1), full(6.0), why="second overlay")

    mat_calls = 0
    blob_calls = 0

    def no_mat(self: Recipe, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal mat_calls
        mat_calls += 1
        raise AssertionError("Recipe.materialize must not be called")

    def no_blob(self: Store, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal blob_calls
        blob_calls += 1
        raise AssertionError("Store.get_tensor must not be called")

    monkeypatch.setattr(Recipe, "materialize", no_mat)
    monkeypatch.setattr(Store, "get_tensor", no_blob)

    # Distant values=False
    d = diff(store, tx0.commit_id, tx2.commit_id, values=False)
    assert mat_calls == 0
    assert blob_calls == 0
    by_name = {td.name: td for td in d.tensors}
    assert by_name["w"].status == "modified"
    assert by_name["w"].overlays == (0, 2, 0)
    assert by_name["w"].stats is None
    assert by_name["w"].alarm is False
    assert by_name["b"].status == "record_only"
    assert by_name["b"].overlays == (0, 0, 0)
    assert by_name["b"].stats is None
    assert by_name["b"].alarm is False

    # Adjacent values=False
    d_adj = diff(store, tx0.commit_id, tx1.commit_id, values=False)
    assert mat_calls == 0
    assert blob_calls == 0
    assert len(d_adj.tensors) == 1
    assert d_adj.tensors[0].status == "modified"
    assert d_adj.tensors[0].stats is None
    assert d_adj.tensors[0].alarm is False


# --------------------------------------------------------------------------- diff: overlays


def test_overlay_prefix_counts(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "add two overlays", author="alice", clock=clock) as tx1:
        tx1.overlay("w", (0, 0), full(2.0), why="o1")
        tx1.overlay("w", (0, 1), full(3.0), why="o2")
    with edit(model, "add third overlay", author="alice", clock=clock) as tx2:
        tx2.overlay("w", (0, 2), full(4.0), why="o3")

    # Distant: tx0 (0 overlays) -> tx2 (3 overlays)
    d02 = diff(store, tx0.commit_id, tx2.commit_id)
    assert d02.tensors[0].overlays == (0, 3, 0)

    # Adjacent: tx1 (2 overlays) -> tx2 (3 overlays, kept 2, added 1)
    d12 = diff(store, tx1.commit_id, tx2.commit_id)
    assert d12.tensors[0].overlays == (2, 1, 0)

    # Replace tail: keep o1, replace o2+o3 with o4.
    r_tx1 = arah.records(model)["w"].recipe
    base_plus_o1 = Recipe(r_tx1.spec, r_tx1.base, r_tx1.why, r_tx1.author, r_tx1.overlays[:1])
    with edit(model, "branch overlays", author="alice", clock=clock) as tx3:
        tx3.replace("w", base_plus_o1.overlay((1, 0), full(9.0), why="o4", author="alice"))

    # Distant: tx1 ([o1, o2]) -> tx3 ([o1, o4]) => kept=1, added=1, removed=1
    d13 = diff(store, tx1.commit_id, tx3.commit_id)
    assert d13.tensors[0].overlays == (1, 1, 1)

    # Adjacent: tx2 ([o1, o2, o3]) -> tx3 ([o1, o4]) => kept=1, added=1, removed=2
    d23 = diff(store, tx2.commit_id, tx3.commit_id)
    assert d23.tensors[0].overlays == (1, 1, 2)

    # Replace base entirely with new base + 1 overlay: kept=0, added=1, removed=2 (from tx3).
    new_base = Recipe.of(zeros([8, 8]), why="new base", author="alice").overlay(
        (2, 2), full(7.0), why="fresh", author="alice"
    )
    with edit(model, "replace base", author="alice", clock=clock) as tx4:
        tx4.replace("w", new_base)

    # Distant: tx2 (3 overlays on full(1.0)) -> tx4 (1 overlay on zeros) => (0, 1, 3)
    d24 = diff(store, tx2.commit_id, tx4.commit_id)
    assert d24.tensors[0].overlays == (0, 1, 3)


# ------------------------------------------------------------------ diff: deleted / added / schema


def test_diff_deleted_and_added(store: Store) -> None:
    class Mod(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep = weight(full(1.0, [4, 4]), why="keep", author="alice")
            self.gone = weight(full(2.0, [4, 4]), why="gone", author="alice")
            self.morph = weight(full(3.0, [4, 4]), why="morph", author="alice")
            self.rekind = weight(full(4.0, [2, 2]), why="rekind", author="alice")

    model = Mod()
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass

    with edit(model, "delete tensors", author="alice", clock=clock) as tx1:
        tx1.delete("gone")
        tx1.delete("morph")
        tx1.delete("rekind")

    # Add brand new tensor, re-add morph with new shape & dtype, re-add rekind as buffer.
    model.extra = nn.Parameter(torch.zeros(2, 3))
    model.morph = nn.Parameter(torch.zeros(6, 4, dtype=torch.float16))
    model.register_buffer("rekind", torch.zeros(2, 2))
    with edit(model, "re-add with new schema", author="alice", clock=clock) as tx2:
        tx2.author(
            "extra",
            weight(
                Recipe.of(zeros([2, 3]), why="new", author="alice").overlay(
                    (0, 0), full(1.0), why="ov", author="alice"
                )
            ),
        )
        tx2.author(
            "morph",
            weight(full(5.0, [6, 4]), why="resized", author="alice", dtype=torch.float16),
        )
        tx2.author("rekind", buffer(full(4.0, [2, 2]), why="now buffer", author="alice"))

    d = diff(store, tx0.commit_id, tx2.commit_id)
    by_name = {td.name: td for td in d.tensors}
    assert set(by_name) == {"extra", "gone", "morph", "rekind"}

    assert by_name["gone"].status == "removed"
    assert by_name["gone"].kind_shape_dtype_changed is False
    assert by_name["gone"].overlays == (0, 0, 0)
    assert by_name["gone"].stats is None
    assert by_name["gone"].alarm is False

    assert by_name["extra"].status == "added"
    assert by_name["extra"].kind_shape_dtype_changed is False
    assert by_name["extra"].overlays == (0, 1, 0)
    assert by_name["extra"].stats is None
    assert by_name["extra"].alarm is False

    assert by_name["morph"].status == "modified"
    assert by_name["morph"].kind_shape_dtype_changed is True
    assert by_name["morph"].stats is None
    assert by_name["morph"].alarm is False

    # Same shape & dtype, bit-identical values, but parameter -> buffer:
    assert by_name["rekind"].status == "record_only"
    assert by_name["rekind"].kind_shape_dtype_changed is True
    assert by_name["rekind"].stats is None
    assert by_name["rekind"].alarm is False


# --------------------------------------------------------------------------- diff: budget


def test_diff_budget_refused_before_eval(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ManyNet(n=4, size=16)
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "step 1", author="alice", clock=clock) as tx1:
        for i in range(4):
            tx1.overlay(f"w{i:03d}", (0, 0), full(10.0), why="e1")
    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        for i in range(4):
            tx2.overlay(f"w{i:03d}", (0, 1), full(20.0), why="e2")

    calls = 0

    def boom(self: Recipe, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        raise AssertionError("materialize must not run when budget is refused")

    monkeypatch.setattr(Recipe, "materialize", boom)

    # 1. Single-recipe peak_bytes / element_ops budget refused before any eval.
    with pytest.raises(BudgetError) as exc1:
        diff(store, tx0.commit_id, tx2.commit_id, budget=EvalBudget(peak_bytes=16))
    assert exc1.value.code == "budget.exceeded"
    assert calls == 0

    with pytest.raises(BudgetError) as exc2:
        diff(store, tx0.commit_id, tx2.commit_id, budget=EvalBudget(element_ops=1))
    assert exc2.value.code == "budget.exceeded"
    assert calls == 0

    # 2. Aggregate ops cap refused before any eval (individual recipes pass, sum exceeds cap).
    monkeypatch.setattr(arah.checkpoint, "aggregate_ops_limit", lambda _n: 100)
    with pytest.raises(BudgetError) as exc3:
        diff(store, tx0.commit_id, tx2.commit_id)
    assert exc3.value.code == "budget.exceeded"
    assert calls == 0


# --------------------------------------------------------------------------- diff: same & pinned


def test_diff_same_commit_empty(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SmallNet()
    track(model, store)
    with edit(model, "root", author="alice") as tx0:
        pass

    def no_mat(self: Recipe, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("must not materialize")

    monkeypatch.setattr(Recipe, "materialize", no_mat)
    d = diff(store, tx0.commit_id, tx0.commit_id)
    assert d == Diff(tx0.commit_id, tx0.commit_id, ())
    assert "no changes" in d.summary()


def test_diff_pinned_uses_blob_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Store with pin="all": every authored record is pinned.
    with new_store(tmp_path, name="pinned_all", pin="all") as pstore:
        model = SmallNet()
        track(model, pstore)
        clock = make_clock()
        with edit(model, "root", author="alice", clock=clock) as tx0:
            pass
        with edit(model, "step 1", author="alice", clock=clock) as tx1:
            tx1.overlay("w", (0, 0), full(5.0), why="e1")
        with edit(model, "step 2", author="alice", clock=clock) as tx2:
            tx2.overlay("w", (0, 1), full(9.0), why="e2")

        mat_calls = 0

        def no_mat(self: Recipe, *args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal mat_calls
            mat_calls += 1
            raise AssertionError("pinned records must not call Recipe.materialize")

        with monkeypatch.context() as mp:
            mp.setattr(Recipe, "materialize", no_mat)
            d = diff(pstore, tx0.commit_id, tx2.commit_id)
        assert mat_calls == 0
        assert len(d.tensors) == 1
        assert d.tensors[0].stats is not None
        assert d.tensors[0].stats.changed == 2
        assert d.tensors[0].stats.max_abs_delta == 8.0

    # Store with pin="auto" and imported + computed (from_function) records (auto-pinned).
    with new_store(tmp_path, name="pinned_auto", pin="auto") as astore:

        class ExtNet(arah.Module):
            def __init__(self) -> None:
                super().__init__()
                self.imp = weight(imported(torch.ones(4, 4), "seed"), why="imp", author="alice")
                self.fn = weight(from_fn(ramp, [4, 4], step=1.0), why="fn", author="alice")

        m = ExtNet()
        track(m, astore)
        clock = make_clock()
        with edit(m, "root", author="alice", clock=clock) as tx0:
            pass
        with edit(m, "step 1", author="alice", clock=clock, allow_empty=True):
            pass
        with edit(m, "step 2", author="alice", clock=clock) as tx2:
            tx2.overlay("imp", (0, 0), full(11.0), why="imp bump")
            tx2.replace("fn", Recipe.of(from_fn(ramp, [4, 4], step=2.0), why="x2", author="alice"))

        with monkeypatch.context() as mp:
            mp.setattr(Recipe, "materialize", no_mat)
            d = diff(astore, tx0.commit_id, tx2.commit_id)
        assert mat_calls == 0
        by_name = {td.name: td for td in d.tensors}
        assert by_name["imp"].stats is not None
        assert by_name["imp"].stats.max_abs_delta == 10.0
        assert by_name["fn"].stats is not None
        assert by_name["fn"].stats.changed > 0


# ------------------------------------------------------------- diff: branches, reverse, record_only


def test_diff_record_only_and_metadata_only(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    # Step 1 changes w's value, step 2 reverts w's value to 1.0 via a different recipe.
    with edit(model, "step 1", author="alice", clock=clock) as tx1:
        tx1.overlay("w", (0, 0), full(5.0), why="temp")
    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        tx2.overlay("w", (0, 0), full(1.0), why="back to 1")
        # Also flip requires_grad on b without changing its record.
        tx2.author("b", weight(tx2.current("b"), requires_grad=False))

    d = diff(store, tx0.commit_id, tx2.commit_id)
    by_name = {td.name: td for td in d.tensors}
    assert by_name["w"].status == "record_only"
    assert by_name["w"].stats is None
    assert by_name["w"].alarm is False
    assert by_name["w"].overlays == (0, 2, 0)
    assert by_name["b"].status == "record_only"
    assert by_name["b"].stats is None
    assert by_name["b"].alarm is False


def test_diff_reverse_and_branches_skip_untouched_subtrees(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TwoSub(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.left = SmallNet()
            self.right = SmallNet()

    m = TwoSub()
    track(m, store)
    clock = make_clock()
    with edit(m, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(m, "left edit", author="alice", clock=clock) as tx1:
        tx1.overlay("left.w", (0, 0), full(5.0), why="l1")

    # Branch off tx0 and edit left on branch b2 (right stays untouched on both branches!).
    store.create_branch("other", tx0.commit_id, author="alice")
    m2 = TwoSub()
    track(m2, store, branch="other")
    with edit(m2, "other left edit", author="alice", clock=clock) as tx2:
        tx2.overlay("left.w", (0, 0), full(9.0), why="l2")

    # Reverse diff (child -> parent) uses distant path and flips overlay counts.
    d_rev = diff(store, tx1.commit_id, tx0.commit_id)
    assert len(d_rev.tensors) == 1
    assert d_rev.tensors[0].name == "left.w"
    assert d_rev.tensors[0].overlays == (0, 0, 1)
    assert d_rev.tensors[0].stats is not None
    assert d_rev.tensors[0].stats.max_abs_delta == 4.0

    # Cross-branch diff skips untouched 'right' subtree without reading right's TreeObject.
    right_subtree_oid = store.tree(store.commit(tx0.commit_id).tree).entries["right"]
    assert isinstance(right_subtree_oid, str)
    real_tree = Store.tree

    def guard_tree(self: Store, oid: str) -> Any:
        if oid == right_subtree_oid:
            raise AssertionError("untouched subtree should not be read")
        return real_tree(self, oid)

    monkeypatch.setattr(Store, "tree", guard_tree)
    d_br = diff(store, "main", "other")
    assert [td.name for td in d_br.tensors] == ["left.w"]
    assert d_br.tensors[0].stats is not None
    assert d_br.tensors[0].stats.max_abs_delta == 4.0


# --------------------------------------------------------------- Diff.summary & Store thin methods


def test_store_thin_methods(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock(start_sec=1_795_996_800, step_sec=60)
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "update w", author="alice", clock=clock) as tx1:
        tx1.overlay("w", (0, 0), full(25.0), why="spike")

    assert list(store.commits("HEAD")) == list(commits(store, "HEAD"))
    assert list(store.commits("HEAD", limit=1)) == list(commits(store, "HEAD", limit=1))
    assert store.log("HEAD", max_commits=5, max_chars=2000) == log(
        store, "HEAD", max_commits=5, max_chars=2000
    )
    assert store.show("HEAD", max_chars=2000) == show(store, "HEAD", max_chars=2000)
    d = store.diff(tx0.commit_id, tx1.commit_id)
    assert d == diff(store, tx0.commit_id, tx1.commit_id)

    # Diff.summary bounded and deterministic.
    s1 = d.summary(max_chars=4000)
    s2 = d.summary(max_chars=4000)
    assert s1 == s2
    assert "w:" in s1
    assert "ALARM" in s1
    for cap in (200, 80, 30, 10):
        sc = d.summary(max_chars=cap)
        assert len(sc) <= cap
        assert d.summary(max_chars=cap) == sc


# ------------------------------------------------------------------------- strict input validation


def test_strict_input_validation(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    with edit(model, "root", author="alice") as tx0:
        pass

    # Bad store
    for fn in (commits, log, show):
        with pytest.raises(StoreError) as e:
            fn("not-a-store")  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"

    with pytest.raises(StoreError) as e:
        diff("not-a-store", tx0.commit_id, tx0.commit_id)  # type: ignore[arg-type]
    assert e.value.code == "store.invalid"

    # Bad limit / max_commits / max_chars
    for bad in (-1, True, False, 1.5, "2"):
        with pytest.raises(StoreError) as e:
            commits(store, "HEAD", limit=bad)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"

    for bad in (0, -5, True, False, 1.5, "10"):
        with pytest.raises(StoreError) as e:
            log(store, "HEAD", max_commits=bad)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"
        with pytest.raises(StoreError) as e:
            log(store, "HEAD", max_chars=bad)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"
        with pytest.raises(StoreError) as e:
            show(store, "HEAD", max_chars=bad)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"

    # Bad diff options
    for bad_bool in (1, 0, "true", None):
        with pytest.raises(StoreError) as e:
            diff(store, tx0.commit_id, tx0.commit_id, values=bad_bool)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"

    with pytest.raises(StoreError) as e:
        diff(store, tx0.commit_id, tx0.commit_id, budget="bad")  # type: ignore[arg-type]
    assert e.value.code == "store.invalid"

    with pytest.raises(StoreError) as e:
        diff(store, tx0.commit_id, tx0.commit_id, alarm="bad")  # type: ignore[arg-type]
    assert e.value.code == "store.invalid"

    # Bad TensorDiff / Diff construction
    with pytest.raises(StoreError):
        TensorDiff("", "added", False, (0, 0, 0), None, False)
    with pytest.raises(StoreError):
        TensorDiff("w", "bogus", False, (0, 0, 0), None, False)  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        TensorDiff("w", "added", 1, (0, 0, 0), None, False)  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        TensorDiff("w", "added", False, (0, -1, 0), None, False)
    with pytest.raises(StoreError):
        TensorDiff("w", "added", False, (0, True, 0), None, False)
    with pytest.raises(StoreError):
        TensorDiff("w", "added", False, (0, 0), None, False)  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        TensorDiff("w", "modified", False, (0, 0, 0), None, True)  # alarm without stats
    with pytest.raises(StoreError):
        TensorDiff("w", "added", False, (0, 0, 0), "bad", False)  # type: ignore[arg-type]

    with pytest.raises(StoreError):
        Diff("", tx0.commit_id, ())
    with pytest.raises(StoreError):
        Diff(tx0.commit_id, "", ())
    with pytest.raises(StoreError):
        Diff(tx0.commit_id, tx0.commit_id, ["not-tuple"])  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        Diff(tx0.commit_id, tx0.commit_id, ("not-td",))  # type: ignore[arg-type]

    d0 = Diff(tx0.commit_id, tx0.commit_id, ())
    for bad in (0, -1, True, "100"):
        with pytest.raises(StoreError) as e:
            d0.summary(max_chars=bad)  # type: ignore[arg-type]
        assert e.value.code == "store.invalid"


def test_diff_distant_one_tensor_at_a_time(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """Distant diff releases each materialized tensor pair before moving to the next."""
    diff_mod = importlib.import_module("arah.history.diff")

    model = ManyNet(n=6, size=8)
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "step 1", author="alice", clock=clock, allow_empty=True):
        pass
    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        for i in range(6):
            tx2.overlay(f"w{i:03d}", (0, 0), full(float(i + 50)), why="bump")

    prev_refs: list[weakref.ref[torch.Tensor]] = []
    real_stats = diff_mod.delta_stats

    def tracking_stats(old: torch.Tensor, new: torch.Tensor) -> Any:
        gc.collect()
        for ref in prev_refs:
            assert ref() is None, "previous materialized tensor pair was still alive"
        prev_refs.append(weakref.ref(old))
        prev_refs.append(weakref.ref(new))
        return real_stats(old, new)

    monkeypatch.setattr(diff_mod, "delta_stats", tracking_stats)
    d = diff(store, tx0.commit_id, tx2.commit_id)
    assert len(d.tensors) == 6
    assert len(prev_refs) == 12
    gc.collect()
    assert all(ref() is None for ref in prev_refs)


def test_show_detected_gradient_and_empty_commit(store: Store) -> None:
    model = SmallNet()
    track(model, store)
    clock = make_clock(start_sec=1_795_996_800, step_sec=60)
    with edit(model, "root", author="alice", clock=clock):
        pass

    # Trigger autograd so gradient label is 'detected' with hook_events and grad_present.
    out = model(torch.ones(2, 8))
    out.sum().backward()

    with edit(model, "empty after grad", author="alice", clock=clock, allow_empty=True) as tx:
        pass

    text = show(store, tx.commit_id)
    assert "label=detected" in text
    assert "hook_events=2" in text
    assert "grad_present=2" in text
    assert "b, w" in text
    assert "changes: none" in text


def test_store_lazy_import_keeps_store_clean() -> None:
    code = "import sys, arah.store; assert 'arah.history' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------- regression: adjacent vs distant parity


def test_diff_adjacent_distant_parity_requires_grad_only(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adjacent diff captures requires_grad-only TreeEntry edits with exact overlay count
    matching distant and reverse diffs, without materializing or parsing recipes."""
    model = SmallNet()
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        tx0.overlay("b", (0,), full(2.0), why="one overlay")
    with edit(model, "empty step", author="alice", clock=clock, allow_empty=True) as tx1:
        pass
    with edit(model, "flip requires_grad only", author="alice", clock=clock) as tx2:
        tx2.author("b", weight(tx2.current("b"), requires_grad=False))

    # Adjacent commit has no Changes parts (record unchanged), only a TreeEntry diff.
    assert store.commit(tx2.commit_id).changes == ()

    def forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("adjacent metadata-only diff must not materialize or parse recipes")

    with monkeypatch.context() as mp:
        mp.setattr(Recipe, "materialize", forbid)
        mp.setattr(Recipe, "from_json", classmethod(forbid))
        mp.setattr(Store, "get_tensor", forbid)
        d_adj = diff(store, tx1.commit_id, tx2.commit_id)
        d_adj_noval = diff(store, tx1.commit_id, tx2.commit_id, values=False)

    d_dist = diff(store, tx0.commit_id, tx2.commit_id)
    d_dist_noval = diff(store, tx0.commit_id, tx2.commit_id, values=False)
    d_rev = diff(store, tx2.commit_id, tx1.commit_id)

    expected = (TensorDiff("b", "record_only", False, (1, 0, 0), None, False),)
    assert d_adj.tensors == expected
    assert d_adj_noval.tensors == expected
    assert d_dist.tensors == expected
    assert d_dist_noval.tensors == expected
    assert d_rev.tensors == expected


def test_diff_adjacent_distant_parity_tied_aliases_only(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting a tied alias changes only TreeEntry.aliases; adjacent and distant match."""

    class TiedNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = weight(full(1.0, [4, 4]), why="shared", author="alice")
            self.b = self.a

    model = TiedNet()
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        tx0.overlay("a", (0, 0), full(3.0), why="ov1")
    with edit(model, "empty step", author="alice", clock=clock, allow_empty=True) as tx1:
        pass
    with edit(model, "delete tied alias b", author="alice", clock=clock) as tx2:
        tx2.delete("b")

    assert store.commit(tx2.commit_id).changes == ()

    def forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("adjacent alias-only diff must not materialize or parse recipes")

    with monkeypatch.context() as mp:
        mp.setattr(Recipe, "materialize", forbid)
        mp.setattr(Recipe, "from_json", classmethod(forbid))
        mp.setattr(Store, "get_tensor", forbid)
        d_adj = diff(store, tx1.commit_id, tx2.commit_id)
        d_adj_noval = diff(store, tx1.commit_id, tx2.commit_id, values=False)

    d_dist = diff(store, tx0.commit_id, tx2.commit_id)
    d_rev = diff(store, tx2.commit_id, tx1.commit_id)

    expected = (TensorDiff("a", "record_only", False, (1, 0, 0), None, False),)
    assert d_adj.tensors == expected
    assert d_adj_noval.tensors == expected
    assert d_dist.tensors == expected
    assert d_rev.tensors == expected


def test_diff_adjacent_distant_parity_kind_change(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing kind (parameter <-> buffer) with identical shape/dtype sets
    kind_shape_dtype_changed=True in both adjacent and distant diffs, whether values stay
    identical (record_only) or change (modified)."""

    class KindNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.same_val = weight(full(2.0, [4, 4]), why="init same", author="alice")
            self.diff_val = weight(full(3.0, [4, 4]), why="init diff", author="alice")

    model = KindNet()
    track(model, store)
    clock = make_clock()

    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "empty step", author="alice", clock=clock, allow_empty=True) as tx1:
        pass

    # Build a valid child commit of tx1 where both tensors switch kind from parameter -> buffer
    # with identical shape/dtype: same_val keeps its exact value, diff_val adds an overlay.
    c1 = store.commit(tx1.commit_id)
    flat1 = store.flat_tree(c1.tree)
    cache = store.import_cache()

    rec_same_old = store.load_record(flat1["same_val"].record, cache)
    rec_diff_old = store.load_record(flat1["diff_val"].record, cache)

    same_val_t = rec_same_old.recipe.materialize()
    diff_old_t = rec_diff_old.recipe.materialize()
    diff_new_recipe = rec_diff_old.recipe.overlay((0, 0), full(10.0), why="bump", author="alice")
    diff_new_t = diff_new_recipe.materialize()

    rec_same_new = arah.WeightRecord(
        rec_same_old.recipe,
        rec_same_old.claims,
        "buffer",
        rec_same_old.basis,
        rec_same_old.citation,
        rec_same_old.derivation,
        rec_same_old.origin,
        arah.digest(same_val_t),
    )
    rec_diff_new = arah.WeightRecord(
        diff_new_recipe,
        rec_diff_old.claims,
        "buffer",
        rec_diff_old.basis,
        rec_diff_old.citation,
        rec_diff_old.derivation,
        rec_diff_old.origin,
        arah.digest(diff_new_t),
    )
    ro_same_oid = store.put_json(RecordObject(rec_same_new.to_json(), pin=None))
    ro_diff_oid = store.put_json(RecordObject(rec_diff_new.to_json(), pin=None))

    flat2 = {
        "same_val": TreeEntry(ro_same_oid, "buffer", (4, 4), "float32", (), False),
        "diff_val": TreeEntry(ro_diff_oid, "buffer", (4, 4), "float32", (), False),
    }
    tree2_oid, tree2_objs = build_trees(flat2)
    for t_obj in tree2_objs:
        store.put_json(t_obj)

    st_same = delta_stats(same_val_t, same_val_t)
    st_diff = delta_stats(diff_old_t, diff_new_t)
    ch_map = {
        "same_val": modified_change(
            st_same, alarm=False, overlays={"kept": 0, "added": 0, "removed": 0}
        ),
        "diff_val": modified_change(
            st_diff,
            alarm=AlarmPolicy().fires(st_diff),
            overlays={"kept": 0, "added": 1, "removed": 0},
        ),
    }
    ch_parts = build_changes(ch_map)
    for part in ch_parts:
        store.put_json(part)

    c2 = Commit(
        [tx1.commit_id],
        tree2_oid,
        c1.model_class,
        "parameter to buffer",
        None,
        "alice",
        c1.time_ns + 60_000_000_000,
        dict(c1.environment),
        store.genesis,
        c1.gradient,
        c1.harness,
        c1.checks,
        [p.oid for p in ch_parts],
        (),
        {},
    )
    c2_oid = store.put_json(c2)

    def forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("adjacent diff must not materialize")

    with monkeypatch.context() as mp:
        mp.setattr(Recipe, "materialize", forbid)
        d_adj = diff(store, tx1.commit_id, c2_oid)
        d_adj_noval = diff(store, tx1.commit_id, c2_oid, values=False)

    d_dist = diff(store, tx0.commit_id, c2_oid)
    d_dist_noval = diff(store, tx0.commit_id, c2_oid, values=False)

    assert d_adj.tensors == d_dist.tensors
    assert d_adj_noval.tensors == d_dist_noval.tensors

    by_name = {td.name: td for td in d_adj.tensors}
    assert list(by_name) == ["diff_val", "same_val"]
    assert by_name["same_val"].status == "record_only"
    assert by_name["same_val"].kind_shape_dtype_changed is True
    assert by_name["same_val"].stats is None
    assert by_name["same_val"].alarm is False

    assert by_name["diff_val"].status == "modified"
    assert by_name["diff_val"].kind_shape_dtype_changed is True
    assert by_name["diff_val"].stats is not None
    assert by_name["diff_val"].stats.changed == 1
    assert by_name["diff_val"].stats.max_abs_delta == 7.0
    assert by_name["diff_val"].overlays == (0, 1, 0)


def test_diff_adjacent_corrupt_omitted_tree_change_raises(store: Store) -> None:
    """If an adjacent commit's Changes omits a real tree record change, diff raises
    StoreCorruptError instead of silently dropping it."""
    model = SmallNet()
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "real edit", author="alice", clock=clock) as tx1:
        tx1.overlay("w", (0, 0), full(9.0), why="bump")

    c1 = store.commit(tx1.commit_id)
    # Build a corrupted child commit with c1's new tree but empty changes=[].
    corrupt_commit = Commit(
        [tx0.commit_id],
        c1.tree,
        c1.model_class,
        "omitted changes",
        None,
        "alice",
        c1.time_ns + 1_000_000_000,
        dict(c1.environment),
        store.genesis,
        c1.gradient,
        c1.harness,
        c1.checks,
        [],
        (),
        {},
    )
    bad_oid = store.put_json(corrupt_commit)

    with pytest.raises(StoreCorruptError) as exc:
        diff(store, tx0.commit_id, bad_oid)
    assert exc.value.path == bad_oid


def test_diff_distant_tampered_unpinned_value_digest_raises(store: Store) -> None:
    """Distant diff(..., values=True) verifies materialized unpinned tensors against
    RecordObject.record['value_digest'] and raises StoreCorruptError on mismatch."""
    model = SmallNet()
    track(model, store)
    clock = make_clock()
    with edit(model, "root", author="alice", clock=clock) as tx0:
        pass
    with edit(model, "step 1", author="alice", clock=clock, allow_empty=True) as tx1:
        pass
    with edit(model, "step 2", author="alice", clock=clock) as tx2:
        tx2.overlay("w", (0, 0), full(5.0), why="bump")

    c2 = store.commit(tx2.commit_id)
    flat2 = store.flat_tree(c2.tree)
    w_entry = flat2["w"]
    orig_ro = store.record(w_entry.record)
    assert orig_ro.pin is None  # default pin="auto" leaves authored recipes unpinned

    # Forge a valid-sha256 RecordObject whose value_digest does not match its recipe output.
    bad_rec = orig_ro.record
    bad_rec["value_digest"] = "0" * 64
    tampered_ro = RecordObject(bad_rec, pin=None)
    tampered_ro_oid = store.put_json(tampered_ro)

    bad_flat = dict(flat2)
    bad_flat["w"] = TreeEntry(
        tampered_ro_oid,
        w_entry.kind,
        w_entry.shape,
        w_entry.dtype,
        w_entry.aliases,
        w_entry.requires_grad,
    )
    bad_tree_oid, tree_objs = build_trees(bad_flat)
    for t_obj in tree_objs:
        store.put_json(t_obj)

    bad_commit = Commit(
        [tx1.commit_id],
        bad_tree_oid,
        c2.model_class,
        "tampered unpinned digest",
        None,
        "alice",
        c2.time_ns + 1_000_000_000,
        dict(c2.environment),
        store.genesis,
        c2.gradient,
        c2.harness,
        c2.checks,
        list(c2.changes),
        (),
        {},
    )
    bad_oid = store.put_json(bad_commit)

    # Tampered on the 'new' side:
    with pytest.raises(StoreCorruptError) as exc_new:
        diff(store, tx0.commit_id, bad_oid, values=True)
    assert exc_new.value.path == tampered_ro_oid

    # Tampered on the 'old' side (reverse direction):
    with pytest.raises(StoreCorruptError) as exc_old:
        diff(store, bad_oid, tx0.commit_id, values=True)
    assert exc_old.value.path == tampered_ro_oid


def test_show_harness_tools_allowed_empty_vs_none(store: Store) -> None:
    """show() distinguishes Harness(tools_allowed=()) from Harness(tools_allowed=None) and
    never renders a blank tools_allowed= field."""
    model = SmallNet()
    track(model, store)
    clock = make_clock(start_sec=1_795_996_800, step_sec=60)

    with edit(model, "unset harness", author="alice", harness=Harness(), clock=clock) as tx0:
        pass
    with edit(
        model,
        "empty allowlist",
        author="alice",
        harness=Harness(tools_allowed=(), forward_passes=0, eval_queries=0),
        clock=clock,
        allow_empty=True,
    ) as tx1:
        pass
    with edit(
        model,
        "explicit allowlist",
        author="alice",
        harness=Harness(tools_allowed=("edit", "inspect"), forward_passes=2, eval_queries=5),
        clock=clock,
        allow_empty=True,
    ) as tx2:
        pass

    s_none = show(store, tx0.commit_id)
    s_empty = show(store, tx1.commit_id)
    s_list = show(store, tx2.commit_id)

    assert "harness: tools_allowed=none forward_passes=none eval_queries=none" in s_none
    assert "harness: tools_allowed=[] forward_passes=0 eval_queries=0" in s_empty
    assert "tools_allowed= " not in s_empty
    assert "harness: tools_allowed=[edit, inspect] forward_passes=2 eval_queries=5" in s_list
