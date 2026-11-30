"""Tests for :mod:`arah.history.blame` and :meth:`arah.store.Store.blame`."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.recipe._funcs import ramp

import arah
from arah import WeightRecord, weight
from arah._io import environment
from arah.edit import edit
from arah.edit.tracking import track
from arah.errors import StoreCorruptError, StoreError
from arah.history import HistoryBlame, blame
from arah.recipe import Overlay, Recipe, full, imported, zeros
from arah.recipe import from_function as from_fn
from arah.recipe.external import _FUNCTIONS, _FUNCTIONS_LOCK
from arah.recipe.recipe import OverlayOp
from arah.region import Region
from arah.store import (
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    Store,
    TreeEntry,
    build_trees,
)
from arah.store.objects import UNSUPPORTED_FORMAT
from arah.tensor_id import TensorSpec, digest, dtype_name

# --------------------------------------------------------------------------- helpers


class SimpleNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(full(1.0, [4, 4]), why="ones", author="alice")
        self.b = weight(zeros([4]), why="zeros", author="alice")


class DeepNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = arah.Module()
        self.encoder.layer0 = arah.Module()
        self.encoder.layer0.proj = weight(zeros([4, 4]), why="enc init", author="alice")
        self.decoder = arah.Module()
        self.decoder.layer0 = arah.Module()
        self.decoder.layer0.proj = weight(zeros([4, 4]), why="dec init", author="alice")
        self.other = arah.Module()
        self.other.sub = arah.Module()
        self.other.sub.w = weight(full(2.0, [2, 2]), why="other", author="alice")


class TiedNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = arah.Module()
        self.embed.weight = weight(zeros([4, 4]), why="shared table", author="alice")
        self.head = arah.Module()
        self.head.weight = self.embed.weight


def new_store(tmp_path: Path, **kw: Any) -> Store:
    project = tmp_path / "proj"
    project.mkdir(exist_ok=True)
    return Store.init(project, **kw)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    s = new_store(tmp_path)
    yield s
    s.close()


def _make_record(recipe: Recipe, *, pin: bool = False) -> tuple[RecordObject, torch.Tensor]:
    t = recipe.materialize()
    d = digest(t)
    rec = WeightRecord(
        recipe=recipe,
        claims=(),
        kind="parameter",
        basis=arah.Basis.author_choice,
        citation=None,
        derivation=None,
        origin=arah.module.origin_of(recipe),
        value_digest=d,
    )
    return RecordObject(rec.to_json(), d if pin else None), t


def _make_commit(
    store: Store,
    tree_oid: str,
    parents: tuple[str, ...],
    why: str,
    *,
    author: str = "alice",
    time_ns: int = 1,
) -> Commit:
    return Commit(
        parents=parents,
        tree=tree_oid,
        model_class="tests.history.test_blame:SimpleNet",
        why=why,
        message=None,
        author=author,
        time_ns=time_ns,
        environment=environment(),
        store_genesis=store.genesis,
        gradient=GradientInfo(
            label="unknown",
            hook_events=0,
            grad_present=(),
            grad_present_total=0,
            declared_note=None,
            tracked=False,
        ),
        harness=Harness(),
        checks=CheckResults(
            audit_ok=True,
            drift_check="full",
            verifiers=(),
            alarms=(),
            on_alarm="record",
        ),
        changes=(),
        unchecked_allowed=(),
        extensions={},
    )


def _commit_flat(
    store: Store,
    flat: dict[str, TreeEntry],
    parents: tuple[str, ...],
    why: str,
    *,
    author: str = "alice",
    time_ns: int = 1,
    branch: str | None = "main",
) -> str:
    root_oid, trees = build_trees(flat)
    for t in trees:
        store.put_json(t)
    oid = store.put_json(
        _make_commit(store, root_oid, parents, why, author=author, time_ns=time_ns)
    )
    if branch is not None:
        expected = parents[0] if parents else None
        store.update_ref(branch, oid, expected=expected, author=author, message=why)
    return oid


def _entry_for(ro: RecordObject, spec: TensorSpec, aliases: tuple[str, ...] = ()) -> TreeEntry:
    return TreeEntry(
        record=ro.oid,
        kind="parameter",
        shape=spec.shape,
        dtype=dtype_name(spec.dtype),
        aliases=aliases,
        requires_grad=spec.dtype.is_floating_point,
    )


# --------------------------------------------------------------------------- core tests


def test_blame_finds_introducing_commit(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id
    assert c0 is not None

    with edit(m, "ov0 row 0", author="alice") as tx:
        tx.overlay("w", (0, slice(None)), full(2.0, [1, 4]), why="row 0")
    c1 = tx.commit_id
    assert c1 is not None

    with edit(m, "touch b only", author="bob") as tx:
        tx.overlay("b", (slice(0, 2),), full(9.0, [2]), why="bias")
    c2 = tx.commit_id
    assert c2 is not None

    with edit(m, "ov1 col 3", author="carol") as tx:
        tx.overlay("w", (slice(None), 3), full(3.0, [4, 1]), why="col 3")
    c3 = tx.commit_id
    assert c3 is not None

    # Base element untouched by overlays -> introduced in root commit c0
    r_base = blame(store, "w", (2, 1))
    assert r_base == HistoryBlame(
        name="w",
        index=(2, 1),
        overlay_position=None,
        overlay_json=None,
        introduced_by=c0,
        chain=(),
    )

    # Row 0 col 1 -> overlay 0 introduced in c1
    r_ov0 = store.blame("w", (0, 1))
    assert r_ov0.name == "w"
    assert r_ov0.index == (0, 1)
    assert r_ov0.overlay_position == 0
    assert r_ov0.introduced_by == c1
    assert r_ov0.chain == ((0, c1),)
    assert r_ov0.overlay_json is not None
    assert r_ov0.overlay_json["why"] == "row 0"
    assert r_ov0.overlay_json["op"] == "set"

    # Negative index (-4, -1) normalizes to (0, 3) -> shadowed by ov1 in c3
    r_neg = blame(store, "w", [-4, -1])
    assert r_neg.index == (0, 3)
    assert r_neg.overlay_position == 1
    assert r_neg.introduced_by == c3
    assert r_neg.chain == ((1, c3),)
    assert r_neg.overlay_json is not None
    assert r_neg.overlay_json["why"] == "col 3"

    # Older revision HEAD~1 (c2) still sees ov0 at (0, 3)
    r_old = blame(store, "w", (0, -1), rev="HEAD~1")
    assert r_old.index == (0, 3)
    assert r_old.overlay_position == 0
    assert r_old.introduced_by == c1
    assert r_old.chain == ((0, c1),)

    # Revision prefix also works
    r_prefix = blame(store, "w", (0, 3), rev=c0[:10])
    assert r_prefix.overlay_position is None
    assert r_prefix.introduced_by == c0


def test_blame_base_after_replace(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id
    assert c0 is not None

    with edit(m, "add overlay", author="alice") as tx:
        tx.overlay("w", (0, 0), full(5.0, [1, 1]), why="bump corner")
    c1 = tx.commit_id
    assert c1 is not None

    # Replace base while keeping the same overlay: base is introduced by c2, overlay still c1
    kept_ov = arah.records(m)["w"].recipe.overlays[0]
    spec = TensorSpec((4, 4), torch.float32)
    with edit(m, "replace base keep overlay", author="bob") as tx:
        tx.replace(
            "w",
            Recipe(spec, full(2.0, [4, 4]), why="new base", author="bob", overlays=(kept_ov,)),
        )
    c2 = tx.commit_id
    assert c2 is not None

    r_base_c2 = blame(store, "w", (1, 1))
    assert r_base_c2.overlay_position is None
    assert r_base_c2.overlay_json is None
    assert r_base_c2.introduced_by == c2
    assert r_base_c2.chain == ()

    r_ov_c2 = blame(store, "w", (0, 0))
    assert r_ov_c2.overlay_position == 0
    assert r_ov_c2.introduced_by == c1
    assert r_ov_c2.chain == ((0, c1),)

    # Replace whole recipe with a fresh base and no overlays
    with edit(m, "replace whole recipe", author="carol") as tx:
        tx.replace("w", Recipe.of(full(7.0, [4, 4]), why="fresh start", author="carol"))
    c3 = tx.commit_id
    assert c3 is not None

    r_c3 = blame(store, "w", (0, 0))
    assert r_c3.overlay_position is None
    assert r_c3.overlay_json is None
    assert r_c3.introduced_by == c3
    assert r_c3.chain == ()


def test_chain_commits(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id
    assert c0 is not None

    # Commit 1: set on row 1
    with edit(m, "set row 1", author="alice") as tx:
        tx.overlay("w", (1, slice(None)), full(4.0, [1, 4]), why="set row 1", op="set")
    c1 = tx.commit_id
    assert c1 is not None

    # Commit 2: add on col 2 (touches (1, 2) and also (0, 2) which has no prior set)
    with edit(m, "add col 2", author="bob") as tx:
        tx.overlay("w", (slice(None), 2), full(0.5, [4, 1]), why="add col 2", op="add")
    c2 = tx.commit_id
    assert c2 is not None

    # Commit 3: mul on whole tensor
    with edit(m, "mul all", author="carol") as tx:
        tx.overlay("w", (slice(None), slice(None)), full(2.0, [4, 4]), why="scale all", op="mul")
    c3 = tx.commit_id
    assert c3 is not None

    # (1, 2): set in c1 (pos 0), add in c2 (pos 1), mul in c3 (pos 2)
    r = blame(store, "w", (1, 2))
    assert r.overlay_position == 2
    assert r.introduced_by == c3
    assert r.chain == ((0, c1), (1, c2), (2, c3))
    assert r.overlay_json is not None
    assert r.overlay_json["op"] == "mul"
    assert r.overlay_json["why"] == "scale all"

    # (0, 2): no set touched it; add in c2 (pos 1) + mul in c3 (pos 2)
    r_no_set = blame(store, "w", (0, 2))
    assert r_no_set.overlay_position == 2
    assert r_no_set.introduced_by == c3
    assert r_no_set.chain == ((1, c2), (2, c3))

    # Matches Recipe.blame_chain on the live head recipe
    head_recipe = arah.records(m)["w"].recipe
    assert [p for p, _ in r.chain] == [p for p, _ in head_recipe.blame_chain((1, 2))]
    assert [p for p, _ in r_no_set.chain] == [p for p, _ in head_recipe.blame_chain((0, 2))]
    assert c0 != c1


def test_blame_needs_no_blobs_or_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = new_store(tmp_path, pin="all")
    try:
        src = torch.arange(16, dtype=torch.float32).reshape(4, 4)

        class ExtNet(arah.Module):
            def __init__(self) -> None:
                super().__init__()
                self.imp = weight(imported(src, "test-import"), why="imp", author="a")
                self.fn = weight(from_fn(ramp, [4, 4], step=2.0), why="fn", author="a")

        m = ExtNet()
        track(m, store)
        with edit(m, "root", author="a") as tx:
            pass
        c0 = tx.commit_id
        assert c0 is not None

        with edit(m, "overlay both", author="a") as tx:
            tx.overlay("imp", (0, slice(None)), full(3.0, [1, 4]), why="imp ov", op="add")
            tx.overlay("fn", (slice(None), 1), from_fn(ramp, [4, 1], step=3.0), why="fn ov")
        c1 = tx.commit_id
        assert c1 is not None

        # Delete ALL tensor blobs from .arah/objects/tensor
        tensor_dir = store.root / "objects" / "tensor"
        deleted_blobs = 0
        for p in tensor_dir.rglob("*.safetensors"):
            p.unlink()
            deleted_blobs += 1
        assert deleted_blobs >= 2

        # Unregister the @weight_function from _FUNCTIONS
        fn_key = f"{ramp.__module__}:{ramp.__qualname__}"
        with _FUNCTIONS_LOCK:
            saved = _FUNCTIONS.pop(fn_key)

        # Also prove Recipe.from_json is NEVER called
        def _forbid_from_json(*args: object, **kwargs: object) -> Any:
            raise AssertionError("blame must never call Recipe.from_json")

        monkeypatch.setattr(Recipe, "from_json", classmethod(_forbid_from_json))

        try:
            r_imp = blame(store, "imp", (0, 2))
            assert r_imp.overlay_position == 0
            assert r_imp.introduced_by == c1
            assert r_imp.chain == ((0, c1),)

            r_imp_base = blame(store, "imp", (2, 2))
            assert r_imp_base.overlay_position is None
            assert r_imp_base.introduced_by == c0

            r_fn = blame(store, "fn", (3, 1))
            assert r_fn.overlay_position == 0
            assert r_fn.introduced_by == c1
            assert r_fn.chain == ((0, c1),)

            r_fn_base = blame(store, "fn", (3, 0))
            assert r_fn_base.overlay_position is None
            assert r_fn_base.introduced_by == c0
        finally:
            with _FUNCTIONS_LOCK:
                _FUNCTIONS[fn_key] = saved
    finally:
        store.close()


def test_blame_absent_tensor_raises_no_such_tensor(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice"):
        pass

    with pytest.raises(StoreError) as exc:
        blame(store, "does.not.exist", (0,))
    assert exc.value.code == "store.no_such_tensor"
    assert exc.value.path == "does.not.exist"

    # A subtree prefix (not a tensor leaf) is also no_such_tensor
    dm = DeepNet()
    store2_dir = store.root.parent / "other_proj"
    store2_dir.mkdir()
    with Store.init(store2_dir) as s2:
        track(dm, s2)
        with edit(dm, "root", author="alice"):
            pass
        with pytest.raises(StoreError) as exc2:
            blame(s2, "encoder.layer0", (0, 0))
        assert exc2.value.code == "store.no_such_tensor"
        assert exc2.value.path == "encoder.layer0"


def test_blame_out_of_bounds_and_bad_index_raises(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice"):
        pass

    # Out of bounds (positive and negative)
    for bad in [(4, 0), (0, 4), (-5, 0), (0, -5), (100, 0)]:
        with pytest.raises(StoreError) as exc:
            blame(store, "w", bad)
        assert exc.value.code == "store.invalid"

    # Wrong rank
    for bad_rank in [(), (0,), (0, 0, 0)]:
        with pytest.raises(StoreError) as exc:
            blame(store, "w", bad_rank)
        assert exc.value.code == "store.invalid"

    # Bad element types (bool, np.bool_, float, str, None)
    for bad_elem in [(True, 0), (0, False), (np.bool_(True), 0), (1.0, 0), ("0", 0), (None, 0)]:
        with pytest.raises(StoreError) as exc:
            blame(store, "w", bad_elem)  # type: ignore[arg-type]
        assert exc.value.code == "store.invalid"

    # Non-sequence index (int, str, bytes, ndarray, tensor)
    for bad_seq in [0, "00", b"00", np.array([0, 0]), torch.tensor([0, 0])]:
        with pytest.raises(StoreError) as exc:
            blame(store, "w", bad_seq)  # type: ignore[arg-type]
        assert exc.value.code == "store.invalid"

    # numpy integer scalars ARE accepted and coerced to plain int
    r_np = blame(store, "w", (np.int64(-1), np.int32(2)))
    assert r_np.index == (3, 2)
    assert all(type(c) is int for c in r_np.index)

    # Bad name / bad store
    for bad_name in ["", "   ", ".w", "w.", "a..b", 123, None]:
        with pytest.raises(StoreError) as exc:
            blame(store, bad_name, (0, 0))  # type: ignore[arg-type]
        assert exc.value.code == "store.invalid"

    with pytest.raises(StoreError) as exc:
        blame("not a store", "w", (0, 0))  # type: ignore[arg-type]
    assert exc.value.code == "store.invalid"

    # 0-size dimension tensor: any index is out of bounds
    spec0 = TensorSpec((0, 4), torch.float32)
    ro0, _ = _make_record(Recipe.of(zeros([0, 4]), why="empty", author="a"))
    store.put_json(ro0)
    head = store.resolve("HEAD")
    _commit_flat(store, {"empty": _entry_for(ro0, spec0)}, (head,), "add empty", time_ns=2)
    with pytest.raises(StoreError) as exc:
        blame(store, "empty", (0, 0))
    assert exc.value.code == "store.invalid"


def test_blame_deep_history_iterative(store: Store) -> None:
    """History deeper than Python's recursion limit (1200+ commits) walks iteratively."""
    spec = TensorSpec((2, 2), torch.float32)
    r0 = Recipe.of(zeros([2, 2]), why="init", author="alice")
    ro0, _ = _make_record(r0)
    store.put_json(ro0)

    c0 = _commit_flat(store, {"w": _entry_for(ro0, spec)}, (), "root", time_ns=1)

    r1 = r0.overlay((0, 0), full(1.0, [1, 1]), why="ov0", author="alice")
    ro1, _ = _make_record(r1)
    store.put_json(ro1)
    c1 = _commit_flat(store, {"w": _entry_for(ro1, spec)}, (c0,), "ov0", time_ns=2)

    # Build 1200 commits on top (alternating another tensor so trees change too)
    other_spec = TensorSpec((1,), torch.float32)
    parent = c1
    entry_w = _entry_for(ro1, spec)
    ro_other_a, _ = _make_record(Recipe.of(full(1.0, [1]), why="a", author="alice"))
    ro_other_b, _ = _make_record(Recipe.of(full(2.0, [1]), why="b", author="alice"))
    store.put_json(ro_other_a)
    store.put_json(ro_other_b)
    other_entries = [_entry_for(ro_other_a, other_spec), _entry_for(ro_other_b, other_spec)]

    # Pre-build the two alternating tree roots once (fast!) and chain 1200 commits
    roots: list[str] = []
    for oe in other_entries:
        root_oid, trees = build_trees({"w": entry_w, "other": oe})
        for t in trees:
            store.put_json(t)
        roots.append(root_oid)

    env = environment()
    grad = GradientInfo(
        label="unknown",
        hook_events=0,
        grad_present=(),
        grad_present_total=0,
        declared_note=None,
        tracked=False,
    )
    harness = Harness()
    checks = CheckResults(
        audit_ok=True,
        drift_check="full",
        verifiers=(),
        alarms=(),
        on_alarm="record",
    )
    for k in range(1200):
        c = Commit(
            parents=(parent,),
            tree=roots[k & 1],
            model_class="tests.history.test_blame:SimpleNet",
            why=f"step {k}",
            message=None,
            author="alice",
            time_ns=10 + k,
            environment=env,
            store_genesis=store.genesis,
            gradient=grad,
            harness=harness,
            checks=checks,
            changes=(),
            unchecked_allowed=(),
            extensions={},
        )
        parent = store.put_json(c)
    store.update_ref("main", parent, expected=c1, author="alice", message="fast-forward")

    # Both overlay and base blame walk all 1200+ commits without hitting RecursionError
    res_ov = blame(store, "w", (0, 0))
    assert res_ov.overlay_position == 0
    assert res_ov.introduced_by == c1
    assert res_ov.chain == ((0, c1),)

    res_base = blame(store, "w", (1, 1))
    assert res_base.overlay_position is None
    assert res_base.introduced_by == c0
    assert res_base.chain == ()


def test_blame_does_not_load_unrelated_subtrees(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = DeepNet()
    track(m, store)
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id
    assert c0 is not None

    with edit(m, "edit encoder", author="alice") as tx:
        tx.overlay("encoder.layer0.proj", (0, 0), full(1.0, [1, 1]), why="enc 1")
    c1 = tx.commit_id
    assert c1 is not None

    # Several commits modifying decoder and other (leaving encoder untouched)
    with edit(m, "edit decoder", author="bob") as tx:
        tx.overlay("decoder.layer0.proj", (1, 1), full(2.0, [1, 1]), why="dec 1")
    with edit(m, "edit other", author="carol") as tx:
        tx.overlay("other.sub.w", (0, 0), full(3.0, [1, 1]), why="oth 1")
    with edit(m, "edit encoder again", author="alice") as tx:
        tx.overlay("encoder.layer0.proj", (0, 0), full(4.0, [1, 1]), why="enc 2", op="add")
    c4 = tx.commit_id
    assert c4 is not None

    # Collect all unrelated subtree oids ("decoder", "other") across all commits
    unrelated_oids: set[str] = set()
    cur = c4
    while True:
        cm = store.commit(cur)
        root_tree = store.tree(cm.tree)
        for seg in ("decoder", "other"):
            sub = root_tree.entries[seg]
            assert isinstance(sub, str)
            unrelated_oids.add(sub)
            for child in store.tree(sub).entries.values():
                if isinstance(child, str):
                    unrelated_oids.add(child)
        if not cm.parents:
            break
        cur = cm.parents[0]

    # Spy on store.tree and store.record and forbid flat_tree
    loaded_trees: list[str] = []
    loaded_records: list[str] = []
    orig_tree = store.tree
    orig_record = store.record

    def spy_tree(oid: str) -> Any:
        loaded_trees.append(oid)
        return orig_tree(oid)

    def spy_record(oid: str) -> Any:
        loaded_records.append(oid)
        return orig_record(oid)

    def forbid_flat_tree(oid: str) -> Any:
        raise AssertionError("blame must not call flat_tree")

    monkeypatch.setattr(store, "tree", spy_tree)
    monkeypatch.setattr(store, "record", spy_record)
    monkeypatch.setattr(store, "flat_tree", forbid_flat_tree)

    res = blame(store, "encoder.layer0.proj", (0, 0))
    assert res.overlay_position == 1
    assert res.introduced_by == c4
    assert res.chain == ((0, c1), (1, c4))

    # Zero unrelated subtrees were ever loaded
    assert unrelated_oids.isdisjoint(loaded_trees)
    # Record loads only occurred when record oid changed (c4, c3->c1 record, c0 record = 3 loads)
    assert len(loaded_records) == 3
    assert c0 != c1


def test_blame_overlay_json_mutation_does_not_poison_cache(store: Store) -> None:
    m = SimpleNet()
    track(m, store)
    with edit(m, "root", author="alice"):
        pass
    with edit(m, "ov", author="alice") as tx:
        tx.overlay("w", (0, slice(1, 3)), full(5.0, [1, 2]), why="original why")

    r1 = blame(store, "w", (0, 1))
    assert r1.overlay_json is not None
    orig_snapshot = dict(r1.overlay_json)

    # Aggressively mutate top-level and nested structures of overlay_json
    r1.overlay_json["why"] = "POISONED"
    r1.overlay_json["region"]["axes"].append({"index": [999]})
    r1.overlay_json["construction"]["params"]["POISON"] = 42

    # Second blame call returns pristine data
    r2 = blame(store, "w", (0, 1))
    assert r2.overlay_json is not None
    assert r2.overlay_json["why"] == "original why"
    assert len(r2.overlay_json["region"]["axes"]) == 2
    assert "POISON" not in r2.overlay_json["construction"]["params"]
    assert r2.overlay_json["op"] == orig_snapshot["op"]

    # Cached RecordObject is also pristine
    head_tree = store.tree(store.commit(store.resolve("HEAD")).tree)
    entry = head_tree.entries["w"]
    assert isinstance(entry, TreeEntry)
    stored_ov = store.record(entry.record).record["recipe"]["overlays"][0]
    assert stored_ov["why"] == "original why"
    assert len(stored_ov["region"]["axes"]) == 2


def test_blame_tied_alias(store: Store) -> None:
    m = TiedNet()
    track(m, store)
    with edit(m, "root", author="alice") as tx:
        pass
    c0 = tx.commit_id
    assert c0 is not None

    with edit(m, "overlay via alias", author="bob") as tx:
        tx.overlay("head.weight", (2, slice(None)), full(3.0, [1, 4]), why="via alias")
    c1 = tx.commit_id
    assert c1 is not None

    with edit(m, "overlay via canonical", author="carol") as tx:
        tx.overlay("embed.weight", (2, 1), full(1.0, [1, 1]), why="via canon", op="add")
    c2 = tx.commit_id
    assert c2 is not None

    # Blaming via canonical name and via alias return identical results
    r_canon = blame(store, "embed.weight", (2, 1))
    r_alias = blame(store, "head.weight", (2, 1))
    assert r_alias == r_canon
    assert r_alias.name == "embed.weight"
    assert r_alias.overlay_position == 1
    assert r_alias.introduced_by == c2
    assert r_alias.chain == ((0, c1), (1, c2))

    # Base element via alias
    r_base = blame(store, "head.weight", (0, 0))
    assert r_base.name == "embed.weight"
    assert r_base.overlay_position is None
    assert r_base.introduced_by == c0
    assert r_base.chain == ()


def test_blame_delete_and_readd(store: Store) -> None:
    spec = TensorSpec((2, 2), torch.float32)
    r_with_ov = Recipe.of(zeros([2, 2]), why="init", author="a").overlay(
        (0, 0), full(1.0, [1, 1]), why="ov", author="a"
    )
    ro, _ = _make_record(r_with_ov)
    store.put_json(ro)
    entry = _entry_for(ro, spec)

    c1 = _commit_flat(store, {"w": entry}, (), "add w", time_ns=1)
    c2 = _commit_flat(store, {}, (c1,), "delete w", time_ns=2)
    c3 = _commit_flat(store, {"w": entry}, (c2,), "re-add w", time_ns=3)

    # Even though c1 and c3 share the exact same record oid, c2 deleted w so c3 introduced it
    r_ov = blame(store, "w", (0, 0))
    assert r_ov.overlay_position == 0
    assert r_ov.introduced_by == c3
    assert r_ov.chain == ((0, c3),)

    r_base = blame(store, "w", (1, 1))
    assert r_base.overlay_position is None
    assert r_base.introduced_by == c3


def test_blame_non_linear_branches(store: Store) -> None:
    spec = TensorSpec((2, 2), torch.float32)
    r0 = Recipe.of(zeros([2, 2]), why="init", author="a")
    r_main = r0.overlay((0, 0), full(1.0, [1, 1]), why="main ov", author="a")
    r_exp = r0.overlay((0, 0), full(9.0, [1, 1]), why="exp ov", author="b")
    ro0, _ = _make_record(r0)
    ro_main, _ = _make_record(r_main)
    ro_exp, _ = _make_record(r_exp)
    store.put_json(ro0)
    store.put_json(ro_main)
    store.put_json(ro_exp)

    c0 = _commit_flat(store, {"w": _entry_for(ro0, spec)}, (), "root", time_ns=1)
    c_main = _commit_flat(store, {"w": _entry_for(ro_main, spec)}, (c0,), "main edit", time_ns=2)
    store.create_branch("exp", c0, author="b")
    c_exp = _commit_flat(
        store, {"w": _entry_for(ro_exp, spec)}, (c0,), "exp edit", time_ns=3, branch="exp"
    )

    res_main = blame(store, "w", (0, 0), rev="main")
    assert res_main.introduced_by == c_main
    assert res_main.overlay_json is not None
    assert res_main.overlay_json["why"] == "main ov"

    res_exp = blame(store, "w", (0, 0), rev="exp")
    assert res_exp.introduced_by == c_exp
    assert res_exp.overlay_json is not None
    assert res_exp.overlay_json["why"] == "exp ov"

    # Untouched element blames common root c0 on both branches
    assert blame(store, "w", (1, 1), rev="main").introduced_by == c0
    assert blame(store, "w", (1, 1), rev="exp").introduced_by == c0


def test_blame_scalar_tensor(store: Store) -> None:
    spec = TensorSpec((), torch.float32)
    r0 = Recipe.of(full(1.0, []), why="scalar", author="a")
    r1 = r0.overlay((), full(2.0, []), why="scale", author="a", op="mul")
    ro0, _ = _make_record(r0)
    ro1, _ = _make_record(r1)
    store.put_json(ro0)
    store.put_json(ro1)

    c0 = _commit_flat(store, {"s": _entry_for(ro0, spec)}, (), "root", time_ns=1)
    c1 = _commit_flat(store, {"s": _entry_for(ro1, spec)}, (c0,), "mul", time_ns=2)

    res_head = blame(store, "s", ())
    assert res_head.index == ()
    assert res_head.overlay_position == 0
    assert res_head.introduced_by == c1
    assert res_head.chain == ((0, c1),)

    res_root = blame(store, "s", (), rev=c0)
    assert res_root.index == ()
    assert res_root.overlay_position is None
    assert res_root.introduced_by == c0
    assert res_root.chain == ()


def test_blame_corrupt_and_unsupported_recipe(store: Store) -> None:
    spec = TensorSpec((2,), torch.float32)
    r0 = Recipe.of(zeros([2]), why="init", author="a")
    ro0, _ = _make_record(r0)
    base_rec = ro0.record

    # Corrupt recipe (bad op)
    bad_rec = dict(base_rec)
    bad_rec["recipe"] = {
        **base_rec["recipe"],
        "overlays": [
            {
                "region": Region.parse((0,), (2,)).to_json(),
                "construction": {"kind": "zeros", "params": {}},
                "why": "x",
                "author": "a",
                "op": "xor",
                "claims": [],
                "basis": "author_choice",
                "citation": None,
                "derivation": None,
            }
        ],
    }
    ro_bad = RecordObject(bad_rec, None)
    store.put_json(ro_bad)
    c_bad = _commit_flat(store, {"w": _entry_for(ro_bad, spec)}, (), "bad", time_ns=1)
    with pytest.raises(StoreCorruptError):
        blame(store, "w", (0,), rev=c_bad)

    # Unsupported future recipe format
    fut_rec = dict(base_rec)
    fut_rec["recipe"] = {**base_rec["recipe"], "format": "arah-recipe-v2"}
    ro_fut = RecordObject(fut_rec, None)
    store.put_json(ro_fut)
    c_fut = _commit_flat(store, {"w": _entry_for(ro_fut, spec)}, (c_bad,), "future", time_ns=2)
    with pytest.raises(StoreError) as exc:
        blame(store, "w", (0,), rev=c_fut)
    assert exc.value.code == UNSUPPORTED_FORMAT


def test_blame_unborn_and_closed_store(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    with pytest.raises(StoreError) as exc:
        blame(s, "w", (0,))
    assert exc.value.code == "store.unborn"

    s.close()
    with pytest.raises(StoreError) as exc2:
        s.blame("w", (0,))
    assert exc2.value.code == "store.closed"


# --------------------------------------------------------------------------- Hypothesis


@st.composite
def _overlay_history(draw: st.DrawFn) -> dict[str, Any]:
    rank = draw(st.integers(min_value=1, max_value=3))
    shape = tuple(draw(st.integers(min_value=1, max_value=5)) for _ in range(rank))
    n_commits = draw(st.integers(min_value=1, max_value=6))

    commits: list[list[Overlay]] = []
    for c_idx in range(n_commits):
        n_ov = draw(st.integers(min_value=0, max_value=2))
        batch: list[Overlay] = []
        for o_idx in range(n_ov):
            axes: list[Any] = []
            for d in shape:
                kind = draw(st.sampled_from(["slice", "int", "list"]))
                if kind == "slice":
                    start = draw(st.integers(min_value=-d, max_value=d))
                    stop = draw(st.integers(min_value=-d, max_value=d))
                    step = draw(st.integers(min_value=1, max_value=max(1, d)))
                    axes.append(slice(start, stop, step))
                elif kind == "int":
                    axes.append(draw(st.integers(min_value=-d, max_value=d - 1)))
                else:
                    k = draw(st.integers(min_value=1, max_value=d))
                    vals = draw(
                        st.lists(
                            st.integers(min_value=-d, max_value=d - 1),
                            min_size=k,
                            max_size=k,
                            unique_by=lambda v, dim=d: v % dim,
                        )
                    )
                    axes.append(vals)
            region = Region.parse(tuple(axes), shape)
            block = region.shape(shape)
            op: OverlayOp = draw(st.sampled_from(["set", "add", "mul"]))
            val = float(c_idx * 10 + o_idx + 1)
            batch.append(
                Overlay(
                    region=region,
                    construction=full(val, block),
                    why=f"c{c_idx}_o{o_idx}",
                    author="hyp",
                    op=op,
                )
            )
        commits.append(batch)

    # Query index (may include negative coordinates)
    query = tuple(draw(st.integers(min_value=-d, max_value=d - 1)) for d in shape)
    return {"shape": shape, "commits": commits, "query": query}


@settings(max_examples=25, deadline=None)
@given(case=_overlay_history())
def test_blame_matches_recipe_blame_hypothesis(case: dict[str, Any]) -> None:
    shape: tuple[int, ...] = case["shape"]
    batches: list[list[Overlay]] = case["commits"]
    query: tuple[int, ...] = case["query"]
    spec = TensorSpec(shape, torch.float32)

    with tempfile.TemporaryDirectory() as td, Store.init(Path(td)) as s:
        recipe = Recipe.of(zeros(shape), why="base", author="hyp")
        ro, _ = _make_record(recipe)
        s.put_json(ro)
        root_oid = _commit_flat(s, {"w": _entry_for(ro, spec)}, (), "root", time_ns=1)

        parent = root_oid
        introduced_at: list[str] = []
        for step, batch in enumerate(batches, start=1):
            if batch:
                recipe = recipe.with_overlays(batch)
                ro, _ = _make_record(recipe)
                s.put_json(ro)
            parent = _commit_flat(
                s,
                {"w": _entry_for(ro, spec)},
                (parent,),
                f"step {step}",
                time_ns=step + 1,
            )
            introduced_at.extend([parent] * len(batch))

        res = blame(s, "w", query)
        rb = recipe.blame(query)
        rc = recipe.blame_chain(query)

        expected_idx = tuple(i % d for i, d in zip(query, shape, strict=True))
        assert res.name == "w"
        assert res.index == expected_idx
        assert [p for p, _ in res.chain] == [p for p, _ in rc]

        if rb is None:
            assert res.overlay_position is None
            assert res.overlay_json is None
            assert res.introduced_by == root_oid
            assert res.chain == ()
        else:
            pos, ov = rb
            assert res.overlay_position == pos
            assert res.overlay_json == ov.to_json()
            assert res.introduced_by == introduced_at[pos]
            assert res.chain == tuple((p, introduced_at[p]) for p, _ in rc)


def test_blame_tied_alias_symmetric_across_rename_and_new_tie(store: Store) -> None:
    """Blaming a tied tensor returns the exact same HistoryBlame regardless of which alias
    the caller names, even when canonical/alias roles swap or a new earlier-sorted tie joins."""
    spec = TensorSpec((2, 2), torch.float32)
    r0 = Recipe.of(zeros([2, 2]), why="base", author="alice").overlay(
        (0, 0), full(1.0), why="ov0", author="alice"
    )
    ro0, _ = _make_record(r0)
    store.put_json(ro0)

    # Case 1: c0 has untied dec.weight; c1 adds enc.weight tied to dec.weight (canonical shifts).
    c0 = _commit_flat(store, {"dec.weight": _entry_for(ro0, spec)}, (), "c0", time_ns=1)
    c1 = _commit_flat(
        store,
        {"enc.weight": _entry_for(ro0, spec, aliases=("dec.weight",))},
        (c0,),
        "c1",
        time_ns=2,
    )
    b_canon = blame(store, "enc.weight", (0, 0))
    b_alias = blame(store, "dec.weight", (0, 0))
    assert b_canon == b_alias
    assert b_canon.name == "enc.weight"
    assert b_canon.introduced_by == c0
    assert b_canon.chain == ((0, c0),)
    # Base element also walks through the tie identically
    assert blame(store, "enc.weight", (1, 1)) == blame(store, "dec.weight", (1, 1))
    assert blame(store, "enc.weight", (1, 1)).introduced_by == c0

    # Case 2: c2 swaps canonical/alias roles and adds a 3rd tie.
    _commit_flat(
        store,
        {"a.weight": _entry_for(ro0, spec, aliases=("dec.weight", "enc.weight"))},
        (c1,),
        "c2",
        time_ns=3,
    )
    b_a = blame(store, "a.weight", (0, 0))
    b_d = blame(store, "dec.weight", (0, 0))
    b_e = blame(store, "enc.weight", (0, 0))
    assert b_a == b_d == b_e
    assert b_a.introduced_by == c0


def test_blame_rejects_hostile_index_types_and_dtype_mismatch(store: Store) -> None:
    """Rejects memoryview, boolean tensors, bad __index__ objects, and dtype mismatch."""
    spec = TensorSpec((2, 2), torch.float32)
    r0 = Recipe.of(zeros([2, 2]), why="base", author="alice")
    ro0, _ = _make_record(r0)
    store.put_json(ro0)
    c0 = _commit_flat(store, {"w": _entry_for(ro0, spec)}, (), "c0", time_ns=1)

    class _BadIndex:
        def __index__(self) -> int:
            raise ValueError("boom")

    for bad_idx in (
        memoryview(b"\x00\x01"),
        (torch.tensor(True), 0),
        (torch.tensor(0), 0),
        (_BadIndex(), 0),
    ):
        with pytest.raises(StoreError) as exc_info:
            blame(store, "w", bad_idx)  # type: ignore[arg-type]
        assert exc_info.value.code == "store.invalid"

    # Tampered record whose recipe.spec.dtype disagrees with TreeEntry.dtype
    bad_rec_dict = ro0.record
    bad_rec_dict["recipe"]["spec"]["dtype"] = "float16"
    bad_ro = RecordObject(bad_rec_dict, pin=None)
    store.put_json(bad_ro)
    _commit_flat(store, {"w": _entry_for(bad_ro, spec)}, (c0,), "c1", time_ns=2)
    with pytest.raises(StoreCorruptError):
        blame(store, "w", (0, 0))
