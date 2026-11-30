"""Tests for read-only store integrity checking (:mod:`arah.store.fsck`)."""

from __future__ import annotations

import hashlib
import importlib
import os
import struct
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
import torch

import arah
from arah import _io, records, weight
from arah._canonical import canonical_dumps
from arah.claims import exact
from arah.errors import StoreError
from arah.recipe import Recipe, eye, full, imported
from arah.store import (
    EMPTY_TREE_OID,
    Changes,
    CheckResults,
    Commit,
    FsckIssue,
    FsckReport,
    GradientInfo,
    Harness,
    Head,
    RecordObject,
    Store,
    TensorChange,
    TreeEntry,
    TreeObject,
    build_trees,
    fsck,
)
from arah.store import objects as objects_mod

fsck_mod = importlib.import_module("arah.store.fsck")

ZERO = "0" * 64
H1 = "1" * 64
H2 = "2" * 64


# --------------------------------------------------------------------------- helpers


def new_store(tmp_path: Path, **kw: Any) -> Store:
    project = tmp_path / "proj"
    project.mkdir()
    return Store.init(project, **kw)


def _json_path(store: Store, oid: str) -> Path:
    return store.root / "objects" / "json" / oid[:2] / oid[2:]


def _tensor_path(store: Store, oid: str) -> Path:
    return store.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"


def _forge_json(store: Store, d: dict[str, Any]) -> str:
    data = canonical_dumps(d).encode("utf-8")
    oid = hashlib.sha256(data).hexdigest()
    p = _json_path(store, oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return oid


def _make_change(kind: str = "added") -> TensorChange:
    return TensorChange(
        kind,  # type: ignore[arg-type]
        9,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        {"kept": 0, "added": 0, "removed": 0},
    )


def _make_commit(
    store: Store,
    *,
    parents: tuple[str, ...] = (),
    tree_oid: str = EMPTY_TREE_OID,
    changes: tuple[str, ...] = (),
    why: str = "edit",
    genesis: str | None = None,
) -> Commit:
    if tree_oid == EMPTY_TREE_OID:
        store.put_json(TreeObject({}))
    return Commit(
        parents,
        tree_oid,
        "pkg.mod:Net",
        why,
        None,
        "alice",
        1_700_000_000_000_000_000,
        _io.environment(),
        store.genesis if genesis is None else genesis,
        GradientInfo("unknown", 0, (), 0, None, True),
        Harness(),
        CheckResults(True, "full", (), (), "record"),
        changes,
        (),
        {},
    )


class SimpleNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = arah.Module()
        self.layer.w = weight(eye(3), why="identity", author="alice", claims=[exact("is I")])


def _populate_rich_store(
    store: Store, *, pin: bool = False, branch: str = "main"
) -> dict[str, str]:
    """Commit a nested module with tree, subtree, record, changes, and optional pin blob."""
    net = SimpleNet()
    rec_json = records(net)["layer.w"].to_json()
    pin_oid: str | None = None
    if pin:
        pin_oid = store.put_tensor(net.layer.w.detach())
    ro = RecordObject(rec_json, pin_oid)
    rec_oid = store.put_json(ro)
    entry = TreeEntry(rec_oid, "parameter", (3, 3), "float32", (), True)
    root_tree_oid, trees = build_trees({"layer.w": entry})
    for t in trees:
        store.put_json(t)
    subtree_oid = trees[0].oid
    ch = Changes({"layer.w": _make_change("added")})
    ch_oid = store.put_json(ch)
    c = _make_commit(store, tree_oid=root_tree_oid, changes=(ch_oid,))
    c_oid = store.put_json(c)
    store.update_ref(branch, c_oid, expected=None, author="alice", message="init")
    out = {
        "commit": c_oid,
        "tree": root_tree_oid,
        "subtree": subtree_oid,
        "record": rec_oid,
        "changes": ch_oid,
    }
    if pin_oid is not None:
        out["pin"] = pin_oid
    return out


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, bytes | str]]:
    """Snapshot every path under ``root``: type, mtime_ns, and content/link target."""
    snap: dict[str, tuple[str, int, bytes | str]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        st_dir = os.lstat(dirpath)
        snap[rel_dir] = ("dir", st_dir.st_mtime_ns, "")
        for name in sorted([*dirnames, *filenames]):
            full_p = Path(dirpath) / name
            rel = full_p.relative_to(root).as_posix()
            st = os.lstat(full_p)
            if os.path.islink(full_p):
                snap[rel] = ("link", st.st_mtime_ns, os.readlink(full_p))
            elif os.path.isdir(full_p):
                snap[rel] = ("dir", st.st_mtime_ns, "")
            elif os.path.isfile(full_p):
                snap[rel] = (
                    "file",
                    st.st_mtime_ns,
                    hashlib.sha256(full_p.read_bytes()).hexdigest(),
                )
            else:
                snap[rel] = ("special", st.st_mtime_ns, "")
    return snap


# --------------------------------------------------------------------------- clean & read-only


def test_clean_store_ok(tmp_path: Path) -> None:
    # 1. Unborn store (HEAD -> non-existent main ref) is completely valid.
    s = new_store(tmp_path)
    rep = fsck(s)
    assert isinstance(rep, FsckReport)
    assert rep.ok
    assert rep.errors == ()
    assert rep.warnings == ()
    assert rep.unreachable == ()
    assert rep.counts["branches"] == 0
    assert rep.counts["commits"] == 0
    assert rep.counts["errors"] == 0
    assert rep.counts["warnings"] == 0

    # 2. Populated store with hierarchical branch exp/run1, pinned tensor, and Store.fsck().
    ids = _populate_rich_store(s, pin=True, branch="main")
    c2 = _make_commit(s, parents=(ids["commit"],), tree_oid=ids["tree"], why="second")
    c2_oid = s.put_json(c2)
    s.update_ref("exp/run1", c2_oid, expected=None, author="alice", message="branch")

    rep2 = s.fsck()
    assert rep2.ok
    assert rep2.errors == ()
    assert rep2.warnings == ()
    assert rep2.unreachable == ()
    assert rep2.counts == {
        "commits": 2,
        "trees": 2,
        "records": 1,
        "changes": 1,
        "tensors": 1,
        "branches": 2,
        "unreachable": 0,
        "errors": 0,
        "warnings": 0,
    }

    # 3. Detached HEAD pointing at a valid commit is valid.
    s.set_head(c2_oid)
    rep3 = fsck(s)
    assert rep3.ok


def test_fsck_never_modifies_store(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, pin=True)

    # Clean store snapshot before & after.
    before_clean = _snapshot_tree(s.root)
    assert fsck(s, full=True).ok
    assert fsck(s, full=False).ok
    after_clean = _snapshot_tree(s.root)
    assert before_clean == after_clean

    # Corrupt store (flipped byte, stray file, tmp leftover, broken reflog, dangling ref).
    rec_p = _json_path(s, ids["record"])
    rec_p.chmod(0o644)
    raw = bytearray(rec_p.read_bytes())
    raw[0] ^= 0x01
    rec_p.write_bytes(bytes(raw))
    (s.root / "tmp" / "leftover-1234").write_bytes(b"partial")
    (s.root / "objects" / "stray.txt").write_bytes(b"oops")
    (s.root / "refs" / "heads" / "dangling").write_text(f"{H1}\n", encoding="utf-8")

    before_corrupt = _snapshot_tree(s.root)
    rep = fsck(s, full=True)
    assert not rep.ok
    assert rep.warnings
    after_corrupt = _snapshot_tree(s.root)
    assert before_corrupt == after_corrupt


# --------------------------------------------------------------------------- object corruptions


def test_flipped_json_byte(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)
    # Note: put_json cached the object in s._cache — fsck must read disk, not cache!
    rec_oid = ids["record"]
    p = _json_path(s, rec_oid)
    p.chmod(0o644)
    data = bytearray(p.read_bytes())
    data[-1] ^= 0xFF
    p.write_bytes(bytes(data))

    rep = fsck(s)
    assert not rep.ok
    expected_path = f"objects/json/{rec_oid[:2]}/{rec_oid[2:]}"
    matches = [e for e in rep.errors if e.code == "fsck.hash_mismatch" and e.path == expected_path]
    assert len(matches) == 1
    # Should not emit a spurious missing_object for the corrupt file.
    assert not any(e.code == "fsck.missing_object" for e in rep.errors)


def test_flipped_blob_byte(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, pin=True)
    pin_oid = ids["pin"]
    p = _tensor_path(s, pin_oid)
    p.chmod(0o644)
    data = bytearray(p.read_bytes())
    data[-1] ^= 0x01  # flip a byte in the tensor payload
    p.write_bytes(bytes(data))

    rep = fsck(s, full=True)
    assert not rep.ok
    expected_path = f"objects/tensor/{pin_oid[:2]}/{pin_oid[2:]}.safetensors"
    matches = [e for e in rep.errors if e.code == "fsck.hash_mismatch" and e.path == expected_path]
    assert len(matches) == 1

    # Also test corrupt safetensors header -> fsck.blob_corrupt.
    p.write_bytes(b"not a safetensors file at all")
    rep2 = fsck(s, full=True)
    assert not rep2.ok
    assert any(e.code == "fsck.blob_corrupt" and e.path == expected_path for e in rep2.errors)


def test_missing_record(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)
    _json_path(s, ids["record"]).unlink()

    rep = fsck(s)
    assert not rep.ok
    subtree_path = f"objects/json/{ids['subtree'][:2]}/{ids['subtree'][2:]}"
    assert any(
        e.code == "fsck.missing_object" and e.path == subtree_path and ids["record"] in e.message
        for e in rep.errors
    )


def test_missing_tree_and_missing_changes_part(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)
    _json_path(s, ids["tree"]).unlink()
    _json_path(s, ids["changes"]).unlink()

    rep = fsck(s)
    assert not rep.ok
    commit_path = f"objects/json/{ids['commit'][:2]}/{ids['commit'][2:]}"
    assert any(
        e.code == "fsck.missing_object" and e.path == commit_path and ids["tree"] in e.message
        for e in rep.errors
    )
    assert any(
        e.code == "fsck.missing_object" and e.path == commit_path and ids["changes"] in e.message
        for e in rep.errors
    )

    # Also check multi-part changes ordering violation (changes_parts_problem).
    s2 = Store.init(tmp_path / "proj2") if (tmp_path / "proj2").mkdir() is None else None
    assert s2 is not None
    ch_a = s2.put_json(Changes({"b": _make_change()}))
    ch_b = s2.put_json(Changes({"a": _make_change()}))  # out of order: "a" <= "b"
    c_bad_order = _make_commit(s2, changes=(ch_a, ch_b))
    c_oid = s2.put_json(c_bad_order)
    s2.update_ref("main", c_oid, expected=None, author="alice", message="bad parts")
    rep2 = fsck(s2)
    assert not rep2.ok
    c2_path = f"objects/json/{c_oid[:2]}/{c_oid[2:]}"
    assert any(e.code == "fsck.corrupt" and e.path == c2_path for e in rep2.errors)


def test_missing_pin_blob(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, pin=True)
    _tensor_path(s, ids["pin"]).unlink()

    rep = fsck(s)
    assert not rep.ok
    rec_path = f"objects/json/{ids['record'][:2]}/{ids['record'][2:]}"
    assert any(
        e.code == "fsck.missing_blob" and e.path == rec_path and ids["pin"] in e.message
        for e in rep.errors
    )


def test_missing_imported_blob(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    base_t = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    ov_t = torch.tensor([[10.0, 20.0]], dtype=torch.float32)

    rec_obj = Recipe.of(
        imported(base_t, "base.pt") + full(1.0, (2, 2)),
        why="imported base",
        author="alice",
        dtype=torch.float32,
    ).overlay(
        (0, slice(None)),
        imported(ov_t, "ov.pt"),
        why="imported overlay",
        author="alice",
    )

    class ImpNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(rec_obj)

    net = ImpNet()
    pin_oid = s.put_tensor(net.w.detach())
    base_oid = s.put_tensor(base_t)
    ov_oid = s.put_tensor(ov_t)

    ro = RecordObject(records(net)["w"].to_json(), pin_oid)
    rec_oid = s.put_json(ro)
    entry = TreeEntry(rec_oid, "parameter", (2, 2), "float32", (), True)
    tree_oid, trees = build_trees({"w": entry})
    for t in trees:
        s.put_json(t)
    c_oid = s.put_json(_make_commit(s, tree_oid=tree_oid))
    s.update_ref("main", c_oid, expected=None, author="alice", message="imp")

    # Clean first: all three blobs exist and are reachable.
    rep_clean = fsck(s)
    assert rep_clean.ok
    assert rep_clean.unreachable == ()
    assert rep_clean.counts["tensors"] == 3

    # Delete both imported blobs (base and overlay) while keeping pin blob.
    _tensor_path(s, base_oid).unlink()
    _tensor_path(s, ov_oid).unlink()

    rep = fsck(s)
    assert not rep.ok
    rec_path = f"objects/json/{rec_oid[:2]}/{rec_oid[2:]}"
    missing_msgs = [
        e.message for e in rep.errors if e.code == "fsck.missing_blob" and e.path == rec_path
    ]
    assert len(missing_msgs) == 2
    assert any(base_oid in m for m in missing_msgs)
    assert any(ov_oid in m for m in missing_msgs)


# --------------------------------------------------------------------------- refs & HEAD


def test_dangling_ref(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (s.root / "refs" / "heads" / "exp").mkdir(parents=True)
    (s.root / "refs" / "heads" / "exp" / "ghost").write_text(f"{H1}\n", encoding="utf-8")

    rep = fsck(s)
    assert not rep.ok
    assert any(
        e.code == "fsck.dangling_ref" and e.path == "refs/heads/exp/ghost" for e in rep.errors
    )

    # Also test detached HEAD dangling.
    (s.root / "HEAD").write_text(f"{H2}\n", encoding="utf-8")
    rep2 = fsck(s)
    assert any(e.code == "fsck.dangling_ref" and e.path == "HEAD" for e in rep2.errors)


def test_bad_head(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    # 1. Garbage content in HEAD.
    (s.root / "HEAD").write_text("not-a-valid-head\n", encoding="utf-8")
    rep = fsck(s)
    assert not rep.ok
    assert any(e.code == "fsck.bad_ref" and e.path == "HEAD" for e in rep.errors)

    # 2. Invalid branch name in symbolic HEAD.
    (s.root / "HEAD").write_text("ref: refs/heads/../escape\n", encoding="utf-8")
    rep2 = fsck(s)
    assert any(e.code == "fsck.bad_ref" and e.path == "HEAD" for e in rep2.errors)

    # 3. Missing HEAD file.
    (s.root / "HEAD").unlink()
    rep3 = fsck(s)
    assert any(e.code == "fsck.bad_ref" and e.path == "HEAD" for e in rep3.errors)

    # 4. Symbolic HEAD pointing to a directory of branches.
    (s.root / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    ids = _populate_rich_store(s, branch="exp/run1")
    assert ids["commit"]
    (s.root / "HEAD").write_text("ref: refs/heads/exp\n", encoding="utf-8")
    rep4 = fsck(s)
    assert any(e.code == "fsck.bad_ref" and e.path == "HEAD" for e in rep4.errors)


# --------------------------------------------------------------------------- stray & symlinks


def test_stray_file_and_symlink_in_objects(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    _populate_rich_store(s, pin=True)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    # Stray entries in objects/, objects/json/, objects/json/aa/, objects/tensor/
    (s.root / "objects" / "README").write_text("stray", encoding="utf-8")
    (s.root / "objects" / "json" / "badfan").mkdir()
    (s.root / "objects" / "json" / "ab").mkdir(exist_ok=True)
    (s.root / "objects" / "json" / "ab" / "not62hex").write_text("x", encoding="utf-8")
    (s.root / "objects" / "tensor" / "cd").mkdir(exist_ok=True)
    (s.root / "objects" / "tensor" / "cd" / "notblob.txt").write_text("x", encoding="utf-8")

    # Symlinks inside objects/, objects/json/, objects/tensor/, refs/heads/
    os.symlink(outside, s.root / "objects" / "link_top")
    os.symlink(outside, s.root / "objects" / "json" / "ab" / ("a" * 62))
    os.symlink(outside, s.root / "objects" / "tensor" / "cd" / ("b" * 62 + ".safetensors"))
    os.symlink(outside, s.root / "refs" / "heads" / "evil")

    rep = fsck(s)
    assert not rep.ok
    by_pair = {(e.code, e.path) for e in rep.errors}
    assert ("fsck.stray", "objects/README") in by_pair
    assert ("fsck.stray", "objects/json/badfan") in by_pair
    assert ("fsck.stray", "objects/json/ab/not62hex") in by_pair
    assert ("fsck.stray", "objects/tensor/cd/notblob.txt") in by_pair
    assert ("fsck.symlink", "objects/link_top") in by_pair
    assert ("fsck.symlink", f"objects/json/ab/{'a' * 62}") in by_pair
    assert ("fsck.symlink", f"objects/tensor/cd/{'b' * 62}.safetensors") in by_pair
    assert ("fsck.symlink", "refs/heads/evil") in by_pair


def test_fifo_never_hangs(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (s.root / "objects" / "json" / "ab").mkdir(parents=True)
    os.mkfifo(s.root / "objects" / "json" / "ab" / ("0" * 62))
    (s.root / "objects" / "tensor" / "cd").mkdir(parents=True)
    os.mkfifo(s.root / "objects" / "tensor" / "cd" / ("1" * 62 + ".safetensors"))
    (s.root / "HEAD").unlink()
    os.mkfifo(s.root / "HEAD")

    rep = fsck(s)
    assert not rep.ok
    assert any(
        e.code == "fsck.corrupt" and e.path == f"objects/json/ab/{'0' * 62}" for e in rep.errors
    )
    assert any(
        e.code == "fsck.corrupt" and e.path == f"objects/tensor/cd/{'1' * 62}.safetensors"
        for e in rep.errors
    )
    assert any(e.code == "fsck.bad_ref" and e.path == "HEAD" for e in rep.errors)


# --------------------------------------------------------------------------- wrong type


def test_wrong_object_type_referenced(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)

    # 1. Branch pointing to a TreeObject instead of a Commit.
    (s.root / "refs" / "heads" / "badbranch").write_text(f"{ids['tree']}\n", encoding="utf-8")

    # 2. Commit whose tree points to a RecordObject, parent points to a TreeObject,
    #    and changes points to a TreeObject.
    bad_commit = _make_commit(
        s,
        parents=(ids["tree"],),
        tree_oid=ids["record"],
        changes=(ids["tree"],),
        why="wrong types",
    )
    bad_c_oid = s.put_json(bad_commit)
    (s.root / "refs" / "heads" / "wrong_commit").write_text(f"{bad_c_oid}\n", encoding="utf-8")

    # 3. Tree whose subtree points to a RecordObject and entry record points to a Commit.
    bad_tree = TreeObject(
        {
            "sub": ids["record"],
            "leaf": TreeEntry(ids["commit"], "parameter", (3, 3), "float32", (), True),
        }
    )
    bad_t_oid = s.put_json(bad_tree)
    c_tree = _make_commit(s, tree_oid=bad_t_oid, why="bad tree")
    c_tree_oid = s.put_json(c_tree)
    (s.root / "refs" / "heads" / "wrong_tree").write_text(f"{c_tree_oid}\n", encoding="utf-8")

    rep = fsck(s)
    assert not rep.ok
    wrong = [e for e in rep.errors if e.code == "fsck.wrong_type"]
    paths = {e.path for e in wrong}
    assert "refs/heads/badbranch" in paths
    assert f"objects/json/{bad_c_oid[:2]}/{bad_c_oid[2:]}" in paths
    assert f"objects/json/{bad_t_oid[:2]}/{bad_t_oid[2:]}" in paths
    # At least 6 distinct wrong_type errors (ref, parent, tree, changes, subtree, record).
    assert len(wrong) >= 6


# --------------------------------------------------------------------------- unsupported formats


def test_unknown_format_and_unknown_claim_status_reported_unsupported(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)

    # 1. Unknown object format version (arah-commit-v2).
    c_dict = s.commit(ids["commit"]).to_json()
    future_commit_oid = _forge_json(s, {**c_dict, "format": "arah-commit-v2"})

    # 2. Unknown claim status inside RecordObject.
    rec_dict = s.record(ids["record"]).to_json()
    claim0 = rec_dict["record"]["claims"][0]
    future_claim_oid = _forge_json(
        s,
        {
            **rec_dict,
            "record": {
                **rec_dict["record"],
                "claims": [{**claim0, "status": "mechanically_verified"}],
            },
        },
    )

    # 3. Unknown recipe format version inside RecordObject.
    future_recipe_oid = _forge_json(
        s,
        {
            **rec_dict,
            "record": {
                **rec_dict["record"],
                "recipe": {**rec_dict["record"]["recipe"], "format": "arah-recipe-v2"},
            },
        },
    )

    # 4. Unknown claim status inside an overlay of a RecordObject's recipe.
    ov_claim_rec = {
        **rec_dict,
        "record": {
            **rec_dict["record"],
            "recipe": {
                **rec_dict["record"]["recipe"],
                "overlays": [{"claims": [{**claim0, "status": "future_overlay_status"}]}],
            },
        },
    }
    future_ov_oid = _forge_json(s, ov_claim_rec)

    rep = fsck(s)
    assert not rep.ok
    unsupported_paths = {e.path for e in rep.errors if e.code == "fsck.unsupported_format"}
    assert f"objects/json/{future_commit_oid[:2]}/{future_commit_oid[2:]}" in unsupported_paths
    assert f"objects/json/{future_claim_oid[:2]}/{future_claim_oid[2:]}" in unsupported_paths
    assert f"objects/json/{future_recipe_oid[:2]}/{future_recipe_oid[2:]}" in unsupported_paths
    assert f"objects/json/{future_ov_oid[:2]}/{future_ov_oid[2:]}" in unsupported_paths
    # None of these should be misclassified as generic fsck.corrupt.
    assert not any(e.code == "fsck.corrupt" for e in rep.errors)

    # 5. Unknown store format & config pin policy.
    (s.root / "format").write_bytes(b"arah-store-v9\n")
    (s.root / "config").write_text(canonical_dumps({"pin": "lazy"}), encoding="utf-8")
    rep2 = fsck(s)
    unsupported2 = {e.path for e in rep2.errors if e.code == "fsck.unsupported_format"}
    assert "format" in unsupported2
    assert "config" in unsupported2


# --------------------------------------------------------------------------- deeply nested JSON


def test_deeply_nested_json_no_recursion_error(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    # 1. Hostile deeply-nested JSON object with matching SHA-256 oid.
    deep_bytes = b"[" * 5000 + b"]" * 5000
    deep_oid = hashlib.sha256(deep_bytes).hexdigest()
    p = _json_path(s, deep_oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(deep_bytes)

    # 2. Hostile deeply-nested JSON inside a safetensors header.
    blob_oid = "a" * 64
    bp = _tensor_path(s, blob_oid)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_bytes(struct.pack("<Q", len(deep_bytes)) + deep_bytes)

    rep = fsck(s)
    assert not rep.ok
    assert any(
        e.code == "fsck.corrupt" and e.path == f"objects/json/{deep_oid[:2]}/{deep_oid[2:]}"
        for e in rep.errors
    )
    assert any(
        e.code == "fsck.blob_corrupt"
        and e.path == f"objects/tensor/{blob_oid[:2]}/{blob_oid[2:]}.safetensors"
        for e in rep.errors
    )


# --------------------------------------------------------------------------- unreachable objects


def test_failed_cas_leaves_unreachable_info_not_error(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s)

    # Simulate a failed CAS race: writer wrote a commit and tensor blob, then CAS conflicted.
    orphan_commit = _make_commit(s, parents=(ids["commit"],), tree_oid=ids["tree"], why="raced")
    orphan_c_oid = s.put_json(orphan_commit)
    orphan_t_oid = s.put_tensor(torch.ones(2, 2))

    rep = fsck(s)
    assert rep.ok
    assert rep.errors == ()
    assert rep.unreachable == tuple(sorted((orphan_c_oid, orphan_t_oid)))
    assert rep.counts["unreachable"] == 2
    assert rep.counts["commits"] == 2
    assert rep.counts["tensors"] == 1


# --------------------------------------------------------------------------- quick mode


def test_quick_mode_skips_blob_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, pin=True)
    pin_oid = ids["pin"]
    p = _tensor_path(s, pin_oid)
    p.chmod(0o644)

    # Flip one payload byte (keeping header & file size intact).
    data = bytearray(p.read_bytes())
    data[-1] ^= 0x01
    p.write_bytes(bytes(data))

    called = 0
    real_digest = fsck_mod._digest_blob_payload

    def spy(*args: Any, **kwargs: Any) -> str:
        nonlocal called
        called += 1
        return real_digest(*args, **kwargs)

    monkeypatch.setattr(fsck_mod, "_digest_blob_payload", spy)

    # Quick mode MUST skip payload digesting and report ok.
    rep_quick = fsck(s, full=False)
    assert called == 0
    assert rep_quick.ok

    # Full mode MUST digest the payload and catch the flipped byte.
    rep_full = fsck(s, full=True)
    assert called == 1
    assert not rep_full.ok
    assert any(
        e.code == "fsck.hash_mismatch"
        and e.path == f"objects/tensor/{pin_oid[:2]}/{pin_oid[2:]}.safetensors"
        for e in rep_full.errors
    )

    # Quick mode STILL catches a truncated / corrupt header.
    p.write_bytes(b"\x04\x00\x00\x00")
    rep_quick_bad = fsck(s, full=False)
    assert not rep_quick_bad.ok
    assert any(e.code == "fsck.blob_corrupt" for e in rep_quick_bad.errors)


# --------------------------------------------------------------------------- warnings


def test_warnings_tmp_leftover_and_reflog_mismatch(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, branch="main")
    c2_oid = s.put_json(_make_commit(s, parents=(ids["commit"],), tree_oid=ids["tree"], why="c2"))

    # 1. Leftover file in tmp/, stray HEAD.tmp-*, and stray ref .tmp-* file.
    (s.root / "tmp" / "obj-0123456789abcdef").write_bytes(b"staging")
    (s.root / "HEAD.tmp-0123456789abcdef").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (s.root / "refs" / "heads" / "main.tmp-0123456789abcdef").write_text(
        f"{c2_oid}\n", encoding="utf-8"
    )

    # 2. Reflog mismatch: append a valid line for c2 without moving refs/heads/main.
    log_main = s.root / "logs" / "refs" / "heads" / "main"
    with log_main.open("ab") as f:
        f.write(f"{ids['commit']} {c2_oid} 1700000000000000001 alice\tinterrupted\n".encode())

    # 3. Orphan reflog (branch has no ref).
    orphan_log = s.root / "logs" / "refs" / "heads" / "exp" / "orphan"
    orphan_log.parent.mkdir(parents=True, exist_ok=True)
    orphan_log.write_text(
        f"{ZERO} {ids['commit']} 1700000000000000000 alice\tinit\n", encoding="utf-8"
    )

    # 4. Torn / corrupt reflog on another branch.
    s.update_ref("dev", ids["commit"], expected=None, author="alice", message="dev")
    log_dev = s.root / "logs" / "refs" / "heads" / "dev"
    with log_dev.open("ab") as f:
        f.write(b"torn_line_without_newline")

    rep = fsck(s)
    # Warnings alone do NOT make report.ok False!
    assert rep.ok
    assert rep.errors == ()
    warn_pairs = {(w.code, w.path) for w in rep.warnings}
    assert ("fsck.tmp_leftover", "tmp/obj-0123456789abcdef") in warn_pairs
    assert ("fsck.tmp_leftover", "HEAD.tmp-0123456789abcdef") in warn_pairs
    assert ("fsck.tmp_leftover", "refs/heads/main.tmp-0123456789abcdef") in warn_pairs
    assert ("fsck.reflog_mismatch", "logs/refs/heads/main") in warn_pairs
    assert ("fsck.reflog_mismatch", "logs/refs/heads/exp/orphan") in warn_pairs
    assert ("fsck.reflog_corrupt", "logs/refs/heads/dev") in warn_pairs
    assert rep.counts["warnings"] == len(rep.warnings)


# --------------------------------------------------------------------------- summary


def test_summary_bounded_and_deterministic(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    _populate_rich_store(s)

    # Create many stray files, warnings, and unreachable objects.
    for i in range(40):
        (s.root / "objects" / f"stray_{i:02d}").write_bytes(b"x")
        (s.root / "tmp" / f"tmp_{i:02d}").write_bytes(b"y")
        s.put_json(_make_commit(s, why=f"orphan {i}"))

    rep1 = fsck(s)
    rep2 = fsck(s)
    assert rep1 == rep2
    assert rep1.summary() == rep2.summary()

    for limit in (4000, 1000, 400, 150, 60, 10):
        text = rep1.summary(max_chars=limit)
        assert len(text) <= limit
        assert text == rep2.summary(max_chars=limit)

    text_full = rep1.summary(max_chars=4000)
    assert "fsck: FAILED" in text_full
    assert "counts:" in text_full
    assert "error [fsck.stray]" in text_full
    assert "warning [fsck.tmp_leftover]" in text_full
    assert f"unreachable ({len(rep1.unreachable)}):" in text_full

    with pytest.raises(StoreError) as ei:
        rep1.summary(max_chars=0)
    assert ei.value.code == "store.invalid"
    with pytest.raises(StoreError) as ei2:
        rep1.summary(max_chars=True)  # type: ignore[arg-type]
    assert ei2.value.code == "store.invalid"


# --------------------------------------------------------------------------- extra edge cases


def test_genesis_mismatch(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    wrong_genesis = "f" * 32 if s.genesis != "f" * 32 else "0" * 32
    c = _make_commit(s, genesis=wrong_genesis, why="alien commit")
    c_oid = s.put_json(c)
    s.update_ref("main", c_oid, expected=None, author="alice", message="alien")

    rep = fsck(s)
    assert not rep.ok
    assert any(
        e.code == "fsck.genesis_mismatch" and e.path == f"objects/json/{c_oid[:2]}/{c_oid[2:]}"
        for e in rep.errors
    )


def test_metadata_corruptions(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (s.root / "format").write_bytes(b"garbage\n")
    (s.root / "genesis").write_bytes(b"{not json")
    (s.root / "config").write_bytes(b'{"pin":123}')

    rep = fsck(s)
    assert not rep.ok
    by_pair = {(e.code, e.path) for e in rep.errors}
    assert ("fsck.corrupt", "format") in by_pair
    assert ("fsck.corrupt", "genesis") in by_pair
    assert ("fsck.corrupt", "config") in by_pair


def test_cycle_safety_in_reachability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if objects form a synthetic cycle in parents or trees, fsck terminates cleanly."""
    s = new_store(tmp_path)
    valid_json: dict[str, Any] = {
        "a" * 64: _make_commit(s, parents=("b" * 64,), tree_oid="c" * 64, why="cyc1"),
        "b" * 64: _make_commit(s, parents=("a" * 64,), tree_oid="d" * 64, why="cyc2"),
        "c" * 64: TreeObject({"next": "d" * 64}),
        "d" * 64: TreeObject({"next": "c" * 64}),
    }
    reached_json: set[str] = set()
    reached_tensors: set[str] = set()
    errors: list[FsckIssue] = []

    fsck_mod._walk_reachability(
        {"a" * 64},
        s.genesis,
        valid_json,
        set(),
        set(),
        set(),
        reached_json,
        reached_tensors,
        errors,
    )
    assert reached_json == {"a" * 64, "b" * 64, "c" * 64, "d" * 64}
    assert errors == []


def test_argument_validation_and_closed_store(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    with pytest.raises(StoreError) as ei:
        fsck("not a store")  # type: ignore[arg-type]
    assert ei.value.code == "store.invalid"

    with pytest.raises(StoreError) as ei2:
        fsck(s, full=1)  # type: ignore[arg-type]
    assert ei2.value.code == "store.invalid"

    s.close()
    with pytest.raises(StoreError) as ei3:
        fsck(s)
    assert ei3.value.code == "store.closed"
    assert objects_mod.UNSUPPORTED_FORMAT == "store.unsupported_format"


# --------------------------------------------------------------------------- reflog streaming


def test_reflog_sparse_large_file_linear_time_and_bounded_memory(tmp_path: Path) -> None:
    """A large sparse reflog without newlines completes in O(N) time and O(1) memory."""
    s = new_store(tmp_path)
    _populate_rich_store(s, branch="main")
    log_main = s.root / "logs" / "refs" / "heads" / "main"

    # 1. 10 MiB sparse file (no newlines at all).
    sparse_size = 10 * 1024 * 1024
    with log_main.open("wb") as f:
        os.ftruncate(f.fileno(), sparse_size)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        t0 = time.monotonic()
        rep = fsck(s)
        elapsed = time.monotonic() - t0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert elapsed < 5.0
    # Peak memory must stay well below the 10 MiB file size (O(1) bounded streaming buffer).
    assert peak < 2 * 1024 * 1024
    assert rep.ok
    assert rep.errors == ()
    main_warns = [w for w in rep.warnings if w.path == "logs/refs/heads/main"]
    assert len(main_warns) == 1
    assert main_warns[0].code == "fsck.reflog_corrupt"
    assert "exceeds maximum line length" in main_warns[0].message

    # 2. Multiple consecutive overlong lines (second overlong line must also skip in O(1) memory).
    log_main.write_bytes(b"a" * 100_000 + b"\n" + b"b" * 100_000 + b"\n")
    rep2 = fsck(s)
    assert rep2.ok
    main_warns2 = [w for w in rep2.warnings if w.path == "logs/refs/heads/main"]
    assert len(main_warns2) == 1
    assert main_warns2[0].code == "fsck.reflog_corrupt"

    # 3. Many short/empty lines in one chunk must not trigger quadratic buffer slicing.
    log_main.write_bytes(b"\n" * 200_000)
    t1 = time.monotonic()
    rep3 = fsck(s)
    assert time.monotonic() - t1 < 5.0
    assert rep3.ok
    main_warns3 = [w for w in rep3.warnings if w.path == "logs/refs/heads/main"]
    assert len(main_warns3) == 1
    assert main_warns3[0].code == "fsck.reflog_corrupt"


def test_reflog_overlong_line_tail_not_misparsed(tmp_path: Path) -> None:
    """An overlong line whose tail resembles a valid reflog entry must be skipped whole."""
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, branch="main")
    c1 = ids["commit"]
    c2 = s.put_json(_make_commit(s, parents=(c1,), tree_oid=ids["tree"], why="second"))
    log_main = s.root / "logs" / "refs" / "heads" / "main"
    ref_main = s.root / "refs" / "heads" / "main"

    valid_c1 = f"{ZERO} {c1} 1700000000000000000 alice\tinit\n".encode()
    fake_tail_c2 = f"{c1} {c2} 1700000000000000001 alice\tfake\n".encode()
    overlong_with_c2_tail = b"x" * 100_000 + fake_tail_c2

    # Case A: branch is at c1; overlong line 2 has a c2-looking tail -> NO spurious mismatch!
    ref_main.write_text(f"{c1}\n", encoding="utf-8")
    log_main.write_bytes(valid_c1 + overlong_with_c2_tail)
    rep_a = fsck(s)
    assert rep_a.ok
    codes_a = [w.code for w in rep_a.warnings if w.path == "logs/refs/heads/main"]
    assert codes_a == ["fsck.reflog_corrupt"]

    # Case B: branch is at c2; line 1 is c1, overlong line 2 has a c2-looking tail ->
    # MUST still emit real fsck.reflog_mismatch (not masked by the fake tail)!
    ref_main.write_text(f"{c2}\n", encoding="utf-8")
    log_main.write_bytes(valid_c1 + overlong_with_c2_tail)
    rep_b = fsck(s)
    assert rep_b.ok
    codes_b = {w.code for w in rep_b.warnings if w.path == "logs/refs/heads/main"}
    assert codes_b == {"fsck.reflog_corrupt", "fsck.reflog_mismatch"}

    # Case C: a genuine valid line AFTER an overlong line IS still parsed cleanly.
    real_c2 = f"{c1} {c2} 1700000000000000002 alice\treal\n".encode()
    log_main.write_bytes(b"y" * 100_000 + valid_c1 + real_c2)
    rep_c = fsck(s)
    assert rep_c.ok
    codes_c = [w.code for w in rep_c.warnings if w.path == "logs/refs/heads/main"]
    assert codes_c == ["fsck.reflog_corrupt"]


# --------------------------------------------------------------------------- HEAD & ref dirs


def test_head_inside_existing_branch(tmp_path: Path) -> None:
    """HEAD pointing inside an existing branch (e.g. main/sub when main exists) is fsck.bad_ref."""
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, branch="main")
    s.update_ref("exp/run1", ids["commit"], expected=None, author="alice", message="hier")

    (s.root / "HEAD").write_text("ref: refs/heads/main/sub\n", encoding="utf-8")
    rep1 = fsck(s)
    assert not rep1.ok
    assert any(
        e.code == "fsck.bad_ref" and e.path == "HEAD" and "'main'" in e.message for e in rep1.errors
    )

    (s.root / "HEAD").write_text("ref: refs/heads/exp/run1/deep/leaf\n", encoding="utf-8")
    rep2 = fsck(s)
    assert not rep2.ok
    assert any(
        e.code == "fsck.bad_ref" and e.path == "HEAD" and "'exp/run1'" in e.message
        for e in rep2.errors
    )


def test_head_unborn_with_empty_leftover_dir_ok(tmp_path: Path) -> None:
    """Empty crash-leftover dirs under refs/heads/ do not make an unborn HEAD invalid."""
    s = new_store(tmp_path)
    c_oid = s.put_json(_make_commit(s, why="first"))

    # Empty nested crash-leftover directory at refs/heads/exp/sub/
    (s.root / "refs" / "heads" / "exp" / "sub").mkdir(parents=True)
    (s.root / "HEAD").write_text("ref: refs/heads/exp\n", encoding="utf-8")

    # Matches repo.py: Store.head() treats exp as unborn, and fsck reports no errors.
    assert s.head() == Head("exp", None)
    rep = fsck(s)
    assert rep.ok
    assert rep.errors == ()
    assert rep.warnings == ()

    # Directory containing only a stray .tmp- leftover ref file is also a benign leftover.
    tmp_ref = s.root / "refs" / "heads" / "exp" / "run1.tmp-0123456789abcdef"
    tmp_ref.write_text(f"{c_oid}\n", encoding="utf-8")
    rep_tmp = fsck(s)
    assert rep_tmp.ok
    assert rep_tmp.errors == ()
    assert any(
        w.code == "fsck.tmp_leftover" and w.path == "refs/heads/exp/run1.tmp-0123456789abcdef"
        for w in rep_tmp.warnings
    )

    # Matches repo.py: Store.update_ref('exp', ...) clears the leftovers and succeeds.
    s.update_ref("exp", c_oid, expected=None, author="alice", message="create exp")
    assert s.head() == Head("exp", c_oid)
    assert fsck(s).ok


def test_invalid_branch_and_reflog_directories(tmp_path: Path) -> None:
    """Invalid-named dirs under refs/heads/ and logs/refs/heads/ are flagged cleanly."""
    s = new_store(tmp_path)
    ids = _populate_rich_store(s, branch="main")

    # Valid branch prefixes whose bare name would be reserved/hex-like (HEAD/sub, abcdef0/run1)
    # are accepted by repo.py and must pass fsck cleanly, including empty leftover dirs.
    s.update_ref("HEAD/sub", ids["commit"], expected=None, author="alice", message="head prefix")
    s.update_ref("abcdef0/run1", ids["commit"], expected=None, author="alice", message="hex prefix")
    (s.root / "refs" / "heads" / "deadbeef").mkdir()
    (s.root / "logs" / "refs" / "heads" / "deadbeef").mkdir()
    rep_valid = fsck(s)
    assert rep_valid.ok
    assert rep_valid.errors == ()
    assert rep_valid.warnings == ()

    # Invalid empty directories under refs/heads/ -> fsck.bad_ref errors.
    for rel in (".hidden", "bad.lock", "a..b", "exp/foo.tmp-0123456789abcdef"):
        (s.root / "refs" / "heads" / rel).mkdir(parents=True, exist_ok=True)

    # Invalid empty directories under logs/refs/heads/ -> fsck.reflog_corrupt warnings.
    for rel in (".hidden", "bad.lock", "a..b", "exp/foo.tmp-0123456789abcdef"):
        (s.root / "logs" / "refs" / "heads" / rel).mkdir(parents=True, exist_ok=True)

    # Deeply nested directories exceeding BRANCH_MAX under both refs/heads/ and logs/refs/heads/.
    deep_parts = ("a",) * 140
    (s.root / "refs" / "heads").joinpath(*deep_parts).mkdir(parents=True)
    (s.root / "logs" / "refs" / "heads").joinpath(*deep_parts).mkdir(parents=True)

    rep = fsck(s)
    assert not rep.ok
    err_pairs = {(e.code, e.path) for e in rep.errors}
    assert ("fsck.bad_ref", "refs/heads/.hidden") in err_pairs
    assert ("fsck.bad_ref", "refs/heads/bad.lock") in err_pairs
    assert ("fsck.bad_ref", "refs/heads/a..b") in err_pairs
    assert ("fsck.bad_ref", "refs/heads/exp/foo.tmp-0123456789abcdef") in err_pairs
    # Deeply nested dir hits length cap at 128 segments ("a/a/..." of length 255 > 253).
    deep_128 = "/".join(("a",) * 128)
    assert ("fsck.bad_ref", f"refs/heads/{deep_128}") in err_pairs

    warn_pairs = {(w.code, w.path) for w in rep.warnings}
    assert ("fsck.reflog_corrupt", "logs/refs/heads/.hidden") in warn_pairs
    assert ("fsck.reflog_corrupt", "logs/refs/heads/bad.lock") in warn_pairs
    assert ("fsck.reflog_corrupt", "logs/refs/heads/a..b") in warn_pairs
    assert ("fsck.reflog_corrupt", "logs/refs/heads/exp/foo.tmp-0123456789abcdef") in warn_pairs
    assert ("fsck.reflog_corrupt", f"logs/refs/heads/{deep_128}") in warn_pairs
