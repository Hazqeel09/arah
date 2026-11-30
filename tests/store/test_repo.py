"""The store repository: content-addressed objects, CAS refs under flock, HEAD and reflog."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch

import arah
from arah import _io, records, weight
from arah._canonical import canonical_dumps, canonical_loads
from arah.claims import exact
from arah.errors import (
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    UnsupportedPlatformError,
)
from arah.recipe import eye, imported
from arah.store import repo as repo_mod
from arah.store.objects import (
    EMPTY_TREE_OID,
    FORMAT_MAX_BYTES,
    UNSUPPORTED_FORMAT,
    Changes,
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    TreeEntry,
    TreeObject,
    build_trees,
)
from arah.store.repo import BRANCH_RE, Head, RefLogEntry, Store

ZERO = "0" * 64


# --------------------------------------------------------------------------- helpers


def new_store(tmp_path: Path, **kw: Any) -> Store:
    project = tmp_path / "proj"
    project.mkdir()
    return Store.init(project, **kw)


def make_commit(store: Store, parents: tuple[str, ...] = (), why: str = "edit") -> str:
    store.put_json(TreeObject({}))
    c = Commit(
        parents,
        EMPTY_TREE_OID,
        "pkg.mod:Net",
        why,
        None,
        "a",
        1_700_000_000_000_000_000,
        _io.environment(),
        store.genesis,
        GradientInfo("unknown", 0, (), 0, None, True),
        Harness(),
        CheckResults(True, "full", (), (), "record"),
        (),  # nothing changed: no changes parts
        (),
        {},
    )
    return store.put_json(c)


def chain(store: Store, n: int, branch: str = "main") -> list[str]:
    """n commits on ``branch`` (first parents), oldest first."""
    ids: list[str] = []
    for i in range(n):
        oid = make_commit(store, tuple(ids[-1:]), why=f"edit {i}")
        store.update_ref(branch, oid, expected=ids[-1] if ids else None, author="a", message="m")
        ids.append(oid)
    return ids


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a", claims=[exact("is I")])


def _json_path(store: Store, oid: str) -> Path:
    return store.root / "objects" / "json" / oid[:2] / oid[2:]


def _forge(store: Store, d: dict[str, Any]) -> str:
    """Write arbitrary canonical JSON as an object file, bypassing put_json's checks."""

    data = canonical_dumps(d).encode("utf-8")
    oid = hashlib.sha256(data).hexdigest()
    p = _json_path(store, oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return oid


def _child(code: str, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


# --------------------------------------------------------------------------- init/open


def test_init_open_discover(tmp_path: Path) -> None:
    s = new_store(tmp_path, initial_branch="trunk", pin="all")
    project = tmp_path / "proj"
    assert s.root == project / ".arah"
    assert (s.root / "format").read_bytes() == b"arah-store-v1\n"
    assert (s.root / "HEAD").read_bytes() == b"ref: refs/heads/trunk\n"
    assert len(s.genesis) == 32
    assert s.pin == "all"
    assert s.head() == Head("trunk", None)
    assert s.branches() == {"trunk": None}

    o = Store.open(project)
    assert (o.root, o.genesis, o.pin) == (s.root, s.genesis, "all")
    deep = project / "a" / "b"
    deep.mkdir(parents=True)
    assert Store.discover(deep).genesis == s.genesis
    assert Store.discover(project).genesis == s.genesis
    assert not list((tmp_path).glob(".arah*"))
    assert len(list(project.iterdir())) == 2

    with pytest.raises(StoreError) as ei:
        Store.discover(tmp_path)
    assert ei.value.code == "store.not_found"
    with pytest.raises(StoreError) as ei:
        Store.open(tmp_path)
    assert ei.value.code == "store.not_found"
    with pytest.raises(StoreError) as ei:
        Store.init(tmp_path / "missing")
    assert ei.value.code == "store.invalid"
    with pytest.raises(StoreError):
        Store.init(tmp_path, pin="some")  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        Store.init(tmp_path, initial_branch="bad..name")
    assert not (tmp_path / ".arah").exists()


def test_init_refuses_existing_and_symlink(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    with pytest.raises(StoreError) as ei:
        Store.init(tmp_path / "proj")
    assert ei.value.code == "store.exists"
    assert Store.open(tmp_path / "proj").genesis == s.genesis  # untouched

    other = tmp_path / "other"
    other.mkdir()
    (other / ".arah").symlink_to(s.root)
    with pytest.raises(StoreError) as ei:
        Store.init(other)
    assert ei.value.code == "store.exists"
    with pytest.raises(StoreError, match="symlink"):
        Store.open(other)
    with pytest.raises(StoreError, match="symlink"):
        Store.discover(other)

    dangling = tmp_path / "dangling"
    dangling.mkdir()
    (dangling / ".arah").symlink_to(tmp_path / "nowhere")
    with pytest.raises(StoreError):
        Store.init(dangling)
    assert not (tmp_path / "nowhere").exists()

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".arah").write_text("x")
    with pytest.raises(StoreError):
        Store.init(plain)


def test_open_checks_format(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    project = tmp_path / "proj"
    (s.root / "format").write_bytes(b"arah-store-v2\n")
    with pytest.raises(StoreError) as ei:
        Store.open(project)
    assert ei.value.code == UNSUPPORTED_FORMAT
    assert "upgrade arah" in str(ei.value)
    (s.root / "format").write_bytes(b"garbage")
    with pytest.raises(StoreCorruptError):
        Store.open(project)
    (s.root / "format").unlink()
    with pytest.raises(StoreCorruptError):
        Store.open(project)
    (s.root / "format").write_bytes(b"arah-store-v1\n")
    (s.root / "genesis").write_text('{"created_ns":1,"id":"xyz"}')
    with pytest.raises(StoreCorruptError):
        Store.open(project)


# --------------------------------------------------------------------------- objects


def test_put_get_json_round_trip_and_has(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ro = RecordObject(records(Net())["w"].to_json(), None)
    assert not s.has_json(ro.oid)
    oid = s.put_json(ro)
    assert oid == ro.oid
    assert s.has_json(oid)
    assert _json_path(s, oid).read_bytes() == ro.to_bytes()
    assert s.put_json(ro) == oid  # idempotent
    assert s.get_json(oid) == ro
    assert Store.open(tmp_path / "proj").get_json(oid) == ro  # fresh cache, from disk
    assert s.record(oid) == ro
    with pytest.raises(StoreError) as ei:
        s.commit(oid)
    assert ei.value.code == "store.wrong_type"
    with pytest.raises(StoreError) as ei:
        s.get_json("f" * 64)
    assert ei.value.code == "store.not_found"
    with pytest.raises(StoreError) as ei:
        s.get_json("nothex")
    assert ei.value.code == "store.invalid"
    with pytest.raises(StoreError):
        s.put_json({"format": "arah-tree-v1", "entries": {}})  # type: ignore[arg-type]
    assert list((s.root / "tmp").iterdir()) == []


def test_put_json_round_trips_through_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    tree = TreeObject({})
    calls: list[str] = []
    real = repo_mod.parse_object

    def spy(data: bytes, oid: str) -> Any:
        calls.append(oid)
        return real(data, oid)

    monkeypatch.setattr(repo_mod, "parse_object", spy)
    s.put_json(tree)
    assert calls == [tree.oid]

    def refuse(data: bytes, oid: str) -> Any:
        raise StoreCorruptError("cannot read back", path=oid)

    monkeypatch.setattr(repo_mod, "parse_object", refuse)
    changes = Changes({"w": _change()})
    with pytest.raises(StoreError):
        s.put_json(changes)
    assert not s.has_json(changes.oid)


def test_get_json_verifies_content_and_size(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    good = s.put_json(TreeObject({}))
    other = TreeObject({"w": TreeEntry("1" * 64, "parameter", (2,), "float32", (), True)})
    bad = other.oid
    p = _json_path(s, bad)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_json_path(s, good).read_bytes())  # right file, wrong name
    with pytest.raises(StoreCorruptError) as ei:
        s.get_json(bad)
    assert ei.value.path == bad

    # An oversized file is refused from its size alone, never read.
    c = make_commit(s)
    s2 = Store.open(tmp_path / "proj")
    _json_path(s2, c).chmod(0o644)
    os.truncate(_json_path(s2, c), FORMAT_MAX_BYTES["arah-commit-v1"] + 1)
    reads: list[int] = []
    real_read = os.read

    def counting_read(fd: int, n: int) -> bytes:
        reads.append(n)
        return real_read(fd, n)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(repo_mod.os, "read", counting_read)
        with pytest.raises(StoreCorruptError, match="bytes"):
            s2.commit(c)
    assert reads == []


def test_unknown_claim_status_reads_as_unsupported(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    rec = RecordObject(records(Net())["w"].to_json(), None).to_json()
    claim = rec["record"]["claims"][0]
    oid = _forge(s, {**rec, "record": {**rec["record"], "claims": [{**claim, "status": "x"}]}})
    with pytest.raises(StoreError) as ei:
        s.get_json(oid)
    assert not isinstance(ei.value, StoreCorruptError)
    assert ei.value.code == UNSUPPORTED_FORMAT


def test_json_cache_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert repo_mod.CACHE_MAX_ENTRIES == 4096
    monkeypatch.setattr(repo_mod, "CACHE_MAX_ENTRIES", 3)
    s = new_store(tmp_path)
    ids = [make_commit(s, why=f"c{i}") for i in range(6)]
    assert len(s._cache) <= 3
    for oid in ids:
        assert s.commit(oid).oid == oid
        assert len(s._cache) <= 3
    monkeypatch.setattr(repo_mod, "CACHE_MAX_BYTES", 10)
    s2 = Store.open(tmp_path / "proj")
    s2.commit(ids[0])
    assert len(s2._cache) == 0  # bigger than the whole byte budget: never cached


def test_tensor_blob_id_is_digest_and_readable_by_safetensors(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()  # non-contiguous
    oid = s.put_tensor(t)
    assert oid == arah.digest(t)
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    loaded = safetensors.torch.load_file(p)
    assert list(loaded) == ["tensor"]
    assert torch.equal(loaded["tensor"], t)
    got = s.get_tensor(oid)
    assert got.device.type == "cpu"
    assert torch.equal(got, t)
    assert arah.digest(got) == oid
    assert s.has_tensor(oid)
    for dt in (torch.bfloat16, torch.int8, torch.bool, torch.float64):
        u = torch.ones(5, dtype=dt)
        assert arah.digest(s.get_tensor(s.put_tensor(u))) == arah.digest(u)
    with pytest.raises(StoreError) as ei:
        s.get_tensor("e" * 64)
    assert ei.value.code == "store.not_found"


def test_put_is_idempotent_and_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = new_store(tmp_path)
    t = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    oid = s.put_tensor(t)
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    before = (p.stat().st_ino, p.stat().st_mtime_ns)
    assert s.put_tensor(t.clone()) == oid
    assert (p.stat().st_ino, p.stat().st_mtime_ns) == before

    def boom(*a: Any, **k: Any) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(repo_mod.os, "replace", boom)
    u = torch.zeros(7)
    with pytest.raises(StoreError, match="disk on fire"):
        s.put_tensor(u)
    with pytest.raises(StoreError, match="disk on fire"):
        s.put_json(TreeObject({}))
    objects = [f for f in (s.root / "objects").rglob("*") if f.is_file()]
    assert objects == [p]
    assert list((s.root / "tmp").iterdir()) == []


def test_get_tensor_detects_corruption(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    t = torch.arange(16, dtype=torch.float32)
    oid = s.put_tensor(t)
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    data = bytearray(p.read_bytes())
    data[-5] ^= 0x40
    p.chmod(0o644)
    p.write_bytes(bytes(data))
    with pytest.raises(StoreCorruptError) as ei:
        s.get_tensor(oid)
    assert ei.value.path == oid
    assert not torch.equal(s.get_tensor(oid, verify=False), t)

    # Layout: a second key, or foreign metadata, is not an arah blob.
    p.unlink()
    safetensors.torch.save_file({"tensor": t, "extra": t.clone()}, p, metadata={"format": "pt"})
    with pytest.raises(StoreCorruptError):
        s.get_tensor(oid, verify=False)
    p.unlink()
    safetensors.torch.save_file({"tensor": t}, p, metadata={"format": "np"})
    with pytest.raises(StoreCorruptError):
        s.get_tensor(oid, verify=False)
    p.write_bytes(b"not safetensors")
    with pytest.raises(StoreCorruptError):
        s.get_tensor(oid)


# --------------------------------------------------------------------------- refs


def test_update_ref_cas(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    a = make_commit(s, why="a")
    b = make_commit(s, (a,), why="b")
    c = make_commit(s, (a,), why="c")
    s.update_ref("main", a, expected=None, author="ann", message="first")
    s.update_ref("main", b, expected=a, author="ann", message="second")
    ref = s.root / "refs" / "heads" / "main"
    log = s.root / "logs" / "refs" / "heads" / "main"
    before = (ref.read_bytes(), log.read_bytes())

    with pytest.raises(StoreConflictError) as ei:
        s.update_ref("main", c, expected=a, author="bob", message="stale")
    assert ei.value.path == "main"
    assert a in str(ei.value)
    assert b in str(ei.value)
    assert ei.value.hint
    with pytest.raises(StoreConflictError):
        s.update_ref("main", c, expected=None, author="bob", message="create again")
    with pytest.raises(StoreConflictError):
        s.update_ref("other", c, expected=a, author="bob", message="missing")
    assert (ref.read_bytes(), log.read_bytes()) == before
    assert not (s.root / "refs" / "heads" / "other").exists()

    # new must be an existing commit
    tree = s.put_json(TreeObject({}))
    for bad in (tree, "d" * 64):
        with pytest.raises(StoreError):
            s.update_ref("main", bad, expected=b, author="bob", message="bad")
    assert (ref.read_bytes(), log.read_bytes()) == before
    assert ref.read_bytes() == f"{b}\n".encode()
    assert s.branches() == {"main": b}
    assert [e.new for e in s.reflog("main")] == [b, a]
    assert [f.name for f in (s.root / "refs" / "heads").iterdir()] == ["main"]


def test_update_ref_failure_after_log_append_rolls_log_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    _a, b = chain(s, 2)
    c = make_commit(s, (b,))
    log = s.root / "logs" / "refs" / "heads" / "main"
    before = log.read_bytes()

    def boom(*a: Any, **k: Any) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(repo_mod.os, "replace", boom)
    with pytest.raises(StoreError, match="rename failed"):
        s.update_ref("main", c, expected=b, author="a", message="m")
    monkeypatch.undo()
    assert log.read_bytes() == before
    assert s.branches()["main"] == b
    assert sorted(f.name for f in (s.root / "refs" / "heads").iterdir()) == ["main"]


def test_reflog_entries_escaping_and_limit(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = chain(s, 5)
    d = make_commit(s, (ids[-1],))
    s.update_ref("main", d, expected=ids[-1], author="a\tb", message="line1\nline2\\ \t end")
    log = s.reflog("main")
    assert len(log) == 6
    assert log[0] == RefLogEntry(ids[-1], d, log[0].time_ns, "a\tb", "line1\nline2\\ \t end")
    assert log[-1].old is None
    assert log[-1].new == ids[0]
    assert [e.new for e in s.reflog("main", limit=2)] == [d, ids[-1]]
    assert s.reflog("nope") == []
    lines = (s.root / "logs" / "refs" / "heads" / "main").read_bytes().split(b"\n")
    assert len(lines) == 7
    assert lines[-1] == b""
    assert lines[0].startswith(f"{ZERO} {ids[0]} ".encode())

    # A torn final line (a writer killed mid-append) is not an entry, and the next writer
    # drops it before appending.
    path = s.root / "logs" / "refs" / "heads" / "main"
    with open(path, "ab") as f:
        f.write(b"deadbeef partial")
    assert len(s.reflog("main", limit=100)) == 6
    e = make_commit(s, (d,))
    s.update_ref("main", e, expected=d, author="a", message="after torn")
    assert len(s.reflog("main", limit=100)) == 7
    assert b"partial" not in path.read_bytes()
    with pytest.raises(StoreError):
        s.reflog("main", limit=0)


def test_create_branch_refuses_existing(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    with pytest.raises(StoreError) as ei:
        s.create_branch("dev", None, author="a")  # HEAD is unborn
    assert ei.value.code == "store.unborn"
    a, b = chain(s, 2)
    s.create_branch("dev", None, author="a")
    assert s.branches() == {"dev": b, "main": b}
    s.create_branch("old", a, author="a")
    assert s.branches()["old"] == a
    with pytest.raises(StoreConflictError):
        s.create_branch("dev", a, author="a")
    assert s.branches()["dev"] == b
    assert s.reflog("old")[0].message.startswith("branch: created from")

    with pytest.raises(StoreConflictError):
        s.delete_branch("dev", expected=a, author="a")
    with pytest.raises(StoreError) as ei:
        s.delete_branch("main", expected=b, author="a")
    assert ei.value.code == "store.head"
    s.delete_branch("dev", expected=b, author="a")
    assert "dev" not in s.branches()
    assert s.reflog("dev") == []  # deleted with the branch, as in git
    with pytest.raises(StoreConflictError):
        s.delete_branch("dev", expected=b, author="a")


def test_branch_name_grammar(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    ok = ("dev", "feature-1", "v1.2", "A_b", "x" * 100, "release.2026_11", "run-7/island-3")
    bad = (
        "",
        ".hidden",
        "-dash",
        "a..b",
        "x.lock",
        "a b",
        "a//b",
        "/a",
        "a/",
        "a/../b",
        "a/.b",
        "a/b.lock/c",
        "a/" + "b" * 254,
        "x" * 101,
        "HEAD",
        "a~1",
        "abcdef1",  # looks like an id prefix
        "a" * 64,
        "w.tmp-12",
        "é",
        5,
    )
    for name in ok:
        assert BRANCH_RE.fullmatch(name)
        s.create_branch(name, a, author="a")
    for name in bad:
        with pytest.raises(StoreError) as ei:
            s.create_branch(name, a, author="a")  # type: ignore[arg-type]
        assert ei.value.code == "store.invalid_name", name
    assert set(s.branches()) == {"main", *ok}


def test_resolve_prefix_ambiguity_and_tilde(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    ids = chain(s, 4)
    assert s.resolve("HEAD") == ids[3]
    assert s.resolve("main") == ids[3]
    assert s.resolve("main~1") == ids[2]
    assert s.resolve("HEAD~") == ids[2]
    assert s.resolve("HEAD~2") == ids[1]
    assert s.resolve("HEAD~1~2") == ids[0]
    assert s.resolve(f"{ids[3]}~3") == ids[0]
    assert s.resolve(ids[1]) == ids[1]
    assert s.resolve(ids[1][:7]) == ids[1]
    assert s.resolve(ids[1][:20]) == ids[1]
    for rev in ("HEAD~4", "main~9"):
        with pytest.raises(StoreError) as ei:
            s.resolve(rev)
        assert ei.value.code == "store.bad_revision"
    for rev in ("nope", ids[1][:6], "", "HEAD~x", "main~-1", "f" * 64):
        with pytest.raises(StoreError) as ei:
            s.resolve(rev)
        assert ei.value.code in ("store.bad_revision", "store.not_found", "store.invalid")

    # A non-commit object resolves to an error, not to a tree.
    tree = s.put_json(TreeObject({}))
    with pytest.raises(StoreError) as ei:
        s.resolve(tree)
    assert ei.value.code == "store.wrong_type"

    # Two objects sharing a 7-character prefix: forge one with a chosen file name.
    target = ids[2]
    twin = _json_path(s, target[:7] + "0" * 57)
    if twin.name == target[2:]:
        twin = _json_path(s, target[:7] + "1" * 57)
    twin.write_bytes(b"{}")
    with pytest.raises(StoreError) as ei:
        s.resolve(target[:7])
    assert ei.value.code == "store.ambiguous"
    assert s.resolve(target[:40]) == target

    (tmp_path / "proj" / "sub").mkdir()
    unborn = Store.init(tmp_path / "proj" / "sub")
    with pytest.raises(StoreError) as ei:
        unborn.resolve("HEAD")
    assert ei.value.code == "store.unborn"


def test_head_symbolic_and_detached(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    s.set_head("main")  # HEAD may name its own unborn branch
    with pytest.raises(StoreError) as ei:
        s.set_head("dev")
    assert ei.value.code == "store.not_found"
    a, b = chain(s, 2)
    assert s.head() == Head("main", b)
    s.create_branch("dev", a, author="x")
    s.set_head("dev")
    assert s.head() == Head("dev", a)
    assert (s.root / "HEAD").read_bytes() == b"ref: refs/heads/dev\n"
    s.set_head(b)
    assert s.head() == Head(None, b)
    assert (s.root / "HEAD").read_bytes() == f"{b}\n".encode()
    assert s.resolve("HEAD~1") == a
    with pytest.raises(StoreError):
        s.set_head("f" * 64)
    with pytest.raises(StoreError):
        s.set_head(s.put_json(TreeObject({})))
    assert s.head() == Head(None, b)
    s.delete_branch("main", expected=b, author="x")  # HEAD is detached: allowed
    (s.root / "HEAD").write_bytes(b"ref: refs/heads/../../x\n")
    with pytest.raises(StoreCorruptError):
        s.head()
    (s.root / "HEAD").write_bytes(b"ref: refs/heads/dev\n")
    assert s.head() == Head("dev", a)


def test_corrupt_ref_file(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (_a,) = chain(s, 1)
    ref = s.root / "refs" / "heads" / "main"
    ref.write_bytes(b"zz\n")
    with pytest.raises(StoreCorruptError):
        s.branches()
    ref.unlink()
    ref.symlink_to(s.root / "format")
    with pytest.raises(StoreCorruptError):
        s.head()


# --------------------------------------------------------------------------- history


def test_flat_tree_record_and_load_record(tmp_path: Path) -> None:
    s = new_store(tmp_path)

    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = Net()
            self.b = weight(imported(torch.arange(4.0), "file x"), why="import", author="a")

    recs = records(M())
    flat: dict[str, TreeEntry] = {}
    for name, rec in recs.items():
        pin = None
        if rec.origin != "authored":
            pin = s.put_tensor(torch.arange(4.0))
        ro = RecordObject(rec.to_json(), pin)
        s.put_json(ro)
        flat[name] = TreeEntry(
            ro.oid, rec.kind, (4,) if name == "b" else (3, 3), "float32", (), True
        )

    root, trees = build_trees(flat)
    for t in trees:
        s.put_json(t)
    assert s.flat_tree(root) == flat
    s.put_json(TreeObject({}))
    assert s.flat_tree(EMPTY_TREE_OID) == {}

    cache = s.import_cache()
    for name, e in flat.items():
        assert s.load_record(e.record, cache) == recs[name]
    assert len(cache) == 1

    # A missing imported blob surfaces as the store's error, not a recipe error.
    blob = s.root / "objects" / "tensor" / recs["b"].value_digest[:2]
    for f in blob.iterdir():
        f.unlink()
    with pytest.raises(StoreError) as ei:
        s.load_record(flat["b"].record, s.import_cache())
    assert ei.value.code == "store.not_found"

    # An unknown construction kind (a newer arah) is unsupported, not corrupt.
    rj = recs["a.w"].to_json()
    rj["recipe"] = canonical_dumps(rj["recipe"]).replace('"eye"', '"rank_one"')

    rj["recipe"] = canonical_loads(rj["recipe"])
    oid = _forge(s, {"format": "arah-record-v1", "pin": None, "record": rj})
    with pytest.raises(StoreError) as ei:
        s.load_record(oid, s.import_cache())
    assert ei.value.code == UNSUPPORTED_FORMAT


# --------------------------------------------------------------------------- platform/locks


def test_writes_refused_without_fcntl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    (tmp_path / "proj" / "x").mkdir()
    monkeypatch.setattr(repo_mod, "_fcntl", None)
    for write in (
        lambda: s.update_ref("main", a, expected=a, author="a", message="m"),
        lambda: s.set_head(a),
        lambda: s.put_tensor(torch.ones(1)),
        lambda: s.put_json(TreeObject({})),
        lambda: Store.init(tmp_path / "proj" / "x"),
    ):
        with pytest.raises(UnsupportedPlatformError, match="POSIX"):
            write()
    assert s.branches() == {"main": a}  # reads still work


def test_lock_times_out_while_held(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    other = Store.open(tmp_path / "proj")
    other.lock_timeout = 0.1
    other.lock_timeout = 30.0
    with s.locked(), s.locked():  # re-entrant in one thread
        # A second instance in the same thread fails at once instead of waiting.
        t0 = time.monotonic()
        with pytest.raises(StoreError) as ei:
            other.update_ref("main", a, expected=a, author="a", message="m")
        assert ei.value.code == "store.locked"
        assert time.monotonic() - t0 < 1.0
    other.update_ref("main", a, expected=a, author="a", message="m")


HOLD = """
import os, sys, time
from arah.store.repo import Store
s = Store.open(sys.argv[1])
with s.locked():
    print("held", flush=True)
    if sys.argv[2] == "exit":
        os._exit(0)
    time.sleep(600)
"""


@pytest.mark.parametrize("death", ["exit", "sigkill"])
def test_lock_released_when_holder_dies(tmp_path: Path, death: str) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    b = make_commit(s, (a,))
    proc = _child(HOLD, str(tmp_path / "proj"), death)
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "held", proc.stderr.read() if proc.stderr else ""
        if death == "sigkill":
            fd = os.open(s.root / "LOCK", os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            s.lock_timeout = 0.2
            with pytest.raises(StoreError) as ei:
                s.update_ref("main", b, expected=a, author="a", message="blocked")
            assert ei.value.code == "store.locked"
            proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    s.lock_timeout = 30.0
    s.update_ref("main", b, expected=a, author="a", message="after death")
    assert s.branches()["main"] == b


RACE = """
import os, sys, time
from arah.errors import StoreConflictError
from arah.store.repo import Store
root, go, base, mine = sys.argv[1:5]
s = Store.open(root)
print("ready", flush=True)
while not os.path.exists(go):
    time.sleep(0.001)
try:
    s.update_ref("main", mine, expected=base, author=mine[:8], message="race")
except StoreConflictError as e:
    print("conflict", e.code, flush=True)
else:
    print("won", flush=True)
"""


def test_processes_racing_on_one_ref(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (base,) = chain(s, 1)
    mine = [make_commit(s, (base,), why=f"racer {i}") for i in range(4)]
    go = tmp_path / "go"
    procs = [_child(RACE, str(tmp_path / "proj"), str(go), base, m) for m in mine]
    try:
        for p in procs:
            assert p.stdout is not None
            assert p.stdout.readline().strip() == "ready"
        go.touch()
        outs = [p.communicate(timeout=120) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    results = [o.strip() for o, _ in outs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    winners = [m for m, r in zip(mine, results, strict=True) if r == "won"]
    assert len(winners) == 1, results
    assert sorted(r for r in results if r != "won") == ["conflict store.conflict"] * 3
    assert s.branches()["main"] == winners[0]
    log = s.reflog("main")
    assert [(e.old, e.new) for e in log] == [(base, winners[0]), (None, base)]
    assert sorted(f.name for f in (s.root / "refs" / "heads").iterdir()) == ["main"]


def test_no_global_side_effects() -> None:
    code = (
        "import sys, threading, signal, os; before = (threading.active_count(), "
        "signal.getsignal(signal.SIGTERM)); import arah, arah.store, arah.store.repo; "
        "assert (threading.active_count(), signal.getsignal(signal.SIGTERM)) == before; "
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr


# --------------------------------------------------------------------------- fix round 1


def _outside(tmp_path: Path, name: str, data: bytes) -> Path:
    victim = tmp_path / "outside" / name
    victim.parent.mkdir(exist_ok=True)
    victim.write_bytes(data)
    return victim


def _swap_for_link(path: Path, target: Path) -> None:
    path.chmod(0o644)
    path.unlink()
    path.symlink_to(target)


def test_symlinks_with_valid_targets_are_never_followed(tmp_path: Path) -> None:
    """Every link points at a file whose content is valid, so only O_NOFOLLOW (and the
    directory checks) can refuse it."""
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    heads = s.root / "refs" / "heads"
    logs = s.root / "logs" / "refs" / "heads"

    # refs: a valid ref file outside, linked in as a branch
    _swap_for_link(heads / "main", _outside(tmp_path, "ref", f"{b}\n".encode()))
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.head()
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.branches()
    (heads / "main").unlink()
    (heads / "main").write_bytes(f"{b}\n".encode())

    # a symlinked directory of refs holding a valid ref
    team = tmp_path / "outside" / "team"
    team.mkdir()
    (team / "x").write_bytes(f"{a}\n".encode())
    (heads / "team").symlink_to(team)
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.resolve("team/x")
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.branches()
    (heads / "team").unlink()

    # HEAD: a valid HEAD outside
    head = s.root / "HEAD"
    _swap_for_link(head, _outside(tmp_path, "HEAD", b"ref: refs/heads/main\n"))
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.head()
    head.unlink()
    head.write_bytes(b"ref: refs/heads/main\n")

    # reflog: a copy of the real log outside; update_ref must not touch the victim
    victim = _outside(tmp_path, "log", (logs / "main").read_bytes())
    before = victim.read_bytes()
    _swap_for_link(logs / "main", victim)
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.reflog("main")
    c = make_commit(s, (b,))
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.update_ref("main", c, expected=b, author="a", message="m")
    assert victim.read_bytes() == before
    assert s.branches()["main"] == b
    (logs / "main").unlink()
    (logs / "main").write_bytes(before)

    # LOCK: a dangling link must not create a file outside
    lock_target = tmp_path / "outside" / "LOCK"
    _swap_for_link(s.root / "LOCK", lock_target)
    with pytest.raises(StoreCorruptError, match="symlink"), s.locked():
        pass
    assert not lock_target.exists()
    lock_target.write_bytes(b"")  # and a valid existing one is refused as well
    with pytest.raises(StoreCorruptError, match="symlink"), s.locked():
        pass
    (s.root / "LOCK").unlink()
    (s.root / "LOCK").write_bytes(b"")

    # JSON object: an exact copy of the object's own bytes, outside
    jp = _json_path(s, c)
    _swap_for_link(
        jp, _outside(tmp_path, "commit", Store.open(tmp_path / "proj").commit(c).to_bytes())
    )
    fresh = Store.open(tmp_path / "proj")
    with pytest.raises(StoreCorruptError, match="symlink"):
        fresh.get_json(c)
    with pytest.raises(StoreCorruptError, match="symlink"):
        fresh.commit(c)
    assert fresh.put_json(s.commit(c)) == c  # put replaces the link
    assert not jp.is_symlink()
    assert Store.open(tmp_path / "proj").commit(c) == s.commit(c)

    # tensor blob: an exact copy of a valid blob, outside
    t = torch.arange(6.0)
    oid = s.put_tensor(t)
    tp = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    _swap_for_link(tp, _outside(tmp_path, "blob", tp.read_bytes()))
    with pytest.raises(StoreCorruptError, match="symlink"):
        s.get_tensor(oid)

    # format file: a valid format file outside
    _swap_for_link(s.root / "format", _outside(tmp_path, "format", b"arah-store-v1\n"))
    with pytest.raises(StoreCorruptError, match="symlink"):
        Store.open(tmp_path / "proj")


def test_fifos_are_refused_without_hanging(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    os.mkfifo(s.root / "refs" / "heads" / "fifo")
    with pytest.raises(StoreCorruptError):
        s.resolve("fifo")
    with pytest.raises(StoreCorruptError):
        s.branches()
    os.unlink(s.root / "refs" / "heads" / "fifo")

    oid = "ab" * 32
    p = _json_path(s, oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(p)
    with pytest.raises(StoreCorruptError):
        s.get_json(oid)
    tp = s.root / "objects" / "tensor" / "cd" / ("cd" * 31 + ".safetensors")
    tp.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(tp)
    with pytest.raises(StoreCorruptError):
        s.get_tensor("cd" * 32)
    (s.root / "logs" / "refs" / "heads" / "main").unlink()
    os.mkfifo(s.root / "logs" / "refs" / "heads" / "main")
    with pytest.raises(StoreCorruptError):
        s.reflog("main")
    os.unlink(s.root / "LOCK")
    os.mkfifo(s.root / "LOCK")
    with pytest.raises(StoreCorruptError), s.locked():
        pass
    os.unlink(s.root / "LOCK")
    os.unlink(s.root / "format")
    os.mkfifo(s.root / "format")
    with pytest.raises(StoreCorruptError):
        Store.open(tmp_path / "proj")
    assert a


@pytest.mark.parametrize("op", ["update", "delete"])
def test_failure_after_the_ref_moved_keeps_the_reflog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    s.create_branch("dev", a, author="a")
    c = make_commit(s, (b,))
    log = s.root / "logs" / "refs" / "heads" / "main"
    before = log.read_bytes()

    def boom(path: Path) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(repo_mod, "_fsync_dir", boom)

    def run() -> None:
        if op == "update":
            s.update_ref("main", c, expected=b, author="a", message="m")
        else:
            s.delete_branch("dev", expected=a, author="a")

    with pytest.raises(StoreError) as ei:
        run()
    monkeypatch.undo()
    assert ei.value.code == "store.durability"
    assert isinstance(ei.value.__cause__, OSError)
    if op == "update":
        assert "DID move" in str(ei.value)
        assert c in str(ei.value)
        assert s.branches()["main"] == c
        assert log.read_bytes().startswith(before)
        assert s.reflog("main")[0].new == c
    else:
        assert "WAS deleted" in str(ei.value)
        assert "dev" not in s.branches()


def test_interrupt_after_the_ref_moved_keeps_the_reflog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    _a, b = chain(s, 2)
    c = make_commit(s, (b,))

    def interrupt(path: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(repo_mod, "_fsync_dir", interrupt)
    with pytest.raises(KeyboardInterrupt) as ei:
        s.update_ref("main", c, expected=b, author="a", message="m")
    monkeypatch.undo()
    assert any("DID move" in n for n in ei.value.__notes__)
    assert s.branches()["main"] == c
    assert s.reflog("main")[0].new == c


def test_put_tensor_rewrites_a_bad_blob_path(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    t = torch.arange(10.0)
    oid = s.put_tensor(t)
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    good = p.read_bytes()

    p.chmod(0o644)
    os.truncate(p, len(good) - 4)
    assert s.put_tensor(t) == oid
    assert p.read_bytes() == good

    p.chmod(0o644)
    p.unlink()
    p.mkdir()
    assert s.put_tensor(t) == oid
    assert p.read_bytes() == good

    victim = _outside(tmp_path, "victim", good)
    _swap_for_link(p, victim)
    assert s.put_tensor(t) == oid
    assert not p.is_symlink()
    assert p.read_bytes() == good
    assert torch.equal(s.get_tensor(oid), t)


FORK_WARNING = r"This process .* is multi-threaded, use of fork\(\) may lead to deadlocks"


def _fork(child: Any) -> int:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=FORK_WARNING, category=DeprecationWarning)
        pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            code = child()
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def test_lock_is_not_inherited_across_fork(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    b = make_commit(s, (a,))

    def child_waits() -> int:  # the parent holds the flock: the child waits like anyone
        s.lock_timeout = 0.2
        other = Store.open(tmp_path / "proj")  # also a second instance in the child
        other.lock_timeout = 0.2
        codes = []
        for store in (s, other):
            try:
                with store.locked():
                    return 1
            except StoreError as e:
                codes.append(e.code)
        return 0 if codes == ["store.locked", "store.locked"] else 2

    with s.locked():
        assert _fork(child_waits) == 0

    def child_updates() -> int:  # an instance forked while unlocked works in the child
        s.update_ref("main", b, expected=a, author="child", message="m")
        return 0

    assert _fork(child_updates) == 0
    assert s.branches()["main"] == b


def test_one_deadline_covers_thread_lock_and_flock(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    held, release = threading.Event(), threading.Event()

    def holder() -> None:
        with s.locked():
            held.set()
            release.wait(30)

    th = threading.Thread(target=holder)
    th.start()
    try:
        assert held.wait(30)
        for store in (s, Store.open(tmp_path / "proj")):
            store.lock_timeout = 0.3
            t0 = time.monotonic()
            with pytest.raises(StoreError) as ei:
                store.update_ref("main", a, expected=a, author="a", message="m")
            assert ei.value.code == "store.locked"
            assert time.monotonic() - t0 < 0.55
    finally:
        release.set()
        th.join()


def test_hierarchical_branches(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    s.create_branch("run-7/island-3", a, author="runner")
    s.create_branch("run-7/island-4", b, author="runner")
    assert (s.root / "refs" / "heads" / "run-7" / "island-3").read_bytes() == f"{a}\n".encode()
    assert s.branches() == {"main": b, "run-7/island-3": a, "run-7/island-4": b}
    assert s.resolve("run-7/island-4~1") == a
    assert s.reflog("run-7/island-3")[0].author == "runner"
    s.set_head("run-7/island-3")
    assert s.head() == Head("run-7/island-3", a)
    s.set_head("main")

    for name, why in (
        ("run-7", "directory"),
        ("run-7/island-3/x", "inside"),
        ("main/x", "inside"),
        ("Main", "case"),
        ("RUN-7/island-9", "case"),
        ("run-7/Island-3", "case"),
        ("/".join(["x" * 100] * 3), "match"),
    ):
        with pytest.raises(StoreError, match=why) as ei:
            s.create_branch(name, a, author="a")
        assert ei.value.code == "store.invalid_name", name

    # Deleting prunes empty directories (and the reflog), so the names free up.
    s.delete_branch("run-7/island-3", expected=a, author="a")
    s.delete_branch("run-7/island-4", expected=b, author="a")
    assert not (s.root / "refs" / "heads" / "run-7").exists()
    assert not (s.root / "logs" / "refs" / "heads" / "run-7").exists()
    s.create_branch("run-7", a, author="a")
    assert s.branches() == {"main": b, "run-7": a}


def test_reflog_reads_a_bounded_tail(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    log = s.root / "logs" / "refs" / "heads" / "main"
    # One absurdly long (corrupt) line before the last line: a large limit must not read
    # past its byte budget looking for newlines.
    good = log.read_bytes()
    log.write_bytes(b"x" * (10 * repo_mod._LINE_MAX) + b"\n" + good)
    assert len(s.reflog("main", limit=1)) == 1
    with pytest.raises(StoreCorruptError, match="longer"):
        s.reflog("main", limit=2)
    with pytest.raises(StoreError):
        s.reflog("main", limit=repo_mod.REFLOG_MAX_LIMIT + 1)
    with pytest.raises(StoreError):
        s.update_ref("main", a, expected=a, author="a", message="m" * (repo_mod.MESSAGE_MAX + 1))


# --------------------------------------------------------------------------- fix round 2


def _relink_dir(path: Path, outside: Path) -> Path:
    """Move directory ``path`` aside and put a symlink to ``outside`` (a copy holding the
    same valid content) in its place; return where the real directory went."""
    import shutil

    shutil.copytree(path, outside, symlinks=True)
    aside = path.with_name(path.name + "-real")
    path.rename(aside)
    path.symlink_to(outside)
    return aside


def _restore_dir(path: Path, aside: Path) -> None:
    path.unlink()
    aside.rename(path)


def test_symlinked_intermediate_directories_everywhere(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    s.create_branch("team/x", a, author="a")
    t = torch.arange(5.0)
    toid = s.put_tensor(t)
    out = tmp_path / "outside"
    out.mkdir()
    r = s.root

    def check(rel: str, ops: list[Callable[[], object]]) -> None:
        aside = _relink_dir(r / rel, out / rel.replace("/", "_"))
        try:
            for op in ops:
                with pytest.raises(StoreCorruptError, match="symlink"):
                    op()
        finally:
            _restore_dir(r / rel, aside)

    fresh = lambda: Store.open(tmp_path / "proj")  # noqa: E731 (no cache)
    check("refs", [s.branches, lambda: s.resolve("main")])
    check("refs/heads", [s.branches, s.head, lambda: s.resolve("team/x")])
    check("refs/heads/team", [lambda: s.resolve("team/x"), s.branches])
    check(
        "logs/refs/heads/team",
        [
            lambda: s.reflog("team/x"),
            lambda: s.update_ref("team/x", b, expected=a, author="a", message="m"),
            lambda: s.delete_branch("team/x", expected=a, author="a"),
        ],
    )
    check("objects", [lambda: fresh().commit(a), lambda: s.get_tensor(toid)])
    check(
        f"objects/json/{a[:2]}",
        [lambda: fresh().commit(a), lambda: s.has_json(a), lambda: s.resolve(a[:10])],
    )
    check(
        f"objects/tensor/{toid[:2]}",
        [lambda: s.get_tensor(toid), lambda: s.has_tensor(toid), lambda: s.put_tensor(t)],
    )
    check("tmp", [lambda: s.put_json(Changes({"w": _change()}))])
    assert s.branches() == {"main": b, "team/x": a}
    # nothing new was written outside: every outside file is one the copies made
    assert not [p for p in out.rglob("*") if "tmp" in p.name and p.is_file()]


def _change() -> Any:
    from arah.store.objects import TensorChange

    return TensorChange("added", 1, *(None,) * 7, False, {"kept": 0, "added": 0, "removed": 0})


SWAP_STEPS = range(1, 16)


def _files(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def _swap_race(
    tmp_path: Path,
    rel: str,
    prepare: Callable[[Store], Any],
    tamper: Callable[[Path, Any], None],
    op: Callable[[Store, Any], Any],
    check: Callable[[Store, Any, Any], None],
    *,
    readonly: bool = False,
) -> None:
    """For every k, swap ``.arah/rel`` for a symlink to a tampered outside copy just before
    the k-th os.open of ``op``. Following the link must be detectable (``tamper``), so the
    only acceptable outcomes are: ``op`` works on the real store (``check``), or it refuses
    with StoreCorruptError naming the symlink. The outside copy never changes."""
    for k in SWAP_STEPS:
        base = tmp_path / f"k{k}"
        base.mkdir()
        project = base / "proj"
        project.mkdir()
        s = Store.init(project)
        ctx = prepare(s)
        target = s.root / rel
        outside = base / "outside"
        import shutil

        shutil.copytree(target, outside)
        tamper(outside, ctx)
        if readonly:
            outside.chmod(0o555)
        before = _files(outside)
        fresh = Store.open(project)

        def hooked(
            path: Any,
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
            _k: int = k,
            _t: Path = target,
            _o: Path = outside,
            _calls: list[int] = [0],  # noqa: B006 (one counter per k)
            _open: Callable[..., int] = os.open,
        ) -> int:
            _calls[0] += 1
            if _calls[0] == _k:
                _t.rename(_t.with_name(_t.name + "-real"))
                _t.symlink_to(_o)
            return _open(path, flags, mode, dir_fd=dir_fd)

        result: Any = None
        error: BaseException | None = None
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "open", hooked)
            try:
                result = op(fresh, ctx)
            except StoreError as e:
                error = e
        if target.is_symlink():
            _restore_dir(target, target.with_name(target.name + "-real"))
        if readonly:
            outside.chmod(0o755)
        assert _files(outside) == before, f"k={k}: the outside copy was written"
        if error is not None:
            assert isinstance(error, StoreCorruptError), f"k={k}: {error!r}"
            assert "symlink" in str(error), f"k={k}: {error}"
        else:
            check(fresh, ctx, result)
        fresh.close()
        s.close()


def _team(s: Store) -> dict[str, str]:
    a, b = chain(s, 2)
    s.create_branch("team/x", a, author="a")
    return {"a": a, "b": b, "c": make_commit(s, (a,))}


def test_swap_race_refs_read(tmp_path: Path) -> None:
    _swap_race(
        tmp_path,
        "refs/heads/team",
        _team,
        lambda out, c: (out / "x").write_text(f"{c['b']}\n"),  # following reads b
        lambda s, c: s.resolve("team/x"),
        lambda s, c, got: _expect(got == c["a"], got),
    )


def test_swap_race_refs_update(tmp_path: Path) -> None:
    _swap_race(
        tmp_path,
        "refs/heads/team",
        _team,
        lambda out, c: None,  # the copy holds the expected value: following would succeed
        lambda s, c: s.update_ref("team/x", c["c"], expected=c["a"], author="a", message="m"),
        lambda s, c, _: _expect(s.branches()["team/x"] == c["c"], s.branches()),
    )


def _tamper_log(out: Path, c: Any) -> None:
    p = out / "x"
    p.write_bytes(p.read_bytes().replace(b"branch: created", b"TAMPERED"))


def test_swap_race_logs_update(tmp_path: Path) -> None:
    _swap_race(
        tmp_path,
        "logs/refs/heads/team",
        _team,
        _tamper_log,
        lambda s, c: s.update_ref("team/x", c["c"], expected=c["a"], author="a", message="m"),
        lambda s, c, _: _expect(len(s.reflog("team/x")) == 2, s.reflog("team/x")),
    )


def test_swap_race_logs_read(tmp_path: Path) -> None:
    _swap_race(
        tmp_path,
        "logs/refs/heads/team",
        _team,
        _tamper_log,
        lambda s, c: s.reflog("team/x"),
        lambda s, c, log: _expect(all("TAMPERED" not in e.message for e in log), log),
    )


def _object(s: Store) -> dict[str, str]:
    (a,) = chain(s, 1)
    t = torch.arange(7.0)
    return {"a": a, "t": s.put_tensor(t)}


def _flip_all(out: Path, c: Any) -> None:
    for p in out.rglob("*"):
        if p.is_file():
            p.chmod(0o644)
            data = bytearray(p.read_bytes())
            data[-2] ^= 0x01
            p.write_bytes(bytes(data))


def test_swap_race_objects_read(tmp_path: Path) -> None:
    # A tampered copy fails its digest check, which never mentions a symlink.
    _swap_race(
        tmp_path,
        "objects/json",
        _object,
        _flip_all,
        lambda s, c: s.commit(c["a"]).oid,
        lambda s, c, got: _expect(got == c["a"], got),
    )


def test_swap_race_tensor_read(tmp_path: Path) -> None:
    _swap_race(
        tmp_path,
        "objects/tensor",
        _object,
        _flip_all,
        lambda s, c: s.get_tensor(c["t"]),
        lambda s, c, got: _expect(torch.equal(got, torch.arange(7.0)), got),
    )


def test_swap_race_objects_write(tmp_path: Path) -> None:
    new = Changes({"w": _change()})
    _swap_race(
        tmp_path,
        "objects/json",
        _object,
        lambda out, c: None,
        lambda s, c: s.put_json(new),
        lambda s, c, _: _expect(Store.open(s.root.parent).has_json(new.oid), new.oid),
    )


def test_swap_race_tmp_write(tmp_path: Path) -> None:
    # A read-only outside tmp: following it fails with a permission error, not a refusal.
    _swap_race(
        tmp_path,
        "tmp",
        _object,
        lambda out, c: None,
        lambda s, c: s.put_tensor(torch.arange(9.0)),
        lambda s, c, oid: _expect(torch.equal(s.get_tensor(oid), torch.arange(9.0)), oid),
        readonly=True,
    )


def _expect(ok: bool, got: object) -> None:
    assert ok, got


def _ref_dir(s: Store) -> Path:
    return s.root / "refs" / "heads"


def _log_dir(s: Store) -> Path:
    return s.root / "logs" / "refs" / "heads"


LEFTOVERS: dict[str, Callable[[Store, str], None]] = {
    # create, crashed after making the log directories
    "empty_log_dirs": lambda s, c: (_log_dir(s) / "a").mkdir(),
    # create, crashed after appending the log line (no ref yet)
    "orphan_log": lambda s, c: (
        (_log_dir(s) / "a").mkdir(),
        (_log_dir(s) / "a" / "b").write_text(f"{ZERO} {c} 1 x\tm\n"),
    ),
    # create, crashed after making the ref directories
    "empty_ref_dirs": lambda s, c: (
        (_log_dir(s) / "a").mkdir(),
        (_log_dir(s) / "a" / "b").write_text(f"{ZERO} {c} 1 x\tm\n"),
        (_ref_dir(s) / "a").mkdir(),
    ),
    # create, crashed after writing the temporary ref
    "stray_tmp_ref": lambda s, c: (
        (_ref_dir(s) / "a").mkdir(),
        (_ref_dir(s) / "a" / "b.tmp-0123456789abcdef").write_text(f"{c}\n"),
    ),
    # delete, crashed after unlinking the ref (log and directories left)
    "deleted_ref_only": lambda s, c: (
        (_log_dir(s) / "a").mkdir(),
        (_log_dir(s) / "a" / "b").write_text(f"{ZERO} {c} 1 x\tm\n"),
        (_ref_dir(s) / "a").mkdir(),
    ),
    # delete, crashed before pruning
    "unpruned_dirs": lambda s, c: ((_log_dir(s) / "a").mkdir(), (_ref_dir(s) / "a").mkdir()),
    # an orphan log at the plain name blocks only the nested name
    "orphan_plain_log": lambda s, c: (_log_dir(s) / "a").write_text(f"{ZERO} {c} 1 x\tm\n"),
}


@pytest.mark.parametrize("state", sorted(LEFTOVERS))
@pytest.mark.parametrize("name", ["a", "a/b"])
def test_crash_leftovers_never_block_a_name(tmp_path: Path, state: str, name: str) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    LEFTOVERS[state](s, c)
    s.create_branch(name, c, author="a")
    assert s.branches() == {"main": c, name: c}
    log = s.reflog(name, limit=100)
    assert len(log) == 1  # an orphan line never joins the new branch's history
    assert log[0].old is None
    s.delete_branch(name, expected=c, author="a")
    assert s.branches() == {"main": c}
    other = "a/b" if name == "a" else "a"
    s.create_branch(other, c, author="a")
    assert s.branches() == {"main": c, other: c}


@pytest.mark.parametrize("where", ["log_dirs", "append", "ref_dirs", "replace"])
def test_interrupted_create_then_plain_and_nested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)

    class Crash(Exception):
        pass

    def crash(*a: Any, **k: Any) -> Any:
        raise Crash

    real_at = Store._at
    if where == "log_dirs":

        @contextmanager
        def at(self: Store, parts: Any, *, create: bool) -> Any:
            if create and tuple(parts[:3]) == ("logs", "refs", "heads") and len(parts) > 3:
                with real_at(self, parts, create=True):
                    pass
                raise Crash
            with real_at(self, parts, create=create) as fds:
                yield fds

        monkeypatch.setattr(Store, "_at", at)
    elif where == "append":
        monkeypatch.setattr(repo_mod, "_append_log", crash)
        monkeypatch.setattr(repo_mod, "_create_log", crash)  # a new reflog's first line
    elif where == "ref_dirs":

        @contextmanager
        def at2(self: Store, parts: Any, *, create: bool) -> Any:
            if create and tuple(parts[:2]) == ("refs", "heads") and len(parts) > 2:
                with real_at(self, parts, create=True):
                    pass
                raise Crash
            with real_at(self, parts, create=create) as fds:
                yield fds

        monkeypatch.setattr(Store, "_at", at2)
    else:
        monkeypatch.setattr(repo_mod.os, "replace", crash)
    with pytest.raises(Crash):
        s.create_branch("a/b", c, author="a")
    monkeypatch.undo()
    assert s.branches() == {"main": c}
    # Taking back the first line of a new reflog removes the file it created.
    assert not (_log_dir(s) / "a" / "b").is_file()
    s.create_branch("a", c, author="a")
    s.delete_branch("a", expected=c, author="a")
    s.create_branch("a/b", c, author="a")
    assert len(s.reflog("a/b")) == 1


def test_interrupted_delete_then_plain_and_nested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    s.create_branch("a/b", c, author="a")

    def boom(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(repo_mod, "_fsync_dir", boom)  # right after the ref is unlinked
    with pytest.raises(StoreError) as ei:
        s.delete_branch("a/b", expected=c, author="a")
    monkeypatch.undo()
    assert ei.value.code == "store.durability"
    assert (_log_dir(s) / "a" / "b").exists()  # the log and directories are left behind
    s.create_branch("a", c, author="a")
    assert len(s.reflog("a")) == 1
    s.delete_branch("a", expected=c, author="a")
    s.create_branch("a/b", c, author="a")
    assert len(s.reflog("a/b")) == 1


def test_layout_problems_are_store_errors(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    # A real (non-leftover) file where a directory must go: a log of an existing branch
    # cannot be removed, so the error is store.layout, never a raw OSError.
    (_ref_dir(s) / "x").mkdir()
    (_ref_dir(s) / "x" / "junk").write_text("not a ref")
    with pytest.raises(StoreError) as ei:
        s.create_branch("x", c, author="a")
    assert not isinstance(ei.value, OSError)
    assert ei.value.code == "store.invalid_name"
    # A file where a store directory must be: store.layout, never a raw OSError.
    (s.root / "tmp").rmdir()
    (s.root / "tmp").write_text("in the way")
    with pytest.raises(StoreError) as ei:
        s.put_json(Changes({"w": _change()}))
    assert ei.value.code == "store.layout"


def test_full_disk_while_appending_the_reflog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    c = make_commit(s, (b,))
    log = _log_dir(s) / "main"
    before = log.read_bytes()
    real_write = os.write

    def half_then_full(fd: int, data: Any) -> int:
        n = real_write(fd, bytes(data[: len(data) // 2]))
        if n:
            monkeypatch.setattr(os, "write", enospc)
        return n

    def enospc(fd: int, data: Any) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "write", half_then_full)
    with pytest.raises(StoreError) as ei:
        s.update_ref("main", c, expected=b, author="a", message="m")
    monkeypatch.undo()
    assert ei.value.code == "store.io"
    assert log.read_bytes() == before
    assert s.branches()["main"] == b
    assert a


def test_reflog_tail_scan_is_bounded(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    log = _log_dir(s) / "main"
    with open(log, "ab") as f:
        f.write(b"y" * (repo_mod._SCAN_MAX + 10))  # no newline: not a torn line any more
    with pytest.raises(StoreCorruptError, match="without a newline"):
        s.reflog("main")
    c = make_commit(s, (b,))
    with pytest.raises(StoreCorruptError, match="without a newline"):
        s.update_ref("main", c, expected=b, author="a", message="m")
    assert s.branches()["main"] == b
    assert a


def test_cleanup_failure_never_replaces_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    _a, b = chain(s, 2)
    c = make_commit(s, (b,))

    def replace_fails(*a: Any, **k: Any) -> None:
        raise OSError("replace failed")

    def undo_fails(*a: Any, **k: Any) -> None:
        raise OSError("truncate failed")

    monkeypatch.setattr(repo_mod.os, "replace", replace_fails)
    monkeypatch.setattr(repo_mod, "_truncate_at", undo_fails)
    with pytest.raises(StoreError, match="replace failed") as ei:
        s.update_ref("main", c, expected=b, author="a", message="m")
    monkeypatch.undo()
    assert ei.value.code == "store.io"
    assert isinstance(ei.value.__cause__, OSError)
    assert any("truncate failed" in n for n in ei.value.__cause__.__notes__)
    assert s.branches()["main"] == b


def test_closed_store_refuses(tmp_path: Path) -> None:
    with new_store(tmp_path) as s:
        (a,) = chain(s, 1)
    with pytest.raises(StoreError) as ei:
        s.head()
    assert ei.value.code == "store.closed"
    assert a


# --------------------------------------------------------------------------- fix round 3


def test_tensor_reads_every_dtype_without_dev_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    tensors = [torch.arange(6).reshape(2, 3).to(dt) for dt in _io.ST_DTYPE]
    tensors += [
        torch.zeros(0, 3),
        torch.zeros(4, 0, dtype=torch.int64),
        torch.tensor(2.5, dtype=torch.float64),  # rank 0
        torch.tensor([True, False, True]),
    ]
    oids = [s.put_tensor(t) for t in tensors]
    real_open = os.open

    def no_dev_fd(path: Any, *a: Any, **k: Any) -> int:
        assert not str(path).startswith("/dev/fd"), path
        return real_open(path, *a, **k)

    monkeypatch.setattr(os, "open", no_dev_fd)
    for t, oid in zip(tensors, oids, strict=True):
        got = s.get_tensor(oid)
        assert got.dtype == t.dtype
        assert got.shape == t.shape
        assert arah.digest(got) == oid


def test_tensor_blob_damage_is_corruption(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    t = torch.arange(20.0)
    oid = s.put_tensor(t)
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    good = p.read_bytes()
    p.chmod(0o644)
    hlen = int.from_bytes(good[:8], "little")
    cases = {
        "truncated": good[:-4],
        "longer": good + b"\0\0\0\0",
        "short": good[:5],
        "huge_header_len": (2**40).to_bytes(8, "little") + good[8:],
        "header_not_json": good[:8] + b"[" + good[9 : 8 + hlen] + good[8 + hlen :],
        "header_spaces_moved": good[:8]
        + good[8 : 8 + hlen].replace(b"{", b" {", 1)[:hlen]
        + good[8 + hlen :],
    }
    for name, data in cases.items():
        p.write_bytes(data)
        with pytest.raises(StoreCorruptError):
            s.get_tensor(oid, verify=False)
        assert name
    p.write_bytes(good)
    assert torch.equal(s.get_tensor(oid), t)


def test_copies_are_independent_and_pickling_refused(tmp_path: Path) -> None:
    import copy
    import gc
    import pickle

    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    for c in (copy.copy(s), copy.deepcopy(s)):
        assert c is not s
        assert c.branches() == s.branches()
        assert c._root_fd != s._root_fd
        del c
    gc.collect()
    assert s.branches() == {"main": a}
    c = copy.copy(s)
    c.close()
    assert s.head().commit == a  # closing a copy never closes the original's descriptor
    with pytest.raises(StoreError, match="open the store in the child by path"):
        pickle.dumps(s)


def test_close_during_an_operation_in_another_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    fresh = Store.open(tmp_path / "proj")
    root_fd = fresh._root_fd
    inside, go = threading.Event(), threading.Event()
    real_open = os.open
    out: list[object] = []

    def slow_open(path: Any, *args: Any, **kw: Any) -> int:
        if path == "heads" and not inside.is_set():
            inside.set()
            assert go.wait(30)
        return real_open(path, *args, **kw)

    def reader() -> None:
        try:
            out.append(fresh.resolve("main"))
        except BaseException as e:  # reported to the main thread
            out.append(e)

    monkeypatch.setattr(os, "open", slow_open)
    th = threading.Thread(target=reader)
    th.start()
    assert inside.wait(30)
    fresh.close()  # returns at once; the running operation keeps the descriptor
    os.fstat(root_fd)  # still open
    go.set()
    th.join(30)
    monkeypatch.undo()
    assert out == [a]
    assert fresh._root_fd == -1  # released by the last running operation
    with pytest.raises(StoreError) as ei:
        fresh.head()
    assert ei.value.code == "store.closed"


SLEEPER_STATUS = "ready"


def test_forked_child_does_not_keep_the_parents_lock(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    c = make_commit(s, (b,))
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=FORK_WARNING, category=DeprecationWarning)
        with s.locked():
            pid = os.fork()
            if pid == 0:  # pragma: no cover - the child sleeps while the parent works
                os.write(w, b"x")
                time.sleep(30)
                os._exit(0)
    try:
        assert os.read(r, 1) == b"x"
        s.lock_timeout = 5.0
        t0 = time.monotonic()
        s.update_ref("main", c, expected=b, author="parent", message="m")
        assert time.monotonic() - t0 < 2.0
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(r)
        os.close(w)
    assert s.branches()["main"] == c
    assert a


def test_forked_child_takes_the_lock_on_its_own(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    _a, b = chain(s, 2)
    c = make_commit(s, (b,))
    go = tmp_path / "go"

    def child() -> int:
        deadline = time.monotonic() + 30
        while not go.exists():
            if time.monotonic() > deadline:
                return 3
            time.sleep(0.01)
        s.lock_timeout = 10.0
        s.update_ref("main", c, expected=b, author="child", message="m")
        return 0

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=FORK_WARNING, category=DeprecationWarning)
        with s.locked():
            pid = os.fork()
            if pid == 0:  # pragma: no cover - runs in the child
                code = 1
                try:
                    code = child()
                finally:
                    os._exit(code)
    go.touch()
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert s.branches()["main"] == c


def test_fork_hook_installed_once_by_the_first_store() -> None:
    code = textwrap.dedent(
        """
        import os, sys, tempfile
        calls = []
        real = os.register_at_fork
        def spy(**kw):
            calls.append(kw)
            return real(**kw)
        os.register_at_fork = spy
        import arah, arah.store
        from arah.store import repo
        from arah.store.repo import Store
        mine = lambda: [c for c in calls
                        if getattr(c.get("after_in_child"), "__module__", "") == "arah.store.repo"]
        assert mine() == [], "import installed a hook"
        assert len(repo._LIVE) == 0, "import tracked a store"
        d = tempfile.mkdtemp()
        s = Store.init(d)
        assert len(mine()) == 1, mine()
        s.branches()
        with s.locked():
            pass
        with Store.open(d).locked():
            pass
        assert len(mine()) == 1, mine()
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr


WRITE_OPS: dict[str, Callable[[Store, dict[str, str], Path], object]] = {
    "put_json": lambda s, c, p: s.put_json(Changes({"w": _change()})),
    "put_tensor": lambda s, c, p: s.put_tensor(torch.arange(3.0)),
    "set_head": lambda s, c, p: s.set_head(c["b"]),
    "update_ref": lambda s, c, p: s.update_ref(
        "main", c["c"], expected=c["b"], author="a", message="m"
    ),
    "create_branch": lambda s, c, p: s.create_branch("dev", c["a"], author="a"),
    "delete_branch": lambda s, c, p: s.delete_branch("old", expected=c["a"], author="a"),
    "init": lambda s, c, p: Store.init(p),
}


UNKNOWN_ERRNO = 9999  # no name in errno.errorcode

OS_ERRORS = {
    errno.ENOSPC: ("store.io", "disk is full"),
    errno.EDQUOT: ("store.io", "disk is full"),
    errno.EACCES: ("store.permission", "check the permissions"),
    errno.EPERM: ("store.permission", "check the permissions"),
    errno.EIO: ("store.io", "EIO"),
    UNKNOWN_ERRNO: ("store.io", "unknown"),
}


@pytest.mark.parametrize("err", sorted(OS_ERRORS))
@pytest.mark.parametrize("op", sorted(WRITE_OPS))
def test_os_errors_become_store_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, err: int
) -> None:
    s = new_store(tmp_path)
    a, b = chain(s, 2)
    s.create_branch("old", a, author="a")
    ctx = {"a": a, "b": b, "c": make_commit(s, (b,))}
    fresh_project = tmp_path / "fresh"
    fresh_project.mkdir()
    before = s.branches()

    def fail(*args: Any, **kw: Any) -> Any:
        raise OSError(err, "injected failure")

    assert UNKNOWN_ERRNO not in errno.errorcode
    monkeypatch.setattr(os, "replace", fail)
    monkeypatch.setattr(os, "unlink", fail)
    with pytest.raises(StoreError) as ei:
        WRITE_OPS[op](s, ctx, fresh_project)
    monkeypatch.undo()
    code, text = OS_ERRORS[err]
    assert ei.value.code == code, ei.value
    assert text in str(ei.value), ei.value
    assert isinstance(ei.value.__cause__, OSError)
    assert ei.value.__cause__.errno == err
    assert s.branches() == before
    assert s.head() == Head("main", b)


def test_cleanup_never_deletes_what_it_does_not_recognise(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    keep = {
        _log_dir(s) / "a" / "NOTES.txt": b"my notes\n",
        _log_dir(s) / "a" / "x.lock": f"{ZERO} {c} 1 x\tm\n".encode(),
        _ref_dir(s) / "a" / "backup.tmp-keep": f"{c}\n".encode(),
    }
    for path, data in keep.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        with pytest.raises(StoreError) as ei:
            s.create_branch("a", c, author="a")
        assert ei.value.code == "store.layout", ei.value
        assert path.read_bytes() == data
        path.unlink()
    # recognised leftovers are removed
    (_ref_dir(s) / "a" / "b.tmp-0123456789abcdef").write_text(f"{c}\n")
    (_log_dir(s) / "a" / "b").write_text(f"{ZERO} {c} 1 x\tm\n")
    s.create_branch("a", c, author="a")
    assert s.branches()["a"] == c


def test_directory_at_a_json_object_path_is_replaced(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    obj = Changes({"w": _change()})
    p = _json_path(s, obj.oid)
    p.mkdir(parents=True)
    assert s.put_json(obj) == obj.oid
    assert p.read_bytes() == obj.to_bytes()
    other = Changes({"v": _change()})
    q = _json_path(s, other.oid)
    q.mkdir(parents=True)
    (q / "inside").write_text("x")
    with pytest.raises(StoreCorruptError, match="non-empty directory"):
        s.put_json(other)


# --------------------------------------------------------------------------- fix round 4


def _valid_line(old: str, new: str) -> bytes:
    # A line as arah writes it, with escapes and a multi-byte character in both fields.
    return f"{old} {new} 1700000000000000000 zoë\\\\x\\t\tmsg\\né \\r end\n".encode()


@pytest.mark.parametrize(
    ("branch", "rel", "data"),
    [
        ("a", "a/NOTES.txt", b"my notes, no trailing newline"),
        ("README", "README", b"do not delete"),
        ("g", "g", b"garbage line\n" + f"{ZERO} {'1' * 64} 1 x\tm\n".encode()),
        ("h", "h", f"{ZERO} {'1' * 64} 1 x\tm\n".encode() + b"garbage line\n"),
        ("t", "t", f"{ZERO} {'1' * 64} 1 x\tm\n".encode() + b"not a reflog tail"),
        ("u", "u", f"{ZERO} {'1' * 64} 1 x\tm\n"[:50].encode()),  # torn, no complete line
        ("v", "v", f"{ZERO} {ZERO} 1 x\tm\n".encode()),  # new is never all zeros
        ("w", "w", f"{ZERO} {'1' * 64} 01 x\tm\n".encode()),  # not a canonical time
        ("x", "x", f"{ZERO} {'1' * 64} 1 x\\q\tm\n".encode()),  # a bad escape
        ("y", "y", f"{ZERO} {'1' * 64} 1 x\tm\tm\n".encode()),  # a raw tab in the message
        ("z", "z", b""),
    ],
)
def test_cleanup_never_touches_files_that_are_not_reflogs(
    tmp_path: Path, branch: str, rel: str, data: bytes
) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    p = _log_dir(s) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    with pytest.raises(StoreError) as ei:
        s.create_branch(branch, c, author="a")
    assert ei.value.code == "store.layout", ei.value
    assert p.read_bytes() == data
    assert branch not in s.branches()
    assert not (_ref_dir(s) / branch).exists()


def test_cleanup_removes_valid_orphan_reflogs(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    line = _valid_line(ZERO, c)
    later = _valid_line(c, c)
    cases = {
        "v": line,  # a valid orphan
        "w": line + later,
        "x": line + later[:-1],  # a valid torn tail: a whole line without its newline
        "y": line + later[:131],  # torn inside the time
        "z": line + later[: later.index(b"\\") + 1],  # torn right after a backslash
    }
    for name, data in cases.items():
        (_log_dir(s) / name).write_bytes(data)
        s.create_branch(name, c, author="a")
        log = s.reflog(name, limit=100)
        assert [e.old for e in log] == [None], (name, log)
        assert s.branches()[name] == c


def test_every_strict_prefix_of_a_valid_line_is_a_torn_tail(tmp_path: Path) -> None:
    d = tmp_path / "logs"
    d.mkdir()
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        line = _valid_line(ZERO, "1" * 64)
        later = _valid_line("1" * 64, "2" * 64)
        assert later.decode().count("é") == 1  # a cut can split a UTF-8 sequence
        for k in range(len(later)):  # every strict prefix, the empty one included
            (d / "log").write_bytes(line + later[:k])
            assert repo_mod._orphan_reflog(fd, "log"), (k, later[:k])
        cut = later.index(b"\\") + 1
        for bad in (
            b"g",
            b"0" * 64 + b"x",
            b" ",
            line[:64] + b"  ",
            later[:130] + b"a",
            later[:cut] + b"\xc3",  # half a character can never finish an escape
            later[:cut] + b"\xff",  # never UTF-8
            later[:-1] + b"\t",  # a third field
        ):
            (d / "log").write_bytes(line + bad)
            assert not repo_mod._orphan_reflog(fd, "log"), bad
        (d / "log").write_bytes(later[:40])  # no complete line
        assert not repo_mod._orphan_reflog(fd, "log")
    finally:
        os.close(fd)


FORK_HOOK_REGISTERED_TWICE = """
import os, sys, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
calls = []
real = os.register_at_fork
def spy(**kw):
    calls.append(kw)
    return real(**kw)
os.register_at_fork = spy
from arah.store import repo
from arah.store.repo import Store

d, a, b = sys.argv[1:4]
assert not hasattr(repo, "_FORK_HOOK"), "registration needs no lock"
s = Store.open(d)
repo._fork_hook_installed = False  # as if two threads raced to register
other = Store.open(d)
mine = [c for c in calls if getattr(c.get("after_in_child"), "__module__", "") == "arah.store.repo"]
assert len(mine) == 2, mine
with s.locked():
    pid = os.fork()
    if pid == 0:
        code = 1
        try:  # both callbacks ran in this child: the second must be harmless
            t0 = time.monotonic()
            s.lock_timeout = 5.0
            s.update_ref("main", b, expected=a, author="child", message="m")
            s.close()
            code = 0 if time.monotonic() - t0 < 6.0 else 2
        finally:
            os._exit(code)
deadline = time.monotonic() + 30
while True:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        break
    if time.monotonic() > deadline:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("child hung")
        sys.exit(1)
    time.sleep(0.01)
other.lock_timeout = 2.0
with other.locked():
    pass
assert other.branches()["main"] == b
print("ok" if os.waitstatus_to_exitcode(status) == 0 else f"child exit {status}")
"""

FORK_WHILE_RELEASING_THE_LOCK = """
import os, signal, sys, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
from arah.store.repo import Store

d, a, b = sys.argv[1:4]
lock_ino = os.stat(os.path.join(d, ".arah", "LOCK")).st_ino
children = []
armed = [True]
real_close = os.close

def forking_close(fd):
    # Fork at the moment the LOCK descriptor is being released, before it is closed.
    if armed[0]:
        try:
            ino = os.fstat(fd).st_ino
        except OSError:
            ino = None
        if ino == lock_ino:
            armed[0] = False  # the child's own at-fork hook closes it too
            pid = os.fork()
            if pid == 0:
                time.sleep(60)
                os._exit(0)
            children.append(pid)
    return real_close(fd)

s = Store.open(d)
os.close = forking_close
try:
    with s.locked():
        pass
finally:
    os.close = real_close
assert children, "no fork happened"
try:
    other = Store.open(d)
    other.lock_timeout = 2.0
    other.update_ref("main", b, expected=a, author="parent", message="m")
    print("ok")
except Exception as e:
    print(f"locked out while the child sleeps: {e}")
finally:
    os.kill(children[0], signal.SIGKILL)
    os.waitpid(children[0], 0)
"""

FORK_WHILE_INSIDE_ROOTFD = """
import os, sys, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
from arah.store.repo import Store

d, a, b = sys.argv[1:4]
s = Store.open(d)
s.commit(a)
inside, go = threading.Event(), threading.Event()
real_open = os.open

def slow_open(path, *args, **kw):
    if path == "heads" and threading.current_thread().name == "reader":
        inside.set()
        go.wait(60)
    return real_open(path, *args, **kw)

os.open = slow_open
reader = threading.Thread(target=lambda: s.resolve("main"), name="reader")
reader.start()
assert inside.wait(30)
grabbed, release = threading.Event(), threading.Event()

def grab():  # the instant another thread updates the counters, or the cache
    with s._state, s._cache_lock:
        grabbed.set()
        release.wait(60)

grabber = threading.Thread(target=grab)
grabber.start()
assert grabbed.wait(30)
pid = os.fork()
if pid == 0:
    code = 1
    try:
        t0 = time.monotonic()
        s.lock_timeout = 2.0
        assert s.resolve("main") == a
        s.commit(b)
        s.update_ref("main", b, expected=a, author="child", message="m")
        s.close()
        assert s._root_fd == -1, "the counter of running operations was inherited"
        code = 0 if time.monotonic() - t0 < 6.0 else 2
    finally:
        os._exit(code)
deadline = time.monotonic() + 30
while True:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        break
    if time.monotonic() > deadline:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("child hung")
        sys.exit(1)
    time.sleep(0.01)
release.set()
go.set()
reader.join()
grabber.join()
os.open = real_open
assert s.branches()["main"] == b
print("ok" if os.waitstatus_to_exitcode(status) == 0 else f"child exit {status}")
"""


SCRIPTS = {
    "registered_twice": FORK_HOOK_REGISTERED_TWICE,
    "releasing_the_lock": FORK_WHILE_RELEASING_THE_LOCK,
    "inside_rootfd": FORK_WHILE_INSIDE_ROOTFD,
}


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_fork_while_another_thread_holds_a_store_lock(tmp_path: Path, script: str) -> None:
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    b = make_commit(s, (a,))
    s.close()
    code = SCRIPTS[script]
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "proj"), a, b],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.stdout.strip() == "ok", (out.stdout, out.stderr)


@pytest.mark.parametrize(
    "shape",
    [
        [0, 2**63],
        [0, 2**64],
        [0, 2**62, 2**62],  # the product overflows although no element exists
        [0, 2**61, 4],  # elements times bytes per element overflows
        [2**63 - 1, 0, 2],
    ],
)
def test_tensor_blob_with_an_absurd_shape_is_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: list[int]
) -> None:
    import json

    s = new_store(tmp_path)
    oid = s.put_tensor(torch.zeros(0))
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    header = json.dumps(
        {
            "__metadata__": _io.ST_METADATA,
            "tensor": {"dtype": "F32", "shape": shape, "data_offsets": [0, 0]},
        },
        separators=(",", ":"),
    ).encode()
    p.chmod(0o644)
    p.write_bytes(len(header).to_bytes(8, "little") + header)

    def no_torch(*a: Any, **k: Any) -> Any:
        raise AssertionError("a torch call before the shape was checked")

    monkeypatch.setattr(repo_mod.torch, "empty", no_torch)
    with pytest.raises(StoreCorruptError, match="shape"):
        s.get_tensor(oid, verify=False)


def test_tensor_blob_with_an_unknown_dtype_is_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    s = new_store(tmp_path)
    oid = s.put_tensor(torch.zeros(0))
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    p.chmod(0o644)
    for dtype in ("F99", "float32", ""):
        header = json.dumps(
            {
                "__metadata__": _io.ST_METADATA,
                "tensor": {"dtype": dtype, "shape": [0], "data_offsets": [0, 0]},
            },
            separators=(",", ":"),
        ).encode()
        p.write_bytes(len(header).to_bytes(8, "little") + header)
        with monkeypatch.context() as mp:
            mp.setattr(repo_mod.torch, "empty", lambda *a, **k: pytest.fail("torch called"))
            with pytest.raises(StoreCorruptError, match="dtype"):
                s.get_tensor(oid, verify=False)


def _swap_at_nth_open(
    tmp_path: Path,
    rel: str,
    nth: int,
    prepare: Callable[[Store], Any],
    op: Callable[[Store, Any], Any],
    unchanged: Callable[[Store, Any], None],
) -> None:
    """Swap ``.arah/rel`` for a symlink to an outside copy just before the ``nth`` open of
    that directory (by name, in its parent) during ``op``: earlier opens of it have
    succeeded, so only the open site reached at the ``nth`` one guards this swap. ``op``
    must refuse with StoreCorruptError naming the symlink, leave the outside copy as it was
    and the real store unchanged (``unchanged``)."""
    import shutil

    project = tmp_path / "proj"
    project.mkdir()
    s = Store.init(project)
    ctx = prepare(s)
    target = s.root / rel
    aside = target.with_name(target.name + "-real")
    outside = tmp_path / "outside"
    shutil.copytree(target, outside)
    before = _files(outside)
    pst = os.lstat(target.parent)
    parent = (pst.st_dev, pst.st_ino)
    fresh = Store.open(project)
    seen = [0]
    real_open = os.open

    def hooked(path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if path == target.name and dir_fd is not None:
            st = os.fstat(dir_fd)
            if (st.st_dev, st.st_ino) == parent:
                seen[0] += 1
                if seen[0] == nth:
                    target.rename(aside)
                    target.symlink_to(outside)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "open", hooked)
        with pytest.raises(StoreCorruptError, match="symlink"):
            op(fresh, ctx)
    # the swap happened (a failed update may open it again to check the ref did not move)
    assert seen[0] >= nth, f"{rel} was opened {seen[0]} times, expected {nth}"
    _restore_dir(target, aside)
    assert _files(outside) == before, "the outside copy was written"
    unchanged(Store.open(project), ctx)


def test_swap_at_a_later_open_refs(tmp_path: Path) -> None:
    # update_ref opens refs/heads/team to compare, then again to write the ref.
    def unchanged(s: Store, c: Any) -> None:
        assert s.branches()["team/x"] == c["a"]
        assert len(s.reflog("team/x")) == 1  # the appended line was taken back

    _swap_at_nth_open(
        tmp_path,
        "refs/heads/team",
        2,
        _team,
        lambda s, c: s.update_ref("team/x", c["c"], expected=c["a"], author="a", message="m"),
        unchanged,
    )


def test_swap_at_a_later_open_logs(tmp_path: Path) -> None:
    # create_branch opens logs/refs/heads/team to clear leftovers, then to append the line.
    def unchanged(s: Store, c: Any) -> None:
        assert "team/y" not in s.branches()
        assert not (_log_dir(s) / "team" / "y").exists()
        assert len(s.reflog("team/x")) == 1

    _swap_at_nth_open(
        tmp_path,
        "logs/refs/heads/team",
        2,
        _team,
        lambda s, c: s.create_branch("team/y", c["a"], author="a"),
        unchanged,
    )


def test_swap_at_a_later_open_json_objects(tmp_path: Path) -> None:
    # put_json opens objects/json to look for the object, to clear its slot, then to write.
    new = Changes({"w": _change()})
    _swap_at_nth_open(
        tmp_path,
        "objects/json",
        3,
        _object,
        lambda s, c: s.put_json(new),
        lambda s, c: _expect(not s.has_json(new.oid), new.oid),
    )


def test_swap_at_a_later_open_tensor_objects(tmp_path: Path) -> None:
    # put_tensor opens objects/tensor to check its slot, then to write.
    t = torch.arange(11.0)
    oid = arah.digest(t)
    _swap_at_nth_open(
        tmp_path,
        "objects/tensor",
        2,
        _object,
        lambda s, c: s.put_tensor(t),
        lambda s, c: _expect(not s.has_tensor(oid), oid),
    )


def test_swap_at_a_later_open_tmp(tmp_path: Path) -> None:
    # put_tensor opens tmp after objects/tensor (its slot): a later open of the operation.
    t = torch.arange(13.0)
    oid = arah.digest(t)
    _swap_at_nth_open(
        tmp_path,
        "tmp",
        1,
        _object,
        lambda s, c: s.put_tensor(t),
        lambda s, c: _expect(not s.has_tensor(oid), oid),
    )


# --------------------------------------------------------------------------- fix round 5


def test_interrupt_while_writing_the_first_reflog_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    real_write = os.write

    def half_then_interrupt(fd: int, data: Any) -> int:
        monkeypatch.setattr(os, "write", interrupt)
        return real_write(fd, bytes(data[: max(1, len(data) // 2)]))

    def interrupt(fd: int, data: Any) -> int:
        raise KeyboardInterrupt

    for name in ("n", "team/n"):
        monkeypatch.setattr(os, "write", half_then_interrupt)
        with pytest.raises(KeyboardInterrupt):  # re-raised, never swallowed
            s.create_branch(name, c, author="a")
        monkeypatch.undo()
        assert name not in s.branches()
        assert not (_log_dir(s) / name).exists()  # nothing at the reflog's final name
        assert s.create_branch(name, c, author="a") == c  # the retry is never blocked
        assert [e.old for e in s.reflog(name)] == [None]


def test_interrupt_while_appending_a_reflog_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = new_store(tmp_path)
    _a, b = chain(s, 2)
    c = make_commit(s, (b,))
    log = _log_dir(s) / "main"
    before = log.read_bytes()
    real_write = os.write

    def half_then_interrupt(fd: int, data: Any) -> int:
        monkeypatch.setattr(os, "write", interrupt)
        return real_write(fd, bytes(data[: len(data) // 2]))

    def interrupt(fd: int, data: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "write", half_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        s.update_ref("main", c, expected=b, author="a", message="m")
    monkeypatch.undo()
    assert log.read_bytes() == before  # the half line was taken back
    assert s.branches()["main"] == b
    s.update_ref("main", c, expected=b, author="a", message="m")
    assert len(s.reflog("main")) == 3


CRASH_SWEEP = r"""
import os, re, signal, sys, warnings
warnings.simplefilter("ignore", DeprecationWarning)
from arah.store import repo
from arah.store.repo import Store

d, c = sys.argv[1:3]
root = os.path.join(d, ".arah")
log = os.path.join(root, "logs", "refs", "heads", "n", "b")
TMP = re.compile(r"[^/]{1,16}-[0-9a-f]{16}")  # fsck's stray tmp/<name>-<16 hex>
STEPS = ("open", "write", "fsync", "rename", "replace", "mkdir", "unlink", "ftruncate")

def check_log():
    # Absent, or whole valid lines: never empty, torn or NUL-filled at its final name.
    if not os.path.lexists(log):
        return
    data = open(log, "rb").read()
    assert data.endswith(b"\n"), data
    lines = data[:-1].split(b"\n")
    assert lines and all(repo._reflog_line_ok(x) for x in lines), data

k = 0
while True:
    k += 1
    pid = os.fork()
    if pid == 0:
        calls = [0]
        def wrap(name):
            real = getattr(os, name)
            def f(*a, **kw):
                calls[0] += 1
                if calls[0] == k:
                    os.kill(os.getpid(), signal.SIGKILL)  # die before this step
                return real(*a, **kw)
            return f
        s = Store.open(d)
        for name in STEPS:
            setattr(os, name, wrap(name))
        s.create_branch("n/b", c, author="a")
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    finished = os.waitstatus_to_exitcode(status) == 0
    assert finished or os.waitstatus_to_exitcode(status) == -signal.SIGKILL, status
    check_log()
    for name in os.listdir(os.path.join(root, "tmp")):
        assert TMP.fullmatch(name), name  # only names fsck's tmp rule removes
        os.unlink(os.path.join(root, "tmp", name))
    s = Store.open(d)
    if "n/b" not in s.branches():
        s.create_branch("n/b", c, author="a")  # the retry always succeeds
    check_log()
    assert [e.old for e in s.reflog("n/b")] == [None]
    s.delete_branch("n/b", expected=c, author="a")
    s.close()
    if finished:
        break
print(f"ok {k}")
"""


def test_crash_at_any_step_of_a_branch_creation(tmp_path: Path) -> None:
    s = new_store(tmp_path)
    (c,) = chain(s, 1)
    s.close()
    out = subprocess.run(
        [sys.executable, "-c", CRASH_SWEEP, str(tmp_path / "proj"), c],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.stdout.startswith("ok "), (out.stdout, out.stderr)
    assert int(out.stdout.split()[1]) > 10  # every step of the creation was a crash point


def test_read_blob_deeply_nested_json_raises_store_corrupt(tmp_path: Path) -> None:
    """A deeply nested JSON safetensors header under ST_MAX_HEADER_BYTES raises
    StoreCorruptError rather than raw RecursionError."""
    import struct

    from arah.store.fsck import fsck

    s = new_store(tmp_path)
    oid = s.put_tensor(torch.arange(4.0))
    p = s.root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"
    nested = (b"[" * 20_000) + (b"]" * 20_000)
    p.chmod(0o644)
    p.write_bytes(struct.pack("<Q", len(nested)) + nested)
    with pytest.raises(StoreCorruptError, match="not JSON"):
        s.get_tensor(oid)
    report = fsck(s)
    assert not report.ok
    assert any(issue.code == "fsck.blob_corrupt" for issue in report.errors)


def test_update_ref_undo_reread_oserror_rolls_back_reflog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError when undo() re-reads the ref does not mask the original error and still
    rolls back the reflog line."""
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    b = make_commit(s, (a,))
    log = s.root / "logs" / "refs" / "heads" / "main"
    before = log.read_bytes()

    real_read_ref = Store._read_ref
    fail_reread = [False]

    def flaky_read_ref(self: Store, branch: str) -> str | None:
        if fail_reread[0]:
            raise OSError("transient EIO on ref re-read")
        return real_read_ref(self, branch)

    def boom_replace(dfd: int, name: str, data: bytes) -> None:
        fail_reread[0] = True
        raise OSError("disk full on ref replace")

    monkeypatch.setattr(Store, "_read_ref", flaky_read_ref)
    monkeypatch.setattr(repo_mod, "_replace_at", boom_replace)
    with pytest.raises(StoreError) as ei:
        s.update_ref("main", b, expected=a, author="a", message="m")
    monkeypatch.undo()
    assert ei.value.code == "store.io"
    assert not any("cleanup" in n for n in getattr(ei.value, "__notes__", ()))
    assert s.branches()["main"] == a
    assert log.read_bytes() == before


def test_create_log_fsyncs_parent_and_tmp_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_create_log fsyncs both the destination reflog directory and tmp/ after rename."""
    s = new_store(tmp_path)
    (a,) = chain(s, 1)
    fsynced: list[int] = []
    real_fsync = repo_mod._fsync_dir
    real_rename = repo_mod.os.rename
    events: list[str] = []

    def spy_rename(*args: Any, **kwargs: Any) -> None:
        events.append("rename")
        real_rename(*args, **kwargs)

    def spy_fsync(fd: int) -> None:
        events.append("fsync_dir")
        fsynced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(repo_mod.os, "rename", spy_rename)
    monkeypatch.setattr(repo_mod, "_fsync_dir", spy_fsync)
    s.create_branch("fresh-branch", a, author="a")
    monkeypatch.undo()
    assert "rename" in events
    rename_idx = events.index("rename")
    # After rename in _create_log, at least two dir fsyncs occur (log dir + tmp dir), plus ref dir.
    assert events[rename_idx + 1 : rename_idx + 3] == ["fsync_dir", "fsync_dir"]
    assert len(set(fsynced[-3:])) >= 2
