"""Tests for store-backed exposure log (arah-exposure-v1, refs/arah/exposure, fsck, meter)."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import (
    ArahError,
    RoleError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
)
from arah.meter import (
    Canonicalizer,
    DatasetRef,
    ExposureLedger,
    item_digest,
    items_digest,
)
from arah.store import (
    EMPTY_TREE_OID,
    EXPOSURE_FORMAT,
    ExposureObject,
    Store,
    TreeObject,
    fsck,
    parse_object,
)
from arah.store.objects import FORMAT_MAX_BYTES, UNSUPPORTED_FORMAT

H1 = "1" * 64
H2 = "2" * 64
ZERO = "0" * 64


@dataclass(frozen=True)
class _DonorExp:
    exposed: str = "unknown"
    training_cutoff: str | None = None
    claimed_sources: tuple[str, ...] = ()
    evidence: str | None = None


_BEST = _DonorExp(exposed="claimed-none", training_cutoff="2025-01-01", evidence="model card")
_LATE = "2026-06-01"


def _new_store(tmp_path: Path, name: str = "proj") -> Store:
    proj = tmp_path / name
    proj.mkdir(parents=True, exist_ok=True)
    return Store.init(proj)


def _items(*texts: str) -> list[str]:
    return [item_digest(t.encode("utf-8")) for t in texts]


def _json_path(store: Store, oid: str) -> Path:
    return store.root / "objects" / "json" / oid[:2] / oid[2:]


def _forge_json(store: Store, doc: dict[str, Any]) -> str:
    data = canonical_dumps(doc).encode("utf-8")
    oid = hashlib.sha256(data).hexdigest()
    p = _json_path(store, oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return oid


def _canon_upper(content: bytes) -> bytes:
    """Module-level canonicalizer for store round-trip tests."""
    return content.strip().upper()


def _spawn_worker(project_dir: str, worker_id: int, n_queries: int) -> None:
    """Top-level multiprocessing spawn worker recording exposures to the shared Store."""
    ids = [item_digest(f"item-{k}".encode()) for k in range(4)]
    sel = DatasetRef.of("sel", "selection", ids)
    with Store.open(project_dir) as store:
        for step in range(n_queries):
            led = ExposureLedger.load(store)
            led.query(sel, f"w{worker_id}-s{step}", 4)
            led.save(store, author=f"worker-{worker_id}", message=f"step {step}")


# --------------------------------------------------------------------------- ExposureObject


def test_exposure_object_roundtrip_immutability_and_parse_object() -> None:
    ids = sorted(_items("a", "b"))
    id_digest = items_digest(ids)
    entries: list[dict[str, Any]] = [
        {"op": "items", "digest": id_digest, "items": ids},
        {
            "op": "register",
            "ref": {
                "name": "sel",
                "role": "selection",
                "items_digest": id_digest,
                "n": 2,
                "groups_digest": None,
            },
        },
        {
            "op": "query",
            "decision": "pick-1",
            "kind": "selection",
            "panel": "sel",
            "items": "all",
            "unseal": None,
            "candidates": 4,
        },
    ]
    obj = ExposureObject(parent=None, entries=entries)
    assert obj.format if hasattr(obj, "format") else obj.FORMAT == EXPOSURE_FORMAT
    assert obj.parent is None
    assert obj.canonicalize is None
    assert obj.oid == canonical_digest(obj.to_json())

    # Immutability: mutating returned copies never changes obj or oid.
    e_copy = obj.entries
    e_copy[0]["items"].append(H1)
    assert obj.entries[0]["items"] == ids
    assert obj.oid == canonical_digest(obj.to_json())

    parsed = parse_object(obj.to_bytes(), obj.oid)
    assert isinstance(parsed, ExposureObject)
    assert parsed == obj
    assert ExposureObject.from_json(obj.to_json()) == obj

    # Child with canonicalize spec
    child = ExposureObject(
        parent=obj.oid,
        entries=[
            {
                "op": "label",
                "panel": "ev",
                "label": "fresh-to-author",
                "role": "evaluation",
                "ledger_digest": H1,
                "queries_total": 1,
                "exposed_items": 0,
                "provenance": "loaded",
                "anchored": False,
                "anchor": None,
                "latest": None,
                "note": None,
            }
        ],
        canonicalize={"name": "mod.fn", "digest": H2},
    )
    assert parse_object(child.to_bytes(), child.oid) == child


def test_exposure_object_unsupported_format_version() -> None:
    v2_doc = {
        "format": "arah-exposure-v2",
        "parent": None,
        "canonicalize": None,
        "entries": [],
    }
    raw = canonical_dumps(v2_doc).encode("utf-8")
    oid = hashlib.sha256(raw).hexdigest()
    with pytest.raises(StoreError) as ei:
        parse_object(raw, oid)
    assert ei.value.code == UNSUPPORTED_FORMAT
    assert not isinstance(ei.value, StoreCorruptError)

    with pytest.raises(StoreError) as ei2:
        ExposureObject.from_json(v2_doc)
    assert ei2.value.code == UNSUPPORTED_FORMAT


def test_exposure_object_strict_validation_rejects_bad_inputs() -> None:
    ids = sorted(_items("x"))
    id_digest = items_digest(ids)
    base_label = {
        "op": "label",
        "panel": "ev",
        "label": "fresh-to-author",
        "role": "evaluation",
        "ledger_digest": H1,
        "queries_total": 0,
        "exposed_items": 0,
        "provenance": "loaded",
        "anchored": False,
        "anchor": None,
        "latest": None,
        "note": None,
    }
    bad_docs: list[dict[str, Any]] = [
        # Extra top-level key
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [],
            "extra": 1,
        },
        # Bad parent digest
        {"format": EXPOSURE_FORMAT, "parent": "not-hex", "canonicalize": None, "entries": []},
        # Bad canonicalize extra key / lone surrogate
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": {"name": "a", "digest": H1, "extra": 1},
            "entries": [],
        },
        # Unknown op
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{"op": "delete"}],
        },
        # Mismatched items digest
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{"op": "items", "digest": H1, "items": ids}],
        },
        # Unsorted / duplicate items
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{"op": "items", "digest": id_digest, "items": [ids[0], ids[0]]}],
        },
        # Bool for int in register.ref.n
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [
                {
                    "op": "register",
                    "ref": {
                        "name": "p",
                        "role": "selection",
                        "items_digest": id_digest,
                        "n": True,
                        "groups_digest": None,
                    },
                }
            ],
        },
        # Float / non-finite number in candidates
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [
                {
                    "op": "query",
                    "decision": "d",
                    "kind": "selection",
                    "panel": "p",
                    "items": "all",
                    "unseal": None,
                    "candidates": float("nan"),
                }
            ],
        },
        # Empty / bad label
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "label": ""}],
        },
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "label": "super-secret"}],
        },
        # held-out without anchor
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "label": "held-out", "anchored": False}],
        },
        # exposed_items != 0
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "exposed_items": 1}],
        },
        # non-sealed role in label
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "role": "selection"}],
        },
        # Extra key in entry
        {
            "format": EXPOSURE_FORMAT,
            "parent": None,
            "canonicalize": None,
            "entries": [{**base_label, "extra": "nope"}],
        },
    ]
    for bad in bad_docs:
        with pytest.raises(StoreCorruptError):
            ExposureObject.from_json(bad)

    # Lone surrogate rejected on construction and from_json
    with pytest.raises(StoreError):
        ExposureObject(
            parent=None,
            entries=[
                {
                    "op": "query",
                    "decision": "bad\ud800surrogate",
                    "kind": "selection",
                    "panel": "p",
                    "items": "all",
                    "unseal": None,
                    "candidates": None,
                }
            ],
        )

    # Size bound enforced
    assert FORMAT_MAX_BYTES[EXPOSURE_FORMAT] <= 64 * 1024 * 1024


# --------------------------------------------------------------------------- Store CAS API


def test_store_exposure_ref_cas_and_reflog(tmp_path: Path) -> None:
    with _new_store(tmp_path) as store:
        assert store.exposure_head() is None
        assert store.exposure_reflog() == []

        root = ExposureObject(parent=None, entries=[])
        root_oid = store.put_exposure(root)
        assert store.exposure(root_oid) == root

        # Disconnected parent chain raises store.invalid
        with pytest.raises(StoreError) as ei_bad_chain:
            store.update_exposure_ref(H1, root_oid, author="alice", message="bad")
        assert ei_bad_chain.value.code == "store.invalid"

        # Valid chain whose expected_old does not match unborn ref raises StoreConflictError
        pre_child = ExposureObject(parent=root_oid, entries=[])
        pre_child_oid = store.put_exposure(pre_child)
        with pytest.raises(StoreConflictError) as ei_unborn:
            store.update_exposure_ref(root_oid, pre_child_oid, author="alice", message="unborn")
        assert ei_unborn.value.code == "store.conflict"

        # Valid initial update
        store.update_exposure_ref(None, root_oid, author="alice", message="init exposure")
        assert store.exposure_head() == root_oid

        # Duplicate create with expected_old=None raises StoreConflictError
        with pytest.raises(StoreConflictError) as ei_dup:
            store.update_exposure_ref(None, root_oid, author="bob", message="race")
        assert ei_dup.value.code == "store.conflict"

        # Append child batch
        ids = sorted(_items("a"))
        child = ExposureObject(
            parent=root_oid,
            entries=[{"op": "items", "digest": items_digest(ids), "items": ids}],
        )
        child_oid = store.put_exposure(child)
        store.update_exposure_ref(root_oid, child_oid, author="bob", message="batch 1")
        assert store.exposure_head() == child_oid

        # Stale CAS update raises StoreConflictError
        stale_child = ExposureObject(
            parent=root_oid,
            entries=[
                {
                    "op": "repair",
                    "dropped_bytes": 0,
                    "dropped_digest": hashlib.sha256(b"").hexdigest(),
                }
            ],
        )
        stale_oid = store.put_exposure(stale_child)
        with pytest.raises(StoreConflictError) as ei_stale:
            store.update_exposure_ref(root_oid, stale_oid, author="carol", message="stale")
        assert ei_stale.value.code == "store.conflict"

        # Wrong object type rejected
        tree_oid = store.put_json(TreeObject({}))
        assert tree_oid == EMPTY_TREE_OID
        with pytest.raises(StoreError) as ei_wt:
            store.update_exposure_ref(child_oid, tree_oid, author="alice", message="wrong")
        assert ei_wt.value.code == "store.wrong_type"

        # Missing parent rejected
        orphan = ExposureObject(parent=H1, entries=[])
        orphan_oid = store.put_exposure(orphan)
        with pytest.raises(StoreError) as ei_nf:
            store.update_exposure_ref(None, orphan_oid, author="alice", message="missing")
        assert ei_nf.value.code == "store.not_found"

        # Disconnected root when expected_old is set rejected
        disconnected = ExposureObject(parent=None, entries=[])
        with pytest.raises(StoreError) as ei_disc:
            store.update_exposure_ref(child_oid, disconnected.oid, author="alice", message="rewind")
        assert ei_disc.value.code == "store.invalid"

        # Reflog recorded both valid transitions
        rl = store.exposure_reflog()
        assert len(rl) == 2
        assert (rl[0].old, rl[0].new, rl[0].author) == (root_oid, child_oid, "bob")
        assert (rl[1].old, rl[1].new, rl[1].author) == (None, root_oid, "alice")

        assert fsck(store).ok


# --------------------------------------------------------------------------- Required tests


def test_exposure_survives_process_restart(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    ids_sel = _items("s1", "s2", "s3")
    ids_ev = _items("e1", "e2")
    sel = DatasetRef.of("sel", "selection", ids_sel)
    ev = DatasetRef.of("ev", "evaluation", ids_ev)

    with Store.init(proj) as store:
        seed = ExposureLedger()
        seed.register(ev, ids_ev)
        seed.register(sel, ids_sel)
        anchor = seed.save(store, author="alice", message="register panels")
        tip_after_seed = store.exposure_head()
        assert tip_after_seed is not None

        # No-op save does not write a new object or advance the ref
        assert seed.save(store) == anchor
        assert store.exposure_head() == tip_after_seed
        assert len(store.exposure_reflog()) == 1

        # Load with anchor, record queries and held-out label, save delta
        led = ExposureLedger.load(store, digest=anchor)
        assert led.provenance == "loaded"
        lab = led.label(ev, _BEST, earliest_item_date=_LATE)
        assert lab.label == "held-out"
        led.query(sel, "pick-format", 3, candidates=6)
        led.query(sel, "tune-rank", 2, items=ids_sel[:2], kind="tuning", candidates=3)
        latest = led.save(store, author="alice", message="label and queries")

        tip_after_delta = store.exposure_head()
        assert tip_after_delta is not None
        assert tip_after_delta != tip_after_seed
        delta_obj = store.exposure(tip_after_delta)
        assert delta_obj.parent == tip_after_seed
        # Delta batch only contains new entries (not re-emitting sel/ev registers!)
        ops = [e["op"] for e in delta_obj.entries]
        assert "register" not in ops
        assert ops.count("label") == 1
        assert ops.count("query") == 2

    # Verify in a completely fresh subprocess (process restart)
    script = f"""
from arah.meter import DatasetRef, ExposureLedger, item_digest
from arah.store import Store

ids_sel = [item_digest(t.encode("utf-8")) for t in ("s1", "s2", "s3")]
ids_ev = [item_digest(t.encode("utf-8")) for t in ("e1", "e2")]
sel = DatasetRef.of("sel", "selection", ids_sel)
ev = DatasetRef.of("ev", "evaluation", ids_ev)

with Store.open({str(proj)!r}) as store:
    led = ExposureLedger.load(store, digest={anchor!r}, latest={latest!r})
    assert led.provenance == "loaded"
    assert led.head == {latest!r}
    assert led.counts(sel) == {{"pick-format": 1, "tune-rank": 1}}
    exp = led.exposure(sel)
    assert exp.exposed_items == 3
    assert exp.queries == 2
    assert exp.max_item_queries == 2
    assert exp.selection_k == 9
    assert exp.selection_k_complete is True
    labs = led.labels(ev)
    assert len(labs) == 1
    assert labs[0].label == "held-out"
    assert labs[0].anchored is True
    assert labs[0].retracted is False
    assert store.fsck().ok
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_concurrent_writers_serialise(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    ids = _items(*(f"item-{k}" for k in range(4)))
    sel = DatasetRef.of("sel", "selection", ids)
    with Store.init(proj) as store:
        seed = ExposureLedger()
        seed.register(sel, ids)
        seed.save(store, author="init", message="seed")

    n_workers = 4
    n_queries = 8
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_spawn_worker, args=(str(proj), wid, n_queries))
        for wid in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0

    with Store.open(proj) as store:
        led = ExposureLedger.load(store)
        expected_decisions = {
            f"w{wid}-s{step}": 1 for wid in range(n_workers) for step in range(n_queries)
        }
        assert led.counts(sel) == expected_decisions
        assert len(led.queries) == n_workers * n_queries
        assert led.exposure(sel).max_item_queries == n_workers * n_queries

        # Verify strict linear parent chain from refs/arah/exposure to root None
        seen: set[str] = set()
        cur = store.exposure_head()
        chain_len = 0
        while cur is not None:
            assert cur not in seen
            seen.add(cur)
            obj = store.exposure(cur)
            chain_len += 1
            cur = obj.parent
        # 1 seed batch + n_workers * n_queries delta batches
        assert chain_len == 1 + n_workers * n_queries

        rep = fsck(store)
        assert rep.ok, rep.summary()
        assert rep.errors == ()
        assert rep.warnings == ()


def test_label_retracted_after_later_query_across_sessions(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    ids_ev = _items("eval-1", "eval-2")
    ev = DatasetRef.of("ev", "evaluation", ids_ev)

    # Session 1: register panel, anchor, issue held-out and fresh-to-author labels, save
    with Store.init(proj) as store1:
        seed = ExposureLedger()
        seed.register(ev, ids_ev)
        anchor = seed.save(store1, author="s1", message="register eval")

        s1 = ExposureLedger.load(store1, digest=anchor)
        lab_ho = s1.label(ev, _BEST, earliest_item_date=_LATE)
        lab_fresh = s1.label(ev)
        assert (lab_ho.label, lab_ho.retracted) == ("held-out", False)
        assert (lab_fresh.label, lab_fresh.retracted) == ("fresh-to-author", False)
        s1.save(store1, author="s1", message="issue labels")

    # Session 2: fresh store handle loads from store, queries item with unseal, saves
    with Store.open(proj) as store2:
        s2 = ExposureLedger.load(store2)
        assert all(not lab.retracted for lab in s2.labels(ev))
        with pytest.raises(RoleError) as ei_sealed:
            s2.query(ev, "sneaky", 1, items=ids_ev[:1])
        assert ei_sealed.value.code == "role.sealed"

        s2.query(ev, "post-hoc-check", 1, items=ids_ev[:1], unseal="error analysis")
        s2.save(store2, author="s2", message="unsealed query")

    # Session 3: fresh store handle loads from store and sees both labels retracted cleanly
    with Store.open(proj) as store3:
        s3 = ExposureLedger.load(store3)
        labs = s3.labels(ev)
        assert len(labs) == 2
        assert [lab.label for lab in labs] == ["held-out", "fresh-to-author"]
        for lab in labs:
            assert lab.retracted is True
            assert lab.retracted_by == ("post-hoc-check",)
        # Re-labeling now refused as exposed
        with pytest.raises(RoleError) as ei_exp:
            s3.label(ev, _BEST, earliest_item_date=_LATE)
        assert ei_exp.value.code == "role.exposed"
        assert store3.fsck().ok


def test_fsck_validates_exposure_ref_chain_and_catches_corruption(tmp_path: Path) -> None:
    # 0. Existing store without refs/arah/ still passes fsck().ok
    with _new_store(tmp_path, "no_exp") as s0:
        r0 = fsck(s0)
        assert r0.ok
        assert r0.errors == ()
        assert r0.warnings == ()

    # 1. Valid multi-batch chain passes fsck().ok and marks all ExposureObjects reachable
    with _new_store(tmp_path, "valid") as s1:
        ids = _items("a", "b")
        sel = DatasetRef.of("sel", "selection", ids)
        led = ExposureLedger()
        led.register(sel, ids)
        led.save(s1)
        led.query(sel, "d1", 2)
        led.save(s1)
        r1 = fsck(s1)
        assert r1.ok, r1.summary()
        assert r1.errors == ()
        assert r1.warnings == ()
        assert r1.unreachable == ()
        assert r1.counts["exposures"] == 2

    # 2. Tampered exposure object caught (hash mismatch)
    with _new_store(tmp_path, "tampered") as s2:
        ids = _items("a")
        sel = DatasetRef.of("sel", "selection", ids)
        led = ExposureLedger()
        led.register(sel, ids)
        led.save(s2)
        tip = s2.exposure_head()
        assert tip is not None
        p = _json_path(s2, tip)
        p.chmod(0o644)
        raw = bytearray(p.read_bytes())
        raw[-2] ^= 0x01
        p.write_bytes(bytes(raw))
        r2 = fsck(s2)
        assert not r2.ok
        assert any(e.code == "fsck.hash_mismatch" for e in r2.errors)

    # 3. Missing parent in exposure chain caught
    with _new_store(tmp_path, "missing_parent") as s3:
        orphan = ExposureObject(parent=H1, entries=[])
        oid = s3.put_exposure(orphan)
        ref_p = s3.root / "refs" / "arah" / "exposure"
        ref_p.parent.mkdir(parents=True, exist_ok=True)
        ref_p.write_text(f"{oid}\n", encoding="ascii")
        r3 = fsck(s3)
        assert not r3.ok
        assert any(e.code == "fsck.missing_object" for e in r3.errors)
        # ExposureLedger.load also raises StoreCorruptError
        with pytest.raises(StoreCorruptError):
            ExposureLedger.load(s3)

    # 4. Cycle in exposure chain caught by fsck and ExposureLedger.load
    with _new_store(tmp_path, "cycle") as s4:
        a = ExposureObject(parent=None, entries=[])
        a_oid = s4.put_exposure(a)
        b = ExposureObject(parent=a_oid, entries=[])
        b_oid = s4.put_exposure(b)
        s4.update_exposure_ref(None, a_oid)
        s4.update_exposure_ref(a_oid, b_oid)

        # Direct unit test of fsck's _walk_exposure_chain on a synthetic cycle (SHA-256
        # prevents real hash-valid cycles on disk; testing both disk tamper and walker).
        from arah.store.fsck import FsckIssue, _walk_exposure_chain

        cyc_a = ExposureObject(parent=b_oid, entries=[])
        cyc_b = ExposureObject(parent=a_oid, entries=[])
        cyc_errors: list[FsckIssue] = []
        cyc_reached: set[str] = set()
        _walk_exposure_chain(a_oid, {a_oid: cyc_a, b_oid: cyc_b}, set(), cyc_reached, cyc_errors)
        assert any(e.code == "fsck.cycle" for e in cyc_errors)

        # ExposureLedger.load cycle detection via stubbed store.exposure
        orig_exposure = s4.exposure

        def cyclic_exposure(oid: str) -> ExposureObject:
            if oid == a_oid:
                return cyc_a
            if oid == b_oid:
                return cyc_b
            return orig_exposure(oid)

        s4.exposure = cyclic_exposure  # type: ignore[method-assign]
        with pytest.raises(StoreCorruptError, match="cycle"):
            ExposureLedger.load(s4)

    # 5. Bad reflog (corrupt line & tip mismatch) caught by fsck
    with _new_store(tmp_path, "bad_reflog") as s5:
        root = ExposureObject(parent=None, entries=[])
        r_oid = s5.put_exposure(root)
        s5.update_exposure_ref(None, r_oid, author="a", message="m")
        log_p = s5.root / "logs" / "refs" / "arah" / "exposure"
        with log_p.open("ab") as f:
            f.write(b"not-a-valid-reflog-line\n")
            f.write(f"{r_oid} {H2} 1700000000000000000 alice\tbadtip\n".encode())
        r5 = fsck(s5)
        warn_pairs = {(w.code, w.path) for w in r5.warnings}
        assert ("fsck.reflog_corrupt", "logs/refs/arah/exposure") in warn_pairs
        assert ("fsck.reflog_mismatch", "logs/refs/arah/exposure") in warn_pairs

    # 6. Stray file under refs/arah/ caught as fsck.stray error
    with _new_store(tmp_path, "stray") as s6:
        root = ExposureObject(parent=None, entries=[])
        r_oid = s6.put_exposure(root)
        s6.update_exposure_ref(None, r_oid)
        stray_p = s6.root / "refs" / "arah" / "stray_file"
        stray_p.write_text("oops\n", encoding="utf-8")
        r6 = fsck(s6)
        assert not r6.ok
        assert any(e.code == "fsck.stray" and e.path == "refs/arah/stray_file" for e in r6.errors)

    # 7. Symlink at refs/arah/exposure caught as fsck.symlink error
    with _new_store(tmp_path, "symlink") as s7:
        arah_dir = s7.root / "refs" / "arah"
        arah_dir.mkdir(parents=True, exist_ok=True)
        outside = tmp_path / "outside"
        outside.write_text(f"{H1}\n", encoding="ascii")
        (arah_dir / "exposure").symlink_to(outside)
        r7 = fsck(s7)
        assert not r7.ok
        assert any(e.code == "fsck.symlink" and e.path == "refs/arah/exposure" for e in r7.errors)

    # 8. Exposure ref pointing to wrong object type (Commit/Tree) caught
    with _new_store(tmp_path, "wrong_type") as s8:
        t_oid = s8.put_json(TreeObject({}))
        ref_p = s8.root / "refs" / "arah" / "exposure"
        ref_p.parent.mkdir(parents=True, exist_ok=True)
        ref_p.write_text(f"{t_oid}\n", encoding="ascii")
        r8 = fsck(s8)
        assert not r8.ok
        assert any(e.code == "fsck.wrong_type" for e in r8.errors)


def test_meter_json_deep_nesting_no_recursion_error(tmp_path: Path) -> None:
    depth = sys.getrecursionlimit() + 500
    deep_block = b"[" * depth + b"]" * depth

    # 1. Deeply nested JSON block in ExposureLedger.load raises RoleError (never RecursionError)
    path = tmp_path / "deep.jsonl"
    ExposureLedger().save(path)
    header = path.read_bytes()
    path.write_bytes(header + deep_block + b"\n")
    with pytest.raises(RoleError) as ei:
        ExposureLedger.load(path)
    assert isinstance(ei.value, ArahError)
    assert ei.value.code == "role.corrupt"

    # 2. Deeply nested torn last line in ExposureLedger.repair does NOT raise RecursionError
    path2 = tmp_path / "deep_torn.jsonl"
    path2.write_bytes(header + deep_block)  # no trailing newline
    repaired_head = ExposureLedger.repair(path2)
    assert len(repaired_head) == 64
    led = ExposureLedger.load(path2)
    assert len(led.repairs) == 1
    assert led.repairs[0][0] == len(deep_block)


def test_import_arah_remains_off_posix_safe() -> None:
    """import arah (and import arah.meter) must work with fcntl unavailable and never
    eagerly import arah.store."""
    script = """
import sys
sys.modules["fcntl"] = None

import arah
assert "arah.store" not in sys.modules
assert "arah.store.repo" not in sys.modules

import arah.meter as meter
assert "arah.store" not in sys.modules
assert "arah.store.repo" not in sys.modules

# In-memory ExposureLedger works without POSIX fcntl or arah.store
ids = [meter.item_digest(b"a")]
ref = meter.DatasetRef.of("sel", "selection", ids)
led = meter.ExposureLedger()
led.register(ref, ids)
led.query(ref, "d1", 1)
assert led.counts(ref) == {"d1": 1}
assert "arah.store" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"off-POSIX import failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


# --------------------------------------------------------------------------- Additional edge cases


def test_store_ledger_in_process_conflict_rebase_and_monotonicity(tmp_path: Path) -> None:
    with _new_store(tmp_path) as store:
        ids = _items("a", "b")
        ev_ids = _items("e1")
        sel = DatasetRef.of("sel", "selection", ids)
        ev = DatasetRef.of("ev", "evaluation", ev_ids)

        seed = ExposureLedger()
        seed.register(sel, ids)
        seed.register(ev, ev_ids)
        seed.save(store)

        # Two concurrent in-memory handles loaded at the same tip
        w1 = ExposureLedger.load(store)
        w2 = ExposureLedger.load(store)
        w1.query(sel, "d1", 2)
        w1.save(store)

        w2.query(sel, "d2", 2)
        w2.save(store)  # hits StoreConflictError internally, reloads, rebases cleanly

        assert w2.counts(sel) == {"d1": 1, "d2": 1}
        final = ExposureLedger.load(store)
        assert final.counts(sel) == {"d1": 1, "d2": 1}
        assert final.exposure(sel).max_item_queries == 2
        assert fsck(store).ok

        # Concurrent label vs unsealed query exposing the labeled panel refuses stale label
        l1 = ExposureLedger.load(store)
        l2 = ExposureLedger.load(store)
        l1.query(ev, "expose-ev", 1, unseal="audit")
        l1.save(store)

        l2.label(ev)  # issued against stale unexposed tip
        with pytest.raises(RoleError) as ei:
            l2.save(store)
        assert ei.value.code == "role.exposed"
        assert fsck(store).ok


def test_store_ledger_bounded_cas_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _new_store(tmp_path) as store:
        ids = _items("a")
        sel = DatasetRef.of("sel", "selection", ids)
        seed = ExposureLedger()
        seed.register(sel, ids)
        seed.save(store)

        led = ExposureLedger.load(store)
        led.query(sel, "d1", 1)

        calls = 0

        def always_conflict(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            raise StoreConflictError("simulated contention", path="refs/arah/exposure")

        monkeypatch.setattr(store, "update_exposure_ref", always_conflict)
        monkeypatch.setattr("arah.meter._MAX_STORE_CAS_RETRIES", 3)
        with pytest.raises(StoreConflictError):
            led.save(store)
        # 1 initial attempt + 3 retries = 4 total attempts
        assert calls == 4


def test_store_ledger_locked_canonicalizer_and_empty_store(tmp_path: Path) -> None:
    canon = Canonicalizer(_canon_upper)
    with _new_store(tmp_path) as store:
        # Empty store loads cleanly with provenance="loaded"
        empty = ExposureLedger.load(store, canonicalize=canon)
        assert empty.provenance == "loaded"
        assert empty.queries == ()

        # Anchor on empty store refused
        with pytest.raises(RoleError) as ei:
            ExposureLedger.load(store, digest=H1)
        assert ei.value.code == "role.corrupt"

        ids = [empty.item_digest(b" hello ")]
        sel = DatasetRef.of("sel", "selection", ids)
        with ExposureLedger.locked(store, canonicalize=canon) as led:
            led.register(sel, ids)
            led.query(sel, "d1", 1)
            led.save(store)  # re-entrant save inside locked() works
            led.query(sel, "d2", 1)

        # Aborted locked() block does not persist
        def _abort() -> None:
            with ExposureLedger.locked(store, canonicalize=canon) as led2:
                led2.query(sel, "dropped", 1)
                raise RuntimeError("abort")

        with pytest.raises(RuntimeError, match="abort"):
            _abort()

        reloaded = ExposureLedger.load(store, canonicalize=canon)
        assert reloaded.counts(sel) == {"d1": 1, "d2": 1}

        # Wrong canonicalizer refused
        with pytest.raises(RoleError) as ei_c:
            ExposureLedger.load(store, canonicalize=None)
        assert ei_c.value.code == "role.canonicalize"

        assert fsck(store).ok
        assert os.path.isfile(store.root / "refs" / "arah" / "exposure")
        assert os.path.isfile(store.root / "logs" / "refs" / "arah" / "exposure")


def test_exposure_fifo_does_not_hang(tmp_path: Path) -> None:
    with _new_store(tmp_path, "fifo_ref") as s1:
        arah_dir = s1.root / "refs" / "arah"
        arah_dir.mkdir(parents=True, exist_ok=True)
        os.mkfifo(arah_dir / "exposure")
        with pytest.raises(StoreCorruptError):
            s1.exposure_head()
        rep = fsck(s1)
        assert not rep.ok
        assert any(e.code == "fsck.corrupt" and e.path == "refs/arah/exposure" for e in rep.errors)

    with _new_store(tmp_path, "fifo_log") as s2:
        root = ExposureObject(parent=None, entries=[])
        oid = s2.put_exposure(root)
        s2.update_exposure_ref(None, oid)
        log_p = s2.root / "logs" / "refs" / "arah" / "exposure"
        log_p.unlink()
        os.mkfifo(log_p)
        rep2 = fsck(s2)
        assert any(
            w.code == "fsck.reflog_corrupt" and w.path == "logs/refs/arah/exposure"
            for w in rep2.warnings
        )


def test_store_rebase_reissues_label_after_injected_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry after a rebase writes the rebased batch (never the stale one) on the new tip."""
    with _new_store(tmp_path) as store:
        ids = _items("a", "b")
        ev_ids = _items("e1")
        sel = DatasetRef.of("sel", "selection", ids)
        ev = DatasetRef.of("ev", "evaluation", ev_ids)
        seed = ExposureLedger()
        seed.register(sel, ids)
        seed.register(ev, ev_ids)
        seed.save(store)

        w1 = ExposureLedger.load(store)
        w2 = ExposureLedger.load(store)
        w1.query(sel, "d1", 2)
        w1.save(store)
        lab = w2.label(ev)
        assert lab.label == "fresh-to-author"

        real = store.update_exposure_ref
        calls: list[str | None] = []

        def flaky(expected_old: str | None, new_oid: str, **kw: Any) -> None:
            calls.append(expected_old)
            if len(calls) == 1:  # the first (rebased) attempt: pretend someone raced us
                raise StoreConflictError("simulated race", path="refs/arah/exposure")
            real(expected_old, new_oid, **kw)

        monkeypatch.setattr(store, "update_exposure_ref", flaky)
        head = w2.save(store)
        assert len(calls) == 2
        monkeypatch.undo()

        final = ExposureLedger.load(store)
        assert final.head == head == w2.head
        assert final.counts(sel) == {"d1": 1}
        labs = final.labels(ev)
        assert len(labs) == 1
        assert labs[0].label == "fresh-to-author"
        assert labs[0].queries_total == 1  # re-issued after the concurrent query
        assert fsck(store).ok
        # w2 continues from the merged state: a no-op save writes nothing
        tip = store.exposure_head()
        assert w2.save(store) == head
        assert store.exposure_head() == tip


def test_store_save_refuses_rewound_log(tmp_path: Path) -> None:
    with _new_store(tmp_path) as store:
        ids = _items("a")
        sel = DatasetRef.of("sel", "selection", ids)
        seed = ExposureLedger()
        seed.register(sel, ids)
        seed.save(store)
        led = ExposureLedger.load(store)
        led.query(sel, "d1", 1)

        # Replace the log behind the ledger's back with an unrelated root (a rewind)
        other = ExposureObject(parent=None, entries=[])
        oid = store.put_exposure(other)
        (store.root / "refs" / "arah" / "exposure").write_text(f"{oid}\n", encoding="ascii")
        with pytest.raises(StoreConflictError, match="no longer extends"):
            led.save(store)
        assert store.exposure_head() == oid


def test_store_session_ledger_merges_into_existing_log(tmp_path: Path) -> None:
    with _new_store(tmp_path) as store:
        ids = _items("a", "b")
        sel = DatasetRef.of("sel", "selection", ids)
        first = ExposureLedger()
        first.register(sel, ids)
        first.query(sel, "d1", 2)
        first.save(store)

        second = ExposureLedger()  # never synced with this store
        second.register(sel, ids)
        second.query(sel, "d2", 1, items=ids[:1])
        second.save(store)

        final = ExposureLedger.load(store)
        assert final.counts(sel) == {"d1": 1, "d2": 1}
        assert final.head == second.head
        tip = store.exposure_head()
        assert tip is not None
        ops = [e["op"] for e in store.exposure(tip).entries]
        assert "register" not in ops  # the identical panel is not registered twice
        assert fsck(store).ok

        # A different panel under a taken name is a conflict; nothing is saved
        clash = ExposureLedger()
        clash.register(DatasetRef.of("sel", "selection", _items("z")), _items("z"))
        with pytest.raises(RoleError) as ei:
            clash.save(store)
        assert ei.value.code == "role.conflict"
        assert store.exposure_head() == tip


def test_store_accepts_names_the_file_ledger_accepts(tmp_path: Path) -> None:
    long = "d" * 10_000
    with _new_store(tmp_path) as store:
        ids = _items("a")
        sel = DatasetRef.of("p" * 5_000, "selection", ids)
        led = ExposureLedger()
        led.register(sel, ids)
        led.query(sel, long, 1)
        led.save(store)
        led.save(tmp_path / "ledger.jsonl")
        assert ExposureLedger.load(store).counts(sel) == {long: 1}
        assert ExposureLedger.load(tmp_path / "ledger.jsonl").counts(sel) == {long: 1}


def test_update_exposure_ref_checks_canonicalizer_and_clears_orphan_reflog(
    tmp_path: Path,
) -> None:
    with _new_store(tmp_path) as store:
        root = ExposureObject(parent=None, entries=[])
        root_oid = store.put_exposure(root)
        # A reflog a crash left without its ref is removed by the first update
        log_p = store.root / "logs" / "refs" / "arah" / "exposure"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        log_p.write_bytes(f"{ZERO} {root_oid} 1 a\tm\n".encode())
        store.update_exposure_ref(None, root_oid, author="a", message="init")
        assert [e.message for e in store.exposure_reflog()] == ["init"]

        changed = ExposureObject(
            parent=root_oid, entries=[], canonicalize={"name": "m.f", "digest": H1}
        )
        with pytest.raises(StoreError) as ei:
            store.update_exposure_ref(root_oid, store.put_exposure(changed))
        assert ei.value.code == "store.invalid"
        assert store.exposure_head() == root_oid
        assert fsck(store).ok


def _json_object_files(store: Store) -> list[Path]:
    root = store.root / "objects" / "json"
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file()]


def test_store_multi_store_save_preserves_bases_and_counts(tmp_path: Path) -> None:
    """Alternating save(s1)/save(s2) preserves sync bases, exact counts, and label validity."""
    ids = _items("a", "b")
    sel = DatasetRef.of("sel", "selection", ids)
    ev_ids = _items("e1")
    ev = DatasetRef.of("ev", "evaluation", ev_ids)

    # PoC 1: repeated alternating saves across two stores never duplicate queries or objects
    with _new_store(tmp_path, "s1") as s1, _new_store(tmp_path, "s2") as s2:
        led = ExposureLedger()
        led.register(sel, ids)
        led.query(sel, "q1", 2)

        h1 = led.save(s1)
        h2 = led.save(s2)
        h3 = led.save(s1)
        h4 = led.save(s2)
        assert h1 == h2 == h3 == h4 == led.head
        assert led.counts(sel) == {"q1": 1}
        assert ExposureLedger.load(s1).counts(sel) == {"q1": 1}
        assert ExposureLedger.load(s2).counts(sel) == {"q1": 1}
        assert len(_json_object_files(s1)) == 1
        assert len(_json_object_files(s2)) == 1
        assert len(s1.exposure_reflog()) == 1
        assert len(s2.exposure_reflog()) == 1

        # A subsequent delta appends cleanly to both stores without duplicating q1
        led.query(sel, "q2", 2)
        led.save(s1)
        led.save(s2)
        led.save(s1)
        assert ExposureLedger.load(s1).counts(sel) == {"q1": 1, "q2": 1}
        assert ExposureLedger.load(s2).counts(sel) == {"q1": 1, "q2": 1}
        assert len(_json_object_files(s1)) == 2
        assert len(_json_object_files(s2)) == 2
        assert fsck(s1).ok
        assert fsck(s2).ok

    # PoC 2: label followed by unsealed query alternating across two stores has no false exposure
    with _new_store(tmp_path, "s3") as s3, _new_store(tmp_path, "s4") as s4:
        led2 = ExposureLedger()
        led2.register(ev, ev_ids)
        led2.label(ev)
        led2.query(ev, "post_q", 1, unseal="audit")

        led2.save(s3)
        led2.save(s4)
        led2.save(s3)

        for store in (s3, s4):
            loaded = ExposureLedger.load(store)
            assert loaded.counts(ev) == {"post_q": 1}
            labs = loaded.labels(ev)
            assert len(labs) == 1
            assert labs[0].retracted is True
            assert labs[0].retracted_by == ("post_q",)
            assert len(_json_object_files(store)) == 1
            assert fsck(store).ok


def test_store_divergent_rebase_refuses_duplicate_save_to_other_store(tmp_path: Path) -> None:
    """After rebasing onto a diverged store, saving back to a previously synced store (or any
    unrelated non-empty store) is refused instead of duplicating already-persisted events."""
    ids = _items("a")
    sel = DatasetRef.of("sel", "selection", ids)

    with (
        _new_store(tmp_path, "s1") as s1,
        _new_store(tmp_path, "s2") as s2,
        _new_store(tmp_path, "s3") as s3,
    ):
        led = ExposureLedger()
        led.register(sel, ids)
        led.query(sel, "d1", 1)
        led.save(s1)
        led.save(s2)

        # Concurrent writer diverges s2
        w2 = ExposureLedger.load(s2)
        w2.query(sel, "concurrent_s2", 1)
        w2.save(s2)

        # led rebases onto s2; _adopt drops s1's sync base
        led.query(sel, "d2", 1)
        led.save(s2)
        assert ExposureLedger.load(s2).counts(sel) == {"concurrent_s2": 1, "d1": 1, "d2": 1}

        # Saving led back to s1 must refuse rather than replaying d1 a second time
        s1_tip_before = s1.exposure_head()
        with pytest.raises(StoreConflictError, match="already synced"):
            led.save(s1)
        assert s1.exposure_head() == s1_tip_before
        assert ExposureLedger.load(s1).counts(sel) == {"d1": 1}
        assert fsck(s1).ok

        # Saving a ledger already synced with s2 into an unrelated non-empty s3 also refuses
        other = ExposureLedger()
        other.register(sel, ids)
        other.query(sel, "s3_only", 1)
        other.save(s3)
        s3_tip_before = s3.exposure_head()
        with pytest.raises(StoreConflictError, match="already synced"):
            led.save(s3)
        assert s3.exposure_head() == s3_tip_before
        assert ExposureLedger.load(s3).counts(sel) == {"s3_only": 1}
        assert fsck(s3).ok


def test_store_save_and_locked_validate_author_message_upfront(tmp_path: Path) -> None:
    """Invalid author/message fails before writing any object or running the locked() body."""
    ids = _items("a")
    sel = DatasetRef.of("sel", "selection", ids)

    with _new_store(tmp_path) as store:
        led = ExposureLedger()
        led.register(sel, ids)
        led.query(sel, "q1", 1)

        for kwargs in (
            {"author": ""},
            {"message": ""},
            {"author": "a" * 2000},
            {"message": "m" * 5000},
        ):
            with pytest.raises(StoreError) as ei:
                led.save(store, **kwargs)
            assert ei.value.code == "store.invalid"
            assert _json_object_files(store) == []
            assert store.exposure_head() is None

        ran = False
        with (
            pytest.raises(StoreError) as ei_locked_author,
            ExposureLedger.locked(store, author="") as _,
        ):
            ran = True
        assert ei_locked_author.value.code == "store.invalid"
        assert ran is False
        assert _json_object_files(store) == []

        with (
            pytest.raises(StoreError) as ei_locked_msg,
            ExposureLedger.locked(store, message="") as _,
        ):
            ran = True
        assert ei_locked_msg.value.code == "store.invalid"
        assert ran is False
        assert _json_object_files(store) == []

        # Valid save persists 1 object; subsequent no-op save still validates author/message
        led.save(store)
        assert len(_json_object_files(store)) == 1
        with pytest.raises(StoreError) as ei_noop:
            led.save(store, author="")
        assert ei_noop.value.code == "store.invalid"
        assert len(_json_object_files(store)) == 1
        assert fsck(store).ok


def test_repair_rejects_store_and_non_path_inputs(tmp_path: Path) -> None:
    """ExposureLedger.repair refuses Store (role.repair) and non-path inputs (role.invalid)."""

    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"ledger.jsonl"

    with _new_store(tmp_path) as store:
        with pytest.raises(RoleError, match="fsck") as ei_store:
            ExposureLedger.repair(store)  # type: ignore[arg-type]
        assert ei_store.value.code == "role.repair"

    for bad in (123, b"ledger.jsonl", _BytesPath()):
        with pytest.raises(RoleError) as ei_bad:
            ExposureLedger.repair(bad)  # type: ignore[arg-type]
        assert ei_bad.value.code == "role.invalid"


def test_update_exposure_ref_layout_error_names_exposure_reflog(tmp_path: Path) -> None:
    """A stray file blocking logs/refs/arah reports 'exposure reflog', never 'new branch'."""
    with _new_store(tmp_path, "prefix_clash") as s1:
        root_oid = s1.put_exposure(ExposureObject(parent=None, entries=[]))
        clash = s1.root / "logs" / "refs" / "arah"
        clash.write_text("not a reflog\n", encoding="utf-8")
        with pytest.raises(StoreError) as ei1:
            s1.update_exposure_ref(None, root_oid)
        assert ei1.value.code == "store.layout"
        assert "is in the way of the exposure reflog" in str(ei1.value)
        assert "new branch" not in str(ei1.value)

    with _new_store(tmp_path, "tree_clash") as s2:
        root_oid = s2.put_exposure(ExposureObject(parent=None, entries=[]))
        sub = s2.root / "logs" / "refs" / "arah" / "exposure"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "notes.txt").write_text("not a reflog\n", encoding="utf-8")
        with pytest.raises(StoreError) as ei2:
            s2.update_exposure_ref(None, root_oid)
        assert ei2.value.code == "store.layout"
        assert "is in the way of the exposure reflog" in str(ei2.value)
        assert "new branch" not in str(ei2.value)
