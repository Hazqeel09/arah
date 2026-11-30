"""Store object formats: strict JSON, canonical bytes, content ids (a forever contract)."""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import arah
from arah import _io, records, weight
from arah._canonical import canonical_dumps
from arah.claims import exact
from arah.errors import StoreCorruptError, StoreError
from arah.recipe import eye, from_function
from arah.store.objects import (
    CHANGES_FORMAT,
    COMMIT_FORMAT,
    EXTENSIONS_MAX_BYTES,
    GRAD_PRESENT_MAX,
    OBJECT_MAX_BYTES,
    RECORD_FORMAT,
    TREE_FORMAT,
    Changes,
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    TensorChange,
    TreeEntry,
    TreeObject,
    VerifierOutcome,
    build_trees,
    parse_object,
)
from recipe import _funcs

H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64
GENESIS = "0123456789abcdef0123456789abcdef"


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a", claims=[exact("is I")])


def record_json() -> dict[str, Any]:
    return records(Net())["w"].to_json()


def computed_record_json() -> dict[str, Any]:
    class C(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(
                from_function(_funcs.ramp, (3,)),
                why="ramp",
                author="a",
            )

    return records(C())["w"].to_json()


def entry(record: str = H1, **kw: Any) -> TreeEntry:
    fields: dict[str, Any] = {
        "record": record,
        "kind": "parameter",
        "shape": (3, 3),
        "dtype": "float32",
        "aliases": (),
        "requires_grad": True,
    }
    fields.update(kw)
    return TreeEntry(**fields)


def gradient(**kw: Any) -> GradientInfo:
    fields: dict[str, Any] = {
        "label": "unknown",
        "hook_events": 0,
        "grad_present": (),
        "grad_present_total": 0,
        "declared_note": None,
        "tracked": True,
    }
    fields.update(kw)
    return GradientInfo(**fields)


def checks(**kw: Any) -> CheckResults:
    fields: dict[str, Any] = {
        "audit_ok": True,
        "drift_check": "full",
        "verifiers": (VerifierOutcome("structural_claims", "1", "pass", ()),),
        "alarms": (),
        "on_alarm": "record",
    }
    fields.update(kw)
    return CheckResults(**fields)


def commit(**kw: Any) -> Commit:
    fields: dict[str, Any] = {
        "parents": (),
        "tree": H1,
        "model_class": "pkg.mod:Net",
        "why": "first",
        "message": None,
        "author": "a",
        "time_ns": 1_700_000_000_000_000_000,
        "environment": {
            "python": "3.13.0",
            "torch": "2.15.0",
            "numpy": "2.1.0",
            "safetensors": "0.8.0",
            "arah": "0.1.0",
            "platform": "Linux",
            "byteorder": "little",
        },
        "store_genesis": GENESIS,
        "gradient": gradient(),
        "harness": Harness(),
        "checks": checks(),
        "changes": H2,
        "unchecked_allowed": (),
        "extensions": {},
    }
    fields.update(kw)
    return Commit(**fields)


def modified(**kw: Any) -> TensorChange:
    fields: dict[str, Any] = {
        "change": "modified",
        "numel": 9,
        "changed": 1,
        "max_abs_delta": 0.5,
        "old_rms": 1.0,
        "nonfinite_introduced": False,
        "alarm": False,
        "overlays": {"kept": 0, "added": 1, "removed": 0},
    }
    fields.update(kw)
    return TensorChange(**fields)


# --------------------------------------------------------------------------- strategies

_names = st.from_regex(r"[A-Za-z0-9_]{1,8}(\.[A-Za-z0-9_]{1,8}){0,2}", fullmatch=True)
_hex64 = st.text("0123456789abcdef", min_size=64, max_size=64)
_text = (
    st.text(min_size=1, max_size=20)
    .filter(lambda s: s.strip() != "")
    .filter(lambda s: not any(0xD800 <= ord(c) <= 0xDFFF for c in s))
)
_count = st.integers(0, 2**63 - 1)
_mag = st.floats(min_value=0.0, allow_nan=False, allow_infinity=True).filter(
    lambda x: not (x == 0 and np.signbit(x))
)


@st.composite
def _gradients(draw: st.DrawFn) -> GradientInfo:
    label = draw(st.sampled_from(["detected", "declared", "unknown"]))
    note = draw(st.one_of(st.none(), _text))
    if label == "detected":
        present = tuple(sorted(draw(st.sets(_names, max_size=GRAD_PRESENT_MAX))))
        events = draw(_count)
        if not present and events == 0:
            events = 1
        total = len(present)
        if len(present) == GRAD_PRESENT_MAX:
            total = draw(st.integers(len(present), 10**6))
        return GradientInfo(label, events, present, total, note, draw(st.booleans()))
    if label == "declared":
        note = draw(_text)
    return GradientInfo(label, 0, (), 0, note, draw(st.booleans()))


_harness = st.builds(
    Harness,
    st.one_of(st.none(), st.sets(_text, max_size=4).map(lambda s: tuple(sorted(s)))),
    st.one_of(st.none(), _count),
    st.one_of(st.none(), _count),
)

_outcome = st.builds(
    VerifierOutcome,
    _text,
    _text,
    st.sampled_from(["pass", "fail", "skipped"]),
    st.lists(_text, max_size=3).map(tuple),
)


@st.composite
def _checks(draw: st.DrawFn) -> CheckResults:
    outs = draw(st.lists(_outcome, max_size=3, unique_by=lambda o: o.name))
    alarms = tuple(sorted(draw(st.sets(_names, max_size=3))))
    return CheckResults(
        draw(st.booleans()),
        draw(st.sampled_from(["full", "fast"])),
        tuple(outs),
        alarms,
        draw(st.sampled_from(["record", "block"])),
    )


@st.composite
def _tensor_changes(draw: st.DrawFn) -> TensorChange:
    change = draw(st.sampled_from(["added", "modified", "deleted", "record_only"]))
    numel = draw(st.integers(0, 10**9))
    overlays = {k: draw(st.integers(0, 100)) for k in ("kept", "added", "removed")}
    if change == "modified" and numel > 0 and draw(st.booleans()):
        return TensorChange(
            change,
            numel,
            draw(st.integers(1, numel)),
            draw(_mag),
            draw(_mag),
            draw(st.booleans()),
            draw(st.booleans()),
            overlays,
        )
    return TensorChange(change, numel, None, None, None, None, False, overlays)


_json_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**70), 2**70),
    st.floats(allow_nan=False),
    _text,
)
_json = st.recursive(
    _json_leaf,
    lambda c: st.lists(c, max_size=3) | st.dictionaries(_text, c, max_size=3),
    max_leaves=10,
)
_ext_key = st.from_regex(r"[a-z0-9_]{1,6}(\.[a-z0-9_]{1,6}){1,2}", fullmatch=True)


@st.composite
def _commits(draw: st.DrawFn) -> Commit:
    return commit(
        parents=tuple(draw(st.lists(_hex64, max_size=1))),
        tree=draw(_hex64),
        why=draw(_text),
        message=draw(st.one_of(st.none(), _text)),
        author=draw(_text),
        time_ns=draw(_count),
        gradient=draw(_gradients()),
        harness=draw(_harness),
        checks=draw(_checks()),
        changes=draw(_hex64),
        unchecked_allowed=tuple(sorted(draw(st.sets(_names, max_size=3)))),
        extensions=draw(st.dictionaries(_ext_key, _json, max_size=3)),
    )


@st.composite
def _trees(draw: st.DrawFn) -> TreeObject:
    segs = draw(st.sets(st.from_regex(r"[A-Za-z0-9_]{1,6}", fullmatch=True), max_size=4))
    entries: dict[str, str | TreeEntry] = {}
    for s in sorted(segs):
        if draw(st.booleans()):
            entries[s] = draw(_hex64)
        else:
            entries[s] = entry(
                draw(_hex64),
                kind=draw(st.sampled_from(["parameter", "buffer"])),
                shape=tuple(draw(st.lists(st.integers(0, 5), max_size=3))),
                requires_grad=draw(st.booleans()),
            )
    return TreeObject(entries)


def _changes() -> st.SearchStrategy[Changes]:
    return st.dictionaries(_names, _tensor_changes(), max_size=4).map(Changes)


def _records() -> st.SearchStrategy[RecordObject]:
    rec = record_json()
    return st.one_of(
        st.just(RecordObject(rec, None)), st.just(RecordObject(rec, rec["value_digest"]))
    )


# --------------------------------------------------------------------------- round trips


@given(
    st.one_of(_records(), _trees(), _commits(), _changes()),
)
def test_roundtrip_each_object(obj: RecordObject | TreeObject | Commit | Changes) -> None:
    d = obj.to_json()
    again = type(obj).from_json(d)
    assert again == obj
    assert again.oid == obj.oid
    assert again.to_bytes() == obj.to_bytes()
    assert parse_object(obj.to_bytes(), obj.oid) == obj


@given(_gradients(), _harness, _checks(), _tensor_changes(), _outcome)
def test_roundtrip_parts(
    g: GradientInfo, h: Harness, c: CheckResults, t: TensorChange, v: VerifierOutcome
) -> None:
    for obj in (g, h, c, t, v):
        assert type(obj).from_json(obj.to_json()) == obj  # type: ignore[attr-defined]


def test_oid_is_sha256_of_canonical_bytes() -> None:
    for obj in (
        RecordObject(record_json(), None),
        TreeObject({"w": entry()}),
        commit(),
        Changes({"w": modified()}),
    ):
        data = canonical_dumps(obj.to_json()).encode("utf-8")
        assert obj.to_bytes() == data
        assert obj.oid == hashlib.sha256(data).hexdigest()


def test_equal_content_equal_id() -> None:
    a = TreeObject({"b": entry(), "a": H2})
    b = TreeObject({"a": H2, "b": entry()})
    assert a == b
    assert a.oid == b.oid
    assert hash(a) == hash(b)
    c1 = commit(extensions={"x.y": [1, {"b": 2, "a": 1.5}]})
    c2 = commit(extensions={"x.y": [1, {"a": 1.5, "b": 2}]})
    assert c1.oid == c2.oid
    assert commit(extensions={"x.y": 1}).oid != commit(extensions={"x.y": True}).oid
    assert commit(extensions={"x.y": 1}) != commit(extensions={"x.y": True})


GOLDEN = {
    "empty_tree": "b1eecb528fda5708c69cb9ddf6ae2274721f65a5af5b14d80320b3fc38b6aa15",
    "tree": "bb59baaaa97922003de24eda03594fe305f7798cb27d7956b54c76ff98a03cd8",
    "changes": "499a9b72cf72be4fb5276dad64e7926a840931a68478fc48ab743dcc4685bf3d",
    "commit": "16f20a7fed223b45194c0cdc4b21e71afc824565f35d963b1f6d264c9def78aa",
    "record": "dbae9c6d04b2948025e7df32a42aedab02aee18a21cf294ee2d38289ca839ade",
}
"""Ids of small fixtures, pinned: object formats are a forever contract."""


def test_golden_ids() -> None:
    """Pinned ids: a change here breaks every existing store. Bump the format instead."""
    tree = TreeObject({"a": H2, "w": entry()})
    assert tree.to_bytes() == (
        b'{"entries":{"a":{"tree":"' + H2.encode() + b'"},"w":{"tensor":{"aliases":[],'
        b'"dtype":"float32","kind":"parameter","record":"' + H1.encode() + b'",'
        b'"requires_grad":true,"shape":[3,3]}}},"format":"arah-tree-v1"}'
    )
    assert TreeObject({}).to_bytes() == b'{"entries":{},"format":"arah-tree-v1"}'
    assert TreeObject({}).oid == GOLDEN["empty_tree"]
    assert tree.oid == GOLDEN["tree"]
    assert Changes({"w": modified()}).oid == GOLDEN["changes"]
    assert commit().oid == GOLDEN["commit"]
    rec = {
        "recipe": {"format": "x"},
        "claims": [],
        "kind": "buffer",
        "basis": "author_choice",
        "citation": None,
        "derivation": None,
        "origin": "authored",
        "value_digest": H3,
    }
    assert RecordObject(rec, None).oid == GOLDEN["record"]


def test_formats() -> None:
    assert RecordObject(record_json(), None).to_json()["format"] == RECORD_FORMAT
    assert TreeObject({}).to_json()["format"] == TREE_FORMAT
    assert commit().to_json()["format"] == COMMIT_FORMAT
    assert Changes({}).to_json()["format"] == CHANGES_FORMAT
    assert OBJECT_MAX_BYTES == 256 * 1024 * 1024
    assert set(commit().environment) == set(_io.environment())


# --------------------------------------------------------------------------- strictness


def _corrupt(fn: Any, *args: Any) -> StoreCorruptError:
    with pytest.raises(StoreCorruptError) as ei:
        fn(*args)
    assert ei.value.code == "store.corrupt"
    assert ei.value.path
    return ei.value


def test_strict_keys_and_types() -> None:
    objs: list[Any] = [
        RecordObject(record_json(), None),
        TreeObject({"w": entry(), "s": H2}),
        commit(parents=(H3,), harness=Harness(("t",), 1, 2)),
        Changes({"w": modified()}),
    ]
    for obj in objs:
        d = obj.to_json()
        extra = {**d, "zzz": 1}
        _corrupt(type(obj).from_json, extra)
        for k in d:
            missing = {kk: v for kk, v in d.items() if kk != k}
            _corrupt(type(obj).from_json, missing)
        _corrupt(type(obj).from_json, {**d, "format": "arah-other-v1"})
        _corrupt(type(obj).from_json, [d])

    c = commit().to_json()
    for key in ("time_ns",):
        _corrupt(Commit.from_json, {**c, key: True})
        _corrupt(Commit.from_json, {**c, key: 1.0})
        _corrupt(Commit.from_json, {**c, key: -1})
        _corrupt(Commit.from_json, {**c, key: 2**63})
    g = c["gradient"]
    _corrupt(Commit.from_json, {**c, "gradient": {**g, "hook_events": True}})
    _corrupt(Commit.from_json, {**c, "gradient": {**g, "tracked": 1}})
    _corrupt(Commit.from_json, {**c, "gradient": {**g, "extra": 1}})
    h = Harness(None, 3, None).to_json()
    _corrupt(Commit.from_json, {**c, "harness": {**h, "forward_passes": True}})
    _corrupt(Commit.from_json, {**c, "harness": {**h, "forward_passes": np.int64(3)}})
    _corrupt(Commit.from_json, {**c, "parents": (H1,)})  # a tuple is not JSON
    _corrupt(Commit.from_json, {**c, "parents": [H1, H2]})  # v1 has no merges
    _corrupt(Commit.from_json, {**c, "parents": ["A" * 64]})
    _corrupt(Commit.from_json, {**c, "store_genesis": H1})
    _corrupt(Commit.from_json, {**c, "why": "  "})
    _corrupt(Commit.from_json, {**c, "message": ""})
    _corrupt(Commit.from_json, {**c, "model_class": "no colon"})
    _corrupt(Commit.from_json, {**c, "environment": {**c["environment"], "x": "y"}})
    _corrupt(Commit.from_json, {**c, "unchecked_allowed": ["b", "a"]})
    _corrupt(Commit.from_json, {**c, "extensions": {"nodot": 1}})
    _corrupt(Commit.from_json, {**c, "extensions": {"A.b": 1}})

    t = TreeObject({"w": entry(), "s": H2}).to_json()
    _corrupt(TreeObject.from_json, {**t, "entries": {"a.b": {"tree": H2}}})
    _corrupt(TreeObject.from_json, {**t, "entries": {"s": {"tree": H2, "tensor": {}}}})
    _corrupt(TreeObject.from_json, {**t, "entries": {"s": H2}})
    tensor = t["entries"]["w"]["tensor"]
    for bad in (
        {"shape": [3, True]},
        {"shape": [-1]},
        {"dtype": "float99"},
        {"kind": "weight"},
        {"requires_grad": 1},
        {"aliases": ["bad name"]},
        {"record": "x"},
        {"dtype": "int64", "requires_grad": True},
    ):
        _corrupt(TreeObject.from_json, {**t, "entries": {"w": {"tensor": {**tensor, **bad}}}})

    ch = modified().to_json()
    ok = Changes({"w": modified()}).to_json()
    for bad in (
        {"numel": True},
        {"changed": 10},
        {"max_abs_delta": 1},
        {"max_abs_delta": float("nan")},
        {"max_abs_delta": -0.0},
        {"old_rms": -1.0},
        {"change": "renamed"},
        {"alarm": 0},
        {"overlays": {"kept": 0, "added": 1}},
        {"nonfinite_introduced": None},
    ):
        _corrupt(Changes.from_json, {**ok, "tensors": {"w": {**ch, **bad}}})
    _corrupt(Changes.from_json, {**ok, "tensors": {"bad name": ch}})

    r = RecordObject(record_json(), None).to_json()
    _corrupt(RecordObject.from_json, {**r, "pin": "x"})
    _corrupt(RecordObject.from_json, {**r, "pin": H1})  # a pin is the record's value
    _corrupt(RecordObject.from_json, {**r, "record": {**r["record"], "kind": "weight"}})
    _corrupt(RecordObject.from_json, {**r, "record": {**r["record"], "extra": 1}})


def test_construction_errors_are_store_errors_not_corrupt() -> None:
    with pytest.raises(StoreError) as ei:
        Harness(forward_passes=True)  # type: ignore[arg-type]
    assert not isinstance(ei.value, StoreCorruptError)
    assert ei.value.code == "store.invalid"
    with pytest.raises(StoreError):
        Harness(forward_passes=-1)
    with pytest.raises(StoreError):
        Harness(tools_allowed=("b", "a"))
    with pytest.raises(StoreError):
        entry(shape=(3, 1.0))
    with pytest.raises(StoreError):
        commit(parents=(H1, H2))
    with pytest.raises(StoreError):
        TreeObject({"w": "nothex"})
    with pytest.raises(StoreError):
        modified(change="added")  # stats only for a modified tensor
    with pytest.raises(StoreError):
        modified(
            alarm=True,
            change="record_only",
            changed=None,
            max_abs_delta=None,
            old_rms=None,
            nonfinite_introduced=None,
        )


def test_numpy_scalars_coerced_on_construction() -> None:
    h = Harness(None, np.int64(3), np.uint8(2))  # type: ignore[arg-type]
    assert type(h.forward_passes) is int
    assert h == Harness(None, 3, 2)
    t = modified(numel=np.int32(9), max_abs_delta=np.float32(0.5))
    assert type(t.numel) is int
    assert type(t.max_abs_delta) is float
    assert t == modified()
    with pytest.raises(StoreError):
        Harness(None, np.bool_(True), None)  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        modified(max_abs_delta=1)  # an int is not a float


def test_record_pin_rule() -> None:
    comp = computed_record_json()
    with pytest.raises(StoreError, match="pin"):
        RecordObject(comp, None)
    ok = RecordObject(comp, comp["value_digest"])
    assert RecordObject.from_json(ok.to_json()) == ok
    rec = record_json()
    obj = RecordObject(rec, None)
    rec["kind"] = "buffer"  # the object holds its own copy
    assert obj.record["kind"] == "parameter"
    with pytest.raises(TypeError):
        obj.record["kind"] = "buffer"  # type: ignore[index]


def test_declared_requires_note() -> None:
    with pytest.raises(StoreError, match="declared_note"):
        gradient(label="declared")
    with pytest.raises(StoreError):
        gradient(label="declared", declared_note="  ")
    g = gradient(label="declared", declared_note="trained elsewhere, then frozen")
    _corrupt(GradientInfo.from_json, {**g.to_json(), "declared_note": None})


def test_gradient_label_consistent_with_evidence() -> None:
    with pytest.raises(StoreError):
        gradient(label="unknown", hook_events=1)
    with pytest.raises(StoreError):
        gradient(label="detected")  # no evidence
    with pytest.raises(StoreError):
        gradient(label="detected", grad_present=("a",), grad_present_total=2)
    names = tuple(sorted(f"p{i:02d}" for i in range(GRAD_PRESENT_MAX)))
    g = gradient(label="detected", grad_present=names, grad_present_total=1000)
    assert g.grad_present_total == 1000
    with pytest.raises(StoreError):
        gradient(label="detected", grad_present=(*names, "zz"), grad_present_total=1000)
    with pytest.raises(StoreError):
        gradient(label="detected", grad_present=("b", "a"), grad_present_total=2)


def test_extensions_bounded() -> None:
    def ext(n: int) -> dict[str, Any]:
        base = canonical_dumps({"a.b": ""}).encode()
        return {"a.b": "x" * (n - len(base))}

    assert len(canonical_dumps(ext(EXTENSIONS_MAX_BYTES)).encode()) == EXTENSIONS_MAX_BYTES
    c = commit(extensions=ext(EXTENSIONS_MAX_BYTES))
    assert Commit.from_json(c.to_json()) == c
    with pytest.raises(StoreError, match="extensions"):
        commit(extensions=ext(EXTENSIONS_MAX_BYTES + 1))
    _corrupt(Commit.from_json, {**c.to_json(), "extensions": ext(EXTENSIONS_MAX_BYTES + 1)})
    with pytest.raises(StoreError):
        commit(extensions={"a.b": object()})
    with pytest.raises(StoreError):
        commit(extensions={"a.b": {"$f": "0x1p+0"}})
    nested = {"a.b": {"k": [1, 2]}}
    c2 = commit(extensions=nested)
    nested["a.b"]["k"].append(3)  # type: ignore[index]
    assert c2.extensions["a.b"] == {"k": [1, 2]}


# --------------------------------------------------------------------------- trees


def test_build_trees_shares_unchanged_subtrees() -> None:
    flat = {
        "a.b.w": entry(H1),
        "a.b.v": entry(H2),
        "a.x": entry(H2),
        "c.d.w": entry(H3),
        "c.e": entry(H3),
        "top": entry(H1),
    }
    root1, trees1 = build_trees(flat)
    root2, trees2 = build_trees({**flat, "a.b.w": entry(H3)})
    ids1 = _paths(root1, trees1)
    ids2 = _paths(root2, trees2)
    assert set(ids1) == {"", "a", "a.b", "c", "c.d"}
    changed = {p for p in ids1 if ids1[p] != ids2[p]}
    assert changed == {"", "a", "a.b"}
    # children first: every subtree id appears before the tree that names it
    seen: set[str] = set()
    for t in trees1:
        for v in t.entries.values():
            if isinstance(v, str):
                assert v in seen
        seen.add(t.oid)
    assert trees1[-1].oid == root1
    assert len({t.oid for t in trees1}) == len(trees1)


def _paths(root: str, trees: list[TreeObject]) -> dict[str, str]:
    by_id = {t.oid: t for t in trees}
    out: dict[str, str] = {}
    stack = [("", root)]
    while stack:
        path, oid = stack.pop()
        out[path] = oid
        for seg, v in by_id[oid].entries.items():
            if isinstance(v, str):
                stack.append((f"{path}.{seg}" if path else seg, v))
    return out


def test_build_trees_dedupes_identical_subtrees_and_empty() -> None:
    _root, trees = build_trees({"a.w": entry(), "b.w": entry()})
    assert len(trees) == 2  # one shared subtree and the root
    root0, trees0 = build_trees({})
    assert [t.oid for t in trees0] == [root0] == [TreeObject({}).oid]


def test_build_trees_refuses_conflicts() -> None:
    with pytest.raises(StoreError):
        build_trees({"a": entry(), "a.b": entry()})
    with pytest.raises(StoreError):
        build_trees({"a": entry(aliases=("b",)), "b": entry()})
    with pytest.raises(StoreError):
        build_trees({"a..b": entry()})
    with pytest.raises(StoreError):
        build_trees({"a": "x"})  # type: ignore[dict-item]


def test_build_trees_deep_names_do_not_recurse() -> None:
    name = ".".join(["s"] * 2000)
    root, trees = build_trees({name: entry()})
    assert len(trees) == 2000
    assert trees[-1].oid == root


# --------------------------------------------------------------------------- parse_object


def test_parse_rejects_tampered_bytes() -> None:
    for obj in (RecordObject(record_json(), None), commit(), Changes({"w": modified()})):
        data = obj.to_bytes()
        oid = obj.oid
        assert parse_object(data, oid) == obj
        for i in (0, len(data) // 2, len(data) - 1):
            bad = bytearray(data)
            bad[i] ^= 0x01
            err = _corrupt(parse_object, bytes(bad), oid)
            assert err.path == oid


def test_parse_rejects_non_canonical_and_unknown() -> None:
    def parse_raw(data: bytes) -> Any:
        return parse_object(data, hashlib.sha256(data).hexdigest())

    good = commit().to_bytes()
    oid = hashlib.sha256(b" " + good).hexdigest()
    assert _corrupt(parse_object, b" " + good, oid).path == oid
    _corrupt(parse_raw, b"\xff\xfe")
    _corrupt(parse_raw, b"[]")
    _corrupt(parse_raw, b'{"format":"arah-nope-v1"}')
    _corrupt(parse_raw, b'{"format":1}')
    _corrupt(parse_raw, b"{}")
    _corrupt(parse_raw, b'{"entries":{},"format":"arah-tree-v1","x":1}')
    assert parse_raw(b'{"entries":{},"format":"arah-tree-v1"}') == TreeObject({})
    _corrupt(parse_raw, b'{"entries":{},"format":"arah-tree-v1"}\n')
    deep = b"[" * 100_000 + b"]" * 100_000
    _corrupt(parse_raw, deep)


def test_parse_caller_errors_and_size(monkeypatch: pytest.MonkeyPatch) -> None:
    data = TreeObject({}).to_bytes()
    with pytest.raises(StoreError) as ei:
        parse_object(data, "short")
    assert not isinstance(ei.value, StoreCorruptError)
    with pytest.raises(StoreError):
        parse_object(bytearray(data), TreeObject({}).oid)  # type: ignore[arg-type]
    from arah.store import objects

    monkeypatch.setattr(objects, "OBJECT_MAX_BYTES", 8)
    _corrupt(parse_object, data, TreeObject({}).oid)


def test_from_json_does_not_alias_input() -> None:
    d = commit(extensions={"a.b": [1]}).to_json()
    c = Commit.from_json(d)
    d["extensions"]["a.b"].append(2)
    assert c.extensions["a.b"] == [1]
    assert Commit.from_json(copy.deepcopy(c.to_json())) == c
