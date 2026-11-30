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
    CHANGES_MAX_PARTS,
    COMMIT_FORMAT,
    EMPTY_TREE_OID,
    EXPOSURE_FORMAT,
    EXTENSIONS_MAX_BYTES,
    FORMAT_MAX_BYTES,
    GRAD_PRESENT_MAX,
    JSON_MAX_DEPTH,
    OBJECT_MAX_BYTES,
    RECORD_FORMAT,
    RECORD_JSON_MAX_DEPTH,
    TREE_FORMAT,
    UNSUPPORTED_FORMAT,
    Changes,
    CheckResults,
    Commit,
    ExposureObject,
    GradientInfo,
    Harness,
    RecordObject,
    TensorChange,
    TreeEntry,
    TreeObject,
    VerifierOutcome,
    build_trees,
    change_stats_problem,
    changes_parts_problem,
    parse_object,
    update_trees,
)
from recipe import _funcs

H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64
GENESIS = "0123456789abcdef0123456789abcdef"
ENV_KEYS = ("python", "torch", "numpy", "safetensors", "arah", "platform", "byteorder")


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
        "verifiers": (VerifierOutcome("structural_claims", "1", "structural", "pass"),),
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
        "changes": (H2,),
        "unchecked_allowed": (),
        "extensions": {},
    }
    fields.update(kw)
    return Commit(**fields)


STAT_FIELDS = (
    "changed",
    "max_abs_delta",
    "old_rms",
    "nonfinite_old",
    "nonfinite_new",
    "nonfinite_introduced",
    "changed_finite",
)
NO_STATS = (None,) * len(STAT_FIELDS)
NULL_STATS: dict[str, Any] = dict.fromkeys(STAT_FIELDS)


def modified(**kw: Any) -> TensorChange:
    fields: dict[str, Any] = {
        "change": "modified",
        "numel": 9,
        "changed": 1,
        "max_abs_delta": 0.5,
        "old_rms": 1.0,
        "nonfinite_old": 0,
        "nonfinite_new": 0,
        "nonfinite_introduced": 0,
        "changed_finite": 1,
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
        tracked = events > 0 or draw(st.booleans())
        return GradientInfo(label, events, present, total, note, tracked)
    if label == "declared":
        note = draw(_text)
    return GradientInfo(label, 0, (), 0, note, draw(st.booleans()))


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
    st.sampled_from(["structural", "sampled", "exhaustive", "bound_verified", "model_checked"]),
    st.sampled_from(["pass", "fail", "inconclusive", "error", "skipped"]),
    st.lists(_text, max_size=3).map(tuple),
    st.one_of(st.none(), st.dictionaries(_text, _json, max_size=3)),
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
def _consistent_stats(draw: st.DrawFn, overlays: dict[str, int]) -> TensorChange:
    """A modified change built from element classes, so its counts are consistent."""
    k = st.integers(0, 4)
    cf, i_fin, i_nf, repair, payload, same_nf = (draw(k) for _ in range(6))
    if cf + i_fin + i_nf + repair + payload == 0:
        cf = 1
    changed = cf + i_fin + i_nf + repair + payload
    nf_old = i_nf + repair + payload + same_nf
    nf_new = i_fin + i_nf + payload + same_nf
    numel = changed + same_nf + draw(st.integers(0, 10**6))
    return TensorChange(
        "modified",
        numel,
        changed,
        draw(_mag) if cf else 0.0,
        0.0 if nf_old == numel else draw(_mag),
        nf_old,
        nf_new,
        i_fin + i_nf,
        cf,
        draw(st.booleans()),
        overlays,
    )


@st.composite
def _tensor_changes(draw: st.DrawFn) -> TensorChange:
    change = draw(st.sampled_from(["added", "modified", "deleted", "record_only"]))
    numel = draw(st.integers(0, 10**9))
    overlays = {k: draw(st.integers(0, 100)) for k in ("kept", "added", "removed")}
    if change == "deleted":
        overlays = {"kept": 0, "added": 0, "removed": 0}
    if change == "modified" and numel == 0:
        numel = 1
    if change == "modified" and draw(st.booleans()):
        return draw(_consistent_stats(overlays))
    return TensorChange(change, numel, *NO_STATS, False, overlays)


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
        changes=tuple(draw(st.lists(_hex64, max_size=3, unique=True))),
        unchecked_allowed=tuple(sorted(draw(st.sets(_names, max_size=3)))),
        extensions=draw(st.dictionaries(_ext_key, _json, max_size=3)),
        environment=draw(_environments()),
    )


@st.composite
def _environments(draw: st.DrawFn) -> dict[str, Any]:
    env = {k: draw(_text) for k in ENV_KEYS}
    if draw(st.booleans()):
        env["hardware"] = draw(st.lists(_text, min_size=1, max_size=3))
    return env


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
    return st.dictionaries(_names, _tensor_changes(), min_size=1, max_size=4).map(Changes)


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
    "changes": "84fde4e3d109a8e1cad6339228f32e282f1d2115751114d965b144765c044f5a",
    "commit": "e6f217bb79cb9d6c4467d2e373397d3736980e221f2d0883d25e360594bad399",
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
    f = canonical_dumps
    assert Changes({"w": modified()}).to_bytes() == (
        b'{"format":"arah-changes-v1","tensors":{"w":{"alarm":false,"change":"modified",'
        b'"changed":1,"changed_finite":1,"max_abs_delta":' + f(0.5).encode() + b","
        b'"nonfinite_introduced":0,"nonfinite_new":0,"nonfinite_old":0,"numel":9,'
        b'"old_rms":' + f(1.0).encode() + b',"overlays":{"added":1,"kept":0,"removed":0}}}}'
    )
    assert b'"changes":["' + H2.encode() + b'"]' in commit().to_bytes()
    assert b'"changes":[]' in commit(changes=()).to_bytes()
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
    assert Changes({"w": modified()}).to_json()["format"] == CHANGES_FORMAT
    assert ExposureObject(None, ()).to_json()["format"] == EXPOSURE_FORMAT
    mib = 1024 * 1024
    assert dict(FORMAT_MAX_BYTES) == {
        COMMIT_FORMAT: 4 * mib,
        TREE_FORMAT: 16 * mib,
        RECORD_FORMAT: 64 * mib,
        CHANGES_FORMAT: 16 * mib,
        EXPOSURE_FORMAT: 16 * mib,
    }
    assert 64 * mib == OBJECT_MAX_BYTES
    assert TreeObject({}).oid == EMPTY_TREE_OID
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
        {"alarm": 0},
        {"overlays": {"kept": 0, "added": 1}},
        {"nonfinite_introduced": None},  # stats are all set or all null
        {"nonfinite_introduced": False},  # a count, never a bool
        {"nonfinite_old": 1.0},
        {"changed_finite": 2},  # more than changed
        {"changed_finite": 0},  # then max_abs_delta must be 0
        {"nonfinite_new": 10},  # more than numel
        {"nonfinite_introduced": 1},  # more than the changed non-finite elements
    ):
        _corrupt(Changes.from_json, {**ok, "tensors": {"w": {**ch, **bad}}})
    _corrupt(Changes.from_json, {**ok, "tensors": {"bad name": ch}})

    r = RecordObject(record_json(), None).to_json()
    _corrupt(RecordObject.from_json, {**r, "pin": "x"})
    _corrupt(RecordObject.from_json, {**r, "pin": H1})  # a pin is the record's value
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
        modified(alarm=True, change="record_only", **NULL_STATS)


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


def _updated(flat: dict[str, TreeEntry], changes: dict[str, TreeEntry | None]) -> None:
    """update_trees on build_trees(flat) equals build_trees of the updated names, and
    reads and writes only the trees on the changed paths."""
    root, trees = build_trees(flat)
    by_id = {t.oid: t for t in trees}
    reads: list[str] = []

    def load(oid: str) -> TreeObject:
        reads.append(oid)
        return by_id[oid]

    new_flat = {**flat, **{n: e for n, e in changes.items() if e is not None}}
    for n, e in changes.items():
        if e is None:
            del new_flat[n]
    want_root, want_trees = build_trees(new_flat)
    got_root, got_trees = update_trees(load, root, changes)
    assert got_root == want_root
    assert {t.oid for t in got_trees} <= {t.oid for t in want_trees}
    depth = max((n.count(".") + 1 for n in changes), default=1)
    assert len(got_trees) <= max(1, len(changes)) * depth
    assert len(set(reads)) <= max(1, len(changes)) * depth
    seen: set[str] = set(by_id)
    for t in got_trees:  # children first
        for v in t.entries.values():
            if isinstance(v, str):
                assert v in seen
        seen.add(t.oid)


def test_update_trees_equals_a_full_rebuild() -> None:
    flat = {f"m{i}.s{j}.w{k}": entry(H1) for i in range(4) for j in range(3) for k in range(5)}
    flat["top"] = entry(H2)
    _updated(flat, {"m1.s2.w3": entry(H3)})  # one tensor changed
    _updated(flat, {"m1.s2.w3": entry(H3), "top": entry(H3), "m0.s0.w0": None})
    _updated(flat, {"new.deep.path.w": entry(H2)})  # new subtrees
    _updated(flat, {f"m2.s1.w{k}": None for k in range(5)})  # a subtree left empty goes
    _updated(flat, dict.fromkeys(flat))  # everything removed: the empty root
    _updated({}, {"a.b": entry()})  # from the empty tree
    _updated(flat, {})


def test_update_trees_deep_names_do_not_recurse() -> None:
    name = ".".join(["s"] * 2000)
    _updated({name: entry(H1)}, {name: entry(H2)})


def test_update_trees_refuses_conflicts() -> None:
    root, trees = build_trees({"a.b": entry(), "c": entry()})
    by_id = {t.oid: t for t in trees}
    for bad in ({"a": entry()}, {"c.d": entry()}, {"x": None}, {"a": None}, {"a..b": entry()}):
        with pytest.raises(StoreError):
            update_trees(by_id.__getitem__, root, bad)  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        update_trees(by_id.__getitem__, root, {"c": "x"})  # type: ignore[dict-item]


def test_update_trees_replaces_emptied_subtree_with_tensor_and_vice_versa() -> None:
    # Emptied subtree replaced by a tensor at the same prefix (single and multi-level).
    _updated({"a.b": entry(H1), "keep": entry(H2)}, {"a.b": None, "a": entry(H3)})
    _updated({"a.b.c": entry(H1)}, {"a.b.c": None, "a": entry(H2)})
    # Deleted tensor replaced by a subtree at the same prefix (single and multi-level).
    _updated({"a": entry(H1), "keep": entry(H2)}, {"a": None, "a.b": entry(H3)})
    _updated({"a": entry(H1)}, {"a": None, "a.b.c": entry(H2)})

    # Invalid cases must still be refused:
    # 1. Subtree not fully emptied (a.c remains) while setting tensor a.
    r1, t1 = build_trees({"a.b": entry(H1), "a.c": entry(H1)})
    m1 = {t.oid: t for t in t1}
    with pytest.raises(StoreError):
        update_trees(m1.__getitem__, r1, {"a.b": None, "a": entry(H2)})
    # 2. Deleting a subtree name (a was a subtree, not a tensor) even when emptying it.
    r2, t2 = build_trees({"a.b": entry(H1)})
    m2 = {t.oid: t for t in t2}
    with pytest.raises(StoreError):
        update_trees(m2.__getitem__, r2, {"a.b": None, "a": None})
    # 3. Updating tensor a (not deleting it) while also adding a.b.
    r3, t3 = build_trees({"a": entry(H1)})
    m3 = {t.oid: t for t in t3}
    with pytest.raises(StoreError):
        update_trees(m3.__getitem__, r3, {"a": entry(H2), "a.b": entry(H3)})
    # 4. Deleting tensor a while deleting non-existent a.b.
    with pytest.raises(StoreError):
        update_trees(m3.__getitem__, r3, {"a": None, "a.b": None})
    # 5. Empty tree adding both a and a.b at once.
    with pytest.raises(StoreError):
        update_trees({}.__getitem__, EMPTY_TREE_OID, {"a": entry(H1), "a.b": entry(H2)})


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
    _corrupt(parse_raw, b'{"format":"arah-nope"}')
    _corrupt(parse_raw, b'{"format":"arah-tree-v01"}')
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


# --------------------------------------------------------------------------- fix round 1


def _forge(d: dict[str, Any]) -> tuple[bytes, str]:
    """Canonical bytes of arbitrary JSON and their id (an object an attacker or a newer
    arah could have written)."""
    data = canonical_dumps(d).encode("utf-8")
    return data, hashlib.sha256(data).hexdigest()


def _unsupported(fn: Any, *args: Any) -> StoreError:
    with pytest.raises(StoreError) as ei:
        fn(*args)
    assert not isinstance(ei.value, StoreCorruptError)
    assert ei.value.code == UNSUPPORTED_FORMAT
    assert "upgrade arah" in str(ei.value)
    return ei.value


def test_properties_return_copies_ids_never_change() -> None:
    ro = RecordObject(record_json(), None)
    before = (ro.to_bytes(), ro.oid)
    r = ro.record
    r["kind"] = "buffer"
    r["recipe"]["format"] = "changed"
    assert (ro.to_bytes(), ro.oid) == before
    assert ro.record["kind"] == "parameter"

    c = commit(extensions={"a.b": {"k": [1, 2]}})
    before = (c.to_bytes(), c.oid)
    e = c.extensions
    e["a.b"]["k"].append(3)
    e["x.y"] = 1
    assert (c.to_bytes(), c.oid) == before
    assert c.extensions == {"a.b": {"k": [1, 2]}}

    v = VerifierOutcome("v", "1", "sampled", "pass", (), {"tool": {"name": "z3"}})
    c2 = commit(checks=checks(verifiers=(v,)))
    before = (c2.to_bytes(), c2.oid)
    det = c2.checks.verifiers[0].details
    assert det is not None
    det["tool"]["name"] = "other"
    assert (c2.to_bytes(), c2.oid) == before
    with pytest.raises(AttributeError):
        c.why = "x"  # type: ignore[misc]


def _nested(depth: int) -> Any:
    d: Any = 0
    for _ in range(depth):
        d = [d]
    return d


def test_deep_nesting_refused_on_build_and_parse() -> None:
    # Extensions: the dict is level 1, so a value may add JSON_MAX_DEPTH - 1 levels.
    ok = commit(extensions={"a.b": _nested(JSON_MAX_DEPTH - 1)})
    assert parse_object(ok.to_bytes(), ok.oid) == ok
    with pytest.raises(StoreError, match="nests deeper") as ei:
        commit(extensions={"a.b": _nested(JSON_MAX_DEPTH)})
    assert ei.value.path == "extensions"
    with pytest.raises(StoreError, match="nests deeper"):
        commit(extensions={"a.b": _nested(100_000)})  # never a RecursionError
    with pytest.raises(StoreError, match="nests deeper"):
        VerifierOutcome("v", "1", "sampled", "pass", (), {"x": _nested(JSON_MAX_DEPTH)})
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(StoreError, match="refers to itself"):
        commit(extensions={"a.b": cyclic})
    cyc_rec = record_json()
    cyc_rec["recipe"]["self"] = cyc_rec
    with pytest.raises(StoreError):
        RecordObject(cyc_rec, None)
    with pytest.raises(StoreError):
        RecordObject({**record_json(), "claims": [_nested(RECORD_JSON_MAX_DEPTH)]}, None)

    # Parse: forged canonical objects nested too deep are corrupt, with the oid as path.
    d = ok.to_json()
    d["extensions"] = {"a.b": _nested(JSON_MAX_DEPTH)}
    data, oid = _forge(d)
    assert _corrupt(parse_object, data, oid).path == oid
    d["extensions"] = {"a.b": _nested(5000)}
    data, oid = _forge_text(d)
    assert _corrupt(parse_object, data, oid).path == oid
    _corrupt(Commit.from_json, {**ok.to_json(), "extensions": {"a.b": cyclic}})


def _forge_text(d: dict[str, Any]) -> tuple[bytes, str]:
    import json

    data = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    return data, hashlib.sha256(data).hexdigest()


def test_record_at_recipe_max_depth_round_trips() -> None:
    """The deepest recipe arah allows (block nodes: 4 JSON levels each) still fits."""
    from arah.recipe import MAX_DEPTH, block

    c: Any = eye(2)
    for _ in range(MAX_DEPTH - 1):
        c = block([[c]])

    class Deep(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(c, why="deep", author="a")

    obj = RecordObject(records(Deep())["w"].to_json(), None)
    assert parse_object(obj.to_bytes(), obj.oid) == obj
    assert RecordObject.from_json(obj.to_json()) == obj


def test_unsupported_formats_and_enum_values() -> None:
    for d in (
        {**commit().to_json(), "format": "arah-commit-v2"},
        {"format": "arah-ledger-v1", "anything": [1]},
    ):
        data, oid = _forge(d)
        assert _unsupported(parse_object, data, oid).path == oid
    _unsupported(Commit.from_json, {**commit().to_json(), "format": "arah-commit-v2"})
    _corrupt(Commit.from_json, {**commit().to_json(), "format": "arah-tree-v1"})

    c = commit().to_json()
    rec = RecordObject(record_json(), None).to_json()
    claim = rec["record"]["claims"][0]
    tree = TreeObject({"w": entry()}).to_json()
    tensor = tree["entries"]["w"]["tensor"]
    ch = Changes({"w": modified()}).to_json()
    v = c["checks"]["verifiers"][0]
    for d in (
        {**c, "gradient": {**c["gradient"], "label": "clean"}},
        {**c, "checks": {**c["checks"], "drift_check": "sampled"}},
        {**c, "checks": {**c["checks"], "verifiers": [{**v, "kind": "proved"}]}},
        {**c, "checks": {**c["checks"], "verifiers": [{**v, "status": "timeout"}]}},
        {**rec, "record": {**rec["record"], "origin": "fitted"}},
        {**rec, "record": {**rec["record"], "kind": "state"}},
        {**rec, "record": {**rec["record"], "claims": [{**claim, "status": "audited"}]}},
        {**rec, "record": {**rec["record"], "claims": [{**claim, "exactness": "bounded"}]}},
        {**tree, "entries": {"w": {"tensor": {**tensor, "dtype": "float4_e2m1"}}}},
        {**tree, "entries": {"w": {"tensor": {**tensor, "kind": "state"}}}},
        {**ch, "tensors": {"w": {**ch["tensors"]["w"], "change": "renamed"}}},
    ):
        data, oid = _forge(d)
        assert _unsupported(parse_object, data, oid).path == oid
    # Built in Python, an unknown value is simply invalid.
    with pytest.raises(StoreError) as ei:
        gradient(label="clean")
    assert ei.value.code == "store.invalid"


def test_text_fields_refuse_blank_and_surrogates() -> None:
    env = commit().to_json()["environment"]
    for bad in (
        {"environment": {**env, "platform": "\ud800"}},
        {"environment": {**env, "platform": "  "}},
        {"environment": {**env, "hardware": []}},
        {"environment": {**env, "hardware": ["cuda:0", " "]}},
        {"environment": {**env, "gpu": "x"}},
        {"model_class": "\ud800:x"},
        {"model_class": " a:b"},
        {"unchecked_allowed": ("  ",)},
        {"unchecked_allowed": ("\ud800",)},
        {"why": "\ud800"},
    ):
        with pytest.raises(StoreError):
            commit(**bad)
    c = commit().to_json()
    # from_json never leaks a canonical-form error
    _corrupt(Commit.from_json, {**c, "why": "\ud800"})
    _corrupt(Commit.from_json, {**c, "environment": {**env, "platform": "\ud800"}})
    _corrupt(Commit.from_json, {**c, "extensions": {"a.b": {"$f": "0x1p+0"}}})
    _corrupt(Commit.from_json, {**c, "extensions": {"a.b": {"\ud800": 1}}})
    hw = commit(environment={**env, "hardware": ["cuda:0 NVIDIA GeForce RTX 3090", "cpu"]})
    assert hw.environment["hardware"] == ("cuda:0 NVIDIA GeForce RTX 3090", "cpu")
    assert parse_object(hw.to_bytes(), hw.oid) == hw


def test_empty_subtree_refused() -> None:
    with pytest.raises(StoreError, match="empty"):
        TreeObject({"a": EMPTY_TREE_OID})
    d = TreeObject({"a": H2}).to_json()
    d["entries"]["a"]["tree"] = EMPTY_TREE_OID
    data, oid = _forge(d)
    _corrupt(parse_object, data, oid)


def test_inconsistent_combinations_refused() -> None:
    with pytest.raises(StoreError, match="tracked"):
        gradient(label="detected", hook_events=1, tracked=False)
    gradient(label="detected", grad_present=("a",), grad_present_total=1, tracked=False)
    with pytest.raises(StoreError, match="deleted"):
        TensorChange("deleted", 4, *NO_STATS, False, {"kept": 1, "added": 0, "removed": 0})
    with pytest.raises(StoreError, match="no elements"):
        modified(numel=0, **NULL_STATS)


def test_per_format_size_bounds() -> None:
    big = "x" * (4 * 1024 * 1024)
    with pytest.raises(StoreError, match="more than"):
        commit(message=big)
    d = commit().to_json()
    d["message"] = big
    data, oid = _forge(d)
    assert _corrupt(parse_object, data, oid).path == oid
    # 4 MiB of text is fine in a record (64 MiB) ...
    rec = record_json()
    rec["derivation"] = big
    rec["basis"] = "derived"
    obj = RecordObject(rec, None)
    assert parse_object(obj.to_bytes(), obj.oid) == obj


@given(
    st.one_of(_records(), _trees(), _commits(), _changes()),
)
def test_every_buildable_object_parses(obj: RecordObject | TreeObject | Commit | Changes) -> None:
    data = obj.to_bytes()
    assert len(data) <= FORMAT_MAX_BYTES[obj.FORMAT]
    again = parse_object(data, obj.oid)
    assert again == obj
    assert again.to_bytes() == data


# --------------------------------------------------------------------------- change counts


def test_change_counts_consistency_rules() -> None:
    # finite -> inf (introduced), NaN -> 1.0 (repair), one finite-finite change
    ok = modified(numel=9, changed=3, nonfinite_old=1, nonfinite_new=1, nonfinite_introduced=1)
    assert ok.changed_finite == 1
    assert TensorChange.from_json(ok.to_json()) == ok
    refused: list[tuple[dict[str, Any], str]] = [
        ({"nonfinite_old": 10}, "numel"),
        ({"nonfinite_new": 10}, "numel"),
        ({"changed_finite": 2}, "changed_finite"),
        ({"changed": 2, "nonfinite_introduced": 0}, "changed non-finite"),  # nothing non-finite
        ({"nonfinite_new": 1, "nonfinite_introduced": 0}, "nonfinite_new"),  # appeared unchanged
        ({"nonfinite_old": 1, "nonfinite_introduced": 0}, "nonfinite_old"),  # vanished unchanged
        ({"changed_finite": 0, "changed": 1, "nonfinite_old": 1, "max_abs_delta": 0.5}, "max_abs"),
        ({"nonfinite_old": 9, "nonfinite_new": 9, "changed": 1, "changed_finite": 1}, "finite"),
        (
            {
                "numel": 2,
                "changed": 1,
                "nonfinite_old": 2,
                "nonfinite_new": 1,
                "changed_finite": 0,
                "max_abs_delta": 0.0,
                "old_rms": 1.0,
            },
            "old_rms",
        ),
        ({"nonfinite_introduced": True}, "int"),
    ]
    for kw, match in refused:
        with pytest.raises(StoreError, match=match):
            modified(**kw)
    # the changed-non-finite case above that only fails on the old count
    modified(changed=2, nonfinite_new=1, nonfinite_introduced=1, nonfinite_old=0, changed_finite=1)


def test_change_stats_problem_is_reusable() -> None:
    assert change_stats_problem(10, 0, 0.0, 1.0, 0, 0, 0, 0) is None
    assert change_stats_problem(10, 1, 0.0, 1.0, 0, 0, 0, 1) is None  # -0 vs +0
    assert change_stats_problem(10, 11, 0.0, 1.0, 0, 0, 0, 0) is not None


def test_empty_changes_refused() -> None:
    with pytest.raises(StoreError, match="empty"):
        Changes({})
    _corrupt(Changes.from_json, {"format": CHANGES_FORMAT, "tensors": {}})


def test_commit_changes_parts() -> None:
    c = commit(changes=(H2, H1))  # ordered by name range, not by id
    assert c.changes == (H2, H1)
    assert Commit.from_json(c.to_json()) == c
    assert commit(changes=()).changes == ()
    assert commit(changes=[H1]).changes == (H1,)
    with pytest.raises(StoreError, match="duplicate"):
        commit(changes=(H1, H1))
    with pytest.raises(StoreError, match=str(CHANGES_MAX_PARTS)):
        commit(changes=tuple(f"{i:064x}" for i in range(CHANGES_MAX_PARTS + 1)))
    commit(changes=tuple(f"{i:064x}" for i in range(CHANGES_MAX_PARTS)))
    with pytest.raises(StoreError):
        commit(changes=H1)
    d = c.to_json()
    _corrupt(Commit.from_json, {**d, "changes": H1})  # a list since parts exist
    _corrupt(Commit.from_json, {**d, "changes": [H1, H1]})
    _corrupt(Commit.from_json, {**d, "changes": ["x"]})


def test_changes_parts_problem() -> None:
    a = Changes({"a.w": modified(), "b.w": modified()})
    b = Changes({"c.w": modified()})
    overlap = Changes({"b.w": modified(), "d.w": modified()})
    assert changes_parts_problem(()) is None
    assert changes_parts_problem((a,)) is None
    assert changes_parts_problem((a, b)) is None
    assert "order" in str(changes_parts_problem((b, a)))
    assert "order" in str(changes_parts_problem((a, overlap)))
    assert "order" in str(changes_parts_problem((a, a)))
    many = (b,) * (CHANGES_MAX_PARTS + 1)
    assert str(CHANGES_MAX_PARTS) in str(changes_parts_problem(many))


def test_changes_max_parts_covers_ten_million_tensors() -> None:
    """The part cap is justified: a 10M-tensor model with the longest names and the widest
    statistics still fits, and a commit listing every part stays far below its own cap."""
    cap = FORMAT_MAX_BYTES[CHANGES_FORMAT]
    name = ".".join(["n" * 62] * 66)[: _io.MAX_NAME]
    top = 2**63 - 1
    e18 = 10**18  # every count 19 digits wide, consistent by element classes
    widest = TensorChange(
        "modified",
        top,  # 1e18 finite changes, 1e18 introduced, 1e18 repaired, 2e18 non-finite kept
        3 * e18,
        2.2250738585072009e-308,  # the longest float hex form
        2.2250738585072009e-308,  # the longest float hex form
        3 * e18,
        3 * e18,
        e18,
        e18,
        True,
        {"kept": top, "added": top, "removed": top},
    )
    entry_max = len(canonical_dumps({name: widest.to_json()})) - 2 + 1  # + the comma
    base = len(canonical_dumps({"format": CHANGES_FORMAT, "tensors": {}}))
    per_part = (cap - base) // entry_max  # greedy packing fills every part but the last
    assert per_part * (CHANGES_MAX_PARTS - 1) >= 10_000_000
    all_parts = tuple(f"{i:064x}" for i in range(CHANGES_MAX_PARTS))
    assert len(commit(changes=all_parts).to_bytes()) < FORMAT_MAX_BYTES[COMMIT_FORMAT] // 8
