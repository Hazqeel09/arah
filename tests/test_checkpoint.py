"""Checkpoints: atomic save, strict self-verifying load, verify."""

from __future__ import annotations

import copy
import json
import os
import struct
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from torch import nn

import arah
from arah import _io, tensor_id
from arah import checkpoint as ckpt
from arah._canonical import canonical_dumps, canonical_loads
from arah.checkpoint import FORMAT, Manifest, VerifyReport, load, save, verify
from arah.claims import Claim, Status, exact
from arah.errors import ArahError, CheckpointError, DriftError
from arah.module import Basis, author, buffer, records, weight
from arah.recipe import Recipe, eye, from_function, full, imported, literal, zeros
from arah.recipe import external as ext
from arah.tensor_id import digest
from recipe import _funcs

# --------------------------------------------------------------------------- models


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="alice")
        self.idx = buffer(literal([0.0, 2.0, 1.0]), why="order", author="alice", dtype=torch.int64)
        self.lin = nn.Linear(3, 3)
        author(
            self,
            {
                "lin.weight": weight(
                    full(0.5),
                    why="half",
                    author="alice",
                    shape=(3, 3),
                    basis=Basis.derived,
                    derivation="averaging two inputs",
                ),
                "lin.bias": weight(
                    zeros(),
                    why="no offset",
                    author="alice",
                    shape=(3,),
                    basis=Basis.published_constant,
                    citation="the zero vector",
                ),
            },
        )


class Tied(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(4, 4, bias=False)
        self.dec = nn.Linear(4, 4, bias=False)
        self.dec.weight = self.enc.weight
        author(self, "enc.weight", weight(eye(4), why="tied identity", author="alice"))


class Imp(arah.Module):
    def __init__(self, t: torch.Tensor | None = None) -> None:
        super().__init__()
        if t is None:
            t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self.a = weight(imported(t, "an external table"), why="copied in", author="alice")
        self.b = weight(imported(t, "an external table"), why="same blob", author="alice")


class Fn(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r = weight(from_function(_funcs.ramp, (2, 3), step=2.0), why="ramp", author="bob")


def _state(m: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    sd = {k: v.detach().clone() for k, v in m.state_dict(keep_vars=True).items()}
    recs = {
        k: (r.recipe.to_json(), [c.to_json() for c in r.claims], r.value_digest)
        for k, r in records(m).items()
    }
    return sd, recs


def _assert_unchanged(m: nn.Module, before: tuple[dict[str, torch.Tensor], dict[str, Any]]) -> None:
    sd, recs = _state(m)
    assert sd.keys() == before[0].keys()
    for k, v in sd.items():
        assert digest(v) == digest(before[0][k]), k
    assert recs == before[1]


def _other_net() -> Net:
    """A Net whose values and recipes differ from a fresh Net (lin.weight is eye)."""
    m = Net()
    author(m, "lin.weight", weight(eye(3), why="other", author="carol"))
    return m


# --- raw safetensors helpers (tamper with files without the safetensors writer)


def _read_st(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8 : 8 + n]), raw[8 + n :]


def _write_st(path: Path, header: dict[str, Any], data: bytes) -> None:
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def _manifest_dict(path: Path) -> dict[str, Any]:
    d: dict[str, Any] = canonical_loads((path / "manifest.json").read_text("utf-8"))
    return d


def _write_manifest(path: Path, d: dict[str, Any]) -> None:
    (path / "manifest.json").write_text(canonical_dumps(d), "utf-8")


def _rewrite_tensor(path: Path, name: str, f: Callable[[torch.Tensor], torch.Tensor]) -> None:
    """Rewrite one tensor's bytes in place (same dtype and shape), keeping the manifest."""
    header, data = _read_st(path / "weights.safetensors")
    lo, hi = header[name]["data_offsets"]
    with safe_open(path / "weights.safetensors", framework="pt") as fh:
        t = fh.get_tensor(name)
    new = f(t).contiguous().view(torch.uint8).numpy().tobytes()
    assert len(new) == hi - lo
    _write_st(path / "weights.safetensors", header, data[:lo] + new + data[hi:])
    # keep the file digest consistent so the per-tensor check is what fires
    m = _manifest_dict(path)
    m["weights_sha256"] = ckpt._file_sha256(path / "weights.safetensors")
    _write_manifest(path, m)


# --------------------------------------------------------------------------- brief tests


def test_roundtrip_bytes_identical(tmp_path: Path) -> None:
    m = Net()
    man = save(m, tmp_path / "c")
    assert isinstance(man, Manifest)
    assert sorted(os.listdir(tmp_path / "c")) == ["manifest.json", "weights.safetensors"]
    fresh = Net()
    got = load(fresh, tmp_path / "c")
    assert got == man
    for k, v in m.state_dict().items():
        assert digest(fresh.state_dict()[k]) == digest(v)
    assert arah.drift(fresh) == []
    assert verify(fresh).ok


def test_load_into_fresh_model_replaces_recipes(tmp_path: Path) -> None:
    m = Net()
    save(m, tmp_path / "c")
    other = _other_net()
    assert records(other)["lin.weight"].recipe != records(m)["lin.weight"].recipe
    load(other, tmp_path / "c")
    assert records(other)["lin.weight"].recipe == records(m)["lin.weight"].recipe
    assert records(other)["lin.weight"].basis is Basis.derived
    assert records(other)["lin.bias"].citation == "the zero vector"
    assert torch.equal(other.lin.weight, torch.full((3, 3), 0.5))
    assert arah.drift(other) == []


def test_tampered_tensor_refused(tmp_path: Path) -> None:
    save(Net(), tmp_path / "c")
    _rewrite_tensor(tmp_path / "c", "lin.weight", lambda t: t + 1)
    m = _other_net()
    before = _state(m)
    with pytest.raises(CheckpointError, match=r"lin\.weight"):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)


def test_tampered_manifest_recipe_refused(tmp_path: Path) -> None:
    save(Net(), tmp_path / "c")
    d = _manifest_dict(tmp_path / "c")
    d["records"]["lin.weight"]["recipe"]["base"]["params"]["value"] = 0.25
    _write_manifest(tmp_path / "c", d)
    m = _other_net()
    before = _state(m)
    with pytest.raises(CheckpointError, match=r"lin\.weight.*does not reproduce"):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)


def test_schema_mismatch_refused_and_model_untouched(tmp_path: Path) -> None:
    save(Net(), tmp_path / "c")

    class Wider(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(4), why="identity", author="alice")

    m = Wider()
    before = _state(m)
    with pytest.raises(CheckpointError, match="model class"):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)

    # same class, a different shape
    m2 = Net()
    m2.lin = nn.Linear(3, 2)
    author(
        m2,
        {
            "lin.weight": weight(full(0.5), why="x", shape=(2, 3)),
            "lin.bias": weight(zeros(), why="x", shape=(2,)),
        },
    )
    before2 = _state(m2)
    with pytest.raises(CheckpointError, match=r"lin\.weight.*shape"):
        load(m2, tmp_path / "c")
    _assert_unchanged(m2, before2)


def test_save_refuses_drift(tmp_path: Path) -> None:
    m = Net()
    with torch.no_grad():
        m.w.data.add_(1)
    with pytest.raises(DriftError, match=r"drift.*\['w'\]") as info:
        save(m, tmp_path / "c")
    assert info.value.code == "drift"
    assert info.value.path == "w"
    assert "re-author" in (info.value.hint or "")
    assert not (tmp_path / "c").exists()
    assert os.listdir(tmp_path) == []


def test_save_refuses_unauthored(tmp_path: Path) -> None:
    m = Net()
    m.extra = nn.Linear(2, 2)
    with pytest.raises(CheckpointError, match=r"extra\.weight.*author"):
        save(m, tmp_path / "c")
    assert os.listdir(tmp_path) == []


def test_tied_saved_once_and_restored(tmp_path: Path) -> None:
    m = Tied()
    man = save(m, tmp_path / "c")
    assert man.parameter_schema["enc.weight"]["aliases"] == ["dec.weight"]
    assert set(man.records) == {"enc.weight"}
    with safe_open(tmp_path / "c" / "weights.safetensors", framework="pt") as fh:
        assert set(fh.keys()) == {"enc.weight"}
    fresh = Tied()
    with torch.no_grad():
        fresh.enc.weight.add_(3)
    load(fresh, tmp_path / "c")
    assert fresh.dec.weight is fresh.enc.weight
    assert torch.equal(fresh.dec.weight, torch.eye(4))
    assert list(records(fresh)) == ["enc.weight"]

    # an untied target does not match the alias set
    class Untied(Tied):
        def __init__(self) -> None:
            super().__init__()
            self.dec.weight = nn.Parameter(torch.eye(4))
            author(self, "dec.weight", weight(eye(4), why="untied", author="alice"))

    u = Untied()
    d = _manifest_dict(tmp_path / "c")
    d["model_class"] = ckpt._class_name(u)
    _write_manifest(tmp_path / "c", d)
    before = _state(u)
    with pytest.raises(CheckpointError, match=r"alias|dec\.weight"):
        load(u, tmp_path / "c")
    _assert_unchanged(u, before)


def test_imported_blob_roundtrip(tmp_path: Path) -> None:
    t = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, 6.0]])
    m = Imp(t)
    man = save(m, tmp_path / "c")
    assert man.origin_summary == "contains-imported"
    (dg,) = man.imports
    assert man.imports[dg] == f"__arah_import__/{dg}"
    with safe_open(tmp_path / "c" / "weights.safetensors", framework="pt") as fh:
        assert set(fh.keys()) == {"a", "b", f"__arah_import__/{dg}"}
    fresh = Imp(torch.zeros(2, 3))
    load(fresh, tmp_path / "c")
    assert digest(fresh.a) == digest(m.a)
    assert records(fresh)["b"].origin == "imported"
    assert verify(fresh).ok


def test_existing_dir_requires_overwrite(tmp_path: Path) -> None:
    save(Net(), tmp_path / "c")
    with pytest.raises(CheckpointError, match="overwrite=True"):
        save(Net(), tmp_path / "c")


def test_interrupted_save_leaves_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(ckpt.os, "replace", boom)
    with pytest.raises(CheckpointError, match="disk on fire"):
        save(Net(), tmp_path / "c")
    assert os.listdir(tmp_path) == []


def test_interrupted_overwrite_keeps_old_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = save(Net(), tmp_path / "c")
    real = os.replace
    calls: list[int] = []

    def second_fails(src: Any, dst: Any) -> None:
        calls.append(1)
        if len(calls) == 2:  # the old dir moved aside; moving the new one in fails
            raise OSError("disk on fire")
        real(src, dst)

    monkeypatch.setattr(ckpt.os, "replace", second_fails)
    with pytest.raises(CheckpointError, match="disk on fire"):
        save(_other_net(), tmp_path / "c", overwrite=True)
    assert os.listdir(tmp_path) == ["c"]
    assert load(Net(), tmp_path / "c") == old


def test_interrupted_write_leaves_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(ckpt.os, "fsync", boom)
    with pytest.raises(CheckpointError, match="fsync failed"):
        save(Net(), tmp_path / "c")
    assert os.listdir(tmp_path) == []


def test_verify_detects_data_mutation() -> None:
    m = Net()
    assert verify(m) == VerifyReport(mismatched=[], not_portable=[], notes={})
    with torch.no_grad():
        m.w.data.add_(1)
    rep = verify(m)
    assert rep.mismatched == ["w"]
    assert not rep.ok
    # verify mutates nothing: drift still sees the change, records are untouched
    assert arah.drift(m) == ["w"]


def test_verify_notes_user_code() -> None:
    m = Fn()
    rep = verify(m)
    assert rep.ok
    assert rep.not_portable == ["r"]
    with torch.no_grad():
        m.r.data.add_(1)
    rep = verify(m)
    assert rep.mismatched == ["r"]
    assert rep.notes["r"] == (
        "recipe contains user_code (from_function); cross-machine bit-identity is not guaranteed"
    )
    assert not rep.ok


def test_loaded_claims_downgraded(tmp_path: Path) -> None:
    from arah.claims import _VERIFIER_TOKEN, Exactness

    verified = Claim._from_verified(
        "is identity", Exactness.exact, Status.checked, [{"test": 1}], None, _VERIFIER_TOKEN
    )

    class C(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(2), why="id", author="a", claims=[verified, exact("x")])

    m = C()
    save(m, tmp_path / "c")
    fresh = C()
    author(fresh, "w", weight(eye(2), why="id", author="a"))
    load(fresh, tmp_path / "c")
    claims = records(fresh)["w"].claims
    assert [c.status for c in claims] == [Status.heuristic, exact("x").status]
    assert claims[0].evidence[0]["unverified_since_load"]["status"] == "checked"


def test_manifest_is_canonical_json(tmp_path: Path) -> None:
    man = save(Net(), tmp_path / "c")
    text = (tmp_path / "c" / "manifest.json").read_text("utf-8")
    assert text == canonical_dumps(man.to_json())
    assert canonical_loads(text) == man.to_json()
    assert Manifest.from_json(man.to_json()) == man
    d = man.to_json()
    assert set(d) == {
        "format",
        "arah_version",
        "model_class",
        "parameter_schema",
        "records",
        "imports",
        "environment",
        "origin_summary",
        "weights_sha256",
        "user_code",
        "unchecked_allowed",
    }
    assert d["format"] == FORMAT == "arah-checkpoint-v1"
    assert d["model_class"] == f"{Net.__module__}:{Net.__qualname__}"
    assert set(d["environment"]) == {
        "python",
        "torch",
        "numpy",
        "safetensors",
        "arah",
        "platform",
        "byteorder",
    }
    assert d["parameter_schema"]["idx"] == {
        "kind": "buffer",
        "shape": [3],
        "dtype": "int64",
        "aliases": [],
        "requires_grad": False,
    }
    assert set(d["records"]["w"]) == {
        "recipe",
        "claims",
        "basis",
        "citation",
        "derivation",
        "origin",
        "value_digest",
        "kind",
    }
    assert d["origin_summary"] == "authored"
    assert d["user_code"] == []
    # a pretty-printed manifest is refused
    (tmp_path / "c" / "manifest.json").write_text(json.dumps(json.loads(text), indent=1))
    with pytest.raises(CheckpointError, match="canonical"):
        load(Net(), tmp_path / "c")


# --------------------------------------------------------------------------- more coverage


def test_overwrite_is_atomic_swap(tmp_path: Path) -> None:
    save(Net(), tmp_path / "c")
    m = _other_net()
    man = save(m, tmp_path / "c", overwrite=True)
    assert os.listdir(tmp_path) == ["c"]
    assert _manifest_dict(tmp_path / "c") == man.to_json()
    fresh = Net()
    load(fresh, tmp_path / "c")
    assert torch.equal(fresh.lin.weight, torch.eye(3))


def test_overwrite_refuses_non_checkpoint_dir(tmp_path: Path) -> None:
    target = tmp_path / "c"
    target.mkdir()
    (target / "precious.txt").write_text("keep me")
    with pytest.raises(CheckpointError, match="not an arah checkpoint"):
        save(Net(), target, overwrite=True)
    assert (target / "precious.txt").read_text() == "keep me"


def test_path_policy(tmp_path: Path) -> None:
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(CheckpointError, match="not a directory"):
        save(Net(), f, overwrite=True)
    with pytest.raises(CheckpointError, match="not a directory"):
        load(Net(), f)
    save(Net(), tmp_path / "real")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")
    with pytest.raises(CheckpointError, match="symlink"):
        save(Net(), link, overwrite=True)
    with pytest.raises(CheckpointError, match="symlink"):
        load(Net(), link)
    with pytest.raises(CheckpointError, match="parent"):
        save(Net(), tmp_path / "missing" / "c")
    with pytest.raises(CheckpointError, match="no checkpoint"):
        load(Net(), tmp_path / "nothing")


def test_from_function_roundtrip_then_unregistered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = Fn()
    man = save(m, tmp_path / "c")
    assert man.user_code == ("recipe._funcs:ramp",)
    fresh = Fn()
    with torch.no_grad():
        fresh.r.zero_()
    load(fresh, tmp_path / "c")
    assert torch.equal(fresh.r, m.r)

    monkeypatch.setattr(ext, "_FUNCTIONS", {})
    other = copy.deepcopy(fresh)
    with torch.no_grad():
        other.r.zero_()
    before = _state(other)
    with pytest.raises(CheckpointError, match=r"recipe\._funcs:ramp.*import"):
        load(other, tmp_path / "c")
    _assert_unchanged(other, before)


def test_cpu_load_restores_requires_grad(tmp_path: Path) -> None:
    class G(arah.Module):
        def __init__(self, rg: bool) -> None:
            super().__init__()
            self.w = weight(eye(2), why="id", author="a", requires_grad=rg)

    save(G(False), tmp_path / "c")
    g = G(True)
    d = _manifest_dict(tmp_path / "c")
    assert d["parameter_schema"]["w"]["requires_grad"] is False
    load(g, tmp_path / "c")
    assert g.w.requires_grad is False


# ---- hostile and tampered input: every case raises CheckpointError and mutates nothing


def _tamper_cases() -> dict[str, Callable[[Path], None]]:
    def manifest(f: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
        def go(p: Path) -> None:
            d = _manifest_dict(p)
            f(d)
            _write_manifest(p, d)

        return go

    def file(f: Callable[[dict[str, Any], bytes], tuple[dict[str, Any], bytes]]) -> Any:
        def go(p: Path) -> None:
            h, data = _read_st(p / "weights.safetensors")
            h, data = f(h, data)
            _write_st(p / "weights.safetensors", h, data)
            d = _manifest_dict(p)
            d["weights_sha256"] = ckpt._file_sha256(p / "weights.safetensors")
            _write_manifest(p, d)

        return go

    def set_digest(d: dict[str, Any]) -> None:
        d["records"]["w"]["value_digest"] = "0" * 64

    def extra_manifest_key(d: dict[str, Any]) -> None:
        d["surprise"] = 1

    def missing_manifest_key(d: dict[str, Any]) -> None:
        del d["environment"]

    def extra_record_key(d: dict[str, Any]) -> None:
        d["records"]["w"]["note"] = "x"

    def huge_shape(d: dict[str, Any]) -> None:
        d["parameter_schema"]["w"]["shape"] = [2**62, 2**62]

    def bad_name(d: dict[str, Any]) -> None:
        d["parameter_schema"]["../x"] = d["parameter_schema"].pop("w")
        d["records"]["../x"] = d["records"].pop("w")

    def bad_import_key(d: dict[str, Any]) -> None:
        d["imports"]["a" * 64] = "__arah_import__/../../etc"

    def wrong_format(d: dict[str, Any]) -> None:
        d["format"] = "arah-checkpoint-v2"

    def int_as_bool(d: dict[str, Any]) -> None:
        d["parameter_schema"]["w"]["requires_grad"] = 1

    def file_sha(d: dict[str, Any]) -> None:
        d["weights_sha256"] = "f" * 64

    def extra_tensor(h: dict[str, Any], data: bytes) -> tuple[dict[str, Any], bytes]:
        h["zz"] = {"dtype": "U8", "shape": [1], "data_offsets": [len(data), len(data) + 1]}
        return h, data + b"\x00"

    def missing_tensor(h: dict[str, Any], data: bytes) -> tuple[dict[str, Any], bytes]:
        lo, hi = h.pop("idx")["data_offsets"]
        for v in h.values():
            if isinstance(v, dict) and "data_offsets" in v and v["data_offsets"][0] >= hi:
                v["data_offsets"] = [x - (hi - lo) for x in v["data_offsets"]]
        return h, data[:lo] + data[hi:]

    def dtype_changed(h: dict[str, Any], data: bytes) -> tuple[dict[str, Any], bytes]:
        assert h["idx"]["dtype"] == "I64"
        h["idx"]["dtype"] = "F64"
        return h, data

    def huge_file_shape(h: dict[str, Any], data: bytes) -> tuple[dict[str, Any], bytes]:
        h["w"]["shape"] = [2**40, 2**40]
        return h, data

    def bad_file_key(h: dict[str, Any], data: bytes) -> tuple[dict[str, Any], bytes]:
        h["../escape"] = h.pop("idx")
        return h, data

    def truncate(p: Path) -> None:
        raw = (p / "weights.safetensors").read_bytes()
        (p / "weights.safetensors").write_bytes(raw[:-5])
        d = _manifest_dict(p)
        d["weights_sha256"] = ckpt._file_sha256(p / "weights.safetensors")
        _write_manifest(p, d)

    def truncate_keep_sha(p: Path) -> None:
        raw = (p / "weights.safetensors").read_bytes()
        (p / "weights.safetensors").write_bytes(raw[:-5])

    def extra_file(p: Path) -> None:
        (p / "notes.txt").write_text("hi")

    def not_utf8(p: Path) -> None:
        (p / "manifest.json").write_bytes(b"\xff\xfe")

    def recipe_and_digest(d: dict[str, Any]) -> None:
        # a consistent lie in the manifest: a new recipe and its digest, old tensor bytes
        d["records"]["w"]["recipe"]["base"] = {"kind": "zeros", "params": {"shape": None}}

    return {
        "manifest digest changed": manifest(set_digest),
        "extra manifest key": manifest(extra_manifest_key),
        "missing manifest key": manifest(missing_manifest_key),
        "extra record key": manifest(extra_record_key),
        "huge declared shape": manifest(huge_shape),
        "path traversal name": manifest(bad_name),
        "path traversal import key": manifest(bad_import_key),
        "wrong format": manifest(wrong_format),
        "int for bool": manifest(int_as_bool),
        "weights_sha256 changed": manifest(file_sha),
        "recipe changed": manifest(recipe_and_digest),
        "extra tensor": file(extra_tensor),
        "missing tensor": file(missing_tensor),
        "dtype changed in file": file(dtype_changed),
        "huge shape in file": file(huge_file_shape),
        "bad key in file": file(bad_file_key),
        "truncated file": truncate,
        "truncated file, stale sha": truncate_keep_sha,
        "extra file": extra_file,
        "manifest not utf-8": not_utf8,
    }


_EXPECT = {
    "manifest digest changed": r"'w'",
    "extra manifest key": r"surprise",
    "missing manifest key": r"environment",
    "extra record key": r"note",
    "huge declared shape": r"'w'",
    "path traversal name": r"\.\./x",
    "path traversal import key": r"imports",
    "wrong format": r"format",
    "int for bool": r"requires_grad",
    "weights_sha256 changed": r"weights_sha256",
    "recipe changed": r"'w'",
    "extra tensor": r"zz",
    "missing tensor": r"idx",
    "dtype changed in file": r"idx",
    "huge shape in file": r"weights\.safetensors|'w'",
    "bad key in file": r"\.\./escape|idx",
    "truncated file": r"weights\.safetensors",
    "truncated file, stale sha": r"weights_sha256",
    "extra file": r"notes\.txt",
    "manifest not utf-8": r"UTF-8",
}


@pytest.mark.parametrize("case", sorted(_tamper_cases()))
def test_hostile_input_refused_and_model_untouched(tmp_path: Path, case: str) -> None:
    save(Net(), tmp_path / "c")
    _tamper_cases()[case](tmp_path / "c")
    m = _other_net()
    before = _state(m)
    with pytest.raises(CheckpointError, match=_EXPECT[case]) as info:
        load(m, tmp_path / "c")
    assert isinstance(info.value, ArahError)
    _assert_unchanged(m, before)


def test_tampered_import_blob_refused(tmp_path: Path) -> None:
    man = save(Imp(), tmp_path / "c")
    (dg,) = man.imports
    _rewrite_tensor(tmp_path / "c", f"__arah_import__/{dg}", lambda t: t * 2)
    m = Imp(torch.ones(2, 3))
    before = _state(m)
    with pytest.raises(CheckpointError, match=dg):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)


def test_unused_import_refused(tmp_path: Path) -> None:
    man = save(Imp(), tmp_path / "c")
    (dg,) = man.imports
    d = _manifest_dict(tmp_path / "c")
    for name in ("a", "b"):  # point both records at a non-imported recipe of the same value
        d["records"][name]["recipe"]["base"] = {
            "kind": "literal",
            "params": {"values": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]},
        }
        d["records"][name]["origin"] = "authored"
    d["origin_summary"] = "authored"
    _write_manifest(tmp_path / "c", d)
    with pytest.raises(CheckpointError, match=dg):
        load(Imp(), tmp_path / "c")


def test_manifest_from_json_strict(tmp_path: Path) -> None:
    man = save(Net(), tmp_path / "c")
    good = man.to_json()
    with pytest.raises(CheckpointError, match="exactly"):
        Manifest.from_json({**good, "x": 1})
    bad = copy.deepcopy(good)
    bad["records"]["w"]["origin"] = "imported"
    with pytest.raises(CheckpointError, match=r"origin"):
        Manifest.from_json(bad)
    bad = copy.deepcopy(good)
    bad["user_code"] = ["b:c", "a:b"]
    with pytest.raises(CheckpointError, match="sorted"):
        Manifest.from_json(bad)
    with pytest.raises(CheckpointError):
        Manifest.from_json([])  # type: ignore[arg-type]


def test_save_refuses_bad_names(tmp_path: Path) -> None:
    m = Net()
    m.register_buffer("we/ird", torch.zeros(1))
    author(m, "we/ird", buffer(zeros(), why="x", shape=(1,)))
    with pytest.raises(CheckpointError, match="we/ird"):
        save(m, tmp_path / "c")
    assert os.listdir(tmp_path) == []


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_save_and_load(tmp_path: Path) -> None:
    m = Imp().to("cuda")
    t = Tied().to("cuda")
    save(m, tmp_path / "m")
    save(t, tmp_path / "t")
    fresh = Imp(torch.ones(2, 3)).to("cuda")
    load(fresh, tmp_path / "m")
    assert fresh.a.device.type == "cuda"
    assert digest(fresh.a) == digest(m.a)
    ft = Tied().to("cuda")
    load(ft, tmp_path / "t")
    assert ft.dec.weight is ft.enc.weight
    assert ft.enc.weight.device.type == "cuda"
    assert verify(ft).ok


class Big(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(full(0.5), why="big", author="a", shape=(10_000, 1_000))


def test_big_model_save_streams_in_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = Big()  # 1e7 float32 parameters, 40 MB
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 1 << 20)
    walks: list[list[int]] = []  # digest() walks the bytes through the same function
    real = tensor_id.byte_chunks

    def counting(t: torch.Tensor) -> Iterator[memoryview]:
        walk: list[int] = []
        walks.append(walk)
        for chunk in real(t):
            walk.append(chunk.nbytes)
            yield chunk

    monkeypatch.setattr(tensor_id, "byte_chunks", counting)
    save(m, tmp_path / "c")
    assert max(max(w) for w in walks if w) <= 1 << 20
    sizes = walks[-1]  # the writer's walk is the last one
    assert sum(sizes) == m.w.numel() * m.w.element_size()
    assert len(sizes) == -(-sum(sizes) // (1 << 20))
    fresh = Big()
    load(fresh, tmp_path / "c")
    assert digest(fresh.w) == digest(m.w)


_RSS_SCRIPT = r"""
import sys
from pathlib import Path

import arah
from arah import tensor_id
from arah.checkpoint import load, save
from arah.module import weight
from arah.recipe import full

tensor_id.CHUNK_BYTES = 1 << 20
NO_PEAK_RESET = "ARAH-SKIP-NO-PEAK-RSS-RESET"


class Big(arah.Module):
    def __init__(self):
        super().__init__()
        self.w = weight(full(0.5), why="big", author="a", shape=(10_000, 1_000))


def kib(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise RuntimeError(field)


def reset_peak():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


try:  # peak-RSS reset needs Linux /proc; tell the parent to skip otherwise
    reset_peak()
    kib("VmRSS")
except (OSError, RuntimeError):
    print(NO_PEAK_RESET)
    sys.exit(0)

out = Path(sys.argv[1]) / "c"
m = Big()
reset_peak()
base = kib("VmRSS")
save(m, out)
save_delta = kib("VmHWM") - base
fresh = Big()
reset_peak()
base = kib("VmRSS")
load(fresh, out)
load_delta = kib("VmHWM") - base
recipe = arah.records(fresh)["w"].recipe
reset_peak()
base = kib("VmRSS")
recipe.materialize()
rebuild_delta = kib("VmHWM") - base
print(save_delta * 1024, load_delta * 1024, rebuild_delta * 1024)
"""


def test_big_model_rss(tmp_path: Path) -> None:
    """Peak RSS growth, measured in a fresh process (torch allocations included)."""
    size = 10_000 * 1_000 * 4
    out = subprocess.run(
        [sys.executable, "-c", _RSS_SCRIPT, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if out.stdout.strip() == "ARAH-SKIP-NO-PEAK-RSS-RESET":
        pytest.skip("cannot reset peak RSS here (needs a writable /proc/self/clear_refs)")
    save_delta, load_delta, rebuild_delta = map(int, out.stdout.split())
    # save streams 1 MiB chunks: far below one copy of the model
    assert save_delta < size // 2, save_delta
    # load's peak is the recipe rebuild (Recipe.materialize, not optimized here) plus at
    # most the stored copy, the mapped file pages and a re-read: never a copy per tensor
    assert load_delta < rebuild_delta + 3 * size, (load_delta, rebuild_delta)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_big_model_cuda_memory(tmp_path: Path) -> None:
    m = Big().to("cuda")
    size = m.w.numel() * m.w.element_size()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    save(m, tmp_path / "c")
    fresh = Big().to("cuda")
    load(fresh, tmp_path / "c")
    torch.cuda.synchronize()
    # only the fresh model's own tensor is added on the device: no device-side copies
    assert torch.cuda.max_memory_allocated() - base <= size + 4 * 1024 * 1024
    assert digest(fresh.w) == digest(m.w)


# --------------------------------------------------------------------------- fix round 1


_DTYPES = [
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
    *(
        getattr(torch, n)
        for n in (
            "uint64",
            "uint32",
            "uint16",
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
        )
        if hasattr(torch, n)
    ),
]


class Mixed(arah.Module):
    """One odd-length buffer per dtype, declared smallest first, to stress alignment."""

    def __init__(self) -> None:
        super().__init__()
        for i, dt in enumerate(reversed(_DTYPES)):
            setattr(self, f"b{i}", buffer(literal([1.0, 0.0, 1.0]), why="x", dtype=dt))


def _mixed_checkpoint(tmp_path: Path) -> Path:
    m = Mixed()
    m.w = weight(imported(torch.arange(5, dtype=torch.float32), "odd"), why="x", author="a")
    save(m, tmp_path / "c")
    ours = tmp_path / "c" / "weights.safetensors"
    return ours


def test_data_section_aligned(tmp_path: Path) -> None:
    """Every tensor starts at a multiple of its itemsize, whatever the safetensors version."""
    ours = _mixed_checkpoint(tmp_path)
    header, _ = _read_st(ours)
    by_name = {v: k for k, v in ckpt._ST_DTYPE.items()}
    for key, v in header.items():
        if key == "__metadata__":
            continue
        itemsize = by_name[v["dtype"]].itemsize
        assert v["data_offsets"][0] % itemsize == 0, (key, v)


# safetensors versions whose save_file layout (dtype rank order) arah's writer reproduces.
_TESTED_SAFETENSORS = ((0, 8),)


def test_byte_identical_to_save_file_for_tested_versions(tmp_path: Path) -> None:
    import safetensors
    from safetensors.torch import save_file

    major, minor = (int(x) for x in safetensors.__version__.split(".")[:2])
    if (major, minor) not in _TESTED_SAFETENSORS:
        pytest.skip(
            f"byte-identity with save_file is tested for safetensors {_TESTED_SAFETENSORS} "
            f"only; this is {safetensors.__version__} (alignment is still tested)"
        )
    ours = _mixed_checkpoint(tmp_path)
    with safe_open(ours, framework="pt") as fh:
        tensors = {k: fh.get_tensor(k) for k in fh.keys()}  # noqa: SIM118
        meta = fh.metadata()
    ref = tmp_path / "ref.safetensors"
    save_file(tensors, ref, metadata=meta)
    assert ours.read_bytes() == ref.read_bytes()


def test_tampered_from_function_kwargs_refused(tmp_path: Path) -> None:
    save(Fn(), tmp_path / "c")
    d = _manifest_dict(tmp_path / "c")
    d["records"]["r"]["recipe"]["base"]["params"]["kwargs"]["step"] = "x"
    _write_manifest(tmp_path / "c", d)
    m = Fn()
    before = _state(m)
    with pytest.raises(CheckpointError, match=r"records\['r'\]\.recipe.*raised TypeError"):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)


class NP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2, bias=False)
        self.register_buffer("cache", torch.zeros(3), persistent=False)


def test_recorded_non_persistent_buffer_loads_into_fresh_instance(tmp_path: Path) -> None:
    m = NP()
    author(
        m,
        {
            "lin.weight": weight(eye(2), why="id", author="a"),
            "cache": buffer(full(2.0), why="c", author="a", shape=(3,), persistent=False),
        },
    )
    man = save(m, tmp_path / "c")
    assert "cache" in man.parameter_schema
    fresh = NP()  # cache is unrecorded here
    load(fresh, tmp_path / "c")
    assert torch.equal(fresh.cache, torch.full((3,), 2.0))
    assert set(records(fresh)) == {"lin.weight", "cache"}


def test_fsync_after_swap_failure_is_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(Net(), tmp_path / "c")
    real = ckpt._fsync_dir

    def fail_parent(p: Path) -> None:
        if p == tmp_path:
            raise OSError("parent fsync failed")
        real(p)

    monkeypatch.setattr(ckpt, "_fsync_dir", fail_parent)
    with pytest.raises(CheckpointError, match=r"new checkpoint is in place.*arah-old-"):
        save(_other_net(), tmp_path / "c", overwrite=True)
    monkeypatch.undo()
    fresh = Net()
    load(fresh, tmp_path / "c")
    assert torch.equal(fresh.lin.weight, torch.eye(3))  # the new one is in place


def test_double_fault_names_old_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save(Net(), tmp_path / "c")
    real = os.replace
    calls: list[int] = []

    def only_first(src: Any, dst: Any) -> None:
        calls.append(1)
        if len(calls) > 1:
            raise OSError(f"rename {len(calls)} failed")
        real(src, dst)

    monkeypatch.setattr(ckpt.os, "replace", only_first)
    with pytest.raises(CheckpointError, match=r"restoring the previous one failed.*\.c\.arah-old-"):
        save(_other_net(), tmp_path / "c", overwrite=True)
    monkeypatch.undo()
    left = os.listdir(tmp_path)
    assert len(left) == 1  # the temp dir was removed
    assert left[0].startswith(".c.arah-old-")
    with pytest.raises(CheckpointError, match=r"no checkpoint.*\.c\.arah-old-.*rename"):
        load(Net(), tmp_path / "c")


def test_stale_records_refused(tmp_path: Path) -> None:
    class N2(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2, bias=False)
            author(self, "lin.weight", weight(eye(2), why="id", author="a"))

    save(N2(), tmp_path / "c")
    m = N2()
    m.lin.extra = nn.Parameter(torch.zeros(1))
    author(m, "lin.extra", weight(zeros(), why="x", author="a", shape=(1,)))
    del m.lin.extra  # a plain nn.Module keeps the record
    before = _state(m)
    with pytest.raises(CheckpointError, match=r"no longer exist: \['lin\.extra'\]"):
        load(m, tmp_path / "c")
    _assert_unchanged(m, before)


def test_commit_phase_digest_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save(Net(), tmp_path / "c")
    real = ckpt._get
    seen: dict[str, int] = {}

    def second_read_differs(f: Any, key: str) -> torch.Tensor:
        seen[key] = seen.get(key, 0) + 1
        t = real(f, key)
        return t + 1 if key == "w" and seen[key] == 2 else t

    monkeypatch.setattr(ckpt, "_get", second_read_differs)
    with pytest.raises(CheckpointError, match=r"changed while loading: 'w'"):
        load(Net(), tmp_path / "c")


def test_invalid_paths_raise_checkpoint_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not a valid file system path"):
        save(Net(), str(tmp_path / "a\x00b"))
    with pytest.raises(CheckpointError, match="not a valid file system path"):
        load(Net(), str(tmp_path / "a\x00b"))


def test_header_limit_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_io, "ST_MAX_HEADER_BYTES", 64)
    with pytest.raises(CheckpointError, match="safetensors header would be"):
        save(Net(), tmp_path / "c")
    assert os.listdir(tmp_path) == []


# dtypes safetensors can store that arah deliberately does not map: recipes are real-valued.
_UNMAPPED_ON_PURPOSE = {torch.complex64}


def test_every_safetensors_dtype_is_mapped() -> None:
    import safetensors.torch as st

    types = getattr(st, "_TYPES", None)
    assert isinstance(types, dict), (
        "safetensors.torch._TYPES is gone; update this test to the new dtype table"
    )
    for name, dtype in types.items():
        if dtype is None or dtype in _UNMAPPED_ON_PURPOSE:
            continue
        assert ckpt._ST_DTYPE.get(dtype) == name, (
            f"safetensors stores {dtype} as {name!r} but arah's _ST_DTYPE maps it to "
            f"{ckpt._ST_DTYPE.get(dtype)!r}; add it to _ST_DTYPE and _ST_ORDER"
        )
    assert set(ckpt._ST_ORDER) == set(ckpt._ST_DTYPE.values())


def test_rebuild_crash_wrapped_and_model_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arah.recipe import Recipe

    save(Net(), tmp_path / "c")

    def crash(self: Recipe, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("out of memory")

    m = _other_net()
    before = _state(m)
    monkeypatch.setattr(Recipe, "materialize", crash)
    with pytest.raises(
        CheckpointError,
        match=r"records\['\w+'\]\.recipe: cannot be rebuilt: "
        r"RuntimeError: out of memory",
    ) as info:
        load(m, tmp_path / "c")
    assert isinstance(info.value.__cause__, RuntimeError)
    monkeypatch.undo()
    _assert_unchanged(m, before)


# --------------------------------------------------------------------------- unchecked state


class Loose(arah.Module):
    """Forward depends on state with no record: a plain tensor, a non-persistent buffer and
    a tensor held in a list (the review probe)."""

    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(2), why="identity", author="a")
        self.temp = torch.tensor(25.0)
        self.register_buffer("cache", torch.ones(2), persistent=False)
        self.extras = [torch.ones(2)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.w) * self.temp * self.cache * self.extras[0]


@pytest.mark.parametrize("name", ["temp", "cache", "extras[0]"])
def test_unchecked_state_fails_audit_and_save(tmp_path: Path, name: str) -> None:
    m = Loose()
    rep = arah.audit(m)
    assert rep.unchecked_state == ["cache", "temp", "extras[0]"]
    assert not rep.ok
    others = [n for n in rep.unchecked_state if n != name]
    with pytest.raises(CheckpointError, match="unchecked state") as info:
        save(m, tmp_path / "c", allow_unchecked=others)  # every name but one: refused
    assert info.value.code == "checkpoint.unchecked_state"
    assert name in str(info.value)
    assert os.listdir(tmp_path) == []


def test_unchecked_state_allowed_is_recorded(tmp_path: Path) -> None:
    m = Loose()
    names = ["temp", "extras[0]", "cache"]
    man = save(m, tmp_path / "c", allow_unchecked=names)
    assert man.unchecked_allowed == ("cache", "extras[0]", "temp")
    d = canonical_loads((tmp_path / "c" / "manifest.json").read_text("utf-8"))
    assert d["unchecked_allowed"] == ["cache", "extras[0]", "temp"]
    fresh = Loose()
    assert load(fresh, tmp_path / "c").unchecked_allowed == ("cache", "extras[0]", "temp")


def test_allow_unchecked_rejects_unknown_and_bad_names(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match=r"not unchecked state.*\['nope'\]|\['nope'\]"):
        save(Loose(), tmp_path / "c", allow_unchecked=["temp", "cache", "extras[0]", "nope"])
    with pytest.raises(CheckpointError, match="sequence of names"):
        save(Loose(), tmp_path / "c", allow_unchecked="temp")  # type: ignore[arg-type]
    with pytest.raises(CheckpointError, match="non-empty string"):
        save(Loose(), tmp_path / "c", allow_unchecked=[""])
    assert os.listdir(tmp_path) == []


def test_manifest_unchecked_allowed_is_strict(tmp_path: Path) -> None:
    man = save(Net(), tmp_path / "c")
    assert man.unchecked_allowed == ()
    for bad in (["b", "a"], ["a", "a"], [""], [3], "a"):
        d = man.to_json()
        d["unchecked_allowed"] = bad
        with pytest.raises(CheckpointError, match="unchecked_allowed"):
            Manifest.from_json(d)


# --------------------------------------------------------------------------- origin


class Computed(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.r = weight(from_function(_funcs.ramp, (2, 3)), why="looks written", author="bob")
        self.e = weight(eye(2), why="identity", author="bob")


class ComputedAndImported(Computed):
    def __init__(self) -> None:
        super().__init__()
        self.i = weight(imported(torch.ones(2), "donor"), why="copied", author="bob")
        # imported wins over computed for one record
        self.both = weight(
            imported(torch.zeros(2, 3), "donor2") + from_function(_funcs.ramp, (2, 3)),
            why="both",
            author="bob",
        )


def test_user_code_is_computed_not_authored(tmp_path: Path) -> None:
    m = Computed()
    assert arah.audit(m).origins == {"r": "computed", "e": "authored"}
    man = save(m, tmp_path / "c")
    assert man.origin_summary == "contains-computed"
    assert man.records["r"]["origin"] == "computed"
    load(Computed(), tmp_path / "c")
    d = man.to_json()
    d["records"]["r"]["origin"] = "authored"
    d["origin_summary"] = "authored"
    _write_manifest(tmp_path / "c", d)
    with pytest.raises(CheckpointError, match=r"origin.*computed"):
        load(Computed(), tmp_path / "c")


def test_origin_summary_three_valued(tmp_path: Path) -> None:
    m = ComputedAndImported()
    assert arah.audit(m).origins == {
        "r": "computed",
        "e": "authored",
        "i": "imported",
        "both": "imported",
    }
    man = save(m, tmp_path / "c")
    assert man.origin_summary == "contains-computed-and-imported"
    d = man.to_json()
    d["origin_summary"] = "contains-imported"
    with pytest.raises(CheckpointError, match="contains-computed-and-imported"):
        Manifest.from_json(d)
    assert save(Imp(), tmp_path / "i").origin_summary == "contains-imported"
    assert save(Net(), tmp_path / "n").origin_summary == "authored"


# --------------------------------------------------------------------------- budget


class Wide(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(zeros(), why="zeros", author="a", shape=(512, 512))


def test_crafted_manifest_over_budget_refused_before_any_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arah.recipe.cost as cost_mod
    from arah.recipe import Add, Construction, EvalBudget
    from arah.recipe.base import to_json

    monkeypatch.setattr(cost_mod, "DEFAULT_OPS_FLOOR", 0)  # the per-record ops limit itself
    man = save(Wide(), tmp_path / "c")
    d = man.to_json()
    # 60 zero terms: the same values, but ~60 passes over 262144 elements
    d["records"]["w"]["recipe"]["base"] = to_json(Add(tuple(zeros() for _ in range(60))))
    _write_manifest(tmp_path / "c", d)
    evaluated: list[str] = []
    real = Construction.evaluate

    def counting(self: Construction, shape: tuple[int, ...]) -> torch.Tensor:
        evaluated.append(self.kind)
        return real(self, shape)

    m = Wide()
    monkeypatch.setattr(Construction, "evaluate", counting)
    before = _state(m)
    with pytest.raises(arah.errors.CheckpointBudgetError, match="element operations") as info:
        load(m, tmp_path / "c")
    assert info.value.path == "records['w'].recipe"
    assert evaluated == []
    _assert_unchanged(m, before)
    load(m, tmp_path / "c", budget=EvalBudget.unlimited())  # deliberate: allowed
    assert evaluated
    evaluated.clear()
    with pytest.raises(CheckpointError) as vinfo:  # either handler catches it
        verify(m)
    assert isinstance(vinfo.value, arah.errors.BudgetError)
    assert vinfo.value.path == "records['w'].recipe"
    assert evaluated == []
    assert verify(m, budget=EvalBudget.unlimited()).ok


def test_load_checks_every_budget_before_any_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arah.recipe import Add, EvalBudget, Recipe
    from arah.recipe.base import to_json

    class Two(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = weight(zeros(), why="zeros", author="a", shape=(512, 512))
            self.b = weight(zeros(), why="zeros", author="a", shape=(512, 512))

    import arah.recipe.cost as cost_mod

    monkeypatch.setattr(cost_mod, "DEFAULT_OPS_FLOOR", 0)
    man = save(Two(), tmp_path / "c")
    d = man.to_json()
    d["records"]["b"]["recipe"]["base"] = to_json(Add(tuple(zeros() for _ in range(60))))
    _write_manifest(tmp_path / "c", d)
    rebuilt: list[str] = []
    real = Recipe.materialize

    def counting(self: Recipe, *, budget: EvalBudget | None = None) -> torch.Tensor:
        rebuilt.append(self.why)
        return real(self, budget=budget)

    fresh = Two()
    monkeypatch.setattr(Recipe, "materialize", counting)
    with pytest.raises(arah.errors.BudgetError, match=r"records\['b'\]"):
        load(fresh, tmp_path / "c")
    assert rebuilt == []  # 'a' comes first and is cheap, but was not rebuilt either


# --------------------------------------------------------------------------- import sharing


class SharedBlob(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        imp = imported(torch.arange(64.0).reshape(8, 8), source="donor.safetensors:layer0")
        for i in range(4):
            setattr(self, f"w{i}", weight(imp, why="copy donor", author="a"))


def test_load_shares_one_copy_of_a_blob(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The review probe: four records using one blob held four private copies after load."""
    m = SharedBlob()
    ptrs = {r.recipe.base._stored().data_ptr() for r in records(m).values()}
    assert len(ptrs) == 1
    save(m, tmp_path / "c")
    reads: list[str] = []
    real = ckpt._get

    def counting(f: Any, key: str) -> torch.Tensor:
        reads.append(key)
        return real(f, key)

    monkeypatch.setattr(ckpt, "_get", counting)
    fresh = SharedBlob()
    load(fresh, tmp_path / "c")
    assert sum(k.startswith(ckpt.IMPORT_PREFIX) for k in reads) == 1
    ptrs = {r.recipe.base._stored().data_ptr() for r in records(fresh).values()}
    assert len(ptrs) == 1
    assert verify(fresh).ok


# --------------------------------------------------------------------------- overlay ops


class Edited(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        from arah.recipe import Recipe

        r = Recipe.of(eye(4), why="identity", author="a")
        r = r.overlay((0, slice(None)), full(0.5), why="damp", author="b", op="mul")
        r = r.overlay(
            (slice(None), 3),
            full(0.25),
            why="bias",
            author="c",
            op="add",
            basis=Basis.derived,
            derivation="from the claim below",
            claims=[exact("adds a quarter")],
        )
        self.w = weight(r)


def test_overlay_ops_and_provenance_round_trip(tmp_path: Path) -> None:
    m = Edited()
    man = save(m, tmp_path / "c")
    ov = man.records["w"]["recipe"]["overlays"]
    assert [o["op"] for o in ov] == ["mul", "add"]
    assert ov[1]["basis"] == "derived"
    fresh = Edited()
    load(fresh, tmp_path / "c")
    assert records(fresh)["w"] == records(m)["w"]
    assert torch.equal(fresh.w, m.w)
    assert verify(fresh).ok


def test_manifest_record_kind_must_match_schema(tmp_path: Path) -> None:
    man = save(Net(), tmp_path / "c")
    d = man.to_json()
    d["records"]["w"]["kind"] = "buffer"
    with pytest.raises(CheckpointError, match=r"records\['w'\]\.kind") as info:
        Manifest.from_json(d)
    assert info.value.code == "checkpoint.invalid"
    assert info.value.path == "records['w'].kind"


def test_aggregate_ops_cap_refuses_many_records_before_any_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each record is within its own limit, but together they exceed the aggregate cap."""
    import arah.recipe.cost as cost_mod
    from arah.recipe import Add, Construction, EvalBudget
    from arah.recipe.base import to_json

    class Many(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            for i in range(8):
                setattr(self, f"w{i}", weight(zeros(), why="z", author="a", shape=(256, 256)))

    man = save(Many(), tmp_path / "c")
    d = man.to_json()
    for i in range(8):
        d["records"][f"w{i}"]["recipe"]["base"] = to_json(Add(tuple(zeros() for _ in range(40))))
    _write_manifest(tmp_path / "c", d)
    per_record = Recipe.from_json(d["records"]["w0"]["recipe"]).cost().element_ops
    # stand-in floor so the test stays small: one record fits, eight do not
    monkeypatch.setattr(cost_mod, "AGGREGATE_OPS_FLOOR", 4 * per_record)
    m = Many()
    evaluated: list[str] = []
    real = Construction.evaluate
    monkeypatch.setattr(
        Construction, "evaluate", lambda self, s: evaluated.append(self.kind) or real(self, s)
    )
    with pytest.raises(arah.errors.CheckpointBudgetError, match="aggregate limit") as info:
        load(m, tmp_path / "c")
    assert info.value.path == "records"
    assert isinstance(info.value, arah.errors.BudgetError)
    assert evaluated == []
    load(m, tmp_path / "c", budget=EvalBudget(element_ops=10**12))  # explicit per-record limit
    evaluated.clear()
    with pytest.raises(arah.errors.BudgetError, match="aggregate limit"):
        verify(m)
    assert evaluated == []


def test_import_cache_hit_returns_a_private_clone() -> None:
    from arah.recipe import ImportCache

    blob = torch.arange(4.0)
    cache = ImportCache(lambda dg: blob.clone())
    d = imported(blob, "x").params()["digest"]
    rec = Recipe.of(imported(blob, "x"), why="w", author="a")
    first = Recipe.from_json(rec.to_json(), resolve_import=cache)
    got = cache(d)
    got.add_(100)  # a caller corrupting what it was handed
    second = Recipe.from_json(rec.to_json(), resolve_import=cache)
    assert torch.equal(first.materialize(), blob)
    assert torch.equal(second.materialize(), blob)
    assert first.base._stored().data_ptr() == second.base._stored().data_ptr()


def test_load_deeply_nested_json_raises_checkpoint_error(tmp_path: Path) -> None:
    """Deeply nested JSON in manifest.json or weights.safetensors raises CheckpointError,
    never raw RecursionError."""
    import hashlib
    import struct

    save(Net(), tmp_path / "c1")
    (tmp_path / "c1" / "manifest.json").write_bytes((b"[" * 20_000) + (b"]" * 20_000))
    with pytest.raises(CheckpointError, match="not canonical JSON"):
        load(Net(), tmp_path / "c1")

    save(Net(), tmp_path / "c2")
    nested = (b"[" * 20_000) + (b"]" * 20_000)
    raw_st = struct.pack("<Q", len(nested)) + nested
    (tmp_path / "c2" / "weights.safetensors").write_bytes(raw_st)
    d = _manifest_dict(tmp_path / "c2")
    d["weights_sha256"] = hashlib.sha256(raw_st).hexdigest()
    _write_manifest(tmp_path / "c2", d)
    with pytest.raises(CheckpointError, match="not a readable safetensors file"):
        load(Net(), tmp_path / "c2")


def test_save_warns_on_nonportable_classes_and_can_silence(tmp_path: Path) -> None:
    import warnings

    # Module-level importable class emits no warning.
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        save(Net(), tmp_path / "portable")
    assert not [w for w in caught_ok if issubclass(w.category, UserWarning)]

    # Local function-scoped class (<locals>) warns unless allow_nonportable_class=True.
    class LocalNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(2), why="local identity", author="alice")

    with pytest.warns(UserWarning, match=r"non-portable.*<locals>"):
        save(LocalNet(), tmp_path / "local_warn")

    with warnings.catch_warnings(record=True) as caught_silenced:
        warnings.simplefilter("always")
        save(LocalNet(), tmp_path / "local_silent", allow_nonportable_class=True)
    assert not [w for w in caught_silenced if issubclass(w.category, UserWarning)]

    # __main__-scoped class warns unless allow_nonportable_class=True.
    MainNet = type(
        "MainNet",
        (arah.Module,),
        {
            "__module__": "__main__",
            "__qualname__": "MainNet",
            "__init__": lambda self: (
                arah.Module.__init__(self),
                setattr(self, "w", weight(eye(2), why="main identity", author="alice")),
            )[-1],
        },
    )
    with pytest.warns(UserWarning, match=r"non-portable.*__main__:MainNet"):
        save(MainNet(), tmp_path / "main_warn")

    with warnings.catch_warnings(record=True) as caught_main_silenced:
        warnings.simplefilter("always")
        save(MainNet(), tmp_path / "main_silent", allow_nonportable_class=True)
    assert not [w for w in caught_main_silenced if issubclass(w.category, UserWarning)]

    with pytest.raises(CheckpointError, match="allow_nonportable_class"):
        save(Net(), tmp_path / "bad_flag", allow_nonportable_class="yes")  # type: ignore[arg-type]
