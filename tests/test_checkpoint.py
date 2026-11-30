"""Checkpoints: atomic save, strict self-verifying load, verify."""

from __future__ import annotations

import copy
import json
import os
import struct
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from torch import nn

import arah
from arah import checkpoint as ckpt
from arah._canonical import canonical_dumps, canonical_loads
from arah.checkpoint import FORMAT, Manifest, VerifyReport, load, save, verify
from arah.claims import Claim, Status, exact
from arah.errors import ArahError, CheckpointError
from arah.module import Basis, author, buffer, records, weight
from arah.recipe import external as ext
from arah.recipe import eye, from_function, full, imported, literal, zeros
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
        k: (r.recipe.to_json(), [c.to_json() for c in r.claims], r.digest)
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
    with pytest.raises(CheckpointError, match=r"drift.*\['w'\]"):
        save(m, tmp_path / "c")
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
        "digest",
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
        d["records"]["w"]["digest"] = "0" * 64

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


def test_big_model_cpu_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = Big()  # 1e7 float32 parameters, 40 MB
    tracemalloc.start()
    try:
        save(m, tmp_path / "c")
        fresh = Big()
        load(fresh, tmp_path / "c")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Python-heap allocations stay far below the model size: tensors are streamed in
    # chunks, never copied into one bytes object.
    assert peak < 16 * 1024 * 1024
    assert digest(fresh.w) == digest(m.w)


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
