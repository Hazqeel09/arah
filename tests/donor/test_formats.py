"""Donor format readers: safetensors headers, the restricted pickle walker, torch zip and
TorchScript archives. Hostile inputs must be refused or read as inert placeholders with
nothing imported or called."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import pickle
import pickletools
import struct
import sys
import time
import warnings
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from safetensors import safe_open
from safetensors.torch import save_file

from arah.donor import _pickle, _safetensors, _torchzip
from arah.donor._pickle import (
    DEFAULT_BUDGET,
    Opaque,
    OpaqueObject,
    PickledOrderedDict,
    StorageRef,
    StorageTag,
    TensorRef,
    WalkBudget,
    walk_pickle,
)
from arah.donor._safetensors import TensorInfo, read_index, read_safetensors_header
from arah.donor._torchzip import TorchArchive, read_torch_zip
from arah.errors import ArahError, DonorError, UnsafeFormatError

from . import fixtures as fx

# --------------------------------------------------------------------------- helpers


@pytest.fixture
def fd_of() -> Iterator[Any]:
    fds: list[int] = []

    def open_fd(path: Path) -> int:
        fd = os.open(path, os.O_RDONLY)
        fds.append(fd)
        return fd

    yield open_fd
    for fd in fds:
        os.close(fd)


def no_pid(pid: object) -> object:
    raise AssertionError(f"unexpected persistent id {pid!r}")


def storage_pid(pid: object) -> object:
    """A persistent_load for hand-written pickles: every storage holds 16 float32s."""
    assert type(pid) is tuple
    tag = pid[1]
    assert isinstance(tag, StorageTag)
    return StorageRef(key=str(pid[2]), dtype=tag.dtype, location=str(pid[3]), nbytes=64)


def materialize(path: Path, arch: TorchArchive, info: TensorInfo) -> torch.Tensor:
    """Build a tensor from a descriptor, reading only the bytes of its storage."""
    s = arch.storages[info.storage_key]
    with open(path, "rb") as f:
        f.seek(s.offset)
        raw = bytearray(f.read(s.nbytes))
    item = info.dtype.itemsize
    base = torch.frombuffer(raw, dtype=info.dtype) if raw else torch.empty(0, dtype=info.dtype)
    assert (info.offset - s.offset) % item == 0
    return torch.as_strided(base, info.shape, info.stride, (info.offset - s.offset) // item)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.view(torch.uint8) if a.dtype.itemsize == 1 else a,
            b.view(torch.uint8) if b.dtype.itemsize == 1 else b,
        )
    )


def any_pid(pid: object) -> object:
    """A persistent_load for fuzzing: any id resolves to a 64-byte float32 storage."""
    return StorageRef(key="0", dtype=torch.float32, location="cpu", nbytes=64)


def walk(data: bytes, pid: Any = no_pid, budget: WalkBudget = DEFAULT_BUDGET) -> object:
    return walk_pickle(data, persistent_load=pid, budget=budget)


# --------------------------------------------------------------------------- safetensors


def test_safetensors_header_matches_safe_open(tmp_path: Path, fd_of: Any) -> None:
    g = torch.Generator().manual_seed(0)
    tensors = {
        "a.weight": torch.randn(3, 4, generator=g),
        "b": torch.randn(5, generator=g).to(torch.bfloat16),
        "c": torch.randint(0, 9, (2, 2, 2), generator=g, dtype=torch.int8),
        "empty": torch.zeros(0, 3),
        "scalar": torch.tensor(7, dtype=torch.int64),
        "f8": torch.randn(6, generator=g).to(torch.float8_e5m2),
    }
    p = tmp_path / "m.safetensors"
    save_file(tensors, p)
    infos = read_safetensors_header(fd_of(p), file=3)
    assert set(infos) == set(tensors)
    data = p.read_bytes()
    with safe_open(p, framework="pt") as f:
        for name, info in infos.items():
            ref = f.get_tensor(name)
            assert info.name == name
            assert info.file == 3
            assert info.storage_key == name
            assert info.dtype == ref.dtype
            assert info.shape == tuple(ref.shape)
            assert info.stride == tuple(ref.contiguous().stride())
            assert info.nbytes == ref.numel() * ref.element_size()
            raw = bytearray(data[info.offset : info.offset + info.nbytes])
            got = (
                torch.frombuffer(raw, dtype=info.dtype).reshape(info.shape)
                if raw
                else torch.empty(info.shape, dtype=info.dtype)
            )
            assert same(got, ref)


def _st_file(path: Path, header: object, data: bytes, *, length: int | None = None) -> None:
    hb = json.dumps(header).encode() if not isinstance(header, bytes) else header
    n = len(hb) if length is None else length
    path.write_bytes(struct.pack("<Q", n) + hb + data)


def test_header_rejects_overlap_eof_oversize(
    tmp_path: Path, fd_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "bad.safetensors"
    e = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
    cases: list[tuple[object, bytes, int | None, str]] = [
        ({"a": e, "b": {**e, "data_offsets": [4, 12]}}, b"\0" * 12, None, "overlap"),
        ({"a": e, "b": {**e, "data_offsets": [8, 16]}}, b"\0" * 12, None, "end"),  # past EOF
        ({"a": e}, b"\0" * 4, None, "end"),  # data shorter than declared
        ({"a": e}, b"\0" * 12, None, "trailing"),  # bytes nothing covers
        ({"a": {**e, "data_offsets": [4, 12]}}, b"\0" * 12, None, "gap"),
        ({"a": {**e, "shape": [3]}}, b"\0" * 8, None, "bytes"),  # nbytes != numel*itemsize
        ({"a": {**e, "extra": 1}}, b"\0" * 8, None, "keys"),
        ({"a": {**e, "dtype": "F33"}}, b"\0" * 8, None, "dtype"),
        ({"a": {**e, "shape": [True, 2]}}, b"\0" * 8, None, "shape"),
        ({"a": {**e, "shape": [-1]}}, b"\0" * 8, None, "shape"),
        ({"a": {**e, "data_offsets": [8, 0]}}, b"\0" * 8, None, "offsets"),
        ({"__metadata__": {"k": 1}, "a": e}, b"\0" * 8, None, "metadata"),
        ([1, 2], b"", None, "object"),
        (b'{"a": 1, "a": 2}', b"", None, "duplicate"),
        (b'{"a": NaN}', b"", None, "JSON"),
        (b"\xff\xfe", b"", None, "UTF-8"),
        ({"a": e}, b"\0" * 8, 10_000, "past the end"),  # header length past EOF
    ]
    for header, data, length, needle in cases:
        _st_file(p, header, data, length=length)
        fd = fd_of(p)
        with pytest.raises(DonorError, match=needle) as ei:
            read_safetensors_header(fd)
        assert ei.value.code is not None
        assert ei.value.code.startswith("donor.")
        p.unlink()
    p.write_bytes(b"\x01\x02")
    with pytest.raises(DonorError, match="too short"):
        read_safetensors_header(fd_of(p))
    monkeypatch.setattr(_safetensors, "ST_MAX_HEADER_BYTES", 16)
    _st_file(p.with_suffix(".2"), {"a": e}, b"\0" * 8)
    with pytest.raises(DonorError, match="larger than"):
        read_safetensors_header(fd_of(p.with_suffix(".2")))


def test_read_index_shards(tmp_path: Path) -> None:
    save_file({"a": torch.ones(2)}, tmp_path / "m-1.safetensors")
    save_file({"b": torch.zeros(3)}, tmp_path / "m-2.safetensors")
    idx = tmp_path / "m.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 20},
                "weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"},
            }
        )
    )
    index = read_index(idx)
    assert index.shards == (tmp_path / "m-1.safetensors", tmp_path / "m-2.safetensors")
    assert index.weight_map == {"a": 0, "b": 1}
    for bad, needle in [
        ({"weight_map": {"a": "../x.safetensors"}}, "file name"),
        ({"weight_map": {"a": "/abs.safetensors"}}, "file name"),
        ({"weight_map": {"a": 3}}, "file name"),
        ({"weight_map": {}, "extra": 1}, "keys"),
        ({"metadata": {}}, "keys"),
        ([], "object"),
    ]:
        idx.write_text(json.dumps(bad))
        with pytest.raises(DonorError, match=needle):
            read_index(idx)


# --------------------------------------------------------------------------- pickle walker


def test_pickle_global_never_called(tmp_path: Path) -> None:
    sentinel = tmp_path / "SENTINEL"
    calls: list[str] = []
    with fx.tripwires(calls):
        obj = walk(fx.system_call(sentinel))
    assert isinstance(obj, OpaqueObject)
    assert obj.name == "posix.system"
    assert obj.args == (f"touch {sentinel}",)
    assert not sentinel.exists()
    assert calls == []


@pytest.mark.parametrize("protocol", [0, 2, 4, 5])
def test_reduce_gadgets_are_inert(tmp_path: Path, protocol: int) -> None:
    sentinel = tmp_path / "SENTINEL"
    payloads = [
        pickle.dumps(fx.Gadget(sentinel), protocol=protocol),
        pickle.dumps({"x": [fx.Gadget(sentinel)]}, protocol=protocol),
        fx.eval_call(sentinel, "eval"),
        fx.eval_call(sentinel, "exec"),
        fx.getattr_chain(sentinel),
    ]
    calls: list[str] = []
    for data in payloads:
        with fx.tripwires(calls):
            obj = walk(data)
        assert not sentinel.exists()
        assert _pickle.opaque_names(obj)
    assert calls == []
    chain = walk(fx.getattr_chain(sentinel))
    assert isinstance(chain, OpaqueObject)
    assert chain.name == "builtins.getattr()"


def test_canary_module_never_imported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = tmp_path / "SENTINEL"
    mod = fx.canary_module(tmp_path, sentinel)
    monkeypatch.syspath_prepend(str(tmp_path))
    data = (
        b"\x80\x02"
        + fx.global_(mod, "Boom")
        + b")\x81"  # NEWOBJ
        + b"}"
        + fx.unicode("k")
        + b"K\x01sb"  # SETITEM, BUILD
        + b"."
    )
    obj = walk(data)
    assert isinstance(obj, OpaqueObject)
    assert obj.name == f"{mod}.Boom"
    assert obj.state == {"k": 1}
    assert mod not in sys.modules
    assert not sentinel.exists()
    obj2 = walk(b"(i" + mod.encode() + b"\nBoom\n.")  # INST
    assert isinstance(obj2, OpaqueObject)
    assert obj2.name == f"{mod}.Boom"
    obj3 = walk(b"(" + fx.global_(mod, "Boom") + fx.unicode("a") + b"o.")  # OBJ
    assert isinstance(obj3, OpaqueObject)
    assert obj3.args == ("a",)
    assert mod not in sys.modules
    assert not sentinel.exists()


def test_unknown_opcode_raises() -> None:
    for data in [
        b"\xff.",  # not an opcode
        b"\x80\x02\x82\x01.",  # EXT1: copyreg's extension registry resolves classes
        b"\x80\x02\x83\x01\x00.",  # EXT2
        b"P1\n.",  # PERSID (text persistent ids are not torch's)
        b"\x80\x05\x97.",  # NEXT_BUFFER
        b"\x80\x05\x98.",  # READONLY_BUFFER
        b"\x80\x06N.",  # protocol 6
    ]:
        with pytest.raises(UnsafeFormatError) as ei:
            walk(data)
        assert ei.value.code == "donor.unsafe_format"


def test_walker_values_and_containers() -> None:
    data = pickle.dumps(
        {
            "i": [1, -2, 2**40, -(2**70)],
            "f": 1.5,
            "t": (True, False, None),
            "s": {1, 2},
            "fs": frozenset({"a"}),
            "b": b"\x00\xff",
            "ba": bytearray(b"ab"),
            "u": "ünï",
            ("k", 1): "tuple key",
        },
        protocol=2,
    )
    obj = walk(data)
    assert obj == {
        "i": [1, -2, 2**40, -(2**70)],
        "f": 1.5,
        "t": (True, False, None),
        "s": {1, 2},
        "fs": frozenset({"a"}),
        "b": b"\x00\xff",
        "ba": b"ab",
        "u": "ünï",
        ("k", 1): "tuple key",
    }
    for proto in range(6):
        assert walk(pickle.dumps([{"a": (1, 2.5)}, "x", b"y", {3}], protocol=proto)) == [
            {"a": (1, 2.5)},
            "x",
            b"y",
            {3},
        ]


def _tensor_pickle(*rebuild_args: bytes, fn: str = "_rebuild_tensor_v2") -> bytes:
    return (
        b"\x80\x02"
        + fx.global_("torch._utils", fn)
        + b"(("
        + fx.unicode("storage")
        + fx.global_("torch", "FloatStorage")
        + fx.unicode("0")
        + fx.unicode("cpu")
        + b"K\x10tQ"
        + b"".join(rebuild_args)
        + b"tR."
    )


_HOOKS = fx.global_("collections", "OrderedDict") + b")R"


def test_rebuild_tensor_descriptor() -> None:
    ref = walk(
        _tensor_pickle(b"K\x02", b"K\x02K\x03\x86", b"K\x03K\x01\x86", b"\x88", _HOOKS), storage_pid
    )
    assert isinstance(ref, TensorRef)
    assert ref.dtype == torch.float32
    assert ref.shape == (2, 3)
    assert ref.stride == (3, 1)
    assert ref.storage_offset == 2
    assert ref.requires_grad is True
    assert not ref.parameter
    assert ref.storage.key == "0"


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        ((b"K\x00", b"K\x11\x85", b"K\x01\x85", b"\x89", _HOOKS), "outside its storage"),
        ((b"K\x0c", b"K\x02K\x03\x86", b"K\x03K\x01\x86", b"\x89", _HOOKS), "outside its storage"),
        ((b"J\xff\xff\xff\xff", b"K\x01\x85", b"K\x01\x85", b"\x89", _HOOKS), "storage offset"),
        ((b"K\x00", b"K\x02\x85", b"J\xff\xff\xff\xff\x85", b"\x89", _HOOKS), "stride"),
        ((b"K\x00", b"K\x02\x85", b"K\x01K\x01\x86", b"\x89", _HOOKS), "rank"),
        (
            (b"K\x00", b"\x8a\x09" + b"\xff" * 8 + b"\x00\x85", b"K\x01\x85", b"\x89", _HOOKS),
            "size",
        ),
        ((b"K\x00", b"K\x02\x85", b"K\x01\x85", b"K\x01", _HOOKS), "requires_grad"),
        (
            (
                b"K\x00",
                b"K\x02\x85",
                b"K\x01\x85",
                b"\x89",
                b"}" + fx.unicode("h") + fx.global_("posix", "system") + b"s",
            ),
            "hooks",
        ),
        ((b"K\x00", b"K\x02\x85", b"K\x01\x85", b"\x89"), "arguments"),
        ((b"K\x00", fx.unicode("x"), b"K\x01\x85", b"\x89", _HOOKS), "size"),
        (
            (
                b"K\x00",
                b"K\x02\x85",
                b"K\x01\x85",
                b"\x89",
                _HOOKS,
                b"}" + fx.unicode("neg") + b"\x88s",
            ),
            "neg",
        ),
    ],
)
def test_rebuild_tensor_hostile_arguments(args: tuple[bytes, ...], needle: str) -> None:
    with pytest.raises(DonorError, match=needle):
        walk(_tensor_pickle(*args), storage_pid)


def test_rebuild_storage_must_come_from_persistent_load() -> None:
    data = (
        b"\x80\x02"
        + fx.global_("torch._utils", "_rebuild_tensor_v2")
        + b"("
        + fx.global_("posix", "system")
        + b"K\x00K\x01\x85K\x01\x85\x89"
        + _HOOKS
        + b"tR."
    )
    with pytest.raises(UnsafeFormatError, match="storage"):
        walk(data)
    # A persistent id that is not a storage tuple is refused by the archive reader, and a
    # REDUCE on a dtype or storage tag (inert values, not functions) is refused here.
    for target in (fx.global_("torch", "float32"), fx.global_("torch", "FloatStorage")):
        with pytest.raises(UnsafeFormatError, match="call"):
            walk(b"\x80\x02" + target + b")R.")


def test_memo_and_size_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(UnsafeFormatError, match="memo"):
        walk(b"h\x07.")  # BINGET of nothing
    with pytest.raises(UnsafeFormatError, match="memo"):
        walk(b"Np-1\n.")  # negative PUT
    with pytest.raises(UnsafeFormatError, match="memo"):
        walk(
            b"N" + b"".join(b"q" + bytes([i]) for i in range(11)) + b".",
            budget=WalkBudget(max_memo=10),
        )
    # Lengths that claim far more than the data holds fail without allocating.
    for data in [
        b"X\xff\xff\xff\xff.",  # BINUNICODE 4 GiB
        b"\x8d" + b"\xff" * 7 + b"\x7f.",  # BINUNICODE8
        b"\x8e" + b"\xff" * 7 + b"\x7f.",  # BINBYTES8
        b"\x8b\xff\xff\xff\x7f.",  # LONG4 2 GiB
        b"T\xff\xff\xff\x7f.",  # BINSTRING
    ]:
        t0 = time.perf_counter()
        with pytest.raises(UnsafeFormatError):
            walk(data)
        assert time.perf_counter() - t0 < 1.0
    with pytest.raises(UnsafeFormatError, match="bits"):
        walk(b"\x8b\x00\x10\x00\x00" + b"\x01" * 4096 + b".")  # a 32768-bit LONG4
    with pytest.raises(UnsafeFormatError):
        walk(b"L" + b"9" * 100_000 + b"L\n.")  # a 100k-digit decimal LONG
    with pytest.raises(UnsafeFormatError, match="bytes"):
        walk(b"N" * 9, budget=WalkBudget(max_pickle_bytes=8))


def test_nesting_cycles_and_amplification_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(UnsafeFormatError, match="MARK"):
        walk(b"(" * 100_000 + b"N.")
    deep = b"]" * 100_000 + b"a" * 99_999 + b"."  # 100k nested lists
    t0 = time.perf_counter()
    with pytest.raises(UnsafeFormatError, match="deep"):
        walk(deep)
    assert time.perf_counter() - t0 < 5.0
    # A list that contains itself.
    with pytest.raises(UnsafeFormatError, match="cycle"):
        walk(b"]q\x00h\x00a.")
    # A dict whose state refers back to itself through an opaque object.
    with pytest.raises(UnsafeFormatError, match="cycle"):
        walk(b"\x80\x02" + fx.global_("m", "C") + b")\x81q\x00}" + fx.unicode("me") + b"h\x00sb.")
    # Billion laughs: each level holds the previous one twice, 2**60 leaves in a few bytes.
    laughs = b"N" + b"".join(b"q" + bytes([i]) + b"h" + bytes([i]) + b"\x86" for i in range(60))
    with pytest.raises(UnsafeFormatError, match="work units"):
        walk(laughs + b".")
    # An unhashable or deep key is refused before anything hashes it.
    with pytest.raises(UnsafeFormatError, match="key"):
        walk(b"}]Ns.")
    nested_key = b"N" + b"\x85" * 50
    with pytest.raises(UnsafeFormatError, match="key"):
        walk(b"}" + nested_key + b"Ns.")
    with pytest.raises(UnsafeFormatError, match="STOP"):
        walk(b"N.junk")
    with pytest.raises(UnsafeFormatError, match="STOP"):
        walk(b"NN.")  # leftover stack
    with pytest.raises(UnsafeFormatError, match="work units") as ei:
        walk(b"N" * 101 + b".", budget=WalkBudget(max_units=100))
    assert ei.value.code == "donor.budget"


_OPS = [op.code.encode("latin-1") for op in pickletools.opcodes] + [b"\xff"]
_ARGS = st.sampled_from(
    [
        b"",
        b"\x00",
        b"\x01",
        b"\x02",
        b"\xff",
        b"\x05\x00\x00\x00",
        b"\xff\xff\xff\xff",
        b"os\nsystem\n",
        b"1\n",
        b"x\n",
        b"'a'\n",
    ]
)


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(st.sampled_from(_OPS), _ARGS), max_size=40), st.binary(max_size=16))
def test_fuzz_opcode_streams(ops: list[tuple[bytes, bytes]], tail: bytes) -> None:
    data = b"\x80\x02" + b"".join(o + a for o, a in ops) + tail
    calls: list[str] = []
    t0 = time.perf_counter()
    with fx.tripwires(calls), contextlib.suppress(DonorError):
        walk(data, any_pid)
    assert calls == []
    assert time.perf_counter() - t0 < 2.0


@settings(max_examples=200, deadline=None)
@given(st.binary(max_size=200))
def test_fuzz_random_bytes(data: bytes) -> None:
    calls: list[str] = []
    with fx.tripwires(calls), contextlib.suppress(DonorError):
        walk(data, any_pid)
    assert calls == []


# --------------------------------------------------------------------------- torch zip


def test_torch_save_state_dict_roundtrip(tmp_path: Path, fd_of: Any) -> None:
    sd = fx.shared_state_dict()
    p = tmp_path / "sd.pt"
    torch.save(sd, p)
    calls: list[str] = []
    fd = fd_of(p)
    with fx.tripwires(calls):
        arch = read_torch_zip(fd, file=2)
    assert calls == []
    assert arch.kind == "pickle_zip"
    assert arch.opaque == ()
    assert isinstance(arch.roots, PickledOrderedDict)
    assert list(arch.roots) == list(sd)
    assert set(arch.tensors) == set(sd)
    loaded = torch.load(p, weights_only=True)  # tests only: the reference reader
    for name, info in arch.tensors.items():
        assert info.name == name
        assert info.file == 2
        assert info.stride == tuple(sd[name].stride())
        assert same(materialize(p, arch, info), loaded[name]), name
    shared = {arch.tensors[k].storage_key for k in ("base", "transposed", "rows", "cols", "alias")}
    assert len(shared) == 1
    assert arch.tensors["rows"].offset == arch.tensors["base"].offset + 6 * 4
    assert arch.tensors["expanded"].stride == (0, 1)
    assert arch.roots["alias"] is arch.roots["base"]  # the same object, as pickled
    assert len({arch.tensors[k].storage_key for k in sd}) == 8
    # Legacy (non-zip) torch files are refused, not parsed.
    legacy = tmp_path / "legacy.pt"
    torch.save(sd, legacy, _use_new_zipfile_serialization=False)
    with pytest.raises(UnsafeFormatError, match=r"torch>=2\.6") as ei:
        read_torch_zip(fd_of(legacy))
    assert ei.value.code == "donor.unsafe_format"


def test_lightning_style_ckpt_with_custom_class(tmp_path: Path, fd_of: Any) -> None:
    p = tmp_path / "model.ckpt"
    saved = fx.save_lightning_ckpt(p)
    arch = read_torch_zip(fd_of(p))
    cfg = arch.roots["hyper_parameters"]["cfg"]  # type: ignore[index]
    assert isinstance(cfg, OpaqueObject)
    assert cfg.name == f"{fx.HyperParams.__module__}.HyperParams"
    assert cfg.state == {"width": 8, "lr": 1e-3, "name": "tiny"}
    assert arch.opaque == (f"{fx.HyperParams.__module__}.HyperParams",)
    assert arch.roots["hyper_parameters"]["tags"] == {"a", "b"}  # type: ignore[index]
    assert arch.roots["blob"] == b"\x00\x01raw"  # type: ignore[index]
    sd = saved["state_dict"]
    for key in sd:
        info = arch.tensors[f"state_dict.{key}"]
        assert same(materialize(p, arch, info), sd[key])
    param = arch.roots["param"]  # type: ignore[index]
    assert isinstance(param, TensorRef)
    assert param.parameter
    assert param.requires_grad
    # The parameter and the state-dict entry share one storage.
    assert (
        arch.tensors["param"].storage_key
        == arch.tensors["state_dict.model.layer.weight"].storage_key
    )
    exp_avg = arch.tensors["optimizer_states.0.state.0.exp_avg"]
    assert same(materialize(p, arch, exp_avg), torch.ones(3, 2))


def test_compressed_entry_refused(tmp_path: Path, fd_of: Any) -> None:
    entries = fx.minimal_archive()
    good = tmp_path / "good.pt"
    fx.raw_zip(good, entries)
    arch = read_torch_zip(fd_of(good))
    assert same(materialize(good, arch, arch.tensors["w"]), torch.tensor([1.0, 2.0]))
    entries[2].method = zipfile.ZIP_DEFLATED
    bad = tmp_path / "bad.pt"
    fx.raw_zip(bad, entries)
    with pytest.raises(UnsafeFormatError, match="compressed entry"):
        read_torch_zip(fd_of(bad))


def test_legacy_tar_refused(tmp_path: Path, fd_of: Any) -> None:
    tar = tmp_path / "old.tar"
    fx.legacy_tar(tar)
    raw = tmp_path / "raw.pkl"
    raw.write_bytes(pickle.dumps({"a": 1}, protocol=2))
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    for p in (tar, raw, empty):
        with pytest.raises(UnsafeFormatError) as ei:
            read_torch_zip(fd_of(p))
        assert ei.value.code == "donor.unsafe_format"
        assert ei.value.hint is not None
        assert "torch>=2.6" in ei.value.hint


def _zip_case(
    tmp_path: Path,
    fd_of: Any,
    entries: list[fx.RawEntry],
    budget: WalkBudget = DEFAULT_BUDGET,
    **kw: Any,
) -> TorchArchive:
    p = tmp_path / "case.pt"
    p.unlink(missing_ok=True)
    fx.raw_zip(p, entries, **kw)
    return read_torch_zip(fd_of(p), budget=budget)


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda e: e.append(fx.RawEntry("archive/../evil", b"x")), "entry name"),
        (lambda e: e.append(fx.RawEntry("/abs/x", b"x")), "entry name"),
        (lambda e: e.append(fx.RawEntry("archive\\x", b"x")), "entry name"),
        (lambda e: e.append(fx.RawEntry("other/x", b"x")), "outside"),
        (lambda e: e.append(fx.RawEntry("archive/data/0", b"\0" * 8)), "twice"),
        (
            lambda e: e.append(fx.RawEntry("archive/data/9", b"x", offset=0, write_local=False)),
            "local header",
        ),
        (lambda e: e.__setitem__(1, fx.RawEntry("archive/byteorder", b"big")), "big-endian"),
        (lambda e: e.__setitem__(2, fx.RawEntry("archive/data/0", b"\0" * 4)), "bytes"),
        (lambda e: e.pop(2), "missing"),
        (lambda e: e.pop(0), "data.pkl"),
        (
            lambda e: e.append(fx.RawEntry("archive/x", b"x" * 64, method=8, declared_size=4)),
            "disagree",
        ),
        (
            lambda e: e.__setitem__(1, fx.RawEntry("archive/byteorder", b"little", method=99)),
            "compression",
        ),
    ],
)
def test_hostile_zip_structure(tmp_path: Path, fd_of: Any, mutate: Any, needle: str) -> None:
    entries = fx.minimal_archive()
    mutate(entries)
    with pytest.raises(DonorError, match=needle):
        _zip_case(tmp_path, fd_of, entries)


def test_overlapping_entries_refused(tmp_path: Path, fd_of: Any) -> None:
    # Entry B's local header and data sit inside entry A's data: both parse, they overlap.
    inner = fx._local(b"archive/b", b"yy", 0, 0, 2)
    entries = fx.minimal_archive()
    entries.append(fx.RawEntry("archive/a", inner))
    p = tmp_path / "z.pt"
    fx.raw_zip(p, entries)
    data = p.read_bytes()
    off = data.index(inner)
    entries.append(fx.RawEntry("archive/b", b"yy", offset=off, write_local=False))
    with pytest.raises(UnsafeFormatError, match="overlap"):
        _zip_case(tmp_path, fd_of, entries)


def test_huge_counts_and_zip_bomb(
    tmp_path: Path, fd_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = fx.minimal_archive()
    with pytest.raises(UnsafeFormatError, match="central directory"):
        _zip_case(tmp_path, fd_of, entries, eocd_cd_size=2**31)
    # 65000 entries cannot fit in a directory of 4 records: at least 46 bytes each.
    with pytest.raises(UnsafeFormatError, match="65000 entries but"):
        _zip_case(tmp_path, fd_of, entries, eocd_count=65000)
    with pytest.raises(UnsafeFormatError, match="4 entries") as ei:
        _zip_case(tmp_path, fd_of, entries, budget=WalkBudget(max_entries=3))
    assert ei.value.hint == "if you trust this file, pass WalkBudget(max_entries=4)"
    with pytest.raises(UnsafeFormatError, match="central directory is") as ei:
        _zip_case(tmp_path, fd_of, entries, budget=WalkBudget(max_central_directory_bytes=100))
    assert ei.value.hint is not None
    assert "WalkBudget(max_central_directory_bytes=" in ei.value.hint
    assert _zip_case(tmp_path, fd_of, entries, budget=WalkBudget(max_entries=4)).tensors
    # data.pkl deflated: 4 MiB of zeros in a few KiB. A declared size above the pickle
    # limit is refused; a declared size that lies small stops reading at the lie.
    bomb = fx.minimal_archive()
    bomb[0] = fx.RawEntry("archive/data.pkl", b"\0" * (4 << 20), method=zipfile.ZIP_DEFLATED)
    with pytest.raises(UnsafeFormatError, match="bytes"):
        _zip_case(tmp_path, fd_of, bomb, budget=WalkBudget(max_pickle_bytes=1 << 20))
    bomb[0].declared_size = 100
    with pytest.raises(DonorError):
        _zip_case(tmp_path, fd_of, bomb)


def test_torchscript_archive_tensors(
    tmp_path: Path, fd_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TwoLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = torch.nn.Linear(3, 4)
            self.l2 = torch.nn.Linear(4, 2)
            self.register_buffer("tied", self.l1.weight.detach()[:2])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    torch.manual_seed(0)
    model = TwoLayer()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        scripted = torch.jit.script(model)
    p = tmp_path / "scripted.pt"
    scripted.save(str(p))
    read_names: list[str] = []
    real_read = _torchzip._read_member

    def spy(fd: int, e: Any, limit: int) -> bytes:
        read_names.append(e.name)
        return real_read(fd, e, limit)

    monkeypatch.setattr(_torchzip, "_read_member", spy)
    arch = read_torch_zip(fd_of(p))
    monkeypatch.undo()
    assert arch.kind == "torchscript"
    assert not [n for n in read_names if "/code/" in n]
    assert isinstance(arch.roots, OpaqueObject)
    assert arch.roots.name.startswith("__torch__.")
    expected = dict(model.named_parameters()) | dict(model.named_buffers())
    assert set(expected) <= set(arch.tensors)
    for name, t in expected.items():
        assert same(materialize(p, arch, arch.tensors[name]), t.detach()), name
    assert arch.tensors["tied"].storage_key == arch.tensors["l1.weight"].storage_key
    assert all(n.startswith("__torch__.") for n in arch.opaque)


def test_torchscript_constants(tmp_path: Path, fd_of: Any) -> None:
    class WithConst(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = torch.arange(4.0)  # a plain attribute: tracing makes it a constant

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.c

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(WithConst(), torch.zeros(4))
    p = tmp_path / "traced.pt"
    traced.save(str(p))
    arch = read_torch_zip(fd_of(p))
    assert arch.kind == "torchscript"
    consts = [i for n, i in arch.tensors.items() if n.startswith("<constants>")]
    assert consts, sorted(arch.tensors)
    assert any(same(materialize(p, arch, i), torch.arange(4.0)) for i in consts)


def test_errors_are_arah_errors() -> None:
    assert issubclass(UnsafeFormatError, DonorError)
    assert issubclass(DonorError, ArahError)
    assert isinstance(Opaque("m", "n"), Opaque)


# --------------------------------------------------------------------------- differential


_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**200), max_value=2**200)
    | st.floats(allow_nan=False)
    | st.text(max_size=20)
    | st.binary(max_size=20)
)
_keys = (
    st.text(max_size=8) | st.integers(-1000, 1000) | st.tuples(st.text(max_size=3), st.integers())
)
_values = st.recursive(
    _scalars,
    lambda kids: (
        st.lists(kids, max_size=5)
        | st.tuples(kids, kids)
        | st.dictionaries(_keys, kids, max_size=5)
        | st.frozensets(st.integers(), max_size=4)
        | st.sets(st.text(max_size=3), max_size=4)
    ),
    max_leaves=30,
)


@settings(max_examples=300, deadline=None)
@given(_values, st.integers(min_value=0, max_value=5))
def test_walker_matches_pickle_on_plain_data(value: object, protocol: int) -> None:
    """On plain data the walker reads exactly what ``pickle`` wrote."""
    assert walk(pickle.dumps(value, protocol=protocol)) == value


def test_hostile_value_in_error_message_is_bounded() -> None:
    deep = b"]" * 50_000 + b"a" * 49_999  # a 50k-deep list as the storage offset
    data = (
        b"\x80\x02"
        + fx.global_("torch._utils", "_rebuild_tensor_v2")
        + b"(("
        + fx.unicode("storage")
        + fx.global_("torch", "FloatStorage")
        + fx.unicode("0")
        + fx.unicode("cpu")
        + b"K\x10tQ"
        + deep
        + b"K\x01\x85K\x01\x85\x89"
        + _HOOKS
        + b"tR."
    )
    with pytest.raises(UnsafeFormatError, match="<list>"):
        walk(data, storage_pid)
    big = b"X" + struct.pack("<I", 10_000_000) + b"a" * 10_000_000
    with pytest.raises(UnsafeFormatError) as ei:
        walk(b"\x80\x02" + big + b")R.")
    assert len(str(ei.value)) < 1000


def test_hostile_persistent_id_refused(tmp_path: Path, fd_of: Any) -> None:
    entries = fx.minimal_archive()
    entries[0] = fx.RawEntry(
        "archive/data.pkl",
        b"\x80\x02(" + fx.unicode("storage") + fx.global_("posix", "system") + b"tQ.",
    )
    with pytest.raises(UnsafeFormatError, match="persistent id"):
        _zip_case(tmp_path, fd_of, entries)
    entries[0] = fx.RawEntry(
        "archive/data.pkl",
        b"\x80\x02("
        + fx.unicode("storage")
        + fx.global_("torch", "FloatStorage")
        + fx.unicode("../../etc/passwd")
        + fx.unicode("cpu")
        + b"K\x02tQ.",
    )
    with pytest.raises(UnsafeFormatError, match="persistent id"):
        _zip_case(tmp_path, fd_of, entries)


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_fuzz_torch_zip_bytes(
    tmp_path_factory: pytest.TempPathFactory, data: st.DataObject
) -> None:
    """Random byte edits of a real torch file read cleanly or raise a DonorError."""
    src = tmp_path_factory.getbasetemp() / "fuzz-src.pt"
    if not src.exists():
        torch.save({"w": torch.arange(6.0).reshape(2, 3), "b": torch.ones(2)}, src)
    raw = bytearray(src.read_bytes())
    for _ in range(data.draw(st.integers(1, 8))):
        i = data.draw(st.integers(0, len(raw) - 1))
        raw[i] = data.draw(st.integers(0, 255))
    if data.draw(st.booleans()):
        raw = raw[: data.draw(st.integers(0, len(raw)))]
    p = tmp_path_factory.getbasetemp() / "fuzz.pt"
    p.write_bytes(bytes(raw))
    fd = os.open(p, os.O_RDONLY)
    calls: list[str] = []
    # Pre-warm cp437 codec before tripwires block imports so fuzzed non-UTF8 zip filenames
    # do not trigger a spurious lazy import of encodings.cp437 inside _torchzip._directory.
    b"a".decode("cp437")
    try:
        with fx.tripwires(calls), contextlib.suppress(DonorError):
            read_torch_zip(fd)
    finally:
        os.close(fd)
    assert calls == []


# --------------------------------------------------------------------------- fix round 1:
# resource accounting. Each hostile file from the security review is read in a child
# process capped at 2 GiB of data memory; it must be refused with a DonorError, using
# bounded extra memory and time.

_CHILD = r"""
import json, os, resource, sys, time
from pathlib import Path
resource.setrlimit(resource.RLIMIT_DATA, (2 << 30, 2 << 30))
from arah.donor._pickle import walk_pickle
from arah.donor._safetensors import read_index, read_safetensors_header
from arah.donor._torchzip import read_torch_zip
from arah.errors import DonorError
kind, path = sys.argv[1], sys.argv[2]
data = open(path, "rb").read() if kind == "pickle" else None
def rss_kib():
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmRSS:"))
r0 = rss_kib()  # current, not peak: growth is measured from here
t0 = time.perf_counter()
out = {}
try:
    if kind == "pickle":
        walk_pickle(data, persistent_load=lambda p: p)
    elif kind == "index":
        read_index(Path(path))
    else:
        fd = os.open(path, os.O_RDONLY)
        (read_torch_zip if kind == "zip" else read_safetensors_header)(fd)
    out["result"] = "accepted"
except DonorError as e:
    out.update(result="refused", code=e.code, message=str(e)[:300])
except BaseException as e:
    out.update(result="leak", error=type(e).__name__, message=str(e)[:300])
out["seconds"] = time.perf_counter() - t0
def hwm_kib():
    # VmHWM is this image's peak; ru_maxrss would carry the parent's over exec.
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmHWM:"))
out["extra_mib"] = (hwm_kib() - r0) / 1024
print(json.dumps(out))
"""


def _capped(kind: str, path: Path) -> dict[str, Any]:
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, kind, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


@pytest.mark.parametrize(
    ("kind", "build", "needle"),
    [
        # C1: a 4000-char key over a list of 5M memo references: work units, not paths.
        ("pickle", lambda p: p.write_bytes(fx.probe_pickle("path", 4000, 5_000_000)), "work units"),
        # C1: the same key at 1M chars is refused as a key before anything joins it.
        ("pickle", lambda p: p.write_bytes(fx.probe_pickle("path", 1_000_000, 1000)), "characters"),
        # C2: _codecs.encode of one 1 MB string 2000 times through the memo.
        ("pickle", lambda p: p.write_bytes(fx.probe_pickle("encode", 1_000_000, 2000)), "bytes"),
        # C2: OrderedDict of one 100k-pair list 1000 times through the memo.
        ("pickle", lambda p: p.write_bytes(fx.probe_pickle("odict", 100_000, 1000)), "work units"),
        # C3: 10k BUILDs of one 10k-entry state on one object.
        ("pickle", lambda p: p.write_bytes(fx.probe_pickle("build", 10_000, 10_000)), "twice"),
        # I1: a 5000-digit JSON integer.
        ("safetensors", fx.bigint_safetensors, "digits"),
        # I2: a classic end record that hides 51 entries behind a zip64 one.
        ("zip", fx.zip64_lie, "disagree"),
    ],
    ids=["path", "long-key", "encode", "odict", "build", "json-int", "zip64"],
)
def test_review_probes_refused_with_bounded_resources(
    tmp_path: Path, kind: str, build: Any, needle: str
) -> None:
    p = tmp_path / "probe"
    build(p)
    out = _capped(kind, p)
    assert out["result"] == "refused", out
    assert needle in out["message"], out
    assert out["extra_mib"] < 768, out
    assert out["seconds"] < 30, out


def test_deep_tensor_paths_charged(tmp_path: Path) -> None:
    entries = fx.minimal_archive()
    entries[0] = fx.RawEntry("archive/data.pkl", fx.deep_path_pickle(99, 4000, 400))
    p = tmp_path / "deep.pt"
    fx.raw_zip(p, entries)
    out = _capped("zip", p)
    assert out["result"] == "refused", out
    assert "bytes of strings and paths" in out["message"], out
    assert out["extra_mib"] < 768, out
    # A few copies read fine, with every path rendered in full.
    entries[0] = fx.RawEntry("archive/data.pkl", fx.deep_path_pickle(99, 4000, 3))
    p2 = tmp_path / "deep2.pt"
    fx.raw_zip(p2, entries)
    fd = os.open(p2, os.O_RDONLY)
    try:
        arch = read_torch_zip(fd)
    finally:
        os.close(fd)
    assert len(arch.tensors) == 3
    assert all(len(n) == len("0.") + 99 * 4000 + 98 for n in arch.tensors)


def test_memo_reuse_is_charged_every_time() -> None:
    small = WalkBudget(max_units=50_000, max_bytes=1_000_000)
    walk(fx.probe_pickle("encode", 1000, 10), budget=small)  # 10 kB: fine
    with pytest.raises(UnsafeFormatError, match="bytes") as ei:
        walk(fx.probe_pickle("encode", 1000, 2000), budget=small)  # 2 MB of copies
    assert ei.value.code == "donor.budget"
    walk(fx.probe_pickle("odict", 100, 10), budget=small)
    with pytest.raises(UnsafeFormatError, match="work units"):
        walk(fx.probe_pickle("odict", 100, 1000), budget=small)
    obj = walk(fx.probe_pickle("build", 3, 1))
    assert isinstance(obj, OpaqueObject)
    assert obj.state == {"k0": None, "k1": None, "k2": None}
    with pytest.raises(UnsafeFormatError, match="twice"):
        walk(fx.probe_pickle("build", 3, 2))
    with pytest.raises(UnsafeFormatError, match="twice"):
        walk(pickle.dumps(collections.OrderedDict(a=1), protocol=2)[:-1] + b"}b}b.")


def test_budget_is_validated_and_raisable() -> None:
    with pytest.raises(DonorError):
        WalkBudget(max_units=0)
    with pytest.raises(DonorError):
        WalkBudget(max_bytes=True)  # type: ignore[arg-type]
    data = fx.probe_pickle("path", 10, 5000)
    with pytest.raises(UnsafeFormatError, match="work units"):
        walk(data, budget=WalkBudget(max_units=1000))
    assert walk(data, budget=WalkBudget(max_units=100_000)) == {"A" * 10: [None] * 5000}


def test_realistic_checkpoint_fits_well_inside_default_budget(tmp_path: Path) -> None:
    """A 500M-parameter GPT-style Lightning checkpoint structure (48 layers, Adam state;
    tiny tensors, since the charge depends only on structure) reads within a twentieth of
    the default budget."""
    sd: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
    names = [
        f"{m}.{p}"
        for m in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj")
        for p in ("weight", "bias")
    ]
    sd["transformer.wte.weight"] = torch.zeros(1)
    for i in range(48):
        for n in names:
            sd[f"transformer.h.{i}.{n}"] = torch.zeros(1)
    sd["lm_head.weight"] = sd["transformer.wte.weight"]
    state = {
        i: {"step": torch.tensor(1.0), "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}
        for i in range(len(sd))
    }
    ckpt = {
        "state_dict": sd,
        "optimizer_states": [
            {"state": state, "param_groups": [{"lr": 1e-4, "params": list(range(len(sd)))}]}
        ],
    }
    p = tmp_path / "gpt.ckpt"
    torch.save(ckpt, p)
    d = DEFAULT_BUDGET
    budget = WalkBudget(max_units=_pickle.BASE_UNITS // 20, max_bytes=d.max_bytes // 20)
    fd = os.open(p, os.O_RDONLY)
    try:
        arch = read_torch_zip(fd, budget=budget)
    finally:
        os.close(fd)
    assert len(arch.tensors) == len(sd) + 3 * len(sd)
    assert arch.unaccounted == ()


def test_extent_bytes_for_strided_views(tmp_path: Path, fd_of: Any) -> None:
    base = torch.arange(24.0).reshape(4, 6)
    sd = {
        "base": base,
        "expanded": torch.arange(3.0).unsqueeze(0).expand(5, 3),  # stride (0, 1)
        "transposed": base.t(),  # stride (1, 6)
        "cols": base[:, ::2],  # stride (6, 2)
        "empty_offset": base[2:2],  # no elements, storage offset 12
        "tail": base[3, 4:],  # offset 22, two elements
    }
    p = tmp_path / "views.pt"
    torch.save(sd, p)
    arch = read_torch_zip(fd_of(p))
    t = arch.tensors
    assert (t["expanded"].nbytes, t["expanded"].extent_bytes) == (60, 12)
    assert (t["transposed"].nbytes, t["transposed"].extent_bytes) == (96, 96)
    assert (t["cols"].nbytes, t["cols"].extent_bytes) == (48, 92)
    assert (t["empty_offset"].nbytes, t["empty_offset"].extent_bytes) == (0, 0)
    assert t["empty_offset"].offset == t["base"].offset + 12 * 4
    assert (t["tail"].nbytes, t["tail"].extent_bytes) == (8, 8)
    raw = p.read_bytes()
    for name, info in t.items():
        # Reading exactly [offset, offset + extent_bytes) is enough to rebuild the view.
        chunk = bytearray(raw[info.offset : info.offset + info.extent_bytes])
        flat = torch.frombuffer(chunk, dtype=info.dtype) if chunk else torch.empty(0)
        got = torch.as_strided(flat, info.shape, info.stride) if info.extent_bytes else flat
        assert torch.equal(got.reshape(info.shape), sd[name]), name
    # A view whose extent passes its storage's end is refused, though nbytes would fit.
    data = _tensor_pickle(b"K\x00", b"K\x02K\x02\x86", b"K\x0fK\x01\x86", b"\x89", _HOOKS)
    with pytest.raises(UnsafeFormatError, match="outside its storage"):
        walk(data, storage_pid)  # 2x2 view spanning 17 of 16 elements


def test_storage_key_under_two_dtypes_refused(tmp_path: Path, fd_of: Any) -> None:
    def ref(tag: str) -> bytes:
        return (
            fx.global_("torch._utils", "_rebuild_tensor_v2")
            + b"(("
            + fx.unicode("storage")
            + fx.global_("torch", tag)
            + fx.unicode("0")
            + fx.unicode("cpu")
            + b"K\x02tQK\x00K\x02\x85K\x01\x85\x89"
            + _HOOKS
            + b"tR"
        )

    entries = fx.minimal_archive()
    entries[0] = fx.RawEntry(
        "archive/data.pkl", b"\x80\x02" + ref("FloatStorage") + ref("IntStorage") + b"\x86."
    )
    with pytest.raises(UnsafeFormatError, match="used as both"):
        _zip_case(tmp_path, fd_of, entries)


def test_unaccounted_signals(tmp_path: Path, fd_of: Any) -> None:
    entries = fx.minimal_archive()
    assert _zip_case(tmp_path, fd_of, entries).unaccounted == ()
    entries.append(fx.RawEntry("archive/data/1", b"\0" * 8))  # a storage nothing views
    entries[0] = fx.RawEntry(
        "archive/data.pkl",
        entries[0].data[:-1]  # drop STOP: the dict is on the stack
        + fx.unicode("q")
        + fx.global_("torch._utils", "_rebuild_qtensor")
        + b")Rs.",
    )
    arch = _zip_case(tmp_path, fd_of, entries)
    assert arch.unaccounted == ("opaque:torch._utils._rebuild_qtensor", "storage:data/1")
    assert set(arch.tensors) == {"w"}


def test_safetensors_and_index_json_bounded(tmp_path: Path, fd_of: Any) -> None:
    p = tmp_path / "big.safetensors"
    fx.bigint_safetensors(p)
    with pytest.raises(DonorError, match="digits"):
        read_safetensors_header(fd_of(p))
    deep = b"[" * 100_000 + b"]" * 100_000
    _st_file(p, deep, b"")
    with pytest.raises(DonorError, match="JSON"):
        read_safetensors_header(fd_of(p))
    _st_file(p, {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4.0]}}, b"\0" * 4)
    with pytest.raises(DonorError, match="data_offsets"):
        read_safetensors_header(fd_of(p))
    long_key = "x" * 10_000_000
    _st_file(p, {long_key: {"dtype": "F3", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 4)
    with pytest.raises(DonorError) as ei:
        read_safetensors_header(fd_of(p))
    assert len(str(ei.value)) < 1000
    idx = tmp_path / "m.safetensors.index.json"
    idx.write_text('{"weight_map": {"a": "m.safetensors"}, "metadata": {"n": 1' + "0" * 5000 + "}}")
    with pytest.raises(DonorError, match="digits"):
        read_index(idx)


# --------------------------------------------------------------------------- fix round 2:
# budgets that fit real donors, bounded decimal text, one meter per archive.


def _moe_ckpt(path: Path, layers: int, experts: int) -> int:
    """A Mixtral/DeepSeek-shaped MoE Lightning checkpoint with Adam state (tiny tensors:
    the walk's cost depends on structure only). Returns the number of storages."""
    sd: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
    sd["model.embed_tokens.weight"] = torch.zeros(1)
    attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    for i in range(layers):
        for n in (*(f"self_attn.{a}" for a in attn), "input_layernorm", "mlp.gate"):
            sd[f"model.layers.{i}.{n}.weight"] = torch.zeros(1)
        sd[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.zeros(1)
        for e in range(experts):
            for k in ("gate_proj", "up_proj", "down_proj"):
                sd[f"model.layers.{i}.mlp.experts.{e}.{k}.weight"] = torch.zeros(1)
    sd["lm_head.weight"] = torch.zeros(1)
    n = len(sd)
    state = {
        i: {"step": torch.tensor(1.0), "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}
        for i in range(n)
    }
    groups = [{"lr": 1e-4, "params": list(range(n))}]
    torch.save(
        {"state_dict": sd, "optimizer_states": [{"state": state, "param_groups": groups}]}, path
    )
    return 4 * n


def test_large_moe_checkpoint_accepted_by_default(tmp_path: Path, fd_of: Any) -> None:
    """60 layers x 160 experts with Adam state: 116,888 storages (116,894 zip entries),
    read by default (7.5M work units, 378 MiB of alloc against 512 MiB)."""
    p = tmp_path / "moe.ckpt"
    storages = _moe_ckpt(p, 60, 160)
    assert storages == 116_888
    arch = read_torch_zip(fd_of(p))
    assert len(arch.tensors) == storages
    assert arch.unaccounted == ()
    # Under a 5M work budget it is refused, naming the knob and a value (from the pickle
    # bytes walked, at the measured rate) that then works.
    with pytest.raises(UnsafeFormatError) as ei:
        read_torch_zip(fd_of(p), budget=WalkBudget(max_units=5_000_000))
    assert ei.value.code == "donor.budget"
    hint = ei.value.hint or ""
    assert hint.startswith("if you trust this file, pass WalkBudget(max_units=")
    suggested = int(hint.rsplit("=", 1)[1].rstrip(")").replace("_", ""))
    assert len(read_torch_zip(fd_of(p), budget=WalkBudget(max_units=suggested)).tensors) == storages


def test_budget_suggestions_are_concrete() -> None:
    # Suggestions come from the pickle bytes walked so far, at the measured rate.
    data = pickle.dumps([{"k": i} for i in range(300)], protocol=2)
    with pytest.raises(UnsafeFormatError) as ei:
        walk(data, budget=WalkBudget(max_units=500))
    hint = ei.value.hint or ""
    assert hint.startswith("if you trust this file, pass WalkBudget(max_units=")
    value = int(hint.rsplit("=", 1)[1].rstrip(")").replace("_", ""))
    assert value > 500
    assert value <= 2 * len(data)
    # A pickle that multiplies work through the memo gets no raise-the-budget advice.
    with pytest.raises(UnsafeFormatError, match="multiplies work") as ei:
        walk(fx.probe_pickle("odict", 100_000, 1000))
    assert ei.value.hint is not None
    assert "do not raise" in ei.value.hint


def test_decimal_text_bounded_before_conversion() -> None:
    assert walk(b"L" + b"9" * 300 + b"L\n.") == int("9" * 300)
    assert walk(b"I01\n.") is True
    assert walk(b"I-12\n.") == -12
    for data in (
        b"L" + b"9" * 4000 + b"L\n.",
        b"I" + b"9" * 4000 + b"\n.",
        b"Np" + b"1" * 400 + b"\n.",
        b"g" + b"1" * 400 + b"\n.",
        b"F" + b"1" * 400 + b"\n.",
        b"I1_000\n.",
        b"I 12\n.",
    ):
        with pytest.raises(UnsafeFormatError):
            walk(data)


def test_decimal_text_refused_fast_with_int_limit_off(tmp_path: Path) -> None:
    import subprocess

    code = (
        "import sys, time\n"
        "sys.set_int_max_str_digits(0)\n"
        "from arah.donor._pickle import walk_pickle\n"
        "from arah.errors import DonorError\n"
        "data = b'L' + b'9' * 20_000_000 + b'L\\n.'\n"
        "t = time.perf_counter()\n"
        "try:\n"
        "    walk_pickle(data, persistent_load=lambda p: p)\n"
        "    print('accepted')\n"
        "except DonorError:\n"
        "    print('refused', time.perf_counter() - t)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    verdict, seconds = proc.stdout.split()
    assert verdict == "refused"
    assert float(seconds) < 1.0


def test_entry_data_cannot_run_into_the_directory(tmp_path: Path, fd_of: Any) -> None:
    entries = fx.minimal_archive()
    # A data-descriptor entry (local sizes 0) whose central size reaches past its data
    # into the central directory that follows it.
    entries.append(fx.RawEntry("archive/tail", b"t" * 8, declared_size=8 + 40, flags=0x08))
    with pytest.raises(UnsafeFormatError, match="runs into the central directory"):
        _zip_case(tmp_path, fd_of, entries)


def test_one_meter_for_every_phase(tmp_path: Path, fd_of: Any) -> None:
    """data.pkl and constants.pkl share one budget: each alone fits, together they don't."""
    half = b"\x80\x02](" + b"N" * 3000 + b"e."  # about 9000 units each, tree pass included
    entries = fx.minimal_archive()
    entries.append(fx.RawEntry("archive/constants.pkl", half))
    budget = WalkBudget(max_units=12_000)
    walk(half, budget=budget)
    with pytest.raises(UnsafeFormatError, match="work units"):
        _zip_case(tmp_path, fd_of, entries, budget=budget)


# --------------------------------------------------------------------------- fix round 3:
# work (time) and alloc (memory) are separate; alloc never scales with the entry count.


@pytest.mark.parametrize("entries", [100_000, 1_000_000])
def test_set_flood_refused_whatever_the_entry_count(tmp_path: Path, entries: int) -> None:
    """Many declared entries raise the work budget, never the memory budget."""
    p = tmp_path / "flood.pt"
    fx.zip64_archive(p, [("a/data.pkl", fx.set_flood_pickle())], entries - 1)
    out = _capped("zip", p)
    assert out["result"] == "refused", out
    assert "alloc units" in out["message"], out
    assert out["extra_mib"] < 768, out


def test_tensor_dag_refused_by_paths_per_tensor(tmp_path: Path) -> None:
    """A 1 KB pickle whose one tensor is reached by 158**3 = 3.94M paths."""
    p = tmp_path / "dag.pt"
    data = fx.dag_pickle(158, 3)
    assert len(data) < 1500
    fx.zip64_archive(p, [("a/data.pkl", data), ("a/data/0", b"\0" * 4)], 100_000 - 2)
    out = _capped("zip", p)
    assert out["result"] == "refused", out
    assert out["code"] == "donor.unsafe_format", out
    assert "tensor aliased by 9 paths" in out["message"], out
    assert out["extra_mib"] < 768, out


def test_padded_pickle_gets_no_inflated_suggestion(tmp_path: Path) -> None:
    for pad in (60_000_000, 84_000_000):  # under and over max_pickle_bytes
        p = tmp_path / f"pad{pad}.pt"
        fx.padded_set_flood(p, pad)
        assert p.stat().st_size < 200_000
        out = _capped("zip", p)
        assert out["result"] == "refused", out
        assert out["extra_mib"] < 768, out
        assert "WalkBudget(max_units=" not in out["message"], out
        assert "84_000_000" not in out["message"], out
        assert "60_000_000" not in out["message"], out
    fd = os.open(tmp_path / "pad60000000.pt", os.O_RDONLY)
    try:
        with pytest.raises(UnsafeFormatError) as ei:
            read_torch_zip(fd)
    finally:
        os.close(fd)
    assert ei.value.hint is not None
    assert not any(ch.isdigit() for ch in ei.value.hint), ei.value.hint


def test_tied_weights_within_paths_per_tensor(tmp_path: Path, fd_of: Any) -> None:
    w = torch.arange(6.0).reshape(2, 3)
    p = tmp_path / "tied.pt"
    torch.save({"embed": w, "lm_head": w, "decoder.weight": w}, p)  # one tensor, 3 paths
    arch = read_torch_zip(fd_of(p))
    assert {arch.tensors[k].storage_key for k in arch.tensors} == {"data/0"}
    assert len(arch.tensors) == 3
    with pytest.raises(UnsafeFormatError, match="tensor aliased by 3 paths"):
        read_torch_zip(fd_of(p), budget=WalkBudget(max_paths_per_tensor=2))
    with pytest.raises(DonorError):
        WalkBudget(max_paths_per_tensor=0)


def test_directory_refused_before_records_are_built(tmp_path: Path, fd_of: Any) -> None:
    p = tmp_path / "many.pt"
    fx.zip64_archive(p, [("a/data.pkl", b"\x80\x02N.")], 20_000)
    budget = WalkBudget(max_alloc_units=100_000)  # 6.4 MB: under 20k entries' records
    with pytest.raises(UnsafeFormatError, match="zip directory of 20001 entries") as ei:
        read_torch_zip(fd_of(p), budget=budget)
    assert ei.value.code == "donor.budget"
    assert read_torch_zip(fd_of(p)).tensors == {}


def test_alloc_budget_never_scales_and_never_suggests() -> None:
    data = fx.set_flood_pickle(1000, 10_000)
    with pytest.raises(UnsafeFormatError, match="alloc units") as ei:
        walk(data, budget=WalkBudget(max_alloc_units=100_000))
    assert ei.value.hint is not None
    assert "do not raise" in ei.value.hint
    assert "WalkBudget(max_alloc_units=...)" in ei.value.hint
    assert "small fraction" not in ei.value.hint
    assert not any(ch.isdigit() for ch in ei.value.hint), ei.value.hint
    # The work budget scales with declared entries; alloc stays at its default.
    assert WalkBudget().units_for(10**6) == 100 * 10**6
    assert WalkBudget().max_alloc_units == 8_388_608


def test_decimal_leading_zeros_refused() -> None:
    assert walk(b"I0\n.") == 0
    assert walk(b"L0L\n.") == 0
    for data in (b"I007\n.", b"L007L\n.", b"I-01\n.", b"Np007\n."):
        with pytest.raises(UnsafeFormatError, match="leading zeros"):
            walk(data)


# --------------------------------------------------------------------------- fix round 4:
# slotted descriptors, Opaque/OpaqueObject string reuse, exact PEP 393 sizing, bounded
# iterative safetensors/index JSON parser, first-insert container charges, M1-M4.


def test_opaque_and_descriptor_sharing_and_slots(tmp_path: Path, fd_of: Any) -> None:
    # C1: Opaque.qualname and OpaqueObject() reuse exact str objects by reference.
    op = Opaque("pkg.mod", "Cls")
    assert op.qualname == "pkg.mod.Cls"
    assert op.qualname is op.qualname
    assert not hasattr(op, "__dict__")
    objs = walk(fx.opaque_call_pickle("m" * 200, "n" * 200, 3))
    assert isinstance(objs, list)
    assert len(objs) == 3
    assert all(isinstance(o, OpaqueObject) for o in objs)
    assert objs[0].name is objs[1].name is objs[2].name
    assert not hasattr(objs[0], "__dict__")
    called = walk(fx.opaque_call_pickle("m" * 200, "n" * 200, 3, call_result=True))
    assert isinstance(called, list)
    assert len(called) == 3
    assert called[0].name == f"{'m' * 200}.{'n' * 200}()"
    assert called[0].name is called[1].name is called[2].name
    # C3: PickledOrderedDict keeps built/pickle_state in __slots__, not a lazy __dict__.
    od = walk(pickle.dumps(collections.OrderedDict(a=1), protocol=2)[:-1] + b"}b.")
    assert isinstance(od, PickledOrderedDict)
    assert od.built is True
    assert PickledOrderedDict.__slots__ == ("built", "pickle_state")
    assert od.__dict__ == {}
    # I1: StorageRef reuses storages[key].key; TensorRef reuses rank-64 shape/stride tuples.
    t64 = b"(" + b"K\x01" * 64 + b"t"
    pkl = (
        b"\x80\x04ctorch._utils\n_rebuild_tensor_v2\nq\x000("
        + fx.unicode("storage")
        + b"ctorch\nFloatStorage\n"
        + fx.unicode("0")
        + fx.unicode("cpu")
        + b"K\x01tq\x010"
        + t64
        + b"q\x020ccollections\nOrderedDict\n)Rq\x030"
        + b"](h\x00(h\x01QK\x00h\x02h\x02\x89h\x03tRh\x00(h\x01QK\x00h\x02h\x02\x89h\x03tRe."
    )
    entries = fx.minimal_archive()
    entries[0] = fx.RawEntry("archive/data.pkl", pkl)
    entries[2] = fx.RawEntry("archive/data/0", b"\0" * 4)
    arch = _zip_case(tmp_path, fd_of, entries)
    assert isinstance(arch.roots, list)
    assert len(arch.roots) == 2
    t0, t1 = arch.roots
    assert isinstance(t0, TensorRef)
    assert isinstance(t1, TensorRef)
    assert not hasattr(t0, "__dict__")
    assert not hasattr(t0.storage, "__dict__")
    assert t0.storage.key is t1.storage.key is arch.storages["data/0"].key
    assert t0.shape is t1.shape
    assert t0.stride is t1.stride


def test_ucs4_string_charged_by_real_memory_size() -> None:
    # C4: 100k UCS-4 chars occupy ~400 KiB in CPython, not 100 KiB.
    s = "\U0001f600" * 100_000
    data = b"\x80\x04" + fx.unicode(s) + b"."
    with pytest.raises(UnsafeFormatError, match="bytes of strings"):
        walk(data, budget=WalkBudget(max_bytes=200_000))
    assert walk(data, budget=WalkBudget(max_bytes=500_000)) == s


@pytest.mark.parametrize(
    ("kind", "build", "expected_code"),
    [
        # C1: OpaqueObject ASCII zip, UCS-4 bare pickle, OpaqueObject() nested & distinct
        (
            "zip",
            lambda p: fx._zip_stream(
                p,
                [("a/data.pkl", fx.opaque_call_pickle("m" * 1024, "n" * 1024, 1_500_000), 8)],
            ),
            "donor.budget",
        ),
        (
            "pickle",
            lambda p: p.write_bytes(
                fx.opaque_call_pickle("\U0001f600" * 1024, "\U0001f601" * 1024, 1_500_000)
            ),
            "donor.budget",
        ),
        (
            "zip",
            lambda p: fx._zip_stream(
                p,
                [
                    (
                        "a/data.pkl",
                        fx.opaque_call_pickle(
                            "\U0001f600" * 1024, "\U0001f601" * 1024, 1_500_000, call_result=True
                        ),
                        8,
                    )
                ],
            ),
            "donor.budget",
        ),
        (
            "zip",
            lambda p: fx._zip_stream(
                p,
                [
                    (
                        "a/data.pkl",
                        fx.opaque_call_pickle(
                            "\U0001f600" * 1024, "\U0001f601" * 1024, 200_000, distinct=True
                        ),
                        8,
                    )
                ],
            ),
            "donor.budget",
        ),
        # C2: STACK_GLOBAL Opaque flood (UCS-4)
        (
            "zip",
            lambda p: fx._zip_stream(
                p,
                [
                    (
                        "a/data.pkl",
                        fx.stack_global_flood_pickle(
                            "\U0001f600" * 1024, "\U0001f601" * 1024, 200_000
                        ),
                        8,
                    )
                ],
            ),
            "donor.budget",
        ),
        # C3: PickledOrderedDict + BUILD flood
        (
            "zip",
            lambda p: fx._zip_stream(
                p,
                [("a/data.pkl", fx.odict_build_flood_pickle(2_000_000), 8)]
                + [(f"a/f{i}", b"", 0) for i in range(100_000)],
            ),
            "donor.budget",
        ),
        # C4: UCS-4 zip CD & deflated pickle strings
        ("zip", fx.ucs4_cd_zip, "donor.budget"),
        ("zip", fx.ucs4_pickle_zip, "donor.budget"),
        # C5: safetensors & index JSON bombs (container, 0-byte tensors, UCS-4 raw & escaped)
        (
            "safetensors",
            lambda p: fx.st_container_bomb(p, wrapped=False, kind=b"{}"),
            "donor.invalid",
        ),
        (
            "safetensors",
            lambda p: fx.st_container_bomb(p, wrapped=False, kind=b"[]"),
            "donor.invalid",
        ),
        (
            "safetensors",
            lambda p: fx.st_container_bomb(p, wrapped=True, kind=b"{}"),
            "donor.budget",
        ),
        ("safetensors", fx.st_zero_byte_tensors, "donor.budget"),
        ("safetensors", lambda p: fx.st_ucs4_metadata(p, escaped=False), "donor.budget"),
        ("safetensors", lambda p: fx.st_ucs4_metadata(p, escaped=True), "donor.budget"),
        ("index", lambda p: fx.index_bomb(p, wrapped=False), "donor.invalid"),
        ("index", lambda p: fx.index_bomb(p, wrapped=True), "donor.budget"),
        # I1: StorageRef & rank-64 TensorRef floods
        ("zip", fx.storage_ref_flood_zip, "donor.budget"),
        ("zip", fx.tensor_rank64_flood_zip, "donor.budget"),
        # I2: 1-item dict & 1-item list floods
        ("zip", fx.small_dict_flood_zip, "donor.budget"),
        ("zip", fx.small_list_flood_zip, "donor.budget"),
    ],
    ids=[
        "c1-opaque-ascii-zip",
        "c1-opaque-ucs4-pkl",
        "c1-opaque-call-ucs4-zip",
        "c1-opaque-distinct-call",
        "c2-stack-global-ucs4",
        "c3-odict-build",
        "c4-ucs4-zip-cd",
        "c4-ucs4-pickle",
        "c5-st-list-dicts",
        "c5-st-list-lists",
        "c5-st-wrapped-dicts",
        "c5-st-zero-tensors",
        "c5-st-ucs4-meta-raw",
        "c5-st-ucs4-meta-esc",
        "c5-idx-list-dicts",
        "c5-idx-wrapped-dicts",
        "i1-storage-ref",
        "i1-tensor-rank64",
        "i2-1item-dicts",
        "i2-1item-lists",
    ],
)
def test_round4_adversarial_probes_bounded_rss(
    tmp_path: Path, kind: str, build: Any, expected_code: str
) -> None:
    p = tmp_path / "probe"
    build(p)
    out = _capped(kind, p)
    assert out["result"] == "refused", out
    assert out["code"] == expected_code, out
    assert out["extra_mib"] < 512, out
    assert out["seconds"] < 30, out


def test_bounded_json_strict_rfc8259_and_budget(tmp_path: Path, fd_of: Any) -> None:
    p = tmp_path / "strict.safetensors"
    # Valid JSON escapes including surrogate pair in __metadata__.
    hdr = (
        b'{"__metadata__":{"esc":"a\\"b\\\\c\\/d\\b\\f\\n\\r\\t\\u0041\\uD83D\\uDE00"},'
        b'"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    _st_file(p, hdr, b"\0" * 4)
    infos = read_safetensors_header(fd_of(p))
    assert set(infos) == {"w"}
    # Tight WalkBudget override on read_safetensors_header & read_index triggers donor.budget
    # with I3 actionable non-numeric hint.
    with pytest.raises(UnsafeFormatError, match="alloc units") as ei:
        read_safetensors_header(fd_of(p), budget=WalkBudget(max_alloc_units=4))
    assert ei.value.code == "donor.budget"
    assert ei.value.hint is not None
    assert "do not raise" in ei.value.hint
    assert "WalkBudget(max_alloc_units=...)" in ei.value.hint
    assert not any(ch.isdigit() for ch in ei.value.hint)
    # Invalid RFC 8259 JSON forms are all rejected as DonorError.
    bad_headers = [
        b"",
        b"   ",
        b'{"a": 01}',  # leading zero
        b'{"a": 1,}',  # trailing comma
        b'{"a": "bad\\x41"}',  # invalid escape
        b'{"a": "bad\x01"}',  # unescaped control char
        b'{"a": "\\uD83D"}',  # lone high surrogate
        b'{"a": "\\uDE00"}',  # lone low surrogate
        b'{"a": 1e9999}',  # float overflow to inf
        b'{"a": -1e9999}',  # float overflow to -inf
        b'{"a": 1} trailing',  # trailing garbage
        b'{"a": ' + b"[" * 100 + b"]" * 100 + b"}",  # deep nesting inside object
    ]
    for raw in bad_headers:
        _st_file(p, raw, b"")
        with pytest.raises(DonorError):
            read_safetensors_header(fd_of(p))


def test_round4_minor_fixes_m1_to_m4(
    tmp_path: Path, fd_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M1: 00/01 are bool only for INT, not PUT/GET.
    assert walk(b"I00\n.") is False
    assert walk(b"I01\n.") is True
    for bad_memo in (b"Np00\n.", b"Np01\n.", b"Np0\ng00\n.", b"Np1\ng01\n."):
        with pytest.raises(UnsafeFormatError, match="leading zeros"):
            walk(bad_memo)
    # M2: underscore rejected in FLOAT decimal lines, matching CPython pickle.loads.
    assert walk(b"F1.5\n.") == 1.5
    for bad_float in (b"F1_0\n.", b"F1_0.5\n."):
        with pytest.raises(UnsafeFormatError, match="_"):
            walk(bad_float)
    # M3: max_paths_per_tensor refusal hint names WalkBudget(max_paths_per_tensor=...).
    w = torch.arange(4.0)
    p_tied = tmp_path / "tied_hint.pt"
    torch.save({"a": w, "b": w, "c": w}, p_tied)
    with pytest.raises(UnsafeFormatError, match="tensor aliased by 3 paths") as ei:
        read_torch_zip(fd_of(p_tied), budget=WalkBudget(max_paths_per_tensor=2))
    assert ei.value.hint is not None
    assert "WalkBudget(max_paths_per_tensor=...)" in ei.value.hint
    assert "do not raise" in ei.value.hint
    assert not any(ch.isdigit() for ch in ei.value.hint)
    # M4: _read_member is not even called when e.usize exceeds remaining alloc budget.
    entries = fx.minimal_archive()
    entries[0] = fx.RawEntry("archive/data.pkl", b"\x80\x02N." + b"\0" * 500_000, method=8)
    p_m4 = tmp_path / "m4.pt"
    fx.raw_zip(p_m4, entries)
    called_members: list[str] = []
    real_read = _torchzip._read_member

    def spy(fd: int, e: Any, limit: int) -> bytes:
        called_members.append(e.name)
        return real_read(fd, e, limit)

    monkeypatch.setattr(_torchzip, "_read_member", spy)
    # Budget of 1000 alloc units (64 KiB): fits the 4-entry directory (~2 KiB) and byteorder,
    # but NOT the 500 KiB declared usize of data.pkl, so data.pkl must not be inflated.
    with pytest.raises(UnsafeFormatError, match="alloc units") as ei2:
        read_torch_zip(fd_of(p_m4), budget=WalkBudget(max_alloc_units=1000))
    assert ei2.value.code == "donor.budget"
    assert ei2.value.hint is not None
    assert "WalkBudget(max_alloc_units=...)" in ei2.value.hint
    assert "archive/data.pkl" not in called_members
    # I3: directory pre-check refusal also gives actionable non-numeric hint.
    p_many = tmp_path / "dir_hint.pt"
    fx.zip64_archive(p_many, [("a/data.pkl", b"\x80\x02N.")], 20_000)
    with pytest.raises(UnsafeFormatError, match="zip directory") as ei3:
        read_torch_zip(fd_of(p_many), budget=WalkBudget(max_alloc_units=10_000))
    assert ei3.value.hint is not None
    assert "WalkBudget(max_alloc_units=...)" in ei3.value.hint
    assert "do not raise" in ei3.value.hint
    assert not any(ch.isdigit() for ch in ei3.value.hint)


def test_round5_escaped_string_chunking_bounded_rss(tmp_path: Path) -> None:
    """Two-level chunking in _JsonReader._read_string bounds live memory on millions of
    short escaped string pieces in both safetensors headers and index JSON files."""
    # Valid 96 MB safetensors header with 24M short UCS-2 + escape pairs (~2.02 GiB without
    # two-level chunking; bounded well under 512 MiB with it).
    p_st = tmp_path / "esc.safetensors"
    hdr = b'{"__metadata__":{"k":"' + b"\xc4\x80\\n" * 24_000_000 + b'"}}'
    _st_file(p_st, hdr, b"")
    out_st = _capped("safetensors", p_st)
    assert out_st["result"] == "refused", out_st
    assert out_st["code"] == "donor.budget", out_st
    assert out_st["extra_mib"] < 384, out_st
    assert out_st["seconds"] < 30, out_st

    # Valid 64 MB index.json with 16M short ASCII + escape pairs.
    p_idx = tmp_path / "esc.safetensors.index.json"
    p_idx.write_bytes(
        b'{"metadata":{"k":"' + b"ab\\n" * 16_000_000 + b'"},"weight_map":{"w":"s.safetensors"}}'
    )
    out_idx = _capped("index", p_idx)
    assert out_idx["extra_mib"] < 384, out_idx
    assert out_idx["seconds"] < 30, out_idx
