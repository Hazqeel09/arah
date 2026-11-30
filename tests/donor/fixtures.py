"""Builders for donor files used by the format tests: real torch files and hostile ones.

Every builder writes to a path the test gives (always under ``tmp_path``); nothing here
is a checked-in binary. Hostile pickles are written opcode by opcode so the bytes are
exactly what a test claims, and hostile zips are assembled from raw local headers and
central directory records so their structure can lie in ways ``zipfile`` would refuse to
write.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import struct
import tarfile
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

# --------------------------------------------------------------------------- pickles


def op(code: bytes, *args: bytes) -> bytes:
    """One opcode and its raw argument bytes."""
    return code + b"".join(args)


def unicode(s: str) -> bytes:
    """A BINUNICODE push of ``s``."""
    b = s.encode("utf-8")
    return b"X" + struct.pack("<I", len(b)) + b


def global_(module: str, name: str) -> bytes:
    """A protocol-0 ``GLOBAL module name``."""
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


def system_call(sentinel: Path) -> bytes:
    """``os.system("touch <sentinel>")`` via GLOBAL posix system + REDUCE (protocol 0)."""
    return global_("posix", "system") + b"(" + unicode(f"touch {sentinel}") + b"tR."


def eval_call(sentinel: Path, fn: str = "eval") -> bytes:
    """``builtins.eval``/``exec`` of code that would create ``sentinel``."""
    code = f"open({str(sentinel)!r}, 'w').close()"
    return global_("builtins", fn) + b"(" + unicode(code) + b"tR."


def getattr_chain(sentinel: Path) -> bytes:
    """``getattr(__import__('os'), 'system')('touch <sentinel>')``."""
    return (
        global_("builtins", "getattr")
        + b"("
        + global_("builtins", "__import__")
        + b"("
        + unicode("os")
        + b"tR"
        + unicode("system")
        + b"tR"
        + b"("
        + unicode(f"touch {sentinel}")
        + b"tR."
    )


class Gadget:
    """An object whose ``__reduce__`` makes ``pickle`` emit an ``os.system`` call."""

    def __init__(self, sentinel: Path) -> None:
        self.sentinel = sentinel

    def __reduce__(self) -> tuple[Any, ...]:
        return (os.system, (f"touch {self.sentinel}",))


@dataclasses.dataclass
class HyperParams:
    """A user dataclass stored in a Lightning-style checkpoint's ``hyper_parameters``."""

    width: int
    lr: float
    name: str


def canary_module(directory: Path, sentinel: Path, name: str = "arah_canary_mod") -> str:
    """Write an importable module whose import (or whose ``Boom`` call) creates
    ``sentinel``; return its module name. The caller puts ``directory`` on ``sys.path``."""
    (directory / f"{name}.py").write_text(
        f"open({str(sentinel)!r}, 'w').close()\n"
        "class Boom:\n"
        "    def __init__(self, *a, **k):\n"
        f"        open({str(sentinel)!r}, 'w').close()\n"
        "    def __setstate__(self, s):\n"
        f"        open({str(sentinel)!r}, 'w').close()\n"
    )
    return name


# --------------------------------------------------------------------------- torch files


def shared_state_dict() -> collections.OrderedDict[str, torch.Tensor]:
    """Twelve tensors: shared storages, non-contiguous and zero strides, several dtypes."""
    g = torch.Generator().manual_seed(0)
    base = torch.randn(4, 6, generator=g)
    sd: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
    sd["base"] = base
    sd["transposed"] = base.t()  # same storage, swapped strides
    sd["rows"] = base[1:3]  # same storage, offset 6
    sd["cols"] = base[:, ::2]  # same storage, stride (6, 2)
    sd["alias"] = base  # the same tensor object again
    sd["expanded"] = torch.arange(3.0).unsqueeze(0).expand(5, 3)  # zero stride
    sd["bf16"] = torch.randn(3, 5, generator=g).to(torch.bfloat16)
    sd["int8"] = torch.randint(-128, 127, (7,), dtype=torch.int8, generator=g)
    sd["f16"] = torch.randn(2, 2, generator=g).half()
    sd["f64_scalar"] = torch.tensor(3.25, dtype=torch.float64)
    sd["uint16"] = torch.arange(10, dtype=torch.int32).to(
        torch.uint16
    )  # saved with _rebuild_tensor_v3
    sd["f8"] = torch.randn(4, generator=g).to(torch.float8_e4m3fn)  # also v3
    return sd


def save_lightning_ckpt(path: Path) -> dict[str, Any]:
    """A Lightning-style checkpoint: a state dict plus a user dataclass, optimizer state
    and plain metadata. Returns the saved object."""
    g = torch.Generator().manual_seed(1)
    w = torch.nn.Parameter(torch.randn(3, 2, generator=g))
    obj: dict[str, Any] = {
        "epoch": 3,
        "global_step": 120,
        "pytorch-lightning_version": "2.5.0",
        "state_dict": collections.OrderedDict(
            [("model.layer.weight", w.detach()), ("model.layer.bias", torch.zeros(3))]
        ),
        "hyper_parameters": {"cfg": HyperParams(8, 1e-3, "tiny"), "tags": {"a", "b"}},
        "optimizer_states": [
            {
                "state": {0: {"exp_avg": torch.ones(3, 2), "step": torch.tensor(5.0)}},
                "param_groups": [{"lr": 1e-3, "params": [0]}],
            }
        ],
        "param": w,
        "blob": b"\x00\x01raw",
    }
    torch.save(obj, path)
    return obj


def legacy_tar(path: Path) -> None:
    """A tar archive shaped like torch's pre-1.6 tar checkpoints."""
    with tarfile.open(path, "w") as tf:
        for name, data in (("sys_info", b"\x80\x02}q\x00."), ("pickle", b"\x80\x02N.")):
            p = path.parent / name
            p.write_bytes(data)
            tf.add(p, arcname=name)


# --------------------------------------------------------------------------- raw zips


@dataclasses.dataclass
class RawEntry:
    """One entry of a hand-built zip. ``offset`` overrides where the central directory
    says the local header is; ``declared_size`` overrides the sizes it records."""

    name: str
    data: bytes
    method: int = 0
    offset: int | None = None
    declared_size: int | None = None
    write_local: bool = True


def _local(name: bytes, payload: bytes, method: int, crc: int, usize: int) -> bytes:
    return (
        struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,
            20,
            0,
            method,
            0,
            0,
            crc,
            len(payload),
            usize,
            len(name),
            0,
        )
        + name
        + payload
    )


def _central(name: bytes, method: int, crc: int, csize: int, usize: int, off: int) -> bytes:
    return (
        struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50,
            20,
            20,
            0,
            method,
            0,
            0,
            crc,
            csize,
            usize,
            len(name),
            0,
            0,
            0,
            0,
            0,
            off,
        )
        + name
    )


def raw_zip(
    path: Path,
    entries: Sequence[RawEntry],
    *,
    eocd_count: int | None = None,
    eocd_cd_size: int | None = None,
) -> None:
    """Write a zip from raw records; the EOCD record count and directory size may lie."""
    body = b""
    records: list[bytes] = []
    for e in entries:
        name = e.name.encode()
        payload = e.data
        if e.method:
            c = zlib.compressobj(9, zlib.DEFLATED, -15)
            payload = c.compress(e.data) + c.flush()
        crc = zlib.crc32(e.data)
        off = len(body) if e.offset is None else e.offset
        if e.write_local:
            body += _local(name, payload, e.method, crc, len(e.data))
        size = len(payload) if e.declared_size is None else e.declared_size
        usize = len(e.data) if e.declared_size is None else e.declared_size
        records.append(_central(name, e.method, crc, size, usize, off))
    cd = b"".join(records)
    count = len(entries) if eocd_count is None else eocd_count
    cd_size = len(cd) if eocd_cd_size is None else eocd_cd_size
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, count, count, cd_size, len(body), 0)
    path.write_bytes(body + cd + eocd)


def minimal_archive(prefix: str = "archive") -> list[RawEntry]:
    """The entries of a valid one-tensor torch zip: ``{"w": tensor([1., 2.])}``."""
    pkl = (
        b"\x80\x02"
        + b"}"
        + unicode("w")
        + global_("torch._utils", "_rebuild_tensor_v2")
        + b"(("
        + unicode("storage")
        + global_("torch", "FloatStorage")
        + unicode("0")
        + unicode("cpu")
        + b"K\x02tQ"  # BININT1 2, TUPLE, BINPERSID
        + b"K\x00K\x02\x85K\x01\x85\x89"  # offset 0, (2,), (1,), False
        + global_("collections", "OrderedDict")
        + b")Rt"  # OrderedDict(), TUPLE (closes the outer MARK)
        + b"Rs."  # REDUCE, SETITEM, STOP
    )
    return [
        RawEntry(f"{prefix}/data.pkl", pkl),
        RawEntry(f"{prefix}/byteorder", b"little"),
        RawEntry(f"{prefix}/data/0", struct.pack("<2f", 1.0, 2.0)),
        RawEntry(f"{prefix}/version", b"3\n"),
    ]


# --------------------------------------------------------------------------- canaries


@contextmanager
def tripwires(calls: list[str]) -> Iterator[None]:
    """Replace the functions a hostile pickle would need with recorders.

    Anything that executes code, imports a module or unpickles with the real machinery
    appends its name to ``calls`` instead of running.
    """
    import builtins
    import importlib
    import pickle

    saved: list[tuple[Any, str, Any]] = []

    def patch(obj: Any, attr: str, label: str) -> None:
        saved.append((obj, attr, getattr(obj, attr)))

        def recorder(*a: Any, **k: Any) -> Any:
            calls.append(label)
            raise AssertionError(f"{label} was called while reading a donor")

        setattr(obj, attr, recorder)

    try:
        patch(os, "system", "os.system")
        patch(os, "popen", "os.popen")
        patch(builtins, "eval", "eval")
        patch(builtins, "exec", "exec")
        patch(builtins, "__import__", "__import__")
        patch(importlib, "import_module", "importlib.import_module")
        patch(pickle, "loads", "pickle.loads")
        patch(pickle, "load", "pickle.load")
        patch(pickle, "Unpickler", "pickle.Unpickler")
        patch(pickle._Unpickler, "find_class", "Unpickler.find_class")
        patch(torch, "load", "torch.load")
        yield
    finally:
        for obj, attr, value in reversed(saved):
            setattr(obj, attr, value)
