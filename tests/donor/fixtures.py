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
    flags: int = 0


def _local(name: bytes, payload: bytes, method: int, crc: int, usize: int, flags: int = 0) -> bytes:
    descriptor = bool(flags & 0x08)  # sizes follow the data, the header says 0
    return (
        struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,
            20,
            flags,
            method,
            0,
            0,
            crc,
            0 if descriptor else len(payload),
            0 if descriptor else usize,
            len(name),
            0,
        )
        + name
        + payload
    )


def _central(
    name: bytes, method: int, crc: int, csize: int, usize: int, off: int, flags: int = 0
) -> bytes:
    return (
        struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50,
            20,
            20,
            flags,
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
            body += _local(name, payload, e.method, crc, len(e.data), e.flags)
        size = len(payload) if e.declared_size is None else e.declared_size
        usize = len(e.data) if e.declared_size is None else e.declared_size
        records.append(_central(name, e.method, crc, size, usize, off, e.flags))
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


# --------------------------------------------------------------------------- resource probes
# Hostile files from the security review (fix round 1): each must be refused with bounded
# memory and time. ``put``/``get`` are LONG_BINPUT/LONG_BINGET; ``bu`` is BINUNICODE8.


def _bu(s: str) -> bytes:
    b = s.encode()
    return b"\x8d" + struct.pack("<Q", len(b)) + b


def _put(i: int) -> bytes:
    return b"r" + struct.pack("<I", i)


def _get(i: int) -> bytes:
    return b"j" + struct.pack("<I", i)


def probe_pickle(which: str, k: int, n: int) -> bytes:
    """The walker blow-ups: ``path`` (a long key over a list of ``n`` memo references),
    ``encode`` (``_codecs.encode`` of one ``k``-char string ``n`` times through the memo),
    ``odict`` (``OrderedDict`` of one ``k``-pair list ``n`` times) and ``build`` (``n``
    BUILDs of one ``k``-entry state on one object)."""
    p = b"\x80\x04"
    if which == "path":
        lst = b"]" + b"N" + _put(0) + b"0" + b"(" + _get(0) * n + b"e"
        return p + b"}" + _bu("A" * k) + lst + b"s."
    if which == "encode":
        p += b"c_codecs\nencode\n" + _put(0) + b"0" + _bu("A" * k) + _bu("latin1") + b"\x86"
        p += _put(1) + b"0"
        return p + b"](" + (_get(0) + _get(1) + b"R") * n + b"e."
    if which == "odict":
        p += b"ccollections\nOrderedDict\n" + _put(0) + b"0" + b"]("
        p += b"".join(b"J" + struct.pack("<i", i) + b"N\x86" for i in range(k))
        p += b"e\x85" + _put(1) + b"0"
        return p + b"](" + (_get(0) + _get(1) + b"R") * n + b"e."
    if which == "build":
        p += b"}(" + b"".join(_bu(f"k{i}") + b"N" for i in range(k)) + b"u" + _put(0) + b"0"
        return p + b"cfoo\nBar\n)R" + (_get(0) + b"b") * n + b"."
    raise ValueError(which)


def bigint_safetensors(path: Path, digits: int = 5000) -> None:
    """A safetensors header with a ``digits``-digit shape entry."""
    h = b'{"a":{"dtype":"F32","shape":[1' + b"0" * digits + b'],"data_offsets":[0,4]}}'
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * 4)


def zip64_lie(path: Path, extra_entries: int = 50) -> None:
    """A zip whose classic end record claims 1 entry while a zip64 end record (which
    CPython's zipfile prefers) lists them all."""
    import io
    import pickle
    import zipfile

    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("a/data.pkl", pickle.dumps({"x": 1}, protocol=2))
        for i in range(extra_entries):
            z.writestr(f"a/extra{i}", b"")
    raw = b.getvalue()
    e = raw.rfind(b"PK\x05\x06")
    _, _, _, _, cnt, cds, cdo, _ = struct.unpack("<IHHHHIIH", raw[e : e + 22])
    z64 = struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, 45, 45, 0, 0, cnt, cnt, cds, cdo)
    loc = struct.pack("<IIQI", 0x07064B50, 0, e, 1)
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, cds, cdo, 0)
    path.write_bytes(raw[:e] + z64 + loc + eocd)


def _tensor_ref(n: int = 2) -> bytes:
    """A ``_rebuild_tensor_v2`` call for ``n`` float32 elements of storage ``"0"``."""
    return (
        global_("torch._utils", "_rebuild_tensor_v2")
        + b"(("
        + unicode("storage")
        + global_("torch", "FloatStorage")
        + unicode("0")
        + unicode("cpu")
        + b"K"
        + bytes([n])
        + b"tQK\x00K"
        + bytes([n])
        + b"\x85K\x01\x85\x89"
        + global_("collections", "OrderedDict")
        + b")RtR"
    )


def deep_path_pickle(depth: int, key_chars: int, copies: int) -> bytes:
    """``copies`` distinct tensors, each nested ``depth`` dicts deep under one shared
    ``key_chars``-char key: every tensor has a long path to render."""
    p = b"\x80\x02" + unicode("k" * key_chars) + _put(0) + b"0" + b"]("
    for _ in range(copies):
        p += _tensor_ref()
        for _ in range(depth):
            p += _put(1) + b"0" + b"}" + _get(0) + _get(1) + b"s"
    return p + b"e."


def _b36(i: int) -> str:
    s = ""
    while True:
        s = "0123456789abcdefghijklmnopqrstuvwxyz"[i % 36] + s
        i //= 36
        if not i:
            return s


def zip64_archive(path: Path, members: Sequence[tuple[str, bytes]], filler: int) -> None:
    """A zip64 archive (as torch writes past 65535 entries) of ``members`` plus ``filler``
    empty entries: many declared entries for little file."""
    off = 0
    cd: list[bytes] = []
    with open(path, "wb") as f:
        names = [*members, *((f"a/{_b36(i)}", b"") for i in range(filler))]
        for name, data in names:
            nb = name.encode()
            crc = zlib.crc32(data)
            hdr = struct.pack(
                "<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0, crc, len(data), len(data), len(nb), 0
            )
            f.write(hdr + nb + data)
            cd.append(
                struct.pack(
                    "<4sHHHHHHIIIHHHHHII",
                    b"PK\x01\x02",
                    20,
                    20,
                    0,
                    0,
                    0,
                    0,
                    crc,
                    len(data),
                    len(data),
                    len(nb),
                    0,
                    0,
                    0,
                    0,
                    0,
                    off,
                )
                + nb
            )
            off += len(hdr) + len(nb) + len(data)
        cdb = b"".join(cd)
        n = len(names)
        f.write(cdb)
        z64 = off + len(cdb)
        f.write(struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(cdb), off))
        f.write(struct.pack("<4sIQI", b"PK\x06\x07", 0, z64, 1))
        f.write(struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, len(cdb), off, 0))


def set_flood_pickle(members: int = 19661, calls: int = 200_000) -> bytes:
    """``builtins.set`` of one ``members``-int list, ``calls`` times through the memo."""
    p = b"\x80\x02cbuiltins\nset\nq\x00]q\x01("
    p += b"".join(b"J" + struct.pack("<i", i) for i in range(members)) + b"e"
    return p + b"h\x00h\x01\x85R" * calls + b"."


def dag_pickle(width: int, depth: int) -> bytes:
    """One tensor reached by ``width ** depth`` paths through a few-KB DAG of lists."""
    p = b"\x80\x02" + _tensor_ref(1) + b"q\x00" + b"0"
    for d in range(1, depth + 1):
        p += b"](" + (b"h" + bytes([d - 1])) * width + b"eq" + bytes([d]) + b"0"
    return p + b"h" + bytes([depth]) + b"."


def padded_set_flood(path: Path, pad: int) -> None:
    """A deflated ``data.pkl`` that is a set flood followed by ``pad`` bytes of zeros: the
    file is small, the declared pickle large."""
    p = set_flood_pickle()[:-1]
    p += b"\x00" * (pad - len(p))
    raw_zip(path, [RawEntry("a/data.pkl", p, method=zlib.DEFLATED), RawEntry("a/x", b"")])


# --------------------------------------------------------------------------- round 4 probes


def _zip_stream(path: Path, entries: Sequence[tuple[str, bytes, int]]) -> None:
    """Write a UTF-8 zip (auto-zip64 when needed) with per-entry compression method."""
    off = 0
    cd: list[bytes] = []
    with open(path, "wb") as f:
        for name, data, method in entries:
            nb = name.encode("utf-8")
            flags = 0x800
            crc = zlib.crc32(data)
            if method == zlib.DEFLATED:
                c = zlib.compressobj(9, zlib.DEFLATED, -15)
                payload = c.compress(data) + c.flush()
            else:
                payload = data
            hdr = struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50,
                20,
                flags,
                method,
                0,
                0,
                crc,
                len(payload),
                len(data),
                len(nb),
                0,
            )
            f.write(hdr + nb + payload)
            cd.append(
                struct.pack(
                    "<4sHHHHHHIIIHHHHHII",
                    b"PK\x01\x02",
                    20,
                    20,
                    flags,
                    method,
                    0,
                    0,
                    crc,
                    len(payload),
                    len(data),
                    len(nb),
                    0,
                    0,
                    0,
                    0,
                    0,
                    off,
                )
                + nb
            )
            off += len(hdr) + len(nb) + len(payload)
        cdb = b"".join(cd)
        n = len(entries)
        f.write(cdb)
        if n >= 0xFFFF or off >= 0xFFFFFFFF or len(cdb) >= 0xFFFFFFFF:
            z64 = off + len(cdb)
            f.write(
                struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(cdb), off)
            )
            f.write(struct.pack("<4sIQI", b"PK\x06\x07", 0, z64, 1))
            f.write(
                struct.pack(
                    "<4sHHHHIIH",
                    b"PK\x05\x06",
                    0,
                    0,
                    0xFFFF,
                    0xFFFF,
                    min(len(cdb), 0xFFFFFFFF),
                    min(off, 0xFFFFFFFF),
                    0,
                )
            )
        else:
            f.write(struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, n, n, len(cdb), off, 0))


def opaque_call_pickle(
    mod: str, name: str, calls: int, *, call_result: bool = False, distinct: bool = False
) -> bytes:
    """Memoize an ``Opaque(mod, name)`` (or its ``OpaqueObject``) and call it ``calls``
    times. With ``distinct=True``, each iteration builds a fresh ``OpaqueObject`` and
    calls it once."""
    if distinct:
        return (
            b"\x80\x04"
            + unicode(mod)
            + unicode(name)
            + b"\x93\x940]("
            + b"h\x00)R)R" * calls
            + b"e."
        )
    if call_result:
        return (
            b"\x80\x04"
            + unicode(mod)
            + unicode(name)
            + b"\x93)R\x940]("
            + b"h\x00)R" * calls
            + b"e."
        )
    return b"\x80\x04" + unicode(mod) + unicode(name) + b"\x93\x940](" + b"h\x00)R" * calls + b"e."


def stack_global_flood_pickle(mod: str, name: str, count: int) -> bytes:
    """Push ``count`` fresh ``Opaque`` instances via ``STACK_GLOBAL`` from memoized strings."""
    return (
        b"\x80\x04"
        + unicode(mod)
        + b"q\x000"
        + unicode(name)
        + b"q\x010]("
        + b"h\x00h\x01\x93" * count
        + b"e."
    )


def odict_build_flood_pickle(count: int) -> bytes:
    """Build ``count`` empty ``PickledOrderedDict``s and ``BUILD`` each with ``{}``."""
    return b"\x80\x04ccollections\nOrderedDict\nq\x000}q\x010](" + b"h\x00)Rh\x01b" * count + b"e."


def ucs4_cd_zip(path: Path, count: int = 3800) -> None:
    """A zip with ``count`` UTF-8 entry names of ~64 KiB each containing a UCS-4 codepoint."""
    entries: list[tuple[str, bytes, int]] = [("a/data.pkl", b"\x80\x02N.", 0)]
    for i in range(count):
        entries.append((f"a/{i:05d}" + "x" * 65_500 + "\U0001f600", b"", 0))
    _zip_stream(path, entries)


def ucs4_pickle_zip(path: Path, count: int = 60, chars_each: int = 1_000_000) -> None:
    """A small deflated zip whose pickle pushes ``count`` UCS-4 strings of ``chars_each``."""
    s = "a" * chars_each + "\U0001f600"
    pkl = b"\x80\x04](" + unicode(s) * count + b"e."
    _zip_stream(path, [("a/data.pkl", pkl, zlib.DEFLATED)])


def small_dict_flood_zip(path: Path, dicts: int = 2_500_000, filler: int = 200_000) -> None:
    """A deflated pickle creating ``dicts`` 1-item ``{0: 0}`` dicts with ``filler`` zip entries."""
    pkl = b"\x80\x04](" + b"}K\x00K\x00s" * dicts + b"e."
    entries: list[tuple[str, bytes, int]] = [("a/data.pkl", pkl, zlib.DEFLATED)]
    entries.extend((f"a/{i:x}", b"", 0) for i in range(filler))
    _zip_stream(path, entries)


def small_list_flood_zip(path: Path, lists: int = 4_000_000, filler: int = 200_000) -> None:
    """A deflated pickle creating ``lists`` 1-item ``[0]`` lists with ``filler`` zip entries."""
    pkl = b"\x80\x04](" + b"]K\x00a" * lists + b"e."
    entries: list[tuple[str, bytes, int]] = [("a/data.pkl", pkl, zlib.DEFLATED)]
    entries.extend((f"a/{i:x}", b"", 0) for i in range(filler))
    _zip_stream(path, entries)


def storage_ref_flood_zip(path: Path, calls: int = 2_000_000, filler: int = 100_000) -> None:
    """A deflated pickle emitting ``calls`` ``BINPERSID``s referencing one 256-char key."""
    k256 = "k" * 256
    pkl = (
        b"\x80\x04("
        + unicode("storage")
        + b"ctorch\nFloatStorage\n"
        + unicode(k256)
        + unicode("cpu")
        + b"K\x01tq\x000]("
        + b"h\x00Q" * calls
        + b"e."
    )
    entries: list[tuple[str, bytes, int]] = [
        ("a/data.pkl", pkl, zlib.DEFLATED),
        (f"a/data/{k256}", b"\0" * 4, 0),
    ]
    entries.extend((f"a/{i:x}", b"", 0) for i in range(filler))
    _zip_stream(path, entries)


def tensor_rank64_flood_zip(path: Path, calls: int = 1_000_000, filler: int = 100_000) -> None:
    """A deflated pickle rebuilding ``calls`` rank-64 tensors sharing shape/stride tuples."""
    t64 = b"(" + b"K\x01" * 64 + b"t"
    pkl = (
        b"\x80\x04ctorch._utils\n_rebuild_tensor_v2\nq\x000("
        + unicode("storage")
        + b"ctorch\nFloatStorage\n"
        + unicode("0")
        + unicode("cpu")
        + b"K\x01tQq\x010"
        + t64
        + b"q\x020ccollections\nOrderedDict\n)Rq\x030"
        + b"(h\x01K\x00h\x02h\x02\x89h\x03tq\x040]("
        + b"h\x00h\x04R" * calls
        + b"e."
    )
    entries: list[tuple[str, bytes, int]] = [
        ("a/data.pkl", pkl, zlib.DEFLATED),
        ("a/data/0", b"\0" * 4, 0),
    ]
    entries.extend((f"a/{i:x}", b"", 0) for i in range(filler))
    _zip_stream(path, entries)


def st_container_bomb(path: Path, *, wrapped: bool = False, kind: bytes = b"{}") -> None:
    """A ~100 MB safetensors header full of empty JSON containers."""
    body = kind + b","
    n = 33_000_000
    h = b'{"a":[' + body * n + kind + b"]}" if wrapped else b"[" + body * n + kind + b"]"
    path.write_bytes(struct.pack("<Q", len(h)) + h)


def st_zero_byte_tensors(path: Path, count: int = 1_700_000) -> None:
    """A valid ~97 MB safetensors header declaring ``count`` 0-byte tensors."""
    parts = [
        f'"{i}":{{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}'.encode() for i in range(count)
    ]
    h = b"{" + b",".join(parts) + b"}"
    path.write_bytes(struct.pack("<Q", len(h)) + h)


def st_ucs4_metadata(path: Path, ascii_bytes: int = 99_000_000, *, escaped: bool = False) -> None:
    """A ~99 MB safetensors header whose ``__metadata__`` value triggers UCS-4 widening."""
    tail = b"\\uD83D\\uDE00" if escaped else "\U0001f600".encode()
    h = b'{"__metadata__":{"k":"' + b"a" * ascii_bytes + tail + b'"}}'
    path.write_bytes(struct.pack("<Q", len(h)) + h)


def index_bomb(path: Path, *, wrapped: bool = False) -> None:
    """A ~64 MiB index JSON full of empty containers."""
    n = 21_000_000
    if wrapped:
        path.write_bytes(b'{"metadata":[' + b"{}," * n + b'{},"weight_map":{}}')
    else:
        path.write_bytes(b"[" + b"{}," * n + b"{}]")
