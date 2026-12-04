"""Shared safetensors and file helpers used by checkpoints and the weight store.

Everything here moved verbatim out of :mod:`arah.checkpoint`; the bytes written are
unchanged (a file is byte-identical to ``safetensors.torch.save_file``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import safetensors
import torch
from safetensors import SafetensorError, safe_open

import arah
from arah import tensor_id

if TYPE_CHECKING:  # typing only: arah.module imports this package's checkpoint, not _io
    from arah.module import _Group
from arah.errors import ArahError, CheckpointError, StoreError
from arah.recipe.base import MAX_RANK
from arah.tensor_id import digest, dtype_from_name, dtype_name

__all__ = [
    "NAME_RE",
    "ST_DTYPE",
    "ST_DTYPE_BITS",
    "ST_MAX_HEADER_BYTES",
    "ST_METADATA",
    "ST_ORDER",
    "ST_READ_DTYPE",
    "Entry",
    "TensorMeta",
    "check_name",
    "check_schema_entry",
    "compare_schema",
    "environment",
    "file_sha256",
    "fsync_dir",
    "get_tensor",
    "model_schema",
    "open_safetensors",
    "st_header",
    "write_bytes",
    "write_safetensors",
]

HASH_BUFFER = 1024 * 1024
ST_METADATA: dict[str, str] = {"format": "pt"}
MAX_NAME = 4096
MAX_BYTES = 2**63 - 1

NAME_RE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
SCHEMA_KEYS = frozenset({"kind", "shape", "dtype", "aliases", "requires_grad"})

ST_DTYPE: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
    torch.float8_e4m3fnuz: "F8_E4M3FNUZ",
    torch.float8_e5m2fnuz: "F8_E5M2FNUZ",
    torch.uint16: "U16",
    torch.uint32: "U32",
    torch.uint64: "U64",
}

_FLOAT8_E8M0: torch.dtype | None = getattr(torch, "float8_e8m0fnu", None)

ST_READ_DTYPE: dict[str, torch.dtype] = {
    **{v: k for k, v in ST_DTYPE.items()},
    "F8_E8M0": _FLOAT8_E8M0 if _FLOAT8_E8M0 is not None else torch.uint8,
    "F4": torch.uint8,
}
"""Safetensors dtype tag -> PyTorch storage dtype for reading donor checkpoints.

Extends :data:`ST_DTYPE` (whose round-trip checkpoint/store table is unchanged) with
OCP Microscaling (MX) frontier dtypes:

* ``"F8_E8M0"``: 8-bit unsigned power-of-two exponent block scale (``2^(e - 127)`` for
  ``e in 0..254``, ``NaN`` for ``255``), mapped to ``torch.float8_e8m0fnu`` when present
  in the active PyTorch build or ``torch.uint8`` otherwise.
* ``"F4"``: 4-bit OCP FP4 E2M1 packed two elements per byte (low nibble first), mapped to
  ``torch.uint8`` with exact safetensors 4-bit byte-boundary validation.
"""

ST_DTYPE_BITS: dict[str, int] = {
    **{v: k.itemsize * 8 for k, v in ST_DTYPE.items()},
    "F8_E8M0": 8,
    "F4": 4,
}
"""Exact logical bit width per element for every safetensors dtype in :data:`ST_READ_DTYPE`."""

# Data-section order of safetensors.torch.save_file: its Rust dtype enum, largest first
# (itemsize descending, so every tensor starts at a multiple of its itemsize), then key.
ST_ORDER: tuple[str, ...] = (
    "U64",
    "I64",
    "F64",
    "F32",
    "U32",
    "I32",
    "BF16",
    "F16",
    "U16",
    "I16",
    "F8_E5M2FNUZ",
    "F8_E4M3FNUZ",
    "F8_E4M3",
    "F8_E5M2",
    "I8",
    "U8",
    "BOOL",
)
_ST_RANK = {name: i for i, name in enumerate(ST_ORDER)}

ST_MAX_HEADER_BYTES: int = 100_000_000
"""Largest safetensors header the safetensors reader accepts; writers refuse beyond."""

# Errors safetensors (Rust and its Python shim) raises for unreadable files.
ST_ERRORS: tuple[type[BaseException], ...] = (
    SafetensorError,
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    TypeError,
)

Entry = tuple[str, Callable[[], torch.Tensor], str | None]
"""A tensor to write: (key, getter, expected digest or None to skip digest check)."""

TensorMeta = tuple[torch.dtype, tuple[int, ...]]
"""Known ``(dtype, shape)`` metadata for an entry, allowing single-pass safetensors writes."""

Fail = Callable[[str, str], ArahError]
"""Builds the error to raise for a problem: ``fail(where, message)``."""

Opener = Callable[[str, int], int]
"""An ``opener`` for :func:`open`: ``(name, flags) -> fd``."""


def fail_checkpoint(where: str, message: str) -> CheckpointError:
    """The default :data:`Fail`: a ``checkpoint.invalid`` error located at ``where``.

    An empty ``where`` (a problem with the whole file, not a place in it) gives a bare
    :class:`~arah.errors.CheckpointError` with no code or path.
    """
    if not where:
        return CheckpointError(message)
    return CheckpointError(f"{where}: {message}", code="checkpoint.invalid", path=where)


def fail_store(where: str, message: str) -> StoreError:
    """A :data:`Fail` for the weight store: a :class:`~arah.errors.StoreError` (default code
    ``store.error``) located at ``where`` (a bare message when ``where`` is empty)."""
    if not where:
        return StoreError(message)
    return StoreError(f"{where}: {message}", path=where)


# --------------------------------------------------------------------------- validation


def _name_problem(name: object) -> str | None:
    if type(name) is not str or len(name) > MAX_NAME or not NAME_RE.fullmatch(name):
        return (
            f"{name!r} is not a valid tensor name: names are dot-separated segments of ASCII "
            f"letters, digits and '_' (at most {MAX_NAME} characters); rename the attribute"
        )
    return None


def check_name(name: object, where: str, fail: Fail = fail_checkpoint) -> str:
    """Return ``name`` if it is a valid tensor name, else raise ``fail(where, problem)``."""
    problem = _name_problem(name)
    if problem is not None:
        raise fail(where, problem)
    assert type(name) is str
    return name


def exact(d: object, keys: frozenset[str], where: str, fail: Fail) -> dict[str, Any]:
    """Return ``d`` if it is a dict with exactly ``keys``, else raise ``fail(where, ...)``."""
    if type(d) is not dict:
        raise fail(where, f"must be a JSON object, got {type(d).__name__}")
    if set(d) != keys:
        missing = sorted(keys - set(d))
        extra = sorted(map(str, set(d) - keys))
        raise fail(
            where,
            f"needs exactly the keys {sorted(keys)}; missing {missing}, unexpected {extra}",
        )
    return d


def st_dtype(dtype: torch.dtype, where: str, fail: Fail = fail_checkpoint) -> str:
    """The safetensors name of ``dtype``; ``fail`` is raised when it cannot be stored."""
    try:
        return ST_DTYPE[dtype]
    except KeyError:
        raise fail(where, f"dtype {dtype} cannot be stored in safetensors") from None


def check_schema_entry(name: str, e: object, fail: Fail = fail_checkpoint) -> None:
    """Strictly validate one ``parameter_schema`` entry; problems raise ``fail(where, msg)``."""
    where = f"parameter_schema[{name!r}]"
    m = exact(e, SCHEMA_KEYS, where, fail)
    if type(m["kind"]) is not str or m["kind"] not in ("parameter", "buffer"):
        raise fail(f"{where}.kind", f"must be 'parameter' or 'buffer', got {m['kind']!r}")
    shape = m["shape"]
    if type(shape) is not list or len(shape) > MAX_RANK:
        raise fail(f"{where}.shape", f"must be a list of at most {MAX_RANK} ints")
    numel = 1
    for d in shape:
        if type(d) is not int or d < 0:
            raise fail(f"{where}.shape", f"entries must be non-negative ints, got {shape!r}")
        numel *= d
    if type(m["dtype"]) is not str:
        raise fail(f"{where}.dtype", f"must be a string, got {m['dtype']!r}")
    try:
        dtype = dtype_from_name(m["dtype"])
    except ArahError as exc:
        raise fail(f"{where}.dtype", str(exc)) from None
    st_dtype(dtype, f"{where}.dtype", fail)
    if numel * dtype.itemsize > MAX_BYTES:
        raise fail(f"{where}.shape", f"declares {numel} elements, more than any file can hold")
    aliases = m["aliases"]
    if type(aliases) is not list:
        raise fail(f"{where}.aliases", f"must be a list of names, got {type(aliases).__name__}")
    for i, a in enumerate(aliases):
        problem = _name_problem(a)
        if problem is not None:
            raise fail(f"{where}.aliases[{i}]", problem)
    rg = m["requires_grad"]
    if type(rg) is not bool:
        raise fail(f"{where}.requires_grad", f"must be a bool, got {rg!r}")
    if rg and not dtype.is_floating_point:
        raise fail(f"{where}.requires_grad", f"a {m['dtype']} tensor cannot require grad")


# --------------------------------------------------------------------------- model walk


def _kept(g: _Group) -> bool:
    """Groups a checkpoint covers: recorded tensors, parameters, and persistent buffers.

    An unrecorded non-persistent buffer is outside checkpoints (audit lists it under
    ``unchecked_state``).
    """
    e = g.first
    return (
        g.record is not None
        or e.kind == "parameter"
        or e.local not in e.owner._non_persistent_buffers_set
    )


def model_schema(
    groups_in: Iterable[_Group],
    named: frozenset[str] = frozenset(),
    fail: Fail = fail_checkpoint,
) -> tuple[dict[str, dict[str, Any]], dict[str, _Group]]:
    """The schema of a model's groups (``arah.module._groups(model)``, passed in so this
    module never imports :mod:`arah.module`): every kept group, plus every group any of whose
    names is in ``named`` (the names a checkpoint lists, whatever their record state)."""
    schema: dict[str, dict[str, Any]] = {}
    groups: dict[str, _Group] = {}
    for g in groups_in:
        if not (_kept(g) or any(n in named for n in g.names)):
            continue
        name = g.names[0]
        for n in g.names:
            problem = _name_problem(n)
            if problem is not None:
                raise fail("model", problem)
        t = g.first.tensor
        try:
            dname = dtype_name(t.dtype)
        except ArahError:
            raise fail(repr(name), f"dtype {t.dtype} is not supported by arah") from None
        st_dtype(t.dtype, repr(name), fail)
        schema[name] = {
            "kind": g.first.kind,
            "shape": list(t.shape),
            "dtype": dname,
            "aliases": list(g.names[1:]),
            "requires_grad": bool(t.requires_grad),
        }
        groups[name] = g
    return schema, groups


def compare_schema(
    saved: Mapping[str, Mapping[str, Any]],
    live: Mapping[str, Mapping[str, Any]],
    *,
    source: str = "checkpoint",
    fail: Callable[..., ArahError] | None = None,
) -> None:
    """Compare ``saved`` schema against a live model's ``live`` schema (names, kind, dtype,
    shape and tied aliases; ``requires_grad`` is restored by the caller, not refused).

    ``source`` names where ``saved`` came from (``"checkpoint"`` or ``"commit"``). ``fail``
    takes ``(message, *, path=..., hint=...)`` and returns the error to raise (default:
    :class:`~arah.errors.CheckpointError` with code ``checkpoint.mismatch``).
    """

    def make_error(message: str, *, path: str, hint: str | None = None) -> ArahError:
        if fail is not None:
            return fail(message, path=path, hint=hint)
        return CheckpointError(message, code="checkpoint.mismatch", path=path, hint=hint)

    if set(saved) != set(live):
        raise make_error(
            f"the model's tensors differ from the {source}'s: only in the {source} "
            f"{sorted(set(saved) - set(live))}, only in the model "
            f"{sorted(set(live) - set(saved))} (tied tensors are named by their first name)",
            path="parameter_schema",
        )
    for name, m in live.items():  # model order
        s = saved[name]
        if s["kind"] != m["kind"]:
            raise make_error(
                f"{name!r}: kind differs: {source} {s['kind']!r}, model {m['kind']!r}",
                path=name,
            )
        if s["dtype"] != m["dtype"]:
            action = "saved" if source == "checkpoint" else "committed"
            verb = "load" if source == "checkpoint" else "check out"
            raise make_error(
                f"{name!r}: dtype differs: {source} {s['dtype']!r}, model {m['dtype']!r}",
                path=name,
                hint=f"if the {source} was {action} after arah.cast(model, torch.{s['dtype']}), "
                f"call arah.cast(model, torch.{s['dtype']}) on this model first, then {verb}",
            )
        if s["shape"] != m["shape"]:
            raise make_error(
                f"{name!r}: shape differs: {source} {tuple(s['shape'])}, model {tuple(m['shape'])}",
                path=name,
            )
        if set(s["aliases"]) != set(m["aliases"]):
            raise make_error(
                f"{name!r}: tied aliases differ: {source} {sorted(s['aliases'])}, model "
                f"{sorted(m['aliases'])}; tie the model's tensors as the {source} does",
                path=name,
            )


def environment() -> dict[str, str]:
    """The versions and platform a file was written under."""
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "safetensors": safetensors.__version__,
        "arah": arah.__version__,
        "platform": platform.platform(),
        "byteorder": sys.byteorder,
    }


# --------------------------------------------------------------------------- file I/O


def _build_st_header(
    entries: list[Entry],
    fail: Fail = fail_checkpoint,
    *,
    meta: Mapping[str, TensorMeta] | None = None,
) -> tuple[bytes, list[tuple[Entry, torch.dtype, tuple[int, ...]]]]:
    """Build the safetensors header bytes and return ``(header_bytes, ordered)`` where each item
    of ``ordered`` is ``(entry, dtype, shape)`` matching what was encoded in the header."""
    typed: list[tuple[tuple[int, int, str], Entry, torch.dtype, tuple[int, ...], str, int]] = []
    seen: set[str] = set()
    for e in entries:
        key = e[0]
        if key == "__metadata__":
            raise fail(
                repr(key),
                "tensor name '__metadata__' is reserved by the safetensors header format",
            )
        try:
            key.encode("utf-8")
        except UnicodeEncodeError:
            raise fail(
                repr(key),
                "tensor name contains a lone surrogate and cannot be encoded as UTF-8",
            ) from None
        if key in seen:
            raise fail(repr(key), "duplicate tensor name in safetensors header")
        seen.add(key)
        if meta is not None and key in meta:
            dtype, raw_shape = meta[key]
            shape = tuple(raw_shape)
            if any(type(d) is not int or d < 0 for d in shape):
                raise fail(repr(key), f"invalid tensor shape {raw_shape!r}")
            st = st_dtype(dtype, repr(key), fail)
            itemsize = dtype.itemsize
            n = math.prod(shape) * itemsize
        else:
            t = e[1]()
            try:
                dtype = t.dtype
                shape = tuple(t.shape)
                st = st_dtype(dtype, repr(key), fail)
                itemsize = t.element_size()
                n = t.numel() * itemsize
            finally:
                del t
        typed.append(((-itemsize, _ST_RANK[st], key), e, dtype, shape, st, n))
    typed.sort(key=lambda x: x[0])
    parts = [f'"__metadata__":{json.dumps(ST_METADATA, separators=(",", ":"))}']
    offset = 0
    for (_, _, key), _, _, shape, st, n in typed:
        dims = ",".join(str(d) for d in shape)
        parts.append(
            f'{json.dumps(key)}:{{"dtype":"{st}","shape":[{dims}],'
            f'"data_offsets":[{offset},{offset + n}]}}'
        )
        offset += n
    hb = ("{" + ",".join(parts) + "}").encode("utf-8")
    hb += b" " * (-len(hb) % 8)  # safetensors aligns the data section to 8 bytes
    if len(hb) > ST_MAX_HEADER_BYTES:
        raise fail(
            "",
            f"the safetensors header would be {len(hb)} bytes, more than the "
            f"{ST_MAX_HEADER_BYTES} safetensors readers accept; the model has too many tensors "
            "(or too long names) for one file",
        )
    return hb, [(x[1], x[2], x[3]) for x in typed]


def st_header(
    entries: list[Entry],
    fail: Fail = fail_checkpoint,
    *,
    meta: Mapping[str, TensorMeta] | None = None,
) -> tuple[bytes, list[Entry]]:
    """The safetensors header and the entries in data order.

    Data order is itemsize descending (so every tensor starts at a multiple of its itemsize:
    a hard requirement for zero-copy readers), then ``save_file``'s dtype rank, then key.
    The header lists ``__metadata__`` then the tensors in data order and is space-padded to
    a multiple of 8 bytes. For tested safetensors versions the file is byte-identical to
    ``safetensors.torch.save_file(tensors, path, metadata)``.

    When ``meta`` supplies ``(dtype, shape)`` for an entry's key, its getter is not called
    during header construction. Otherwise each getter is called once here (only dtype and shape
    are read); the writer calls it again when it streams the bytes, so no tensor is held across
    the whole save. A header over :data:`ST_MAX_HEADER_BYTES` raises ``fail('', message)``.
    """
    hb, ordered = _build_st_header(entries, fail, meta=meta)
    return hb, [e for e, _, _ in ordered]


def write_safetensors(
    path: Path,
    entries: list[Entry],
    fail: Fail = fail_checkpoint,
    opener: Opener | None = None,
    *,
    meta: Mapping[str, TensorMeta] | None = None,
) -> str:
    """Write a safetensors file tensor by tensor; return the sha256 of the whole file.

    ``opener`` is passed to :func:`open` (the store opens relative to a directory fd).
    When ``meta`` supplies ``(dtype, shape)`` for an entry's key, the header is built from
    ``meta`` so the entry's getter is called only once during the data pass.

    Refuses an existing ``path`` (opened ``"xb"``). Problems (an oversize header, a tensor
    whose digest, dtype, or shape changed while writing) raise ``fail('', message)``. When an
    entry's expected digest is ``None``, the per-tensor digest re-check is skipped, while
    ``(dtype, shape)`` stability against the header is always verified.
    """
    hb, ordered = _build_st_header(entries, fail, meta=meta)
    h = hashlib.sha256()
    with open(path, "xb", opener=opener) as f:

        def put(b: bytes | memoryview) -> None:
            f.write(b)
            h.update(b)

        put(struct.pack("<Q", len(hb)))
        put(hb)
        for (key, get, expected), header_dtype, header_shape in ordered:
            t = get()
            try:
                if t.dtype != header_dtype or tuple(t.shape) != header_shape:
                    raise fail(
                        "",
                        f"{key!r} changed while it was being saved (header recorded "
                        f"dtype={header_dtype}, shape={header_shape}; got "
                        f"dtype={t.dtype}, shape={tuple(t.shape)})",
                    )
                if expected is not None and digest(t) != expected:
                    raise fail(
                        "",
                        f"{key!r} changed while it was being saved (its digest no longer matches "
                        "its record); save again once nothing writes to the model",
                    )
                for chunk in tensor_id.byte_chunks(t):
                    try:
                        put(chunk)
                    finally:
                        del chunk
            finally:
                del t
        f.flush()
        os.fsync(f.fileno())
    return h.hexdigest()


def write_bytes(path: Path, data: bytes, opener: Opener | None = None) -> None:
    """Write ``data`` to a new file ``path`` (refusing an existing one) and fsync it;
    ``opener`` is passed to :func:`open`."""
    with open(path, "xb", opener=opener) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def fsync_dir(path: Path) -> None:
    """fsync the directory ``path`` so its entries are durable."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_sha256(path: Path, *, opener: Opener | None = None) -> str:
    """The sha256 of a file, read in 1 MiB pieces.

    ``opener`` is passed to :func:`open` (for example, to pin opens to a directory fd with
    ``O_NOFOLLOW``).
    """
    h = hashlib.sha256()
    buf = bytearray(HASH_BUFFER)
    view = memoryview(buf)
    with open(path, "rb", opener=opener) as f:
        while n := f.readinto(view):
            h.update(view[:n])
    return h.hexdigest()


def open_safetensors(path: Path, what: str, fail: Fail = fail_checkpoint) -> Any:
    """Open a safetensors file lazily on the CPU; ``what`` names it in errors."""
    try:
        return safe_open(path, framework="pt", device="cpu")
    except ST_ERRORS as exc:
        raise fail("", f"{what} is not a readable safetensors file: {exc}") from None


def get_tensor(f: Any, key: str, what: str, fail: Fail = fail_checkpoint) -> torch.Tensor:
    """Read tensor ``key`` from an open safetensors file; ``what`` names the file in errors."""
    try:
        t = f.get_tensor(key)
    except ST_ERRORS as exc:
        raise fail("", f"{what}: cannot read {key!r}: {exc}") from None
    if not isinstance(t, torch.Tensor):
        raise fail("", f"{what}: {key!r} did not load as a tensor")
    return t
