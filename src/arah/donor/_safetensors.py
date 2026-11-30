"""Strict safetensors header parsing for donors, and sharded-model indexes.

A header is read with positioned reads on a file descriptor: the 8-byte little-endian
length, then the JSON header. Nothing past the header is read. Every entry must have
exactly ``dtype``, ``shape`` and ``data_offsets``; the tensors must tile the data section
exactly (no gap, no overlap, nothing after the last tensor), as the safetensors format
requires, so two names can never alias the same bytes.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from arah import _io
from arah._io import ST_DTYPE
from arah.donor._pickle import show
from arah.errors import DonorError
from arah.recipe.base import MAX_RANK

__all__ = [
    "MAX_INDEX_BYTES",
    "ST_MAX_HEADER_BYTES",
    "SafetensorsIndex",
    "TensorInfo",
    "pread_exact",
    "read_index",
    "read_safetensors_header",
]

ST_MAX_HEADER_BYTES: int = _io.ST_MAX_HEADER_BYTES
"""Largest header accepted (the safetensors reader's own limit); tests may lower it."""

MAX_INDEX_BYTES: int = 64 * 1024 * 1024
"""Largest ``*.safetensors.index.json`` accepted."""

MAX_OFFSET = 2**63 - 1

_ST_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in ST_DTYPE.items()}
_ENTRY_KEYS = frozenset({"dtype", "shape", "data_offsets"})
_SHARD_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*\.safetensors")


@dataclass(frozen=True)
class TensorInfo:
    """Where one donor tensor's bytes are, without the bytes.

    ``file`` indexes the donor's files (shards); ``offset`` is the absolute byte offset of
    the element at index ``(0, ..., 0)``; ``stride`` is in elements (never negative).
    ``nbytes`` is the tensor's logical size, ``numel * itemsize``; it is **not** a read
    range: a strided view (zero strides, transposes, slices) touches ``extent_bytes``
    bytes starting at ``offset``, which can be more or fewer than ``nbytes`` (``0`` for an
    empty tensor). Bounds checks and reads use ``offset`` and ``extent_bytes``. Tensors
    that share bytes share ``storage_key`` (in a torch file, views of one storage; in
    safetensors, never: the key is the tensor's own name).
    """

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    file: int
    offset: int
    nbytes: int
    stride: tuple[int, ...]
    storage_key: str
    extent_bytes: int


@dataclass(frozen=True)
class SafetensorsIndex:
    """A sharded model's index: shard paths in first-use order and, per tensor, the
    position of its shard in ``shards``."""

    shards: tuple[Path, ...]
    weight_map: dict[str, int]


def _invalid(message: str, path: str | None = None) -> DonorError:
    return DonorError(
        message,
        code="donor.invalid",
        path=path,
        hint="the donor file is damaged or not what its name says; re-download it",
    )


def pread_exact(fd: int, n: int, offset: int, what: str) -> bytes:
    """Read exactly ``n`` bytes at ``offset`` (looping over short reads); a file that ends
    early raises :class:`~arah.errors.DonorError` naming ``what``."""
    parts: list[bytes] = []
    got = 0
    while got < n:
        try:
            b = os.pread(fd, n - got, offset + got)
        except OSError as exc:
            raise DonorError(f"cannot read {what}: {exc}", code="donor.io") from None
        if not b:
            raise _invalid(f"{what} runs past the end of the file")
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def _no_constants(name: str) -> Any:
    raise _invalid(f"the header is not strict JSON: {name} is not allowed")


MAX_INT_DIGITS = 20
"""Longest JSON integer accepted (2**63 has 19 digits); longer ones are refused before
Python converts them (which is quadratic, and raises ValueError past 4300 digits)."""


def _bounded_int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_INT_DIGITS:
        raise _invalid(f"a JSON integer has more than {MAX_INT_DIGITS} digits")
    return int(text)


def _bounded_float(text: str) -> float:
    if len(text) > 64:
        raise _invalid("a JSON number is longer than 64 characters")
    return float(text)


def _strict_json(raw: bytes, what: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in items:
            if k in d:
                raise _invalid(f"{what} has a duplicate key {show(k)}")
            d[k] = v
        return d

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _invalid(f"{what} is not UTF-8") from None
    try:
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=_no_constants,
            parse_int=_bounded_int,
            parse_float=_bounded_float,
        )
    except (ValueError, RecursionError) as exc:  # JSONDecodeError is a ValueError
        raise _invalid(f"{what} is not valid JSON: {str(exc)[:200]}") from None


def _shape(v: object, where: str) -> tuple[int, ...]:
    if type(v) is not list or len(v) > MAX_RANK:
        raise _invalid(f"{where}: shape must be a list of at most {MAX_RANK} ints", where)
    for d in v:
        if type(d) is not int or d < 0 or d > MAX_OFFSET:
            raise _invalid(
                f"{where}: shape entries must be non-negative ints, got {show(v)}", where
            )
    return tuple(v)


def read_safetensors_header(fd: int, *, file: int = 0) -> dict[str, TensorInfo]:
    """Parse and check the header of the safetensors file open on ``fd``.

    Returns one :class:`TensorInfo` per tensor (``file`` is copied into each). Refused,
    with :class:`~arah.errors.DonorError` (code ``donor.invalid``): a header length above
    :data:`ST_MAX_HEADER_BYTES` or past the end of the file, non-strict JSON (duplicate
    keys, NaN), entries without exactly ``dtype``/``shape``/``data_offsets``, unknown
    dtypes, ``nbytes != numel * itemsize``, and offsets that leave a gap, overlap, or do
    not end exactly at the end of the file.
    """
    try:
        size = os.fstat(fd).st_size
    except OSError as exc:
        raise DonorError(f"cannot stat the safetensors file: {exc}", code="donor.io") from None
    if size < 8:
        raise _invalid(f"the file is too short ({size} bytes) to be safetensors")
    (n,) = struct.unpack("<Q", pread_exact(fd, 8, 0, "the header length"))
    if n > ST_MAX_HEADER_BYTES:
        raise _invalid(
            f"the header claims {n} bytes, larger than the {ST_MAX_HEADER_BYTES}-byte limit"
        )
    if 8 + n > size:
        raise _invalid(f"the header claims {n} bytes, past the end of the {size}-byte file")
    header = _strict_json(pread_exact(fd, n, 8, "the header"), "the header")
    if type(header) is not dict:
        raise _invalid(f"the header must be a JSON object, got {type(header).__name__}")
    data_start = 8 + n
    data_len = size - data_start
    out: dict[str, TensorInfo] = {}
    spans: list[tuple[int, int, str]] = []
    for name, e in header.items():
        if name == "__metadata__":
            if type(e) is not dict or any(type(v) is not str for v in e.values()):
                raise _invalid("__metadata__ must map strings to strings", "__metadata__")
            continue
        where = show(name)
        if type(e) is not dict or set(e) != _ENTRY_KEYS:
            got = sorted(e) if type(e) is dict else type(e).__name__
            raise _invalid(f"{where}: needs exactly the keys {sorted(_ENTRY_KEYS)}, got {got}")
        dt = e["dtype"]
        if type(dt) is not str or dt not in _ST_TO_DTYPE:
            raise _invalid(f"{where}: unknown dtype {show(dt)}", where)
        dtype = _ST_TO_DTYPE[dt]
        shape = _shape(e["shape"], where)
        offs = e["data_offsets"]
        if (
            type(offs) is not list
            or len(offs) != 2
            or any(type(o) is not int for o in offs)
            or not 0 <= offs[0] <= offs[1] <= MAX_OFFSET
        ):
            raise _invalid(f"{where}: data_offsets must be [begin, end] with begin <= end", where)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = offs[1] - offs[0]
        if nbytes != numel * dtype.itemsize:
            raise _invalid(
                f"{where}: data_offsets span {nbytes} bytes but shape {list(shape)} of {dt} "
                f"needs {numel * dtype.itemsize}",
                where,
            )
        stride: list[int] = []
        acc = 1
        for d in reversed(shape):
            stride.append(acc)
            acc *= max(d, 1)
        out[name] = TensorInfo(
            name=name,
            dtype=dtype,
            shape=shape,
            file=file,
            offset=data_start + offs[0],
            nbytes=nbytes,
            stride=tuple(reversed(stride)),
            storage_key=name,
            extent_bytes=nbytes,  # contiguous: the view covers exactly its bytes
        )
        spans.append((offs[0], offs[1], name))
    spans.sort()
    pos = 0
    for begin, end, name in spans:
        if begin < pos:
            raise _invalid(f"{show(name)} overlaps the tensor before it (data_offsets)", show(name))
        if begin > pos:
            raise _invalid(f"a gap of {begin - pos} bytes precedes {show(name)}", show(name))
        pos = end
    if pos > data_len:
        raise _invalid(f"the tensors end at {pos} bytes, past the end of the data ({data_len})")
    if pos < data_len:
        raise _invalid(f"{data_len - pos} trailing bytes after the last tensor")
    return out


def read_index(path: Path) -> SafetensorsIndex:
    """Read a ``*.safetensors.index.json`` (``{"metadata"?: {...}, "weight_map": {...}}``).

    Shard names must be plain file names ending in ``.safetensors`` (no directories, no
    ``..``); they are resolved next to the index.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_INDEX_BYTES + 1)
    except OSError as exc:
        raise DonorError(f"cannot read the index {path.name}: {exc}", code="donor.io") from None
    if len(raw) > MAX_INDEX_BYTES:
        raise _invalid(f"the index is larger than {MAX_INDEX_BYTES} bytes")
    d = _strict_json(raw, "the index")
    if type(d) is not dict:
        raise _invalid(f"the index must be a JSON object, got {type(d).__name__}")
    if "weight_map" not in d or not set(d) <= {"metadata", "weight_map"}:
        raise _invalid(
            f"the index needs the keys weight_map and optionally metadata, got {sorted(d)}"
        )
    if "metadata" in d and type(d["metadata"]) is not dict:
        raise _invalid("the index metadata must be a JSON object")
    wm = d["weight_map"]
    if type(wm) is not dict:
        raise _invalid("weight_map must be a JSON object")
    shards: list[Path] = []
    pos: dict[str, int] = {}
    out: dict[str, int] = {}
    for name, shard in wm.items():
        if type(shard) is not str or not _SHARD_NAME.fullmatch(shard) or ".." in shard:
            raise _invalid(f"weight_map[{show(name)}]: {show(shard)} is not a shard file name")
        if shard not in pos:
            pos[shard] = len(shards)
            shards.append(path.parent / shard)
        out[name] = pos[shard]
    return SafetensorsIndex(shards=tuple(shards), weight_map=out)
