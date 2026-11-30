"""Torch zip checkpoints and TorchScript archives, read as zip structure plus data.

A torch file saved with ``torch.save`` (torch >= 1.6) or ``torch.jit.save`` is a zip
archive ``<prefix>/data.pkl`` + ``<prefix>/data/<key>`` (one stored entry per storage)
and, for TorchScript, ``constants.pkl``, ``constants/<key>`` and ``code/``. This reader:

* parses the zip structure itself, with positioned reads and fixed bounds, and never
  hands the file to :mod:`zipfile`. CPython 3.13's ``zipfile`` looks for a zip64 locator
  before every end record (``_EndRecData`` always calls ``_EndRecData64``) and then reads
  central-directory records ``while total < size_cd``, building a ``ZipInfo`` for each
  whatever the entry count says; a check made outside it can therefore disagree with
  what it parses. Here the one parser enforces ``WalkBudget.max_entries`` and
  ``max_central_directory_bytes`` (and at most one entry per 46 directory bytes) from the
  end record (zip64 included) before
  reading the directory, requires the zip64 and classic end records to agree, and reads
  exactly the declared number of records, which must fill the declared size;
* checks every entry's name (one prefix, no ``..``, no absolute or backslash names, no
  duplicates), its local header (signature, name, method and sizes match the central
  directory) and that no two entries' bytes overlap;
* requires every storage entry to be ``ZIP_STORED``, so a tensor's bytes are a plain
  byte range of the file (``offset`` = local header offset + header length);
* reads ``data.pkl`` and ``constants.pkl`` (stored or deflated) with a bounded inflate and
  a CRC check, walks them with :func:`arah.donor._pickle.walk_pickle`, and never reads
  ``code/`` (TorchScript code is never loaded).

A file that is not a zip (a legacy tar checkpoint, a raw pickle from
``_use_new_zipfile_serialization=False``) is refused: arah reads only the zip format.
"""

from __future__ import annotations

import itertools
import os
import re
import struct
import sys
import zlib
from dataclasses import dataclass
from typing import Any, Literal

from arah.donor import _pickle
from arah.donor._pickle import (
    DEFAULT_BUDGET,
    Opaque,
    OpaqueObject,
    StorageRef,
    StorageTag,
    TensorRef,
    WalkBudget,
    _buf_alloc,
    render_path,
    show,
)
from arah.donor._safetensors import TensorInfo, pread_exact
from arah.errors import DonorError, UnsafeFormatError

__all__ = [
    "StorageInfo",
    "TorchArchive",
    "read_torch_zip",
]


CONVERT_HINT = (
    "convert it in a sandbox with a trusted torch>=2.6 (torch.load(weights_only=True), "
    "then safetensors.torch.save_file) and open the safetensors file instead"
)
_EOCD = b"PK\x05\x06"
_ZIP64_LOCATOR = b"PK\x06\x07"
_ZIP64_EOCD = b"PK\x06\x06"
_CENTRAL = b"PK\x01\x02"
_LOCAL = 0x04034B50
_STORED = 0
_DEFLATED = 8
_KEY = re.compile(r"[A-Za-z0-9_]{1,256}")
_CD_CHUNK = 4 * 1024 * 1024
"""Chunk size when streaming the zip central directory so a large CD is never held whole."""
A_ENTRY = 352
"""Alloc bytes per directory entry (measured with tracemalloc on slotted ``_Entry``):
the record (96), list slot (10), ``by_name`` dict entry (80) and ``spans`` tuple with
its offsets (144); the name's ``sys.getsizeof`` is charged on top."""
A_TENSOR_INFO = 208
"""Alloc bytes per tensor: a slotted ``TensorInfo`` (104) and its dict entry (80); the
rendered path's ``sys.getsizeof`` is charged on top."""
A_STORAGE_INFO = 224
"""Alloc bytes per storage: a slotted ``StorageInfo`` (64) and its entries in ``storages``
and ``key_dtype`` (2 x 80); the key's ``sys.getsizeof`` is charged on top."""


@dataclass(frozen=True, slots=True)
class StorageInfo:
    """One storage's bytes: a ``ZIP_STORED`` entry at ``offset`` of ``nbytes`` bytes."""

    key: str
    file: int
    offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class TorchArchive:
    """What a torch zip holds, without its tensor bytes.

    ``roots`` is the ``data.pkl`` object tree (tensors are :class:`TensorRef`, unknown
    classes :class:`~arah.donor._pickle.OpaqueObject`). ``tensors`` maps each tensor's path
    in that tree (see :func:`~arah.donor._pickle.iter_tree`; ``<constants>.`` prefixes
    TorchScript constants) to its :class:`TensorInfo`; a tensor reachable by two paths
    appears under both, and views of one storage share ``storage_key``. ``storages``
    maps the storage keys the pickles use (``data/<key>``, ``constants/<key>``) to their
    byte ranges. ``opaque`` lists every unresolved class or function the pickles name.

    ``unaccounted`` lists what may hold weights the descriptors do not cover:
    ``opaque:<name>`` for each opaque name under ``torch.`` (a tensor rebuilt some way
    arah does not read: sparse, quantized, subclass...) and ``storage:<key>`` for each
    storage entry in the archive that no :class:`TensorRef` views. An empty tuple means
    every storage is covered by a described tensor.
    """

    roots: object
    tensors: dict[str, TensorInfo]
    opaque: tuple[str, ...]
    kind: Literal["pickle_zip", "torchscript"]
    storages: dict[str, StorageInfo]
    constants: object = None
    unaccounted: tuple[str, ...] = ()


@dataclass(slots=True)
class _Entry:
    name: str
    method: int
    flags: int
    crc: int
    csize: int
    usize: int
    header_offset: int
    data_start: int = 0


def _unsafe(message: str, hint: str = CONVERT_HINT) -> UnsafeFormatError:
    return UnsafeFormatError(message, code="donor.unsafe_format", hint=hint)


def _invalid(message: str) -> DonorError:
    return DonorError(
        message,
        code="donor.invalid",
        hint="the donor archive is damaged or not what its name says; re-download it",
    )


def _not_zip(fd: int, size: int) -> UnsafeFormatError:
    head = pread_exact(fd, min(size, 512), 0, "the file start") if size else b""
    if head[:1] == b"\x80" or head[:1] in (b"(", b"]", b"}", b"c"):
        what = "a raw (non-zip) pickle, as torch.save(_use_new_zipfile_serialization=False) writes"
    elif len(head) >= 262 and head[257:262] == b"ustar":
        what = "a tar archive (the legacy torch checkpoint format)"
    else:
        what = "not a zip archive"
    return _unsafe(f"the donor file is {what}; arah reads only torch's zip format")


# --------------------------------------------------------------------------- directory


def _end_record(fd: int, size: int, budget: WalkBudget) -> tuple[int, int, int]:
    """Find and check the end records; return (entry count, directory size, offset)."""
    tail_len = min(size, 22 + 65535)
    tail = pread_exact(fd, tail_len, size - tail_len, "the zip end record")
    at = tail.rfind(_EOCD)
    while at >= 0:
        # The end record is the last thing in the file: its comment must end at EOF.
        if at + 22 <= len(tail):
            (clen,) = struct.unpack_from("<H", tail, at + 20)
            if at + 22 + clen == len(tail):
                break
        at = tail.rfind(_EOCD, 0, at)
    if at < 0:
        raise _invalid("the zip has no end-of-central-directory record at its end")
    disk, cd_disk, n_disk, count, cd_size, cd_off = struct.unpack_from("<HHHHII", tail, at + 4)
    eocd_pos = size - tail_len + at
    cd_end = eocd_pos
    # Like CPython's zipfile, look for a zip64 locator before every end record, whatever
    # the classic fields say; when present its values are the real ones.
    if eocd_pos >= 20:
        loc = pread_exact(fd, 20, eocd_pos - 20, "the zip64 locator")
        if loc[:4] == _ZIP64_LOCATOR:
            _, z_disk, z64_off, disks = struct.unpack("<IIQI", loc)
            if z_disk != 0 or disks != 1:
                raise _unsafe("the zip spans several disks")
            if z64_off + 56 > eocd_pos - 20:
                raise _invalid("the zip64 end record is not before its locator")
            rec = pread_exact(fd, 56, z64_off, "the zip64 end record")
            sig, rec_size, _, _, disk64, cd_disk64, n_disk64, count64, size64, off64 = (
                struct.unpack("<4sQHHIIQQQQ", rec)
            )
            if sig != _ZIP64_EOCD or z64_off + 12 + rec_size != eocd_pos - 20:
                raise _invalid("the zip64 end record is malformed")
            for classic, wide, sentinel, what in (
                (count, count64, 0xFFFF, "entry count"),
                (n_disk, n_disk64, 0xFFFF, "entry count"),
                (cd_size, size64, 0xFFFFFFFF, "directory size"),
                (cd_off, off64, 0xFFFFFFFF, "directory offset"),
            ):
                if classic not in (sentinel, wide):
                    raise _unsafe(
                        f"the zip64 end record and the end record disagree on the {what} "
                        f"({wide} vs {classic})"
                    )
            disk, cd_disk, n_disk, count = disk64, cd_disk64, n_disk64, count64
            cd_size, cd_off, cd_end = size64, off64, z64_off
    if disk or cd_disk:
        raise _unsafe("the zip spans several disks")
    if n_disk != count:
        raise _invalid("the zip end record has two different entry counts")
    if cd_off + cd_size != cd_end:
        raise _unsafe(
            f"the zip central directory claims {cd_size} bytes at {cd_off}; it must end at "
            f"the end record ({cd_end})"
        )
    # Every central record is at least 46 bytes: a larger count is a lie.
    if count > cd_size // 46:
        raise _unsafe(
            f"the zip claims {count} entries but its {cd_size}-byte central directory holds "
            f"at most {cd_size // 46}"
        )
    if count > budget.max_entries:
        raise _unsafe(
            f"the zip has {count} entries, more than the {budget.max_entries} read",
            hint=f"if you trust this file, pass WalkBudget(max_entries={count:_})",
        )
    if cd_size > budget.max_central_directory_bytes:
        raise _unsafe(
            f"the zip central directory is {cd_size} bytes, more than the "
            f"{budget.max_central_directory_bytes} read",
            hint=(
                f"if you trust this file, pass WalkBudget(max_central_directory_bytes={cd_size:_})"
            ),
        )
    return count, cd_size, cd_off


def _zip64_extra(extra: bytes, usize: int, csize: int, off: int) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        tag, n = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4 : pos + 4 + n]
        if len(body) != n:
            raise _invalid("a zip extra field runs past its record")
        if tag == 1:
            vals: list[int] = []
            for i in range(0, n - n % 8, 8):
                vals.append(struct.unpack_from("<Q", body, i)[0])
            it = iter(vals)
            try:
                if usize == 0xFFFFFFFF:
                    usize = next(it)
                if csize == 0xFFFFFFFF:
                    csize = next(it)
                if off == 0xFFFFFFFF:
                    off = next(it)
            except StopIteration:
                raise _invalid("a zip64 extra field is too short") from None
        pos += 4 + n
    return usize, csize, off


def _directory(
    fd: int, count: int, cd_size: int, cd_off: int, meter: _pickle._Meter
) -> list[_Entry]:
    """The central directory records, streamed in fixed-size chunks and charged to
    ``meter`` (alloc and data) as each is built; a directory whose records cannot fit the
    alloc budget is refused before any is read."""
    limit = meter.budget.max_alloc_units * _pickle.ALLOC_UNIT
    if meter.alloc_bytes + count * A_ENTRY > limit:
        raise UnsafeFormatError(
            f"the zip directory of {count} entries ({cd_size} bytes) needs more than the "
            f"{meter.budget.max_alloc_units} alloc units ({limit} bytes) the read may build",
            code="donor.budget",
            hint=(
                "do not raise max_alloc_units for untrusted files; for a trusted very "
                "large checkpoint, pass WalkBudget(max_alloc_units=...)"
            ),
        )
    entries: list[_Entry] = []
    file_pos = cd_off
    cd_end = cd_off + cd_size
    buf = b""
    pos = 0
    consumed = 0

    def ensure(need: int) -> None:
        nonlocal buf, pos, file_pos
        avail = len(buf) - pos
        if avail >= need:
            return
        rem = cd_end - file_pos
        take = min(rem, max(_CD_CHUNK, need - avail))
        if avail + take < need:
            raise _invalid("a zip central directory record runs past the directory")
        tail = buf[pos:] if avail else b""
        buf = tail + pread_exact(fd, take, file_pos, "the zip central directory")
        file_pos += take
        pos = 0

    for _ in range(count):
        ensure(46)
        if buf[pos : pos + 4] != _CENTRAL:
            raise _invalid("a zip central directory record is missing or malformed")
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, elen, clen, disk, _, _, off) = (
            struct.unpack_from("<4sHHHHHHIIIHHHHHII", buf, pos)
        )
        rec_len = 46 + nlen + elen + clen
        ensure(rec_len)
        raw_name = buf[pos + 46 : pos + 46 + nlen]
        extra = buf[pos + 46 + nlen : pos + 46 + nlen + elen]
        pos += rec_len
        consumed += rec_len
        if disk not in (0, 0xFFFF):
            raise _unsafe("the zip spans several disks")
        usize, csize, off = _zip64_extra(extra, usize, csize, off)
        try:
            name = raw_name.decode("utf-8") if flags & 0x800 else raw_name.decode("cp437")
        except UnicodeDecodeError:
            raise _unsafe(f"the zip entry name {show(raw_name)} is not valid UTF-8") from None
        meter.work(1)
        meter.data(sys.getsizeof(name))
        meter.alloc(A_ENTRY + _buf_alloc(name))
        entries.append(_Entry(name, method, flags, crc, csize, usize, off))
    if consumed != cd_size:
        raise _invalid(
            f"the zip central directory holds {cd_size - consumed} bytes beyond its {count} records"
        )
    return entries


def _check_name(name: str) -> None:
    parts = name.split("/")
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or name.startswith("/")
        or any(p in ("", ".", "..") for p in parts[:-1])
        or parts[-1] in (".", "..")
    ):
        raise _unsafe(f"the zip entry name {show(name)} is not a plain relative path")


def _local_span(fd: int, size: int, e: _Entry) -> tuple[int, int, int]:
    """Check ``e``'s local header against the central record; return the offsets of the
    header, the first data byte and the byte after the data."""
    off = e.header_offset
    where = show(e.name)
    if off + 30 > size:
        raise _unsafe(f"the zip entry {where} has its local header past the file")
    hdr = pread_exact(fd, 30, off, f"the local header of {where}")
    sig, _, flags, method, _, _, _, csize, usize, nlen, elen = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != _LOCAL:
        raise _unsafe(f"the zip entry {where} has no local header at its offset")
    raw = pread_exact(fd, nlen, off + 30, f"the local name of {where}")
    name = raw.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
    if name != e.name or method != e.method:
        raise _unsafe(
            f"the zip entry {where} has a local header that disagrees with the "
            "central directory (name or compression method)"
        )
    if not flags & 0x08 and csize != 0xFFFFFFFF and (csize != e.csize or usize != e.usize):
        raise _unsafe(f"the zip entry {where} has local sizes that disagree")
    start = off + 30 + nlen + elen
    end = start + e.csize
    if end > size:
        raise _unsafe(f"the zip entry {where} runs past the end of the file")
    return off, start, end


def _read_member(fd: int, e: _Entry, limit: int) -> bytes:
    """The bytes of a small entry (stored or deflated): bounded inflate, CRC checked."""
    where = show(e.name)
    if e.usize > limit or e.csize > limit:
        raise _unsafe(f"{where} is {max(e.usize, e.csize)} bytes, more than the {limit} read")
    raw = pread_exact(fd, e.csize, e.data_start, where)
    if e.method == _STORED:
        data = raw
    else:
        d = zlib.decompressobj(-15)
        try:
            data = d.decompress(raw, limit + 1)
        except zlib.error as exc:
            raise _invalid(f"{where} does not inflate: {exc}") from None
        if len(data) > limit:
            raise _unsafe(f"{where} inflates to more than the {limit} bytes read")
        if not d.eof:
            raise _invalid(f"{where} does not inflate to its declared size")
    if len(data) != e.usize:
        raise _invalid(f"{where} holds {len(data)} bytes, not the declared {e.usize}")
    if zlib.crc32(data) != e.crc:
        raise _invalid(f"{where} fails its CRC check")
    return data


def _read_pickle_member(fd: int, e: _Entry, meter: _pickle._Meter) -> bytes:
    """Read a pickle entry, pre-checking its declared size against both
    ``max_pickle_bytes`` and the remaining ``alloc`` budget before inflating."""
    limit = meter.budget.max_pickle_bytes
    if e.usize > limit or e.csize > limit:
        where = show(e.name)
        raise _unsafe(f"{where} is {max(e.usize, e.csize)} bytes, more than the {limit} read")
    alloc_limit = meter.budget.max_alloc_units * _pickle.ALLOC_UNIT
    remaining = alloc_limit - meter.alloc_bytes
    # bytes header (33 B) + 16 B alignment headroom, matching _buf_alloc(bytes)
    need = e.usize + 49
    if need > remaining:
        meter.alloc(need)  # raises donor.budget before allocating/inflating
    return _read_member(fd, e, min(limit, max(0, remaining - 49)))


# --------------------------------------------------------------------------- reader


def read_torch_zip(fd: int, *, file: int = 0, budget: WalkBudget = DEFAULT_BUDGET) -> TorchArchive:
    """Describe the torch zip checkpoint or TorchScript archive open on ``fd``.

    Nothing in the file is executed or imported: the pickles are walked by
    :func:`~arah.donor._pickle.walk_pickle` under ``budget`` (also charged for tree
    walks and rendered paths), TorchScript ``code/`` is never read, and tensors are
    returned as :class:`TensorInfo` byte ranges (``file`` copied into each).

    Raises :class:`~arah.errors.UnsafeFormatError` (code ``donor.unsafe_format``, or
    ``donor.budget``) for a non-zip file, a compressed storage entry, hostile zip
    structure, a refused pickle construct or an exhausted budget, and
    :class:`~arah.errors.DonorError` (code ``donor.invalid``) for a damaged or
    inconsistent archive.
    """
    try:
        size = os.fstat(fd).st_size
    except OSError as exc:
        raise DonorError(f"cannot stat the donor file: {exc}", code="donor.io") from None
    if size < 4 or pread_exact(fd, 4, 0, "the file start") != b"PK\x03\x04":
        raise _not_zip(fd, size)
    by_name: dict[str, _Entry] = {}
    count, cd_size, cd_start = _end_record(fd, size, budget)
    # One meter for every phase of this archive: work (time) scales with the entries the
    # archive declares; alloc (memory) does not.
    meter = _pickle._Meter(budget, entries=count)
    entries = _directory(fd, count, cd_size, cd_start, meter)
    for e in entries:
        _check_name(e.name)
        if e.name in by_name:
            raise _unsafe(f"the zip lists {show(e.name)} twice")
        if e.flags & 0x1:
            raise _unsafe(f"the zip entry {show(e.name)} is encrypted")
        if e.method not in (_STORED, _DEFLATED):
            raise _unsafe(f"the zip entry {show(e.name)} uses compression method {e.method}")
        if e.method == _STORED and e.csize != e.usize:
            raise _unsafe(f"the stored zip entry {show(e.name)} has two different sizes")
        by_name[e.name] = e
    pickles = [n for n in by_name if n.count("/") == 1 and n.endswith("/data.pkl")]
    if len(pickles) != 1:
        raise _invalid(f"a torch zip has exactly one <prefix>/data.pkl; found {len(pickles)}")
    prefix = pickles[0][: -len("data.pkl")]
    spans: list[tuple[int, int, str]] = []
    for name, e in by_name.items():
        if not name.startswith(prefix):
            raise _unsafe(
                f"the zip entry {show(name)} is outside the archive folder {show(prefix)}"
            )
        start, e.data_start, end = _local_span(fd, size, e)
        spans.append((start, end, name))
    spans.sort()
    for (_, end_a, a), (start_b, _, b) in itertools.pairwise(spans):
        if start_b < end_a:
            raise _unsafe(f"the zip entries {show(a)} and {show(b)} overlap")
    for _, end, name in spans:
        if end > cd_start:
            raise _unsafe(
                f"the zip entry {show(name)} runs into the central directory or end records"
            )
    storage_entries: list[str] = []
    for name, e in by_name.items():
        rel = name[len(prefix) :]
        if rel.startswith(("data/", "constants/")):
            if e.method != _STORED:
                raise _unsafe(
                    f"compressed entry {show(name)}: storage bytes must be stored "
                    "uncompressed so they can be read in place"
                )
            meter.data(sys.getsizeof(rel))
            meter.alloc(_pickle.A_LIST_SLOT + _buf_alloc(rel))
            storage_entries.append(rel)
    torchscript = f"{prefix}constants.pkl" in by_name or any(
        n.startswith(f"{prefix}code/") for n in by_name
    )
    order = by_name.get(f"{prefix}byteorder")
    if order is not None:
        value = _read_member(fd, order, 16).strip()
        if value == b"big":
            raise DonorError(
                "the donor was saved on a big-endian machine; arah reads little-endian files",
                code="donor.byteorder",
                hint="re-save it on a little-endian machine",
            )
        if value != b"little":
            raise _invalid(f"the byteorder entry says {show(value)}, not little or big")
    storages: dict[str, StorageInfo] = {}
    key_dtype: dict[str, object] = {}

    def loader(folder: str) -> Any:
        def persistent_load(pid: object) -> object:
            if (
                type(pid) is not tuple
                or len(pid) != 5
                or pid[0] != "storage"
                or not isinstance(pid[1], StorageTag)
                or type(pid[2]) is not str
                or not _KEY.fullmatch(pid[2])
                or type(pid[3]) is not str
                or len(pid[3]) > 64
                or type(pid[4]) is not int
                or not 0 <= pid[4] < 2**63
            ):
                raise _unsafe(f"a persistent id is not a torch storage id: {show(pid)}")
            tag: StorageTag = pid[1]
            key = f"{folder}{pid[2]}"
            if key_dtype.setdefault(key, tag.dtype) != tag.dtype:
                raise _unsafe(
                    f"storage {show(key)} is used as both {key_dtype[key]} and {tag.dtype}"
                )
            e = by_name.get(f"{prefix}{key}")
            if e is None:
                raise _invalid(f"the pickle refers to storage {show(key)}, which is missing")
            item = 1 if tag.dtype is None else tag.dtype.itemsize
            nbytes = pid[4] * item
            if nbytes != e.usize:
                raise _invalid(
                    f"storage {show(key)} is {e.usize} bytes but its id says {pid[4]} "
                    f"x {item} bytes"
                )
            info = storages.get(key)
            if info is None:
                meter.data(sys.getsizeof(key))
                meter.alloc(
                    (_pickle.A_DICT_FIRST * 2 if not storages else 0)
                    + A_STORAGE_INFO
                    + _buf_alloc(key)
                )
                storages[key] = StorageInfo(key, file, e.data_start, nbytes)
            else:
                key = info.key
            return StorageRef(key=key, dtype=tag.dtype, location=pid[3], nbytes=nbytes)

        return persistent_load

    roots = _pickle.walk_pickle(
        _read_pickle_member(fd, by_name[f"{prefix}data.pkl"], meter),
        persistent_load=loader("data/"),
        _meter=meter,
    )
    constants: object = None
    const_entry = by_name.get(f"{prefix}constants.pkl")
    if const_entry is not None:
        constants = _pickle.walk_pickle(
            _read_pickle_member(fd, const_entry, meter),
            persistent_load=loader("constants/"),
            _meter=meter,
        )
    tensors: dict[str, TensorInfo] = {}
    names: set[str] = set()
    for root, base in ((roots, ""), (constants, "<constants>")):
        for path, node in _pickle._iter_tree(root, meter):
            oname: str | None = None
            if isinstance(node, Opaque):
                oname = node.qualname
            elif isinstance(node, OpaqueObject):
                oname = node.name.removesuffix("()")
            if oname is not None and oname not in names:
                meter.data(sys.getsizeof(oname))
                meter.alloc(_pickle.A_SET_MEMBER + _buf_alloc(oname))
                names.add(oname)
            if not isinstance(node, TensorRef):
                continue
            rel = render_path(path)
            full = f"{base}.{rel}" if base and rel else (base or rel)
            meter.data(sys.getsizeof(full))  # rendered tensor paths count as materialised bytes
            # A TensorInfo, its dict entry and its key string are live from here on.
            meter.alloc(
                (_pickle.A_DICT_FIRST if not tensors else 0) + A_TENSOR_INFO + _buf_alloc(full)
            )
            if full in tensors:
                raise DonorError(
                    f"two tensors have the path {show(full)} (a key contains '.')",
                    code="donor.ambiguous_path",
                    path=full[:200],
                    hint="rename the keys so no key path is the dotted form of another",
                )
            s = storages[node.storage.key]
            tensors[full] = TensorInfo(
                name=full,
                dtype=node.dtype,
                shape=node.shape,
                file=file,
                offset=s.offset + node.storage_offset * node.dtype.itemsize,
                nbytes=node.numel * node.dtype.itemsize,
                stride=node.stride,
                storage_key=node.storage.key,
                extent_bytes=node.extent_bytes,
            )
    opaque = tuple(sorted(names))
    viewed = {t.storage_key for t in tensors.values()}
    unaccounted = tuple(
        sorted(
            [f"opaque:{n}" for n in opaque if n.startswith("torch.")]
            + [f"storage:{k}" for k in storage_entries if k not in viewed]
        )
    )
    return TorchArchive(
        roots=roots,
        tensors=tensors,
        opaque=opaque,
        kind="torchscript" if torchscript else "pickle_zip",
        storages=storages,
        constants=constants,
        unaccounted=unaccounted,
    )
