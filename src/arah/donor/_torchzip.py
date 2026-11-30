"""Torch zip checkpoints and TorchScript archives, read as zip structure plus data.

A torch file saved with ``torch.save`` (torch >= 1.6) or ``torch.jit.save`` is a zip
archive ``<prefix>/data.pkl`` + ``<prefix>/data/<key>`` (one stored entry per storage)
and, for TorchScript, ``constants.pkl``, ``constants/<key>`` and ``code/``. This reader:

* checks the end-of-central-directory record itself before ``zipfile`` parses anything
  (bounded entry count and directory size), then lets ``zipfile`` parse the central
  directory on the descriptor;
* checks every entry's name (one prefix, no ``..``, no absolute or backslash names, no
  duplicates), its local header (signature, name, method and sizes match the central
  directory) and that no two entries' bytes overlap;
* requires every storage entry to be ``ZIP_STORED``, so a tensor's bytes are a plain
  byte range of the file (``offset`` = local header offset + header length);
* walks ``data.pkl`` (and ``constants.pkl``) with :func:`arah.donor._pickle.walk_pickle`,
  and never reads ``code/`` (TorchScript code is never loaded).

A file that is not a zip (a legacy tar checkpoint, a raw pickle from
``_use_new_zipfile_serialization=False``) is refused: those formats are the path
CVE-2025-32434 used, and arah reads only the zip format.
"""

from __future__ import annotations

import itertools
import os
import re
import struct
import zipfile
from dataclasses import dataclass
from typing import Any, Literal

from arah.donor import _pickle
from arah.donor._pickle import (
    StorageRef,
    StorageTag,
    TensorRef,
    iter_tree,
    opaque_names,
    show,
)
from arah.donor._safetensors import TensorInfo, pread_exact
from arah.errors import DonorError, UnsafeFormatError

__all__ = [
    "MAX_CENTRAL_DIRECTORY_BYTES",
    "MAX_ENTRIES",
    "StorageInfo",
    "TorchArchive",
    "read_torch_zip",
]

MAX_ENTRIES: int = 1_000_000
"""Most zip entries accepted."""
MAX_CENTRAL_DIRECTORY_BYTES: int = 256 * 1024 * 1024
"""Largest zip central directory accepted."""

CONVERT_HINT = (
    "convert it in a sandbox with a trusted torch>=2.6 (torch.load(weights_only=True), "
    "then safetensors.torch.save_file) and open the safetensors file instead"
)
_EOCD = b"PK\x05\x06"
_ZIP64_LOCATOR = b"PK\x06\x07"
_ZIP64_EOCD = b"PK\x06\x06"
_LOCAL = 0x04034B50
_KEY = re.compile(r"[A-Za-z0-9_]{1,256}")


@dataclass(frozen=True)
class StorageInfo:
    """One storage's bytes: a ``ZIP_STORED`` entry at ``offset`` of ``nbytes`` bytes."""

    key: str
    file: int
    offset: int
    nbytes: int


@dataclass(frozen=True)
class TorchArchive:
    """What a torch zip holds, without its tensor bytes.

    ``roots`` is the ``data.pkl`` object tree (tensors are :class:`TensorRef`, unknown
    classes :class:`~arah.donor._pickle.OpaqueObject`). ``tensors`` maps each tensor's path
    in that tree (see :func:`~arah.donor._pickle.iter_tree`; ``<constants>.`` prefixes
    TorchScript constants) to its :class:`TensorInfo`; a tensor reachable by two paths
    appears under both, and views of one storage share ``storage_key``. ``storages``
    maps storage keys (``data/<key>``, ``constants/<key>``) to their byte ranges.
    ``opaque`` lists every unresolved class or function the pickles name.
    """

    roots: object
    tensors: dict[str, TensorInfo]
    opaque: tuple[str, ...]
    kind: Literal["pickle_zip", "torchscript"]
    storages: dict[str, StorageInfo]
    constants: object = None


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


def _check_eocd(fd: int, size: int) -> None:
    """Bound the central directory from the EOCD record before ``zipfile`` reads it."""
    tail_len = min(size, 22 + 65535)
    tail = pread_exact(fd, tail_len, size - tail_len, "the zip end record")
    at = tail.rfind(_EOCD)
    if at < 0 or at + 22 > len(tail):
        raise _invalid("the zip has no end-of-central-directory record")
    _, _, _, _, count, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[at : at + 22])
    eocd_pos = size - tail_len + at
    if count == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        if eocd_pos < 20:
            raise _invalid("the zip64 locator is missing")
        loc = pread_exact(fd, 20, eocd_pos - 20, "the zip64 locator")
        if loc[:4] == _ZIP64_LOCATOR:
            (z64_off,) = struct.unpack("<Q", loc[8:16])
            if z64_off + 56 > size:
                raise _invalid("the zip64 end record is past the end of the file")
            rec = pread_exact(fd, 56, z64_off, "the zip64 end record")
            if rec[:4] != _ZIP64_EOCD:
                raise _invalid("the zip64 end record has a bad signature")
            count, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
    if count > MAX_ENTRIES:
        raise _unsafe(f"the zip claims {count} entries, more than the {MAX_ENTRIES} read")
    if cd_size > MAX_CENTRAL_DIRECTORY_BYTES or cd_off + cd_size > size:
        raise _unsafe(
            f"the zip central directory claims {cd_size} bytes at {cd_off}, past the file "
            f"or above the {MAX_CENTRAL_DIRECTORY_BYTES}-byte limit"
        )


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
        raise _unsafe(f"the zip entry name {name!r} is not a plain relative path")


def _local_span(fd: int, size: int, info: zipfile.ZipInfo) -> tuple[int, int, int]:
    """Check ``info``'s local header against the central record; return the offsets of
    the header, the first data byte and the byte after the data."""
    off = info.header_offset
    if off < 0 or off + 30 > size:
        raise _unsafe(f"the zip entry {info.filename!r} has its local header past the file")
    hdr = pread_exact(fd, 30, off, f"the local header of {info.filename!r}")
    sig, _, flags, method, _, _, _, csize, usize, nlen, elen = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != _LOCAL:
        raise _unsafe(f"the zip entry {info.filename!r} has no local header at its offset")
    raw = pread_exact(fd, nlen, off + 30, f"the local name of {info.filename!r}")
    name = raw.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
    if name != info.orig_filename or method != info.compress_type:
        raise _unsafe(
            f"the zip entry {info.filename!r} has a local header that disagrees with the "
            "central directory (name or compression method)"
        )
    if (
        not flags & 0x08
        and csize != 0xFFFFFFFF
        and (csize != info.compress_size or usize != info.file_size)
    ):
        raise _unsafe(f"the zip entry {info.filename!r} has local sizes that disagree")
    start = off + 30 + nlen + elen
    end = start + info.compress_size
    if end > size:
        raise _unsafe(f"the zip entry {info.filename!r} runs past the end of the file")
    return off, start, end


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    if info.file_size > limit:
        raise _unsafe(f"{info.filename!r} is {info.file_size} bytes, more than the {limit} read")
    try:
        with zf.open(info) as f:
            data = f.read(limit + 1)
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, NotImplementedError) as exc:
        raise _invalid(f"cannot read {info.filename!r}: {exc}") from None
    if len(data) > limit:
        raise _unsafe(f"{info.filename!r} is more than the {limit} bytes read")
    return data


def read_torch_zip(fd: int, *, file: int = 0) -> TorchArchive:
    """Describe the torch zip checkpoint or TorchScript archive open on ``fd``.

    Nothing in the file is executed or imported: the pickles are walked by
    :func:`~arah.donor._pickle.walk_pickle`, TorchScript ``code/`` is never read, and
    tensors are returned as :class:`TensorInfo` byte ranges (``file`` copied into each).

    Raises :class:`~arah.errors.UnsafeFormatError` (code ``donor.unsafe_format``) for a
    non-zip file, a compressed storage entry, hostile zip structure or a refused pickle
    construct, and :class:`~arah.errors.DonorError` (code ``donor.invalid``) for a damaged
    or inconsistent archive.
    """
    try:
        size = os.fstat(fd).st_size
    except OSError as exc:
        raise DonorError(f"cannot stat the donor file: {exc}", code="donor.io") from None
    if size < 4 or pread_exact(fd, 4, 0, "the file start") != b"PK\x03\x04":
        raise _not_zip(fd, size)
    _check_eocd(fd, size)
    try:
        dup = os.dup(fd)
    except OSError as exc:
        raise DonorError(f"cannot open the donor file: {exc}", code="donor.io") from None
    try:
        fobj = open(dup, "rb")  # noqa: SIM115 - closed by the with below
    except OSError as exc:
        os.close(dup)
        raise DonorError(f"cannot open the donor file: {exc}", code="donor.io") from None
    with fobj:
        try:
            zf = zipfile.ZipFile(fobj)
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            EOFError,
            OSError,
            struct.error,
            NotImplementedError,
            ValueError,  # includes UnicodeDecodeError for a bad UTF-8 entry name
            OverflowError,
        ) as exc:
            raise _invalid(f"the zip central directory cannot be read: {exc}") from None
        with zf:
            return _read(fd, size, zf, file)


def _read(fd: int, size: int, zf: zipfile.ZipFile, file: int) -> TorchArchive:
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise _unsafe(f"the zip has {len(infos)} entries, more than the {MAX_ENTRIES} read")
    by_name: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        _check_name(info.filename)
        if info.filename in by_name:
            raise _unsafe(f"the zip lists {info.filename!r} twice")
        if info.flag_bits & 0x1:
            raise _unsafe(f"the zip entry {info.filename!r} is encrypted")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise _unsafe(
                f"the zip entry {info.filename!r} uses compression method {info.compress_type}"
            )
        if info.compress_type == zipfile.ZIP_STORED and info.compress_size != info.file_size:
            raise _unsafe(f"the stored zip entry {info.filename!r} has two different sizes")
        by_name[info.filename] = info
    pickles = [n for n in by_name if n.count("/") == 1 and n.endswith("/data.pkl")]
    if len(pickles) != 1:
        raise _invalid(f"a torch zip has exactly one <prefix>/data.pkl; found {len(pickles)}")
    prefix = pickles[0][: -len("data.pkl")]
    spans: list[tuple[int, int, str]] = []
    data_at: dict[str, int] = {}
    for name, info in by_name.items():
        if not name.startswith(prefix):
            raise _unsafe(f"the zip entry {name!r} is outside the archive folder {prefix!r}")
        start, data_at[name], end = _local_span(fd, size, info)
        spans.append((start, end, name))
    spans.sort()
    for (_, end_a, a), (start_b, _, b) in itertools.pairwise(spans):
        if start_b < end_a:
            raise _unsafe(f"the zip entries {a!r} and {b!r} overlap")
    torchscript = f"{prefix}constants.pkl" in by_name or any(
        n.startswith(f"{prefix}code/") for n in by_name
    )
    order = by_name.get(f"{prefix}byteorder")
    if order is not None:
        value = _read_member(zf, order, 16).strip()
        if value == b"big":
            raise DonorError(
                "the donor was saved on a big-endian machine; arah reads little-endian files",
                code="donor.byteorder",
                hint="re-save it on a little-endian machine",
            )
        if value != b"little":
            raise _invalid(f"the byteorder entry says {value!r}, not little or big")
    storages: dict[str, StorageInfo] = {}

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
            info = by_name.get(f"{prefix}{key}")
            if info is None:
                raise _invalid(f"the pickle refers to storage {key!r}, which is missing")
            if info.compress_type != zipfile.ZIP_STORED:
                raise _unsafe(
                    f"compressed entry {info.filename!r}: storage bytes must be stored "
                    "uncompressed so they can be read in place"
                )
            item = 1 if tag.dtype is None else tag.dtype.itemsize
            nbytes = pid[4] * item
            if nbytes != info.file_size:
                raise _invalid(
                    f"storage {key!r} is {info.file_size} bytes but its id says {pid[4]} "
                    f"x {item} bytes"
                )
            storages[key] = StorageInfo(key, file, data_at[info.filename], nbytes)
            return StorageRef(key=key, dtype=tag.dtype, location=pid[3], nbytes=nbytes)

        return persistent_load

    for name, info in by_name.items():
        rel = name[len(prefix) :]
        if (rel.startswith("data/") or rel.startswith("constants/")) and (
            info.compress_type != zipfile.ZIP_STORED
        ):
            raise _unsafe(
                f"compressed entry {name!r}: storage bytes must be stored uncompressed "
                "so they can be read in place"
            )
    limit = _pickle.MAX_PICKLE_BYTES
    roots = _pickle.walk_pickle(
        _read_member(zf, by_name[f"{prefix}data.pkl"], limit),
        persistent_load=loader("data/"),
    )
    constants: object = None
    const_info = by_name.get(f"{prefix}constants.pkl")
    if const_info is not None:
        constants = _pickle.walk_pickle(
            _read_member(zf, const_info, limit), persistent_load=loader("constants/")
        )
    tensors: dict[str, TensorInfo] = {}
    for root, base in ((roots, ""), (constants, "<constants>")):
        for path, node in iter_tree(root):
            if not isinstance(node, TensorRef):
                continue
            full = f"{base}.{path}" if base and path else (base or path)
            if full in tensors:
                raise DonorError(
                    f"two tensors have the path {full!r} (a key contains '.')",
                    code="donor.ambiguous_path",
                    path=full,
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
            )
    opaque = tuple(sorted(set(opaque_names(roots)) | set(opaque_names(constants))))
    return TorchArchive(
        roots=roots,
        tensors=tensors,
        opaque=opaque,
        kind="torchscript" if torchscript else "pickle_zip",
        storages=storages,
        constants=constants,
    )
