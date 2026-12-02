"""Read-only store integrity checker (``fsck``).

Checks everything under ``.arah/`` without ever modifying a byte on disk or trusting
in-memory caches:

* store metadata files (``format``, ``genesis``, ``config``);
* every JSON object under ``objects/json/`` (layout, size cap before reading, SHA-256
  match, strict :func:`~arah.store.objects.parse_object`, reporting unknown format
  versions and unknown enum/claim-status values distinctly as ``fsck.unsupported_format``);
* every tensor blob under ``objects/tensor/`` (layout, safetensors header, and in
  ``full=True`` mode a streaming re-digest of the payload);
* ``HEAD`` and every branch ref under ``refs/heads/**`` (including hierarchical names);
* the exposure log ref ``refs/arah/exposure`` (absent in stores that never saved one):
  its ``arah-exposure-v1`` parent chain is walked iteratively (cycles, missing parents and
  wrong object types are errors) and its objects count as reachable; any other entry under
  ``refs/arah/`` is ``fsck.stray``;
* the full reachability graph from refs and detached ``HEAD`` (iterative, cycle-safe),
  checking missing objects, wrong object types, ``store_genesis``, multi-part ``changes``
  ordering/disjointness, and required tensor blobs (pins and ``imported`` recipe nodes);
* unreachable valid objects (reported in :attr:`FsckReport.unreachable`, not as errors);
* warnings for leftover files in ``tmp/``, stray ``.tmp-`` ref files, and reflog
  corruptions or mismatches under ``logs/refs/heads/**`` and ``logs/refs/arah/exposure``.

Every file and directory is opened relative to the store's root descriptor with
``O_NOFOLLOW`` / ``O_DIRECTORY`` / ``O_NONBLOCK`` and checked with ``fstat`` so symlinks
are reported as errors without being followed and special files (such as FIFOs) never hang.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch

from arah import _io, tensor_id
from arah._canonical import canonical_dumps, canonical_loads
from arah._util import HEX64_RE
from arah.claims import Exactness, Status
from arah.errors import (
    ArahError,
    CanonicalFormError,
    StoreCorruptError,
    StoreError,
    UnsupportedPlatformError,
)
from arah.recipe.base import MAX_RANK
from arah.store.objects import (
    OBJECT_MAX_BYTES,
    UNSUPPORTED_FORMAT,
    Changes,
    Commit,
    ExposureObject,
    RecordObject,
    StoreObject,
    TreeObject,
    changes_parts_problem,
    parse_object,
)
from arah.store.repo import AUTHOR_MAX, FORMAT, MESSAGE_MAX, Store, check_branch

__all__ = [
    "FsckIssue",
    "FsckReport",
    "fsck",
]

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC

_SMALL = 4096
_FORMAT_BYTES = f"{FORMAT}\n".encode()
_FORMAT_RE = re.compile(rb"arah-store-v[1-9][0-9]{0,8}\n")
_RECIPE_FORMAT = "arah-recipe-v1"
_RECIPE_FORMAT_RE = re.compile(r"arah-recipe-v[1-9][0-9]{0,8}")
_GENESIS_KEYS = frozenset({"created_ns", "id"})
_HEX2_RE = re.compile(r"[0-9a-f]{2}")
_HEX32_RE = re.compile(r"[0-9a-f]{32}")
_HEX62_RE = re.compile(r"[0-9a-f]{62}")
_TENSOR_NAME_RE = re.compile(r"[0-9a-f]{62}\.safetensors")
_PINS = ("auto", "all")
_REF_PREFIX = "ref: refs/heads/"
_ZERO = "0" * 64

_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}"
_TMP_REF_RE = re.compile(rf"{_SEGMENT}\.tmp-[0-9a-f]{{16}}")
_EXPOSURE_TMP_RE = re.compile(r"exposure\.tmp-[0-9a-f]{16}")
_HEAD_TMP_RE = re.compile(r"HEAD\.tmp-[0-9a-f]{16}")

_LINE_MAX = 64 + 1 + 64 + 1 + 20 + 1 + 4 * AUTHOR_MAX + 1 + 4 * MESSAGE_MAX + 1
_REFLOG_MIN_LEN = 64 + 1 + 64 + 1 + 1 + 1 + 0 + 1 + 0  # old SP new SP time SP author TAB msg
_LOG_FIELD = r"(?:[^\\\t\n\r]|\\[\\ntr])*"
_REFLOG_LINE = re.compile(
    rf"([0-9a-f]{{64}}) ([0-9a-f]{{64}}) (0|[1-9][0-9]{{0,19}}) ({_LOG_FIELD})\t({_LOG_FIELD})"
)
_REFLOG_CHUNK = 64 * 1024

_ST_DTYPE_BY_NAME: dict[str, torch.dtype] = {v: k for k, v in _io.ST_DTYPE.items()}
_ST_ITEMSIZE: dict[str, int] = {v: k.itemsize for k, v in _io.ST_DTYPE.items()}
_INT64_LIMIT = 2**63

_CLAIM_STATUSES = frozenset(s.value for s in Status)
_CLAIM_EXACTNESSES = frozenset(e.value for e in Exactness)
_CLAIM_ENUMS: tuple[tuple[str, frozenset[str]], ...] = (
    ("status", _CLAIM_STATUSES),
    ("withdrawn_from", _CLAIM_STATUSES),
    ("exactness", _CLAIM_EXACTNESSES),
)


# --------------------------------------------------------------------------- public types


@dataclass(frozen=True)
class FsckIssue:
    """One error or warning found by :func:`fsck`."""

    code: str
    path: str
    message: str


@dataclass(frozen=True)
class FsckReport:
    """Result of checking a store with :func:`fsck`."""

    errors: tuple[FsckIssue, ...]
    warnings: tuple[FsckIssue, ...]
    unreachable: tuple[str, ...]
    counts: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))

    @property
    def ok(self) -> bool:
        """True iff no errors were found (warnings and unreachable objects do not fail)."""
        return len(self.errors) == 0

    def summary(self, max_chars: int = 4000) -> str:
        """Deterministic, plain-text, bounded summary of this report."""
        if type(max_chars) is not int or max_chars < 1:
            raise StoreError(
                f"max_chars must be a positive int, got {max_chars!r:.40}",
                code="store.invalid",
            )
        status = "OK" if self.ok else "FAILED"
        counts_str = " ".join(f"{k}={v}" for k, v in self.counts.items())
        lines: list[str] = [
            f"fsck: {status}",
            f"counts: {counts_str}",
        ]

        def clip(text: str, limit: int) -> str:
            one_line = " ".join(text.split())
            if len(one_line) <= limit:
                return one_line
            if limit <= 3:
                return one_line[:limit]
            return one_line[: limit - 3] + "..."

        def remaining() -> int:
            used = sum(len(x) for x in lines) + max(0, len(lines) - 1)
            return max_chars - used

        def append_issues(label: str, items: tuple[FsckIssue, ...]) -> None:
            if not items:
                return
            total = len(items)
            for i, issue in enumerate(items):
                raw = f"{label} [{issue.code}] {issue.path}: {issue.message}"
                line = clip(raw, min(300, max(20, max_chars)))
                after = total - i - 1
                tail = f"... (+{after} more {label}s)" if after else ""
                need = 1 + len(line) + (1 + len(tail) if tail else 0)
                if remaining() < need:
                    more = f"... (+{total - i} more {label}s)"
                    if remaining() >= 1 + len(more):
                        lines.append(more)
                    break
                lines.append(line)

        append_issues("error", self.errors)
        append_issues("warning", self.warnings)

        if self.unreachable:
            total_u = len(self.unreachable)
            prefix = f"unreachable ({total_u}): "
            rem = remaining() - 1
            if rem > len(prefix):
                shown: list[str] = []
                for idx, oid in enumerate(self.unreachable):
                    short = oid[:12]
                    after = total_u - idx - 1
                    suffix = f", ... (+{after} more)" if after else ""
                    candidate = prefix + ", ".join([*shown, short]) + suffix
                    if len(candidate) > rem:
                        break
                    shown.append(short)
                if shown:
                    after = total_u - len(shown)
                    suffix = f", ... (+{after} more)" if after else ""
                    lines.append(prefix + ", ".join(shown) + suffix)
                else:
                    compact = f"unreachable: {total_u}"
                    if len(compact) <= rem:
                        lines.append(compact)
            else:
                compact = f"unreachable: {total_u}"
                if rem >= len(compact):
                    lines.append(compact)

        out = "\n".join(lines)
        if len(out) > max_chars:
            if max_chars <= 3:
                return out[:max_chars]
            return out[: max_chars - 3] + "..."
        return out


# --------------------------------------------------------------------------- read-only fd helpers


def _lstat_mode(dfd: int, name: str) -> int | None:
    try:
        return os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mode
    except OSError:
        return None


def _open_dir_ro(dfd: int, name: str) -> tuple[int | None, str | None]:
    """Open directory ``name`` inside ``dfd`` without following symlinks."""
    try:
        return os.open(name, _DIR, dir_fd=dfd), None
    except FileNotFoundError:
        return None, "missing"
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            mode = _lstat_mode(dfd, name)
            if mode is None:
                return None, "missing"
            if stat.S_ISLNK(mode):
                return None, "symlink"
            if stat.S_ISREG(mode):
                return None, "file"
            return None, "special"
        return None, f"os:{e}"


def _open_subpath_dir_ro(base_fd: int, parts: tuple[str, ...]) -> tuple[int | None, str | None]:
    """Open nested directory ``parts`` under ``base_fd`` one component at a time (no symlinks),
    holding at most two descriptors at once. Returns a new owned descriptor (caller closes)."""
    cur = os.dup(base_fd)
    for part in parts:
        nxt, err = _open_dir_ro(cur, part)
        os.close(cur)
        if nxt is None:
            return None, err
        cur = nxt
    return cur, None


def _open_reg_ro(dfd: int, name: str) -> tuple[int | None, str | None]:
    """Open regular file ``name`` in ``dfd`` with ``O_NOFOLLOW | O_NONBLOCK`` and verify
    ``S_ISREG`` via ``fstat``."""
    try:
        fd = os.open(name, _READ, dir_fd=dfd)
    except FileNotFoundError:
        return None, "missing"
    except OSError as e:
        if e.errno == errno.ELOOP:
            return None, "symlink"
        if e.errno == errno.EISDIR:
            return None, "dir"
        if e.errno == errno.ENXIO:
            return None, "special"
        return None, f"os:{e}"
    try:
        mode = os.fstat(fd).st_mode
    except OSError as e:
        os.close(fd)
        return None, f"os:{e}"
    if stat.S_ISREG(mode):
        return fd, None
    os.close(fd)
    if stat.S_ISDIR(mode):
        return None, "dir"
    return None, "special"


def _read_fd_bounded(fd: int, limit: int) -> tuple[bytes | None, str | None]:
    """Read regular file ``fd`` (always closing ``fd``); refuse files larger than ``limit``
    before reading."""
    try:
        st = os.fstat(fd)
        if st.st_size > limit:
            return None, f"size {st.st_size} bytes exceeds limit {limit}"
        parts: list[bytes] = []
        remaining = st.st_size + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        data = b"".join(parts)
    except OSError as e:
        return None, f"read failed: {e}"
    finally:
        os.close(fd)
    if len(data) != st.st_size:
        return None, "file changed size while reading"
    return data, None


def _pread_exact(fd: int, count: int, offset: int) -> bytes | None:
    """Read exactly ``count`` bytes from ``fd`` at ``offset`` via ``os.pread``."""
    if count == 0:
        return b""
    parts: list[bytes] = []
    pos = offset
    remaining = count
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            return None
        parts.append(chunk)
        pos += len(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def _scan_dir(dfd: int) -> tuple[list[tuple[str, bool, bool, bool]] | None, str | None]:
    """Sorted directory entries ``(name, is_symlink, is_dir, is_file)`` without following
    symlinks."""
    try:
        with os.scandir(dfd) as it:
            entries = [
                (
                    e.name,
                    e.is_symlink(),
                    e.is_dir(follow_symlinks=False),
                    e.is_file(follow_symlinks=False),
                )
                for e in it
            ]
    except OSError as e:
        return None, str(e)
    entries.sort(key=lambda item: item[0])
    return entries, None


def _json_relpath(oid: str) -> str:
    return f"objects/json/{oid[:2]}/{oid[2:]}"


# --------------------------------------------------------------------------- blob checking


def _digest_blob_payload(
    fd: int, offset: int, nbytes: int, dtype: torch.dtype, shape: list[int]
) -> str:
    """Stream-digest a tensor blob's raw little-endian data bytes from ``fd`` in
    :data:`arah.tensor_id.CHUNK_BYTES` chunks, matching :func:`arah.tensor_id.digest`."""
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah tensor digests require a little-endian host; this host is {sys.byteorder}-endian"
        )
    header = canonical_dumps(["arah-tensor-v1", tensor_id.dtype_name(dtype), shape, "le"])
    h = hashlib.sha256()
    h.update(header.encode("utf-8"))
    h.update(b"\n")
    chunk_size = max(1, tensor_id.CHUNK_BYTES)
    pos = offset
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        chunk = os.pread(fd, to_read, pos)
        if not chunk:
            raise OSError("unexpected EOF while digesting tensor blob")
        h.update(chunk)
        pos += len(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def _check_tensor_blob(fd: int, oid: str, path: str, *, full: bool) -> FsckIssue | None:
    """Validate an open regular safetensors blob (always closes ``fd``)."""
    try:
        try:
            size = os.fstat(fd).st_size
        except OSError as e:
            return FsckIssue("fsck.blob_corrupt", path, f"tensor blob {oid}: fstat failed: {e}")
        if size < 8:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} is {size} bytes, shorter than a safetensors header",
            )
        try:
            len_raw = _pread_exact(fd, 8, 0)
        except OSError as e:
            return FsckIssue("fsck.blob_corrupt", path, f"tensor blob {oid}: read failed: {e}")
        if len_raw is None:
            return FsckIssue("fsck.blob_corrupt", path, f"tensor blob {oid} changed size")
        (header_len,) = struct.unpack("<Q", len_raw)
        if header_len == 0 or header_len > _io.ST_MAX_HEADER_BYTES or 8 + header_len > size:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} declares a {header_len}-byte header in a {size}-byte file",
            )
        try:
            raw_header = _pread_exact(fd, header_len, 8)
        except OSError as e:
            return FsckIssue("fsck.blob_corrupt", path, f"tensor blob {oid}: read failed: {e}")
        if raw_header is None:
            return FsckIssue("fsck.blob_corrupt", path, f"tensor blob {oid} changed size")
        try:
            header = json.loads(raw_header)
        except (ValueError, RecursionError) as e:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} has an invalid JSON header: {e}",
            )
        if type(header) is not dict or set(header) != {"__metadata__", "tensor"}:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} must hold exactly the keys '__metadata__' and 'tensor'",
            )
        if header["__metadata__"] != _io.ST_METADATA:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} has unexpected metadata {header['__metadata__']!r:.120}",
            )
        entry = header["tensor"]
        if type(entry) is not dict or type(entry.get("dtype")) is not str:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} has a malformed tensor entry",
            )
        dtype_str = entry["dtype"]
        dtype = _ST_DTYPE_BY_NAME.get(dtype_str)
        if dtype is None:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} has unsupported dtype {dtype_str!r:.40}",
            )
        itemsize = _ST_ITEMSIZE[dtype_str]
        shape = entry.get("shape")
        if (
            type(shape) is not list
            or len(shape) > MAX_RANK
            or any(type(d) is not int or not 0 <= d < _INT64_LIMIT for d in shape)
        ):
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} has invalid shape {shape!r:.160}",
            )
        extent = itemsize
        for d in shape:
            extent *= max(d, 1)
            if extent >= _INT64_LIMIT:
                return FsckIssue(
                    "fsck.blob_corrupt",
                    path,
                    f"tensor blob {oid} shape {shape!r:.160} exceeds int64 extent",
                )
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * itemsize
        if 8 + header_len + nbytes != size:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} holds {size - 8 - header_len} data bytes, "
                f"expected {nbytes} for {dtype} {shape}",
            )
        try:
            meta = torch.empty(shape, dtype=dtype, device="meta")
            canonical, _ = _io.st_header([("tensor", lambda: meta, "")], _io.fail_store)
        except (ArahError, RuntimeError, ValueError) as e:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} canonical header check failed: {e}",
            )
        if raw_header != canonical:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} header is not in canonical form",
            )
        if not full:
            return None
        try:
            actual = _digest_blob_payload(fd, 8 + header_len, nbytes, dtype, shape)
        except UnsupportedPlatformError:
            raise
        except (OSError, ArahError, ValueError) as e:
            return FsckIssue(
                "fsck.blob_corrupt",
                path,
                f"tensor blob {oid} could not be digested: {e}",
            )
        if actual != oid:
            return FsckIssue(
                "fsck.hash_mismatch",
                path,
                f"tensor blob {oid} payload hashes to {actual}",
            )
        return None
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- recipe inspection


def _check_record_recipe_unsupported(recipe: object, oid: str, rpath: str) -> FsckIssue | None:
    """Check whether a record's recipe JSON uses an unsupported recipe format version or
    an unsupported claim enum value inside any overlay."""
    if type(recipe) is not dict:
        return None
    fmt = recipe.get("format")
    if type(fmt) is str and fmt != _RECIPE_FORMAT and _RECIPE_FORMAT_RE.fullmatch(fmt):
        return FsckIssue(
            "fsck.unsupported_format",
            rpath,
            f"record {oid} recipe has unsupported format {fmt!r}",
        )
    overlays = recipe.get("overlays")
    if isinstance(overlays, list):
        for i, ov in enumerate(overlays):
            if not isinstance(ov, dict):
                continue
            claims = ov.get("claims")
            if isinstance(claims, list):
                for j, claim in enumerate(claims):
                    if not isinstance(claim, dict):
                        continue
                    for key, allowed in _CLAIM_ENUMS:
                        val = claim.get(key)
                        if isinstance(val, str) and val not in allowed:
                            return FsckIssue(
                                "fsck.unsupported_format",
                                rpath,
                                f"record {oid} overlay[{i}].claims[{j}].{key} has "
                                f"unsupported value {val[:80]!r}",
                            )
    return None


def _extract_imported_digests(
    recipe: object, oid: str, rpath: str
) -> tuple[list[str], list[FsckIssue]]:
    """Iteratively extract every ``Imported`` node's tensor digest from a record's
    ``recipe`` JSON without calling ``Recipe.from_json`` or importing code."""
    issues: list[FsckIssue] = []
    digests: list[str] = []
    seen_digests: set[str] = set()

    if type(recipe) is not dict:
        issues.append(FsckIssue("fsck.corrupt", rpath, f"record {oid} recipe is not a JSON object"))
        return digests, issues

    roots: list[object] = []
    if "base" in recipe:
        roots.append(recipe["base"])

    overlays = recipe.get("overlays")
    if isinstance(overlays, list):
        for ov in overlays:
            if isinstance(ov, dict) and "construction" in ov:
                roots.append(ov["construction"])

    # Iterative walk over construction JSON trees (never recurses; skips from_function kwargs).
    stack: list[object] = list(reversed(roots))
    while stack:
        node = stack.pop()
        if type(node) is dict:
            if set(node) == {"kind", "params"} and type(node["kind"]) is str:
                kind = node["kind"]
                params = node["params"]
                if kind == "imported":
                    if (
                        type(params) is dict
                        and type(params.get("digest")) is str
                        and HEX64_RE.fullmatch(params["digest"])
                    ):
                        dg = params["digest"]
                        if dg not in seen_digests:
                            seen_digests.add(dg)
                            digests.append(dg)
                    else:
                        issues.append(
                            FsckIssue(
                                "fsck.corrupt",
                                rpath,
                                f"record {oid} has a malformed imported node in its recipe",
                            )
                        )
                    continue
                if kind == "from_function":
                    # Leaf construction; kwargs hold arbitrary user data, not child nodes.
                    continue
                stack.append(params)
                continue
            for v in node.values():
                if type(v) is dict or type(v) is list:
                    stack.append(v)
        elif type(node) is list:
            for item in node:
                if type(item) is dict or type(item) is list:
                    stack.append(item)

    return digests, issues


# --------------------------------------------------------------------------- reflog checking


def _check_reflog_fd(
    fd: int,
    branch: str,
    path: str,
    ref_oid: str | None,
    *,
    ref_label: str | None = None,
) -> list[FsckIssue]:
    """Strictly check an open reflog file (always closes ``fd``) and return warnings."""
    warns: list[FsckIssue] = []
    try:
        try:
            size = os.fstat(fd).st_size
        except OSError as e:
            return [FsckIssue("fsck.reflog_corrupt", path, f"cannot stat reflog: {e}")]
        if size == 0:
            return [FsckIssue("fsck.reflog_corrupt", path, "reflog is empty")]

        buf = b""
        skip_line = False
        line_no = 0
        last_new: str | None = None
        corrupt_reported = False
        while True:
            try:
                chunk = os.read(fd, _REFLOG_CHUNK)
            except OSError as e:
                warns.append(FsckIssue("fsck.reflog_corrupt", path, f"cannot read reflog: {e}"))
                return warns
            if not chunk:
                break

            if skip_line:
                nl = chunk.find(b"\n")
                if nl < 0:
                    continue
                line_no += 1
                skip_line = False
                data = chunk
                pos = nl + 1
            elif buf:
                data = buf + chunk
                buf = b""
                pos = 0
            else:
                data = chunk
                pos = 0

            data_len = len(data)
            while pos < data_len:
                nl = data.find(b"\n", pos)
                if nl < 0:
                    if data_len - pos >= _LINE_MAX:
                        if not corrupt_reported:
                            warns.append(
                                FsckIssue(
                                    "fsck.reflog_corrupt",
                                    path,
                                    f"reflog line {line_no + 1} exceeds maximum line length",
                                )
                            )
                            corrupt_reported = True
                        skip_line = True
                        buf = b""
                    else:
                        buf = data[pos:]
                    break

                line_len = nl - pos
                line_no += 1
                if line_len >= _LINE_MAX:
                    if not corrupt_reported:
                        warns.append(
                            FsckIssue(
                                "fsck.reflog_corrupt",
                                path,
                                f"reflog line {line_no} exceeds maximum line length",
                            )
                        )
                        corrupt_reported = True
                    pos = nl + 1
                    continue

                if corrupt_reported and line_len < _REFLOG_MIN_LEN:
                    pos = nl + 1
                    continue

                raw_line = data[pos:nl]
                pos = nl + 1
                try:
                    text = raw_line.decode("utf-8")
                except UnicodeDecodeError:
                    if not corrupt_reported:
                        warns.append(
                            FsckIssue(
                                "fsck.reflog_corrupt",
                                path,
                                f"reflog line {line_no} is not valid UTF-8",
                            )
                        )
                        corrupt_reported = True
                    continue
                m = _REFLOG_LINE.fullmatch(text)
                if m is None or m.group(2) == _ZERO:
                    if not corrupt_reported:
                        warns.append(
                            FsckIssue(
                                "fsck.reflog_corrupt",
                                path,
                                f"reflog line {line_no} is malformed",
                            )
                        )
                        corrupt_reported = True
                    continue
                last_new = m.group(2)

        if buf and not skip_line and not corrupt_reported:
            warns.append(
                FsckIssue(
                    "fsck.reflog_corrupt",
                    path,
                    "reflog ends with an unterminated (torn) line",
                )
            )
            corrupt_reported = True

        if ref_oid is None:
            what = f"branch {branch!r}" if ref_label is None else repr(ref_label)
            warns.append(
                FsckIssue(
                    "fsck.reflog_mismatch",
                    path,
                    f"reflog exists for {what}, which has no ref",
                )
            )
        elif last_new is not None and last_new != ref_oid:
            label = f"refs/heads/{branch}" if ref_label is None else ref_label
            warns.append(
                FsckIssue(
                    "fsck.reflog_mismatch",
                    path,
                    f"last reflog entry points to {last_new}, but {label} is {ref_oid}",
                )
            )
        return warns
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- metadata checks


def _check_metadata(
    root_fd: int, store_genesis: str, errors: list[FsckIssue], warnings: list[FsckIssue]
) -> str:
    """Validate ``format``, ``genesis``, ``config``, and top-level symlinks/tmp files.
    Returns the expected ``store_genesis`` to compare commits against."""
    # 1. format
    fd, err = _open_reg_ro(root_fd, "format")
    if fd is None:
        code = "fsck.symlink" if err == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "format", f"format file problem: {err}"))
    else:
        data, rerr = _read_fd_bounded(fd, _SMALL)
        if data is None:
            errors.append(FsckIssue("fsck.corrupt", "format", f"format file unreadable: {rerr}"))
        elif data != _FORMAT_BYTES:
            if _FORMAT_RE.fullmatch(data):
                got_fmt = data.decode("ascii", errors="replace").strip()
                errors.append(
                    FsckIssue(
                        "fsck.unsupported_format",
                        "format",
                        f"unsupported store format {got_fmt!r}",
                    )
                )
            else:
                errors.append(
                    FsckIssue("fsck.corrupt", "format", f"invalid store format {data[:80]!r}")
                )

    # 2. genesis
    expected_genesis = store_genesis
    fd, err = _open_reg_ro(root_fd, "genesis")
    if fd is None:
        code = "fsck.symlink" if err == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "genesis", f"genesis file problem: {err}"))
    else:
        data, rerr = _read_fd_bounded(fd, _SMALL)
        if data is None:
            errors.append(FsckIssue("fsck.corrupt", "genesis", f"genesis file unreadable: {rerr}"))
        else:
            try:
                g = canonical_loads(data.decode("utf-8"))
            except (
                UnicodeDecodeError,
                CanonicalFormError,
                ArahError,
                RecursionError,
                ValueError,
            ) as e:
                errors.append(
                    FsckIssue("fsck.corrupt", "genesis", f"genesis is not canonical JSON: {e}")
                )
            else:
                if (
                    type(g) is not dict
                    or set(g) != _GENESIS_KEYS
                    or type(g["created_ns"]) is not int
                    or g["created_ns"] < 0
                    or type(g["id"]) is not str
                    or not _HEX32_RE.fullmatch(g["id"])
                ):
                    errors.append(
                        FsckIssue("fsck.corrupt", "genesis", "genesis has invalid contents")
                    )
                else:
                    expected_genesis = g["id"]

    # 3. config
    fd, err = _open_reg_ro(root_fd, "config")
    if fd is None:
        code = "fsck.symlink" if err == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "config", f"config file problem: {err}"))
    else:
        data, rerr = _read_fd_bounded(fd, _SMALL)
        if data is None:
            errors.append(FsckIssue("fsck.corrupt", "config", f"config file unreadable: {rerr}"))
        else:
            try:
                c = canonical_loads(data.decode("utf-8"))
            except (
                UnicodeDecodeError,
                CanonicalFormError,
                ArahError,
                RecursionError,
                ValueError,
            ) as e:
                errors.append(
                    FsckIssue("fsck.corrupt", "config", f"config is not canonical JSON: {e}")
                )
            else:
                if type(c) is not dict or set(c) != {"pin"} or type(c["pin"]) is not str:
                    errors.append(
                        FsckIssue(
                            "fsck.corrupt", "config", "config must be {'pin': 'auto' | 'all'}"
                        )
                    )
                elif c["pin"] not in _PINS:
                    errors.append(
                        FsckIssue(
                            "fsck.unsupported_format",
                            "config",
                            f"unsupported config pin policy {c['pin'][:80]!r}",
                        )
                    )

    # 4. Top-level LOCK symlink check & stray HEAD.tmp-* warnings
    entries, _serr = _scan_dir(root_fd)
    if entries is not None:
        for ename, is_link, _is_dir, is_file in entries:
            if ename == "LOCK" and is_link:
                errors.append(FsckIssue("fsck.symlink", "LOCK", "LOCK must not be a symlink"))
            elif _HEAD_TMP_RE.fullmatch(ename):
                if is_link:
                    errors.append(FsckIssue("fsck.symlink", ename, f"{ename} is a symlink"))
                elif is_file:
                    warnings.append(
                        FsckIssue(
                            "fsck.tmp_leftover",
                            ename,
                            f"leftover temporary HEAD file: {ename}",
                        )
                    )

    return expected_genesis


# --------------------------------------------------------------------------- object scanning


def _scan_objects(
    root_fd: int,
    *,
    full: bool,
    errors: list[FsckIssue],
) -> tuple[dict[str, StoreObject], set[str], set[str], set[str]]:
    """Scan ``objects/``, ``objects/json/``, and ``objects/tensor/``."""
    valid_json: dict[str, StoreObject] = {}
    invalid_json: set[str] = set()
    valid_tensors: set[str] = set()
    invalid_tensors: set[str] = set()

    obj_fd, err = _open_dir_ro(root_fd, "objects")
    if obj_fd is None:
        code = "fsck.symlink" if err == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "objects", f"objects directory problem: {err}"))
        return valid_json, invalid_json, valid_tensors, invalid_tensors

    try:
        top_entries, serr = _scan_dir(obj_fd)
        if top_entries is None:
            errors.append(FsckIssue("fsck.corrupt", "objects", f"cannot list objects/: {serr}"))
            return valid_json, invalid_json, valid_tensors, invalid_tensors

        top_names = {e[0] for e in top_entries}
        for ename, is_link, _is_dir, _is_file in top_entries:
            if ename in ("json", "tensor"):
                continue
            epath = f"objects/{ename}"
            if is_link:
                errors.append(FsckIssue("fsck.symlink", epath, f"symlink in objects/: {epath}"))
            else:
                errors.append(FsckIssue("fsck.stray", epath, f"stray entry in objects/: {epath}"))

        # --- objects/json/ ---
        if "json" not in top_names:
            errors.append(FsckIssue("fsck.corrupt", "objects/json", "objects/json is missing"))
        else:
            jfd, jerr = _open_dir_ro(obj_fd, "json")
            if jfd is None:
                code = "fsck.symlink" if jerr == "symlink" else "fsck.corrupt"
                errors.append(
                    FsckIssue(code, "objects/json", f"objects/json directory problem: {jerr}")
                )
            else:
                try:
                    _scan_json_objects(jfd, valid_json, invalid_json, errors)
                finally:
                    os.close(jfd)

        # --- objects/tensor/ ---
        if "tensor" not in top_names:
            errors.append(FsckIssue("fsck.corrupt", "objects/tensor", "objects/tensor is missing"))
        else:
            tfd, terr = _open_dir_ro(obj_fd, "tensor")
            if tfd is None:
                code = "fsck.symlink" if terr == "symlink" else "fsck.corrupt"
                errors.append(
                    FsckIssue(code, "objects/tensor", f"objects/tensor directory problem: {terr}")
                )
            else:
                try:
                    _scan_tensor_objects(
                        tfd,
                        full=full,
                        valid_tensors=valid_tensors,
                        invalid_tensors=invalid_tensors,
                        errors=errors,
                    )
                finally:
                    os.close(tfd)
    finally:
        os.close(obj_fd)

    return valid_json, invalid_json, valid_tensors, invalid_tensors


def _scan_json_objects(
    json_fd: int,
    valid_json: dict[str, StoreObject],
    invalid_json: set[str],
    errors: list[FsckIssue],
) -> None:
    fan_entries, serr = _scan_dir(json_fd)
    if fan_entries is None:
        errors.append(
            FsckIssue("fsck.corrupt", "objects/json", f"cannot list objects/json/: {serr}")
        )
        return

    for fan, is_link, is_dir, _is_file in fan_entries:
        fpath = f"objects/json/{fan}"
        if is_link:
            errors.append(FsckIssue("fsck.symlink", fpath, f"symlink in objects/json/: {fpath}"))
            continue
        if not is_dir or not _HEX2_RE.fullmatch(fan):
            errors.append(FsckIssue("fsck.stray", fpath, f"stray entry in objects/json/: {fpath}"))
            continue

        ffd, ferr = _open_dir_ro(json_fd, fan)
        if ffd is None:
            code = "fsck.symlink" if ferr == "symlink" else "fsck.corrupt"
            errors.append(FsckIssue(code, fpath, f"cannot open {fpath}: {ferr}"))
            continue
        try:
            obj_entries, oserr = _scan_dir(ffd)
            if obj_entries is None:
                errors.append(FsckIssue("fsck.corrupt", fpath, f"cannot list {fpath}: {oserr}"))
                continue
            for rest, o_link, o_dir, o_file in obj_entries:
                epath = f"{fpath}/{rest}"
                if o_link:
                    errors.append(FsckIssue("fsck.symlink", epath, f"symlink object: {epath}"))
                    continue
                if o_dir:
                    errors.append(
                        FsckIssue("fsck.stray", epath, f"stray directory in objects/json/: {epath}")
                    )
                    continue
                if not o_file:
                    errors.append(
                        FsckIssue(
                            "fsck.corrupt", epath, f"non-regular file in objects/json/: {epath}"
                        )
                    )
                    continue
                if not _HEX62_RE.fullmatch(rest):
                    errors.append(
                        FsckIssue("fsck.stray", epath, f"stray file in objects/json/: {epath}")
                    )
                    continue
                oid = fan + rest
                fd, rerr = _open_reg_ro(ffd, rest)
                if fd is None:
                    code = "fsck.symlink" if rerr == "symlink" else "fsck.corrupt"
                    errors.append(FsckIssue(code, epath, f"cannot open object {oid}: {rerr}"))
                    invalid_json.add(oid)
                    continue
                data, read_err = _read_fd_bounded(fd, OBJECT_MAX_BYTES)
                if data is None:
                    errors.append(FsckIssue("fsck.corrupt", epath, f"object {oid}: {read_err}"))
                    invalid_json.add(oid)
                    continue
                actual = hashlib.sha256(data).hexdigest()
                if actual != oid:
                    errors.append(
                        FsckIssue(
                            "fsck.hash_mismatch",
                            epath,
                            f"object {oid} bytes hash to {actual}",
                        )
                    )
                    invalid_json.add(oid)
                    continue
                try:
                    obj = parse_object(data, oid)
                except StoreCorruptError as e:
                    errors.append(FsckIssue("fsck.corrupt", epath, str(e)))
                    invalid_json.add(oid)
                    continue
                except StoreError as e:
                    if e.code == UNSUPPORTED_FORMAT:
                        errors.append(FsckIssue("fsck.unsupported_format", epath, str(e)))
                    else:
                        errors.append(FsckIssue("fsck.corrupt", epath, str(e)))
                    invalid_json.add(oid)
                    continue
                except (CanonicalFormError, RecursionError, ValueError, OSError, ArahError) as e:
                    errors.append(FsckIssue("fsck.corrupt", epath, f"object {oid}: {e}"))
                    invalid_json.add(oid)
                    continue
                if isinstance(obj, RecordObject):
                    unsupported_issue = _check_record_recipe_unsupported(
                        obj.record.get("recipe"), oid, epath
                    )
                    if unsupported_issue is not None:
                        errors.append(unsupported_issue)
                        invalid_json.add(oid)
                        continue
                valid_json[oid] = obj
        finally:
            os.close(ffd)


def _scan_tensor_objects(
    tensor_fd: int,
    *,
    full: bool,
    valid_tensors: set[str],
    invalid_tensors: set[str],
    errors: list[FsckIssue],
) -> None:
    fan_entries, serr = _scan_dir(tensor_fd)
    if fan_entries is None:
        errors.append(
            FsckIssue("fsck.corrupt", "objects/tensor", f"cannot list objects/tensor/: {serr}")
        )
        return

    for fan, is_link, is_dir, _is_file in fan_entries:
        fpath = f"objects/tensor/{fan}"
        if is_link:
            errors.append(FsckIssue("fsck.symlink", fpath, f"symlink in objects/tensor/: {fpath}"))
            continue
        if not is_dir or not _HEX2_RE.fullmatch(fan):
            errors.append(
                FsckIssue("fsck.stray", fpath, f"stray entry in objects/tensor/: {fpath}")
            )
            continue

        ffd, ferr = _open_dir_ro(tensor_fd, fan)
        if ffd is None:
            code = "fsck.symlink" if ferr == "symlink" else "fsck.corrupt"
            errors.append(FsckIssue(code, fpath, f"cannot open {fpath}: {ferr}"))
            continue
        try:
            blob_entries, bserr = _scan_dir(ffd)
            if blob_entries is None:
                errors.append(FsckIssue("fsck.corrupt", fpath, f"cannot list {fpath}: {bserr}"))
                continue
            for name, b_link, b_dir, b_file in blob_entries:
                epath = f"{fpath}/{name}"
                if b_link:
                    errors.append(FsckIssue("fsck.symlink", epath, f"symlink blob: {epath}"))
                    continue
                if b_dir:
                    errors.append(
                        FsckIssue(
                            "fsck.stray", epath, f"stray directory in objects/tensor/: {epath}"
                        )
                    )
                    continue
                if not b_file:
                    errors.append(
                        FsckIssue(
                            "fsck.corrupt", epath, f"non-regular file in objects/tensor/: {epath}"
                        )
                    )
                    continue
                if not _TENSOR_NAME_RE.fullmatch(name):
                    errors.append(
                        FsckIssue("fsck.stray", epath, f"stray file in objects/tensor/: {epath}")
                    )
                    continue
                oid = fan + name[:62]
                fd, rerr = _open_reg_ro(ffd, name)
                if fd is None:
                    code = "fsck.symlink" if rerr == "symlink" else "fsck.corrupt"
                    errors.append(FsckIssue(code, epath, f"cannot open tensor blob {oid}: {rerr}"))
                    invalid_tensors.add(oid)
                    continue
                issue = _check_tensor_blob(fd, oid, epath, full=full)
                if issue is not None:
                    errors.append(issue)
                    invalid_tensors.add(oid)
                else:
                    valid_tensors.add(oid)
        finally:
            os.close(ffd)


# --------------------------------------------------------------------------- refs & HEAD


def _is_valid_branch_dir(rel_dir: str) -> bool:
    """Return True iff ``rel_dir`` can be a directory prefix of a valid branch name.

    Uses :func:`~arah.store.repo.check_branch` on ``f"{rel_dir}/a"`` so directory
    prefixes that legitimately hold branches (such as ``HEAD/sub`` or ``abcdef0/run1``)
    are accepted while invalid segments (``.hidden``, ``bad.lock``, ``a..b``, ``.tmp-``,
    overlong segments, or paths too long to hold any branch) are rejected.
    """
    try:
        check_branch(f"{rel_dir}/a")
    except StoreError:
        return False
    return True


def _proper_prefixes(name: str) -> list[str]:
    """``a/b/c`` -> ``["a", "a/b"]``; ``a`` -> ``[]``."""
    parts = name.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def _mark_nonempty_ancestors(parts: tuple[str, ...], branch_dirs: set[str]) -> None:
    """Record every directory prefix of ``parts`` as containing non-leftover entries."""
    for i in range(1, len(parts) + 1):
        branch_dirs.add("/".join(parts[:i]))


def _scan_exposure_ref(
    refs_fd: int,
    valid_json: Mapping[str, StoreObject],
    invalid_json: set[str],
    errors: list[FsckIssue],
    warnings: list[FsckIssue],
    reached_json: set[str],
) -> tuple[str | None, str | None]:
    """Scan ``refs/arah/`` if present. Returns ``(exposure_ref_oid, exposure_root)``."""
    arah_fd, aerr = _open_dir_ro(refs_fd, "arah")
    if arah_fd is None:
        if aerr == "missing":
            return None, None
        code = "fsck.symlink" if aerr == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "refs/arah", f"refs/arah directory problem: {aerr}"))
        return None, None

    exposure_ref_oid: str | None = None
    exposure_root: str | None = None
    try:
        entries, serr = _scan_dir(arah_fd)
        if entries is None:
            errors.append(FsckIssue("fsck.corrupt", "refs/arah", f"cannot list refs/arah: {serr}"))
            return None, None
        for ename, is_link, is_dir, is_file in entries:
            epath = f"refs/arah/{ename}"
            if is_link:
                errors.append(FsckIssue("fsck.symlink", epath, f"ref is a symlink: {epath}"))
                continue
            if is_file and _EXPOSURE_TMP_RE.fullmatch(ename):
                warnings.append(
                    FsckIssue(
                        "fsck.tmp_leftover",
                        epath,
                        f"leftover temporary ref file: {epath}",
                    )
                )
                continue
            if ename != "exposure":
                errors.append(FsckIssue("fsck.stray", epath, f"stray entry in refs/arah/: {epath}"))
                continue
            if is_dir or not is_file:
                errors.append(
                    FsckIssue("fsck.corrupt", epath, f"ref is not a regular file: {epath}")
                )
                continue
            fd, ferr = _open_reg_ro(arah_fd, ename)
            if fd is None:
                code = "fsck.symlink" if ferr == "symlink" else "fsck.bad_ref"
                errors.append(FsckIssue(code, epath, f"cannot open ref {epath}: {ferr}"))
                continue
            data, read_err = _read_fd_bounded(fd, _SMALL)
            if data is None:
                errors.append(
                    FsckIssue("fsck.bad_ref", epath, f"cannot read ref {epath}: {read_err}")
                )
                continue
            try:
                text = data.decode("ascii")
            except UnicodeDecodeError:
                errors.append(
                    FsckIssue("fsck.bad_ref", epath, "refs/arah/exposure is not ASCII hex")
                )
                continue
            if not (text.endswith("\n") and HEX64_RE.fullmatch(text[:-1])):
                errors.append(
                    FsckIssue(
                        "fsck.bad_ref",
                        epath,
                        "refs/arah/exposure must hold a 64-hex exposure object id, "
                        f"got {text[:80]!r}",
                    )
                )
                continue
            oid = text[:-1]
            exposure_ref_oid = oid
            if oid in valid_json:
                obj = valid_json[oid]
                if isinstance(obj, ExposureObject):
                    exposure_root = oid
                else:
                    reached_json.add(oid)
                    errors.append(
                        FsckIssue(
                            "fsck.wrong_type",
                            epath,
                            f"refs/arah/exposure points to {oid}, which is a "
                            f"{type(obj).__name__}, not an ExposureObject",
                        )
                    )
            elif oid in invalid_json:
                reached_json.add(oid)
            else:
                errors.append(
                    FsckIssue(
                        "fsck.dangling_ref",
                        epath,
                        f"refs/arah/exposure points to missing exposure object {oid}",
                    )
                )
    finally:
        os.close(arah_fd)
    return exposure_ref_oid, exposure_root


def _scan_refs_and_head(
    root_fd: int,
    valid_json: Mapping[str, StoreObject],
    invalid_json: set[str],
    errors: list[FsckIssue],
    warnings: list[FsckIssue],
    reached_json: set[str],
) -> tuple[dict[str, str], set[str], str | None, str | None]:
    """Scan ``refs/heads/**``, ``refs/arah/exposure``, and ``HEAD``. Returns
    ``(branches, root_commits, exposure_ref_oid, exposure_root)``."""
    branches: dict[str, str] = {}
    ref_files: set[str] = set()
    branch_dirs: set[str] = set()
    root_commits: set[str] = set()
    exposure_ref_oid: str | None = None
    exposure_root: str | None = None

    refs_fd, rerr = _open_dir_ro(root_fd, "refs")
    if refs_fd is None:
        code = "fsck.symlink" if rerr == "symlink" else "fsck.corrupt"
        errors.append(FsckIssue(code, "refs", f"refs directory problem: {rerr}"))
    else:
        try:
            heads_fd, herr = _open_dir_ro(refs_fd, "heads")
            if heads_fd is None:
                code = "fsck.symlink" if herr == "symlink" else "fsck.corrupt"
                errors.append(
                    FsckIssue(code, "refs/heads", f"refs/heads directory problem: {herr}")
                )
            else:
                try:
                    # Iterative walk over refs/heads/** (no recursion, at most 2 fds open).
                    stack: list[tuple[str, ...]] = [()]
                    while stack:
                        parts = stack.pop()
                        dfd, derr = _open_subpath_dir_ro(heads_fd, parts)
                        rel_dir = "/".join(("refs", "heads", *parts))
                        if dfd is None:
                            code = "fsck.symlink" if derr == "symlink" else "fsck.corrupt"
                            errors.append(
                                FsckIssue(code, rel_dir, f"cannot open {rel_dir}: {derr}")
                            )
                            continue
                        try:
                            entries, serr = _scan_dir(dfd)
                            if entries is None:
                                errors.append(
                                    FsckIssue(
                                        "fsck.corrupt", rel_dir, f"cannot list {rel_dir}: {serr}"
                                    )
                                )
                                continue
                            subdirs: list[tuple[str, ...]] = []
                            for ename, is_link, is_dir, is_file in entries:
                                rel_branch = "/".join((*parts, ename))
                                epath = f"refs/heads/{rel_branch}"
                                if is_link:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.symlink", epath, f"ref is a symlink: {epath}"
                                        )
                                    )
                                    _mark_nonempty_ancestors(parts, branch_dirs)
                                    continue
                                if is_file and _TMP_REF_RE.fullmatch(ename):
                                    warnings.append(
                                        FsckIssue(
                                            "fsck.tmp_leftover",
                                            epath,
                                            f"leftover temporary ref file: {epath}",
                                        )
                                    )
                                    continue
                                if is_dir:
                                    if not _is_valid_branch_dir(rel_branch):
                                        errors.append(
                                            FsckIssue(
                                                "fsck.bad_ref",
                                                epath,
                                                "invalid branch directory name: "
                                                f"{rel_branch!r:.120}",
                                            )
                                        )
                                        continue
                                    subdirs.append((*parts, ename))
                                    continue
                                if not is_file:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.corrupt",
                                            epath,
                                            f"ref is not a regular file: {epath}",
                                        )
                                    )
                                    _mark_nonempty_ancestors(parts, branch_dirs)
                                    continue
                                _mark_nonempty_ancestors(parts, branch_dirs)
                                try:
                                    check_branch(rel_branch)
                                except StoreError as e:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.bad_ref", epath, f"invalid branch name: {e}"
                                        )
                                    )
                                    continue
                                ref_files.add(rel_branch)
                                fd, ferr = _open_reg_ro(dfd, ename)
                                if fd is None:
                                    code = "fsck.symlink" if ferr == "symlink" else "fsck.bad_ref"
                                    errors.append(
                                        FsckIssue(code, epath, f"cannot open ref {epath}: {ferr}")
                                    )
                                    continue
                                data, read_err = _read_fd_bounded(fd, _SMALL)
                                if data is None:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.bad_ref",
                                            epath,
                                            f"cannot read ref {epath}: {read_err}",
                                        )
                                    )
                                    continue
                                try:
                                    text = data.decode("ascii")
                                except UnicodeDecodeError:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.bad_ref",
                                            epath,
                                            f"ref {rel_branch!r} is not ASCII hex",
                                        )
                                    )
                                    continue
                                if not (text.endswith("\n") and HEX64_RE.fullmatch(text[:-1])):
                                    errors.append(
                                        FsckIssue(
                                            "fsck.bad_ref",
                                            epath,
                                            f"ref {rel_branch!r} must hold a 64-hex commit id, "
                                            f"got {text[:80]!r}",
                                        )
                                    )
                                    continue
                                oid = text[:-1]
                                branches[rel_branch] = oid
                                if oid in valid_json:
                                    obj = valid_json[oid]
                                    if isinstance(obj, Commit):
                                        root_commits.add(oid)
                                    else:
                                        reached_json.add(oid)
                                        errors.append(
                                            FsckIssue(
                                                "fsck.wrong_type",
                                                epath,
                                                f"branch {rel_branch!r} points to {oid}, which is "
                                                f"a {type(obj).__name__}, not a Commit",
                                            )
                                        )
                                elif oid in invalid_json:
                                    reached_json.add(oid)
                                else:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.dangling_ref",
                                            epath,
                                            f"branch {rel_branch!r} points to missing commit {oid}",
                                        )
                                    )
                            # Push in reverse sorted order so stack pops in sorted order.
                            stack.extend(reversed(subdirs))
                        finally:
                            os.close(dfd)
                finally:
                    os.close(heads_fd)
            exposure_ref_oid, exposure_root = _scan_exposure_ref(
                refs_fd, valid_json, invalid_json, errors, warnings, reached_json
            )
        finally:
            os.close(refs_fd)

    # --- HEAD ---
    fd, herr = _open_reg_ro(root_fd, "HEAD")
    if fd is None:
        code = "fsck.symlink" if herr == "symlink" else "fsck.bad_ref"
        errors.append(FsckIssue(code, "HEAD", f"HEAD problem: {herr}"))
        return branches, root_commits, exposure_ref_oid, exposure_root

    data, read_err = _read_fd_bounded(fd, _SMALL)
    if data is None:
        errors.append(FsckIssue("fsck.bad_ref", "HEAD", f"HEAD unreadable: {read_err}"))
        return branches, root_commits, exposure_ref_oid, exposure_root

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        errors.append(FsckIssue("fsck.bad_ref", "HEAD", "HEAD is not valid UTF-8"))
        return branches, root_commits, exposure_ref_oid, exposure_root

    if not text.endswith("\n"):
        errors.append(
            FsckIssue("fsck.bad_ref", "HEAD", f"HEAD must end with newline, got {text[:80]!r}")
        )
        return branches, root_commits, exposure_ref_oid, exposure_root

    body = text[:-1]
    if body.startswith(_REF_PREFIX):
        branch = body[len(_REF_PREFIX) :]
        try:
            check_branch(branch)
        except StoreError as e:
            errors.append(FsckIssue("fsck.bad_ref", "HEAD", f"HEAD names invalid branch: {e}"))
            return branches, root_commits, exposure_ref_oid, exposure_root
        if branch in branch_dirs:
            errors.append(
                FsckIssue(
                    "fsck.bad_ref",
                    "HEAD",
                    f"HEAD points to {branch!r}, which is a directory of branches",
                )
            )
        else:
            for prefix in _proper_prefixes(branch):
                if prefix in ref_files:
                    errors.append(
                        FsckIssue(
                            "fsck.bad_ref",
                            "HEAD",
                            f"HEAD points to {branch!r}, which sits inside existing branch "
                            f"{prefix!r}",
                        )
                    )
                    break
        # Note: if `branch` is not in `branches`, not in `branch_dirs`, and does not sit
        # inside an existing branch, HEAD is unborn (valid — including when an empty
        # crash-leftover directory exists at refs/heads/<branch>).
    elif HEX64_RE.fullmatch(body):
        oid = body
        if oid in valid_json:
            obj = valid_json[oid]
            if isinstance(obj, Commit):
                root_commits.add(oid)
            else:
                reached_json.add(oid)
                errors.append(
                    FsckIssue(
                        "fsck.wrong_type",
                        "HEAD",
                        f"detached HEAD points to {oid}, which is a {type(obj).__name__}, "
                        "not a Commit",
                    )
                )
        elif oid in invalid_json:
            reached_json.add(oid)
        else:
            errors.append(
                FsckIssue(
                    "fsck.dangling_ref",
                    "HEAD",
                    f"detached HEAD points to missing commit {oid}",
                )
            )
    else:
        errors.append(
            FsckIssue(
                "fsck.bad_ref",
                "HEAD",
                f"HEAD must be 'ref: refs/heads/<branch>' or a 64-hex commit id, got {text[:80]!r}",
            )
        )

    return branches, root_commits, exposure_ref_oid, exposure_root


# --------------------------------------------------------------------------- reachability


def _walk_exposure_chain(
    exposure_root: str | None,
    valid_json: Mapping[str, StoreObject],
    invalid_json: set[str],
    reached_json: set[str],
    errors: list[FsckIssue],
) -> None:
    """Iteratively walk ``ExposureObject`` parents from ``exposure_root`` (cycle-safe)."""
    if exposure_root is None:
        return
    visited: set[str] = set()
    cur: str | None = exposure_root
    expected_canon: object = None
    first = True
    while cur is not None:
        if cur in visited:
            errors.append(
                FsckIssue(
                    "fsck.cycle",
                    _json_relpath(cur),
                    f"exposure object chain contains a cycle at {cur}",
                )
            )
            return
        visited.add(cur)
        reached_json.add(cur)
        eobj = valid_json[cur]
        assert isinstance(eobj, ExposureObject)
        epath = _json_relpath(cur)
        if first:
            expected_canon = eobj.canonicalize
            first = False
        elif eobj.canonicalize != expected_canon:
            errors.append(
                FsckIssue(
                    "fsck.corrupt",
                    epath,
                    f"exposure object {cur} changes canonicalize from {expected_canon!r} "
                    f"to {eobj.canonicalize!r}",
                )
            )
        pid = eobj.parent
        if pid is None:
            return
        if pid in visited:
            errors.append(
                FsckIssue(
                    "fsck.cycle",
                    epath,
                    f"exposure object {cur} parent {pid} forms a cycle",
                )
            )
            return
        if pid in valid_json:
            pobj = valid_json[pid]
            if isinstance(pobj, ExposureObject):
                cur = pid
            else:
                reached_json.add(pid)
                errors.append(
                    FsckIssue(
                        "fsck.wrong_type",
                        epath,
                        f"exposure object {cur} parent {pid} is a {type(pobj).__name__}, "
                        "not an ExposureObject",
                    )
                )
                return
        elif pid in invalid_json:
            reached_json.add(pid)
            return
        else:
            errors.append(
                FsckIssue(
                    "fsck.missing_object",
                    epath,
                    f"exposure object {cur} references missing parent exposure object {pid}",
                )
            )
            return


def _walk_reachability(
    root_commits: set[str],
    expected_genesis: str,
    valid_json: Mapping[str, StoreObject],
    invalid_json: set[str],
    valid_tensors: set[str],
    invalid_tensors: set[str],
    reached_json: set[str],
    reached_tensors: set[str],
    errors: list[FsckIssue],
) -> None:
    """Iteratively walk commits -> trees -> records -> required blobs and changes parts."""
    visited_commits: set[str] = set()
    tree_roots: set[str] = set()
    commit_stack = sorted(root_commits, reverse=True)

    while commit_stack:
        cid = commit_stack.pop()
        if cid in visited_commits:
            continue
        visited_commits.add(cid)
        reached_json.add(cid)
        commit_obj = valid_json[cid]
        assert isinstance(commit_obj, Commit)
        cpath = _json_relpath(cid)

        if commit_obj.store_genesis != expected_genesis:
            errors.append(
                FsckIssue(
                    "fsck.genesis_mismatch",
                    cpath,
                    f"commit {cid} has store_genesis {commit_obj.store_genesis!r}, "
                    f"expected {expected_genesis!r}",
                )
            )

        for pid in commit_obj.parents:
            if pid == cid:
                errors.append(
                    FsckIssue("fsck.corrupt", cpath, f"commit {cid} lists itself as a parent")
                )
            if pid in valid_json:
                pobj = valid_json[pid]
                if isinstance(pobj, Commit):
                    if pid not in visited_commits:
                        commit_stack.append(pid)
                else:
                    reached_json.add(pid)
                    errors.append(
                        FsckIssue(
                            "fsck.wrong_type",
                            cpath,
                            f"commit {cid} parent {pid} is a {type(pobj).__name__}, not a Commit",
                        )
                    )
            elif pid in invalid_json:
                reached_json.add(pid)
            else:
                errors.append(
                    FsckIssue(
                        "fsck.missing_object",
                        cpath,
                        f"commit {cid} references missing parent commit {pid}",
                    )
                )

        tid = commit_obj.tree
        if tid in valid_json:
            tobj = valid_json[tid]
            if isinstance(tobj, TreeObject):
                tree_roots.add(tid)
            else:
                reached_json.add(tid)
                errors.append(
                    FsckIssue(
                        "fsck.wrong_type",
                        cpath,
                        f"commit {cid} tree {tid} is a {type(tobj).__name__}, not a TreeObject",
                    )
                )
        elif tid in invalid_json:
            reached_json.add(tid)
        else:
            errors.append(
                FsckIssue(
                    "fsck.missing_object",
                    cpath,
                    f"commit {cid} references missing tree {tid}",
                )
            )

        loaded_parts: list[Changes] = []
        all_parts_ok = True
        for i, chid in enumerate(commit_obj.changes):
            if chid in valid_json:
                chobj = valid_json[chid]
                if isinstance(chobj, Changes):
                    reached_json.add(chid)
                    loaded_parts.append(chobj)
                else:
                    all_parts_ok = False
                    reached_json.add(chid)
                    errors.append(
                        FsckIssue(
                            "fsck.wrong_type",
                            cpath,
                            f"commit {cid} changes[{i}] {chid} is a {type(chobj).__name__}, "
                            "not a Changes",
                        )
                    )
            elif chid in invalid_json:
                all_parts_ok = False
                reached_json.add(chid)
            else:
                all_parts_ok = False
                errors.append(
                    FsckIssue(
                        "fsck.missing_object",
                        cpath,
                        f"commit {cid} references missing changes part {chid}",
                    )
                )
        if all_parts_ok and loaded_parts:
            problem = changes_parts_problem(loaded_parts)
            if problem is not None:
                errors.append(FsckIssue("fsck.corrupt", cpath, f"commit {cid}: {problem}"))

    # Iterative walk over TreeObjects (cycle-safe).
    visited_trees: set[str] = set()
    record_roots: set[str] = set()
    tree_stack = sorted(tree_roots, reverse=True)

    while tree_stack:
        tid = tree_stack.pop()
        if tid in visited_trees:
            continue
        visited_trees.add(tid)
        reached_json.add(tid)
        tree_obj = valid_json[tid]
        assert isinstance(tree_obj, TreeObject)
        tpath = _json_relpath(tid)

        for seg, entry in tree_obj.entries.items():
            if isinstance(entry, str):
                sub_id = entry
                if sub_id in valid_json:
                    sub_obj = valid_json[sub_id]
                    if isinstance(sub_obj, TreeObject):
                        if sub_id not in visited_trees:
                            tree_stack.append(sub_id)
                    else:
                        reached_json.add(sub_id)
                        errors.append(
                            FsckIssue(
                                "fsck.wrong_type",
                                tpath,
                                f"tree {tid} entry {seg!r} points to {sub_id}, which is a "
                                f"{type(sub_obj).__name__}, not a TreeObject",
                            )
                        )
                elif sub_id in invalid_json:
                    reached_json.add(sub_id)
                else:
                    errors.append(
                        FsckIssue(
                            "fsck.missing_object",
                            tpath,
                            f"tree {tid} entry {seg!r} references missing subtree {sub_id}",
                        )
                    )
            else:
                rid = entry.record
                if rid in valid_json:
                    robj = valid_json[rid]
                    if isinstance(robj, RecordObject):
                        record_roots.add(rid)
                    else:
                        reached_json.add(rid)
                        errors.append(
                            FsckIssue(
                                "fsck.wrong_type",
                                tpath,
                                f"tree {tid} entry {seg!r} record {rid} is a "
                                f"{type(robj).__name__}, not a RecordObject",
                            )
                        )
                elif rid in invalid_json:
                    reached_json.add(rid)
                else:
                    errors.append(
                        FsckIssue(
                            "fsck.missing_object",
                            tpath,
                            f"tree {tid} entry {seg!r} references missing record {rid}",
                        )
                    )

    # Check every reachable RecordObject and its required tensor blobs.
    for rid in sorted(record_roots):
        reached_json.add(rid)
        robj = valid_json[rid]
        assert isinstance(robj, RecordObject)
        rpath = _json_relpath(rid)
        rec = robj.record

        if robj.pin is not None:
            if robj.pin in valid_tensors or robj.pin in invalid_tensors:
                reached_tensors.add(robj.pin)
            else:
                errors.append(
                    FsckIssue(
                        "fsck.missing_blob",
                        rpath,
                        f"record {rid} references missing pin tensor blob {robj.pin}",
                    )
                )
        elif rec.get("origin") != "authored":
            errors.append(
                FsckIssue(
                    "fsck.missing_blob",
                    rpath,
                    f"record {rid} has origin {rec.get('origin')!r} without a pin tensor blob",
                )
            )

        imported_digests, recipe_issues = _extract_imported_digests(rec.get("recipe"), rid, rpath)
        errors.extend(recipe_issues)
        for imp_oid in sorted(imported_digests):
            if imp_oid in valid_tensors or imp_oid in invalid_tensors:
                reached_tensors.add(imp_oid)
            else:
                errors.append(
                    FsckIssue(
                        "fsck.missing_blob",
                        rpath,
                        f"record {rid} references missing imported tensor blob {imp_oid}",
                    )
                )


# --------------------------------------------------------------------------- tmp & reflogs


def _scan_exposure_reflog(
    lrefs_fd: int,
    exposure_ref_oid: str | None,
    errors: list[FsckIssue],
    warnings: list[FsckIssue],
) -> None:
    """Check reflog under ``logs/refs/arah/`` if present."""
    larah_fd, laerr = _open_dir_ro(lrefs_fd, "arah")
    if larah_fd is None:
        if laerr == "symlink":
            errors.append(
                FsckIssue("fsck.symlink", "logs/refs/arah", "logs/refs/arah must not be a symlink")
            )
        elif laerr != "missing":
            errors.append(
                FsckIssue(
                    "fsck.corrupt",
                    "logs/refs/arah",
                    f"logs/refs/arah directory problem: {laerr}",
                )
            )
        return
    try:
        entries, serr = _scan_dir(larah_fd)
        if entries is None:
            warnings.append(
                FsckIssue(
                    "fsck.reflog_corrupt", "logs/refs/arah", f"cannot list logs/refs/arah: {serr}"
                )
            )
            return
        for ename, is_link, _is_dir, is_file in entries:
            epath = f"logs/refs/arah/{ename}"
            if is_link:
                errors.append(FsckIssue("fsck.symlink", epath, f"reflog is a symlink: {epath}"))
                continue
            if ename != "exposure":
                warnings.append(
                    FsckIssue(
                        "fsck.reflog_corrupt",
                        epath,
                        f"unexpected entry in logs/refs/arah/: {epath}",
                    )
                )
                continue
            if not is_file:
                warnings.append(
                    FsckIssue(
                        "fsck.reflog_corrupt", epath, f"reflog is not a regular file: {epath}"
                    )
                )
                continue
            fd, ferr = _open_reg_ro(larah_fd, ename)
            if fd is None:
                if ferr == "symlink":
                    errors.append(FsckIssue("fsck.symlink", epath, f"reflog is a symlink: {epath}"))
                else:
                    warnings.append(
                        FsckIssue(
                            "fsck.reflog_corrupt", epath, f"cannot open reflog {epath}: {ferr}"
                        )
                    )
                continue
            warnings.extend(
                _check_reflog_fd(
                    fd, "exposure", epath, exposure_ref_oid, ref_label="refs/arah/exposure"
                )
            )
    finally:
        os.close(larah_fd)


def _scan_tmp_and_reflogs(
    root_fd: int,
    branches: Mapping[str, str],
    exposure_ref_oid: str | None,
    errors: list[FsckIssue],
    warnings: list[FsckIssue],
) -> None:
    """Warn on leftover files in ``tmp/`` and check reflogs under ``logs/refs/heads/**``
    and ``logs/refs/arah/exposure``."""
    # --- tmp/ ---
    tmp_fd, terr = _open_dir_ro(root_fd, "tmp")
    if tmp_fd is None:
        if terr == "symlink":
            errors.append(FsckIssue("fsck.symlink", "tmp", "tmp must not be a symlink"))
        elif terr != "missing":
            errors.append(FsckIssue("fsck.corrupt", "tmp", f"tmp directory problem: {terr}"))
    else:
        try:
            entries, serr = _scan_dir(tmp_fd)
            if entries is None:
                warnings.append(FsckIssue("fsck.tmp_leftover", "tmp", f"cannot list tmp/: {serr}"))
            else:
                for name, is_link, is_dir, _is_file in entries:
                    epath = f"tmp/{name}"
                    if is_link:
                        errors.append(
                            FsckIssue("fsck.symlink", epath, f"symlink inside tmp/: {epath}")
                        )
                    else:
                        kind = "directory" if is_dir else "file"
                        warnings.append(
                            FsckIssue(
                                "fsck.tmp_leftover",
                                epath,
                                f"leftover temporary {kind} in tmp/: {name}",
                            )
                        )
        finally:
            os.close(tmp_fd)

    # --- logs/refs/heads/** ---
    logs_fd, lerr = _open_dir_ro(root_fd, "logs")
    if logs_fd is None:
        if lerr == "symlink":
            errors.append(FsckIssue("fsck.symlink", "logs", "logs must not be a symlink"))
        elif lerr != "missing":
            errors.append(FsckIssue("fsck.corrupt", "logs", f"logs directory problem: {lerr}"))
        return

    try:
        lrefs_fd, lrerr = _open_dir_ro(logs_fd, "refs")
        if lrefs_fd is None:
            if lrerr == "symlink":
                errors.append(
                    FsckIssue("fsck.symlink", "logs/refs", "logs/refs must not be a symlink")
                )
            elif lrerr != "missing":
                errors.append(
                    FsckIssue("fsck.corrupt", "logs/refs", f"logs/refs directory problem: {lrerr}")
                )
            return
        try:
            lheads_fd, lherr = _open_dir_ro(lrefs_fd, "heads")
            if lheads_fd is None:
                if lherr == "symlink":
                    errors.append(
                        FsckIssue(
                            "fsck.symlink",
                            "logs/refs/heads",
                            "logs/refs/heads must not be a symlink",
                        )
                    )
                elif lherr != "missing":
                    errors.append(
                        FsckIssue(
                            "fsck.corrupt",
                            "logs/refs/heads",
                            f"logs/refs/heads directory problem: {lherr}",
                        )
                    )
            else:
                try:
                    stack: list[tuple[str, ...]] = [()]
                    while stack:
                        parts = stack.pop()
                        dfd, derr = _open_subpath_dir_ro(lheads_fd, parts)
                        rel_dir = "/".join(("logs", "refs", "heads", *parts))
                        if dfd is None:
                            if derr == "symlink":
                                errors.append(
                                    FsckIssue(
                                        "fsck.symlink", rel_dir, f"symlink in logs/: {rel_dir}"
                                    )
                                )
                            else:
                                warnings.append(
                                    FsckIssue(
                                        "fsck.reflog_corrupt",
                                        rel_dir,
                                        f"cannot open {rel_dir}: {derr}",
                                    )
                                )
                            continue
                        try:
                            entries, serr = _scan_dir(dfd)
                            if entries is None:
                                warnings.append(
                                    FsckIssue(
                                        "fsck.reflog_corrupt",
                                        rel_dir,
                                        f"cannot list {rel_dir}: {serr}",
                                    )
                                )
                                continue
                            subdirs: list[tuple[str, ...]] = []
                            for ename, is_link, is_dir, is_file in entries:
                                rel_branch = "/".join((*parts, ename))
                                epath = f"logs/refs/heads/{rel_branch}"
                                if is_link:
                                    errors.append(
                                        FsckIssue(
                                            "fsck.symlink", epath, f"reflog is a symlink: {epath}"
                                        )
                                    )
                                    continue
                                if is_dir:
                                    if not _is_valid_branch_dir(rel_branch):
                                        warnings.append(
                                            FsckIssue(
                                                "fsck.reflog_corrupt",
                                                epath,
                                                "invalid reflog directory name: "
                                                f"{rel_branch!r:.120}",
                                            )
                                        )
                                        continue
                                    subdirs.append((*parts, ename))
                                    continue
                                if not is_file:
                                    warnings.append(
                                        FsckIssue(
                                            "fsck.reflog_corrupt",
                                            epath,
                                            f"reflog is not a regular file: {epath}",
                                        )
                                    )
                                    continue
                                try:
                                    check_branch(rel_branch)
                                except StoreError as e:
                                    warnings.append(
                                        FsckIssue(
                                            "fsck.reflog_corrupt",
                                            epath,
                                            f"reflog name is not a valid branch: {e}",
                                        )
                                    )
                                    continue
                                fd, ferr = _open_reg_ro(dfd, ename)
                                if fd is None:
                                    if ferr == "symlink":
                                        errors.append(
                                            FsckIssue(
                                                "fsck.symlink",
                                                epath,
                                                f"reflog is a symlink: {epath}",
                                            )
                                        )
                                    else:
                                        warnings.append(
                                            FsckIssue(
                                                "fsck.reflog_corrupt",
                                                epath,
                                                f"cannot open reflog {epath}: {ferr}",
                                            )
                                        )
                                    continue
                                warnings.extend(
                                    _check_reflog_fd(
                                        fd, rel_branch, epath, branches.get(rel_branch)
                                    )
                                )
                            stack.extend(reversed(subdirs))
                        finally:
                            os.close(dfd)
                finally:
                    os.close(lheads_fd)
            _scan_exposure_reflog(lrefs_fd, exposure_ref_oid, errors, warnings)
        finally:
            os.close(lrefs_fd)
    finally:
        os.close(logs_fd)


# --------------------------------------------------------------------------- entry point


def _resolve_fsck_full(full: object, quick: object) -> bool:
    if full is not None and type(full) is not bool:
        raise StoreError(
            f"full must be a bool or None, got {full!r:.40}",
            code="store.invalid",
        )
    if quick is not None and type(quick) is not bool:
        raise StoreError(
            f"quick must be a bool or None, got {quick!r:.40}",
            code="store.invalid",
        )
    if full is not None and quick is not None:
        if full == quick:
            raise StoreError(
                f"conflicting fsck options: full={full!r} and quick={quick!r} cannot both be "
                f"{full!r}",
                code="store.invalid",
                hint="pass either full=... or quick=..., not conflicting values",
            )
        return full
    if quick is not None:
        return not quick
    if full is not None:
        return full
    return True


def fsck(
    store: Store,
    *,
    full: bool | None = None,
    quick: bool | None = None,
) -> FsckReport:
    """Verify the integrity of ``store`` without modifying anything on disk.

    With ``full=True`` (the default, or ``quick=False``), every tensor blob's payload is
    re-digested in streaming chunks to confirm its content matches its id. With ``full=False``
    (or ``quick=True``, matching ``arah fsck --quick``), blob headers and file sizes are
    validated without digesting payload bytes. Conflicting ``full`` and ``quick`` values raise
    :class:`~arah.errors.StoreError`.

    All problems are collected into :class:`FsckReport` rather than stopping at the first.
    """
    if not isinstance(store, Store):
        raise StoreError(
            f"store must be a Store, got {type(store).__name__}",
            code="store.invalid",
        )
    do_full = _resolve_fsck_full(full, quick)

    errors: list[FsckIssue] = []
    warnings: list[FsckIssue] = []

    with store._rootfd() as root_fd:
        expected_genesis = _check_metadata(root_fd, store.genesis, errors, warnings)
        valid_json, invalid_json, valid_tensors, invalid_tensors = _scan_objects(
            root_fd, full=do_full, errors=errors
        )
        reached_json: set[str] = set()
        reached_tensors: set[str] = set()
        branches, root_commits, exposure_ref_oid, exposure_root = _scan_refs_and_head(
            root_fd, valid_json, invalid_json, errors, warnings, reached_json
        )
        _walk_reachability(
            root_commits,
            expected_genesis,
            valid_json,
            invalid_json,
            valid_tensors,
            invalid_tensors,
            reached_json,
            reached_tensors,
            errors,
        )
        _walk_exposure_chain(exposure_root, valid_json, invalid_json, reached_json, errors)
        _scan_tmp_and_reflogs(root_fd, branches, exposure_ref_oid, errors, warnings)

    unreachable_json = set(valid_json) - reached_json
    unreachable_tensors = valid_tensors - reached_tensors
    unreachable = tuple(sorted(unreachable_json | unreachable_tensors))

    n_commits = 0
    n_trees = 0
    n_records = 0
    n_changes = 0
    n_exposures = 0
    for obj in valid_json.values():
        if isinstance(obj, Commit):
            n_commits += 1
        elif isinstance(obj, TreeObject):
            n_trees += 1
        elif isinstance(obj, RecordObject):
            n_records += 1
        elif isinstance(obj, Changes):
            n_changes += 1
        elif isinstance(obj, ExposureObject):
            n_exposures += 1

    counts = {
        "commits": n_commits,
        "trees": n_trees,
        "records": n_records,
        "changes": n_changes,
        "tensors": len(valid_tensors),
        "branches": len(branches),
        "unreachable": len(unreachable),
        "errors": len(errors),
        "warnings": len(warnings),
    }
    if n_exposures:
        counts["exposures"] = n_exposures

    return FsckReport(
        errors=tuple(errors),
        warnings=tuple(warnings),
        unreachable=unreachable,
        counts=counts,
    )
