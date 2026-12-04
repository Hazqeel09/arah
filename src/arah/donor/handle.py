"""Digest-pinned, lazy, memory-bounded donor checkpoint handles.

:func:`open` opens a pretrained donor checkpoint (single ``.safetensors``, sharded
``*.safetensors.index.json``, explicit sequence of safetensors shards, torch zip
checkpoint, or TorchScript archive) without executing code, without calling
``torch.load`` or ``Path.read_bytes``, and without reading tensor payloads into memory
beyond the streaming sha256 verification pass and header/metadata parse.

Multi-shard digest contract
---------------------------
* A single-file donor (including a 1-shard index) has ``digest == sha256(file_bytes)``,
  matching :func:`arah._io.file_sha256` and ``sha256sum``.
* A multi-shard donor (``len(files) > 1``, whether opened from ``*.index.json`` or from
  an explicit sequence of shard paths) has::

      digest = arah._canonical.canonical_digest(
          ["arah-donor-shards-v1", sorted(per_shard_sha256s)]
      )

  Sorting the per-shard sha256 strings makes the combined digest deterministic,
  order-independent, path-independent, domain-separated, and multiplicity-preserving.

File safety and immutability
----------------------------
Every donor file is opened via ``os.open`` with ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK |
O_CLOEXEC`` and verified via ``os.fstat`` to be a regular file (``S_ISREG``), so symlinks,
FIFOs, devices, and directories are refused without blocking or escaping. The file
descriptors are held open for the lifetime of :class:`Donor` (cleaned up by :meth:`Donor.close`,
context-manager exit, and a ``weakref.finalize`` safety net). Before every read, both
``os.fstat(fd)`` and ``os.lstat(path)`` are checked against the ``(st_dev, st_ino,
st_size, st_mtime_ns, st_ctime_ns)`` recorded at open time; any replacement, unlink,
truncation, or modification raises :class:`~arah.errors.DonorError` (code ``donor.changed``).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import difflib
import errno
import fnmatch
import hashlib
import hmac
import itertools
import math
import mmap
import os
import re
import stat
import struct
import sys
import threading
import warnings
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import torch

from arah import _io, tensor_id
from arah._canonical import canonical_digest, canonical_dumps
from arah.donor import _safetensors, _torchzip
from arah.donor._pickle import DEFAULT_BUDGET, WalkBudget, show
from arah.donor._safetensors import TensorInfo, pread_exact, read_safetensors_header
from arah.donor._torchzip import read_torch_zip
from arah.donor.layout import LayoutSpec, _is_layout_spec, compose_regions, get_layout
from arah.errors import (
    ArahError,
    DonorDigestError,
    DonorError,
    RegionError,
    ResidentBudgetError,
    UnsafeFormatError,
    UnsupportedPlatformError,
)
from arah.region import Axis, Index, Region, Slice

__all__ = [
    "AliasGroup",
    "AliasKind",
    "AliasReport",
    "DigestMode",
    "Donor",
    "DonorExposure",
    "DonorFormat",
    "DonorLoader",
    "ExposedKind",
    "RootSummary",
    "open",
]

ExposedKind = Literal["unknown", "claimed-none", "claimed-overlap"]
AliasKind = Literal["shared_storage", "equal_content"]
DonorFormat = Literal["safetensors", "pickle_zip", "torchscript"]
DonorLoader = Literal["auto", "safetensors", "torch_zip", "torchscript"]
DigestMode = Literal["eager", "parallel", "on_access"]

_EXPOSED_KINDS = frozenset({"unknown", "claimed-none", "claimed-overlap"})
_EXPOSURE_KEYS = frozenset({"exposed", "training_cutoff", "claimed_sources", "evidence"})
_LOADERS = frozenset({"auto", "safetensors", "torch_zip", "torchscript"})
_DIGEST_MODES = frozenset({"eager", "parallel", "on_access"})
_ALIAS_KINDS = frozenset({"shared_storage", "equal_content"})
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_JSON_WS = frozenset(b" \t\r\n")
_SHARDS_DIGEST_VERSION = "arah-donor-shards-v1"


def _build_posix_flags() -> tuple[int, int]:
    try:
        open_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    except AttributeError as exc:
        raise UnsupportedPlatformError(
            "arah donors require POSIX open flags "
            "(O_NOFOLLOW, O_NONBLOCK, O_CLOEXEC, O_DIRECTORY); this platform is not supported"
        ) from exc
    return open_flags, dir_flags


_OPEN_FLAGS: int
_DIR_FLAGS: int
_OPEN_FLAGS, _DIR_FLAGS = _build_posix_flags()
_DIR_NOFOLLOW_FLAGS: int = _DIR_FLAGS | os.O_NOFOLLOW

# Guard warnings.catch_warnings() around torch.frombuffer on read-only mmaps.
# Pre-compiled pattern avoids importing `re` inside warnings.filterwarnings on every view().
_WARNINGS_LOCK = threading.Lock()
_NOT_WRITABLE_RE = re.compile(r".*not writable.*", re.IGNORECASE)


# --------------------------------------------------------------------------- data types


def _check_iso_date(value: object, what: str) -> str:
    if type(value) is str and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return value
    raise DonorError(
        f"{what} must be a valid ISO-8601 date YYYY-MM-DD, got {value!r}",
        code="donor.exposure",
    )


@dataclass(frozen=True)
class DonorExposure:
    """What is known or claimed about a donor checkpoint's training-data exposure.

    Defaults to ``exposed="unknown"`` (the honest default; never yields ``held-out`` in
    :class:`arah.meter.ExposureLedger`). Claiming ``exposed="claimed-none"`` requires a
    non-empty ``evidence`` string.
    """

    exposed: ExposedKind = "unknown"
    training_cutoff: str | None = None
    claimed_sources: tuple[str, ...] = ()
    evidence: str | None = None

    def __post_init__(self) -> None:
        if type(self.exposed) is not str or self.exposed not in _EXPOSED_KINDS:
            raise DonorError(
                f"DonorExposure.exposed must be one of {sorted(_EXPOSED_KINDS)}, "
                f"got {self.exposed!r}",
                code="donor.exposure",
            )
        if self.training_cutoff is not None:
            _check_iso_date(self.training_cutoff, "DonorExposure.training_cutoff")
        if type(self.claimed_sources) is not tuple:
            raise DonorError(
                "DonorExposure.claimed_sources must be a tuple of non-empty strings, "
                f"got {type(self.claimed_sources).__name__}",
                code="donor.exposure",
            )
        for i, src in enumerate(self.claimed_sources):
            if type(src) is not str or not src.strip():
                raise DonorError(
                    f"DonorExposure.claimed_sources[{i}] must be a non-empty string, got {src!r}",
                    code="donor.exposure",
                )
        if self.evidence is not None and (
            type(self.evidence) is not str or not self.evidence.strip()
        ):
            raise DonorError(
                f"DonorExposure.evidence must be None or a non-empty string, got {self.evidence!r}",
                code="donor.exposure",
            )
        if self.exposed == "claimed-none" and self.evidence is None:
            raise DonorError(
                "DonorExposure(exposed='claimed-none') requires a non-empty evidence string",
                code="donor.exposure",
                hint="cite the dataset card, training-data report, or cutoff audit in evidence=",
            )

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "exposed": self.exposed,
            "training_cutoff": self.training_cutoff,
            "claimed_sources": list(self.claimed_sources),
            "evidence": self.evidence,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> DonorExposure:
        """Strictly deserialize from a JSON object (inverse of :meth:`to_json`)."""
        if not isinstance(d, Mapping):
            raise DonorError(
                f"DonorExposure JSON must be an object, got {type(d).__name__}",
                code="donor.exposure",
            )
        if set(d) != _EXPOSURE_KEYS:
            missing = sorted(_EXPOSURE_KEYS - set(d))
            extra = sorted(map(str, set(d) - _EXPOSURE_KEYS))
            raise DonorError(
                f"DonorExposure JSON needs exactly keys {sorted(_EXPOSURE_KEYS)}; "
                f"missing {missing}, unexpected {extra}",
                code="donor.exposure",
            )
        exposed = d["exposed"]
        cutoff = d["training_cutoff"]
        sources = d["claimed_sources"]
        evidence = d["evidence"]
        if type(exposed) is not str:
            raise DonorError(
                f"DonorExposure.exposed must be a string, got {type(exposed).__name__}",
                code="donor.exposure",
            )
        if cutoff is not None and type(cutoff) is not str:
            raise DonorError(
                f"DonorExposure.training_cutoff must be str or null, got {type(cutoff).__name__}",
                code="donor.exposure",
            )
        if type(sources) is not list:
            raise DonorError(
                f"DonorExposure.claimed_sources must be a JSON list, got {type(sources).__name__}",
                code="donor.exposure",
            )
        if evidence is not None and type(evidence) is not str:
            raise DonorError(
                f"DonorExposure.evidence must be str or null, got {type(evidence).__name__}",
                code="donor.exposure",
            )
        return cls(
            exposed=exposed,  # type: ignore[arg-type]
            training_cutoff=cutoff,
            claimed_sources=tuple(sources),
            evidence=evidence,
        )


_DEFAULT_EXPOSURE = DonorExposure()


@dataclass(frozen=True, slots=True)
class RootSummary:
    """Aggregate tensor, parameter, and byte counts for one top-level donor subtree."""

    name: str
    tensors: int
    params: int
    nbytes: int

    def __post_init__(self) -> None:
        if type(self.name) is not str:
            raise DonorError(
                f"RootSummary.name must be a string, got {self.name!r}",
                code="donor.invalid",
            )
        for field_name in ("tensors", "params", "nbytes"):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise DonorError(
                    f"RootSummary.{field_name} must be a non-negative int, got {val!r}",
                    code="donor.invalid",
                )


@dataclass(frozen=True, slots=True)
class AliasGroup:
    """A group of donor tensors that either share storage or hold equal content.

    ``members`` is sorted lexicographically and ``canonical == members[0]``.
    """

    canonical: str
    members: tuple[str, ...]
    kind: AliasKind
    params_saved: int

    def __post_init__(self) -> None:
        if type(self.members) is not tuple or len(self.members) < 2:
            raise DonorError(
                "AliasGroup.members must be a tuple of at least two tensor names",
                code="donor.invalid",
            )
        if any(type(m) is not str for m in self.members):
            raise DonorError("AliasGroup.members must contain only strings", code="donor.invalid")
        if tuple(sorted(set(self.members))) != self.members:
            raise DonorError(
                f"AliasGroup.members must be sorted and unique, got {self.members!r}",
                code="donor.invalid",
            )
        if self.canonical != self.members[0]:
            raise DonorError(
                f"AliasGroup.canonical ({self.canonical!r}) must equal members[0] "
                f"({self.members[0]!r})",
                code="donor.invalid",
            )
        if type(self.kind) is not str or self.kind not in _ALIAS_KINDS:
            raise DonorError(
                f"AliasGroup.kind must be one of {sorted(_ALIAS_KINDS)}, got {self.kind!r}",
                code="donor.invalid",
            )
        if type(self.params_saved) is not int or self.params_saved < 0:
            raise DonorError(
                f"AliasGroup.params_saved must be a non-negative int, got {self.params_saved!r}",
                code="donor.invalid",
            )


@dataclass(frozen=True, slots=True)
class AliasReport:
    """All shared-storage and equal-content alias groups in a donor, without double-counting."""

    groups: tuple[AliasGroup, ...]
    total_params_saved: int

    def __post_init__(self) -> None:
        if type(self.groups) is not tuple or any(
            not isinstance(g, AliasGroup) for g in self.groups
        ):
            raise DonorError(
                "AliasReport.groups must be a tuple of AliasGroup",
                code="donor.invalid",
            )
        if type(self.total_params_saved) is not int or self.total_params_saved < 0:
            raise DonorError(
                "AliasReport.total_params_saved must be a non-negative int",
                code="donor.invalid",
            )
        expected = sum(g.params_saved for g in self.groups)
        if self.total_params_saved != expected:
            raise DonorError(
                f"AliasReport.total_params_saved ({self.total_params_saved}) must equal "
                f"sum of group params_saved ({expected})",
                code="donor.invalid",
            )


# --------------------------------------------------------------------------- internal helpers


@dataclass(frozen=True, slots=True)
class _FileEntry:
    """Metadata and initial stat fingerprint for one open donor file."""

    path: Path
    fd: int
    size: int
    stat_sig: tuple[int, int, int, int, int]  # (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)
    sha256: str | None
    stat_path: Path | None = None


class _ResidentLedger:
    """Thread-safe resident byte counter, detached from Donor so finalizers never retain Donor."""

    __slots__ = ("_budget", "_live", "_lock")

    def __init__(self, budget_bytes: int) -> None:
        self._budget = budget_bytes
        self._live = 0
        self._lock = threading.Lock()

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def live(self) -> int:
        with self._lock:
            return self._live

    def reserve(self, nbytes: int, *, cap: int | None = None, name: str | None = None) -> None:
        with self._lock:
            limit = self._budget if cap is None else min(self._budget, cap)
            if self._live + nbytes > limit:
                raise ResidentBudgetError(
                    f"resident budget exceeded: {self._live} bytes live + {nbytes} bytes "
                    f"requested exceeds budget_bytes={limit}",
                    code="donor.resident_budget",
                    path=name,
                    hint="drop live tensor views (and run gc.collect()) or raise budget_bytes",
                )
            self._live += nbytes

    def release(self, nbytes: int) -> None:
        with self._lock:
            self._live = max(0, self._live - nbytes)


def _close_fds(fds: list[int]) -> None:
    """Close every open fd in ``fds`` once, clearing the list so double-close cannot occur."""
    while fds:
        fd = fds.pop()
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


class _SharedHandleState:
    """Shared fd, lock, pinned flag, digest state, and resident ledger for :class:`Donor`."""

    __slots__ = (
        "__weakref__",
        "closed",
        "computed_digest",
        "digest_mode",
        "fd_finalizer",
        "fds",
        "hash_workers",
        "ledger",
        "lock",
        "pinned",
        "shard_digests",
    )

    def __init__(
        self,
        fds: list[int],
        budget_bytes: int,
        *,
        pinned: bool = False,
        shard_digests: Sequence[str | None] = (),
        computed_digest: str | None = None,
        digest_mode: DigestMode = "eager",
        hash_workers: int = 4,
    ) -> None:
        self.fds = fds
        self.closed = False
        self.pinned = pinned
        self.lock = threading.RLock()
        self.ledger = _ResidentLedger(budget_bytes)
        self.fd_finalizer = weakref.finalize(self, _close_fds, self.fds)
        self.shard_digests: list[str | None] = list(shard_digests)
        self.computed_digest: str | None = computed_digest
        self.digest_mode: DigestMode = digest_mode
        self.hash_workers: int = hash_workers

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.fd_finalizer.detach()
            _close_fds(self.fds)


def _c_contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _derive_logical_info(logical_name: str, phys_info: TensorInfo, reg: Region) -> TensorInfo:
    """Build a :class:`TensorInfo` describing the logical slice ``reg`` of ``phys_info``."""
    shape = reg.shape(phys_info.shape)
    itemsize = phys_info.dtype.itemsize
    nbytes = math.prod(shape) * itemsize
    if any(d == 0 for d in shape):
        return TensorInfo(
            name=logical_name,
            dtype=phys_info.dtype,
            shape=shape,
            file=phys_info.file,
            offset=phys_info.offset,
            nbytes=0,
            stride=_c_contiguous_stride(shape),
            storage_key=phys_info.storage_key,
            extent_bytes=0,
            raw_dtype=phys_info.raw_dtype,
        )
    slices = [_axis_as_slice(ax) for ax in reg.axes]
    if all(sl is not None for sl in slices):
        concrete = [sl for sl in slices if sl is not None]
        elem_off = sum(sl.start * st for sl, st in zip(concrete, phys_info.stride, strict=True))
        offset = phys_info.offset + elem_off * itemsize
        stride = tuple(st * sl.step for st, sl in zip(phys_info.stride, concrete, strict=True))
        extent_bytes = _extent_from_shape_stride(shape, stride, itemsize)
    else:
        los: list[int] = []
        bbox_dims: list[int] = []
        for ax in reg.axes:
            if isinstance(ax, Slice):
                lo, hi = ax.start, ax.last
            else:
                lo, hi = ax.values[0], ax.values[-1]
            los.append(lo)
            bbox_dims.append(hi - lo + 1)
        elem_off = sum(lo * st for lo, st in zip(los, phys_info.stride, strict=True))
        offset = phys_info.offset + elem_off * itemsize
        stride = _c_contiguous_stride(shape)
        extent_bytes = _extent_from_shape_stride(tuple(bbox_dims), phys_info.stride, itemsize)
    return TensorInfo(
        name=logical_name,
        dtype=phys_info.dtype,
        shape=shape,
        file=phys_info.file,
        offset=offset,
        nbytes=nbytes,
        stride=stride,
        storage_key=phys_info.storage_key,
        extent_bytes=extent_bytes,
        raw_dtype=phys_info.raw_dtype,
    )


def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _to_abs_path(raw: object) -> Path:
    if isinstance(raw, (bytes, bytearray)):
        raise DonorError(
            "donor path must be str or PathLike[str], not bytes",
            code="donor.invalid",
        )
    if not isinstance(raw, (str, os.PathLike)):
        raise DonorError(
            f"donor path must be str or PathLike[str], got {type(raw).__name__}",
            code="donor.invalid",
        )
    try:
        s = os.fspath(raw)
    except TypeError:
        raise DonorError(
            f"donor path must be str or PathLike[str], got {type(raw).__name__}",
            code="donor.invalid",
        ) from None
    if type(s) is not str or not s or "\x00" in s:
        raise DonorError(
            f"donor path must be a non-empty string without NUL bytes, got {raw!r}",
            code="donor.invalid",
        )
    # Use abspath (not Path.resolve) so symlinks are NOT silently followed before O_NOFOLLOW.
    return Path(os.path.abspath(s))


def _resolve_allowed_symlink_root(raw: object) -> Path | None:
    if raw is None:
        return None
    p = _to_abs_path(raw)
    try:
        real = Path(os.path.realpath(p, strict=True))
    except OSError as exc:
        raise DonorError(
            f"cannot resolve allow_symlink_within directory {raw!r}: {exc}",
            code="donor.invalid",
            path=str(p),
        ) from None
    if not real.is_dir():
        raise DonorError(
            f"allow_symlink_within must be an existing directory: {raw!r}",
            code="donor.invalid",
            path=str(p),
        )
    return real


def _open_dir_anchored_under(allowed_root: Path, real_dir: Path, orig_dir: Path) -> int:
    """Open ``real_dir`` by walking components from an ``O_DIRECTORY | O_NOFOLLOW`` anchor."""
    rel = real_dir.relative_to(allowed_root)
    try:
        cur_fd = os.open(str(allowed_root), _DIR_NOFOLLOW_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DonorError(
                f"allow_symlink_within directory is a symbolic link: {allowed_root}",
                code="donor.unsafe_path",
                path=str(orig_dir),
            ) from None
        raise DonorError(
            f"cannot open allow_symlink_within directory {allowed_root}: {exc}",
            code="donor.io",
            path=str(orig_dir),
        ) from None
    try:
        for comp in rel.parts:
            try:
                next_fd = os.open(comp, _DIR_NOFOLLOW_FLAGS, dir_fd=cur_fd)
            except FileNotFoundError:
                raise DonorError(
                    f"donor directory not found: {orig_dir}",
                    code="donor.not_found",
                    path=str(orig_dir),
                ) from None
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise DonorError(
                        f"donor path component {comp!r} is a symbolic link or not a directory: "
                        f"{orig_dir}",
                        code="donor.unsafe_path",
                        path=str(orig_dir),
                    ) from None
                raise DonorError(
                    f"cannot open donor directory {orig_dir}: {exc}",
                    code="donor.io",
                    path=str(orig_dir),
                ) from None
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _open_file_anchored_under(allowed_root: Path, real_target: Path, orig_path: Path) -> int:
    """Open ``real_target`` safely by walking components from ``allowed_root`` with O_NOFOLLOW."""
    rel = real_target.relative_to(allowed_root)
    parts = rel.parts
    if not parts:
        raise DonorError(
            f"donor path is a directory, not a regular file: {orig_path}",
            code="donor.invalid",
            path=str(orig_path),
        )
    parent_dir = allowed_root.joinpath(*parts[:-1]) if len(parts) > 1 else allowed_root
    dir_fd = _open_dir_anchored_under(allowed_root, parent_dir, orig_path.parent)
    try:
        try:
            return os.open(parts[-1], _OPEN_FLAGS, dir_fd=dir_fd)
        except FileNotFoundError:
            raise DonorError(
                f"donor file not found: {orig_path}",
                code="donor.not_found",
                path=str(orig_path),
            ) from None
        except IsADirectoryError:
            raise DonorError(
                f"donor path is a directory, not a regular file: {orig_path}",
                code="donor.invalid",
                path=str(orig_path),
            ) from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DonorError(
                    f"donor resolved file leaf is a symbolic link (refused): {orig_path}",
                    code="donor.unsafe_path",
                    path=str(orig_path),
                ) from None
            raise DonorError(
                f"cannot open resolved donor file {real_target}: {exc}",
                code="donor.io",
                path=str(orig_path),
            ) from None
    finally:
        os.close(dir_fd)


def _open_regular(
    path: Path,
    *,
    dir_fd: int | None = None,
    rel_name: str | None = None,
    allow_symlink_within: Path | None = None,
) -> tuple[int, os.stat_result, Path | None]:
    """Open a regular file with O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC and verify S_ISREG.

    When ``allow_symlink_within`` is set, unconditionally resolves ``path`` with
    ``os.path.realpath(path, strict=True)``, verifies containment inside
    ``allow_symlink_within``, and opens the target by walking components from an
    ``O_DIRECTORY | O_NOFOLLOW`` anchor at ``allow_symlink_within`` before verifying ``fstat``.
    Returns ``(fd, stat_result, resolved_stat_path_or_None)``.
    """
    stat_path: Path | None = None
    if allow_symlink_within is not None:
        try:
            real_target = Path(os.path.realpath(path, strict=True))
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DonorError(
                    f"donor path contains a symbolic link loop: {path}",
                    code="donor.unsafe_path",
                    path=str(path),
                ) from None
            if exc.errno == errno.ENOENT:
                raise DonorError(
                    f"donor path or symlink target cannot be resolved: {path}",
                    code="donor.unsafe_path",
                    path=str(path),
                ) from None
            raise DonorError(
                f"cannot resolve donor path {path}: {exc}",
                code="donor.io",
                path=str(path),
            ) from None
        if not real_target.is_relative_to(allow_symlink_within):
            raise DonorError(
                f"donor path {path} resolves outside allow_symlink_within="
                f"{allow_symlink_within}: {real_target}",
                code="donor.unsafe_path",
                path=str(path),
                hint="resolved path must stay inside allow_symlink_within",
            )
        fd = _open_file_anchored_under(allow_symlink_within, real_target, path)
        stat_path = real_target
    else:
        target = rel_name if dir_fd is not None and rel_name is not None else str(path)
        try:
            fd = os.open(target, _OPEN_FLAGS, dir_fd=dir_fd)
        except FileNotFoundError:
            raise DonorError(
                f"donor file not found: {path}",
                code="donor.not_found",
                path=str(path),
            ) from None
        except IsADirectoryError:
            raise DonorError(
                f"donor path is a directory, not a regular file: {path}",
                code="donor.invalid",
                path=str(path),
            ) from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DonorError(
                    f"donor path is a symbolic link (refused): {path}",
                    code="donor.unsafe_path",
                    path=str(path),
                    hint="pass the real regular file path or set allow_symlink_within=<cache_root>",
                ) from None
            raise DonorError(
                f"cannot open donor file {path}: {exc}",
                code="donor.io",
                path=str(path),
            ) from None
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise DonorError(
            f"cannot stat donor file {path}: {exc}",
            code="donor.io",
            path=str(path),
        ) from None
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise DonorError(
            f"donor path is not a regular file (mode={stat.S_IFMT(st.st_mode):#o}): {path}",
            code="donor.invalid",
            path=str(path),
        )
    return fd, st, stat_path


def _verify_unchanged(
    path: Path,
    fd: int,
    expected_sig: tuple[int, int, int, int, int],
    *,
    stat_path: Path | None = None,
) -> None:
    """Confirm that both the held ``fd`` and ``path`` on disk match ``expected_sig``."""
    try:
        fst = os.fstat(fd)
    except OSError as exc:
        raise DonorError(
            f"donor file {path.name!r} can no longer be stat'd: {exc}",
            code="donor.changed",
            path=str(path),
            hint="re-open the donor handle",
        ) from None
    if not stat.S_ISREG(fst.st_mode) or _stat_sig(fst) != expected_sig:
        raise DonorError(
            f"donor file {path.name!r} was modified or truncated after open",
            code="donor.changed",
            path=str(path),
            hint="re-open the donor handle to read the current file",
        )
    if stat_path is not None:
        try:
            cur_real = Path(os.path.realpath(path, strict=True))
        except OSError:
            raise DonorError(
                f"donor symlink {path.name!r} can no longer be resolved",
                code="donor.changed",
                path=str(path),
                hint="re-open the donor handle",
            ) from None
        if cur_real != stat_path:
            raise DonorError(
                f"donor symlink {path.name!r} was retargeted after open",
                code="donor.changed",
                path=str(path),
                hint="re-open the donor handle to read the current file",
            )
    check_path = stat_path if stat_path is not None else path
    try:
        lst = os.lstat(check_path)
    except OSError:
        raise DonorError(
            f"donor file {path.name!r} was removed or is no longer reachable at its path",
            code="donor.changed",
            path=str(path),
            hint="re-open the donor handle",
        ) from None
    if not stat.S_ISREG(lst.st_mode) or _stat_sig(lst) != expected_sig:
        raise DonorError(
            f"donor file {path.name!r} was replaced or modified after open",
            code="donor.changed",
            path=str(path),
            hint="re-open the donor handle to read the current file",
        )


def _hash_fd(
    fd: int,
    size: int,
    path: Path,
    expected_sig: tuple[int, int, int, int, int],
    *,
    stat_path: Path | None = None,
) -> tuple[str, bytes]:
    """Stream sha256 of ``fd`` in ``_io.HASH_BUFFER`` chunks via ``os.pread``.

    Returns ``(hex_digest, head_bytes)`` where ``head_bytes`` is up to the first 512 bytes
    of the file (captured from chunk 0 with zero extra I/O).
    """
    h = hashlib.sha256()
    head = b""
    pos = 0
    chunk_size = _io.HASH_BUFFER
    while pos < size:
        want = min(chunk_size, size - pos)
        try:
            data = os.pread(fd, want, pos)
        except OSError as exc:
            raise DonorError(
                f"cannot read donor file {path.name!r}: {exc}",
                code="donor.io",
                path=str(path),
            ) from None
        if not data:
            raise DonorError(
                f"donor file {path.name!r} shrank while hashing",
                code="donor.changed",
                path=str(path),
                hint="re-open the donor handle once the file is stable",
            )
        if pos == 0:
            head = data[:512]
        h.update(data)
        pos += len(data)
        del data  # release previous chunk before reading the next (1 MiB peak, not 2 MiB)
    _verify_unchanged(path, fd, expected_sig, stat_path=stat_path)
    return h.hexdigest(), head


def _combine_digests(file_digests: Sequence[str]) -> str:
    """Single-file plain sha256, or canonical domain-separated digest over sorted shard hashes."""
    if len(file_digests) == 1:
        return file_digests[0]
    return canonical_digest([_SHARDS_DIGEST_VERSION, sorted(file_digests)])


def _hash_fd_batch(
    specs: Sequence[tuple[Path, int, int, tuple[int, int, int, int, int], Path | None]],
    *,
    hash_workers: int,
) -> list[tuple[str, bytes]]:
    """Hash one or more open file descriptors, using a thread pool when requested."""
    if not specs:
        return []
    workers = min(max(1, hash_workers), len(specs))
    if workers == 1:
        return [_hash_fd(fd, size, path, sig, stat_path=sp) for path, fd, size, sig, sp in specs]
    results: list[tuple[str, bytes] | None] = [None] * len(specs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_hash_fd, fd, size, path, sig, stat_path=sp)
            for path, fd, size, sig, sp in specs
        ]
        first_exc: BaseException | None = None
        for idx, fut in enumerate(futures):
            try:
                results[idx] = fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
    return [r for r in results if r is not None]


def _peek_head(fd: int, size: int, path: Path) -> bytes:
    """Read up to the first 512 bytes of ``fd`` without hashing the file."""
    want = min(512, size)
    if want <= 0:
        return b""
    try:
        return pread_exact(fd, want, 0, f"the start of {path.name!r}")
    except DonorError as exc:
        if exc.path is None:
            raise DonorError(str(exc), code=exc.code, path=str(path), hint=exc.hint) from None
        raise


def _digest_tensor_with_raw_dtype(
    t: torch.Tensor,
    raw_dtype: str,
    raw_shape: tuple[int, ...] | None = None,
) -> str:
    """Stream sha256 digest of ``t``, safely supporting frontier safetensors dtypes."""
    if (
        t.dtype in tensor_id._NAME_BY_DTYPE
        and raw_dtype not in ("F4", "F8_E8M0")
        and raw_shape is None
    ):
        return tensor_id.digest(t)
    dtype_label = raw_dtype if raw_dtype else str(t.dtype).removeprefix("torch.")
    shape_label = list(raw_shape) if raw_shape is not None else list(t.shape)
    header = canonical_dumps(["arah-tensor-v1", dtype_label, shape_label, "le"])
    h = hashlib.sha256()
    h.update(header.encode("utf-8"))
    h.update(b"\n")
    for chunk in tensor_id.byte_chunks(t):
        h.update(chunk)
    return h.hexdigest()


def _is_safetensors_head(head: bytes, size: int) -> bool:
    """True when ``head`` begins with a valid u64 header length followed by a JSON object ``{``."""
    if size < 10 or len(head) < 9:
        return False
    (hdr_len,) = struct.unpack("<Q", head[:8])
    if hdr_len < 2 or hdr_len > _safetensors.ST_MAX_HEADER_BYTES or 8 + hdr_len > size:
        return False
    limit = min(len(head), 8 + hdr_len)
    for idx in range(8, limit):
        b = head[idx]
        if b in _JSON_WS:
            continue
        return b == ord("{")
    return False


def _looks_like_index_path(path: Path, head: bytes) -> bool:
    name = path.name
    if name.endswith(".index.json"):
        return True
    if path.suffix == ".json":
        for b in head:
            if b in _JSON_WS:
                continue
            return b == ord("{")
    return False


def _sniff_unsafe(head: bytes, path: Path) -> UnsafeFormatError:
    if head[:1] in (b"\x80", b"(", b"]", b"}", b"c"):
        what = "a raw (non-zip) pickle, as torch.save(_use_new_zipfile_serialization=False) writes"
    elif len(head) >= 262 and head[257:262] == b"ustar":
        what = "a tar archive (the legacy torch checkpoint format)"
    else:
        what = "an unrecognised or unsupported file format"
    return UnsafeFormatError(
        f"donor file {path.name!r} is {what}; arah reads only safetensors and torch zip archives",
        code="donor.unsafe_format",
        path=str(path),
        hint=_torchzip.CONVERT_HINT,
    )


def _read_index_fd(
    fd: int, path: Path, size: int, *, budget: WalkBudget | None
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Read and strictly validate a ``*.safetensors.index.json`` from an already-opened fd."""
    if size > _safetensors.MAX_INDEX_BYTES:
        raise DonorError(
            f"the index {path.name!r} is larger than {_safetensors.MAX_INDEX_BYTES} bytes",
            code="donor.invalid",
            path=str(path),
        )
    if size > _safetensors._PEEK_BYTES:
        peek = pread_exact(fd, _safetensors._PEEK_BYTES, 0, "the index")
        _safetensors._check_top_object_prefix(peek, "the index")
    raw = pread_exact(fd, size, 0, "the index") if size else b""
    d = _safetensors._strict_json_object(raw, "the index", budget=budget)
    del raw
    if "weight_map" not in d or not set(d) <= {"metadata", "weight_map"}:
        raise DonorError(
            f"the index needs the keys weight_map and optionally metadata, got {sorted(d)}",
            code="donor.invalid",
            path=str(path),
        )
    if "metadata" in d and type(d["metadata"]) is not dict:
        raise DonorError(
            "the index metadata must be a JSON object",
            code="donor.invalid",
            path=str(path),
        )
    wm = d["weight_map"]
    if type(wm) is not dict:
        raise DonorError(
            "weight_map must be a JSON object",
            code="donor.invalid",
            path=str(path),
        )
    if not wm:
        raise DonorError(
            "the index weight_map is empty",
            code="donor.invalid",
            path=str(path),
        )
    shard_set: set[str] = set()
    weight_map: dict[str, str] = {}
    for tensor_name, shard in wm.items():
        if type(shard) is not str or not _safetensors._SHARD_NAME.fullmatch(shard) or ".." in shard:
            raise DonorError(
                f"weight_map[{show(tensor_name)}]: {show(shard)} is not a plain shard file name",
                code="donor.invalid",
                path=str(path),
                hint="shard names must be plain *.safetensors filenames with no directory or '..'",
            )
        shard_set.add(shard)
        weight_map[tensor_name] = shard
    return tuple(sorted(shard_set)), weight_map


def _axis_as_slice(ax: Axis) -> Slice | None:
    """Convert an axis selector to a canonical :class:`Slice` if it is evenly spaced."""
    if isinstance(ax, Slice):
        return ax
    n = len(ax.values)
    if n == 0:
        return Slice(0, 0, 1)
    if n == 1:
        v = ax.values[0]
        return Slice(v, v + 1, 1)
    step = ax.values[1] - ax.values[0]
    if all(b - a == step for a, b in itertools.pairwise(ax.values)):
        return Slice(ax.values[0], ax.values[-1] + 1, step)
    return None


def _extent_from_shape_stride(
    shape: tuple[int, ...], stride: tuple[int, ...], itemsize: int
) -> int:
    span = 0
    for d, s in zip(shape, stride, strict=True):
        if d == 0:
            return 0
        span += (d - 1) * s
    return (span + 1) * itemsize


def _is_c_contiguous(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    if any(d == 0 for d in shape):
        return True
    expected = 1
    for d, s in zip(reversed(shape), reversed(stride), strict=True):
        if d > 1 and s != expected:
            return False
        expected *= d
    return True


def _mmap_slice(fd: int, offset: int, extent_bytes: int, path: Path) -> tuple[mmap.mmap, int]:
    """Map ``[offset, offset + extent_bytes)`` read-only with page-aligned offset.

    Returns ``(mm, delta)`` where ``delta == offset - page_offset``.
    """
    gran = mmap.ALLOCATIONGRANULARITY
    page_offset = (offset // gran) * gran
    delta = offset - page_offset
    map_length = delta + extent_bytes
    try:
        mm = mmap.mmap(
            fd,
            map_length,
            flags=mmap.MAP_PRIVATE,
            prot=mmap.PROT_READ,
            offset=page_offset,
        )
    except (OSError, ValueError) as exc:
        raise DonorError(
            f"cannot mmap {extent_bytes} bytes at offset {offset} of {path.name!r}: {exc}",
            code="donor.io",
            path=str(path),
        ) from None
    return mm, delta


def _tensor_from_mmap(
    mm: mmap.mmap,
    delta: int,
    extent_bytes: int,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> torch.Tensor:
    """Build a read-only strided CPU tensor over ``mm`` without copying bytes."""
    itemsize = dtype.itemsize
    count = extent_bytes // itemsize
    with _WARNINGS_LOCK, warnings.catch_warnings():
        if isinstance(warnings.filters, list):
            warnings.filters.insert(0, ("ignore", _NOT_WRITABLE_RE, UserWarning, None, 0))
        base = torch.frombuffer(mm, dtype=dtype, count=count, offset=delta)
    try:
        return torch.as_strided(base, shape, stride, 0)
    finally:
        del base


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when non-empty tensors ``a`` and ``b`` point at the same underlying storage."""
    sa = a.untyped_storage()
    sb = b.untyped_storage()
    if sa.nbytes() == 0 or sb.nbytes() == 0:
        return False
    return sa.data_ptr() == sb.data_ptr()


def _root_bucket_for_name(name: str, scoped_root: str | None) -> str:
    if scoped_root is None or "." not in scoped_root:
        return name.split(".", 1)[0]
    if name == scoped_root or name.startswith(scoped_root + "."):
        return scoped_root
    name_parts = name.split(".")
    root_parts = scoped_root.split(".")
    depth = 0
    limit = min(len(name_parts), len(root_parts))
    while depth < limit and name_parts[depth] == root_parts[depth]:
        depth += 1
    if depth == 0:
        return name_parts[0]
    if depth < len(name_parts):
        return ".".join(name_parts[: depth + 1])
    return name


def _compute_roots(
    tensors: Mapping[str, TensorInfo],
    *,
    scoped_root: str | None = None,
) -> dict[str, RootSummary]:
    counts: dict[str, list[int]] = {}
    for name, info in tensors.items():
        top = _root_bucket_for_name(name, scoped_root)
        acc = counts.get(top)
        numel = math.prod(info.shape)
        if acc is None:
            counts[top] = [1, numel, info.nbytes]
        else:
            acc[0] += 1
            acc[1] += numel
            acc[2] += info.nbytes
    return {
        k: RootSummary(name=k, tensors=v[0], params=v[1], nbytes=v[2])
        for k, v in sorted(counts.items())
    }


def _scope_tensors(
    all_tensors: Mapping[str, TensorInfo],
    roots: Mapping[str, RootSummary],
    root: str,
) -> dict[str, TensorInfo]:
    prefix = f"{root}."
    scoped: dict[str, TensorInfo] = {}
    for raw_name, info in all_tensors.items():
        if raw_name.startswith(prefix):
            short = raw_name[len(prefix) :]
        elif raw_name == root:
            short = raw_name
        else:
            continue
        if short in scoped:
            raise DonorError(
                f"scoping to root {root!r} produces duplicate tensor name {short!r}",
                code="donor.ambiguous_path",
                path=short,
            )
        scoped[short] = dataclasses.replace(info, name=short)
    if not scoped:
        avail = sorted(roots)
        raise DonorError(
            f"root {root!r} not found in donor; available roots: {avail}",
            code="donor.not_found",
            path=root,
            hint=f"choose one of {avail} or omit root= to inspect all tensors",
        )
    return scoped


def _apply_strip_prefix(
    tensors: Mapping[str, TensorInfo],
    strip_prefix: str | None,
) -> dict[str, TensorInfo]:
    if strip_prefix is None:
        return dict(tensors)
    eff_prefix = strip_prefix if strip_prefix.endswith(".") else f"{strip_prefix}."
    out: dict[str, TensorInfo] = {}
    for raw_name, info in tensors.items():
        if raw_name.startswith(eff_prefix):
            short = raw_name[len(eff_prefix) :]
            if not short:
                raise DonorError(
                    f"strip_prefix={strip_prefix!r} would produce an empty tensor name from "
                    f"{raw_name!r}",
                    code="donor.ambiguous_path",
                    path=raw_name,
                )
        else:
            short = raw_name
        if short in out:
            raise DonorError(
                f"strip_prefix={strip_prefix!r} produces duplicate tensor name {short!r}",
                code="donor.ambiguous_path",
                path=short,
            )
        out[short] = dataclasses.replace(info, name=short)
    return out


# --------------------------------------------------------------------------- Donor handle


class Donor:
    """Lazy, digest-pinned, memory-budgeted handle to a pretrained donor checkpoint.

    Obtain instances via :func:`arah.donor.open`. Use as a context manager or call
    :meth:`close` when finished to release open file descriptors promptly.
    """

    def __init__(
        self,
        *,
        digest: str | None,
        pinned: bool,
        fmt: DonorFormat,
        loader: str,
        files: tuple[_FileEntry, ...],
        tensors: dict[str, TensorInfo],
        roots: dict[str, RootSummary],
        root: str | None,
        budget_bytes: int,
        exposure: DonorExposure,
        unaccounted: tuple[str, ...],
        opaque: tuple[str, ...],
        fds: list[int],
        digest_mode: DigestMode = "eager",
        hash_workers: int = 4,
        _state: _SharedHandleState | None = None,
        _layouts: tuple[LayoutSpec, ...] = (),
        _logical_map: dict[str, tuple[str, Region]] | None = None,
        _logical_infos: dict[str, TensorInfo] | None = None,
    ) -> None:
        self._format: DonorFormat = fmt
        self._loader = loader
        self._file_entries = files
        self._files = tuple(f.path for f in files)
        self._tensors = tensors
        self._physical_names = tuple(sorted(tensors))
        self._layouts: tuple[LayoutSpec, ...] = _layouts
        self._logical_map: dict[str, tuple[str, Region]] = (
            {} if _logical_map is None else _logical_map
        )
        self._logical_infos: dict[str, TensorInfo] = (
            {} if _logical_infos is None else _logical_infos
        )
        self._sorted_names = tuple(sorted((*self._physical_names, *self._logical_map)))
        self._tensors_proxy: MappingProxyType[str, TensorInfo] = MappingProxyType(
            {
                n: self._tensors[n] if n in self._tensors else self._logical_infos[n]
                for n in self._sorted_names
            }
        )
        self._roots = roots
        self._root = root
        self._exposure = exposure
        self._unaccounted = unaccounted
        self._opaque = opaque
        self._total_params = sum(math.prod(t.shape) for t in tensors.values())
        self._total_nbytes = sum(t.nbytes for t in tensors.values())
        state = (
            _SharedHandleState(
                fds,
                budget_bytes,
                pinned=pinned,
                shard_digests=[f.sha256 for f in files],
                computed_digest=digest,
                digest_mode=digest_mode,
                hash_workers=hash_workers,
            )
            if _state is None
            else _state
        )
        self._state = state
        self._ledger = state.ledger
        self._fds = state.fds
        self._lock = state.lock

    @property
    def _closed(self) -> bool:
        return self._state.closed

    @property
    def layouts(self) -> tuple[LayoutSpec, ...]:
        """Layout adapters attached to this donor handle in registration order."""
        return self._layouts

    @property
    def digest_complete(self) -> bool:
        """Whether every backing shard has been hashed and the full donor digest is ready."""
        with self._lock:
            return self._state.computed_digest is not None

    @property
    def hashed_shards(self) -> tuple[int, ...]:
        """Sorted indices of shards whose SHA-256 digests have been computed so far."""
        with self._lock:
            return tuple(
                idx for idx, val in enumerate(self._state.shard_digests) if val is not None
            )

    def finalize_digest(self) -> str:
        """Hash any remaining unhashed shards (in parallel when configured) and return
        the exact canonical donor digest.

        Verifies all already-hashed shards remain unchanged on disk.
        """
        with self._lock:
            self._check_open()
            unhashed_indices = [
                idx for idx, val in enumerate(self._state.shard_digests) if val is None
            ]
            for idx, val in enumerate(self._state.shard_digests):
                if val is not None:
                    entry = self._file_entries[idx]
                    _verify_unchanged(
                        entry.path, entry.fd, entry.stat_sig, stat_path=entry.stat_path
                    )
            if unhashed_indices:
                specs = [
                    (
                        self._file_entries[i].path,
                        self._file_entries[i].fd,
                        self._file_entries[i].size,
                        self._file_entries[i].stat_sig,
                        self._file_entries[i].stat_path,
                    )
                    for i in unhashed_indices
                ]
                hashed = _hash_fd_batch(specs, hash_workers=self._state.hash_workers)
                for i, (shash, _head) in zip(unhashed_indices, hashed, strict=True):
                    self._state.shard_digests[i] = shash
            if self._state.computed_digest is None:
                self._state.computed_digest = _combine_digests(
                    [d for d in self._state.shard_digests if d is not None]
                )
            return self._state.computed_digest

    @property
    def digest(self) -> str:
        """Content sha256 digest of the donor (combined deterministically over shards).

        When opened with ``digest_mode="on_access"``, accessing :attr:`digest` before all
        shards have been hashed triggers :meth:`finalize_digest` so the returned digest is
        always exact and bit-identical to ``digest_mode="eager"``. Check
        :attr:`digest_complete` first if you want to avoid triggering deferred hashing.
        """
        with self._lock:
            if self._state.computed_digest is not None:
                return self._state.computed_digest
        return self.finalize_digest()

    @property
    def pinned(self) -> bool:
        """Whether the caller verified this donor against an explicit ``digest=``."""
        return self._state.pinned

    @property
    def format(self) -> DonorFormat:
        """Detected checkpoint format: ``'safetensors'``, ``'pickle_zip'``, or ``'torchscript'``."""
        return self._format

    @property
    def loader(self) -> str:
        """Loader that read the donor (``'safetensors'``, ``'torch_zip'``, or ``'torchscript'``)."""
        return self._loader

    @property
    def files(self) -> tuple[Path, ...]:
        """Absolute paths of the donor file(s) in deterministic order."""
        return self._files

    @property
    def exposure(self) -> DonorExposure:
        """Declared training-data exposure metadata."""
        return self._exposure

    @property
    def unaccounted(self) -> tuple[str, ...]:
        """Archive storages or ``torch.*`` opaque objects not covered by described tensors."""
        return self._unaccounted

    @property
    def opaque(self) -> tuple[str, ...]:
        """Unresolved class or function names encountered in torch zip pickles."""
        return self._opaque

    @property
    def root(self) -> str | None:
        """Subtree root prefix this handle is scoped to, or ``None`` if unscoped."""
        return self._root

    @property
    def budget_bytes(self) -> int:
        """Maximum resident bytes allowed across all live views and materializations."""
        return self._ledger.budget

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        comp = self._state.computed_digest
        if comp is not None:
            dig_repr = repr(comp[:12])
        else:
            n_hashed = sum(1 for d in self._state.shard_digests if d is not None)
            dig_repr = repr(f"pending:{n_hashed}/{len(self._state.shard_digests)}")
        return (
            f"Donor(format={self._format!r}, digest={dig_repr}, "
            f"pinned={self._state.pinned}, tensors={len(self._tensors)}, {state})"
        )

    def _check_open(self) -> None:
        if self._closed:
            raise DonorError(
                "donor handle is closed",
                code="donor.closed",
                hint="open a new Donor handle with arah.donor.open(...)",
            )

    def _check_file(self, file_idx: int, *, ensure_hashed: bool = False) -> _FileEntry:
        with self._lock:
            self._check_open()
            entry = self._file_entries[file_idx]
            _verify_unchanged(entry.path, entry.fd, entry.stat_sig, stat_path=entry.stat_path)
            if ensure_hashed and self._state.shard_digests[file_idx] is None:
                shash, _ = _hash_fd(
                    entry.fd,
                    entry.size,
                    entry.path,
                    entry.stat_sig,
                    stat_path=entry.stat_path,
                )
                self._state.shard_digests[file_idx] = shash
                if all(d is not None for d in self._state.shard_digests):
                    self._state.computed_digest = _combine_digests(
                        [d for d in self._state.shard_digests if d is not None]
                    )
            return entry

    def pin(self) -> str:
        """Return the digest string to paste into ``arah.donor.open(..., digest=...)``."""
        self._check_open()
        return self.finalize_digest()

    def pin_in_place(self, digest: str | None = None) -> str:
        """Verify all backing files remain unchanged and mark this handle pinned in place.

        Avoids re-opening and double-hashing large checkpoints when pinning after inspection.
        If ``digest`` is provided, checks it against :attr:`digest` (raising
        :class:`~arah.errors.DonorDigestError` on mismatch). Returns :attr:`digest`.
        """
        with self._lock:
            self._check_open()
            computed = self.finalize_digest()
            if digest is not None:
                _check_digest(computed, digest)
            self._state.pinned = True
            return computed

    @property
    def tensors(self) -> MappingProxyType[str, TensorInfo]:
        """Read-only mapping from exposed tensor name to :class:`TensorInfo`."""
        self._check_open()
        return self._tensors_proxy

    def resident_bytes(self) -> int:
        """Current live bytes charged to this handle's resident budget."""
        return self._ledger.live

    def names(self, pattern: str | None = None) -> tuple[str, ...]:
        """Sorted exposed tensor names, optionally filtered by a case-sensitive glob pattern."""
        self._check_open()
        if pattern is None:
            return self._sorted_names
        if type(pattern) is not str:
            raise DonorError(
                f"names(pattern=...) expects str or None, got {type(pattern).__name__}",
                code="donor.invalid",
            )
        return tuple(n for n in self._sorted_names if fnmatch.fnmatchcase(n, pattern))

    def keys(self, pattern: str | None = None) -> tuple[str, ...]:
        """Alias for :meth:`names`."""
        return self.names(pattern)

    def _not_found(self, name: str) -> DonorError:
        close = difflib.get_close_matches(name, self._sorted_names, n=5, cutoff=0.4)
        hint = f"did you mean one of {close}?" if close else "call donor.names() to list names"
        return DonorError(
            f"tensor {name!r} not found in donor",
            code="donor.not_found",
            path=name,
            hint=hint,
        )

    def _resolve_name(self, name: str) -> tuple[str, Region | None]:
        """Resolve a physical or logical tensor name to ``(physical_name, base_region)``."""
        self._check_open()
        if type(name) is not str:
            raise DonorError(
                f"tensor name must be str, got {type(name).__name__}",
                code="donor.invalid",
            )
        if name in self._tensors:
            return name, None
        mapped = self._logical_map.get(name)
        if mapped is not None:
            return mapped
        raise self._not_found(name)

    def info(self, name: str) -> TensorInfo:
        """Return the :class:`TensorInfo` descriptor for ``name`` without reading tensor bytes."""
        self._check_open()
        if type(name) is not str:
            raise DonorError(
                f"tensor name must be str, got {type(name).__name__}",
                code="donor.invalid",
            )
        info = self._tensors.get(name)
        if info is None:
            info = self._logical_infos.get(name)
        if info is None:
            raise self._not_found(name)
        return info

    def with_layout(self, *specs: LayoutSpec | str) -> Donor:
        """Return a layout-wrapped :class:`Donor` view exposing logical names from ``specs``.

        Each entry in ``specs`` may be a :class:`~arah.donor.layout.LayoutSpec` instance or the
        name of a layout registered via :func:`~arah.donor.layout.register_layout`. Chaining
        ``d.with_layout(s1).with_layout(s2)`` accumulates all specs cleanly.

        The returned view shares the exact same underlying open file descriptors, resident
        memory ledger, lock, and open/closed lifecycle with ``self`` (zero files are re-opened
        and zero fds are duplicated); closing either handle closes the shared underlying handle.

        Raises :class:`~arah.errors.DonorError` (code ``donor.layout``) on shape mismatches,
        physical-vs-logical name collisions, ambiguous duplicate logical names across specs, or
        invalid layout objects.
        """
        self._check_open()
        resolved_specs: list[LayoutSpec] = []
        for s in specs:
            if type(s) is str:
                resolved_specs.append(get_layout(s))
            elif _is_layout_spec(s):
                resolved_specs.append(s)
            else:
                raise DonorError(
                    f"with_layout() expects LayoutSpec or registered layout name, "
                    f"got {type(s).__name__}",
                    code="donor.layout",
                )

        combined_specs = self._layouts + tuple(resolved_specs)
        logical_map: dict[str, tuple[str, Region]] = {}
        logical_infos: dict[str, TensorInfo] = {}
        infos_view: Mapping[str, TensorInfo] = MappingProxyType(self._tensors)

        for spec in combined_specs:
            for phys_name in self._physical_names:
                phys_info = self._tensors[phys_name]
                try:
                    exposed = spec.logical_names(phys_name, phys_info)
                except ArahError:
                    raise
                except Exception as exc:
                    raise DonorError(
                        f"LayoutSpec.logical_names({phys_name!r}) raised "
                        f"{type(exc).__name__}: {exc}",
                        code="donor.layout",
                        path=phys_name,
                    ) from exc
                if not isinstance(exposed, tuple) or any(
                    type(x) is not str or not x for x in exposed
                ):
                    raise DonorError(
                        f"LayoutSpec.logical_names({phys_name!r}) must return a tuple of "
                        f"non-empty strings, got {exposed!r}",
                        code="donor.layout",
                        path=phys_name,
                    )
                for log_name in exposed:
                    if log_name in self._tensors:
                        raise DonorError(
                            f"logical name {log_name!r} collides with physical tensor {log_name!r}",
                            code="donor.layout",
                            path=log_name,
                        )
                    if log_name in logical_map:
                        raise DonorError(
                            f"ambiguous duplicate logical name {log_name!r} across layouts",
                            code="donor.layout",
                            path=log_name,
                        )
                    try:
                        mapped = spec.region_of(log_name, infos_view)
                    except ArahError:
                        raise
                    except Exception as exc:
                        raise DonorError(
                            f"LayoutSpec.region_of({log_name!r}) raised "
                            f"{type(exc).__name__}: {exc}",
                            code="donor.layout",
                            path=log_name,
                        ) from exc
                    if (
                        mapped is None
                        or not isinstance(mapped, tuple)
                        or len(mapped) != 2
                        or type(mapped[0]) is not str
                        or not isinstance(mapped[1], Region)
                    ):
                        raise DonorError(
                            f"LayoutSpec.region_of({log_name!r}) returned invalid mapping "
                            f"{mapped!r}; expected (physical_name, Region)",
                            code="donor.layout",
                            path=log_name,
                        )
                    mapped_phys, reg = mapped
                    if mapped_phys != phys_name:
                        raise DonorError(
                            f"LayoutSpec.region_of({log_name!r}) mapped to {mapped_phys!r}, "
                            f"expected {phys_name!r}",
                            code="donor.layout",
                            path=log_name,
                        )
                    try:
                        reg.shape(phys_info.shape)
                    except RegionError as exc:
                        raise DonorError(
                            f"layout region for {log_name!r} is invalid for {phys_name!r} "
                            f"(shape {phys_info.shape}): {exc}",
                            code="donor.layout",
                            path=log_name,
                        ) from None
                    logical_map[log_name] = (mapped_phys, reg)
                    logical_infos[log_name] = _derive_logical_info(log_name, phys_info, reg)

        return Donor(
            digest=self._state.computed_digest,
            pinned=self._state.pinned,
            fmt=self._format,
            loader=self._loader,
            files=self._file_entries,
            tensors=self._tensors,
            roots=self._roots,
            root=self._root,
            budget_bytes=self._ledger.budget,
            exposure=self._exposure,
            unaccounted=self._unaccounted,
            opaque=self._opaque,
            fds=self._fds,
            digest_mode=self._state.digest_mode,
            hash_workers=self._state.hash_workers,
            _state=self._state,
            _layouts=combined_specs,
            _logical_map=logical_map,
            _logical_infos=logical_infos,
        )

    def roots(self) -> dict[str, RootSummary]:
        """Top-level subtrees of the archive with tensor, parameter, and byte counts.

        Always reports all top-level subtrees even when the handle was opened with ``root=...``.
        """
        self._check_open()
        return dict(self._roots)

    def _resolve_region(self, region: object, shape: tuple[int, ...]) -> Region:
        if isinstance(region, Region):
            region.shape(shape)
            return region
        return Region.parse(region, shape)

    def _resolve_physical_target(
        self, name: str, region: object
    ) -> tuple[str, TensorInfo, Region | None]:
        phys_name, base_reg = self._resolve_name(name)
        phys_info = self._tensors[phys_name]
        if base_reg is None:
            eff_reg = None if region is None else self._resolve_region(region, phys_info.shape)
        elif region is None:
            eff_reg = base_reg
        else:
            logical_shape = base_reg.shape(phys_info.shape)
            user_reg = self._resolve_region(region, logical_shape)
            eff_reg = compose_regions(base_reg, user_reg, phys_info.shape)
        return phys_name, phys_info, eff_reg

    def _view_impl(
        self, name: str, region: object = None, *, cap: int | None = None
    ) -> torch.Tensor:
        with self._lock:
            _phys_name, info, eff_reg = self._resolve_physical_target(name, region)
            entry = self._check_file(info.file, ensure_hashed=True)
            itemsize = info.dtype.itemsize

            if eff_reg is None:
                sub_offset = info.offset
                sub_shape = info.shape
                sub_stride = info.stride
                sub_extent = info.extent_bytes
                fancy_reg: Region | None = None
            else:
                out_shape = eff_reg.shape(info.shape)
                if any(d == 0 for d in out_shape):
                    self._ledger.reserve(0, cap=cap, name=name)
                    return torch.empty(out_shape, dtype=info.dtype, device="cpu")
                slices = [_axis_as_slice(ax) for ax in eff_reg.axes]
                if all(sl is not None for sl in slices):
                    concrete_slices = [sl for sl in slices if sl is not None]
                    elem_off = sum(
                        sl.start * st for sl, st in zip(concrete_slices, info.stride, strict=True)
                    )
                    sub_offset = info.offset + elem_off * itemsize
                    sub_shape = tuple(sl.count for sl in concrete_slices)
                    sub_stride = tuple(
                        st * sl.step for st, sl in zip(info.stride, concrete_slices, strict=True)
                    )
                    sub_extent = _extent_from_shape_stride(sub_shape, sub_stride, itemsize)
                    fancy_reg = None
                else:
                    fancy_reg = eff_reg
                    sub_offset = 0
                    sub_shape = out_shape
                    sub_stride = ()
                    sub_extent = 0

            if fancy_reg is not None:
                return self._extract_region_owned(
                    name=name,
                    info=info,
                    entry=entry,
                    reg=fancy_reg,
                    cap=cap,
                )

            if sub_extent == 0:
                self._ledger.reserve(0, cap=cap, name=name)
                base_empty = torch.empty(0, dtype=info.dtype, device="cpu")
                return torch.as_strided(base_empty, sub_shape, sub_stride, 0)

            if sub_offset + sub_extent > entry.size:
                raise DonorError(
                    f"tensor {name!r} extent [{sub_offset}, {sub_offset + sub_extent}) "
                    f"exceeds file size {entry.size}",
                    code="donor.invalid",
                    path=name,
                )

            self._ledger.reserve(sub_extent, cap=cap, name=name)
            try:
                mm, delta = _mmap_slice(entry.fd, sub_offset, sub_extent, entry.path)
                try:
                    t = _tensor_from_mmap(mm, delta, sub_extent, info.dtype, sub_shape, sub_stride)
                except BaseException:
                    mm.close()
                    raise
                fin = weakref.finalize(mm, self._ledger.release, sub_extent)
                fin.atexit = False
                # Drop our local reference to mm: PyTorch's StorageImpl now owns mm and keeps
                # the mapping alive until the last tensor/subview sharing it is GC'd.
                del mm
                return t
            except BaseException:
                self._ledger.release(sub_extent)
                raise

    def _extract_region_owned(
        self,
        *,
        name: str,
        info: TensorInfo,
        entry: _FileEntry,
        reg: Region | None,
        cap: int | None = None,
    ) -> torch.Tensor:
        """Extract an owned contiguous CPU copy of ``info`` (or ``reg``), charged to ledger."""
        itemsize = info.dtype.itemsize
        if reg is None:
            out_shape = info.shape
            out_bytes = info.nbytes
            bbox_offset = info.offset
            bbox_shape = info.shape
            bbox_extent = info.extent_bytes
            rel_reg: Region | None = None
        else:
            out_shape = reg.shape(info.shape)
            out_bytes = math.prod(out_shape) * itemsize
            if out_bytes == 0:
                self._ledger.reserve(0, cap=cap, name=name)
                return torch.empty(out_shape, dtype=info.dtype, device="cpu")
            los: list[int] = []
            bbox_dims: list[int] = []
            rel_axes: list[Axis] = []
            for ax in reg.axes:
                if isinstance(ax, Slice):
                    lo = ax.start
                    hi = ax.last
                    rel_axes.append(Slice(0, hi - lo + 1, ax.step))
                else:
                    lo = ax.values[0]
                    hi = ax.values[-1]
                    rel_axes.append(Index(tuple(v - lo for v in ax.values)))
                los.append(lo)
                bbox_dims.append(hi - lo + 1)
            elem_off = sum(lo * st for lo, st in zip(los, info.stride, strict=True))
            bbox_offset = info.offset + elem_off * itemsize
            bbox_shape = tuple(bbox_dims)
            bbox_extent = _extent_from_shape_stride(bbox_shape, info.stride, itemsize)
            rel_reg = Region(tuple(rel_axes))

        if out_bytes == 0:
            self._ledger.reserve(0, cap=cap, name=name)
            return torch.empty(out_shape, dtype=info.dtype, device="cpu")

        if bbox_offset + bbox_extent > entry.size:
            raise DonorError(
                f"tensor {name!r} extent [{bbox_offset}, {bbox_offset + bbox_extent}) "
                f"exceeds file size {entry.size}",
                code="donor.invalid",
                path=name,
            )

        self._ledger.reserve(out_bytes, cap=cap, name=name)
        try:
            mm, delta = _mmap_slice(entry.fd, bbox_offset, bbox_extent, entry.path)
            v: torch.Tensor | None = None
            selected: torch.Tensor | None = None
            try:
                v = _tensor_from_mmap(mm, delta, bbox_extent, info.dtype, bbox_shape, info.stride)
                if rel_reg is not None:
                    selected = v[rel_reg.apply(v)]
                    if _shares_storage(selected, v):
                        out = selected.clone(memory_format=torch.contiguous_format)
                    else:
                        out = selected.contiguous()
                else:
                    out = v.clone(memory_format=torch.contiguous_format)
            finally:
                # Release all views referencing mm before closing mm.
                del selected
                del v
                mm.close()
            fin = weakref.finalize(out.untyped_storage(), self._ledger.release, out_bytes)
            fin.atexit = False
            return out
        except BaseException:
            self._ledger.release(out_bytes)
            raise

    def view(self, name: str, region: object = None) -> torch.Tensor:
        """Return a read-only ``MAP_PRIVATE`` mmap-backed CPU view of ``name`` (or its ``region``).

        Pure-slice and evenly-spaced index regions are zero-copy read-only views over the
        tight byte extent of the region; non-uniform fancy-index regions return an owned
        selection. Charged to the resident budget before mapping and released automatically
        when the returned tensor (and any subviews of it) are garbage-collected.
        """
        return self._view_impl(name, region)

    def materialize(self, name: str, region: object = None) -> torch.Tensor:
        """Return an owned contiguous CPU copy of ``name`` (or its ``region``).

        Charged to the resident budget before allocating and released automatically when
        the returned tensor (and any subviews of it) are garbage-collected.
        """
        with self._lock:
            _phys_name, info, eff_reg = self._resolve_physical_target(name, region)
            entry = self._check_file(info.file, ensure_hashed=True)
            return self._extract_region_owned(name=name, info=info, entry=entry, reg=eff_reg)

    def iter_tensors(
        self,
        names: Iterable[str] | None = None,
        *,
        max_bytes: int | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield ``(name, view)`` one tensor at a time, enforcing the resident budget.

        If ``max_bytes`` is given, the effective cap for each yielded tensor is
        ``min(self.budget_bytes, max_bytes)``. The generator drops its own reference to
        each yielded tensor before fetching the next one.
        """
        self._check_open()
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise DonorError(
                f"max_bytes must be a non-negative int or None, got {max_bytes!r}",
                code="donor.invalid",
            )
        if names is None:
            target_names: list[str] = list(self._sorted_names)
        elif isinstance(names, (str, bytes, bytearray)):
            raise DonorError(
                "iter_tensors(names=...) expects an iterable of tensor names, "
                f"not {type(names).__name__}",
                code="donor.invalid",
            )
        else:
            try:
                it = iter(names)
            except TypeError:
                raise DonorError(
                    "iter_tensors(names=...) expects an iterable of tensor names, "
                    f"got {type(names).__name__}",
                    code="donor.invalid",
                ) from None
            target_names = list(it)
            for n in target_names:
                self.info(n)

        def _gen() -> Iterator[tuple[str, torch.Tensor]]:
            for n in target_names:
                # Yield directly without binding a local variable in the generator frame so
                # dropping the caller's reference frees the view immediately while suspended.
                yield n, self._view_impl(n, cap=max_bytes)

        return _gen()

    def _stream_tensor_digest(self, name: str) -> str:
        info = self.info(name)
        if info.extent_bytes == 0:
            with self._lock:
                self._check_file(info.file, ensure_hashed=True)
            return _digest_tensor_with_raw_dtype(
                torch.empty(info.shape, dtype=info.dtype, device="cpu"),
                info.raw_dtype,
                info.raw_shape,
            )
        v = self.view(name)
        try:
            return _digest_tensor_with_raw_dtype(v, info.raw_dtype, info.raw_shape)
        finally:
            del v

    def _tensors_bytes_equal(self, a: str, b: str) -> bool:
        info_a = self.info(a)
        info_b = self.info(b)
        if (
            info_a.shape != info_b.shape
            or info_a.dtype != info_b.dtype
            or info_a.raw_dtype != info_b.raw_dtype
            or info_a.raw_shape != info_b.raw_shape
        ):
            return False
        if info_a.nbytes == 0:
            with self._lock:
                self._check_file(info_a.file, ensure_hashed=True)
                self._check_file(info_b.file, ensure_hashed=True)
            return True

        avail = self._ledger.budget - self._ledger.live
        if info_a.extent_bytes + info_b.extent_bytes <= avail:
            va = self.view(a)
            try:
                vb = self.view(b)
                try:
                    for ca, cb in itertools.zip_longest(
                        tensor_id.byte_chunks(va), tensor_id.byte_chunks(vb)
                    ):
                        if ca is None or cb is None or ca != cb:
                            return False
                    return True
                finally:
                    del vb
            finally:
                del va

        # Both fit individually under budget, or are contiguous: compare in bounded chunks
        # directly from the held fds without holding both full views simultaneously.
        if _is_c_contiguous(info_a.shape, info_a.stride) and _is_c_contiguous(
            info_b.shape, info_b.stride
        ):
            pos = 0
            total = info_a.nbytes
            while pos < total:
                remaining = total - pos
                avail = self._ledger.budget - self._ledger.live
                take = min(remaining, tensor_id.CHUNK_BYTES, avail // 2)
                if take < 1:
                    # Need at least 2 bytes (1 per side) to compare under budget; let the
                    # ledger raise ResidentBudgetError if budget_bytes / available < 2.
                    self._ledger.reserve(2, name=b)
                    take = 1
                    reserved = 2
                else:
                    reserved = 2 * take
                    self._ledger.reserve(reserved, name=b)
                ca = b""
                cb = b""
                try:
                    with self._lock:
                        ea = self._check_file(info_a.file, ensure_hashed=True)
                        eb = (
                            ea
                            if info_b.file == info_a.file
                            else self._check_file(info_b.file, ensure_hashed=True)
                        )
                        ca = pread_exact(ea.fd, take, info_a.offset + pos, f"tensor {a!r}")
                        cb = pread_exact(eb.fd, take, info_b.offset + pos, f"tensor {b!r}")
                    if ca != cb:
                        return False
                finally:
                    ca = b""
                    cb = b""
                    self._ledger.release(reserved)
                pos += take
            return True

        # Non-contiguous and cannot hold both simultaneously: let view raise ResidentBudgetError.
        va = self.view(a)
        try:
            vb = self.view(b)
            try:
                for ca, cb in itertools.zip_longest(
                    tensor_id.byte_chunks(va), tensor_id.byte_chunks(vb)
                ):
                    if ca is None or cb is None or ca != cb:
                        return False
                return True
            finally:
                del vb
        finally:
            del va

    def aliases(self) -> AliasReport:
        """Detect shared-storage and equal-content tensor aliases without double-counting.

        1. ``shared_storage`` groups are detected purely from descriptor metadata
           ``(file, storage_key, offset, stride, shape, dtype)`` with zero tensor I/O.
        2. ``equal_content`` groups are detected across one canonical representative per
           shared-storage class by grouping on ``(shape, dtype)``, streaming
           :func:`arah.tensor_id.digest` one tensor at a time under ``budget_bytes``, and
           confirming equality with a streaming byte comparison
           (:func:`arah.tensor_id.byte_chunks`). Tensor names are never inspected for patterns.
        """
        self._check_open()
        # Phase 1: shared-storage groups (metadata only).
        storage_buckets: dict[
            tuple[
                int,
                str,
                int,
                tuple[int, ...],
                tuple[int, ...],
                torch.dtype,
                str,
                tuple[int, ...] | None,
            ],
            list[str],
        ] = {}
        for name in self._physical_names:
            info = self._tensors[name]
            key = (
                info.file,
                info.storage_key,
                info.offset,
                info.stride,
                info.shape,
                info.dtype,
                info.raw_dtype,
                info.raw_shape,
            )
            storage_buckets.setdefault(key, []).append(name)

        groups: list[AliasGroup] = []
        representatives: list[str] = []
        for members_list in storage_buckets.values():
            members = tuple(members_list)  # already sorted because we iterated _sorted_names
            representatives.append(members[0])
            if len(members) >= 2:
                info = self._tensors[members[0]]
                numel = math.prod(info.shape)
                groups.append(
                    AliasGroup(
                        canonical=members[0],
                        members=members,
                        kind="shared_storage",
                        params_saved=(len(members) - 1) * numel,
                    )
                )

        # Phase 2: equal-content groups over unique storage representatives only
        # (so members already deduplicated by shared_storage are never double-counted).
        shape_buckets: dict[
            tuple[tuple[int, ...], torch.dtype, str, tuple[int, ...] | None], list[str]
        ] = {}
        for rep in sorted(representatives):
            info = self._tensors[rep]
            shape_buckets.setdefault(
                (info.shape, info.dtype, info.raw_dtype, info.raw_shape), []
            ).append(rep)

        for (shape, _dtype, _raw_dtype, _raw_shape), reps in shape_buckets.items():
            if len(reps) < 2:
                continue
            by_digest: dict[str, list[str]] = {}
            for rep in reps:
                d = self._stream_tensor_digest(rep)
                by_digest.setdefault(d, []).append(rep)
            numel = math.prod(shape)
            for candidates in by_digest.values():
                if len(candidates) < 2:
                    continue
                # Confirm byte-for-byte equality via streaming chunks (collision-safe).
                clusters: list[list[str]] = []
                for cand in candidates:
                    placed = False
                    for cluster in clusters:
                        if self._tensors_bytes_equal(cluster[0], cand):
                            cluster.append(cand)
                            placed = True
                            break
                    if not placed:
                        clusters.append([cand])
                for cluster in clusters:
                    if len(cluster) >= 2:
                        members = tuple(sorted(cluster))
                        groups.append(
                            AliasGroup(
                                canonical=members[0],
                                members=members,
                                kind="equal_content",
                                params_saved=(len(members) - 1) * numel,
                            )
                        )

        groups.sort(key=lambda g: (g.canonical, g.kind, g.members))
        total = sum(g.params_saved for g in groups)
        return AliasReport(groups=tuple(groups), total_params_saved=total)

    def manifest(self) -> dict[str, Any]:
        """Return a bounded, canonical-JSON-compatible summary dict (no per-element data)."""
        self._check_open()
        computed = self.finalize_digest()
        shard_digests = list(self._state.shard_digests)
        return {
            "format": self._format,
            "loader": self._loader,
            "digest": computed,
            "pinned": self._state.pinned,
            "root": self._root,
            "files": [
                {"name": f.path.name, "size": f.size, "sha256": shard_digests[idx]}
                for idx, f in enumerate(self._file_entries)
            ],
            "exposure": self._exposure.to_json(),
            "roots": {
                k: {"tensors": v.tensors, "params": v.params, "nbytes": v.nbytes}
                for k, v in self._roots.items()
            },
            "tensors": len(self._tensors),
            "params": self._total_params,
            "nbytes": self._total_nbytes,
            "unaccounted": list(self._unaccounted),
            "opaque": list(self._opaque),
        }

    def _tied_partners_of(self, physical: str) -> tuple[str, ...]:
        """Return sorted physical tensors tied to ``physical`` (shared storage or equal content).

        Only hashes/compares other tensors that share ``(shape, dtype)`` with ``physical``,
        doing zero tensor I/O when no other storage class has matching ``(shape, dtype)``.
        """
        self._check_open()
        target_info = self._tensors[physical]
        target_key = (
            target_info.file,
            target_info.storage_key,
            target_info.offset,
            target_info.stride,
            target_info.shape,
            target_info.dtype,
            target_info.raw_dtype,
            target_info.raw_shape,
        )
        partners: set[str] = set()
        other_buckets: dict[
            tuple[
                int,
                str,
                int,
                tuple[int, ...],
                tuple[int, ...],
                torch.dtype,
                str,
                tuple[int, ...] | None,
            ],
            list[str],
        ] = {}
        for name in self._physical_names:
            if name == physical:
                continue
            info = self._tensors[name]
            key = (
                info.file,
                info.storage_key,
                info.offset,
                info.stride,
                info.shape,
                info.dtype,
                info.raw_dtype,
                info.raw_shape,
            )
            if key == target_key:
                partners.add(name)
            elif (
                info.shape == target_info.shape
                and info.dtype == target_info.dtype
                and info.raw_dtype == target_info.raw_dtype
                and info.raw_shape == target_info.raw_shape
            ):
                other_buckets.setdefault(key, []).append(name)

        if other_buckets:
            target_digest = self._stream_tensor_digest(physical)
            for members in other_buckets.values():
                rep = members[0]
                if self._stream_tensor_digest(rep) == target_digest and self._tensors_bytes_equal(
                    physical, rep
                ):
                    partners.update(members)

        return tuple(sorted(partners))

    def close(self) -> None:
        """Close all held file descriptors. Idempotent; further reads raise ``donor.closed``."""
        self._state.close()

    def __enter__(self) -> Donor:
        self._check_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


# --------------------------------------------------------------------------- open()


def _check_digest(computed: str, expected: str | None) -> bool:
    if expected is None:
        return False
    if type(expected) is not str:
        raise DonorError(
            f"digest must be a 64-char hex sha256 string or None, got {type(expected).__name__}",
            code="donor.invalid",
        )
    if not hmac.compare_digest(computed, expected):
        raise DonorDigestError(
            f"donor digest mismatch: expected {expected!r}, got {computed!r}",
            code="donor.digest",
            hint=f"verify the donor file(s) or pin to digest={computed!r}",
        )
    return True


def _merge_safetensors_shards(
    entries: Sequence[_FileEntry],
    *,
    budget: WalkBudget | None,
    weight_map: Mapping[str, str] | None = None,
) -> dict[str, TensorInfo]:
    """Parse each safetensors shard header and merge into a single namespace."""
    all_tensors: dict[str, TensorInfo] = {}
    shard_by_name: dict[str, str] = {}
    for file_idx, entry in enumerate(entries):
        shard_tensors = read_safetensors_header(entry.fd, file=file_idx, budget=budget)
        _verify_unchanged(entry.path, entry.fd, entry.stat_sig, stat_path=entry.stat_path)
        for name, info in shard_tensors.items():
            if name in all_tensors:
                raise DonorError(
                    f"duplicate tensor {name!r} across shards {shard_by_name[name]!r} "
                    f"and {entry.path.name!r}",
                    code="donor.invalid",
                    path=name,
                )
            all_tensors[name] = info
            shard_by_name[name] = entry.path.name

    if weight_map is not None:
        for name, expected_shard in weight_map.items():
            actual = shard_by_name.get(name)
            if actual is None:
                raise DonorError(
                    f"index weight_map lists tensor {name!r} in {expected_shard!r}, "
                    "but the shard does not contain it",
                    code="donor.invalid",
                    path=name,
                )
            if actual != expected_shard:
                raise DonorError(
                    f"index weight_map maps {name!r} to {expected_shard!r}, "
                    f"but it was found in {actual!r}",
                    code="donor.invalid",
                    path=name,
                )
        extra = set(shard_by_name) - set(weight_map)
        if extra:
            sample = sorted(extra)[:5]
            raise DonorError(
                f"shard headers contain {len(extra)} tensor(s) absent from index weight_map "
                f"(first: {sample})",
                code="donor.invalid",
            )
    return all_tensors


def open(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    digest: str | None = None,
    budget_bytes: int,
    root: str | None = None,
    strip_prefix: str | None = None,
    exposure: DonorExposure = _DEFAULT_EXPOSURE,
    loader: DonorLoader = "auto",
    walk_budget: WalkBudget | None = None,
    cycles: Literal["opaque", "error"] | None = None,
    allow_symlink_within: str | os.PathLike[str] | None = None,
    digest_mode: DigestMode = "eager",
    hash_workers: int = 4,
) -> Donor:
    """Open a donor checkpoint lazily with digest verification and a resident-memory budget.

    ``path`` may be:

    * a single file (``.safetensors``, torch zip ``.pt``/``.pth``/``.ckpt``/``.bin``, or
      TorchScript archive),
    * a ``*.safetensors.index.json`` shard index (resolving plain shard filenames next to
      the index via a directory fd, refusing traversal and symlinks unless
      ``allow_symlink_within`` is given), or
    * an explicit non-empty sequence of safetensors shard paths (sorted deterministically).

    Optional ergonomics:

    * ``root`` scopes exposed tensors to a top-level or dotted subtree (e.g. ``"model.module"``).
    * ``strip_prefix`` strips a leading dotted prefix (e.g. ``"module."`` for DDP checkpoints).
    * ``cycles`` controls non-tensor metadata cycles in torch zip pickles (``"error"`` refuses
      all cycles; ``"opaque"`` records non-tensor metadata cycles in :attr:`Donor.opaque` while
      still strictly refusing tensor-metadata cycles; defaults to ``walk_budget.cycles``,
      which is ``"error"`` by default).
    * ``allow_symlink_within`` permits opening symlinks (such as Hugging Face Hub cache
      ``snapshots/<rev>/*.safetensors -> ../../blobs/<sha256>``) only when the resolved real
      path remains strictly inside the allowed directory.
    * ``digest_mode`` controls shard hashing: ``"eager"`` (default, sequential SHA-256 on
      open), ``"parallel"`` (multi-threaded shard SHA-256 using up to ``hash_workers``
      threads, producing a bit-identical digest), or ``"on_access"`` (validates headers,
      byte tiling, symlink containment, and file metadata immediately without reading full
      shard bodies upfront; hashes each shard on first tensor access and exposes
      :attr:`Donor.digest_complete`, :attr:`Donor.hashed_shards`, and
      :meth:`Donor.finalize_digest`; refuses ``digest=...`` to prevent silent unverified
      pinning).
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah donors require a little-endian host; this host is {sys.byteorder}-endian"
        )
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise DonorError(
            f"budget_bytes must be a non-negative int, got {budget_bytes!r}",
            code="donor.invalid",
        )
    if not isinstance(exposure, DonorExposure):
        raise DonorError(
            f"exposure must be a DonorExposure, got {type(exposure).__name__}",
            code="donor.exposure",
        )
    if type(loader) is not str or loader not in _LOADERS:
        raise DonorError(
            f"loader must be one of {sorted(_LOADERS)}, got {loader!r}",
            code="donor.invalid",
        )
    if type(digest_mode) is not str or digest_mode not in _DIGEST_MODES:
        raise DonorError(
            f"digest_mode must be one of {sorted(_DIGEST_MODES)}, got {digest_mode!r}",
            code="donor.invalid",
        )
    if type(hash_workers) is not int or hash_workers < 1:
        raise DonorError(
            f"hash_workers must be a positive int, got {hash_workers!r}",
            code="donor.invalid",
        )
    if walk_budget is not None and not isinstance(walk_budget, WalkBudget):
        raise DonorError(
            f"walk_budget must be a WalkBudget or None, got {type(walk_budget).__name__}",
            code="donor.invalid",
        )
    if cycles is not None and (type(cycles) is not str or cycles not in ("opaque", "error")):
        raise DonorError(
            f"cycles must be 'opaque', 'error', or None, got {cycles!r}",
            code="donor.invalid",
        )
    if root is not None:
        if type(root) is not str or "\x00" in root:
            raise DonorError(
                f"root must be str without NUL bytes or None, got {root!r}",
                code="donor.invalid",
            )
        if "." in root and any(not seg for seg in root.split(".")):
            raise DonorError(
                f"root must not have leading, trailing, or empty dot segments, got {root!r}",
                code="donor.invalid",
            )
    if strip_prefix is not None:
        if type(strip_prefix) is not str or not strip_prefix or "\x00" in strip_prefix:
            raise DonorError(
                f"strip_prefix must be a non-empty string without NUL bytes or None, "
                f"got {strip_prefix!r}",
                code="donor.invalid",
            )
        trimmed_prefix = strip_prefix[:-1] if strip_prefix.endswith(".") else strip_prefix
        if not trimmed_prefix or any(not seg for seg in trimmed_prefix.split(".")):
            raise DonorError(
                f"strip_prefix must contain at least one non-empty segment, got {strip_prefix!r}",
                code="donor.invalid",
            )
    if digest is not None and type(digest) is not str:
        raise DonorError(
            f"digest must be a 64-char hex sha256 string or None, got {type(digest).__name__}",
            code="donor.invalid",
        )
    if digest_mode == "on_access" and digest is not None:
        raise DonorError(
            "digest=... cannot be used with digest_mode='on_access' because full-file "
            "hashing is deferred; use digest_mode='eager' or 'parallel' to verify a "
            "pinned digest at open time, or call donor.pin_in_place(digest) after opening",
            code="donor.invalid",
        )
    allowed_symlink_root = _resolve_allowed_symlink_root(allow_symlink_within)

    def _finalize_namespace(
        all_tensors: Mapping[str, TensorInfo],
    ) -> tuple[dict[str, TensorInfo], dict[str, RootSummary]]:
        if root is not None:
            roots_map = _compute_roots(all_tensors, scoped_root=root)
            scoped = _scope_tensors(all_tensors, roots_map, root)
            final = _apply_strip_prefix(scoped, strip_prefix)
            return final, roots_map
        final = _apply_strip_prefix(all_tensors, strip_prefix)
        roots_map = _compute_roots(final)
        return final, roots_map

    def _build_shard_entries(
        specs: Sequence[tuple[Path, int, int, tuple[int, int, int, int, int], Path | None]],
    ) -> tuple[list[_FileEntry], str | None, bool]:
        entries_out: list[_FileEntry] = []
        if digest_mode == "on_access":
            for p, fd, size, sig, sp in specs:
                head = _peek_head(fd, size, p)
                if loader == "auto" and not _is_safetensors_head(head, size):
                    raise _sniff_unsafe(head, p)
                entries_out.append(
                    _FileEntry(
                        path=p,
                        fd=fd,
                        size=size,
                        stat_sig=sig,
                        sha256=None,
                        stat_path=sp,
                    )
                )
            return entries_out, None, False
        workers = hash_workers if digest_mode == "parallel" else 1
        hashed = _hash_fd_batch(specs, hash_workers=workers)
        for (p, fd, size, sig, sp), (shash, head) in zip(specs, hashed, strict=True):
            if loader == "auto" and not _is_safetensors_head(head, size):
                raise _sniff_unsafe(head, p)
            entries_out.append(
                _FileEntry(
                    path=p,
                    fd=fd,
                    size=size,
                    stat_sig=sig,
                    sha256=shash,
                    stat_path=sp,
                )
            )
        computed = _combine_digests([e.sha256 for e in entries_out if e.sha256 is not None])
        pinned_flag = _check_digest(computed, digest)
        return entries_out, computed, pinned_flag

    is_seq = isinstance(path, Sequence) and not isinstance(path, (str, bytes, bytearray))
    if is_seq:
        if len(path) == 0:
            raise DonorError("donor path sequence must not be empty", code="donor.invalid")
        raw_paths = [_to_abs_path(p) for p in path]
        if len(raw_paths) > 1 and loader in ("torch_zip", "torchscript"):
            raise DonorError(
                f"loader={loader!r} does not support multiple shard files",
                code="donor.invalid",
            )
    else:
        raw_paths = [_to_abs_path(path)]

    opened_fds: list[int] = []
    try:
        # Multi-shard explicit sequence -> safetensors only.
        if len(raw_paths) > 1:
            sorted_paths = sorted(raw_paths, key=lambda p: (p.name, str(p)))
            seen_inodes: set[tuple[int, int]] = set()
            shard_specs: list[
                tuple[Path, int, int, tuple[int, int, int, int, int], Path | None]
            ] = []
            for p in sorted_paths:
                fd, st, sp = _open_regular(p, allow_symlink_within=allowed_symlink_root)
                opened_fds.append(fd)
                key_ino = (st.st_dev, st.st_ino)
                if key_ino in seen_inodes:
                    raise DonorError(
                        f"duplicate shard file passed to open(): {p}",
                        code="donor.invalid",
                        path=str(p),
                    )
                seen_inodes.add(key_ino)
                sig = _stat_sig(st)
                shard_specs.append((p, fd, st.st_size, sig, sp))
            entries, computed, pinned = _build_shard_entries(shard_specs)
            all_tensors = _merge_safetensors_shards(entries, budget=walk_budget)
            scoped, roots_map = _finalize_namespace(all_tensors)
            return Donor(
                digest=computed,
                pinned=pinned,
                fmt="safetensors",
                loader="safetensors",
                files=tuple(entries),
                tensors=scoped,
                roots=roots_map,
                root=root,
                budget_bytes=budget_bytes,
                exposure=exposure,
                unaccounted=(),
                opaque=(),
                fds=opened_fds,
                digest_mode=digest_mode,
                hash_workers=hash_workers,
            )

        # Single path: could be a single checkpoint OR a *.safetensors.index.json file.
        single_path = raw_paths[0]
        fd0, st0, sp0 = _open_regular(single_path, allow_symlink_within=allowed_symlink_root)
        opened_fds.append(fd0)
        sig0 = _stat_sig(st0)

        # Check if this single path is a safetensors shard index JSON (only peek when .json
        # so non-index checkpoints read zero extra bytes beyond the hash pass + header parse).
        is_index = False
        if loader in ("auto", "safetensors") and single_path.suffix == ".json":
            peek0 = (
                pread_exact(fd0, min(st0.st_size, 64), 0, "the file start") if st0.st_size else b""
            )
            is_index = _looks_like_index_path(single_path, peek0)
        if is_index:
            shard_names, weight_map = _read_index_fd(
                fd0, single_path, st0.st_size, budget=walk_budget
            )
            _verify_unchanged(single_path, fd0, sig0, stat_path=sp0)
            # Done with index fd; close it now and open shard fds via parent dir_fd.
            opened_fds.pop()
            os.close(fd0)

            if allowed_symlink_root is not None:
                try:
                    real_parent = Path(os.path.realpath(single_path.parent, strict=True))
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOENT):
                        raise DonorError(
                            f"shard directory cannot be safely resolved: {single_path.parent}",
                            code="donor.unsafe_path",
                            path=str(single_path.parent),
                        ) from None
                    raise DonorError(
                        f"cannot resolve shard directory {single_path.parent}: {exc}",
                        code="donor.io",
                        path=str(single_path.parent),
                    ) from None
                if not real_parent.is_relative_to(allowed_symlink_root):
                    raise DonorError(
                        f"shard directory {single_path.parent} resolves outside "
                        f"allow_symlink_within={allowed_symlink_root}: {real_parent}",
                        code="donor.unsafe_path",
                        path=str(single_path.parent),
                        hint="shard directory must stay inside allow_symlink_within",
                    )
                dir_fd = _open_dir_anchored_under(
                    allowed_symlink_root, real_parent, single_path.parent
                )
            else:
                try:
                    dir_fd = os.open(single_path.parent, _DIR_FLAGS)
                except OSError as exc:
                    raise DonorError(
                        f"cannot open shard directory {single_path.parent}: {exc}",
                        code="donor.io",
                        path=str(single_path.parent),
                    ) from None
            shard_specs = []
            try:
                seen_inodes = set()
                for shard_name in shard_names:
                    shard_path = single_path.parent / shard_name
                    sfd, sst, ssp = _open_regular(
                        shard_path,
                        dir_fd=dir_fd,
                        rel_name=shard_name,
                        allow_symlink_within=allowed_symlink_root,
                    )
                    opened_fds.append(sfd)
                    key_ino = (sst.st_dev, sst.st_ino)
                    if key_ino in seen_inodes:
                        raise DonorError(
                            f"index references duplicate shard inode: {shard_name!r}",
                            code="donor.invalid",
                            path=str(shard_path),
                        )
                    seen_inodes.add(key_ino)
                    ssig = _stat_sig(sst)
                    shard_specs.append((shard_path, sfd, sst.st_size, ssig, ssp))
            finally:
                os.close(dir_fd)

            entries, computed, pinned = _build_shard_entries(shard_specs)
            all_tensors = _merge_safetensors_shards(
                entries, budget=walk_budget, weight_map=weight_map
            )
            scoped, roots_map = _finalize_namespace(all_tensors)
            return Donor(
                digest=computed,
                pinned=pinned,
                fmt="safetensors",
                loader="safetensors",
                files=tuple(entries),
                tensors=scoped,
                roots=roots_map,
                root=root,
                budget_bytes=budget_bytes,
                exposure=exposure,
                unaccounted=(),
                opaque=(),
                fds=opened_fds,
                digest_mode=digest_mode,
                hash_workers=hash_workers,
            )

        # Single non-index file: stream sha256 through held fd0, or peek head in on_access mode.
        if digest_mode == "on_access":
            file_hash: str | None = None
            head = _peek_head(fd0, st0.st_size, single_path)
            pinned = False
        else:
            file_hash, head = _hash_fd(fd0, st0.st_size, single_path, sig0, stat_path=sp0)
            pinned = _check_digest(file_hash, digest)
        entry0 = _FileEntry(
            path=single_path,
            fd=fd0,
            size=st0.st_size,
            stat_sig=sig0,
            sha256=file_hash,
            stat_path=sp0,
        )

        # Decide format from explicit loader or sniffed magic bytes.
        resolved: Literal["safetensors", "torch_zip", "torchscript"]
        if loader == "auto":
            if len(head) >= 4 and head[:4] == b"PK\x03\x04":
                resolved = "torch_zip"
            elif _is_safetensors_head(head, st0.st_size):
                resolved = "safetensors"
            else:
                raise _sniff_unsafe(head, single_path)
        else:
            resolved = loader

        if resolved == "safetensors":
            all_tensors = read_safetensors_header(fd0, file=0, budget=walk_budget)
            _verify_unchanged(single_path, fd0, sig0, stat_path=sp0)
            scoped, roots_map = _finalize_namespace(all_tensors)
            return Donor(
                digest=file_hash,
                pinned=pinned,
                fmt="safetensors",
                loader="safetensors",
                files=(entry0,),
                tensors=scoped,
                roots=roots_map,
                root=root,
                budget_bytes=budget_bytes,
                exposure=exposure,
                unaccounted=(),
                opaque=(),
                fds=opened_fds,
                digest_mode=digest_mode,
                hash_workers=hash_workers,
            )

        # Torch zip or TorchScript archive.
        base_budget = DEFAULT_BUDGET if walk_budget is None else walk_budget
        zb = base_budget if cycles is None else dataclasses.replace(base_budget, cycles=cycles)
        arch = read_torch_zip(fd0, file=0, budget=zb)
        _verify_unchanged(single_path, fd0, sig0, stat_path=sp0)
        if resolved == "torchscript" and arch.kind != "torchscript":
            raise DonorError(
                f"expected a TorchScript archive (loader='torchscript'), "
                f"got a plain torch zip checkpoint: {single_path.name!r}",
                code="donor.invalid",
                path=str(single_path),
            )
        actual_loader = "torchscript" if arch.kind == "torchscript" else "torch_zip"
        scoped, roots_map = _finalize_namespace(arch.tensors)
        return Donor(
            digest=file_hash,
            pinned=pinned,
            fmt=arch.kind,
            loader=actual_loader,
            files=(entry0,),
            tensors=scoped,
            roots=roots_map,
            root=root,
            budget_bytes=budget_bytes,
            exposure=exposure,
            unaccounted=arch.unaccounted,
            opaque=arch.opaque,
            fds=opened_fds,
            digest_mode=digest_mode,
            hash_workers=hash_workers,
        )
    except BaseException:
        _close_fds(opened_fds)
        raise
