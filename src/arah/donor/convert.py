"""Streamed conversion of a :class:`~arah.donor.Donor` checkpoint to safetensors.

:func:`convert` streams one tensor at a time through :func:`arah._io.write_safetensors`,
deduplicating ``shared_storage`` aliases from descriptor metadata alone (no extra full-file
pass), verifying the written file's sha256 with :func:`arah._io.file_sha256`, and writing a
canonical JSON sidecar (``arah-convert-v1``) next to the output file.

Both the safetensors file and its sidecar are written to temporary files in the destination
directory, fsynced, published atomically without clobbering existing files or following
symlinks (``os.link`` + ``os.unlink`` via a held parent directory fd), and followed by a
parent-directory ``fsync``. Any error cleans up all temporary files and rolls back any
partially published output.
"""

from __future__ import annotations

import contextlib
import functools
import hmac
import os
import secrets
import stat
import sys
import types
from pathlib import Path
from typing import Any, Literal

import torch

from arah import _io
from arah._canonical import canonical_dumps
from arah.donor.handle import Donor
from arah.errors import (
    ArahError,
    CanonicalFormError,
    CanonicalTypeError,
    DonorError,
    UnsupportedPlatformError,
)

__all__ = [
    "FORMAT",
    "SIDECAR_SUFFIX",
    "convert",
]

FORMAT = "arah-convert-v1"
"""Value of the conversion sidecar's ``format`` key."""

SIDECAR_SUFFIX = ".arah-convert.json"
"""Suffix applied via :meth:`pathlib.Path.with_suffix` for the conversion sidecar."""


def _build_posix_flags() -> tuple[int, int, int]:
    try:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
        create_extra = os.O_NOFOLLOW | os.O_CLOEXEC
        read_extra = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    except AttributeError as exc:
        raise UnsupportedPlatformError(
            "arah donor conversion requires POSIX open flags "
            "(O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK, O_CLOEXEC); this platform is not supported"
        ) from exc
    return dir_flags, create_extra, read_extra


_DIR_FLAGS: int
_CREATE_EXTRA_FLAGS: int
_READ_EXTRA_FLAGS: int
_DIR_FLAGS, _CREATE_EXTRA_FLAGS, _READ_EXTRA_FLAGS = _build_posix_flags()


def _fail_donor(where: str, message: str) -> DonorError:
    if not where:
        return DonorError(message, code="donor.convert")
    return DonorError(f"{where}: {message}", code="donor.convert", path=where)


def _check_utf8(value: str, what: str) -> None:
    """Reject strings containing lone surrogates that cannot be encoded as UTF-8."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DonorError(
            f"{what} {value!r} contains a lone surrogate and cannot be encoded as UTF-8",
            code="donor.invalid",
        ) from None


def _dir_opener(dir_fd: int) -> _io.Opener:
    """Create a new regular file in ``dir_fd`` without following symlinks."""

    def opener(name: str, flags: int) -> int:
        return os.open(
            os.path.basename(name),
            flags | _CREATE_EXTRA_FLAGS,
            0o644,
            dir_fd=dir_fd,
        )

    return opener


def _dir_read_opener(dir_fd: int) -> _io.Opener:
    """Open an existing regular file in ``dir_fd`` read-only without following symlinks."""

    def opener(name: str, flags: int) -> int:
        fd = os.open(
            os.path.basename(name),
            os.O_RDONLY | _READ_EXTRA_FLAGS,
            dir_fd=dir_fd,
        )
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise DonorError(
                    f"temporary output file {os.path.basename(name)!r} is not a regular file",
                    code="donor.io",
                    path=name,
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    return opener


def _parse_dest(raw: object) -> tuple[Path, Path]:
    """Validate ``dest`` and return ``(dest_path, sidecar_path)`` without resolving symlinks."""
    if isinstance(raw, (bytes, bytearray)):
        raise DonorError(
            "destination path must be str or PathLike[str], not bytes",
            code="donor.invalid",
        )
    if not isinstance(raw, (str, os.PathLike)):
        raise DonorError(
            f"destination path must be str or PathLike[str], got {type(raw).__name__}",
            code="donor.invalid",
        )
    try:
        s = os.fspath(raw)
    except TypeError:
        raise DonorError(
            f"destination path must be str or PathLike[str], got {type(raw).__name__}",
            code="donor.invalid",
        ) from None
    if type(s) is not str or not s or "\x00" in s:
        raise DonorError(
            f"destination path must be a non-empty string without NUL bytes, got {raw!r}",
            code="donor.invalid",
        )
    try:
        s.encode("utf-8")
        os.fsencode(s)
    except UnicodeEncodeError:
        raise DonorError(
            f"destination path {s!r} contains a lone surrogate and cannot be encoded",
            code="donor.invalid",
        ) from None
    if s.endswith(os.sep) or (os.altsep is not None and s.endswith(os.altsep)):
        raise DonorError(
            f"destination path must name a file, not a directory: {s!r}",
            code="donor.invalid",
            path=s,
        )
    dest_path = Path(os.path.abspath(s))
    try:
        str(dest_path).encode("utf-8")
        os.fsencode(dest_path)
    except UnicodeEncodeError:
        raise DonorError(
            f"destination path {str(dest_path)!r} contains a lone surrogate and cannot be encoded",
            code="donor.invalid",
        ) from None
    if not dest_path.name or dest_path.name in (".", ".."):
        raise DonorError(
            f"destination path must name a file, got {raw!r}",
            code="donor.invalid",
            path=s,
        )
    if dest_path.name.endswith(SIDECAR_SUFFIX):
        raise DonorError(
            f"destination path {dest_path.name!r} uses the reserved sidecar suffix "
            f"{SIDECAR_SUFFIX!r}",
            code="donor.invalid",
            path=str(dest_path),
            hint="choose a .safetensors output path; the sidecar is written alongside it",
        )
    try:
        sidecar_path = dest_path.with_suffix(SIDECAR_SUFFIX)
    except ValueError as exc:
        raise DonorError(
            f"invalid destination path {raw!r}: {exc}",
            code="donor.invalid",
            path=s,
        ) from None
    if sidecar_path == dest_path or sidecar_path.parent != dest_path.parent:
        raise DonorError(
            f"destination path {dest_path!r} collides with its sidecar path",
            code="donor.invalid",
            path=str(dest_path),
        )
    return dest_path, sidecar_path


def _refuse_existing(dir_fd: int, name: str, full_path: Path, what: str) -> None:
    """Refuse any existing entry (regular file, symlink, directory, or special file)."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise DonorError(
            f"cannot inspect {what} {full_path}: {exc}",
            code="donor.io",
            path=str(full_path),
        ) from None
    if stat.S_ISLNK(st.st_mode):
        raise DonorError(
            f"{what} is a symbolic link (refused): {full_path}",
            code="donor.unsafe_path",
            path=str(full_path),
            hint="choose a new file path; convert() never writes through or replaces symlinks",
        )
    if stat.S_ISDIR(st.st_mode):
        raise DonorError(
            f"{what} is a directory, not a file: {full_path}",
            code="donor.invalid",
            path=str(full_path),
        )
    raise DonorError(
        f"{what} already exists: {full_path}",
        code="donor.exists",
        path=str(full_path),
        hint="remove the existing file or choose a new destination path",
    )


def _unlink_quiet(name: str, dir_fd: int) -> None:
    with contextlib.suppress(OSError):
        os.unlink(name, dir_fd=dir_fd)


def _select_tensors(src: Donor, root: str | None) -> tuple[str | None, dict[str, str], list[str]]:
    """Resolve ``root`` against ``src`` -> ``(effective_root, out_to_src, excluded_roots)``."""
    all_roots = src.roots()
    src_root = src.root

    if src_root is not None:
        if root is not None and root != src_root:
            raise DonorError(
                f"donor handle is already scoped to root {src_root!r}; "
                f"cannot convert root {root!r}",
                code="donor.invalid",
                path=root,
                hint=f"omit root= (or pass root={src_root!r}), or re-open the donor without root=",
            )
        selected = {name: name for name in src.names()}
        excluded = sorted(r for r in all_roots if r != src_root)
        return src_root, selected, excluded

    if root is None:
        selected = {name: name for name in src.names()}
        return None, selected, []

    if root not in all_roots:
        avail = sorted(all_roots)
        raise DonorError(
            f"root {root!r} not found in donor; available roots: {avail}",
            code="donor.not_found",
            path=root,
            hint=f"choose one of {avail} or omit root= to convert all tensors",
        )

    prefix = f"{root}."
    selected = {}
    for src_name in src.names():
        if src_name.startswith(prefix):
            out_name = src_name[len(prefix) :]
        elif src_name == root:
            out_name = src_name
        else:
            continue
        if out_name in selected:
            raise DonorError(
                f"scoping to root {root!r} produces duplicate tensor name {out_name!r}",
                code="donor.ambiguous_path",
                path=out_name,
            )
        selected[out_name] = src_name

    excluded = sorted(r for r in all_roots if r != root)
    return root, selected, excluded


def _plan_canonical(
    src: Donor,
    selected: dict[str, str],
    effective_root: str | None,
    excluded_roots: list[str],
) -> tuple[
    list[tuple[str, str]],
    dict[str, list[str]],
    dict[str, _io.TensorMeta],
]:
    """Validate output names/metadata and group ``shared_storage`` aliases from descriptors alone
    (zero tensor I/O).

    Returns ``(canonical_entries, aliases, tensor_meta)`` where ``canonical_entries`` is a list
    of ``(out_name, src_name)`` pairs (one per shared-storage group, under the lexicographically
    smallest output name), ``aliases`` maps ``canonical -> [sorted_members...]`` for every
    group with at least two members, and ``tensor_meta`` maps each canonical output name to its
    ``(dtype, shape)`` so safetensors header construction needs no extra ``src.view()`` pass.
    """
    if effective_root is not None:
        _check_utf8(effective_root, "root name")
    for excluded in excluded_roots:
        _check_utf8(excluded, "excluded root name")

    buckets: dict[
        tuple[int, str, int, tuple[int, ...], tuple[int, ...], torch.dtype],
        list[str],
    ] = {}
    meta_by_out: dict[str, _io.TensorMeta] = {}
    for out_name in sorted(selected):
        _check_utf8(out_name, "tensor name")
        if out_name == "__metadata__":
            raise DonorError(
                "tensor name '__metadata__' is reserved by the safetensors header format",
                code="donor.invalid",
                path=out_name,
                hint="rename or exclude the '__metadata__' tensor before converting",
            )
        src_name = selected[out_name]
        info = src.info(src_name)
        if info.dtype not in _io.ST_DTYPE:
            raise DonorError(
                f"tensor {out_name!r} has dtype {info.dtype}, "
                "which cannot be stored in safetensors",
                code="donor.unsupported_dtype",
                path=out_name,
                hint="exclude its root or cast/split unsupported dtypes before converting",
            )
        key = (info.file, info.storage_key, info.offset, info.stride, info.shape, info.dtype)
        buckets.setdefault(key, []).append(out_name)
        meta_by_out[out_name] = (info.dtype, info.shape)

    canonical_entries: list[tuple[str, str]] = []
    aliases: dict[str, list[str]] = {}
    tensor_meta: dict[str, _io.TensorMeta] = {}
    for members in buckets.values():
        # `members` is already sorted because we iterated `sorted(selected)`.
        canonical = members[0]
        canonical_entries.append((canonical, selected[canonical]))
        tensor_meta[canonical] = meta_by_out[canonical]
        if len(members) >= 2:
            for member in members:
                _check_utf8(member, "alias tensor name")
            aliases[canonical] = members

    canonical_entries.sort(key=lambda pair: pair[0])
    aliases = dict(sorted(aliases.items()))
    return canonical_entries, aliases, tensor_meta


def convert(
    src: Donor,
    dest: str | os.PathLike[str],
    *,
    to: Literal["safetensors"] = "safetensors",
    root: str | None = None,
) -> Path:
    """Stream ``src`` to a safetensors file at ``dest`` with a canonical JSON sidecar.

    * Streams tensors one at a time via :meth:`Donor.view` and
      :func:`arah._io.write_safetensors`, keeping resident memory bounded to one tensor plus
      at most one streaming chunk.
    * Writes each ``shared_storage`` alias group once under its canonical (lexicographically
      smallest) name and records ``{canonical: [sorted_members...]}`` in the sidecar's
      ``aliases`` field (metadata-only, no extra full-file pass).
    * Respects ``root`` (or ``src.root`` when ``root is None``), recording all non-selected
      top-level roots in ``excluded_roots``.
    * Refuses to overwrite or follow symlinks at ``dest`` or its sidecar
      ``dest.with_suffix(".arah-convert.json")``.

    Returns the absolute :class:`~pathlib.Path` of the written safetensors file.
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            "arah donor conversion requires a little-endian host; "
            f"this host is {sys.byteorder}-endian"
        )
    if not isinstance(src, Donor):
        raise DonorError(
            f"src must be an open Donor handle, got {type(src).__name__}",
            code="donor.invalid",
        )
    if type(to) is not str or to != "safetensors":
        raise DonorError(
            f"unsupported target format {to!r}; only 'safetensors' is supported",
            code="donor.invalid",
        )
    if root is not None:
        if type(root) is not str:
            raise DonorError(
                f"root must be str or None, got {root!r}",
                code="donor.invalid",
            )
        _check_utf8(root, "root name")

    dest_path, sidecar_path = _parse_dest(dest)
    dest_name = dest_path.name
    sidecar_name = sidecar_path.name

    # Validate src is open and plan selection/aliases/dtypes before touching the filesystem.
    effective_root, selected, excluded_roots = _select_tensors(src, root)
    canonical_entries, aliases, tensor_meta = _plan_canonical(
        src, selected, effective_root, excluded_roots
    )

    # Pre-validate canonical JSON encodability of the sidecar (for example, rejecting a
    # canonical alias named '$f') BEFORE touching the filesystem or streaming tensors.
    sidecar: dict[str, Any] = {
        "format": FORMAT,
        "source_digest": src.digest,
        "source_format": src.format,
        "loader": src.loader,
        "root": effective_root,
        "aliases": aliases,
        "excluded_roots": excluded_roots,
        "dest_sha256": "0" * 64,
        "environment": _io.environment(),
    }
    try:
        canonical_dumps(sidecar)
    except (CanonicalFormError, CanonicalTypeError) as exc:
        raise DonorError(
            f"conversion sidecar cannot be canonically encoded: {exc}",
            code="donor.invalid",
            hint="rename conflicting tensor or root names before converting",
        ) from None

    try:
        dir_fd = os.open(dest_path.parent, _DIR_FLAGS)
    except FileNotFoundError:
        raise DonorError(
            f"destination parent directory does not exist: {dest_path.parent}",
            code="donor.not_found",
            path=str(dest_path.parent),
            hint="create the parent directory before calling convert()",
        ) from None
    except NotADirectoryError:
        raise DonorError(
            f"destination parent path is not a directory: {dest_path.parent}",
            code="donor.invalid",
            path=str(dest_path.parent),
        ) from None
    except OSError as exc:
        raise DonorError(
            f"cannot open destination directory {dest_path.parent}: {exc}",
            code="donor.io",
            path=str(dest_path.parent),
        ) from None

    token = secrets.token_hex(8)
    tmp_dest_name = f".arah-convert-{token}.st.tmp"
    tmp_sidecar_name = f".arah-convert-{token}.json.tmp"
    tmp_dest_path = dest_path.parent / tmp_dest_name
    tmp_sidecar_path = dest_path.parent / tmp_sidecar_name
    dest_published = False
    sidecar_published = False
    completed = False

    try:
        _refuse_existing(dir_fd, dest_name, dest_path, "destination path")
        _refuse_existing(dir_fd, sidecar_name, sidecar_path, "sidecar path")

        opener = _dir_opener(dir_fd)
        read_opener = _dir_read_opener(dir_fd)
        entries: list[_io.Entry] = [
            (out_name, functools.partial(src.view, src_name), None)
            for out_name, src_name in canonical_entries
        ]
        written_sha = _io.write_safetensors(
            tmp_dest_path, entries, fail=_fail_donor, opener=opener, meta=tensor_meta
        )
        dest_sha256 = _io.file_sha256(tmp_dest_path, opener=read_opener)
        if not hmac.compare_digest(dest_sha256, written_sha):
            raise DonorError(
                f"written safetensors digest mismatch on {dest_path.name!r}: "
                f"streamed {written_sha!r}, read back {dest_sha256!r}",
                code="donor.io",
                path=str(dest_path),
            )

        sidecar["dest_sha256"] = dest_sha256
        sidecar_bytes = canonical_dumps(sidecar).encode("utf-8")
        _io.write_bytes(tmp_sidecar_path, sidecar_bytes, opener=opener)

        # Atomic, non-clobbering publish: os.link fails with EEXIST if dest/sidecar appeared
        # concurrently (including symlinks) and never follows a symlink at the destination.
        try:
            os.link(tmp_dest_name, dest_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError:
            _refuse_existing(dir_fd, dest_name, dest_path, "destination path")
            raise DonorError(
                f"destination path already exists: {dest_path}",
                code="donor.exists",
                path=str(dest_path),
            ) from None
        dest_published = True

        try:
            os.link(tmp_sidecar_name, sidecar_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError:
            _refuse_existing(dir_fd, sidecar_name, sidecar_path, "sidecar path")
            raise DonorError(
                f"sidecar path already exists: {sidecar_path}",
                code="donor.exists",
                path=str(sidecar_path),
            ) from None
        sidecar_published = True

        _unlink_quiet(tmp_dest_name, dir_fd)
        _unlink_quiet(tmp_sidecar_name, dir_fd)
        os.fsync(dir_fd)
        completed = True
        return dest_path
    except BaseException as exc:
        _unlink_quiet(tmp_dest_name, dir_fd)
        _unlink_quiet(tmp_sidecar_name, dir_fd)
        if not completed:
            if sidecar_published:
                _unlink_quiet(sidecar_name, dir_fd)
            if dest_published:
                _unlink_quiet(dest_name, dir_fd)
        if isinstance(exc, OSError) and not isinstance(exc, ArahError):
            raise DonorError(
                f"cannot write converted safetensors to {dest_path}: {exc}",
                code="donor.io",
                path=str(dest_path),
            ) from exc
        raise
    finally:
        os.close(dir_fd)


class _CallableConvertModule(types.ModuleType):
    """Module subclass making ``arah.donor.convert(...)`` callable while staying a real module."""

    __wrapped__ = convert

    def __call__(
        self,
        src: Donor,
        dest: str | os.PathLike[str],
        *,
        to: Literal["safetensors"] = "safetensors",
        root: str | None = None,
    ) -> Path:
        return convert(src, dest, to=to, root=root)


sys.modules[__name__].__class__ = _CallableConvertModule
