"""Safe local donor discovery for INH 7a benchmarks.

Scans candidate roots using only ``os.scandir`` and ``lstat`` (never following symlinks),
sniffs file format from at most the first 8 bytes, prints at most 20 lines of
``path\\tsize\\tformat``, and optionally streams a SHA-256 digest of a single chosen file.
Never reads pickle payloads and never prints tensor data.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import os
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

from arah._io import ST_MAX_HEADER_BYTES
from arah.errors import DonorError

__all__ = [
    "DEFAULT_EXTENSIONS",
    "DEFAULT_ROOTS",
    "HASH_CHUNK_BYTES",
    "MAGIC_READ_BYTES",
    "MAX_DISPLAY_LINES",
    "DonorCandidate",
    "DonorFormat",
    "hash_file_nofollow",
    "main",
    "scan_roots",
    "select_candidate",
    "sniff_format",
]

DonorFormat = Literal["zip", "safetensors", "unknown"]

DEFAULT_EXTENSIONS: tuple[str, ...] = (".ckpt", ".pt", ".pth", ".bin", ".safetensors")
DEFAULT_ROOTS: tuple[Path, ...] = (
    Path("~/.cache/huggingface/hub"),
    Path("~/.cache/torch/hub/checkpoints"),
)
MAGIC_READ_BYTES: int = 8
MAX_DISPLAY_LINES: int = 20
HASH_CHUNK_BYTES: int = 16 * 1024 * 1024

_ZIP_MAGIC: bytes = b"PK\x03\x04"
_VALID_FORMATS: frozenset[str] = frozenset({"zip", "safetensors", "unknown"})


def _nofollow_opener(path_str: str, flags: int) -> int:
    """Open ``path_str`` with ``O_NOFOLLOW | O_NONBLOCK`` and require a regular file."""
    fd = os.open(path_str, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DonorError(
                f"refusing non-regular file: {path_str}",
                code="donor.unsafe_format",
                path=path_str,
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


@dataclass(frozen=True)
class DonorCandidate:
    """One discovered regular file matching a checkpoint extension."""

    path: Path
    size: int
    fmt: DonorFormat

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise DonorError(
                f"DonorCandidate.path must be a Path, got {type(self.path).__name__}",
                code="donor.invalid",
            )
        if type(self.size) is not int or self.size < 0:
            raise DonorError(
                f"DonorCandidate.size must be a non-negative int, got {self.size!r}",
                code="donor.invalid",
            )
        if type(self.fmt) is not str or self.fmt not in _VALID_FORMATS:
            raise DonorError(
                f"DonorCandidate.fmt must be one of {sorted(_VALID_FORMATS)}, got {self.fmt!r}",
                code="donor.invalid",
            )

    def format_line(self) -> str:
        """Tab-separated summary line ``path\\tsize\\tformat``."""
        return f"{self.path}\t{self.size}\t{self.fmt}"


def sniff_format(path: Path, *, size: int | None = None) -> DonorFormat:
    """Sniff a checkpoint file's container format by reading at most 8 bytes.

    Refuses symlinks and non-regular files via ``lstat`` and ``O_NOFOLLOW``.

    Format classification (strictly within the 8-byte read budget):
    - ``"zip"``: first 4 bytes are the ZIP local-file-header magic ``PK\\x03\\x04``.
    - ``"safetensors"``: ``.safetensors`` suffix and the 8-byte little-endian ``uint64``
      header length ``L`` satisfies ``2 <= L <= min(ST_MAX_HEADER_BYTES, file_size - 8)``.
    - ``"unknown"``: everything else (including legacy pickle files, truncated files, or
      unrecognized headers), without ever reading past byte 8.
    """
    if not isinstance(path, Path):
        raise DonorError(
            f"sniff_format expects a Path, got {type(path).__name__}",
            code="donor.invalid",
        )
    if size is not None and (type(size) is not int or size < 0):
        raise DonorError(
            f"sniff_format size must be a non-negative int or None, got {size!r}",
            code="donor.invalid",
        )

    try:
        st = os.lstat(path)
    except OSError as exc:
        raise DonorError(
            f"cannot lstat {path}: {exc}",
            code="donor.io",
            path=str(path),
        ) from None

    if stat.S_ISLNK(st.st_mode):
        raise DonorError(
            f"refusing to follow symlink: {path}",
            code="donor.symlink",
            path=str(path),
            hint="pass the real regular file path instead of a symlink",
        )
    if not stat.S_ISREG(st.st_mode):
        raise DonorError(
            f"refusing non-regular file: {path}",
            code="donor.unsafe_format",
            path=str(path),
        )

    try:
        # buffering=0 ensures even the OS read syscall requests at most MAGIC_READ_BYTES bytes.
        with open(path, "rb", buffering=0, opener=_nofollow_opener) as f:
            fd_st = os.fstat(f.fileno())
            if not stat.S_ISREG(fd_st.st_mode):
                raise DonorError(
                    f"refusing non-regular file: {path}",
                    code="donor.unsafe_format",
                    path=str(path),
                )
            file_size = fd_st.st_size if size is None else size
            magic = f.read(MAGIC_READ_BYTES)
    except DonorError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DonorError(
                f"refusing to follow symlink: {path}",
                code="donor.symlink",
                path=str(path),
            ) from None
        raise DonorError(
            f"cannot read header of {path}: {exc}",
            code="donor.io",
            path=str(path),
        ) from None

    if magic[:4] == _ZIP_MAGIC:
        return "zip"
    if len(magic) == MAGIC_READ_BYTES and path.suffix.lower() == ".safetensors":
        header_len = int.from_bytes(magic, "little")
        max_len = min(ST_MAX_HEADER_BYTES, file_size - MAGIC_READ_BYTES)
        if 2 <= header_len <= max_len:
            return "safetensors"
    return "unknown"


def scan_roots(
    roots: Sequence[Path],
    *,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> list[DonorCandidate]:
    """Walk ``roots`` using only ``os.scandir`` and ``lstat``, never following symlinks.

    Unreadable or missing roots and entries are skipped cleanly. Results are returned in
    deterministic order sorted by ``(-size, str(path))``.
    """
    norm_exts: set[str] = set()
    for ext in extensions:
        if type(ext) is not str or not ext.startswith(".") or len(ext) < 2:
            raise DonorError(
                f"invalid extension {ext!r}: expected a suffix starting with '.'",
                code="donor.invalid",
            )
        norm_exts.add(ext.lower())

    candidates: list[DonorCandidate] = []
    visited_dirs: set[tuple[int, int]] = set()
    stack: list[Path] = []

    for raw_root in roots:
        if not isinstance(raw_root, Path):
            raise DonorError(
                f"scan_roots expects Path entries, got {type(raw_root).__name__}",
                code="donor.invalid",
            )
        root = raw_root.expanduser()
        try:
            st = os.lstat(root)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        key = (st.st_dev, st.st_ino)
        if key not in visited_dirs:
            visited_dirs.add(key)
            stack.append(root)

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue

        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue

            if stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                key = (st.st_dev, st.st_ino)
                if key not in visited_dirs:
                    visited_dirs.add(key)
                    stack.append(Path(entry.path))
                continue
            if not stat.S_ISREG(st.st_mode):
                continue

            entry_path = Path(entry.path)
            if entry_path.suffix.lower() not in norm_exts:
                continue

            try:
                fmt = sniff_format(entry_path, size=st.st_size)
            except (OSError, DonorError):
                continue
            candidates.append(DonorCandidate(path=entry_path, size=st.st_size, fmt=fmt))

    candidates.sort(key=lambda c: (-c.size, str(c.path)))
    return candidates


def select_candidate(
    candidates: Sequence[DonorCandidate],
    *,
    pick_size: int | None = None,
    pick_name: str | None = None,
) -> DonorCandidate:
    """Select exactly one candidate matching ``pick_size`` and/or ``pick_name``.

    Raises :class:`~arah.errors.DonorError` if zero or more than one candidate matches.
    """
    if pick_size is not None and (type(pick_size) is not int or pick_size < 0):
        raise DonorError(
            f"--pick-size must be a non-negative integer, got {pick_size!r}",
            code="donor.invalid",
        )
    if pick_name is not None and (type(pick_name) is not str or not pick_name):
        raise DonorError(
            f"--pick-name must be a non-empty filename, got {pick_name!r}",
            code="donor.invalid",
        )

    matched = [
        c
        for c in candidates
        if (pick_size is None or c.size == pick_size)
        and (pick_name is None or c.path.name == pick_name)
    ]
    if len(matched) == 0:
        raise DonorError(
            f"no donor file matched pick_size={pick_size!r}, pick_name={pick_name!r}",
            code="donor.not_found",
            hint="run without --pick-size/--pick-name to inspect available files",
        )
    if len(matched) > 1:
        raise DonorError(
            f"expected 1 donor file but matched {len(matched)} "
            f"(pick_size={pick_size!r}, pick_name={pick_name!r})",
            code="donor.ambiguous",
            hint="narrow the selection with --root, --pick-size, and --pick-name",
        )
    return matched[0]


def hash_file_nofollow(path: Path) -> str:
    """Stream the SHA-256 hex digest of regular file ``path`` in 16 MiB chunks without
    following symlinks."""
    try:
        with open(path, "rb", opener=_nofollow_opener) as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise DonorError(
                    f"refusing to hash non-regular file: {path}",
                    code="donor.unsafe_format",
                    path=str(path),
                )
            h = hashlib.sha256()
            buf = bytearray(HASH_CHUNK_BYTES)
            view = memoryview(buf)
            while n := f.readinto(view):
                h.update(view[:n])
            return h.hexdigest()
    except DonorError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DonorError(
                f"refusing to follow symlink: {path}",
                code="donor.symlink",
                path=str(path),
            ) from None
        raise DonorError(
            f"cannot hash {path}: {exc}",
            code="donor.io",
            path=str(path),
        ) from None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="find_donor.py",
        description=(
            "Discover local donor checkpoints safely using scandir/lstat "
            "and <=8-byte magic sniffing."
        ),
    )
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        default=None,
        help="Root directory to scan (repeatable; defaults to HuggingFace and PyTorch caches).",
    )
    parser.add_argument(
        "--pick-size",
        type=int,
        default=None,
        help="Select only files with this exact byte size.",
    )
    parser.add_argument(
        "--pick-name",
        type=str,
        default=None,
        help="Select only files with this exact basename.",
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        dest="compute_hash",
        help="Stream the SHA-256 of the single selected file only.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """CLI entry point for donor discovery."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    roots: Sequence[Path] = args.root if args.root is not None else DEFAULT_ROOTS
    try:
        candidates = scan_roots(roots)
        if args.pick_size is not None or args.pick_name is not None or args.compute_hash:
            chosen = select_candidate(
                candidates,
                pick_size=args.pick_size,
                pick_name=args.pick_name,
            )
            if args.compute_hash:
                digest = hash_file_nofollow(chosen.path)
                stdout.write(f"{chosen.format_line()}\t{digest}\n")
            else:
                stdout.write(f"{chosen.format_line()}\n")
            return 0

        for cand in candidates[:MAX_DISPLAY_LINES]:
            stdout.write(f"{cand.format_line()}\n")
        return 0
    except DonorError as exc:
        stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
