"""The store repository: objects, refs, HEAD, the lock and the reflog under ``.arah/``.

**Layout** (``FORMAT = "arah-store-v1"``)::

    .arah/format                    "arah-store-v1\\n"
    .arah/genesis                   canonical JSON {"created_ns": int, "id": 32 hex}
    .arah/config                    canonical JSON {"pin": "auto" | "all"}
    .arah/HEAD                      "ref: refs/heads/<branch>\\n" or "<64-hex commit id>\\n"
    .arah/refs/heads/<branch>       "<64-hex commit id>\\n" (a/b/c is nested directories)
    .arah/logs/refs/heads/<branch>  reflog: "old new time_ns author\\tmessage\\n" per update
    .arah/objects/json/ab/<62 hex>  a store object's canonical JSON; id = sha256 of the bytes
    .arah/objects/tensor/ab/<62 hex>.safetensors   one tensor (key "tensor"); id = digest
    .arah/tmp/                      staging for atomic object writes
    .arah/LOCK                      the flock target for ref and HEAD updates

**Objects** are immutable and content addressed. A write goes to ``tmp/``, is fsynced,
renamed into place with ``os.replace`` and the directory fsynced, so a reader sees either
no file or the whole file. Writing an object that exists is a no-op. :meth:`Store.put_json`
parses every object back from its bytes before writing (arah never writes an object it
cannot read); reading checks the file's size against the format's cap before reading it
and the sha256 of the bytes against the id.

**No symlinks, no special files, no check-then-use gap.** A :class:`Store` holds a
descriptor of ``.arah`` (opened ``O_DIRECTORY | O_NOFOLLOW``) and reaches every file one
component at a time: each directory is opened relative to its parent's descriptor with
``O_DIRECTORY | O_NOFOLLOW``, and each file relative to its directory with ``O_NOFOLLOW |
O_NONBLOCK`` (a FIFO cannot hang an open), then checked to be a regular file by ``fstat``.
Creating, renaming and unlinking also go through the parent descriptors. Swapping a
directory for a symlink at any moment therefore never redirects arah outside the store: a
symlink or a special file is :class:`~arah.errors.StoreCorruptError`.

**Refs** change only by compare-and-swap under an exclusive ``fcntl.flock`` on ``LOCK``,
with ``git update-ref`` old-value semantics: the caller names the value it expects
(``None``: the branch must not exist) and a different current value raises
:class:`~arah.errors.StoreConflictError`. The kernel drops a flock when its holder dies
(even by SIGKILL), so a crashed process never leaves the store locked; a holder that hangs
makes the others give up after :attr:`Store.lock_timeout` seconds (``store.locked``).

**Fork.** A forked child shares its parent's open file descriptions, so it would keep a
flock its parent holds alive after the parent releases it; and only the forking thread
survives in the child, so a thread lock another thread held at the fork would stay held
forever. The first :class:`Store` a process creates installs one process-level hook,
``os.register_at_fork``, without taking any lock. In the child it closes the LOCK
descriptors the parent's stores held, were taking or were releasing (dropping only the
child's reference; a descriptor number is closed only while it still names LOCK) and marks
them not held, and it gives every live store fresh thread locks, a running-operation count
of the forking thread's own operations only, and an empty cache. The child then waits for
the flock like any other process. Nothing is installed on import, nor in a process that
never creates a store.

An update appends its reflog line (fsynced) before it renames the ref into place; a new
branch's first line is written whole into ``tmp/`` and renamed into place instead, so a
crash never leaves an empty or torn reflog at its final name. A failure or an interrupt
before the ref's rename takes the line back (it is re-raised, never swallowed); a failure
after it (fsyncing the directory) leaves the ref moved and the line kept, and raises
``store.durability`` naming the new value. Branch names may be ``/``-separated
(``run-7/island-3``); as in git, a name cannot be both a branch and a directory of
branches. Deleting a branch deletes its
reflog (as git does). What a crash can leave on a branch's path (empty directories, stray
``.tmp-`` ref files, a reflog with no ref) never blocks the name: creating a branch removes
it under the lock. Only what arah itself writes is removed: a reflog counts only if it
holds at least one complete valid line, only valid lines, and at most a torn last line
that is a prefix of a valid one. Any other file (notes, an empty file, text without a
newline) raises ``store.layout`` and is left as it is.

**Platform.** POSIX only: ``fcntl.flock``, ``O_NOFOLLOW``, ``dir_fd`` system calls,
``mmap`` and directory fsync. Windows is not supported; importing this module there
raises :class:`~arah.errors.UnsupportedPlatformError`.

* NFS: ``flock`` over NFS is emulated with byte-range locks on Linux and may not work on
  every server; atomic rename and fsync semantics are best-effort there. Keep a store on a
  local file system when several machines write it.
* macOS: ``fsync`` flushes to the drive but is not a full barrier (arah does not use
  ``F_FULLFSYNC``), so a power loss can lose the last writes; a crash of the process alone
  cannot.
* Case-insensitive file systems (macOS and Windows defaults): branch names that differ
  only in case are refused, so two branches never share one file.

**For fsck** (Task 11): a crash between the reflog append and the ref rename leaves a last
reflog line whose ``new`` is not the ref's value (as in git), and these stray temporary
names may be left behind: ``tmp/<name>-<16 hex>``, ``refs/heads/**/<name>.tmp-<16 hex>``,
``HEAD.tmp-<16 hex>`` and, next to the store, ``.arah.init-<16 hex>``; plus empty
directories and reflogs without a ref under ``refs/heads`` and ``logs/refs/heads``.

Error codes (all :class:`~arah.errors.StoreError`): ``store.invalid`` (a bad argument),
``store.invalid_name`` (a branch name), ``store.not_found``, ``store.exists``,
``store.wrong_type`` (an object of another type than asked for), ``store.unborn`` (HEAD's
branch has no commit yet), ``store.bad_revision``, ``store.ambiguous``, ``store.head``,
``store.locked``, ``store.layout`` (a file or directory is in the way), ``store.io`` (a
write failed, e.g. disk full), ``store.durability``, ``store.closed``,
``store.unsupported_format``, ``store.conflict`` and ``store.corrupt``.
"""

from __future__ import annotations

import codecs
import errno
import functools
import json
import mmap
import os
import re
import secrets
import stat
import struct
import threading
import time
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar

import torch

if TYPE_CHECKING:
    from arah.history.blame import HistoryBlame

from arah import _io
from arah._canonical import canonical_dumps, canonical_loads
from arah._util import HEX64_RE
from arah.basis import text_problem
from arah.errors import (
    ArahError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    UnsupportedPlatformError,
)
from arah.module import WeightRecord
from arah.recipe import ImportCache, registered_kinds
from arah.recipe.base import MAX_RANK
from arah.store.objects import (
    FORMAT_MAX_BYTES,
    OBJECT_MAX_BYTES,
    UNSUPPORTED_FORMAT,
    Changes,
    Commit,
    ExposureObject,
    RecordObject,
    StoreObject,
    TreeEntry,
    TreeObject,
    parse_object,
)
from arah.tensor_id import digest

if TYPE_CHECKING:
    from arah.edit.stats import AlarmPolicy
    from arah.history.diff import Diff
    from arah.recipe import EvalBudget
    from arah.store.fsck import FsckReport

try:
    import fcntl
except ImportError as _e:  # Windows: no flock
    raise UnsupportedPlatformError(
        "the arah store needs POSIX (fcntl.flock, O_NOFOLLOW, directory fsync); Windows is "
        "not supported: use Linux or macOS"
    ) from _e

__all__ = [
    "AUTHOR_MAX",
    "BRANCH_RE",
    "CACHE_MAX_BYTES",
    "CACHE_MAX_ENTRIES",
    "FORMAT",
    "LOCK_TIMEOUT",
    "MESSAGE_MAX",
    "REFLOG_MAX_LIMIT",
    "STORE_DIR",
    "Head",
    "RefLogEntry",
    "Store",
    "check_branch",
]

_fcntl: ModuleType | None = fcntl  # None only when a test simulates a non-POSIX host

FORMAT = "arah-store-v1"
STORE_DIR = ".arah"

_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}"
BRANCH_RE = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*")
"""Branch names: ``/``-separated segments, each a letter or digit then letters, digits,
``.``, ``_`` or ``-`` (at most 100 characters a segment, 255 in all). Also refused:
``HEAD``, ``..`` anywhere, ``.tmp-`` anywhere, a segment ending in ``.lock``, and names of
7 to 64 hex digits (they would read as commit ids)."""

BRANCH_MAX = 255

CACHE_MAX_ENTRIES = 4096
"""Most parsed JSON objects one :class:`Store` keeps in memory."""

CACHE_MAX_BYTES = 256 * 1024 * 1024
"""Most canonical bytes (summed over cached objects) one :class:`Store` keeps parsed; an
object bigger than this is never cached."""

LOCK_TIMEOUT = 60.0
"""Default seconds to wait for the store lock before raising ``store.locked``."""

AUTHOR_MAX = 1024
"""Most characters of a reflog author."""

MESSAGE_MAX = 4096
"""Most characters of a reflog message."""

REFLOG_MAX_LIMIT = 1000
"""Most reflog entries one :meth:`Store.reflog` call returns."""

# A reflog line: two ids, a time, and the escaped author and message (at most 4 bytes per
# character, escapes included), with separators.
_LINE_MAX = 64 + 1 + 64 + 1 + 20 + 1 + 4 * AUTHOR_MAX + 1 + 4 * MESSAGE_MAX + 1

# Longest stretch scanned backwards for the end of the last complete reflog line; a valid
# tail (at most one torn line) is far shorter.
_SCAN_MAX = 1024 * 1024

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_SAFE = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_READ = os.O_RDONLY | _SAFE
_RW_CREATE = os.O_RDWR | os.O_CREAT | _SAFE

_FORMAT_BYTES = f"{FORMAT}\n".encode()
_FORMAT_RE = re.compile(rb"arah-store-v[1-9][0-9]{0,8}\n")
_SMALL = 4096
_REF_PREFIX = "ref: refs/heads/"
_ZERO = "0" * 64
_ID_LIKE = re.compile(r"[0-9a-f]{7,64}")
_REV_RE = re.compile(r"(?P<base>[^~]+)(?P<steps>(?:~[0-9]{0,9})*)")
_MIN_PREFIX = 7
_TAIL_BLOCK = 64 * 1024
_GENESIS_KEYS = frozenset({"created_ns", "id"})
_HEX32 = re.compile(r"[0-9a-f]{32}")
_PINS = ("auto", "all")
# A reflog field as _escape writes it: no tab, newline or carriage return, and a backslash
# only as the start of one of the four escapes.
_LOG_FIELD = r"(?:[^\\\t\n\r]|\\[\\ntr])*"
_REFLOG_LINE = re.compile(
    rf"([0-9a-f]{{64}}) ([0-9a-f]{{64}}) (0|[1-9][0-9]{{0,19}}) ({_LOG_FIELD})\t({_LOG_FIELD})"
)
# What may follow the time and its space in a torn line: part of the author (perhaps ending
# in half an escape), or the author, the tab and part of the message.
_LOG_FIELDS_PREFIX = re.compile(rf"{_LOG_FIELD}(?:\\|\t{_LOG_FIELD}\\?)?")
_HEX_PREFIX = re.compile(r"[0-9a-f]{0,64}")
_TIME_PREFIX = re.compile(r"0|[1-9][0-9]{0,19}")
_DIGITS = re.compile(r"[0-9]*")
_REFS = ("refs", "heads")
_LOGS = ("logs", "refs", "heads")
_EXPOSURE_SEGS = ("arah", "exposure")
_EXPOSURE_REF = "refs/" + "/".join(_EXPOSURE_SEGS)
_EXPOSURE_REF_PARTS = ("refs", _EXPOSURE_SEGS[0])
_EXPOSURE_LOG_PARTS = ("logs", "refs", _EXPOSURE_SEGS[0])
_EXPOSURE_REF_NAME = _EXPOSURE_SEGS[1]
_LAYOUT_ERRORS = (IsADirectoryError, NotADirectoryError, FileExistsError)

_T = TypeVar("_T", RecordObject, TreeObject, Commit, Changes, ExposureObject)
_P = ParamSpec("_P")
_R = TypeVar("_R")
_TMP_REF_RE = re.compile(rf"{_SEGMENT}\.tmp-[0-9a-f]{{16}}")

# Per thread and per process: the store roots (st_dev, st_ino) whose flock this thread
# holds, through any Store instance. Lets a second instance in the same thread fail at once
# instead of waiting for a lock its own thread holds. Keyed by pid, so a forked child (which
# copies the thread's state) ignores its parent's entries and waits for the flock like any
# other process. Holds nothing outside a `locked()` block.
_held = threading.local()

# For the at-fork hooks (see the module docstring), registered by the first Store created
# in the process (never on import). _LIVE: every open Store.
_LIVE: weakref.WeakSet[Store] = weakref.WeakSet()
_fork_hook_installed = False
_fork_generation = 0  # bumped in the parent before every fork


def _before_fork() -> None:
    global _fork_generation
    _fork_generation += 1


def _after_fork_in_child() -> None:
    """In a forked child (only the forking thread survives): close every LOCK descriptor
    inherited from the parent's stores (the parent's flocks stay with the parent), then
    make every lock and counter another thread of the parent may have held usable again.
    Idempotent: running it twice (a duplicate registration) changes nothing more."""
    stores = list(_LIVE)
    for s in stores:
        s._drop_inherited_lock()
    for s in stores:
        s._after_fork()


def _install_fork_hook() -> None:
    """Register the at-fork hooks once. Lock-free (a lock here could itself be held by a
    thread that does not exist in a forked child): the flag is set after registering, so
    two threads racing here may both register, which is harmless (the hooks are
    idempotent)."""
    global _fork_hook_installed
    if not _fork_hook_installed and hasattr(os, "register_at_fork"):
        os.register_at_fork(before=_before_fork, after_in_child=_after_fork_in_child)
        _fork_hook_installed = True


def _held_keys() -> set[tuple[int, int]]:
    by_pid: dict[int, set[tuple[int, int]]] | None = getattr(_held, "by_pid", None)
    pid = os.getpid()
    if by_pid is None or pid not in by_pid:
        by_pid = {pid: set()}  # entries of another pid (a parent) are dropped
        _held.by_pid = by_pid
    return by_pid[pid]


# --------------------------------------------------------------------------- errors


def _invalid(message: str, path: str | None = None) -> StoreError:
    return StoreError(message, code="store.invalid", path=path)


def _corrupt(message: str, path: str | None = None) -> StoreCorruptError:
    return StoreCorruptError(
        message, path=path, hint="the store is damaged or was changed by hand; run fsck"
    )


def _not_found(message: str, path: str | None = None, hint: str | None = None) -> StoreError:
    return StoreError(message, code="store.not_found", path=path, hint=hint)


def _layout(message: str, path: str | None = None) -> StoreError:
    return StoreError(
        message,
        code="store.layout",
        path=path,
        hint="a leftover file or directory is in the way; run fsck, or remove it by hand",
    )


def _os_error(e: OSError, action: str) -> StoreError:
    """The store error for an operating-system error while doing ``action``."""
    name = errno.errorcode.get(e.errno or 0, "unknown")
    if e.errno in (errno.ENOSPC, errno.EDQUOT):
        return StoreError(
            f"cannot {action}: {name}: {e}",
            code="store.io",
            hint="the disk is full (or the quota is used up); free space, then retry",
        )
    if e.errno in (errno.EACCES, errno.EPERM):
        return StoreError(
            f"cannot {action}: {name}: {e}",
            code="store.permission",
            hint="check the permissions of the store's files and directories",
        )
    return StoreError(
        f"cannot {action}: {name}: {e}",
        code="store.io",
        hint="the operating system refused the operation; check the disk, then run fsck",
    )


def _maps_os_errors(action: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorate a public store operation so that no raw OSError escapes it (see
    :func:`_os_error`); the OSError stays attached as the cause."""

    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return fn(*args, **kwargs)
            except OSError as e:
                raise _os_error(e, action) from e

        return wrapper

    return decorate


def _operation(action: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorate a public :class:`Store` method: it holds the root descriptor for its whole
    run (so a concurrent :meth:`Store.close` waits for it instead of breaking it halfway),
    and no raw OSError escapes it (see :func:`_os_error`)."""

    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        mapped = _maps_os_errors(action)(fn)

        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            store = args[0]
            assert isinstance(store, Store)
            with store._rootfd():
                return mapped(*args, **kwargs)

        return wrapper

    return decorate


def _fail_corrupt_at(oid: str) -> _io.Fail:
    def fail(where: str, message: str) -> StoreCorruptError:
        return _corrupt(f"tensor object {oid}: {message}", path=oid)

    return fail


def _require_posix(action: str) -> ModuleType:
    if _fcntl is None:
        raise UnsupportedPlatformError(
            f"cannot {action}: the arah store needs POSIX fcntl.flock and directory fsync, "
            "which this platform does not have (Windows is not supported); use Linux or macOS"
        )
    return _fcntl


# --------------------------------------------------------------------------- fd helpers


def _fsync_dir(fd: int) -> None:
    """fsync an open directory so its entries are durable."""
    os.fsync(fd)


def _mode(dfd: int, name: str) -> int | None:
    """The mode of ``name`` in directory ``dfd`` (symlinks not followed), None if absent."""
    try:
        return os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return None


def _open_dir(dfd: int, name: str, where: str, *, create: bool) -> int | None:
    """Open directory ``name`` in ``dfd`` (never through a symlink). Missing: None, or
    created (fsyncing ``dfd``) with ``create``. A regular file in the way: None, or
    ``store.layout`` with ``create``. A symlink or a special file: corruption."""
    try:
        return os.open(name, _DIR, dir_fd=dfd)
    except FileNotFoundError:
        if not create:
            return None
    except OSError as e:
        if e.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        mode = _mode(dfd, name)
        if mode is not None and stat.S_ISLNK(mode):
            raise _corrupt(f"{where} is a symlink; arah never follows one") from None
        if mode is not None and stat.S_ISREG(mode):
            if not create:
                return None
            raise _layout(f"{where} is a file, so it cannot hold a directory", where) from None
        raise _corrupt(f"{where} must be a directory") from None
    try:
        os.mkdir(name, 0o755, dir_fd=dfd)
    except FileExistsError:
        pass  # created concurrently: open it below
    else:
        _fsync_dir(dfd)
    fd = _open_dir(dfd, name, where, create=False)
    if fd is None:
        raise _layout(f"{where} vanished while it was being created", where)
    return fd


def _open_file(
    dfd: int, name: str, flags: int, what: str, oid: str | None = None, *, dir_ok: bool = False
) -> int | None:
    """Open file ``name`` in ``dfd`` with ``flags`` (which hold O_NOFOLLOW and O_NONBLOCK)
    and return the descriptor of a regular file; None if it does not exist (or, with
    ``dir_ok``, is a directory). A symlink or a special file is corruption."""
    try:
        fd = os.open(name, flags, 0o644, dir_fd=dfd)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _corrupt(f"{what} is a symlink; arah never follows one", oid) from None
        if e.errno == errno.EISDIR:
            if dir_ok:
                return None
            raise _layout(f"{what} is a directory", oid) from None
        if e.errno == errno.ENXIO:
            raise _corrupt(f"{what} is not a regular file", oid) from None
        raise
    try:
        mode = os.fstat(fd).st_mode
    except BaseException:
        os.close(fd)
        raise
    if stat.S_ISREG(mode):
        return fd
    os.close(fd)
    if dir_ok and stat.S_ISDIR(mode):
        return None
    raise _corrupt(f"{what} is not a regular file", oid)


def _read_fd(fd: int, limit: int, what: str, oid: str | None = None) -> bytes:
    """Read a whole regular file and close ``fd``; a file bigger than ``limit`` is refused
    from its size alone, unread."""
    try:
        st = os.fstat(fd)
        if st.st_size > limit:
            raise _corrupt(f"{what} is {st.st_size} bytes, more than {limit}", oid)
        parts: list[bytes] = []
        remaining = st.st_size + 1  # one more, to see a file that grew
        while remaining > 0:
            b = os.read(fd, remaining)
            if not b:
                break
            parts.append(b)
            remaining -= len(b)
        data = b"".join(parts)
    finally:
        os.close(fd)
    if len(data) != st.st_size:
        raise _corrupt(f"{what} changed size while it was read", oid)
    return data


def _opener(dfd: int, mode: int) -> _io.Opener:
    """An ``open()`` opener creating files in directory ``dfd`` (never through a symlink)."""

    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=dfd)

    return opener


def _unlink(name: str, dfd: int) -> None:
    with suppress(FileNotFoundError):
        os.unlink(name, dir_fd=dfd)


def _cleanup(e: BaseException, steps: Sequence[Callable[[], None]]) -> None:
    """Run cleanup ``steps`` after ``e``; a step that fails is noted on ``e`` (which the
    caller re-raises), never raised in its place."""
    for step in steps:
        try:
            step()
        except BaseException as u:
            e.add_note(f"arah: cleanup after this error also failed: {type(u).__name__}: {u}")


# --------------------------------------------------------------------------- text helpers


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


_UNESCAPE = {"\\": "\\", "n": "\n", "t": "\t", "r": "\r"}


def _unescape(s: str, where: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            nxt = s[i + 1 : i + 2]
            if nxt not in _UNESCAPE:
                raise _corrupt(f"{where}: bad escape {s[i : i + 2]!r}")
            out.append(_UNESCAPE[nxt])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _field(v: object, what: str, max_len: int) -> str:
    problem = text_problem(v)
    if problem is not None:
        raise _invalid(f"{what} {problem}", what)
    assert isinstance(v, str)
    if len(v) > max_len:
        raise _invalid(f"{what} must be at most {max_len} characters, got {len(v)}", what)
    return v


def _check_oid(oid: object, what: str = "oid") -> str:
    if type(oid) is not str or not HEX64_RE.fullmatch(oid):
        raise _invalid(f"{what} must be an id of 64 lowercase hex characters, got {oid!r:.80}")
    return oid


def _bad_name(name: object, problem: str) -> StoreError:
    return StoreError(
        f"branch name {name!r:.120} {problem}",
        code="store.invalid_name",
        path=str(name)[:120],
        hint="use '/'-separated segments of letters, digits, '.', '_' and '-'",
    )


def check_branch(name: object) -> str:
    """Return ``name`` if it is a valid branch name (:data:`BRANCH_RE` and its extra
    rules), else raise ``store.invalid_name``."""
    problem = None
    if type(name) is not str or len(name) > BRANCH_MAX or not BRANCH_RE.fullmatch(name):
        problem = f"must match {BRANCH_RE.pattern} (at most {BRANCH_MAX} characters)"
    elif name == "HEAD":
        problem = "'HEAD' is reserved"
    elif ".." in name or ".tmp-" in name:
        problem = "must not contain '..' or '.tmp-'"
    elif any(seg.endswith(".lock") for seg in name.split("/")):
        problem = "must not have a segment ending in '.lock'"
    elif _ID_LIKE.fullmatch(name):
        problem = "must not be 7 to 64 hex digits (it would read as a commit id)"
    if problem is not None:
        raise _bad_name(name, problem)
    assert isinstance(name, str)
    return name


def _prefixes(name: str) -> list[str]:
    """``a/b/c`` -> ``["a", "a/b", "a/b/c"]``."""
    parts = name.split("/")
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def _loc(base: tuple[str, ...], branch: str) -> tuple[tuple[str, ...], str]:
    *dirs, leaf = branch.split("/")
    return (*base, *dirs), leaf


def _project_dir(project_dir: object) -> Path:
    """The absolute project directory (checkpoint's path rules: a text path, no NUL)."""
    if not isinstance(project_dir, str | os.PathLike):
        raise _invalid(
            f"project_dir must be a str or os.PathLike, got {type(project_dir).__name__}"
        )
    raw = os.fspath(project_dir)
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise _invalid(f"project_dir must be a non-empty text path, got {raw!r:.120}")
    p = Path(raw).absolute()
    if not p.is_dir():
        raise _invalid(f"project directory {p} does not exist or is not a directory", str(p))
    return p


def _open_root(root: Path) -> int:
    """A descriptor of the store directory ``root`` (never through a symlink)."""
    try:
        return os.open(root, _DIR)
    except FileNotFoundError:
        raise _not_found(
            f"no arah store at {root}", str(root), hint="create one with Store.init"
        ) from None
    except OSError as e:
        # O_DIRECTORY | O_NOFOLLOW on a symlink fails with ELOOP or ENOTDIR by platform.
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            if root.is_symlink():
                raise _corrupt(
                    f"{root} is a symlink; arah never opens a store through one"
                ) from None
            raise _corrupt(f"{root} is not a directory") from None
        raise


def _read_root_file(root_fd: int, name: str, what: str) -> bytes | None:
    fd = _open_file(root_fd, name, _READ, f"{STORE_DIR}/{name} ({what})")
    return None if fd is None else _read_fd(fd, _SMALL, f"{STORE_DIR}/{name}")


def _read_json_file(root_fd: int, name: str) -> dict[str, Any]:
    data = _read_root_file(root_fd, name, f"the store {name} file")
    if data is None:
        raise _corrupt(f"{STORE_DIR}/{name} is missing")
    try:
        d = canonical_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ArahError) as e:
        raise _corrupt(f"{STORE_DIR}/{name} is not canonical JSON: {e}") from None
    if type(d) is not dict:
        raise _corrupt(f"{STORE_DIR}/{name} must hold a JSON object")
    return d


# --------------------------------------------------------------------------- values


@dataclass(frozen=True)
class Head:
    """Where HEAD points: ``branch`` (None when detached) and ``commit`` (None while the
    branch is unborn: it has no commit yet)."""

    branch: str | None
    commit: str | None


@dataclass(frozen=True)
class RefLogEntry:
    """One branch update: ``old`` commit id (None when the branch was created) and ``new``,
    when (``time_ns``), who (``author``) and why (``message``)."""

    old: str | None
    new: str
    time_ns: int
    author: str
    message: str


# --------------------------------------------------------------------------- store


class Store:
    """A weight store rooted at ``<project>/.arah`` (see the module docstring).

    Construct with :meth:`init`, :meth:`open` or :meth:`discover`; :meth:`close` (or a
    ``with`` block, or garbage collection) releases its descriptor of ``.arah``. One
    instance may be shared by threads; several processes may use one store at once (ref
    updates serialize on the store's lock).

    Parsed JSON objects are cached per instance (least recently used first out), bounded to
    :data:`CACHE_MAX_ENTRIES` objects and :data:`CACHE_MAX_BYTES` canonical bytes. Caching
    is safe only because objects are immutable: an id names one content forever.
    """

    lock_timeout: float
    """Seconds to wait for the store lock before ``store.locked`` (default
    :data:`LOCK_TIMEOUT`); one deadline covers both the thread lock and the flock."""

    def __init__(self, root: Path, root_fd: int, genesis: str, pin: str) -> None:
        """Internal: use :meth:`open`, :meth:`init` or :meth:`discover`. Takes ownership
        of ``root_fd``, a descriptor of ``root`` opened ``O_DIRECTORY | O_NOFOLLOW``."""
        self._root_fd = root_fd
        self._root = root
        self._genesis = genesis
        self._pin = pin
        st = os.fstat(root_fd)
        self._key = (st.st_dev, st.st_ino)
        self.lock_timeout = LOCK_TIMEOUT
        self._cache: OrderedDict[str, StoreObject] = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.Lock()
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._lock_fd = -1
        self._lock_key: tuple[int, int] | None = None  # (st_dev, st_ino) of LOCK when held
        self._pid = os.getpid()
        self._state = threading.Lock()  # guards _root_fd, _closing and _inflight
        self._closing = False
        self._inflight = 0
        self._local = threading.local()  # per thread: nesting depth of _rootfd
        _install_fork_hook()
        _LIVE.add(self)

    def _drop_inherited_lock(self) -> None:
        """In a forked child: close the child's copy of this store's LOCK descriptor and
        mark it not held. The parent may have been releasing it at the fork (closed, but
        not yet marked): the number is closed only if it still names the LOCK file
        recorded at acquire (a closed number is EBADF, a reused one another file); no
        failure here ever stops the rest of the at-fork reset."""
        fd, key, self._lock_fd = self._lock_fd, self._lock_key, -1
        if fd < 0:
            return
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == key:
                os.close(fd)
        except OSError:
            pass  # EBADF: the parent had already closed it

    def _after_fork(self) -> None:
        """In a forked child (from the at-fork hook): fresh locks, and only the forking
        thread's own running operations counted (the other threads are gone). The cache is
        dropped: another thread may have been changing it at the fork."""
        self._state = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._inflight = getattr(self._local, "depth", 0)
        if self._closing and self._inflight == 0 and self._root_fd >= 0:
            fd, self._root_fd = self._root_fd, -1
            os.close(fd)  # closed meanwhile; only the gone threads were using it

    def __repr__(self) -> str:
        return f"Store({str(self._root)!r})"

    @_maps_os_errors("close the store")
    def close(self) -> None:
        """Release the descriptor of ``.arah``; the instance cannot be used afterwards
        (``store.closed``). Safe while other threads use the instance: operations already
        running finish, and the last of them releases the descriptor, so no operation ever
        uses a closed (or reused) descriptor number."""
        with self._state:
            if self._closing:
                return
            self._closing = True
            if self._inflight:
                return  # the last running operation closes it
            fd, self._root_fd = self._root_fd, -1
        if fd >= 0:
            os.close(fd)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_root_fd", -1) >= 0 and hasattr(self, "_state"):
            self.close()

    @_operation("copy the store")
    def __copy__(self) -> Store:
        """An independent instance on a duplicate of the root descriptor (its own cache
        and lock state); closing either never affects the other."""
        with self._rootfd() as fd:
            dup = os.dup(fd)
        other = type(self)(self._root, dup, self._genesis, self._pin)
        other.lock_timeout = self.lock_timeout
        return other

    def __deepcopy__(self, memo: dict[int, object]) -> Store:
        """Same as :meth:`__copy__` (a store has no state worth deep-copying)."""
        return self.__copy__()

    def __reduce__(self) -> tuple[Any, ...]:
        raise StoreError(
            f"{self!r} cannot be pickled or sent to another process: it holds an open "
            "descriptor of the store",
            code="store.invalid",
            hint="open the store in the child by path (Store.open(project_dir))",
        )

    @contextmanager
    def _rootfd(self) -> Iterator[int]:
        """The root descriptor, kept open (not closed by :meth:`close`) for the block."""
        depth = getattr(self._local, "depth", 0)
        with self._state:
            # A step of an operation already running in this thread may still finish.
            if (self._closing and depth == 0) or self._root_fd < 0:
                raise StoreError(f"{self!r} is closed", code="store.closed", hint="open it again")
            self._inflight += 1
            fd = self._root_fd
        self._local.depth = depth + 1
        try:
            yield fd
        finally:
            self._local.depth = depth
            with self._state:
                self._inflight -= 1
                last = self._closing and self._inflight == 0 and self._root_fd >= 0
                if last:
                    self._root_fd = -1
            if last:
                os.close(fd)

    # ----------------------------------------------------------------- construction

    @classmethod
    @_maps_os_errors("create the store")
    def init(
        cls,
        project_dir: str | os.PathLike[str],
        *,
        initial_branch: str = "main",
        pin: Literal["auto", "all"] = "auto",
    ) -> Store:
        """Create a new store at ``<project_dir>/.arah`` and return it.

        HEAD points at ``initial_branch``, which is unborn until its first commit. ``pin``
        is ``"auto"`` (store values only where a rebuild is not guaranteed) or ``"all"``
        (store every value: more disk, cheaper checkout). Refuses when ``.arah`` exists in
        any form, including a symlink (``store.exists``). The store appears whole or not
        at all: it is built in a temporary directory and renamed into place.
        """
        _require_posix("create a store")
        project = _project_dir(project_dir)
        check_branch(initial_branch)
        if type(pin) is not str or pin not in _PINS:
            raise _invalid(f"pin must be one of {list(_PINS)}, got {pin!r:.80}", "pin")
        target = project / STORE_DIR
        if os.path.lexists(target):
            raise StoreError(
                f"{target} already exists{' (as a symlink)' if target.is_symlink() else ''}; "
                "arah never replaces it",
                code="store.exists",
                path=str(target),
                hint="open the existing store, or remove it first",
            )
        genesis = secrets.token_hex(16)
        staging = project / f"{STORE_DIR}.init-{secrets.token_hex(8)}"
        claimed = False
        try:
            staging.mkdir()
            for sub in ("refs/heads", "logs/refs/heads", "objects/json", "objects/tensor", "tmp"):
                (staging / sub).mkdir(parents=True)
            files = {
                "genesis": canonical_dumps({"created_ns": time.time_ns(), "id": genesis}),
                "config": canonical_dumps({"pin": pin}),
                "HEAD": f"{_REF_PREFIX}{initial_branch}\n",
                "LOCK": "",
                "format": f"{FORMAT}\n",
            }
            for name, text in files.items():
                _io.write_bytes(staging / name, text.encode("utf-8"))
            for d in ("refs", "logs/refs", "objects", "."):
                _io.fsync_dir(staging / d)
            # Claim the name first (mkdir is atomic and refuses anything existing), then
            # rename the finished store over the empty claim.
            try:
                target.mkdir()
            except FileExistsError:
                raise StoreError(
                    f"{target} was created while the store was being initialized",
                    code="store.exists",
                    path=str(target),
                ) from None
            claimed = True
            os.replace(staging, target)
            claimed = False
            _io.fsync_dir(project)
        except BaseException:
            if claimed:
                os.rmdir(target)
            if staging.exists():
                _rmtree(staging)
            raise
        return cls(target, _open_root(target), genesis, pin)

    @classmethod
    @_maps_os_errors("open the store")
    def open(cls, project_dir: str | os.PathLike[str]) -> Store:
        """Open the store at ``<project_dir>/.arah``. Its ``format`` must be
        ``arah-store-v1`` (a newer one raises ``store.unsupported_format``)."""
        root = _project_dir(project_dir) / STORE_DIR
        fd = _open_root(root)
        try:
            gid, pin = _check_store(root, fd)
            return cls(root, fd, gid, pin)
        except BaseException:
            os.close(fd)
            raise

    @classmethod
    @_maps_os_errors("find the store")
    def discover(cls, start: str | os.PathLike[str] = ".") -> Store:
        """Open the store of the nearest directory, from ``start`` up to the file system
        root, that holds ``.arah``."""
        here = _project_dir(start)
        for d in (here, *here.parents):
            if os.path.lexists(d / STORE_DIR):
                return cls.open(d)
        raise _not_found(
            f"no arah store in {here} or any parent directory",
            str(here),
            hint="create one with Store.init (or `arah init`)",
        )

    # ----------------------------------------------------------------- properties

    @property
    def root(self) -> Path:
        """The store directory (``<project>/.arah``)."""
        return self._root

    @property
    def genesis(self) -> str:
        """The store's random 32-hex id, fixed at init (commits record it)."""
        return self._genesis

    @property
    def pin(self) -> str:
        """``"auto"`` or ``"all"``: which values commits store (see :meth:`init`)."""
        return self._pin

    # ----------------------------------------------------------------- traversal

    @contextmanager
    def _at(self, parts: Sequence[str], *, create: bool) -> Iterator[list[int] | None]:
        """Descriptors ``[root, root/p0, root/p0/p1, ...]`` of directory ``.arah/parts``,
        each opened relative to the one before (see :func:`_open_dir`); None when a
        directory is missing (or a file is in the way) and ``create`` is false. All but the
        root are closed when the block ends; the root stays open for it."""
        with self._rootfd() as root:
            fds = [root]
            try:
                for i, name in enumerate(parts):
                    where = f"{STORE_DIR}/{'/'.join(parts[: i + 1])}"
                    fd = _open_dir(fds[-1], name, where, create=create)
                    if fd is None:
                        break
                    fds.append(fd)
                yield fds if len(fds) == len(parts) + 1 else None
            finally:
                for fd in fds[1:]:
                    os.close(fd)

    def _read_at(
        self,
        parts: Sequence[str],
        name: str,
        limit: int,
        what: str,
        oid: str | None = None,
        *,
        dir_ok: bool = False,
    ) -> bytes | None:
        with self._at(parts, create=False) as fds:
            if fds is None:
                return None
            fd = _open_file(fds[-1], name, _READ, what, oid, dir_ok=dir_ok)
            return None if fd is None else _read_fd(fd, limit, what, oid)

    def _regular_at(self, parts: Sequence[str], name: str) -> bool:
        with self._at(parts, create=False) as fds:
            if fds is None:
                return False
            mode = _mode(fds[-1], name)
            return mode is not None and stat.S_ISREG(mode)

    def _object_slot(self, parts: Sequence[str], name: str, oid: str) -> os.stat_result | None:
        """The stat of object file ``name`` (symlinks not followed), None if absent. An
        empty directory there is removed (then None); a non-empty one is corruption."""
        with self._at(parts, create=False) as fds:
            if fds is None:
                return None
            try:
                st = os.stat(name, dir_fd=fds[-1], follow_symlinks=False)
            except FileNotFoundError:
                return None
            if not stat.S_ISDIR(st.st_mode):
                return st
            try:
                os.rmdir(name, dir_fd=fds[-1])
            except OSError:
                raise _corrupt(f"object {oid} is a non-empty directory", oid) from None
            return None

    # ----------------------------------------------------------------- lock

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the store's exclusive lock (``fcntl.flock`` on ``LOCK``) for the block.

        Re-entrant within a thread on one instance. Other threads of this instance wait on
        a thread lock, other processes on the flock, both within one :attr:`lock_timeout`
        deadline (then ``store.locked``). A second instance of the same store in the same
        thread raises ``store.locked`` at once (waiting would never end). The kernel
        releases the flock when the holder exits or is killed. A child forked inside the
        block does not keep the lock: the at-fork hook (see the module docstring) closes
        the child's copy of the descriptor, and the child waits for the flock like any
        other process.
        """
        flock = _require_posix("lock the store")
        deadline = time.monotonic() + self.lock_timeout
        pid = os.getpid()
        if self._pid != pid:  # a forked child: the parent's lock state is not ours
            self._thread_lock = threading.RLock()
            self._lock_depth = 0
            self._pid = pid
        thread_lock = self._thread_lock
        if not thread_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise self._locked_error()
        try:
            if self._lock_depth > 0 and self._lock_fd >= 0:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            held = _held_keys()
            if self._key in held:
                raise StoreError(
                    f"this thread already holds the lock of {self._root} through another "
                    "Store instance; waiting for it would never end",
                    code="store.locked",
                    path=str(self._root / "LOCK"),
                    hint="use the instance that holds the lock",
                )
            self._acquire_flock(flock, deadline)
            held.add(self._key)
            self._lock_depth = 1
            try:
                yield
            finally:
                self._lock_depth = 0
                held.discard(self._key)
                self._release_lock_fd()
        finally:
            thread_lock.release()

    def _acquire_flock(self, flock: ModuleType, deadline: float) -> None:
        """Open ``LOCK`` and take the flock before ``deadline``, as ``self._lock_fd``.

        The descriptor is tracked as held (``_lock_fd``, with the file's identity in
        ``_lock_key``) before the first flock call, so a fork at any moment after the flock
        succeeds finds it and the child drops its copy; on failure it is released. A fork by
        another thread between the open and the tracking (the parent's fork generation
        moved) could leave an untracked copy in a child, which would keep the flock alive:
        that descriptor is closed unused and the open repeated."""
        while True:
            generation = _fork_generation
            try:
                with self._rootfd() as root:
                    fd = _open_file(root, "LOCK", _RW_CREATE, f"{STORE_DIR}/LOCK")
            except OSError as e:
                raise _os_error(e, "open the store lock") from e
            assert fd is not None  # O_CREAT
            try:
                st = os.fstat(fd)
            except BaseException:
                os.close(fd)
                raise
            self._lock_key = (st.st_dev, st.st_ino)
            self._lock_fd = fd
            if _fork_generation == generation:
                break
            self._release_lock_fd()
        try:
            delay = 0.001
            while True:
                try:
                    flock.flock(fd, flock.LOCK_EX | flock.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise self._locked_error() from None
                    time.sleep(delay)
                    delay = min(delay * 2, 0.05)
                except OSError as e:
                    raise _os_error(e, "lock the store") from e
        except BaseException:
            self._release_lock_fd()
            raise

    def _release_lock_fd(self) -> None:
        """Close the LOCK descriptor (releasing the flock), then mark it not held. In this
        order a fork at any moment still finds it tracked: the child's at-fork hook closes
        its copy if it is still the LOCK file (see :meth:`_drop_inherited_lock`)."""
        fd = self._lock_fd
        if fd >= 0:  # -1 in a child whose at-fork hook already closed it
            try:
                os.close(fd)  # closing the only descriptor releases the flock
            finally:
                self._lock_fd = -1

    def _locked_error(self) -> StoreError:
        return StoreError(
            f"the store {self._root} stayed locked for {self.lock_timeout} s",
            code="store.locked",
            path=str(self._root / "LOCK"),
            hint="another process (or thread) holds the store lock; retry, or stop it",
        )

    # ----------------------------------------------------------------- JSON objects

    @staticmethod
    def _json_loc(oid: str) -> tuple[tuple[str, ...], str]:
        return ("objects", "json", oid[:2]), oid[2:]

    @staticmethod
    def _tensor_loc(oid: str) -> tuple[tuple[str, ...], str]:
        return ("objects", "tensor", oid[:2]), f"{oid[2:]}.safetensors"

    def _install(
        self, parts: Sequence[str], name: str, write: Callable[[str, _io.Opener], object]
    ) -> None:
        """Write via ``write(tmp_name, opener)`` into ``tmp/`` (created read-only), then
        rename onto ``.arah/parts/name`` (atomic) and fsync its directory. The temporary
        file is removed on any failure."""
        tmp = f"{name[:16]}-{secrets.token_hex(8)}"
        with self._at(("tmp",), create=True) as t, self._at(parts, create=True) as d:
            assert t is not None
            assert d is not None
            tmp_fd, dir_fd = t[-1], d[-1]
            try:
                write(tmp, _opener(tmp_fd, 0o444))
                os.replace(tmp, name, src_dir_fd=tmp_fd, dst_dir_fd=dir_fd)
            except BaseException as e:
                _cleanup(e, [lambda: _unlink(tmp, tmp_fd)])
                raise
            _fsync_dir(dir_fd)

    @_operation("write an object")
    def put_json(self, obj: StoreObject) -> str:
        """Store ``obj`` (a record, tree, commit or changes object) and return its id.

        The bytes are first parsed back (:func:`~arah.store.objects.parse_object`, which
        also enforces the format's size cap), so the store never holds an object it cannot
        read. Idempotent: an existing intact object is left as it is (a damaged one, or a
        symlink, is replaced).
        """
        _require_posix("write to the store")
        if not isinstance(obj, RecordObject | TreeObject | Commit | Changes | ExposureObject):
            raise _invalid(f"put_json takes a store object, got {type(obj).__name__}")
        data = obj.to_bytes()
        oid = obj.oid
        try:
            parsed = parse_object(data, oid)
        except ArahError as e:
            raise StoreError(
                f"refusing to write {type(obj).__name__} {oid}: it does not read back: {e}",
                code="store.invalid",
                path=oid,
            ) from None
        parts, name = self._json_loc(oid)
        try:
            intact = self._read_at(parts, name, len(data), f"object {oid}", oid) == data
        except StoreCorruptError:
            intact = False  # replaced below (the rename replaces a symlink, not its target)
        if not intact:
            self._object_slot(parts, name, oid)  # an empty directory there is removed
            self._install(parts, name, lambda n, op: _io.write_bytes(Path(n), data, op))
        self._remember(oid, parsed, len(data))
        return oid

    @_operation("look up an object")
    def has_json(self, oid: str) -> bool:
        """Whether a JSON object file ``oid`` exists (its content is not checked; a
        symlinked directory on the way is corruption)."""
        _check_oid(oid)
        return self._regular_at(*self._json_loc(oid))

    @_operation("read an object")
    def get_json(self, oid: str) -> StoreObject:
        """The object ``oid``, parsed and verified (the sha256 of its bytes is ``oid``).

        A file over :data:`~arah.store.objects.OBJECT_MAX_BYTES` is refused unread. A
        missing object raises ``store.not_found``, a damaged one
        :class:`StoreCorruptError`, one written by a newer arah
        ``store.unsupported_format``. Use :meth:`commit`, :meth:`tree`, :meth:`record` or
        :meth:`changes` to read a known type (with its own, smaller size cap).
        """
        return self._get_json(oid, None)

    def _get_json(self, oid: str, expect: type[_T] | None) -> StoreObject:
        _check_oid(oid)
        with self._cache_lock:
            hit = self._cache.get(oid)
            if hit is not None:
                self._cache.move_to_end(oid)
        if hit is None:
            limit = OBJECT_MAX_BYTES if expect is None else FORMAT_MAX_BYTES[expect.FORMAT]
            parts, name = self._json_loc(oid)
            data = self._read_at(parts, name, limit, f"object {oid}", oid)
            if data is None:
                raise _not_found(f"object {oid} is not in the store", oid)
            hit = parse_object(data, oid)
            self._remember(oid, hit, len(data))
        if expect is not None and not isinstance(hit, expect):
            raise StoreError(
                f"object {oid} is a {type(hit).__name__}, not a {expect.__name__}",
                code="store.wrong_type",
                path=oid,
            )
        return hit

    def _remember(self, oid: str, obj: StoreObject, size: int) -> None:
        if size > CACHE_MAX_BYTES:
            return
        with self._cache_lock:
            if oid in self._cache:
                self._cache.move_to_end(oid)
                return
            self._cache[oid] = obj
            self._cache_bytes += size
            while len(self._cache) > CACHE_MAX_ENTRIES or self._cache_bytes > CACHE_MAX_BYTES:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= len(old.to_bytes())

    # ----------------------------------------------------------------- tensors

    @_operation("write a tensor")
    def put_tensor(self, t: torch.Tensor) -> str:
        """Store tensor ``t`` (any device; written chunk by chunk) and return its id,
        :func:`arah.digest` of ``t``.

        Idempotent: an existing regular file of exactly the expected size (header plus
        data) is left as it is, without re-hashing it (damage inside it is found by
        ``get_tensor(verify=True)`` and fsck). Anything else at the path (a short file, a
        symlink, an empty directory) is replaced.
        """
        _require_posix("write to the store")
        if not isinstance(t, torch.Tensor):
            raise _invalid(f"put_tensor takes a torch.Tensor, got {type(t).__name__}")
        oid = digest(t)
        entries: list[_io.Entry] = [("tensor", lambda: t, oid)]
        header, _ = _io.st_header(entries, _io.fail_store)
        size = 8 + len(header) + t.numel() * t.element_size()
        parts, name = self._tensor_loc(oid)
        st = self._object_slot(parts, name, oid)  # an empty directory there is removed
        if st is not None and stat.S_ISREG(st.st_mode) and st.st_size == size:
            return oid
        self._install(
            parts, name, lambda n, op: _io.write_safetensors(Path(n), entries, _io.fail_store, op)
        )
        return oid

    @_operation("look up a tensor")
    def has_tensor(self, oid: str) -> bool:
        """Whether tensor blob ``oid`` exists (its content is not checked; a symlinked
        directory on the way is corruption)."""
        _check_oid(oid)
        return self._regular_at(*self._tensor_loc(oid))

    @_operation("read a tensor")
    def get_tensor(self, oid: str, *, verify: bool = True) -> torch.Tensor:
        """Tensor blob ``oid``, on the CPU.

        Read through the checked descriptor itself (``pread`` and ``mmap``, never by path).
        The file must be exactly what :meth:`put_tensor` writes: one tensor, key
        ``"tensor"``, arah's safetensors metadata, the canonical header for its dtype and
        shape, and the data filling the rest of the file. With ``verify`` (the default) its
        digest must be ``oid``. A missing blob raises ``store.not_found``, a damaged one (or
        a symlink or special file on its path) :class:`StoreCorruptError`.
        """
        _check_oid(oid)
        if type(verify) is not bool:
            raise _invalid(f"verify must be a bool, got {verify!r:.40}")
        parts, name = self._tensor_loc(oid)
        what = f"tensor object {oid}"
        with self._at(parts, create=False) as fds:
            fd = None if fds is None else _open_file(fds[-1], name, _READ, what, oid)
        if fd is None:
            raise _not_found(f"{what} is not in the store", oid)
        try:
            t = _read_blob(fd, what, oid)
        finally:
            os.close(fd)
        if verify and digest(t) != oid:
            raise _corrupt(f"{what}: its value's digest is not its id (the blob is damaged)", oid)
        return t

    # ----------------------------------------------------------------- refs and HEAD

    def _read_ref(self, branch: str) -> str | None:
        parts, name = _loc(_REFS, branch)
        # A directory at the name is a directory of branches (``a`` when ``a/b`` exists).
        data = self._read_at(parts, name, _SMALL, f"branch {branch!r}", dir_ok=True)
        if data is None:
            return None
        text = data.decode("ascii", errors="replace")
        if not (text.endswith("\n") and HEX64_RE.fullmatch(text[:-1])):
            raise _corrupt(f"branch {branch!r} must hold a 64-hex commit id, got {text[:80]!r}")
        return text[:-1]

    def _read_head(self) -> tuple[str | None, str | None]:
        """(branch, detached commit): exactly one is set."""
        with self._rootfd() as root:
            data = _read_root_file(root, "HEAD", "HEAD")
        if data is None:
            raise _corrupt(f"{self._root} has no HEAD file")
        text = data.decode("utf-8", errors="replace")
        if text.endswith("\n"):
            body = text[:-1]
            if body.startswith(_REF_PREFIX):
                name = body[len(_REF_PREFIX) :]
                try:
                    return check_branch(name), None
                except StoreError:
                    pass
            elif HEX64_RE.fullmatch(body):
                return None, body
        raise _corrupt(f"HEAD must be 'ref: refs/heads/<branch>' or a commit id, got {text[:80]!r}")

    @_operation("read HEAD")
    def head(self) -> Head:
        """Where HEAD points (see :class:`Head`)."""
        branch, detached = self._read_head()
        if branch is None:
            return Head(None, detached)
        return Head(branch, self._read_ref(branch))

    @_operation("move HEAD")
    def set_head(self, target: str) -> None:
        """Point HEAD at branch ``target``, or detach it at commit id ``target`` (a full
        64-hex id of an existing commit). A branch must exist, except HEAD's own branch
        while it is unborn. A failure after HEAD moved raises ``store.durability``."""
        _require_posix("write to the store")
        branch: str | None = None
        if type(target) is str and HEX64_RE.fullmatch(target):
            self.commit(target)
            text = f"{target}\n"
        else:
            branch = check_branch(target)
            text = f"{_REF_PREFIX}{branch}\n"
        with self.locked(), _as_layout_error("HEAD"):
            unborn_head = self._read_head()[0] == branch
            if branch is not None and self._read_ref(branch) is None and not unborn_head:
                raise _not_found(
                    f"branch {branch!r} does not exist",
                    branch,
                    hint="create it with create_branch first",
                )
            with self._rootfd() as root:
                _replace_at(root, "HEAD", text.encode("utf-8"))
                _after_move(f"HEAD DID move to {text.strip()!r}", lambda: _fsync_dir(root))

    def _all_branches(self) -> list[str]:
        """Every branch name with a ref file (nested directories walked through
        descriptors; a symlink or a special file is corruption; temporary ``.tmp-`` files
        and empty directories are skipped)."""
        out: list[str] = []

        def walk(dfd: int, prefix: str) -> None:
            with os.scandir(dfd) as it:
                entries = [(e.name, e.is_symlink(), e.is_dir(follow_symlinks=False),
                            e.is_file(follow_symlinks=False)) for e in it]  # fmt: skip
            for ename, is_link, is_dir, is_file in sorted(entries):
                where = f"{STORE_DIR}/refs/heads/{prefix}{ename}"
                if is_link:
                    raise _corrupt(f"{where} is a symlink; refs are never symlinks")
                if ".tmp-" in ename:
                    continue  # a ref update in progress (or one a crash left behind)
                if is_dir:
                    sub = _open_dir(dfd, ename, where, create=False)
                    if sub is None:
                        continue  # removed meanwhile
                    try:
                        walk(sub, f"{prefix}{ename}/")
                    finally:
                        os.close(sub)
                    continue
                if not is_file:
                    raise _corrupt(f"{where} is not a regular file")
                try:
                    check_branch(f"{prefix}{ename}")
                except StoreError:
                    raise _corrupt(f"{where} is not a branch name") from None
                out.append(f"{prefix}{ename}")

        with self._at(_REFS, create=False) as fds:
            if fds is None:
                raise _corrupt(f"{self._root}/refs/heads is missing")
            walk(fds[-1], "")
        return out

    @_operation("list branches")
    def branches(self) -> dict[str, str | None]:
        """Every branch and its commit, sorted by name; HEAD's branch is listed with None
        while it is unborn."""
        out: dict[str, str | None] = {n: self._read_ref(n) for n in self._all_branches()}
        branch, _ = self._read_head()
        if branch is not None and branch not in out:
            out[branch] = None
        return dict(sorted(out.items()))

    def _check_new_name(self, name: str) -> None:
        """A new branch may not differ only in case from a branch (or branch directory),
        and may not be a directory of branches or sit inside a branch (as in git). Then
        what a crash left on its path is removed (the caller holds the lock): empty
        directories and stray ``.tmp-`` files under ``refs/heads``, and reflogs without a
        ref under ``logs/refs/heads``."""
        existing = self._all_branches()
        head = self._read_head()[0]
        if head is not None and head not in existing:
            existing.append(head)
        spelled: dict[str, str] = {}
        branch_keys = {e.casefold() for e in existing}
        dir_keys: set[str] = set()
        for e in existing:
            for p in _prefixes(e):
                spelled.setdefault(p.casefold(), p)
            dir_keys.update(p.casefold() for p in _prefixes(e)[:-1])
        for p in _prefixes(name):
            other = spelled.get(p.casefold())
            if other is not None and other != p:
                raise _bad_name(
                    name,
                    f"differs only in case from {other!r}, which exists (one file on "
                    "case-insensitive file systems)",
                )
        if name.casefold() in dir_keys:
            raise _bad_name(name, "is a directory of existing branches (as in git)")
        for p in _prefixes(name)[:-1]:
            if p.casefold() in branch_keys:
                raise _bad_name(name, f"would sit inside branch {p!r} (as in git)")
        segs = name.split("/")
        self._clear_leftovers(_REFS, segs, _stray_ref_tmp)
        self._clear_leftovers(_LOGS, segs, _orphan_reflog)

    def _clear_leftovers(
        self,
        base: tuple[str, ...],
        segs: list[str],
        removable: Callable[[int, str], bool],
        *,
        target: str = "new branch",
    ) -> None:
        """Remove crash leftovers on the path of ``segs`` under ``base``: a ``removable``
        file at a prefix or at the name, and the subtree at the name when it holds only
        ``removable`` files and directories. Anything else raises ``store.layout``."""
        with self._at(base, create=False) as fds:
            if fds is None:
                raise _corrupt(f"{STORE_DIR}/{'/'.join(base)} is missing")
            dfd = fds[-1]
            opened: list[int] = []
            try:
                for i, seg in enumerate(segs):
                    where = f"{STORE_DIR}/{'/'.join((*base, *segs[: i + 1]))}"
                    mode = _mode(dfd, seg)
                    if mode is None:
                        return
                    if stat.S_ISREG(mode) and removable(dfd, seg):
                        _unlink(seg, dfd)
                        _fsync_dir(dfd)
                        return
                    if stat.S_ISDIR(mode):
                        if i == len(segs) - 1:
                            _remove_tree(dfd, seg, where, removable, target=target)
                            return
                        sub = _open_dir(dfd, seg, where, create=False)
                        if sub is None:
                            return
                        opened.append(sub)
                        dfd = sub
                        continue
                    if stat.S_ISLNK(mode):
                        raise _corrupt(f"{where} is a symlink; arah never follows one")
                    raise _layout(f"{where} is in the way of the {target}", where)
            finally:
                for fd in opened:
                    os.close(fd)

    @_operation("update a branch")
    def update_ref(
        self, branch: str, new: str, *, expected: str | None, author: str, message: str
    ) -> None:
        """Set ``branch`` to commit ``new`` if it is now ``expected`` (compare-and-swap).

        ``expected=None`` means the branch must not exist yet. Any other current value
        raises :class:`~arah.errors.StoreConflictError` naming both ids, and nothing
        changes. ``new`` must be an existing commit; ``author`` is at most
        :data:`AUTHOR_MAX` and ``message`` :data:`MESSAGE_MAX` characters. Under the store
        lock: the reflog's directories are prepared and its line appended and fsynced (a
        new reflog's first line: written in tmp/, fsynced and renamed into place), then
        the ref's directories are prepared and the ref written to a temporary file, fsynced
        and renamed into place, then its directory is fsynced. A failure (or an interrupt,
        then re-raised) before the rename takes the reflog line back; one after it raises
        ``store.durability`` (the ref did move). A full disk raises ``store.io``; a file or
        directory in the way ``store.layout``.
        """
        _require_posix("update a ref")
        check_branch(branch)
        _check_oid(new, "new")
        if expected is not None:
            _check_oid(expected, "expected")
        author = _field(author, "author", AUTHOR_MAX)
        message = _field(message, "message", MESSAGE_MAX)
        self.commit(new)
        with self.locked(), _as_layout_error(branch):
            current = self._cas(branch, expected)
            if current is None:
                self._check_new_name(branch)
            lparts, lname = _loc(_LOGS, branch)
            rparts, rname = _loc(_REFS, branch)
            self._move_ref(
                (lparts, lname),
                (rparts, rname),
                current,
                new,
                author=author,
                message=message,
                what=f"branch {branch!r}",
                reread=lambda: self._read_ref(branch),
            )

    def _move_ref(
        self,
        log: tuple[Sequence[str], str],
        ref: tuple[Sequence[str], str],
        current: str | None,
        new: str,
        *,
        author: str,
        message: str,
        what: str,
        reread: Callable[[], str | None],
    ) -> None:
        """Move a ref from ``current`` to ``new`` (the caller holds the lock and did the
        compare-and-swap): append the reflog line at ``log`` (directory parts, file name),
        then atomically replace the ref file at ``ref``. A failure before the rename takes
        the reflog line back (``reread`` tells whether the ref did move); one after it
        raises ``store.durability``."""
        lparts, lname = log
        rparts, rname = ref
        line = (
            f"{current or _ZERO} {new} {time.time_ns()} {_escape(author)}\t{_escape(message)}\n"
        ).encode()
        with self._at(lparts, create=True) as ld:
            assert ld is not None
            log_fd = ld[-1]
            # The reflog's size before this line, recorded before any byte of it is
            # written (0: this update creates the reflog), so any failure or interrupt
            # from here on can take the line back.
            before: list[int] = []
            moved = False

            def undo() -> None:
                if not before:
                    return  # nothing was written
                if current != new:
                    try:
                        now = reread()
                    except (StoreError, OSError):
                        now = None  # unreadable (the failure itself): it did not move
                    if now == new:
                        return  # the ref did move (an interrupt right after the rename)
                _truncate_at(log_fd, lname, before[0])

            try:
                if _mode(log_fd, lname) is None:
                    # The first line (a new branch: the cleanup above proved the path
                    # free) is written whole into tmp/ and renamed into place, so a
                    # crash never leaves an empty or torn reflog at its final name.
                    before.append(0)
                    with self._at(("tmp",), create=True) as t:
                        assert t is not None
                        _create_log(t[-1], log_fd, lname, line)
                else:
                    _append_log(log_fd, lname, line, f"reflog of {what}", before)
                with self._at(rparts, create=True) as rd:
                    assert rd is not None
                    ref_fd = rd[-1]
                    _replace_at(ref_fd, rname, f"{new}\n".encode())
                    moved = True
                    _after_move(f"{what} DID move to {new}", lambda: _fsync_dir(ref_fd))
            except BaseException as e:
                if not moved:
                    _cleanup(e, [undo])
                raise

    def _cas(self, branch: str, expected: str | None) -> str | None:
        current = self._read_ref(branch)
        if current != expected:
            raise StoreConflictError(
                f"branch {branch!r} is at {current or '(no branch)'}, but the update expected "
                f"{expected or '(no branch)'}",
                path=branch,
                hint="another writer moved it; re-read the branch and retry from its commit",
            )
        return current

    @_operation("create a branch")
    def create_branch(self, name: str, start: str | None = None, *, author: str) -> str:
        """Create branch ``name`` at revision ``start`` (HEAD's commit when None) and return
        its commit; an existing branch raises :class:`~arah.errors.StoreConflictError`."""
        check_branch(name)
        label = "HEAD" if start is None else start
        oid = self.resolve(label)
        self.update_ref(
            name,
            oid,
            expected=None,
            author=author,
            message=f"branch: created from {label}"[:MESSAGE_MAX],
        )
        return oid

    @_operation("delete a branch")
    def delete_branch(self, name: str, *, expected: str, author: str) -> None:
        """Delete branch ``name`` if it is at ``expected`` (compare-and-swap), with its
        reflog (as git does), and prune the directories that leaves empty. HEAD's own
        branch cannot be deleted (``store.head``). The reflog's path is checked before the
        ref is touched; a failure after the ref file is gone raises ``store.durability``."""
        _require_posix("delete a branch")
        check_branch(name)
        _check_oid(expected, "expected")
        _field(author, "author", AUTHOR_MAX)
        with self.locked(), _as_layout_error(name):
            if self._read_head()[0] == name:
                raise StoreError(
                    f"branch {name!r} is checked out (HEAD points at it)",
                    code="store.head",
                    path=name,
                    hint="switch HEAD to another branch first",
                )
            self._cas(name, expected)
            lparts, lname = _loc(_LOGS, name)
            rparts, rname = _loc(_REFS, name)
            with self._at(lparts, create=False) as ld, self._at(rparts, create=False) as rd:
                lmode = None if ld is None else _mode(ld[-1], lname)
                if lmode is not None and stat.S_ISLNK(lmode):
                    raise _corrupt(f"the reflog of {name!r} is a symlink; arah never follows one")
                if lmode is not None and not stat.S_ISREG(lmode):
                    raise _layout(f"the reflog of {name!r} is not a regular file", name)
                if rd is None:
                    raise _corrupt(f"branch {name!r} vanished under the lock")
                os.unlink(rname, dir_fd=rd[-1])

                def finish() -> None:
                    assert rd is not None
                    _fsync_dir(rd[-1])
                    if ld is not None:
                        _unlink(lname, ld[-1])
                        _fsync_dir(ld[-1])
                        _prune(ld, lparts, len(_LOGS))
                    _prune(rd, rparts, len(_REFS))

                _after_move(f"branch {name!r} WAS deleted (it was {expected})", finish)

    @_operation("read a reflog")
    def reflog(self, branch: str, limit: int = 50) -> list[RefLogEntry]:
        """The last ``limit`` (at most :data:`REFLOG_MAX_LIMIT`) updates of ``branch``,
        newest first (empty if it has none). Reads only the end of the log: at most
        ``limit + 1`` maximal lines of bytes."""
        check_branch(branch)
        if type(limit) is not int or not 1 <= limit <= REFLOG_MAX_LIMIT:
            raise _invalid(f"limit must be an int in [1, {REFLOG_MAX_LIMIT}], got {limit!r:.40}")
        parts, name = _loc(_LOGS, branch)
        return self._read_reflog(parts, name, limit, f"reflog of {branch!r}", dir_ok=True)

    def _read_reflog(
        self, parts: Sequence[str], name: str, limit: int, where: str, *, dir_ok: bool = False
    ) -> list[RefLogEntry]:
        """The last ``limit`` lines of the reflog ``name`` in ``.arah/parts``, newest first."""
        with self._at(parts, create=False) as fds:
            fd = None if fds is None else _open_file(fds[-1], name, _READ, where, dir_ok=dir_ok)
        if fd is None:
            return []
        try:
            lines = _tail_lines(fd, limit, where)
        finally:
            os.close(fd)
        out: list[RefLogEntry] = []
        for raw in reversed(lines):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise _corrupt(f"{where}: a line is not UTF-8") from None
            m = _REFLOG_LINE.fullmatch(text)
            if m is None or m.group(2) == _ZERO:
                raise _corrupt(f"{where}: malformed line {text[:120]!r}")
            old, new, when, who, why = m.groups()
            out.append(
                RefLogEntry(
                    None if old == _ZERO else old,
                    new,
                    int(when),
                    _unescape(who, where),
                    _unescape(why, where),
                )
            )
        return out

    # ----------------------------------------------------------------- revisions

    @_operation("resolve a revision")
    def resolve(self, rev: str) -> str:
        """The commit id ``rev`` names: ``HEAD``, a branch, a full id, a unique id prefix of
        at least 7 hex digits, each optionally followed by ``~N`` steps (``~`` alone is
        ``~1``) along first parents."""
        if type(rev) is not str:
            raise _invalid(f"a revision must be a string, got {type(rev).__name__}")
        m = _REV_RE.fullmatch(rev)
        if m is None:
            raise StoreError(
                f"{rev!r:.120} is not a revision", code="store.bad_revision", path=rev[:120]
            )
        oid = self._resolve_base(m["base"])
        self.commit(oid)
        for step in m["steps"].split("~")[1:]:
            for _ in range(int(step) if step else 1):
                parents = self.commit(oid).parents
                if not parents:
                    raise StoreError(
                        f"{rev!r:.120} goes past the root commit {oid}",
                        code="store.bad_revision",
                        path=rev[:120],
                    )
                oid = parents[0]
        return oid

    def _resolve_base(self, base: str) -> str:
        if base == "HEAD":
            h = self.head()
            if h.commit is None:
                raise StoreError(
                    f"HEAD's branch {h.branch!r} has no commit yet",
                    code="store.unborn",
                    path="HEAD",
                    hint="commit first",
                )
            return h.commit
        if HEX64_RE.fullmatch(base):
            if not self.has_json(base):
                raise _not_found(f"commit {base} is not in the store", base)
            return base
        if _ID_LIKE.fullmatch(base):
            return self._resolve_prefix(base)
        try:
            check_branch(base)
        except StoreError:
            raise StoreError(
                f"{base!r:.120} is not HEAD, a branch or a commit id (prefix)",
                code="store.bad_revision",
                path=base[:120],
            ) from None
        oid = self._read_ref(base)
        if oid is None:
            raise StoreError(
                f"{base!r} is not a branch, and not an id prefix of at least {_MIN_PREFIX} "
                "hex digits",
                code="store.bad_revision",
                path=base,
            )
        return oid

    def _resolve_prefix(self, prefix: str) -> str:
        rest = prefix[2:]
        names: list[str] = []
        with self._at(("objects", "json", prefix[:2]), create=False) as fds:
            if fds is not None:
                with os.scandir(fds[-1]) as it:
                    names = [
                        e.name
                        for e in it
                        if e.name.startswith(rest)
                        and len(e.name) == 62
                        and HEX64_RE.fullmatch(prefix[:2] + e.name)
                    ]
        if not names:
            raise StoreError(
                f"no object id starts with {prefix!r}", code="store.bad_revision", path=prefix
            )
        if len(names) > 1:
            shown = ", ".join(prefix[:2] + n[:14] for n in sorted(names)[:5])
            raise StoreError(
                f"{prefix!r} is a prefix of {len(names)} object ids ({shown}...)",
                code="store.ambiguous",
                path=prefix,
                hint="give more hex digits",
            )
        return prefix[:2] + names[0]

    # ----------------------------------------------------------------- history

    @_operation("read a commit")
    def commit(self, oid: str) -> Commit:
        """Commit ``oid`` (``store.wrong_type`` if ``oid`` is another kind of object)."""
        c = self._get_json(oid, Commit)
        assert isinstance(c, Commit)
        return c

    @_operation("read a record")
    def record(self, oid: str) -> RecordObject:
        """Record object ``oid``."""
        r = self._get_json(oid, RecordObject)
        assert isinstance(r, RecordObject)
        return r

    @_operation("read a tree")
    def tree(self, oid: str) -> TreeObject:
        """Tree object ``oid``."""
        t = self._get_json(oid, TreeObject)
        assert isinstance(t, TreeObject)
        return t

    @_operation("read a changes object")
    def changes(self, oid: str) -> Changes:
        """Changes object ``oid``."""
        c = self._get_json(oid, Changes)
        assert isinstance(c, Changes)
        return c

    # ----------------------------------------------------------------- exposure log

    @_operation("write an exposure object")
    def put_exposure(self, obj: ExposureObject) -> str:
        """Store ``obj`` (an :class:`~arah.store.objects.ExposureObject`) and return its id."""
        if not isinstance(obj, ExposureObject):
            raise _invalid(f"put_exposure takes an ExposureObject, got {type(obj).__name__}")
        return self.put_json(obj)

    @_operation("read an exposure object")
    def exposure(self, oid: str) -> ExposureObject:
        """Exposure object ``oid`` (``store.wrong_type`` if ``oid`` is another object kind)."""
        e = self._get_json(oid, ExposureObject)
        assert isinstance(e, ExposureObject)
        return e

    def _read_exposure_ref(self) -> str | None:
        data = self._read_at(_EXPOSURE_REF_PARTS, _EXPOSURE_REF_NAME, _SMALL, _EXPOSURE_REF)
        if data is None:
            return None
        text = data.decode("ascii", errors="replace")
        if not (text.endswith("\n") and HEX64_RE.fullmatch(text[:-1])):
            raise _corrupt(
                f"{_EXPOSURE_REF} must hold a 64-hex exposure object id, got {text[:80]!r}",
                _EXPOSURE_REF,
            )
        return text[:-1]

    @_operation("read the exposure ref")
    def exposure_head(self) -> str | None:
        """The current ``refs/arah/exposure`` object id, or None if not yet created."""
        return self._read_exposure_ref()

    @_operation("update the exposure ref")
    def update_exposure_ref(
        self,
        expected_old: str | None,
        new_oid: str,
        *,
        author: str = "arah",
        message: str = "exposure: update",
    ) -> None:
        """Advance ``refs/arah/exposure`` to ``new_oid`` if it is now ``expected_old`` (CAS).

        ``new_oid`` must be a stored :class:`~arah.store.objects.ExposureObject` whose
        ``parent`` is exactly ``expected_old`` (``store.invalid`` otherwise; a missing
        parent is ``store.not_found``) and whose canonicalizer matches its parent's, so the
        ref only ever moves one batch forward along a linear chain. ``expected_old=None``
        requires the ref not to exist yet. Any other current value raises
        :class:`~arah.errors.StoreConflictError` (``store.conflict``) and nothing changes.
        The update is written exactly like :meth:`update_ref`: under the store lock, the
        reflog line is appended to ``logs/refs/arah/exposure`` and fsynced, then the ref is
        replaced atomically (temporary file, fsync, rename, directory fsync).
        """
        _require_posix("update the exposure ref")
        _check_oid(new_oid, "new_oid")
        if expected_old is not None:
            _check_oid(expected_old, "expected_old")
        author = _field(author, "author", AUTHOR_MAX)
        message = _field(message, "message", MESSAGE_MAX)
        obj = self.exposure(new_oid)
        if obj.parent is not None:
            parent = self.exposure(obj.parent)
            if parent.canonicalize != obj.canonicalize:
                raise _invalid(
                    f"exposure object {new_oid} changes the canonicalizer from "
                    f"{parent.canonicalize!r} to {obj.canonicalize!r}",
                    new_oid,
                )
        if obj.parent != expected_old:
            raise _invalid(
                f"exposure object {new_oid} has parent {obj.parent or '(none)'}, so it does "
                f"not extend {expected_old or 'an empty exposure log'}",
                new_oid,
            )
        with self.locked(), _as_layout_error(_EXPOSURE_REF):
            current = self._read_exposure_ref()
            if current != expected_old:
                raise StoreConflictError(
                    f"{_EXPOSURE_REF} is at {current or '(none)'}, but the update expected "
                    f"{expected_old or '(none)'}",
                    path=_EXPOSURE_REF,
                    hint="another writer updated the exposure log; reload and retry",
                )
            if current is None:
                # a reflog a crash left without its ref (never anything else) is removed
                self._clear_leftovers(
                    _LOGS[:-1],
                    list(_EXPOSURE_SEGS),
                    _orphan_reflog,
                    target="exposure reflog",
                )
            self._move_ref(
                (_EXPOSURE_LOG_PARTS, _EXPOSURE_REF_NAME),
                (_EXPOSURE_REF_PARTS, _EXPOSURE_REF_NAME),
                current,
                new_oid,
                author=author,
                message=message,
                what=repr(_EXPOSURE_REF),
                reread=self._read_exposure_ref,
            )

    @_operation("read the exposure reflog")
    def exposure_reflog(self, limit: int = 50) -> list[RefLogEntry]:
        """The last ``limit`` (at most :data:`REFLOG_MAX_LIMIT`) updates of
        ``refs/arah/exposure``, newest first (empty if it has none)."""
        if type(limit) is not int or not 1 <= limit <= REFLOG_MAX_LIMIT:
            raise _invalid(f"limit must be an int in [1, {REFLOG_MAX_LIMIT}], got {limit!r:.40}")
        return self._read_reflog(
            _EXPOSURE_LOG_PARTS, _EXPOSURE_REF_NAME, limit, f"reflog of {_EXPOSURE_REF!r}"
        )

    @_operation("read a tree")
    def flat_tree(self, tree_oid: str) -> dict[str, TreeEntry]:
        """Every tensor under tree ``tree_oid``: ``{dotted name: TreeEntry}``, sorted."""
        out: dict[str, TreeEntry] = {}
        stack: list[tuple[str, str]] = [("", tree_oid)]
        while stack:
            prefix, oid = stack.pop()
            for seg, v in self.tree(oid).entries.items():
                name = f"{prefix}{seg}"
                if isinstance(v, str):
                    stack.append((f"{name}.", v))
                else:
                    out[name] = v
        return dict(sorted(out.items()))

    def import_cache(self) -> ImportCache:
        """A fresh :class:`~arah.recipe.ImportCache` whose resolver is :meth:`get_tensor`
        (keep one per load: it holds every blob it has seen)."""
        return ImportCache(self.get_tensor)

    @_operation("load a record")
    def load_record(self, oid: str, cache: ImportCache) -> WeightRecord:
        """The :class:`~arah.WeightRecord` of record object ``oid``; imported tensors come
        from ``cache`` (see :meth:`import_cache`).

        A construction kind this arah does not know raises ``store.unsupported_format``; a
        missing or damaged imported blob raises the store's own error; any other problem
        :class:`StoreCorruptError`.
        """
        if not isinstance(cache, ImportCache):
            raise _invalid(f"cache must be an ImportCache, got {type(cache).__name__}")
        ro = self.record(oid)
        rec = ro.record
        unknown = sorted(_construction_kinds(rec["recipe"]) - set(registered_kinds()))
        if unknown:
            raise StoreError(
                f"record {oid} uses construction kinds {unknown} that this arah does not know",
                code=UNSUPPORTED_FORMAT,
                path=oid,
                hint="upgrade arah (or import the package that registers those kinds)",
            )
        try:
            return WeightRecord.from_json(rec, resolve_import=cache)
        except ArahError as e:
            cause = _store_cause(e)
            if cause is not None:
                raise cause from None
            raise _corrupt(f"record {oid} does not load: {e}", oid) from None

    @_operation("blame a tensor")
    def blame(self, name: str, index: Sequence[int], *, rev: str = "HEAD") -> HistoryBlame:
        """Blame element ``index`` of tensor ``name`` at revision ``rev`` across history.

        Thin wrapper around :func:`arah.history.blame.blame`.
        """
        from arah.history.blame import blame as _blame

        return _blame(self, name, index, rev=rev)

    def fsck(
        self,
        *,
        full: bool | None = None,
        quick: bool | None = None,
    ) -> FsckReport:
        """Verify this store's integrity without modifying anything on disk.

        Accepts either ``full=...`` (default ``True``) or ``quick=...`` (matching
        ``arah fsck --quick``, where ``quick=True`` maps to ``full=False``). Conflicting
        values for ``full`` and ``quick`` raise :class:`~arah.errors.StoreError`.
        See :func:`arah.store.fsck.fsck`.
        """
        from arah.store.fsck import fsck as _fsck

        return _fsck(self, full=full, quick=quick)

    def commits(self, rev: str = "HEAD", *, limit: int | None = None) -> Iterator[Commit]:
        """Walk first-parent commits starting at ``rev`` (see :func:`arah.history.commits`)."""
        from arah.history.log import commits as _commits

        return _commits(self, rev, limit=limit)

    def log(self, rev: str = "HEAD", *, max_commits: int = 20, max_chars: int = 4000) -> str:
        """Bounded, deterministic commit log from ``rev`` (see :func:`arah.history.log`)."""
        from arah.history.log import log as _log

        return _log(self, rev, max_commits=max_commits, max_chars=max_chars)

    def show(self, rev: str = "HEAD", *, max_chars: int = 4000) -> str:
        """Bounded, deterministic details of commit ``rev`` (see :func:`arah.history.show`)."""
        from arah.history.log import show as _show

        return _show(self, rev, max_chars=max_chars)

    def diff(
        self,
        a: str,
        b: str,
        *,
        values: bool = True,
        budget: EvalBudget | None = None,
        alarm: AlarmPolicy | None = None,
    ) -> Diff:
        """Compare commits ``a`` and ``b`` (see :func:`arah.history.diff`)."""
        from arah.history.diff import diff as _diff

        return _diff(self, a, b, values=values, budget=budget, alarm=alarm)


# --------------------------------------------------------------------------- ref helpers


def _check_store(root: Path, fd: int) -> tuple[str, str]:
    """Check ``format``, ``genesis`` and ``config``; return (genesis id, pin)."""
    fmt = _read_root_file(fd, "format", "the store format file")
    if fmt is None:
        raise _corrupt(f"{root} has no format file (not a store, or init was interrupted)")
    if fmt != _FORMAT_BYTES:
        if _FORMAT_RE.fullmatch(fmt):
            raise StoreError(
                f"{root} has format {fmt.decode().strip()!r}; this arah reads {FORMAT!r}",
                code=UNSUPPORTED_FORMAT,
                path=str(root),
                hint="upgrade arah: the store was written by a newer version",
            )
        raise _corrupt(f"{root}/format must hold {FORMAT!r}, got {fmt[:80]!r}")
    g = _read_json_file(fd, "genesis")
    if set(g) != _GENESIS_KEYS:
        raise _corrupt(f"{root}/genesis needs exactly the keys {sorted(_GENESIS_KEYS)}")
    created, gid = g["created_ns"], g["id"]
    if type(created) is not int or created < 0 or type(gid) is not str:
        raise _corrupt(f"{root}/genesis has invalid values")
    if not _HEX32.fullmatch(gid):
        raise _corrupt(f"{root}/genesis id must be 32 lowercase hex characters")
    c = _read_json_file(fd, "config")
    if set(c) != {"pin"} or type(c["pin"]) is not str:
        raise _corrupt(f"{root}/config must be exactly {{'pin': 'auto' | 'all'}}")
    if c["pin"] not in _PINS:
        raise StoreError(
            f"{root}/config has pin {c['pin'][:80]!r}, which this arah does not know",
            code=UNSUPPORTED_FORMAT,
            path=str(root),
            hint="upgrade arah: the store was written by a newer version",
        )
    return gid, c["pin"]


@contextmanager
def _as_layout_error(name: str) -> Iterator[None]:
    """Turn a raw "is a directory / not a directory / exists" OS error from a ref
    operation into ``store.layout``."""
    try:
        yield
    except _LAYOUT_ERRORS as e:
        raise _layout(f"updating {name!r}: {type(e).__name__}: {e}", name) from e


def _replace_at(dfd: int, name: str, data: bytes) -> None:
    """Write ``data`` to a temporary file in directory ``dfd`` (fsynced) and rename it onto
    ``name``. On failure the temporary file is removed (a cleanup failure is noted on the
    original error, never raised in its place)."""
    tmp = f"{name}.tmp-{secrets.token_hex(8)}"
    try:
        _io.write_bytes(Path(tmp), data, _opener(dfd, 0o644))
        os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
    except BaseException as e:
        _cleanup(e, [lambda: _unlink(tmp, dfd)])
        raise


def _after_move(moved: str, finish: Callable[[], None]) -> None:
    """Run ``finish`` (durability work after a ref already moved). A failure there cannot
    be undone: it raises ``store.durability`` saying what moved; an interrupt (not an
    Exception) is re-raised with that note added."""
    try:
        finish()
    except Exception as e:
        raise StoreError(
            f"{moved}, but making it durable failed: {type(e).__name__}: {e}",
            code="store.durability",
            hint="the change is visible now but may not survive a power loss; check the "
            "disk, then run fsck",
        ) from e
    except BaseException as e:
        e.add_note(f"arah: {moved} (its reflog line is kept); it may not be durable yet")
        raise


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _create_log(tmp_fd: int, dfd: int, name: str, line: bytes) -> None:
    """Create reflog ``name`` in directory ``dfd`` holding just ``line``: written to a new
    file in ``tmp/`` (directory ``tmp_fd``, named ``<name>-<16 hex>`` like every staged
    object) and fsynced, renamed into place, then ``dfd`` and ``tmp_fd`` fsynced. The
    caller holds the lock and has proven the name free. The final name never holds less
    than the whole line; a crash leaves at most a stray file in ``tmp/``, removed on any
    failure here."""
    tmp = f"{name[:16]}-{secrets.token_hex(8)}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _SAFE, 0o644, dir_fd=tmp_fd)
        try:
            _write_all(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp, name, src_dir_fd=tmp_fd, dst_dir_fd=dfd)
    except BaseException as e:
        _cleanup(e, [lambda: _unlink(tmp, tmp_fd)])
        raise
    _fsync_dir(dfd)
    _fsync_dir(tmp_fd)


def _append_log(dfd: int, name: str, line: bytes, where: str, before: list[int]) -> None:
    """Append ``line`` (fsynced) to the existing reflog ``name`` in directory ``dfd``. A
    torn last line (its writer died mid-append, so its ref update never happened) is
    dropped first. The size before the line goes into ``before`` before any byte of it
    is written, so the caller can take it back after any failure or interrupt. A failed
    write raises ``store.io``."""
    fd = _open_file(dfd, name, os.O_RDWR | _SAFE, where)
    if fd is None:
        raise _layout(f"{where} vanished under the lock", where)
    try:
        size = os.fstat(fd).st_size
        if size:
            keep = _last_newline_end(fd, size, where)
            if keep != size:
                os.ftruncate(fd, keep)
                size = keep
        before.append(size)
        os.lseek(fd, size, os.SEEK_SET)
        _write_all(fd, line)
        os.fsync(fd)
    except OSError as e:
        raise StoreError(
            f"cannot write {where}: {type(e).__name__}: {e}",
            code="store.io",
            path=where,
            hint="nothing changed; check free disk space and permissions, then retry",
        ) from e
    finally:
        os.close(fd)


def _truncate_at(dfd: int, name: str, size: int) -> None:
    """Cut reflog ``name`` back to ``size`` bytes (taking back a line), fsynced. Cut back
    to nothing, it is removed: the append that is taken back created it, and an empty file
    is not a reflog (a later branch of that name would find it in the way)."""
    if size == 0:
        mode = _mode(dfd, name)
        if mode is not None and stat.S_ISREG(mode):
            _unlink(name, dfd)
            _fsync_dir(dfd)
        return
    fd = _open_file(dfd, name, os.O_WRONLY | _SAFE, "a reflog")
    if fd is None:
        return
    try:
        os.ftruncate(fd, size)
        os.fsync(fd)
    finally:
        os.close(fd)


def _prune(fds: list[int], parts: Sequence[str], keep: int) -> None:
    """Remove the empty directories ``parts[keep:]`` from the deepest up (``fds[i]`` is the
    descriptor of the parent of ``parts[i]``)."""
    for i in range(len(parts) - 1, keep - 1, -1):
        try:
            os.rmdir(parts[i], dir_fd=fds[i])
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                return
            raise
        _fsync_dir(fds[i])


def _remove_tree(
    dfd: int,
    name: str,
    where: str,
    removable: Callable[[int, str], bool],
    *,
    target: str = "new branch",
) -> None:
    """Remove directory ``name`` in ``dfd`` with its subdirectories and ``removable`` files;
    any other entry raises ``store.layout`` (a symlink: corruption)."""
    sub = _open_dir(dfd, name, where, create=False)
    if sub is None:
        return
    try:
        with os.scandir(sub) as it:
            entries = [
                (e.name, e.is_symlink(), e.is_dir(follow_symlinks=False),
                 e.is_file(follow_symlinks=False)) for e in it
            ]  # fmt: skip
        for ename, is_link, is_dir, is_file in entries:
            w = f"{where}/{ename}"
            if is_link:
                raise _corrupt(f"{w} is a symlink; arah never follows one")
            if is_dir:
                _remove_tree(sub, ename, w, removable, target=target)
            elif is_file and removable(sub, ename):
                _unlink(ename, sub)
            else:
                raise _layout(f"{w} is in the way of the {target}", w)
        _fsync_dir(sub)
    finally:
        os.close(sub)
    os.rmdir(name, dir_fd=dfd)
    _fsync_dir(dfd)


def _stray_ref_tmp(dfd: int, name: str) -> bool:
    """A temporary ref file a crashed writer left: exactly ``<segment>.tmp-<16 hex>``."""
    return _TMP_REF_RE.fullmatch(name) is not None


def _reflog_line_ok(raw: bytes) -> bool:
    """Whether ``raw`` (without its newline) is a syntactically valid reflog line, as
    :meth:`Store.update_ref` writes one."""
    if len(raw) >= _LINE_MAX:
        return False
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    m = _REFLOG_LINE.fullmatch(text)
    return m is not None and m.group(2) != _ZERO


def _reflog_prefix_ok(raw: bytes) -> bool:
    """Whether ``raw`` is a strict prefix of a syntactically valid reflog line (newline
    included), as a writer that died mid-append leaves it: it may end inside an id, the
    time, a field, an escape or a UTF-8 sequence. The empty string is one."""
    if len(raw) >= _LINE_MAX:
        return False
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        text = decoder.decode(raw, final=False)
    except UnicodeDecodeError:
        return False
    if decoder.getstate()[0]:
        # The line was cut inside a multi-byte character: it stands where that character
        # would (an ordinary character: never hex, a digit, a separator or an escape).
        text += "é"
    pos = 0
    for i in range(2):  # the old and the new id, each followed by a space
        part = _HEX_PREFIX.match(text, pos)
        assert part is not None  # {0,64} always matches
        if part.end() == len(text):
            return True
        if part.end() - pos != 64 or text[part.end()] != " ":
            return False
        if i == 1 and part.group() == _ZERO:
            return False
        pos = part.end() + 1
    digits = _DIGITS.match(text, pos)
    assert digits is not None
    if digits.group() and not _TIME_PREFIX.fullmatch(digits.group()):
        return False
    if digits.end() == len(text):
        return True
    if not digits.group() or text[digits.end()] != " ":
        return False
    return _LOG_FIELDS_PREFIX.fullmatch(text, digits.end() + 1) is not None


def _orphan_reflog(dfd: int, name: str) -> bool:
    """Whether file ``name`` in ``dfd`` is a reflog arah left (no ref exists on this path,
    the caller checked): a name in the branch-segment grammar, at least one complete valid
    reflog line, only valid lines, and at most one torn line at the end that is a strict
    prefix of a valid line (a writer died mid-append). Anything else, including an empty
    file or text without a newline, is not arah's and is never deleted."""
    if (
        re.fullmatch(_SEGMENT, name) is None
        or name.endswith(".lock")
        or ".." in name
        or ".tmp-" in name
    ):
        return False
    fd = _open_file(dfd, name, _READ, name)
    if fd is None:
        return False
    try:
        if os.fstat(fd).st_size > _SCAN_MAX:
            return False
    except BaseException:
        os.close(fd)
        raise
    data = _read_fd(fd, _SCAN_MAX, name)
    *lines, torn = data.split(b"\n")
    return bool(lines) and all(map(_reflog_line_ok, lines)) and _reflog_prefix_ok(torn)


def _last_newline_end(fd: int, size: int, where: str) -> int:
    """The offset just past the last newline of the file (0 if the file has none at all).
    Scans back at most :data:`_SCAN_MAX` bytes: a longer stretch without a newline is
    corruption (left for fsck to trim)."""
    pos = size
    while pos > 0:
        if size - pos >= _SCAN_MAX:
            raise _corrupt(f"{where} ends in more than {_SCAN_MAX} bytes without a newline")
        start = max(0, pos - _TAIL_BLOCK)
        block = os.pread(fd, pos - start, start)
        i = block.rfind(b"\n")
        if i >= 0:
            return start + i + 1
        pos = start
    return 0


def _tail_lines(fd: int, limit: int, where: str) -> list[bytes]:
    """The last ``limit`` complete lines (without newlines), oldest first; an unterminated
    last line (an append in progress, or one a crash cut) is not a line. Reads at most
    ``(limit + 1) * _LINE_MAX`` bytes plus one block: a longer stretch without enough
    newlines holds an over-long line, which is corruption."""
    size = os.fstat(fd).st_size
    end = _last_newline_end(fd, size, where)
    budget = (limit + 1) * _LINE_MAX
    chunks: list[bytes] = []
    pos = end
    newlines = 0
    while pos > 0 and newlines <= limit:
        if end - pos > budget:
            raise _corrupt(f"{where}: a line is longer than {_LINE_MAX} bytes")
        start = max(0, pos - _TAIL_BLOCK)
        block = os.pread(fd, pos - start, start)
        chunks.append(block)
        newlines += block.count(b"\n")
        pos = start
    text = b"".join(reversed(chunks))
    lines = text.split(b"\n")[:-1]  # the text ends with a newline
    if pos > 0:
        lines = lines[1:]  # the first piece may be a partial line
    return lines[-limit:]


# --------------------------------------------------------------------------- misc helpers


def _construction_kinds(recipe: object) -> set[str]:
    """Every ``kind`` of a construction node (``{"kind": str, "params": dict}``) in a
    recipe's JSON."""
    kinds: set[str] = set()
    stack = [recipe]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            if set(v) == {"kind", "params"} and isinstance(v["kind"], str):
                kinds.add(v["kind"])
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    return kinds


def _store_cause(e: BaseException) -> StoreError | None:
    """The store error behind a recipe error (a resolver failure that loading wrapped)."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, StoreError):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


def _rmtree(path: Path) -> None:
    """Remove a staging tree this process created (files may be read-only)."""
    for dirpath, dirnames, filenames in os.walk(path, topdown=False):
        for n in filenames:
            os.unlink(os.path.join(dirpath, n))
        for n in dirnames:
            os.rmdir(os.path.join(dirpath, n))
    os.rmdir(path)


_ST_DTYPE_BY_NAME: dict[str, torch.dtype] = {v: k for k, v in _io.ST_DTYPE.items()}
_ST_ITEMSIZE: dict[str, int] = {v: k.itemsize for k, v in _io.ST_DTYPE.items()}
_INT64_LIMIT = 2**63


def _read_blob(fd: int, what: str, oid: str) -> torch.Tensor:
    """The tensor in tensor blob ``fd`` (a regular file), read with ``pread`` and ``mmap``.
    Anything but the exact layout :func:`_io.write_safetensors` produces is corruption."""

    def bad(message: str) -> StoreCorruptError:
        return _corrupt(f"{what}: {message}", oid)

    size = os.fstat(fd).st_size
    if size < 8:
        raise bad(f"is {size} bytes, shorter than a safetensors header")
    (n,) = struct.unpack("<Q", os.pread(fd, 8, 0))
    if n > _io.ST_MAX_HEADER_BYTES or 8 + n > size:
        raise bad(f"declares a {n}-byte header in a {size}-byte file")
    raw = os.pread(fd, n, 8)
    if len(raw) != n:
        raise bad("changed size while it was read")
    try:
        h = json.loads(raw)
    except (ValueError, RecursionError) as e:  # includes UnicodeDecodeError
        raise bad(f"has a header that is not JSON: {e}") from None
    if type(h) is not dict or set(h) != {"__metadata__", "tensor"}:
        raise bad("must hold exactly the key 'tensor' and arah's metadata")
    if h["__metadata__"] != _io.ST_METADATA:
        raise bad(f"has metadata {h['__metadata__']!r:.120}, not {_io.ST_METADATA}")
    entry = h["tensor"]
    if type(entry) is not dict or type(entry.get("dtype")) is not str:
        raise bad("has a malformed tensor entry")
    # Everything is checked in plain Python before torch sees a dtype or a shape.
    dtype = _ST_DTYPE_BY_NAME.get(entry["dtype"])
    if dtype is None:
        raise bad(f"has an unsupported dtype {entry['dtype']!r:.40}")
    itemsize = _ST_ITEMSIZE[entry["dtype"]]
    shape = entry.get("shape")
    if (
        type(shape) is not list
        or len(shape) > MAX_RANK
        or any(type(d) is not int or not 0 <= d < _INT64_LIMIT for d in shape)
    ):
        raise bad(f"has an invalid shape: {shape!r:.160}")
    # torch computes strides over every dimension (a zero one included) in int64.
    extent = itemsize
    for d in shape:
        extent *= max(d, 1)
    if extent >= _INT64_LIMIT:
        raise bad(f"has a shape {shape!r:.160} too large for any tensor")
    numel = 1
    for d in shape:
        numel *= d
    nbytes = numel * itemsize
    if 8 + n + nbytes != size:
        raise bad(f"holds {size - 8 - n} data bytes, but a {dtype} {shape} tensor needs {nbytes}")
    meta = torch.empty(shape, dtype=dtype, device="meta")
    canonical, _ = _io.st_header([("tensor", lambda: meta, "")], _io.fail_store)
    if raw != canonical:
        raise bad("has a header that is not in arah's canonical form")
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    try:
        with warnings.catch_warnings():
            # The map is read-only; the bytes are copied out at once.
            warnings.filterwarnings("ignore", message=".*not writable.*", category=UserWarning)
            view = torch.frombuffer(mm, dtype=torch.uint8, count=nbytes, offset=8 + n)
        data = view.clone()
        del view
    finally:
        mm.close()
    return data.view(dtype).reshape(shape)
