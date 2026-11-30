"""The store repository: objects, refs, HEAD, the lock and the reflog under ``.arah/``.

**Layout** (``FORMAT = "arah-store-v1"``)::

    .arah/format                    "arah-store-v1\\n"
    .arah/genesis                   canonical JSON {"created_ns": int, "id": 32 hex}
    .arah/config                    canonical JSON {"pin": "auto" | "all"}
    .arah/HEAD                      "ref: refs/heads/<branch>\\n" or "<64-hex commit id>\\n"
    .arah/refs/heads/<branch>       "<64-hex commit id>\\n"
    .arah/logs/refs/heads/<branch>  reflog: "old new time_ns author\\tmessage\\n" per update
    .arah/objects/json/ab/<62 hex>  a store object's canonical JSON; id = sha256 of the bytes
    .arah/objects/tensor/ab/<62 hex>.safetensors   one tensor (key "tensor"); id = digest
    .arah/tmp/                      staging for atomic writes
    .arah/LOCK                      the flock target for ref and HEAD updates

**Objects** are immutable and content addressed. A write goes to ``tmp/``, is fsynced,
renamed into place with ``os.replace`` and the directory fsynced, so a reader sees either
no file or the whole file, and a crash leaves at most a stray file in ``tmp/``. Writing an
object that exists is a no-op. :meth:`Store.put_json` parses every object back from its
bytes before writing (arah never writes an object it cannot read); :meth:`Store.get_json`
checks the file's size against the format's cap before reading it and the sha256 of the
bytes against the id.

**Refs** change only by compare-and-swap under an exclusive ``fcntl.flock`` on ``LOCK``,
with ``git update-ref`` old-value semantics: the caller names the value it expects
(``None``: the branch must not exist) and a different current value raises
:class:`~arah.errors.StoreConflictError`. The kernel drops a flock when its holder dies
(even by SIGKILL), so a crashed process never leaves the store locked; a holder that hangs
makes the others give up after :attr:`Store.lock_timeout` seconds (``store.locked``).
Locks are per store and per open: there is no process-wide state.

**Platform.** The store needs POSIX ``fcntl.flock`` and directory fsync; Windows is not
supported: every write raises
:class:`~arah.errors.UnsupportedPlatformError` where ``fcntl`` is missing.

Error codes (all :class:`~arah.errors.StoreError`): ``store.invalid`` (a bad argument),
``store.invalid_name`` (a branch name), ``store.not_found``, ``store.exists``,
``store.wrong_type`` (an object of another type than asked for), ``store.unborn`` (HEAD's
branch has no commit yet), ``store.bad_revision``, ``store.ambiguous``, ``store.head``,
``store.locked``, ``store.unsupported_format``, ``store.conflict`` and ``store.corrupt``.
"""

from __future__ import annotations

import errno
import importlib
import os
import re
import secrets
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, TypeVar

import torch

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
from arah.store.objects import (
    FORMAT_MAX_BYTES,
    OBJECT_MAX_BYTES,
    UNSUPPORTED_FORMAT,
    Changes,
    Commit,
    RecordObject,
    StoreObject,
    TreeEntry,
    TreeObject,
    parse_object,
)
from arah.tensor_id import digest

__all__ = [
    "BRANCH_RE",
    "CACHE_MAX_BYTES",
    "CACHE_MAX_ENTRIES",
    "FORMAT",
    "LOCK_TIMEOUT",
    "STORE_DIR",
    "Head",
    "RefLogEntry",
    "Store",
]

_fcntl: ModuleType | None = importlib.import_module("fcntl") if os.name == "posix" else None

FORMAT = "arah-store-v1"
STORE_DIR = ".arah"

BRANCH_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
"""Branch names (also refused: ``HEAD``, names with ``..``, ending in ``.lock`` or holding
``.tmp-``, and names of 7 to 64 hex digits, which would read as commit ids)."""

CACHE_MAX_ENTRIES = 4096
"""Most parsed JSON objects one :class:`Store` keeps in memory."""

CACHE_MAX_BYTES = 256 * 1024 * 1024
"""Most canonical bytes (summed over cached objects) one :class:`Store` keeps parsed; an
object bigger than this is never cached."""

LOCK_TIMEOUT = 60.0
"""Default seconds to wait for the store lock before raising ``store.locked``."""

# Never follow a symlink as the last path component; never leak the fd to children.
_SAFE_OPEN = getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_SAFE_OPEN", 0)
_FORMAT_BYTES = f"{FORMAT}\n".encode()
_FORMAT_RE = re.compile(rb"arah-store-v[1-9][0-9]{0,8}\n")
_SMALL = 4096
_REF_PREFIX = "ref: refs/heads/"
_ZERO = "0" * 64
_ID_LIKE = re.compile(r"[0-9a-f]{7,64}")
_REV_RE = re.compile(r"(?P<base>[^~]+)(?P<steps>(?:~[0-9]{0,9})*)")
_MIN_PREFIX = 7
_FIELD_MAX = 64 * 1024
_TAIL_BLOCK = 64 * 1024
_GENESIS_KEYS = frozenset({"created_ns", "id"})
_HEX32 = re.compile(r"[0-9a-f]{32}")
_PINS = ("auto", "all")
_REFLOG_LINE = re.compile(r"([0-9a-f]{64}) ([0-9a-f]{64}) (0|[1-9][0-9]{0,19}) ([^\t]*)\t(.*)")

_T = TypeVar("_T", RecordObject, TreeObject, Commit, Changes)


# --------------------------------------------------------------------------- errors


def _invalid(message: str, path: str | None = None) -> StoreError:
    return StoreError(message, code="store.invalid", path=path)


def _corrupt(message: str, path: str | None = None) -> StoreCorruptError:
    return StoreCorruptError(
        message, path=path, hint="the store is damaged or was changed by hand; run fsck"
    )


def _not_found(message: str, path: str | None = None, hint: str | None = None) -> StoreError:
    return StoreError(message, code="store.not_found", path=path, hint=hint)


def _fail_corrupt_at(oid: str) -> _io.Fail:
    def fail(where: str, message: str) -> StoreCorruptError:
        return _corrupt(f"tensor object {oid}: {message}", path=oid)

    return fail


def _require_posix(action: str) -> ModuleType:
    if _fcntl is None or os.name != "posix":
        raise UnsupportedPlatformError(
            f"cannot {action}: the arah store needs POSIX fcntl.flock and directory fsync, "
            "which this platform does not have (Windows is not supported); use Linux or macOS"
        )
    return _fcntl


# --------------------------------------------------------------------------- file helpers


def _read_bounded(path: Path, limit: int, what: str, oid: str | None = None) -> bytes | None:
    """The bytes of regular file ``path`` (never through a symlink), or None if it does not
    exist. A file bigger than ``limit`` is refused from its size alone, unread."""
    try:
        fd = os.open(path, os.O_RDONLY | _SAFE_OPEN)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _corrupt(
                f"{what} at {path} is a symlink; arah never reads through one", oid
            ) from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _corrupt(f"{what} at {path} is not a regular file", oid)
        if st.st_size > limit:
            raise _corrupt(f"{what} at {path} is {st.st_size} bytes, more than {limit}", oid)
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
        raise _corrupt(f"{what} at {path} changed size while it was read", oid)
    return data


def _mkdirs(path: Path, stop: Path) -> None:
    """Create ``path`` and missing parents up to ``stop``, fsyncing each parent."""
    missing: list[Path] = []
    p = path
    while p != stop and not p.is_dir():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir()
        except FileExistsError:
            if not d.is_dir() or d.is_symlink():
                raise _corrupt(f"{d} exists and is not a directory") from None
            continue
        _io.fsync_dir(d.parent)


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


def _field(v: object, what: str) -> str:
    problem = text_problem(v)
    if problem is not None:
        raise _invalid(f"{what} {problem}", what)
    assert isinstance(v, str)
    if len(v) > _FIELD_MAX:
        raise _invalid(f"{what} must be at most {_FIELD_MAX} characters, got {len(v)}", what)
    return v


def _check_oid(oid: object, what: str = "oid") -> str:
    if type(oid) is not str or not HEX64_RE.fullmatch(oid):
        raise _invalid(f"{what} must be an id of 64 lowercase hex characters, got {oid!r:.80}")
    return oid


def check_branch(name: object) -> str:
    """Return ``name`` if it is a valid branch name, else raise ``store.invalid_name``."""
    problem = None
    if type(name) is not str or not BRANCH_RE.fullmatch(name):
        problem = f"must match {BRANCH_RE.pattern}"
    elif name == "HEAD":
        problem = "'HEAD' is reserved"
    elif ".." in name or name.endswith(".lock") or ".tmp-" in name:
        problem = "must not contain '..' or '.tmp-' and must not end in '.lock'"
    elif _ID_LIKE.fullmatch(name):
        problem = "must not be 7 to 64 hex digits (it would read as a commit id)"
    if problem is not None:
        raise StoreError(
            f"branch name {name!r:.120} {problem}",
            code="store.invalid_name",
            path=str(name)[:120],
            hint="use letters, digits, '.', '_' and '-', starting with a letter or digit",
        )
    assert isinstance(name, str)
    return name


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


# --------------------------------------------------------------------------- values


@dataclass(frozen=True)
class Head:
    """Where HEAD points: ``branch`` (None when detached) and ``commit`` (None while the
    branch is unborn: it has no commit yet)."""

    branch: str | None
    commit: str | None


@dataclass(frozen=True)
class RefLogEntry:
    """One branch update: ``old`` and ``new`` commit ids (None for "did not exist"; a
    deleted branch has ``new`` None), when (``time_ns``), who (``author``) and why
    (``message``)."""

    old: str | None
    new: str | None
    time_ns: int
    author: str
    message: str


# --------------------------------------------------------------------------- store


class Store:
    """A weight store rooted at ``<project>/.arah`` (see the module docstring).

    Construct with :meth:`init`, :meth:`open` or :meth:`discover`. One instance may be
    shared by threads; several processes may use one store at once (ref updates serialize
    on the store's lock).

    Parsed JSON objects are cached per instance (least recently used first out), bounded to
    :data:`CACHE_MAX_ENTRIES` objects and :data:`CACHE_MAX_BYTES` canonical bytes. Caching
    is safe only because objects are immutable: an id names one content forever.
    """

    lock_timeout: float
    """Seconds to wait for the store lock before ``store.locked`` (default
    :data:`LOCK_TIMEOUT`)."""

    def __init__(self, root: Path, genesis: str, pin: str) -> None:
        """Internal: use :meth:`open`, :meth:`init` or :meth:`discover`."""
        self._root = root
        self._genesis = genesis
        self._pin = pin
        self.lock_timeout = LOCK_TIMEOUT
        self._cache: OrderedDict[str, StoreObject] = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.Lock()
        self._thread_lock = threading.RLock()
        self._lock_depth = 0

    def __repr__(self) -> str:
        return f"Store({str(self._root)!r})"

    # ----------------------------------------------------------------- construction

    @classmethod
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
        return cls(target, genesis, pin)

    @classmethod
    def open(cls, project_dir: str | os.PathLike[str]) -> Store:
        """Open the store at ``<project_dir>/.arah``. Its ``format`` must be
        ``arah-store-v1`` (a newer one raises ``store.unsupported_format``)."""
        project = _project_dir(project_dir)
        root = project / STORE_DIR
        if root.is_symlink():
            raise _corrupt(f"{root} is a symlink; arah never opens a store through a symlink")
        if not root.exists():
            raise _not_found(
                f"no arah store at {root}", str(root), hint="create one with Store.init"
            )
        if not root.is_dir():
            raise _corrupt(f"{root} is not a directory")
        fmt = _read_bounded(root / "format", _SMALL, "the store format file")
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
        g = _read_json_file(root / "genesis", "genesis")
        if set(g) != _GENESIS_KEYS:
            raise _corrupt(f"{root}/genesis needs exactly the keys {sorted(_GENESIS_KEYS)}")
        created, gid = g["created_ns"], g["id"]
        if type(created) is not int or created < 0 or type(gid) is not str:
            raise _corrupt(f"{root}/genesis has invalid values")
        if not _HEX32.fullmatch(gid):
            raise _corrupt(f"{root}/genesis id must be 32 lowercase hex characters")
        c = _read_json_file(root / "config", "config")
        if set(c) != {"pin"} or type(c["pin"]) is not str:
            raise _corrupt(f"{root}/config must be exactly {{'pin': 'auto' | 'all'}}")
        if c["pin"] not in _PINS:
            raise StoreError(
                f"{root}/config has pin {c['pin'][:80]!r}, which this arah does not know",
                code=UNSUPPORTED_FORMAT,
                path=str(root),
                hint="upgrade arah: the store was written by a newer version",
            )
        return cls(root, gid, c["pin"])

    @classmethod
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

    # ----------------------------------------------------------------- lock

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the store's exclusive lock (``fcntl.flock`` on ``LOCK``) for the block.

        Re-entrant within a thread; other threads of this instance wait on a thread lock,
        other instances and processes on the flock. Waiting longer than
        :attr:`lock_timeout` raises ``store.locked``. The kernel releases the flock when the
        holder exits or is killed.
        """
        fcntl = _require_posix("lock the store")
        if not self._thread_lock.acquire(timeout=self.lock_timeout):
            raise self._locked_error()
        try:
            if self._lock_depth > 0:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            fd = os.open(self._root / "LOCK", os.O_RDWR | os.O_CREAT | _SAFE_OPEN, 0o644)
            try:
                deadline = time.monotonic() + self.lock_timeout
                delay = 0.001
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise self._locked_error() from None
                        time.sleep(delay)
                        delay = min(delay * 2, 0.05)
                self._lock_depth = 1
                try:
                    yield
                finally:
                    self._lock_depth = 0
            finally:
                os.close(fd)  # closing the only descriptor releases the flock
        finally:
            self._thread_lock.release()

    def _locked_error(self) -> StoreError:
        return StoreError(
            f"the store {self._root} stayed locked for {self.lock_timeout} s",
            code="store.locked",
            path=str(self._root / "LOCK"),
            hint="another arah process is updating refs; retry, or stop the stuck process",
        )

    # ----------------------------------------------------------------- JSON objects

    def _json_path(self, oid: str) -> Path:
        return self._root / "objects" / "json" / oid[:2] / oid[2:]

    def _tensor_path(self, oid: str) -> Path:
        return self._root / "objects" / "tensor" / oid[:2] / f"{oid[2:]}.safetensors"

    def _install(self, final: Path, write: Callable[[Path], object]) -> None:
        """Write via ``write(tmp_path)`` into ``tmp/``, then rename onto ``final`` (atomic)
        and fsync its directory. The temporary file is removed on any failure."""
        tmp = self._root / "tmp" / f"{final.name[:16]}-{secrets.token_hex(8)}"
        try:
            write(tmp)
            os.chmod(tmp, 0o444)  # objects are immutable
            _mkdirs(final.parent, self._root)
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        _io.fsync_dir(final.parent)

    def put_json(self, obj: StoreObject) -> str:
        """Store ``obj`` (a record, tree, commit or changes object) and return its id.

        The bytes are first parsed back (:func:`~arah.store.objects.parse_object`, which
        also enforces the format's size cap), so the store never holds an object it cannot
        read. Idempotent: an existing intact object is left as it is (a damaged one is
        rewritten).
        """
        _require_posix("write to the store")
        if not isinstance(obj, RecordObject | TreeObject | Commit | Changes):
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
        final = self._json_path(oid)
        existing = _read_if_intact(final, data)
        if not existing:
            self._install(final, lambda p: _io.write_bytes(p, data))
        self._remember(oid, parsed, len(data))
        return oid

    def has_json(self, oid: str) -> bool:
        """Whether a JSON object file ``oid`` exists (its content is not checked)."""
        _check_oid(oid)
        try:
            return stat.S_ISREG(os.lstat(self._json_path(oid)).st_mode)
        except FileNotFoundError:
            return False

    def get_json(self, oid: str, *, expect: type[_T] | None = None) -> StoreObject:
        """The object ``oid``, parsed and verified (sha256 of its bytes is ``oid``).

        With ``expect`` (an object class) the file is refused from its size alone when it
        is over that format's cap, and an object of another type raises
        ``store.wrong_type``; without it the cap is :data:`OBJECT_MAX_BYTES`. A missing
        object raises ``store.not_found``, a damaged one :class:`StoreCorruptError`, one
        written by a newer arah ``store.unsupported_format``.
        """
        _check_oid(oid)
        with self._cache_lock:
            hit = self._cache.get(oid)
            if hit is not None:
                self._cache.move_to_end(oid)
        if hit is None:
            limit = OBJECT_MAX_BYTES if expect is None else FORMAT_MAX_BYTES[expect.FORMAT]
            data = _read_bounded(self._json_path(oid), limit, f"object {oid}", oid)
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

    def put_tensor(self, t: torch.Tensor) -> str:
        """Store tensor ``t`` (any device; written chunk by chunk) and return its id,
        :func:`arah.digest` of ``t``. Idempotent: an existing blob is left as it is."""
        _require_posix("write to the store")
        if not isinstance(t, torch.Tensor):
            raise _invalid(f"put_tensor takes a torch.Tensor, got {type(t).__name__}")
        oid = digest(t)
        final = self._tensor_path(oid)
        if os.path.lexists(final):
            return oid
        entries: list[_io.Entry] = [("tensor", lambda: t, oid)]
        self._install(final, lambda p: _io.write_safetensors(p, entries, _io.fail_store))
        return oid

    def has_tensor(self, oid: str) -> bool:
        """Whether tensor blob ``oid`` exists (its content is not checked)."""
        _check_oid(oid)
        try:
            return stat.S_ISREG(os.lstat(self._tensor_path(oid)).st_mode)
        except FileNotFoundError:
            return False

    def get_tensor(self, oid: str, *, verify: bool = True) -> torch.Tensor:
        """Tensor blob ``oid``, on the CPU.

        The file must hold exactly one tensor, key ``"tensor"``, with arah's safetensors
        metadata; with ``verify`` (the default) its digest must be ``oid``. A missing blob
        raises ``store.not_found``, a damaged one :class:`StoreCorruptError`.
        """
        _check_oid(oid)
        if type(verify) is not bool:
            raise _invalid(f"verify must be a bool, got {verify!r:.40}")
        path = self._tensor_path(oid)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            raise _not_found(f"tensor object {oid} is not in the store", oid) from None
        if not stat.S_ISREG(st.st_mode):
            raise _corrupt(f"tensor object {oid} is not a regular file (or is a symlink)", oid)
        fail = _fail_corrupt_at(oid)
        what = f"tensor object {oid}"
        with _io.open_safetensors(path, what, fail) as f:
            keys = list(f.keys())
            if keys != ["tensor"]:
                raise fail("", f"must hold exactly the key 'tensor', got {keys[:8]}")
            if f.metadata() != _io.ST_METADATA:
                raise fail("", f"has metadata {f.metadata()!r:.120}, not {_io.ST_METADATA}")
            t = _io.get_tensor(f, "tensor", what, fail)
        if verify and digest(t) != oid:
            raise fail("", "its value's digest is not its id (the blob is damaged)")
        return t

    # ----------------------------------------------------------------- refs and HEAD

    def _ref_path(self, branch: str) -> Path:
        return self._root / "refs" / "heads" / branch

    def _log_path(self, branch: str) -> Path:
        return self._root / "logs" / "refs" / "heads" / branch

    def _read_ref(self, branch: str) -> str | None:
        data = _read_bounded(self._ref_path(branch), _SMALL, f"branch {branch!r}")
        if data is None:
            return None
        text = data.decode("ascii", errors="replace")
        if not (text.endswith("\n") and HEX64_RE.fullmatch(text[:-1])):
            raise _corrupt(f"branch {branch!r} must hold a 64-hex commit id, got {text[:80]!r}")
        return text[:-1]

    def _read_head(self) -> tuple[str | None, str | None]:
        """(branch, detached commit): exactly one is set."""
        data = _read_bounded(self._root / "HEAD", _SMALL, "HEAD")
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

    def head(self) -> Head:
        """Where HEAD points (see :class:`Head`)."""
        branch, detached = self._read_head()
        if branch is None:
            return Head(None, detached)
        return Head(branch, self._read_ref(branch))

    def set_head(self, target: str) -> None:
        """Point HEAD at branch ``target``, or detach it at commit id ``target`` (a full
        64-hex id of an existing commit). A branch must exist, except HEAD's own branch
        while it is unborn."""
        _require_posix("write to the store")
        branch: str | None = None
        if type(target) is str and HEX64_RE.fullmatch(target):
            self.commit(target)
            text = f"{target}\n"
        else:
            branch = check_branch(target)
            text = f"{_REF_PREFIX}{branch}\n"
        with self.locked():
            unborn_head = self._read_head()[0] == branch
            if branch is not None and self._read_ref(branch) is None and not unborn_head:
                raise _not_found(
                    f"branch {branch!r} does not exist",
                    branch,
                    hint="create it with create_branch first",
                )
            self._replace_small(self._root / "HEAD", text.encode("utf-8"))

    def _replace_small(self, final: Path, data: bytes) -> None:
        tmp = final.with_name(f"{final.name}.tmp-{secrets.token_hex(8)}")
        try:
            _io.write_bytes(tmp, data)
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        _io.fsync_dir(final.parent)

    def branches(self) -> dict[str, str | None]:
        """Every branch and its commit, sorted by name; HEAD's branch is listed with None
        while it is unborn."""
        out: dict[str, str | None] = {}
        heads = self._root / "refs" / "heads"
        for entry in os.scandir(heads):
            name = entry.name
            if ".tmp-" in name:
                continue  # a ref update in progress (or one a crash left behind)
            try:
                check_branch(name)
            except StoreError:
                raise _corrupt(f"{heads} holds {name!r}, which is not a branch name") from None
            out[name] = self._read_ref(name)
        branch, _ = self._read_head()
        if branch is not None and branch not in out:
            out[branch] = None
        return dict(sorted(out.items()))

    def update_ref(
        self, branch: str, new: str, *, expected: str | None, author: str, message: str
    ) -> None:
        """Set ``branch`` to commit ``new`` if it is now ``expected`` (compare-and-swap).

        ``expected=None`` means the branch must not exist yet. Any other current value
        raises :class:`~arah.errors.StoreConflictError` naming both ids, and nothing
        changes. ``new`` must be an existing commit. Under the store lock: the reflog line
        is appended and fsynced, then the ref is written to a temporary file, fsynced,
        renamed into place, and its directory fsynced. If the rename fails the reflog line
        is taken back.
        """
        _require_posix("update a ref")
        check_branch(branch)
        _check_oid(new, "new")
        if expected is not None:
            _check_oid(expected, "expected")
        author = _field(author, "author")
        message = _field(message, "message")
        self.commit(new)
        with self.locked():
            self._swap(branch, expected, new, author, message)

    def _swap(
        self, branch: str, expected: str | None, new: str | None, author: str, message: str
    ) -> None:
        """Compare-and-swap ``branch`` (``new=None`` deletes it); the caller holds the lock."""
        current = self._read_ref(branch)
        if current != expected:
            raise StoreConflictError(
                f"branch {branch!r} is at {current or '(no branch)'}, but the update expected "
                f"{expected or '(no branch)'}",
                path=branch,
                hint="another writer moved it; re-read the branch and retry from its commit",
            )
        line = (
            f"{current or _ZERO} {new or _ZERO} {time.time_ns()} "
            f"{_escape(author)}\t{_escape(message)}\n"
        ).encode()
        log = self._log_path(branch)
        size = self._append_log(log, line)
        try:
            ref = self._ref_path(branch)
            if new is None:
                ref.unlink()
                _io.fsync_dir(ref.parent)
            else:
                self._replace_small(ref, f"{new}\n".encode())
        except BaseException:
            os.truncate(log, size)
            raise

    def _append_log(self, log: Path, line: bytes) -> int:
        """Append ``line`` (fsynced) and return the log's size before it. A torn last line
        (its writer died mid-append, so its ref update never happened) is dropped first."""
        fd = os.open(log, os.O_RDWR | os.O_CREAT | _SAFE_OPEN, 0o644)
        try:
            size = os.fstat(fd).st_size
            if size == 0:
                _io.fsync_dir(log.parent)
            else:
                keep = _last_newline_end(fd, size)
                if keep != size:
                    os.ftruncate(fd, keep)
                    size = keep
            os.lseek(fd, size, os.SEEK_SET)
            view = memoryview(line)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        return size

    def create_branch(self, name: str, start: str | None = None, *, author: str) -> str:
        """Create branch ``name`` at revision ``start`` (HEAD's commit when None) and return
        its commit; an existing branch raises :class:`~arah.errors.StoreConflictError`."""
        check_branch(name)
        oid = self.resolve("HEAD" if start is None else start)
        label = "HEAD" if start is None else start
        self.update_ref(
            name,
            oid,
            expected=None,
            author=author,
            message=f"branch: created from {label}"[:_FIELD_MAX],
        )
        return oid

    def delete_branch(self, name: str, *, expected: str, author: str) -> None:
        """Delete branch ``name`` if it is at ``expected`` (compare-and-swap). HEAD's own
        branch cannot be deleted (``store.head``); its reflog is kept, ending in a deletion
        line."""
        _require_posix("delete a branch")
        check_branch(name)
        _check_oid(expected, "expected")
        author = _field(author, "author")
        with self.locked():
            if self._read_head()[0] == name:
                raise StoreError(
                    f"branch {name!r} is checked out (HEAD points at it)",
                    code="store.head",
                    path=name,
                    hint="switch HEAD to another branch first",
                )
            self._swap(name, expected, None, author, "branch: deleted")

    def reflog(self, branch: str, limit: int = 50) -> list[RefLogEntry]:
        """The last ``limit`` updates of ``branch``, newest first (empty if it never
        existed). Reads only the end of the log."""
        check_branch(branch)
        if type(limit) is not int or limit < 1:
            raise _invalid(f"limit must be an int >= 1, got {limit!r:.40}")
        log = self._log_path(branch)
        try:
            fd = os.open(log, os.O_RDONLY | _SAFE_OPEN)
        except FileNotFoundError:
            return []
        try:
            lines = _tail_lines(fd, limit)
        finally:
            os.close(fd)
        out: list[RefLogEntry] = []
        for raw in reversed(lines):
            where = f"reflog of {branch!r}"
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise _corrupt(f"{where}: a line is not UTF-8") from None
            m = _REFLOG_LINE.fullmatch(text)
            if m is None:
                raise _corrupt(f"{where}: malformed line {text[:120]!r}")
            old, new, when, who, why = m.groups()
            out.append(
                RefLogEntry(
                    None if old == _ZERO else old,
                    None if new == _ZERO else new,
                    int(when),
                    _unescape(who, where),
                    _unescape(why, where),
                )
            )
        return out

    # ----------------------------------------------------------------- revisions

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
        shard = self._root / "objects" / "json" / prefix[:2]
        rest = prefix[2:]
        try:
            names = [
                n
                for n in os.listdir(shard)
                if n.startswith(rest) and len(n) == 62 and HEX64_RE.fullmatch(prefix[:2] + n)
            ]
        except FileNotFoundError:
            names = []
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

    def commit(self, oid: str) -> Commit:
        """Commit ``oid`` (``store.wrong_type`` if ``oid`` is another kind of object)."""
        c = self.get_json(oid, expect=Commit)
        assert isinstance(c, Commit)
        return c

    def record(self, oid: str) -> RecordObject:
        """Record object ``oid``."""
        r = self.get_json(oid, expect=RecordObject)
        assert isinstance(r, RecordObject)
        return r

    def tree(self, oid: str) -> TreeObject:
        """Tree object ``oid``."""
        t = self.get_json(oid, expect=TreeObject)
        assert isinstance(t, TreeObject)
        return t

    def changes(self, oid: str) -> Changes:
        """Changes object ``oid``."""
        c = self.get_json(oid, expect=Changes)
        assert isinstance(c, Changes)
        return c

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


# --------------------------------------------------------------------------- helpers


def _read_if_intact(path: Path, data: bytes) -> bool:
    """Whether ``path`` holds exactly ``data`` (a missing or different file: False)."""
    try:
        current = _read_bounded(path, len(data), "object")
    except StoreCorruptError:
        return False
    return current == data


def _read_json_file(path: Path, what: str) -> dict[str, Any]:
    data = _read_bounded(path, _SMALL, f"the store {what} file")
    if data is None:
        raise _corrupt(f"{path} is missing")
    try:
        d = canonical_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ArahError) as e:
        raise _corrupt(f"{path} is not canonical JSON: {e}") from None
    if type(d) is not dict:
        raise _corrupt(f"{path} must hold a JSON object")
    return d


def _last_newline_end(fd: int, size: int) -> int:
    """The offset just past the last newline of the file (0 if it has none)."""
    pos = size
    while pos > 0:
        start = max(0, pos - _TAIL_BLOCK)
        block = os.pread(fd, pos - start, start)
        i = block.rfind(b"\n")
        if i >= 0:
            return start + i + 1
        pos = start
    return 0


def _tail_lines(fd: int, limit: int) -> list[bytes]:
    """The last ``limit`` complete lines (without newlines), oldest first; an unterminated
    last line (an append in progress, or one a crash cut) is not a line."""
    size = os.fstat(fd).st_size
    end = _last_newline_end(fd, size)
    chunks: list[bytes] = []
    pos = end
    newlines = 0
    while pos > 0 and newlines <= limit:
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
