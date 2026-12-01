"""The weight store's JSON object formats: strict, canonical and content-addressed.

Four top-level objects are stored, each canonical JSON (:mod:`arah._canonical`) with a
``"format"`` key; an object's id (:attr:`oid`) is the sha256 of its canonical UTF-8 bytes:

* :class:`RecordObject` (``arah-record-v1``): one :class:`~arah.WeightRecord` as JSON plus
  ``pin``, the tensor id of its value blob when the value is stored;
* :class:`TreeObject` (``arah-tree-v1``): one level of the model's dotted names; each segment
  is a subtree id or a :class:`TreeEntry` (a tensor's record id and schema);
* :class:`Commit` (``arah-commit-v1``): parents, tree, why/author/time, environment, the
  :class:`GradientInfo` label, :class:`Harness`, :class:`CheckResults`, the
  ids of its :class:`Changes` parts, ``unchecked_allowed`` and namespaced ``extensions``;
* :class:`Changes` (``arah-changes-v1``): per-tensor :class:`TensorChange` statistics for a
  contiguous range of tensor names, kept apart from the commit so ``log`` reads only small
  objects.

**Strictness.** These formats are a forever contract: a store on disk is read by every later
arah. Every ``from_json`` is strict (exact keys, exact JSON types, ``bool`` is never an int,
canonical forms such as sorted name lists, bounded nesting) and raises
:class:`~arah.errors.StoreCorruptError` with a ``path``. Building an object in Python checks
the same rules (and the same size and nesting bounds) and raises
:class:`~arah.errors.StoreError` with code ``store.invalid``, so every object arah can build
reads back through :func:`parse_object`. Objects are immutable: free-form JSON (a record,
commit extensions, verifier details) is held as canonical text and every accessor returns a
fresh parsed copy, so an id never changes after construction (it is computed once).

**Versioning rule.** Any change to an object's JSON (a new key, a new enum value such as a
new ``origin`` like ``fitted``, a new dtype name, a looser or stricter rule) bumps that
object's format version (``arah-<type>-v<N+1>``); a change that an older arah cannot read
also bumps the store's ``.arah/format``. An older arah reading a newer object therefore
fails cleanly: :func:`parse_object` reports a well-formed but unknown
``arah-<type>-v<N>`` format, and an unknown enum value inside a known format, as
:class:`~arah.errors.StoreError` with code ``store.unsupported_format`` and the hint
"upgrade arah", never as corruption.

**Size bounds** (checked when building and when parsing, :data:`FORMAT_MAX_BYTES`): a
commit is at most 4 MiB because ``log`` reads many of them; a tree or a changes object is at
most 16 MiB (one tree level, or one part of a commit's per-tensor statistics: room for
about 80,000 tensors; a commit lists up to :data:`CHANGES_MAX_PARTS` parts); a record is at
most 64 MiB (recipes are bounded by ``MAX_NODES`` and
``LITERAL_MAX_ELEMENTS``). Nesting is bounded too: :data:`JSON_MAX_DEPTH` for free-form JSON,
:data:`RECORD_JSON_MAX_DEPTH` for a record (a recipe at ``MAX_DEPTH`` needs it).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Protocol, get_args

import numpy as np

from arah import _io
from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah._util import HEX64_RE, MAX_DIM
from arah.basis import Basis, text_problem
from arah.claims import Exactness, Status
from arah.errors import ArahError, StoreCorruptError, StoreError
from arah.module import Kind, Origin, check_record_json
from arah.recipe.base import MAX_DEPTH, MAX_RANK
from arah.tensor_id import dtype_from_name

__all__ = [
    "CHANGES_FORMAT",
    "CHANGES_MAX_PARTS",
    "COMMIT_FORMAT",
    "DETAILS_MAX_BYTES",
    "EMPTY_TREE_OID",
    "EXPOSURE_FORMAT",
    "EXTENSIONS_MAX_BYTES",
    "FORMAT_MAX_BYTES",
    "GRAD_PRESENT_MAX",
    "JSON_MAX_DEPTH",
    "OBJECT_MAX_BYTES",
    "RECORD_FORMAT",
    "RECORD_JSON_MAX_DEPTH",
    "TREE_FORMAT",
    "UNSUPPORTED_FORMAT",
    "Changes",
    "CheckResults",
    "Commit",
    "ExposureObject",
    "GradientInfo",
    "Harness",
    "RecordObject",
    "StoreObject",
    "TensorChange",
    "TreeEntry",
    "TreeObject",
    "VerifierOutcome",
    "build_trees",
    "change_stats_problem",
    "changes_parts_problem",
    "check_extensions",
    "parse_object",
    "update_trees",
]

RECORD_FORMAT = "arah-record-v1"
TREE_FORMAT = "arah-tree-v1"
COMMIT_FORMAT = "arah-commit-v1"
CHANGES_FORMAT = "arah-changes-v1"
EXPOSURE_FORMAT = "arah-exposure-v1"

UNSUPPORTED_FORMAT = "store.unsupported_format"
"""Error code for an object written by a newer arah (an unknown version or enum value)."""

_MIB = 1024 * 1024
FORMAT_MAX_BYTES: Mapping[str, int] = MappingProxyType(
    {
        COMMIT_FORMAT: 4 * _MIB,
        TREE_FORMAT: 16 * _MIB,
        RECORD_FORMAT: 64 * _MIB,
        CHANGES_FORMAT: 16 * _MIB,
        EXPOSURE_FORMAT: 16 * _MIB,
    }
)
"""Largest canonical size of each object type (see the module docstring for why)."""

OBJECT_MAX_BYTES = max(FORMAT_MAX_BYTES.values())
"""Largest JSON object of any type; :func:`parse_object` refuses bigger data unread."""

EXTENSIONS_MAX_BYTES = 64 * 1024
"""Largest canonical UTF-8 size of a commit's ``extensions`` mapping."""

DETAILS_MAX_BYTES = 16 * 1024
"""Largest canonical UTF-8 size of one verifier's ``details``."""

GRAD_PRESENT_MAX = 32
"""Most parameter names :class:`GradientInfo` lists (the full count is kept separately)."""

CHANGES_MAX_PARTS = 4096
"""Most :class:`Changes` parts one commit lists. A part holds at most 16 MiB, and greedy
packing fills every part but the last to within one entry of that. The widest entry (a
4096-character name, 19-digit counts, the longest float forms) is about 4.4 KB, so a part
holds at least about 3,800 tensors; 4095 full parts therefore cover more than 10 million
tensors even at the longest names (a typical part holds about 50,000). The ids then take
about 270 KiB of the 4 MiB commit cap. ``test_changes_max_parts_covers_ten_million_tensors``
checks this arithmetic."""

JSON_MAX_DEPTH = 64
"""Deepest nesting (objects and lists) of free-form JSON: extensions and verifier details."""

RECORD_JSON_MAX_DEPTH = 4 * MAX_DEPTH + MAX_RANK + JSON_MAX_DEPTH + 16
"""Deepest nesting of a record: up to 4 JSON levels per construction node (a block's
node, params, rows and row) at ``MAX_DEPTH``, a rank-``MAX_RANK`` literal leaf, and room for
claim evidence and the record's own wrappers."""

_OBJECT_DEPTH = JSON_MAX_DEPTH + 8
"""Deepest nesting of a non-record object: its fixed structure around free-form JSON."""

_MAX_COUNT = MAX_DIM
_MAX_NAME = 4096
_MAX_DEVICE = 256
_SEGMENT_RE = re.compile(r"[A-Za-z0-9_]+")
_HEX32_RE = re.compile(r"[0-9a-f]{32}")
_CLASS_RE = re.compile(r"[^\s:]+:[^\s:]+")
_EXT_KEY_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)+")
_FORMAT_RE = re.compile(r"arah-([a-z][a-z0-9_]*)-v([1-9][0-9]{0,8})")
_ENV_KEYS = frozenset({"python", "torch", "numpy", "safetensors", "arah", "platform", "byteorder"})
_ENV_HARDWARE = "hardware"
_KINDS: tuple[str, ...] = get_args(Kind)
_ORIGINS: tuple[str, ...] = get_args(Origin)
_BASES: tuple[str, ...] = tuple(b.value for b in Basis)
_LABELS = ("detected", "declared", "unknown")
_DRIFT_CHECKS = ("full", "fast")
_ON_ALARM = ("record", "block")
_STATUSES = ("pass", "fail", "inconclusive", "error", "skipped")
_VERIFIER_KINDS = ("structural", "sampled", "exhaustive", "bound_verified", "model_checked")
_CHANGE_KINDS = ("added", "modified", "deleted", "record_only")
_OVERLAY_KEYS = frozenset({"kept", "added", "removed"})
_CLAIM_STATUSES: tuple[str, ...] = tuple(s.value for s in Status)
_CLAIM_ENUMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("status", _CLAIM_STATUSES),
    ("withdrawn_from", _CLAIM_STATUSES),
    ("exactness", tuple(e.value for e in Exactness)),
)
_EXPOSURE_ITEMS_VERSION = "arah-items-v1"
_EXPOSURE_OPS = ("items", "register", "query", "label", "repair")
_EXPOSURE_ROLES = ("calibration", "selection", "evaluation", "holdout")
_EXPOSURE_SEALED_ROLES = ("evaluation", "holdout")
_EXPOSURE_DECISION_KINDS = ("selection", "tuning", "design", "calibration")
_EXPOSURE_LABELS = ("held-out", "fresh-to-author", "session-unverified")
_EXPOSURE_PROVENANCES = ("loaded", "session")
_EXPOSURE_CANON_KEYS = frozenset({"name", "digest"})
_EXPOSURE_ITEMS_KEYS = frozenset({"op", "digest", "items"})
_EXPOSURE_REGISTER_KEYS = frozenset({"op", "ref"})
_EXPOSURE_REF_KEYS = frozenset({"name", "role", "items_digest", "n", "groups_digest"})
_EXPOSURE_QUERY_KEYS = frozenset(
    {"op", "decision", "kind", "panel", "items", "unseal", "candidates"}
)
_EXPOSURE_LABEL_KEYS = frozenset(
    {
        "op",
        "panel",
        "label",
        "role",
        "ledger_digest",
        "queries_total",
        "exposed_items",
        "provenance",
        "anchored",
        "anchor",
        "latest",
        "note",
    }
)
_EXPOSURE_REPAIR_KEYS = frozenset({"op", "dropped_bytes", "dropped_digest"})
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


# --------------------------------------------------------------------------- errors


def _bad(where: str, message: str) -> StoreError:
    """An invalid value given in Python (code ``store.invalid``), located at ``where``."""
    return StoreError(f"{where}: {message}", code="store.invalid", path=where)


class _UnknownValue(StoreError):
    """An enum value this arah does not know: invalid when built, unsupported when read."""

    default_code = "store.invalid"


def _unsupported(where: str, message: str) -> StoreError:
    return StoreError(
        f"{where}: {message}",
        code=UNSUPPORTED_FORMAT,
        path=where,
        hint="upgrade arah: the object was written by a newer version",
    )


def _corrupt(where: str, message: str) -> StoreCorruptError:
    """A stored object that is not valid (code ``store.corrupt``), located at ``where``."""
    return StoreCorruptError(
        f"{where}: {message}",
        path=where,
        hint="the store object is damaged or was not written by arah; run fsck",
    )


def _message(e: ArahError) -> str:
    return str(e.args[0]) if e.args else str(e)


@contextmanager
def _as_corrupt(where: str) -> Iterator[None]:
    """Map errors from building an object out of stored JSON: an unknown enum value is
    unsupported (a newer arah wrote it), anything else is corruption."""
    try:
        yield
    except StoreCorruptError:
        raise
    except _UnknownValue as e:
        raise _unsupported(where, _message(e)) from None
    except StoreError as e:
        if e.code == UNSUPPORTED_FORMAT:
            raise
        raise _corrupt(where, _message(e)) from None
    except ArahError as e:  # e.g. canonical-form errors: never leak them from from_json
        raise _corrupt(where, _message(e)) from None


# --------------------------------------------------------------------------- value checks
#
# Used when building (values given in Python): numpy scalars are coerced, bool is never a
# number, an int is never a float, a list is accepted for a tuple. from_json checks exact
# JSON types first (_plain), so those coercions never apply to stored data.


def _int(v: object, where: str, lo: int = 0, hi: int = _MAX_COUNT) -> int:
    if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
        raise _bad(where, f"must be an int, got {type(v).__name__}")
    n = int(v)
    if not lo <= n <= hi:
        raise _bad(where, f"must be in [{lo}, {hi}], got {n}")
    return n


def _opt_int(v: object, where: str) -> int | None:
    return None if v is None else _int(v, where)


def _float(v: object, where: str) -> float:
    """A non-negative float (inf allowed; NaN and -0.0 refused: one canonical form each)."""
    if not isinstance(v, float | np.floating):
        raise _bad(where, f"must be a float, got {type(v).__name__}")
    x = float(v)
    if math.isnan(x) or x < 0 or (x == 0 and math.copysign(1.0, x) < 0):
        raise _bad(where, f"must be a non-negative float (not NaN, not -0.0), got {x!r}")
    return x


def _bool(v: object, where: str) -> bool:
    if not isinstance(v, bool | np.bool_):
        raise _bad(where, f"must be a bool, got {type(v).__name__}")
    return bool(v)


def _choice(v: object, options: tuple[str, ...], where: str) -> str:
    if not isinstance(v, str):
        raise _bad(where, f"must be one of {list(options)}, got {type(v).__name__}")
    if v not in options:
        raise _UnknownValue(f"{where}: must be one of {list(options)}, got {v[:80]!r}", path=where)
    return str(v)


def _text(v: object, where: str, max_len: int | None = None) -> str:
    problem = text_problem(v)
    if problem is not None:
        raise _bad(where, problem)
    s = str(v)
    if max_len is not None and len(s) > max_len:
        raise _bad(where, f"must be at most {max_len} characters, got {len(s)}")
    return s


def _opt_text(v: object, where: str) -> str | None:
    return None if v is None else _text(v, where)


def _hex64(v: object, where: str) -> str:
    if not isinstance(v, str) or not HEX64_RE.fullmatch(v):
        raise _bad(where, f"must be an id of 64 lowercase hex characters, got {v!r:.80}")
    return str(v)


def _name(v: object, where: str) -> str:
    return str(_io.check_name(v, where, _bad))


def _seq(v: object, where: str) -> tuple[Any, ...]:
    if not isinstance(v, tuple | list):
        raise _bad(where, f"must be a tuple, got {type(v).__name__}")
    return tuple(v)


def _sorted_unique(items: tuple[str, ...], where: str) -> tuple[str, ...]:
    if list(items) != sorted(set(items)):
        raise _bad(where, "must be sorted and without duplicates")
    return items


def _mapping(v: object, where: str) -> Mapping[Any, Any]:
    if not isinstance(v, Mapping):
        raise _bad(where, f"must be a mapping, got {type(v).__name__}")
    return v


def _frozen(d: dict[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(sorted(d.items())))


_PLAIN = (dict, list, str, int, bool, float, type(None))
_Fail = Callable[[str, str], StoreError]


def _plain(d: object, where: str, fail: _Fail, max_depth: int, max_nodes: int) -> None:
    """Every value in ``d`` has an exact JSON type (no tuples, numpy scalars, subclasses or
    non-string keys), objects and lists nest at most ``max_depth`` deep, and there are at
    most ``max_nodes`` values. Iterative; a cyclic structure fails the depth bound."""
    stack: list[tuple[object, int]] = [(d, 1)]
    nodes = 0
    while stack:
        v, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise fail(where, f"holds more than {max_nodes} JSON values")
        t = type(v)
        if t not in _PLAIN:
            raise fail(where, f"holds a {t.__name__}, which is not a JSON type")
        if t is dict or t is list:
            if depth > max_depth:
                raise fail(where, f"nests deeper than {max_depth} levels (or refers to itself)")
            if isinstance(v, dict):
                for k, x in v.items():
                    if type(k) is not str:
                        raise fail(where, f"has a non-string key {k!r:.80}")
                    stack.append((x, depth + 1))
            elif isinstance(v, list):
                stack.extend((x, depth + 1) for x in v)


def _json_text(v: object, where: str, max_depth: int, max_bytes: int) -> str:
    """The canonical text of free-form JSON data built in Python (raises ``store.invalid``)."""
    _plain(v, where, _bad, max_depth, max_bytes)
    try:
        text = canonical_dumps(v)
    except ArahError as e:
        raise _bad(where, f"must be canonical-JSON-able data: {_message(e)}") from None
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise _bad(
            where,
            f"is {size} bytes as canonical JSON, more than {max_bytes}; store large data as "
            "its own object and reference its id",
        )
    return text


# --------------------------------------------------------------------------- JSON checks


def _exact(d: object, keys: frozenset[str], where: str) -> dict[str, Any]:
    return _io.exact(d, keys, where, _corrupt)


def _list(v: object, where: str) -> tuple[Any, ...]:
    if type(v) is not list:
        raise _corrupt(where, f"must be a JSON list, got {type(v).__name__}")
    return tuple(v)


def _opt_list(v: object, where: str) -> tuple[Any, ...] | None:
    return None if v is None else _list(v, where)


def _dict(v: object, where: str) -> dict[str, Any]:
    if type(v) is not dict:
        raise _corrupt(where, f"must be a JSON object, got {type(v).__name__}")
    return v


def _format(m: dict[str, Any], want: str, where: str) -> None:
    fmt = m["format"]
    if fmt == want:
        return
    got = _FORMAT_RE.fullmatch(fmt) if type(fmt) is str else None
    same_type = _FORMAT_RE.fullmatch(want)
    if got is not None and same_type is not None and got.group(1) == same_type.group(1):
        raise _unsupported(f"{where}.format", f"{fmt!r} is newer than the {want!r} this arah reads")
    raise _corrupt(f"{where}.format", f"must be {want!r}, got {fmt!r:.80}")


class _JSONable(Protocol):
    def to_json(self) -> dict[str, Any]: ...


def _load[T: _JSONable](cls: type[T], d: object, where: str, build: Callable[[], T]) -> T:
    """Run ``build`` (which constructs a ``cls`` from ``d``), map its errors (see
    :func:`_as_corrupt`), and require that the result serializes back to exactly ``d``
    (one canonical form)."""
    with _as_corrupt(where):
        obj = build()
        same = canonical_dumps(obj.to_json()) == canonical_dumps(d)
    if not same:
        raise _corrupt(where, f"is not in the canonical {cls.__name__} form")
    return obj


class _Content:
    """Immutable top-level object: canonical bytes and id computed once; equality and
    hashing by those bytes."""

    FORMAT: ClassVar[str]
    _bytes: bytes
    _oid: str

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def _seal(self) -> None:
        """Compute (and bound) the canonical bytes once the object is fully validated."""
        try:
            data = canonical_dumps(self.to_json()).encode("utf-8")
        except ArahError as e:
            raise _bad(self.FORMAT, f"is not canonical-JSON-able: {_message(e)}") from None
        limit = FORMAT_MAX_BYTES[self.FORMAT]
        if len(data) > limit:
            raise _bad(
                self.FORMAT,
                f"would be {len(data)} bytes, more than the {limit} an {self.FORMAT} object "
                "may hold; split the change into smaller commits",
            )
        object.__setattr__(self, "_bytes", data)
        object.__setattr__(self, "_oid", hashlib.sha256(data).hexdigest())

    def to_bytes(self) -> bytes:
        """The canonical UTF-8 JSON bytes stored for this object."""
        return self._bytes

    @property
    def oid(self) -> str:
        """This object's id: the sha256 hex digest of :meth:`to_bytes`."""
        return self._oid

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._bytes == other._bytes

    def __hash__(self) -> int:
        return hash(self._oid)


# --------------------------------------------------------------------------- record


@dataclass(frozen=True, eq=False, init=False)
class RecordObject(_Content):
    """``{"format": "arah-record-v1", "record": WeightRecord.to_json(), "pin": id | null}``.

    ``record`` is checked with :func:`arah.module.check_record_json` (its recipe is parsed
    only when the record is loaded) and held as canonical text (``record_json``); the
    :attr:`record` property returns a fresh parsed copy. ``pin`` is the tensor id of the
    stored value: it must equal the record's ``value_digest``, and it is required unless the
    origin is ``authored`` (computed and imported values cannot be rebuilt from the recipe
    alone).
    """

    FORMAT: ClassVar[str] = RECORD_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "record", "pin"})

    record_json: str
    pin: str | None

    def __init__(self, record: Mapping[str, Any], pin: str | None) -> None:
        if not isinstance(record, Mapping):
            raise _bad("record", f"must be a mapping, got {type(record).__name__}")
        rec = dict(record)
        _plain(rec, "record", _bad, RECORD_JSON_MAX_DEPTH, FORMAT_MAX_BYTES[RECORD_FORMAT])
        for key, options in (("kind", _KINDS), ("origin", _ORIGINS), ("basis", _BASES)):
            if isinstance(rec.get(key), str):
                _choice(rec[key], options, f"record.{key}")
        claims = rec.get("claims")
        for i, c in enumerate(claims if isinstance(claims, list) else ()):
            # A claim status or exactness this arah does not know was written by a newer one.
            for key, options in _CLAIM_ENUMS:
                if isinstance(c, dict) and isinstance(c.get(key), str):
                    _choice(c[key], options, f"record.claims[{i}].{key}")
        try:
            check_record_json(rec)
        except ArahError as e:
            raise _bad(f"record.{e.path}" if e.path else "record", str(e)) from None
        try:
            text = canonical_dumps(rec)
        except ArahError as e:
            raise _bad("record", f"must be canonical-JSON-able: {_message(e)}") from None
        if pin is not None:
            pin = _hex64(pin, "pin")
            if pin != rec["value_digest"]:
                raise _bad(
                    "pin",
                    f"is {pin} but the record's value_digest is {rec['value_digest']}; a pin "
                    "is the stored value, whose id is its digest",
                )
        elif rec["origin"] != "authored":
            raise _bad(
                "pin",
                f"is required for a record of origin {rec['origin']!r}: its value cannot be "
                "rebuilt from the recipe alone, so the value blob must be stored",
            )
        object.__setattr__(self, "record_json", text)
        object.__setattr__(self, "pin", pin)
        self._seal()

    @property
    def record(self) -> dict[str, Any]:
        """The record JSON (a fresh copy: changing it never changes this object)."""
        return dict(canonical_loads(self.record_json))

    def to_json(self) -> dict[str, Any]:
        """The object as JSON data (a fresh copy)."""
        return {"format": self.FORMAT, "record": self.record, "pin": self.pin}

    @classmethod
    def from_json(cls, d: object, *, where: str = "record_object") -> RecordObject:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`
        (or ``store.unsupported_format`` for a newer format or enum value)."""
        _plain(d, where, _corrupt, RECORD_JSON_MAX_DEPTH + 1, FORMAT_MAX_BYTES[RECORD_FORMAT])
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        return _load(cls, d, where, lambda: cls(_dict(m["record"], f"{where}.record"), m["pin"]))


# --------------------------------------------------------------------------- tree


@dataclass(frozen=True)
class TreeEntry:
    """A tensor in a tree: its record id and the schema checkpoints use (``kind``,
    ``shape``, ``dtype`` name, ``aliases``: the other full names of a tied tensor, and
    ``requires_grad``, only for floating dtypes)."""

    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {"record", "kind", "shape", "dtype", "aliases", "requires_grad"}
    )

    record: str
    kind: Kind
    shape: tuple[int, ...]
    dtype: str
    aliases: tuple[str, ...]
    requires_grad: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "record", _hex64(self.record, "record"))
        object.__setattr__(self, "kind", _choice(self.kind, _KINDS, "kind"))
        shape = tuple(_int(d, "shape") for d in _seq(self.shape, "shape"))
        if len(shape) > MAX_RANK:
            raise _bad("shape", f"has rank {len(shape)}, more than {MAX_RANK}")
        object.__setattr__(self, "shape", shape)
        if not isinstance(self.dtype, str):
            raise _bad("dtype", f"must be a dtype name, got {type(self.dtype).__name__}")
        try:
            dtype = dtype_from_name(self.dtype)
        except ArahError as e:
            raise _UnknownValue(f"dtype: {_message(e)}", path="dtype") from None
        _io.st_dtype(dtype, "dtype", _bad)
        object.__setattr__(self, "dtype", str(self.dtype))
        numel = math.prod(shape)
        if numel * dtype.itemsize > _io.MAX_BYTES:
            raise _bad("shape", f"declares {numel} elements, more than any file can hold")
        aliases = tuple(_name(a, "aliases") for a in _seq(self.aliases, "aliases"))
        if len(set(aliases)) != len(aliases):
            raise _bad("aliases", "must not repeat a name")
        object.__setattr__(self, "aliases", aliases)
        rg = _bool(self.requires_grad, "requires_grad")
        if rg and not dtype.is_floating_point:
            raise _bad("requires_grad", f"a {self.dtype} tensor cannot require grad")
        object.__setattr__(self, "requires_grad", rg)

    def to_json(self) -> dict[str, Any]:
        """``{"record", "kind", "shape", "dtype", "aliases", "requires_grad"}``."""
        return {
            "record": self.record,
            "kind": self.kind,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "aliases": list(self.aliases),
            "requires_grad": self.requires_grad,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "tree_entry") -> TreeEntry:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, 3, FORMAT_MAX_BYTES[TREE_FORMAT])
        m = _exact(d, cls._KEYS, where)
        return _load(
            cls,
            d,
            where,
            lambda: cls(
                m["record"],
                m["kind"],
                _list(m["shape"], f"{where}.shape"),
                m["dtype"],
                _list(m["aliases"], f"{where}.aliases"),
                m["requires_grad"],
            ),
        )


@dataclass(frozen=True, eq=False)
class TreeObject(_Content):
    """``{"format": "arah-tree-v1", "entries": {segment: {"tree": id} | {"tensor": entry}}}``.

    One level of the model's dotted names: a ``str`` value is a subtree id, a
    :class:`TreeEntry` is a tensor. Segments match ``[A-Za-z0-9_]+``. ``entries`` is a
    read-only, sorted view. Only a root may be empty (an empty model): a subtree id may not
    be :data:`EMPTY_TREE_OID`, so a model has exactly one tree representation.
    """

    FORMAT: ClassVar[str] = TREE_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "entries"})

    entries: Mapping[str, str | TreeEntry]

    def __post_init__(self) -> None:
        out: dict[str, str | TreeEntry] = {}
        for seg, v in _mapping(self.entries, "entries").items():
            if not isinstance(seg, str) or len(seg) > _MAX_NAME or not _SEGMENT_RE.fullmatch(seg):
                raise _bad("entries", f"segment {seg!r:.80} must match [A-Za-z0-9_]+")
            where = f"entries[{seg!r}]"
            if isinstance(v, TreeEntry):
                out[str(seg)] = v
            elif isinstance(v, str):
                oid = _hex64(v, where)
                if oid == _EMPTY_TREE:
                    raise _bad(where, "is the empty tree; an empty subtree is left out")
                out[str(seg)] = oid
            else:
                raise _bad(where, f"must be a subtree id or a TreeEntry, got {type(v).__name__}")
        object.__setattr__(self, "entries", _frozen(out))
        self._seal()

    def to_json(self) -> dict[str, Any]:
        """The object as JSON data."""
        return {
            "format": self.FORMAT,
            "entries": {
                seg: {"tree": v} if isinstance(v, str) else {"tensor": v.to_json()}
                for seg, v in self.entries.items()
            },
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "tree") -> TreeObject:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`
        (or ``store.unsupported_format`` for a newer format or enum value)."""
        _plain(d, where, _corrupt, 6, FORMAT_MAX_BYTES[TREE_FORMAT])
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        entries: dict[str, str | TreeEntry] = {}
        for seg, v in _dict(m["entries"], f"{where}.entries").items():
            w = f"{where}.entries[{seg!r}]"
            e = _dict(v, w)
            if set(e) == {"tree"}:
                entries[seg] = e["tree"]
            elif set(e) == {"tensor"}:
                entries[seg] = TreeEntry.from_json(e["tensor"], where=f"{w}.tensor")
            else:
                raise _corrupt(w, f"must be {{'tree': id}} or {{'tensor': entry}}, got {sorted(e)}")
        return _load(cls, d, where, lambda: cls(entries))


_EMPTY_TREE = hashlib.sha256(b'{"entries":{},"format":"arah-tree-v1"}').hexdigest()
EMPTY_TREE_OID: str = _EMPTY_TREE
"""Id of the empty tree: the root of a model with no tensors, never a subtree."""


def build_trees(flat: Mapping[str, TreeEntry]) -> tuple[str, list[TreeObject]]:
    """Nest ``{dotted name: TreeEntry}`` by name segment into tree objects.

    Returns the root id and every distinct tree object, children before the trees that
    name them (the root is last), so writing them in order never leaves a dangling id.
    Identical subtrees share one object, and an unchanged subtree keeps its id. A name may
    not be both a tensor and a prefix of another name, and no name (or alias) may repeat.
    """
    root: dict[str, Any] = {}
    seen: set[str] = set()
    for name, e in _mapping(flat, "flat").items():
        _name(name, "flat")
        if not isinstance(e, TreeEntry):
            raise _bad(f"flat[{name!r}]", f"must be a TreeEntry, got {type(e).__name__}")
        for n in (name, *e.aliases):
            if n in seen:
                raise _bad(f"flat[{name!r}]", f"name {n!r} appears more than once")
            seen.add(n)
        *parents, leaf = name.split(".")
        node = root
        for i, seg in enumerate(parents):
            child = node.setdefault(seg, {})
            if not isinstance(child, dict):
                prefix = ".".join(parents[: i + 1])
                raise _bad(f"flat[{name!r}]", f"{prefix!r} is a tensor, so it cannot hold {name!r}")
            node = child
        if leaf in node:
            raise _bad(f"flat[{name!r}]", f"{name!r} is a tensor and a prefix of another name")
        node[leaf] = e

    out: list[TreeObject] = []
    known: set[str] = set()
    ids: dict[int, str] = {}
    # Iterative post-order: names may have thousands of segments.
    stack: list[tuple[dict[str, Any], bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if not expanded:
            stack.append((node, True))
            stack.extend((v, False) for v in node.values() if isinstance(v, dict))
            continue
        tree = TreeObject(
            {seg: ids[id(v)] if isinstance(v, dict) else v for seg, v in node.items()}
        )
        ids[id(node)] = tree.oid
        if tree.oid not in known:
            known.add(tree.oid)
            out.append(tree)
    return ids[id(root)], out


def update_trees(
    load: Callable[[str], TreeObject],
    root: str,
    changes: Mapping[str, TreeEntry | None],
) -> tuple[str, list[TreeObject]]:
    """The trees of ``root`` with ``changes`` applied: ``{dotted name: TreeEntry}`` sets a
    tensor, ``{name: None}`` removes one (a subtree left empty is removed too).

    Only the trees on the changed names' paths are rebuilt: every other subtree keeps its
    id, so the cost is the changed names times the depth (plus reading those trees with
    ``load``, usually :meth:`arah.store.Store.tree`), not the model's size. The result is
    exactly what :func:`build_trees` gives for the whole updated name set (the same root
    id). Returns the root id and the new tree objects, children first. Raises
    :class:`~arah.errors.StoreError` (``store.invalid``) when a name would be both a tensor
    and a prefix of another, or a removed name is not a tensor of ``root``. Alias
    uniqueness across the whole tree is not re-checked (the caller changes a tree it
    built).
    """
    at: dict[tuple[str, ...], dict[str, TreeEntry | None]] = {}
    for name, e in _mapping(changes, "changes").items():
        _name(name, "changes")
        if e is not None and not isinstance(e, TreeEntry):
            raise _bad(f"changes[{name!r}]", f"must be a TreeEntry or None, got {type(e).__name__}")
        *parents, leaf = name.split(".")
        at.setdefault(tuple(parents), {})[leaf] = e
    paths: set[tuple[str, ...]] = {()}
    for p in at:
        paths.update(p[:i] for i in range(1, len(p) + 1))
    kids: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    for p in paths:
        if p:
            kids.setdefault(p[:-1], []).append(p)
    loaded: dict[str, dict[str, str | TreeEntry]] = {}

    def entries_of(oid: str | None) -> dict[str, str | TreeEntry]:
        if oid is None:
            return {}
        if oid not in loaded:
            loaded[oid] = dict(load(oid).entries)
        return dict(loaded[oid])

    old: dict[tuple[str, ...], str | None] = {(): None if root == _EMPTY_TREE else root}
    for p in sorted(paths, key=len):  # top-down: the old subtree id of every path
        if not p:
            continue
        v = entries_of(old[p[:-1]]).get(p[-1])
        if isinstance(v, TreeEntry):
            # Allowed when p is deleted in the same change set (replaced by a subtree).
            parent_at = at.get(p[:-1])
            if parent_at is None or p[-1] not in parent_at or parent_at[p[-1]] is not None:
                raise _bad("changes", f"{'.'.join(p)!r} is a tensor, so it cannot hold other names")
            v = None
        old[p] = v
    new: dict[tuple[str, ...], str | None] = {}
    out: list[TreeObject] = []
    known: set[str] = set()
    for p in sorted(paths, key=len, reverse=True):  # bottom-up: children first
        entries = entries_of(old[p])
        local = at.get(p, {})
        # 1. Remove deleted tensors first (must currently be a tensor, never a subtree or absent).
        for seg, e in local.items():
            if e is not None:
                continue
            cur = entries.get(seg)
            name = ".".join((*p, seg))
            if isinstance(cur, str):
                raise _bad(f"changes[{name!r}]", f"{name!r} is a prefix of other names")
            if cur is None:
                raise _bad(f"changes[{name!r}]", f"{name!r} is not a tensor of the tree")
            del entries[seg]
        # 2. Apply updated child subtrees (emptied subtrees are removed before tensor writes).
        for child in kids.get(p, ()):
            seg = child[-1]
            oid = new[child]
            if oid is None:
                if isinstance(entries.get(seg), str):
                    del entries[seg]
            else:
                if isinstance(entries.get(seg), TreeEntry):
                    name = ".".join(child)
                    raise _bad("changes", f"{name!r} is a tensor, so it cannot hold other names")
                entries[seg] = oid
        # 3. Apply added/updated tensors (must not collide with a surviving or new subtree).
        for seg, e in local.items():
            if e is None:
                continue
            cur = entries.get(seg)
            name = ".".join((*p, seg))
            if isinstance(cur, str):
                raise _bad(f"changes[{name!r}]", f"{name!r} is a prefix of other names")
            entries[seg] = e
        if not entries and p:
            new[p] = None
            continue
        tree = TreeObject(entries)
        new[p] = tree.oid
        if tree.oid not in known:
            known.add(tree.oid)
            out.append(tree)
    top = new[()]
    assert top is not None  # the root is always built (an empty root is the empty tree)
    return top, out


# --------------------------------------------------------------------------- commit parts


@dataclass(frozen=True)
class Harness:
    """What the editing harness allowed and spent (filled by later phases; all optional).

    ``tools_allowed`` is sorted and without duplicates; the counts are ints >= 0.
    """

    _KEYS: ClassVar[frozenset[str]] = frozenset({"tools_allowed", "forward_passes", "eval_queries"})

    tools_allowed: tuple[str, ...] | None = None
    forward_passes: int | None = None
    eval_queries: int | None = None

    def __post_init__(self) -> None:
        if self.tools_allowed is not None:
            tools = tuple(
                _text(t, "tools_allowed") for t in _seq(self.tools_allowed, "tools_allowed")
            )
            object.__setattr__(self, "tools_allowed", _sorted_unique(tools, "tools_allowed"))
        object.__setattr__(self, "forward_passes", _opt_int(self.forward_passes, "forward_passes"))
        object.__setattr__(self, "eval_queries", _opt_int(self.eval_queries, "eval_queries"))

    def to_json(self) -> dict[str, Any]:
        """``{"tools_allowed": [str] | null, "forward_passes", "eval_queries"}``."""
        return {
            "tools_allowed": None if self.tools_allowed is None else list(self.tools_allowed),
            "forward_passes": self.forward_passes,
            "eval_queries": self.eval_queries,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "harness") -> Harness:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, 2, FORMAT_MAX_BYTES[COMMIT_FORMAT])
        m = _exact(d, cls._KEYS, where)
        tools = _opt_list(m["tools_allowed"], f"{where}.tools_allowed")
        return _load(cls, d, where, lambda: cls(tools, m["forward_passes"], m["eval_queries"]))


@dataclass(frozen=True)
class GradientInfo:
    """The measured gradient-informed label of a commit.

    * ``label``: ``detected`` exactly when there is evidence (``hook_events > 0`` or some
      parameter had a ``.grad``), else ``declared`` (which needs ``declared_note``) or
      ``unknown``. Never "clean": no evidence is not proof of no training.
    * ``hook_events``: tensor-hook calls since the parent commit. The unit is one per
      parameter per gradient computation (each ``backward()`` or ``autograd.grad`` that
      computes a parameter's gradient counts 1 for that parameter).
    * ``grad_present``: sorted names of parameters with a ``.grad``, at most
      :data:`GRAD_PRESENT_MAX` of them; ``grad_present_total`` is the full count.
    * ``tracked``: whether gradient hooks were installed on the model (hook events need it).
    """

    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {"label", "hook_events", "grad_present", "grad_present_total", "declared_note", "tracked"}
    )

    label: Literal["detected", "declared", "unknown"]
    hook_events: int
    grad_present: tuple[str, ...]
    grad_present_total: int
    declared_note: str | None
    tracked: bool

    def __post_init__(self) -> None:
        label = _choice(self.label, _LABELS, "label")
        events = _int(self.hook_events, "hook_events")
        names = tuple(_name(n, "grad_present") for n in _seq(self.grad_present, "grad_present"))
        _sorted_unique(names, "grad_present")
        total = _int(self.grad_present_total, "grad_present_total")
        if len(names) > GRAD_PRESENT_MAX:
            raise _bad("grad_present", f"lists at most {GRAD_PRESENT_MAX} names, got {len(names)}")
        if len(names) != min(total, GRAD_PRESENT_MAX):
            raise _bad(
                "grad_present",
                f"must list min(grad_present_total, {GRAD_PRESENT_MAX}) = "
                f"{min(total, GRAD_PRESENT_MAX)} names, got {len(names)}",
            )
        note = _opt_text(self.declared_note, "declared_note")
        tracked = _bool(self.tracked, "tracked")
        if events > 0 and not tracked:
            raise _bad("hook_events", f"is {events} but no hooks were installed (tracked=False)")
        evidence = events > 0 or total > 0
        if evidence and label != "detected":
            raise _bad(
                "label",
                f"is {label!r} but gradients were seen (hook_events={events}, "
                f"grad_present_total={total}); it must be 'detected'",
            )
        if label == "detected" and not evidence:
            raise _bad("label", "is 'detected' but hook_events and grad_present_total are 0")
        if label == "declared" and note is None:
            raise _bad("declared_note", "is required when label is 'declared'")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "hook_events", events)
        object.__setattr__(self, "grad_present", names)
        object.__setattr__(self, "grad_present_total", total)
        object.__setattr__(self, "declared_note", note)
        object.__setattr__(self, "tracked", tracked)

    def to_json(self) -> dict[str, Any]:
        """The label as JSON data."""
        return {
            "label": self.label,
            "hook_events": self.hook_events,
            "grad_present": list(self.grad_present),
            "grad_present_total": self.grad_present_total,
            "declared_note": self.declared_note,
            "tracked": self.tracked,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "gradient") -> GradientInfo:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, 2, FORMAT_MAX_BYTES[COMMIT_FORMAT])
        m = _exact(d, cls._KEYS, where)
        present = _list(m["grad_present"], f"{where}.grad_present")
        return _load(
            cls,
            d,
            where,
            lambda: cls(
                m["label"],
                m["hook_events"],
                present,
                m["grad_present_total"],
                m["declared_note"],
                m["tracked"],
            ),
        )


@dataclass(frozen=True, init=False)
class VerifierOutcome:
    """One verifier's result.

    * ``name`` and ``version`` of the verifier;
    * ``kind``: how strong the check is: ``structural``, ``sampled``, ``exhaustive``,
      ``bound_verified`` or ``model_checked``;
    * ``status``: ``pass``, ``fail``, ``inconclusive``, ``error`` or ``skipped``;
    * ``findings``: free text, in the order reported;
    * ``details``: optional JSON object (for example tool, tool version, hardware, a
      counterexample object id), at most :data:`DETAILS_MAX_BYTES` and
      :data:`JSON_MAX_DEPTH` deep, held as canonical text (``details_json``); the
      :attr:`details` property returns a fresh parsed copy.
    """

    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {"name", "version", "kind", "status", "findings", "details"}
    )

    name: str
    version: str
    kind: Literal["structural", "sampled", "exhaustive", "bound_verified", "model_checked"]
    status: Literal["pass", "fail", "inconclusive", "error", "skipped"]
    findings: tuple[str, ...]
    details_json: str | None

    def __init__(
        self,
        name: str,
        version: str,
        kind: str,
        status: str,
        findings: Sequence[str] = (),
        details: Mapping[str, Any] | None = None,
    ) -> None:
        set_ = object.__setattr__
        set_(self, "name", _text(name, "name"))
        set_(self, "version", _text(version, "version"))
        set_(self, "kind", _choice(kind, _VERIFIER_KINDS, "kind"))
        set_(self, "status", _choice(status, _STATUSES, "status"))
        set_(self, "findings", tuple(_text(f, "findings") for f in _seq(findings, "findings")))
        if details is None:
            set_(self, "details_json", None)
        else:
            if not isinstance(details, Mapping):
                raise _bad("details", f"must be a mapping, got {type(details).__name__}")
            text = _json_text(dict(details), "details", JSON_MAX_DEPTH, DETAILS_MAX_BYTES)
            set_(self, "details_json", text)

    @property
    def details(self) -> dict[str, Any] | None:
        """The details (a fresh copy), or None."""
        return None if self.details_json is None else dict(canonical_loads(self.details_json))

    def to_json(self) -> dict[str, Any]:
        """``{"name", "version", "kind", "status", "findings", "details"}``."""
        return {
            "name": self.name,
            "version": self.version,
            "kind": self.kind,
            "status": self.status,
            "findings": list(self.findings),
            "details": self.details,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "verifier") -> VerifierOutcome:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, JSON_MAX_DEPTH + 1, FORMAT_MAX_BYTES[COMMIT_FORMAT])
        m = _exact(d, cls._KEYS, where)
        findings = _list(m["findings"], f"{where}.findings")
        details = None if m["details"] is None else _dict(m["details"], f"{where}.details")
        return _load(
            cls,
            d,
            where,
            lambda: cls(m["name"], m["version"], m["kind"], m["status"], findings, details),
        )


@dataclass(frozen=True)
class CheckResults:
    """The checks a commit passed through: ``audit_ok``, the ``drift_check`` mode
    (``full`` hashes every value, ``fast`` trusts version counters), each verifier's
    outcome (in run order, names unique), the sorted names whose diff alarm fired, and
    ``on_alarm`` (``record`` or ``block``)."""

    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {"audit_ok", "drift_check", "verifiers", "alarms", "on_alarm"}
    )

    audit_ok: bool
    drift_check: Literal["full", "fast"]
    verifiers: tuple[VerifierOutcome, ...]
    alarms: tuple[str, ...]
    on_alarm: Literal["record", "block"]

    def __post_init__(self) -> None:
        object.__setattr__(self, "audit_ok", _bool(self.audit_ok, "audit_ok"))
        object.__setattr__(
            self, "drift_check", _choice(self.drift_check, _DRIFT_CHECKS, "drift_check")
        )
        verifiers = _seq(self.verifiers, "verifiers")
        for v in verifiers:
            if not isinstance(v, VerifierOutcome):
                raise _bad("verifiers", f"must hold VerifierOutcome, got {type(v).__name__}")
        if len({v.name for v in verifiers}) != len(verifiers):
            raise _bad("verifiers", "must not repeat a verifier name")
        object.__setattr__(self, "verifiers", verifiers)
        alarms = tuple(_name(n, "alarms") for n in _seq(self.alarms, "alarms"))
        object.__setattr__(self, "alarms", _sorted_unique(alarms, "alarms"))
        object.__setattr__(self, "on_alarm", _choice(self.on_alarm, _ON_ALARM, "on_alarm"))

    def to_json(self) -> dict[str, Any]:
        """The check results as JSON data."""
        return {
            "audit_ok": self.audit_ok,
            "drift_check": self.drift_check,
            "verifiers": [v.to_json() for v in self.verifiers],
            "alarms": list(self.alarms),
            "on_alarm": self.on_alarm,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "checks") -> CheckResults:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, JSON_MAX_DEPTH + 3, FORMAT_MAX_BYTES[COMMIT_FORMAT])
        m = _exact(d, cls._KEYS, where)
        verifiers = tuple(
            VerifierOutcome.from_json(v, where=f"{where}.verifiers[{i}]")
            for i, v in enumerate(_list(m["verifiers"], f"{where}.verifiers"))
        )
        alarms = _list(m["alarms"], f"{where}.alarms")
        return _load(
            cls,
            d,
            where,
            lambda: cls(m["audit_ok"], m["drift_check"], verifiers, alarms, m["on_alarm"]),
        )


# --------------------------------------------------------------------------- changes


def change_stats_problem(
    numel: int,
    changed: int,
    max_abs_delta: float,
    old_rms: float,
    nonfinite_old: int,
    nonfinite_new: int,
    nonfinite_introduced: int,
    changed_finite: int,
) -> str | None:
    """Why these change statistics are inconsistent, or ``None`` when they are consistent.

    Arguments are already type-checked (ints >= 0, floats >= 0 and not NaN). Every rule
    holds for any real edit: each element of the tensor is finite on both sides, or
    non-finite on one or both; ``changed_finite`` counts the changed elements finite on both
    sides, and the other ``changed - changed_finite`` (the changed non-finite elements) are
    introduced (new non-finite, other than NaN -> NaN), repaired (old non-finite, new
    finite) or a NaN replaced by a NaN. Shared by :class:`TensorChange` and
    :class:`arah.edit.stats.DeltaStats` so the two can never disagree.
    """
    for name, n in (
        ("changed", changed),
        ("nonfinite_old", nonfinite_old),
        ("nonfinite_new", nonfinite_new),
    ):
        if n > numel:
            return f"{name} is {n}, more than numel {numel}"
    if changed_finite > changed:
        return f"changed_finite is {changed_finite}, more than changed {changed}"
    changed_nonfinite = changed - changed_finite
    if nonfinite_introduced > changed_nonfinite:
        return (
            f"nonfinite_introduced is {nonfinite_introduced}, more than the {changed_nonfinite} "
            "changed non-finite elements (changed - changed_finite)"
        )
    if nonfinite_introduced > nonfinite_new:
        return (
            f"nonfinite_introduced is {nonfinite_introduced}, more than nonfinite_new "
            f"{nonfinite_new}"
        )
    if changed_nonfinite - nonfinite_introduced > nonfinite_old:
        return (
            f"{changed_nonfinite - nonfinite_introduced} changed non-finite elements were not "
            f"introduced, so they were non-finite before, but nonfinite_old is {nonfinite_old}"
        )
    if nonfinite_new > nonfinite_old + nonfinite_introduced:
        return (
            f"nonfinite_new is {nonfinite_new}, more than nonfinite_old + nonfinite_introduced "
            f"({nonfinite_old} + {nonfinite_introduced})"
        )
    if nonfinite_old > nonfinite_new + changed_nonfinite - nonfinite_introduced:
        return (
            f"nonfinite_old is {nonfinite_old}, more than nonfinite_new plus the repaired "
            f"elements ({nonfinite_new} + {changed_nonfinite - nonfinite_introduced})"
        )
    if changed_finite > numel - max(nonfinite_old, nonfinite_new):
        return (
            f"changed_finite is {changed_finite}, more than the elements finite on both sides "
            f"(at most numel - max(nonfinite_old, nonfinite_new) = "
            f"{numel - max(nonfinite_old, nonfinite_new)})"
        )
    if changed_finite == 0 and max_abs_delta != 0:
        return f"max_abs_delta is {max_abs_delta!r}, but no element finite on both sides changed"
    if nonfinite_old == numel and old_rms != 0:
        return f"old_rms is {old_rms!r}, but the old tensor has no finite values"
    return None


_STATS: tuple[str, ...] = (
    "changed",
    "max_abs_delta",
    "old_rms",
    "nonfinite_old",
    "nonfinite_new",
    "nonfinite_introduced",
    "changed_finite",
)


@dataclass(frozen=True)
class TensorChange:
    """How one tensor changed in a commit.

    * ``change``: ``added``, ``modified``, ``deleted`` or ``record_only`` (the record
      changed, the value did not);
    * ``numel``: the element count (of the new tensor, or the old one when deleted); a
      ``modified`` tensor has at least one element;
    * the exact change statistics (see :class:`arah.edit.stats.DeltaStats`), all set or
      all null, and set only for ``modified`` (then ``1 <= changed <= numel``):

      - ``changed``: elements whose bits differ;
      - ``max_abs_delta``: largest ``|new - old|`` over changed elements finite on both
        sides; ``old_rms``: RMS of the finite old values (floats >= 0, inf allowed, never
        NaN);
      - ``nonfinite_old`` / ``nonfinite_new``: non-finite elements before / after;
      - ``nonfinite_introduced``: changed elements whose new value is non-finite (a NaN
        replaced by a NaN excepted);
      - ``changed_finite``: changed elements finite on both sides;

      they must be consistent (:func:`change_stats_problem`);
    * ``alarm``: whether the diff alarm fired (only with statistics);
    * ``overlays``: ``{"kept", "added", "removed"}`` overlay counts (all 0 when deleted).
    """

    _KEYS: ClassVar[frozenset[str]] = frozenset({"change", "numel", *_STATS, "alarm", "overlays"})

    change: Literal["added", "modified", "deleted", "record_only"]
    numel: int
    changed: int | None
    max_abs_delta: float | None
    old_rms: float | None
    nonfinite_old: int | None
    nonfinite_new: int | None
    nonfinite_introduced: int | None
    changed_finite: int | None
    alarm: bool
    overlays: Mapping[str, int]

    def __post_init__(self) -> None:
        change = _choice(self.change, _CHANGE_KINDS, "change")
        numel = _int(self.numel, "numel")
        if change == "modified" and numel == 0:
            raise _bad("numel", "is 0, but a tensor with no elements cannot be 'modified'")
        given = {name: getattr(self, name) for name in _STATS}
        stats: dict[str, Any] = dict.fromkeys(_STATS)
        if all(v is None for v in given.values()):
            pass
        elif any(v is None for v in given.values()):
            raise _bad("changed", f"the statistics {', '.join(_STATS)} are all set or all null")
        else:
            if change != "modified":
                raise _bad("change", f"statistics are recorded only for 'modified', not {change!r}")
            for name, v in given.items():
                if name in ("max_abs_delta", "old_rms"):
                    stats[name] = _float(v, name)
                else:
                    stats[name] = _int(v, name, 1 if name == "changed" else 0)
            problem = change_stats_problem(numel, *(stats[name] for name in _STATS))
            if problem is not None:
                raise _bad("changed", problem)
        alarm = _bool(self.alarm, "alarm")
        if alarm and stats["changed"] is None:
            raise _bad("alarm", "can fire only for a modified tensor with statistics")
        ov = _mapping(self.overlays, "overlays")
        if set(ov) != _OVERLAY_KEYS:
            raise _bad(
                "overlays", f"needs exactly the keys {sorted(_OVERLAY_KEYS)}, got {list(ov)}"
            )
        counts = {str(k): _int(v, f"overlays.{k}") for k, v in ov.items()}
        if change == "deleted" and any(counts.values()):
            raise _bad("overlays", "must all be 0 for a deleted tensor")
        for name, value in (
            ("change", change),
            ("numel", numel),
            *stats.items(),
            ("alarm", alarm),
            ("overlays", _frozen(counts)),
        ):
            object.__setattr__(self, name, value)

    def __hash__(self) -> int:
        return hash(
            (
                *(getattr(self, f.name) for f in fields(self) if f.name != "overlays"),
                tuple(self.overlays.items()),
            )
        )

    def to_json(self) -> dict[str, Any]:
        """The change as JSON data."""
        return {
            "change": self.change,
            "numel": self.numel,
            **{name: getattr(self, name) for name in _STATS},
            "alarm": self.alarm,
            "overlays": dict(self.overlays),
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "tensor_change") -> TensorChange:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where, _corrupt, 2, FORMAT_MAX_BYTES[CHANGES_FORMAT])
        m = _exact(d, cls._KEYS, where)
        overlays = _exact(m["overlays"], _OVERLAY_KEYS, f"{where}.overlays")
        return _load(
            cls,
            d,
            where,
            lambda: cls(
                m["change"],
                m["numel"],
                m["changed"],
                m["max_abs_delta"],
                m["old_rms"],
                m["nonfinite_old"],
                m["nonfinite_new"],
                m["nonfinite_introduced"],
                m["changed_finite"],
                m["alarm"],
                overlays,
            ),
        )


@dataclass(frozen=True, eq=False)
class Changes(_Content):
    """``{"format": "arah-changes-v1", "tensors": {name: TensorChange}}`` (a read-only,
    sorted view; names are tensor names). One part of a commit's changes (see
    :attr:`Commit.changes`); never empty, since a commit with no tensor changes lists no
    parts."""

    FORMAT: ClassVar[str] = CHANGES_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "tensors"})

    tensors: Mapping[str, TensorChange]

    def __post_init__(self) -> None:
        out: dict[str, TensorChange] = {}
        for name, c in _mapping(self.tensors, "tensors").items():
            _name(name, "tensors")
            if not isinstance(c, TensorChange):
                raise _bad(f"tensors[{name!r}]", f"must be a TensorChange, got {type(c).__name__}")
            out[str(name)] = c
        if not out:
            raise _bad(
                "tensors", "is empty; a commit with no tensor changes lists no changes parts"
            )
        object.__setattr__(self, "tensors", _frozen(out))
        self._seal()

    def to_json(self) -> dict[str, Any]:
        """The object as JSON data."""
        return {
            "format": self.FORMAT,
            "tensors": {n: c.to_json() for n, c in self.tensors.items()},
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "changes") -> Changes:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`
        (or ``store.unsupported_format`` for a newer format or enum value)."""
        _plain(d, where, _corrupt, 5, FORMAT_MAX_BYTES[CHANGES_FORMAT])
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        tensors = {
            n: TensorChange.from_json(c, where=f"{where}.tensors[{n!r}]")
            for n, c in _dict(m["tensors"], f"{where}.tensors").items()
        }
        return _load(cls, d, where, lambda: cls(tensors))


def changes_parts_problem(parts: Sequence[Changes]) -> str | None:
    """Why ``parts`` cannot be one commit's changes, or ``None`` when they can.

    A commit's changes parts (in :attr:`Commit.changes` order) are at most
    :data:`CHANGES_MAX_PARTS`, each non-empty (a :class:`Changes` always is), and strictly
    ordered and disjoint by tensor name: every name of a part sorts after every name of the
    part before it. Used when building (:func:`arah.edit.stats.build_changes`) and by fsck,
    which reads the parts a commit lists and checks them across objects.
    """
    if len(parts) > CHANGES_MAX_PARTS:
        return f"{len(parts)} changes parts, more than the {CHANGES_MAX_PARTS} a commit may list"
    last: str | None = None
    for i, part in enumerate(parts):
        names = list(part.tensors)  # sorted, never empty
        if last is not None and names[0] <= last:
            return (
                f"changes part {i} starts at {names[0]!r}, not after {last!r} where part {i - 1} "
                "ends: parts must be in strict name order and disjoint"
            )
        last = names[-1]
    return None


# --------------------------------------------------------------------------- commit


def check_extensions(extensions: object) -> str:
    """Check a commit's ``extensions`` and return their canonical JSON text.

    A mapping of dotted namespaced keys (``[a-z0-9_]+`` segments, at least two, like
    ``phase8.ledger``) to plain JSON data, at most :data:`JSON_MAX_DEPTH` deep and
    :data:`EXTENSIONS_MAX_BYTES` canonical bytes. Raises :class:`~arah.errors.StoreError`
    (``store.invalid``, ``path`` starting with ``extensions``). :class:`Commit` uses it, and a
    transaction calls it when it is opened, before anything is applied."""
    ext = dict(_mapping(extensions, "extensions"))
    for k in ext:
        if not isinstance(k, str) or not _EXT_KEY_RE.fullmatch(k):
            raise _bad(
                "extensions",
                f"key {k!r:.80} must be a dotted namespaced key like 'phase8.ledger' "
                "([a-z0-9_]+ segments, at least two)",
            )
    return _json_text(ext, "extensions", JSON_MAX_DEPTH, EXTENSIONS_MAX_BYTES)


def _changes_ids(changes: object) -> tuple[str, ...]:
    ids = tuple(_hex64(c, "changes") for c in _seq(changes, "changes"))
    if len(ids) > CHANGES_MAX_PARTS:
        raise _bad(
            "changes",
            f"lists {len(ids)} parts, more than the {CHANGES_MAX_PARTS} a commit may list",
        )
    if len(set(ids)) != len(ids):
        raise _bad("changes", "lists a duplicate part id (parts are disjoint by tensor name)")
    return ids


def _environment(env: object) -> Mapping[str, str | tuple[str, ...]]:
    m = dict(_mapping(env, "environment"))
    keys = set(m)
    if not (_ENV_KEYS <= keys <= _ENV_KEYS | {_ENV_HARDWARE}):
        raise _bad(
            "environment",
            f"needs exactly the keys {sorted(_ENV_KEYS)} and optionally {_ENV_HARDWARE!r}, "
            f"got {sorted(map(str, keys))}",
        )
    out: dict[str, str | tuple[str, ...]] = {}
    for k, v in m.items():
        where = f"environment.{k}"
        if k == _ENV_HARDWARE:
            devices = tuple(_text(x, where, _MAX_DEVICE) for x in _seq(v, where))
            if not devices:
                raise _bad(where, "must list at least one device (leave the key out if unknown)")
            out[k] = devices
        else:
            out[k] = _text(v, where, _MAX_NAME)
    return _frozen(out)


@dataclass(frozen=True, eq=False, init=False)
class Commit(_Content):
    """``arah-commit-v1``: one immutable step of a model's weight history.

    * ``parents``: ids of the parent commits (0 for a root commit, 1 otherwise; the JSON
      list leaves room for merges in a later format version);
    * ``tree``: the root :class:`TreeObject` id;
    * ``changes``: the ids of the commit's :class:`Changes` parts, in name-range order (at
      most :data:`CHANGES_MAX_PARTS`, no duplicates; empty only when no tensor changed).
      Their strict order and disjointness by tensor name span objects, so they are checked
      when the parts are built and by fsck, with :func:`changes_parts_problem`;
    * ``model_class`` (``module:qualname``), ``why``, ``message`` (or None), ``author``,
      ``time_ns`` (ns since the epoch), ``store_genesis`` (the store's 32-hex id);
    * ``environment``: versions and platform, as in checkpoints, plus an optional
      ``hardware`` list of device strings;
    * ``gradient``, ``harness``, ``checks``: see :class:`GradientInfo`, :class:`Harness`,
      :class:`CheckResults`;
    * ``unchecked_allowed``: sorted names of unchecked state the commit does not cover;
    * ``extensions``: ``{"ns.key": JSON data}`` for later phases, stored and shown but never
      interpreted by core; keys match ``[a-z0-9_]+(\\.[a-z0-9_]+)+``, the canonical size is
      at most :data:`EXTENSIONS_MAX_BYTES` and the nesting at most :data:`JSON_MAX_DEPTH`.
      Held as canonical text (``extensions_json``); the :attr:`extensions` property returns
      a fresh parsed copy.
    """

    FORMAT: ClassVar[str] = COMMIT_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "format",
            "parents",
            "tree",
            "model_class",
            "why",
            "message",
            "author",
            "time_ns",
            "environment",
            "store_genesis",
            "gradient",
            "harness",
            "checks",
            "changes",
            "unchecked_allowed",
            "extensions",
        }
    )

    parents: tuple[str, ...]
    tree: str
    model_class: str
    why: str
    message: str | None
    author: str
    time_ns: int
    environment: Mapping[str, str | tuple[str, ...]]
    store_genesis: str
    gradient: GradientInfo
    harness: Harness
    checks: CheckResults
    changes: tuple[str, ...]
    unchecked_allowed: tuple[str, ...]
    extensions_json: str

    def __init__(
        self,
        parents: Sequence[str],
        tree: str,
        model_class: str,
        why: str,
        message: str | None,
        author: str,
        time_ns: int,
        environment: Mapping[str, Any],
        store_genesis: str,
        gradient: GradientInfo,
        harness: Harness,
        checks: CheckResults,
        changes: Sequence[str],
        unchecked_allowed: Sequence[str],
        extensions: Mapping[str, Any],
    ) -> None:
        set_ = object.__setattr__
        ps = tuple(_hex64(p, "parents") for p in _seq(parents, "parents"))
        if len(ps) > 1:
            raise _bad("parents", f"has {len(ps)} ids; arah-commit-v1 has at most one (no merges)")
        set_(self, "parents", ps)
        set_(self, "tree", _hex64(tree, "tree"))
        mc = _text(model_class, "model_class", _MAX_NAME)
        if not _CLASS_RE.fullmatch(mc):
            raise _bad("model_class", f"must be 'module:qualname', got {mc!r:.80}")
        set_(self, "model_class", mc)
        set_(self, "why", _text(why, "why"))
        set_(self, "message", _opt_text(message, "message"))
        set_(self, "author", _text(author, "author"))
        set_(self, "time_ns", _int(time_ns, "time_ns"))
        set_(self, "environment", _environment(environment))
        if not isinstance(store_genesis, str) or not _HEX32_RE.fullmatch(store_genesis):
            raise _bad(
                "store_genesis",
                f"must be 32 lowercase hex characters, got {store_genesis!r:.80}",
            )
        set_(self, "store_genesis", store_genesis)
        for name, value, typ in (
            ("gradient", gradient, GradientInfo),
            ("harness", harness, Harness),
            ("checks", checks, CheckResults),
        ):
            if not isinstance(value, typ):
                raise _bad(name, f"must be a {typ.__name__}, got {type(value).__name__}")
            set_(self, name, value)
        set_(self, "changes", _changes_ids(changes))
        unchecked = tuple(
            _text(n, "unchecked_allowed", _MAX_NAME)
            for n in _seq(unchecked_allowed, "unchecked_allowed")
        )
        set_(self, "unchecked_allowed", _sorted_unique(unchecked, "unchecked_allowed"))
        set_(self, "extensions_json", check_extensions(extensions))
        self._seal()

    @property
    def extensions(self) -> dict[str, Any]:
        """The extensions (a fresh copy: changing it never changes this commit)."""
        return dict(canonical_loads(self.extensions_json))

    def to_json(self) -> dict[str, Any]:
        """The commit as JSON data (a fresh copy)."""
        return {
            "format": self.FORMAT,
            "parents": list(self.parents),
            "tree": self.tree,
            "model_class": self.model_class,
            "why": self.why,
            "message": self.message,
            "author": self.author,
            "time_ns": self.time_ns,
            "environment": {
                k: list(v) if isinstance(v, tuple) else v for k, v in self.environment.items()
            },
            "store_genesis": self.store_genesis,
            "gradient": self.gradient.to_json(),
            "harness": self.harness.to_json(),
            "checks": self.checks.to_json(),
            "changes": list(self.changes),
            "unchecked_allowed": list(self.unchecked_allowed),
            "extensions": self.extensions,
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "commit") -> Commit:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`
        (or ``store.unsupported_format`` for a newer format or enum value)."""
        _plain(d, where, _corrupt, _OBJECT_DEPTH, FORMAT_MAX_BYTES[COMMIT_FORMAT])
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        parents = _list(m["parents"], f"{where}.parents")
        environment = dict(_dict(m["environment"], f"{where}.environment"))
        if _ENV_HARDWARE in environment:
            environment[_ENV_HARDWARE] = _list(
                environment[_ENV_HARDWARE], f"{where}.environment.{_ENV_HARDWARE}"
            )
        gradient = GradientInfo.from_json(m["gradient"], where=f"{where}.gradient")
        harness = Harness.from_json(m["harness"], where=f"{where}.harness")
        checks = CheckResults.from_json(m["checks"], where=f"{where}.checks")
        changes = _list(m["changes"], f"{where}.changes")
        unchecked = _list(m["unchecked_allowed"], f"{where}.unchecked_allowed")
        extensions = _dict(m["extensions"], f"{where}.extensions")
        return _load(
            cls,
            d,
            where,
            lambda: cls(
                parents,
                m["tree"],
                m["model_class"],
                m["why"],
                m["message"],
                m["author"],
                m["time_ns"],
                environment,
                m["store_genesis"],
                gradient,
                harness,
                checks,
                changes,
                unchecked,
                extensions,
            ),
        )


# --------------------------------------------------------------------------- exposure


def _utf8_str(v: object, where: str, *, empty: bool = False) -> str:
    """A str of valid UTF-8 (non-empty unless ``empty``). No length cap beyond the object's
    byte bound: the exposure ledger accepts any non-empty name, and a batch it can write
    to a file must be writable to the store too."""
    if not isinstance(v, str) or (not v and not empty):
        raise _bad(where, f"must be a non-empty str, got {v!r:.80}")
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise _bad(where, "contains a lone surrogate; it must be valid UTF-8") from None
    return str(v)


def _exact_entry_keys(v: object, keys: frozenset[str], where: str) -> Mapping[str, Any]:
    m = _mapping(v, where)
    got = set(m)
    if got != keys:
        raise _bad(where, f"needs exactly the keys {sorted(keys)}, got {sorted(map(str, got))}")
    return m


def _strict_choice(v: object, options: tuple[str, ...], where: str) -> str:
    if not isinstance(v, str) or v not in options:
        raise _bad(where, f"must be one of {list(options)}, got {v!r:.80}")
    return str(v)


def _check_exposure_canonicalize(v: object, where: str) -> Mapping[str, str] | None:
    if v is None:
        return None
    m = _exact_entry_keys(v, _EXPOSURE_CANON_KEYS, where)
    return _frozen(
        {
            "name": _utf8_str(m["name"], f"{where}.name"),
            "digest": _hex64(m["digest"], f"{where}.digest"),
        }
    )


def _check_exposure_entry(v: object, where: str) -> dict[str, Any]:
    m = _mapping(v, where)
    op = _strict_choice(m.get("op"), _EXPOSURE_OPS, f"{where}.op")
    if op == "items":
        d = _exact_entry_keys(m, _EXPOSURE_ITEMS_KEYS, where)
        items = _sorted_unique(
            tuple(_hex64(x, f"{where}.items") for x in _seq(d["items"], f"{where}.items")),
            f"{where}.items",
        )
        digest = _hex64(d["digest"], f"{where}.digest")
        expected = canonical_digest([_EXPOSURE_ITEMS_VERSION, list(items)])
        if digest != expected:
            raise _bad(f"{where}.digest", f"does not match items digest {expected}")
        return {"op": "items", "digest": digest, "items": list(items)}
    if op == "register":
        d = _exact_entry_keys(m, _EXPOSURE_REGISTER_KEYS, where)
        r = _exact_entry_keys(d["ref"], _EXPOSURE_REF_KEYS, f"{where}.ref")
        groups = r["groups_digest"]
        return {
            "op": "register",
            "ref": {
                "name": _utf8_str(r["name"], f"{where}.ref.name"),
                "role": _strict_choice(r["role"], _EXPOSURE_ROLES, f"{where}.ref.role"),
                "items_digest": _hex64(r["items_digest"], f"{where}.ref.items_digest"),
                "n": _int(r["n"], f"{where}.ref.n", lo=0),
                "groups_digest": None
                if groups is None
                else _hex64(groups, f"{where}.ref.groups_digest"),
            },
        }
    if op == "query":
        d = _exact_entry_keys(m, _EXPOSURE_QUERY_KEYS, where)
        raw_items = d["items"]
        items_val = "all" if raw_items == "all" else _hex64(raw_items, f"{where}.items")
        unseal = d["unseal"]
        candidates = d["candidates"]
        return {
            "op": "query",
            "decision": _utf8_str(d["decision"], f"{where}.decision"),
            "kind": _strict_choice(d["kind"], _EXPOSURE_DECISION_KINDS, f"{where}.kind"),
            "panel": _utf8_str(d["panel"], f"{where}.panel"),
            "items": items_val,
            "unseal": None if unseal is None else _utf8_str(unseal, f"{where}.unseal"),
            "candidates": None
            if candidates is None
            else _int(candidates, f"{where}.candidates", lo=1),
        }
    if op == "label":
        d = _exact_entry_keys(m, _EXPOSURE_LABEL_KEYS, where)
        panel = _utf8_str(d["panel"], f"{where}.panel")
        label = _strict_choice(d["label"], _EXPOSURE_LABELS, f"{where}.label")
        role = _strict_choice(d["role"], _EXPOSURE_SEALED_ROLES, f"{where}.role")
        ledger_digest = _hex64(d["ledger_digest"], f"{where}.ledger_digest")
        queries_total = _int(d["queries_total"], f"{where}.queries_total", lo=0)
        exposed_items = _int(d["exposed_items"], f"{where}.exposed_items", lo=0, hi=0)
        provenance = _strict_choice(d["provenance"], _EXPOSURE_PROVENANCES, f"{where}.provenance")
        anchored = _bool(d["anchored"], f"{where}.anchored")
        anchor = None if d["anchor"] is None else _hex64(d["anchor"], f"{where}.anchor")
        latest = None if d["latest"] is None else _hex64(d["latest"], f"{where}.latest")
        note = None if d["note"] is None else _utf8_str(d["note"], f"{where}.note", empty=True)
        if (label == "session-unverified") != (provenance == "session"):
            raise _bad(where, "session-unverified label requires provenance 'session'")
        if label == "held-out" and not anchored:
            raise _bad(where, "held-out label requires anchored=True")
        if anchored and (provenance != "loaded" or anchor is None):
            raise _bad(where, "anchored label requires provenance 'loaded' and an anchor digest")
        if not anchored and (anchor is not None or latest is not None):
            raise _bad(where, "unanchored label must not record anchor or latest")
        return {
            "op": "label",
            "panel": panel,
            "label": label,
            "role": role,
            "ledger_digest": ledger_digest,
            "queries_total": queries_total,
            "exposed_items": exposed_items,
            "provenance": provenance,
            "anchored": anchored,
            "anchor": anchor,
            "latest": latest,
            "note": note,
        }
    # op == "repair"
    d = _exact_entry_keys(m, _EXPOSURE_REPAIR_KEYS, where)
    dropped_bytes = _int(d["dropped_bytes"], f"{where}.dropped_bytes", lo=0)
    dropped_digest = _hex64(d["dropped_digest"], f"{where}.dropped_digest")
    if dropped_bytes == 0 and dropped_digest != _EMPTY_SHA256:
        raise _bad(f"{where}.dropped_digest", "lossless repair must record sha256 of empty bytes")
    return {"op": "repair", "dropped_bytes": dropped_bytes, "dropped_digest": dropped_digest}


@dataclass(frozen=True, eq=False, init=False)
class ExposureObject(_Content):
    """``arah-exposure-v1``: one immutable batch in the append-only exposure log.

    * ``parent``: id of the previous :class:`ExposureObject` (64-hex sha256), or ``None``
      for the root batch;
    * ``canonicalize``: the canonicalizer spec ``{"name": ..., "digest": ...}`` or ``None``;
    * ``entries``: ordered batch of strict exposure ledger events (``items``, ``register``,
      ``query``, ``label``, ``repair``), held as canonical JSON text so the object is
      completely immutable and :attr:`entries` returns fresh copies.
    """

    FORMAT: ClassVar[str] = EXPOSURE_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "parent", "canonicalize", "entries"})

    parent: str | None
    canonicalize: Mapping[str, str] | None
    entries_json: tuple[str, ...]

    def __init__(
        self,
        parent: str | None,
        entries: Sequence[Mapping[str, Any]],
        *,
        canonicalize: Mapping[str, Any] | None = None,
    ) -> None:
        set_ = object.__setattr__
        set_(self, "parent", None if parent is None else _hex64(parent, "parent"))
        set_(self, "canonicalize", _check_exposure_canonicalize(canonicalize, "canonicalize"))
        raw = _seq(entries, "entries")
        checked: list[str] = []
        for i, item in enumerate(raw):
            norm = _check_exposure_entry(item, f"entries[{i}]")
            try:
                checked.append(canonical_dumps(norm))
            except ArahError as e:
                raise _bad(f"entries[{i}]", f"must be canonical-JSON-able: {_message(e)}") from None
        set_(self, "entries_json", tuple(checked))
        self._seal()

    @property
    def entries(self) -> tuple[dict[str, Any], ...]:
        """The batch entries (fresh copies: changing them never changes this object)."""
        return tuple(dict(canonical_loads(s)) for s in self.entries_json)

    def to_json(self) -> dict[str, Any]:
        """The exposure batch as JSON data (a fresh copy)."""
        return {
            "format": self.FORMAT,
            "parent": self.parent,
            "canonicalize": None if self.canonicalize is None else dict(self.canonicalize),
            "entries": [dict(canonical_loads(s)) for s in self.entries_json],
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "exposure") -> ExposureObject:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`
        (or ``store.unsupported_format`` for a newer exposure format version)."""
        _plain(d, where, _corrupt, 6, FORMAT_MAX_BYTES[EXPOSURE_FORMAT])
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        canon = (
            None if m["canonicalize"] is None else _dict(m["canonicalize"], f"{where}.canonicalize")
        )
        raw_entries = _list(m["entries"], f"{where}.entries")
        entries: list[dict[str, Any]] = []
        for i, item in enumerate(raw_entries):
            ew = f"{where}.entries[{i}]"
            ed = _dict(item, ew)
            op = ed.get("op")
            if op == "items" and "items" in ed:
                _list(ed["items"], f"{ew}.items")
            elif op == "register" and "ref" in ed:
                _dict(ed["ref"], f"{ew}.ref")
            entries.append(ed)
        return _load(cls, d, where, lambda: cls(m["parent"], entries, canonicalize=canon))


# --------------------------------------------------------------------------- parse


StoreObject = RecordObject | TreeObject | Commit | Changes | ExposureObject
"""Any JSON object the store holds."""

_BY_FORMAT: dict[
    str,
    type[RecordObject] | type[TreeObject] | type[Commit] | type[Changes] | type[ExposureObject],
] = {
    RECORD_FORMAT: RecordObject,
    TREE_FORMAT: TreeObject,
    COMMIT_FORMAT: Commit,
    CHANGES_FORMAT: Changes,
    EXPOSURE_FORMAT: ExposureObject,
}


def parse_object(data: bytes, expected_oid: str) -> StoreObject:
    """Parse stored bytes whose id should be ``expected_oid``.

    Checks, in order: the size (at most :data:`OBJECT_MAX_BYTES`), that the sha256 of
    ``data`` is ``expected_oid``, UTF-8, canonical JSON, a known ``format`` (and its
    :data:`FORMAT_MAX_BYTES`), and the object's strict form. A failure raises
    :class:`~arah.errors.StoreCorruptError` with ``path == expected_oid``; a well-formed
    ``arah-<type>-v<N>`` format this arah does not know, or an unknown enum value in a known
    one, raises :class:`~arah.errors.StoreError` with code ``store.unsupported_format``
    (a newer arah wrote it). A malformed ``expected_oid`` or non-bytes ``data`` is a caller
    error (:class:`~arah.errors.StoreError`, code ``store.invalid``).
    """
    oid = _hex64(expected_oid, "expected_oid")
    if type(data) is not bytes:
        raise _bad("data", f"must be bytes, got {type(data).__name__}")

    def corrupt(message: str) -> StoreCorruptError:
        return StoreCorruptError(
            f"object {oid}: {message}",
            path=oid,
            hint="the object file is damaged or was not written by arah; run fsck",
        )

    def unsupported(message: str) -> StoreError:
        return StoreError(
            f"object {oid}: {message}",
            code=UNSUPPORTED_FORMAT,
            path=oid,
            hint="upgrade arah: the object was written by a newer version",
        )

    if len(data) > OBJECT_MAX_BYTES:
        raise corrupt(f"is {len(data)} bytes, more than OBJECT_MAX_BYTES={OBJECT_MAX_BYTES}")
    actual = hashlib.sha256(data).hexdigest()
    if actual != oid:
        raise corrupt(f"its bytes hash to {actual}, not to its id")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise corrupt(f"is not UTF-8: {e}") from None
    try:
        d = canonical_loads(text)
    except ArahError as e:
        raise corrupt(f"is not canonical JSON: {_message(e)}") from None
    fmt = d.get("format") if type(d) is dict else None
    cls = _BY_FORMAT.get(fmt) if type(fmt) is str else None
    if cls is None:
        if type(fmt) is str and _FORMAT_RE.fullmatch(fmt):
            raise unsupported(f"has format {fmt!r}, which this arah does not read")
        got = f"a JSON {type(d).__name__}" if type(d) is not dict else f"{fmt!r:.80}"
        raise corrupt(f"has no known 'format' (one of {sorted(_BY_FORMAT)}), got {got}")
    if len(data) > FORMAT_MAX_BYTES[cls.FORMAT]:
        raise corrupt(f"is {len(data)} bytes, more than an {cls.FORMAT} object may hold")
    try:
        return cls.from_json(d)
    except StoreError as e:
        if e.code == UNSUPPORTED_FORMAT:
            raise unsupported(_message(e)) from None
        raise corrupt(_message(e)) from None
