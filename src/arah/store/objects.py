"""The weight store's JSON object formats: strict, canonical and content-addressed.

Four top-level objects are stored, each canonical JSON (:mod:`arah._canonical`) with a
``"format"`` key; an object's id (:attr:`oid`) is the sha256 of its canonical UTF-8 bytes:

* :class:`RecordObject` (``arah-record-v1``): one :class:`~arah.WeightRecord` as JSON plus
  ``pin``, the tensor id of its value blob when the value is stored;
* :class:`TreeObject` (``arah-tree-v1``): one level of the model's dotted names; each segment
  is a subtree id or a :class:`TreeEntry` (a tensor's record id and schema);
* :class:`Commit` (``arah-commit-v1``): parents, tree, why/author/time, environment, the
  :class:`GradientInfo` label, :class:`Harness`, :class:`CheckResults`, the
  :class:`Changes` id, ``unchecked_allowed`` and namespaced ``extensions``;
* :class:`Changes` (``arah-changes-v1``): per-tensor :class:`TensorChange` statistics, kept
  apart from the commit so ``log`` reads only small objects.

These formats are a forever contract: a store on disk is read by every later arah. Every
``from_json`` is strict (exact keys, exact JSON types, ``bool`` is never an int, canonical
forms such as sorted name lists) and raises :class:`~arah.errors.StoreCorruptError` with a
``path``. Building an object in Python validates the same rules and raises
:class:`~arah.errors.StoreError` with code ``store.invalid`` (numpy scalars are coerced to
plain Python numbers). :func:`parse_object` reads stored bytes back, checking the id first.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Protocol

import numpy as np

from arah import _io
from arah._canonical import canonical_dumps, canonical_loads
from arah._util import HEX64_RE, MAX_DIM
from arah.basis import text_problem
from arah.errors import ArahError, StoreCorruptError, StoreError
from arah.module import Kind, check_record_json
from arah.recipe.base import MAX_RANK
from arah.tensor_id import dtype_from_name

__all__ = [
    "CHANGES_FORMAT",
    "COMMIT_FORMAT",
    "EXTENSIONS_MAX_BYTES",
    "GRAD_PRESENT_MAX",
    "OBJECT_MAX_BYTES",
    "RECORD_FORMAT",
    "TREE_FORMAT",
    "Changes",
    "CheckResults",
    "Commit",
    "GradientInfo",
    "Harness",
    "RecordObject",
    "StoreObject",
    "TensorChange",
    "TreeEntry",
    "TreeObject",
    "VerifierOutcome",
    "build_trees",
    "parse_object",
]

RECORD_FORMAT = "arah-record-v1"
TREE_FORMAT = "arah-tree-v1"
COMMIT_FORMAT = "arah-commit-v1"
CHANGES_FORMAT = "arah-changes-v1"

OBJECT_MAX_BYTES = 256 * 1024 * 1024
"""Largest JSON object :func:`parse_object` reads."""

EXTENSIONS_MAX_BYTES = 64 * 1024
"""Largest canonical UTF-8 size of a commit's ``extensions`` mapping."""

GRAD_PRESENT_MAX = 32
"""Most parameter names :class:`GradientInfo` lists (the full count is kept separately)."""

_MAX_COUNT = MAX_DIM
_MAX_NAME = 4096
_SEGMENT_RE = re.compile(r"[A-Za-z0-9_]+")
_HEX32_RE = re.compile(r"[0-9a-f]{32}")
_CLASS_RE = re.compile(r"[^\s:]+:[^\s:]+")
_EXT_KEY_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)+")
_ENV_KEYS = frozenset({"python", "torch", "numpy", "safetensors", "arah", "platform", "byteorder"})
_KINDS = ("parameter", "buffer")
_LABELS = ("detected", "declared", "unknown")
_DRIFT_CHECKS = ("full", "fast")
_ON_ALARM = ("record", "block")
_STATUSES = ("pass", "fail", "skipped")
_CHANGE_KINDS = ("added", "modified", "deleted", "record_only")
_OVERLAY_KEYS = frozenset({"kept", "added", "removed"})


# --------------------------------------------------------------------------- errors


def _bad(where: str, message: str) -> StoreError:
    """An invalid value given in Python (code ``store.invalid``), located at ``where``."""
    return StoreError(f"{where}: {message}", code="store.invalid", path=where)


def _corrupt(where: str, message: str) -> StoreCorruptError:
    """A stored object that is not valid (code ``store.corrupt``), located at ``where``."""
    return StoreCorruptError(
        f"{where}: {message}",
        path=where,
        hint="the store object is damaged or was not written by arah; run fsck",
    )


@contextmanager
def _as_corrupt(where: str) -> Iterator[None]:
    """Re-raise an invalid-value error from building an object as a corrupt-object error."""
    try:
        yield
    except StoreCorruptError:
        raise
    except StoreError as e:
        message = str(e.args[0]) if e.args else str(e)
        raise _corrupt(where, message) from None


# --------------------------------------------------------------------------- value checks
#
# Used by __post_init__ (values built in Python): numpy scalars are coerced, bool is never a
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
    if not isinstance(v, str) or v not in options:
        raise _bad(where, f"must be one of {list(options)}, got {v!r}")
    return str(v)


def _text(v: object, where: str) -> str:
    problem = text_problem(v)
    if problem is not None:
        raise _bad(where, problem)
    return str(v)


def _opt_text(v: object, where: str) -> str | None:
    return None if v is None else _text(v, where)


def _hex64(v: object, where: str) -> str:
    if not isinstance(v, str) or not HEX64_RE.fullmatch(v):
        raise _bad(where, f"must be an id of 64 lowercase hex characters, got {v!r}")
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


def _json_copy(v: object, where: str) -> Any:
    """A deep copy of canonical-JSON-able data (raises ``store.invalid`` otherwise)."""
    try:
        canonical_dumps(v)
    except ArahError as e:
        raise _bad(where, f"must be canonical-JSON-able data: {e}") from None
    return copy.deepcopy(v)


def _frozen(d: dict[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(sorted(d.items())))


# --------------------------------------------------------------------------- JSON checks


_PLAIN = (dict, list, str, int, bool, float, type(None))


def _plain(d: object, where: str) -> None:
    """Every value in ``d`` has an exact JSON type (no tuples, numpy scalars or subclasses)."""
    stack = [d]
    while stack:
        v = stack.pop()
        if type(v) not in _PLAIN:
            raise _corrupt(where, f"holds a {type(v).__name__}, which is not a JSON type")
        if type(v) is dict:
            for k, x in v.items():
                if type(k) is not str:
                    raise _corrupt(where, f"has a non-string key {k!r}")
                stack.append(x)
        elif type(v) is list:
            stack.extend(v)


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
    if m["format"] != want:
        raise _corrupt(f"{where}.format", f"must be {want!r}, got {m['format']!r}")


class _JSONable(Protocol):
    def to_json(self) -> dict[str, Any]: ...


def _load[T: _JSONable](cls: type[T], d: object, where: str, build: Callable[[], T]) -> T:
    """Run ``build`` (which constructs a ``cls`` from ``d``), map invalid values to corrupt
    ones, and require that the result serializes back to exactly ``d`` (one canonical form)."""
    with _as_corrupt(where):
        obj = build()
    if canonical_dumps(obj.to_json()) != canonical_dumps(d):
        raise _corrupt(where, f"is not in the canonical {cls.__name__} form")
    return obj


class _Content:
    """Equality, hashing and ids by canonical bytes (for the top-level objects)."""

    FORMAT: ClassVar[str]

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_bytes(self) -> bytes:
        """The canonical UTF-8 JSON bytes stored for this object."""
        return canonical_dumps(self.to_json()).encode("utf-8")

    @property
    def oid(self) -> str:
        """This object's id: the sha256 hex digest of :meth:`to_bytes`."""
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.to_bytes() == other.to_bytes()

    def __hash__(self) -> int:
        return hash(self.to_bytes())


# --------------------------------------------------------------------------- record


@dataclass(frozen=True, eq=False)
class RecordObject(_Content):
    """``{"format": "arah-record-v1", "record": WeightRecord.to_json(), "pin": id | null}``.

    ``record`` is checked with :func:`arah.module.check_record_json` (its recipe is parsed
    only when the record is loaded). ``pin`` is the tensor id of the stored value: it must
    equal the record's ``value_digest``, and it is required unless the origin is
    ``authored`` (computed and imported values cannot be rebuilt from the recipe alone).
    ``record`` is a read-only view of a private copy.
    """

    FORMAT: ClassVar[str] = RECORD_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "record", "pin"})

    record: Mapping[str, Any]
    pin: str | None

    def __post_init__(self) -> None:
        rec = _json_copy(dict(_mapping(self.record, "record")), "record")
        try:
            check_record_json(rec)
        except ArahError as e:
            raise _bad(f"record.{e.path}" if e.path else "record", str(e)) from None
        object.__setattr__(self, "record", MappingProxyType(rec))
        if self.pin is not None:
            pin = _hex64(self.pin, "pin")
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

    def to_json(self) -> dict[str, Any]:
        """The object as JSON data (a deep copy)."""
        return {"format": self.FORMAT, "record": copy.deepcopy(dict(self.record)), "pin": self.pin}

    @classmethod
    def from_json(cls, d: object, *, where: str = "record_object") -> RecordObject:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        return _load(cls, d, where, lambda: cls(m["record"], m["pin"]))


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
            raise _bad("dtype", str(e)) from None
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
        _plain(d, where)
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
    read-only, sorted view.
    """

    FORMAT: ClassVar[str] = TREE_FORMAT
    _KEYS: ClassVar[frozenset[str]] = frozenset({"format", "entries"})

    entries: Mapping[str, str | TreeEntry]

    def __post_init__(self) -> None:
        out: dict[str, str | TreeEntry] = {}
        for seg, v in _mapping(self.entries, "entries").items():
            if not isinstance(seg, str) or len(seg) > _MAX_NAME or not _SEGMENT_RE.fullmatch(seg):
                raise _bad("entries", f"segment {seg!r} must match [A-Za-z0-9_]+")
            where = f"entries[{seg!r}]"
            if isinstance(v, TreeEntry):
                out[str(seg)] = v
            elif isinstance(v, str):
                out[str(seg)] = _hex64(v, where)
            else:
                raise _bad(where, f"must be a subtree id or a TreeEntry, got {type(v).__name__}")
        object.__setattr__(self, "entries", _frozen(out))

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
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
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
        oid = tree.oid
        ids[id(node)] = oid
        if oid not in known:
            known.add(oid)
            out.append(tree)
    return ids[id(root)], out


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
        _plain(d, where)
        m = _exact(d, cls._KEYS, where)
        tools = _opt_list(m["tools_allowed"], f"{where}.tools_allowed")
        return _load(cls, d, where, lambda: cls(tools, m["forward_passes"], m["eval_queries"]))


@dataclass(frozen=True)
class GradientInfo:
    """The measured gradient-informed label of a commit.

    * ``label``: ``detected`` exactly when there is evidence (``hook_events > 0`` or some
      parameter had a ``.grad``), else ``declared`` (which needs ``declared_note``) or
      ``unknown``. Never "clean": no evidence is not proof of no training.
    * ``grad_present``: sorted names of parameters with a ``.grad``, at most
      :data:`GRAD_PRESENT_MAX` of them; ``grad_present_total`` is the full count.
    * ``tracked``: whether gradient hooks were installed on the model.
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
        object.__setattr__(self, "tracked", _bool(self.tracked, "tracked"))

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
        _plain(d, where)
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


@dataclass(frozen=True)
class VerifierOutcome:
    """One verifier's result: its ``name`` and ``version``, ``status`` (``pass``, ``fail``
    or ``skipped``) and ``findings`` (free text, in the order reported)."""

    _KEYS: ClassVar[frozenset[str]] = frozenset({"name", "version", "status", "findings"})

    name: str
    version: str
    status: Literal["pass", "fail", "skipped"]
    findings: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "name"))
        object.__setattr__(self, "version", _text(self.version, "version"))
        object.__setattr__(self, "status", _choice(self.status, _STATUSES, "status"))
        findings = tuple(_text(f, "findings") for f in _seq(self.findings, "findings"))
        object.__setattr__(self, "findings", findings)

    def to_json(self) -> dict[str, Any]:
        """``{"name", "version", "status", "findings"}``."""
        return {
            "name": self.name,
            "version": self.version,
            "status": self.status,
            "findings": list(self.findings),
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "verifier") -> VerifierOutcome:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
        m = _exact(d, cls._KEYS, where)
        findings = _list(m["findings"], f"{where}.findings")
        return _load(cls, d, where, lambda: cls(m["name"], m["version"], m["status"], findings))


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
        _plain(d, where)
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


@dataclass(frozen=True)
class TensorChange:
    """How one tensor changed in a commit.

    * ``change``: ``added``, ``modified``, ``deleted`` or ``record_only`` (the record
      changed, the value did not);
    * ``numel``: the element count (of the new tensor, or the old one when deleted);
    * ``changed``, ``max_abs_delta``, ``old_rms``, ``nonfinite_introduced``: the exact
      change statistics. They are all set or all null, and set only for ``modified``
      (then ``1 <= changed <= numel``); the floats are >= 0 (inf allowed, never NaN);
    * ``alarm``: whether the diff alarm fired (only with statistics);
    * ``overlays``: ``{"kept", "added", "removed"}`` overlay counts.
    """

    _KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "change",
            "numel",
            "changed",
            "max_abs_delta",
            "old_rms",
            "nonfinite_introduced",
            "alarm",
            "overlays",
        }
    )

    change: Literal["added", "modified", "deleted", "record_only"]
    numel: int
    changed: int | None
    max_abs_delta: float | None
    old_rms: float | None
    nonfinite_introduced: bool | None
    alarm: bool
    overlays: Mapping[str, int]

    def __post_init__(self) -> None:
        change = _choice(self.change, _CHANGE_KINDS, "change")
        numel = _int(self.numel, "numel")
        stats = (self.changed, self.max_abs_delta, self.old_rms, self.nonfinite_introduced)
        if all(s is None for s in stats):
            changed = mad = rms = nonfinite = None
        elif any(s is None for s in stats):
            raise _bad(
                "changed",
                "changed, max_abs_delta, old_rms and nonfinite_introduced are all set or all null",
            )
        else:
            if change != "modified":
                raise _bad("change", f"statistics are recorded only for 'modified', not {change!r}")
            changed = _int(self.changed, "changed", 1, numel)
            mad = _float(self.max_abs_delta, "max_abs_delta")
            rms = _float(self.old_rms, "old_rms")
            nonfinite = _bool(self.nonfinite_introduced, "nonfinite_introduced")
        alarm = _bool(self.alarm, "alarm")
        if alarm and changed is None:
            raise _bad("alarm", "can fire only for a modified tensor with statistics")
        ov = _mapping(self.overlays, "overlays")
        if set(ov) != _OVERLAY_KEYS:
            raise _bad(
                "overlays", f"needs exactly the keys {sorted(_OVERLAY_KEYS)}, got {list(ov)}"
            )
        counts = {str(k): _int(v, f"overlays.{k}") for k, v in ov.items()}
        for name, value in (
            ("change", change),
            ("numel", numel),
            ("changed", changed),
            ("max_abs_delta", mad),
            ("old_rms", rms),
            ("nonfinite_introduced", nonfinite),
            ("alarm", alarm),
            ("overlays", _frozen(counts)),
        ):
            object.__setattr__(self, name, value)

    def __hash__(self) -> int:
        return hash(tuple(getattr(self, f.name) for f in fields(self) if f.name != "overlays"))

    def to_json(self) -> dict[str, Any]:
        """The change as JSON data."""
        return {
            "change": self.change,
            "numel": self.numel,
            "changed": self.changed,
            "max_abs_delta": self.max_abs_delta,
            "old_rms": self.old_rms,
            "nonfinite_introduced": self.nonfinite_introduced,
            "alarm": self.alarm,
            "overlays": dict(self.overlays),
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "tensor_change") -> TensorChange:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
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
                m["nonfinite_introduced"],
                m["alarm"],
                overlays,
            ),
        )


@dataclass(frozen=True, eq=False)
class Changes(_Content):
    """``{"format": "arah-changes-v1", "tensors": {name: TensorChange}}`` (a read-only,
    sorted view; names are tensor names)."""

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
        object.__setattr__(self, "tensors", _frozen(out))

    def to_json(self) -> dict[str, Any]:
        """The object as JSON data."""
        return {
            "format": self.FORMAT,
            "tensors": {n: c.to_json() for n, c in self.tensors.items()},
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "changes") -> Changes:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        tensors = {
            n: TensorChange.from_json(c, where=f"{where}.tensors[{n!r}]")
            for n, c in _dict(m["tensors"], f"{where}.tensors").items()
        }
        return _load(cls, d, where, lambda: cls(tensors))


# --------------------------------------------------------------------------- commit


@dataclass(frozen=True, eq=False)
class Commit(_Content):
    """``arah-commit-v1``: one immutable step of a model's weight history.

    * ``parents``: ids of the parent commits (0 for a root commit, 1 otherwise; the JSON
      list leaves room for merges in a later format version);
    * ``tree``: the root :class:`TreeObject` id; ``changes``: the :class:`Changes` id;
    * ``model_class`` (``module:qualname``), ``why``, ``message`` (or None), ``author``,
      ``time_ns`` (ns since the epoch), ``environment`` (versions and platform, as in
      checkpoints), ``store_genesis`` (the store's 32-hex id);
    * ``gradient``, ``harness``, ``checks``: see :class:`GradientInfo`, :class:`Harness`,
      :class:`CheckResults`;
    * ``unchecked_allowed``: sorted names of unchecked state the commit does not cover;
    * ``extensions``: ``{"ns.key": JSON data}`` for later phases, stored and shown but never
      interpreted by core; keys match ``[a-z0-9_]+(\\.[a-z0-9_]+)+`` and the canonical size
      is at most :data:`EXTENSIONS_MAX_BYTES`. A read-only view of a private copy.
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
    environment: Mapping[str, str]
    store_genesis: str
    gradient: GradientInfo
    harness: Harness
    checks: CheckResults
    changes: str
    unchecked_allowed: tuple[str, ...]
    extensions: Mapping[str, Any]

    def __post_init__(self) -> None:
        parents = tuple(_hex64(p, "parents") for p in _seq(self.parents, "parents"))
        if len(parents) > 1:
            raise _bad(
                "parents", f"has {len(parents)} ids; arah-commit-v1 has at most one (no merges)"
            )
        set_ = object.__setattr__
        set_(self, "parents", parents)
        set_(self, "tree", _hex64(self.tree, "tree"))
        if not isinstance(self.model_class, str) or not _CLASS_RE.fullmatch(self.model_class):
            raise _bad("model_class", f"must be 'module:qualname', got {self.model_class!r}")
        set_(self, "model_class", str(self.model_class))
        set_(self, "why", _text(self.why, "why"))
        set_(self, "message", _opt_text(self.message, "message"))
        set_(self, "author", _text(self.author, "author"))
        set_(self, "time_ns", _int(self.time_ns, "time_ns"))
        env = dict(_mapping(self.environment, "environment"))
        if set(env) != _ENV_KEYS:
            raise _bad(
                "environment",
                f"needs exactly the keys {sorted(_ENV_KEYS)}, got {sorted(map(str, env))}",
            )
        for k, v in env.items():
            if not isinstance(v, str):
                raise _bad(f"environment.{k}", f"must be a string, got {type(v).__name__}")
        set_(self, "environment", _frozen({k: str(v) for k, v in env.items()}))
        if not isinstance(self.store_genesis, str) or not _HEX32_RE.fullmatch(self.store_genesis):
            raise _bad(
                "store_genesis",
                f"must be 32 lowercase hex characters, got {self.store_genesis!r}",
            )
        for name, typ in (
            ("gradient", GradientInfo),
            ("harness", Harness),
            ("checks", CheckResults),
        ):
            if not isinstance(getattr(self, name), typ):
                raise _bad(name, f"must be a {typ.__name__}, got {type(getattr(self, name))}")
        set_(self, "changes", _hex64(self.changes, "changes"))
        unchecked = _seq(self.unchecked_allowed, "unchecked_allowed")
        for n in unchecked:
            if not isinstance(n, str) or not n or len(n) > _MAX_NAME:
                raise _bad(
                    "unchecked_allowed",
                    f"entries must be non-empty names of at most {_MAX_NAME} characters, got {n!r}",
                )
        set_(self, "unchecked_allowed", _sorted_unique(unchecked, "unchecked_allowed"))
        ext = dict(_mapping(self.extensions, "extensions"))
        for k in ext:
            if not isinstance(k, str) or not _EXT_KEY_RE.fullmatch(k):
                raise _bad(
                    "extensions",
                    f"key {k!r} must be a dotted namespaced key like 'phase8.ledger' "
                    "([a-z0-9_]+ segments, at least two)",
                )
        ext = _json_copy(ext, "extensions")
        size = len(canonical_dumps(ext).encode("utf-8"))
        if size > EXTENSIONS_MAX_BYTES:
            raise _bad(
                "extensions",
                f"is {size} bytes as canonical JSON, more than {EXTENSIONS_MAX_BYTES}; store "
                "large data as its own object and reference its id",
            )
        set_(self, "extensions", _frozen(ext))

    def to_json(self) -> dict[str, Any]:
        """The commit as JSON data (a deep copy)."""
        return {
            "format": self.FORMAT,
            "parents": list(self.parents),
            "tree": self.tree,
            "model_class": self.model_class,
            "why": self.why,
            "message": self.message,
            "author": self.author,
            "time_ns": self.time_ns,
            "environment": dict(self.environment),
            "store_genesis": self.store_genesis,
            "gradient": self.gradient.to_json(),
            "harness": self.harness.to_json(),
            "checks": self.checks.to_json(),
            "changes": self.changes,
            "unchecked_allowed": list(self.unchecked_allowed),
            "extensions": copy.deepcopy(dict(self.extensions)),
        }

    @classmethod
    def from_json(cls, d: object, *, where: str = "commit") -> Commit:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.StoreCorruptError`."""
        _plain(d, where)
        m = _exact(d, cls._KEYS, where)
        _format(m, cls.FORMAT, where)
        parents = _list(m["parents"], f"{where}.parents")
        environment = _dict(m["environment"], f"{where}.environment")
        gradient = GradientInfo.from_json(m["gradient"], where=f"{where}.gradient")
        harness = Harness.from_json(m["harness"], where=f"{where}.harness")
        checks = CheckResults.from_json(m["checks"], where=f"{where}.checks")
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
                m["changes"],
                unchecked,
                extensions,
            ),
        )


# --------------------------------------------------------------------------- parse


StoreObject = RecordObject | TreeObject | Commit | Changes
"""Any JSON object the store holds."""

_BY_FORMAT: dict[str, type[RecordObject] | type[TreeObject] | type[Commit] | type[Changes]] = {
    RECORD_FORMAT: RecordObject,
    TREE_FORMAT: TreeObject,
    COMMIT_FORMAT: Commit,
    CHANGES_FORMAT: Changes,
}


def parse_object(data: bytes, expected_oid: str) -> StoreObject:
    """Parse stored bytes whose id should be ``expected_oid``.

    Checks, in order: the size (at most :data:`OBJECT_MAX_BYTES`), that the sha256 of
    ``data`` is ``expected_oid``, UTF-8, canonical JSON, a known ``format``, and the
    object's strict form. Any failure raises :class:`~arah.errors.StoreCorruptError` with
    ``path == expected_oid``. A malformed ``expected_oid`` or non-bytes ``data`` is a
    caller error (:class:`~arah.errors.StoreError`, code ``store.invalid``).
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
        raise corrupt(f"is not canonical JSON: {e}") from None
    fmt = d.get("format") if type(d) is dict else None
    cls = _BY_FORMAT.get(fmt) if type(fmt) is str else None
    if cls is None:
        raise corrupt(f"has no known 'format' (one of {sorted(_BY_FORMAT)}), got {_format_of(d)}")
    try:
        return cls.from_json(d)
    except StoreError as e:
        raise corrupt(str(e.args[0]) if e.args else str(e)) from None


def _format_of(d: object) -> str:
    """A short description of a parsed object's ``format`` for error messages."""
    if type(d) is not dict:
        return f"a JSON {type(d).__name__}"
    return repr(d.get("format"))[:80]
