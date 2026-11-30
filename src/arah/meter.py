"""Forward budgets, dataset roles, the exposure ledger and the degrees-of-freedom ledger.

These are the bookkeeping pieces that keep "it generalizes" from being claimed on data
that earlier decisions already saw.

* :func:`with_budget` caps the number of *root* forward passes a model may run. The cap is
  checked by a per-instance forward pre-hook, so the refused pass never runs. It extends the
  static evaluation budgets of :mod:`arah.recipe.cost`: :class:`~arah.errors.ForwardBudgetError`
  is a :class:`~arah.errors.BudgetError`, so one handler catches every budget refusal.
* :class:`DatasetRef` names a dataset, its role (``calibration``, ``selection``,
  ``evaluation`` or ``holdout``) and the content digest of its items. :func:`check_roles`
  refuses the role overlaps that make evaluation dishonest.
* :class:`ExposureLedger` records every query of every item by a *decision* (selection,
  tuning, design or calibration) and the labels it issued. Items are identified by content
  digest, so a renamed item keeps its exposure, and a panel re-bundled from queried items
  inherits their exposure. :meth:`ExposureLedger.label` refuses to label a panel with any
  exposed item *that this ledger has recorded*. The ledger can only see what it was told:
  queries recorded in another ledger, never recorded, or made on near-duplicate items whose
  bytes differ are invisible to it (see :class:`ExposureLedger` for the limits). For that
  reason only a ledger read back from its durable file (:meth:`ExposureLedger.load`) issues
  ``held-out`` or ``fresh-to-author``; an in-memory ledger says ``session-unverified``.
  Donor exposure defaults to ``unknown``, which never yields ``held-out``.
* :class:`DoFLedger` counts free constants (author choices and fits) and compares them with
  a caller-supplied effective sample size.

Extension points for EVAL (roadmap items 7, 13 to 23), which are deliberately not built here:

* the durable log moves into the weight store as an ``arah-exposure-v1`` object behind a
  ref-tracked, append-only log. :meth:`ExposureLedger.load`, :meth:`ExposureLedger.save` and
  :meth:`ExposureLedger.locked` keep their signatures; only the storage under them changes.
  :meth:`ExposureLedger.to_json` is already an ordered event log (register, query, label);
* deflating reported effects by the selection that happened (EVAL.17) reads
  :attr:`ExposureLedger.queries` and :meth:`ExposureLedger.exposure`;
* report-only uses of items and the holdout guard's budget (EVAL.7, EVAL.15) are new query
  kinds next to :data:`DECISION_KINDS`;
* near-duplicate detection (EVAL.20) plugs in as ``ExposureLedger(similarity=...)``, which
  is reserved and must be None today;
* saturation-discounted effective sample size and freezing undetermined constants (EVAL.18)
  feed :meth:`DoFLedger.verdict` its ``n_eff`` and act on its verdict.
"""

from __future__ import annotations

import fcntl
import hashlib
import inspect
import math
import os
import re
import secrets
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

import numpy as np
from torch import nn
from torch.utils.hooks import RemovableHandle

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah._io import fsync_dir, write_bytes
from arah.errors import ArahError, BudgetError, ForwardBudgetError, RoleError
from arah.recipe.cost import check_count

__all__ = [
    "DECISION_KINDS",
    "ROLES",
    "Canonicalizer",
    "DatasetRef",
    "DecisionKind",
    "DoFLedger",
    "DonorExposureLike",
    "ExposureLabel",
    "ExposureLedger",
    "ForwardEvent",
    "ForwardMeter",
    "PanelExposure",
    "Provenance",
    "Query",
    "Role",
    "RoleLabel",
    "check_roles",
    "item_digest",
    "items_digest",
    "with_budget",
]

Role = Literal["calibration", "selection", "evaluation", "holdout"]
ROLES: tuple[Role, ...] = get_args(Role)
"""Dataset roles. Calibration fits constants, selection picks among candidates, evaluation
reports results, and holdout is sealed until the end."""

DecisionKind = Literal["selection", "tuning", "design", "calibration"]
DECISION_KINDS: tuple[DecisionKind, ...] = get_args(DecisionKind)
"""Kinds of decision whose queries expose items. Every kind exposes items the same way; the
kind is recorded so reports can say what the exposure came from."""

ExposureLabel = Literal["held-out", "fresh-to-author", "session-unverified"]
Provenance = Literal["loaded", "session"]

_SEALED_ROLES = ("evaluation", "holdout")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ITEMS_VERSION = "arah-items-v1"
_LEDGER_VERSION = "arah-exposure-ledger-v1"
_FILE_FORMAT = "arah-exposure-file-v1"
_DOF_VERSION = "arah-dof-ledger-v1"
_DONOR_EXPOSED = ("unknown", "claimed-none", "claimed-overlap")
_LABELS: tuple[ExposureLabel, ...] = get_args(ExposureLabel)
_PROVENANCES: tuple[Provenance, ...] = get_args(Provenance)
_MAX_LISTED = 5


# --- forward budgets ---------------------------------------------------------------------


@dataclass(frozen=True)
class ForwardEvent:
    """One observed root forward: its 0-based ``index`` among all observed forwards, and
    whether the budget ``allowed`` it (a refused forward never ran)."""

    index: int
    allowed: bool


class ForwardMeter:
    """Counts the root forwards observed under :func:`with_budget` (thread-safe).

    ``count`` is the forwards allowed to run, ``refused`` the forwards refused, and
    ``events`` every observed forward in order.
    """

    def __init__(self, limit: int) -> None:
        self.limit = check_count(limit, "with_budget(forward=...)")
        self._count = 0
        self._refused = 0
        self._events: list[ForwardEvent] = []
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        """Root forwards that ran."""
        with self._lock:
            return self._count

    @property
    def refused(self) -> int:
        """Root forwards refused because the budget was spent."""
        with self._lock:
            return self._refused

    @property
    def events(self) -> tuple[ForwardEvent, ...]:
        """Every observed root forward, allowed or refused, in order."""
        with self._lock:
            return tuple(self._events)

    def _observe(self, module: nn.Module, args: object) -> None:
        with self._lock:
            index = self._count + self._refused
            if self._count >= self.limit:
                self._refused += 1
                self._events.append(ForwardEvent(index, False))
                raise ForwardBudgetError(
                    f"forward budget of {self.limit} root forward pass(es) is spent "
                    f"({self._count} ran); forward {index} of {type(module).__name__} was "
                    "refused and nothing was run",
                    hint="if the extra passes are intended, raise with_budget(model, "
                    "forward=...); otherwise reuse the outputs already computed",
                )
            self._count += 1
            self._events.append(ForwardEvent(index, True))


@contextmanager
def with_budget(model: nn.Module, *, forward: int) -> Iterator[ForwardMeter]:
    """Allow at most ``forward`` root forward passes of ``model`` inside the block.

    A forward pre-hook on ``model`` itself (this instance only) counts every call of
    ``model(...)`` and raises :class:`~arah.errors.ForwardBudgetError` before the
    ``forward + 1``-th one runs. The hook is removed when the block exits, normally or by
    an exception. Calls of submodules, and code that bypasses ``Module.__call__`` (for
    example ``model.forward(x)``), are not root forwards and are not counted.
    """
    if not isinstance(model, nn.Module):
        raise BudgetError(
            f"with_budget needs a torch.nn.Module, got {type(model).__name__}",
            code="budget.invalid",
        )
    meter = ForwardMeter(forward)
    handle: RemovableHandle = model.register_forward_pre_hook(meter._observe)
    try:
        yield meter
    finally:
        handle.remove()


# --- items and dataset refs --------------------------------------------------------------


def item_digest(content: bytes) -> str:
    """The identity of one dataset item: the sha256 hex digest of its content bytes.

    Exposure follows this digest, never the item's name or path, so renaming or moving an
    item keeps its exposure. The digest is of the raw bytes the caller passes: two encodings
    of the same item (reordered JSON keys, different whitespace, re-encoded images) are
    different items. Use :meth:`ExposureLedger.item_digest` with a :class:`Canonicalizer`
    to identify items by a canonical form instead.
    """
    if not isinstance(content, bytes | bytearray | memoryview):
        raise RoleError(
            f"item_digest needs the item's content bytes, got {type(content).__name__}",
            code="role.item",
        )
    return hashlib.sha256(content).hexdigest()


def _check_item_ids(item_ids: Iterable[str], what: str) -> list[str]:
    if isinstance(item_ids, str | bytes):
        raise RoleError(f"{what} must be a collection of item digests, not a single string")
    try:
        ids = list(item_ids)
    except TypeError:
        raise RoleError(
            f"{what} must be an iterable of item digests, got {type(item_ids).__name__}"
        ) from None
    for i in ids:
        if not isinstance(i, str) or not _HEX64.fullmatch(i):
            raise RoleError(
                f"{what} holds {i!r}, which is not a content digest; identify items by "
                "arah.meter.item_digest(content_bytes), never by name",
                code="role.item",
            )
    return ids


def items_digest(item_ids: Iterable[str]) -> str:
    """The digest of a set of item digests (order and repeats do not matter)."""
    ids = _check_item_ids(item_ids, "item ids")
    return canonical_digest([_ITEMS_VERSION, sorted(set(ids))])


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise RoleError(f"{what} must be a non-empty str, got {value!r}")
    return value


def _check_role(value: object) -> Role:
    if value not in ROLES:
        raise RoleError(
            f"role must be one of {', '.join(ROLES)}, got {value!r}", code="role.unknown"
        )
    return value


def _check_hex(value: object, what: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise RoleError(f"{what} must be a sha256 hex digest, got {value!r}")
    return value


@dataclass(frozen=True)
class DatasetRef:
    """A dataset used in one role: its ``name``, ``role``, the digest of its item set
    (:func:`items_digest`), its item count ``n`` and, optionally, the digest of its grouping
    (families, generators) for clustered resampling. Build one with :meth:`of`."""

    name: str
    role: Role
    items_digest: str
    n: int
    groups_digest: str | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "DatasetRef.name")
        _check_role(self.role)
        _check_hex(self.items_digest, "DatasetRef.items_digest")
        if self.groups_digest is not None:
            _check_hex(self.groups_digest, "DatasetRef.groups_digest")
        if type(self.n) is not int or self.n < 0:
            raise RoleError(f"DatasetRef.n must be a non-negative int, got {self.n!r}")

    @classmethod
    def of(
        cls,
        name: str,
        role: Role,
        item_ids: Iterable[str],
        *,
        groups_digest: str | None = None,
    ) -> DatasetRef:
        """A ref for the items ``item_ids`` (content digests from :func:`item_digest`)."""
        ids = _check_item_ids(item_ids, f"items of {name!r}")
        if len(set(ids)) != len(ids):
            raise RoleError(
                f"items of {name!r} contain duplicate digests; a panel holds each item once",
                code="role.item",
            )
        return cls(name, role, items_digest(ids), len(ids), groups_digest)

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict."""
        return {
            "name": self.name,
            "role": self.role,
            "items_digest": self.items_digest,
            "n": self.n,
            "groups_digest": self.groups_digest,
        }

    @classmethod
    def from_json(cls, d: object) -> DatasetRef:
        """Strict inverse of :meth:`to_json` (exact keys and types)."""
        keys = {"name", "role", "items_digest", "n", "groups_digest"}
        if not isinstance(d, dict) or set(d) != keys:
            raise RoleError(f"a DatasetRef needs exactly the keys {sorted(keys)}, got {d!r}")
        return cls(d["name"], d["role"], d["items_digest"], d["n"], d["groups_digest"])


def _matched_ids(ref: DatasetRef, ids: Iterable[str], what: str) -> frozenset[str]:
    listed = _check_item_ids(ids, what)
    items = frozenset(listed)
    if len(items) != len(listed) or len(items) != ref.n or items_digest(items) != ref.items_digest:
        raise RoleError(
            f"{what} do not match DatasetRef {ref.name!r} (n={ref.n}, items_digest="
            f"{ref.items_digest[:12]}...); pass the item digests the ref was built from",
            code="role.mismatch",
        )
    return items


def _shared_text(a: DatasetRef, b: DatasetRef, shared: frozenset[str]) -> str:
    return (
        f"{len(shared)} item(s) of {a.role} dataset {a.name!r} are also in {b.role} dataset "
        f"{b.name!r}"
    )


_REFUSED_PAIRS = {
    frozenset({"holdout", "calibration"}): "role.holdout",
    frozenset({"holdout", "selection"}): "role.holdout",
    frozenset({"holdout", "evaluation"}): "role.holdout",
    frozenset({"selection", "evaluation"}): "role.overlap",
    frozenset({"evaluation", "calibration"}): "role.overlap",
}


def check_roles(*refs: DatasetRef, item_ids: Mapping[str, frozenset[str]]) -> None:
    """Refuse dishonest role overlaps among ``refs``.

    ``item_ids`` maps each ref's name to its item digests (checked against the ref). Raises
    :class:`~arah.errors.RoleError` with code

    * ``role.holdout`` when a holdout shares items with a calibration, selection or
      evaluation set;
    * ``role.overlap`` when selection and evaluation, or evaluation and calibration, share
      items;
    * ``role.conflict`` when one name is given with two different refs.
    """
    if not isinstance(item_ids, Mapping):
        raise RoleError(f"item_ids must be a mapping, got {type(item_ids).__name__}")
    by_name: dict[str, DatasetRef] = {}
    for ref in refs:
        if not isinstance(ref, DatasetRef):
            raise RoleError(f"check_roles takes DatasetRef values, got {type(ref).__name__}")
        seen = by_name.setdefault(ref.name, ref)
        if seen != ref:
            raise RoleError(
                f"dataset {ref.name!r} is given as both {seen.role} and {ref.role} (or with "
                "different items); one dataset has one role",
                code="role.conflict",
            )
    sets: dict[str, frozenset[str]] = {}
    for name, ref in by_name.items():
        if name not in item_ids:
            raise RoleError(f"item_ids has no entry for dataset {name!r}", code="role.mismatch")
        sets[name] = _matched_ids(ref, item_ids[name], f"item ids of {name!r}")
    ordered = list(by_name.values())
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            code = _REFUSED_PAIRS.get(frozenset({a.role, b.role}))
            shared = sets[a.name] & sets[b.name]
            if code is not None and shared:
                raise RoleError(
                    f"{_shared_text(a, b, shared)}; {a.role} and {b.role} data must be disjoint",
                    code=code,
                    hint="remove the shared items from one of the two datasets (identity is "
                    "by content digest, so renamed copies still count)",
                )


# --- exposure ledger ---------------------------------------------------------------------


class DonorExposureLike(Protocol):
    """What a donor claims about its training data (``arah.donor.DonorExposure`` fits)."""

    @property
    def exposed(self) -> str: ...

    @property
    def training_cutoff(self) -> str | None: ...

    @property
    def evidence(self) -> str | None: ...


@dataclass(frozen=True)
class Canonicalizer:
    """A bytes-to-bytes function that maps every encoding of an item to one canonical form
    before it is digested (for example, JSON re-serialized with sorted keys).

    The ledger records ``name`` (the function's module and qualified name) and ``digest``
    (the sha256 of its source text), and a ledger file is only loaded with the same
    canonicalizer. The function must be a named module-level or class-level function whose
    source is available, so the record identifies it.
    """

    fn: Callable[[bytes], bytes]
    name: str = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        fn = self.fn
        qual = getattr(fn, "__qualname__", None)
        module = getattr(fn, "__module__", None)
        if not callable(fn) or not isinstance(qual, str) or not isinstance(module, str):
            raise RoleError(
                "canonicalize must be a named function bytes -> bytes", code="role.canonicalize"
            )
        if "<" in qual:
            raise RoleError(
                f"canonicalize function {qual!r} is a lambda or a local function; define it at "
                "module level so the ledger can name it",
                code="role.canonicalize",
            )
        try:
            source = inspect.getsource(fn)
        except (OSError, TypeError):
            raise RoleError(
                f"the source of canonicalize function {module}.{qual} is not available, so the "
                "ledger cannot record its digest",
                code="role.canonicalize",
            ) from None
        object.__setattr__(self, "name", f"{module}.{qual}")
        object.__setattr__(self, "digest", hashlib.sha256(source.encode("utf-8")).hexdigest())

    def spec(self) -> dict[str, str]:
        """``{"name": ..., "digest": ...}`` as recorded in the ledger."""
        return {"name": self.name, "digest": self.digest}

    def __call__(self, content: bytes) -> bytes:
        out = self.fn(bytes(content))
        if not isinstance(out, bytes):
            raise RoleError(
                f"canonicalize function {self.name} returned {type(out).__name__}, not bytes",
                code="role.canonicalize",
            )
        return out


@dataclass(frozen=True)
class Query:
    """One query by a decision: the decision id, its kind, the panel queried, the item
    digests it read, and the reason given for reading sealed items (``unseal``), if any."""

    decision: str
    kind: DecisionKind
    panel: str
    items: frozenset[str]
    unseal: str | None = None


@dataclass(frozen=True)
class PanelExposure:
    """How much of ``panel`` earlier decisions saw, through any panel that held its items.

    ``exposed_items`` of its ``n`` items were read by at least one decision; ``queries`` is
    the number of decision queries that read any of its items; ``max_item_queries`` is the
    most queries any one of its items received; ``decisions`` are the decision ids, sorted.
    """

    panel: str
    n: int
    exposed_items: int
    queries: int
    max_item_queries: int
    decisions: tuple[str, ...]


@dataclass(frozen=True)
class RoleLabel:
    """A label the ledger issued for an evaluation or holdout panel.

    ``label`` is ``held-out``, ``fresh-to-author`` or ``session-unverified``. The record
    binds the ledger state it was issued against: ``ledger_digest`` (the canonical digest of
    :meth:`ExposureLedger.to_json` just before the label), ``queries_total`` (all queries
    recorded then), the panel's ``exposed_items`` then (always 0 for an issued label) and
    the ledger's ``provenance``. ``retracted`` turns true, with the decision ids in
    ``retracted_by``, once a later decision query reads any item of the panel.
    """

    panel: str
    label: ExposureLabel
    role: Role
    ledger_digest: str
    queries_total: int
    exposed_items: int
    provenance: Provenance
    retracted: bool = False
    retracted_by: tuple[str, ...] = ()


def _check_date(value: object, what: str) -> str:
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return value  # YYYY-MM-DD strings order like the dates they name
    raise RoleError(f"{what} must be a valid ISO date string YYYY-MM-DD, got {value!r}")


def _exact_keys(d: object, keys: set[str], what: str) -> dict[str, Any]:
    if not isinstance(d, dict) or set(d) != keys:
        raise RoleError(f"{what} needs exactly the keys {sorted(keys)}, got {d!r}")
    return d


def _io_error(path: Path, action: str, e: OSError) -> RoleError:
    return RoleError(
        f"cannot {action} exposure ledger file {str(path)!r}: {e.strerror or e}",
        code="role.io",
        path=str(path),
    )


@contextmanager
def _flock(path: Path) -> Iterator[None]:
    """Hold an exclusive ``fcntl.flock`` on ``<path>.lock`` (the single-writer lock)."""
    lock = path.with_name(path.name + ".lock")
    try:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except OSError as e:
        raise _io_error(lock, "create the lock of", e) from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the flock


def _read_file(path: Path) -> tuple[dict[str, Any], str]:
    """Read, parse and verify a ledger file; return its ledger JSON and pinned digest."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise RoleError(
            f"exposure ledger file {str(path)!r} does not exist",
            code="role.io",
            path=str(path),
            hint="create it once with ExposureLedger().save(path), then load it",
        ) from None
    except OSError as e:
        raise _io_error(path, "read", e) from None
    try:
        doc = canonical_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ArahError) as e:
        raise RoleError(
            f"exposure ledger file {str(path)!r} is not canonical JSON: {e}",
            code="role.corrupt",
            path=str(path),
        ) from None
    d = _exact_keys(doc, {"format", "digest", "ledger"}, "an exposure ledger file")
    if d["format"] != _FILE_FORMAT:
        raise RoleError(f"unknown exposure ledger file format {d['format']!r}", code="role.corrupt")
    pinned = _check_hex(d["digest"], "exposure ledger file digest")
    if canonical_digest(d["ledger"]) != pinned:
        raise RoleError(
            f"exposure ledger file {str(path)!r} does not match its pinned digest; it was "
            "modified outside arah",
            code="role.corrupt",
            path=str(path),
        )
    return d["ledger"], pinned


def _current_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return _read_file(path)[1]


@dataclass
class _LabelRecord:
    label: RoleLabel
    at: int  # number of queries recorded when the label was issued


class ExposureLedger:
    """Counts every query of every item by a decision, and labels evaluation panels.

    Register each panel with its item digests (:meth:`register`), record each decision's
    queries (:meth:`query`), then ask for a label (:meth:`label`). Exposure lives on items,
    not panels: a panel registered later inherits the exposure of every item it shares with
    panels queried before. Evaluation and holdout items are *sealed*: a decision query that
    reads any of them is refused unless it gives an ``unseal=`` reason, which is recorded.

    **Durability.** A ledger only knows the history it holds. A new ``ExposureLedger()``
    starts empty, so anyone could label a reused panel "fresh" by starting over. That is why
    a ledger built in this process (``provenance == "session"``) never issues ``held-out``
    or ``fresh-to-author``, only ``session-unverified``. Only :meth:`load` (and
    :meth:`locked`), which read the history back from its durable file, set
    ``provenance = "loaded"``. :meth:`save` writes the file atomically with its canonical
    digest pinned, and refuses if the file changed since this ledger read it; :meth:`locked`
    holds the single-writer ``flock`` for a whole load, query and save cycle.

    **Item identity.** Items are identified by the sha256 of the bytes the caller passes
    (:meth:`item_digest`). Two encodings of one item are different items unless the ledger
    has a :class:`Canonicalizer` (``canonicalize=``) that maps both to the same bytes.
    Near-duplicates (paraphrases, crops, resampled audio) are not detected; that is the
    reserved ``similarity=`` extension point for EVAL.20.

    All methods are thread-safe.
    """

    def __init__(
        self,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
        similarity: None = None,
    ) -> None:
        if similarity is not None:
            raise RoleError(
                "similarity= is reserved for near-duplicate detection (roadmap EVAL.20) and "
                "is not implemented; pass None",
                code="role.similarity",
            )
        if canonicalize is not None and not isinstance(canonicalize, Canonicalizer):
            canonicalize = Canonicalizer(canonicalize)
        self._canonicalize: Canonicalizer | None = canonicalize
        self._panels: dict[str, tuple[DatasetRef, frozenset[str]]] = {}
        self._queries: list[Query] = []
        self._item_queries: dict[str, int] = {}
        self._labels: list[_LabelRecord] = []
        self._log: list[tuple[str, Any]] = []
        self._provenance: Provenance = "session"
        self._bases: dict[Path, str] = {}  # per file: the digest this ledger last read or wrote
        self._held: Path | None = None
        self._lock = threading.RLock()

    # -- identity ------------------------------------------------------------------------

    @property
    def canonicalizer(self) -> Canonicalizer | None:
        """The canonicalizer applied by :meth:`item_digest`, or None (raw bytes)."""
        return self._canonicalize

    @property
    def provenance(self) -> Provenance:
        """``loaded`` if this ledger's history was read from its durable file, else
        ``session``."""
        with self._lock:
            return self._provenance

    def item_digest(self, content: bytes) -> str:
        """The item digest under this ledger's canonicalizer (the module-level
        :func:`item_digest` of the raw bytes when there is none)."""
        if self._canonicalize is None:
            return item_digest(content)
        if not isinstance(content, bytes | bytearray | memoryview):
            raise RoleError(
                f"item_digest needs the item's content bytes, got {type(content).__name__}",
                code="role.item",
            )
        return item_digest(self._canonicalize(bytes(content)))

    # -- recording -----------------------------------------------------------------------

    @property
    def queries(self) -> tuple[Query, ...]:
        """Every recorded query, in order."""
        with self._lock:
            return tuple(self._queries)

    def register(self, ref: DatasetRef, item_ids: Iterable[str]) -> None:
        """Bind ``ref`` to its item digests (checked against ``ref``). Registering the same
        ref again is a no-op; a different ref under a registered name is refused."""
        if not isinstance(ref, DatasetRef):
            raise RoleError(f"register needs a DatasetRef, got {type(ref).__name__}")
        items = _matched_ids(ref, item_ids, f"items registered for {ref.name!r}")
        with self._lock:
            seen = self._panels.get(ref.name)
            if seen is not None:
                if seen[0] != ref:
                    raise RoleError(
                        f"panel {ref.name!r} is already registered with different items or role",
                        code="role.conflict",
                        hint="give a re-bundled panel a new name; its items keep their exposure",
                    )
                return
            self._panels[ref.name] = (ref, items)
            self._log.append(("register", ref.name))

    def _panel(self, ref: object) -> frozenset[str]:
        if not isinstance(ref, DatasetRef):
            raise RoleError(f"expected a DatasetRef, got {type(ref).__name__}")
        seen = self._panels.get(ref.name)
        if seen is None:
            raise RoleError(
                f"panel {ref.name!r} is not in this ledger; register(ref, item_ids) it first",
                code="role.unregistered",
            )
        if seen[0] != ref:
            raise RoleError(
                f"panel {ref.name!r} is registered with different items or role",
                code="role.conflict",
            )
        return seen[1]

    def query(
        self,
        ref: DatasetRef,
        decision: str,
        n_items: int,
        *,
        kind: DecisionKind = "selection",
        items: Iterable[str] | None = None,
        unseal: str | None = None,
    ) -> None:
        """Record that ``decision`` read ``n_items`` items of ``ref``.

        ``items`` names the item digests read; without it the decision read the whole
        panel and ``n_items`` must equal ``ref.n``. ``kind`` is ``selection``, ``tuning``,
        ``design`` or ``calibration``; all expose the items equally.

        A query that reads any item of a registered evaluation or holdout panel is refused
        (code ``role.sealed``) unless ``unseal`` gives the reason, which is recorded; that
        query exposes the items and retracts every label issued on those panels.
        """
        _check_name(decision, "decision")
        if kind not in DECISION_KINDS:
            raise RoleError(
                f"decision kind must be one of {', '.join(DECISION_KINDS)}, got {kind!r}",
                code="role.kind",
            )
        if type(n_items) is not int or n_items < 1:
            raise RoleError(f"n_items must be a positive int, got {n_items!r}")
        if unseal is not None:
            _check_name(unseal, "unseal reason")
        with self._lock:
            panel = self._panel(ref)
            if items is None:
                if n_items != ref.n:
                    raise RoleError(
                        f"decision {decision!r} read {n_items} of the {ref.n} items of "
                        f"{ref.name!r}; pass items=[...] to say which ones were read",
                        code="role.query",
                    )
                read = panel
            else:
                listed = _check_item_ids(items, f"items read by {decision!r}")
                read = frozenset(listed)
                if len(read) != len(listed) or len(read) != n_items:
                    raise RoleError(
                        f"n_items={n_items} but items= lists {len(listed)} digests "
                        f"({len(read)} distinct)",
                        code="role.query",
                    )
                if not read <= panel:
                    raise RoleError(
                        f"{len(read - panel)} item(s) read by {decision!r} are not in panel "
                        f"{ref.name!r}",
                        code="role.query",
                    )
            sealed = sorted(
                name
                for name, (r, its) in self._panels.items()
                if r.role in _SEALED_ROLES and not its.isdisjoint(read)
            )
            if sealed and unseal is None:
                raise RoleError(
                    f"{kind} decision {decision!r} would read items of sealed "
                    f"evaluation/holdout panel(s) {', '.join(map(repr, sealed))}; nothing was "
                    "recorded",
                    code="role.sealed",
                    hint="decide on selection or calibration data instead; if reading them is "
                    "intended, pass unseal='<reason>' (recorded, and it exposes those items)",
                )
            q = Query(decision, kind, ref.name, read, unseal)
            self._queries.append(q)
            self._log.append(("query", q))
            for item in read:
                self._item_queries[item] = self._item_queries.get(item, 0) + 1

    # -- reading -------------------------------------------------------------------------

    def counts(self, ref: DatasetRef) -> dict[str, int]:
        """Per decision id, the number of its queries that read any item of ``ref``
        (including queries made through other panels holding the same items)."""
        with self._lock:
            panel = self._panel(ref)
            out: dict[str, int] = {}
            for q in self._queries:
                if not q.items.isdisjoint(panel):
                    out[q.decision] = out.get(q.decision, 0) + 1
            return dict(sorted(out.items()))

    def exposure(self, ref: DatasetRef) -> PanelExposure:
        """How much of ``ref`` earlier decisions saw (see :class:`PanelExposure`)."""
        with self._lock:
            panel = self._panel(ref)
            per_item = [self._item_queries.get(i, 0) for i in panel]
            counts = self.counts(ref)
            return PanelExposure(
                panel=ref.name,
                n=ref.n,
                exposed_items=sum(1 for c in per_item if c),
                queries=sum(counts.values()),
                max_item_queries=max(per_item, default=0),
                decisions=tuple(counts),
            )

    def _current(self, rec: _LabelRecord) -> RoleLabel:
        panel = self._panels[rec.label.panel][1]
        by = sorted({q.decision for q in self._queries[rec.at :] if not q.items.isdisjoint(panel)})
        if not by:
            return rec.label
        return replace(rec.label, retracted=True, retracted_by=tuple(by))

    def labels(self, ref: DatasetRef | None = None) -> tuple[RoleLabel, ...]:
        """Every label issued (for ``ref`` only, if given), in order, with ``retracted``
        set for labels whose panel a later decision query read."""
        with self._lock:
            if ref is not None:
                self._panel(ref)
            return tuple(
                self._current(r) for r in self._labels if ref is None or r.label.panel == ref.name
            )

    def label(
        self,
        ref: DatasetRef,
        donor_exposure: DonorExposureLike | None = None,
        *,
        earliest_item_date: str | None = None,
    ) -> RoleLabel:
        """Label an evaluation or holdout panel, record the label, and return it.

        Refused (:class:`~arah.errors.RoleError`, code ``role.exposed``) when this ledger
        has recorded a decision query of any of its items: such a panel is neither held out
        nor fresh. A ``session`` ledger (not read back by :meth:`load`) then gives
        ``session-unverified``, because its history may be incomplete. A ``loaded`` ledger
        gives ``held-out`` only when the donor claims no exposure (``claimed-none``) with
        evidence and a training cutoff, and ``earliest_item_date`` is after that cutoff; in
        every other case, including no donor information (``unknown``), it gives
        ``fresh-to-author``.
        """
        exposed: object = "unknown"
        cutoff: str | None = None
        evidence: object = None
        if donor_exposure is not None:
            exposed = getattr(donor_exposure, "exposed", None)
            raw_cutoff = getattr(donor_exposure, "training_cutoff", None)
            evidence = getattr(donor_exposure, "evidence", None)
            if exposed not in _DONOR_EXPOSED:
                raise RoleError(
                    f"donor_exposure.exposed must be one of {', '.join(_DONOR_EXPOSED)}, got "
                    f"{exposed!r}"
                )
            if raw_cutoff is not None:
                cutoff = _check_date(raw_cutoff, "donor_exposure.training_cutoff")
            if evidence is not None and not isinstance(evidence, str):
                raise RoleError(f"donor_exposure.evidence must be a str or None, got {evidence!r}")
        if earliest_item_date is not None:
            _check_date(earliest_item_date, "earliest_item_date")
        with self._lock:
            self._panel(ref)
            if ref.role not in _SEALED_ROLES:
                raise RoleError(
                    f"panel {ref.name!r} has role {ref.role}; only evaluation and holdout "
                    "panels get a held-out or fresh-to-author label",
                    code="role.label",
                )
            exp = self.exposure(ref)
            if exp.exposed_items:
                listed = ", ".join(exp.decisions[:_MAX_LISTED])
                more = len(exp.decisions) - _MAX_LISTED
                if more > 0:
                    listed += f" and {more} more"
                raise RoleError(
                    f"panel {ref.name!r} cannot be labelled held-out or fresh-to-author: "
                    f"{exp.exposed_items} of {exp.n} items fed earlier decisions ({exp.queries} "
                    f"queries by {listed}; up to {exp.max_item_queries} per item)",
                    code="role.exposed",
                    hint="report it as a development panel, or evaluate on items no decision "
                    "has read (identity is by content digest, so renaming or re-bundling does "
                    "not help)",
                )
            value: ExposureLabel
            if self._provenance != "loaded":
                value = "session-unverified"
            elif (
                exposed == "claimed-none"
                and evidence
                and cutoff is not None
                and earliest_item_date is not None
                and earliest_item_date > cutoff
            ):
                value = "held-out"
            else:
                value = "fresh-to-author"
            result = RoleLabel(
                panel=ref.name,
                label=value,
                role=ref.role,
                ledger_digest=canonical_digest(self.to_json()),
                queries_total=len(self._queries),
                exposed_items=exp.exposed_items,
                provenance=self._provenance,
            )
            rec = _LabelRecord(result, len(self._queries))
            self._labels.append(rec)
            self._log.append(("label", rec))
            return result

    # -- serialization -------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict: the canonicalizer spec and the ordered event log
        (``register``, ``query`` and ``label`` events)."""
        with self._lock:
            events: list[dict[str, Any]] = []
            for op, x in self._log:
                if op == "register":
                    ref, items = self._panels[x]
                    events.append({"op": op, "ref": ref.to_json(), "items": sorted(items)})
                elif op == "query":
                    events.append(
                        {
                            "op": op,
                            "decision": x.decision,
                            "kind": x.kind,
                            "panel": x.panel,
                            "items": sorted(x.items),
                            "unseal": x.unseal,
                        }
                    )
                else:
                    lab = x.label
                    events.append(
                        {
                            "op": op,
                            "panel": lab.panel,
                            "label": lab.label,
                            "role": lab.role,
                            "ledger_digest": lab.ledger_digest,
                            "queries_total": lab.queries_total,
                            "exposed_items": lab.exposed_items,
                            "provenance": lab.provenance,
                        }
                    )
            canon = None if self._canonicalize is None else self._canonicalize.spec()
            return {"version": _LEDGER_VERSION, "canonicalize": canon, "events": events}

    @classmethod
    def from_json(
        cls,
        d: object,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
    ) -> ExposureLedger:
        """Strict inverse of :meth:`to_json`; every event is replayed through validation.

        ``canonicalize`` must be the canonicalizer recorded in ``d`` (same name and source
        digest), or None if none is recorded. The result is a ``session`` ledger: only
        :meth:`load` reads a durable history.
        """
        doc = _exact_keys(d, {"version", "canonicalize", "events"}, "an exposure ledger")
        if doc["version"] != _LEDGER_VERSION:
            raise RoleError(f"unknown exposure ledger version {doc['version']!r}")
        led = cls(canonicalize=canonicalize)
        mine = None if led._canonicalize is None else led._canonicalize.spec()
        if doc["canonicalize"] != mine:
            raise RoleError(
                f"the ledger was recorded with canonicalizer {doc['canonicalize']!r} but "
                f"{mine!r} was given; item digests would not be comparable",
                code="role.canonicalize",
            )
        if not isinstance(doc["events"], list):
            raise RoleError("exposure ledger events must be a list")
        for e in doc["events"]:
            op = e.get("op") if isinstance(e, dict) else None
            if op == "register":
                e = _exact_keys(e, {"op", "ref", "items"}, "a register event")
                ref = DatasetRef.from_json(e["ref"])
                if ref.name in led._panels:
                    raise RoleError(f"panel {ref.name!r} is registered twice in the ledger")
                led.register(ref, e["items"])
            elif op == "query":
                e = _exact_keys(
                    e, {"op", "decision", "kind", "panel", "items", "unseal"}, "a query event"
                )
                name = _check_name(e["panel"], "query panel")
                if name not in led._panels or not isinstance(e["items"], list):
                    raise RoleError(f"query of unknown panel {name!r} or with malformed items")
                led.query(
                    led._panels[name][0],
                    e["decision"],
                    len(e["items"]),
                    kind=e["kind"],
                    items=e["items"],
                    unseal=e["unseal"],
                )
            elif op == "label":
                led._replay_label(e)
            else:
                raise RoleError(f"unknown exposure ledger event {e!r}")
        return led

    def _replay_label(self, e: object) -> None:
        keys = {
            "op",
            "panel",
            "label",
            "role",
            "ledger_digest",
            "queries_total",
            "exposed_items",
            "provenance",
        }
        d = _exact_keys(e, keys, "a label event")
        name = _check_name(d["panel"], "label panel")
        if name not in self._panels or self._panels[name][0].role != d["role"]:
            raise RoleError(f"label of unknown panel {name!r} or with the wrong role")
        if d["label"] not in _LABELS or d["provenance"] not in _PROVENANCES:
            raise RoleError(f"label event has an unknown label or provenance: {d!r}")
        if d["queries_total"] != len(self._queries) or type(d["queries_total"]) is not int:
            raise RoleError("label event queries_total does not match its place in the log")
        if d["exposed_items"] != 0 or type(d["exposed_items"]) is not int:
            raise RoleError("label event records exposed items; such a label is never issued")
        lab = RoleLabel(
            panel=name,
            label=d["label"],
            role=d["role"],
            ledger_digest=_check_hex(d["ledger_digest"], "label ledger_digest"),
            queries_total=d["queries_total"],
            exposed_items=0,
            provenance=d["provenance"],
        )
        rec = _LabelRecord(lab, len(self._queries))
        self._labels.append(rec)
        self._log.append(("label", rec))

    # -- durable file --------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
        digest: str | None = None,
    ) -> ExposureLedger:
        """Read the ledger saved at ``path`` (``provenance = "loaded"``).

        The file must be strict canonical JSON whose content matches its pinned digest, and
        that digest must equal ``digest`` when given. ``canonicalize`` must match the one
        recorded. A later :meth:`save` to the same path refuses if the file changed since.
        """
        p = Path(os.path.abspath(path))
        body, pinned = _read_file(p)
        if digest is not None and digest != pinned:
            raise RoleError(
                f"exposure ledger file {str(p)!r} has digest {pinned}, not the pinned {digest}",
                code="role.corrupt",
                path=str(p),
            )
        led = cls.from_json(body, canonicalize=canonicalize)
        led._provenance = "loaded"
        led._bases[p] = pinned
        return led

    def save(self, path: str | os.PathLike[str]) -> str:
        """Write this ledger to ``path`` atomically (temporary file, fsync, rename, directory
        fsync) under the single-writer lock, and return the pinned digest.

        Refused (code ``role.conflict``) if ``path`` changed since this ledger was loaded
        from it or last saved to it (or, for a ledger never saved there, if it exists), so
        two writers cannot silently drop each other's queries.
        """
        p = Path(os.path.abspath(path))
        with self._lock:
            if self._held == p:
                return self._write(p)
            with _flock(p):
                return self._write(p)

    def _write(self, p: Path) -> str:
        current = _current_digest(p)
        if current != self._bases.get(p):
            raise RoleError(
                f"exposure ledger file {str(p)!r} changed since this ledger read it (or already "
                "exists); saving would drop the other writer's records",
                code="role.conflict",
                path=str(p),
                hint="use ExposureLedger.locked(path) for a load, query and save cycle",
            )
        body = self.to_json()
        pinned = canonical_digest(body)
        data = canonical_dumps({"format": _FILE_FORMAT, "digest": pinned, "ledger": body})
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
        try:
            write_bytes(tmp, data.encode("utf-8"))
            os.replace(tmp, p)
            fsync_dir(p.parent)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise _io_error(p, "write", e) from None
        self._bases[p] = pinned
        return pinned

    @classmethod
    @contextmanager
    def locked(
        cls,
        path: str | os.PathLike[str],
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
    ) -> Iterator[ExposureLedger]:
        """Hold the single-writer lock on ``path``, :meth:`load` it, yield the ledger, and
        :meth:`save` it when the block exits normally (nothing is saved on an exception)."""
        p = Path(os.path.abspath(path))
        with _flock(p):
            led = cls.load(p, canonicalize=canonicalize)
            led._held = p
            try:
                yield led
                led._write(p)
            finally:
                led._held = None


# --- degrees-of-freedom ledger -----------------------------------------------------------


class DoFLedger:
    """Counts the free constants of a configuration: typed author choices and fitted values.

    :meth:`verdict` compares that count with an effective sample size the caller supplies.
    arah does not compute ``n_eff`` here; EVAL.18 will provide it with saturated items (every
    arm near the ceiling) discounted, and that is the hook to plug in.
    """

    def __init__(self) -> None:
        self._choices: list[tuple[str, bool | int | float | str, str]] = []
        self._fitted: list[str] = []
        self._lock = threading.Lock()

    def _claim(self, name: object) -> str:
        n = _check_name(name, "constant name")
        if n in self._fitted or any(c[0] == n for c in self._choices):
            raise RoleError(f"constant {n!r} is already in the ledger", code="role.dof")
        return n

    def author_choice(self, name: str, value: bool | int | float | str, why: str) -> None:
        """Record a constant the author chose, with its value and the reason for it
        (numpy scalars are stored as the equal plain Python value)."""
        if isinstance(value, np.generic):
            value = value.item()
        if type(value) not in (bool, int, float, str):
            raise RoleError(
                f"author choice value must be a bool, int, float or str, got "
                f"{type(value).__name__}",
                code="role.dof",
            )
        if not isinstance(why, str) or not why.strip():
            raise RoleError(
                f"author choice {name!r} needs a non-empty why (the reason for the value)",
                code="role.dof",
            )
        with self._lock:
            self._choices.append((self._claim(name), value, why))

    def fitted(self, name: str) -> None:
        """Record a constant fitted to data."""
        with self._lock:
            self._fitted.append(self._claim(name))

    @property
    def dof(self) -> int:
        """Number of free constants (author choices plus fitted)."""
        with self._lock:
            return len(self._choices) + len(self._fitted)

    def verdict(self, n_eff: float) -> Literal["determined", "underdetermined"]:
        """``underdetermined`` when there are free constants and :attr:`dof` is at least
        the effective sample size ``n_eff``: with as many constants as samples the fit can
        interpolate the evidence, which is not determination. ``n_eff`` is supplied by the
        caller (see the class docstring)."""
        if (
            isinstance(n_eff, bool)
            or not isinstance(n_eff, int | float)
            or not math.isfinite(n_eff)
            or n_eff < 0
        ):
            raise RoleError(f"n_eff must be a finite number >= 0, got {n_eff!r}", code="role.dof")
        dof = self.dof
        return "underdetermined" if dof > 0 and dof >= n_eff else "determined"

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict (floats are encoded exactly by the canonical codec)."""
        with self._lock:
            return {
                "version": _DOF_VERSION,
                "author_choices": [{"name": n, "value": v, "why": w} for n, v, w in self._choices],
                "fitted": list(self._fitted),
            }

    @classmethod
    def from_json(cls, d: object) -> DoFLedger:
        """Strict inverse of :meth:`to_json` (exact keys and types; entries re-validated)."""
        doc = _exact_keys(d, {"version", "author_choices", "fitted"}, "a DoF ledger")
        if doc["version"] != _DOF_VERSION:
            raise RoleError(f"unknown DoF ledger version {doc['version']!r}", code="role.dof")
        if not isinstance(doc["author_choices"], list) or not isinstance(doc["fitted"], list):
            raise RoleError("DoF ledger author_choices and fitted must be lists", code="role.dof")
        led = cls()
        for c in doc["author_choices"]:
            c = _exact_keys(c, {"name", "value", "why"}, "a DoF author choice")
            led.author_choice(c["name"], c["value"], c["why"])
        for name in doc["fitted"]:
            led.fitted(name)
        return led
