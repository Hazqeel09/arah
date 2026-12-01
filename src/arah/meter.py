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
  reason the ledger is a hash-chained, append-only log on disk: an in-memory ledger says
  only ``session-unverified``, a ledger read back by :meth:`ExposureLedger.load` says at
  best ``fresh-to-author``, and ``held-out`` also needs the load to be anchored to a chain
  head recorded before the first decision. Donor exposure defaults to ``unknown``, which
  never yields ``held-out``.
* :class:`DoFLedger` counts free constants (author choices and fits) and compares them with
  a caller-supplied effective sample size.

Extension points for EVAL (roadmap items 7, 13 to 23), which are deliberately not built here:

* the durable log moves into the weight store as an ``arah-exposure-v1`` object behind a
  ref-tracked, append-only log. :meth:`ExposureLedger.load`, :meth:`ExposureLedger.save` and
  :meth:`ExposureLedger.locked` keep their signatures, and the chain head stays the anchor;
  only the storage under them changes;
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

import builtins
import dis
import hashlib
import inspect
import io
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeGuard, get_args

import numpy as np
from torch import nn
from torch.utils.hooks import RemovableHandle

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah._io import fsync_dir, write_bytes
from arah.errors import (
    ArahError,
    BudgetError,
    ForwardBudgetError,
    RoleError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    UnsupportedPlatformError,
)
from arah.recipe.cost import check_count

if TYPE_CHECKING:
    from arah.store.repo import Store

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
_LOG_FORMAT = "arah-exposure-log-v1"
_DOF_VERSION = "arah-dof-ledger-v1"
_DONOR_EXPOSED = ("unknown", "claimed-none", "claimed-overlap")
_LABELS: tuple[ExposureLabel, ...] = get_args(ExposureLabel)
_PROVENANCES: tuple[Provenance, ...] = get_args(Provenance)
_MAX_LISTED = 5
_MAX_STORE_CAS_RETRIES = 64


def _is_store(target: object) -> TypeGuard[Store]:
    """Lazily detect a :class:`arah.store.repo.Store` without importing ``arah.store`` or
    ``fcntl``."""
    mod = sys.modules.get("arah.store.repo")
    if mod is None:
        return False
    store_cls = getattr(mod, "Store", None)
    return isinstance(store_cls, type) and isinstance(target, store_cls)


def _check_store_reflog_fields(author: object, message: object) -> tuple[str, str]:
    """Validate store reflog ``author`` and ``message`` up front without eagerly importing
    ``arah.store`` (only called when the target is already a :class:`~arah.Store`)."""
    from arah.store.repo import AUTHOR_MAX, MESSAGE_MAX, _field

    return _field(author, "author", AUTHOR_MAX), _field(message, "message", MESSAGE_MAX)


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


def _const_fingerprint(c: object) -> Any:
    if isinstance(c, types.CodeType):
        return ["code", c.co_qualname, _code_fingerprint(c)]
    if isinstance(c, tuple):
        return ["tuple", [_const_fingerprint(x) for x in c]]
    if isinstance(c, frozenset):  # iteration order varies with hash seeds: sort
        return ["frozenset", sorted(canonical_dumps(_const_fingerprint(x)) for x in c)]
    if isinstance(c, float):
        return ["float", c.hex()]
    return [type(c).__name__, repr(c)]


def _code_fingerprint(code: types.CodeType) -> list[Any]:
    return [[_const_fingerprint(c) for c in code.co_consts], list(code.co_names)]


_GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})


def _all_names(code: types.CodeType) -> list[str]:
    """The global names the code (and every nested function in it) loads: operands of
    ``LOAD_GLOBAL`` / ``LOAD_NAME`` only, so attribute names (``.strip``) are not globals."""
    names = [str(ins.argval) for ins in dis.get_instructions(code) if ins.opname in _GLOBAL_LOADS]
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names.extend(_all_names(c))
    return names


def _value_fingerprint(value: object, what: str) -> Any:
    """A canonical fingerprint of an immutable value a canonicalizer depends on (a global it
    reads or a default argument); mutable values are refused, since they can change after
    the digest is taken."""
    if value is None or type(value) in (bool, int, str):
        return [type(value).__name__, value]
    if type(value) is float:
        return ["float", value.hex()]
    if type(value) is bytes:
        return ["bytes", value.hex()]
    if type(value) is tuple:
        return ["tuple", [_value_fingerprint(v, what) for v in value]]
    if type(value) is frozenset:
        return ["frozenset", sorted(canonical_dumps(_value_fingerprint(v, what)) for v in value)]
    if isinstance(value, re.Pattern):
        return ["re", _value_fingerprint(value.pattern, what), value.flags]
    raise RoleError(
        f"canonicalizer {what} is a {type(value).__name__}, which can change after the "
        "ledger records the canonicalizer's digest; use an immutable value (str, int, float, "
        "bytes, bool, None, tuple, frozenset or a compiled regex) or a constant in the body",
        code="role.canonicalize",
    )


def _global_ref(fn: Callable[..., Any], name: str) -> Any:
    g = getattr(fn, "__globals__", {})
    if name in g:
        obj = g[name]
    elif hasattr(builtins, name):
        obj = getattr(builtins, name)
    else:
        return name  # an attribute name (``loads`` in ``json.loads``) or an unbound name
    if isinstance(obj, types.ModuleType):
        return f"module:{obj.__name__}"
    if callable(obj):
        module = getattr(obj, "__module__", None)
        qual = getattr(obj, "__qualname__", None)
        if isinstance(module, str) and isinstance(qual, str):
            return f"{module}.{qual}"
    return [name, _value_fingerprint(obj, f"global {name!r}")]


@dataclass(frozen=True)
class Canonicalizer:
    """A bytes-to-bytes function that maps every encoding of an item to one canonical form
    before it is digested (for example, JSON re-serialized with sorted keys).

    The ledger records ``name`` (the function's module and qualified name) and ``digest``,
    and a ledger file is only loaded with the same canonicalizer. The digest covers the
    function's source text, its constants (``co_consts``, nested functions included), its
    default arguments, and every global it loads (``LOAD_GLOBAL`` operands): modules and callables
    by qualified name, immutable values (str, int, float, bytes, bool, None, tuples,
    frozensets, compiled regexes) by value. A canonicalizer that references a mutable global
    value (a dict, list or set) or has a mutable default is refused, because the value could
    change after the digest is taken. The digest does **not** cover the code of helpers it
    calls (callable helpers are recorded by qualified name only): editing a helper changes
    item identity without changing the digest.
    Canonicalizers must therefore be self-contained (standard-library calls are fine). The
    function must be a named module-level or class-level function whose source is available.
    """

    fn: Callable[[bytes], bytes]
    name: str = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        fn = self.fn
        qual = getattr(fn, "__qualname__", None)
        module = getattr(fn, "__module__", None)
        code = getattr(fn, "__code__", None)
        if (
            not callable(fn)
            or not isinstance(qual, str)
            or not isinstance(module, str)
            or not isinstance(code, types.CodeType)
        ):
            raise RoleError(
                "canonicalize must be a named Python function bytes -> bytes",
                code="role.canonicalize",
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
        refs = sorted({canonical_dumps(_global_ref(fn, n)) for n in _all_names(code)})
        defaults = _value_fingerprint(getattr(fn, "__defaults__", None), "default arguments")
        kwdefaults = getattr(fn, "__kwdefaults__", None) or {}
        kw = sorted(
            [k, _value_fingerprint(v, f"keyword default {k!r}")] for k, v in kwdefaults.items()
        )
        digest = canonical_digest(
            ["arah-canonicalizer-v2", source, _code_fingerprint(code), refs, defaults, kw]
        )
        object.__setattr__(self, "name", f"{module}.{qual}")
        object.__setattr__(self, "digest", digest)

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
    candidates: int | None = None


@dataclass(frozen=True)
class PanelExposure:
    """How much of ``panel`` earlier decisions saw, through any panel that held its items.

    ``exposed_items`` of its ``n`` items were read by at least one decision; ``queries`` is
    the number of decision queries that read any of its items; ``max_item_queries`` is the
    most queries any one of its items received; ``decisions`` are the decision ids, sorted.

    ``selection_k`` is the number of candidates compared on its items: the sum, over those
    queries, of the ``candidates`` each decision chose among (a query that did not say counts
    as one candidate, so the value is then a lower bound and ``selection_k_complete`` is
    False). A best-of-K number reported on this panel is to be deflated with this K.
    """

    panel: str
    n: int
    exposed_items: int
    queries: int
    max_item_queries: int
    decisions: tuple[str, ...]
    selection_k: int = 0
    selection_k_complete: bool = True


@dataclass(frozen=True)
class RoleLabel:
    """A label the ledger issued for an evaluation or holdout panel.

    ``label`` is ``held-out``, ``fresh-to-author`` or ``session-unverified``. The record
    binds the ledger state it was issued against: ``ledger_digest`` (the head of the hash
    chain just before the label), ``queries_total`` (all queries recorded then), the panel's
    ``exposed_items`` then (always 0 for an issued label), the ledger's ``provenance``,
    whether the panel was ``anchored`` (registered inside the anchored prefix, before every
    decision), the ``anchor`` head that prefix ends at and the load's ``latest`` head (both
    None unless anchored), and a ``note`` saying why an anchored panel was not ``held-out``
    when a repair blocked it.
    ``retracted`` turns true, with the decision ids in ``retracted_by``, once a later
    decision query reads any item of the panel.

    A label read back from a log is checked against the chain (see
    :meth:`ExposureLedger.load`), but it is a record, not an authority: the anchor that made
    it ``held-out`` is a head of the log itself. To rely on ``held-out``, label again on a
    ledger loaded with your own recorded anchor.
    """

    panel: str
    label: ExposureLabel
    role: Role
    ledger_digest: str
    queries_total: int
    exposed_items: int
    provenance: Provenance
    anchored: bool
    anchor: str | None = None
    latest: str | None = None
    note: str | None = None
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


def _corrupt(path: Path, message: str) -> RoleError:
    return RoleError(
        f"exposure ledger file {str(path)!r}: {message}",
        code="role.corrupt",
        path=str(path),
        hint="the log is append-only and hash-chained; restore it from a copy rather than "
        "editing it",
    )


def _real(path: str | os.PathLike[str]) -> Path:
    """The path with every symlink resolved, so aliases share one lock and one base."""
    return Path(os.path.realpath(path))


@contextmanager
def _flock(path: Path, *, shared: bool = False) -> Iterator[None]:
    """Hold ``fcntl.flock`` on ``<realpath>.lock``: exclusive for writers (one at a time),
    shared for readers (so a reader never sees a half-written append)."""
    try:
        import fcntl
    except ImportError as e:
        raise UnsupportedPlatformError(
            "file-backed ExposureLedger locking needs POSIX fcntl.flock; Windows is not supported"
        ) from e
    lock = path.with_name(path.name + ".lock")
    try:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except OSError as e:
        raise _io_error(lock, "create the lock of", e) from None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the flock


def _chain(head: str, enc: str) -> str:
    """The chain head after the event whose canonical encoding is ``enc``."""
    return hashlib.sha256(f"{head}\n{enc}".encode()).hexdigest()


def _block_line(prev: str, encs: list[str], head: str) -> bytes:
    """The canonical JSON line ``{"events": [...], "head": head, "prev": prev}`` built from
    the events' encodings (keys sorted, no whitespace, as canonical_dumps writes it)."""
    return f'{{"events":[{",".join(encs)}],"head":"{head}","prev":"{prev}"}}\n'.encode()


_TAIL_RE = re.compile(rb',"head":"([0-9a-f]{64})","prev":"[0-9a-f]{64}"\}\n\Z')
_TAIL_BYTES = 256
_HEADER_MAX = 4096
_EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


_EVENT_FIELDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "items": ("i", ("digest", "items")),
    "register": ("r", ("ref",)),
    "query": ("q", ("decision", "kind", "panel", "items", "unseal", "candidates")),
    "label": (
        "l",
        (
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
        ),
    ),
    "repair": ("x", ("dropped_bytes", "dropped_digest")),
}
_EVENT_CODES = {code: (op, fields) for op, (code, fields) in _EVENT_FIELDS.items()}


def _encode_event(event: dict[str, Any]) -> str:
    code, fields = _EVENT_FIELDS[event["op"]]
    return canonical_dumps([code, *(event[k] for k in fields)])


def _decode_event(arr: object) -> dict[str, Any]:
    if not isinstance(arr, list) or not arr or not isinstance(arr[0], str):
        raise RoleError(f"an event must be a list starting with its code, got {arr!r}")
    if arr[0] not in _EVENT_CODES:
        raise RoleError(f"unknown exposure ledger event code {arr[0]!r}")
    op, fields = _EVENT_CODES[arr[0]]
    if len(arr) != len(fields) + 1:
        raise RoleError(f"a {op} event needs {len(fields)} fields, got {arr!r}")
    return {"op": op, **dict(zip(fields, arr[1:], strict=True))}


def _tail_head(path: Path) -> str:
    """The file's chain head from its last bytes only: the ``head`` field that ends the last
    block line, or, for a file holding only its header line, the header's digest. (A full
    :meth:`ExposureLedger.load` re-derives every head; this is the cheap check for save.)"""
    try:
        with open(path, "rb") as f:
            end = f.seek(0, os.SEEK_END)
            f.seek(max(0, end - _TAIL_BYTES))
            tail = f.read()
            m = _TAIL_RE.search(tail)
            if m is None and end <= _HEADER_MAX:
                f.seek(0)
                whole = f.read()
                if whole.count(b"\n") == 1 and whole.endswith(b"\n"):
                    return hashlib.sha256(whole).hexdigest()  # only the header line
    except OSError as e:
        raise _io_error(path, "read", e) from None
    if m is None:
        raise _corrupt(
            path,
            "the last line is not a complete block (an interrupted or foreign append); "
            "ExposureLedger.repair(path) drops an incomplete last line and records it",
        )
    return m.group(1).decode("ascii")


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

    **The log.** Every change is an event in a hash chain. The chain starts at the digest of
    a header line (format and canonicalizer), and each event moves the head to
    ``sha256(previous head + "\\n" + the event's canonical encoding)``; the current value is
    :attr:`head`. On disk (JSONL) every :meth:`save` appends one block line, canonical JSON
    ``{"events": [...], "prev": <head the block continues from>}``, so a removed, edited or
    reordered event breaks the chain at load. Events are compact arrays; item lists are
    interned once by their :func:`items_digest`, and a query of a whole panel stores
    ``"all"``, so the log grows by a small constant per query.

    **Durability and the anchor.** A ledger only knows the history it holds: a new
    ``ExposureLedger()`` starts empty, so anyone could label a reused panel "fresh" by
    starting over. Hence:

    * a ledger built in this process, or by :meth:`from_json` (``provenance == "session"``),
      only ever says ``session-unverified``;
    * a ledger read back by :meth:`load` (``provenance == "loaded"``) says at best
      ``fresh-to-author``;
    * ``held-out`` additionally needs the history to be *anchored*: :meth:`load` was given
      ``digest=``, a head the caller recorded in an artifact written before the first
      decision (a store manifest or a recipe), that head is in the chain, the panel's
      ``register`` event lies inside that anchored prefix and before every decision query
      in the chain, and no decision ever read its items. A saved empty ledger therefore never
      yields ``held-out``: the panel must be registered, saved and anchored first.

    :meth:`save` appends only the new events, under the single-writer ``flock`` on the
    file's real path, after checking that the file's head (read from its tail) is the one
    this ledger last read or wrote; otherwise it refuses, so two writers cannot silently
    drop each other's records. :meth:`locked` holds the lock for a load, query and save cycle.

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
        self._registered_at: dict[str, int] = {}  # panel -> event index of its register
        self._first_query: int | None = None  # event index of the first decision query
        self._sets: dict[str, frozenset[str]] = {}  # interned item lists by items_digest
        self._set_queries: dict[str, int] = {}  # queries per interned item list
        self._queries: list[Query] = []
        self._query_keys: list[str] = []
        self._labels: list[_LabelRecord] = []
        self._encs: list[str] = []  # canonical encoding of every event, in order
        header = {"format": _LOG_FORMAT, "canonicalize": self._spec()}
        self._header = canonical_dumps(header).encode("utf-8") + b"\n"
        self._head = hashlib.sha256(self._header).hexdigest()
        self._provenance: Provenance = "session"
        self._anchor_events: int | None = None  # events inside the anchored prefix
        self._anchor: str | None = None
        self._repairs: list[tuple[int, str]] = []
        self._lossy_repairs: list[int] = []  # event indices of repairs that dropped bytes
        self._latest: str | None = None
        self._latest_events: int | None = None
        self._heads = bytearray(bytes.fromhex(self._head))  # head after 0, 1, ... events
        self._bases: dict[Path, tuple[str, int]] = {}  # per file: (head, events) last synced
        self._store_bases: dict[tuple[int, int], tuple[str | None, int]] = {}
        self._held: Path | None = None
        self._lock = threading.RLock()

    def _spec(self) -> dict[str, str] | None:
        return None if self._canonicalize is None else self._canonicalize.spec()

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

    @property
    def head(self) -> str:
        """The digest of the last line of the hash chain. Record it in an artifact written
        before the first decision and pass it to :meth:`load` as ``digest=`` to anchor."""
        with self._lock:
            return self._head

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

    # -- the chain -----------------------------------------------------------------------

    def _emit(self, event: dict[str, Any]) -> None:
        enc = _encode_event(event)
        self._encs.append(enc)
        self._head = _chain(self._head, enc)
        self._heads += bytes.fromhex(self._head)

    def _intern(self, items: frozenset[str]) -> str:
        key = items_digest(items)
        if key not in self._sets:
            self._sets[key] = items
            self._set_queries[key] = 0
            self._emit({"op": "items", "digest": key, "items": sorted(items)})
        return key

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
            if self._check_new_panel(ref):
                self._intern(items)
                self._register(ref)

    def _check_new_panel(self, ref: DatasetRef) -> bool:
        seen = self._panels.get(ref.name)
        if seen is None:
            return True
        if seen[0] != ref:
            raise RoleError(
                f"panel {ref.name!r} is already registered with different items or role",
                code="role.conflict",
                hint="give a re-bundled panel a new name; its items keep their exposure",
            )
        return False

    def _register(self, ref: DatasetRef) -> None:
        self._panels[ref.name] = (ref, self._sets[ref.items_digest])
        self._registered_at[ref.name] = len(self._encs)
        self._emit({"op": "register", "ref": ref.to_json()})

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

    @staticmethod
    def _check_query_fields(
        decision: object, kind: object, unseal: object, candidates: object
    ) -> None:
        _check_name(decision, "decision")
        if kind not in DECISION_KINDS:
            raise RoleError(
                f"decision kind must be one of {', '.join(DECISION_KINDS)}, got {kind!r}",
                code="role.kind",
            )
        if unseal is not None:
            _check_name(unseal, "unseal reason")
        if candidates is not None and (type(candidates) is not int or candidates < 1):
            raise RoleError(
                f"candidates must be a positive int (how many candidates the decision chose "
                f"among), got {candidates!r}",
                code="role.query",
            )

    def query(
        self,
        ref: DatasetRef,
        decision: str,
        n_items: int,
        *,
        kind: DecisionKind = "selection",
        items: Iterable[str] | None = None,
        unseal: str | None = None,
        candidates: int | None = None,
    ) -> None:
        """Record that ``decision`` read ``n_items`` items of ``ref``.

        ``items`` names the item digests read; without it the decision read the whole
        panel and ``n_items`` must equal ``ref.n``. ``kind`` is ``selection``, ``tuning``,
        ``design`` or ``calibration``; all expose the items equally.

        A query that reads any item of a registered evaluation or holdout panel is refused
        (code ``role.sealed``) unless ``unseal`` gives the reason, which is recorded; that
        query exposes the items and retracts every label issued on those panels.
        """
        self._check_query_fields(decision, kind, unseal, candidates)
        if type(n_items) is not int or n_items < 1:
            raise RoleError(f"n_items must be a positive int, got {n_items!r}")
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
            self._query(ref, decision, kind, read, unseal, candidates)

    def _query(
        self,
        ref: DatasetRef,
        decision: str,
        kind: DecisionKind,
        read: frozenset[str],
        unseal: str | None,
        candidates: int | None,
    ) -> None:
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
        whole = read == self._panels[ref.name][1]
        key = ref.items_digest if whole else self._intern(read)
        read = self._sets[key]  # share one frozenset per distinct item list
        if self._first_query is None:
            self._first_query = len(self._encs)
        self._queries.append(Query(decision, kind, ref.name, read, unseal, candidates))
        self._query_keys.append(key)
        self._set_queries[key] += 1
        self._emit(
            {
                "op": "query",
                "decision": decision,
                "kind": kind,
                "panel": ref.name,
                "items": "all" if whole else key,
                "unseal": unseal,
                "candidates": candidates,
            }
        )

    # -- reading -------------------------------------------------------------------------

    def _touching(self, panel: frozenset[str]) -> dict[str, bool]:
        return {k: not s.isdisjoint(panel) for k, s in self._sets.items()}

    def counts(self, ref: DatasetRef) -> dict[str, int]:
        """Per decision id, the number of its queries that read any item of ``ref``
        (including queries made through other panels holding the same items)."""
        with self._lock:
            touches = self._touching(self._panel(ref))
            out: dict[str, int] = {}
            for q, key in zip(self._queries, self._query_keys, strict=True):
                if touches[key]:
                    out[q.decision] = out.get(q.decision, 0) + 1
            return dict(sorted(out.items()))

    def exposure(self, ref: DatasetRef) -> PanelExposure:
        """How much of ``ref`` earlier decisions saw (see :class:`PanelExposure`)."""
        with self._lock:
            panel = self._panel(ref)
            per_item = dict.fromkeys(panel, 0)
            for key, n in self._set_queries.items():
                if n:
                    for item in self._sets[key] & panel:
                        per_item[item] += n
            counts = self.counts(ref)
            touches = self._touching(panel)
            k, complete = 0, True
            for q, key in zip(self._queries, self._query_keys, strict=True):
                if touches[key]:
                    k += 1 if q.candidates is None else q.candidates
                    complete = complete and q.candidates is not None
            return PanelExposure(
                panel=ref.name,
                n=ref.n,
                exposed_items=sum(1 for c in per_item.values() if c),
                queries=sum(counts.values()),
                max_item_queries=max(per_item.values(), default=0),
                decisions=tuple(counts),
                selection_k=k,
                selection_k_complete=complete,
            )

    def _current(self, rec: _LabelRecord) -> RoleLabel:
        touches = self._touching(self._panels[rec.label.panel][1])
        by = sorted(
            {
                q.decision
                for q, key in zip(self._queries[rec.at :], self._query_keys[rec.at :], strict=True)
                if touches[key]
            }
        )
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

    def _anchored(self, name: str) -> bool:
        at = self._registered_at[name]
        return (
            self._provenance == "loaded"
            and self._anchor_events is not None
            and at < self._anchor_events
            and (self._first_query is None or at < self._first_query)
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
        nor fresh. Otherwise (see the class docstring for why):

        * a ``session`` ledger gives ``session-unverified``;
        * a ``loaded`` ledger gives ``held-out`` only when the panel is anchored (registered
          inside the prefix that :meth:`load`'s ``digest=`` pins, and before every decision
          query) and the donor claims no exposure (``claimed-none``) with evidence and a
          training cutoff, ``earliest_item_date`` is after that cutoff, and no repair that
          dropped bytes lies at or after the anchor unless the load's ``latest=`` head comes
          after it (otherwise ``fresh-to-author``, with the reason in ``note``);
        * in every other case, including no donor information (``unknown``), it gives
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
            anchored = self._anchored(ref.name)
            blocking = self._unvouched_repair(self._anchor_events, self._latest_events)
            note = None
            if anchored and blocking is not None:
                note = (
                    f"a repair after the anchor (event {blocking}) dropped bytes of an "
                    "interrupted append, which may have held decisions; load with latest= (a "
                    "head recorded after the repair) to vouch for the log"
                )
            value: ExposureLabel
            if self._provenance != "loaded":
                value = "session-unverified"
            elif (
                anchored
                and blocking is None
                and exposed == "claimed-none"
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
                ledger_digest=self._head,
                queries_total=len(self._queries),
                exposed_items=0,
                provenance=self._provenance,
                anchored=anchored,
                anchor=self._anchor if anchored else None,
                latest=self._latest if anchored else None,
                note=note,
            )
            self._record_label(result)
            return result

    def _unvouched_repair(self, anchor_events: int | None, latest_events: int | None) -> int | None:
        """The event index of the first lossy repair at or after the anchor that no
        ``latest`` head covers (a head after it), or None."""
        if anchor_events is None:
            return None
        for r in self._lossy_repairs:
            if r >= anchor_events and (latest_events is None or latest_events <= r):
                return r
        return None

    def _record_label(self, lab: RoleLabel) -> None:
        self._labels.append(_LabelRecord(lab, len(self._queries)))
        self._emit(
            {
                "op": "label",
                "panel": lab.panel,
                "label": lab.label,
                "role": lab.role,
                "ledger_digest": lab.ledger_digest,
                "queries_total": lab.queries_total,
                "exposed_items": lab.exposed_items,
                "provenance": lab.provenance,
                "anchored": lab.anchored,
                "anchor": lab.anchor,
                "latest": lab.latest,
                "note": lab.note,
            }
        )

    # -- replay --------------------------------------------------------------------------

    def _apply(self, e: object) -> None:
        """Validate one event against the current state and apply it (emitting it again)."""
        op = e.get("op") if isinstance(e, dict) else None
        if op == "items":
            d = _exact_keys(e, {"op", "digest", "items"}, "an items event")
            listed = _check_item_ids(d["items"], "interned items")
            items = frozenset(listed)
            if len(items) != len(listed) or items_digest(items) != d["digest"]:
                raise RoleError("an items event does not match its digest")
            if d["digest"] in self._sets:
                raise RoleError("an item list is interned twice")
            self._intern(items)
        elif op == "register":
            d = _exact_keys(e, {"op", "ref"}, "a register event")
            ref = DatasetRef.from_json(d["ref"])
            if ref.items_digest not in self._sets:
                raise RoleError(f"panel {ref.name!r} is registered before its items")
            if not self._check_new_panel(ref):
                raise RoleError(f"panel {ref.name!r} is registered twice")
            self._register(ref)
        elif op == "query":
            d = _exact_keys(
                e,
                {"op", "decision", "kind", "panel", "items", "unseal", "candidates"},
                "a query event",
            )
            self._check_query_fields(d["decision"], d["kind"], d["unseal"], d["candidates"])
            name = d["panel"]
            if not isinstance(name, str) or name not in self._panels:
                raise RoleError(f"query of unknown panel {name!r}")
            ref, panel = self._panels[name]
            key = d["items"]
            if key == "all":
                read = panel
            elif isinstance(key, str) and key in self._sets and key != ref.items_digest:
                read = self._sets[key]
                if not read <= panel:
                    raise RoleError(f"a query reads items outside panel {name!r}")
            else:
                raise RoleError(f"a query names unknown items {key!r}")
            self._query(ref, d["decision"], d["kind"], read, d["unseal"], d["candidates"])
        elif op == "label":
            self._replay_label(e)
        elif op == "repair":
            d = _exact_keys(e, {"op", "dropped_bytes", "dropped_digest"}, "a repair event")
            if type(d["dropped_bytes"]) is not int or d["dropped_bytes"] < 0:
                raise RoleError("a repair event must record dropped_bytes >= 0")
            _check_hex(d["dropped_digest"], "repair dropped_digest")
            if d["dropped_bytes"] == 0 and d["dropped_digest"] != _EMPTY_DIGEST:
                raise RoleError("a lossless repair must record the digest of no bytes")
            self._record_repair(d["dropped_bytes"], d["dropped_digest"])
        else:
            raise RoleError(f"unknown exposure ledger event {e!r}")

    def _record_repair(self, dropped_bytes: int, dropped_digest: str) -> None:
        """Record a repair: ``dropped_bytes == 0`` means a lossless one (a missing final
        newline restored); otherwise the dropped fragment's size and sha256."""
        if dropped_bytes:
            self._lossy_repairs.append(len(self._encs))
        self._repairs.append((dropped_bytes, dropped_digest))
        self._emit(
            {"op": "repair", "dropped_bytes": dropped_bytes, "dropped_digest": dropped_digest}
        )

    def _head_index(self, digest: str) -> int | None:
        """The number of events after which the chain head was ``digest``, if it was."""
        target = bytes.fromhex(digest)
        at = self._heads.find(target)
        while at >= 0 and at % 32:
            at = self._heads.find(target, at + 1)
        return None if at < 0 else at // 32

    def _replay_label(self, e: object) -> None:
        """Check a stored label against what the chain says it could have been: a mismatch
        is a forged or edited label (code ``role.corrupt``)."""
        d = _exact_keys(e, {"op", *_EVENT_FIELDS["label"][1]}, "a label event")
        name = _check_name(d["panel"], "label panel")

        def forged(why: str) -> RoleError:
            return RoleError(
                f"label event for {name!r} is inconsistent: {why}", code="role.corrupt"
            )

        if name not in self._panels or self._panels[name][0].role != d["role"]:
            raise forged("unknown panel or wrong role")
        if d["label"] not in _LABELS or d["provenance"] not in _PROVENANCES:
            raise forged(f"unknown label or provenance: {d!r}")
        if type(d["queries_total"]) is not int or d["queries_total"] != len(self._queries):
            raise forged("queries_total does not match its place in the log")
        if type(d["exposed_items"]) is not int or d["exposed_items"] != 0:
            raise forged("it records exposed items; such a label is never issued")
        if self.exposure(self._panels[name][0]).exposed_items:
            raise forged("its panel had exposed items when it was issued")
        if d["ledger_digest"] != self._head:
            raise forged("ledger_digest is not the chain head before it")
        if type(d["anchored"]) is not bool:
            raise forged("anchored must be a bool")
        if (d["label"] == "session-unverified") != (d["provenance"] == "session"):
            raise forged("session-unverified is given exactly by session ledgers")
        if d["label"] == "held-out" and not d["anchored"]:
            raise forged("held-out requires an anchored panel")
        if d["anchored"]:
            if d["provenance"] != "loaded" or not isinstance(d["anchor"], str):
                raise forged("an anchored label needs a loaded ledger and its anchor")
            a = self._head_index(_check_hex(d["anchor"], "label anchor"))
            at = self._registered_at[name]
            if a is None:
                raise forged("its anchor is not a head of the chain before it")
            if at >= a or (self._first_query is not None and at >= self._first_query):
                raise forged("the panel is not registered inside the anchor, before every decision")
        elif d["anchor"] is not None or d["latest"] is not None:
            raise forged("an unanchored label records an anchor or a latest head")
        if d["note"] is not None and not isinstance(d["note"], str):
            raise forged("note must be a str or None")
        latest_events = None
        if d["latest"] is not None:
            latest_events = self._head_index(_check_hex(d["latest"], "label latest"))
            if latest_events is None:
                raise forged("its latest head is not a head of the chain before it")
        if d["anchored"]:
            blocking = self._unvouched_repair(a, latest_events)
            if d["label"] == "held-out" and blocking is not None:
                raise forged("held-out after an unvouched repair (no latest head covers it)")
        self._record_label(
            RoleLabel(
                panel=name,
                label=d["label"],
                role=d["role"],
                ledger_digest=d["ledger_digest"],
                queries_total=d["queries_total"],
                exposed_items=0,
                provenance=d["provenance"],
                anchored=d["anchored"],
                anchor=d["anchor"],
                latest=d["latest"],
                note=d["note"],
            )
        )

    # -- serialization -------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict: the canonicalizer spec and the ordered events
        (``items``, ``register``, ``query`` and ``label``)."""
        with self._lock:
            return {
                "version": _LEDGER_VERSION,
                "canonicalize": self._spec(),
                "events": [_decode_event(json.loads(e)) for e in self._encs],
            }

    @classmethod
    def from_json(
        cls,
        d: object,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
    ) -> ExposureLedger:
        """Strict inverse of :meth:`to_json`; every event is replayed through validation.

        ``canonicalize`` must be the canonicalizer recorded in ``d`` (same name and digest),
        or None if none is recorded. The result is a ``session`` ledger: only :meth:`load`
        reads a durable history.
        """
        doc = _exact_keys(d, {"version", "canonicalize", "events"}, "an exposure ledger")
        if doc["version"] != _LEDGER_VERSION:
            raise RoleError(f"unknown exposure ledger version {doc['version']!r}")
        led = cls(canonicalize=canonicalize)
        led._check_spec(doc["canonicalize"])
        if not isinstance(doc["events"], list):
            raise RoleError("exposure ledger events must be a list")
        for e in doc["events"]:
            led._apply(e)
        return led

    def _check_spec(self, recorded: object) -> None:
        if recorded != self._spec():
            raise RoleError(
                f"the ledger was recorded with canonicalizer {recorded!r} but "
                f"{self._spec()!r} was given; item digests would not be comparable",
                code="role.canonicalize",
            )

    # -- durable file or store -----------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str] | Store,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
        digest: str | None = None,
        latest: str | None = None,
    ) -> ExposureLedger:
        """Read the hash-chained exposure log from a file ``path`` or an :class:`~arah.Store`
        (``provenance = "loaded"``).

        When given a file path, streams it under a shared lock (a concurrent writer's append is
        never seen half-written). Every line must be canonical JSON, and every block's ``prev``
        must be the chain head after the events before it; a broken chain, an invalid or
        inconsistent event (a stored label is re-checked against the chain) or an incomplete
        last line is refused (code ``role.corrupt``; see :meth:`repair` for the last case).

        When given a :class:`~arah.Store`, walks the ``parent`` chain of ``arah-exposure-v1``
        objects from ``refs/arah/exposure`` iteratively (cycle-safe, raising
        :class:`~arah.errors.StoreCorruptError` on cycles or missing parents) and replays every
        batch oldest-to-newest.

        ``canonicalize`` must match the one recorded. ``digest`` is the anchor: a chain head
        recorded outside the ledger before the first decision (for example the value
        :meth:`save` returned, kept in a store manifest or a recipe). It must be the head after
        some event of the chain (else ``role.corrupt``); panels registered inside that prefix,
        before every decision, can be ``held-out``.

        An anchor proves a *prefix*, not completeness: a log cut back to an older block still
        contains the anchor, and the decisions after the cut are gone. ``latest`` is the tail
        anchor that detects this: a head recorded after the last decision (the value of the last
        :meth:`save`); it must be in the chain, else ``role.corrupt``.
        """
        if _is_store(path):
            return cls._load_store(path, canonicalize=canonicalize, digest=digest, latest=latest)
        if not isinstance(path, str | os.PathLike):
            raise RoleError(
                f"ExposureLedger.load expects a file path or Store, got {type(path).__name__}"
            )
        p = _real(path)
        with _flock(p, shared=True):
            return cls._load(p, canonicalize=canonicalize, digest=digest, latest=latest)

    @classmethod
    def _load_store(
        cls,
        store: Store,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None,
        digest: str | None,
        latest: str | None,
    ) -> ExposureLedger:
        """Load the exposure log from ``store`` by walking ``refs/arah/exposure``."""
        if digest is not None:
            _check_hex(digest, "digest")
        if latest is not None:
            _check_hex(latest, "latest")
        led = cls(canonicalize=canonicalize)
        tip = store.exposure_head()
        if tip is None:
            if digest is not None:
                raise RoleError(
                    f"the anchor digest {digest} is not in the store's exposure log "
                    "(the store has no exposure log yet)",
                    code="role.corrupt",
                    path="refs/arah/exposure",
                )
            if latest is not None:
                raise RoleError(
                    f"the latest head {latest} is not in the store's exposure log "
                    "(the store has no exposure log yet)",
                    code="role.corrupt",
                    path="refs/arah/exposure",
                )
            led._provenance = "loaded"
            led._store_bases[store._key] = (None, 0)
            return led

        chain: list[Any] = []
        seen: set[str] = set()
        cur: str | None = tip
        while cur is not None:
            if cur in seen:
                raise StoreCorruptError(
                    f"exposure object chain contains a cycle at {cur}",
                    path=cur,
                    hint="the store's exposure log is damaged; run fsck",
                )
            seen.add(cur)
            try:
                obj = store.exposure(cur)
            except StoreCorruptError:
                raise
            except StoreError as e:
                if e.code == "store.unsupported_format":
                    raise
                raise StoreCorruptError(
                    f"exposure object chain references missing or invalid object {cur}: {e}",
                    path=cur,
                    hint="the store's exposure log is damaged; run fsck",
                ) from None
            chain.append(obj)
            cur = obj.parent
        chain.reverse()

        for obj in chain:
            recorded = None if obj.canonicalize is None else dict(obj.canonicalize)
            led._check_spec(recorded)
            for entry in obj.entries:
                try:
                    led._apply(entry)
                except RoleError as e:
                    raise StoreCorruptError(
                        f"exposure object {obj.oid} contains invalid entry: {e}",
                        path=obj.oid,
                        hint="the store's exposure log is damaged; run fsck",
                    ) from None

        anchor = None if digest is None else led._head_index(digest)
        if digest is not None and anchor is None:
            raise RoleError(
                f"the anchor digest {digest} is not the head of any prefix of the store's "
                "exposure chain",
                code="role.corrupt",
                path="refs/arah/exposure",
            )
        if latest is not None and led._head_index(latest) is None:
            raise RoleError(
                f"the latest head {latest} is not in the store's exposure chain: the log was "
                "truncated or rewritten after it was recorded",
                code="role.corrupt",
                path="refs/arah/exposure",
            )
        led._provenance = "loaded"
        led._anchor_events = anchor
        led._anchor = digest
        led._latest = latest
        led._latest_events = None if latest is None else led._head_index(latest)
        led._store_bases[store._key] = (tip, len(led._encs))
        return led

    @classmethod
    def _load(
        cls,
        p: Path,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None,
        digest: str | None,
        latest: str | None,
        data: bytes | None = None,
    ) -> ExposureLedger:
        """:meth:`load` without taking the lock (the caller holds it); reads ``data``
        instead of the file when given."""
        if digest is not None:
            _check_hex(digest, "digest")
        if latest is not None:
            _check_hex(latest, "latest")
        led = cls(canonicalize=canonicalize)
        try:
            f = io.BytesIO(data) if data is not None else open(p, "rb")  # noqa: SIM115
        except FileNotFoundError:
            raise RoleError(
                f"exposure ledger file {str(p)!r} does not exist",
                code="role.io",
                path=str(p),
                hint="create it once with ExposureLedger().save(path), then load it",
            ) from None
        except OSError as e:
            raise _io_error(p, "read", e) from None
        with f:
            try:
                led._load_header(p, f.readline())
                for n, raw in enumerate(f, start=2):
                    led._load_block(p, n, raw)
            except OSError as e:
                raise _io_error(p, "read", e) from None
        anchor = None if digest is None else led._head_index(digest)
        if digest is not None and anchor is None:
            raise _corrupt(
                p, f"the anchor digest {digest} is not the head of any prefix of the chain"
            )
        if latest is not None and led._head_index(latest) is None:
            raise _corrupt(
                p,
                f"the latest head {latest} is not in the chain: the log was truncated or "
                "rewritten after it was recorded",
            )
        led._provenance = "loaded"
        led._anchor_events = anchor
        led._anchor = digest
        led._latest = latest
        led._latest_events = None if latest is None else led._head_index(latest)
        led._bases[p] = (led._head, len(led._encs))
        return led

    @property
    def repairs(self) -> tuple[tuple[int, str], ...]:
        """``(dropped_bytes, dropped_digest)`` of every :meth:`repair` in the log."""
        with self._lock:
            return tuple(self._repairs)

    @classmethod
    def repair(
        cls,
        path: str | os.PathLike[str],
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
    ) -> str:
        """Mend a last line left incomplete by an interrupted append, and return the new head.

        The final fragment (after the last ``}\\n``, holding no other line break) is handled
        in one of two ways, and everything before it must load cleanly:

        * a complete block that only lost its final newline is validated as the next link of
          the chain and kept: the newline is restored (lossless; recorded as a repair that
          dropped 0 bytes). A complete line that is not a valid next block is refused
          (``role.corrupt``) and the file is not changed;
        * an incomplete fragment is dropped, and a repair event records its byte count and
          sha256. The events in it are lost: a decision whose save was interrupted must be
          recorded again.

        The file is replaced atomically under the writer lock. Anything else (nothing torn,
        a torn header, damage earlier in the file) is refused (``role.repair`` or
        ``role.corrupt``). Because dropped bytes may have held a decision, a lossy repair at
        or after a load's anchor blocks ``held-out`` (see :meth:`label`) unless the load's
        ``latest=`` head lies after the repair.
        """
        if _is_store(path):
            raise RoleError(
                "ExposureLedger.repair only applies to file-backed JSONL ledgers; "
                "store-backed exposure logs are atomic and verified by store.fsck()",
                code="role.repair",
                hint="run store.fsck() to verify a store-backed exposure log",
            )
        if not isinstance(path, str | os.PathLike) or not isinstance(os.fspath(path), str):
            raise RoleError(
                f"ExposureLedger.repair expects a text file path, got {type(path).__name__}",
                code="role.invalid",
            )
        p = _real(path)
        with _flock(p):
            try:
                data = p.read_bytes()
            except OSError as e:
                raise _io_error(p, "read", e) from None
            if data.endswith(b"}\n"):
                raise RoleError(
                    f"exposure ledger file {str(p)!r} has no incomplete last line to repair",
                    code="role.repair",
                    path=str(p),
                )
            cut = data.rfind(b"}\n") + 2
            torn = data[cut:]
            if cut < 2 or b"\n" in torn:
                raise RoleError(
                    f"exposure ledger file {str(p)!r} does not end in one incomplete line "
                    "after a complete header; repair only drops an interrupted append",
                    code="role.repair",
                    path=str(p),
                )
            led = cls._load(p, canonicalize=canonicalize, digest=None, latest=None, data=data[:cut])
            try:
                complete = isinstance(json.loads(torn), dict)
            except (UnicodeDecodeError, ValueError, RecursionError):
                complete = False
            if complete:
                # a whole block that lost only its final newline: validate it, never drop it
                led._load_block(p, data[:cut].count(b"\n") + 1, torn + b"\n")
                prev, kept = led._head, data + b"\n"
                led._record_repair(0, _EMPTY_DIGEST)
            else:
                prev, kept = led._head, data[:cut]
                led._record_repair(len(torn), hashlib.sha256(torn).hexdigest())
            new = kept + _block_line(prev, led._encs[-1:], led._head)
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
            try:
                write_bytes(tmp, new)
                os.replace(tmp, p)
                fsync_dir(p.parent)
            except OSError as e:
                tmp.unlink(missing_ok=True)
                raise _io_error(p, "write", e) from None
            return led._head

    def _load_header(self, p: Path, raw: bytes) -> None:
        if not raw.endswith(b"\n"):
            raise _corrupt(p, "the header line is missing or incomplete")
        try:
            doc = canonical_loads(raw[:-1].decode("utf-8"))
        except (UnicodeDecodeError, ArahError) as e:
            raise _corrupt(p, f"the header is not canonical JSON: {e}") from None
        d = _exact_keys(doc, {"format", "canonicalize"}, "an exposure ledger header")
        if d["format"] != _LOG_FORMAT:
            raise _corrupt(p, f"unknown format {d['format']!r}")
        self._check_spec(d["canonicalize"])

    def _load_block(self, p: Path, n: int, raw: bytes) -> None:
        """Replay one block line."""
        if not raw.endswith(b"\n"):
            raise _corrupt(p, f"line {n} is incomplete (an interrupted append)")
        try:
            doc = json.loads(raw)
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise _corrupt(p, f"line {n} is not JSON: {e}") from None
        if not isinstance(doc, dict) or set(doc) != {"events", "head", "prev"}:
            raise _corrupt(p, f"line {n} is not a block of chained events")
        if doc["prev"] != self._head:
            raise _corrupt(p, f"line {n} breaks the hash chain (its prev is not the head so far)")
        events = doc["events"]
        if not isinstance(events, list) or not events:
            raise _corrupt(p, f"line {n} has no events")
        prev, before = self._head, len(self._encs)
        for arr in events:
            try:
                self._apply(_decode_event(arr))
            except RoleError as e:
                raise _corrupt(p, f"line {n}: {e}") from None
        if _block_line(prev, self._encs[before:], self._head) != raw:
            raise _corrupt(
                p, f"line {n} is not in canonical form or its head is not its chain head"
            )

    def save(
        self,
        path: str | os.PathLike[str] | Store,
        *,
        author: str = "arah",
        message: str = "exposure: update",
    ) -> str:
        """Write the new events to ``path`` (a file path or an :class:`~arah.Store`) and
        return the ledger chain head.

        When given a file path, a new file is written atomically (temporary file, fsync,
        rename, directory fsync); an existing file gets only the events it lacks, appended and
        fsynced. Refused (code ``role.conflict``) unless the file's head (read from its tail)
        is the head this ledger last read from or wrote to it, or, for a path it never synced,
        the file does not exist: two writers cannot silently drop each other's records.

        When given a :class:`~arah.Store`, writes only the unpersisted delta entries as an
        ``arah-exposure-v1`` object pointing at the current ``refs/arah/exposure`` tip and
        advances the ref via CAS. On concurrent writer conflict (:class:`StoreConflictError`),
        reloads the concurrent tip, rebases local entries cleanly (preserving monotonicity and
        retraction semantics), and retries CAS cleanly (bounded retries).
        """
        if _is_store(path):
            with self._lock:
                return self._save_store(path, author=author, message=message)
        if not isinstance(path, str | os.PathLike):
            raise RoleError(
                f"ExposureLedger.save expects a file path or Store, got {type(path).__name__}"
            )
        p = _real(path)
        with self._lock:
            if self._held == p:
                return self._write(p)
            with _flock(p):
                return self._write(p)

    def _rebase(self, merged: ExposureLedger, events: Sequence[dict[str, Any]]) -> None:
        """Replay this ledger's unsaved ``events`` on ``merged`` (the store's newer log,
        which already holds what another writer saved), validating each one exactly as a
        load would. An item list or panel the other writer already recorded is not
        recorded twice; a label is re-issued at its new place in the chain, and refused
        (code ``role.exposed``) if the other writer's queries exposed its panel meanwhile.
        A refusal leaves the store untouched (nothing is saved)."""
        for e in events:
            op = e["op"]
            if op == "items" and e["digest"] in merged._sets:
                continue
            if op == "register":
                ref = DatasetRef.from_json(e["ref"])
                if ref.items_digest in merged._sets and not merged._check_new_panel(ref):
                    continue  # the same panel, registered by the other writer
            if op == "label":
                seen = merged._panels.get(e["panel"])
                exp = None if seen is None else merged.exposure(seen[0])
                if exp is not None and exp.exposed_items:
                    listed = ", ".join(exp.decisions[:_MAX_LISTED])
                    raise RoleError(
                        f"panel {exp.panel!r} was exposed by a concurrent writer "
                        f"({exp.exposed_items} of {exp.n} items read by {listed}) after this "
                        f"ledger labelled it {e['label']}; the label cannot be saved and "
                        "nothing was saved",
                        code="role.exposed",
                        hint="reload the ledger from the store and label again",
                    )
                e = {**e, "ledger_digest": merged._head, "queries_total": len(merged._queries)}
            try:
                merged._apply(e)
            except RoleError as err:
                if err.code in {"role.sealed", "role.conflict", "role.exposed"}:
                    raise
                raise RoleError(
                    f"this ledger's unsaved {op} event does not apply on top of the store's "
                    f"newer exposure log: {err}; nothing was saved",
                    code="role.conflict",
                    hint="reload the ledger from the store and record it again",
                ) from None

    def _adopt(self, merged: ExposureLedger) -> None:
        """Take over ``merged``'s history (the store's log plus this ledger's rebased events).
        Provenance, canonicalizer and anchors stay this ledger's own; file and store bases
        are dropped (the event order changed, so any other file or store this ledger synced
        no longer matches it)."""
        self._panels = merged._panels
        self._registered_at = merged._registered_at
        self._first_query = merged._first_query
        self._sets = merged._sets
        self._set_queries = merged._set_queries
        self._queries = merged._queries
        self._query_keys = merged._query_keys
        self._labels = merged._labels
        self._encs = merged._encs
        self._head = merged._head
        self._heads = merged._heads
        self._repairs = merged._repairs
        self._lossy_repairs = merged._lossy_repairs
        self._anchor_events = None if self._anchor is None else self._head_index(self._anchor)
        self._latest_events = None if self._latest is None else self._head_index(self._latest)
        self._bases.clear()
        self._store_bases.clear()

    def _save_store(self, store: Store, *, author: str, message: str) -> str:
        """Append this ledger's unsaved events to ``store`` as one ``arah-exposure-v1``
        batch whose parent is the store's tip, and advance ``refs/arah/exposure`` by CAS.
        When another writer moved the tip, reload the store's log, rebase the unsaved events
        on it (:meth:`_rebase`) and try again, at most :data:`_MAX_STORE_CAS_RETRIES` times."""
        from arah.store.objects import ExposureObject

        author, message = _check_store_reflog_fields(author, message)
        key = store._key
        base = self._store_bases.get(key)
        seen, synced = (None, 0) if base is None else base
        events = [_decode_event(json.loads(enc)) for enc in self._encs[synced:]]
        if base is not None and not events:
            return self._head  # nothing new: no object, no ref update
        # Fast path: the store's tip is still the one this ledger last synced with (or, for
        # a ledger that never synced with this store, the store has no exposure log yet).
        for attempt in range(_MAX_STORE_CAS_RETRIES + 1):
            if attempt:
                time.sleep(0.001 * min(attempt, 10))
            current = store.exposure_head()
            merged: ExposureLedger | None = None
            if current == seen and (base is not None or current is None):
                parent, batch = seen, events
            else:
                if base is None and (
                    self._provenance != "session" or self._bases or self._store_bases
                ):
                    raise StoreConflictError(
                        "this ledger already synced with another store or file and cannot be "
                        "merged into a non-empty store it has no sync base for; saving could "
                        "duplicate events, so nothing was saved",
                        path="refs/arah/exposure",
                        hint="load a fresh ledger from this store and record new events there",
                    )
                merged = type(self)._load_store(
                    store, canonicalize=self._canonicalize, digest=None, latest=None
                )
                parent, merged_n = merged._store_bases[key]
                mine = bytes(self._heads[synced * 32 : (synced + 1) * 32])
                if (
                    base is not None
                    and bytes(merged._heads[synced * 32 : (synced + 1) * 32]) != mine
                ):
                    raise StoreConflictError(
                        f"refs/arah/exposure no longer extends the log this ledger last saw "
                        f"(chain head {mine.hex()}); merging would drop records, so nothing "
                        "was saved",
                        path="refs/arah/exposure",
                        hint="the exposure log was rewound or replaced; run fsck",
                    )
                self._rebase(merged, events)
                batch = [_decode_event(json.loads(enc)) for enc in merged._encs[merged_n:]]
                if not batch and parent is not None:
                    self._adopt(merged)  # the other writer already recorded all of it
                    self._store_bases[key] = (parent, len(self._encs))
                    return self._head
            obj = ExposureObject(parent=parent, entries=batch, canonicalize=self._spec())
            oid = store.put_exposure(obj)
            try:
                store.update_exposure_ref(parent, oid, author=author, message=message)
            except StoreConflictError:
                continue
            if merged is not None:
                self._adopt(merged)
            self._store_bases[key] = (oid, len(self._encs))
            return self._head
        raise StoreConflictError(
            f"refs/arah/exposure kept moving under {_MAX_STORE_CAS_RETRIES} retries; nothing "
            "was saved",
            path="refs/arah/exposure",
            hint="too many concurrent writers; retry, or use ExposureLedger.locked(store)",
        )

    def _write(self, p: Path) -> str:
        base = self._bases.get(p)
        exists = p.exists()
        if base is None and not exists:
            data = self._header
            if self._encs:
                data += _block_line(
                    hashlib.sha256(self._header).hexdigest(), self._encs, self._head
                )
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
            try:
                write_bytes(tmp, data)
                os.replace(tmp, p)
                fsync_dir(p.parent)
            except OSError as e:
                tmp.unlink(missing_ok=True)
                raise _io_error(p, "write", e) from None
        elif base is not None and exists and _tail_head(p) == base[0]:
            new = self._encs[base[1] :]
            if new:
                try:
                    with open(p, "ab") as f:
                        f.write(_block_line(base[0], new, self._head))
                        f.flush()
                        os.fsync(f.fileno())
                except OSError as e:
                    raise _io_error(p, "append to", e) from None
        else:
            raise RoleError(
                f"exposure ledger file {str(p)!r} changed since this ledger read it (or already "
                "exists); saving would drop the other writer's records",
                code="role.conflict",
                path=str(p),
                hint="use ExposureLedger.locked(path) for a load, query and save cycle",
            )
        self._bases[p] = (self._head, len(self._encs))
        return self._head

    @classmethod
    @contextmanager
    def locked(
        cls,
        path: str | os.PathLike[str] | Store,
        *,
        canonicalize: Canonicalizer | Callable[[bytes], bytes] | None = None,
        digest: str | None = None,
        latest: str | None = None,
        author: str = "arah",
        message: str = "exposure: update",
    ) -> Iterator[ExposureLedger]:
        """Hold the single-writer lock on ``path`` (file or :class:`~arah.Store`),
        :meth:`load` it, yield the ledger, and save it when the block exits normally
        (nothing is saved on an exception)."""
        if _is_store(path):
            author, message = _check_store_reflog_fields(author, message)
            with path.locked():
                led = cls._load_store(path, canonicalize=canonicalize, digest=digest, latest=latest)
                yield led
                with led._lock:
                    led._save_store(path, author=author, message=message)
            return
        if not isinstance(path, str | os.PathLike):
            raise RoleError(
                f"ExposureLedger.locked expects a file path or Store, got {type(path).__name__}"
            )
        p = _real(path)
        with _flock(p):
            led = cls._load(p, canonicalize=canonicalize, digest=digest, latest=latest)
            led._held = p
            try:
                yield led
                led._write(p)
            finally:
                led._held = None


# --- degrees-of-freedom ledger -----------------------------------------------------------


class DoFLedger:
    """Counts the free constants of a configuration: typed author choices and fitted values.

    Each author choice counts 1. A fitted value counts its degrees of freedom ``df``: 1 for
    a plain fit, or a fractional effective df such as a ridge fit's ``df(lambda)``. Sums
    are exact (rational arithmetic over the exact float values).

    :meth:`verdict` compares that count with an effective sample size the caller supplies.
    arah does not compute ``n_eff`` here; EVAL.18 will provide it with saturated items (every
    arm near the ceiling) discounted, and that is the hook to plug in.
    """

    def __init__(self) -> None:
        self._choices: list[tuple[str, bool | int | float | str, str]] = []
        self._fitted: list[tuple[str, int | float]] = []
        self._lock = threading.Lock()

    def _claim(self, name: object) -> str:
        n = _check_name(name, "constant name")
        if any(f[0] == n for f in self._fitted) or any(c[0] == n for c in self._choices):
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

    def fitted(self, name: str, df: int | float = 1) -> None:
        """Record a constant (or a group of them) fitted to data, worth ``df`` degrees of
        freedom: an int or a finite float >= 0 (stored exactly; a ridge fit's effective
        df(lambda) is fractional)."""
        if isinstance(df, np.generic):
            df = df.item()
        if type(df) not in (int, float) or not math.isfinite(df) or df < 0:
            raise RoleError(
                f"fitted {name!r} needs df as a finite int or float >= 0, got {df!r}",
                code="role.dof",
            )
        with self._lock:
            self._fitted.append((self._claim(name), df))

    def _exact(self) -> Fraction:
        return len(self._choices) + sum((Fraction(df) for _, df in self._fitted), Fraction(0))

    @property
    def dof(self) -> int | float:
        """Degrees of freedom: author choices plus fitted df (an int when every df is an
        int, otherwise the nearest float to the exact sum)."""
        with self._lock:
            exact = self._exact()
        return exact.numerator if exact.denominator == 1 else float(exact)

    def verdict(self, n_eff: float) -> Literal["determined", "underdetermined"]:
        """``underdetermined`` when there are free constants and :attr:`dof` is at least
        the effective sample size ``n_eff`` (compared exactly): with as many constants as
        samples the fit can interpolate the evidence, which is not determination. ``n_eff``
        is supplied by the caller (see the class docstring)."""
        if (
            isinstance(n_eff, bool)
            or not isinstance(n_eff, int | float)
            or not math.isfinite(n_eff)
            or n_eff < 0
        ):
            raise RoleError(f"n_eff must be a finite number >= 0, got {n_eff!r}", code="role.dof")
        with self._lock:
            dof = self._exact()
        return "underdetermined" if dof > 0 and dof >= Fraction(n_eff) else "determined"

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict (floats are encoded exactly by the canonical codec)."""
        with self._lock:
            return {
                "version": _DOF_VERSION,
                "author_choices": [{"name": n, "value": v, "why": w} for n, v, w in self._choices],
                "fitted": [{"name": n, "df": df} for n, df in self._fitted],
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
        for f in doc["fitted"]:
            f = _exact_keys(f, {"name", "df"}, "a DoF fitted entry")
            led.fitted(f["name"], f["df"])
        return led
