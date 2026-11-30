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
  tuning or design). Items are identified by content digest (:func:`item_digest`), so a
  renamed item keeps its exposure, and a panel re-bundled from queried items inherits their
  exposure. A panel with any exposed item is never labelled ``held-out`` or
  ``fresh-to-author``. Donor exposure defaults to ``unknown``, which never yields
  ``held-out``.
* :class:`DoFLedger` counts free constants (author choices and fits) and compares them with
  the effective sample size.

Extension points for EVAL (roadmap items 7, 13 to 23), which are deliberately not built here:

* deflating reported effects by the selection that happened (EVAL.17) reads
  :attr:`ExposureLedger.queries` and :meth:`ExposureLedger.exposure`;
* report-only uses of items and the holdout guard's budget keyed by content hash across
  branches (EVAL.7, EVAL.15) are new query kinds next to :data:`DECISION_KINDS`, plus
  persistence of :meth:`ExposureLedger.to_json` in the store;
* saturation-discounted effective sample size and freezing undetermined constants (EVAL.18)
  feed :meth:`DoFLedger.verdict` its ``n_eff`` and act on its verdict.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, Protocol, get_args

import numpy as np
from torch import nn
from torch.utils.hooks import RemovableHandle

from arah._canonical import canonical_digest
from arah.errors import BudgetError, ForwardBudgetError, RoleError
from arah.recipe.cost import _check_count

__all__ = [
    "DECISION_KINDS",
    "ROLES",
    "DatasetRef",
    "DecisionKind",
    "DoFLedger",
    "DonorExposureLike",
    "ExposureLabel",
    "ExposureLedger",
    "ForwardEvent",
    "ForwardMeter",
    "PanelExposure",
    "Query",
    "Role",
    "check_roles",
    "item_digest",
    "items_digest",
    "with_budget",
]

Role = Literal["calibration", "selection", "evaluation", "holdout"]
ROLES: tuple[Role, ...] = get_args(Role)
"""Dataset roles. Calibration fits constants, selection picks among candidates, evaluation
reports results, and holdout is sealed until the end."""

DecisionKind = Literal["selection", "tuning", "design"]
DECISION_KINDS: tuple[DecisionKind, ...] = get_args(DecisionKind)
"""Kinds of decision whose queries expose items. Every kind exposes items the same way; the
kind is recorded so reports can say what the exposure came from."""

ExposureLabel = Literal["held-out", "fresh-to-author"]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ITEMS_VERSION = "arah-items-v1"
_LEDGER_VERSION = "arah-exposure-ledger-v1"
_DOF_VERSION = "arah-dof-ledger-v1"
_DONOR_EXPOSED = ("unknown", "claimed-none", "claimed-overlap")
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
        self.limit = _check_count(limit, "with_budget(forward=...)")
        self._count = 0
        self._refused = 0
        self._events: list[ForwardEvent] = []
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        """Root forwards that ran."""
        return self._count

    @property
    def refused(self) -> int:
        """Root forwards refused because the budget was spent."""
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
    item keeps its exposure.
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
        for field in ("items_digest", "groups_digest"):
            value = getattr(self, field)
            if field == "groups_digest" and value is None:
                continue
            if not isinstance(value, str) or not _HEX64.fullmatch(value):
                raise RoleError(f"DatasetRef.{field} must be a sha256 hex digest, got {value!r}")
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


def check_roles(*refs: DatasetRef, item_ids: Mapping[str, frozenset[str]]) -> None:
    """Refuse dishonest role overlaps among ``refs``.

    ``item_ids`` maps each ref's name to its item digests (checked against the ref). Raises
    :class:`~arah.errors.RoleError` with code

    * ``role.holdout`` when a holdout shares items with a calibration or selection set;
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
    refused = {
        frozenset({"holdout", "calibration"}): "role.holdout",
        frozenset({"holdout", "selection"}): "role.holdout",
        frozenset({"selection", "evaluation"}): "role.overlap",
        frozenset({"evaluation", "calibration"}): "role.overlap",
    }
    ordered = list(by_name.values())
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            code = refused.get(frozenset({a.role, b.role}))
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
class Query:
    """One query by a decision: the decision id, its kind, the panel queried and the item
    digests it read."""

    decision: str
    kind: DecisionKind
    panel: str
    items: frozenset[str]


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


def _check_date(value: object, what: str) -> str:
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return value  # YYYY-MM-DD strings order like the dates they name
    raise RoleError(f"{what} must be a valid ISO date string YYYY-MM-DD, got {value!r}")


class ExposureLedger:
    """Counts every query of every item by a decision, and labels evaluation panels.

    Register each panel with its item digests (:meth:`register`), record each decision's
    queries (:meth:`query`), then ask for a label (:meth:`label`). Exposure lives on items,
    not panels: a panel registered later inherits the exposure of every item it shares with
    panels queried before. All methods are thread-safe.
    """

    def __init__(self) -> None:
        self._panels: dict[str, tuple[DatasetRef, frozenset[str]]] = {}
        self._queries: list[Query] = []
        self._item_queries: dict[str, int] = {}
        self._lock = threading.RLock()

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
            if seen is not None and seen[0] != ref:
                raise RoleError(
                    f"panel {ref.name!r} is already registered with different items or role",
                    code="role.conflict",
                    hint="give a re-bundled panel a new name; its items keep their exposure",
                )
            self._panels[ref.name] = (ref, items)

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
    ) -> None:
        """Record that ``decision`` read ``n_items`` items of ``ref``.

        ``items`` names the item digests read; without it the decision read the whole
        panel and ``n_items`` must equal ``ref.n``. ``kind`` is ``selection``, ``tuning`` or
        ``design``; all three expose the items equally.
        """
        _check_name(decision, "decision")
        if kind not in DECISION_KINDS:
            raise RoleError(
                f"decision kind must be one of {', '.join(DECISION_KINDS)}, got {kind!r}",
                code="role.kind",
            )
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
            self._queries.append(Query(decision, kind, ref.name, read))
            for item in read:
                self._item_queries[item] = self._item_queries.get(item, 0) + 1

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

    def label(
        self,
        ref: DatasetRef,
        donor_exposure: DonorExposureLike | None = None,
        *,
        earliest_item_date: str | None = None,
    ) -> ExposureLabel:
        """Label an evaluation or holdout panel.

        Refused (:class:`~arah.errors.RoleError`, code ``role.exposed``) when any of its
        items fed an earlier decision: such a panel is neither held out nor fresh. Otherwise
        it is ``held-out`` only when the donor claims no exposure (``claimed-none``) with
        evidence and a training cutoff, and ``earliest_item_date`` is after that cutoff;
        in every other case, including no donor information (``unknown``), it is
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
            if ref.role not in ("evaluation", "holdout"):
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
                hint="report it as a development panel, or evaluate on items no decision has "
                "read (identity is by content digest, so renaming or re-bundling does not help)",
            )
        if (
            exposed == "claimed-none"
            and evidence
            and cutoff is not None
            and earliest_item_date is not None
            and earliest_item_date > cutoff
        ):
            return "held-out"
        return "fresh-to-author"

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict: every panel with its items, and every query."""
        with self._lock:
            panels = [
                {"ref": ref.to_json(), "items": sorted(items)}
                for _, (ref, items) in sorted(self._panels.items())
            ]
            queries = [
                {"decision": q.decision, "kind": q.kind, "panel": q.panel, "items": sorted(q.items)}
                for q in self._queries
            ]
        return {"version": _LEDGER_VERSION, "panels": panels, "queries": queries}

    @classmethod
    def from_json(cls, d: object) -> ExposureLedger:
        """Strict inverse of :meth:`to_json`; every panel and query is re-validated."""
        if not isinstance(d, dict) or set(d) != {"version", "panels", "queries"}:
            raise RoleError("an exposure ledger needs exactly the keys panels, queries, version")
        if d["version"] != _LEDGER_VERSION:
            raise RoleError(f"unknown exposure ledger version {d['version']!r}")
        if not isinstance(d["panels"], list) or not isinstance(d["queries"], list):
            raise RoleError("exposure ledger panels and queries must be lists")
        led = cls()
        for p in d["panels"]:
            if not isinstance(p, dict) or set(p) != {"ref", "items"}:
                raise RoleError(f"a ledger panel needs exactly the keys items, ref, got {p!r}")
            ref = DatasetRef.from_json(p["ref"])
            if ref.name in led._panels:
                raise RoleError(f"panel {ref.name!r} appears twice in the ledger")
            led.register(ref, p["items"])
        for q in d["queries"]:
            if not isinstance(q, dict) or set(q) != {"decision", "kind", "panel", "items"}:
                raise RoleError(
                    f"a ledger query needs exactly the keys decision, items, kind, panel, got {q!r}"
                )
            name = _check_name(q["panel"], "query panel")
            if name not in led._panels or not isinstance(q["items"], list):
                raise RoleError(f"query of unknown panel {name!r} or with malformed items")
            ref = led._panels[name][0]
            led.query(ref, q["decision"], len(q["items"]), kind=q["kind"], items=q["items"])
        return led


# --- degrees-of-freedom ledger -----------------------------------------------------------


class DoFLedger:
    """Counts the free constants of a configuration: typed author choices and fitted values.

    :meth:`verdict` compares that count with the effective sample size of the evidence: more
    free constants than effective samples is ``underdetermined``.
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
        return len(self._choices) + len(self._fitted)

    def verdict(self, n_eff: float) -> Literal["determined", "underdetermined"]:
        """``underdetermined`` when :attr:`dof` exceeds the effective sample size."""
        if (
            isinstance(n_eff, bool)
            or not isinstance(n_eff, int | float)
            or not math.isfinite(n_eff)
            or n_eff < 0
        ):
            raise RoleError(f"n_eff must be a finite number >= 0, got {n_eff!r}", code="role.dof")
        return "underdetermined" if self.dof > n_eff else "determined"

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict (floats are encoded exactly by the canonical codec)."""
        with self._lock:
            return {
                "version": _DOF_VERSION,
                "author_choices": [{"name": n, "value": v, "why": w} for n, v, w in self._choices],
                "fitted": list(self._fitted),
            }
