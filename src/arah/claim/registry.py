"""Evidence-gated capability registry and executable assumption revalidation (CLAIM.1).

Enforces the ordered capability ladder:
``not_implemented < prototype < implemented_unvalidated < dev_validated <
independently_validated < competitive < superior``.

Capabilities cannot register at or above ``dev_validated``, cannot promote without strict
evidence receipts (and matching ``config_digest``), automatically decay back to
``implemented_unvalidated`` whenever their config or cited evidence changes, and support
executable :class:`AssumptionSpec` dependencies for minimal smart revalidation planning.
"""

from __future__ import annotations

import enum
import itertools
import math
import numbers
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from arah.errors import ClaimError

__all__ = [
    "DEFAULT_MIN_E_VALUE",
    "AssumptionSpec",
    "CapabilityEntry",
    "CapabilityRegistry",
    "CapabilityRevalidation",
    "CapabilityState",
    "PromotionRecord",
    "RevalidationPlan",
    "plan_revalidation",
]

DEFAULT_MIN_E_VALUE = 20.0
"""Default minimum e-value for ``competitive`` / ``superior`` promotion (``alpha <= 0.05``)."""

_HEX64_RE = re.compile(r"[0-9a-f]{64}")


class CapabilityState(enum.StrEnum):
    """Ordered capability maturity ladder."""

    not_implemented = "not_implemented"
    prototype = "prototype"
    implemented_unvalidated = "implemented_unvalidated"
    dev_validated = "dev_validated"
    independently_validated = "independently_validated"
    competitive = "competitive"
    superior = "superior"

    @property
    def rank(self) -> int:
        """Ordinal position on the capability ladder (0 = not_implemented .. 6 = superior)."""
        return _STATE_RANK[self]


_STATE_RANK: dict[CapabilityState, int] = {
    CapabilityState.not_implemented: 0,
    CapabilityState.prototype: 1,
    CapabilityState.implemented_unvalidated: 2,
    CapabilityState.dev_validated: 3,
    CapabilityState.independently_validated: 4,
    CapabilityState.competitive: 5,
    CapabilityState.superior: 6,
}

_ASSUMPTION_KEYS = frozenset({"name", "kind", "digest", "description", "evidence_digests"})
_PROMOTION_KEYS = frozenset(
    {
        "capability",
        "target_state",
        "config_digest",
        "artifact_digests",
        "control_receipt_digests",
        "benchmark_freeze_digest",
        "benchmark_name",
        "e_value",
    }
)
_ENTRY_KEYS = frozenset(
    {
        "capability",
        "state",
        "config_digest",
        "evidence_digests",
        "benchmark_name",
        "benchmark_freeze_digest",
        "history",
        "decayed_from",
        "assumptions",
        "active_history_start",
    }
)
_REGISTRY_KEYS = frozenset({"min_e_value", "entries"})


def _req_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(f"{what} must be a non-empty str, got {value!r}", code="claim.invalid")
    return value


def _req_hex64(value: object, what: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="claim.invalid",
        )
    return value


def _req_hex64_tuple(value: object, what: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ClaimError(
            f"{what} must be a sequence of 64-hex digests, got {type(value).__name__}",
            code="claim.invalid",
        )
    out: list[str] = []
    for idx, item in enumerate(value):
        out.append(_req_hex64(item, f"{what}[{idx}]"))
    return tuple(out)


def _req_state(value: object, what: str) -> CapabilityState:
    if isinstance(value, CapabilityState):
        return value
    if type(value) is str:
        try:
            return CapabilityState(value)
        except ValueError:
            pass
    raise ClaimError(
        f"{what} must be a valid CapabilityState, got {value!r}",
        code="claim.invalid",
    )


def _req_optional_e_value(value: object, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real >= 0 or None, got {value!r}",
            code="claim.invalid",
        )
    try:
        v = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}", code="claim.overflow"
        ) from None
    if not math.isfinite(v) or v < 0.0:
        raise ClaimError(f"{what} must be finite and >= 0, got {value!r}", code="claim.invalid")
    return v + 0.0


@dataclass(frozen=True)
class AssumptionSpec:
    """An executable assumption dependency attached to a capability entry.

    Examples of ``kind``: ``"activation_digest"``, ``"input_domain_digest"``,
    ``"dtype_hardware_digest"``, ``"exposure_head_digest"``, ``"smoother_kind"``.
    """

    name: str
    kind: str
    digest: str
    description: str = ""
    evidence_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _req_str(self.name, "AssumptionSpec.name")
        _req_str(self.kind, "AssumptionSpec.kind")
        _req_hex64(self.digest, "AssumptionSpec.digest")
        if type(self.description) is not str:
            raise ClaimError("AssumptionSpec.description must be a str", code="claim.invalid")
        ev = _req_hex64_tuple(self.evidence_digests, "AssumptionSpec.evidence_digests")
        object.__setattr__(self, "evidence_digests", ev)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "digest": self.digest,
            "description": self.description,
            "evidence_digests": list(self.evidence_digests),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AssumptionSpec:
        if not isinstance(data, Mapping) or set(data) != _ASSUMPTION_KEYS:
            raise ClaimError(
                f"AssumptionSpec JSON must have exact keys {sorted(_ASSUMPTION_KEYS)}",
                code="claim.invalid",
            )
        raw_ev = data["evidence_digests"]
        if not isinstance(raw_ev, list):
            raise ClaimError(
                "AssumptionSpec.evidence_digests must be a list in JSON",
                code="claim.invalid",
            )
        return cls(
            name=data["name"],
            kind=data["kind"],
            digest=data["digest"],
            description=data["description"],
            evidence_digests=tuple(raw_ev),
        )


@dataclass(frozen=True)
class PromotionRecord:
    """Evidence bundle requesting promotion of a capability to ``target_state``."""

    capability: str
    target_state: CapabilityState
    config_digest: str
    artifact_digests: tuple[str, ...] = ()
    control_receipt_digests: tuple[str, ...] = ()
    benchmark_freeze_digest: str | None = None
    benchmark_name: str | None = None
    e_value: float | None = None

    def __post_init__(self) -> None:
        _req_str(self.capability, "PromotionRecord.capability")
        st = _req_state(self.target_state, "PromotionRecord.target_state")
        _req_hex64(self.config_digest, "PromotionRecord.config_digest")
        arts = _req_hex64_tuple(self.artifact_digests, "PromotionRecord.artifact_digests")
        ctrls = _req_hex64_tuple(
            self.control_receipt_digests, "PromotionRecord.control_receipt_digests"
        )
        if self.benchmark_freeze_digest is not None:
            _req_hex64(self.benchmark_freeze_digest, "PromotionRecord.benchmark_freeze_digest")
        if self.benchmark_name is not None:
            _req_str(self.benchmark_name, "PromotionRecord.benchmark_name")
        ev = _req_optional_e_value(self.e_value, "PromotionRecord.e_value")
        object.__setattr__(self, "target_state", st)
        object.__setattr__(self, "artifact_digests", arts)
        object.__setattr__(self, "control_receipt_digests", ctrls)
        object.__setattr__(self, "e_value", ev)

    def to_json(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "target_state": self.target_state.value,
            "config_digest": self.config_digest,
            "artifact_digests": list(self.artifact_digests),
            "control_receipt_digests": list(self.control_receipt_digests),
            "benchmark_freeze_digest": self.benchmark_freeze_digest,
            "benchmark_name": self.benchmark_name,
            "e_value": self.e_value,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PromotionRecord:
        if not isinstance(data, Mapping) or set(data) != _PROMOTION_KEYS:
            raise ClaimError(
                f"PromotionRecord JSON must have exact keys {sorted(_PROMOTION_KEYS)}",
                code="claim.invalid",
            )
        raw_art = data["artifact_digests"]
        raw_ctrl = data["control_receipt_digests"]
        if not isinstance(raw_art, list) or not isinstance(raw_ctrl, list):
            raise ClaimError(
                "PromotionRecord.artifact_digests and control_receipt_digests "
                "must be lists in JSON",
                code="claim.invalid",
            )
        return cls(
            capability=data["capability"],
            target_state=_req_state(data["target_state"], "PromotionRecord.target_state"),
            config_digest=data["config_digest"],
            artifact_digests=tuple(raw_art),
            control_receipt_digests=tuple(raw_ctrl),
            benchmark_freeze_digest=data["benchmark_freeze_digest"],
            benchmark_name=data["benchmark_name"],
            e_value=data["e_value"],
        )


@dataclass(frozen=True)
class CapabilityEntry:
    """Current evidence-gated state and audit history of one registered capability."""

    capability: str
    state: CapabilityState
    config_digest: str
    evidence_digests: tuple[str, ...] = ()
    benchmark_name: str | None = None
    benchmark_freeze_digest: str | None = None
    history: tuple[PromotionRecord, ...] = ()
    decayed_from: CapabilityState | None = None
    assumptions: tuple[AssumptionSpec, ...] = ()
    active_history_start: int = 0
    loaded_unverified: bool = False

    def __post_init__(self) -> None:
        _req_str(self.capability, "CapabilityEntry.capability")
        st = _req_state(self.state, "CapabilityEntry.state")
        _req_hex64(self.config_digest, "CapabilityEntry.config_digest")
        ev = _req_hex64_tuple(self.evidence_digests, "CapabilityEntry.evidence_digests")
        if self.benchmark_name is not None:
            _req_str(self.benchmark_name, "CapabilityEntry.benchmark_name")
        if self.benchmark_freeze_digest is not None:
            _req_hex64(self.benchmark_freeze_digest, "CapabilityEntry.benchmark_freeze_digest")
        if not isinstance(self.history, tuple) or any(
            not isinstance(r, PromotionRecord) for r in self.history
        ):
            raise ClaimError(
                "CapabilityEntry.history must be a tuple of PromotionRecord",
                code="claim.invalid",
            )
        decayed = (
            None
            if self.decayed_from is None
            else _req_state(self.decayed_from, "CapabilityEntry.decayed_from")
        )
        if not isinstance(self.assumptions, tuple) or any(
            not isinstance(a, AssumptionSpec) for a in self.assumptions
        ):
            raise ClaimError(
                "CapabilityEntry.assumptions must be a tuple of AssumptionSpec",
                code="claim.invalid",
            )
        seen_names: set[str] = set()
        for a in self.assumptions:
            if a.name in seen_names:
                raise ClaimError(
                    f"duplicate assumption name {a.name!r} in CapabilityEntry {self.capability!r}",
                    code="claim.invalid",
                )
            seen_names.add(a.name)
        if (
            isinstance(self.active_history_start, bool)
            or type(self.active_history_start) is not int
            or self.active_history_start < 0
            or self.active_history_start > len(self.history)
        ):
            raise ClaimError(
                f"CapabilityEntry.active_history_start must be an int in "
                f"[0, {len(self.history)}], got {self.active_history_start!r}",
                code="claim.invalid",
            )
        if type(self.loaded_unverified) is not bool:
            raise ClaimError("CapabilityEntry.loaded_unverified must be bool", code="claim.invalid")
        object.__setattr__(self, "state", st)
        object.__setattr__(self, "evidence_digests", ev)
        object.__setattr__(self, "decayed_from", decayed)

    def to_json(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "state": self.state.value,
            "config_digest": self.config_digest,
            "evidence_digests": list(self.evidence_digests),
            "benchmark_name": self.benchmark_name,
            "benchmark_freeze_digest": self.benchmark_freeze_digest,
            "history": [r.to_json() for r in self.history],
            "decayed_from": None if self.decayed_from is None else self.decayed_from.value,
            "assumptions": [a.to_json() for a in self.assumptions],
            "active_history_start": self.active_history_start,
        }

    @classmethod
    def from_json(
        cls, data: Mapping[str, Any], *, loaded_unverified: bool = True
    ) -> CapabilityEntry:
        if not isinstance(data, Mapping) or set(data) != _ENTRY_KEYS:
            raise ClaimError(
                f"CapabilityEntry JSON must have exact keys {sorted(_ENTRY_KEYS)}",
                code="claim.invalid",
            )
        raw_ev = data["evidence_digests"]
        raw_hist = data["history"]
        raw_assump = data["assumptions"]
        if (
            not isinstance(raw_ev, list)
            or not isinstance(raw_hist, list)
            or not isinstance(raw_assump, list)
        ):
            raise ClaimError(
                "CapabilityEntry.evidence_digests, history, and assumptions must be lists in JSON",
                code="claim.invalid",
            )
        state = _req_state(data["state"], "CapabilityEntry.state")
        decayed = (
            None
            if data["decayed_from"] is None
            else _req_state(data["decayed_from"], "CapabilityEntry.decayed_from")
        )
        return cls(
            capability=data["capability"],
            state=state,
            config_digest=data["config_digest"],
            evidence_digests=tuple(raw_ev),
            benchmark_name=data["benchmark_name"],
            benchmark_freeze_digest=data["benchmark_freeze_digest"],
            history=tuple(PromotionRecord.from_json(r) for r in raw_hist),
            decayed_from=decayed,
            assumptions=tuple(AssumptionSpec.from_json(a) for a in raw_assump),
            active_history_start=data["active_history_start"],
            loaded_unverified=loaded_unverified
            and state.rank >= CapabilityState.dev_validated.rank,
        )


@dataclass(frozen=True)
class CapabilityRevalidation:
    """Minimal revalidation breakdown for one capability under a set of changed digests."""

    capability: str
    needs_revalidation: bool
    valid_assumptions: tuple[AssumptionSpec, ...]
    broken_assumptions: tuple[AssumptionSpec, ...]
    reusable_evidence_digests: tuple[str, ...]
    invalidated_evidence_digests: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "needs_revalidation": self.needs_revalidation,
            "valid_assumptions": [a.to_json() for a in self.valid_assumptions],
            "broken_assumptions": [a.to_json() for a in self.broken_assumptions],
            "reusable_evidence_digests": list(self.reusable_evidence_digests),
            "invalidated_evidence_digests": list(self.invalidated_evidence_digests),
        }


@dataclass(frozen=True)
class RevalidationPlan:
    """Operational revalidation plan separating reusable evidence from broken assumptions."""

    changed_digests: tuple[str, ...]
    valid_assumptions: tuple[tuple[str, AssumptionSpec], ...]
    broken_assumptions: tuple[tuple[str, AssumptionSpec], ...]
    capabilities_to_revalidate: tuple[str, ...]
    capabilities_reusable: tuple[str, ...]
    per_capability: Mapping[str, CapabilityRevalidation]

    def to_json(self) -> dict[str, Any]:
        return {
            "changed_digests": list(self.changed_digests),
            "valid_assumptions": [
                {"capability": cap, "assumption": spec.to_json()}
                for cap, spec in self.valid_assumptions
            ],
            "broken_assumptions": [
                {"capability": cap, "assumption": spec.to_json()}
                for cap, spec in self.broken_assumptions
            ],
            "capabilities_to_revalidate": list(self.capabilities_to_revalidate),
            "capabilities_reusable": list(self.capabilities_reusable),
            "per_capability": {k: v.to_json() for k, v in self.per_capability.items()},
        }


def _check_promotion_gate(record: PromotionRecord, *, min_e_value: float) -> None:
    target = record.target_state
    if target.rank < CapabilityState.dev_validated.rank:
        return
    if len(record.artifact_digests) < 1 or len(record.control_receipt_digests) < 1:
        raise ClaimError(
            f"promoting {record.capability!r} to {target.value!r} requires at least one "
            "artifact_digest and one control_receipt_digest",
            code="claim.registry_unverified",
        )
    if (
        target.rank >= CapabilityState.independently_validated.rank
        and record.benchmark_freeze_digest is None
    ):
        raise ClaimError(
            f"promoting {record.capability!r} to {target.value!r} requires benchmark_freeze_digest",
            code="claim.registry_unverified",
        )
    if target.rank >= CapabilityState.competitive.rank:
        if record.benchmark_name is None:
            raise ClaimError(
                f"promoting {record.capability!r} to {target.value!r} requires benchmark_name",
                code="claim.registry_unverified",
            )
        if record.e_value is None or record.e_value < min_e_value:
            raise ClaimError(
                f"promoting {record.capability!r} to {target.value!r} requires "
                f"e_value >= {min_e_value}, got {record.e_value!r}",
                code="claim.registry_unverified",
            )


def _req_min_e_value(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"min_e_value must be a finite number > 1, got {value!r}",
            code="claim.invalid",
        )
    try:
        mv = float(value)
    except OverflowError:
        raise ClaimError(
            f"min_e_value overflows float64, got {value!r}",
            code="claim.overflow",
        ) from None
    if not math.isfinite(mv) or mv <= 1.0:
        raise ClaimError(
            f"min_e_value must be finite and > 1.0, got {value!r}",
            code="claim.invalid",
        )
    return mv


class CapabilityRegistry:
    """Evidence-gated registry tracking capabilities across the maturity ladder."""

    def __init__(self, *, min_e_value: float = DEFAULT_MIN_E_VALUE) -> None:
        self._min_e_value: float = _req_min_e_value(min_e_value)
        self._entries: dict[str, CapabilityEntry] = {}
        self._loaded_unverified: bool = False

    @property
    def min_e_value(self) -> float:
        return self._min_e_value

    @property
    def loaded_unverified(self) -> bool:
        """True if loaded from JSON and not yet re-verified via :meth:`reverify`."""
        return self._loaded_unverified

    @property
    def entries(self) -> Mapping[str, CapabilityEntry]:
        """Read-only view of registered capabilities."""
        return MappingProxyType(dict(self._entries))

    def __contains__(self, capability: object) -> bool:
        return isinstance(capability, str) and capability in self._entries

    def get(self, capability: str) -> CapabilityEntry:
        """Return the :class:`CapabilityEntry` for ``capability`` or raise ``ClaimError``."""
        _req_str(capability, "capability")
        entry = self._entries.get(capability)
        if entry is None:
            raise ClaimError(
                f"unknown capability {capability!r}",
                code="claim.unknown_capability",
            )
        return entry

    def register(
        self,
        capability: str,
        config_digest: str,
        initial_state: CapabilityState = CapabilityState.prototype,
        *,
        assumptions: Sequence[AssumptionSpec] = (),
    ) -> CapabilityEntry:
        """Register a capability below ``dev_validated`` (refuses pre-validated starts)."""
        cap = _req_str(capability, "capability")
        cfg = _req_hex64(config_digest, "config_digest")
        st = _req_state(initial_state, "initial_state")
        if cap in self._entries:
            raise ClaimError(
                f"capability {cap!r} is already registered",
                code="claim.duplicate_capability",
            )
        if st.rank >= CapabilityState.dev_validated.rank:
            raise ClaimError(
                f"cannot register capability {cap!r} at {st.value!r}; "
                "validated states require verified promotion evidence via promote()",
                code="claim.registry_unverified",
            )
        if isinstance(assumptions, str | bytes) or not isinstance(assumptions, Sequence):
            raise ClaimError(
                "assumptions must be a sequence of AssumptionSpec",
                code="claim.invalid",
            )
        spec_list: list[AssumptionSpec] = []
        seen_names: set[str] = set()
        for idx, spec in enumerate(assumptions):
            if not isinstance(spec, AssumptionSpec):
                raise ClaimError(
                    f"assumptions[{idx}] must be an AssumptionSpec, got {type(spec).__name__}",
                    code="claim.invalid",
                )
            if spec.name in seen_names:
                raise ClaimError(
                    f"duplicate assumption name {spec.name!r} for capability {cap!r}",
                    code="claim.invalid",
                )
            seen_names.add(spec.name)
            spec_list.append(spec)
        entry = CapabilityEntry(
            capability=cap,
            state=st,
            config_digest=cfg,
            assumptions=tuple(spec_list),
        )
        self._entries[cap] = entry
        return entry

    def attach_assumption(self, capability: str, assumption: AssumptionSpec) -> CapabilityEntry:
        """Attach or replace a named :class:`AssumptionSpec` on ``capability``.

        Refuses unverified loaded entries and decays validated entries back to
        ``implemented_unvalidated`` when a new assumption is added or an existing assumption's
        digest, kind, or evidence dependencies change.
        """
        entry = self.get(capability)
        if entry.loaded_unverified:
            raise ClaimError(
                f"capability {entry.capability!r} was loaded from JSON and must be re-verified "
                "via reverify() before attaching or updating assumptions",
                code="claim.registry_unverified",
            )
        if not isinstance(assumption, AssumptionSpec):
            raise ClaimError(
                f"assumption must be an AssumptionSpec, got {type(assumption).__name__}",
                code="claim.invalid",
            )
        existing = next((a for a in entry.assumptions if a.name == assumption.name), None)
        changed = (
            existing is None
            or existing.digest != assumption.digest
            or existing.kind != assumption.kind
            or existing.evidence_digests != assumption.evidence_digests
        )
        updated_specs = tuple(
            [a for a in entry.assumptions if a.name != assumption.name] + [assumption]
        )
        if changed and entry.state.rank >= CapabilityState.dev_validated.rank:
            new_state = CapabilityState.implemented_unvalidated
            decayed_from: CapabilityState | None = entry.state
            bench_name: str | None = None
            bench_freeze: str | None = None
            active_start = len(entry.history)
        else:
            new_state = entry.state
            decayed_from = entry.decayed_from
            bench_name = entry.benchmark_name
            bench_freeze = entry.benchmark_freeze_digest
            active_start = entry.active_history_start
        new_entry = CapabilityEntry(
            capability=entry.capability,
            state=new_state,
            config_digest=entry.config_digest,
            evidence_digests=entry.evidence_digests,
            benchmark_name=bench_name,
            benchmark_freeze_digest=bench_freeze,
            history=entry.history,
            decayed_from=decayed_from,
            assumptions=updated_specs,
            active_history_start=active_start,
            loaded_unverified=False,
        )
        self._entries[entry.capability] = new_entry
        return new_entry

    def promote(self, record: PromotionRecord) -> CapabilityEntry:
        """Promote a registered capability if ``record`` satisfies all evidence gates."""
        if not isinstance(record, PromotionRecord):
            raise ClaimError(
                f"record must be a PromotionRecord, got {type(record).__name__}",
                code="claim.invalid",
            )
        entry = self.get(record.capability)
        if entry.loaded_unverified:
            raise ClaimError(
                f"capability {entry.capability!r} was loaded from JSON and must be re-verified "
                "via reverify() before further promotion",
                code="claim.registry_unverified",
            )
        if record.config_digest != entry.config_digest:
            raise ClaimError(
                f"promotion config_digest {record.config_digest!r} does not match registered "
                f"config_digest {entry.config_digest!r} for {entry.capability!r}",
                code="claim.config_mismatch",
            )
        if record.target_state.rank <= entry.state.rank:
            raise ClaimError(
                f"cannot promote {entry.capability!r} from {entry.state.value!r} to "
                f"{record.target_state.value!r}; target state must strictly advance the ladder",
                code="claim.invalid_transition",
            )
        _check_promotion_gate(record, min_e_value=self._min_e_value)

        new_digests: list[str] = list(entry.evidence_digests)
        for dig in (
            *record.artifact_digests,
            *record.control_receipt_digests,
            *(
                (record.benchmark_freeze_digest,)
                if record.benchmark_freeze_digest is not None
                else ()
            ),
        ):
            if dig not in new_digests:
                new_digests.append(dig)

        new_entry = CapabilityEntry(
            capability=entry.capability,
            state=record.target_state,
            config_digest=entry.config_digest,
            evidence_digests=tuple(new_digests),
            benchmark_name=(
                record.benchmark_name if record.benchmark_name is not None else entry.benchmark_name
            ),
            benchmark_freeze_digest=(
                record.benchmark_freeze_digest
                if record.benchmark_freeze_digest is not None
                else entry.benchmark_freeze_digest
            ),
            history=(*entry.history, record),
            decayed_from=None,
            assumptions=entry.assumptions,
            active_history_start=entry.active_history_start,
            loaded_unverified=False,
        )
        self._entries[entry.capability] = new_entry
        return new_entry

    def decay_on_change(
        self,
        capability: str,
        *,
        new_config_digest: str | None = None,
        invalidated_digests: Sequence[str] = (),
    ) -> CapabilityEntry:
        """Decay a validated capability to ``implemented_unvalidated`` on config/evidence change."""
        entry = self.get(capability)
        new_cfg = (
            entry.config_digest
            if new_config_digest is None
            else _req_hex64(new_config_digest, "new_config_digest")
        )
        inv = set(_req_hex64_tuple(invalidated_digests, "invalidated_digests"))

        config_changed = new_cfg != entry.config_digest
        evidence_hit = bool(inv & set(entry.evidence_digests)) or (
            entry.benchmark_freeze_digest is not None and entry.benchmark_freeze_digest in inv
        )
        assumption_hit = any(
            (a.digest in inv) or bool(inv & set(a.evidence_digests)) for a in entry.assumptions
        )

        if not (config_changed or evidence_hit or assumption_hit):
            return entry

        remaining_ev = tuple(d for d in entry.evidence_digests if d not in inv)

        if entry.state.rank >= CapabilityState.dev_validated.rank:
            new_state = CapabilityState.implemented_unvalidated
            decayed_from: CapabilityState | None = entry.state
            bench_freeze: str | None = None
            bench_name: str | None = None
        else:
            new_state = entry.state
            decayed_from = entry.decayed_from
            bench_freeze = (
                None
                if (config_changed or entry.benchmark_freeze_digest in inv)
                else entry.benchmark_freeze_digest
            )
            bench_name = None if bench_freeze is None else entry.benchmark_name

        updated = CapabilityEntry(
            capability=entry.capability,
            state=new_state,
            config_digest=new_cfg,
            evidence_digests=remaining_ev if not config_changed else (),
            benchmark_name=bench_name,
            benchmark_freeze_digest=bench_freeze,
            history=entry.history,
            decayed_from=decayed_from,
            assumptions=entry.assumptions,
            active_history_start=len(entry.history),
            loaded_unverified=False,
        )
        self._entries[entry.capability] = updated
        return updated

    def plan_revalidation(
        self,
        changed_digests: Sequence[str],
        *,
        capability: str | None = None,
    ) -> RevalidationPlan:
        """Partition attached assumptions into reusable vs broken given ``changed_digests``."""
        changed = _req_hex64_tuple(changed_digests, "changed_digests")
        changed_set = set(changed)

        if capability is not None:
            targets = [self.get(capability)]
        else:
            targets = [self._entries[k] for k in sorted(self._entries)]

        valid_pairs: list[tuple[str, AssumptionSpec]] = []
        broken_pairs: list[tuple[str, AssumptionSpec]] = []
        to_revalidate: list[str] = []
        reusable_caps: list[str] = []
        per_cap: dict[str, CapabilityRevalidation] = {}

        for entry in targets:
            valid_specs: list[AssumptionSpec] = []
            broken_specs: list[AssumptionSpec] = []
            reusable_ev: list[str] = []
            invalidated_ev: list[str] = []

            for spec in entry.assumptions:
                if spec.digest in changed_set or bool(set(spec.evidence_digests) & changed_set):
                    broken_specs.append(spec)
                    broken_pairs.append((entry.capability, spec))
                    for d in spec.evidence_digests:
                        if d not in invalidated_ev:
                            invalidated_ev.append(d)
                else:
                    valid_specs.append(spec)
                    valid_pairs.append((entry.capability, spec))
                    for d in spec.evidence_digests:
                        if d not in reusable_ev and d not in changed_set:
                            reusable_ev.append(d)

            # Any evidence digest tied to both a broken and a valid assumption must be invalidated
            inv_set = set(invalidated_ev) | (set(entry.evidence_digests) & changed_set)
            if (
                entry.benchmark_freeze_digest is not None
                and entry.benchmark_freeze_digest in changed_set
            ):
                inv_set.add(entry.benchmark_freeze_digest)
                if entry.benchmark_freeze_digest not in invalidated_ev:
                    invalidated_ev.append(entry.benchmark_freeze_digest)
            reusable_ev = [d for d in reusable_ev if d not in inv_set]
            for d in entry.evidence_digests:
                if d in changed_set and d not in invalidated_ev:
                    invalidated_ev.append(d)
                elif d not in inv_set and d not in reusable_ev:
                    reusable_ev.append(d)

            needs = (
                bool(broken_specs)
                or (entry.config_digest in changed_set)
                or bool(set(entry.evidence_digests) & changed_set)
                or (
                    entry.benchmark_freeze_digest is not None
                    and entry.benchmark_freeze_digest in changed_set
                )
            )
            if needs:
                to_revalidate.append(entry.capability)
            else:
                reusable_caps.append(entry.capability)

            per_cap[entry.capability] = CapabilityRevalidation(
                capability=entry.capability,
                needs_revalidation=needs,
                valid_assumptions=tuple(valid_specs),
                broken_assumptions=tuple(broken_specs),
                reusable_evidence_digests=tuple(reusable_ev),
                invalidated_evidence_digests=tuple(invalidated_ev),
            )

        return RevalidationPlan(
            changed_digests=changed,
            valid_assumptions=tuple(valid_pairs),
            broken_assumptions=tuple(broken_pairs),
            capabilities_to_revalidate=tuple(to_revalidate),
            capabilities_reusable=tuple(reusable_caps),
            per_capability=MappingProxyType(per_cap),
        )

    def reverify(self, *, valid_digests: Collection[str] | None = None) -> bool:
        """Re-verify every entry's state and promotion history after JSON deserialization.

        Raises ``ClaimError(code="claim.registry_unverified")`` if any validated entry lacks
        matching promotion history satisfying every gate (or cites a digest missing from
        ``valid_digests`` when provided). Clears ``loaded_unverified`` on success.
        """
        allowed_digests: set[str] | None = None
        if valid_digests is not None:
            allowed_digests = set(_req_hex64_tuple(list(valid_digests), "valid_digests"))

        verified_entries: dict[str, CapabilityEntry] = {}
        for cap, entry in self._entries.items():
            for rec in entry.history:
                if rec.capability != cap:
                    raise ClaimError(
                        f"history record capability {rec.capability!r} != {cap!r}",
                        code="claim.registry_unverified",
                    )
                _check_promotion_gate(rec, min_e_value=self._min_e_value)

            if entry.state.rank >= CapabilityState.dev_validated.rank:
                if entry.decayed_from is not None:
                    raise ClaimError(
                        f"validated capability {cap!r} cannot have non-None decayed_from "
                        f"({entry.decayed_from.value!r})",
                        code="claim.registry_unverified",
                    )
                current_run = entry.history[entry.active_history_start :]
                if not current_run:
                    raise ClaimError(
                        f"capability {cap!r} claims state {entry.state.value!r} with empty "
                        "active promotion run",
                        code="claim.registry_unverified",
                    )
                last = current_run[-1]
                if last.capability != cap or last.target_state != entry.state:
                    raise ClaimError(
                        f"capability {cap!r} state {entry.state.value!r} does not match "
                        f"latest history target {last.target_state.value!r}",
                        code="claim.registry_unverified",
                    )
                for rec in current_run:
                    if rec.config_digest != entry.config_digest:
                        raise ClaimError(
                            f"capability {cap!r} config_digest does not match active promotion "
                            "record",
                            code="claim.config_mismatch",
                        )
                _check_promotion_gate(last, min_e_value=self._min_e_value)

                for prev_rec, cur_rec in itertools.pairwise(current_run):
                    if cur_rec.target_state.rank <= prev_rec.target_state.rank:
                        raise ClaimError(
                            f"capability {cap!r} promotion history under active run "
                            f"does not strictly advance ({prev_rec.target_state.value!r} -> "
                            f"{cur_rec.target_state.value!r})",
                            code="claim.registry_unverified",
                        )

                expected_bench_name: str | None = None
                expected_bench_freeze: str | None = None
                run_cited: set[str] = set()
                for rec in current_run:
                    if rec.benchmark_name is not None:
                        expected_bench_name = rec.benchmark_name
                    if rec.benchmark_freeze_digest is not None:
                        expected_bench_freeze = rec.benchmark_freeze_digest
                    run_cited.update(rec.artifact_digests)
                    run_cited.update(rec.control_receipt_digests)
                    if rec.benchmark_freeze_digest is not None:
                        run_cited.add(rec.benchmark_freeze_digest)
                if entry.benchmark_name != expected_bench_name:
                    raise ClaimError(
                        f"capability {cap!r} benchmark_name {entry.benchmark_name!r} does not "
                        f"match latest promotion history ({expected_bench_name!r})",
                        code="claim.registry_unverified",
                    )
                if entry.benchmark_freeze_digest != expected_bench_freeze:
                    raise ClaimError(
                        f"capability {cap!r} benchmark_freeze_digest "
                        f"{entry.benchmark_freeze_digest!r} does not match latest promotion "
                        f"history ({expected_bench_freeze!r})",
                        code="claim.registry_unverified",
                    )

                entry_ev_set = set(entry.evidence_digests)
                missing_from_entry = run_cited - entry_ev_set
                if missing_from_entry:
                    raise ClaimError(
                        f"capability {cap!r} evidence_digests missing active promotion digests "
                        f"{sorted(missing_from_entry)}",
                        code="claim.registry_unverified",
                    )
                if allowed_digests is not None:
                    unverified = (run_cited | entry_ev_set) - allowed_digests
                    if unverified:
                        raise ClaimError(
                            f"capability {cap!r} cites unverified digests {sorted(unverified)}",
                            code="claim.registry_unverified",
                        )
            elif entry.decayed_from is not None and entry.active_history_start != len(
                entry.history
            ):
                raise ClaimError(
                    f"decayed capability {cap!r} active_history_start "
                    f"({entry.active_history_start}) must equal len(history) "
                    f"({len(entry.history)})",
                    code="claim.registry_unverified",
                )

            verified_entries[cap] = CapabilityEntry(
                capability=entry.capability,
                state=entry.state,
                config_digest=entry.config_digest,
                evidence_digests=entry.evidence_digests,
                benchmark_name=entry.benchmark_name,
                benchmark_freeze_digest=entry.benchmark_freeze_digest,
                history=entry.history,
                decayed_from=entry.decayed_from,
                assumptions=entry.assumptions,
                active_history_start=entry.active_history_start,
                loaded_unverified=False,
            )

        self._entries = verified_entries
        self._loaded_unverified = False
        return True

    def to_json(self) -> dict[str, Any]:
        """Serialize registry state to canonical-JSON-compatible dict."""
        return {
            "min_e_value": self._min_e_value,
            "entries": {k: self._entries[k].to_json() for k in sorted(self._entries)},
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CapabilityRegistry:
        """Deserialize a snapshot marked ``loaded_unverified=True`` until ``reverify()``."""
        if not isinstance(data, Mapping) or set(data) != _REGISTRY_KEYS:
            raise ClaimError(
                f"CapabilityRegistry JSON must have exact keys {sorted(_REGISTRY_KEYS)}",
                code="claim.invalid",
            )
        reg = cls(min_e_value=data["min_e_value"])
        raw_entries = data["entries"]
        if not isinstance(raw_entries, Mapping):
            raise ClaimError(
                "CapabilityRegistry.entries must be an object in JSON",
                code="claim.invalid",
            )
        for k, v in raw_entries.items():
            entry = CapabilityEntry.from_json(v, loaded_unverified=True)
            if entry.capability != k:
                raise ClaimError(
                    f"CapabilityRegistry entry key {k!r} != entry.capability {entry.capability!r}",
                    code="claim.invalid",
                )
            reg._entries[k] = entry
        reg._loaded_unverified = True
        return reg


def plan_revalidation(
    registry: CapabilityRegistry,
    changed_digests: Sequence[str],
    *,
    capability: str | None = None,
) -> RevalidationPlan:
    """Compute a minimal :class:`RevalidationPlan` for ``registry`` given ``changed_digests``."""
    if not isinstance(registry, CapabilityRegistry):
        raise ClaimError(
            f"registry must be a CapabilityRegistry, got {type(registry).__name__}",
            code="claim.invalid",
        )
    return registry.plan_revalidation(changed_digests, capability=capability)
