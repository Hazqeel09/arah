"""Report guard: ledger-bound rendering, unlinked-number & overstatement audits, WSP-12 (CLAIM.2).

Ensures published reports can never hand-copy metric numbers, cite missing or withdrawn
ledger records, cite never-read weights, overstate capability/exposure/verification status,
or omit mandatory WSP-12 disclosures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claim.artifact import ArtifactClaim, _extract_field_path
from arah.claim.registry import CapabilityRegistry, CapabilityState
from arah.claims import Status, _enum
from arah.errors import ArahError, ClaimError

if TYPE_CHECKING:
    from arah.reach import ReachReport

__all__ = [
    "WSP12_REQUIRED_ITEMS",
    "LedgerRecord",
    "RenderedReport",
    "ReportGuard",
    "WSP12AuditResult",
    "wsp12_checklist",
]

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_RECORD_ID_RE = re.compile(r"[A-Za-z0-9_-]+")
_ANY_PLACEHOLDER_RE = re.compile(r"\{\{record:([^}]*)\}\}")
_VALID_PLACEHOLDER_RE = re.compile(r"^([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)$")

# Bare hand-typed metric numbers (floats, percentages, multipliers, scientific notation,
# metric-unit numbers, or explicit numeric comparisons/assignments)
_UNLINKED_NUMBER_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_.-])[+-]?\d+\.\d+(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])"  # floats: 0.873, -0.05
    r"|(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?%"  # percentages: 94.2%, 95%
    r"|(?<![A-Za-z0-9_])\d+(?:\.\d+)?[x\u00d7](?![A-Za-z0-9_])"  # multipliers: 5.2x, 2x
    r"|(?<![A-Za-z0-9_])[+-]?\d+[eE][+-]?\d+(?![A-Za-z0-9_])"  # sci notation: 1e-4
    r"|(?<![A-Za-z0-9_])\d+(?:\.\d+)?\s*(?:percent|pct|bps|ms|GB|MB|KB|FLOPs)\b"  # unit metrics
    r"|(?:=|>=|<=|>|<|±)\s*[+-]?\d+(?![A-Za-z0-9_])"  # explicit comparisons/assignments: = 95, > 20
    r")"
)

_KW_FORMAL_RE = re.compile(r"\bformal(?:ly)?\b", re.IGNORECASE)
_KW_VERIFIED_RE = re.compile(r"\bverified\b", re.IGNORECASE)
_KW_HELD_OUT_RE = re.compile(r"\bheld[- ]out\b", re.IGNORECASE)
_KW_SEALED_HOLDOUT_RE = re.compile(r"\bsealed[- ]holdout\b", re.IGNORECASE)
_KW_COMPETITIVE_RE = re.compile(r"\bcompetitive\b", re.IGNORECASE)
_KW_SUPERIOR_RE = re.compile(r"\bsuperior\b", re.IGNORECASE)

_HELD_OUT_LABELS = frozenset(
    {"held-out", "held_out", "held out", "sealed-holdout", "sealed_holdout", "sealed holdout"}
)
_SEALED_HOLDOUT_LABELS = frozenset({"sealed-holdout", "sealed_holdout", "sealed holdout"})

WSP12_REQUIRED_ITEMS: tuple[str, ...] = (
    "donor_provenance",
    "dataset_tier_isolation",
    "matched_random_controls",
    "inference_only_baseline",
    "mechanical_baseline",
    "compute_budget",
    "training_free_verdict",
    "multiplicity_correction",
)
"""Mandatory WSP-12 disclosure keys checked by :func:`wsp12_checklist`."""

_LEDGER_KEYS = frozenset(
    {
        "record_id",
        "artifact_digest",
        "values",
        "status",
        "exposure_label",
        "capability_state",
        "capability",
        "cited_weights",
    }
)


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


@dataclass(frozen=True)
class LedgerRecord:
    """Immutable ledger entry backing ``{{record:<record_id>.<field_path>}}`` placeholders."""

    record_id: str
    artifact_digest: str
    values: Mapping[str, Any]
    status: Status
    exposure_label: str
    capability_state: CapabilityState | None = None
    capability: str | None = None
    cited_weights: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        rid = _req_str(self.record_id, "LedgerRecord.record_id")
        if _RECORD_ID_RE.fullmatch(rid) is None:
            raise ClaimError(
                f"LedgerRecord.record_id must match [A-Za-z0-9_-]+, got {rid!r}",
                code="claim.invalid",
            )
        _req_hex64(self.artifact_digest, "LedgerRecord.artifact_digest")
        if not isinstance(self.values, Mapping):
            raise ClaimError(
                f"LedgerRecord.values must be a mapping, got {type(self.values).__name__}",
                code="claim.invalid",
            )
        try:
            copied_vals: dict[str, Any] = canonical_loads(canonical_dumps(dict(self.values)))
        except ArahError as exc:
            raise ClaimError(
                f"LedgerRecord.values is not canonical JSON: {exc}",
                code="claim.invalid",
            ) from None
        st: Status = _enum(Status, self.status, "LedgerRecord.status")
        _req_str(self.exposure_label, "LedgerRecord.exposure_label")

        cap_state: CapabilityState | None = None
        if self.capability_state is not None:
            if isinstance(self.capability_state, CapabilityState):
                cap_state = self.capability_state
            elif type(self.capability_state) is str:
                try:
                    cap_state = CapabilityState(self.capability_state)
                except ValueError:
                    raise ClaimError(
                        f"LedgerRecord.capability_state invalid: {self.capability_state!r}",
                        code="claim.invalid",
                    ) from None
            else:
                raise ClaimError(
                    f"LedgerRecord.capability_state invalid: {self.capability_state!r}",
                    code="claim.invalid",
                )
        if self.capability is not None:
            _req_str(self.capability, "LedgerRecord.capability")
        if isinstance(self.cited_weights, str | bytes) or not isinstance(
            self.cited_weights, Sequence
        ):
            raise ClaimError(
                "LedgerRecord.cited_weights must be a sequence of non-empty strings",
                code="claim.invalid",
            )
        weights: list[str] = []
        for idx, w in enumerate(self.cited_weights):
            weights.append(_req_str(w, f"LedgerRecord.cited_weights[{idx}]"))

        object.__setattr__(self, "values", MappingProxyType(copied_vals))
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "capability_state", cap_state)
        object.__setattr__(self, "cited_weights", tuple(weights))

    @classmethod
    def from_artifact_claim(
        cls,
        record_id: str,
        artifact_claim: ArtifactClaim,
        *,
        exposure_label: str,
        capability_state: CapabilityState | None = None,
        capability: str | None = None,
    ) -> LedgerRecord:
        """Build a :class:`LedgerRecord` directly from a verified :class:`ArtifactClaim`."""
        if not isinstance(artifact_claim, ArtifactClaim):
            raise ClaimError(
                f"artifact_claim must be ArtifactClaim, got {type(artifact_claim).__name__}",
                code="claim.invalid",
            )
        # Reconstruct nested dict along artifact_claim.field_path
        parts = artifact_claim.field_path.split(".")
        nested: Any = artifact_claim.observed_value
        for part in reversed(parts):
            nested = {part: nested}
        return cls(
            record_id=record_id,
            artifact_digest=artifact_claim.artifact_digest,
            values=nested,
            status=artifact_claim.claim.status,
            exposure_label=exposure_label,
            capability_state=capability_state,
            capability=capability,
            cited_weights=artifact_claim.cited_weights,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "artifact_digest": self.artifact_digest,
            "values": canonical_loads(canonical_dumps(dict(self.values))),
            "status": self.status.value,
            "exposure_label": self.exposure_label,
            "capability_state": (
                None if self.capability_state is None else self.capability_state.value
            ),
            "capability": self.capability,
            "cited_weights": list(self.cited_weights),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LedgerRecord:
        if not isinstance(data, Mapping) or set(data) != _LEDGER_KEYS:
            raise ClaimError(
                f"LedgerRecord JSON must have exact keys {sorted(_LEDGER_KEYS)}",
                code="claim.invalid",
            )
        st: Status = _enum(Status, data["status"], "LedgerRecord.status")
        if st in (Status.checked, Status.formal):
            st = Status.heuristic
        return cls(
            record_id=data["record_id"],
            artifact_digest=data["artifact_digest"],
            values=data["values"],
            status=st,
            exposure_label=data["exposure_label"],
            capability_state=data["capability_state"],
            capability=data["capability"],
            cited_weights=tuple(data["cited_weights"]),
        )


@dataclass(frozen=True)
class WSP12AuditResult:
    """Result of auditing mandatory WSP-12 reporting disclosures."""

    passed: bool
    present_items: tuple[str, ...]
    missing_items: tuple[str, ...]
    details: Mapping[str, str]

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "present_items": list(self.present_items),
            "missing_items": list(self.missing_items),
            "details": dict(self.details),
        }


def _disclosure_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value is True
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return True
    if isinstance(value, Mapping | Sequence):
        return len(value) > 0
    return False


def wsp12_checklist(metadata: Mapping[str, Any]) -> WSP12AuditResult:
    """Verify mandatory WSP-12 reporting disclosures in ``metadata``.

    Checks donor provenance, dataset/tier isolation, matched random controls, inference-only
    baseline (WSP-12 C8), mechanical baseline (WSP-12 C7), forward/compute budget,
    training-free measurement verdict, and multiplicity correction.
    """
    if not isinstance(metadata, Mapping):
        raise ClaimError(
            f"metadata must be a mapping, got {type(metadata).__name__}",
            code="claim.invalid",
        )
    present: list[str] = []
    missing: list[str] = []
    details: dict[str, str] = {}
    for key in WSP12_REQUIRED_ITEMS:
        if key in metadata and _disclosure_present(metadata[key]):
            present.append(key)
            details[key] = "present"
        else:
            missing.append(key)
            details[key] = "missing"
    return WSP12AuditResult(
        passed=len(missing) == 0,
        present_items=tuple(present),
        missing_items=tuple(missing),
        details=MappingProxyType(details),
    )


@dataclass(frozen=True)
class RenderedReport:
    """Audited report rendered strictly from registered :class:`LedgerRecord` bindings."""

    text: str
    rendered_bindings: Mapping[str, Any]
    cited_record_ids: tuple[str, ...]
    report_digest: str
    wsp12: WSP12AuditResult | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "rendered_bindings": canonical_loads(canonical_dumps(dict(self.rendered_bindings))),
            "cited_record_ids": list(self.cited_record_ids),
            "report_digest": self.report_digest,
            "wsp12": None if self.wsp12 is None else self.wsp12.to_json(),
        }


def _format_bound_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, int | str):
        return str(value)
    return canonical_dumps(value)


class ReportGuard:
    """Renders and audits report templates strictly from registered :class:`LedgerRecord`s."""

    def __init__(
        self,
        records: Sequence[LedgerRecord] = (),
        *,
        registry: CapabilityRegistry | None = None,
        reach_report: ReachReport | None = None,
    ) -> None:
        if isinstance(records, str | bytes) or not isinstance(records, Sequence):
            raise ClaimError(
                "records must be a sequence of LedgerRecord",
                code="claim.invalid",
            )
        if registry is not None and not isinstance(registry, CapabilityRegistry):
            raise ClaimError(
                f"registry must be CapabilityRegistry or None, got {type(registry).__name__}",
                code="claim.invalid",
            )
        if reach_report is not None:
            from arah.reach import ReachReport

            if not isinstance(reach_report, ReachReport):
                raise ClaimError(
                    f"reach_report must be ReachReport or None, got {type(reach_report).__name__}",
                    code="claim.invalid",
                )
        self._records: dict[str, LedgerRecord] = {}
        self._registry = registry
        self._reach_report = reach_report
        for rec in records:
            self.add_record(rec)

    def add_record(self, record: LedgerRecord) -> None:
        """Register one :class:`LedgerRecord` (refuses duplicate ``record_id``)."""
        if not isinstance(record, LedgerRecord):
            raise ClaimError(
                f"record must be a LedgerRecord, got {type(record).__name__}",
                code="claim.invalid",
            )
        if record.record_id in self._records:
            raise ClaimError(
                f"duplicate LedgerRecord record_id {record.record_id!r}",
                code="claim.duplicate_record",
            )
        self._records[record.record_id] = record

    @property
    def records(self) -> Mapping[str, LedgerRecord]:
        return MappingProxyType(dict(self._records))

    def _resolve_placeholder(
        self,
        raw_expr: str,
        bindings: dict[str, Any],
        cited_order: list[str],
    ) -> str:
        m = _VALID_PLACEHOLDER_RE.fullmatch(raw_expr)
        if m is None:
            raise ClaimError(
                f"malformed record placeholder '{{{{record:{raw_expr}}}}}'",
                code="claim.report_missing_record",
            )
        record_id, field_path = m.group(1), m.group(2)
        rec = self._records.get(record_id)
        if rec is None:
            raise ClaimError(
                f"unknown record_id {record_id!r} in placeholder '{{{{record:{raw_expr}}}}}'",
                code="claim.report_missing_record",
            )
        if rec.status is Status.withdrawn:
            raise ClaimError(
                f"cannot cite withdrawn record {record_id!r} in report",
                code="claim.report_overstated",
            )
        if self._reach_report is not None:
            never_read = set(self._reach_report.never_read)
            for w in rec.cited_weights:
                if w in never_read:
                    raise ClaimError(
                        f"record {record_id!r} cites unreached weight {w!r}",
                        code="claim.unreached",
                        path=w,
                    )
        try:
            val = _extract_field_path(rec.values, field_path)
        except ClaimError as exc:
            raise ClaimError(
                f"record {record_id!r} missing field {field_path!r}: {exc}",
                code="claim.report_missing_record",
                path=f"{record_id}.{field_path}",
            ) from None
        if isinstance(val, float) and not math.isfinite(val):
            raise ClaimError(
                f"record {record_id!r} field {field_path!r} is non-finite ({val!r})",
                code="claim.nonfinite",
                path=f"{record_id}.{field_path}",
            )
        binding_key = f"{record_id}.{field_path}"
        bindings[binding_key] = val
        if record_id not in cited_order:
            cited_order.append(record_id)
        return _format_bound_value(val)

    def _audit_unlinked_numbers(self, text: str, *, where: str) -> None:
        stripped = _ANY_PLACEHOLDER_RE.sub(" __BOUND__ ", text)
        match = _UNLINKED_NUMBER_RE.search(stripped)
        if match is not None:
            raise ClaimError(
                f"unlinked hand-typed numeric literal {match.group(0)!r} found in {where}; "
                "all reported metrics must be bound via {{record:<id>.<field>}}",
                code="claim.report_unlinked",
            )

    def _effective_capability_state(self, rec: LedgerRecord) -> CapabilityState | None:
        """Return live verified capability state for ``rec``, respecting registry decay."""
        rec_state = rec.capability_state
        if self._registry is None:
            return rec_state
        if rec.capability is not None:
            if rec.capability not in self._registry:
                return None
            entry = self._registry.get(rec.capability)
            if entry.loaded_unverified or entry.decayed_from is not None:
                return CapabilityState.implemented_unvalidated
            if rec_state is None:
                return entry.state
            return entry.state if entry.state.rank <= rec_state.rank else rec_state
        # No explicit capability name on record: consult registry as global gate
        if self._registry.loaded_unverified:
            return None
        verified_states = [
            e.state
            for e in self._registry.entries.values()
            if not e.loaded_unverified and e.decayed_from is None
        ]
        if not verified_states:
            return None
        best = max(verified_states, key=lambda s: s.rank)
        if rec_state is None:
            return best
        return best if best.rank <= rec_state.rank else rec_state

    def _audit_overstatement(self, full_prose: str, cited_records: Sequence[LedgerRecord]) -> None:
        if _KW_FORMAL_RE.search(full_prose) and (
            not cited_records or any(r.status is not Status.formal for r in cited_records)
        ):
            raise ClaimError(
                "report claims 'formal' but cited records are not all Status.formal",
                code="claim.report_overstated",
            )

        if _KW_VERIFIED_RE.search(full_prose) and (
            not cited_records
            or any(r.status not in (Status.checked, Status.formal) for r in cited_records)
        ):
            raise ClaimError(
                "report claims 'verified' but cited records include unverified statuses",
                code="claim.report_overstated",
            )

        if _KW_SEALED_HOLDOUT_RE.search(full_prose) and (
            not cited_records
            or any(
                r.exposure_label.strip().lower() not in _SEALED_HOLDOUT_LABELS
                for r in cited_records
            )
        ):
            raise ClaimError(
                "report claims 'sealed holdout' without sealed-holdout exposure evidence",
                code="claim.report_overstated",
            )

        if _KW_HELD_OUT_RE.search(full_prose) and (
            not cited_records
            or any(r.exposure_label.strip().lower() not in _HELD_OUT_LABELS for r in cited_records)
        ):
            raise ClaimError(
                "report claims 'held-out' but cited records have non-held-out exposure labels",
                code="claim.report_overstated",
            )

        if _KW_SUPERIOR_RE.search(full_prose):
            self._check_capability_claim("superior", CapabilityState.superior, cited_records)

        if _KW_COMPETITIVE_RE.search(full_prose):
            self._check_capability_claim("competitive", CapabilityState.competitive, cited_records)

    def _check_capability_claim(
        self,
        keyword: str,
        required: CapabilityState,
        cited_records: Sequence[LedgerRecord],
    ) -> None:
        if cited_records:
            states = [self._effective_capability_state(r) for r in cited_records]
            if any(s is None or s.rank < required.rank for s in states):
                raise ClaimError(
                    f"report claims {keyword!r} but effective capability state is below "
                    f"{required.value!r} (or decayed/unverified)",
                    code="claim.report_overstated",
                )
            return
        # No cited records: check registry if present, else refuse
        if self._registry is None or self._registry.loaded_unverified:
            raise ClaimError(
                f"report claims {keyword!r} with no verified capability evidence",
                code="claim.report_overstated",
            )
        verified_states = [
            e.state
            for e in self._registry.entries.values()
            if not e.loaded_unverified and e.decayed_from is None
        ]
        if not verified_states or max(s.rank for s in verified_states) < required.rank:
            raise ClaimError(
                f"report claims {keyword!r} but no verified registry capability reaches "
                f"{required.value!r}",
                code="claim.report_overstated",
            )

    def render(
        self,
        template: str,
        *,
        declared_claims: Sequence[str] = (),
        require_wsp12: bool = False,
        wsp12_metadata: Mapping[str, Any] | None = None,
    ) -> RenderedReport:
        """Render ``template`` from bound ledger records and run all report-guard audits."""
        if type(template) is not str:
            raise ClaimError(
                f"template must be a str, got {type(template).__name__}",
                code="claim.invalid",
            )
        if isinstance(declared_claims, str | bytes) or not isinstance(declared_claims, Sequence):
            raise ClaimError(
                "declared_claims must be a sequence of strings",
                code="claim.invalid",
            )
        for idx, line in enumerate(declared_claims):
            if type(line) is not str:
                raise ClaimError(
                    f"declared_claims[{idx}] must be a str, got {type(line).__name__}",
                    code="claim.invalid",
                )
        if type(require_wsp12) is not bool:
            raise ClaimError("require_wsp12 must be a bool", code="claim.invalid")

        # 1. Unlinked-number audit BEFORE substitution (placeholders are stripped safely)
        self._audit_unlinked_numbers(template, where="template")
        for idx, claim_line in enumerate(declared_claims):
            self._audit_unlinked_numbers(claim_line, where=f"declared_claims[{idx}]")

        # 2. Resolve every {{record:<id>.<field_path>}} placeholder strictly
        bindings: dict[str, Any] = {}
        cited_order: list[str] = []

        def _sub(match: re.Match[str]) -> str:
            return self._resolve_placeholder(match.group(1), bindings, cited_order)

        rendered_text = _ANY_PLACEHOLDER_RE.sub(_sub, template)
        rendered_claims = [_ANY_PLACEHOLDER_RE.sub(_sub, line) for line in declared_claims]

        # 3. Overstatement audit against cited records & registry
        cited_records = [self._records[rid] for rid in cited_order]
        combined_prose = "\n".join(
            [
                _ANY_PLACEHOLDER_RE.sub(" ", template),
                *(_ANY_PLACEHOLDER_RE.sub(" ", line) for line in declared_claims),
            ]
        )
        self._audit_overstatement(combined_prose, cited_records)

        # 4. WSP-12 disclosure checklist audit
        audit: WSP12AuditResult | None = None
        if wsp12_metadata is not None:
            audit = wsp12_checklist(wsp12_metadata)
        if require_wsp12:
            if audit is None:
                raise ClaimError(
                    "WSP-12 metadata is required when require_wsp12=True",
                    code="claim.report_wsp12",
                )
            if not audit.passed:
                raise ClaimError(
                    f"WSP-12 disclosure checklist failed; missing: {list(audit.missing_items)}",
                    code="claim.report_wsp12",
                )

        report_digest = canonical_digest(
            {
                "text": rendered_text,
                "declared_claims": rendered_claims,
                "rendered_bindings": bindings,
                "cited_record_ids": cited_order,
                "wsp12": None if audit is None else audit.to_json(),
            }
        )
        return RenderedReport(
            text=rendered_text,
            rendered_bindings=MappingProxyType(bindings),
            cited_record_ids=tuple(cited_order),
            report_digest=report_digest,
            wsp12=audit,
        )
