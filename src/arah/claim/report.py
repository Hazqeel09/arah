"""Report guard: ledger-bound rendering, unlinked-number & overstatement audits, WSP-12 (CLAIM.2).

Ensures published reports can never hand-copy metric numbers, cite missing or withdrawn
ledger records, cite never-read weights, overstate capability/exposure/verification status,
or omit mandatory WSP-12 disclosures.
"""

from __future__ import annotations

import contextvars
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claim.artifact import (
    ArtifactClaim,
    _assert_finite_json_value,
    _expanded_never_read,
    _extract_field_path,
    _freeze_json_value,
    _thaw_json_value,
    _validate_aliases,
)
from arah.claim.registry import CapabilityRegistry, CapabilityState
from arah.claims import Claim, Status, _enum
from arah.errors import ArahError, ClaimError

if TYPE_CHECKING:
    from arah.claim.two_layer import TwoLayerClaim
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
_LITERAL_ESCAPE_RE = re.compile(r"\{\{literal:([^}]*)\}\}")
_INLINE_CODE_RE = re.compile(r"(?:``[^`\n]+``|`[^`\n]+`)")
_VALID_PLACEHOLDER_RE = re.compile(r"^([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)$")
_LEDGER_VERIFIED_TOKEN = object()
_ALLOW_LEDGER_VERIFIED: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_ledger_allow_verified", default=None
)

_IDENT_UNIT_LOOKAHEAD = (
    r"(?![.\-]\d"
    r"|\s*%"
    r"|\s*(?:s|sec|ms|us|[\u03bc\u00b5]s|ns|gb|gib|mb|mib|kb|kib|tb|[kmgtpe]?flops|"
    r"db|pp|pct|percent|bps|[kmgt]?hz|x|\u00d7)(?![A-Za-z0-9_])"
    r"|/\d|[eE][+\-\u2212]?\d)"
)
_BENIGN_IDENTIFIER_RE = re.compile(
    r"(?:"
    r"\b(?:v|version[\s\-]+)\d+(?:[.\-]\d+)*(?:(?:a|b|rc|dev|post)\d*)?"
    + _IDENT_UNIT_LOOKAHEAD
    + r"\b"
    r"|\b(?:model|arm|stage|wave|tier|phase|section|table|figure|fig\.?|step|layer|"
    r"block|head|epoch|task|split|fold|seed)"
    r"[\s\-]+(?:0(?![.\d])|[1-9]\d*(?:\.\d+)*)" + _IDENT_UNIT_LOOKAHEAD + r"\b"
    r")",
    re.IGNORECASE,
)

# Bare hand-typed metric numbers (floats including leading/trailing dot, percentages,
# multipliers, scientific notation, fractions, metric-unit numbers, or explicit numeric
# comparisons/assignments with ASCII or Unicode operators/minus)
_UNLINKED_NUMBER_RE = re.compile(
    r"(?:"
    # floats (standard, leading-dot .942, trailing-dot 95., optional exponent)
    r"(?<![A-Za-z0-9_.])[+\-\u2212]?(?:\d+\.\d*|\.\d+)(?:[eE][+\-\u2212]?\d+)?(?![A-Za-z0-9_])"
    # percentages: 94.2%, 95%, .5%, 95.%, 95 %, 95\u2009%
    r"|(?<![A-Za-z0-9_.])[+\-\u2212]?(?:\d+(?:\.\d*)?|\.\d+)\s*%"
    # numeric values with common units/multipliers: 0.42s, 3.2GiB, 0.05dB, 12.3pp, 5.2x,
    # 3.5GHz, 42.5TFLOPS, 15μs/µs
    r"|(?<![A-Za-z0-9_.])[+\-\u2212]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-\u2212]?\d+)?"
    r"\s*(?:s|sec|ms|us|[\u03bc\u00b5]s|ns|gb|gib|mb|mib|kb|kib|tb|[kmgtpe]?flops|db|pp|pct|percent|bps|[kmgt]?hz|x|\u00d7)"
    r"(?![A-Za-z0-9_])"
    # scientific notation on integers: 1e-4, 2e-5 (with ASCII or Unicode minus)
    r"|(?<![A-Za-z0-9_.])[+\-\u2212]?\d+[eE][+\-\u2212]?\d+(?![A-Za-z0-9_])"
    # fractions: 9/10, 95/100
    r"|(?<![A-Za-z0-9_.])[+\-\u2212]?\d+/\d+(?![A-Za-z0-9_])"
    # explicit comparisons/assignments: = 95, : 95, ≤ 5, ≥ 90, ≈ 3, ± 2
    r"|(?:=|>=|<=|>|<|\u00b1|\u2264|\u2265|\u2248|:)\s*[+\-\u2212]?(?:\d+(?:\.\d*)?|\.\d+)(?![A-Za-z0-9_])"
    r")",
    re.IGNORECASE,
)

_KW_FORMAL_RE = re.compile(r"\b(?:formal(?:ly)?|prov(?:ed|en|es))\b", re.IGNORECASE)
_KW_VERIFIED_RE = re.compile(r"\bverified\b", re.IGNORECASE)
_KW_HELD_OUT_RE = re.compile(r"\b(?:held|hold)[\s_\-\u2010-\u2015]*out\b", re.IGNORECASE)
_KW_SEALED_HOLDOUT_RE = re.compile(
    r"\bsealed[\s_\-\u2010-\u2015]*(?:hold|held)[\s_\-\u2010-\u2015]*out\b",
    re.IGNORECASE,
)
_KW_INDEPENDENTLY_VALIDATED_RE = re.compile(
    r"\bindependently[\s_\-\u2010-\u2015]+validated\b",
    re.IGNORECASE,
)
_KW_COMPETITIVE_RE = re.compile(r"\bcompetitive(?:ness)?\b", re.IGNORECASE)
_KW_SUPERIOR_RE = re.compile(r"\bsuperior(?:ity)?\b", re.IGNORECASE)

_EXPOSURE_SEP_RE = re.compile(r"[\s_\-\u2010-\u2015]+")
_HELD_OUT_LABELS = frozenset({"held-out", "sealed-holdout", "sealed-held-out", "one-shot-sealed"})
_SEALED_HOLDOUT_LABELS = frozenset({"sealed-holdout", "sealed-held-out", "one-shot-sealed"})
_STRONG_EXPOSURE_LABELS = frozenset(
    {
        "held-out",
        "fresh-to-author",
        "one-shot-sealed",
        "sealed-holdout",
        "sealed-held-out",
    }
)


def _normalize_exposure_label(label: str) -> str:
    return _EXPOSURE_SEP_RE.sub("-", label.strip().lower())


def _exposure_tier_rank(normalized_label: str) -> int:
    if normalized_label in _SEALED_HOLDOUT_LABELS:
        return 3
    if normalized_label == "held-out":
        return 2
    if normalized_label == "fresh-to-author":
        return 1
    return 0


def _verify_exposure_receipt(exposure_label: str, exposure_receipt: Any) -> bool:
    """Verify whether ``exposure_receipt`` (e.g. :class:`~arah.eval.tiers.HoldoutDecision`,
    :class:`~arah.eval.tiers.HoldoutReceipt`, :class:`~arah.meter.RoleLabel`,
    :class:`~arah.meter.ExposureLedger`, or :class:`~arah.eval.panels.PanelSummary`) substantiates
    ``exposure_label``.

    Without an ``exposure_receipt``, strong sealed/fresh tiers (``held-out``, ``fresh-to-author``,
    ``one-shot-sealed``, ``sealed-holdout``) ALWAYS return ``False`` so self-declared strings are
    never mistaken for ledger-verified exposure.
    """
    norm_label = _normalize_exposure_label(exposure_label)
    req_rank = _exposure_tier_rank(norm_label)
    if exposure_receipt is None:
        return False

    from arah.eval.panels import PanelSummary
    from arah.eval.tiers import HoldoutDecision, HoldoutReceipt
    from arah.meter import ExposureLedger, RoleLabel

    if isinstance(exposure_receipt, HoldoutReceipt):
        if exposure_receipt.audit_mode:
            return False
        exposure_receipt = exposure_receipt.decision

    if isinstance(exposure_receipt, HoldoutDecision):
        rcpt_norm = _normalize_exposure_label(exposure_receipt.exposure_label)
        if rcpt_norm in _HELD_OUT_LABELS:
            rcpt_rank = 3
        elif rcpt_norm == "fresh-to-author":
            rcpt_rank = 1
        else:
            rcpt_rank = 0
        return rcpt_rank > 0 and rcpt_rank >= req_rank

    if isinstance(exposure_receipt, RoleLabel):
        if (
            exposure_receipt.retracted
            or exposure_receipt.exposed_items > 0
            or exposure_receipt.provenance != "loaded"
        ):
            return False
        if exposure_receipt.label == "held-out" and exposure_receipt.anchored:
            rcpt_rank = 3 if exposure_receipt.role == "holdout" else 2
        elif exposure_receipt.label == "fresh-to-author":
            rcpt_rank = 1
        else:
            rcpt_rank = 0
        return rcpt_rank > 0 and rcpt_rank >= req_rank

    if isinstance(exposure_receipt, ExposureLedger):
        if exposure_receipt.provenance != "loaded":
            return False
        max_rank = 0
        for lab in exposure_receipt.labels():
            if lab.retracted or lab.exposed_items > 0:
                continue
            if lab.label == "held-out" and lab.anchored:
                max_rank = max(max_rank, 3 if lab.role == "holdout" else 2)
            elif lab.label == "fresh-to-author":
                max_rank = max(max_rank, 1)
        if max_rank == 0:
            # Loaded ledger with at least one unexposed registered eval/holdout panel
            with exposure_receipt._lock:
                for ref, _items in exposure_receipt._panels.values():
                    if (
                        ref.role in ("evaluation", "holdout")
                        and exposure_receipt.exposure(ref).exposed_items == 0
                    ):
                        max_rank = 1
                        break
        return max_rank > 0 and max_rank >= req_rank

    if isinstance(exposure_receipt, PanelSummary):
        if not exposure_receipt.exposure_allows_generalization:
            return False
        sum_norm = _normalize_exposure_label(exposure_receipt.exposure_label)
        rcpt_rank = _exposure_tier_rank(sum_norm)
        return rcpt_rank > 0 and rcpt_rank >= req_rank

    raise ClaimError(
        f"unsupported exposure_receipt type {type(exposure_receipt).__name__}",
        code="claim.invalid",
        hint="pass a HoldoutDecision, HoldoutReceipt, RoleLabel, ExposureLedger, or PanelSummary",
    )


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


def _coerce_cap_state(value: object, what: str) -> CapabilityState | None:
    if value is None:
        return None
    if isinstance(value, CapabilityState):
        return value
    if type(value) is str:
        try:
            return CapabilityState(value)
        except ValueError:
            pass
    raise ClaimError(f"{what} invalid: {value!r}", code="claim.invalid")


def _resolve_verified_capability_state(
    capability: str | None,
    capability_state: CapabilityState | str | None,
    registry: CapabilityRegistry | None,
) -> CapabilityState | None:
    cap_state = _coerce_cap_state(capability_state, "LedgerRecord.capability_state")
    if registry is not None and not isinstance(registry, CapabilityRegistry):
        raise ClaimError(
            f"registry must be CapabilityRegistry or None, got {type(registry).__name__}",
            code="claim.invalid",
        )
    if cap_state is not None and cap_state.rank >= CapabilityState.dev_validated.rank:
        if registry is None or capability is None:
            raise ClaimError(
                f"validated capability_state {cap_state.value!r} requires a verified "
                "CapabilityRegistry and registered capability name",
                code="claim.registry_unverified",
            )
        if registry.loaded_unverified:
            raise ClaimError(
                "registry was loaded from JSON and must be re-verified via reverify()",
                code="claim.registry_unverified",
            )
        entry = registry.get(capability)
        if entry.loaded_unverified or entry.decayed_from is not None:
            raise ClaimError(
                f"capability {capability!r} is unverified or decayed in registry",
                code="claim.registry_unverified",
            )
        if entry.state.rank < cap_state.rank:
            raise ClaimError(
                f"requested capability_state {cap_state.value!r} exceeds verified registry "
                f"state {entry.state.value!r} for {capability!r}",
                code="claim.registry_unverified",
            )
        return cap_state
    if cap_state is None and registry is not None and capability is not None:
        if registry.loaded_unverified:
            raise ClaimError(
                "registry was loaded from JSON and must be re-verified via reverify()",
                code="claim.registry_unverified",
            )
        entry = registry.get(capability)
        if entry.loaded_unverified or entry.decayed_from is not None:
            return CapabilityState.implemented_unvalidated
        return entry.state
    return cap_state


@dataclass(frozen=True)
class LedgerRecord:
    """Immutable ledger entry backing ``{{record:<record_id>.<field_path>}}`` placeholders.

    Direct construction (and :func:`dataclasses.replace`) cannot mint ``Status.checked`` /
    ``Status.formal`` or validated ``capability_state >= dev_validated``; use
    :meth:`from_artifact_claim` or :meth:`from_verified_claim` backed by verified claims and
    a verified :class:`~arah.claim.registry.CapabilityRegistry`.
    """

    record_id: str
    artifact_digest: str
    values: Mapping[str, Any]
    status: Status
    exposure_label: str
    capability_state: CapabilityState | None = None
    capability: str | None = None
    cited_weights: tuple[str, ...] = ()
    exposure_verified: bool = False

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
        thawed_vals = _thaw_json_value(self.values)
        _assert_finite_json_value(thawed_vals, "values")
        try:
            copied_vals: dict[str, Any] = canonical_loads(canonical_dumps(thawed_vals))
        except ArahError as exc:
            raise ClaimError(
                f"LedgerRecord.values is not canonical JSON: {exc}",
                code="claim.invalid",
            ) from None
        st: Status = _enum(Status, self.status, "LedgerRecord.status")
        if (
            st in (Status.checked, Status.formal)
            and _ALLOW_LEDGER_VERIFIED.get() is not _LEDGER_VERIFIED_TOKEN
        ):
            raise ClaimError(
                f"LedgerRecord cannot be constructed directly with status {st.value!r}; "
                "use LedgerRecord.from_artifact_claim() or LedgerRecord.from_verified_claim()",
                code="claim.unverified_record",
            )
        _req_str(self.exposure_label, "LedgerRecord.exposure_label")

        cap_state = _coerce_cap_state(self.capability_state, "LedgerRecord.capability_state")
        if (
            cap_state is not None
            and cap_state.rank >= CapabilityState.dev_validated.rank
            and _ALLOW_LEDGER_VERIFIED.get() is not _LEDGER_VERIFIED_TOKEN
        ):
            raise ClaimError(
                f"LedgerRecord cannot be constructed directly with capability_state "
                f"{cap_state.value!r}; verify via CapabilityRegistry in "
                "LedgerRecord.from_artifact_claim() or LedgerRecord.from_verified_claim()",
                code="claim.registry_unverified",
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

        if type(self.exposure_verified) is not bool:
            raise ClaimError(
                f"LedgerRecord.exposure_verified must be a bool, got "
                f"{type(self.exposure_verified).__name__}",
                code="claim.invalid",
            )
        if self.exposure_verified and _ALLOW_LEDGER_VERIFIED.get() is not _LEDGER_VERIFIED_TOKEN:
            raise ClaimError(
                "LedgerRecord cannot be constructed directly with exposure_verified=True; "
                "pass an exposure_receipt to LedgerRecord.from_artifact_claim() or "
                "LedgerRecord.from_verified_claim()",
                code="claim.unverified_record",
            )
        object.__setattr__(self, "values", _freeze_json_value(copied_vals))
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
        exposure_receipt: Any = None,
        capability_state: CapabilityState | None = None,
        capability: str | None = None,
        registry: CapabilityRegistry | None = None,
    ) -> LedgerRecord:
        """Build a :class:`LedgerRecord` directly from a verified :class:`ArtifactClaim`."""
        if not isinstance(artifact_claim, ArtifactClaim):
            raise ClaimError(
                f"artifact_claim must be ArtifactClaim, got {type(artifact_claim).__name__}",
                code="claim.invalid",
            )
        _req_str(exposure_label, "exposure_label")
        exp_verified = _verify_exposure_receipt(exposure_label, exposure_receipt)
        resolved_cap_state = _resolve_verified_capability_state(
            capability, capability_state, registry
        )
        # Reconstruct nested dict along artifact_claim.field_path
        parts = artifact_claim.field_path.split(".")
        nested: Any = artifact_claim.observed_value
        for part in reversed(parts):
            nested = {part: nested}
        reset = _ALLOW_LEDGER_VERIFIED.set(_LEDGER_VERIFIED_TOKEN)
        try:
            return cls(
                record_id=record_id,
                artifact_digest=artifact_claim.artifact_digest,
                values=nested,
                status=artifact_claim.claim.status,
                exposure_label=exposure_label,
                capability_state=resolved_cap_state,
                capability=capability,
                cited_weights=artifact_claim.cited_weights,
                exposure_verified=exp_verified,
            )
        finally:
            _ALLOW_LEDGER_VERIFIED.reset(reset)

    @classmethod
    def from_verified_claim(
        cls,
        record_id: str,
        claim: Claim | TwoLayerClaim,
        *,
        values: Mapping[str, Any],
        exposure_label: str,
        exposure_receipt: Any = None,
        artifact_digest: str | None = None,
        capability: str | None = None,
        capability_state: CapabilityState | None = None,
        registry: CapabilityRegistry | None = None,
        cited_weights: Sequence[str] = (),
    ) -> LedgerRecord:
        """Build a :class:`LedgerRecord` from a verified ``Claim`` or ``TwoLayerClaim``."""
        if isinstance(claim, Claim):
            derived_status = claim.status
            if artifact_digest is None:
                raise ClaimError(
                    "artifact_digest is required when building LedgerRecord from Claim",
                    code="claim.invalid",
                )
            digest = artifact_digest
        else:
            from arah.claim.two_layer import TwoLayerClaim

            if not isinstance(claim, TwoLayerClaim):
                raise ClaimError(
                    f"claim must be Claim or TwoLayerClaim, got {type(claim).__name__}",
                    code="claim.invalid",
                )
            derived_status = claim.real_layer.status
            digest = claim.canonical_digest() if artifact_digest is None else artifact_digest

        _req_str(exposure_label, "exposure_label")
        exp_verified = _verify_exposure_receipt(exposure_label, exposure_receipt)
        resolved_cap_state = _resolve_verified_capability_state(
            capability, capability_state, registry
        )
        is_seq = isinstance(cited_weights, Sequence) and not isinstance(cited_weights, str | bytes)
        reset = _ALLOW_LEDGER_VERIFIED.set(_LEDGER_VERIFIED_TOKEN)
        try:
            return cls(
                record_id=record_id,
                artifact_digest=digest,
                values=values,
                status=derived_status,
                exposure_label=exposure_label,
                capability_state=resolved_cap_state,
                capability=capability,
                cited_weights=(
                    tuple(cited_weights) if is_seq else cited_weights  # type: ignore[arg-type]
                ),
                exposure_verified=exp_verified,
            )
        finally:
            _ALLOW_LEDGER_VERIFIED.reset(reset)

    def to_json(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "artifact_digest": self.artifact_digest,
            "values": canonical_loads(canonical_dumps(_thaw_json_value(self.values))),
            "status": self.status.value,
            "exposure_label": self.exposure_label,
            "exposure_verified": self.exposure_verified,
            "capability_state": (
                None if self.capability_state is None else self.capability_state.value
            ),
            "capability": self.capability,
            "cited_weights": list(self.cited_weights),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LedgerRecord:
        allowed_keys = _LEDGER_KEYS | {"exposure_verified"}
        if not isinstance(data, Mapping) or (
            set(data) != _LEDGER_KEYS and set(data) != allowed_keys
        ):
            raise ClaimError(
                f"LedgerRecord JSON must have exact keys {sorted(_LEDGER_KEYS)} "
                "(plus optional 'exposure_verified')",
                code="claim.invalid",
            )
        if "exposure_verified" in data and type(data["exposure_verified"]) is not bool:
            raise ClaimError(
                "LedgerRecord.exposure_verified must be a bool in JSON",
                code="claim.invalid",
            )
        raw_weights = data["cited_weights"]
        if not isinstance(raw_weights, list):
            raise ClaimError(
                "LedgerRecord.cited_weights must be a list in JSON",
                code="claim.invalid",
            )
        st: Status = _enum(Status, data["status"], "LedgerRecord.status")
        if st in (Status.checked, Status.formal):
            st = Status.heuristic
        cap_state = _coerce_cap_state(data["capability_state"], "LedgerRecord.capability_state")
        if cap_state is not None and cap_state.rank >= CapabilityState.dev_validated.rank:
            cap_state = CapabilityState.implemented_unvalidated
        return cls(
            record_id=data["record_id"],
            artifact_digest=data["artifact_digest"],
            values=data["values"],
            status=st,
            exposure_label=data["exposure_label"],
            capability_state=cap_state,
            capability=data["capability"],
            cited_weights=tuple(raw_weights),
            exposure_verified=False,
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
    if isinstance(value, bytes | bytearray | memoryview):
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return True
    if isinstance(value, Mapping):
        return any(_disclosure_present(v) for v in value.values())
    if isinstance(value, Sequence):
        return any(_disclosure_present(v) for v in value)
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
            "rendered_bindings": canonical_loads(
                canonical_dumps(_thaw_json_value(self.rendered_bindings))
            ),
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
    return canonical_dumps(_thaw_json_value(value))


class ReportGuard:
    """Renders and audits report templates strictly from registered :class:`LedgerRecord`s."""

    def __init__(
        self,
        records: Sequence[LedgerRecord] = (),
        *,
        registry: CapabilityRegistry | None = None,
        reach_report: ReachReport | None = None,
        aliases: Mapping[str, Sequence[str]] | None = None,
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
        self._aliases = _validate_aliases(aliases)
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
            never_read = _expanded_never_read(self._reach_report, self._aliases)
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
        _assert_finite_json_value(val, f"{record_id}.{field_path}")
        binding_key = f"{record_id}.{field_path}"
        bindings[binding_key] = _thaw_json_value(val)
        if record_id not in cited_order:
            cited_order.append(record_id)
        return _format_bound_value(val)

    def _audit_unlinked_numbers(self, text: str, *, where: str) -> None:
        stripped = _ANY_PLACEHOLDER_RE.sub(" __BOUND__ ", text)
        stripped = _LITERAL_ESCAPE_RE.sub(" __LITERAL__ ", stripped)
        stripped = _INLINE_CODE_RE.sub(" __CODE__ ", stripped)
        stripped = _BENIGN_IDENTIFIER_RE.sub(" __IDENT__ ", stripped)
        match = _UNLINKED_NUMBER_RE.search(stripped)
        if match is not None:
            raise ClaimError(
                f"unlinked hand-typed numeric literal {match.group(0)!r} found in {where}; "
                "all reported metrics must be bound via {{record:<id>.<field>}}",
                code="claim.report_unlinked",
            )

    def _effective_capability_state(self, rec: LedgerRecord) -> CapabilityState | None:
        """Return live verified capability state for ``rec``, respecting registry decay.

        A record with ``capability=None`` NEVER inherits unrelated capability states from
        ``self._registry``.
        """
        rec_state = rec.capability_state
        if rec.capability is None:
            return rec_state
        if self._registry is None:
            return rec_state
        if rec.capability not in self._registry:
            return None
        entry = self._registry.get(rec.capability)
        if entry.loaded_unverified or entry.decayed_from is not None:
            return CapabilityState.implemented_unvalidated
        if rec_state is None:
            return entry.state
        return entry.state if entry.state.rank <= rec_state.rank else rec_state

    def _audit_overstatement(self, full_prose: str, cited_records: Sequence[LedgerRecord]) -> None:
        if _KW_FORMAL_RE.search(full_prose) and (
            not cited_records or any(r.status is not Status.formal for r in cited_records)
        ):
            raise ClaimError(
                "report claims 'formal'/'proven' but cited records are not all Status.formal",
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
                _normalize_exposure_label(r.exposure_label) not in _SEALED_HOLDOUT_LABELS
                for r in cited_records
            )
        ):
            raise ClaimError(
                "report claims 'sealed holdout' without sealed-holdout exposure evidence",
                code="claim.report_overstated",
            )

        if _KW_HELD_OUT_RE.search(full_prose) and (
            not cited_records
            or any(
                _normalize_exposure_label(r.exposure_label) not in _HELD_OUT_LABELS
                for r in cited_records
            )
        ):
            raise ClaimError(
                "report claims 'held-out' but cited records have non-held-out exposure labels",
                code="claim.report_overstated",
            )

        if _KW_SUPERIOR_RE.search(full_prose):
            self._check_capability_claim("superior", CapabilityState.superior, cited_records)

        if _KW_COMPETITIVE_RE.search(full_prose):
            self._check_capability_claim("competitive", CapabilityState.competitive, cited_records)

        if _KW_INDEPENDENTLY_VALIDATED_RE.search(full_prose):
            self._check_capability_claim(
                "independently validated",
                CapabilityState.independently_validated,
                cited_records,
            )

    def _check_capability_claim(
        self,
        keyword: str,
        required: CapabilityState,
        cited_records: Sequence[LedgerRecord],
    ) -> None:
        if not cited_records:
            raise ClaimError(
                f"report claims {keyword!r} with no cited capability-bound records",
                code="claim.report_overstated",
            )
        states = [self._effective_capability_state(r) for r in cited_records]
        if any(s is None or s.rank < required.rank for s in states):
            raise ClaimError(
                f"report claims {keyword!r} but effective capability state is below "
                f"{required.value!r} (or decayed/unverified)",
                code="claim.report_overstated",
            )

    def render(
        self,
        template: str,
        *,
        declared_claims: Sequence[str] = (),
        require_wsp12: bool = False,
        wsp12_metadata: Mapping[str, Any] | None = None,
        require_verified_exposure: bool = False,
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
        if type(require_verified_exposure) is not bool:
            raise ClaimError("require_verified_exposure must be a bool", code="claim.invalid")

        # 1. Unlinked-number audit BEFORE substitution (exempting bound placeholders, inline
        # code spans, explicit {{literal:...}} escapes, and version/arm/model identifiers)
        self._audit_unlinked_numbers(template, where="template")
        for idx, claim_line in enumerate(declared_claims):
            self._audit_unlinked_numbers(claim_line, where=f"declared_claims[{idx}]")

        # 2. Resolve every {{record:<id>.<field_path>}} placeholder strictly, then strip
        # {{literal:...}} wrappers to their literal text in rendered output.
        bindings: dict[str, Any] = {}
        cited_order: list[str] = []

        def _sub(match: re.Match[str]) -> str:
            return self._resolve_placeholder(match.group(1), bindings, cited_order)

        rendered_text = _LITERAL_ESCAPE_RE.sub(r"\1", _ANY_PLACEHOLDER_RE.sub(_sub, template))
        rendered_claims = [
            _LITERAL_ESCAPE_RE.sub(r"\1", _ANY_PLACEHOLDER_RE.sub(_sub, line))
            for line in declared_claims
        ]

        # 3. Overstatement audit against cited records & registry (keeping unwrapped literal
        # text visible so overstatement keywords cannot hide inside {{literal:...}})
        cited_records = [self._records[rid] for rid in cited_order]
        combined_prose = "\n".join(
            [
                _LITERAL_ESCAPE_RE.sub(r"\1", _ANY_PLACEHOLDER_RE.sub(" ", template)),
                *(
                    _LITERAL_ESCAPE_RE.sub(r"\1", _ANY_PLACEHOLDER_RE.sub(" ", line))
                    for line in declared_claims
                ),
            ]
        )
        self._audit_overstatement(combined_prose, cited_records)
        if require_verified_exposure:
            unverified_strong = [
                r.record_id
                for r in cited_records
                if _normalize_exposure_label(r.exposure_label) in _STRONG_EXPOSURE_LABELS
                and not r.exposure_verified
            ]
            if unverified_strong:
                raise ClaimError(
                    f"report cites strong exposure label(s) without verified exposure_receipt "
                    f"on record(s) {unverified_strong!r}",
                    code="claim.report_overstated",
                    hint="pass a verified HoldoutDecision or loaded ExposureLedger as "
                    "exposure_receipt when creating LedgerRecord",
                )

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
            rendered_bindings=_freeze_json_value(bindings),
            cited_record_ids=tuple(cited_order),
            report_digest=report_digest,
            wsp12=audit,
        )
