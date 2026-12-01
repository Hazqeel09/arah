"""Experimental protocol compiler and information-flow verifier (CLAIM / AdaptFun / REUSE).

Statically and trace-verifies that an authoring and evaluation workflow obeys a valid
statistical protocol before any resulting claim or certificate is trusted.

Enforces taint and information-flow discipline across:

1. Raw gate score leakage (``protocol.raw_gate_leak``);
2. Panel rebundling / item reuse across tiers or fresh batches
   (``protocol.item_reuse_or_rebundle``);
3. Pre-freeze dashboard/operator human feedback leakage (``protocol.human_feedback_leak``);
4. Holdout contamination, budget overrun, or post-holdout proposals
   (``protocol.holdout_contamination``);
5. Calibration data reuse after feeding into authoring proposals
   (``protocol.calibration_reuse``);
6. Decision-only reuse budget or continuous-score channel violations
   (``protocol.decision_budget_or_channel_violation``);
7. Guarantee/protocol mismatch or invalid statistical budgets (``claim.protocol_invalid``).

:class:`ProtocolComplianceCertificate` is verifier-sealed via a module-private token and
:class:`contextvars.ContextVar` so certificates cannot be forged directly, via
:func:`dataclasses.replace`, or via :meth:`ProtocolComplianceCertificate.from_json`.
"""

from __future__ import annotations

import contextvars
import enum
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from arah._canonical import canonical_digest
from arah.errors import ClaimError

__all__ = [
    "ActorRole",
    "GuaranteeType",
    "InfoChannel",
    "ProtocolComplianceCertificate",
    "ProtocolKind",
    "ProtocolSpec",
    "ProtocolStep",
    "ProtocolViolation",
    "compile_and_verify_protocol",
]

_HEX64_RE = re.compile(r"[0-9a-f]{64}")

_PROTOCOL_SEAL_TOKEN = object()
_ALLOW_PROTOCOL_SEAL: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_protocol_allow_seal", default=None
)
_PROTOCOL_LOAD_TOKEN = object()
_ALLOW_PROTOCOL_LOAD: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_protocol_allow_load", default=None
)

_STEP_KEYS = frozenset(
    {
        "step_id",
        "actor",
        "action",
        "reads",
        "writes",
        "panel_id",
        "item_digests",
        "artifact_frozen",
        "influences_future_proposal",
    }
)
_SPEC_KEYS = frozenset(
    {
        "protocol_kind",
        "guarantee_type",
        "null_hypothesis",
        "error_budget_alpha",
        "dependence_assumption",
        "degradation_margin",
        "max_holdout_queries",
        "max_gate_decisions",
    }
)
_VIOLATION_KEYS = frozenset({"step_id", "code", "message", "channel"})
_CERT_KEYS = frozenset(
    {
        "spec",
        "passed",
        "violations",
        "transcript_digest",
        "certificate_digest",
        "guarantee_summary",
    }
)


class ProtocolKind(enum.StrEnum):
    """Statistical evaluation protocol family."""

    fresh_batches = "fresh_batches"
    decision_only_reuse = "decision_only_reuse"
    thresholdout_budgeted = "thresholdout_budgeted"
    final_holdout_only = "final_holdout_only"


class GuaranteeType(enum.StrEnum):
    """Exact statistical error-control guarantee (strictly non-interchangeable)."""

    online_fdr = "online_fdr"
    fwer = "fwer"
    bounded_risk = "bounded_risk"
    fresh_holdout = "fresh_holdout"


class InfoChannel(enum.StrEnum):
    """Information channel in an authoring/evaluation workflow."""

    practice = "practice"
    gate_raw = "gate_raw"
    gate_decision = "gate_decision"
    calibration = "calibration"
    holdout = "holdout"


class ActorRole(enum.StrEnum):
    """Role executing a protocol step."""

    author = "author"
    evaluator = "evaluator"
    dashboard = "dashboard"
    operator = "operator"


_VALID_PROTOCOL_GUARANTEES: dict[ProtocolKind, frozenset[GuaranteeType]] = {
    ProtocolKind.fresh_batches: frozenset(
        {
            GuaranteeType.online_fdr,
            GuaranteeType.fwer,
            GuaranteeType.bounded_risk,
            GuaranteeType.fresh_holdout,
        }
    ),
    ProtocolKind.decision_only_reuse: frozenset(
        {
            GuaranteeType.online_fdr,
            GuaranteeType.fwer,
            GuaranteeType.bounded_risk,
        }
    ),
    ProtocolKind.thresholdout_budgeted: frozenset(
        {
            GuaranteeType.bounded_risk,
            GuaranteeType.fwer,
            GuaranteeType.online_fdr,
        }
    ),
    ProtocolKind.final_holdout_only: frozenset(
        {
            GuaranteeType.fresh_holdout,
        }
    ),
}


def _req_str(value: object, what: str, *, code: str = "claim.protocol_invalid") -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(f"{what} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ClaimError(
            f"{what} contains invalid UTF-8 surrogate code points",
            code=code,
        ) from None
    return value


def _req_hex64(value: object, what: str, *, code: str = "claim.protocol_invalid") -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code=code,
        )
    return value


def _req_bool(value: object, what: str, *, code: str = "claim.protocol_invalid") -> bool:
    if type(value) is not bool:
        raise ClaimError(f"{what} must be a bool, got {value!r}", code=code)
    return value


def _req_int(
    value: object,
    what: str,
    *,
    min_value: int = 0,
    code: str = "claim.protocol_invalid",
) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ClaimError(f"{what} must be an int (not bool), got {value!r}", code=code)
    if value < min_value:
        raise ClaimError(f"{what} must be >= {min_value}, got {value!r}", code=code)
    return value


def _req_finite_float(
    value: object,
    what: str,
    *,
    code: str = "claim.protocol_invalid",
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real number (not bool), got {value!r}",
            code=code,
        )
    try:
        v = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}",
            code=code,
        ) from None
    if not math.isfinite(v):
        raise ClaimError(f"{what} must be finite, got {value!r}", code=code)
    return v + 0.0


def _coerce_enum(cls: type[Any], value: object, what: str) -> Any:
    if isinstance(value, cls):
        return value
    if type(value) is str:
        try:
            return cls(value)
        except ValueError:
            pass
    raise ClaimError(
        f"{what} must be one of {[m.value for m in cls]}, got {value!r}",
        code="claim.protocol_invalid",
    )


def _req_channel_tuple(value: object, what: str) -> tuple[InfoChannel, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ClaimError(
            f"{what} must be a sequence of InfoChannel values, got {type(value).__name__}",
            code="claim.protocol_invalid",
        )
    return tuple(_coerce_enum(InfoChannel, ch, f"{what}[{i}]") for i, ch in enumerate(value))


def _req_digest_tuple(value: object, what: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ClaimError(
            f"{what} must be a sequence of non-empty item digests, got {type(value).__name__}",
            code="claim.protocol_invalid",
        )
    return tuple(_req_str(d, f"{what}[{i}]") for i, d in enumerate(value))


@dataclass(frozen=True)
class ProtocolStep:
    """One recorded step in an authoring/evaluation execution transcript."""

    step_id: str
    actor: ActorRole
    action: str
    reads: tuple[InfoChannel, ...] = ()
    writes: tuple[InfoChannel, ...] = ()
    panel_id: str | None = None
    item_digests: tuple[str, ...] = ()
    artifact_frozen: bool = False
    influences_future_proposal: bool = False

    def __post_init__(self) -> None:
        _req_str(self.step_id, "ProtocolStep.step_id")
        actor: ActorRole = _coerce_enum(ActorRole, self.actor, "ProtocolStep.actor")
        _req_str(self.action, "ProtocolStep.action")
        reads = _req_channel_tuple(self.reads, "ProtocolStep.reads")
        writes = _req_channel_tuple(self.writes, "ProtocolStep.writes")
        if self.panel_id is not None:
            _req_str(self.panel_id, "ProtocolStep.panel_id")
        digests = _req_digest_tuple(self.item_digests, "ProtocolStep.item_digests")
        _req_bool(self.artifact_frozen, "ProtocolStep.artifact_frozen")
        _req_bool(self.influences_future_proposal, "ProtocolStep.influences_future_proposal")

        object.__setattr__(self, "actor", actor)
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "writes", writes)
        object.__setattr__(self, "item_digests", digests)

    def to_json(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "actor": self.actor.value,
            "action": self.action,
            "reads": [c.value for c in self.reads],
            "writes": [c.value for c in self.writes],
            "panel_id": self.panel_id,
            "item_digests": list(self.item_digests),
            "artifact_frozen": self.artifact_frozen,
            "influences_future_proposal": self.influences_future_proposal,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProtocolStep:
        if not isinstance(data, Mapping) or set(data) != _STEP_KEYS:
            raise ClaimError(
                f"ProtocolStep JSON must have exact keys {sorted(_STEP_KEYS)}",
                code="claim.protocol_invalid",
            )
        return cls(
            step_id=data["step_id"],
            actor=data["actor"],
            action=data["action"],
            reads=data["reads"],
            writes=data["writes"],
            panel_id=data["panel_id"],
            item_digests=data["item_digests"],
            artifact_frozen=data["artifact_frozen"],
            influences_future_proposal=data["influences_future_proposal"],
        )


@dataclass(frozen=True)
class ProtocolSpec:
    """Declarative specification of a statistical authoring/evaluation protocol."""

    protocol_kind: ProtocolKind
    guarantee_type: GuaranteeType
    null_hypothesis: str
    error_budget_alpha: float
    dependence_assumption: str
    degradation_margin: float = 0.0
    max_holdout_queries: int = 1
    max_gate_decisions: int | None = None

    def __post_init__(self) -> None:
        pkind: ProtocolKind = _coerce_enum(
            ProtocolKind, self.protocol_kind, "ProtocolSpec.protocol_kind"
        )
        gtype: GuaranteeType = _coerce_enum(
            GuaranteeType, self.guarantee_type, "ProtocolSpec.guarantee_type"
        )
        _req_str(self.null_hypothesis, "ProtocolSpec.null_hypothesis")
        alpha = _req_finite_float(self.error_budget_alpha, "ProtocolSpec.error_budget_alpha")
        if alpha <= 0.0 or alpha >= 1.0:
            raise ClaimError(
                f"ProtocolSpec.error_budget_alpha must be strictly in (0, 1), got {alpha!r}",
                code="claim.protocol_invalid",
            )
        _req_str(self.dependence_assumption, "ProtocolSpec.dependence_assumption")
        margin = _req_finite_float(self.degradation_margin, "ProtocolSpec.degradation_margin")
        if margin < 0.0:
            raise ClaimError(
                f"ProtocolSpec.degradation_margin must be >= 0, got {margin!r}",
                code="claim.protocol_invalid",
            )
        max_hq = _req_int(self.max_holdout_queries, "ProtocolSpec.max_holdout_queries", min_value=0)
        max_gd: int | None = None
        if self.max_gate_decisions is not None:
            max_gd = _req_int(
                self.max_gate_decisions, "ProtocolSpec.max_gate_decisions", min_value=1
            )

        allowed_guarantees = _VALID_PROTOCOL_GUARANTEES[pkind]
        if gtype not in allowed_guarantees:
            raise ClaimError(
                f"protocol_kind={pkind.value!r} cannot claim guarantee_type={gtype.value!r}; "
                f"allowed guarantees: {sorted(g.value for g in allowed_guarantees)}",
                code="claim.protocol_invalid",
            )

        object.__setattr__(self, "protocol_kind", pkind)
        object.__setattr__(self, "guarantee_type", gtype)
        object.__setattr__(self, "error_budget_alpha", alpha)
        object.__setattr__(self, "degradation_margin", margin)
        object.__setattr__(self, "max_holdout_queries", max_hq)
        object.__setattr__(self, "max_gate_decisions", max_gd)

    def to_json(self) -> dict[str, Any]:
        return {
            "protocol_kind": self.protocol_kind.value,
            "guarantee_type": self.guarantee_type.value,
            "null_hypothesis": self.null_hypothesis,
            "error_budget_alpha": self.error_budget_alpha,
            "dependence_assumption": self.dependence_assumption,
            "degradation_margin": self.degradation_margin,
            "max_holdout_queries": self.max_holdout_queries,
            "max_gate_decisions": self.max_gate_decisions,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProtocolSpec:
        if not isinstance(data, Mapping) or set(data) != _SPEC_KEYS:
            raise ClaimError(
                f"ProtocolSpec JSON must have exact keys {sorted(_SPEC_KEYS)}",
                code="claim.protocol_invalid",
            )
        return cls(
            protocol_kind=data["protocol_kind"],
            guarantee_type=data["guarantee_type"],
            null_hypothesis=data["null_hypothesis"],
            error_budget_alpha=data["error_budget_alpha"],
            dependence_assumption=data["dependence_assumption"],
            degradation_margin=data["degradation_margin"],
            max_holdout_queries=data["max_holdout_queries"],
            max_gate_decisions=data["max_gate_decisions"],
        )


@dataclass(frozen=True)
class ProtocolViolation:
    """Structured record of an experimental protocol violation detected during verification."""

    step_id: str
    code: str
    message: str
    channel: InfoChannel | None = None

    def __post_init__(self) -> None:
        _req_str(self.step_id, "ProtocolViolation.step_id")
        _req_str(self.code, "ProtocolViolation.code")
        _req_str(self.message, "ProtocolViolation.message")
        ch: InfoChannel | None = None
        if self.channel is not None:
            ch = _coerce_enum(InfoChannel, self.channel, "ProtocolViolation.channel")
        object.__setattr__(self, "channel", ch)

    def to_json(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "code": self.code,
            "message": self.message,
            "channel": None if self.channel is None else self.channel.value,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProtocolViolation:
        if not isinstance(data, Mapping) or set(data) != _VIOLATION_KEYS:
            raise ClaimError(
                f"ProtocolViolation JSON must have exact keys {sorted(_VIOLATION_KEYS)}",
                code="claim.protocol_invalid",
            )
        return cls(
            step_id=data["step_id"],
            code=data["code"],
            message=data["message"],
            channel=data["channel"],
        )


@dataclass(frozen=True)
class ProtocolComplianceCertificate:
    """Verifier-sealed compliance certificate minted by :func:`compile_and_verify_protocol`.

    Cannot be forged via direct construction, :func:`dataclasses.replace`, or
    :meth:`from_json`. Certificates loaded via :meth:`from_json` are ALWAYS unsealed and
    demoted to ``passed=False`` so deserialized JSON is never trusted without re-verification.
    """

    spec: ProtocolSpec
    passed: bool
    violations: tuple[ProtocolViolation, ...]
    transcript_digest: str
    certificate_digest: str
    guarantee_summary: str
    _seal: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        is_minting = _ALLOW_PROTOCOL_SEAL.get() is _PROTOCOL_SEAL_TOKEN
        is_loading = _ALLOW_PROTOCOL_LOAD.get() is _PROTOCOL_LOAD_TOKEN
        if not is_minting and not is_loading:
            raise ClaimError(
                "ProtocolComplianceCertificate cannot be constructed directly; use "
                "compile_and_verify_protocol()",
                code="claim.protocol_unsealed",
            )
        if not isinstance(self.spec, ProtocolSpec):
            raise ClaimError(
                f"ProtocolComplianceCertificate.spec must be ProtocolSpec, "
                f"got {type(self.spec).__name__}",
                code="claim.protocol_invalid",
            )
        passed = _req_bool(self.passed, "ProtocolComplianceCertificate.passed")
        if is_loading and passed:
            raise ClaimError(
                "loaded ProtocolComplianceCertificate cannot claim passed=True",
                code="claim.protocol_unsealed",
            )
        if isinstance(self.violations, str | bytes) or not isinstance(self.violations, Sequence):
            raise ClaimError(
                "ProtocolComplianceCertificate.violations must be a sequence of ProtocolViolation",
                code="claim.protocol_invalid",
            )
        viols = tuple(self.violations)
        for idx, v in enumerate(viols):
            if not isinstance(v, ProtocolViolation):
                raise ClaimError(
                    f"ProtocolComplianceCertificate.violations[{idx}] must be ProtocolViolation",
                    code="claim.protocol_invalid",
                )
        if passed and viols:
            raise ClaimError(
                "ProtocolComplianceCertificate cannot have passed=True with non-empty violations",
                code="claim.protocol_invalid",
            )
        _req_hex64(self.transcript_digest, "ProtocolComplianceCertificate.transcript_digest")
        _req_hex64(self.certificate_digest, "ProtocolComplianceCertificate.certificate_digest")
        _req_str(self.guarantee_summary, "ProtocolComplianceCertificate.guarantee_summary")

        object.__setattr__(self, "violations", viols)
        object.__setattr__(self, "_seal", _PROTOCOL_SEAL_TOKEN if is_minting else None)

    @property
    def is_sealed(self) -> bool:
        """Whether this certificate was genuinely minted by the verifier in this process."""
        if self._seal is not _PROTOCOL_SEAL_TOKEN:
            return False
        if self.passed and self.violations:
            return False
        try:
            return self.certificate_digest == self._compute_digest()
        except Exception:
            return False

    def _compute_digest(self, *, passed_override: bool | None = None) -> str:
        passed_val = self.passed if passed_override is None else passed_override
        return canonical_digest(
            {
                "spec": self.spec.to_json(),
                "passed": passed_val,
                "violations": [v.to_json() for v in self.violations],
                "transcript_digest": self.transcript_digest,
                "guarantee_summary": self.guarantee_summary,
            }
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_json(),
            "passed": self.passed,
            "violations": [v.to_json() for v in self.violations],
            "transcript_digest": self.transcript_digest,
            "certificate_digest": self.certificate_digest,
            "guarantee_summary": self.guarantee_summary,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProtocolComplianceCertificate:
        """Strictly deserialize a certificate; verifies digest and demotes to unsealed/False."""
        if not isinstance(data, Mapping) or set(data) != _CERT_KEYS:
            raise ClaimError(
                f"ProtocolComplianceCertificate JSON must have exact keys {sorted(_CERT_KEYS)}",
                code="claim.protocol_invalid",
            )
        spec = ProtocolSpec.from_json(data["spec"])
        stored_passed = _req_bool(data["passed"], "ProtocolComplianceCertificate.passed")
        raw_viols = data["violations"]
        if isinstance(raw_viols, str | bytes) or not isinstance(raw_viols, Sequence):
            raise ClaimError(
                "ProtocolComplianceCertificate.violations must be a sequence",
                code="claim.protocol_invalid",
            )
        viols = tuple(ProtocolViolation.from_json(v) for v in raw_viols)
        t_dig = _req_hex64(
            data["transcript_digest"], "ProtocolComplianceCertificate.transcript_digest"
        )
        c_dig = _req_hex64(
            data["certificate_digest"], "ProtocolComplianceCertificate.certificate_digest"
        )
        summary = _req_str(
            data["guarantee_summary"], "ProtocolComplianceCertificate.guarantee_summary"
        )

        expected_digest = canonical_digest(
            {
                "spec": spec.to_json(),
                "passed": stored_passed,
                "violations": [v.to_json() for v in viols],
                "transcript_digest": t_dig,
                "guarantee_summary": summary,
            }
        )
        if c_dig != expected_digest:
            raise ClaimError(
                "ProtocolComplianceCertificate certificate_digest mismatch (tampered certificate)",
                code="claim.protocol_tampered",
            )

        reset = _ALLOW_PROTOCOL_LOAD.set(_PROTOCOL_LOAD_TOKEN)
        try:
            return cls(
                spec=spec,
                passed=False,
                violations=viols,
                transcript_digest=t_dig,
                certificate_digest=c_dig,
                guarantee_summary=summary,
            )
        finally:
            _ALLOW_PROTOCOL_LOAD.reset(reset)


def _format_guarantee_summary(spec: ProtocolSpec, *, passed: bool) -> str:
    if spec.guarantee_type is GuaranteeType.online_fdr:
        base = (
            f"Online FDR controlled at alpha={spec.error_budget_alpha:g} under "
            f"{spec.dependence_assumption} (controls false discovery rate only; "
            "does NOT guarantee every accepted edit improves the model)."
        )
    elif spec.guarantee_type is GuaranteeType.fwer:
        base = (
            f"Family-wise error rate (FWER) controlled at alpha={spec.error_budget_alpha:g} "
            f"under {spec.dependence_assumption}."
        )
    elif spec.guarantee_type is GuaranteeType.bounded_risk:
        base = (
            f"Adaptive risk bounded at alpha={spec.error_budget_alpha:g} "
            f"(degradation_margin={spec.degradation_margin:g}) under "
            f"{spec.dependence_assumption}."
        )
    else:
        base = (
            f"Fresh sealed holdout guarantee at alpha={spec.error_budget_alpha:g} "
            f"(max_holdout_queries={spec.max_holdout_queries}) under "
            f"{spec.dependence_assumption}."
        )
    if not passed:
        return f"PROTOCOL VIOLATED (guarantee void): {base}"
    return base


def compile_and_verify_protocol(
    spec: ProtocolSpec,
    transcript: Sequence[ProtocolStep],
) -> ProtocolComplianceCertificate:
    """Compile ``spec`` and verify information-flow compliance across ``transcript``.

    Returns a verifier-sealed :class:`ProtocolComplianceCertificate` recording whether the
    protocol passed and every detected :class:`ProtocolViolation`.
    """
    if not isinstance(spec, ProtocolSpec):
        raise ClaimError(
            f"spec must be ProtocolSpec, got {type(spec).__name__}",
            code="claim.protocol_invalid",
        )
    if isinstance(transcript, str | bytes) or not isinstance(transcript, Sequence):
        raise ClaimError(
            f"transcript must be a sequence of ProtocolStep, got {type(transcript).__name__}",
            code="claim.protocol_invalid",
        )

    steps: list[ProtocolStep] = []
    seen_step_ids: set[str] = set()
    for idx, step in enumerate(transcript):
        if not isinstance(step, ProtocolStep):
            raise ClaimError(
                f"transcript[{idx}] must be ProtocolStep, got {type(step).__name__}",
                code="claim.protocol_invalid",
            )
        if step.step_id in seen_step_ids:
            raise ClaimError(
                f"duplicate step_id {step.step_id!r} in protocol transcript",
                code="claim.protocol_invalid",
            )
        seen_step_ids.add(step.step_id)
        steps.append(step)

    if not steps:
        raise ClaimError(
            "protocol transcript must contain at least one step",
            code="claim.protocol_invalid",
        )

    violations: list[ProtocolViolation] = []

    def _add_violation(
        step_id: str,
        code: str,
        message: str,
        channel: InfoChannel | None,
    ) -> None:
        violations.append(
            ProtocolViolation(step_id=step_id, code=code, message=message, channel=channel)
        )

    # Taint and state tracking across the transcript.
    gate_raw_tainted_channels: set[InfoChannel] = {InfoChannel.gate_raw}
    holdout_tainted_channels: set[InfoChannel] = {InfoChannel.holdout}
    human_leak_tainted_channels: set[InfoChannel] = set()
    calibration_tainted_channels: set[InfoChannel] = {InfoChannel.calibration}
    channel_calibration_items: dict[InfoChannel, set[str]] = {ch: set() for ch in InfoChannel}
    channel_calibration_panels: dict[InfoChannel, set[str]] = {ch: set() for ch in InfoChannel}
    channel_calibration_untracked: set[InfoChannel] = set()

    holdout_items: set[str] = set()
    non_holdout_items: set[str] = set()
    practice_items: set[str] = set()
    gate_items: set[str] = set()
    calibration_items: set[str] = set()
    non_calib_proposal_items: set[str] = set()
    fresh_eval_items: set[str] = set()
    fresh_decision_consumed_items: set[str] = set()
    pending_decisions: list[tuple[str | None, set[str]]] = []

    holdout_queried: bool = False
    holdout_query_count: int = 0
    freeze_locked_after_sensitive_read: bool = False
    freeze_lock_channel: InfoChannel | None = None

    gate_decision_count: int = 0

    calibration_fed_proposal: bool = False
    tainted_calibration_items: set[str] = set()
    tainted_calibration_panels: set[str] = set()
    tainted_calibration_untracked: bool = False

    for step in steps:
        read_set = set(step.reads)
        write_set = set(step.writes)
        all_channels = read_set | write_set
        item_set = set(step.item_digests)

        reads_gate_raw_tainted = bool(read_set & gate_raw_tainted_channels)
        reads_holdout_tainted = bool(read_set & holdout_tainted_channels)
        reads_human_tainted = bool(read_set & human_leak_tainted_channels)
        reads_calib_tainted = bool(read_set & calibration_tainted_channels)

        incoming_calib_items: set[str] = set()
        incoming_calib_panels: set[str] = set()
        incoming_calib_untracked = False
        for rch in read_set:
            if rch in calibration_tainted_channels:
                incoming_calib_items |= channel_calibration_items[rch]
                incoming_calib_panels |= channel_calibration_panels[rch]
                if rch in channel_calibration_untracked:
                    incoming_calib_untracked = True
        if InfoChannel.calibration in read_set:
            incoming_calib_items |= item_set
            if step.panel_id is not None:
                incoming_calib_panels.add(step.panel_id)
            if not item_set:
                incoming_calib_untracked = True

        # --- Rule 4 (post-holdout proposals): ANY proposal after a holdout query ---
        is_proposal_step = step.influences_future_proposal or (
            step.actor is ActorRole.author and not step.artifact_frozen
        )
        post_holdout_violated = False
        if holdout_queried and is_proposal_step:
            post_holdout_violated = True
            _add_violation(
                step.step_id,
                "protocol.holdout_contamination",
                f"proposal step {step.step_id!r} occurred after holdout was already queried",
                InfoChannel.holdout,
            )

        # --- Freeze monotonicity: after any freeze-gated gate_raw/holdout read at
        # artifact_frozen=True, no subsequent step may unfreeze or influence proposals ---
        if freeze_locked_after_sensitive_read and (
            step.influences_future_proposal or not step.artifact_frozen
        ):
            if freeze_lock_channel is InfoChannel.holdout:
                if not post_holdout_violated:
                    _add_violation(
                        step.step_id,
                        "protocol.holdout_contamination",
                        f"step {step.step_id!r} violated freeze monotonicity after frozen "
                        "holdout read",
                        InfoChannel.holdout,
                    )
            else:
                _add_violation(
                    step.step_id,
                    "protocol.raw_gate_leak",
                    f"step {step.step_id!r} violated freeze monotonicity "
                    f"(artifact_frozen={step.artifact_frozen}, "
                    f"influences_future_proposal={step.influences_future_proposal}) "
                    "after frozen gate_raw read",
                    InfoChannel.gate_raw,
                )

        # --- Rule 4 (holdout access): pre-freeze, over-budget, or proposal-influencing ---
        if InfoChannel.holdout in read_set:
            holdout_queried = True
            holdout_query_count += 1
            if not step.artifact_frozen:
                _add_violation(
                    step.step_id,
                    "protocol.holdout_contamination",
                    f"holdout queried at step {step.step_id!r} before artifact_frozen=True",
                    InfoChannel.holdout,
                )
            if holdout_query_count > spec.max_holdout_queries:
                _add_violation(
                    step.step_id,
                    "protocol.holdout_contamination",
                    f"holdout query #{holdout_query_count} exceeds "
                    f"max_holdout_queries={spec.max_holdout_queries}",
                    InfoChannel.holdout,
                )
            if step.influences_future_proposal:
                _add_violation(
                    step.step_id,
                    "protocol.holdout_contamination",
                    f"holdout read at step {step.step_id!r} influences future proposals",
                    InfoChannel.holdout,
                )

        # --- Rule 1: Raw gate score leak to author/dashboard/operator ---
        if (
            reads_gate_raw_tainted
            and step.actor in (ActorRole.author, ActorRole.dashboard, ActorRole.operator)
            and step.influences_future_proposal
        ):
            _add_violation(
                step.step_id,
                "protocol.raw_gate_leak",
                f"raw gate scores flowed to {step.actor.value!r} and influenced future proposals",
                InfoChannel.gate_raw,
            )

        # --- Rule 3: Dashboard/operator visualization leaking into proposals ---
        if step.actor in (ActorRole.dashboard, ActorRole.operator) and (
            reads_gate_raw_tainted or reads_holdout_tainted
        ):
            if step.influences_future_proposal:
                leak_ch = InfoChannel.holdout if reads_holdout_tainted else InfoChannel.gate_raw
                _add_violation(
                    step.step_id,
                    "protocol.human_feedback_leak",
                    f"{step.actor.value!r} read {leak_ch.value!r} and fed back "
                    "into future proposals",
                    leak_ch,
                )
            # Propagate human-feedback taint into any channel written by dashboard/operator.
            human_leak_tainted_channels |= write_set

        if reads_human_tainted and step.influences_future_proposal:
            _add_violation(
                step.step_id,
                "protocol.human_feedback_leak",
                f"step {step.step_id!r} consumed dashboard/operator-tainted channel "
                "for future proposals",
                next(ch for ch in step.reads if ch in human_leak_tainted_channels),
            )

        decision_written = InfoChannel.gate_decision in write_set
        decision_read = InfoChannel.gate_decision in read_set
        decision_consumed = False
        fresh_decision_reuse_violated = False

        # --- Rule 2: Item reuse / panel rebundling ---
        if item_set:
            touches_holdout = InfoChannel.holdout in all_channels
            touches_non_holdout = bool(
                all_channels
                & {
                    InfoChannel.practice,
                    InfoChannel.gate_raw,
                    InfoChannel.gate_decision,
                    InfoChannel.calibration,
                }
            )
            touches_practice = InfoChannel.practice in all_channels
            touches_gate = bool(all_channels & {InfoChannel.gate_raw, InfoChannel.gate_decision})
            touches_calibration = InfoChannel.calibration in all_channels

            # 2a. Holdout vs non-holdout overlap (same or across steps, regardless of panel_id).
            holdout_overlap: set[str] = set()
            if touches_holdout and touches_non_holdout:
                holdout_overlap |= item_set
            if touches_holdout:
                holdout_overlap |= item_set & non_holdout_items
            if touches_non_holdout:
                holdout_overlap |= item_set & holdout_items
            if holdout_overlap:
                _add_violation(
                    step.step_id,
                    "protocol.item_reuse_or_rebundle",
                    f"item_digests overlap between holdout and non-holdout channels "
                    f"(count={len(holdout_overlap)})",
                    InfoChannel.holdout,
                )

            # 2b. Practice vs gate overlap (rebundling practice items into gate panel).
            practice_gate_overlap: set[str] = set()
            if touches_practice and touches_gate:
                practice_gate_overlap |= item_set
            if touches_practice:
                practice_gate_overlap |= item_set & gate_items
            if touches_gate:
                practice_gate_overlap |= item_set & practice_items
            if practice_gate_overlap:
                _add_violation(
                    step.step_id,
                    "protocol.item_reuse_or_rebundle",
                    f"item_digests overlap between practice and gate channels "
                    f"(count={len(practice_gate_overlap)})",
                    InfoChannel.gate_raw
                    if InfoChannel.gate_raw in all_channels
                    else InfoChannel.practice,
                )

            # 2b-ii. Practice/proposal vs calibration overlap (rebundling into calibration).
            practice_calib_overlap: set[str] = set()
            if touches_practice and touches_calibration:
                practice_calib_overlap |= item_set
            if touches_practice:
                practice_calib_overlap |= item_set & calibration_items
            if touches_calibration:
                practice_calib_overlap |= item_set & practice_items
            if practice_calib_overlap:
                _add_violation(
                    step.step_id,
                    "protocol.item_reuse_or_rebundle",
                    f"item_digests overlap between practice and calibration channels "
                    f"(count={len(practice_calib_overlap)})",
                    InfoChannel.calibration if touches_calibration else InfoChannel.practice,
                )
            elif touches_calibration and (item_set & non_calib_proposal_items):
                overlap_count = len(item_set & non_calib_proposal_items)
                _add_violation(
                    step.step_id,
                    "protocol.item_reuse_or_rebundle",
                    f"calibration step {step.step_id!r} reused {overlap_count} item_digest(s) "
                    "already used in authoring proposals",
                    InfoChannel.calibration,
                )
            elif (
                step.influences_future_proposal
                and not touches_calibration
                and (item_set & calibration_items)
            ):
                overlap_count = len(item_set & calibration_items)
                _add_violation(
                    step.step_id,
                    "protocol.item_reuse_or_rebundle",
                    f"proposal step {step.step_id!r} reused {overlap_count} calibration "
                    "item_digest(s)",
                    InfoChannel.calibration,
                )

            # 2c. Fresh-batches protocol: cannot query the same eval/gate item_digests twice.
            if spec.protocol_kind is ProtocolKind.fresh_batches:
                is_eval_batch_step = (
                    InfoChannel.gate_raw in read_set
                    or InfoChannel.holdout in read_set
                    or decision_written
                )
                if is_eval_batch_step:
                    reused = item_set & fresh_eval_items
                    if reused:
                        _add_violation(
                            step.step_id,
                            "protocol.item_reuse_or_rebundle",
                            f"fresh_batches protocol re-queried {len(reused)} previously used "
                            "item_digest(s)",
                            InfoChannel.gate_raw
                            if InfoChannel.gate_raw in read_set
                            else InfoChannel.gate_decision,
                        )
                    fresh_eval_items |= item_set
                elif decision_read:
                    # Consuming an emitted decision for the same batch once is valid;
                    # re-querying previously consumed items or querying directly twice is reuse.
                    matched_batch_idx: int | None = None
                    for b_idx, (b_panel, b_items) in enumerate(pending_decisions):
                        if item_set <= b_items and (b_panel is None or step.panel_id == b_panel):
                            matched_batch_idx = b_idx
                            break
                    if matched_batch_idx is not None:
                        pending_decisions.pop(matched_batch_idx)
                        decision_consumed = True
                    elif item_set & (fresh_eval_items | fresh_decision_consumed_items):
                        fresh_decision_reuse_violated = True
                        _add_violation(
                            step.step_id,
                            "protocol.item_reuse_or_rebundle",
                            "fresh_batches protocol queried the same gate decision items twice",
                            InfoChannel.gate_decision,
                        )
                    fresh_decision_consumed_items |= item_set

            if touches_holdout:
                holdout_items |= item_set
            if touches_non_holdout:
                non_holdout_items |= item_set
            if touches_practice:
                practice_items |= item_set
            if touches_gate:
                gate_items |= item_set
            if touches_calibration:
                calibration_items |= item_set
            if step.influences_future_proposal and not touches_calibration:
                non_calib_proposal_items |= item_set

        # --- Rule 5: Calibration reuse after feeding into authoring proposals ---
        if calibration_fed_proposal:
            reuses_calib_channel = InfoChannel.calibration in read_set
            reuses_tainted_items = bool(item_set & tainted_calibration_items)
            reuses_tainted_panel = (
                step.panel_id is not None and step.panel_id in tainted_calibration_panels
            )
            if reuses_calib_channel or reuses_tainted_items:
                # Fresh disjoint calibration set with a new panel_id and non-empty disjoint items
                # is distinct; otherwise calibration reuse occurred.
                is_provably_fresh_calib = (
                    reuses_calib_channel
                    and not tainted_calibration_untracked
                    and not reuses_tainted_items
                    and not reuses_tainted_panel
                    and bool(item_set)
                    and bool(tainted_calibration_items)
                    and step.panel_id is not None
                )
                if not is_provably_fresh_calib:
                    _add_violation(
                        step.step_id,
                        "protocol.calibration_reuse",
                        f"calibration data reused at step {step.step_id!r} after feeding "
                        "into authoring proposals",
                        InfoChannel.calibration,
                    )

        if reads_calib_tainted and step.influences_future_proposal:
            calibration_fed_proposal = True
            tainted_calibration_items |= item_set | incoming_calib_items
            tainted_calibration_panels |= incoming_calib_panels
            if step.panel_id is not None:
                tainted_calibration_panels.add(step.panel_id)
            if incoming_calib_untracked:
                tainted_calibration_untracked = True

        # --- Rule 6: Decision-only reuse budget & continuous-score channel violations ---
        if decision_written:
            gate_decision_count += 1
            pending_decisions.append((step.panel_id, set(item_set)))
        elif decision_read and not decision_consumed:
            if pending_decisions and not fresh_decision_reuse_violated:
                pop_idx = 0
                if step.panel_id is not None:
                    for b_idx, (b_panel, _b_items) in enumerate(pending_decisions):
                        if b_panel == step.panel_id:
                            pop_idx = b_idx
                            break
                pending_decisions.pop(pop_idx)
            else:
                gate_decision_count += 1

        if (
            spec.max_gate_decisions is not None
            and (decision_written or decision_read)
            and gate_decision_count > spec.max_gate_decisions
        ):
            _add_violation(
                step.step_id,
                "protocol.decision_budget_or_channel_violation",
                f"gate decision #{gate_decision_count} exceeds "
                f"max_gate_decisions={spec.max_gate_decisions}",
                InfoChannel.gate_decision,
            )

        if spec.protocol_kind in (
            ProtocolKind.decision_only_reuse,
            ProtocolKind.thresholdout_budgeted,
        ):
            # Continuous gate_raw scores must stay strictly inside the evaluator and never
            # be exposed to non-evaluators or written out to practice.
            if (
                reads_gate_raw_tainted
                and step.actor is not ActorRole.evaluator
                and (not step.artifact_frozen or step.influences_future_proposal)
            ):
                _add_violation(
                    step.step_id,
                    "protocol.decision_budget_or_channel_violation",
                    f"{spec.protocol_kind.value} forbids exposing continuous gate_raw scores "
                    f"to {step.actor.value!r} (only gate_decision may cross the boundary)",
                    InfoChannel.gate_raw,
                )
            elif (
                reads_gate_raw_tainted
                and step.actor is ActorRole.evaluator
                and InfoChannel.practice in write_set
            ):
                _add_violation(
                    step.step_id,
                    "protocol.decision_budget_or_channel_violation",
                    f"{spec.protocol_kind.value} forbids writing continuous gate_raw scores "
                    "into practice channel",
                    InfoChannel.gate_raw,
                )

        # Propagate channel taint conservatively (note: evaluator writing gate_decision
        # from gate_raw intentionally quantizes to the decision-only channel!).
        if reads_gate_raw_tainted:
            for wch in write_set:
                if not (step.actor is ActorRole.evaluator and wch is InfoChannel.gate_decision):
                    gate_raw_tainted_channels.add(wch)
        if reads_holdout_tainted:
            holdout_tainted_channels |= write_set
        if reads_human_tainted:
            human_leak_tainted_channels |= write_set
        if reads_calib_tainted:
            for wch in write_set:
                if wch is not InfoChannel.gate_decision:
                    calibration_tainted_channels.add(wch)
                    channel_calibration_items[wch] |= incoming_calib_items | item_set
                    channel_calibration_panels[wch] |= incoming_calib_panels
                    if step.panel_id is not None:
                        channel_calibration_panels[wch].add(step.panel_id)
                    if incoming_calib_untracked:
                        channel_calibration_untracked.add(wch)
        if step.artifact_frozen and (reads_holdout_tainted or reads_gate_raw_tainted):
            freeze_locked_after_sensitive_read = True
            if reads_holdout_tainted:
                freeze_lock_channel = InfoChannel.holdout
            elif freeze_lock_channel is None:
                freeze_lock_channel = InfoChannel.gate_raw

    transcript_digest = canonical_digest([s.to_json() for s in steps])
    passed = len(violations) == 0
    summary = _format_guarantee_summary(spec, passed=passed)
    cert_digest = canonical_digest(
        {
            "spec": spec.to_json(),
            "passed": passed,
            "violations": [v.to_json() for v in violations],
            "transcript_digest": transcript_digest,
            "guarantee_summary": summary,
        }
    )

    reset = _ALLOW_PROTOCOL_SEAL.set(_PROTOCOL_SEAL_TOKEN)
    try:
        return ProtocolComplianceCertificate(
            spec=spec,
            passed=passed,
            violations=tuple(violations),
            transcript_digest=transcript_digest,
            certificate_digest=cert_digest,
            guarantee_summary=summary,
        )
    finally:
        _ALLOW_PROTOCOL_SEAL.reset(reset)
