"""Immutable pre-registered multi-gate scorecards (``arah.bench.scorecard``).

Separates ``"fresh_sealed"`` gates from ``"regression_only"`` gates strictly (refusing to
score a ``"fresh_sealed"`` gate with a ``"regression_only"`` metric via
:class:`~arah.errors.EvalError` with code ``"eval.scorecard_tier_mismatch"``), locks
registered criteria behind a canonical SHA-256 ``registration_digest``, and preserves every
failed gate verbatim in immutable canonical JSON.

Off-POSIX safe: pure Python stdlib + canonical JSON (zero ``arah.store`` or ``fcntl``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import BenchError, EvalError

__all__ = [
    "COMPARATORS",
    "TIER_KINDS",
    "Comparator",
    "GateCriterion",
    "GateOutcome",
    "PreRegisteredScorecard",
    "ScorecardReport",
    "TierKind",
    "evaluate_scorecard",
]

Comparator = Literal[">=", "<=", ">", "<", "=="]
TierKind = Literal["fresh_sealed", "regression_only", "standalone_check", "efficiency"]

COMPARATORS: tuple[Comparator, ...] = (">=", "<=", ">", "<", "==")
TIER_KINDS: tuple[TierKind, ...] = (
    "fresh_sealed",
    "regression_only",
    "standalone_check",
    "efficiency",
)

_BENCH_INVALID = "bench.invalid"
_BENCH_IMMUTABLE = "bench.immutable_scorecard"
_BENCH_TAMPERED = "bench.scorecard_tampered"
_EVAL_TIER_MISMATCH = "eval.scorecard_tier_mismatch"
_EVAL_MISSING_METRIC = "eval.scorecard_missing_metric"
_EVAL_INVALID = "eval.scorecard_invalid"


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(
    value: object,
    name: str,
    *,
    err_cls: type[BenchError | EvalError] = BenchError,
    code: str = _BENCH_INVALID,
) -> str:
    if type(value) is not str or not value.strip():
        raise err_cls(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise err_cls(f"{name} contains a lone UTF-8 surrogate", code=code) from exc
    return value


def _req_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise BenchError(f"{name} must be a str, got {type(value).__name__}", code=_BENCH_INVALID)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BenchError(f"{name} contains a lone UTF-8 surrogate", code=_BENCH_INVALID) from exc
    return value


def _req_finite_float(
    value: object,
    name: str,
    *,
    err_cls: type[BenchError | EvalError] = BenchError,
    code: str = _BENCH_INVALID,
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise err_cls(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise err_cls(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise err_cls(f"{name} must be finite, got {value!r}", code=code)
    return _canon_zero(out)


def _req_comparator(value: object, name: str) -> Comparator:
    if type(value) is str:
        if value == ">=":
            return ">="
        if value == "<=":
            return "<="
        if value == ">":
            return ">"
        if value == "<":
            return "<"
        if value == "==":
            return "=="
    raise BenchError(
        f"{name} must be one of {COMPARATORS!r}, got {value!r}",
        code=_BENCH_INVALID,
    )


def _req_tier_kind(
    value: object,
    name: str,
    *,
    err_cls: type[BenchError | EvalError] = BenchError,
    code: str = _BENCH_INVALID,
) -> TierKind:
    if type(value) is str:
        if value == "fresh_sealed":
            return "fresh_sealed"
        if value == "regression_only":
            return "regression_only"
        if value == "standalone_check":
            return "standalone_check"
        if value == "efficiency":
            return "efficiency"
    raise err_cls(
        f"{name} must be one of {TIER_KINDS!r}, got {value!r}",
        code=code,
    )


# --------------------------------------------------------------------------- Gate & Scorecard


@dataclass(frozen=True)
class GateCriterion:
    """Single immutable pass/fail gate criterion inside a :class:`PreRegisteredScorecard`."""

    gate_id: str
    description: str
    metric_name: str
    threshold: float
    comparator: Comparator
    tier_kind: TierKind

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "gate_id", _req_nonempty_str(self.gate_id, "GateCriterion.gate_id")
        )
        object.__setattr__(
            self, "description", _req_nonempty_str(self.description, "GateCriterion.description")
        )
        object.__setattr__(
            self, "metric_name", _req_nonempty_str(self.metric_name, "GateCriterion.metric_name")
        )
        object.__setattr__(
            self, "threshold", _req_finite_float(self.threshold, "GateCriterion.threshold")
        )
        object.__setattr__(
            self, "comparator", _req_comparator(self.comparator, "GateCriterion.comparator")
        )
        object.__setattr__(
            self, "tier_kind", _req_tier_kind(self.tier_kind, "GateCriterion.tier_kind")
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "comparator": self.comparator,
            "description": self.description,
            "gate_id": self.gate_id,
            "metric_name": self.metric_name,
            "threshold": self.threshold,
            "tier_kind": self.tier_kind,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> GateCriterion:
        expected = {"comparator", "description", "gate_id", "metric_name", "threshold", "tier_kind"}
        if not isinstance(data, Mapping) or set(data.keys()) != expected:
            raise BenchError(
                f"GateCriterion JSON must have exact keys {sorted(expected)}",
                code=_BENCH_INVALID,
            )
        return cls(
            gate_id=data["gate_id"],
            description=data["description"],
            metric_name=data["metric_name"],
            threshold=data["threshold"],
            comparator=data["comparator"],
            tier_kind=data["tier_kind"],
        )


class PreRegisteredScorecard:
    """Locked immutable table of pre-registered :class:`GateCriterion` items with a canonical
    SHA-256 :attr:`registration_digest`. Refuses any modification after registration."""

    __slots__ = (
        "_description",
        "_gates",
        "_locked",
        "_registration_digest",
        "_scorecard_id",
        "_version",
    )

    _scorecard_id: str
    _gates: tuple[GateCriterion, ...]
    _description: str
    _version: str
    _registration_digest: str
    _locked: bool

    def __init__(
        self,
        scorecard_id: str,
        gates: Sequence[GateCriterion],
        *,
        description: str = "",
        version: str = "1.0",
    ) -> None:
        sid = _req_nonempty_str(scorecard_id, "scorecard_id")
        desc = _req_str(description, "description")
        ver = _req_nonempty_str(version, "version")
        if isinstance(gates, str | bytes) or not isinstance(gates, Sequence) or len(gates) == 0:
            raise BenchError(
                "PreRegisteredScorecard.gates must be a non-empty sequence of GateCriterion",
                code=_BENCH_INVALID,
            )
        norm_gates: list[GateCriterion] = []
        seen_ids: set[str] = set()
        for idx, g in enumerate(gates):
            if not isinstance(g, GateCriterion):
                raise BenchError(
                    f"gates[{idx}] must be a GateCriterion, got {type(g).__name__}",
                    code=_BENCH_INVALID,
                )
            if g.gate_id in seen_ids:
                raise BenchError(
                    f"duplicate gate_id {g.gate_id!r} in PreRegisteredScorecard",
                    code=_BENCH_INVALID,
                )
            seen_ids.add(g.gate_id)
            norm_gates.append(g)

        gate_tuple = tuple(norm_gates)
        payload = {
            "description": desc,
            "gates": [g.to_json() for g in gate_tuple],
            "scorecard_id": sid,
            "version": ver,
        }
        digest = canonical_digest(payload)

        object.__setattr__(self, "_scorecard_id", sid)
        object.__setattr__(self, "_gates", gate_tuple)
        object.__setattr__(self, "_description", desc)
        object.__setattr__(self, "_version", ver)
        object.__setattr__(self, "_registration_digest", digest)
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        raise BenchError(
            f"PreRegisteredScorecard is locked after registration; cannot modify {name!r}",
            code=_BENCH_IMMUTABLE,
        )

    def __delattr__(self, name: str) -> None:
        raise BenchError(
            f"PreRegisteredScorecard is locked after registration; cannot delete {name!r}",
            code=_BENCH_IMMUTABLE,
        )

    @property
    def scorecard_id(self) -> str:
        val: str = self._scorecard_id
        return val

    @property
    def gates(self) -> tuple[GateCriterion, ...]:
        val: tuple[GateCriterion, ...] = self._gates
        return val

    @property
    def description(self) -> str:
        val: str = self._description
        return val

    @property
    def version(self) -> str:
        val: str = self._version
        return val

    @property
    def registration_digest(self) -> str:
        val: str = self._registration_digest
        return val

    def _canonical_body(self) -> dict[str, Any]:
        return {
            "description": self._description,
            "gates": [g.to_json() for g in self._gates],
            "scorecard_id": self._scorecard_id,
            "version": self._version,
        }

    def verify_integrity(self) -> None:
        """Recompute canonical digest and refuse tampered scorecards."""
        try:
            if (
                type(self._scorecard_id) is not str
                or type(self._description) is not str
                or type(self._version) is not str
                or type(self._registration_digest) is not str
                or not isinstance(self._gates, tuple)
                or len(self._gates) == 0
                or not all(isinstance(g, GateCriterion) for g in self._gates)
            ):
                raise BenchError(
                    "PreRegisteredScorecard fields were tampered with", code=_BENCH_TAMPERED
                )
            recomputed = canonical_digest(self._canonical_body())
        except BenchError:
            raise
        except Exception as exc:
            raise BenchError(
                f"PreRegisteredScorecard integrity check failed: {exc}",
                code=_BENCH_TAMPERED,
            ) from exc
        if recomputed != self._registration_digest:
            raise BenchError(
                f"PreRegisteredScorecard digest mismatch: expected {self._registration_digest}, "
                f"recomputed {recomputed}",
                code=_BENCH_TAMPERED,
            )

    def to_json(self) -> dict[str, Any]:
        self.verify_integrity()
        body = self._canonical_body()
        body["registration_digest"] = self._registration_digest
        return body

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PreRegisteredScorecard):
            return NotImplemented
        return (
            self._scorecard_id == other._scorecard_id
            and self._description == other._description
            and self._version == other._version
            and self._gates == other._gates
            and self._registration_digest == other._registration_digest
        )

    def __hash__(self) -> int:
        return hash(self._registration_digest)

    def __repr__(self) -> str:
        return (
            f"PreRegisteredScorecard(scorecard_id={self._scorecard_id!r}, "
            f"n_gates={len(self._gates)}, digest={self._registration_digest[:12]!r})"
        )


# --------------------------------------------------------------------------- Evaluation & Reports


@dataclass(frozen=True)
class GateOutcome:
    """Verbatim evaluation record for a single :class:`GateCriterion`."""

    gate: GateCriterion
    observed: float
    observed_tier: TierKind
    passed: bool
    margin: float

    def to_json(self) -> dict[str, Any]:
        return {
            "gate": self.gate.to_json(),
            "margin": self.margin,
            "observed": self.observed,
            "observed_tier": self.observed_tier,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ScorecardReport:
    """Immutable report preserving every passed and failed gate verbatim and separating
    ``fresh_sealed`` gates from ``regression_only`` gates."""

    scorecard_id: str
    registration_digest: str
    outcomes: tuple[GateOutcome, ...]
    passed_gates: tuple[GateOutcome, ...]
    failed_gates: tuple[GateOutcome, ...]
    fresh_sealed_gates: tuple[GateOutcome, ...]
    regression_only_gates: tuple[GateOutcome, ...]
    fresh_sealed_all_passed: bool
    regression_only_all_passed: bool
    pass_count: int
    total_gates: int
    all_passed: bool
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "failed_gates": [o.to_json() for o in self.failed_gates],
            "fresh_sealed_all_passed": self.fresh_sealed_all_passed,
            "fresh_sealed_gates": [o.to_json() for o in self.fresh_sealed_gates],
            "outcomes": [o.to_json() for o in self.outcomes],
            "pass_count": self.pass_count,
            "passed_gates": [o.to_json() for o in self.passed_gates],
            "registration_digest": self.registration_digest,
            "regression_only_all_passed": self.regression_only_all_passed,
            "regression_only_gates": [o.to_json() for o in self.regression_only_gates],
            "report_digest": self.report_digest,
            "scorecard_id": self.scorecard_id,
            "total_gates": self.total_gates,
        }

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())


def _compare_metric(
    observed: float, comparator: Comparator, threshold: float
) -> tuple[bool, float]:
    diff = observed - threshold
    if not math.isfinite(diff):
        raise EvalError(
            f"metric comparison ({observed!r} {comparator} {threshold!r}) overflowed float64",
            code=_EVAL_INVALID,
        )
    if comparator == ">=":
        return observed >= threshold, _canon_zero(diff)
    if comparator == ">":
        return observed > threshold, _canon_zero(diff)
    if comparator == "<=":
        return observed <= threshold, _canon_zero(-diff)
    if comparator == "<":
        return observed < threshold, _canon_zero(-diff)
    return observed == threshold, _canon_zero(-abs(diff))


def evaluate_scorecard(
    scorecard: PreRegisteredScorecard,
    observed_metrics: Mapping[str, float],
    *,
    tier_labels: Mapping[str, str],
) -> ScorecardReport:
    """Evaluate a locked :class:`PreRegisteredScorecard` against ``observed_metrics``.

    Strictly enforces tier separation: scoring any ``"fresh_sealed"`` gate with a
    ``"regression_only"`` (or any non-matching tier) metric raises
    :class:`~arah.errors.EvalError` with code ``"eval.scorecard_tier_mismatch"``.
    Every failed gate is preserved verbatim in the returned :class:`ScorecardReport`.
    """
    if not isinstance(scorecard, PreRegisteredScorecard):
        raise BenchError(
            f"scorecard must be a PreRegisteredScorecard, got {type(scorecard).__name__}",
            code=_BENCH_INVALID,
        )
    scorecard.verify_integrity()
    if not isinstance(observed_metrics, Mapping):
        raise BenchError(
            f"observed_metrics must be a Mapping, got {type(observed_metrics).__name__}",
            code=_BENCH_INVALID,
        )
    if not isinstance(tier_labels, Mapping):
        raise BenchError(
            f"tier_labels must be a Mapping, got {type(tier_labels).__name__}",
            code=_BENCH_INVALID,
        )

    outcomes: list[GateOutcome] = []
    for gate in scorecard.gates:
        m_name = gate.metric_name
        if m_name not in observed_metrics:
            raise EvalError(
                f"gate {gate.gate_id!r} requires metric {m_name!r}, which is missing from "
                "observed_metrics",
                code=_EVAL_MISSING_METRIC,
            )
        if m_name not in tier_labels:
            raise EvalError(
                f"gate {gate.gate_id!r} requires a tier label for metric {m_name!r}",
                code=_EVAL_TIER_MISMATCH,
            )
        obs_tier = _req_tier_kind(
            tier_labels[m_name],
            f"tier_labels[{m_name!r}]",
            err_cls=EvalError,
            code=_EVAL_TIER_MISMATCH,
        )
        if obs_tier != gate.tier_kind:
            raise EvalError(
                f"gate {gate.gate_id!r} ({m_name!r}) requires tier {gate.tier_kind!r}, "
                f"but observed metric was labeled {obs_tier!r}",
                code=_EVAL_TIER_MISMATCH,
            )
        obs_val = _req_finite_float(
            observed_metrics[m_name],
            f"observed_metrics[{m_name!r}]",
            err_cls=EvalError,
            code=_EVAL_INVALID,
        )
        passed, margin = _compare_metric(obs_val, gate.comparator, gate.threshold)
        outcomes.append(
            GateOutcome(
                gate=gate,
                observed=obs_val,
                observed_tier=obs_tier,
                passed=passed,
                margin=margin,
            )
        )

    outcome_tuple = tuple(outcomes)
    passed_tuple = tuple(o for o in outcome_tuple if o.passed)
    failed_tuple = tuple(o for o in outcome_tuple if not o.passed)
    fresh_tuple = tuple(o for o in outcome_tuple if o.gate.tier_kind == "fresh_sealed")
    reg_tuple = tuple(o for o in outcome_tuple if o.gate.tier_kind == "regression_only")

    fresh_ok = all(o.passed for o in fresh_tuple)
    reg_ok = all(o.passed for o in reg_tuple)
    pass_count = len(passed_tuple)
    total_gates = len(outcome_tuple)
    all_passed = len(failed_tuple) == 0

    digest_payload = {
        "all_passed": all_passed,
        "outcomes": [o.to_json() for o in outcome_tuple],
        "pass_count": pass_count,
        "registration_digest": scorecard.registration_digest,
        "scorecard_id": scorecard.scorecard_id,
        "total_gates": total_gates,
    }
    report_digest = canonical_digest(digest_payload)

    return ScorecardReport(
        scorecard_id=scorecard.scorecard_id,
        registration_digest=scorecard.registration_digest,
        outcomes=outcome_tuple,
        passed_gates=passed_tuple,
        failed_gates=failed_tuple,
        fresh_sealed_gates=fresh_tuple,
        regression_only_gates=reg_tuple,
        fresh_sealed_all_passed=fresh_ok,
        regression_only_all_passed=reg_ok,
        pass_count=pass_count,
        total_gates=total_gates,
        all_passed=all_passed,
        report_digest=report_digest,
    )
