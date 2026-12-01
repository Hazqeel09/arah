"""Tests for immutable pre-registered multi-gate scorecards (arah.bench.scorecard)."""

from __future__ import annotations

import math

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.bench.scorecard import (
    GateCriterion,
    GateOutcome,
    PreRegisteredScorecard,
    ScorecardReport,
    evaluate_scorecard,
)
from arah.errors import BenchError, EvalError


def _sample_gates() -> tuple[GateCriterion, ...]:
    return (
        GateCriterion(
            gate_id="g_inf_gain",
            description="Must beat inference-only baseline on fresh sealed holdout",
            metric_name="marginal_gain_over_inference_only",
            threshold=0.05,
            comparator=">=",
            tier_kind="fresh_sealed",
        ),
        GateCriterion(
            gate_id="g_null_fcr",
            description="Zero false commits on null noise benchmark",
            metric_name="null_false_commit_rate",
            threshold=0.0,
            comparator="==",
            tier_kind="fresh_sealed",
        ),
        GateCriterion(
            gate_id="g_reg_floor",
            description="Regression-only floor must remain >= 0.8",
            metric_name="regression_accuracy",
            threshold=0.8,
            comparator=">=",
            tier_kind="regression_only",
        ),
        GateCriterion(
            gate_id="g_transport",
            description="Transport failure rate strictly below 0.1",
            metric_name="transport_failure_rate",
            threshold=0.1,
            comparator="<",
            tier_kind="standalone_check",
        ),
        GateCriterion(
            gate_id="g_polish",
            description="Mean polish steps <= 10",
            metric_name="mean_polish_steps",
            threshold=10.0,
            comparator="<=",
            tier_kind="efficiency",
        ),
    )


class TestScorecardRegistrationAndImmutability:
    def test_registration_digest_and_immutability(self) -> None:
        gates = _sample_gates()
        card = PreRegisteredScorecard(
            scorecard_id="arah-bench-v1",
            gates=gates,
            description="Pre-registered release gates",
        )
        assert len(card.registration_digest) == 64
        card.verify_integrity()

        # Reconstructing identically produces exact same digest
        card2 = PreRegisteredScorecard(
            scorecard_id="arah-bench-v1",
            gates=list(gates),  # type: ignore[arg-type]
            description="Pre-registered release gates",
        )
        assert card.registration_digest == card2.registration_digest
        assert canonical_dumps(card.to_json()) == canonical_dumps(card2.to_json())

        # Mutating after registration is strictly refused
        with pytest.raises(BenchError):
            card.gates = ()  # type: ignore[misc]
        with pytest.raises(BenchError):
            card.scorecard_id = "tampered"  # type: ignore[misc]
        with pytest.raises(BenchError):
            del card.gates  # type: ignore[misc]

        # Even low-level object.__setattr__ tampering is caught by verify_integrity()
        object.__setattr__(card2, "_gates", gates[:1])
        with pytest.raises(BenchError, match=r"tamper|digest") as ei_t1:
            card2.verify_integrity()
        assert ei_t1.value.code == "bench.scorecard_tampered"
        # Tampered scorecard is NOT equal to original even though _registration_digest matches!
        assert card2 != card
        assert card != card2

        # Replacing _gates with non-GateCriterion or unserializable fields raises BenchError
        card3 = PreRegisteredScorecard(
            scorecard_id="arah-bench-v1",
            gates=gates,
            description="Pre-registered release gates",
        )
        object.__setattr__(card3, "_gates", ("not_a_gate",))
        with pytest.raises(BenchError) as ei_t2:
            card3.verify_integrity()
        assert ei_t2.value.code == "bench.scorecard_tampered"
        assert card3 != card

        card4 = PreRegisteredScorecard(
            scorecard_id="arah-bench-v1",
            gates=gates,
            description="Pre-registered release gates",
        )
        object.__setattr__(card4, "_description", object())
        with pytest.raises(BenchError) as ei_t3:
            card4.verify_integrity()
        assert ei_t3.value.code == "bench.scorecard_tampered"
        assert card4 != card

    def test_negative_zero_canonicalized_in_threshold(self) -> None:
        g1 = GateCriterion("g1", "desc", "m", -0.0, ">=", "fresh_sealed")
        g2 = GateCriterion("g1", "desc", "m", 0.0, ">=", "fresh_sealed")
        assert g1.threshold == 0.0
        assert not math.copysign(1.0, g1.threshold) < 0
        assert g1 == g2
        assert canonical_dumps(g1.to_json()) == canonical_dumps(g2.to_json())

    @pytest.mark.parametrize(
        "bad_thresh",
        [True, False, float("nan"), float("inf"), float("-inf"), 1 + 2j, 10**400, "0.5", None],
    )
    def test_reject_invalid_thresholds(self, bad_thresh: object) -> None:
        with pytest.raises(BenchError):
            GateCriterion("g", "d", "m", bad_thresh, ">=", "fresh_sealed")  # type: ignore[arg-type]

    def test_reject_bad_gates_and_duplicates(self) -> None:
        with pytest.raises(BenchError):
            PreRegisteredScorecard("sc", ())
        g = GateCriterion("dup", "d", "m", 0.5, ">=", "fresh_sealed")
        with pytest.raises(BenchError, match="duplicate"):
            PreRegisteredScorecard("sc", (g, g))
        with pytest.raises(BenchError):
            GateCriterion("", "d", "m", 0.5, ">=", "fresh_sealed")
        with pytest.raises(BenchError):
            GateCriterion("g", "d", "m", 0.5, "!=", "fresh_sealed")  # type: ignore[arg-type]
        with pytest.raises(BenchError):
            GateCriterion("g", "d", "m", 0.5, ">=", "practice")  # type: ignore[arg-type]


class TestEvaluateScorecard:
    def test_all_pass_and_tier_separation(self) -> None:
        card = PreRegisteredScorecard("sc-1", _sample_gates())
        observed = {
            "marginal_gain_over_inference_only": 0.12,
            "null_false_commit_rate": -0.0,
            "regression_accuracy": 0.91,
            "transport_failure_rate": 0.02,
            "mean_polish_steps": 4.0,
        }
        tiers = {
            "marginal_gain_over_inference_only": "fresh_sealed",
            "null_false_commit_rate": "fresh_sealed",
            "regression_accuracy": "regression_only",
            "transport_failure_rate": "standalone_check",
            "mean_polish_steps": "efficiency",
        }
        report = evaluate_scorecard(card, observed, tier_labels=tiers)
        assert isinstance(report, ScorecardReport)
        assert report.all_passed is True
        assert report.pass_count == 5
        assert report.total_gates == 5
        assert len(report.passed_gates) == 5
        assert len(report.failed_gates) == 0
        assert len(report.fresh_sealed_gates) == 2
        assert len(report.regression_only_gates) == 1
        assert report.fresh_sealed_all_passed is True
        assert report.regression_only_all_passed is True
        # Canonical JSON round-trip works
        raw = report.to_canonical_json()
        assert canonical_loads(raw) == report.to_json()

    def test_refuses_fresh_sealed_gate_scored_with_regression_only_metric(self) -> None:
        card = PreRegisteredScorecard("sc-tier", _sample_gates())
        observed = {
            "marginal_gain_over_inference_only": 0.25,
            "null_false_commit_rate": 0.0,
            "regression_accuracy": 0.9,
            "transport_failure_rate": 0.0,
            "mean_polish_steps": 0.0,
        }
        bad_tiers = {
            "marginal_gain_over_inference_only": "regression_only",  # FORBIDDEN!
            "null_false_commit_rate": "fresh_sealed",
            "regression_accuracy": "regression_only",
            "transport_failure_rate": "standalone_check",
            "mean_polish_steps": "efficiency",
        }
        with pytest.raises(EvalError) as exc_info:
            evaluate_scorecard(card, observed, tier_labels=bad_tiers)
        assert exc_info.value.code == "eval.scorecard_tier_mismatch"

    def test_every_failed_gate_kept_verbatim(self) -> None:
        card = PreRegisteredScorecard("sc-fail", _sample_gates())
        observed = {
            "marginal_gain_over_inference_only": 0.01,  # FAIL (< 0.05)
            "null_false_commit_rate": 0.25,  # FAIL (!= 0.0)
            "regression_accuracy": 0.95,  # PASS
            "transport_failure_rate": 0.1,  # FAIL (strict < 0.1)
            "mean_polish_steps": 10.0,  # PASS (<= 10.0)
        }
        tiers = {
            "marginal_gain_over_inference_only": "fresh_sealed",
            "null_false_commit_rate": "fresh_sealed",
            "regression_accuracy": "regression_only",
            "transport_failure_rate": "standalone_check",
            "mean_polish_steps": "efficiency",
        }
        report = evaluate_scorecard(card, observed, tier_labels=tiers)
        assert report.all_passed is False
        assert report.pass_count == 2
        assert report.total_gates == 5
        assert report.fresh_sealed_all_passed is False
        assert report.regression_only_all_passed is True
        failed_ids = [o.gate.gate_id for o in report.failed_gates]
        assert failed_ids == ["g_inf_gain", "g_null_fcr", "g_transport"]
        assert all(isinstance(o, GateOutcome) and not o.passed for o in report.failed_gates)
        # Verbatim gate descriptions and thresholds preserved in canonical JSON
        js = report.to_json()
        assert len(js["failed_gates"]) == 3
        assert js["failed_gates"][0]["gate"]["description"] == _sample_gates()[0].description

    @pytest.mark.parametrize(
        "bad_val",
        [True, float("nan"), float("inf"), 1 + 1j, 10**400, "bad"],
    )
    def test_reject_invalid_observed_metric_values(self, bad_val: object) -> None:
        g = GateCriterion("g1", "d", "m", 0.5, ">", "fresh_sealed")
        card = PreRegisteredScorecard("sc", (g,))
        with pytest.raises((BenchError, EvalError)):
            evaluate_scorecard(card, {"m": bad_val}, tier_labels={"m": "fresh_sealed"})  # type: ignore[dict-item]
