"""Tests for competing-hypothesis diagnostic experiment planner (src/arah/cap/planner.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from arah._canonical import canonical_loads
from arah.cap import (
    DiagnosticExperiment,
    ExperimentRecommendation,
    Hypothesis,
    plan_diagnostic_experiment,
)
from arah.errors import CapacityError
from arah.eval.sequential import CascadeStage, smith_cascade_order, voi_stopping_bound


def _entropy_bits(probs: dict[str, float]) -> float:
    return -sum(p * math.log2(p) for p in probs.values() if p > 0.0)


class TestDiagnosticPlanner:
    def test_exact_shannon_info_gain_and_bayesian_posteriors(self) -> None:
        # Unnormalized priors (2, 2) -> (0.5, 0.5)
        hyps = [
            Hypothesis("underfitting_head", 2.0, "Linear head underfits frozen features"),
            Hypothesis("representation_limited", 2.0, "Representation lacks signal"),
        ]
        # Perfect binary discriminator -> 1.0 bit of mutual information
        exp_perfect = DiagnosticExperiment(
            name="nonlinear_probe",
            cost=0.01,
            pass_rate=0.5,
            likelihoods={"underfitting_head": 1.0, "representation_limited": 0.0},
            description="Train nonlinear probe on frozen features",
        )
        # Weak, expensive test
        exp_weak = DiagnosticExperiment(
            name="widen_2x",
            cost=0.02,
            pass_rate=0.8,
            likelihoods={"underfitting_head": 0.6, "representation_limited": 0.4},
            description="Widen model 2x",
        )
        rec = plan_diagnostic_experiment(
            hyps,
            [exp_weak, exp_perfect],
            current_gap_delta=0.0,
            prior_sigma=0.1,
            obs_noise_tau=0.05,
        )
        assert isinstance(rec, ExperimentRecommendation)
        assert rec.action == "run_experiment"
        assert rec.recommended_experiment == "nonlinear_probe"
        assert rec.expected_info_gain_bits == pytest.approx(1.0, abs=1e-12)
        assert rec.posterior_if_positive["underfitting_head"] == pytest.approx(1.0)
        assert rec.posterior_if_positive["representation_limited"] == pytest.approx(0.0)
        assert rec.posterior_if_negative["underfitting_head"] == pytest.approx(0.0)
        assert rec.posterior_if_negative["representation_limited"] == pytest.approx(1.0)

        # Verify Lean-verified VoI upper matches voi_stopping_bound
        expected_voi = voi_stopping_bound(0.1, 0.05, 0.0, 0.01).voi_upper
        assert rec.voi_upper == pytest.approx(expected_voi, rel=1e-12)

        # Verify Lean-verified Smith cascade order matches smith_cascade_order
        expected_cascade = smith_cascade_order(
            [
                CascadeStage("widen_2x", 0.02, 0.8),  # ratio = 0.10
                CascadeStage("nonlinear_probe", 0.01, 0.5),  # ratio = 0.02
            ]
        )
        assert rec.smith_ordered_cascade == tuple(s.name for s in expected_cascade.stages)
        assert rec.smith_ordered_cascade == ("nonlinear_probe", "widen_2x")

    def test_selects_by_info_gain_per_unit_cost(self) -> None:
        hyps = [
            Hypothesis("h1", 0.4, "cause 1"),
            Hypothesis("h2", 0.35, "cause 2"),
            Hypothesis("h3", 0.25, "cause 3"),
        ]
        # Slightly less total IG, but 10x cheaper -> much higher IG/cost
        cheap_good = DiagnosticExperiment(
            name="shift_audit",
            cost=0.002,
            pass_rate=0.4,
            likelihoods={"h1": 0.85, "h2": 0.20, "h3": 0.15},
        )
        expensive_slightly_better = DiagnosticExperiment(
            name="widen_2x",
            cost=0.03,
            pass_rate=0.7,
            likelihoods={"h1": 0.95, "h2": 0.10, "h3": 0.05},
        )
        rec = plan_diagnostic_experiment(
            hyps,
            [expensive_slightly_better, cheap_good],
            current_gap_delta=0.0,
            prior_sigma=0.2,
            obs_noise_tau=0.05,
        )
        assert rec.action == "run_experiment"
        assert rec.recommended_experiment == "shift_audit"

        # Verify mutual information matches H(H) - E[H(H | O)] exactly
        priors = {"h1": 0.4, "h2": 0.35, "h3": 0.25}
        p_pos = sum(priors[k] * cheap_good.likelihoods[k] for k in priors)
        p_neg = 1.0 - p_pos
        h_prior = _entropy_bits(priors)
        h_cond = p_pos * _entropy_bits(dict(rec.posterior_if_positive)) + p_neg * _entropy_bits(
            dict(rec.posterior_if_negative)
        )
        assert rec.expected_info_gain_bits == pytest.approx(h_prior - h_cond, abs=1e-12)
        assert sum(rec.posterior_if_positive.values()) == pytest.approx(1.0)
        assert sum(rec.posterior_if_negative.values()) == pytest.approx(1.0)

    def test_voi_stopping_bound_triggers_stop(self) -> None:
        hyps = [
            Hypothesis("h1", 0.5, "a"),
            Hypothesis("h2", 0.5, "b"),
        ]
        # With prior_sigma=0.1, obs_noise_tau=0.05, gap_delta=1.0, voi_upper is tiny (< 0.005)
        exps = [
            DiagnosticExperiment("expensive_test", 0.5, 0.5, {"h1": 0.99, "h2": 0.01}),
        ]
        rec = plan_diagnostic_experiment(
            hyps,
            exps,
            current_gap_delta=1.0,
            prior_sigma=0.1,
            obs_noise_tau=0.05,
        )
        assert rec.action == "stop"
        assert rec.recommended_experiment is None
        assert rec.voi_upper <= 0.5
        assert rec.expected_info_gain_bits == 0.0

    def test_uninformative_experiments_with_positive_voi_recommends_acquire_data(self) -> None:
        hyps = [
            Hypothesis("h1", 0.5, "a"),
            Hypothesis("h2", 0.5, "b"),
        ]
        # Identical likelihoods under both hypotheses -> 0.0 bits info gain
        exps = [
            DiagnosticExperiment("uninformative_probe", 0.001, 0.5, {"h1": 0.5, "h2": 0.5}),
        ]
        rec = plan_diagnostic_experiment(
            hyps,
            exps,
            current_gap_delta=0.0,
            prior_sigma=0.1,
            obs_noise_tau=0.05,
            min_info_gain_bits=0.02,
        )
        assert rec.action == "acquire_data"
        assert rec.recommended_experiment is None
        assert rec.expected_info_gain_bits == 0.0
        assert rec.voi_upper > 0.001

    def test_already_certain_prior_recommends_stop(self) -> None:
        hyps = [
            Hypothesis("h1", 1.0, "certain"),
            Hypothesis("h2", 0.0, "impossible"),
        ]
        exps = [
            DiagnosticExperiment("probe", 0.001, 0.5, {"h1": 0.9, "h2": 0.1}),
        ]
        rec = plan_diagnostic_experiment(hyps, exps, min_info_gain_bits=0.02)
        assert rec.action == "stop"
        assert rec.recommended_experiment is None
        assert rec.expected_info_gain_bits == 0.0

    def test_impossible_outcome_handled_without_zero_division(self) -> None:
        hyps = [
            Hypothesis("h1", 0.5, "a"),
            Hypothesis("h2", 0.5, "b"),
        ]
        # Always positive (p_neg == 0.0) -> 0 info gain, no ZeroDivisionError
        exps = [
            DiagnosticExperiment("always_pos", 0.001, 0.5, {"h1": 1.0, "h2": 1.0}),
        ]
        rec = plan_diagnostic_experiment(hyps, exps)
        assert rec.action == "acquire_data"
        assert rec.posterior_if_negative["h1"] == pytest.approx(0.5)

    def test_canonical_json_and_immutability(self) -> None:
        hyps = [Hypothesis("h1", 0.5, "a"), Hypothesis("h2", 0.5, "b")]
        exps = [DiagnosticExperiment("probe", 0.01, 0.5, {"h1": 0.9, "h2": 0.1})]
        rec = plan_diagnostic_experiment(hyps, exps, current_gap_delta=-0.0)
        with pytest.raises(TypeError):
            rec.posterior_if_positive["h1"] = 0.0  # type: ignore[index]
        text = rec.canonical_json()
        assert "-0x0.0p+0" not in text
        loaded = canonical_loads(text)
        assert loaded["recommended_experiment"] == "probe"
        assert len(rec.digest()) == 64


class TestPlannerValidation:
    @pytest.mark.parametrize(
        "bad",
        [True, False, np.bool_(True), float("nan"), float("inf"), 1 + 2j, 10**400, -0.1, "0.5"],
    )
    def test_hypothesis_rejects_bad_prior(self, bad: object) -> None:
        with pytest.raises(CapacityError):
            Hypothesis("h1", bad, "desc")  # type: ignore[arg-type]

    def test_experiment_rejects_bad_fields(self) -> None:
        with pytest.raises(CapacityError):
            DiagnosticExperiment("", 0.1, 0.5, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.0, 0.5, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", -1.0, 0.5, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.1, 0.0, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.1, 1.0, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.1, 0.5, {})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.1, 0.5, {"h1": 1.1})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e", 0.1, 0.5, {"h1": True})

    def test_plan_validation(self) -> None:
        h1 = Hypothesis("h1", 0.5, "a")
        h2 = Hypothesis("h2", 0.5, "b")
        e1 = DiagnosticExperiment("e1", 0.01, 0.5, {"h1": 0.9, "h2": 0.1})

        # Empty sequences
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([], [e1])
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [])
        # All-zero priors
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([Hypothesis("h1", 0.0, "a")], [e1])
        # Duplicate names
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, Hypothesis("h1", 0.5, "dup")], [e1])
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1, e1])
        # Missing likelihood for hypothesis
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment(
                [h1, h2],
                [DiagnosticExperiment("e_missing", 0.01, 0.5, {"h1": 0.9})],
            )
        # Bad scalar kwargs
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1], prior_sigma=0.0)
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1], obs_noise_tau=-0.1)
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1], current_gap_delta=-0.1)
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1], min_info_gain_bits=float("nan"))
        with pytest.raises(CapacityError):
            plan_diagnostic_experiment([h1, h2], [e1], current_gap_delta=10**400)

    def test_extreme_priors_and_voi_filters_expensive_experiment(self) -> None:
        for scale in (1e-300, 1e300):
            hyps = [Hypothesis("h1", scale, "a"), Hypothesis("h2", scale, "b")]
            # Expensive perfect test exceeds voi_upper (~0.0447), cheap test stays below voi_upper
            expensive = DiagnosticExperiment("expensive", 1.0, 0.5, {"h1": 1.0, "h2": 0.0})
            cheap = DiagnosticExperiment("cheap", 0.01, 0.5, {"h1": 0.9, "h2": 0.1})
            rec = plan_diagnostic_experiment(
                hyps,
                [expensive, cheap],
                current_gap_delta=0.0,
                prior_sigma=0.1,
                obs_noise_tau=0.05,
            )
            assert rec.action == "run_experiment"
            assert rec.recommended_experiment == "cheap"
            assert rec.posterior_if_positive["h1"] == pytest.approx(0.9)
            assert rec.posterior_if_positive["h2"] == pytest.approx(0.1)

        with pytest.raises(CapacityError):
            ExperimentRecommendation(
                action="run_experiment",
                recommended_experiment=None,
                expected_info_gain_bits=0.5,
                voi_upper=0.1,
                smith_ordered_cascade=("cheap",),
                posterior_if_positive={"h1": 0.5, "h2": 0.5},
                posterior_if_negative={"h1": 0.5, "h2": 0.5},
                rationale="inconsistent",
            )
        with pytest.raises(CapacityError):
            ExperimentRecommendation(
                action="stop",
                recommended_experiment="cheap",
                expected_info_gain_bits=0.0,
                voi_upper=0.0,
                smith_ordered_cascade=("cheap",),
                posterior_if_positive={"h1": 0.5, "h2": 0.5},
                posterior_if_negative={"h1": 0.5, "h2": 0.5},
                rationale="inconsistent",
            )

    def test_log_efficiency_ranking_when_ig_over_cost_exceeds_f64_max(self) -> None:
        hyps = [Hypothesis("h1", 0.5, "a"), Hypothesis("h2", 0.5, "b")]
        # e1: IG = 1.0 bit, cost = 5e-309 -> IG/cost = 2e308 (overflows float64)
        e1 = DiagnosticExperiment("e1", 5e-309, 0.5, {"h1": 1.0, "h2": 0.0})
        # e2: IG ~ 0.50 bit, cost = 1e-320 -> IG/cost ~ 5e319 (overflows float64, 10^11x better)
        e2 = DiagnosticExperiment("e2", 1e-320, 0.5, {"h1": 0.89, "h2": 0.11})
        for order in ([e1, e2], [e2, e1]):
            rec = plan_diagnostic_experiment(hyps, order, prior_sigma=0.1, obs_noise_tau=0.05)
            assert rec.action == "run_experiment"
            assert rec.recommended_experiment == "e2"
            assert rec.expected_info_gain_bits == pytest.approx(0.50, abs=0.02)
            assert canonical_loads(rec.canonical_json())["recommended_experiment"] == "e2"

        # Zero-IG experiment gets -inf log-efficiency and loses to any positive-IG experiment
        e_zero = DiagnosticExperiment("e_zero", 1e-320, 0.5, {"h1": 0.5, "h2": 0.5})
        e_pos = DiagnosticExperiment("e_pos", 1e-3, 0.5, {"h1": 0.8, "h2": 0.2})
        rec2 = plan_diagnostic_experiment(
            hyps, [e_zero, e_pos], min_info_gain_bits=0.0, prior_sigma=0.1, obs_noise_tau=0.05
        )
        assert rec2.action == "run_experiment"
        assert rec2.recommended_experiment == "e_pos"

    def test_prob_mapping_rejects_colliding_keys_after_strip(self) -> None:
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e1", 0.01, 0.5, {"h1": 0.1, " h1 ": 0.9})
        with pytest.raises(CapacityError):
            ExperimentRecommendation(
                action="stop",
                recommended_experiment=None,
                expected_info_gain_bits=0.0,
                voi_upper=0.0,
                smith_ordered_cascade=("e1",),
                posterior_if_positive={"h1": 0.1, " h1 ": 0.9},
                posterior_if_negative={"h1": 1.0},
                rationale="dup key",
            )

    def test_certain_prior_stops_even_with_zero_min_info_gain(self) -> None:
        hyps = [Hypothesis("h1", 1.0, "certain"), Hypothesis("h2", 0.0, "impossible")]
        exps = [DiagnosticExperiment("probe", 0.001, 0.5, {"h1": 0.9, "h2": 0.1})]
        rec = plan_diagnostic_experiment(hyps, exps, min_info_gain_bits=0.0)
        assert rec.action == "stop"
        assert rec.recommended_experiment is None
        assert rec.expected_info_gain_bits == 0.0

        # Single hypothesis is also certain (H(H) == 0.0)
        rec_single = plan_diagnostic_experiment(
            [Hypothesis("only", 1.0)],
            [DiagnosticExperiment("probe", 0.001, 0.5, {"only": 0.8})],
            min_info_gain_bits=0.0,
        )
        assert rec_single.action == "stop"
        assert rec_single.recommended_experiment is None

    def test_smith_cascade_order_rescales_extreme_costs(self) -> None:
        hyps = [Hypothesis("h1", 0.5), Hypothesis("h2", 0.5)]
        # Both have cost=1e308; without rescaling both ratios overflow to +inf
        # Exact ratios: lo_pass = 1e308 / 0.5 < hi_pass = 1e308 / 0.1
        hi_pass = DiagnosticExperiment("hi_pass", 1e308, 0.9, {"h1": 0.9, "h2": 0.1})
        lo_pass = DiagnosticExperiment("lo_pass", 1e308, 0.5, {"h1": 0.9, "h2": 0.1})
        rec = plan_diagnostic_experiment(hyps, [hi_pass, lo_pass])
        assert rec.smith_ordered_cascade == ("lo_pass", "hi_pass")

        # Also test full-range mixed extreme costs (subnormal alongside 1e308)
        tiny = DiagnosticExperiment("tiny", 5e-324, 0.9, {"h1": 0.9, "h2": 0.1})
        rec_mixed = plan_diagnostic_experiment(hyps, [hi_pass, lo_pass, tiny])
        assert rec_mixed.smith_ordered_cascade == ("tiny", "lo_pass", "hi_pass")

    def test_smith_cascade_order_preserves_mantissa_precision_under_extreme_span(self) -> None:
        hyps = [Hypothesis("h1", 0.5), Hypothesis("h2", 0.5)]
        lik = {"h1": 0.9, "h2": 0.1}

        # Reproducer A: shifting to subnormal would round 1.4e-305 and 1.0e-305 to the same float
        s1_a = DiagnosticExperiment("s1_40pct_more_expensive", 1.4e-305, 0.5, lik)
        s2_a = DiagnosticExperiment("s2_cheaper", 1.0e-305, 0.5, lik)
        big_a = DiagnosticExperiment("big", 1e308, 0.5, lik)
        rec_a = plan_diagnostic_experiment(hyps, [s1_a, s2_a, big_a])
        assert rec_a.smith_ordered_cascade == ("s2_cheaper", "s1_40pct_more_expensive", "big")

        # Reproducer B: shifting 1e-10 into subnormal range would erase a 1e-6 relative difference
        s1_b = DiagnosticExperiment("s1_more_exp", 1e-10 * (1.0 + 1e-6), 0.5, lik)
        s2_b = DiagnosticExperiment("s2_cheaper", 1e-10, 0.5, lik)
        big_b = DiagnosticExperiment("big", 1e308, 0.5, lik)
        rec_b = plan_diagnostic_experiment(hyps, [s1_b, s2_b, big_b])
        assert rec_b.smith_ordered_cascade == ("s2_cheaper", "s1_more_exp", "big")

        # Full-span fallback (k_min > k_max): exact rational ordering down to 1 ULP
        tiny = DiagnosticExperiment("tiny", 5e-324, 0.5, lik)
        u_hi = DiagnosticExperiment("u_hi", math.nextafter(1.0, math.inf), 0.5, lik)
        u_lo = DiagnosticExperiment("u_lo", 1.0, 0.5, lik)
        rec_ulp = plan_diagnostic_experiment(hyps, [big_a, u_hi, u_lo, tiny])
        assert rec_ulp.smith_ordered_cascade == ("tiny", "u_lo", "u_hi", "big")

    def test_rejects_lone_utf16_surrogates(self) -> None:
        surrogate = "bad\ud800str"
        with pytest.raises(CapacityError):
            Hypothesis(surrogate, 0.5)
        with pytest.raises(CapacityError):
            Hypothesis("h1", 0.5, description=surrogate)
        with pytest.raises(CapacityError):
            DiagnosticExperiment(surrogate, 0.01, 0.5, {"h1": 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e1", 0.01, 0.5, {surrogate: 0.5})
        with pytest.raises(CapacityError):
            DiagnosticExperiment("e1", 0.01, 0.5, {"h1": 0.5}, description=surrogate)
        with pytest.raises(CapacityError):
            ExperimentRecommendation(
                action="stop",
                recommended_experiment=None,
                expected_info_gain_bits=0.0,
                voi_upper=0.0,
                smith_ordered_cascade=("e1",),
                posterior_if_positive={"h1": 1.0},
                posterior_if_negative={"h1": 1.0},
                rationale=surrogate,
            )
        with pytest.raises(CapacityError):
            ExperimentRecommendation(
                action="stop",
                recommended_experiment=None,
                expected_info_gain_bits=0.0,
                voi_upper=0.0,
                smith_ordered_cascade=(surrogate,),
                posterior_if_positive={"h1": 1.0},
                posterior_if_negative={"h1": 1.0},
                rationale="ok",
            )
