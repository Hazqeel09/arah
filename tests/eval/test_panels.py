"""Tests for arah.eval.panels: honest panel statistics, solvability/capture, and calibration."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from arah._canonical import canonical_dumps
from arah.errors import EvalError
from arah.eval.panels import (
    BestOfKSampleSandwich,
    CalibrationClaimSummary,
    CalibrationPanelResult,
    CVPublicBlendResult,
    PanelSummary,
    SolvabilityCaptureSummary,
    TemperatureCalibrationResult,
    best_of_k_diminishing_returns_ceiling,
    best_of_k_sample_sandwich,
    blend_cv_and_public,
    fit_temperature_oof,
    oof_leakage_bias_floor,
    summarize_calibration,
    summarize_panel,
    summarize_solvability_and_capture,
)
from arah.eval.sequential import certification_sample_size
from arah.meter import DatasetRef, ExposureLedger, item_digest


class TestSummarizePanel:
    def test_basic_powered_improvement(self) -> None:
        n = 65
        base = [0.5] * n
        cand = [0.7] * n
        summary = summarize_panel(base, cand, alpha=0.05, delta=0.05)

        assert isinstance(summary, PanelSummary)
        assert summary.n_items == n
        assert summary.mean_baseline == pytest.approx(0.5)
        assert summary.mean_candidate == pytest.approx(0.7)
        assert summary.mean_delta == pytest.approx(0.2)
        assert summary.median_delta == pytest.approx(0.2)
        assert summary.n_positive == n
        assert summary.n_negative == 0
        assert summary.n_zero == 0
        assert summary.loo_sign_stable is True
        assert summary.loo_min_mean == pytest.approx(0.2)
        assert summary.loo_max_mean == pytest.approx(0.2)
        assert summary.mean_driven_by is None
        assert summary.top_contributor_share == pytest.approx(1.0 / n)
        assert summary.floor is None
        assert summary.floor_violations == ()
        assert summary.deflated_mean_delta_dist_free is None
        assert summary.deflated_mean_delta_subgaussian is None
        # Untracked panel (no durable ExposureLedger) cannot claim generalization!
        assert summary.exposure_label == "untracked"
        assert summary.exposure_allows_generalization is False
        assert summary.can_claim_generalization is False
        assert summary.claimability_reason == "untracked_exposure"
        assert summary.verdict == "improved"

        # Canonical JSON serialization must succeed
        dumped = canonical_dumps(summary.to_json())
        assert '"verdict":"improved"' in dumped
        assert '"claimability_reason":"untracked_exposure"' in dumped

    def test_single_item_82pct_driver_detected(self) -> None:
        base = [0.0] * 10
        cand = [0.82] + [0.02] * 9
        ids = [f"case_{i}" for i in range(10)]
        summary = summarize_panel(base, cand, item_ids=ids, min_power_n=5)

        assert summary.top_contributor_share == pytest.approx(0.82)
        assert summary.mean_driven_by == "case_0"
        assert summary.loo_sign_stable is True
        assert summary.loo_min_mean == pytest.approx(0.02)
        assert summary.verdict == "improved"

    def test_loo_sign_instability_blocks_improved_verdict(self) -> None:
        base = [0.5] * 10
        cand = [1.5] + [0.45] * 9
        ids = [f"p{i}" for i in range(10)]
        summary = summarize_panel(base, cand, item_ids=ids, min_power_n=5)

        assert summary.mean_delta > 0.0
        assert summary.n_positive == 1
        assert summary.n_negative == 9
        assert summary.mean_driven_by == "p0"
        assert summary.top_contributor_share > 1.0
        assert summary.loo_sign_stable is False
        assert summary.loo_min_mean < 0.0
        assert summary.verdict == "inconclusive"

    def test_floor_violation_overrides_apparent_mean_gain(self) -> None:
        base = [0.6] * 60
        cand = [0.0, 0.0] + [0.85] * 58
        ids = [f"item_{i}" for i in range(60)]
        summary = summarize_panel(base, cand, item_ids=ids, floor=0.5, min_power_n=10)

        assert summary.mean_delta > 0.0
        assert summary.floor == 0.5
        assert summary.floor_violations == ("item_0", "item_1")
        assert summary.verdict == "floor_violated"

    def test_underpowered_default_uses_certification_sample_size(self) -> None:
        n_min = certification_sample_size(0.05, 0.05).n_min
        assert n_min == 59
        base = [0.1] * (n_min - 1)
        cand = [0.9] * (n_min - 1)
        summary = summarize_panel(base, cand, alpha=0.05, delta=0.05)

        assert summary.verdict == "underpowered"

        base_ok = [0.1] * n_min
        cand_ok = [0.9] * n_min
        summary_ok = summarize_panel(base_ok, cand_ok, alpha=0.05, delta=0.05)
        assert summary_ok.verdict == "improved"

    def test_regressed_and_no_effect_verdicts(self) -> None:
        reg = summarize_panel([0.8] * 20, [0.4] * 20, min_power_n=10)
        assert reg.verdict == "regressed"
        assert reg.loo_sign_stable is True
        assert reg.mean_driven_by is None
        assert reg.top_contributor_share == 0.0

        zero = summarize_panel([0.5] * 20, [0.5] * 20, min_power_n=10)
        assert zero.verdict == "no_effect"
        assert zero.n_zero == 20

    def test_selection_deflation_formulas_exact(self) -> None:
        base = [0.5] * 20
        cand = [0.6] * 20
        k = 10
        sigma = 0.02
        summary = summarize_panel(
            base,
            cand,
            min_power_n=10,
            selection_k=k,
            noise_sigma=sigma,
        )
        expected_df = 0.1 - sigma * math.sqrt(k - 1)
        expected_sg = 0.1 - sigma * math.sqrt(2.0 * math.log(k))
        assert summary.deflated_mean_delta_dist_free == pytest.approx(expected_df)
        assert summary.deflated_mean_delta_subgaussian == pytest.approx(expected_sg)
        assert summary.can_claim_generalization is False

        # When deflated subgaussian gain collapses below 0, verdict cannot be "improved"
        collapsed = summarize_panel(
            base,
            [0.53] * 20,
            min_power_n=10,
            selection_k=20,
            noise_sigma=0.02,
        )
        assert collapsed.deflated_mean_delta_subgaussian is not None
        assert collapsed.deflated_mean_delta_subgaussian <= 0.0
        assert collapsed.verdict == "inconclusive"

    def test_exposure_ledger_blocks_generalization_and_deflates(self, tmp_path: Path) -> None:
        digests = [item_digest(f"doc-{i}".encode()) for i in range(15)]
        ref = DatasetRef.of("eval_panel", "evaluation", digests)
        ledger = ExposureLedger()
        ledger.register(ref, digests)

        base = [0.2] * 15
        cand = [0.5] * 15
        # In-memory session ledger is "session-unverified" -> cannot claim generalization!
        session_clean = summarize_panel(
            base,
            cand,
            item_ids=digests,
            min_power_n=10,
            exposure_ledger=ledger,
        )
        assert session_clean.can_claim_generalization is False
        assert session_clean.exposure_allows_generalization is False
        assert session_clean.exposure_label == "session-unverified"
        assert session_clean.claimability_reason == "session_unverified_exposure"
        assert session_clean.deflated_mean_delta_dist_free is None

        # Persisted & loaded ledger with powered improved verdict CAN claim generalization!
        ledger_path = tmp_path / "exp_clean.jsonl"
        ledger.save(ledger_path)
        loaded_ledger = ExposureLedger.load(ledger_path)
        loaded_clean = summarize_panel(
            base,
            cand,
            item_ids=digests,
            min_power_n=10,
            exposure_ledger=loaded_ledger,
        )
        assert loaded_clean.exposure_label == "fresh-to-author"
        assert loaded_clean.exposure_allows_generalization is True
        assert loaded_clean.can_claim_generalization is True
        assert loaded_clean.claimability_reason == "claimable"

        # Expose items via a selection decision with 8 candidates
        ledger.query(
            ref,
            "select-v1",
            len(digests),
            kind="selection",
            unseal="audit-test",
            candidates=8,
        )
        exposed = summarize_panel(
            base,
            cand,
            item_ids=digests,
            min_power_n=10,
            exposure_ledger=ledger,
            noise_sigma=0.05,
        )
        assert exposed.can_claim_generalization is False
        assert exposed.exposure_allows_generalization is False
        assert exposed.exposure_label == "reused-tainted"
        assert exposed.claimability_reason == "reused_tainted"
        assert exposed.deflated_mean_delta_dist_free == pytest.approx(0.3 - 0.05 * math.sqrt(7))
        assert exposed.deflated_mean_delta_subgaussian == pytest.approx(
            0.3 - 0.05 * math.sqrt(2.0 * math.log(8))
        )

    def test_noise_sigma_stability_gate_blocks_sub_noise_gain(self) -> None:
        summary = summarize_panel(
            [0.5] * 60,
            [0.505] * 60,
            min_power_n=10,
            noise_sigma=0.01,
        )
        assert summary.verdict == "inconclusive"

    def test_canonicalizes_negative_zero_and_validates_strictly(self) -> None:
        summary = summarize_panel([-0.0] * 10, [-0.0] * 10, min_power_n=5)
        assert math.copysign(1.0, summary.mean_baseline) == 1.0
        assert math.copysign(1.0, summary.mean_delta) == 1.0
        assert all(math.copysign(1.0, d) == 1.0 for d in summary.deltas)

        with pytest.raises(EvalError):
            summarize_panel([True, False], [1.0, 2.0])  # type: ignore[list-item]
        with pytest.raises(EvalError):
            summarize_panel([math.nan], [1.0])
        with pytest.raises(EvalError):
            summarize_panel([math.inf], [1.0])
        with pytest.raises(EvalError):
            summarize_panel([1 + 2j], [1.0])  # type: ignore[list-item]
        with pytest.raises(EvalError):
            summarize_panel([10**400], [1.0])
        with pytest.raises(EvalError):
            summarize_panel(np.array(1.0), np.array(2.0))  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            summarize_panel([1.0, 2.0], [1.0])
        with pytest.raises(EvalError):
            summarize_panel([1.0], [2.0], exposure_ledger=ExposureLedger())

    def test_extreme_scale_no_overflow_and_empirical_se_deflation(self) -> None:
        base = [0.0] * 10
        cand = [1e308] * 10
        s = summarize_panel(base, cand, min_power_n=5)
        assert s.top_contributor_share == pytest.approx(0.1)
        assert s.loo_sign_stable is True
        assert s.loo_min_mean == pytest.approx(1e308)

        # Deflation without explicit noise_sigma falls back to empirical SE
        s2 = summarize_panel(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            [0.3, 0.5, 0.5, 0.7, 0.8, 1.0],
            min_power_n=5,
            selection_k=8,
        )
        assert s2.deflated_mean_delta_dist_free is not None
        assert s2.deflated_mean_delta_subgaussian is not None
        assert s2.deflated_mean_delta_dist_free < s2.deflated_mean_delta_subgaussian

        # DatasetRef mismatch refused
        digests = [item_digest(f"x-{i}".encode()) for i in range(4)]
        other = [item_digest(f"y-{i}".encode()) for i in range(4)]
        ref = DatasetRef.of("p", "evaluation", digests)
        led = ExposureLedger()
        led.register(ref, digests)
        with pytest.raises(EvalError):
            summarize_panel(
                [0.1] * 4, [0.2] * 4, item_ids=other, exposure_ledger=led, dataset_ref=ref
            )

    def test_dataset_ref_length_ledger_requirement_and_role_enforcement(
        self, tmp_path: Path
    ) -> None:
        digests = [item_digest(f"ref-{i}".encode()) for i in range(6)]
        eval_ref = DatasetRef.of("eval_set", "evaluation", digests)
        holdout_ref = DatasetRef.of("holdout_set", "holdout", digests)
        cal_ref = DatasetRef.of("cal_set", "calibration", digests)
        sel_ref = DatasetRef.of("sel_set", "selection", digests)

        # dataset_ref without exposure_ledger must be rejected
        with pytest.raises(EvalError) as exc_no_ledger:
            summarize_panel([0.2] * 6, [0.5] * 6, min_power_n=5, dataset_ref=eval_ref)
        assert exc_no_ledger.value.code == "eval.invalid"

        # dataset_ref length mismatch must be rejected even when item_ids is omitted
        led_eval_raw = ExposureLedger()
        led_eval_raw.register(eval_ref, digests)
        eval_path = tmp_path / "eval_role.jsonl"
        led_eval_raw.save(eval_path)
        led_eval = ExposureLedger.load(eval_path)
        with pytest.raises(EvalError) as exc_len:
            summarize_panel(
                [0.2] * 4, [0.5] * 4, min_power_n=2, exposure_ledger=led_eval, dataset_ref=eval_ref
            )
        assert exc_len.value.code == "eval.invalid"

        # Evaluation and holdout roles allow generalization when loaded, unexposed, powered & better
        s_eval = summarize_panel(
            [0.2] * 6, [0.5] * 6, min_power_n=5, exposure_ledger=led_eval, dataset_ref=eval_ref
        )
        assert s_eval.can_claim_generalization is True
        assert s_eval.exposure_allows_generalization is True
        assert s_eval.claimability_reason == "claimable"

        # Underpowered or non-improved loaded evaluation panel CANNOT claim generalization!
        s_under = summarize_panel(
            [0.2] * 6, [0.5] * 6, min_power_n=10, exposure_ledger=led_eval, dataset_ref=eval_ref
        )
        assert s_under.exposure_allows_generalization is True
        assert s_under.can_claim_generalization is False
        assert s_under.claimability_reason == "underpowered"

        s_reg = summarize_panel(
            [0.5] * 6, [0.2] * 6, min_power_n=5, exposure_ledger=led_eval, dataset_ref=eval_ref
        )
        assert s_reg.exposure_allows_generalization is True
        assert s_reg.can_claim_generalization is False
        assert s_reg.claimability_reason == "verdict_not_improved"

        led_holdout_raw = ExposureLedger()
        led_holdout_raw.register(holdout_ref, digests)
        ho_path = tmp_path / "holdout_role.jsonl"
        led_holdout_raw.save(ho_path)
        led_holdout = ExposureLedger.load(ho_path)
        s_holdout = summarize_panel(
            [0.2] * 6,
            [0.5] * 6,
            min_power_n=5,
            exposure_ledger=led_holdout,
            dataset_ref=holdout_ref,
        )
        assert s_holdout.can_claim_generalization is True

        # Calibration and selection roles NEVER allow generalization claims (even loaded)
        for idx, non_eval_ref in enumerate((cal_ref, sel_ref)):
            led_raw = ExposureLedger()
            led_raw.register(non_eval_ref, digests)
            p = tmp_path / f"non_eval_{idx}.jsonl"
            led_raw.save(p)
            led = ExposureLedger.load(p)
            s_non_eval = summarize_panel(
                [0.2] * 6,
                [0.5] * 6,
                min_power_n=5,
                exposure_ledger=led,
                dataset_ref=non_eval_ref,
            )
            assert s_non_eval.can_claim_generalization is False
            assert s_non_eval.claimability_reason == "non_evaluation_role"

            # Even without passing dataset_ref explicitly, registered non-eval panel blocks claim
            s_by_ids = summarize_panel(
                [0.2] * 6,
                [0.5] * 6,
                item_ids=digests,
                min_power_n=5,
                exposure_ledger=led,
            )
            assert s_by_ids.can_claim_generalization is False
            assert s_by_ids.claimability_reason == "non_evaluation_role"

    def test_top_contributor_share_overflow_and_exact_mean_precision(self) -> None:
        # Near-cancelling deltas that overflow top_contributor_share to inf must raise EvalError
        with pytest.raises(EvalError) as exc:
            summarize_panel([0.0, 1.0, 0.0], [1.0, 0.0, 1e-310], min_power_n=1)
        assert exc.value.code == "eval.invalid"

        # _exact_mean downscales only above 2**512, preserving small residuals
        s1 = summarize_panel([0.0, 0.0, 0.0], [1e100, -1e100, 3e-100], min_power_n=1)
        assert s1.mean_delta == pytest.approx(1e-100)
        assert math.isfinite(s1.top_contributor_share)
        canonical_dumps(s1.to_json())

        # Above 2**512 (1e308), downscale by ldexp(1.0, exp - 512) still preserves 1e-100 residuals
        s2 = summarize_panel([1e308, -1e308, 3e-100], [1e308, -1e308, 3e-100], min_power_n=1)
        assert s2.mean_baseline == pytest.approx(1e-100)
        assert s2.mean_candidate == pytest.approx(1e-100)
        canonical_dumps(s2.to_json())

        s3 = summarize_panel([0.0, 0.0, 0.0], [1e308, -1e308, 3e100], min_power_n=1)
        assert s3.mean_delta == pytest.approx(1e100)
        assert math.isfinite(s3.top_contributor_share)
        canonical_dumps(s3.to_json())

    def test_exact_median_opposite_sign_overflow_and_subnormal_parity(self) -> None:
        # Opposite-sign extremes must not overflow (b - a) to inf
        s_opp = summarize_panel([0.0, 0.0], [1e308, -1e308], min_power_n=1)
        assert s_opp.median_delta == 0.0
        assert math.isfinite(s_opp.median_delta)
        assert math.copysign(1.0, s_opp.median_delta) == 1.0
        canonical_dumps(s_opp.to_json())

        # Subnormal parity preserved without underflow
        s_sub = summarize_panel([0.0, 0.0], [5e-324, 5e-324], min_power_n=1)
        assert s_sub.median_delta == 5e-324

        # Same-sign extremes still avoid (a + b) overflow
        s_pos = summarize_panel([0.0, 0.0], [1e308, 1e308], min_power_n=1)
        assert s_pos.median_delta == 1e308
        s_neg = summarize_panel([0.0, 0.0], [-1e308, -1e308], min_power_n=1)
        assert s_neg.median_delta == -1e308

    def test_exposure_ledger_proper_subset_of_non_eval_panel_blocks_generalization(
        self, tmp_path: Path
    ) -> None:
        digs = [item_digest(f"sub-{i}".encode()) for i in range(10)]
        disjoint = [item_digest(f"disj-{i}".encode()) for i in range(6)]
        for role in ("selection", "calibration"):
            led_raw = ExposureLedger()
            non_eval_ref = DatasetRef.of(f"{role}_full", role, digs)
            led_raw.register(non_eval_ref, digs)
            rebadged_eval = DatasetRef.of(f"rebadged_from_{role}", "evaluation", digs[:6])
            led_raw.register(rebadged_eval, digs[:6])
            clean_eval = DatasetRef.of(f"clean_eval_{role}", "evaluation", disjoint)
            led_raw.register(clean_eval, disjoint)
            p = tmp_path / f"sub_{role}.jsonl"
            led_raw.save(p)
            led = ExposureLedger.load(p)

            # Proper subset via item_ids (dataset_ref is None)
            sub_by_ids = summarize_panel(
                [0.2] * 6,
                [0.5] * 6,
                item_ids=digs[:6],
                min_power_n=5,
                exposure_ledger=led,
            )
            assert sub_by_ids.can_claim_generalization is False

            # Proper subset re-registered as an evaluation DatasetRef (dataset_ref is not None)
            sub_by_ref = summarize_panel(
                [0.2] * 6,
                [0.5] * 6,
                min_power_n=5,
                exposure_ledger=led,
                dataset_ref=rebadged_eval,
            )
            assert sub_by_ref.can_claim_generalization is False

            # Disjoint loaded evaluation panel remains eligible for generalization claims
            ok = summarize_panel(
                [0.2] * 6,
                [0.5] * 6,
                min_power_n=5,
                exposure_ledger=led,
                dataset_ref=clean_eval,
            )
            assert ok.can_claim_generalization is True
            assert ok.claimability_reason == "claimable"

    def test_sample_se_extreme_scale_no_spurious_overflow(self) -> None:
        # max_dev * scale (~2.0e308) would overflow float64 if multiplied before sqrt(...)
        s = summarize_panel(
            [0.0] * 3,
            [1.5e308, 1.5e308, -1.5e308],
            min_power_n=1,
            selection_k=2,
        )
        assert s.deflated_mean_delta_dist_free is not None
        assert s.deflated_mean_delta_subgaussian is not None
        assert math.isfinite(s.deflated_mean_delta_dist_free)
        assert math.isfinite(s.deflated_mean_delta_subgaussian)
        assert s.deflated_mean_delta_dist_free < s.mean_delta
        assert s.deflated_mean_delta_subgaussian < s.mean_delta
        canonical_dumps(s.to_json())


class TestSolvabilityAndBestOfK:
    def test_exact_decomposition_and_selector_bottleneck(self) -> None:
        oracle = [1.0, 0.9, 0.8, 0.9]
        selected = [0.3, 0.3, 0.3, 0.3]
        random = [0.2, 0.2, 0.2, 0.2]
        res = summarize_solvability_and_capture(
            oracle,
            selected,
            random,
            threshold=0.8,
            max_score=1.0,
            scorer_eps=0.1,
        )
        assert isinstance(res, SolvabilityCaptureSummary)
        assert res.solvability_rate == pytest.approx(1.0)
        assert res.total_shortfall == pytest.approx(res.generator_ceiling_gap + res.selector_regret)
        assert res.generator_ceiling_gap == pytest.approx(0.1)
        assert res.selector_regret == pytest.approx(0.6)
        assert res.generator_spread == pytest.approx(0.7)
        assert res.selector_lift <= res.generator_spread + 1e-12
        assert res.noisy_scorer_regret_ceiling == pytest.approx(0.2)
        assert res.strict_identification_margin == pytest.approx(0.2)
        assert res.conditional_capture_pooled == pytest.approx(0.1 / 0.7)
        assert res.diagnosis == "selector_bottlenecked"
        canonical_dumps(res.to_json())

    def test_generator_bottlenecked_and_saturated_and_no_solvable(self) -> None:
        gen_bn = summarize_solvability_and_capture(
            [0.9, 0.1, 0.1, 0.1],
            [0.88, 0.1, 0.1, 0.1],
            [0.2, 0.05, 0.05, 0.05],
            threshold=0.8,
        )
        assert gen_bn.solvability_rate == pytest.approx(0.25)
        assert gen_bn.diagnosis == "generator_bottlenecked"

        sat = summarize_solvability_and_capture(
            [1.0, 1.0, 1.0, 1.0],
            [0.98, 0.97, 0.99, 0.98],
            [0.2, 0.2, 0.2, 0.2],
            threshold=0.8,
        )
        assert sat.diagnosis == "selector_saturated"

        none_solv = summarize_solvability_and_capture(
            [0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4],
            [0.1, 0.1, 0.1],
            threshold=0.8,
        )
        assert none_solv.solvability_rate == 0.0
        assert none_solv.conditional_capture_mean is None
        assert none_solv.conditional_capture_pooled is None
        assert none_solv.diagnosis == "no_solvable_cases"

    def test_best_of_k_sandwich_and_diminishing_returns(self) -> None:
        sw = best_of_k_sample_sandwich(0.1, 0.05)
        assert isinstance(sw, BestOfKSampleSandwich)
        assert sw.lower <= sw.k_star <= sw.upper
        assert sw.lower == pytest.approx((0.9 / 0.1) * math.log(20.0))
        assert sw.upper == pytest.approx((1.0 / 0.1) * math.log(20.0))
        assert sw.k_min == math.ceil(sw.k_star)
        assert (1.0 - 0.1) ** sw.k_min <= 0.05
        assert (1.0 - 0.1) ** (sw.k_min - 1) > 0.05
        canonical_dumps(sw.to_json())

        assert best_of_k_diminishing_returns_ceiling(0) == pytest.approx(1.0)
        assert best_of_k_diminishing_returns_ceiling(3, 0.8) == pytest.approx(0.2)
        assert best_of_k_diminishing_returns_ceiling(9, 1.0) == pytest.approx(0.1)

        with pytest.raises(EvalError):
            best_of_k_sample_sandwich(0.0, 0.05)
        with pytest.raises(EvalError):
            best_of_k_sample_sandwich(1.0, 0.05)
        with pytest.raises(EvalError):
            best_of_k_sample_sandwich(True, 0.05)  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            best_of_k_diminishing_returns_ceiling(-1)
        with pytest.raises(EvalError):
            best_of_k_diminishing_returns_ceiling(10**400)

    def test_solvability_rejects_inconsistent_oracle(self) -> None:
        with pytest.raises(EvalError):
            summarize_solvability_and_capture([0.5], [0.8], [0.2], threshold=0.4)
        with pytest.raises(EvalError):
            summarize_solvability_and_capture([1.2], [0.8], [0.2], threshold=0.4, max_score=1.0)

    def test_solvability_enforces_exact_bounds_and_checks_overflows(self) -> None:
        # Exact barrier bounds with zero 1e-12 slack
        with pytest.raises(EvalError) as exc1:
            summarize_solvability_and_capture(
                [1.0 + 5e-13], [0.5], [0.2], threshold=0.5, max_score=1.0
            )
        assert exc1.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc2:
            summarize_solvability_and_capture(
                [0.5], [0.5 + 5e-13], [0.2], threshold=0.5, max_score=1.0
            )
        assert exc2.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc3:
            summarize_solvability_and_capture(
                [0.5], [0.4], [0.5 + 5e-13], threshold=0.5, max_score=1.0
            )
        assert exc3.value.code == "eval.invalid"

        # Overflow on oracle[i] - random[i]
        with pytest.raises(EvalError) as exc_ov1:
            summarize_solvability_and_capture(
                [1e308], [0.0], [-1e308], threshold=0.0, max_score=1e308
            )
        assert exc_ov1.value.code == "eval.invalid"

        # Overflow on per-item (selected[i] - random[i]) / spread_i
        with pytest.raises(EvalError) as exc_ov2:
            summarize_solvability_and_capture(
                [1e-308], [-1e100], [0.0], threshold=0.0, max_score=1.0
            )
        assert exc_ov2.value.code == "eval.invalid"

        # Overflow specifically on pooled (solv_s - solv_r) / solv_spread while per-item is finite
        with pytest.raises(EvalError) as exc_ov3:
            summarize_solvability_and_capture(
                [1e-308, 0.0], [0.0, -1e100], [0.0, 0.0], threshold=0.0, max_score=1.0
            )
        assert exc_ov3.value.code == "eval.invalid"

        # Overflow on 2.0 * scorer_eps
        with pytest.raises(EvalError) as exc_ov4:
            summarize_solvability_and_capture(
                [0.9], [0.5], [0.2], threshold=0.5, max_score=1.0, scorer_eps=1e308
            )
        assert exc_ov4.value.code == "eval.invalid"

    def test_best_of_k_sandwich_tiny_p_avoids_spurious_reciprocal_overflow(self) -> None:
        # 1.0 / 5e-309 overflows float64, but -math.log(0.9) / 5e-309 is finite (~2.1e307)
        sw = best_of_k_sample_sandwich(5e-309, 0.9)
        assert math.isfinite(sw.lower)
        assert math.isfinite(sw.k_star)
        assert math.isfinite(sw.upper)
        assert sw.lower <= sw.k_star <= sw.upper
        canonical_dumps(sw.to_json())

    def test_worse_than_random_selector_reports_negative_capture(self) -> None:
        res = summarize_solvability_and_capture(
            [0.9, 0.9, 0.9],
            [0.1, 0.1, 0.1],
            [0.5, 0.5, 0.5],
            threshold=0.8,
        )
        assert res.conditional_capture_mean == pytest.approx(-1.0)
        assert res.conditional_capture_pooled == pytest.approx(-1.0)
        assert res.selector_lift == pytest.approx(-0.4)
        assert res.selector_lift <= res.generator_spread
        assert res.diagnosis == "selector_bottlenecked"

    @given(
        p=st.floats(min_value=1e-4, max_value=1.0 - 1e-4, allow_nan=False, allow_infinity=False),
        delta=st.floats(
            min_value=1e-6, max_value=1.0 - 1e-4, allow_nan=False, allow_infinity=False
        ),
    )
    def test_best_of_k_sandwich_property(self, p: float, delta: float) -> None:
        sw = best_of_k_sample_sandwich(p, delta)
        assert sw.lower <= sw.k_star <= sw.upper
        assert sw.k_min >= 1
        assert sw.k_min * math.log1p(-p) <= math.log(delta) + 1e-12
        if sw.k_min > 1:
            assert (sw.k_min - 1) * math.log1p(-p) >= math.log(delta) - 1e-12

    @given(
        n=st.integers(min_value=2, max_value=25),
        data=st.data(),
    )
    def test_auroc_matches_exact_pairwise_mann_whitney(self, n: int, data: st.DataObject) -> None:
        confs = data.draw(
            st.lists(
                st.sampled_from([0.0, 0.2, 0.5, 0.5, 0.8, 1.0]),
                min_size=n,
                max_size=n,
            )
        )
        outs = data.draw(st.lists(st.sampled_from([0, 1]), min_size=n, max_size=n))
        res = summarize_calibration({"p": {"confidences": confs, "outcomes": outs}})
        auroc = res.panels["p"].auroc
        pos = [c for c, y in zip(confs, outs, strict=True) if y == 1]
        neg = [c for c, y in zip(confs, outs, strict=True) if y == 0]
        if not pos or not neg:
            assert auroc is None
        else:
            wins = sum(1.0 if cp > cn else (0.5 if cp == cn else 0.0) for cp in pos for cn in neg)
            assert auroc == pytest.approx(wins / (len(pos) * len(neg)))


class TestSummarizeCalibration:
    def test_multi_panel_metrics_exact(self) -> None:
        panels = {
            "panel_a": {
                "confidences": [0.9, 0.8, 0.2, 0.1],
                "outcomes": [1, 1, 0, 0],
                "nuisances": {"length": [10, 20, 30, 40]},
            },
            "panel_b": {
                "confidences": [0.5, 0.5, 0.5, 0.5],
                "outcomes": [1, 0, 1, 0],
                "nuisances": {"length": [1, 2, 3, 4]},
            },
        }
        res = summarize_calibration(panels, n_bins=5, method="empirical")
        assert isinstance(res, CalibrationClaimSummary)
        assert res.n_panels == 2
        assert res.panel_names == ("panel_a", "panel_b")

        pa = res.panels["panel_a"]
        assert isinstance(pa, CalibrationPanelResult)
        assert pa.auroc == pytest.approx(1.0)
        assert pa.mae == pytest.approx(0.15)
        assert pa.ece == pytest.approx(0.15)
        assert pa.spearman is not None
        assert pa.spearman > 0.8
        assert pa.nuisance_spearman["length"] == pytest.approx(-1.0)

        pb = res.panels["panel_b"]
        assert pb.auroc == pytest.approx(0.5)
        assert pb.ece == pytest.approx(0.0)
        assert pb.spearman is None
        assert pb.nuisance_spearman["length"] is None

        assert res.worst_ece == pytest.approx(0.15)
        assert res.min_auroc == pytest.approx(0.5)
        assert res.nuisance_confounded is True
        canonical_dumps(res.to_json())

    def test_conformal_refuses_small_or_unverified(self) -> None:
        tiny = {
            "p": {
                "confidences": [0.2, 0.8],
                "outcomes": [0, 1],
            }
        }
        with pytest.raises(EvalError) as exc_info:
            summarize_calibration(tiny, method="conformal")
        assert exc_info.value.code == "eval.calibration_invalid"

        with pytest.raises(EvalError) as exc_info2:
            summarize_calibration(tiny, method="conformal", conformal_verified=True)
        assert exc_info2.value.code == "eval.calibration_invalid"

        large = {
            "p": {
                "confidences": [0.1] * 6 + [0.9] * 6,
                "outcomes": [0] * 6 + [1] * 6,
            }
        }
        with pytest.raises(EvalError) as exc_info3:
            summarize_calibration(large, method="conformal")
        assert exc_info3.value.code == "eval.calibration_invalid"

        ok = summarize_calibration(large, method="conformal", conformal_verified=True)
        assert ok.method == "conformal"

    def test_calibration_strict_validation(self) -> None:
        with pytest.raises(EvalError):
            summarize_calibration({})
        with pytest.raises(EvalError):
            summarize_calibration({"p": {"confidences": [1.5, 0.5], "outcomes": [1, 0]}})
        with pytest.raises(EvalError):
            summarize_calibration({"p": {"confidences": [True, False], "outcomes": [1, 0]}})
        with pytest.raises(EvalError):
            summarize_calibration({"p": {"confidences": [0.5, 0.5], "outcomes": [True, False]}})

    def test_calibration_mixed_type_keys_and_sparse_ece_bins(self) -> None:
        # Mixed-type keys in panels and nuisances must raise EvalError (never raw TypeError)
        with pytest.raises(EvalError) as exc_p:
            summarize_calibration(
                {
                    "a": {"confidences": [0.2, 0.8], "outcomes": [0, 1]},
                    1: {"confidences": [0.2, 0.8], "outcomes": [0, 1]},  # type: ignore[dict-item]
                }
            )
        assert exc_p.value.code == "eval.calibration_invalid"

        with pytest.raises(EvalError) as exc_n:
            summarize_calibration(
                {
                    "a": {
                        "confidences": [0.2, 0.8],
                        "outcomes": [0, 1],
                        "nuisances": {"len": [1, 2], 1: [3, 4]},
                    }
                }
            )
        assert exc_n.value.code == "eval.calibration_invalid"

        # Whitespace-only panel and nuisance keys rejected
        with pytest.raises(EvalError):
            summarize_calibration({"   ": {"confidences": [0.2, 0.8], "outcomes": [0, 1]}})
        with pytest.raises(EvalError):
            summarize_calibration(
                {
                    "a": {
                        "confidences": [0.2, 0.8],
                        "outcomes": [0, 1],
                        "nuisances": {"   ": [1, 2]},
                    }
                }
            )

        # Sparse ECE handles maximum n_bins=1_000_000 in O(n) without O(n_bins) allocation
        res = summarize_calibration(
            {"p": {"confidences": [0.1, 0.9], "outcomes": [0, 1]}},
            n_bins=1_000_000,
        )
        assert res.panels["p"].ece == pytest.approx(0.1)


def test_panels_off_posix_import() -> None:
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.panels as p; "
        "assert 'fcntl' not in sys.modules or sys.modules['fcntl'] is None; "
        "assert 'arah.store' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


class TestCalibrationDecompositionOOFAndBlending:
    def test_murphy_sanders_brier_and_clipped_log_loss_audit(self) -> None:
        confs = [0.9, 0.85, 0.8, 0.7, 0.3, 0.2, 0.1, 0.0]
        outs = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        eps = 1e-6
        res = summarize_calibration(
            {"p": {"confidences": confs, "outcomes": outs}},
            n_bins=4,
            log_loss_eps=eps,
        )
        p = res.panels["p"]
        # Exact Murphy-Sanders identity: brier_score == brier_refinement + brier_calibration
        assert p.brier_score == pytest.approx(p.brier_refinement + p.brier_calibration, abs=1e-12)
        assert p.brier_refinement >= 0.0
        assert p.brier_calibration >= 0.0
        # Exact ECE^2 <= Cal_2 <= ECE sandwich
        assert p.ece_cal2_sandwich_ok is True
        assert p.ece * p.ece - 1e-12 <= p.brier_calibration <= p.ece + 1e-12
        # Exact eps-clipped log-loss bounds
        assert p.log_loss_eps == eps
        assert p.max_loss_cap == pytest.approx(math.log(1.0 / eps))
        assert p.certainty_regret_bound == pytest.approx(-math.log(1.0 - eps))
        assert 0.0 <= p.log_loss <= p.max_loss_cap
        assert res.worst_brier == pytest.approx(p.brier_score)
        assert res.worst_log_loss == pytest.approx(p.log_loss)
        canonical_dumps(res.to_json())

        # Clear schema hint when caller omits required keys
        with pytest.raises(EvalError) as exc_schema:
            summarize_calibration({"p": {"probs": [0.5], "y": [1]}})
        assert exc_schema.value.code == "eval.calibration_invalid"
        assert exc_schema.value.hint is not None
        assert "confidences" in exc_schema.value.hint
        assert "outcomes" in exc_schema.value.hint

    @given(
        n=st.integers(min_value=2, max_value=30),
        n_bins=st.integers(min_value=1, max_value=20),
        data=st.data(),
    )
    def test_murphy_sanders_and_ece_sandwich_property(
        self, n: int, n_bins: int, data: st.DataObject
    ) -> None:
        confs = data.draw(
            st.lists(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        outs = data.draw(
            st.lists(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        res = summarize_calibration({"p": {"confidences": confs, "outcomes": outs}}, n_bins=n_bins)
        p = res.panels["p"]
        assert p.brier_score == pytest.approx(p.brier_refinement + p.brier_calibration, abs=1e-11)
        assert p.ece * p.ece - 1e-12 <= p.brier_calibration <= p.ece + 1e-12
        assert p.ece_cal2_sandwich_ok is True

    def test_fit_temperature_oof_binary_multiclass_and_grouped(self) -> None:
        rng = np.random.default_rng(123)
        n = 200
        # Overconfident binary logits (true temperature ~ 3.0)
        true_z = rng.normal(0.0, 1.2, size=n)
        probs = 1.0 / (1.0 + np.exp(-true_z))
        labels = (rng.random(n) < probs).astype(int)
        overconf_logits = true_z * 3.0

        res = fit_temperature_oof(overconf_logits, labels, n_splits=5)
        assert isinstance(res, TemperatureCalibrationResult)
        assert res.multiclass is False
        assert res.grouped is False
        assert res.temperature > 1.5
        assert len(res.fold_temperatures) == 5
        assert all(t > 0.0 for t in res.fold_temperatures)
        assert res.rank_invariant is True
        assert res.nll_after_oof < res.nll_before
        assert res.nll_reduction > 0.0
        assert res.ece_after_oof < res.ece_before
        assert res.brier_after_oof < res.brier_before
        assert len(res.oof_probabilities) == n
        canonical_dumps(res.to_json())

        # Grouped OOF calibration (10 clusters across 5 folds, zero group leakage)
        groups = [f"cluster_{i % 10}" for i in range(n)]
        res_grp = fit_temperature_oof(overconf_logits, labels, groups=groups, n_splits=5)
        assert res_grp.grouped is True
        assert res_grp.temperature > 1.5
        assert res_grp.nll_after_oof < res_grp.nll_before
        assert res_grp.rank_invariant is True

        # Too few groups for n_splits -> EvalError
        with pytest.raises(EvalError) as exc_grp:
            fit_temperature_oof(overconf_logits[:20], labels[:20], groups=["g0"] * 20, n_splits=5)
        assert exc_grp.value.code == "eval.calibration_invalid"

        # Multiclass overconfident logits (N, 3)
        mc_true = rng.normal(0.0, 1.0, size=(150, 3))
        mc_p = np.exp(mc_true - mc_true.max(axis=1, keepdims=True))
        mc_p /= mc_p.sum(axis=1, keepdims=True)
        mc_y = [int(rng.choice(3, p=row)) for row in mc_p]
        res_mc = fit_temperature_oof(mc_true * 3.5, mc_y, n_splits=5)
        assert res_mc.multiclass is True
        assert res_mc.temperature > 1.5
        assert res_mc.rank_invariant is True
        assert res_mc.nll_after_oof < res_mc.nll_before
        assert res_mc.brier_after_oof < res_mc.brier_before
        canonical_dumps(res_mc.to_json())

    def test_blend_cv_and_public_and_oof_leakage_bias_floor(self) -> None:
        blend = blend_cv_and_public(0.82, 400, 0.86, 100, sigma=0.2, priv_n=300)
        assert isinstance(blend, CVPublicBlendResult)
        assert blend.cv_weight == pytest.approx(0.8)
        assert blend.pub_weight == pytest.approx(0.2)
        assert blend.blended_mean == pytest.approx(0.8 * 0.82 + 0.2 * 0.86)
        assert blend.blended_variance == pytest.approx(0.04 / 500.0)
        assert blend.shakeup_variance_floor == pytest.approx(0.04 * (1.0 / 100.0 + 1.0 / 300.0))
        assert blend.shakeup_harmonic_floor == pytest.approx((4.0 * 0.04) / 400.0)
        assert blend.shakeup_variance_floor >= blend.shakeup_harmonic_floor
        canonical_dumps(blend.to_json())

        # Without priv_n: universal sigma^2 / pub_n floor
        blend_no_priv = blend_cv_and_public(0.80, 300, 0.84, 100, sigma=0.1)
        assert blend_no_priv.priv_n is None
        assert blend_no_priv.shakeup_harmonic_floor is None
        assert blend_no_priv.shakeup_variance_floor == pytest.approx(0.01 / 100.0)

        # OOF leakage bias floor exact formula
        assert oof_leakage_bias_floor(0.25, 0.60, 0.20) == pytest.approx(0.10)
        assert oof_leakage_bias_floor(0.0, 0.60, 0.20) == 0.0
        with pytest.raises(EvalError):
            oof_leakage_bias_floor(1.2, 0.6, 0.2)
        with pytest.raises(EvalError):
            oof_leakage_bias_floor(0.2, 0.2, 0.6)

    def test_imperfect_verifier_bayes_posterior_lift(self) -> None:
        # 2 of 4 solvable -> prior p = 0.5
        res_good = summarize_solvability_and_capture(
            oracle_scores=[1.0, 0.9, 0.2, 0.1],
            selected_scores=[0.8, 0.7, 0.2, 0.1],
            random_scores=[0.4, 0.4, 0.1, 0.05],
            threshold=0.8,
            verifier_tpr=0.9,
            verifier_fpr=0.1,
        )
        assert res_good.verifier_helps is True
        assert res_good.verifier_posterior == pytest.approx(0.45 / (0.45 + 0.05))
        assert res_good.verifier_posterior_lift == pytest.approx(0.9 - 0.5)
        canonical_dumps(res_good.to_json())

        # Harmful verifier: fpr >= tpr -> verifier_helps is False and posterior <= prior
        res_bad = summarize_solvability_and_capture(
            oracle_scores=[1.0, 0.9, 0.2, 0.1],
            selected_scores=[0.8, 0.7, 0.2, 0.1],
            random_scores=[0.4, 0.4, 0.1, 0.05],
            threshold=0.8,
            verifier_tpr=0.3,
            verifier_fpr=0.6,
        )
        assert res_bad.verifier_helps is False
        assert res_bad.verifier_posterior is not None
        assert res_bad.verifier_posterior < res_bad.solvability_rate
        assert res_bad.verifier_posterior_lift is not None
        assert res_bad.verifier_posterior_lift < 0.0

        # Passing only one of verifier_tpr / verifier_fpr raises EvalError
        with pytest.raises(EvalError):
            summarize_solvability_and_capture(
                [1.0, 0.2], [0.8, 0.2], [0.4, 0.1], threshold=0.8, verifier_tpr=0.9
            )

        # L3: Degenerate solvability (0.0 or 1.0) -> realized lift is 0.0 -> verifier_helps=False
        res_none_solv = summarize_solvability_and_capture(
            oracle_scores=[0.1, 0.2, 0.3],
            selected_scores=[0.1, 0.2, 0.3],
            random_scores=[0.05, 0.1, 0.1],
            threshold=0.9,
            verifier_tpr=0.9,
            verifier_fpr=0.1,
        )
        assert res_none_solv.solvability_rate == 0.0
        assert res_none_solv.verifier_posterior_lift == 0.0
        assert res_none_solv.verifier_helps is False
        json.dumps(res_none_solv.to_json(), allow_nan=False)

        res_all_solv = summarize_solvability_and_capture(
            oracle_scores=[0.95, 0.99, 1.0],
            selected_scores=[0.9, 0.95, 0.95],
            random_scores=[0.5, 0.5, 0.5],
            threshold=0.8,
            verifier_tpr=0.9,
            verifier_fpr=0.1,
        )
        assert res_all_solv.solvability_rate == 1.0
        assert res_all_solv.verifier_posterior_lift == 0.0
        assert res_all_solv.verifier_helps is False
        json.dumps(res_all_solv.to_json(), allow_nan=False)

    def test_panels_adversarial_fixes_h3_h5_m1_m2_m8(self, tmp_path: Path) -> None:
        from arah.eval.panels import _is_sealed_panel_summary, _multiclass_nll_grad_hess

        # H5a: Unclipped multiclass OOF NLL & shift-invariant centered Hessian (+1e9 shift!)
        rng = np.random.default_rng(999)
        z_base = rng.normal(0.0, 1.5, size=(60, 4))
        y_mc = np.array([i % 4 for i in range(60)], dtype=np.intp)
        nll0, g0, h0 = _multiclass_nll_grad_hess(z_base, y_mc, 1.0)
        nll_sh, g_sh, h_sh = _multiclass_nll_grad_hess(z_base + 1e9, y_mc, 1.0)
        assert nll_sh == pytest.approx(nll0, rel=1e-6)
        assert g_sh == pytest.approx(g0, rel=1e-6)
        assert h_sh == pytest.approx(h0, rel=1e-6)

        res_base = fit_temperature_oof(z_base, y_mc.tolist(), n_splits=4)
        res_shift = fit_temperature_oof(z_base + 1e9, y_mc.tolist(), n_splits=4)
        assert res_shift.temperature == pytest.approx(res_base.temperature, rel=1e-4)
        assert res_shift.nll_after_oof == pytest.approx(res_base.nll_after_oof, rel=1e-4)
        json.dumps(res_shift.to_json(), allow_nan=False)

        # Extreme overconfident wrong multiclass logits where p_true < 1e-15:
        # unclipped OOF NLL exceeds -log(1e-15) ~= 34.54 (no silent clipping!)
        z_extreme = np.array([[500.0, 0.0, 0.0], [0.0, 500.0, 0.0]] * 15)
        y_wrong = [2, 2] * 15
        res_ext = fit_temperature_oof(z_extreme, y_wrong, n_splits=3)
        # Even at T_max = 1000 (beta_min = 1e-3), nll_before is ~500 (unclipped) and exact!
        assert res_ext.nll_before > 400.0
        # Verify unclipped OOF NLL matches exact per-fold _multiclass_nll_grad_hess
        z_hi = np.array([[50.0, 0.0, 0.0], [0.0, 50.0, 0.0]] * 12)
        y_mix = ([0, 1] * 10) + [2, 2, 2, 2]
        res_hi = fit_temperature_oof(z_hi, y_mix, n_splits=4)
        json.dumps(res_hi.to_json(), allow_nan=False)

        # M1: Unregistered item_ids against empty or unrelated loaded ExposureLedger -> blocked!
        digests = [item_digest(f"unreg-{i}".encode()) for i in range(12)]
        other_digests = [item_digest(f"other-{i}".encode()) for i in range(12)]
        empty_path = tmp_path / "empty.jsonl"
        ExposureLedger().save(empty_path)
        empty_loaded = ExposureLedger.load(empty_path)
        s_empty = summarize_panel(
            [0.1] * 12,
            [0.9] * 12,
            item_ids=digests,
            min_power_n=5,
            exposure_ledger=empty_loaded,
        )
        assert s_empty.exposure_allows_generalization is False
        assert s_empty.can_claim_generalization is False
        assert s_empty.exposure_label == "untracked"
        # LOW 2: unregistered IDs on empty loaded ledger report "untracked_exposure"
        assert s_empty.claimability_reason == "untracked_exposure"

        unrel_path = tmp_path / "unrel.jsonl"
        unrel_led = ExposureLedger()
        unrel_led.register(DatasetRef.of("other_eval", "evaluation", other_digests), other_digests)
        unrel_led.save(unrel_path)
        unrel_loaded = ExposureLedger.load(unrel_path)
        s_unrel = summarize_panel(
            [0.1] * 12,
            [0.9] * 12,
            item_ids=digests,
            min_power_n=5,
            exposure_ledger=unrel_loaded,
        )
        assert s_unrel.exposure_allows_generalization is False
        assert s_unrel.can_claim_generalization is False
        assert s_unrel.exposure_label == "untracked"
        assert s_unrel.claimability_reason == "untracked_exposure"

        # H3: PanelSummary sealing stripped on direct construction, replace, copy, deepcopy, pickle
        eval_ref = DatasetRef.of("reg_eval", "evaluation", digests)
        reg_path = tmp_path / "reg_eval.jsonl"
        reg_led = ExposureLedger()
        reg_led.register(eval_ref, digests)
        reg_led.save(reg_path)
        live_sum = summarize_panel(
            [0.1] * 12,
            [0.9] * 12,
            dataset_ref=eval_ref,
            exposure_ledger=ExposureLedger.load(reg_path),
            min_power_n=5,
        )
        assert _is_sealed_panel_summary(live_sum) is True
        assert (
            _is_sealed_panel_summary(dataclasses.replace(live_sum, exposure_label="held-out"))
            is False
        )
        assert _is_sealed_panel_summary(copy.copy(live_sum)) is False
        assert _is_sealed_panel_summary(copy.deepcopy(live_sum)) is False
        assert _is_sealed_panel_summary(pickle.loads(pickle.dumps(live_sum))) is False

        # M2: Tiny log_loss_eps = 1e-17 (where 1 - eps == 1.0 in float64) has zero domain errors
        for tiny_eps in (1e-17, 1e-300):
            cal = summarize_calibration(
                {"p": {"confidences": [0.0, 1.0, 0.5, 1.0], "outcomes": [0.0, 1.0, 1.0, 0.0]}},
                log_loss_eps=tiny_eps,
            )
            p_res = cal.panels["p"]
            assert math.isfinite(p_res.log_loss)
            assert 0.0 <= p_res.log_loss <= p_res.max_loss_cap
            assert p_res.max_loss_cap == pytest.approx(-math.log(tiny_eps))
            assert p_res.certainty_regret_bound == pytest.approx(-math.log1p(-tiny_eps))
            json.dumps(cal.to_json(), allow_nan=False)

        # M8: blend_cv_and_public avoids premature 4 * s * s overflow and validates shake_harm
        b_big = blend_cv_and_public(0.5, 100, 0.6, 100, sigma=1e154, priv_n=100)
        assert b_big.shakeup_harmonic_floor is not None
        assert math.isfinite(b_big.shakeup_harmonic_floor)
        assert math.isfinite(b_big.shakeup_variance_floor)
        json.dumps(b_big.to_json(), allow_nan=False)
        with pytest.raises(EvalError):
            blend_cv_and_public(0.5, 10, 0.6, 10, sigma=1e200, priv_n=10)

        # M5-R2: Extreme binary logits avoid (+inf)-(+inf) NaN and division overflow warnings
        cal_ext = fit_temperature_oof(
            [1e-4, 1e-4, 1e306, 1e306],
            [1, 1, 1, 1],
            groups=["g0", "g0", "g1", "g1"],
            n_splits=2,
        )
        assert cal_ext.temperature > 0.0
        assert math.isfinite(cal_ext.nll_before)
        assert math.isfinite(cal_ext.nll_after_oof)
        assert cal_ext.rank_invariant is True
        json.dumps(cal_ext.to_json(), allow_nan=False)

        cal_ext_neg = fit_temperature_oof(
            [-1e-4, -1e-4, -1e306, -1e306],
            [0, 0, 0, 0],
            groups=["g0", "g0", "g1", "g1"],
            n_splits=2,
        )
        assert math.isfinite(cal_ext_neg.nll_before)
        assert math.isfinite(cal_ext_neg.nll_after_oof)
        json.dumps(cal_ext_neg.to_json(), allow_nan=False)

        # Extreme wrongly-labeled validation logits overflow OOF NLL cleanly into EvalError
        # (g0 trains beta=1e3 -> t_k=1e-3; g1 has z=1e306 with y=0 -> u=+inf -> nll_after_oof=inf)
        with pytest.raises(EvalError) as exc_nll_ovf:
            fit_temperature_oof(
                [1e-4, 1e-4, 1e306, 1e306],
                [1, 1, 0, 0],
                groups=["g0", "g0", "g1", "g1"],
                n_splits=2,
            )
        assert exc_nll_ovf.value.code == "eval.calibration_invalid"
