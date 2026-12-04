"""Comprehensive tests for experiment planning, information-theoretic sample floors,
CRN variance reduction, zero-sum Nash equilibria, and Renyi DP composition audits."""

from __future__ import annotations

import ast
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arah.donor.merge import optimal_correlated_fusion
from arah.errors import ComparisonError, EvalError, HoldoutError
from arah.eval.cache import PredictionCache
from arah.eval.compare import (
    CRNVarianceAudit,
    ZeroSumNashResult,
    audit_crn_variance_reduction,
    solve_zero_sum_nash_equilibrium,
)
from arah.eval.sequential import (
    CandidateStreamSpec,
    ExperimentPlanReport,
    ExperimentPreRegistration,
    MinimaxFloorReport,
    SampleFloorReport,
    chernoff_stein_sample_floor,
    fano_lecam_minimax_floor,
    plan_next_experiment,
)
from arah.eval.tiers import RenyiDPAuditResult, renyi_dp_composition_audit


def _assert_finite_json(obj: object) -> dict[str, object]:
    payload = obj.to_json()  # type: ignore[attr-defined]
    text = json.dumps(payload, allow_nan=False)
    decoded = json.loads(text)
    assert isinstance(decoded, dict)
    return decoded


# --------------------------------------------------------------------------- Sample Floors


class TestSampleFloors:
    def test_chernoff_stein_exact_asymmetric_and_symmetric(self) -> None:
        # Exact Gaussian separation: N(0, 1) vs N(0.5, 1) -> KL = 0.125, C = 0.03125
        delta_mu = 0.5
        kl = 0.5 * delta_mu * delta_mu
        ci = 0.125 * delta_mu * delta_mu
        rep = chernoff_stein_sample_floor(kl, alpha=0.05, beta=0.01, chernoff_information=ci)
        assert isinstance(rep, SampleFloorReport)
        assert rep.reachable is True
        assert rep.stein_min_samples == math.ceil(math.log(1.0 / 0.05) / kl)
        assert rep.beta_stein_min_samples == math.ceil(math.log(1.0 / 0.01) / kl)
        assert rep.chernoff_min_samples == math.ceil(math.log(1.0 / (2.0 * 0.01)) / ci)
        assert len(rep.digest) == 64
        _assert_finite_json(rep)

    def test_chernoff_stein_zero_kl_unreachable_finite_json(self) -> None:
        rep = chernoff_stein_sample_floor(0.0, alpha=0.05, beta=0.05)
        assert rep.reachable is False
        assert rep.stein_min_samples is None
        assert rep.beta_stein_min_samples is None
        assert rep.chernoff_min_samples is None
        _assert_finite_json(rep)

    def test_chernoff_stein_extreme_tiny_kl_and_validation(self) -> None:
        rep_tiny = chernoff_stein_sample_floor(1e-320, alpha=0.05)
        assert rep_tiny.reachable is True
        assert rep_tiny.stein_min_samples is not None
        assert rep_tiny.stein_min_samples > 10**300
        _assert_finite_json(rep_tiny)

        # C(P, Q) > D_KL(P || Q) is mathematically impossible -> reject (including kl == 0, ci > 0)
        with pytest.raises(EvalError):
            chernoff_stein_sample_floor(0.1, chernoff_information=0.2)
        with pytest.raises(EvalError):
            chernoff_stein_sample_floor(0.0, chernoff_information=1e-16)
        with pytest.raises(EvalError):
            chernoff_stein_sample_floor(0.0, chernoff_information=5e-324)
        rep_zero_both = chernoff_stein_sample_floor(0.0, chernoff_information=0.0)
        assert rep_zero_both.reachable is False
        assert rep_zero_both.chernoff_min_samples is None
        _assert_finite_json(rep_zero_both)
        with pytest.raises(EvalError):
            chernoff_stein_sample_floor(-0.1)

    def test_fano_lecam_minimax_floor_exact_bounds(self) -> None:
        # Fano multi-hypothesis bound (M = 64)
        rep_fano = fano_lecam_minimax_floor(
            num_hypotheses=64,
            mutual_information_per_sample=0.2,
            target_error=0.1,
            n_samples=15,
        )
        assert isinstance(rep_fano, MinimaxFloorReport)
        expected_fano = math.ceil((0.9 * math.log(64.0) - math.log(2.0)) / 0.2)
        assert rep_fano.fano_min_samples == expected_fano
        assert rep_fano.minimax_min_samples == expected_fano
        assert rep_fano.panel_powered is (expected_fano <= 15)
        assert rep_fano.fano_error_lower_bound is not None
        _assert_finite_json(rep_fano)

        # Le Cam Hellinger tensorization exact flip at n_min - 1 vs n_min
        h2 = 0.05
        delta = 0.1
        expected_h = math.ceil(-math.log(4.0 * delta * (1.0 - delta)) / (-2.0 * math.log1p(-h2)))
        rep_under = fano_lecam_minimax_floor(
            num_hypotheses=2,
            hellinger_sq_per_sample=h2,
            target_error=delta,
            n_samples=expected_h - 1,
        )
        rep_ok = fano_lecam_minimax_floor(
            num_hypotheses=2,
            hellinger_sq_per_sample=h2,
            target_error=delta,
            n_samples=expected_h,
        )
        assert rep_under.lecam_min_samples == expected_h
        assert rep_under.panel_powered is False
        assert rep_ok.panel_powered is True
        assert rep_under.lecam_error_lower_bound is not None
        assert rep_ok.lecam_error_lower_bound is not None
        assert rep_under.lecam_error_lower_bound > delta
        assert rep_ok.lecam_error_lower_bound <= delta + 1e-12
        _assert_finite_json(rep_ok)

        # TV subadditivity & KL Pinsker/BH
        rep_tv = fano_lecam_minimax_floor(
            num_hypotheses=2,
            tv_per_sample=0.04,
            target_error=0.1,
            n_samples=10,
        )
        assert rep_tv.lecam_min_samples == math.ceil(0.8 / 0.04)
        assert rep_tv.lecam_error_lower_bound == pytest.approx(0.5 * (1.0 - 0.4), rel=1e-12)
        _assert_finite_json(rep_tv)

        # Zero divergence -> unreachable, finite JSON
        rep_zero = fano_lecam_minimax_floor(
            num_hypotheses=8,
            kl_diameter_per_sample=0.0,
            target_error=0.1,
            n_samples=100,
        )
        assert rep_zero.reachable is False
        assert rep_zero.minimax_min_samples is None
        assert rep_zero.panel_powered is False
        _assert_finite_json(rep_zero)

        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(num_hypotheses=4)

    def test_fano_lecam_huge_ints_delta_near_half_and_inconsistent_divergences(self) -> None:
        # Arbitrary-precision huge integer counts must not trigger int->float OverflowError
        rep_huge = fano_lecam_minimax_floor(
            num_hypotheses=10**400,
            kl_diameter_per_sample=0.5,
            target_error=0.1,
            n_samples=10**400,
        )
        assert rep_huge.reachable is True
        assert rep_huge.fano_min_samples is not None
        expected_huge = math.ceil((0.9 * math.log(10**400) - math.log(2.0)) / 0.5)
        assert rep_huge.fano_min_samples == expected_huge
        assert rep_huge.panel_powered is True
        _assert_finite_json(rep_huge)

        # Cancellation-free Bretagnolle-Huber / Hellinger threshold near target_error = 0.5
        delta_near = 0.5 - 1e-9
        rep_near_kl = fano_lecam_minimax_floor(
            num_hypotheses=2,
            kl_diameter_per_sample=1e-18,
            target_error=delta_near,
        )
        expected_bh = math.ceil(-math.log1p(-((1.0 - 2.0 * delta_near) ** 2)) / 1e-18)
        expected_pinsker = math.ceil(2.0 * ((1.0 - 2.0 * delta_near) ** 2) / 1e-18)
        assert rep_near_kl.lecam_min_samples == max(expected_bh, expected_pinsker)
        assert rep_near_kl.lecam_min_samples >= 4
        _assert_finite_json(rep_near_kl)

        # Tiny target_error must avoid log1p(-1.0) domain errors
        rep_tiny_d = fano_lecam_minimax_floor(
            num_hypotheses=2,
            kl_diameter_per_sample=0.5,
            target_error=1e-20,
        )
        assert rep_tiny_d.lecam_min_samples is not None
        assert rep_tiny_d.lecam_min_samples > 80
        _assert_finite_json(rep_tiny_d)

        # Mathematically inconsistent divergence combinations must be rejected with EvalError
        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(
                num_hypotheses=4,
                mutual_information_per_sample=0.5,
                kl_diameter_per_sample=0.2,
            )
        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(
                num_hypotheses=4,
                kl_diameter_per_sample=0.0,
                tv_per_sample=0.1,
            )
        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(
                num_hypotheses=4,
                kl_diameter_per_sample=0.0,
                hellinger_sq_per_sample=0.1,
            )
        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(
                num_hypotheses=4,
                tv_per_sample=0.0,
                hellinger_sq_per_sample=0.1,
            )
        with pytest.raises(EvalError):
            fano_lecam_minimax_floor(
                num_hypotheses=4,
                kl_diameter_per_sample=10**400,  # type: ignore[arg-type]
            )


# --------------------------------------------------------------------------- Experiment Planner


class TestExperimentPlanner:
    def _orthogonal_basis(self, n: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(12345)
        raw = rng.normal(0.0, 1.0, size=(n, 3))
        raw -= raw.mean(axis=0, keepdims=True)
        q, _ = np.linalg.qr(raw)
        scale = math.sqrt(float(n - 1))
        return q[:, 0] * scale, q[:, 1] * scale, q[:, 2] * scale

    def test_correlated_replica_and_multistream_linear_trap_rejected(self) -> None:
        e1, e2, e_orth = self._orthogonal_basis(160)
        # Multi-stream linear combination: |rho(e_trap, e1)| = 0.707, |rho(e_trap, e2)| = 0.707
        # yet R^2_multi = 1.0 against span({e1, e2})!
        e_trap = 0.5 * e1 + 0.5 * e2
        e_replica = e1 * 1.0001 + 1e-4 * e_orth

        plan = plan_next_experiment(
            {"stream_a": e1, "stream_b": e2},
            [
                CandidateStreamSpec(
                    name="correlated_replica",
                    hardware_tier="local_gpu",
                    estimated_cost_usd=5.0,
                    estimated_wall_seconds=120.0,
                    pilot_errors=e_replica,
                    stream_family="correlated_replica",
                ),
                CandidateStreamSpec(
                    name="multistream_span_trap",
                    hardware_tier="remote_pod",
                    estimated_cost_usd=25.0,
                    estimated_wall_seconds=600.0,
                    pilot_errors=e_trap,
                ),
            ],
            dataset_digest="panel_span_trap_v1",
            value_per_unit_gain=100.0,
        )
        assert isinstance(plan, ExperimentPlanReport)
        assert isinstance(plan.preregistration, ExperimentPreRegistration)
        assert plan.selected_candidate is None
        assert plan.selected_verdict == "skip_correlated"
        assert plan.should_escalate_compute is False
        assert plan.ranked_execution_order == ()
        assert plan.cascade_plan is None

        audit_map = {a.candidate_name: a for a in plan.audits}
        trap_audit = audit_map["multistream_span_trap"]
        assert trap_audit.max_pairwise_abs_corr == pytest.approx(math.sqrt(0.5), abs=1e-6)
        assert trap_audit.r2_multi_baseline == pytest.approx(1.0, abs=1e-9)
        assert trap_audit.independence_ratio < 1e-9
        assert trap_audit.gls_variance_reduction == 0.0
        assert trap_audit.verdict == "skip_correlated"

        rep_audit = audit_map["correlated_replica"]
        assert rep_audit.verdict == "skip_correlated"
        assert rep_audit.independence_ratio < 0.01
        _assert_finite_json(plan)

    def test_cross_tier_routing_roi_ranking_and_cache_preservation(self, tmp_path: Path) -> None:
        e1, e2, e3 = self._orthogonal_basis(200)
        rng = np.random.default_rng(77)
        gt = rng.normal(5.0, 2.0, size=200)
        cache = PredictionCache(cache_dir=tmp_path)

        compute_calls = 0

        def _run_base() -> np.ndarray:
            nonlocal compute_calls
            compute_calls += 1
            return gt + e1

        _, base_entry, hit = cache.get_or_compute(
            _run_base,
            stream_name="cached_base",
            model_digest="model_base_v1",
            dataset_digest="dataset_200",
            hardware_tier="remote_pod",
            estimated_cost_usd=40.0,
        )
        assert hit is False
        assert compute_calls == 1

        candidates = [
            CandidateStreamSpec(
                name="cheap_cpu_prior",
                hardware_tier="cpu",
                estimated_cost_usd=0.25,
                estimated_wall_seconds=5.0,
                pilot_errors=e2,
                stream_family="physics_prior",
            ),
            CandidateStreamSpec(
                name="gpu_sensor_bridge",
                hardware_tier="local_gpu",
                estimated_cost_usd=4.0,
                estimated_wall_seconds=90.0,
                pilot_errors=e3,
                stream_family="sensor_modality",
            ),
            CandidateStreamSpec(
                name="pod_latent_transfer",
                hardware_tier="remote_pod",
                estimated_cost_usd=20.0,
                estimated_wall_seconds=900.0,
                pilot_errors=e2 * 0.9,
                stream_family="latent_transfer",
            ),
            CandidateStreamSpec(
                name="active_anchor_batch",
                hardware_tier="active_labeling",
                estimated_cost_usd=8.0,
                estimated_wall_seconds=300.0,
                pilot_errors=e3 * 0.85,
                stream_family="active_labels",
            ),
            CandidateStreamSpec(
                name="arch_excision",
                hardware_tier="architecture_surgery",
                estimated_cost_usd=3.0,
                estimated_wall_seconds=180.0,
                pilot_errors=e2 * 0.95,
                stream_family="modality_excision",
            ),
        ]

        plan = plan_next_experiment(
            None,
            candidates,
            dataset_digest="dataset_200",
            prediction_cache=cache,
            baseline_cache_keys=[base_entry.cache_key],
            ground_truth=gt,
            value_per_unit_gain=200.0,
            min_voi_roi=1.0,
        )
        # Cached baseline preserved with zero recomputation
        assert compute_calls == 1
        assert plan.cached_streams_preserved == ("cached_base",)
        assert plan.preregistration.baseline_digests["cached_base"] == base_entry.cache_key

        audit_map = {a.candidate_name: a for a in plan.audits}
        assert audit_map["cheap_cpu_prior"].verdict == "run_local_cpu"
        assert audit_map["gpu_sensor_bridge"].verdict == "escalate_local_gpu"
        assert audit_map["gpu_sensor_bridge"].next_lever == "fit_platonic_bridge"
        assert audit_map["pod_latent_transfer"].verdict == "launch_remote_pod"
        assert audit_map["pod_latent_transfer"].next_lever == "unlock_dark_memories"
        assert audit_map["active_anchor_batch"].verdict == "acquire_active_labels"
        assert audit_map["active_anchor_batch"].next_lever == "select_anchor_labeling_samples"
        assert audit_map["arch_excision"].verdict == "metamorphose_or_carve_architecture"
        assert audit_map["arch_excision"].next_lever == "excise_modality"

        # Highest ROI candidate (cheap CPU prior) ranked first -> no premature compute escalation
        assert plan.selected_candidate == "cheap_cpu_prior"
        assert plan.should_escalate_compute is False
        assert plan.cascade_plan is not None
        assert len(plan.ranked_execution_order) == 5

        # Single-stream GLS matches optimal_correlated_fusion exactly
        var_a = float(np.var(e1, ddof=1))
        var_b = float(np.var(e3, ddof=1))
        rho = float(np.corrcoef(e1, e3)[0, 1])
        fusion = optimal_correlated_fusion(var_a, var_b, rho)
        assert audit_map["gpu_sensor_bridge"].projected_gls_variance == pytest.approx(
            fusion.min_variance, rel=1e-11
        )

        # If only GPU candidate is offered, planner approves escalation
        plan_gpu = plan_next_experiment(
            {"cached_base": e1},
            [candidates[1]],
            dataset_digest="dataset_200",
            value_per_unit_gain=200.0,
        )
        assert plan_gpu.selected_candidate == "gpu_sensor_bridge"
        assert plan_gpu.selected_verdict == "escalate_local_gpu"
        assert plan_gpu.should_escalate_compute is True

        # Pre-registration digest is deterministic
        plan_gpu2 = plan_next_experiment(
            {"cached_base": e1},
            [candidates[1]],
            dataset_digest="dataset_200",
            value_per_unit_gain=200.0,
        )
        assert (
            plan_gpu.preregistration.preregistration_digest
            == plan_gpu2.preregistration.preregistration_digest
        )
        _assert_finite_json(plan)

    def test_underpowered_saturated_budget_and_prepilot_modes(self) -> None:
        e1, e2, _ = self._orthogonal_basis(120)

        # Underpowered panel (tiny min_detectable_effect on N=120)
        plan_under = plan_next_experiment(
            {"b0": e1},
            [
                CandidateStreamSpec(
                    name="orth_cand",
                    hardware_tier="cpu",
                    estimated_cost_usd=0.5,
                    estimated_wall_seconds=10.0,
                    pilot_errors=e2,
                )
            ],
            dataset_digest="d_under",
            value_per_unit_gain=50.0,
            min_detectable_effect=1e-3,
        )
        assert plan_under.audits[0].verdict == "underpowered_panel"
        assert plan_under.selected_candidate is None

        # VoI saturated (huge cost relative to gain)
        plan_sat = plan_next_experiment(
            {"b0": e1},
            [
                CandidateStreamSpec(
                    name="expensive_pod",
                    hardware_tier="remote_pod",
                    estimated_cost_usd=10_000.0,
                    estimated_wall_seconds=3600.0,
                    pilot_errors=e2,
                )
            ],
            dataset_digest="d_sat",
            value_per_unit_gain=10.0,
        )
        assert plan_sat.audits[0].verdict == "stop_voi_saturated"
        assert plan_sat.audits[0].voi_result.should_stop is True

        # Budget cap exceeded
        plan_bud = plan_next_experiment(
            {"b0": e1},
            [
                CandidateStreamSpec(
                    name="over_budget",
                    hardware_tier="remote_pod",
                    estimated_cost_usd=150.0,
                    estimated_wall_seconds=500.0,
                    pilot_errors=e2,
                )
            ],
            dataset_digest="d_bud",
            value_per_unit_gain=500.0,
            max_budget_usd=50.0,
        )
        assert plan_bud.audits[0].verdict == "exceeds_budget"

        # Pre-pilot planning (pilot_errors=None) matches optimal_correlated_fusion
        plan_pre = plan_next_experiment(
            {"b0": e1},
            [
                CandidateStreamSpec(
                    name="prepilot_gpu",
                    hardware_tier="local_gpu",
                    estimated_cost_usd=2.0,
                    estimated_wall_seconds=60.0,
                    pilot_errors=None,
                    prior_correlation_with_baseline=0.25,
                    expected_error_std=0.8,
                )
            ],
            dataset_digest="d_pre",
            value_per_unit_gain=100.0,
            primary_metric="rmse",
        )
        expected_fus = optimal_correlated_fusion(float(np.var(e1, ddof=1)), 0.64, 0.25)
        assert plan_pre.audits[0].has_pilot_errors is False
        assert plan_pre.audits[0].projected_gls_variance == pytest.approx(
            expected_fus.min_variance, rel=1e-12
        )
        assert plan_pre.audits[0].verdict == "escalate_local_gpu"
        _assert_finite_json(plan_pre)

    def test_planner_numerical_hardening_constants_and_extreme_scales(self) -> None:
        # Constant non-dyadic 0.1 and 1-ULP near-constants
        const_01 = np.full(32, 0.1, dtype=np.float64)
        plan_const = plan_next_experiment(
            {"c0": const_01},
            [
                CandidateStreamSpec(
                    name="c1",
                    hardware_tier="cpu",
                    estimated_cost_usd=0.0,
                    estimated_wall_seconds=1.0,
                    pilot_errors=const_01,
                )
            ],
            dataset_digest="d_const",
        )
        assert plan_const.baseline_gls_variance == 0.0
        assert plan_const.audits[0].verdict == "skip_correlated"
        _assert_finite_json(plan_const)

        # Extreme scales 1e-100 and 1e100
        e1, e2, _ = self._orthogonal_basis(64)
        for scale in (1e-100, 1e100):
            plan_s = plan_next_experiment(
                {"b0": e1 * scale},
                [
                    CandidateStreamSpec(
                        name="orth",
                        hardware_tier="cpu",
                        estimated_cost_usd=0.0,
                        estimated_wall_seconds=1.0,
                        pilot_errors=e2 * scale,
                    )
                ],
                dataset_digest=f"d_scale_{scale:g}",
                value_per_unit_gain=1.0,
            )
            assert plan_s.audits[0].independence_ratio == pytest.approx(1.0, abs=1e-12)
            assert plan_s.audits[0].relative_variance_reduction == pytest.approx(0.5, rel=1e-9)
            _assert_finite_json(plan_s)

    def test_planner_ulp_dust_guard_mixed_scale_gls_and_cache_key_permutation_invariance(
        self,
    ) -> None:
        e1, e2, e3 = self._orthogonal_basis(128)
        rng = np.random.default_rng(31415)
        dust = 0.1 + 1e-17 * rng.normal(0.0, 1.0, size=128)

        # 1-ULP dust candidate must be treated as constant (skip_correlated, never escalated)
        plan_dust_cand = plan_next_experiment(
            {"unit_base": e1},
            [
                CandidateStreamSpec(
                    name="near_const_pod",
                    hardware_tier="remote_pod",
                    estimated_cost_usd=1.0,
                    estimated_wall_seconds=10.0,
                    pilot_errors=dust,
                )
            ],
            dataset_digest="d_dust_cand",
            value_per_unit_gain=1e6,
        )
        assert plan_dust_cand.audits[0].independence_ratio == 0.0
        assert plan_dust_cand.audits[0].verdict == "skip_correlated"
        assert plan_dust_cand.should_escalate_compute is False
        _assert_finite_json(plan_dust_cand)

        # Constant-bias dust baseline alongside unit-scale stream must not collapse GLS variance
        plan_dust_base = plan_next_experiment(
            {"unit_base": e1, "const_bias_dust": dust},
            [
                CandidateStreamSpec(
                    name="orth_cpu",
                    hardware_tier="cpu",
                    estimated_cost_usd=0.0,
                    estimated_wall_seconds=1.0,
                    pilot_errors=e2,
                )
            ],
            dataset_digest="d_dust_base",
            value_per_unit_gain=100.0,
        )
        assert plan_dust_base.baseline_gls_variance == pytest.approx(1.0, rel=1e-9)
        assert plan_dust_base.audits[0].gls_variance_reduction == pytest.approx(0.5, rel=1e-9)
        assert plan_dust_base.audits[0].verdict == "run_local_cpu"
        _assert_finite_json(plan_dust_base)

        # Mixed-scale baselines [1.0*e1, 1e-7*e2] + orthogonal 1e-7*e3 must not collapse to 0
        plan_mixed = plan_next_experiment(
            {"coarse": 1.0 * e1, "fine": 1e-7 * e2},
            [
                CandidateStreamSpec(
                    name="fine_orth",
                    hardware_tier="cpu",
                    estimated_cost_usd=0.0,
                    estimated_wall_seconds=1.0,
                    pilot_errors=1e-7 * e3,
                )
            ],
            dataset_digest="d_mixed_scales",
            value_per_unit_gain=1e15,
        )
        assert plan_mixed.baseline_gls_variance == pytest.approx(1e-14, rel=1e-9)
        assert plan_mixed.audits[0].gls_variance_reduction == pytest.approx(0.5e-14, rel=1e-9)
        assert plan_mixed.audits[0].verdict == "run_local_cpu"
        _assert_finite_json(plan_mixed)

        # Extreme mixed-scale baselines [1e-100*e1, 1e100*e2] + orthogonal 1e-100*e3
        plan_extreme_mixed = plan_next_experiment(
            {"tiny": 1e-100 * e1, "huge": 1e100 * e2},
            [
                CandidateStreamSpec(
                    name="tiny_orth",
                    hardware_tier="cpu",
                    estimated_cost_usd=0.0,
                    estimated_wall_seconds=1.0,
                    pilot_errors=1e-100 * e3,
                )
            ],
            dataset_digest="d_extreme_mixed",
            value_per_unit_gain=1e200,
            min_voi_roi=0.0,
        )
        assert plan_extreme_mixed.baseline_gls_variance == pytest.approx(1e-200, rel=1e-9)
        assert plan_extreme_mixed.audits[0].relative_variance_reduction == pytest.approx(
            0.5, rel=1e-9
        )
        assert plan_extreme_mixed.audits[0].verdict == "run_local_cpu"
        _assert_finite_json(plan_extreme_mixed)

        # Permuting baseline_cache_keys must yield identical pre-registration and report digests
        cache = PredictionCache()
        k_b = cache.put(
            e1, stream_name="stream_b", model_digest="m_b", dataset_digest="d_perm"
        ).cache_key
        k_a = cache.put(
            e2, stream_name="stream_a", model_digest="m_a", dataset_digest="d_perm"
        ).cache_key
        cand = [
            CandidateStreamSpec(
                name="orth_c",
                hardware_tier="cpu",
                estimated_cost_usd=0.0,
                estimated_wall_seconds=1.0,
                pilot_errors=e3,
            )
        ]
        plan_ab = plan_next_experiment(
            None,
            cand,
            dataset_digest="d_perm",
            prediction_cache=cache,
            baseline_cache_keys=[k_a, k_b],
        )
        plan_ba = plan_next_experiment(
            None,
            cand,
            dataset_digest="d_perm",
            prediction_cache=cache,
            baseline_cache_keys=[k_b, k_a],
        )
        assert plan_ab.cached_streams_preserved == ("stream_a", "stream_b")
        assert plan_ba.cached_streams_preserved == ("stream_a", "stream_b")
        assert (
            plan_ab.preregistration.preregistration_digest
            == plan_ba.preregistration.preregistration_digest
        )
        assert plan_ab.digest == plan_ba.digest

    def test_planner_collinear_null_support_and_tuple_sequence_permutation_invariance(
        self,
    ) -> None:
        from arah.eval.sequential import _gls_portfolio_variance_and_weights

        e1, e2, e3 = self._orthogonal_basis(128)
        u1 = e1 / float(np.linalg.norm(e1))
        u2 = e2 / float(np.linalg.norm(e2))

        # Collinear pair [1.0*u1, 2.0*u1] alongside tiny orthogonal 1e-10*u2 admits exact w=[2,-1,0]
        v_col, w_col = _gls_portfolio_variance_and_weights([u1, u1, u2], [1.0, 2.0, 1e-10], 128)
        assert v_col == 0.0
        assert np.allclose(w_col, [2.0, -1.0, 0.0], atol=1e-12)

        # Equal-scale duplicates [1.0*u1, 1.0*u1] cannot cancel u1 -> variance stays ~1e-20
        v_dup, _ = _gls_portfolio_variance_and_weights([u1, u1, u2], [1.0, 1.0, 1e-10], 128)
        assert v_dup == pytest.approx(1e-20, rel=1e-9)

        # Non-collinear [1.0*u1, 1e-10*u2] has no null vector -> exact ~1e-20
        v_nc, _ = _gls_portfolio_variance_and_weights([u1, u2], [1.0, 1e-10], 128)
        assert v_nc == pytest.approx(1e-20, rel=1e-9)

        # Permuting tuple-sequence baseline_errors yields identical preregistration & report digests
        cache = PredictionCache()
        ent_a = cache.put(e1, stream_name="stream_alpha", model_digest="ma", dataset_digest="d_seq")
        ent_b = cache.put(e2, stream_name="stream_beta", model_digest="mb", dataset_digest="d_seq")
        cand = [
            CandidateStreamSpec(
                name="orth_stream",
                hardware_tier="cpu",
                estimated_cost_usd=0.0,
                estimated_wall_seconds=1.0,
                pilot_errors=e3,
            )
        ]
        plan_ab = plan_next_experiment(
            [("stream_alpha", ent_a, e1), ("stream_beta", ent_b, e2)],
            cand,
            dataset_digest="d_seq",
        )
        plan_ba = plan_next_experiment(
            [("stream_beta", ent_b, e2), ("stream_alpha", ent_a, e1)],
            cand,
            dataset_digest="d_seq",
        )
        assert plan_ab.cached_streams_preserved == ("stream_alpha", "stream_beta")
        assert plan_ba.cached_streams_preserved == ("stream_alpha", "stream_beta")
        assert (
            plan_ab.preregistration.preregistration_digest
            == plan_ba.preregistration.preregistration_digest
        )
        assert plan_ab.digest == plan_ba.digest
        _assert_finite_json(plan_ab)


# --------------------------------------------------------------------------- CRN & Zero-Sum Nash


class TestCRNAndZeroSumNash:
    def test_crn_algebraic_identity_speedup_and_anticorrelation(self) -> None:
        rng = np.random.default_rng(101)
        shared = rng.normal(0.0, 2.0, size=60)
        a = shared + rng.normal(0.5, 0.2, size=60)
        b = shared + rng.normal(0.0, 0.2, size=60)

        res = audit_crn_variance_reduction(a, b, seed_ids=[f"s{i}" for i in range(60)])
        assert isinstance(res, CRNVarianceAudit)
        assert res.crn_beneficial is True
        assert res.crn_harmful_anticorrelation is False
        assert res.pearson_corr > 0.95
        assert res.variance_reduction_ratio > 0.9
        assert res.effective_sample_multiplier is not None
        assert res.effective_sample_multiplier > 10
        assert res.identity_residual < 1e-12 * max(1.0, res.unpaired_diff_variance)
        assert res.paired_se < res.unpaired_se
        _assert_finite_json(res)

        # Harmful anti-correlation: Var(A - B) > Var(A) + Var(B)
        b_anti = -shared + rng.normal(0.0, 0.2, size=60)
        res_anti = audit_crn_variance_reduction(a, b_anti)
        assert res_anti.crn_harmful_anticorrelation is True
        assert res_anti.crn_beneficial is False
        assert res_anti.variance_reduction_ratio < 0.0
        assert res_anti.effective_sample_multiplier is not None
        assert res_anti.effective_sample_multiplier < 1.0
        _assert_finite_json(res_anti)

    def test_crn_exact_cancellation_constants_and_extreme_scales(self) -> None:
        # Exact cancellation
        a = np.array([1.0, 2.0, 3.0, 5.0, 8.0], dtype=np.float64)
        b = a + 0.25
        res_exact = audit_crn_variance_reduction(a, b)
        assert res_exact.paired_diff_variance == 0.0
        assert res_exact.exact_cancellation is True
        assert res_exact.effective_sample_multiplier is None
        assert res_exact.variance_reduction_ratio == 1.0
        assert res_exact.mean_diff == pytest.approx(-0.25, abs=1e-15)
        _assert_finite_json(res_exact)

        # Constant non-dyadic 0.1 and 1-ULP near-constants
        c01 = np.full(16, 0.1, dtype=np.float64)
        res_c = audit_crn_variance_reduction(c01, c01)
        assert res_c.var_a == 0.0
        assert res_c.var_b == 0.0
        assert res_c.pearson_corr == 0.0
        assert res_c.exact_cancellation is False
        _assert_finite_json(res_c)

        ulp = np.array([0.1 if i % 2 == 0 else math.nextafter(0.1, 1.0) for i in range(16)])
        res_ulp = audit_crn_variance_reduction(ulp, ulp)
        assert res_ulp.var_a == 0.0
        assert res_ulp.var_b == 0.0
        assert res_ulp.pearson_corr == 0.0
        assert res_ulp.crn_beneficial is False
        assert res_ulp.crn_harmful_anticorrelation is False
        assert res_ulp.exact_cancellation is False
        _assert_finite_json(res_ulp)

        # Sub-ULP noise around non-dyadic constant 0.1 must not fabricate spurious correlation
        rng = np.random.default_rng(777)
        z1 = rng.normal(0.0, 1.0, size=64)
        z2 = rng.normal(0.0, 1.0, size=64)
        res_dust = audit_crn_variance_reduction(0.1 + 1e-17 * z1, 0.1 + 1e-17 * z2)
        assert res_dust.pearson_corr == 0.0
        assert res_dust.crn_beneficial is False
        assert res_dust.crn_harmful_anticorrelation is False
        _assert_finite_json(res_dust)

        # Non-dyadic constant offset on genuine signal still detects exact cancellation
        res_exact_01 = audit_crn_variance_reduction(a, a + 0.1)
        assert res_exact_01.exact_cancellation is True
        assert res_exact_01.paired_diff_variance == 0.0
        _assert_finite_json(res_exact_01)

        # Extreme scales 1e-100 and 1e100
        for scale in (1e-100, 1e100):
            res_sc = audit_crn_variance_reduction(a * scale, (a * 0.8 + 0.1) * scale)
            assert res_sc.pearson_corr == pytest.approx(1.0, abs=1e-12)
            _assert_finite_json(res_sc)

        with pytest.raises(ComparisonError):
            audit_crn_variance_reduction([1.0], [1.0])
        with pytest.raises(ComparisonError):
            audit_crn_variance_reduction([1.0, 2.0], [1.0, 2.0], seed_ids=["s0", "s0"])

    def test_zero_sum_nash_pure_2x2_rps_and_asymmetric_simplex(self) -> None:
        # Pure saddle
        saddle = np.array([[3.0, 2.0, 4.0], [1.0, 0.0, 5.0], [2.0, 1.0, 3.0]])
        r_sad = solve_zero_sum_nash_equilibrium(saddle)
        assert isinstance(r_sad, ZeroSumNashResult)
        assert r_sad.solver_used == "pure_saddle"
        assert r_sad.is_pure_saddle is True
        assert r_sad.game_value == pytest.approx(2.0, abs=1e-12)
        assert r_sad.duality_gap == 0.0
        _assert_finite_json(r_sad)

        # Constant non-dyadic 0.1 matrix
        r_const = solve_zero_sum_nash_equilibrium(np.full((3, 4), 0.1))
        assert r_const.solver_used == "pure_saddle"
        assert r_const.game_value == pytest.approx(0.1, abs=1e-15)
        assert r_const.duality_gap == 0.0

        # Matching Pennies (2x2)
        mp = np.array([[1.0, -1.0], [-1.0, 1.0]])
        r_mp = solve_zero_sum_nash_equilibrium(mp)
        assert r_mp.solver_used == "closed_form_2x2"
        assert np.allclose(r_mp.row_strategy, [0.5, 0.5], atol=1e-12)
        assert np.allclose(r_mp.col_strategy, [0.5, 0.5], atol=1e-12)
        assert r_mp.game_value == pytest.approx(0.0, abs=1e-12)
        assert r_mp.duality_gap < 1e-12

        # Asymmetric 2x2: [[4, 0], [1, 3]] -> p = [1/3, 2/3], q = [1/2, 1/2], v = 2
        asym2 = np.array([[4.0, 0.0], [1.0, 3.0]])
        r_a2 = solve_zero_sum_nash_equilibrium(asym2)
        assert r_a2.solver_used == "closed_form_2x2"
        assert np.allclose(r_a2.row_strategy, [1.0 / 3.0, 2.0 / 3.0], atol=1e-12)
        assert np.allclose(r_a2.col_strategy, [0.5, 0.5], atol=1e-12)
        assert r_a2.game_value == pytest.approx(2.0, abs=1e-12)
        assert r_a2.duality_gap < 1e-12

        # Rock-Paper-Scissors (3x3)
        rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
        r_rps = solve_zero_sum_nash_equilibrium(rps)
        assert r_rps.solver_used == "simplex_lp"
        assert np.allclose(r_rps.row_strategy, [1.0 / 3.0] * 3, atol=1e-12)
        assert np.allclose(r_rps.col_strategy, [1.0 / 3.0] * 3, atol=1e-12)
        assert r_rps.game_value == pytest.approx(0.0, abs=1e-12)
        assert r_rps.duality_gap < 1e-12
        assert r_rps.support_sizes == (3, 3)

        # Asymmetric 5x6 and 12x10 random games solved to machine precision via simplex LP
        rng = np.random.default_rng(2026)
        for m, n in ((5, 6), (12, 10)):
            mat = rng.normal(0.0, 3.0, size=(m, n))
            res = solve_zero_sum_nash_equilibrium(mat)
            assert res.solver_used in ("pure_saddle", "simplex_lp")
            assert res.duality_gap < 1e-11
            assert res.converged is True
            assert math.isclose(float(np.sum(res.row_strategy)), 1.0, abs_tol=1e-12)
            assert math.isclose(float(np.sum(res.col_strategy)), 1.0, abs_tol=1e-12)
            assert np.all(res.row_strategy >= 0.0)
            assert np.all(res.col_strategy >= 0.0)
            _assert_finite_json(res)

    def test_zero_sum_nash_large_omwu_and_extreme_scales(self) -> None:
        rng = np.random.default_rng(99)
        large = rng.uniform(-1.0, 1.0, size=(70, 70))
        # Make antisymmetric so exact game value is 0.0 and no pure saddle exists
        skew = 0.5 * (large - large.T)
        res_l = solve_zero_sum_nash_equilibrium(skew, max_iter=2000, tol=1e-3)
        assert res_l.solver_used == "omwu"
        assert res_l.kl_lyapunov_final is not None
        assert res_l.kl_lyapunov_final >= 0.0
        assert res_l.duality_gap < 0.05
        assert abs(res_l.game_value) < 0.05
        assert math.isclose(float(np.sum(res_l.row_strategy)), 1.0, abs_tol=1e-12)
        assert math.isclose(float(np.sum(res_l.col_strategy)), 1.0, abs_tol=1e-12)
        _assert_finite_json(res_l)

        # Extreme scales 1e-100 and 1e100 preserve equilibrium strategies identically
        base = np.array([[0.0, -1.0, 2.0], [2.0, 0.0, -1.0], [-1.0, 2.0, 0.0]])
        ref = solve_zero_sum_nash_equilibrium(base)
        for scale in (1e-100, 1e100):
            r_sc = solve_zero_sum_nash_equilibrium(base * scale)
            assert np.allclose(r_sc.row_strategy, ref.row_strategy, atol=1e-11)
            assert np.allclose(r_sc.col_strategy, ref.col_strategy, atol=1e-11)
            assert r_sc.game_value == pytest.approx(ref.game_value * scale, rel=1e-11)
            assert r_sc.duality_gap <= 1e-11 * scale
            _assert_finite_json(r_sc)

    def test_zero_sum_nash_large_offsets_and_near_saddle_precision(self) -> None:
        rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])

        # Large additive offset must not suffer post-solve cancellation
        r_off1 = solve_zero_sum_nash_equilibrium(1e16 + 2.0 * rps)
        assert r_off1.solver_used == "simplex_lp"
        assert r_off1.game_value == pytest.approx(1e16, rel=1e-15, abs=0.0)
        assert r_off1.duality_gap < 1e-12
        _assert_finite_json(r_off1)

        r_off2 = solve_zero_sum_nash_equilibrium(-1e150 + 1e140 * rps)
        assert r_off2.solver_used == "simplex_lp"
        assert r_off2.game_value == pytest.approx(-1e150, rel=1e-15)
        assert r_off2.duality_gap < 1e-12
        _assert_finite_json(r_off2)

        # Wide-dynamic-range non-saddle matrix must not falsely report pure saddle with 1e-6 gap
        mixed_wide = np.array([[1e12, -1e12, 0.0], [-1e12, 1e12, 0.0], [0.0, 0.0, 1e-6]])
        r_wide = solve_zero_sum_nash_equilibrium(mixed_wide)
        assert r_wide.is_pure_saddle is False
        assert r_wide.game_value == pytest.approx(0.0, abs=1e-12)
        assert r_wide.duality_gap < 1e-12
        real_gap_wide = float(
            np.max(mixed_wide @ r_wide.col_strategy) - np.min(r_wide.row_strategy @ mixed_wide)
        )
        assert real_gap_wide < 1e-12
        _assert_finite_json(r_wide)

        # Near-saddle matrix with tight tolerance must solve mixed equilibrium cleanly
        near_sad = np.array([[0.0, 5e-13, 1.0], [5e-13, 0.0, 1.0], [-1.0, -1.0, 0.0]])
        r_near = solve_zero_sum_nash_equilibrium(near_sad, tol=1e-14)
        assert r_near.is_pure_saddle is False
        assert r_near.solver_used == "simplex_lp"
        assert r_near.game_value == pytest.approx(2.5e-13, abs=1e-15)
        assert r_near.duality_gap < 1e-14
        _assert_finite_json(r_near)


# --------------------------------------------------------------------------- Renyi DP Audit


class TestRenyiDPAudit:
    def test_analytical_alpha_star_optimality_bbg_tightness_and_floor_inversion(self) -> None:
        sigma = 1.8
        steps = 250
        delta = 1e-5
        res = renyi_dp_composition_audit(sigma, steps, delta)
        assert isinstance(res, RenyiDPAuditResult)
        assert res.privacy_budget_satisfied is None

        # Verify analytical optimal_alpha beats dense numerical grid search over alpha > 1
        b = res.rdp_coefficient_b
        log_inv_d = -math.log(delta)
        expected_b = steps / (2.0 * sigma * sigma)
        assert b == pytest.approx(expected_b, rel=1e-12)
        assert res.optimal_alpha == pytest.approx(1.0 + math.sqrt(log_inv_d / b), rel=1e-12)

        grid_alphas = np.geomspace(1.01, 500.0, 2000)
        grid_eps = [b * a + log_inv_d / (a - 1.0) for a in grid_alphas]
        assert res.epsilon_mironov <= min(grid_eps) + 1e-12

        # BBG strictly tighter than Mironov and beats BBG grid
        assert 0.0 <= res.epsilon_tight_bbg < res.epsilon_mironov
        bbg_grid = [
            b * a + (log_inv_d - math.log(a)) / (a - 1.0) + math.log1p(-1.0 / a)
            for a in grid_alphas
        ]
        assert res.epsilon_tight_bbg <= min(bbg_grid) + 1e-11

        # Exact floor inversion when target_epsilon is omitted -> recovers sigma
        assert res.min_noise_multiplier_floor == pytest.approx(sigma, rel=1e-12)
        assert res.min_variance_floor == pytest.approx(sigma * sigma, rel=1e-12)

        # Exact floor inversion for explicit target_epsilon
        target_eps = 3.0
        res_tgt = renyi_dp_composition_audit(sigma, steps, delta, target_epsilon=target_eps)
        assert res_tgt.privacy_budget_satisfied is (res_tgt.epsilon_mironov <= target_eps)
        recheck = renyi_dp_composition_audit(
            res_tgt.min_noise_multiplier_floor, steps, delta, target_epsilon=target_eps
        )
        assert recheck.epsilon_mironov == pytest.approx(target_eps, rel=1e-11)
        assert recheck.privacy_budget_satisfied is True
        _assert_finite_json(res_tgt)

    def test_subsampled_poisson_rdp_strictly_improves_privacy(self) -> None:
        full = renyi_dp_composition_audit(1.2, 100, 1e-5, sampling_rate=1.0)
        sub_half = renyi_dp_composition_audit(1.2, 100, 1e-5, sampling_rate=0.2)
        sub_small = renyi_dp_composition_audit(1.2, 100, 1e-5, sampling_rate=0.05)

        assert sub_small.epsilon_mironov < sub_half.epsilon_mironov < full.epsilon_mironov
        assert sub_small.epsilon_tight_bbg <= sub_small.epsilon_mironov
        assert sub_half.epsilon_tight_bbg <= sub_half.epsilon_mironov

        # Floor inversion under subsampling
        sub_tgt = renyi_dp_composition_audit(1.2, 100, 1e-5, sampling_rate=0.1, target_epsilon=1.5)
        verify = renyi_dp_composition_audit(
            sub_tgt.min_noise_multiplier_floor, 100, 1e-5, sampling_rate=0.1
        )
        assert verify.epsilon_mironov == pytest.approx(1.5, rel=1e-6)
        _assert_finite_json(sub_tgt)

        with pytest.raises(HoldoutError):
            renyi_dp_composition_audit(0.0, 10, 1e-5)
        with pytest.raises(HoldoutError):
            renyi_dp_composition_audit(1.0, 10, 1.0)
        with pytest.raises(HoldoutError):
            renyi_dp_composition_audit(1.0, 10, 1e-5, sampling_rate=0.0)

    def test_renyi_dp_extreme_regimes_and_strict_alpha_gt_one(self) -> None:
        # Huge target_epsilon under subsampling must not underflow sigma_eff^2 into ZeroDivision
        res_big_eps = renyi_dp_composition_audit(
            1.0, 10, 1e-5, sampling_rate=0.01, target_epsilon=1e300
        )
        assert res_big_eps.privacy_budget_satisfied is True
        assert res_big_eps.optimal_alpha > 1.0
        assert res_big_eps.optimal_alpha_bbg > 1.0
        _assert_finite_json(res_big_eps)

        # Tiny subsampled sigma must raise typed HoldoutError instead of ZeroDivisionError
        with pytest.raises(HoldoutError):
            renyi_dp_composition_audit(1e-200, 1, 1e-5, sampling_rate=1e-100)

        # Huge subsampled sigma must not crash with ValueError in log(0.0)
        with pytest.raises(HoldoutError):
            renyi_dp_composition_audit(1e165, 1, 1e-5, sampling_rate=0.5)

        res_huge_sig_tgt = renyi_dp_composition_audit(
            1e165, 1, 1e-5, sampling_rate=0.5, target_epsilon=1.0
        )
        assert res_huge_sig_tgt.privacy_budget_satisfied is True
        assert res_huge_sig_tgt.optimal_alpha > 1.0
        assert res_huge_sig_tgt.optimal_alpha_bbg > 1.0
        _assert_finite_json(res_huge_sig_tgt)

        # Extreme regime where 1 + sqrt(L / B) rounds to 1.0 must clamp strictly > 1.0
        res_clamp = renyi_dp_composition_audit(1e-6, 10**9, 1.0 - 1e-12)
        assert res_clamp.optimal_alpha > 1.0
        assert res_clamp.optimal_alpha_bbg > 1.0
        assert res_clamp.epsilon_tight_bbg <= res_clamp.epsilon_mironov
        _assert_finite_json(res_clamp)

    def test_subsampled_rdp_binomial_excess_log_space_no_cancellation_or_underflow(self) -> None:
        from arah.eval.tiers import _poisson_subsampled_gaussian_rdp_step

        # Single-step precision check at small q where naive 1 + excess - 1 suffers 22.8% error
        step_val = _poisson_subsampled_gaussian_rdp_step(2, 1e-7, 5.0)
        assert step_val == pytest.approx(4.081077419238822e-16, rel=1e-12)

        # High-sigma/huge-T and tiny-q/huge-T subsampled regimes verified against 100-digit truth
        exact_cases = (
            (1e9, 10**18, 1e-5, 0.5, 0.1, 2.526292546497),
            (1e8, 10**16, 1e-5, 0.5, 1.0, 2.526292546497),
            (1.0, 10**18, 1e-5, 1e-9, 2.0, 7.173935972217),
            (1.0, 10**20, 1e-5, 1e-10, 1.0, 7.173935940873),
            (1e100, 10**200, 1e-5, 0.5, 0.1, 2.526292546497),
        )
        for sigma, steps, delta, q, tgt_eps, expected_eps in exact_cases:
            res = renyi_dp_composition_audit(
                sigma,
                steps,
                delta,
                sampling_rate=q,
                target_epsilon=tgt_eps,
            )
            assert res.epsilon_mironov == pytest.approx(expected_eps, rel=1e-11)
            assert res.privacy_budget_satisfied is False
            assert 0.0 <= res.epsilon_tight_bbg <= res.epsilon_mironov
            assert res.optimal_alpha > 1.0
            assert res.optimal_alpha_bbg > 1.0
            _assert_finite_json(res)


# --------------------------------------------------------------------------- Off-POSIX Hygiene


def test_all_new_apis_off_posix_and_zero_scipy_or_eager_torch() -> None:
    import arah.cap.noise_scaling as ns_mod
    import arah.eval.cache as cache_mod
    import arah.eval.compare as cmp_mod
    import arah.eval.sequential as seq_mod
    import arah.eval.tiers as tiers_mod
    import arah.run.bisect as bis_mod

    def _runtime_imports(tree: ast.AST) -> set[str]:
        found: set[str] = set()

        def _visit(node: ast.AST) -> None:
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                return
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)
            for child in ast.iter_child_nodes(node):
                _visit(child)

        _visit(tree)
        return found

    def _top_level_imports(tree: ast.Module) -> set[str]:
        found: set[str] = set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id == "TYPE_CHECKING"
            ):
                continue
            if isinstance(stmt, ast.Import):
                found.update(alias.name for alias in stmt.names)
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                found.add(stmt.module)
        return found

    for mod in (cache_mod, seq_mod, cmp_mod, bis_mod, ns_mod):
        tree = ast.parse(inspect.getsource(mod))
        imported = _runtime_imports(tree)
        for forbidden in ("scipy", "torch", "fcntl", "arah.store", "arah._io"):
            assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in imported), (
                f"{mod.__name__} imported forbidden module {forbidden}"
            )

    tiers_tree = ast.parse(inspect.getsource(tiers_mod))
    tiers_runtime = _runtime_imports(tiers_tree)
    for forbidden in ("scipy", "torch", "arah.store"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in tiers_runtime), (
            f"{tiers_mod.__name__} imported forbidden module {forbidden}"
        )
    tiers_eager = _top_level_imports(tiers_tree)
    for forbidden in ("scipy", "torch", "fcntl", "arah.store", "arah._io"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in tiers_eager), (
            f"{tiers_mod.__name__} eagerly imported forbidden module {forbidden}"
        )

    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import numpy as np\n"
        "from arah.eval.cache import PredictionCache\n"
        "from arah.eval.sequential import (\n"
        "    CandidateStreamSpec, chernoff_stein_sample_floor,\n"
        "    fano_lecam_minimax_floor, plan_next_experiment,\n"
        ")\n"
        "from arah.eval.compare import audit_crn_variance_reduction, "
        "solve_zero_sum_nash_equilibrium\n"
        "from arah.eval.tiers import renyi_dp_composition_audit\n"
        "from arah.run.bisect import noisy_bisect_budget\n"
        "from arah.cap.noise_scaling import three_axis_mallows_audit\n"
        "assert sys.modules['fcntl'] is None\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert chernoff_stein_sample_floor(0.2).stein_min_samples >= 1\n"
        "assert fano_lecam_minimax_floor(num_hypotheses=4, kl_diameter_per_sample=0.2).reachable\n"
        "assert audit_crn_variance_reduction([1.0, 2.0, 3.0], [1.1, 2.1, 3.1]).crn_beneficial\n"
        "assert solve_zero_sum_nash_equilibrium([[1, -1], [-1, 1]]).duality_gap < 1e-12\n"
        "assert renyi_dp_composition_audit(1.5, 50, 1e-5).epsilon_tight_bbg > 0\n"
        "assert noisy_bisect_budget(16, 0.5, 1.0).bisect_depth == 4\n"
        "assert three_axis_mallows_audit([3.0, 1.0], 1.0, 0.25, 20).rank_cap_satisfied\n"
        "c = PredictionCache()\n"
        "e = c.put([0.1, -0.1, 0.2, -0.2], stream_name='s', model_digest='m', dataset_digest='d')\n"
        "plan = plan_next_experiment(None, [CandidateStreamSpec(name='c', hardware_tier='cpu', "
        "estimated_cost_usd=0.0, estimated_wall_seconds=1.0, "
        "prior_correlation_with_baseline=0.0)], dataset_digest='d', "
        "prediction_cache=c, baseline_cache_keys=[e.cache_key])\n"
        "assert plan.panel_size == 4\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
