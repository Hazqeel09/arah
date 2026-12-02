"""Tests for ``arah.tgt.roofline`` (Lean-verified Theorems 3, 4, 5)."""

from __future__ import annotations

import json
import math
import random
import time
from fractions import Fraction

import pytest

from arah._canonical import canonical_digest
from arah.errors import TargetError
from arah.tgt import (
    AmdahlBound,
    RooflineResult,
    SuccessiveHalvingPlan,
    amdahl_speedup_bound,
    get_target_preset,
    roofline_analysis,
    successive_halving_budget,
)
from arah.tgt.roofline import SpeculativeDecodingPlan, speculative_decoding_plan


class TestAmdahlTheorem3:
    @pytest.mark.parametrize(
        ("s", "p"),
        [
            (0.1, 1.0),
            (0.1, 2.0),
            (0.1, 10.0),
            (0.25, 100.0),
            (0.5, 1e18),
            (1.0, 1.0),
            (1.0, 64.0),
            (1e-6, 1e9),
        ],
    )
    def test_amdahl_exact_inequalities(self, s: float, p: float) -> None:
        bound = amdahl_speedup_bound(s, p)
        assert isinstance(bound, AmdahlBound)
        expected = 1.0 / (s + (1.0 - s) / p)
        assert bound.speedup == pytest.approx(expected, rel=1e-12)
        assert bound.asymptotic_ceiling == pytest.approx(1.0 / s, rel=1e-12)
        assert 1.0 <= bound.speedup <= p
        if s < 1.0:
            assert bound.speedup < bound.asymptotic_ceiling
            assert bound.strictly_below_ceiling is True
            assert bound.headroom_to_ceiling > 0.0
        else:
            assert bound.speedup == 1.0
            assert bound.asymptotic_ceiling == 1.0
            assert bound.strictly_below_ceiling is False
            assert bound.headroom_to_ceiling == 0.0

        assert AmdahlBound.from_json(bound.to_json()) == bound
        assert canonical_digest(bound.to_json()) == bound.canonical_digest()

    @pytest.mark.parametrize(
        ("s", "p"),
        [
            (0.0, 4.0),
            (-0.1, 4.0),
            (1.1, 4.0),
            (float("nan"), 4.0),
            (float("inf"), 4.0),
            (True, 4.0),
            (0.5, 0.5),
            (0.5, 0.0),
            (0.5, -2.0),
            (0.5, float("inf")),
            (0.5, float("nan")),
            (0.5, False),
            (0.5, 1 + 0j),
            (0.5, 10**400),
            (10**400, 2.0),
            (1e-320, 2.0),  # 1/s overflows float64
        ],
    )
    def test_amdahl_rejects_invalid_inputs(self, s: object, p: object) -> None:
        with pytest.raises(TargetError):
            amdahl_speedup_bound(s, p)  # type: ignore[arg-type]


class TestRooflineTheorem4:
    def test_ridge_point_compute_memory_and_pcie_regimes(self) -> None:
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        p_bf16 = target.peak_flops_bf16
        b_mem = target.memory_bandwidth_bytes_s
        ridge = p_bf16 / b_mem

        # Exact ridge point: W / Q == P / B
        res_ridge = roofline_analysis(p_bf16, b_mem, target, dtype="bf16")
        assert isinstance(res_ridge, RooflineResult)
        assert res_ridge.bottleneck == "ridge_point"
        assert res_ridge.ridge_point == pytest.approx(ridge, rel=1e-12)
        assert res_ridge.arithmetic_intensity == pytest.approx(ridge, rel=1e-12)
        assert res_ridge.latency_floor_s == pytest.approx(1.0, rel=1e-12)
        assert res_ridge.attained_flops_s == pytest.approx(p_bf16, rel=1e-12)

        # Compute bound: I = 2 * I*
        res_comp = roofline_analysis(2.0 * p_bf16, b_mem, target, dtype="bf16")
        assert res_comp.bottleneck == "compute_bound"
        assert res_comp.latency_floor_s == pytest.approx(2.0, rel=1e-12)
        assert res_comp.attained_flops_s == pytest.approx(p_bf16, rel=1e-12)
        assert res_comp.attained_flops_s <= min(p_bf16, res_comp.arithmetic_intensity * b_mem)

        # Memory bound: I = 0.25 * I*
        res_mem = roofline_analysis(0.25 * p_bf16, b_mem, target, dtype="bf16")
        assert res_mem.bottleneck == "memory_bound"
        assert res_mem.latency_floor_s == pytest.approx(1.0, rel=1e-12)
        assert res_mem.attained_flops_s == pytest.approx(0.25 * p_bf16, rel=1e-12)
        assert res_mem.attained_flops_s == pytest.approx(
            min(p_bf16, res_mem.arithmetic_intensity * b_mem), rel=1e-12
        )

        # PCIe bound: huge host-to-device transfer dominates
        res_pcie = roofline_analysis(
            p_bf16,
            b_mem,
            target,
            dtype="bf16",
            pcie_bytes=10.0 * target.pcie_bandwidth_bytes_s,
        )
        assert res_pcie.bottleneck == "pcie_bound"
        assert res_pcie.latency_floor_s == pytest.approx(10.0, rel=1e-12)
        assert res_pcie.attained_flops_s == pytest.approx(p_bf16 / 10.0, rel=1e-12)
        assert res_pcie.attained_flops_s < min(p_bf16, res_pcie.arithmetic_intensity * b_mem)

        # Round-trip JSON + canonical digest
        assert RooflineResult.from_json(res_pcie.to_json()) == res_pcie
        assert canonical_digest(res_pcie.to_json()) == res_pcie.canonical_digest()

    def test_roofline_negative_zero_pcie_bytes_canonicalized(self) -> None:
        target = get_target_preset("rtx_3090_24gb")
        res = roofline_analysis(1e12, 1e9, target, dtype="fp32", pcie_bytes=-0.0)
        assert math.copysign(1.0, res.pcie_bytes) == 1.0
        assert math.copysign(1.0, res.pcie_time_s) == 1.0

    @pytest.mark.parametrize(
        ("w", "q", "dtype", "pcie"),
        [
            (0.0, 100.0, "bf16", 0.0),
            (-1.0, 100.0, "bf16", 0.0),
            (float("nan"), 100.0, "bf16", 0.0),
            (float("inf"), 100.0, "bf16", 0.0),
            (True, 100.0, "bf16", 0.0),
            (1 + 1j, 100.0, "bf16", 0.0),
            (10**400, 100.0, "bf16", 0.0),
            (100.0, 0.0, "bf16", 0.0),
            (100.0, -5.0, "bf16", 0.0),
            (100.0, 10**400, "bf16", 0.0),
            (100.0, 100.0, "unknown_dtype", 0.0),
            (100.0, 100.0, "", 0.0),
            (100.0, 100.0, "bf16", -1.0),
            (100.0, 100.0, "bf16", float("nan")),
            (100.0, 100.0, "bf16", False),
            (100.0, 100.0, "bf16", 10**400),
        ],
    )
    def test_roofline_rejects_invalid_inputs(
        self, w: object, q: object, dtype: object, pcie: object
    ) -> None:
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        with pytest.raises(TargetError):
            roofline_analysis(w, q, target, dtype=dtype, pcie_bytes=pcie)  # type: ignore[arg-type]

    def test_roofline_rejects_invalid_target(self) -> None:
        with pytest.raises(TargetError):
            roofline_analysis(1e9, 1e6, "not_a_target")  # type: ignore[arg-type]

    def test_roofline_boundary_reproducer_and_certified_floor(self) -> None:
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        w = 315453048059.7665
        q = 268473135099.72702
        res = roofline_analysis(w, q, target, dtype="bf16")
        assert res.attained_flops_s <= min(
            res.peak_flops_s, res.arithmetic_intensity * res.memory_bandwidth_bytes_s
        )
        assert res.attained_flops_s * res.latency_floor_s <= res.flops_w
        assert res.latency_floor_s == max(res.compute_time_s, res.memory_time_s, res.pcie_time_s)
        exact_t_floor = max(
            Fraction(w) / Fraction(res.peak_flops_s),
            Fraction(q) / Fraction(res.memory_bandwidth_bytes_s),
        )
        assert Fraction(res.latency_floor_s) <= exact_t_floor

    def test_roofline_positive_underflow_raises_overflow_code(self) -> None:
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        with pytest.raises(TargetError) as exc1:
            roofline_analysis(1e-300, 1e30, target, dtype="bf16")
        assert exc1.value.code == "tgt.overflow"

        with pytest.raises(TargetError) as exc2:
            roofline_analysis(1e-320, 1e-320, target, dtype="bf16")
        assert exc2.value.code == "tgt.overflow"

    def test_roofline_randomized_float64_inequalities_fuzz(self) -> None:
        rng = random.Random(20261201)
        presets = [
            get_target_preset("rtx_5060_8gb_16gb_ram"),
            get_target_preset("rtx_3090_24gb"),
            get_target_preset("edge_cpu_4gb"),
            get_target_preset("datacenter_h100_80gb"),
        ]
        dtypes = ("fp32", "bf16", "int8")
        for _ in range(3000):
            target = rng.choice(presets)
            dt = rng.choice(dtypes)
            w = 10.0 ** rng.uniform(3.0, 18.0)
            q = 10.0 ** rng.uniform(3.0, 15.0)
            pcie = 0.0 if rng.random() < 0.7 else 10.0 ** rng.uniform(3.0, 14.0)
            res = roofline_analysis(w, q, target, dtype=dt, pcie_bytes=pcie)
            assert res.attained_flops_s <= res.peak_flops_s
            assert res.attained_flops_s <= res.arithmetic_intensity * res.memory_bandwidth_bytes_s
            assert res.attained_flops_s <= min(
                res.peak_flops_s, res.arithmetic_intensity * res.memory_bandwidth_bytes_s
            )
            assert res.attained_flops_s * res.latency_floor_s <= res.flops_w
            assert res.latency_floor_s == max(
                res.compute_time_s, res.memory_time_s, res.pcie_time_s
            )
            exact_floor = max(
                Fraction(res.flops_w) / Fraction(res.peak_flops_s),
                Fraction(res.bytes_q) / Fraction(res.memory_bandwidth_bytes_s),
                Fraction(res.pcie_bytes) / Fraction(res.pcie_bandwidth_bytes_s),
            )
            assert Fraction(res.latency_floor_s) <= exact_floor
            assert 0.0 < res.utilization <= 1.0

    def test_roofline_result_rejects_lone_surrogate(self) -> None:
        with pytest.raises(TargetError) as exc:
            RooflineResult(
                target_name="\ud800",
                dtype="bf16",
                flops_w=100.0,
                bytes_q=10.0,
                pcie_bytes=0.0,
                peak_flops_s=1e12,
                memory_bandwidth_bytes_s=1e9,
                pcie_bandwidth_bytes_s=1e8,
                ridge_point=1e3,
                arithmetic_intensity=10.0,
                compute_time_s=1e-10,
                memory_time_s=1e-8,
                pcie_time_s=0.0,
                latency_floor_s=1e-8,
                attained_flops_s=1e10,
                utilization=0.01,
                bottleneck="memory_bound",
            )
        assert exc.value.code == "tgt.invalid"


class TestSuccessiveHalvingTheorem5:
    @pytest.mark.parametrize(
        ("n0", "r0", "n_rounds", "eta"),
        [
            (64, 1, 5, 2),
            (81, 2, 4, 3),
            (100, 1.5, 6, 2),
            (1, 10, 1, 2),
            (15, 4, 5, 2),
            (27, 3, 5, 3),  # floors to 0 survivors in late rounds
        ],
    )
    def test_successive_halving_budget_conservation(
        self, n0: int, r0: float, n_rounds: int, eta: int
    ) -> None:
        plan = successive_halving_budget(n0, r0, n_rounds, eta=eta)
        assert isinstance(plan, SuccessiveHalvingPlan)
        assert len(plan.rounds) == n_rounds
        assert plan.budget_conserved is True
        assert plan.per_round_budget_cap == pytest.approx(n0 * r0, rel=1e-12)
        assert plan.budget_ceiling == pytest.approx(n_rounds * n0 * r0, rel=1e-12)
        assert plan.final_horizon == pytest.approx(r0 * (eta ** (n_rounds - 1)), rel=1e-12)

        for k, rnd in enumerate(plan.rounds):
            assert rnd.round_index == k
            assert rnd.survivors == n0 // (eta**k)
            assert rnd.resource_per_candidate == pytest.approx(r0 * (eta**k), rel=1e-12)
            assert rnd.round_resource == pytest.approx(
                rnd.survivors * rnd.resource_per_candidate, rel=1e-12
            )
            assert rnd.round_resource <= plan.per_round_budget_cap
            assert rnd.obeys_round_cap is True

        assert plan.total_resource <= plan.budget_ceiling
        assert plan.final_survivors == plan.rounds[-1].survivors

        assert SuccessiveHalvingPlan.from_json(plan.to_json()) == plan
        assert canonical_digest(plan.to_json()) == plan.canonical_digest()

    @pytest.mark.parametrize(
        ("n0", "r0", "n_rounds", "eta"),
        [
            (0, 1, 3, 2),
            (-5, 1, 3, 2),
            (True, 1, 3, 2),
            (10.5, 1, 3, 2),
            (16, 0, 3, 2),
            (16, -1.0, 3, 2),
            (16, float("nan"), 3, 2),
            (16, float("inf"), 3, 2),
            (16, True, 3, 2),
            (16, 10**400, 3, 2),
            (16, 1, 0, 2),
            (16, 1, -2, 2),
            (16, 1, True, 2),
            (16, 1, 2000, 2),  # 2**1999 overflows float64
            (16, 1, 3, 1),
            (16, 1, 3, 0),
            (16, 1, 3, -2),
            (16, 1, 3, 2.5),
            (16, 1, 3, True),
        ],
    )
    def test_successive_halving_rejects_invalid_inputs(
        self, n0: object, r0: object, n_rounds: object, eta: object
    ) -> None:
        with pytest.raises(TargetError):
            successive_halving_budget(n0, r0, n_rounds, eta=eta)  # type: ignore[arg-type]

    def test_successive_halving_near_float64_max_horizon_boundary(self) -> None:
        # 1.9 * 2^1023 ~ 1.7078e+308 < sys.float_info.max -> valid finite horizon
        plan = successive_halving_budget(1, 1.9, 1024, eta=2)
        assert plan.budget_conserved is True
        assert math.isfinite(plan.final_horizon)
        assert plan.final_horizon == pytest.approx(1.9 * (2.0**1023), rel=1e-12)
        assert plan.final_survivors == 0

        # 2.0 * 2^1023 == 2^1024 > sys.float_info.max -> true overflow
        with pytest.raises(TargetError) as exc:
            successive_halving_budget(1, 2.0, 1024, eta=2)
        assert exc.value.code == "tgt.overflow"


class TestSpeculativeDecodingPlan:
    def test_exact_crossover_tie_and_edge_alphas(self) -> None:
        # Exact crossover c == alpha (0.5 == 0.5): does NOT beat autoregressive -> optimal_gamma = 0
        p_tie0 = speculative_decoding_plan(0.5, 5.0, 10.0, max_gamma=8)
        assert isinstance(p_tie0, SpeculativeDecodingPlan)
        assert p_tie0.implied_tv_distance == pytest.approx(0.5, rel=1e-15)
        assert p_tie0.latency_ratio_c == pytest.approx(0.5, rel=1e-15)
        assert p_tie0.beats_autoregressive_at_gamma1 is False
        assert p_tie0.optimal_gamma == 0
        assert p_tie0.optimal_speedup == 1.0
        assert p_tie0.optimal_expected_tokens == 1.0
        assert p_tie0.speedup_curve[0] == 1.0
        assert p_tie0.speedup_curve[1] == pytest.approx(1.0, rel=1e-15)
        assert p_tie0.speedup_curve[2] < 1.0
        assert p_tie0.stopping_rule_saturated is False

        # Exact tie between S(1)=1.25 and S(2)=1.25 at alpha=0.5, c=0.2 -> stops at smaller gamma=1
        p_tie12 = speculative_decoding_plan(0.5, 2.0, 10.0, max_gamma=8)
        assert p_tie12.beats_autoregressive_at_gamma1 is True
        assert p_tie12.speedup_curve[1] == pytest.approx(1.25, rel=1e-15)
        assert p_tie12.speedup_curve[2] == pytest.approx(1.25, rel=1e-15)
        assert p_tie12.optimal_gamma == 1
        assert p_tie12.optimal_speedup == pytest.approx(1.25, rel=1e-15)

        # alpha == 0.0 (and -0.0 canonicalization): never beats autoregressive
        p_zero = speculative_decoding_plan(-0.0, 1.0, 100.0, max_gamma=6)
        assert math.copysign(1.0, p_zero.acceptance_alpha) == 1.0
        assert p_zero.implied_tv_distance == 1.0
        assert p_zero.beats_autoregressive_at_gamma1 is False
        assert p_zero.optimal_gamma == 0
        assert p_zero.optimal_speedup == 1.0
        assert all(tok == 1.0 for tok in p_zero.expected_tokens_curve)

        # alpha == 1.0 limit: E[tokens](gamma) = gamma + 1
        p_one_fast = speculative_decoding_plan(1.0, 1.0, 10.0, max_gamma=10)
        assert p_one_fast.implied_tv_distance == 0.0
        assert p_one_fast.beats_autoregressive_at_gamma1 is True
        assert p_one_fast.optimal_gamma == 10
        assert p_one_fast.stopping_rule_saturated is True
        assert p_one_fast.optimal_expected_tokens == 11.0
        assert p_one_fast.optimal_speedup == pytest.approx(11.0 / 2.0, rel=1e-15)
        assert p_one_fast.expected_tokens_curve == tuple(float(g + 1) for g in range(11))

        # alpha == 1.0 with c >= 1.0 -> optimal_gamma == 0
        p_one_slow = speculative_decoding_plan(1.0, 10.0, 10.0, max_gamma=5)
        assert p_one_slow.beats_autoregressive_at_gamma1 is False
        assert p_one_slow.optimal_gamma == 0
        assert p_one_slow.optimal_speedup == 1.0

        # Canonical JSON round-trip & digest
        assert SpeculativeDecodingPlan.from_json(p_one_fast.to_json()) == p_one_fast
        assert canonical_digest(p_one_fast.to_json()) == p_one_fast.canonical_digest()

    def test_speculative_decoding_exact_stopping_rule_and_unimodality_fuzz(self) -> None:
        rng = random.Random(20261202)
        for _ in range(1500):
            alpha = rng.choice([0.0, 1.0]) if rng.random() < 0.1 else rng.uniform(0.01, 0.999)
            t_target = 10.0 ** rng.uniform(-2.0, 3.0)
            c_scale = 10.0 ** rng.uniform(-3.0, 0.5)
            t_draft = t_target * c_scale
            max_g = rng.randint(1, 24)

            plan = speculative_decoding_plan(alpha, t_draft, t_target, max_gamma=max_g)
            assert len(plan.speedup_curve) == max_g + 1
            assert len(plan.expected_tokens_curve) == max_g + 1
            assert plan.speedup_curve[0] == 1.0
            assert plan.expected_tokens_curve[0] == 1.0
            assert plan.optimal_speedup == plan.speedup_curve[plan.optimal_gamma]
            assert plan.optimal_expected_tokens == plan.expected_tokens_curve[plan.optimal_gamma]
            assert plan.optimal_speedup == max(plan.speedup_curve)

            a_f = Fraction(alpha)
            c_f = Fraction(t_draft) / Fraction(t_target)
            assert plan.beats_autoregressive_at_gamma1 == (c_f < a_f)
            if c_f >= a_f:
                assert plan.optimal_gamma == 0
                assert plan.optimal_speedup == 1.0
            else:
                assert plan.optimal_gamma >= 1

            # Verify exact rational unimodality and marginal-gain stopping rule
            for g in range(max_g):
                if a_f == 1:
                    pos_gain = c_f < 1
                else:
                    ap = a_f ** (g + 1)
                    pos_gain = c_f * (1 - ap) < (1 - a_f) * ap * (g * c_f + 1)
                if g < plan.optimal_gamma:
                    assert pos_gain is True
                    assert plan.speedup_curve[g + 1] >= plan.speedup_curve[g]
                else:
                    assert pos_gain is False
                    assert plan.speedup_curve[g + 1] <= plan.speedup_curve[g]

    @pytest.mark.parametrize(
        ("alpha", "draft", "target", "max_gamma"),
        [
            (-0.01, 1.0, 10.0, 8),
            (1.01, 1.0, 10.0, 8),
            (float("nan"), 1.0, 10.0, 8),
            (float("inf"), 1.0, 10.0, 8),
            (True, 1.0, 10.0, 8),
            (False, 1.0, 10.0, 8),
            (1 + 0j, 1.0, 10.0, 8),
            (0.8, 0.0, 10.0, 8),
            (0.8, -1.0, 10.0, 8),
            (0.8, float("nan"), 10.0, 8),
            (0.8, True, 10.0, 8),
            (0.8, 1.0, 0.0, 8),
            (0.8, 1.0, -5.0, 8),
            (0.8, 1.0, float("inf"), 8),
            (0.8, 1.0, False, 8),
            (0.8, 1.0, 10.0, 0),
            (0.8, 1.0, 10.0, -3),
            (0.8, 1.0, 10.0, True),
            (0.8, 1.0, 10.0, 2.5),
            (0.8, 1.0, 10.0, 10_000),
            (0.8, 1e-300, 1e300, 8),  # c underflows float64
            (0.8, 1e300, 1e-300, 8),  # c overflows float64
        ],
    )
    def test_speculative_decoding_rejects_invalid_inputs(
        self, alpha: object, draft: object, target: object, max_gamma: object
    ) -> None:
        with pytest.raises(TargetError):
            speculative_decoding_plan(alpha, draft, target, max_gamma=max_gamma)  # type: ignore[arg-type]

    def test_speculative_decoding_subnormal_alpha_max_gamma_no_bit_explosion(self) -> None:
        t0 = time.perf_counter()
        plan = speculative_decoding_plan(5e-324, 1.0, 10.0, max_gamma=4096)
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 2.0, f"bit-length explosion suspected: took {elapsed_s:.2f}s"
        assert len(plan.expected_tokens_curve) == 4097
        assert len(plan.speedup_curve) == 4097
        assert plan.beats_autoregressive_at_gamma1 is False
        assert plan.optimal_gamma == 0
        assert plan.optimal_speedup == 1.0
        assert plan.expected_tokens_curve[0] == 1.0
        assert plan.speedup_curve[0] == 1.0
        assert all(
            plan.speedup_curve[i + 1] <= plan.speedup_curve[i]
            for i in range(len(plan.speedup_curve) - 1)
        )
        json.dumps(plan.to_json(), allow_nan=False)

        # Moderate alpha at max_gamma=4096 also drops negligible alpha^g cleanly after optimum
        t1 = time.perf_counter()
        plan_half = speculative_decoding_plan(0.5, 1.0, 100.0, max_gamma=4096)
        elapsed_half = time.perf_counter() - t1
        assert elapsed_half < 2.0
        assert plan_half.optimal_gamma == 5
        assert plan_half.optimal_speedup == max(plan_half.speedup_curve)
        assert plan_half.expected_tokens_curve[-1] == pytest.approx(2.0, rel=1e-15)
        json.dumps(plan_half.to_json(), allow_nan=False)

    def test_speculative_decoding_dropped_alpha_pow_zero_ulp_midpoint_exactness(self) -> None:
        # Exact IEEE-754 midpoint straddle at gamma=121 after alpha^g drops below 2^-120:
        # asymptotic 1/((1-alpha)*(g*c+1)) rounds UP to 2.0, while exact S(121) is
        # 1.9999999999999998.
        alpha = 0.5
        t_draft = 0.0005810950413223178
        t_target = 1266637395197960.0
        max_g = 121
        plan = speculative_decoding_plan(alpha, t_draft, t_target, max_gamma=max_g)
        assert plan.speedup_curve[max_g] == 1.9999999999999998

        # Verify bit-exact 0-ULP agreement against exact Fraction formula at every gamma = 0..121
        a_f = Fraction(alpha)
        c_f = Fraction(t_draft) / Fraction(t_target)
        one = Fraction(1)
        for g in range(max_g + 1):
            e_exact = (one - (a_f ** (g + 1))) / (one - a_f)
            s_exact = e_exact / (Fraction(g) * c_f + one)
            assert plan.expected_tokens_curve[g] == float(e_exact)
            assert plan.speedup_curve[g] == float(s_exact)
        json.dumps(plan.to_json(), allow_nan=False)
