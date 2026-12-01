"""Tests for ``arah.tgt.roofline`` (Lean-verified Theorems 3, 4, 5)."""

from __future__ import annotations

import math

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
