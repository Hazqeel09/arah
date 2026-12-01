"""Tests for Lean-verified attention geometry barrier diagnostics."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from arah.arch.diagnostics import (
    dobrushin_rank_collapse_diagnostic,
    linear_attention_rank_wall,
    lse_lipschitz_check,
    multihead_pruning_bound,
    sliding_window_truncation_bound,
)
from arah.errors import ArchError


class TestSlidingWindowTruncationBound:
    def test_exact_tv_identity_and_sharp_value_bounds(self) -> None:
        p = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float64)
        mask = np.array([True, True, False, False], dtype=np.bool_)
        # Value vectors with max norm M=10.0 but tight diameter D=2.0 (clustered around [9, 0])
        values = np.array(
            [
                [9.0, 0.0],
                [10.0, 0.0],
                [8.0, 0.0],
                [9.5, 0.0],
            ],
            dtype=np.float64,
        )
        m_norm = float(np.max(np.linalg.norm(values, axis=1)))
        diameter = max(
            float(np.linalg.norm(values[i] - values[j]))
            for i in range(len(values))
            for j in range(len(values))
        )

        res = sliding_window_truncation_bound(p, mask, m_norm, value_diameter=diameter)
        assert res.tail_mass_eps == pytest.approx(0.20, abs=1e-12)
        assert res.tv_distance == pytest.approx(res.tail_mass_eps, abs=1e-12)
        assert res.tv_identity_residual < 1e-12
        assert res.max_norm_error_bound == pytest.approx(2.0 * 0.20 * m_norm, rel=1e-12)
        assert res.diameter_error_bound == pytest.approx(0.20 * diameter, rel=1e-12)
        assert res.tightest_error_bound == pytest.approx(0.20 * diameter, rel=1e-12)

        # Verify actual windowed output error is bounded by both ceilings
        q = np.where(mask, p / p[mask].sum(), 0.0)
        actual_err = float(np.linalg.norm(p @ values - q @ values))
        assert actual_err <= res.diameter_error_bound + 1e-12
        assert actual_err <= res.max_norm_error_bound + 1e-12
        json.dumps(res.to_json(), allow_nan=False)

    def test_2d_attention_and_rejections(self) -> None:
        p2 = np.array([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]])
        m2 = np.array([[True, True, False], [True, False, False]])
        res = sliding_window_truncation_bound(p2, m2, value_max_norm=3.0)
        assert res.tail_mass_eps == pytest.approx(0.6)
        assert res.per_row_tail_mass == pytest.approx((0.1, 0.6))
        assert res.diameter_error_bound is None

        # Empty kept window -> arch.empty_window
        with pytest.raises(ArchError) as exc_empty:
            sliding_window_truncation_bound([0.5, 0.5], [False, False], 1.0)
        assert exc_empty.value.code == "arch.empty_window"

        # Non-stochastic or negative entries -> arch.invalid_distribution
        with pytest.raises(ArchError) as exc_dist:
            sliding_window_truncation_bound([0.5, 0.6], [True, False], 1.0)
        assert exc_dist.value.code == "arch.invalid_distribution"
        with pytest.raises(ArchError):
            sliding_window_truncation_bound([1.2, -0.2], [True, False], 1.0)
        # Non-bool mask rejected
        with pytest.raises(ArchError):
            sliding_window_truncation_bound([0.5, 0.5], [1, 0], 1.0)


class TestLSELipschitzCheck:
    def test_sandwich_shift_and_lipschitz(self) -> None:
        a = [1.0, 2.5, -0.5, 0.2]
        b = [1.2, 2.1, -0.3, 0.8]
        res = lse_lipschitz_check(a, b, shift=7.5)
        assert res.sandwich_a_holds is True
        assert res.sandwich_b_holds is True
        assert res.shift_invariance_holds is True
        assert res.shift_invariance_error < 1e-12
        assert res.lipschitz_holds is True
        assert res.max_a <= res.lse_a <= res.max_a + math.log(len(a)) + 1e-12
        assert res.lse_abs_diff <= res.logits_linf_diff + 1e-12
        json.dumps(res.to_json(), allow_nan=False)

    def test_extreme_scales_no_warnings(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res_hi = lse_lipschitz_check([1e200, 1e200 - 1.0], [1e200, 1e200])
            assert res_hi.sandwich_a_holds is True
            assert res_hi.lipschitz_holds is True
            assert res_hi.shift_invariance_holds is True

            res_lo = lse_lipschitz_check([1e-200, -1e-200], [2e-200, 0.0])
            assert res_lo.sandwich_a_holds is True
            assert res_lo.lipschitz_holds is True

            res_308 = lse_lipschitz_check([1e308, -1e308], [1e308, -1e308])
            assert res_308.sandwich_a_holds is True
            assert res_308.lipschitz_holds is True
            assert res_308.lse_abs_diff == 0.0

    def test_validation_errors(self) -> None:
        with pytest.raises(ArchError):
            lse_lipschitz_check([1.0, 2.0], [1.0])
        with pytest.raises(ArchError):
            lse_lipschitz_check([float("nan")], [1.0])
        with pytest.raises(ArchError):
            lse_lipschitz_check([True, False], [1.0, 2.0])
        with pytest.raises(ArchError):
            lse_lipschitz_check([1 + 2j], [1.0])


class TestDobrushinRankCollapse:
    def test_uniform_identity_and_intermediate(self) -> None:
        # Uniform attention collapses to rank 1 in a single step
        unif = np.full((4, 4), 0.25)
        r_unif = dobrushin_rank_collapse_diagnostic(unif, has_residual_skip=False)
        assert r_unif.delta == pytest.approx(1.0)
        assert r_unif.contraction_factor == pytest.approx(0.0)
        assert r_unif.rank_collapse_risk is True
        assert r_unif.estimated_half_life_layers == 0.0

        # With residual skip, rank_collapse_risk flag is cleared
        r_skip = dobrushin_rank_collapse_diagnostic(unif, has_residual_skip=True)
        assert r_skip.rank_collapse_risk is False

        # Identity attention has zero overlap -> contraction factor 1.0, no collapse
        eye = np.eye(4)
        r_eye = dobrushin_rank_collapse_diagnostic(eye)
        assert r_eye.delta == pytest.approx(0.0)
        assert r_eye.contraction_factor == pytest.approx(1.0)
        assert r_eye.rank_collapse_risk is False
        assert r_eye.estimated_half_life_layers is None

        # Exact TV identity: 1 - delta == max_{i1, i2} 0.5 * sum_j |A_{i1,j} - A_{i2,j}|
        a = np.array(
            [
                [0.6, 0.3, 0.1],
                [0.2, 0.5, 0.3],
                [0.1, 0.4, 0.5],
            ]
        )
        r_mid = dobrushin_rank_collapse_diagnostic(a)
        max_tv = max(
            0.5 * float(np.sum(np.abs(a[i] - a[j]))) for i in range(len(a)) for j in range(len(a))
        )
        assert r_mid.contraction_factor == pytest.approx(max_tv, abs=1e-12)
        assert r_mid.delta == pytest.approx(1.0 - max_tv, abs=1e-12)
        json.dumps(r_mid.to_json(), allow_nan=False)

    def test_invalid_matrix_rejected(self) -> None:
        with pytest.raises(ArchError) as exc:
            dobrushin_rank_collapse_diagnostic([[0.5, 0.6], [0.5, 0.5]])
        assert exc.value.code == "arch.invalid_distribution"


class TestLinearAttentionRankWall:
    def test_eckart_young_mirsky_floor(self) -> None:
        wall = linear_attention_rank_wall(seq_len_n=16, feature_dim_r=4)
        assert wall.frobenius_sq_floor == 12.0
        assert wall.frobenius_floor == pytest.approx(math.sqrt(12.0))
        assert wall.spectral_floor == 1.0
        assert wall.impossible_exact_recall is True
        assert wall.actual_frobenius_sq is None

        # Optimal rank-4 projector achieves exact floor equality ||I_16 - P_4||_F^2 == 12
        proj = np.zeros((16, 16), dtype=np.float64)
        for i in range(4):
            proj[i, i] = 1.0
        res_opt = linear_attention_rank_wall(16, 4, attn_approx=proj)
        assert res_opt.actual_rank == 4
        assert res_opt.actual_frobenius_sq == pytest.approx(12.0, abs=1e-12)
        assert res_opt.floor_satisfied is True

        # Random rank-4 matrix strictly respects the floor
        rng = np.random.default_rng(31)
        u = rng.standard_normal((16, 4))
        v = rng.standard_normal((4, 16))
        res_rand = linear_attention_rank_wall(16, 4, attn_approx=u @ v)
        assert res_rand.actual_rank is not None
        assert res_rand.actual_rank <= 4
        assert res_rand.actual_frobenius_sq is not None
        assert res_rand.actual_frobenius_sq >= 12.0
        assert res_rand.floor_satisfied is True

        # Sufficient feature dim r >= n allows exact recall
        res_ok = linear_attention_rank_wall(8, 8, attn_approx=np.eye(8))
        assert res_ok.impossible_exact_recall is False
        assert res_ok.frobenius_sq_floor == 0.0
        assert res_ok.actual_frobenius_sq == 0.0
        json.dumps(res_ok.to_json(), allow_nan=False)

    def test_validation_errors(self) -> None:
        with pytest.raises(ArchError):
            linear_attention_rank_wall(0, 4)
        with pytest.raises(ArchError):
            linear_attention_rank_wall(4, -1)
        with pytest.raises(ArchError):
            linear_attention_rank_wall(True, 4)  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            linear_attention_rank_wall(4, 2, attn_approx=np.eye(3))


class TestMultiheadPruningBound:
    def test_orthogonal_vs_correlated_heads(self) -> None:
        # 4 mutually orthogonal heads
        ortho = np.eye(4, dtype=np.float64) * np.array([[3.0], [4.0], [5.0], [12.0]])
        res_o = multihead_pruning_bound(ortho, dropped_indices=[0, 1])
        assert res_o.heads_orthogonal is True
        assert res_o.orthogonality_defect < 1e-12
        assert res_o.triangle_bound == pytest.approx(7.0)
        assert res_o.pythagorean_bound == pytest.approx(5.0)
        assert res_o.actual_error == pytest.approx(5.0)
        assert res_o.triangle_holds is True
        assert res_o.pythagorean_holds is True
        assert res_o.kept_indices == (2, 3)

        # Identical positively correlated heads violate Pythagorean bound but obey triangle bound
        corr = [np.array([3.0, 0.0]), np.array([4.0, 0.0]), np.array([0.0, 1.0])]
        res_c = multihead_pruning_bound(corr, dropped_indices=[0, 1])
        assert res_c.heads_orthogonal is False
        assert res_c.orthogonality_defect == pytest.approx(1.0)
        assert res_c.actual_error == pytest.approx(7.0)
        assert res_c.triangle_bound == pytest.approx(7.0)
        assert res_c.pythagorean_bound == pytest.approx(5.0)
        assert res_c.triangle_holds is True
        assert res_c.pythagorean_holds is False
        json.dumps(res_c.to_json(), allow_nan=False)

    def test_extreme_scales_and_empty_dropped(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            hi = np.array([[3e200, 0.0], [0.0, 4e200]], dtype=np.float64)
            res_hi = multihead_pruning_bound(hi, dropped_indices=[0, 1])
            assert res_hi.pythagorean_bound == pytest.approx(5e200, rel=1e-12)
            assert res_hi.actual_error == pytest.approx(5e200, rel=1e-12)

            lo = np.array([[3e-200, 0.0], [0.0, 4e-200]], dtype=np.float64)
            res_lo = multihead_pruning_bound(lo, dropped_indices=[0, 1])
            assert res_lo.pythagorean_bound == pytest.approx(5e-200, rel=1e-12)
            assert res_lo.actual_error == pytest.approx(5e-200, rel=1e-12)

            empty = multihead_pruning_bound(hi, dropped_indices=[])
            assert empty.actual_error == 0.0
            assert empty.kept_indices == (0, 1)

    def test_validation_errors(self) -> None:
        heads = [np.ones(4), np.ones(4)]
        with pytest.raises(ArchError):
            multihead_pruning_bound(heads, dropped_indices=[0, 0])
        with pytest.raises(ArchError):
            multihead_pruning_bound(heads, dropped_indices=[2])
        with pytest.raises(ArchError):
            multihead_pruning_bound([np.ones(4), np.ones(5)], dropped_indices=[0])

    def test_multihead_pruning_mixed_extreme_scales(self) -> None:
        parallel = [np.array([1e200, 0.0]), np.array([1e-200, 0.0])]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = multihead_pruning_bound(parallel, dropped_indices=[0, 1])
        assert res.per_dropped_head_norms[0] == pytest.approx(1e200, rel=1e-12)
        assert res.per_dropped_head_norms[1] == pytest.approx(1e-200, rel=1e-12)
        assert res.orthogonality_defect == pytest.approx(1.0, rel=1e-12)
        assert res.heads_orthogonal is False

        ortho = [np.array([1e200, 0.0]), np.array([0.0, 1e-200])]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res_o = multihead_pruning_bound(ortho, dropped_indices=[0, 1])
        assert res_o.per_dropped_head_norms[0] == pytest.approx(1e200, rel=1e-12)
        assert res_o.per_dropped_head_norms[1] == pytest.approx(1e-200, rel=1e-12)
        assert res_o.orthogonality_defect == 0.0
        assert res_o.heads_orthogonal is True

    def test_lse_lipschitz_ulp_aware_shift_tolerance_1e16_to_1e20(self) -> None:
        for mag in (1e16, 1e17, 1e18, 1e19, 1e20):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res = lse_lipschitz_check([mag, mag], [mag, mag])
            assert res.shift_invariance_holds is True, f"failed at {mag}"
            assert res.lipschitz_holds is True
            assert res.sandwich_a_holds is True

    def test_row_stochastic_fsum_overflow_raises_arch_error(self) -> None:
        with pytest.raises(ArchError) as exc_win:
            sliding_window_truncation_bound([1e308, 1e308], [True, False], value_max_norm=1.0)
        assert exc_win.value.code == "arch.invalid_distribution"

        with pytest.raises(ArchError) as exc_dob:
            dobrushin_rank_collapse_diagnostic([[1e308, 1e308], [1e308, 1e308]])
        assert exc_dob.value.code == "arch.invalid_distribution"
