"""Tests for Lean-verified attention geometry barrier diagnostics."""

from __future__ import annotations

import ast
import itertools
import json
import math
import subprocess
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arah.arch.diagnostics import (
    dobrushin_rank_collapse_diagnostic,
    linear_attention_rank_wall,
    lse_lipschitz_check,
    markov_mixing_diagnostic,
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
        assert res.diameter_error_bound is not None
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
            linear_attention_rank_wall(True, 4)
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


class TestMarkovMixingDiagnostic:
    def test_n1_and_n2_exact_lazy_gap_2p(self) -> None:
        # Degenerate n = 1 chain
        r1 = markov_mixing_diagnostic([[1.0]])
        assert r1.n_states == 1
        assert r1.stationary == (1.0,)
        assert r1.is_reversible is True
        assert r1.spectral_gap == 1.0
        assert r1.relaxation_time == 1.0
        assert r1.cheeger_conductance is None
        assert r1.cheeger_sandwich_holds is True
        json.dumps(r1.to_json(), allow_nan=False)

        # Exact n = 2 symmetric chain [[1-p, p], [p, 1-p]] for 0 < p <= 0.5 has gap = 2p, Phi = p
        for p in (0.05, 0.25, 0.5):
            mat = np.array([[1.0 - p, p], [p, 1.0 - p]], dtype=np.float64)
            rep = markov_mixing_diagnostic(mat, eps=1e-2)
            assert rep.is_reversible is True
            assert rep.reversibility_residual < 1e-14
            assert rep.stationary == pytest.approx((0.5, 0.5), abs=1e-12)
            assert rep.spectral_gap == pytest.approx(2.0 * p, abs=1e-12)
            assert rep.second_eigenvalue_modulus == pytest.approx(1.0 - 2.0 * p, abs=1e-12)
            assert rep.relaxation_time == pytest.approx(1.0 / (2.0 * p), rel=1e-12)
            assert rep.cheeger_conductance == pytest.approx(p, abs=1e-12)
            assert rep.cheeger_exact is True
            assert rep.cheeger_lower_bound == pytest.approx(1.0 / (2.0 * p), rel=1e-12)
            assert rep.cheeger_upper_bound == pytest.approx(2.0 / (p * p), rel=1e-12)
            assert rep.cheeger_sandwich_holds is True
            assert rep.mixing_time_lower_bound is not None
            assert rep.mixing_time_upper_bound is not None
            assert rep.mixing_time_lower_bound <= rep.mixing_time_upper_bound
            json.dumps(rep.to_json(), allow_nan=False)

        # Applying lazy=True to [[1 - 2p, 2p], [2p, 1 - 2p]] yields off-diagonal p and gap 2p
        p_val = 0.2
        mat_raw = np.array([[1.0 - 2.0 * p_val, 2.0 * p_val], [2.0 * p_val, 1.0 - 2.0 * p_val]])
        rep_lazy = markov_mixing_diagnostic(mat_raw, lazy=True)
        assert rep_lazy.lazy_applied is True
        assert rep_lazy.spectral_gap == pytest.approx(2.0 * p_val, abs=1e-12)
        assert rep_lazy.cheeger_conductance == pytest.approx(p_val, abs=1e-12)
        assert rep_lazy.cheeger_sandwich_holds is True

    def test_periodic_disconnected_and_uniform_attention_collapse(self) -> None:
        # Periodic 2-cycle: lazy=False has gamma=0, relaxation_time=None (never inf in JSON!),
        # while Cheeger Phi^2/2 <= 1 - lambda_2 <= 2*Phi holds on right_spectral_gap=2.0.
        cyc2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        r_per = markov_mixing_diagnostic(cyc2, lazy=False)
        assert r_per.stationary == pytest.approx((0.5, 0.5), abs=1e-12)
        assert r_per.is_reversible is True
        assert r_per.second_eigenvalue_modulus == pytest.approx(1.0, abs=1e-12)
        assert r_per.spectral_gap == 0.0
        assert r_per.right_spectral_gap == pytest.approx(2.0, abs=1e-12)
        assert r_per.relaxation_time is None
        assert r_per.mixing_time_lower_bound is None
        assert r_per.mixing_time_upper_bound is None
        assert r_per.cheeger_conductance == pytest.approx(1.0, abs=1e-12)
        assert r_per.cheeger_sandwich_holds is True
        json.dumps(r_per.to_json(), allow_nan=False)

        # Lazy 2-cycle mixes in 1 step
        r_per_lazy = markov_mixing_diagnostic(cyc2, lazy=True)
        assert r_per_lazy.spectral_gap == pytest.approx(1.0, abs=1e-12)
        assert r_per_lazy.relaxation_time == pytest.approx(1.0, abs=1e-12)
        assert r_per_lazy.cheeger_sandwich_holds is True

        # Disconnected components: gamma=0, Phi=0, relaxation_time=None, sandwich holds vacuously
        disc = np.block(
            [
                [np.full((2, 2), 0.5), np.zeros((2, 2))],
                [np.zeros((2, 2)), np.full((2, 2), 0.5)],
            ]
        )
        r_disc = markov_mixing_diagnostic(disc)
        assert r_disc.is_reversible is True
        assert r_disc.spectral_gap == 0.0
        assert r_disc.relaxation_time is None
        assert r_disc.cheeger_conductance == 0.0
        assert r_disc.cheeger_lower_bound is None
        assert r_disc.cheeger_upper_bound is None
        assert r_disc.cheeger_sandwich_holds is True
        json.dumps(r_disc.to_json(), allow_nan=False)

        # Near-uniform attention collapse: lambda_* ~ 0, gamma ~ 1
        unif = np.full((6, 6), 1.0 / 6.0, dtype=np.float64)
        r_unif = markov_mixing_diagnostic(unif)
        assert r_unif.second_eigenvalue_modulus < 1e-12
        assert r_unif.spectral_gap == pytest.approx(1.0, abs=1e-12)
        assert r_unif.relaxation_time == pytest.approx(1.0, abs=1e-12)
        assert r_unif.cheeger_conductance == pytest.approx(0.5, abs=1e-12)
        assert r_unif.cheeger_sandwich_holds is True

    @pytest.mark.parametrize("clique_size", [4, 8])
    def test_barbell_graph_exact_and_fiedler_sweep_cheeger_sandwich(self, clique_size: int) -> None:
        # Two cliques of size k connected by a single bridge -> n=8 (exact <=14) and n=16 (sweep)
        n = 2 * clique_size
        adj = np.zeros((n, n), dtype=np.float64)
        for offset in (0, clique_size):
            for i in range(offset, offset + clique_size):
                for j in range(offset, offset + clique_size):
                    if i != j:
                        adj[i, j] = 1.0
        # Single bridge between vertex (clique_size - 1) and vertex clique_size
        adj[clique_size - 1, clique_size] = 1.0
        adj[clique_size, clique_size - 1] = 1.0
        deg = adj.sum(axis=1)
        p = adj / deg[:, None]

        rep = markov_mixing_diagnostic(p, lazy=True, eps=1e-2)
        assert rep.is_reversible is True
        assert rep.reversibility_residual < 1e-12
        assert rep.cheeger_exact is (n <= 14)
        assert rep.cheeger_conductance is not None
        assert rep.cheeger_conductance > 0.0
        assert rep.relaxation_time is not None
        assert rep.cheeger_lower_bound is not None
        assert rep.cheeger_upper_bound is not None
        assert rep.cheeger_lower_bound <= rep.relaxation_time + 1e-9
        assert rep.relaxation_time <= rep.cheeger_upper_bound + 1e-9
        assert rep.cheeger_sandwich_holds is True
        assert rep.mixing_time_lower_bound is not None
        assert rep.mixing_time_upper_bound is not None
        assert rep.mixing_time_lower_bound <= rep.mixing_time_upper_bound
        json.dumps(rep.to_json(), allow_nan=False)

    def test_nonuniform_reversible_stationary_supply_nonreversible_and_absorbing(self) -> None:
        # Non-uniform reversible birth-death chain with geometric stationary pi_i propto 2^(-i)
        n = 5
        pi_true = np.array([2.0 ** (-i) for i in range(n)], dtype=np.float64)
        pi_true /= pi_true.sum()
        p = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            if i + 1 < n:
                p[i, i + 1] = 0.25
            if i - 1 >= 0:
                p[i, i - 1] = 0.5
            p[i, i] = 1.0 - p[i].sum()

        rep_auto = markov_mixing_diagnostic(p)
        assert rep_auto.is_reversible is True
        assert rep_auto.stationary == pytest.approx(tuple(pi_true), abs=1e-11)
        assert rep_auto.cheeger_sandwich_holds is True

        rep_supplied = markov_mixing_diagnostic(p, stationary=pi_true)
        assert rep_supplied.spectral_gap == pytest.approx(rep_auto.spectral_gap, abs=1e-12)

        # Wrong stationary rejected
        with pytest.raises(ArchError) as exc_stat:
            markov_mixing_diagnostic(p, stationary=np.full(n, 1.0 / n))
        assert exc_stat.value.code == "arch.invalid_distribution"

        # Non-reversible directed cycle with self-loops (like directional attention routing)
        p_dir = np.array(
            [
                [0.2, 0.8, 0.0],
                [0.0, 0.2, 0.8],
                [0.8, 0.0, 0.2],
            ],
            dtype=np.float64,
        )
        rep_dir = markov_mixing_diagnostic(p_dir)
        assert rep_dir.is_reversible is False
        assert rep_dir.reversibility_residual > 0.1
        assert rep_dir.spectral_gap > 0.0
        assert rep_dir.relaxation_time is not None
        assert rep_dir.cheeger_sandwich_holds is False
        json.dumps(rep_dir.to_json(), allow_nan=False)

        # Absorbing chains with transient state (pi = [0, 1] or [1, 0]) -> NOT reversible!
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_abs = markov_mixing_diagnostic([[0.5, 0.5], [0.0, 1.0]])
            rep_abs2 = markov_mixing_diagnostic([[1.0, 0.0], [0.5, 0.5]])
        assert rep_abs.stationary == pytest.approx((0.0, 1.0), abs=1e-12)
        assert rep_abs.is_reversible is False
        assert rep_abs.spectral_gap == pytest.approx(0.5, abs=1e-12)
        assert rep_abs.cheeger_conductance is None
        assert rep_abs.cheeger_sandwich_holds is False
        assert rep_abs2.stationary == pytest.approx((1.0, 0.0), abs=1e-12)
        assert rep_abs2.is_reversible is False
        assert rep_abs2.cheeger_sandwich_holds is False
        json.dumps(rep_abs.to_json(), allow_nan=False)
        json.dumps(rep_abs2.to_json(), allow_nan=False)

    def test_tiny_gap_no_zero_clamping_nonlazy_cheeger_and_large_disconnected(self) -> None:
        # Ultra-weak irreducible chain (p=1e-15) must not clamp spectral_gap or Phi to 0
        p_tiny = 1e-15
        mat_tiny = np.array([[1.0 - p_tiny, p_tiny], [p_tiny, 1.0 - p_tiny]], dtype=np.float64)
        for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
            rep = markov_mixing_diagnostic(mat_tiny, lazy=lazy_flag)
            expected_phi = factor * p_tiny
            expected_gap = 2.0 * expected_phi
            assert rep.is_reversible is True
            assert rep.spectral_gap > 0.0
            assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-9)
            assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-9)
            assert rep.cheeger_conductance is not None
            assert rep.cheeger_conductance > 0.0
            assert rep.cheeger_conductance == pytest.approx(expected_phi, rel=1e-9)
            assert rep.relaxation_time is not None
            assert rep.relaxation_time == pytest.approx(1.0 / expected_gap, rel=1e-9)
            assert rep.cheeger_sandwich_holds is True
            json.dumps(rep.to_json(), allow_nan=False)

        # Tiny-transition one-way directed 3-cycle MUST NOT be falsely marked reversible
        p_oneway = np.array(
            [
                [1.0 - 1e-15, 1e-15, 0.0],
                [0.0, 1.0 - 1e-15, 1e-15],
                [1e-15, 0.0, 1.0 - 1e-15],
            ],
            dtype=np.float64,
        )
        rep_ow = markov_mixing_diagnostic(p_oneway)
        assert rep_ow.is_reversible is False
        assert rep_ow.cheeger_sandwich_holds is False

        # Non-lazy irreducible reversible chain with negative lambda_2 = -0.8
        # spectral_gap = 0.2, right_spectral_gap = 1.8, Phi = 0.9:
        # Phi^2/2 = 0.405 <= 1 - lambda_2 = 1.8 <= 2*Phi = 1.8 holds!
        mat_neg = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float64)
        rep_neg = markov_mixing_diagnostic(mat_neg, lazy=False)
        assert rep_neg.is_reversible is True
        assert rep_neg.spectral_gap == pytest.approx(0.2, abs=1e-12)
        assert rep_neg.right_spectral_gap == pytest.approx(1.8, abs=1e-12)
        assert rep_neg.cheeger_conductance == pytest.approx(0.9, abs=1e-12)
        assert rep_neg.cheeger_sandwich_holds is True

        # For n > 14, cheeger_exact is True iff phi == 0.0 is certified by >= 2 closed SCCs
        disc16 = np.block(
            [
                [np.full((8, 8), 1.0 / 8.0), np.zeros((8, 8))],
                [np.zeros((8, 8)), np.full((8, 8), 1.0 / 8.0)],
            ]
        )
        r_disc16 = markov_mixing_diagnostic(disc16)
        assert r_disc16.cheeger_conductance == 0.0
        assert r_disc16.cheeger_exact is True
        assert r_disc16.cheeger_sandwich_holds is True

        # Weakly coupled n=16 irreducible barbell -> phi > 0 and cheeger_exact is False
        barbell16 = disc16.copy()
        barbell16[7, :] *= 1.0 - 1e-12
        barbell16[7, 8] = 1e-12
        barbell16[8, :] *= 1.0 - 1e-12
        barbell16[8, 7] = 1e-12
        r_b16 = markov_mixing_diagnostic(barbell16, lazy=True)
        assert r_b16.is_reversible is True
        assert r_b16.cheeger_conductance is not None
        assert r_b16.cheeger_conductance > 0.0
        assert r_b16.cheeger_exact is False
        assert r_b16.spectral_gap > 0.0
        assert r_b16.cheeger_sandwich_holds is True

    def test_gth_extreme_stationary_birth_death_and_underflow_free_cheeger(self) -> None:
        # 1. Extreme 2-state chains spanning pi_0 in [1e-290, 1e-10]
        for pi0 in (1e-10, 1e-20, 1e-100, 1e-290):
            p = np.array([[0.5, 0.5], [0.5 * pi0, 1.0 - 0.5 * pi0]], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p)
            exact = np.array([pi0 / (1.0 + pi0), 1.0 / (1.0 + pi0)], dtype=np.float64)
            got = np.asarray(rep.stationary, dtype=np.float64)
            max_rel_err = float(np.max(np.abs(got - exact) / exact))
            assert max_rel_err <= 1e-14
            assert rep.pi_min > 0.0
            assert rep.is_reversible is True
            assert rep.cheeger_sandwich_holds is True
            json.dumps(rep.to_json(), allow_nan=False)

        # 2. 20-state birth-death chain (p_up=0.01, p_down=0.99, exact pi_19 ~ 1.198e-38)
        n = 20
        p_bd = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            if i + 1 < n:
                p_bd[i, i + 1] = 0.01
            if i - 1 >= 0:
                p_bd[i, i - 1] = 0.99
            p_bd[i, i] = 1.0 - math.fsum(p_bd[i].tolist())
        ratio = 0.01 / 0.99
        exact_bd = np.array([ratio**i for i in range(n)], dtype=np.float64)
        exact_bd /= math.fsum(exact_bd.tolist())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_bd = markov_mixing_diagnostic(p_bd)
        got_bd = np.asarray(rep_bd.stationary, dtype=np.float64)
        assert float(np.max(np.abs(got_bd - exact_bd) / exact_bd)) <= 1e-14
        assert rep_bd.stationary[19] == pytest.approx(exact_bd[19], rel=1e-14)
        assert rep_bd.is_reversible is True
        assert rep_bd.cheeger_sandwich_holds is True
        json.dumps(rep_bd.to_json(), allow_nan=False)

        # 3. Underflow-resistant pi=[1e-250, 1e-200, 1.0], P[0,1]=1e-250 across all 6 permutations
        p3_base = np.array(
            [
                [1.0 - 1e-250, 1e-250, 0.0],
                [1e-300, 0.5 - 1e-300, 0.5],
                [0.0, 0.5e-200, 1.0 - 0.5e-200],
            ],
            dtype=np.float64,
        )
        exact3 = np.array([1e-250, 1e-200, 1.0], dtype=np.float64)
        exact3 /= math.fsum(exact3.tolist())
        for perm in itertools.permutations(range(3)):
            idx = list(perm)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep3 = markov_mixing_diagnostic(p3_base[np.ix_(idx, idx)])
            got3 = np.asarray(rep3.stationary, dtype=np.float64)
            assert float(np.max(np.abs(got3 - exact3[idx]) / exact3[idx])) <= 1e-14
            assert rep3.is_reversible is True
            assert rep3.cheeger_conductance == pytest.approx(1e-250, rel=1e-12)
            assert rep3.right_spectral_gap == pytest.approx(1e-250, rel=1e-12)
            assert rep3.cheeger_sandwich_holds is True
            json.dumps(rep3.to_json(), allow_nan=False)

        # 4. Non-reversible extreme-scale chain with sub-underflow one-way cycle on low-pi states
        p_nr_extreme = np.array(
            [
                [1.0 - 1e-200 - 1e-100, 1e-200, 0.0, 1e-100],
                [0.0, 1.0 - 1e-200 - 1e-100, 1e-200, 1e-100],
                [1e-200, 0.0, 1.0 - 1e-200 - 1e-100, 1e-100],
                [1e-300, 1e-300, 1e-300, 1.0 - 3e-300],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_nr = markov_mixing_diagnostic(p_nr_extreme)
        assert rep_nr.is_reversible is False
        assert rep_nr.cheeger_sandwich_holds is False
        json.dumps(rep_nr.to_json(), allow_nan=False)

    def test_gth_permutation_invariance_fill_in_underflow_and_graded_cycles(self) -> None:
        # 1. 3-state path whose hub pivot produces 1e-250 * 1e-90 = 1e-340 fill-in underflow
        p_path = np.array(
            [
                [1.0 - 1e-250, 0.0, 1e-250],
                [0.0, 1.0 - 1e-100, 1e-100],
                [0.5, 0.5e-90, 0.5 - 0.5e-90],
            ],
            dtype=np.float64,
        )
        exact_path = np.array([1.0, 1e-240, 2e-250], dtype=np.float64)
        exact_path /= math.fsum(exact_path.tolist())
        for perm in itertools.permutations(range(3)):
            idx = list(perm)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p_path[np.ix_(idx, idx)])
            pi_orig = np.empty(3, dtype=np.float64)
            for pos, orig in enumerate(idx):
                pi_orig[orig] = rep.stationary[pos]
            assert float(np.max(np.abs(pi_orig - exact_path) / exact_path)) <= 1e-14
            assert rep.is_reversible is True
            assert rep.cheeger_sandwich_holds is True
            json.dumps(rep.to_json(), allow_nan=False)

        # 2. Reversible graded 3-cycle (all vertices degree 2; every pivot fill-in < 1e-280)
        p_rcyc = np.array(
            [
                [1.0 - 1e-190 - 1e-300, 1e-190, 1e-300],
                [1e-130, 1.0 - 1e-130 - 1e-290, 1e-290],
                [1e-180, 1e-230, 1.0 - 1e-180 - 1e-230],
            ],
            dtype=np.float64,
        )
        exact_rcyc = np.array([1.0, 1e-60, 1e-120], dtype=np.float64)
        exact_rcyc /= math.fsum(exact_rcyc.tolist())
        for perm in itertools.permutations(range(3)):
            idx = list(perm)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p_rcyc[np.ix_(idx, idx)])
            pi_orig = np.empty(3, dtype=np.float64)
            for pos, orig in enumerate(idx):
                pi_orig[orig] = rep.stationary[pos]
            assert float(np.max(np.abs(pi_orig - exact_rcyc) / exact_rcyc)) <= 1e-14
            assert rep.is_reversible is True
            assert rep.cheeger_sandwich_holds is True
            json.dumps(rep.to_json(), allow_nan=False)

        # 3. Non-reversible graded 3-cycle where every float64 pivot fill-in underflows to 0
        p_nrcyc = np.array(
            [
                [1.0 - 1e-100 - 1e-280, 1e-280, 1e-100],
                [1e-120, 1.0 - 1e-120 - 1e-280, 1e-280],
                [1e-280, 1e-140, 1.0 - 1e-140 - 1e-280],
            ],
            dtype=np.float64,
        )
        exact_nrcyc = np.array([1e-40, 1e-20, 1.0], dtype=np.float64)
        exact_nrcyc /= math.fsum(exact_nrcyc.tolist())
        for perm in itertools.permutations(range(3)):
            idx = list(perm)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p_nrcyc[np.ix_(idx, idx)])
            pi_orig = np.empty(3, dtype=np.float64)
            for pos, orig in enumerate(idx):
                pi_orig[orig] = rep.stationary[pos]
            assert float(np.max(np.abs(pi_orig - exact_nrcyc) / exact_nrcyc)) <= 1e-14
            assert rep.is_reversible is False
            assert rep.cheeger_sandwich_holds is False
            json.dumps(rep.to_json(), allow_nan=False)

    def test_row_scaled_detailed_balance_rejects_graded_nonreversible(self) -> None:
        # Low-mass state 0 routes 100% of its escape mass one-way to state 1 (pi ~ [1e-38, 1e-10])
        # Global Q and S Frobenius norms are dominated by (1, 2), so local row-scaled check is key.
        p_graded_nr = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.5, 0.5],
                [1e-38, 0.5e-10, 1.0 - 0.5e-10 - 1e-38],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_nr = markov_mixing_diagnostic(p_graded_nr)
        assert rep_nr.is_reversible is False
        assert rep_nr.cheeger_sandwich_holds is False
        assert rep_nr.mixing_time_upper_bound is None
        assert rep_nr.mixing_time_lower_bound is None
        json.dumps(rep_nr.to_json(), allow_nan=False)

        # Genuine reversible chain with 1e-13 noise-level perturbation remains reversible
        p_rev_noisy = np.array(
            [
                [0.5 - 1e-13, 0.5, 1e-13],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_rev = markov_mixing_diagnostic(p_rev_noisy)
        assert rep_rev.is_reversible is True
        assert rep_rev.cheeger_sandwich_holds is True
        json.dumps(rep_rev.to_json(), allow_nan=False)

    def test_graded_weakly_coupled_chains_and_large_barbell_incidence_svd(self) -> None:
        # 1. Graded + weakly-coupled 5-state reversible chain (lazy=False and lazy=True)
        for bridge in (1e-15, 1e-16, 1e-20):
            q_sym = np.zeros((5, 5), dtype=np.float64)
            q_sym[0, 1] = q_sym[1, 0] = 1e-10
            q_sym[1, 2] = q_sym[2, 1] = 1.0
            q_sym[2, 3] = q_sym[3, 2] = bridge
            q_sym[3, 4] = q_sym[4, 3] = 1.0
            p_gw = q_sym / 2.0
            for i in range(5):
                p_gw[i, i] = 1.0 - math.fsum(p_gw[i].tolist())
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep = markov_mixing_diagnostic(p_gw, lazy=lazy_flag)
                expected_rgap = factor * (5.0 / 12.0) * bridge
                assert rep.is_reversible is True
                assert rep.right_spectral_gap == pytest.approx(expected_rgap, rel=1e-5)
                assert rep.relaxation_time is not None
                assert rep.relaxation_time == pytest.approx(1.0 / rep.spectral_gap, rel=1e-12)
                assert rep.cheeger_sandwich_holds is True
                json.dumps(rep.to_json(), allow_nan=False)

        # 2. Graded + weakly-coupled n=16 chain (Fiedler sweep cut path)
        for bridge in (1e-15, 1e-16, 1e-20):
            n16 = 16
            q16 = np.zeros((n16, n16), dtype=np.float64)
            q16[0, 1] = q16[1, 0] = 1e-10
            for i in range(1, 8):
                for j in range(i + 1, 8):
                    q16[i, j] = q16[j, i] = 1.0 / 7.0
            for i in range(8, 16):
                for j in range(i + 1, 16):
                    q16[i, j] = q16[j, i] = 1.0 / 7.0
            q16[7, 8] = q16[8, 7] = bridge
            p16 = q16 / 2.0
            for i in range(n16):
                p16[i, i] = 1.0 - math.fsum(p16[i].tolist())
            for lazy_flag in (False, True):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep16 = markov_mixing_diagnostic(p16, lazy=lazy_flag)
                assert rep16.is_reversible is True
                assert rep16.cheeger_conductance is not None
                assert rep16.cheeger_conductance > 0.0
                assert rep16.cheeger_sandwich_holds is True
                json.dumps(rep16.to_json(), allow_nan=False)

        # 3. Large weakly-coupled barbell (n=100, eps=1e-15) via incidence SVD within < 0.5s
        k = 50
        disc100 = np.block(
            [
                [np.full((k, k), 1.0 / k), np.zeros((k, k))],
                [np.zeros((k, k)), np.full((k, k), 1.0 / k)],
            ]
        )
        for eps in (1e-8, 1e-15):
            barbell100 = disc100.copy()
            barbell100[k - 1, :] *= 1.0 - eps
            barbell100[k - 1, k] = eps
            barbell100[k, :] *= 1.0 - eps
            barbell100[k, k - 1] = eps
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep100 = markov_mixing_diagnostic(barbell100, lazy=True)
            elapsed = time.perf_counter() - t0
            expected_phi = 0.5 * eps / k
            expected_gap = 2.0 * expected_phi
            assert rep100.is_reversible is True
            assert rep100.cheeger_conductance == pytest.approx(expected_phi, rel=1e-5)
            assert rep100.right_spectral_gap == pytest.approx(expected_gap, rel=1e-5)
            assert rep100.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep100.to_json(), allow_nan=False)

    def test_extreme_metastable_paths_graded_clique_and_uniform_chains(self) -> None:
        # 1. 5-state doubly-stochastic path with tiny tail edge across permutations
        for tail in (1e-28, 1e-29, 1e-30, 1e-100, 1e-250):
            q_path = np.zeros((5, 5), dtype=np.float64)
            q_path[0, 1] = q_path[1, 0] = tail
            for i in range(1, 4):
                q_path[i, i + 1] = q_path[i + 1, i] = 1.0
            p_path = q_path / 2.0
            for i in range(5):
                p_path[i, i] = 1.0 - math.fsum(p_path[i].tolist())
            expected_gap = 0.625 * tail
            for perm in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 3, 0, 4, 1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep = markov_mixing_diagnostic(p_path[np.ix_(perm, perm)])
                assert rep.is_reversible is True
                assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                assert rep.cheeger_sandwich_holds is True
                json.dumps(rep.to_json(), allow_nan=False)

        # 2. 6-state K_5 + 1 graded vertex where Perron SVD noise exceeds the true Fiedler gap
        for eps in (1e-28, 1e-30, 1e-50, 1e-100):
            q_k5 = np.zeros((6, 6), dtype=np.float64)
            for i in range(1, 6):
                for j in range(i + 1, 6):
                    q_k5[i, j] = q_k5[j, i] = 0.2
            q_k5[0, 1] = q_k5[1, 0] = 1e-11 * eps
            pi_weights = np.array([1e-11, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            p_k5 = q_k5 / pi_weights[:, None]
            for i in range(6):
                p_k5[i, i] = 1.0 - math.fsum(p_k5[i].tolist())
            for perm in ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [3, 4, 0, 5, 1, 2]):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep = markov_mixing_diagnostic(p_k5[np.ix_(perm, perm)])
                assert rep.is_reversible is True
                assert rep.right_spectral_gap == pytest.approx(eps, rel=1e-10)
                assert rep.spectral_gap == pytest.approx(eps, rel=1e-10)
                assert rep.cheeger_sandwich_holds is True
                json.dumps(rep.to_json(), allow_nan=False)

        # 3. 3-state uniform-pi metastable chain across both lazy=False and lazy=True
        for eps in (1e-33, 1e-35, 1e-50, 1e-100):
            p_meta = np.array(
                [
                    [1.0 - eps, eps, 0.0],
                    [eps, 0.5 - eps, 0.5],
                    [0.0, 0.5, 0.5],
                ],
                dtype=np.float64,
            )
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                expected_gap = factor * 1.5 * eps
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep = markov_mixing_diagnostic(p_meta, lazy=lazy_flag)
                assert rep.is_reversible is True
                assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                assert rep.relaxation_time is not None
                assert math.isfinite(rep.relaxation_time)
                assert rep.relaxation_time == pytest.approx(1.0 / expected_gap, rel=1e-12)
                assert rep.mixing_time_upper_bound is not None
                assert math.isfinite(rep.mixing_time_upper_bound)
                assert rep.cheeger_sandwich_holds is True
                json.dumps(rep.to_json(), allow_nan=False)

        # 4. 4-cycle with two ultra-weak bridges and bipartite K_{8,8} non-lazy preservation
        p_cyc4 = np.array(
            [
                [0.5 - 1e-50, 0.5, 0.0, 1e-50],
                [0.5, 0.5 - 1e-50, 1e-50, 0.0],
                [0.0, 1e-50, 0.5 - 1e-50, 0.5],
                [1e-50, 0.0, 0.5, 0.5 - 1e-50],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_c4 = markov_mixing_diagnostic(p_cyc4)
        assert rep_c4.is_reversible is True
        assert rep_c4.right_spectral_gap == pytest.approx(2e-50, rel=1e-12)
        assert rep_c4.cheeger_sandwich_holds is True
        json.dumps(rep_c4.to_json(), allow_nan=False)

        k88 = np.block(
            [
                [np.zeros((8, 8)), np.full((8, 8), 1.0 / 8.0)],
                [np.full((8, 8), 1.0 / 8.0), np.zeros((8, 8))],
            ]
        )
        rep_k88 = markov_mixing_diagnostic(k88, lazy=False)
        assert rep_k88.is_reversible is True
        assert rep_k88.spectral_gap == 0.0
        assert rep_k88.right_spectral_gap == pytest.approx(1.0, abs=1e-12)
        assert rep_k88.relaxation_time is None
        assert rep_k88.cheeger_sandwich_holds is True
        rep_k88_lazy = markov_mixing_diagnostic(k88, lazy=True)
        assert rep_k88_lazy.spectral_gap == pytest.approx(0.5, abs=1e-12)
        assert rep_k88_lazy.cheeger_sandwich_holds is True

    def test_ultra_weak_barbell_and_graded_barbell_b_space_smoothing(self) -> None:
        # Standard two-clique barbells k in (20, 30, 50) (n=40, 60, 100) at bridge=1e-20
        bridge = 1e-20
        for k in (20, 30, 50):
            n = 2 * k
            adj = np.zeros((n, n), dtype=np.float64)
            for offset in (0, k):
                for i in range(offset, offset + k):
                    for j in range(offset, offset + k):
                        if i != j:
                            adj[i, j] = 1.0
            adj[k - 1, k] = adj[k, k - 1] = bridge
            p = adj / adj.sum(axis=1, keepdims=True)
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep = markov_mixing_diagnostic(p, lazy=lazy_flag)
                elapsed = time.perf_counter() - t0
                expected_phi = factor * bridge / (k * (k - 1))
                assert rep.is_reversible is True
                assert rep.cheeger_conductance == pytest.approx(expected_phi, rel=1e-9)
                assert rep.right_spectral_gap == pytest.approx(2.0 * expected_phi, rel=1e-8)
                assert rep.cheeger_sandwich_holds is True
                assert elapsed < 0.5
                json.dumps(rep.to_json(), allow_nan=False)

        # Graded barbell k=20, bridge=1e-20, grad=1e-10 (both adjacency and symmetric-flux forms)
        k_g = 20
        n_g = 2 * k_g
        adj_g = np.zeros((n_g, n_g), dtype=np.float64)
        adj_g[0, 1] = adj_g[1, 0] = 1e-10
        for i in range(1, k_g):
            for j in range(i + 1, k_g):
                adj_g[i, j] = adj_g[j, i] = 1.0
        for i in range(k_g, n_g):
            for j in range(i + 1, n_g):
                adj_g[i, j] = adj_g[j, i] = 1.0
        adj_g[k_g - 1, k_g] = adj_g[k_g, k_g - 1] = bridge
        p_adj_g = adj_g / adj_g.sum(axis=1, keepdims=True)

        q_g = np.zeros((n_g, n_g), dtype=np.float64)
        q_g[0, 1] = q_g[1, 0] = 1e-10
        for i in range(1, k_g):
            for j in range(i + 1, k_g):
                q_g[i, j] = q_g[j, i] = 1.0 / (k_g - 1)
        for i in range(k_g, n_g):
            for j in range(i + 1, n_g):
                q_g[i, j] = q_g[j, i] = 1.0 / (k_g - 1)
        q_g[k_g - 1, k_g] = q_g[k_g, k_g - 1] = bridge
        p_q_g = q_g / 2.0
        for i in range(n_g):
            p_q_g[i, i] = 1.0 - math.fsum(p_q_g[i].tolist())

        for p_graded in (p_adj_g, p_q_g):
            for lazy_flag in (False, True):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep_g = markov_mixing_diagnostic(p_graded, lazy=lazy_flag)
                assert rep_g.is_reversible is True
                assert rep_g.cheeger_conductance is not None
                assert rep_g.cheeger_conductance > 0.0
                assert rep_g.right_spectral_gap > 0.0
                assert rep_g.cheeger_sandwich_holds is True
                json.dumps(rep_g.to_json(), allow_nan=False)

    def test_nonreversible_cancellation_free_laplacian_spectrum(self) -> None:
        # One-way 3-cycle with transition eps has exact L = I - P eigenvalues
        # {0, 1.5 * eps +/- i * (sqrt(3)/2) * eps}, giving exact gap == right_gap == 1.5 * eps.
        for eps in (1e-15, 1e-100, 1e-200):
            p_ow = np.array(
                [
                    [1.0 - eps, eps, 0.0],
                    [0.0, 1.0 - eps, eps],
                    [eps, 0.0, 1.0 - eps],
                ],
                dtype=np.float64,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p_ow)
            expected_gap = 1.5 * eps
            assert rep.is_reversible is False
            assert rep.cheeger_sandwich_holds is False
            assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.relaxation_time == pytest.approx(1.0 / expected_gap, rel=1e-12)
            json.dumps(rep.to_json(), allow_nan=False)

    def test_even_cycles_certified_rayleigh_quotient_across_permutations(self) -> None:
        # Even cycles split into two strong halves by two ultra-weak bridges have exact gap
        # (8 / n) * eps; verify zero singular-value undershoot and zero Perron leakage across perms.
        cycle_specs: list[tuple[int, tuple[float, ...], list[list[int]]]] = [
            (4, (1e-20, 1e-30), [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]]),
            (
                6,
                (1e-50, 1e-100, 1e-200),
                [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 5, 0, 4, 1, 3]],
            ),
            (
                8,
                (1e-50, 1e-100),
                [[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [3, 6, 1, 4, 7, 2, 5, 0]],
            ),
            (
                10,
                (1e-100,),
                [
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
                    [4, 9, 2, 7, 0, 5, 8, 3, 6, 1],
                ],
            ),
        ]
        for n, eps_values, perms in cycle_specs:
            half = n // 2
            for eps in eps_values:
                p_cyc = np.zeros((n, n), dtype=np.float64)
                for i in range(n):
                    j = (i + 1) % n
                    w = eps if (i == half - 1 or i == n - 1) else 0.5
                    p_cyc[i, j] = w
                    p_cyc[j, i] = w
                for i in range(n):
                    p_cyc[i, i] = 1.0 - math.fsum(p_cyc[i].tolist())
                expected_gap = (8.0 / n) * eps
                for perm in perms:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        rep = markov_mixing_diagnostic(p_cyc[np.ix_(perm, perm)])
                    assert rep.is_reversible is True
                    assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                    assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                    assert rep.cheeger_sandwich_holds is True
                    json.dumps(rep.to_json(), allow_nan=False)

    def test_ultra_weak_two_and_three_clique_barbells_sparse_b_space_smoothing(self) -> None:
        # 2-clique barbells k in (10, 20, 50) at ultra-weak bridges 1e-25..1e-35
        for k in (10, 20, 50):
            n = 2 * k
            base_adj = np.zeros((n, n), dtype=np.float64)
            for offset in (0, k):
                for i in range(offset, offset + k):
                    for j in range(offset, offset + k):
                        if i != j:
                            base_adj[i, j] = 1.0
            for bridge in (1e-25, 1e-30, 1e-35):
                adj = base_adj.copy()
                adj[k - 1, k] = adj[k, k - 1] = bridge
                p = adj / adj.sum(axis=1, keepdims=True)
                for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                    t0 = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        rep = markov_mixing_diagnostic(p, lazy=lazy_flag)
                    elapsed = time.perf_counter() - t0
                    expected_phi = factor * bridge / (k * (k - 1))
                    expected_gap = 2.0 * expected_phi
                    assert rep.is_reversible is True
                    assert rep.cheeger_conductance == pytest.approx(expected_phi, rel=1e-12)
                    assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
                    assert rep.cheeger_sandwich_holds is True
                    assert elapsed < 0.5
                    json.dumps(rep.to_json(), allow_nan=False)

        # 3-clique ring barbells k in (10, 15) at bridge=1e-35 (degenerate Fiedler eigenspace)
        bridge3 = 1e-35
        for k in (10, 15):
            n = 3 * k
            adj3 = np.zeros((n, n), dtype=np.float64)
            for c in range(3):
                off = c * k
                for i in range(off, off + k):
                    for j in range(off, off + k):
                        if i != j:
                            adj3[i, j] = 1.0
            for c in range(3):
                u = c * k + k - 1
                v = ((c + 1) % 3) * k
                adj3[u, v] = adj3[v, u] = bridge3
            p3 = adj3 / adj3.sum(axis=1, keepdims=True)
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep3 = markov_mixing_diagnostic(p3, lazy=lazy_flag)
                elapsed = time.perf_counter() - t0
                expected_gap3 = factor * 3.0 * bridge3 / (k * (k - 1))
                assert rep3.is_reversible is True
                assert rep3.right_spectral_gap == pytest.approx(expected_gap3, rel=1e-12)
                assert rep3.cheeger_sandwich_holds is True
                assert elapsed < 0.5
                json.dumps(rep3.to_json(), allow_nan=False)

    def test_long_path_trees_full_singular_space_and_jacobi_range(self) -> None:
        # Connected path trees n in (65, 70, 100) with ultra-weak mid-path bridges
        cases = [(65, 1e-40), (70, 1e-40), (70, 1e-100), (100, 1e-40)]
        for n, bridge in cases:
            mid = n // 2
            p = np.zeros((n, n), dtype=np.float64)
            for i in range(n - 1):
                w = 0.5 * bridge if i == mid - 1 else 0.5
                p[i, i + 1] = w
                p[i + 1, i] = w
            for i in range(n):
                p[i, i] = 1.0 - math.fsum(p[i].tolist())
            expected_gap = (0.5 * bridge) * (1.0 / mid + 1.0 / (n - mid))
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p)
            elapsed = time.perf_counter() - t0
            assert rep.is_reversible is True
            assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep.to_json(), allow_nan=False)

    def test_multicluster_basis_invariant_nullspace_partition(self) -> None:
        # 1. 3-way split 45-cycle with graded bridges (1e-35, 1e-45, 1e-45) -> exact 2.0e-46
        n45 = 45
        p45 = np.zeros((n45, n45), dtype=np.float64)
        for i in range(n45):
            j = (i + 1) % n45
            if i == 14:
                w = 1e-35
            elif i in (29, 44):
                w = 1e-45
            else:
                w = 0.5
            p45[i, j] = w
            p45[j, i] = w
        for i in range(n45):
            p45[i, i] = 1.0 - math.fsum(p45[i].tolist())
        perm45 = list(range(n45))
        perm45_shuf = [(7 * i + 11) % n45 for i in range(n45)]
        for perm in (perm45, list(reversed(perm45)), perm45_shuf):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep45 = markov_mixing_diagnostic(p45[np.ix_(perm, perm)])
            assert rep45.is_reversible is True
            assert rep45.right_spectral_gap == pytest.approx(2.0e-46, rel=1e-12)
            assert rep45.spectral_gap == pytest.approx(2.0e-46, rel=1e-12)
            assert rep45.cheeger_sandwich_holds is True
            json.dumps(rep45.to_json(), allow_nan=False)

        def _clique_ring(
            m_cliques: int, k: int, bridge: float
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            n_tot = m_cliques * k
            adj = np.zeros((n_tot, n_tot), dtype=np.float64)
            for c in range(m_cliques):
                off = c * k
                for i in range(off, off + k):
                    for j in range(off, off + k):
                        if i != j:
                            adj[i, j] = 1.0
            for c in range(m_cliques):
                u = c * k + k - 1
                v = ((c + 1) % m_cliques) * k
                adj[u, v] = adj[v, u] = bridge
            return np.asarray(adj / adj.sum(axis=1, keepdims=True), dtype=np.float64)

        def _clique_chain(
            m_cliques: int, k: int, bridges: Sequence[float]
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            n_tot = m_cliques * k
            adj = np.zeros((n_tot, n_tot), dtype=np.float64)
            for c in range(m_cliques):
                off = c * k
                for i in range(off, off + k):
                    for j in range(off, off + k):
                        if i != j:
                            adj[i, j] = 1.0
            for c, b_val in enumerate(bridges):
                u = c * k + k - 1
                v = (c + 1) * k
                adj[u, v] = adj[v, u] = b_val
            return np.asarray(adj / adj.sum(axis=1, keepdims=True), dtype=np.float64)

        # 2. 4-clique ring barbell (k=12, n=48, b=1e-50)
        p4_ring = _clique_ring(4, 12, 1e-50)
        for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep4 = markov_mixing_diagnostic(p4_ring, lazy=lazy_flag)
            elapsed = time.perf_counter() - t0
            expected_gap4 = factor * 2.0 * 1e-50 / (12 * 11)
            assert rep4.is_reversible is True
            assert rep4.right_spectral_gap == pytest.approx(expected_gap4, rel=1e-12)
            assert rep4.spectral_gap == pytest.approx(expected_gap4, rel=1e-12)
            assert rep4.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep4.to_json(), allow_nan=False)

        # 3. 3-clique chain barbell (k=11, n=33, b in (1e-50, 1e-100, 1e-200), lazy=False/True)
        for bridge in (1e-50, 1e-100, 1e-200):
            p3_chain = _clique_chain(3, 11, (bridge, bridge))
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep3c = markov_mixing_diagnostic(p3_chain, lazy=lazy_flag)
                expected_gap3c = factor * bridge / (11 * 10)
                assert rep3c.is_reversible is True
                assert rep3c.right_spectral_gap == pytest.approx(expected_gap3c, rel=1e-12)
                assert rep3c.spectral_gap == pytest.approx(expected_gap3c, rel=1e-12)
                assert rep3c.cheeger_sandwich_holds is True
                json.dumps(rep3c.to_json(), allow_nan=False)

        # 4. 10-clique chain barbell (k=6, n=60, b=1e-35, lazy=False/True)
        p10_chain = _clique_chain(10, 6, (1e-35,) * 9)
        for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep10 = markov_mixing_diagnostic(p10_chain, lazy=lazy_flag)
            elapsed = time.perf_counter() - t0
            expected_gap10 = factor * 2.0 * (1.0 - math.cos(math.pi / 10.0)) * 1e-35 / (6 * 5)
            assert rep10.is_reversible is True
            assert rep10.right_spectral_gap == pytest.approx(expected_gap10, rel=1e-12)
            assert rep10.spectral_gap == pytest.approx(expected_gap10, rel=1e-12)
            assert rep10.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep10.to_json(), allow_nan=False)

    def test_multicluster_graded_chains_hierarchical_polish(self) -> None:
        def _clique_chain(
            m_cliques: int, k: int, bridges: Sequence[float]
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            n_tot = m_cliques * k
            adj = np.zeros((n_tot, n_tot), dtype=np.float64)
            for c in range(m_cliques):
                off = c * k
                for i in range(off, off + k):
                    for j in range(off, off + k):
                        if i != j:
                            adj[i, j] = 1.0
            for c, b_val in enumerate(bridges):
                u = c * k + k - 1
                v = (c + 1) * k
                adj[u, v] = adj[v, u] = b_val
            return np.asarray(adj / adj.sum(axis=1, keepdims=True), dtype=np.float64)

        # 1. 3-clique graded chains across small (n <= 32) and larger graphs
        graded_3_specs: list[tuple[int, float, float, bool]] = [
            (11, 1e-50, 1e-60, False),
            (25, 1e-50, 1e-60, False),
            (10, 1e-35, 1e-70, True),
            (12, 1e-30, 1e-80, False),
            (5, 1e-50, 1e-100, True),
            (12, 1e-100, 1e-200, False),
        ]
        for k, b1, b2, lazy_flag in graded_3_specs:
            p = _clique_chain(3, k, (b1, b2))
            factor = 0.5 if lazy_flag else 1.0
            ratio = b2 / b1
            lam_red = (3.0 * b2) / ((1.0 + ratio) + math.sqrt(1.0 - ratio + ratio * ratio))
            expected_gap = factor * lam_red / (k * (k - 1))
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep = markov_mixing_diagnostic(p, lazy=lazy_flag)
            elapsed = time.perf_counter() - t0
            assert rep.is_reversible is True
            assert rep.right_spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.spectral_gap == pytest.approx(expected_gap, rel=1e-12)
            assert rep.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep.to_json(), allow_nan=False)

        # 2. Multi-level 5-clique graded chain across vertex permutations
        p5_graded = _clique_chain(5, 8, (1e-200, 1e-20, 1e-60, 1e-120))
        expected_gap5 = (5.0 / 4.0) * 1e-200 / (8 * 7)
        n5 = int(p5_graded.shape[0])
        perm5_shuf = [(13 * i + 7) % n5 for i in range(n5)]
        for perm in (list(range(n5)), perm5_shuf):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep5 = markov_mixing_diagnostic(p5_graded[np.ix_(perm, perm)])
            assert rep5.is_reversible is True
            assert rep5.right_spectral_gap == pytest.approx(expected_gap5, rel=1e-12)
            assert rep5.spectral_gap == pytest.approx(expected_gap5, rel=1e-12)
            assert rep5.cheeger_sandwich_holds is True
            json.dumps(rep5.to_json(), allow_nan=False)

        # 3. 5-clique triangle (1e-20) plus two-level graded tail (1e-60, 1e-100)
        k_t = 8
        n_t = 5 * k_t
        adj_t = np.zeros((n_t, n_t), dtype=np.float64)
        for c in range(5):
            off = c * k_t
            for i in range(off, off + k_t):
                for j in range(off, off + k_t):
                    if i != j:
                        adj_t[i, j] = 1.0
        for c1, c2, bw in (
            (0, 1, 1e-20),
            (1, 2, 1e-20),
            (2, 0, 1e-20),
            (2, 3, 1e-60),
            (3, 4, 1e-100),
        ):
            adj_t[c1 * k_t + k_t - 1, c2 * k_t] = bw
            adj_t[c2 * k_t, c1 * k_t + k_t - 1] = bw
        p_tri = np.asarray(adj_t / adj_t.sum(axis=1, keepdims=True), dtype=np.float64)
        expected_tri = (5.0 / 4.0) * 1e-100 / (k_t * (k_t - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep_tri = markov_mixing_diagnostic(p_tri)
        assert rep_tri.is_reversible is True
        assert rep_tri.right_spectral_gap == pytest.approx(expected_tri, rel=1e-12)
        assert rep_tri.spectral_gap == pytest.approx(expected_tri, rel=1e-12)
        assert rep_tri.cheeger_sandwich_holds is True
        json.dumps(rep_tri.to_json(), allow_nan=False)

    def test_deep_hierarchical_multicluster_descent_across_permutations(self) -> None:
        def _clique_graph(
            m_cliques: int,
            k: int,
            inter_edges: Sequence[tuple[int, int, float]],
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            n_tot = m_cliques * k
            adj = np.zeros((n_tot, n_tot), dtype=np.float64)
            for c in range(m_cliques):
                off = c * k
                for i in range(off, off + k):
                    for j in range(off, off + k):
                        if i != j:
                            adj[i, j] = 1.0
            for c1, c2, bw in inter_edges:
                u = c1 * k + k - 1
                v = c2 * k
                adj[u, v] += bw
                adj[v, u] += bw
            return np.asarray(adj / adj.sum(axis=1, keepdims=True), dtype=np.float64)

        def _reduced_path_gap(masses: Sequence[int], weight: float, k: int) -> float:
            m_nodes = len(masses)
            lap_r = np.zeros((m_nodes, m_nodes), dtype=np.float64)
            for i in range(m_nodes - 1):
                lap_r[i, i] += weight
                lap_r[i + 1, i + 1] += weight
                lap_r[i, i + 1] -= weight
                lap_r[i + 1, i] -= weight
            d_inv = np.diag(1.0 / np.sqrt(np.asarray(masses, dtype=np.float64)))
            return float(np.linalg.eigvalsh(d_inv @ lap_r @ d_inv)[1]) / float(k * (k - 1))

        rng = np.random.default_rng(2026)

        # 1. 8-clique (k=6, n=48): 1e-20 tri + 1e-60 leaf + 1e-40 tri + 1e-120 leaf
        exp_a = (8.0 / 7.0) * 1e-120 / (6 * 5)
        edges_a_variants = (
            (
                (0, 1, 1e-20),
                (1, 2, 1e-20),
                (2, 0, 1e-20),
                (2, 3, 1e-60),
                (0, 4, 1e-40),
                (4, 5, 1e-40),
                (5, 6, 1e-40),
                (6, 4, 1e-40),
                (0, 7, 1e-120),
            ),
            (
                (0, 1, 1e-20),
                (1, 2, 1e-20),
                (2, 0, 1e-20),
                (2, 3, 1e-60),
                (2, 4, 1e-60),
                (4, 5, 1e-40),
                (5, 6, 1e-40),
                (6, 4, 1e-40),
                (6, 7, 1e-120),
            ),
        )
        for edges_a in edges_a_variants:
            p_a = _clique_graph(8, 6, edges_a)
            for trial in range(5):
                perm = np.arange(48) if trial == 0 else rng.permutation(48)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep_a = markov_mixing_diagnostic(p_a[np.ix_(perm, perm)])
                assert rep_a.is_reversible is True
                assert rep_a.right_spectral_gap == pytest.approx(exp_a, rel=1e-12)
                assert rep_a.spectral_gap == pytest.approx(exp_a, rel=1e-12)
                assert rep_a.cheeger_sandwich_holds is True
                json.dumps(rep_a.to_json(), allow_nan=False)

        # 2. 10-clique (k=6, n=60 and k=3, n=30): two 1e-20 tris + 5 equal 1e-80 bridges
        edges_b = (
            (0, 1, 1e-20),
            (1, 2, 1e-20),
            (2, 0, 1e-20),
            (2, 3, 1e-80),
            (3, 4, 1e-80),
            (4, 5, 1e-80),
            (5, 6, 1e-80),
            (6, 7, 1e-80),
            (7, 8, 1e-20),
            (8, 9, 1e-20),
            (9, 7, 1e-20),
        )
        for k_b in (6, 3):
            p_b = _clique_graph(10, k_b, edges_b)
            n_b = 10 * k_b
            exp_b = _reduced_path_gap((3, 1, 1, 1, 1, 3), 1.0, k_b) * 1e-80
            for trial in range(5):
                perm = np.arange(n_b) if trial == 0 else rng.permutation(n_b)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rep_b = markov_mixing_diagnostic(p_b[np.ix_(perm, perm)])
                assert rep_b.is_reversible is True
                assert rep_b.right_spectral_gap == pytest.approx(exp_b, rel=1e-12)
                assert rep_b.spectral_gap == pytest.approx(exp_b, rel=1e-12)
                assert rep_b.cheeger_sandwich_holds is True
                json.dumps(rep_b.to_json(), allow_nan=False)

        # 3. 6-clique (k=8, n=48): 1e-20 tri + 3 equal 1e-80 tail bridges
        edges_c = (
            (0, 1, 1e-20),
            (1, 2, 1e-20),
            (2, 0, 1e-20),
            (2, 3, 1e-80),
            (3, 4, 1e-80),
            (4, 5, 1e-80),
        )
        p_c = _clique_graph(6, 8, edges_c)
        exp_c = _reduced_path_gap((3, 1, 1, 1), 1.0, 8) * 1e-80
        for trial in range(6):
            perm = np.arange(48) if trial == 0 else rng.permutation(48)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep_c = markov_mixing_diagnostic(p_c[np.ix_(perm, perm)])
            assert rep_c.is_reversible is True
            assert rep_c.right_spectral_gap == pytest.approx(exp_c, rel=1e-12)
            assert rep_c.spectral_gap == pytest.approx(exp_c, rel=1e-12)
            assert rep_c.cheeger_sandwich_holds is True
            json.dumps(rep_c.to_json(), allow_nan=False)

        # 4. 40-clique 10-level 2-parallel chain (k=3, n=120) across permutations within < 0.5s
        k_d = 3
        m_d = 40
        n_d = m_d * k_d
        adj_d = np.zeros((n_d, n_d), dtype=np.float64)
        for c in range(m_d):
            off = c * k_d
            for i in range(off, off + k_d):
                for j in range(off, off + k_d):
                    if i != j:
                        adj_d[i, j] = 1.0
        for c in range(m_d - 1):
            lvl = c // 4
            bw = 10.0 ** (-20 * (lvl + 1))
            adj_d[c * k_d + 1, (c + 1) * k_d] = bw
            adj_d[(c + 1) * k_d, c * k_d + 1] = bw
            adj_d[c * k_d + 2, (c + 1) * k_d + 1] = bw
            adj_d[(c + 1) * k_d + 1, c * k_d + 2] = bw
        p_d = np.asarray(adj_d / adj_d.sum(axis=1, keepdims=True), dtype=np.float64)
        exp_d = _reduced_path_gap((37, 1, 1, 1), 2.0, k_d) * 1e-200
        for trial in range(4):
            perm = np.arange(n_d) if trial == 0 else rng.permutation(n_d)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rep_d = markov_mixing_diagnostic(p_d[np.ix_(perm, perm)])
            elapsed = time.perf_counter() - t0
            assert rep_d.is_reversible is True
            assert rep_d.right_spectral_gap == pytest.approx(exp_d, rel=1e-12)
            assert rep_d.spectral_gap == pytest.approx(exp_d, rel=1e-12)
            assert rep_d.cheeger_sandwich_holds is True
            assert elapsed < 0.5
            json.dumps(rep_d.to_json(), allow_nan=False)

    def test_sparse_b_space_fallback_large_edge_and_state_barbells(self) -> None:
        rng = np.random.default_rng(2027)
        bridge = 1e-30
        barbell_specs: tuple[tuple[int, int, int], ...] = (
            (95, 5, 4476),
            (65, 65, 4161),
        )
        for s1, s2, expected_edges in barbell_specs:
            n_tot = s1 + s2
            adj = np.zeros((n_tot, n_tot), dtype=np.float64)
            for off, sz in ((0, s1), (s1, s2)):
                for i in range(off, off + sz):
                    for j in range(off, off + sz):
                        if i != j:
                            adj[i, j] = 1.0
            adj[s1 - 1, s1] = adj[s1, s1 - 1] = bridge
            p_base = np.asarray(adj / adj.sum(axis=1, keepdims=True), dtype=np.float64)
            n_edges = int(
                np.count_nonzero((np.triu(p_base, k=1) > 0.0) | (np.triu(p_base.T, k=1) > 0.0))
            )
            assert n_edges == expected_edges
            base_gap = bridge * (1.0 / float(s1 * (s1 - 1)) + 1.0 / float(s2 * (s2 - 1)))
            for lazy_flag, factor in ((False, 1.0), (True, 0.5)):
                exp_gap = factor * base_gap
                for trial in range(4):
                    perm = np.arange(n_tot) if trial == 0 else rng.permutation(n_tot)
                    t0 = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        rep = markov_mixing_diagnostic(p_base[np.ix_(perm, perm)], lazy=lazy_flag)
                    elapsed = time.perf_counter() - t0
                    assert rep.is_reversible is True
                    assert rep.right_spectral_gap == pytest.approx(exp_gap, rel=1e-12)
                    assert rep.spectral_gap == pytest.approx(exp_gap, rel=1e-12)
                    assert rep.cheeger_sandwich_holds is True
                    assert elapsed < 0.1
                    json.dumps(rep.to_json(), allow_nan=False)

    def test_validation_errors_and_off_posix(self) -> None:
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])  # non-square
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[1.2, -0.2], [0.5, 0.5]])
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[0.5, 0.5], [0.5, 0.5]], eps=0.0)
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[0.5, 0.5], [0.5, 0.5]], eps=1.0)
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[0.5, 0.5], [0.5, 0.5]], lazy=1)  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[True, False], [False, True]])
        with pytest.raises(ArchError):
            markov_mixing_diagnostic([[1.0 + 0j]])

        repo_root = Path(__file__).resolve().parents[2]
        src_path = str(repo_root / "src")
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {src_path!r})\n"
            "sys.modules['fcntl'] = None\n"
            "from arah.arch.diagnostics import markov_mixing_diagnostic\n"
            "r = markov_mixing_diagnostic([[0.75, 0.25], [0.25, 0.75]])\n"
            "json.dumps(r.to_json(), allow_nan=False)\n"
            "assert abs(r.spectral_gap - 0.5) < 1e-12 and r.cheeger_sandwich_holds\n"
            "assert 'arah.store' not in sys.modules\n"
            "assert sys.modules.get('fcntl') is None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-W", "error", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

        diag_src = (repo_root / "src" / "arah" / "arch" / "diagnostics.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(diag_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("torch", "fcntl", "arah.store")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in ("torch", "fcntl", "arah.store")
                assert not mod.startswith(("torch.", "arah.store."))
