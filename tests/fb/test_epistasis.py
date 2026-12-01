"""Tests for Walsh-Hadamard epistasis analysis, Kiefer-Wolfowitz D-optimal active probe
design, correlated portfolio bounds, and multi-finding e-BH selection (src/arah/fb/epistasis.py)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from arah._canonical import canonical_dumps
from arah.errors import FeedbackError
from arah.fb.epistasis import (
    ActiveProbePlan,
    EpistasisReport,
    FindingSelectionResult,
    PortfolioBoundResult,
    correlated_portfolio_bounds,
    select_active_probes_d_optimal,
    select_significant_findings,
    walsh_hadamard_epistasis,
)


def test_walsh_hadamard_additive_vs_pure_kway_and_lean_theorems() -> None:
    # 1. Purely additive 3-edit landscape: f(x) = 1.0 + 2*x0 - 3*x1 + 0.5*x2
    names = ["e0", "e1", "e2"]
    outcomes_add = [
        1.0 + (2.0 if (m & 1) else 0.0) - (3.0 if (m & 2) else 0.0) + (0.5 if (m & 4) else 0.0)
        for m in range(8)
    ]
    rep_add = walsh_hadamard_epistasis(outcomes_add, names)
    assert isinstance(rep_add, EpistasisReport)
    assert rep_add.epistatic_variance == pytest.approx(0.0, abs=1e-12)
    assert rep_add.epistatic_fraction == pytest.approx(0.0, abs=1e-12)
    assert rep_add.order_energy_shares[1] == pytest.approx(1.0, rel=1e-12)
    assert rep_add.order_energy_shares[2] == pytest.approx(0.0, abs=1e-12)
    assert rep_add.order_energy_shares[3] == pytest.approx(0.0, abs=1e-12)
    # Lean Theorem 18.3: E(f) == V(f) iff purely additive
    assert rep_add.dirichlet_energy == pytest.approx(rep_add.total_variance, rel=1e-12)
    # Lean Theorem 18.2: wild-type extrapolation is exact for additive landscapes
    assert rep_add.wt_extrapolation_error == pytest.approx(0.0, abs=1e-12)
    assert rep_add.has_sign_epistasis is False
    assert rep_add.best_subset == ("e0", "e2")
    assert rep_add.recommend_exploratory_branch is False

    # 2. Pure k-way Walsh character chi_T for k=3 on m=4 edits:
    # Lean Theorem 18.2: ||chi_T - g_WT||_2^2 == k^2 - k + 2 = 9 - 3 + 2 = 8!
    # Lean Theorem 18.3: E(chi_T) = 3, V(chi_T) = 1, V_epi(chi_T) = 1!
    t_mask = 0b0111  # edits 0, 1, 2 (k = 3)
    chi_t = [1.0 if (bin(m & t_mask).count("1") % 2 == 0) else -1.0 for m in range(16)]
    rep_k = walsh_hadamard_epistasis(chi_t, ["a", "b", "c", "d"])
    assert rep_k.total_variance == pytest.approx(1.0, rel=1e-12)
    assert rep_k.epistatic_variance == pytest.approx(1.0, rel=1e-12)
    assert rep_k.order_energy_shares[3] == pytest.approx(1.0, rel=1e-12)
    assert rep_k.dirichlet_energy == pytest.approx(3.0, rel=1e-12)
    assert rep_k.wt_extrapolation_error == pytest.approx(8.0, rel=1e-12)
    # Lean Theorem 18.3 sandwich: V_epi <= E - V <= (L - 1) * V_epi
    assert rep_k.epistatic_variance <= (rep_k.dirichlet_energy - rep_k.total_variance) + 1e-12
    assert (rep_k.dirichlet_energy - rep_k.total_variance) <= 3.0 * rep_k.epistatic_variance + 1e-12

    # 3. Classic 2-locus reciprocal sign epistasis (valley crossing):
    # f(00)=0.0, f(01)=-1.0, f(10)=-1.0, f(11)=+2.0 -> greedy rejects both step 1s!
    rep_rse = walsh_hadamard_epistasis([0.0, -1.0, -1.0, 2.0], ["w_in", "w_out"])
    assert rep_rse.has_sign_epistasis is True
    assert set(rep_rse.sign_epistatic_edits) == {"w_in", "w_out"}
    assert ("w_in", "w_out") in rep_rse.reciprocal_sign_epistasis_pairs
    assert set(rep_rse.strict_local_maxima_masks) == {0, 3}
    assert rep_rse.best_mask == 3
    assert rep_rse.best_subset == ("w_in", "w_out")
    assert rep_rse.best_outcome == pytest.approx(2.0)
    assert rep_rse.recommend_exploratory_branch is True

    # Parseval check: sum(walsh_coeff^2) == mean(outcomes^2)
    parseval_lhs = math.fsum(x * x for x in [0.0, -1.0, -1.0, 2.0]) / 4.0
    parseval_rhs = math.fsum(c * c for c in rep_rse.walsh_coefficients)
    assert parseval_lhs == pytest.approx(parseval_rhs, rel=1e-12)
    assert canonical_dumps(rep_rse.to_json())

    # 4. Max supported m=10 (2^10 = 1024) fast O(m 2^m) transform + -0.0 canonicalization
    names10 = [f"e{i}" for i in range(10)]
    out10 = [-0.0] * 1024
    out10[0b1010101010] = 4.0
    rep10 = walsh_hadamard_epistasis(out10, names10)
    assert rep10.n_edits == 10
    assert rep10.best_mask == 0b1010101010
    assert math.copysign(1.0, rep10.baseline_outcome) == 1.0
    assert sum(rep10.order_energy_shares.values()) == pytest.approx(1.0, rel=1e-11)


def test_select_active_probes_d_optimal_and_kiefer_wolfowitz_certificate() -> None:
    # 1. Exact orthogonal basis + redundant duplicates: D-optimal design MUST pick all d axes!
    # Candidates: 4 unit basis vectors + 6 noisy/scaled duplicates
    basis = np.eye(4, dtype=np.float64)
    dups = np.array(
        [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.3, 0.3, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.5],
            [0.2, 0.2, 0.2, 0.2],
        ],
        dtype=np.float64,
    )
    feats = np.vstack([dups, basis])  # put true axes at indices 6, 7, 8, 9
    plan = select_active_probes_d_optimal(feats, k=4, reg=1e-8)
    assert isinstance(plan, ActiveProbePlan)
    assert plan.selected_indices == (6, 7, 8, 9)
    assert plan.min_eigenvalue == pytest.approx(1.0 + 1e-8, rel=1e-7)
    # Kiefer-Wolfowitz Equivalence Theorem: at D-optimality, max_x x^T M_norm^{-1} x / d == 1.0!
    assert plan.kw_max_leverage_ratio == pytest.approx(1.0, abs=1e-5)
    assert plan.mutual_info_gain > 0.0
    assert canonical_dumps(plan.to_json())

    # 2. General random candidate pool: selected design beats random subset and has bounded KW ratio
    rng = np.random.default_rng(42)
    pool = rng.normal(size=(40, 5))
    plan_rnd = select_active_probes_d_optimal(pool, k=10, reg=1e-5)
    assert len(plan_rnd.selected_indices) == 10
    assert len(set(plan_rnd.selected_indices)) == 10

    # Compare log_det against naive first-10 subset
    m_naive = pool[:10].T @ pool[:10] + 1e-5 * np.eye(5)
    log_det_naive = float(np.linalg.slogdet(m_naive)[1])
    assert plan_rnd.log_det >= log_det_naive
    assert plan_rnd.kw_max_leverage_ratio >= 1.0 - 1e-3


def test_correlated_portfolio_bounds_matches_lean_theorems() -> None:
    # 1. Zero correlation -> collapses to exact independence 1 - (1 - p)^k, k_eff == k
    p = 0.2
    k = 5
    res0 = correlated_portfolio_bounds([p] * k, 0.0, total_budget_k=k)
    assert isinstance(res0, PortfolioBoundResult)
    indep = 1.0 - (1.0 - p) ** k
    assert res0.k_eff == pytest.approx(float(k))
    assert res0.independent_ceiling == pytest.approx(indep, rel=1e-12)
    assert res0.exchangeable_lower == pytest.approx(indep, rel=1e-12)
    assert res0.exchangeable_upper == pytest.approx(indep, rel=1e-12)
    assert res0.correlation_discount == pytest.approx(0.0, abs=1e-12)

    # 2. Perfect correlation (rho=1) -> collapses to p, k_eff == 1.0
    res1 = correlated_portfolio_bounds([p] * k, 1.0, total_budget_k=k)
    assert res1.k_eff == pytest.approx(1.0)
    assert res1.exchangeable_lower == pytest.approx(p, rel=1e-12)
    assert res1.exchangeable_upper == pytest.approx(p, rel=1e-12)
    assert res1.dawson_sankoff_lower <= p + 1e-12
    assert res1.chung_erdos_lower <= p + 1e-12

    # 3. Intermediate correlation rho = 0.4 -> verify Lean Theorem 3c exact two-point attainment!
    rho = 0.4
    res_mid = correlated_portfolio_bounds([p] * k, rho, total_budget_k=k)
    assert res_mid.k_eff == pytest.approx(k / (1.0 + (k - 1) * rho))
    assert res_mid.exchangeable_lower < res_mid.exchangeable_upper < res_mid.independent_ceiling

    # Exact Lean Theorem 3c upper witness on Bool:
    w1_hi = (1.0 - p) / (1.0 - p * (1.0 - rho))
    hit_hi = 1.0 - (w1_hi * (1.0 - p * (1.0 - rho)) ** k + (1.0 - w1_hi) * (0.0**k))
    assert res_mid.exchangeable_upper == pytest.approx(hit_hi, rel=1e-12)

    # Exact Lean Theorem 3c lower witness on Bool:
    w1_lo = rho * (1.0 - p) / (p + rho * (1.0 - p))
    hit_lo = 1.0 - (w1_lo * (1.0**k) + (1.0 - w1_lo) * ((1.0 - p) * (1.0 - rho)) ** k)
    assert res_mid.exchangeable_lower == pytest.approx(hit_lo, rel=1e-12)

    # Pairwise bounds ordering: Chung-Erdos <= Dawson-Sankoff <= Hunter-Worsley
    assert res_mid.chung_erdos_lower <= res_mid.dawson_sankoff_lower + 1e-12
    assert res_mid.dawson_sankoff_lower <= res_mid.hunter_worsley_upper + 1e-12

    # 4. 2-D correlation matrix input
    corr_mat = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=np.float64)
    res_mat = correlated_portfolio_bounds([0.1, 0.2, 0.3], corr_mat, total_budget_k=3)
    assert res_mat.mean_pairwise_corr == pytest.approx((0.5 + 0.2 + 0.3) / 3.0)
    assert canonical_dumps(res_mat.to_json())


def test_select_significant_findings_ebh() -> None:
    # 4 candidate findings at alpha=0.05:
    # Threshold for k*=2 is 4 / (0.05 * 2) = 40.0 -> findings with e >= 40 rejected!
    findings = {"layer0": 1.2, "layer1": 55.0, "layer2": 42.0, "layer3": 0.5}
    sel = select_significant_findings(findings, alpha=0.05)
    assert isinstance(sel, FindingSelectionResult)
    assert sel.n_candidates == 4
    assert sel.n_selected == 2
    assert sel.selected_names == ("layer1", "layer2")
    assert sel.threshold == pytest.approx(40.0)
    assert sel.dependence == "arbitrary"
    assert sel.fdr_bound == pytest.approx(0.05)
    assert canonical_dumps(sel.to_json())

    # Sequence input with all weak leads -> 0 selected (no false triggers!)
    sel_none = select_significant_findings([1.0, 2.0, 3.0, 5.0], alpha=0.05)
    assert sel_none.n_selected == 0
    assert sel_none.selected_names == ()


def test_epistasis_module_strict_validation_errors() -> None:
    # walsh_hadamard_epistasis
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([1.0, 2.0, 3.0], ["a", "b"])  # wrong length != 2^2
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([1.0], [])  # m = 0
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([0.0] * 2048, [f"e{i}" for i in range(11)])  # m = 11 > 10
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([1.0, 2.0, 3.0, 4.0], ["a", "a"])  # duplicate names
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([1.0, math.nan], ["a"])
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([True, False], ["a"])
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis([10**400, 1.0], ["a"])
    with pytest.raises(FeedbackError):
        walsh_hadamard_epistasis(np.array(1.0), ["a"])  # type: ignore[arg-type]

    # select_active_probes_d_optimal
    feats = np.eye(3)
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(feats, k=0)
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(feats, k=4)  # k > N
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(feats, k=True)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(feats, k=2, reg=0.0)
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(np.array([1.0, 2.0]), k=1)  # 1-D
    with pytest.raises(FeedbackError):
        select_active_probes_d_optimal(np.array([[1.0, math.inf]]), k=1)

    # correlated_portfolio_bounds
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([], 0.1, total_budget_k=1)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([-0.1, 0.5], 0.1, total_budget_k=2)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([1.1, 0.5], 0.1, total_budget_k=2)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([0.2, 0.3], -0.1, total_budget_k=2)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([0.2, 0.3], 1.5, total_budget_k=2)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds([0.2, 0.3], 0.2, total_budget_k=0)
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds(
            [0.2, 0.3], np.array([[1.0, 0.5], [0.2, 1.0]]), total_budget_k=2
        )  # asymmetric
    with pytest.raises(FeedbackError):
        correlated_portfolio_bounds(
            [0.2, 0.3], np.array([[0.9, 0.2], [0.2, 1.0]]), total_budget_k=2
        )  # bad diagonal

    # select_significant_findings
    with pytest.raises(FeedbackError):
        select_significant_findings({})
    with pytest.raises(FeedbackError):
        select_significant_findings([])
    with pytest.raises(FeedbackError):
        select_significant_findings({"a": -1.0})
    with pytest.raises(FeedbackError):
        select_significant_findings({"a": math.nan})
    with pytest.raises(FeedbackError):
        select_significant_findings({"a": True})  # type: ignore[dict-item]
    with pytest.raises(FeedbackError):
        select_significant_findings({"": 10.0})
    with pytest.raises(FeedbackError):
        select_significant_findings({"a": 10.0}, alpha=1.0)
    with pytest.raises(FeedbackError):
        select_significant_findings({"a": 10.0}, alpha=0.0)


def test_correlated_portfolio_bounds_o1_uniform_overflow_and_psd() -> None:
    # 1. O(1) uniform branch (k != m): total_budget_k=50000 finishes in < 10 ms (no k x k alloc)
    t0 = time.perf_counter()
    res_big = correlated_portfolio_bounds([0.1, 0.2], 0.3, total_budget_k=50000)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05  # generously bounded for CI jitter; O(1) runs in < 1 ms
    assert res_big.total_budget_k == 50000
    assert 0.0 <= res_big.chung_erdos_lower <= res_big.dawson_sankoff_lower + 1e-12
    assert res_big.dawson_sankoff_lower <= res_big.hunter_worsley_upper + 1e-12
    assert (
        0.0
        <= res_big.exchangeable_lower
        <= res_big.exchangeable_upper
        <= res_big.independent_ceiling
    )
    assert canonical_dumps(res_big.to_json())

    # Verify O(1) uniform branch matches exact k == m branch on uniform arms
    res_exact = correlated_portfolio_bounds([0.2] * 6, 0.35, total_budget_k=6)
    res_unif = correlated_portfolio_bounds([0.2, 0.2], 0.35, total_budget_k=6)
    assert res_unif.chung_erdos_lower == pytest.approx(res_exact.chung_erdos_lower, rel=1e-12)
    assert res_unif.dawson_sankoff_lower == pytest.approx(res_exact.dawson_sankoff_lower, rel=1e-12)
    assert res_unif.hunter_worsley_upper == pytest.approx(res_exact.hunter_worsley_upper, rel=1e-12)
    assert res_unif.exchangeable_lower == pytest.approx(res_exact.exchangeable_lower, rel=1e-12)
    assert res_unif.exchangeable_upper == pytest.approx(res_exact.exchangeable_upper, rel=1e-12)

    # 2. Huge representable k = 10**100 works cleanly without pow overflow/hang
    res_huge = correlated_portfolio_bounds([0.1, 0.2], 0.25, total_budget_k=10**100)
    assert math.isfinite(res_huge.k_eff)
    assert 0.0 <= res_huge.exchangeable_lower <= res_huge.exchangeable_upper <= 1.0
    assert 0.0 <= res_huge.chung_erdos_lower <= res_huge.dawson_sankoff_lower <= 1.0

    # 3. k = 10**400 overflows float64 -> clean FeedbackError("fb.overflow")
    with pytest.raises(FeedbackError) as exc_ovf:
        correlated_portfolio_bounds([0.2, 0.3], 0.1, total_budget_k=10**400)
    assert exc_ovf.value.code == "fb.overflow"

    # 4. Non-PSD pairwise_corr matrix raises FeedbackError("fb.invalid")
    non_psd = np.array(
        [[1.0, 0.9, 0.9], [0.9, 1.0, 0.0], [0.9, 0.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(FeedbackError) as exc_psd:
        correlated_portfolio_bounds([0.2, 0.2, 0.2], non_psd, total_budget_k=3)
    assert exc_psd.value.code == "fb.invalid"

    # 5. Extreme underflow guard (factoring out p_bar / s1): no ZeroDivisionError or 0 collapse
    res_tiny_huge = correlated_portfolio_bounds([1e-200], 0.0, total_budget_k=10**200)
    assert res_tiny_huge.chung_erdos_lower == pytest.approx(0.5, rel=1e-12)
    assert res_tiny_huge.dawson_sankoff_lower == pytest.approx(0.5, rel=1e-12)
    assert res_tiny_huge.independent_ceiling == pytest.approx(1.0 - math.exp(-1.0), rel=1e-12)
    assert res_tiny_huge.exchangeable_lower == pytest.approx(1.0 - math.exp(-1.0), rel=1e-12)
    assert res_tiny_huge.exchangeable_upper == pytest.approx(1.0 - math.exp(-1.0), rel=1e-12)
    assert res_tiny_huge.hunter_worsley_upper == pytest.approx(1.0, rel=1e-12)
    assert canonical_dumps(res_tiny_huge.to_json())

    res_tiny_k10 = correlated_portfolio_bounds([1e-200, 1e-200], 0.0, total_budget_k=10)
    assert res_tiny_k10.chung_erdos_lower == pytest.approx(1e-199, rel=1e-12)
    assert res_tiny_k10.dawson_sankoff_lower == pytest.approx(1e-199, rel=1e-12)
    assert res_tiny_k10.hunter_worsley_upper == pytest.approx(1e-199, rel=1e-12)

    res_tiny_k2 = correlated_portfolio_bounds([1e-200, 1e-200], 0.0, total_budget_k=2)
    assert res_tiny_k2.chung_erdos_lower == pytest.approx(2e-200, rel=1e-12)
    assert res_tiny_k2.dawson_sankoff_lower == pytest.approx(2e-200, rel=1e-12)
    assert res_tiny_k2.hunter_worsley_upper == pytest.approx(2e-200, rel=1e-12)


def test_walsh_hadamard_epistasis_extreme_scales_and_scale_invariant_tolerance() -> None:
    # 1. 1e308 constant landscape: butterfly scaling avoids overflow -> exact (1e308, 0, 0, 0)
    rep_max = walsh_hadamard_epistasis([1e308, 1e308, 1e308, 1e308], ["a", "b"])
    assert rep_max.walsh_coefficients == (1e308, 0.0, 0.0, 0.0)
    assert rep_max.total_variance == 0.0
    assert rep_max.epistatic_fraction == 0.0
    assert rep_max.wt_extrapolation_error == 0.0
    assert canonical_dumps(rep_max.to_json())

    # 2. Genuine variance overflow on [0, 1e200, 1e200, 3e200] -> clean fb.overflow, never NaN
    with pytest.raises(FeedbackError) as exc_ovf:
        walsh_hadamard_epistasis([0.0, 1e200, 1e200, 3e200], ["a", "b"])
    assert exc_ovf.value.code == "fb.overflow"

    # 3. Scale-invariant tolerance detects sign & reciprocal sign epistasis at 1e-13 scale
    rep_tiny = walsh_hadamard_epistasis([0.0, -1e-13, -1e-13, 2e-13], ["a", "b"])
    assert rep_tiny.has_sign_epistasis is True
    assert set(rep_tiny.sign_epistatic_edits) == {"a", "b"}
    assert ("a", "b") in rep_tiny.reciprocal_sign_epistasis_pairs
    assert set(rep_tiny.strict_local_maxima_masks) == {0, 3}
    assert rep_tiny.recommend_exploratory_branch is True


def test_select_active_probes_d_optimal_extreme_scales_and_tiny_reg() -> None:
    # 1. Tiny reg = 1e-320 with full-rank design (k == d): no I/reg overflow -> exact D-optimal
    basis = np.eye(4, dtype=np.float64)
    dups = 0.5 * basis
    feats = np.vstack([dups, basis])
    plan_tiny = select_active_probes_d_optimal(feats, k=4, reg=1e-320)
    assert plan_tiny.selected_indices == (4, 5, 6, 7)
    assert plan_tiny.min_eigenvalue == pytest.approx(1.0, rel=1e-12)
    assert plan_tiny.kw_max_leverage_ratio == pytest.approx(1.0, abs=1e-9)
    assert math.isfinite(plan_tiny.log_det)
    assert math.isfinite(plan_tiny.mutual_info_gain)
    assert canonical_dumps(plan_tiny.to_json())

    # 2. reg = 1e-320 with k < d (unselected orthogonal direction): clean fb.overflow, never NaN
    with pytest.raises(FeedbackError) as exc_reg_ovf:
        select_active_probes_d_optimal(basis, k=2, reg=1e-320)
    assert exc_reg_ovf.value.code == "fb.overflow"

    # 3. 1e200 features: true min_eigenvalue = 1e400 overflows float64 -> clean fb.overflow
    with pytest.raises(FeedbackError) as exc_feat_ovf:
        select_active_probes_d_optimal(feats * 1e200, k=4, reg=1e-6)
    assert exc_feat_ovf.value.code == "fb.overflow"

    # 4. 1e100 features (representable eigenvalues 1e200): succeeds cleanly in scaled coordinates
    plan_100 = select_active_probes_d_optimal(feats * 1e100, k=4, reg=1e-6)
    assert plan_100.selected_indices == (4, 5, 6, 7)
    assert plan_100.min_eigenvalue == pytest.approx(1e200, rel=1e-9)
    assert plan_100.kw_max_leverage_ratio == pytest.approx(1.0, abs=1e-9)
    assert canonical_dumps(plan_100.to_json())

    # 5. All-zero features handled cleanly
    plan_zero = select_active_probes_d_optimal(np.zeros((5, 3), dtype=np.float64), k=2, reg=1e-320)
    assert plan_zero.selected_indices == (0, 1)
    assert plan_zero.mutual_info_gain == 0.0
    assert plan_zero.kw_max_leverage_ratio == 0.0
