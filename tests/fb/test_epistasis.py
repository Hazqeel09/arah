"""Tests for Walsh-Hadamard epistasis analysis, Kiefer-Wolfowitz D-optimal active probe
design, correlated portfolio bounds, and multi-finding e-BH selection (src/arah/fb/epistasis.py)."""

from __future__ import annotations

import math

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
