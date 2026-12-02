"""Tests for distribution-shift, conformal ESS, leakage, ranking, Goodhart & surrogate barriers."""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from arah.errors import EvalError, ShiftError
from arah.eval.shift import (
    ApplicabilityEnvelope,
    ClusterLeakageResult,
    CovariateShift,
    GoodhartBound,
    KishESSResult,
    LOOLeverageResult,
    ManskiBounds,
    RankingEnvelope,
    ShiftReport,
    SimpsonCheckResult,
    SurrogateParadoxResult,
    WCPMisspecFloor,
    WCPResult,
    active_anchoring_chi2_cap,
    ben_david_bound,
    check_shift,
    clipped_iw_tradeoff,
    cluster_leakage_diagnostic,
    consensus_echo_chamber_floor,
    goodhart_chi2_bound,
    kish_cluster_neff,
    kish_ess,
    linear_smoother_null_r2,
    loo_leverage_residuals,
    manski_ate_bounds,
    mcshane_whitney_envelope,
    multi_target_bayes_conflict,
    ranking_envelopes,
    simpson_reversal_check,
    surrogate_paradox_check,
    tv_risk_shift_envelope,
    wasserstein1_plan_bound,
    wcp_weight_misspec_floor,
    weighted_conformal_quantile,
    y_randomization_null_r2,
)

# --- Off-POSIX import safety -------------------------------------------------------------


def test_shift_import_is_off_posix_safe() -> None:
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.eval.shift as s\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert 'arah.store.repo' not in sys.modules\n"
        "rep = s.check_shift({'x': [0.0, 1.0]}, {'x': [2.0, 3.0]})\n"
        "assert rep.tv_envelope_vacuous is True\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# --- 1. Multi-Covariate Shift & Disjoint-Support Diagnosis -------------------------------


def test_check_shift_identical_and_disjoint_support_with_wasserstein() -> None:
    src = {
        "length": [10.0, 20.0, 30.0, 40.0],
        "family": ["A", "A", "B", "B"],
    }
    same = check_shift(src, src, lipschitz_bounds={"length": 0.5})
    assert isinstance(same, ShiftReport)
    assert same.tv_envelope_vacuous is False
    assert same.disjoint_covariates == ()
    assert same.max_tv == pytest.approx(0.0)
    assert same.covariates["length"].wasserstein1 == pytest.approx(0.0)
    assert same.covariates["length"].lipschitz_risk_shift == pytest.approx(0.0)
    assert same.covariates["family"].support_overlap == pytest.approx(1.0)

    # Disjoint numeric & categorical support -> tv_envelope_vacuous=True + exact W1 shift
    tgt = {
        "length": [110.0, 120.0, 130.0, 140.0],
        "family": ["C", "C", "D", "D"],
    }
    rep = check_shift(src, tgt, lipschitz_bounds={"length": 0.02})
    assert rep.tv_envelope_vacuous is True
    assert set(rep.disjoint_covariates) == {"length", "family"}
    assert rep.max_tv == pytest.approx(1.0)
    assert any("disjoint" in f.lower() or "vacuous" in f.lower() for f in rep.findings)

    len_cov = rep.covariates["length"]
    assert isinstance(len_cov, CovariateShift)
    assert len_cov.disjoint_support is True
    assert len_cov.support_overlap == pytest.approx(0.0)
    assert len_cov.wasserstein1 == pytest.approx(100.0)
    assert len_cov.lipschitz_risk_shift == pytest.approx(2.0)

    # Verify uneven sample sizes for exact 1D Wasserstein-1
    rep_uneven = check_shift({"x": [0.0, 2.0]}, {"x": [1.0, 1.0, 3.0, 3.0]})
    assert rep_uneven.covariates["x"].wasserstein1 == pytest.approx(1.0)


def test_wasserstein1_plan_bound_exact_and_validation() -> None:
    p = np.array([0.4, 0.6])
    q = np.array([0.2, 0.8])
    # Optimal 0-1 coupling moves 0.2 mass from state 0 to state 1 -> cost = TV(p, q) = 0.2
    plan = np.array([[0.2, 0.2], [0.0, 0.6]])
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    bound = wasserstein1_plan_bound(plan, cost, lipschitz=2.5, source_marginal=p, target_marginal=q)
    assert bound == pytest.approx(0.5)

    # Reject bad marginals, negative entries, non-unit total mass
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound(
            plan, cost, lipschitz=1.0, source_marginal=np.array([0.5, 0.5]), target_marginal=q
        )
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound(np.array([[-0.1, 0.5], [0.0, 0.6]]), cost, lipschitz=1.0)
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound(plan * 2.0, cost, lipschitz=1.0)


def test_check_shift_input_validation() -> None:
    with pytest.raises(ShiftError):
        check_shift({}, {})
    with pytest.raises(ShiftError):
        check_shift({"a": [1.0]}, {"b": [1.0]})
    with pytest.raises(ShiftError):
        check_shift({"a": [float("nan")]}, {"a": [1.0]})
    with pytest.raises(ShiftError):
        check_shift({"a": [True]}, {"a": [1.0]})  # type: ignore[dict-item]
    with pytest.raises(ShiftError):
        check_shift({"a": ["x"]}, {"a": ["y"]}, lipschitz_bounds={"a": 1.0})


# --- 2. Weighted Conformal Prediction & Kish-ESS Triviality Barrier ----------------------


def test_kish_ess_exact_lean_identities() -> None:
    rng = np.random.default_rng(42)
    # Uniform weights: rigidity n_eff == n and chi2 == 0
    unif = kish_ess(np.ones(10))
    assert isinstance(unif, KishESSResult)
    assert unif.n == 10
    assert unif.n_eff == pytest.approx(10.0)
    assert unif.chi2_from_unif == pytest.approx(0.0)
    assert unif.max_weight == pytest.approx(0.1)
    assert unif.peak_weight_lower <= unif.max_weight <= unif.peak_weight_upper

    # Randomized weights: verify all Theorem 20.3 & 20.5 identities
    for _ in range(50):
        w = rng.exponential(scale=1.0, size=25)
        res = kish_ess(w)
        assert 1.0 - 1e-12 <= res.n_eff <= res.n + 1e-12
        assert res.n_eff == pytest.approx(res.n / (1.0 + res.chi2_from_unif), rel=1e-12)
        assert res.peak_weight_lower - 1e-12 <= res.max_weight <= res.peak_weight_upper + 1e-12

    with pytest.raises(ShiftError):
        kish_ess([0.0, 0.0])
    with pytest.raises(ShiftError):
        kish_ess([-1.0, 2.0])
    with pytest.raises(ShiftError):
        kish_ess([float("nan"), 1.0])


def test_weighted_conformal_quantile_barrier_and_coverage_sandwich() -> None:
    rng = np.random.default_rng(7)
    alpha = 0.1

    # Severe shift: n_eff < 1 / alpha = 10 -> MUST refuse with ShiftError("eval.wcp_ess_trivial")
    heavy_weights = np.array([0.8, 0.1, 0.05, 0.05])
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ShiftError) as ei:
        weighted_conformal_quantile(scores, heavy_weights, alpha)
    assert ei.value.code == "eval.wcp_ess_trivial"

    # Diagnostic mode allow_trivial=True reports exact triviality mass lower floor <= empirical mass
    diag = weighted_conformal_quantile(scores, heavy_weights, alpha, allow_trivial=True)
    assert isinstance(diag, WCPResult)
    assert diag.trivial_barrier_violated is True
    assert diag.nontrivial_guaranteed is False
    assert diag.trivial_mass_lower_bound > 0.0
    assert diag.trivial_mass_lower_bound <= diag.empirical_trivial_mass + 1e-12

    # Sufficient ESS: n_eff >= 1 / alpha^2 = 100 -> nontrivial_guaranteed=True, exact sandwich!
    n = 120
    s_distinct = rng.uniform(0.0, 10.0, size=n)
    w_mild = np.ones(n) + 0.05 * rng.uniform(size=n)
    res = weighted_conformal_quantile(s_distinct, w_mild, alpha)
    assert res.trivial_barrier_violated is False
    assert res.nontrivial_guaranteed is True
    assert res.empirical_trivial_mass == 0.0
    p = w_mild / np.sum(w_mild)
    cov = float(np.sum(p[s_distinct <= res.quantile]))
    assert res.coverage_lower - 1e-12 <= cov < res.coverage_upper + 1e-12

    # Ties handling: verify exact Lean wcpQuantile
    tied = weighted_conformal_quantile([1.0] * 10 + [2.0] * 10, [1.0] * 20, alpha=0.5)
    assert tied.quantile == 1.0


def test_wcp_weight_misspec_floor_hierarchy() -> None:
    rng = np.random.default_rng(11)
    alpha = 0.1
    for _ in range(30):
        p_true = rng.dirichlet(np.ones(15))
        p_est = rng.dirichlet(np.ones(15))
        scores = rng.normal(size=15)
        fl = wcp_weight_misspec_floor(p_true, p_est, alpha)
        assert isinstance(fl, WCPMisspecFloor)
        # Exact Lean Theorem 20.4: pinsker_floor <= tv_floor and bh_floor <= tv_floor
        assert fl.pinsker_floor <= fl.tv_floor + 1e-12
        assert fl.bretagnolle_huber_floor <= fl.tv_floor + 1e-12
        # Verify true coverage under estimated quantile obeys all three floors!
        wcp_est = weighted_conformal_quantile(scores, p_est, alpha, allow_trivial=True)
        true_cov = float(np.sum(p_true[scores <= wcp_est.quantile]))
        assert true_cov >= fl.tv_floor - 1e-12
        assert true_cov >= fl.pinsker_floor - 1e-12
        assert true_cov >= fl.bretagnolle_huber_floor - 1e-12

    # Zero-support estimated weight: KL=inf, Pinsker=-inf, BH stays finite (= -alpha)!
    fl_inf = wcp_weight_misspec_floor([0.5, 0.5], [1.0, 0.0], alpha=0.1)
    assert math.isinf(fl_inf.kl)
    assert fl_inf.pinsker_floor == -math.inf
    assert fl_inf.bretagnolle_huber_floor == pytest.approx(-0.1)
    assert fl_inf.tv_floor == pytest.approx(0.4)


# --- 3. Distribution-Shift Envelopes, Active Anchoring & Multi-Target Conflict -----------


def test_distribution_shift_envelopes_and_active_anchoring() -> None:
    assert tv_risk_shift_envelope(0.3, 0.0, 2.0) == pytest.approx(0.6)
    assert ben_david_bound(0.1, 0.25, 0.05) == pytest.approx(0.4)
    assert active_anchoring_chi2_cap(0.2) == pytest.approx(4.0)
    assert active_anchoring_chi2_cap(1.0) == pytest.approx(0.0)

    # Verify Lean Theorem 6 on disjoint P, Q: chi2(Q || (1-lam)P + lam Q) == (1-lam)/lam
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.3, 0.7])
    for lam in (0.1, 0.25, 0.5, 1.0):
        p_lam = (1.0 - lam) * p + lam * q
        safe_den = np.where(p_lam > 0, p_lam, 1.0)
        chi2 = float(np.sum(np.where(p_lam > 0, p_lam * (q / safe_den - 1.0) ** 2, 0.0)))
        assert chi2 == pytest.approx(active_anchoring_chi2_cap(lam))

    # Clipped IW tradeoff (Lean Theorem 7)
    bias_ub, sec_ub = clipped_iw_tradeoff(chi2=3.0, loss_bound=2.0, clip_m=5.0)
    assert bias_ub == pytest.approx((2.0 / 20.0) * 4.0)
    assert sec_ub == pytest.approx(20.0)

    # Empirical check of Lean Theorem 7
    p_src = np.array([0.8, 0.15, 0.05])
    q_tgt = np.array([0.1, 0.3, 0.6])
    loss = np.array([0.2, 1.5, 2.0])
    M = 4.0
    w_clip = np.minimum(q_tgt / p_src, M)
    chi2_qp = float(np.sum(p_src * (q_tgt / p_src - 1.0) ** 2))
    bias_true = float(np.sum(q_tgt * loss) - np.sum(p_src * w_clip * loss))
    sec_true = float(np.sum(p_src * (w_clip * loss) ** 2))
    b_ub, s_ub = clipped_iw_tradeoff(chi2_qp, loss_bound=2.0, clip_m=M)
    assert 0.0 <= bias_true <= b_ub + 1e-12
    assert sec_true <= s_ub + 1e-12

    with pytest.raises(ShiftError):
        active_anchoring_chi2_cap(0.0)
    with pytest.raises(ShiftError):
        active_anchoring_chi2_cap(1.5)
    with pytest.raises(ShiftError):
        clipped_iw_tradeoff(-0.1, 1.0, 1.0)


def test_multi_target_bayes_conflict_pythagorean_identity() -> None:
    rng = np.random.default_rng(13)
    pi = np.array([0.2, 0.5, 0.3])
    y = rng.normal(size=(3, 40))
    conflict = multi_target_bayes_conflict(pi, y)
    assert conflict >= 0.0

    # Verify exact Pythagorean decomposition: sum_s pi_s E[(h - y_s)^2] = E[(h - ybar)^2] + C(pi, y)
    ybar = np.tensordot(pi, y, axes=(0, 0))
    h = rng.normal(size=40)
    lhs = float(sum(pi[s] * np.mean((h - y[s]) ** 2) for s in range(3)))
    rhs = float(np.mean((h - ybar) ** 2)) + conflict
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # Identical targets -> zero conflict
    assert multi_target_bayes_conflict([0.5, 0.5], [[1.0, 2.0], [1.0, 2.0]]) == pytest.approx(0.0)


# --- 4. Split Leakage, Cluster Neff, Y-Randomization, LOO Leverage, McShane-Whitney ------


def test_cluster_leakage_diagnostic_and_cluster_neff() -> None:
    res = cluster_leakage_diagnostic([1, 2, 5, 10, 20], test_fraction=0.2)
    assert isinstance(res, ClusterLeakageResult)
    # Lean Theorem scaffold_leakage_floor inequalities:
    assert res.redundancy_floor <= res.p_coll + 1e-12
    assert res.p_unif <= res.p_coll + 1e-12
    assert res.p_unif <= res.jensen_ceiling + 1e-12

    # Singleton clusters -> zero collision leakage!
    singletons = cluster_leakage_diagnostic([1, 1, 1, 1], test_fraction=0.25)
    assert singletons.p_coll == pytest.approx(0.0)
    assert singletons.redundancy_floor == pytest.approx(0.0)

    # Kish cluster N_eff bounds: G <= N_eff <= G * m, equal to G at rho=1 and G*m at rho=0
    assert kish_cluster_neff(10, 5, 0.0) == pytest.approx(50.0)
    assert kish_cluster_neff(10, 5, 1.0) == pytest.approx(10.0)
    assert kish_cluster_neff(10, 5, 0.5) == pytest.approx(50.0 / 3.0)

    # Y-randomization null R^2
    assert y_randomization_null_r2(5.0, 100) == pytest.approx(0.05)
    with pytest.raises(ShiftError):
        y_randomization_null_r2(101.0, 100)


def test_loo_leverage_residuals_and_singularity() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    y_hat = np.array([1.1, 1.8, 3.2, 3.9])
    h_diag = np.array([0.2, 0.5, 0.0, 0.75])
    res = loo_leverage_residuals(y, y_hat, h_diag)
    assert isinstance(res, LOOLeverageResult)
    expected = (y - y_hat) / (1.0 - h_diag)
    np.testing.assert_allclose(res.residuals, expected)
    assert res.train_mse <= res.loo_mse
    assert res.optimism_gap == pytest.approx(res.loo_mse - res.train_mse)

    # H_ii == 1 or > 1 must raise EvalError("eval.leverage_singular")
    with pytest.raises(EvalError) as ei:
        loo_leverage_residuals(y, y_hat, [0.2, 1.0, 0.1, 0.2])
    assert ei.value.code == "eval.leverage_singular"


def test_mcshane_whitney_envelope_minimax_and_inconsistency() -> None:
    x_train = np.array([[0.0], [2.0], [5.0]])
    y_train = np.array([0.0, 1.0, 2.5])  # exact slope 0.5 <= L=1.0
    x_query = np.array([[0.0], [1.0], [3.5], [10.0]])
    env = mcshane_whitney_envelope(x_train, y_train, x_query, lipschitz=1.0)
    assert isinstance(env, ApplicabilityEnvelope)
    assert np.all(env.lower <= env.upper + 1e-12)
    # Exact interpolation at training point x=0.0
    assert env.lower[0] == pytest.approx(0.0)
    assert env.upper[0] == pytest.approx(0.0)
    assert env.half_width[0] == pytest.approx(0.0)
    # Minimax bound: half_width <= L * min_i d(z, x_i) everywhere
    assert np.all(env.half_width <= env.nearest_train_bound + 1e-12)
    np.testing.assert_allclose(env.midpoint, 0.5 * (env.lower + env.upper))

    # Violating L-Lipschitz on training points must raise ShiftError("eval.lipschitz_inconsistent")
    with pytest.raises(ShiftError) as ei:
        mcshane_whitney_envelope(x_train, y_train, x_query, lipschitz=0.4)
    assert ei.value.code == "eval.lipschitz_inconsistent"

    # Custom pseudometric dist_fn
    env_l1 = mcshane_whitney_envelope(
        [(0.0, 0.0), (1.0, 1.0)],
        [0.0, 1.0],
        [(0.5, 0.5)],
        lipschitz=1.0,
        dist_fn=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]),
    )
    assert env_l1.lower[0] == pytest.approx(0.0)
    assert env_l1.upper[0] == pytest.approx(1.0)


# --- 5. Sharp TV-Overlap Ranking Envelopes -----------------------------------------------


@pytest.mark.parametrize("delta", [0.0, 0.25, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("pi", [0.01, 0.1, 0.5, 0.9])
def test_ranking_envelopes_boundaries_and_monotonicity(delta: float, pi: float) -> None:
    env = ranking_envelopes(delta, pi, top_chi=0.05)
    assert isinstance(env, RankingEnvelope)
    assert env.roc_auc_lower <= env.roc_auc_upper + 1e-12
    assert env.pr_auc_lower <= env.pr_auc_upper + 1e-12
    assert 0.5 <= env.roc_auc_lower <= 1.0
    assert pi - 1e-12 <= env.pr_auc_lower <= 1.0 + 1e-12
    assert env.ef_upper is not None
    assert env.ef_upper <= min(1.0 / 0.05, 1.0 / pi) + 1e-12

    if delta == 0.0:
        assert env.roc_auc_lower == pytest.approx(0.5)
        assert env.roc_auc_upper == pytest.approx(0.5)
        assert env.pr_auc_lower == pytest.approx(pi)
        assert env.pr_auc_upper == pytest.approx(pi)
    if delta == 1.0:
        assert env.roc_auc_lower == pytest.approx(1.0)
        assert env.roc_auc_upper == pytest.approx(1.0)
        assert env.pr_auc_lower == pytest.approx(1.0)
        assert env.pr_auc_upper == pytest.approx(1.0)


def test_ranking_envelopes_sharpness_witness_fin3() -> None:
    # Lean Theorem 1b: P = (0, 1-d, d), Q = (d, 1-d, 0), s = (0, 1, 2) attains ROC-AUC upper!
    for delta in (0.0, 0.3, 0.7, 1.0):
        p = np.array([0.0, 1.0 - delta, delta])
        q = np.array([delta, 1.0 - delta, 0.0])
        s = np.array([0.0, 1.0, 2.0])
        auc = 0.0
        for i in range(3):
            for j in range(3):
                k = 1.0 if s[j] < s[i] else (0.5 if s[j] == s[i] else 0.0)
                auc += p[i] * q[j] * k
        env = ranking_envelopes(delta, prevalence=0.2)
        assert auc == pytest.approx(env.roc_auc_upper)


# --- 6. Goodhart Collapse & Surrogate-Paradox Guards -------------------------------------


def test_goodhart_chi2_bound_and_catastrophic_kl_risk() -> None:
    # Mild shift: KL and chi2 agree in scale -> not catastrophic
    p0 = np.array([0.5, 0.5])
    q_mild = np.array([0.55, 0.45])
    mild = goodhart_chi2_bound(q_mild, p0, error_std=1.0)
    assert isinstance(mild, GoodhartBound)
    assert mild.kl <= math.log1p(mild.chi2) + 1e-12
    assert math.log1p(mild.chi2) <= mild.chi2 + 1e-12
    assert mild.catastrophic_kl_risk is False
    assert mild.relative_ess == pytest.approx(1.0 / (1.0 + mild.chi2))

    # Catastrophic KL regime (Lean Theorem 2f): small KL, huge chi2!
    p0_tail = np.array([1.0 - 1e-5, 1e-5])
    q_tail = np.array([0.99, 0.01])
    cat = goodhart_chi2_bound(q_tail, p0_tail, error_std=2.0)
    assert cat.kl < 0.1
    assert cat.chi2 > 9.0
    assert cat.catastrophic_kl_risk is True
    assert cat.chi2_gap_bound == pytest.approx(2.0 * math.sqrt(cat.chi2))
    assert cat.subgaussian_kl_bound == pytest.approx(2.0 * math.sqrt(2.0 * cat.kl))
    assert cat.chi2_gap_bound > cat.subgaussian_kl_bound

    # Support violation: q > 0 where p0 == 0
    with pytest.raises(ShiftError) as ei:
        goodhart_chi2_bound([0.5, 0.5], [1.0, 0.0], error_std=1.0)
    assert ei.value.code == "eval.shift_support"

    # Consensus echo-chamber floor (M -> inf and exact finite-M equicorrelated variance)
    assert consensus_echo_chamber_floor(0.4, 2.5) == pytest.approx(2.5)
    assert consensus_echo_chamber_floor(0.4, 2.5, n_models=1) == pytest.approx(2.5**2)
    assert consensus_echo_chamber_floor(0.4, 2.5, n_models=4) == pytest.approx(
        (2.5**2) * (0.4 + 0.6 / 4.0)
    )
    assert consensus_echo_chamber_floor(0.0, 2.0, n_models=10) == pytest.approx(4.0 / 10.0)
    assert consensus_echo_chamber_floor(1.0, 2.0, n_models=10) == pytest.approx(4.0)
    assert consensus_echo_chamber_floor(0.4, 2.5, n_models=1000) > consensus_echo_chamber_floor(
        0.4, 2.5
    )
    with pytest.raises(ShiftError):
        consensus_echo_chamber_floor(1.2, 1.0)
    with pytest.raises(ShiftError):
        consensus_echo_chamber_floor(0.4, 1.0, n_models=0)
    with pytest.raises(ShiftError):
        consensus_echo_chamber_floor(0.4, 1.0, n_models=True)  # type: ignore[arg-type]

    # L5: consensus_echo_chamber_floor avoids premature (s * s) overflow and rejects non-finite
    val_scaled = consensus_echo_chamber_floor(0.0, 1e200, n_models=10**100)
    assert math.isfinite(val_scaled)
    assert val_scaled == pytest.approx(1e300, rel=1e-12)
    assert consensus_echo_chamber_floor(0.0, 1e200) == 0.0
    with pytest.raises(ShiftError) as ei_ov:
        consensus_echo_chamber_floor(1.0, 1e200, n_models=1)
    assert ei_ov.value.code == "eval.shift_invalid"
    with pytest.raises(ShiftError) as ei_ov2:
        consensus_echo_chamber_floor(0.5, 1e200)
    assert ei_ov2.value.code == "eval.shift_invalid"


def test_surrogate_paradox_check_exact_boundary() -> None:
    # Exact boundary: 0.6^2 + 0.8^2 == 1.0 -> sign NOT guaranteed, lower == 0.0
    b = surrogate_paradox_check(0.6, 0.8)
    assert isinstance(b, SurrogateParadoxResult)
    assert b.rho_ty_lower == pytest.approx(0.0, abs=1e-12)
    assert b.rho_ty_upper == pytest.approx(0.96)
    assert b.sign_guaranteed is False

    # Just above boundary: 0.72^2 + 0.72^2 = 1.0368 > 1 -> sign guaranteed positive!
    ok = surrogate_paradox_check(0.72, 0.72)
    assert ok.sign_guaranteed is True
    assert ok.rho_ty_lower > 0.0

    # Below boundary: 0.7^2 + 0.7^2 = 0.98 < 1 -> negative rho_TY possible!
    bad = surrogate_paradox_check(0.7, 0.7)
    assert bad.sign_guaranteed is False
    assert bad.rho_ty_lower < 0.0

    # Negative correlations of same sign: (-0.8, -0.8) -> product > 0 and sum sq > 1
    neg_same = surrogate_paradox_check(-0.8, -0.8)
    assert neg_same.sign_guaranteed is True
    assert neg_same.rho_ty_lower > 0.0

    with pytest.raises(ShiftError):
        surrogate_paradox_check(1.1, 0.5)


def test_simpson_reversal_check() -> None:
    # Balanced assignment (p == q): reversal impossible
    bal = simpson_reversal_check(0.1, 0.2, 0.2, 0.8, p_treat_s1=0.5, p_ctrl_s1=0.5)
    assert isinstance(bal, SimpsonCheckResult)
    assert bal.reversed is False
    assert bal.aggregated_effect == pytest.approx(0.15)
    assert bal.imbalance_threshold == pytest.approx(0.1 / 0.6)

    # Imbalanced assignment crossing sharp threshold: reversal occurs!
    rev = simpson_reversal_check(0.1, 0.2, 0.2, 0.8, p_treat_s1=0.9, p_ctrl_s1=0.1)
    assert rev.reversed is True
    assert rev.aggregated_effect < 0.0
    assert rev.imbalance > rev.imbalance_threshold


def test_manski_ate_bounds_and_impossibility_wall() -> None:
    # Identifiable positive ATE with low missingness
    ident = manski_ate_bounds(0.9, 0.1, 0.1, 0.1, low=0.0, high=1.0)
    assert isinstance(ident, ManskiBounds)
    assert ident.ate_lower > 0.0
    assert ident.width == pytest.approx(0.2)
    assert ident.sign_identifiable is True
    assert ident.impossibility_wall_hit is False

    # Exact combined-missingness wall: q_1 + q_0 == 1.0 -> sign NEVER identifiable!
    wall = manski_ate_bounds(1.0, 0.5, 0.0, 0.5, low=0.0, high=1.0)
    assert wall.impossibility_wall_hit is True
    assert wall.ate_lower <= 0.0
    assert wall.ate_upper >= 0.0
    assert wall.sign_identifiable is False
    assert wall.width == pytest.approx(1.0)

    # Beyond wall: q_1 + q_0 > 1.0
    beyond = manski_ate_bounds(1.0, 0.6, 0.0, 0.5, low=0.0, high=1.0)
    assert beyond.impossibility_wall_hit is True
    assert beyond.sign_identifiable is False

    with pytest.raises(ShiftError):
        manski_ate_bounds(1.5, 0.1, 0.2, 0.1, low=0.0, high=1.0)
    with pytest.raises(ShiftError):
        manski_ate_bounds(0.5, 0.1, 0.2, 0.1, low=1.0, high=1.0)


def test_lean_attainment_witnesses_and_randomized_properties() -> None:
    rng = np.random.default_rng(2026)

    # 1. TV risk-shift envelope exact attainment
    for _ in range(25):
        p = rng.dirichlet(np.ones(8))
        q = rng.dirichlet(np.ones(8))
        a, b = -1.5, 3.2
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        l_star = np.where(p <= q, b, a)
        gap = float(np.sum(q * l_star) - np.sum(p * l_star))
        assert gap == pytest.approx(tv_risk_shift_envelope(tv, a, b), rel=1e-12)

    # 2. Ben-David bound on randomized hypotheses
    for _ in range(25):
        p = rng.dirichlet(np.ones(6))
        q = rng.dirichlet(np.ones(6))
        f_p = rng.uniform(0.0, 1.0, size=6)
        f_q = rng.uniform(0.0, 1.0, size=6)
        h = rng.uniform(0.0, 1.0, size=6)
        h_star = np.where(q <= p, f_p, f_q)
        r_p = float(np.sum(p * np.abs(h - f_p)))
        r_q = float(np.sum(q * np.abs(h - f_q)))
        lam = float(np.sum(p * np.abs(h_star - f_p)) + np.sum(q * np.abs(h_star - f_q)))
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        assert r_q <= ben_david_bound(r_p, tv, lam) + 1e-12

    # 3. Goodhart chi2 exact attainment witness eps*(x) = q(x)/p0(x) - 1
    for _ in range(25):
        p0 = rng.dirichlet(np.ones(6) * 2.0)
        q = rng.dirichlet(np.ones(6))
        eps = q / p0 - 1.0
        std = math.sqrt(float(np.sum(p0 * (eps - float(np.sum(p0 * eps))) ** 2)))
        gb = goodhart_chi2_bound(q, p0, error_std=std)
        gap = abs(float(np.sum(q * eps) - np.sum(p0 * eps)))
        assert gap == pytest.approx(gb.chi2_gap_bound, rel=1e-12)

    # 4. Surrogate paradox 4-point constructive witness
    for r_ts, r_sy in [(0.5, 0.5), (0.6, 0.7), (0.6, 0.8), (0.3, 0.9)]:
        res = surrogate_paradox_check(r_ts, r_sy)
        a = math.sqrt(1.0 - r_ts * r_ts)
        b = math.sqrt(1.0 - r_sy * r_sy)
        s_vec = np.array([1.0, 1.0, -1.0, -1.0])
        z_vec = np.array([1.0, -1.0, 1.0, -1.0])
        t_vec = r_ts * s_vec + a * z_vec
        y_vec = r_sy * s_vec - b * z_vec
        rho_ty_witness = float(np.mean(t_vec * y_vec))
        assert rho_ty_witness == pytest.approx(res.rho_ty_lower, abs=1e-12)
        assert rho_ty_witness <= 1e-12
        assert res.sign_guaranteed is False

    # 5. Cluster leakage inequalities on randomized cluster sizes
    for _ in range(25):
        sizes = rng.integers(1, 15, size=10).tolist()
        f = float(rng.uniform(0.05, 0.5))
        cl = cluster_leakage_diagnostic(sizes, f)
        assert cl.redundancy_floor <= cl.p_coll + 1e-12
        assert cl.p_unif <= cl.p_coll + 1e-12
        assert cl.p_unif <= cl.jensen_ceiling + 1e-12

    # 6. Manski ATE bounds bracket every feasible true ATE
    for _ in range(30):
        lo, hi = -2.0, 5.0
        q1 = float(rng.uniform(0.0, 1.0))
        q0 = float(rng.uniform(0.0, 1.0))
        m1_obs = float(rng.uniform(lo, hi))
        m0_obs = float(rng.uniform(lo, hi))
        m1_mis = float(rng.uniform(lo, hi))
        m0_mis = float(rng.uniform(lo, hi))
        true_ate = ((1.0 - q1) * m1_obs + q1 * m1_mis) - ((1.0 - q0) * m0_obs + q0 * m0_mis)
        mb = manski_ate_bounds(m1_obs, q1, m0_obs, q0, lo, hi)
        assert mb.ate_lower - 1e-12 <= true_ate <= mb.ate_upper + 1e-12
        if q1 + q0 >= 1.0:
            assert mb.impossibility_wall_hit is True
            assert mb.sign_identifiable is False

    # 7. Simpson negative-effect reversal and equal-baseline no-reversal case
    neg_rev = simpson_reversal_check(-0.1, -0.2, 0.8, 0.2, p_treat_s1=0.9, p_ctrl_s1=0.1)
    assert neg_rev.reversed is True
    assert neg_rev.aggregated_effect > 0.0
    eq_base = simpson_reversal_check(0.1, 0.2, 0.5, 0.5, p_treat_s1=0.9, p_ctrl_s1=0.1)
    assert eq_base.reversed is False
    assert math.isinf(eq_base.imbalance_threshold)


# --- Regression tests for Fix Round 1 ----------------------------------------------------


def test_weighted_conformal_quantile_exact_no_float_drift_and_clamped_upper() -> None:
    # Exact boundary cases where naive float += drifted by +1, violating Theorem 20.1
    for n, alpha, expected in [
        (20, 0.5, 10.0),
        (10, 0.1, 9.0),
        (10, 0.2, 8.0),
        (30, 0.5, 15.0),
    ]:
        scores = [float(i) for i in range(1, n + 1)]
        weights = [1.0] * n
        res = weighted_conformal_quantile(scores, weights, alpha, allow_trivial=True)
        assert res.quantile == expected, f"n={n}, alpha={alpha}: got {res.quantile} != {expected}"
        assert res.coverage_upper <= 1.0

    # Tied scores and non-dyadic float weights (e.g. 0.3) at exact crossing boundary
    tied_scores = [1.0] * 5 + [2.0] * 5 + [3.0] * 10
    tied_weights = [0.3] * 20
    res_tied = weighted_conformal_quantile(tied_scores, tied_weights, alpha=0.5)
    assert res_tied.quantile == 2.0

    # Unnormalized huge weights [1e308, ...] do not overflow
    huge_res = weighted_conformal_quantile(
        [float(i) for i in range(1, 21)], [1e308] * 20, alpha=0.5
    )
    assert huge_res.quantile == 10.0

    # Cross-check against pure Fraction oracle across randomized tied and untied weights
    rng = np.random.default_rng(1234)
    for _ in range(30):
        n = int(rng.integers(5, 40))
        scores = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], size=n)
        weights = rng.uniform(0.01, 2.0, size=n)
        alpha = float(rng.choice([0.1, 0.2, 0.25, 0.5]))
        res = weighted_conformal_quantile(scores, weights, alpha, allow_trivial=True)

        total_f = sum((Fraction(float(w)) for w in weights), Fraction(0))
        target_f = total_f * (1 - Fraction(alpha))
        oracle = float(np.max(scores))
        for candidate in sorted({float(x) for x in scores}):
            mass = sum(
                (
                    Fraction(float(w))
                    for s, w in zip(scores, weights, strict=True)
                    if s <= candidate
                ),
                Fraction(0),
            )
            if mass >= target_f:
                oracle = candidate
                break
        assert res.quantile == oracle

    # LOW #2: WCPResult.coverage_upper must always be clamped to <= 1.0
    diag = weighted_conformal_quantile(
        [1.0, 2.0, 3.0, 4.0], [0.8, 0.1, 0.05, 0.05], alpha=0.1, allow_trivial=True
    )
    assert diag.coverage_upper == 1.0


@pytest.mark.parametrize(
    ("delta", "pi"),
    [
        (1.0, 1e-17),
        (1.0, 1e-300),
        (1.0 - 1e-15, 1e-15),
        (1e-200, 1e-200),
    ],
)
def test_ranking_envelopes_extreme_values_no_zero_division_or_cancellation(
    delta: float, pi: float
) -> None:
    env = ranking_envelopes(delta, pi, top_chi=0.05)
    assert math.isfinite(env.roc_auc_lower)
    assert math.isfinite(env.roc_auc_upper)
    assert math.isfinite(env.pr_auc_lower)
    assert math.isfinite(env.pr_auc_upper)
    assert 0.5 <= env.roc_auc_lower <= env.roc_auc_upper <= 1.0
    assert pi - 1e-15 <= env.pr_auc_lower <= env.pr_auc_upper <= 1.0
    if delta == 1.0:
        assert env.pr_auc_lower == 1.0
        assert env.pr_auc_upper == 1.0


def test_goodhart_and_wcp_misspec_extreme_tail_no_overflow() -> None:
    p0 = [1.0 - 1e-200, 1e-200]
    q = [0.5, 0.5]
    gb = goodhart_chi2_bound(q, p0, error_std=1.0)
    assert math.isfinite(gb.chi2)
    assert math.isfinite(gb.kl)
    assert math.isfinite(gb.chi2_gap_bound)
    assert math.isfinite(gb.subgaussian_kl_bound)
    assert gb.chi2 == pytest.approx(2.5e199, rel=1e-12)
    assert gb.catastrophic_kl_risk is True

    fl = wcp_weight_misspec_floor(q, p0, alpha=0.1)
    assert math.isfinite(fl.kl)
    assert math.isfinite(fl.pinsker_floor)
    assert math.isfinite(fl.bretagnolle_huber_floor)

    # Even smaller p_est where pi / qi overflows float64, math.log(pi) - math.log(qi) stays finite
    fl_tiny = wcp_weight_misspec_floor([0.5, 0.5], [1.0 - 1e-315, 1e-315], alpha=0.1)
    assert math.isfinite(fl_tiny.kl)
    assert math.isfinite(fl_tiny.pinsker_floor)


def test_mcshane_whitney_rejects_non_metric_dist_fn_envelope_inversion() -> None:
    # Pairwise training distances satisfy |y_0 - y_1| = 2 <= 1 * 2,
    # but query point z=1 violates triangle inequality: d(1, 0) + d(1, 2) = 0.2 < d(0, 2) = 2.0!
    def bad_dist(a: float, b: float) -> float:
        if {a, b} == {0.0, 2.0}:
            return 2.0
        if a == b:
            return 0.0
        return 0.1

    with pytest.raises(ShiftError) as ei:
        mcshane_whitney_envelope([0.0, 2.0], [0.0, 2.0], [1.0], lipschitz=1.0, dist_fn=bad_dist)
    assert ei.value.code == "eval.lipschitz_inconsistent"


def test_shift_strict_validation_complex_nested_bool_ragged_huge_int_bad_keys() -> None:
    # Complex scalars rejected
    with pytest.raises(ShiftError):
        tv_risk_shift_envelope(0.5 + 0.0j, 0.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ShiftError):
        ranking_envelopes(np.complex128(0.5 + 0.1j), 0.2)  # type: ignore[arg-type]
    with pytest.raises(ShiftError):
        surrogate_paradox_check(1 + 0j, 0.5)  # type: ignore[arg-type]

    # Huge int overflow rejected cleanly with ShiftError (not OverflowError)
    with pytest.raises(ShiftError):
        tv_risk_shift_envelope(0.5, 0.0, 10**400)  # type: ignore[arg-type]
    with pytest.raises(ShiftError):
        kish_ess([10**400, 1.0])

    # Complex 1D and 2D arrays rejected
    with pytest.raises(ShiftError):
        kish_ess([1.0 + 2.0j, 3.0 + 4.0j])
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound([[0.5 + 0j, 0.0], [0.0, 0.5]], [[0.0, 1.0], [1.0, 0.0]], 1.0)
    with pytest.raises(ShiftError):
        multi_target_bayes_conflict([0.5, 0.5], [[1.0 + 1j, 2.0], [1.0, 2.0]])
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope([[0.0 + 1j], [1.0]], [0.0, 1.0], [[0.5]], lipschitz=1.0)

    # Nested bools inside 2D sequences rejected (previously upcast silently to float64!)
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound([[True, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]], 1.0)
    with pytest.raises(ShiftError):
        multi_target_bayes_conflict([0.5, 0.5], [[True, 2.0], [1.0, 2.0]])
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope([[True], [1.0]], [0.0, 1.0], [[0.5]], lipschitz=1.0)
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope([[0.0], [1.0]], [0.0, 1.0], [[False]], lipschitz=1.0)

    # Ragged lists rejected with ShiftError (not raw ValueError)
    with pytest.raises(ShiftError):
        wasserstein1_plan_bound([[0.5, 0.5], [0.0]], [[0.0, 1.0], [1.0, 0.0]], 1.0)
    with pytest.raises(ShiftError):
        multi_target_bayes_conflict([0.5, 0.5], [[1.0, 2.0], [1.0]])
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope([[0.0, 1.0], [1.0]], [0.0, 1.0], [[0.5, 0.5]], lipschitz=1.0)

    # Bad keys in check_shift (empty str, non-str, mixed types) rejected cleanly
    with pytest.raises(ShiftError):
        check_shift({"": [1.0]}, {"": [1.0]})
    with pytest.raises(ShiftError):
        check_shift({1: [1.0]}, {1: [1.0]})  # type: ignore[dict-item]
    with pytest.raises(ShiftError):
        check_shift({1: [1.0], "a": [1.0]}, {1: [1.0], "a": [1.0]})  # type: ignore[dict-item]

    # Non-iterable / bare str for x_train or x_query when dist_fn is provided
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope(123, [0.0], [0.0], lipschitz=1.0, dist_fn=lambda a, b: 0.0)
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope([0.0], [0.0], None, lipschitz=1.0, dist_fn=lambda a, b: 0.0)
    with pytest.raises(ShiftError):
        mcshane_whitney_envelope("ab", [0.0, 1.0], ["a"], lipschitz=1.0, dist_fn=lambda a, b: 0.0)

    # 0-D numpy arrays rejected cleanly
    with pytest.raises(ShiftError):
        cluster_leakage_diagnostic(np.array(5), 0.2)  # type: ignore[arg-type]
    with pytest.raises(ShiftError):
        check_shift({"x": np.array(1.0)}, {"x": np.array(2.0)})  # type: ignore[dict-item]


# --- Regression tests for Fix Round 2 ----------------------------------------------------


@pytest.mark.parametrize("alpha", [1e-200, 1e-310])
def test_weighted_conformal_quantile_tiny_alpha_no_zero_div_or_overflow(alpha: float) -> None:
    scores = [1.0, 2.0, 3.0, 4.0]
    weights = [1.0, 1.0, 1.0, 1.0]

    # Diagnostic mode allow_trivial=True must not raise ZeroDivisionError or OverflowError
    res = weighted_conformal_quantile(scores, weights, alpha, allow_trivial=True)
    assert res.trivial_barrier_violated is True
    assert res.nontrivial_guaranteed is False
    assert math.isfinite(res.quantile)
    assert res.quantile == 4.0
    assert math.isfinite(res.trivial_mass_lower_bound)
    assert res.trivial_mass_lower_bound > 0.0
    assert res.coverage_upper <= 1.0

    # Strict mode allow_trivial=False raises ShiftError("eval.wcp_ess_trivial") cleanly
    with pytest.raises(ShiftError) as ei:
        weighted_conformal_quantile(scores, weights, alpha, allow_trivial=False)
    assert ei.value.code == "eval.wcp_ess_trivial"


def test_huge_int_pos_int_callers_raise_shift_error() -> None:
    huge = 10**400

    with pytest.raises(ShiftError) as ei1:
        y_randomization_null_r2(5.0, huge)
    assert ei1.value.code == "eval.shift_invalid"

    with pytest.raises(ShiftError) as ei2:
        kish_cluster_neff(huge, 5, 0.5)
    assert ei2.value.code == "eval.shift_invalid"

    with pytest.raises(ShiftError) as ei3:
        cluster_leakage_diagnostic([huge], 0.2)
    assert ei3.value.code == "eval.shift_invalid"

    # Also catch sum(cluster_sizes) overflowing float64 even when individual ints fit
    with pytest.raises(ShiftError) as ei3b:
        cluster_leakage_diagnostic([10**308, 10**308], 0.2)
    assert ei3b.value.code == "eval.shift_invalid"

    with pytest.raises(ShiftError) as ei4:
        check_shift({"x": [0.0, 1.0]}, {"x": [0.5, 1.5]}, n_bins=huge)
    assert ei4.value.code == "eval.shift_invalid"


def test_zero_times_inf_short_circuits_no_nan() -> None:
    # goodhart_chi2_bound: chi2 overflows to inf while error_std == 0.0 -> 0.0 (never NaN)
    gb = goodhart_chi2_bound([0.5, 0.5], [1.0 - 1e-315, 1e-315], error_std=0.0)
    assert math.isinf(gb.chi2)
    assert gb.chi2_gap_bound == 0.0
    assert not math.isnan(gb.chi2_gap_bound)
    assert gb.subgaussian_kl_bound == 0.0
    assert not math.isnan(gb.subgaussian_kl_bound)

    # tv_risk_shift_envelope: hi - lo overflows to inf while tv == 0.0 -> 0.0 (never NaN)
    env = tv_risk_shift_envelope(0.0, -1e308, 1e308)
    assert env == 0.0
    assert not math.isnan(env)

    # manski_ate_bounds: high - low overflows to inf while q1 + q0 == 0.0 -> width == 0.0
    mb = manski_ate_bounds(1.0, 0.0, 0.0, 0.0, low=-1e308, high=1e308)
    assert mb.width == 0.0
    assert not math.isnan(mb.width)
    assert mb.ate_lower == pytest.approx(1.0)
    assert mb.ate_upper == pytest.approx(1.0)
    assert mb.sign_identifiable is True


def test_linear_smoother_null_r2_vs_idempotent_projection() -> None:
    # Non-idempotent shrinkage smoother H = 0.5 * I:
    # tr(H^T H) / n = 0.25, strictly distinct from tr(H) / n = 0.5!
    h_shrink = 0.5 * np.eye(6)
    assert linear_smoother_null_r2(h_shrink) == pytest.approx(0.25)

    # Ridge smoother H = X (X^T X + lam I)^(-1) X^T: tr(H^T H)/n < tr(H)/n
    rng = np.random.default_rng(99)
    x = rng.normal(size=(20, 5))
    h_ridge = x @ np.linalg.inv(x.T @ x + 3.0 * np.eye(5)) @ x.T
    expected_ridge = float(np.trace(h_ridge.T @ h_ridge) / 20.0)
    assert linear_smoother_null_r2(h_ridge) == pytest.approx(expected_ridge, rel=1e-12)
    assert linear_smoother_null_r2(h_ridge) < float(np.trace(h_ridge) / 20.0)

    # Symmetric idempotent OLS projection P = X (X^T X)^(-1) X^T:
    # linear_smoother_null_r2(P) == y_randomization_null_r2(tr(P), n) == rank(P) / n
    p_ols = x @ np.linalg.pinv(x)
    assert linear_smoother_null_r2(p_ols) == pytest.approx(
        y_randomization_null_r2(float(np.trace(p_ols)), 20), rel=1e-12
    )
    assert linear_smoother_null_r2(p_ols) == pytest.approx(5.0 / 20.0, rel=1e-12)

    # Zero matrix and non-symmetric matrix
    assert linear_smoother_null_r2(np.zeros((4, 4))) == 0.0
    h_nonsym = np.array([[0.5, 0.5], [0.0, 0.5]])
    assert linear_smoother_null_r2(h_nonsym) == pytest.approx((0.25 + 0.25 + 0.25) / 2.0)

    # Overflow-avoiding scaling: 1e154 * I_4 -> 1e308 finite; 1e200 * I_4 -> +inf cleanly
    r2_scaled = linear_smoother_null_r2(1e154 * np.eye(4))
    assert math.isfinite(r2_scaled)
    assert r2_scaled == pytest.approx(1e308, rel=1e-12)
    r2_inf = linear_smoother_null_r2(1e200 * np.eye(4))
    assert math.isinf(r2_inf)
    assert r2_inf > 0.0

    # Strict input validation
    for bad in (
        [0.5, 0.5],
        np.ones((2, 3)),
        np.ones((2, 2, 2)),
        np.empty((0, 0)),
        [[float("nan"), 0.0], [0.0, 1.0]],
        [[1.0 + 1j, 0.0], [0.0, 1.0]],
        [[True, 0.0], [0.0, 1.0]],
        [[0.5, 0.5], [0.5]],
        "not-a-matrix",
    ):
        with pytest.raises(ShiftError) as ei:
            linear_smoother_null_r2(bad)  # type: ignore[arg-type]
        assert ei.value.code == "eval.shift_invalid"


# --- Regression tests for Fix Round 3 ----------------------------------------------------


def test_zero_times_inf_sibling_short_circuits_no_nan() -> None:
    # 1) check_shift: w1 overflows to inf while lipschitz_bounds == 0.0 -> 0.0 (never NaN)
    rep = check_shift({"x": [-1e308]}, {"x": [1e308]}, lipschitz_bounds={"x": 0.0})
    assert rep.covariates["x"].wasserstein1 is not None
    assert math.isinf(rep.covariates["x"].wasserstein1)
    assert rep.covariates["x"].lipschitz_risk_shift == 0.0
    assert not math.isnan(rep.covariates["x"].lipschitz_risk_shift)

    # Identical extreme values: 0.0 * inf inside W1 integral also stays 0.0 (never NaN)
    rep_same = check_shift({"x": [-1e308, 1e308]}, {"x": [-1e308, 1e308]})
    assert rep_same.covariates["x"].wasserstein1 == 0.0

    # 2) simpson_reversal_check: b1 - b2 overflows to inf while p == q -> no NaN
    simp = simpson_reversal_check(0.1, 0.2, 1e308, -1e308, p_treat_s1=0.5, p_ctrl_s1=0.5)
    assert simp.aggregated_effect == pytest.approx(0.15)
    assert not math.isnan(simp.aggregated_effect)
    assert simp.reversed is False
    assert simp.imbalance == 0.0
    assert simp.imbalance_threshold == 0.0

    # 3) mcshane_whitney_envelope: L == 0.0 with overflowing distances -> constant envelope, no NaN
    env = mcshane_whitney_envelope(
        np.array([[-1e308], [1e308]]),
        np.array([3.0, 3.0]),
        np.array([[0.0], [1e308]]),
        lipschitz=0.0,
    )
    np.testing.assert_array_equal(env.lower, np.array([3.0, 3.0]))
    np.testing.assert_array_equal(env.upper, np.array([3.0, 3.0]))
    np.testing.assert_array_equal(env.midpoint, np.array([3.0, 3.0]))
    np.testing.assert_array_equal(env.half_width, np.array([0.0, 0.0]))
    np.testing.assert_array_equal(env.nearest_train_bound, np.array([0.0, 0.0]))

    # Even when nearest_train_dist itself is inf, nearest_train_bound stays 0.0 (never NaN)
    env_far = mcshane_whitney_envelope(
        np.array([[-1e308]]),
        np.array([3.0]),
        np.array([[1e308]]),
        lipschitz=0.0,
    )
    assert math.isinf(float(env_far.nearest_train_dist[0]))
    np.testing.assert_array_equal(env_far.lower, np.array([3.0]))
    np.testing.assert_array_equal(env_far.upper, np.array([3.0]))
    np.testing.assert_array_equal(env_far.nearest_train_bound, np.array([0.0]))

    # L == 0.0 with non-constant y_train and overflowing d_train MUST still raise inconsistency!
    with pytest.raises(ShiftError) as ei:
        mcshane_whitney_envelope(
            np.array([[-1e308], [1e308]]),
            np.array([0.0, 1.0]),
            np.array([[0.0]]),
            lipschitz=0.0,
        )
    assert ei.value.code == "eval.lipschitz_inconsistent"
