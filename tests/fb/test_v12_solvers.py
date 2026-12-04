"""Comprehensive tests for zero-SGD statistical and domain-shift solvers in src/arah/fb/solvers.py:
Ledoit-Wolf analytical covariance shrinkage (+ RLDA integration), empirical-Bayes positive-part
James-Stein shrinkage, single-Cholesky prior-anchored Böhning MAP MM-IRLS, Chamberlain matched-pair
conditional logistic regression, and inductive N=1 class-null-space confounder centering.
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import warnings
from typing import Any

import numpy as np
import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import FeedbackError
from arah.fb.solvers import (
    ConditionalLogitResult,
    ConfounderCenteringResult,
    JamesSteinResult,
    LedoitWolfResult,
    PriorAnchoredMAPResult,
    RLDAFitResult,
    _validate_psd_cov,
    james_stein_shrink,
    ledoit_wolf_covariance,
    matched_pair_conditional_logit_fit,
    null_space_confounder_center,
    prior_anchored_map_fit,
    rlda_fit,
    rlda_from_sufficient_stats,
)


def _assert_valid_report_json(res: Any) -> dict[str, Any]:
    """Assert frozen dataclass, valid 64-hex digest, strict JSON, canonical round-trip, no -0.0."""
    payload = res.to_json()
    assert isinstance(res.digest, str)
    assert len(res.digest) == 64
    assert all(ch in "0123456789abcdef" for ch in res.digest)
    assert payload["digest"] == res.digest
    raw = json.dumps(payload, allow_nan=False)
    assert isinstance(raw, str)
    canon = canonical_dumps(payload)
    assert canonical_loads(canon) == payload

    def _check_no_neg_zero(obj: Any) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj)
            if obj == 0.0:
                assert math.copysign(1.0, obj) == 1.0
        elif isinstance(obj, list):
            for item in obj:
                _check_no_neg_zero(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                _check_no_neg_zero(v)

    _check_no_neg_zero(payload)
    return payload


def _brute_force_ledoit_wolf(x: np.ndarray, *, centered: bool) -> tuple[np.ndarray, float, float]:
    """Direct O(n p^2) Ledoit-Wolf (2004) reference without fast identities."""
    xc = x if centered else (x - np.mean(x, axis=0, keepdims=True))
    n, p = xc.shape
    s = (xc.T @ xc) / float(n)
    mu = float(np.trace(s)) / float(p)
    d2 = float(np.sum((s - mu * np.eye(p)) ** 2)) / float(p)
    if d2 <= 1e-30 * mu * mu:
        return mu * np.eye(p), 1.0, mu
    b2_sum = 0.0
    for i in range(n):
        outer_i = np.outer(xc[i], xc[i])
        b2_sum += float(np.sum((outer_i - s) ** 2))
    b2_bar = b2_sum / float(n * n * p)
    alpha = min(1.0, b2_bar / d2)
    sigma = (1.0 - alpha) * s + alpha * mu * np.eye(p)
    return sigma, alpha, mu


# ----------------------------------------- 1. Ledoit-Wolf Covariance & RLDA Integration


def test_ledoit_wolf_exact_formula_condition_contraction_and_mp_floors() -> None:
    rng = np.random.default_rng(2004)

    # 1. Well-conditioned & ill-conditioned n > p regimes (centered=False and centered=True)
    for n, p in ((80, 8), (40, 15), (25, 20)):
        a_mat = rng.normal(size=(p, p))
        cov_true = a_mat @ a_mat.T + 0.05 * np.eye(p)
        chol = np.linalg.cholesky(cov_true)
        x = rng.normal(size=(n, p)) @ chol.T + np.linspace(-3.0, 5.0, p)

        for centered in (False, True):
            x_in = x - np.mean(x, axis=0, keepdims=True) if centered else x
            res = ledoit_wolf_covariance(x_in, centered=centered)
            assert isinstance(res, LedoitWolfResult)
            ref_cov, ref_alpha, ref_mu = _brute_force_ledoit_wolf(x_in, centered=centered)

            assert res.shrinkage == pytest.approx(ref_alpha, rel=1e-12, abs=1e-14)
            assert res.target_scale == pytest.approx(ref_mu, rel=1e-12, abs=1e-14)
            np.testing.assert_allclose(res.covariance, ref_cov, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(res.covariance, res.covariance.T, atol=0.0)

            # Exact condition contraction theorem: kappa_LW <= kappa_S
            assert res.rank_wall_hit is False
            assert res.sample_condition_number is not None
            assert res.shrunk_condition_number is not None
            assert res.condition_contraction_ratio is not None
            assert res.shrunk_condition_number <= res.sample_condition_number + 1e-12
            assert 0.0 < res.condition_contraction_ratio <= 1.0

            # Exact Marchenko-Pastur floors for gamma = p / n < 1
            gamma = p / float(n)
            assert res.aspect_ratio_gamma == pytest.approx(gamma, rel=1e-14)
            sg = math.sqrt(gamma)
            assert res.marchenko_pastur_cond_floor == pytest.approx(
                ((1.0 + sg) ** 2) / ((1.0 - sg) ** 2), rel=1e-13
            )
            assert res.marchenko_pastur_lower_floor == pytest.approx(
                1.0 / ((1.0 - sg) ** 2), rel=1e-13
            )
            assert 1.0 <= res.effective_rank <= float(p) + 1e-12
            assert res.min_eigenvalue <= res.target_scale + 1e-12 <= res.max_eigenvalue + 2e-12
            _assert_valid_report_json(res)

    # 2. High-dimensional rank-wall (n < p and n == p) + Gram branch (p > 256, n <= 2048)
    x_hd = rng.normal(size=(18, 270))
    res_hd = ledoit_wolf_covariance(x_hd, centered=False)
    ref_cov_hd, ref_alpha_hd, ref_mu_hd = _brute_force_ledoit_wolf(x_hd, centered=False)
    assert res_hd.rank_wall_hit is True
    assert res_hd.sample_condition_number is None
    assert res_hd.condition_contraction_ratio is None
    assert res_hd.marchenko_pastur_cond_floor is None
    assert res_hd.marchenko_pastur_lower_floor is None
    assert res_hd.shrunk_condition_number is not None
    assert math.isfinite(res_hd.shrunk_condition_number)
    assert res_hd.shrinkage == pytest.approx(ref_alpha_hd, rel=1e-11, abs=1e-12)
    assert res_hd.target_scale == pytest.approx(ref_mu_hd, rel=1e-12)
    np.testing.assert_allclose(res_hd.covariance, ref_cov_hd, rtol=1e-11, atol=1e-12)
    _assert_valid_report_json(res_hd)

    # 3. Cancellation trap: identical outer products x_i = +/- v -> b2_bar == 0, alpha* == 0
    v = np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float64)
    x_rank1 = np.vstack([v, -v, v, -v, v, -v])
    res_r1 = ledoit_wolf_covariance(x_rank1, centered=True)
    assert res_r1.shrinkage == pytest.approx(0.0, abs=1e-15)
    assert res_r1.rank_wall_hit is True
    assert res_r1.shrunk_condition_number is None
    _assert_valid_report_json(res_r1)


def test_ledoit_wolf_constants_near_constants_and_extreme_scales() -> None:
    rng = np.random.default_rng(200402)

    # Non-dyadic constant 0.1 and 1-ULP near-constant 0.1 + 1e-17 * noise
    for x_const in (
        np.full((12, 4), 0.1, dtype=np.float64),
        0.1 + 1e-17 * rng.normal(size=(12, 4)),
    ):
        res_c = ledoit_wolf_covariance(x_const, centered=False)
        assert res_c.target_scale == 0.0
        assert res_c.shrinkage == 1.0
        assert res_c.shrunk_condition_number is None
        assert res_c.sample_condition_number is None
        assert res_c.rank_wall_hit is True
        np.testing.assert_array_equal(res_c.covariance, np.zeros((4, 4), dtype=np.float64))
        _assert_valid_report_json(res_c)

    # Offset-heavy 1e8 + 1e-4 * Z recovers exact shrinkage & spectrum
    z = rng.normal(size=(50, 6))
    ref_z = ledoit_wolf_covariance(z, centered=False)
    res_off = ledoit_wolf_covariance(1e8 + 1e-4 * z, centered=False)
    assert res_off.shrinkage == pytest.approx(ref_z.shrinkage, rel=1e-4)
    assert res_off.shrunk_condition_number == pytest.approx(ref_z.shrunk_condition_number, rel=1e-4)

    # Extreme scales: 1e-140, 1e140 (exact covariance + scale-invariant shrinkage),
    # 1e-200 (exact shrinkage, zero warnings), 1e200 (genuine fb.overflow, zero warnings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sc in (1e-140, 1e140):
            res_s = ledoit_wolf_covariance(z * sc, centered=False)
            assert res_s.shrinkage == pytest.approx(ref_z.shrinkage, rel=1e-12)
            assert res_s.shrunk_condition_number == pytest.approx(
                ref_z.shrunk_condition_number, rel=1e-12
            )
            assert res_s.condition_contraction_ratio == pytest.approx(
                ref_z.condition_contraction_ratio, rel=1e-12
            )
            assert res_s.target_scale == pytest.approx(ref_z.target_scale * (sc * sc), rel=1e-12)
            _assert_valid_report_json(res_s)

        res_tiny = ledoit_wolf_covariance(z * 1e-200, centered=False)
        assert res_tiny.shrinkage == pytest.approx(ref_z.shrinkage, rel=1e-12)
        assert res_tiny.target_scale == 0.0
        _assert_valid_report_json(res_tiny)

        with pytest.raises(FeedbackError) as exc_ovf:
            ledoit_wolf_covariance(z * 1e200, centered=False)
        assert exc_ovf.value.code == "fb.overflow"
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Invalid inputs
    with pytest.raises(FeedbackError):
        ledoit_wolf_covariance(np.ones((1, 4)))  # n < 2
    with pytest.raises(FeedbackError):
        ledoit_wolf_covariance(z, centered=1)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        ledoit_wolf_covariance(np.array([[1.0, math.nan], [0.0, 1.0]]))


def test_rlda_fit_ledoit_wolf_wiring_and_rank_wall() -> None:
    rng = np.random.default_rng(198904)
    d = 8
    a_cov = rng.normal(size=(d, d))
    chol = np.linalg.cholesky(a_cov @ a_cov.T + 0.1 * np.eye(d))
    x = np.vstack(
        [
            rng.normal(size=(30, d)) @ chol.T
            + np.array([2.0, -1.0, 0.5, 0.0, 1.0, -0.5, 0.5, 0.0]),
            rng.normal(size=(25, d)) @ chol.T
            + np.array([-1.5, 1.2, -0.5, 1.0, -1.0, 0.5, -0.5, 0.5]),
            rng.normal(size=(20, d)) @ chol.T
            + np.array([0.0, -1.0, 2.0, -1.5, 0.5, 1.5, 0.0, -1.0]),
        ]
    )
    y = np.array([0] * 30 + [1] * 25 + [2] * 20, dtype=np.int64)

    # Exact within-class residuals match ledoit_wolf_covariance(centered=True).shrinkage
    resid = np.vstack([x[y == c] - np.mean(x[y == c], axis=0, keepdims=True) for c in range(3)])
    expected_alpha = ledoit_wolf_covariance(resid, centered=True).shrinkage

    res_lw = rlda_fit(x, y, lambdas=[0.05], shrink_gamma="ledoit_wolf", auto_loo=False)
    assert isinstance(res_lw, RLDAFitResult)
    assert res_lw.best_shrink_gamma == pytest.approx(expected_alpha, rel=1e-12, abs=1e-14)

    # Exact equivalence with rlda_from_sufficient_stats(..., shrink_gamma=expected_alpha)
    class_sums = np.vstack([x[y == c].sum(axis=0) for c in range(3)])
    class_counts = np.array([30, 25, 20], dtype=np.int64)
    res_stats = rlda_from_sufficient_stats(
        x.T @ x, class_sums, class_counts, lam=0.05, shrink_gamma=expected_alpha
    )
    np.testing.assert_allclose(
        res_lw.weights.numpy(), res_stats.weights.numpy(), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(res_lw.bias.numpy(), res_stats.bias.numpy(), rtol=1e-10, atol=1e-11)

    # High-dimensional n < p rank-wall succeeds with lam=0.0 under shrink_gamma="ledoit_wolf"
    x_hd = np.vstack([rng.normal(size=(10, 40)) + 0.8, rng.normal(size=(10, 40)) - 0.8])
    y_hd = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    res_hd = rlda_fit(x_hd, y_hd, lambdas=[0.0], shrink_gamma="ledoit_wolf", auto_loo=False)
    assert 0.0 < res_hd.best_shrink_gamma <= 1.0
    assert res_hd.train_accuracy is not None
    assert res_hd.train_accuracy > 0.90
    assert json.dumps(res_hd.to_json(), allow_nan=False)

    # Scale invariance across 1e-100 and 1e160 with zero RuntimeWarnings
    res_base = rlda_fit(x, y, shrink_gamma="ledoit_wolf", auto_loo=True)
    for sc in (1e-100, 1e160):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_s = rlda_fit(x * sc, y, shrink_gamma="ledoit_wolf", auto_loo=True)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert res_s.best_shrink_gamma == pytest.approx(res_base.best_shrink_gamma, rel=1e-12)
        assert res_s.train_nll == pytest.approx(res_base.train_nll, rel=1e-10)
        assert res_s.loo_nll == pytest.approx(res_base.loo_nll, rel=1e-10)

    # Invalid string raises FeedbackError
    with pytest.raises(FeedbackError):
        rlda_fit(x, y, shrink_gamma="not_a_method")  # type: ignore[arg-type]


def test_ledoit_wolf_near_dbl_max_and_scale_invariant_tiny_diagnostics() -> None:
    rng = np.random.default_rng(200403)
    z = rng.normal(size=(60, 4))
    zc = z - np.mean(z, axis=0, keepdims=True)
    max_eig = float(np.max(np.linalg.eigvalsh((zc.T @ zc) / float(zc.shape[0]))))
    # Scale so covariance entries lie in (DBL_MAX / 2, DBL_MAX) without overflowing
    x_near_max = (zc / math.sqrt(max_eig)) * 0.78 * 1.5e154

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for centered in (True, False):
            res_hi = ledoit_wolf_covariance(x_near_max, centered=centered)
            assert bool(np.all(np.isfinite(res_hi.covariance)))
            assert float(np.max(res_hi.covariance)) > 9.0e307
            np.testing.assert_array_equal(res_hi.covariance, res_hi.covariance.T)
            _assert_valid_report_json(res_hi)

        ref_z = ledoit_wolf_covariance(z, centered=False)
        res_tiny = ledoit_wolf_covariance(z * 1e-200, centered=False)
        assert res_tiny.target_scale == 0.0
        assert res_tiny.shrinkage == pytest.approx(ref_z.shrinkage, rel=1e-12)
        assert res_tiny.sample_condition_number == pytest.approx(
            ref_z.sample_condition_number, rel=1e-12
        )
        assert res_tiny.shrunk_condition_number == pytest.approx(
            ref_z.shrunk_condition_number, rel=1e-12
        )
        assert res_tiny.condition_contraction_ratio == pytest.approx(
            ref_z.condition_contraction_ratio, rel=1e-12
        )
        assert res_tiny.effective_rank == pytest.approx(ref_z.effective_rank, rel=1e-12)
        _assert_valid_report_json(res_tiny)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_rlda_ledoit_wolf_huge_between_class_separation_no_suppression() -> None:
    rng = np.random.default_rng(198905)
    n, d = 60, 5
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    z = rng.normal(size=(n, d))
    x_aug = np.hstack([np.where(y == 0, -1e16, 1e16)[:, None], z])
    resids = np.vstack(
        [x_aug[y == c] - np.mean(x_aug[y == c], axis=0, keepdims=True) for c in (0, 1)]
    )
    expected_alpha = ledoit_wolf_covariance(resids, centered=True).shrinkage

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_no_loo = rlda_fit(x_aug, y, shrink_gamma="ledoit_wolf", auto_loo=False)
        res_loo = rlda_fit(x_aug, y, shrink_gamma="ledoit_wolf", auto_loo=True)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert abs(res_no_loo.best_shrink_gamma - expected_alpha) < 1e-12
    assert abs(res_loo.best_shrink_gamma - expected_alpha) < 1e-12


# ----------------------------------------- 2. James-Stein Empirical-Bayes Shrinkage


def test_james_stein_dominance_sure_and_hierarchical_smoothing() -> None:
    rng = np.random.default_rng(1961)

    # 1. Exact analytical formulas for known prior_mean (d >= 3) & Lindley grand mean (d >= 4)
    theta_hat = np.array([1.2, -0.8, 0.5, 2.1, -1.4, 0.3], dtype=np.float64)
    sigma2 = 0.5
    res_known = james_stein_shrink(theta_hat, variance=sigma2, prior_mean=0.0, positive_part=True)
    assert isinstance(res_known, JamesSteinResult)
    s_ref = float(np.sum(theta_hat**2) / sigma2)
    c_ref = max(0.0, 1.0 - (6 - 2) / s_ref)
    assert res_known.dominance_applicable is True
    assert res_known.positive_part_clipped is False
    assert res_known.shrinkage_factor == pytest.approx(c_ref, rel=1e-13)
    np.testing.assert_allclose(res_known.shrunk_estimates, c_ref * theta_hat, rtol=1e-13)
    assert res_known.mle_risk == 6.0
    assert res_known.sure_risk == pytest.approx(6.0 - 16.0 / s_ref, rel=1e-13)
    assert res_known.sure_risk < res_known.mle_risk
    assert res_known.risk_reduction_fraction == pytest.approx(
        (6.0 - res_known.sure_risk) / 6.0, rel=1e-13
    )
    _assert_valid_report_json(res_known)

    # Positive-part clipping when S < df
    tiny_hat = np.array([0.1, -0.1, 0.05, -0.05, 0.02], dtype=np.float64)
    res_clip = james_stein_shrink(tiny_hat, variance=1.0, prior_mean=0.0, positive_part=True)
    res_raw = james_stein_shrink(tiny_hat, variance=1.0, prior_mean=0.0, positive_part=False)
    assert res_clip.positive_part_clipped is True
    assert res_clip.shrinkage_factor == 0.0
    np.testing.assert_array_equal(res_clip.shrunk_estimates, np.zeros(5))
    assert res_raw.positive_part_clipped is False
    assert res_raw.shrinkage_factor < 0.0
    _assert_valid_report_json(res_clip)
    _assert_valid_report_json(res_raw)

    # Non-applicable low-dimension thresholds: d=2 with prior_mean, d=3 without prior_mean
    res_d2 = james_stein_shrink([1.0, 2.0], variance=1.0, prior_mean=0.0)
    assert res_d2.dominance_applicable is False
    assert res_d2.shrinkage_factor == 1.0
    np.testing.assert_array_equal(res_d2.shrunk_estimates, np.array([1.0, 2.0]))

    res_d3 = james_stein_shrink([1.0, 2.0, 3.0], variance=1.0, prior_mean=None)
    assert res_d3.dominance_applicable is False
    assert res_d3.shrinkage_factor == 1.0
    np.testing.assert_array_equal(res_d3.shrunk_estimates, np.array([1.0, 2.0, 3.0]))

    # 2. Monte Carlo Stein Dominance Theorem + exact SURE unbiasedness for d=8
    d_mc = 8
    theta_true = rng.normal(scale=0.6, size=d_mc)
    n_trials = 3000
    draws = rng.normal(size=(n_trials, d_mc)) + theta_true
    mle_errs = []
    js_raw_errs = []
    js_pos_errs = []
    sure_vals = []
    for i in range(n_trials):
        r_pos = james_stein_shrink(draws[i], variance=1.0, prior_mean=0.0, positive_part=True)
        r_raw = james_stein_shrink(draws[i], variance=1.0, prior_mean=0.0, positive_part=False)
        mle_errs.append(float(np.sum((draws[i] - theta_true) ** 2)))
        js_raw_errs.append(float(np.sum((r_raw.shrunk_estimates - theta_true) ** 2)))
        js_pos_errs.append(float(np.sum((r_pos.shrunk_estimates - theta_true) ** 2)))
        sure_vals.append(r_pos.sure_risk)
    assert np.mean(js_pos_errs) < np.mean(js_raw_errs) < np.mean(mle_errs)
    assert float(np.mean(sure_vals)) == pytest.approx(float(np.mean(js_pos_errs)), rel=0.05)

    # 3. Heteroscedastic per-coordinate variances + Lindley precision-weighted grand mean
    var_het = np.array([0.25, 1.0, 4.0, 0.5, 2.0, 1.5], dtype=np.float64)
    res_het = james_stein_shrink(theta_hat, variance=var_het, prior_mean=None)
    mu_pw = float(np.sum(theta_hat / var_het) / np.sum(1.0 / var_het))
    s_het = float(np.sum(((theta_hat - mu_pw) ** 2) / var_het))
    assert res_het.prior_mean_used[0] == pytest.approx(mu_pw, rel=1e-13)
    assert res_het.shrinkage_factor == pytest.approx(max(0.0, 1.0 - 3.0 / s_het), rel=1e-13)
    _assert_valid_report_json(res_het)

    # 4. Exact hierarchical empirical-Bayes smoothing m* = sigma^2 / tau^2
    counts = np.array([1.0, 5.0, 20.0, 100.0, 2.0, 10.0], dtype=np.float64)
    tau2 = 0.25
    sigma2_h = 2.0
    m_star_ref = sigma2_h / tau2  # 8.0
    prior_m = 0.5
    res_eb = james_stein_shrink(
        theta_hat,
        variance=sigma2_h,
        prior_mean=prior_m,
        group_counts=counts,
        between_group_variance=tau2,
    )
    assert res_eb.optimal_smoothing_m == pytest.approx(m_star_ref, rel=1e-13)
    assert res_eb.hierarchical_estimates is not None
    assert res_eb.hierarchical_posterior_variances is not None
    expected_eb = (counts * theta_hat + m_star_ref * prior_m) / (counts + m_star_ref)
    expected_pv = (sigma2_h * tau2) / (counts * tau2 + sigma2_h)
    np.testing.assert_allclose(res_eb.hierarchical_estimates, expected_eb, rtol=1e-13)
    np.testing.assert_allclose(res_eb.hierarchical_posterior_variances, expected_pv, rtol=1e-13)
    _assert_valid_report_json(res_eb)

    # Full pooling when tau2 == 0.0
    res_pool = james_stein_shrink(
        theta_hat,
        variance=sigma2_h,
        prior_mean=prior_m,
        group_counts=counts,
        between_group_variance=0.0,
    )
    assert res_pool.optimal_smoothing_m is None
    assert res_pool.hierarchical_estimates is not None
    assert res_pool.hierarchical_posterior_variances is not None
    np.testing.assert_array_equal(res_pool.hierarchical_estimates, np.full(6, prior_m))
    np.testing.assert_array_equal(res_pool.hierarchical_posterior_variances, np.zeros(6))
    _assert_valid_report_json(res_pool)


def test_james_stein_constants_extreme_scales_and_validation() -> None:
    rng = np.random.default_rng(196102)

    # Non-dyadic constant 0.1 & 1-ULP near-constant under Lindley grand mean
    for vec in (
        np.full(6, 0.1, dtype=np.float64),
        0.1 + 1e-17 * rng.normal(size=6),
    ):
        res_c = james_stein_shrink(vec, variance=1.0, prior_mean=None)
        assert res_c.positive_part_clipped is True
        assert res_c.shrinkage_factor == 0.0
        np.testing.assert_allclose(res_c.shrunk_estimates, np.full(6, 0.1), rtol=0.0, atol=1e-16)
        _assert_valid_report_json(res_c)

    # Extreme scales 1e-200 and 1e200 with zero warnings
    base = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_big = james_stein_shrink(base * 1e200, variance=1.0, prior_mean=0.0)
        assert res_big.shrinkage_factor == pytest.approx(1.0, rel=1e-14)
        np.testing.assert_allclose(res_big.shrunk_estimates, base * 1e200, rtol=1e-14)
        _assert_valid_report_json(res_big)

        res_tiny = james_stein_shrink(base * 1e-140, variance=1e-280, prior_mean=0.0)
        res_ref = james_stein_shrink(base, variance=1.0, prior_mean=0.0)
        assert res_tiny.shrinkage_factor == pytest.approx(res_ref.shrinkage_factor, rel=1e-12)
        np.testing.assert_allclose(
            res_tiny.shrunk_estimates, res_ref.shrunk_estimates * 1e-140, rtol=1e-12
        )
        _assert_valid_report_json(res_tiny)

        res_u = james_stein_shrink(base * 1e-200, variance=1.0, prior_mean=0.0, positive_part=True)
        assert res_u.positive_part_clipped is True
        assert res_u.shrinkage_factor == 0.0
        _assert_valid_report_json(res_u)

        with pytest.raises(FeedbackError) as exc_ovf:
            james_stein_shrink(base * 1e-200, variance=1.0, prior_mean=0.0, positive_part=False)
        assert exc_ovf.value.code == "fb.overflow"
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Validation errors
    with pytest.raises(FeedbackError):
        james_stein_shrink(base, variance=0.0)
    with pytest.raises(FeedbackError):
        james_stein_shrink(base, variance=-1.0)
    with pytest.raises(FeedbackError):
        james_stein_shrink(base, variance=[1.0, 2.0])  # wrong len
    with pytest.raises(FeedbackError):
        james_stein_shrink(base, variance=1.0, group_counts=[1, 2, 3, 4, 5, 6])  # missing tau2
    with pytest.raises(FeedbackError):
        james_stein_shrink(base, variance=1.0, between_group_variance=1.0)  # missing counts
    with pytest.raises(FeedbackError):
        james_stein_shrink(
            base, variance=1.0, group_counts=[0, 1, 1, 1, 1, 1], between_group_variance=1.0
        )


def test_james_stein_near_dbl_max_convex_combination_and_multiscale() -> None:
    est_extreme = np.array([1e308, -1e308, 1e308, -1e308], dtype=np.float64)
    prior_extreme = np.array([-1e308, 1e308, -1e308, 1e308], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_ext = james_stein_shrink(
            est_extreme,
            variance=1e308,
            prior_mean=prior_extreme,
            group_counts=np.full(4, 10.0),
            between_group_variance=1e308,
        )
        assert res_ext.hierarchical_estimates is not None
        expected_hier = np.array([9.0 / 11.0, -9.0 / 11.0, 9.0 / 11.0, -9.0 / 11.0]) * 1e308
        np.testing.assert_allclose(res_ext.hierarchical_estimates, expected_hier, rtol=1e-14)
        _assert_valid_report_json(res_ext)

        # Non-trivial James-Stein factor strictly in (0, 1) near +/-1e154
        res_mid = james_stein_shrink(
            np.array([1e154, -1e154, 1e154, -1e154], dtype=np.float64),
            variance=1e308,
            prior_mean=np.array([-1e154, 1e154, -1e154, 1e154], dtype=np.float64),
        )
        assert 0.0 < res_mid.shrinkage_factor < 1.0
        np.testing.assert_allclose(
            res_mid.shrunk_estimates,
            np.array([0.75, -0.75, 0.75, -0.75], dtype=np.float64) * 1e154,
            rtol=1e-13,
        )
        _assert_valid_report_json(res_mid)

        # Multiscale coordinates do not underflow 1e-200 next to 1e200
        res_ms = james_stein_shrink(
            np.array([1e200, 1e-200, -1e200, 1e-200], dtype=np.float64),
            variance=np.array([1e200, 1e-200, 1e200, 1e-200], dtype=np.float64),
            prior_mean=np.array([0.0, 1e-200, 0.0, 1e-200], dtype=np.float64),
            group_counts=np.full(4, 10.0),
            between_group_variance=1.0,
        )
        assert res_ms.hierarchical_estimates is not None
        assert res_ms.hierarchical_estimates[1] == 1e-200
        assert res_ms.hierarchical_estimates[3] == 1e-200
        _assert_valid_report_json(res_ms)

        # Per-coordinate residual scaling prevents tiny active coordinates from underflowing
        # when huge coordinates match their prior_mean exactly
        res_per_coord = james_stein_shrink(
            np.array([1e200, 1e-149, -1e200, 1e-149], dtype=np.float64),
            variance=np.array([1.0, 1e-300, 1.0, 1e-300], dtype=np.float64),
            prior_mean=np.array([1e200, 0.0, -1e200, 0.0], dtype=np.float64),
            group_counts=np.full(4, 10.0),
            between_group_variance=1.0,
        )
        assert res_per_coord.shrinkage_factor == pytest.approx(0.99, rel=1e-14, abs=1e-15)
        np.testing.assert_allclose(
            res_per_coord.shrunk_estimates,
            np.array([1e200, 9.9e-150, -1e200, 9.9e-150], dtype=np.float64),
            rtol=1e-14,
        )
        assert res_per_coord.hierarchical_estimates is not None
        np.testing.assert_allclose(
            res_per_coord.hierarchical_estimates,
            np.array([1e200, 1e-149, -1e200, 1e-149], dtype=np.float64),
            rtol=1e-14,
        )
        _assert_valid_report_json(res_per_coord)

        res_wider = james_stein_shrink(
            np.array([1e300, 1e-150, -1e300, 1e-150], dtype=np.float64),
            variance=np.array([1.0, 1e-302, 1.0, 1e-302], dtype=np.float64),
            prior_mean=np.array([1e300, 0.0, -1e300, 0.0], dtype=np.float64),
            group_counts=np.full(4, 10.0),
            between_group_variance=1.0,
        )
        assert res_wider.shrinkage_factor == pytest.approx(0.99, rel=1e-14, abs=1e-15)
        np.testing.assert_allclose(
            res_wider.shrunk_estimates,
            np.array([1e300, 9.9e-151, -1e300, 9.9e-151], dtype=np.float64),
            rtol=1e-14,
        )
        _assert_valid_report_json(res_wider)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_james_stein_lindley_grand_mean_permutation_invariance() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # Huge low-precision outlier must not corrupt O(1) high-precision coordinates
        # under any coordinate permutation
        est_base = [1e17, 1.0, 2.0, 3.0]
        var_base = [1e34, 1.0, 1.0, 1.0]
        r_head = james_stein_shrink(est_base, variance=var_base)
        r_tail = james_stein_shrink([1.0, 2.0, 3.0, 1e17], variance=[1.0, 1.0, 1.0, 1e34])
        assert r_head.prior_mean_used[0] == pytest.approx(2.0, rel=1e-15, abs=1e-15)
        assert r_tail.prior_mean_used[0] == r_head.prior_mean_used[0]
        assert r_head.shrinkage_factor == pytest.approx(2.0 / 3.0, rel=1e-15, abs=1e-15)
        assert r_tail.shrinkage_factor == r_head.shrinkage_factor
        np.testing.assert_array_equal(
            r_head.shrunk_estimates,
            np.array(
                [
                    r_tail.shrunk_estimates[3],
                    r_tail.shrunk_estimates[0],
                    r_tail.shrunk_estimates[1],
                    r_tail.shrunk_estimates[2],
                ],
                dtype=np.float64,
            ),
        )
        _assert_valid_report_json(r_head)
        _assert_valid_report_json(r_tail)

        for perm in itertools.permutations(range(4)):
            rp = james_stein_shrink(
                [est_base[i] for i in perm],
                variance=[var_base[i] for i in perm],
            )
            assert rp.prior_mean_used[0] == r_head.prior_mean_used[0]
            assert rp.shrinkage_factor == r_head.shrinkage_factor
            assert rp.sure_risk == r_head.sure_risk
            np.testing.assert_array_equal(rp.shrunk_estimates, r_head.shrunk_estimates[list(perm)])

        # Extreme precision ratio where min(var)/var_j underflows float64 while
        # (min(var)/var_j) * est_j remains O(active_est)
        est_ratio = [1e300, 1e-20, 2e-20, 3e-20]
        var_ratio = [1e300, 1e-20, 1e-20, 1e-20]
        r_ratio = james_stein_shrink(est_ratio, variance=var_ratio)
        assert r_ratio.prior_mean_used[0] == pytest.approx((7.0 / 3.0) * 1e-20, rel=1e-14)
        for perm in ((0, 1, 2, 3), (1, 2, 3, 0), (3, 0, 2, 1)):
            rp = james_stein_shrink(
                [est_ratio[i] for i in perm],
                variance=[var_ratio[i] for i in perm],
            )
            assert rp.prior_mean_used[0] == r_ratio.prior_mean_used[0]
            assert rp.shrinkage_factor == r_ratio.shrinkage_factor
        _assert_valid_report_json(r_ratio)

        # Canonical tie-breaking across equal-precision opposite-sign coordinates
        est_tie = [-1.0, 1.0, 2.0, 3.0]
        var_tie = [1.0, 1.0, 1.0, 1.0]
        r_tie = james_stein_shrink(est_tie, variance=var_tie)
        for perm in itertools.permutations(range(4)):
            rp = james_stein_shrink(
                [est_tie[i] for i in perm],
                variance=[var_tie[i] for i in perm],
            )
            assert rp.prior_mean_used[0] == r_tie.prior_mean_used[0]
            assert rp.shrinkage_factor == r_tie.shrinkage_factor
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


# ----------------------------------------- 3. Single-Cholesky Prior-Anchored Böhning MAP MM-IRLS


def _map_objective_direct(
    x: np.ndarray,
    y_idx: np.ndarray,
    theta: np.ndarray,
    b: np.ndarray,
    *,
    is_binary: bool,
    offset: np.ndarray,
    theta0: np.ndarray,
    s_nuis: np.ndarray | None,
    lam: float,
    gamma: float,
    w_norm: np.ndarray,
) -> float:
    if is_binary:
        eta = offset[:, 0] + x @ theta + b[0]
        y_bin = (y_idx == 1).astype(np.float64)
        losses = np.where(y_bin == 1.0, np.logaddexp(0.0, -eta), np.logaddexp(0.0, eta))
        nll = float(np.sum(w_norm * losses))
        diff = theta - theta0[:, 0]
        reg = 0.5 * lam * float(np.sum(diff * diff))
        nuis = 0.5 * gamma * float(theta @ (s_nuis @ theta)) if s_nuis is not None else 0.0
        return nll + reg + nuis
    z = offset + x @ theta + b[None, :]
    z_s = z - np.max(z, axis=1, keepdims=True)
    log_p = z_s - np.log(np.sum(np.exp(z_s), axis=1, keepdims=True))
    nll = float(np.sum(w_norm * (-log_p[np.arange(x.shape[0]), y_idx])))
    diff = theta - theta0
    reg = 0.5 * lam * float(np.sum(diff * diff))
    nuis = 0.5 * gamma * float(np.sum(theta * (s_nuis @ theta))) if s_nuis is not None else 0.0
    return nll + reg + nuis


def test_prior_anchored_map_single_cholesky_monotone_and_exact_fd_kkt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(199201)
    n, p = 140, 5
    x = rng.normal(size=(n, p))
    a_n = rng.normal(size=(p, p))
    s_nuis = (a_n @ a_n.T) / float(p)
    sw = rng.uniform(0.5, 2.5, size=n)
    w_norm = sw / np.sum(sw)

    # Spy on np.linalg.cholesky to verify STRICTLY 1 factorization per call
    chol_calls = 0
    orig_cholesky = np.linalg.cholesky

    def _counting_cholesky(a: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal chol_calls
        chol_calls += 1
        return orig_cholesky(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "cholesky", _counting_cholesky)

    # --- Binary (K = 2) with prior_logits, prior_weights, nuisance_cov, sample_weights ---
    w_gen = rng.normal(scale=1.2, size=p)
    z_prior_bin = rng.normal(scale=0.6, size=n)
    y_bin = (z_prior_bin + x @ w_gen + 0.3 + 0.5 * rng.normal(size=n) > 0.0).astype(np.int64)
    y_labels_bin = np.where(y_bin == 1, 10, -5)  # non-contiguous labels
    pw_bin = rng.normal(scale=0.4, size=p)

    for fit_intercept in (True, False):
        chol_calls = 0
        res = prior_anchored_map_fit(
            x,
            y_labels_bin,
            prior_logits=z_prior_bin,
            prior_weights=pw_bin,
            nuisance_cov=s_nuis,
            lam=0.8,
            gamma_nuisance=0.6,
            alpha_prior=0.75,
            sample_weights=sw,
            fit_intercept=fit_intercept,
            max_iter=200,
            tol=1e-9,
        )
        assert isinstance(res, PriorAnchoredMAPResult)
        assert chol_calls == 1
        assert res.n_cholesky_factorizations == 1
        assert res.converged is True
        assert res.monotone_objective_verified is True
        assert res.final_objective <= res.initial_objective
        assert res.gradient_norm <= 1e-9
        assert res.weights.shape == (p,)
        assert res.intercept.shape == (1,)
        np.testing.assert_array_equal(res.classes, np.array([-5, 10], dtype=np.int64))

        # Finite-difference zero-gradient check at MAP optimum
        eps_fd = 1e-6
        off_b = (0.75 * z_prior_bin)[:, None]
        g_fd = np.zeros(p + (1 if fit_intercept else 0), dtype=np.float64)
        for j in range(p):
            dp = np.zeros(p)
            dp[j] = eps_fd
            jp = _map_objective_direct(
                x,
                y_bin,
                res.weights + dp,
                res.intercept,
                is_binary=True,
                offset=off_b,
                theta0=pw_bin[:, None],
                s_nuis=s_nuis,
                lam=0.8,
                gamma=0.6,
                w_norm=w_norm,
            )
            jm = _map_objective_direct(
                x,
                y_bin,
                res.weights - dp,
                res.intercept,
                is_binary=True,
                offset=off_b,
                theta0=pw_bin[:, None],
                s_nuis=s_nuis,
                lam=0.8,
                gamma=0.6,
                w_norm=w_norm,
            )
            g_fd[j] = (jp - jm) / (2.0 * eps_fd)
        if fit_intercept:
            jp = _map_objective_direct(
                x,
                y_bin,
                res.weights,
                res.intercept + eps_fd,
                is_binary=True,
                offset=off_b,
                theta0=pw_bin[:, None],
                s_nuis=s_nuis,
                lam=0.8,
                gamma=0.6,
                w_norm=w_norm,
            )
            jm = _map_objective_direct(
                x,
                y_bin,
                res.weights,
                res.intercept - eps_fd,
                is_binary=True,
                offset=off_b,
                theta0=pw_bin[:, None],
                s_nuis=s_nuis,
                lam=0.8,
                gamma=0.6,
                w_norm=w_norm,
            )
            g_fd[p] = (jp - jm) / (2.0 * eps_fd)
        assert float(np.linalg.norm(g_fd)) < 1e-6

        # Predict methods
        logits_pred = res.predict_logits(x, prior_logits=z_prior_bin)
        proba_pred = res.predict_proba(x, prior_logits=z_prior_bin)
        assert logits_pred.shape == (n,)
        assert proba_pred.shape == (n, 2)
        np.testing.assert_allclose(proba_pred.sum(axis=1), np.ones(n), rtol=1e-13)
        np.testing.assert_allclose(
            logits_pred, 0.75 * z_prior_bin + x @ res.weights + res.intercept[0], rtol=1e-12
        )
        _assert_valid_report_json(res)

    # --- Multiclass (K = 3) with NON-ZERO row-sum prior_weights + nuisance_cov ---
    k_cls = 3
    w_gen_m = rng.normal(scale=1.0, size=(p, k_cls))
    z_prior_m = rng.normal(scale=0.5, size=(n, k_cls))
    y_m = np.argmax(z_prior_m + x @ w_gen_m + 0.4 * rng.normal(size=(n, k_cls)), axis=1)
    # Deliberately nonzero row sums on prior_weights to test exact unprojected MAP gradient!
    pw_m = rng.normal(scale=0.5, size=(p, k_cls)) + 1.25

    chol_calls = 0
    res_m = prior_anchored_map_fit(
        x,
        y_m,
        prior_logits=z_prior_m,
        prior_weights=pw_m,
        nuisance_cov=s_nuis,
        lam=0.5,
        gamma_nuisance=0.4,
        alpha_prior=1.0,
        sample_weights=sw,
        fit_intercept=True,
        max_iter=200,
        tol=1e-9,
    )
    assert chol_calls == 1
    assert res_m.n_cholesky_factorizations == 1
    assert res_m.converged is True
    assert res_m.monotone_objective_verified is True
    assert res_m.gradient_norm <= 1e-9
    assert res_m.weights.shape == (p, k_cls)
    assert res_m.intercept.shape == (k_cls,)

    eps_fd = 1e-6
    g_fd_w = np.zeros((p, k_cls), dtype=np.float64)
    for j in range(p):
        for c in range(k_cls):
            dw = np.zeros((p, k_cls))
            dw[j, c] = eps_fd
            jp = _map_objective_direct(
                x,
                y_m,
                res_m.weights + dw,
                res_m.intercept,
                is_binary=False,
                offset=z_prior_m,
                theta0=pw_m,
                s_nuis=s_nuis,
                lam=0.5,
                gamma=0.4,
                w_norm=w_norm,
            )
            jm = _map_objective_direct(
                x,
                y_m,
                res_m.weights - dw,
                res_m.intercept,
                is_binary=False,
                offset=z_prior_m,
                theta0=pw_m,
                s_nuis=s_nuis,
                lam=0.5,
                gamma=0.4,
                w_norm=w_norm,
            )
            g_fd_w[j, c] = (jp - jm) / (2.0 * eps_fd)
    assert float(np.linalg.norm(g_fd_w, "fro")) < 1e-6

    proba_m = res_m.predict_proba(x, prior_logits=z_prior_m)
    assert proba_m.shape == (n, k_cls)
    np.testing.assert_allclose(proba_m.sum(axis=1), np.ones(n), rtol=1e-13)
    _assert_valid_report_json(res_m)

    # Monotonicity in gamma_nuisance and lam
    r_g0 = prior_anchored_map_fit(x, y_bin, nuisance_cov=s_nuis, lam=0.5, gamma_nuisance=0.0)
    r_g10 = prior_anchored_map_fit(x, y_bin, nuisance_cov=s_nuis, lam=0.5, gamma_nuisance=10.0)
    assert r_g10.nuisance_penalty_value < r_g0.nuisance_penalty_value
    assert r_g10.effective_dof < r_g0.effective_dof

    r_l01 = prior_anchored_map_fit(x, y_bin, prior_weights=pw_bin, lam=0.1)
    r_l50 = prior_anchored_map_fit(x, y_bin, prior_weights=pw_bin, lam=50.0)
    assert r_l50.weight_shift_fro < r_l01.weight_shift_fro


def test_prior_anchored_map_edge_cases_extreme_scales_and_validation() -> None:
    rng = np.random.default_rng(199202)
    n, p = 60, 4
    x = rng.normal(size=(n, p))
    y = (x @ np.array([1.0, -0.5, 0.25, -0.75]) + 0.2 * rng.normal(size=n) > 0.0).astype(np.int64)

    # Constant non-dyadic 0.1 & 1-ULP near-constant features
    for x_const in (np.full((n, p), 0.1), 0.1 + 1e-17 * rng.normal(size=(n, p))):
        res_c = prior_anchored_map_fit(x_const, y, lam=1.0, fit_intercept=True)
        assert res_c.converged is True
        np.testing.assert_allclose(res_c.weights, np.zeros(p), atol=1e-12)
        _assert_valid_report_json(res_c)

    # Extreme scales 1e-200 (MUST NOT silently return all-zero weights!) and 1e200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fi in (True, False):
            res_tiny = prior_anchored_map_fit(x * 1e-200, y, lam=1.0, fit_intercept=fi)
            assert res_tiny.converged is True
            assert float(np.max(np.abs(res_tiny.weights))) > 0.0
            assert res_tiny.weight_shift_fro > 0.0
            assert bool(np.all(np.isfinite(res_tiny.weights)))
            _assert_valid_report_json(res_tiny)

        res_big = prior_anchored_map_fit(x * 1e200, y, lam=1.0, fit_intercept=True, max_iter=50)
        assert res_big.monotone_objective_verified is True
        assert float(np.max(np.abs(res_big.weights))) > 0.0
        assert res_big.weight_shift_fro > 0.0
        assert bool(np.all(np.isfinite(res_big.weights)))
        _assert_valid_report_json(res_big)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Validation: asymmetric & indefinite nuisance_cov, singular lam=0
    asym_cov = np.eye(p)
    asym_cov[0, 1] = 0.5
    with pytest.raises(FeedbackError):
        prior_anchored_map_fit(x, y, nuisance_cov=asym_cov, gamma_nuisance=1.0)

    indef_cov = np.diag([1.0, 1.0, -0.5, 1.0])
    with pytest.raises(FeedbackError):
        prior_anchored_map_fit(x, y, nuisance_cov=indef_cov, gamma_nuisance=1.0)

    with pytest.raises(FeedbackError) as exc_sing:
        prior_anchored_map_fit(np.zeros((n, p)), y, lam=0.0, fit_intercept=True)
    assert exc_sing.value.code == "fb.singular"


def test_prior_anchored_map_intercept_init_extreme_convergence_and_warning_free_overflow() -> None:
    rng = np.random.default_rng(199203)
    z4 = rng.normal(size=(60, 4))
    y_sep = (z4[:, 0] > 0.0).astype(np.int64)
    y_bal = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    y_unbal = np.array([0] * 10 + [1] * 50, dtype=np.int64)
    x_const16 = np.hstack([np.full((60, 1), 1e16, dtype=np.float64), z4])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Huge constant column with and without nonzero prior_weights
        ref_no_pw = prior_anchored_map_fit(z4, y_sep, lam=1.0, fit_intercept=True)
        res_c16 = prior_anchored_map_fit(x_const16, y_sep, lam=1.0, fit_intercept=True)
        assert res_c16.converged is True
        assert res_c16.n_iterations < 50
        assert res_c16.final_objective == pytest.approx(ref_no_pw.final_objective, rel=1e-11)
        np.testing.assert_allclose(res_c16.weights[0], 0.0, atol=1e-14)
        np.testing.assert_allclose(res_c16.weights[1:], ref_no_pw.weights, rtol=1e-7, atol=1e-8)

        pw = np.array([1.0, 0.2, -0.3, 0.1, 0.0], dtype=np.float64)
        ref_pw = prior_anchored_map_fit(
            z4, y_sep, prior_weights=pw[1:], lam=1.0, fit_intercept=True
        )
        res_c16_pw = prior_anchored_map_fit(
            x_const16, y_sep, prior_weights=pw, lam=1.0, fit_intercept=True
        )
        assert res_c16_pw.converged is True
        assert res_c16_pw.n_iterations < 50
        assert res_c16_pw.final_objective == pytest.approx(ref_pw.final_objective, rel=1e-11)
        np.testing.assert_allclose(res_c16_pw.weights[0], 1.0, rtol=1e-12)
        np.testing.assert_allclose(res_c16_pw.weights[1:], ref_pw.weights, rtol=1e-7, atol=1e-8)
        _assert_valid_report_json(res_c16_pw)

        # 2. Tiny features with balanced and unbalanced labels and intercept enabled
        for y_tiny in (y_bal, y_unbal):
            res_tiny = prior_anchored_map_fit(z4 * 1e-100, y_tiny, lam=1.0, fit_intercept=True)
            assert res_tiny.converged is True
            assert res_tiny.n_iterations < 20
            assert float(np.max(np.abs(res_tiny.weights))) > 0.0
            _assert_valid_report_json(res_tiny)

        # 3. Saturated prior_logits (+/-500) on O(1) features converges immediately
        res_sat = prior_anchored_map_fit(
            z4, y_sep, prior_logits=np.where(y_sep == 1, 500.0, -500.0), lam=1.0
        )
        assert res_sat.converged is True
        assert res_sat.n_iterations == 0
        _assert_valid_report_json(res_sat)

        # 4. Huge features (1e100) and multiscale features ([1e16*z0, Z4]) converge cleanly
        res_huge = prior_anchored_map_fit(z4 * 1e100, y_sep, lam=1.0, tol=1e-10)
        assert res_huge.converged is True
        _assert_valid_report_json(res_huge)

        x_ms = np.hstack([1e16 * z4[:, :1], z4])
        res_ms = prior_anchored_map_fit(x_ms, y_sep, lam=1.0, tol=1e-10)
        assert res_ms.converged is True
        _assert_valid_report_json(res_ms)

        res_mp_huge = matched_pair_conditional_logit_fit(
            z4[:30] * 1e100, z4[30:] * 1e100, lam=1.0, tol=1e-10
        )
        assert res_mp_huge.converged is True
        assert res_mp_huge.n_iterations < 25
        _assert_valid_report_json(res_mp_huge)

        res_mp_ms = matched_pair_conditional_logit_fit(x_ms[:30], x_ms[30:], lam=1.0, tol=1e-10)
        assert res_mp_ms.converged is True
        _assert_valid_report_json(res_mp_ms)

        # 5. Warning-free predict_logits overflow on binary and multiclass extreme inputs
        with pytest.raises(FeedbackError) as exc_bin:
            ref_no_pw.predict_logits(
                np.sign(ref_no_pw.weights)[None, :] * 1e308,
                prior_logits=np.array([1.5e308], dtype=np.float64),
            )
        assert exc_bin.value.code == "fb.overflow"

        y3 = np.argmax(z4[:, :3], axis=1).astype(np.int64)
        res_multi = prior_anchored_map_fit(z4, y3, lam=0.5, fit_intercept=True)
        with pytest.raises(FeedbackError) as exc_mul:
            res_multi.predict_logits(
                np.sign(res_multi.weights[:, 0])[None, :] * 1e308,
                prior_logits=np.full((1, 3), 1.7e308, dtype=np.float64),
            )
        assert exc_mul.value.code == "fb.overflow"

        # 6. PSD covariance validation preserves extreme multiscale diagonal entries
        s_diag = np.diag([1e200, 1e-200])
        s_validated = _validate_psd_cov(s_diag, 2)
        assert s_validated[0, 0] == 1e200
        assert s_validated[1, 1] == 1e-200
        s_asym_ok = np.array([[1.2e308, 1e50], [1.0000001e50, 1e-200]], dtype=np.float64)
        s_asym_val = _validate_psd_cov(s_asym_ok, 2)
        assert s_asym_val[0, 0] == 1.2e308
        assert s_asym_val[1, 1] == 1e-200
        np.testing.assert_array_equal(s_asym_val, s_asym_val.T)

        # Strictly negative diagonals are always rejected even when tiny relative to max entry
        for s_neg_diag in (
            np.diag([1e200, -1e-200]),
            np.array([[1e200, 1e-200], [1e-200, -1e-200]], dtype=np.float64),
            np.diag([1e308, -1e-308]),
            np.diag([1.0, -1e-15]),
        ):
            with pytest.raises(FeedbackError) as exc_psd:
                _validate_psd_cov(s_neg_diag, 2)
            assert exc_psd.value.code == "fb.invalid"

        # 7. Mis-scaled prior_weights on mixed-scale features escape saturation via (0, 0)
        #    initialization and per-coordinate slope convergence checks
        pw_bad = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for sc in (1e10, 1e100, 1e300):
            x_bad = np.hstack([sc * z4[:, :1], z4[:, 1:]])
            for fi in (True, False):
                res_bad = prior_anchored_map_fit(
                    x_bad, y_sep, prior_weights=pw_bad, lam=1.0, tol=1e-8, fit_intercept=fi
                )
                assert res_bad.converged is True
                assert res_bad.monotone_objective_verified is True
                assert res_bad.final_objective == pytest.approx(0.5, abs=1e-4)
                assert res_bad.train_nll < 1e-4
                _assert_valid_report_json(res_bad)

        # Multiclass mis-scaled prior_weights also converge to the true global minimum
        pw_m3 = np.array(
            [[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        x_m3 = np.hstack([1e10 * z4[:, :1], z4[:, 1:]])
        res_m3_bad = prior_anchored_map_fit(x_m3, y3, prior_weights=pw_m3, lam=1.0, tol=1e-8)
        res_m3_tight = prior_anchored_map_fit(
            x_m3, y3, prior_weights=pw_m3, lam=1.0, tol=1e-12, max_iter=500
        )
        assert res_m3_bad.converged is True
        assert res_m3_bad.monotone_objective_verified is True
        assert res_m3_bad.final_objective == pytest.approx(res_m3_tight.final_objective, abs=1e-12)
        _assert_valid_report_json(res_m3_bad)

        # 8. Warning-free multiclass log-softmax on extreme finite logits:
        #    exact one-hot / tie probabilities in predict_proba, clean fb.overflow in fit
        p_ext = res_multi.predict_proba(
            np.zeros((2, 4), dtype=np.float64),
            prior_logits=np.array(
                [[1e308, -1e308, 0.0], [1e308, 1e308, -1e308]],
                dtype=np.float64,
            ),
        )
        np.testing.assert_allclose(
            p_ext,
            np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64),
            atol=1e-15,
        )

        pl_ext = np.zeros((60, 3), dtype=np.float64)
        pl_ext[0] = [1e308, -1e308, 0.0]
        y3_ovf = y3.copy()
        y3_ovf[0] = 1
        with pytest.raises(FeedbackError) as exc_ll:
            prior_anchored_map_fit(z4, y3_ovf, prior_logits=pl_ext, lam=1.0)
        assert exc_ll.value.code == "fb.overflow"
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_prior_anchored_map_coupled_multiclass_fisher_effective_dof() -> None:
    rng = np.random.default_rng(199204)
    n, p, k_cls = 120, 5, 3
    x = rng.normal(size=(n, p))
    y = rng.integers(0, k_cls, size=n, dtype=np.int64)

    # Unregularized K=3, p=5: exact (K-1)*(p+1) = 12.0 with intercept, (K-1)*p = 10.0 without
    res_lam0_i = prior_anchored_map_fit(x, y, lam=0.0, fit_intercept=True)
    res_lam0_ni = prior_anchored_map_fit(x, y, lam=0.0, fit_intercept=False)
    assert res_lam0_i.effective_dof == pytest.approx(12.0, abs=1e-12)
    assert res_lam0_ni.effective_dof == pytest.approx(10.0, abs=1e-12)
    _assert_valid_report_json(res_lam0_i)

    # Regularized K=3, p=5, lam=0.1 matches direct coupled (K*p)x(K*p) softmax Fisher trace
    res_lam01 = prior_anchored_map_fit(x, y, lam=0.1, fit_intercept=True)
    xc = x - np.mean(x, axis=0, keepdims=True)
    probs = res_lam01.predict_proba(x)
    f_ref = np.zeros((k_cls * p, k_cls * p), dtype=np.float64)
    for i in range(n):
        pi = probs[i]
        wi = np.diag(pi) - np.outer(pi, pi)
        f_ref += (1.0 / float(n)) * np.kron(wi, np.outer(xc[i], xc[i]))
    dof_ref = float(np.trace(np.linalg.pinv(f_ref + 0.1 * np.eye(k_cls * p)) @ f_ref)) + 2.0
    assert res_lam01.effective_dof == pytest.approx(dof_ref, rel=1e-10, abs=1e-11)
    assert res_lam01.effective_dof < 12.0

    # Coupled Fisher with nuisance covariance penalty (K=4, p=6)
    x4 = rng.normal(size=(100, 6))
    y4 = rng.integers(0, 4, size=100, dtype=np.int64)
    a_n = rng.normal(size=(6, 6))
    s_nuis = (a_n @ a_n.T) / 6.0
    res_nuis = prior_anchored_map_fit(
        x4, y4, nuisance_cov=s_nuis, lam=0.2, gamma_nuisance=0.3, fit_intercept=True
    )
    x4c = x4 - np.mean(x4, axis=0, keepdims=True)
    probs4 = res_nuis.predict_proba(x4)
    f4_ref = np.zeros((24, 24), dtype=np.float64)
    for i in range(100):
        pi = probs4[i]
        wi = np.diag(pi) - np.outer(pi, pi)
        f4_ref += 0.01 * np.kron(wi, np.outer(x4c[i], x4c[i]))
    reg4 = np.kron(np.eye(4), 0.2 * np.eye(6) + 0.3 * s_nuis)
    dof4_ref = float(np.trace(np.linalg.pinv(f4_ref + reg4) @ f4_ref)) + 3.0
    assert res_nuis.effective_dof == pytest.approx(dof4_ref, rel=1e-10, abs=1e-11)

    # Large K*p > 1024 rank-adjusted fallback stays clamped cleanly to (K-1)*(p+1)
    x_big = rng.normal(size=(70, 210))
    y_big = rng.integers(0, 5, size=70, dtype=np.int64)
    res_big = prior_anchored_map_fit(x_big, y_big, lam=1.0, fit_intercept=True, max_iter=40)
    assert 0.0 < res_big.effective_dof <= 4.0 * 211.0
    _assert_valid_report_json(res_big)


def test_prior_anchored_map_multiclass_orthogonal_row_mean_decomposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(199205)
    z4 = rng.normal(size=(60, 4))
    y3 = np.argmax(z4[:, :3], axis=1).astype(np.int64)

    chol_calls = 0
    orig_cholesky = np.linalg.cholesky

    def _counting_cholesky(a: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal chol_calls
        chol_calls += 1
        return orig_cholesky(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "cholesky", _counting_cholesky)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Mixed-scale column with non-zero-sum prior row [-1, 0, 0] across extreme scales
        pw_nzs = np.array(
            [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        pw_zs = pw_nzs - np.mean(pw_nzs, axis=1, keepdims=True)
        for sc in (1e4, 1e10, 1e100, 1e300):
            xs = np.hstack([sc * z4[:, :1], z4[:, 1:]])
            chol_calls = 0
            ref = prior_anchored_map_fit(xs, y3, prior_weights=pw_zs, lam=1.0, tol=1e-8)
            assert chol_calls == 1
            assert ref.converged is True
            chol_calls = 0
            res = prior_anchored_map_fit(xs, y3, prior_weights=pw_nzs, lam=1.0, tol=1e-8)
            assert chol_calls == 1
            assert res.n_cholesky_factorizations == 1
            assert res.converged is True
            assert res.monotone_objective_verified is True
            assert abs(res.final_objective - ref.final_objective) < 1e-11
            if sc >= 1e10:
                np.testing.assert_allclose(
                    res.weights[0], np.full(3, -1.0 / 3.0), rtol=1e-6, atol=1e-6
                )
            _assert_valid_report_json(res)

        # 2. Uniformly scaled features (1e3, 1e4) with random non-zero-sum prior weights
        pw_rand = rng.normal(size=(4, 3))
        pw_rand_zs = pw_rand - np.mean(pw_rand, axis=1, keepdims=True)
        for sc in (1e3, 1e4):
            chol_calls = 0
            ref_u = prior_anchored_map_fit(z4 * sc, y3, prior_weights=pw_rand_zs, lam=1.0, tol=1e-8)
            assert chol_calls == 1
            assert ref_u.converged is True
            chol_calls = 0
            res_u = prior_anchored_map_fit(z4 * sc, y3, prior_weights=pw_rand, lam=1.0, tol=1e-8)
            assert chol_calls == 1
            assert res_u.n_cholesky_factorizations == 1
            assert res_u.converged is True
            assert res_u.monotone_objective_verified is True
            assert abs(res_u.final_objective - ref_u.final_objective) < 1e-11
            _assert_valid_report_json(res_u)

        # 3. Pure row-constant prior [-1, -1, -1] at 1e100 and 1e300 matches zero-prior objective
        pw_const = np.array(
            [[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        for sc in (1e100, 1e300):
            xs = np.hstack([sc * z4[:, :1], z4[:, 1:]])
            ref0 = prior_anchored_map_fit(
                xs, y3, prior_weights=np.zeros((4, 3), dtype=np.float64), lam=1.0, tol=1e-8
            )
            chol_calls = 0
            res_c = prior_anchored_map_fit(xs, y3, prior_weights=pw_const, lam=1.0, tol=1e-8)
            assert chol_calls == 1
            assert res_c.n_cholesky_factorizations == 1
            assert res_c.converged is True
            assert res_c.monotone_objective_verified is True
            assert abs(res_c.final_objective - ref0.final_objective) < 1e-11
            np.testing.assert_allclose(res_c.weights[0], np.full(3, -1.0), rtol=1e-12)
            _assert_valid_report_json(res_c)

        # 4. Nonzero gamma_nuisance + dense PSD nuisance_cov + non-zero-sum prior_weights:
        #    single Cholesky factorization and exact finite-difference KKT stationarity
        a_n = rng.normal(size=(4, 4))
        s_nuis = (a_n @ a_n.T) / 4.0
        pw_shift = pw_rand + 2.25
        w_unif = np.full(60, 1.0 / 60.0, dtype=np.float64)
        zeros_off = np.zeros((60, 3), dtype=np.float64)
        for fi in (True, False):
            chol_calls = 0
            res_g = prior_anchored_map_fit(
                z4,
                y3,
                prior_weights=pw_shift,
                nuisance_cov=s_nuis,
                lam=0.7,
                gamma_nuisance=1.3,
                fit_intercept=fi,
                tol=1e-10,
            )
            assert chol_calls == 1
            assert res_g.n_cholesky_factorizations == 1
            assert res_g.converged is True
            assert res_g.monotone_objective_verified is True
            direct_obj = _map_objective_direct(
                z4,
                y3,
                res_g.weights,
                res_g.intercept,
                is_binary=False,
                offset=zeros_off,
                theta0=pw_shift,
                s_nuis=s_nuis,
                lam=0.7,
                gamma=1.3,
                w_norm=w_unif,
            )
            assert res_g.final_objective == pytest.approx(direct_obj, rel=1e-12, abs=1e-12)
            assert res_g.weight_shift_fro == pytest.approx(
                float(np.linalg.norm(res_g.weights - pw_shift, "fro")), rel=1e-12, abs=1e-12
            )
            assert res_g.nuisance_penalty_value == pytest.approx(
                0.5 * float(np.sum(res_g.weights * (s_nuis @ res_g.weights))),
                rel=1e-12,
                abs=1e-12,
            )
            eps_fd = 1e-6
            g_fd = np.zeros_like(res_g.weights)
            for j in range(4):
                for c in range(3):
                    dw = np.zeros_like(res_g.weights)
                    dw[j, c] = eps_fd
                    jp = _map_objective_direct(
                        z4,
                        y3,
                        res_g.weights + dw,
                        res_g.intercept,
                        is_binary=False,
                        offset=zeros_off,
                        theta0=pw_shift,
                        s_nuis=s_nuis,
                        lam=0.7,
                        gamma=1.3,
                        w_norm=w_unif,
                    )
                    jm = _map_objective_direct(
                        z4,
                        y3,
                        res_g.weights - dw,
                        res_g.intercept,
                        is_binary=False,
                        offset=zeros_off,
                        theta0=pw_shift,
                        s_nuis=s_nuis,
                        lam=0.7,
                        gamma=1.3,
                        w_norm=w_unif,
                    )
                    g_fd[j, c] = (jp - jm) / (2.0 * eps_fd)
            assert float(np.linalg.norm(g_fd, "fro")) < 1e-7
            _assert_valid_report_json(res_g)

        # Diagonal multiscale nuisance covariance solves mean block exactly per coordinate
        s_diag_ms = np.diag([1e200, 1e-200, 0.0, 1.0])
        y3_noisy = np.argmax(z4[:, :3] + 1.5 * rng.normal(size=(60, 3)), axis=1).astype(np.int64)
        chol_calls = 0
        res_dms = prior_anchored_map_fit(
            z4,
            y3_noisy,
            prior_weights=pw_shift,
            nuisance_cov=s_diag_ms,
            lam=1.0,
            gamma_nuisance=1.0,
            tol=1e-9,
        )
        assert chol_calls == 1
        assert res_dms.converged is True
        c0_shift = np.mean(pw_shift, axis=1)
        np.testing.assert_allclose(
            np.mean(res_dms.weights, axis=1),
            np.array([0.0, c0_shift[1], c0_shift[2], 0.5 * c0_shift[3]], dtype=np.float64),
            rtol=1e-12,
            atol=1e-14,
        )
        _assert_valid_report_json(res_dms)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_prior_anchored_map_row_permutation_invariance_and_correlation_psd_check() -> None:
    rng = np.random.default_rng(199206)
    n, p = 40, 4
    x_base = rng.normal(size=(n, p))
    y_base = (x_base[:, 0] > 0.0).astype(np.int64)
    y3_base = np.argmax(x_base[:, :3] + 1.5 * rng.normal(size=(n, 3)), axis=1).astype(np.int64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Row-permutation invariance with huge 1e20 outlier at row 0 vs row N
        #    for both tiny positive weight (1e-25) and exact zero weight (0.0)
        outlier = np.full((1, p), 1e20, dtype=np.float64)
        x_r0 = np.vstack([outlier, x_base])
        x_r_n = np.vstack([x_base, outlier])
        y_r0 = np.concatenate([np.array([1], dtype=np.int64), y_base])
        y_r_n = np.concatenate([y_base, np.array([1], dtype=np.int64)])
        y3_r0 = np.concatenate([np.array([2], dtype=np.int64), y3_base])
        y3_r_n = np.concatenate([y3_base, np.array([2], dtype=np.int64)])

        ref_base = prior_anchored_map_fit(x_base, y_base, lam=1.0, fit_intercept=True, tol=1e-10)
        for w_out in (1e-25, 1e-40, 1e-45, 1e-100, 0.0):
            w_r0 = np.concatenate([[w_out], np.ones(n, dtype=np.float64)])
            w_r_n = np.concatenate([np.ones(n, dtype=np.float64), [w_out]])
            res0 = prior_anchored_map_fit(
                x_r0, y_r0, sample_weights=w_r0, lam=1.0, fit_intercept=True, tol=1e-10
            )
            res_n = prior_anchored_map_fit(
                x_r_n, y_r_n, sample_weights=w_r_n, lam=1.0, fit_intercept=True, tol=1e-10
            )
            assert res0.converged is True
            assert res_n.converged is True
            assert res0.n_cholesky_factorizations == 1
            assert res_n.n_cholesky_factorizations == 1
            assert res0.monotone_objective_verified is True
            assert res_n.monotone_objective_verified is True
            assert res0.gradient_norm <= 1e-10
            assert res_n.gradient_norm <= 1e-10
            assert res0.final_objective == pytest.approx(
                res_n.final_objective, rel=1e-13, abs=1e-13
            )
            if w_out == 0.0:
                np.testing.assert_array_equal(res0.weights, res_n.weights)
                np.testing.assert_allclose(res0.weights, ref_base.weights, rtol=1e-13, atol=1e-14)
            else:
                assert float(np.max(np.abs(res0.weights - res_n.weights))) < 1e-7
            _assert_valid_report_json(res0)
            _assert_valid_report_json(res_n)

            # Multiclass row-permutation invariance
            rm0 = prior_anchored_map_fit(
                x_r0, y3_r0, sample_weights=w_r0, lam=1.0, fit_intercept=True, tol=1e-9
            )
            rm_n = prior_anchored_map_fit(
                x_r_n, y3_r_n, sample_weights=w_r_n, lam=1.0, fit_intercept=True, tol=1e-9
            )
            assert rm0.converged is True
            assert rm_n.converged is True
            assert rm0.n_cholesky_factorizations == 1
            assert rm_n.n_cholesky_factorizations == 1
            assert rm0.monotone_objective_verified is True
            assert rm_n.monotone_objective_verified is True
            assert rm0.gradient_norm <= 1e-9
            assert rm_n.gradient_norm <= 1e-9
            assert rm0.final_objective == pytest.approx(rm_n.final_objective, rel=1e-12, abs=1e-12)
            if w_out == 0.0:
                np.testing.assert_array_equal(rm0.weights, rm_n.weights)
            else:
                assert float(np.max(np.abs(rm0.weights - rm_n.weights))) < 1e-7

        # Constant active rows (0.1) with zero-weight 1e20 outlier still recognized as constant
        x_const = np.full((n, p), 0.1, dtype=np.float64)
        w_zero_head = np.concatenate([[0.0], np.ones(n, dtype=np.float64)])
        res_ca = prior_anchored_map_fit(
            np.vstack([outlier, x_const]),
            y_r0,
            sample_weights=w_zero_head,
            lam=1.0,
            fit_intercept=True,
        )
        assert res_ca.converged is True
        np.testing.assert_array_equal(res_ca.weights, np.zeros(p, dtype=np.float64))
        _assert_valid_report_json(res_ca)

        # 2. Scale-invariant correlation-congruence PSD validation rejects indefinite subblocks
        #    hidden next to huge diagonals while preserving extreme multiscale PSD matrices
        for bad_cov in (
            np.array([[1e12, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]], dtype=np.float64),
            np.array(
                [
                    [1e12, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.9, 0.9],
                    [0.0, 0.9, 1.0, -0.9],
                    [0.0, 0.9, -0.9, 1.0],
                ],
                dtype=np.float64,
            ),
            np.array(
                [[1e12, 0.0, 0.0], [0.0, 0.0, 1e-20], [0.0, 1e-20, 1.0]],
                dtype=np.float64,
            ),
            np.array(
                [[1e300, 0.0, 0.0], [0.0, 1e-200, 2e-200], [0.0, 2e-200, 1e-200]],
                dtype=np.float64,
            ),
        ):
            with pytest.raises(FeedbackError) as exc_psd:
                _validate_psd_cov(bad_cov, int(bad_cov.shape[0]))
            assert exc_psd.value.code == "fb.invalid"

        # Valid extreme multiscale PSD matrices pass with exact diagonals preserved
        d_ext = _validate_psd_cov(np.diag([1e-200, 1e200]), 2)
        assert d_ext[0, 0] == 1e-200
        assert d_ext[1, 1] == 1e200

        v_ms = np.array([1e100, 1e-100, 1.0], dtype=np.float64)
        s_r1 = np.outer(v_ms, v_ms)
        s_r1_val = _validate_psd_cov(s_r1, 3)
        np.testing.assert_array_equal(np.diag(s_r1_val), np.diag(s_r1))

        s_sub = np.array([[1e-320, 0.5e-320], [0.5e-320, 1e-320]], dtype=np.float64)
        s_sub_val = _validate_psd_cov(s_sub, 2)
        np.testing.assert_array_equal(np.diag(s_sub_val), np.diag(s_sub))
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_prior_anchored_map_tiny_weight_outlier_multiseed_and_slope_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chol_calls = 0
    orig_cholesky = np.linalg.cholesky

    def _counting_cholesky(a: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal chol_calls
        chol_calls += 1
        return orig_cholesky(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "cholesky", _counting_cholesky)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Binary data-scaled slope floor at tol=1e-9: must not stop prematurely
        rng0 = np.random.default_rng(199206)
        n, p = 40, 4
        x_b0 = rng0.normal(size=(n, p))
        y_b0 = (x_b0[:, 0] > 0.0).astype(np.int64)
        out4 = np.full((1, p), 1e20, dtype=np.float64)
        w0_25 = np.concatenate([[1e-25], np.ones(n, dtype=np.float64)])
        wn_25 = np.concatenate([np.ones(n, dtype=np.float64), [1e-25]])
        for y_out in (0, 1):
            chol_calls = 0
            r0 = prior_anchored_map_fit(
                np.vstack([out4, x_b0]),
                np.concatenate([[y_out], y_b0]),
                sample_weights=w0_25,
                lam=1.0,
                fit_intercept=True,
                tol=1e-9,
            )
            assert chol_calls == 1
            chol_calls = 0
            rn = prior_anchored_map_fit(
                np.vstack([x_b0, out4]),
                np.concatenate([y_b0, [y_out]]),
                sample_weights=wn_25,
                lam=1.0,
                fit_intercept=True,
                tol=1e-9,
            )
            assert chol_calls == 1
            assert r0.converged is True
            assert rn.converged is True
            assert r0.n_cholesky_factorizations == 1
            assert rn.n_cholesky_factorizations == 1
            assert r0.monotone_objective_verified is True
            assert rn.monotone_objective_verified is True
            assert r0.gradient_norm < 1e-9
            assert rn.gradient_norm < 1e-9
            assert float(np.max(np.abs(r0.weights - rn.weights))) < 1e-10
            assert abs(r0.final_objective - rn.final_objective) < 1e-11

        # 2. Multi-seed, multi-weight, all-class sweep across binary and multiclass
        for seed in (199206, 42, 1000, 1001, 1002, 1003, 1004):
            rng = np.random.default_rng(seed)
            dim = 3 if seed == 42 else 4
            x_base = rng.normal(size=(n, dim))
            y_bin = (x_base[:, 0] > 0.0).astype(np.int64)
            y_mc = np.argmax(x_base[:, :3] + 1.5 * rng.normal(size=(n, 3)), axis=1).astype(np.int64)
            outlier = (
                np.array([[1e20, -1e20, 1e20]], dtype=np.float64)
                if seed == 42
                else np.full((1, dim), 1e20, dtype=np.float64)
            )
            x_r0 = np.vstack([outlier, x_base])
            x_rn = np.vstack([x_base, outlier])
            for w_out in (1e-25, 1e-40, 1e-45, 1e-100, 0.0):
                w_r0 = np.concatenate([[w_out], np.ones(n, dtype=np.float64)])
                w_rn = np.concatenate([np.ones(n, dtype=np.float64), [w_out]])
                for y_out in (0, 1):
                    chol_calls = 0
                    rb0 = prior_anchored_map_fit(
                        x_r0,
                        np.concatenate([[y_out], y_bin]),
                        sample_weights=w_r0,
                        lam=1.0,
                        fit_intercept=True,
                        tol=1e-9,
                    )
                    assert chol_calls == 1
                    chol_calls = 0
                    rbn = prior_anchored_map_fit(
                        x_rn,
                        np.concatenate([y_bin, [y_out]]),
                        sample_weights=w_rn,
                        lam=1.0,
                        fit_intercept=True,
                        tol=1e-9,
                    )
                    assert chol_calls == 1
                    assert rb0.converged is True
                    assert rbn.converged is True
                    assert rb0.n_cholesky_factorizations == 1
                    assert rbn.n_cholesky_factorizations == 1
                    assert rb0.monotone_objective_verified is True
                    assert rbn.monotone_objective_verified is True
                    assert rb0.gradient_norm <= 1e-9
                    assert rbn.gradient_norm <= 1e-9
                    assert float(np.max(np.abs(rb0.weights - rbn.weights))) < 1e-7
                    assert abs(rb0.final_objective - rbn.final_objective) < 1e-11
                for y_out in (0, 1, 2):
                    chol_calls = 0
                    rm0 = prior_anchored_map_fit(
                        x_r0,
                        np.concatenate([[y_out], y_mc]),
                        sample_weights=w_r0,
                        lam=1.0,
                        fit_intercept=True,
                        tol=1e-9,
                    )
                    assert chol_calls == 1
                    chol_calls = 0
                    rmn = prior_anchored_map_fit(
                        x_rn,
                        np.concatenate([y_mc, [y_out]]),
                        sample_weights=w_rn,
                        lam=1.0,
                        fit_intercept=True,
                        tol=1e-9,
                    )
                    assert chol_calls == 1
                    assert rm0.converged is True
                    assert rmn.converged is True
                    assert rm0.n_cholesky_factorizations == 1
                    assert rmn.n_cholesky_factorizations == 1
                    assert rm0.monotone_objective_verified is True
                    assert rmn.monotone_objective_verified is True
                    assert rm0.gradient_norm <= 1e-9
                    assert rmn.gradient_norm <= 1e-9
                    assert float(np.max(np.abs(rm0.weights - rmn.weights))) < 1e-7
                    assert abs(rm0.final_objective - rmn.final_objective) < 1e-11

        # 3. 20-seed multiclass sweep (1000..1019) at w_out=1e-25 verifying 20/20 convergence
        for seed in range(1000, 1020):
            rng = np.random.default_rng(seed)
            x_base = rng.normal(size=(n, p))
            y_mc = np.argmax(x_base[:, :3] + 1.5 * rng.normal(size=(n, 3)), axis=1).astype(np.int64)
            y_out = seed % 3
            chol_calls = 0
            rm0 = prior_anchored_map_fit(
                np.vstack([out4, x_base]),
                np.concatenate([[y_out], y_mc]),
                sample_weights=w0_25,
                lam=1.0,
                fit_intercept=True,
                tol=1e-9,
            )
            assert chol_calls == 1
            chol_calls = 0
            rmn = prior_anchored_map_fit(
                np.vstack([x_base, out4]),
                np.concatenate([y_mc, [y_out]]),
                sample_weights=wn_25,
                lam=1.0,
                fit_intercept=True,
                tol=1e-9,
            )
            assert chol_calls == 1
            assert rm0.converged is True
            assert rmn.converged is True
            assert rm0.n_cholesky_factorizations == 1
            assert rmn.n_cholesky_factorizations == 1
            assert rm0.monotone_objective_verified is True
            assert rmn.monotone_objective_verified is True
            assert rm0.gradient_norm <= 1e-9
            assert rmn.gradient_norm <= 1e-9
            assert float(np.max(np.abs(rm0.weights - rmn.weights))) < 1e-7
            assert abs(rm0.final_objective - rmn.final_objective) < 1e-11
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


# ----------------------------------------- 4. Chamberlain Matched-Pair Conditional Logit


def test_matched_pair_conditional_logit_confounder_invariance_se_and_kkt() -> None:
    rng = np.random.default_rng(1980)
    n_pairs, p = 180, 5
    w_true = np.array([1.2, -0.9, 0.6, -0.4, 0.8], dtype=np.float64)
    x_pos_clean = rng.normal(size=(n_pairs, p))
    x_neg_clean = rng.normal(size=(n_pairs, p))
    # Orient pairs according to true conditional logit probability
    diff_raw = x_pos_clean - x_neg_clean
    probs_true = 1.0 / (1.0 + np.exp(-(diff_raw @ w_true)))
    flip = rng.random(n_pairs) > probs_true
    x_pos_0 = np.where(flip[:, None], x_neg_clean, x_pos_clean)
    x_neg_0 = np.where(flip[:, None], x_pos_clean, x_neg_clean)

    # 1. Exact Chamberlain invariance to huge pair-specific fixed effects u_i ~ N(0, 10^6 I)!
    # Use large ~1e6 pair confounders plus exact dyadic pair confounders below.
    u_int = np.round(rng.normal(scale=1e3, size=(n_pairs, p))) * 1000.0
    res_clean = matched_pair_conditional_logit_fit(x_pos_0, x_neg_0, lam=0.5, tol=1e-10)
    res_conf_int = matched_pair_conditional_logit_fit(
        x_pos_0 + u_int, x_neg_0 + u_int, lam=0.5, tol=1e-10
    )
    assert isinstance(res_clean, ConditionalLogitResult)
    assert res_clean.converged is True
    assert res_clean.monotone_objective_verified is True
    assert res_clean.gradient_norm <= 1e-10
    assert res_clean.pair_concordance > 0.70
    np.testing.assert_allclose(res_conf_int.weights, res_clean.weights, rtol=1e-8, atol=1e-8)

    # Exact float64 invariance when u_i is dyadic (exact cancellation!)
    u_dyadic = rng.integers(-1_000_000, 1_000_000, size=(n_pairs, p)).astype(np.float64)
    x_p_d = np.round(x_pos_0 * 256.0) / 256.0
    x_n_d = np.round(x_neg_0 * 256.0) / 256.0
    r_d0 = matched_pair_conditional_logit_fit(x_p_d, x_n_d, lam=0.5, tol=1e-11)
    r_d1 = matched_pair_conditional_logit_fit(
        x_p_d + u_dyadic, x_n_d + u_dyadic, lam=0.5, tol=1e-11
    )
    np.testing.assert_allclose(r_d1.weights, r_d0.weights, rtol=1e-14, atol=1e-14)

    # 2. Exact inverse-Hessian standard errors and finite-difference zero gradient with nuisance
    z_nuis = rng.normal(size=(60, p)) + 3.0
    z_c = z_nuis - np.mean(z_nuis, axis=0, keepdims=True)
    cov_nuis = (z_c.T @ z_c) / 60.0
    sw = rng.uniform(0.5, 2.0, size=n_pairs)
    n_w = float(np.sum(sw))
    w_norm = sw / n_w

    res_nf = matched_pair_conditional_logit_fit(
        x_pos_0,
        x_neg_0,
        nuisance_features=z_nuis,
        lam=0.4,
        beta_nuisance=0.7,
        sample_weights=sw,
        tol=1e-10,
    )
    res_nc = matched_pair_conditional_logit_fit(
        x_pos_0,
        x_neg_0,
        nuisance_cov=cov_nuis,
        lam=0.4,
        beta_nuisance=0.7,
        sample_weights=sw,
        tol=1e-10,
    )
    np.testing.assert_allclose(res_nf.weights, res_nc.weights, rtol=1e-12, atol=1e-12)
    assert res_nc.standard_errors is not None
    assert res_nc.hessian_condition_number is not None
    assert res_nc.hessian_condition_number >= 1.0

    # Direct explicit Hessian & standard errors check
    d_mat = x_pos_0 - x_neg_0
    eta = d_mat @ res_nc.weights
    sig = 1.0 / (1.0 + np.exp(-eta))
    h_explicit = (
        d_mat.T @ ((w_norm * sig * (1.0 - sig))[:, None] * d_mat) + 0.4 * np.eye(p) + 0.7 * cov_nuis
    )
    se_ref = np.sqrt(np.diag(np.linalg.inv(n_w * h_explicit)))
    np.testing.assert_allclose(res_nc.standard_errors, se_ref, rtol=1e-10, atol=1e-12)

    # Central finite-difference zero-gradient check
    def _cl_obj(w_v: np.ndarray) -> float:
        e_v = d_mat @ w_v
        return (
            float(np.sum(w_norm * np.logaddexp(0.0, -e_v)))
            + 0.5 * 0.4 * float(np.sum(w_v * w_v))
            + 0.5 * 0.7 * float(w_v @ (cov_nuis @ w_v))
        )

    eps_fd = 1e-6
    g_fd = np.zeros(p)
    for j in range(p):
        ej = np.zeros(p)
        ej[j] = eps_fd
        g_fd[j] = (_cl_obj(res_nc.weights + ej) - _cl_obj(res_nc.weights - ej)) / (2.0 * eps_fd)
    assert float(np.linalg.norm(g_fd)) < 1e-7

    # Higher beta_nuisance suppresses nuisance_penalty_value
    res_hi_b = matched_pair_conditional_logit_fit(
        x_pos_0, x_neg_0, nuisance_cov=cov_nuis, lam=0.4, beta_nuisance=20.0
    )
    assert res_hi_b.nuisance_penalty_value < res_nc.nuisance_penalty_value

    # score_pair & predict_pair_proba on both 1-D single pair and 2-D batch
    s_batch = res_nc.score_pair(x_pos_0, x_neg_0)
    p_batch = res_nc.predict_pair_proba(x_pos_0, x_neg_0)
    s_single = res_nc.score_pair(x_pos_0[0], x_neg_0[0])
    p_single = res_nc.predict_pair_proba(x_pos_0[0], x_neg_0[0])
    assert s_batch.shape == (n_pairs,)
    assert s_single.shape == (1,)
    assert float(s_single[0]) == pytest.approx(float(s_batch[0]), rel=1e-14)
    assert float(p_single[0]) == pytest.approx(float(p_batch[0]), rel=1e-14)
    _assert_valid_report_json(res_nc)


def test_matched_pair_conditional_logit_edge_cases_and_validation() -> None:
    rng = np.random.default_rng(198002)
    xp = rng.normal(size=(40, 4))
    xn = rng.normal(size=(40, 4))

    # Identical pairs (constant non-dyadic 0.1) -> zero weights, zero warnings
    x_const = np.full((20, 4), 0.1, dtype=np.float64)
    res_eq = matched_pair_conditional_logit_fit(x_const, x_const, lam=1.0)
    assert res_eq.converged is True
    np.testing.assert_array_equal(res_eq.weights, np.zeros(4))
    assert res_eq.pair_concordance == 0.0
    _assert_valid_report_json(res_eq)

    # Extreme scales 1e-200 (nonzero weights!) and 1e200 with zero RuntimeWarnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_tiny = matched_pair_conditional_logit_fit(xp * 1e-200, xn * 1e-200, lam=1.0)
        assert r_tiny.converged is True
        assert float(np.max(np.abs(r_tiny.weights))) > 0.0
        assert bool(np.all(np.isfinite(r_tiny.weights)))
        _assert_valid_report_json(r_tiny)

        r_big = matched_pair_conditional_logit_fit(xp * 1e200, xn * 1e200, lam=1.0, max_iter=50)
        assert r_big.monotone_objective_verified is True
        assert float(np.max(np.abs(r_big.weights))) > 0.0
        assert bool(np.all(np.isfinite(r_big.weights)))
        _assert_valid_report_json(r_big)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Genuine overflow on X_pos - X_neg
    with pytest.raises(FeedbackError) as exc_ovf:
        matched_pair_conditional_logit_fit(np.full((4, 2), 1e308), np.full((4, 2), -1e308), lam=1.0)
    assert exc_ovf.value.code == "fb.overflow"

    # Validation errors
    with pytest.raises(FeedbackError):
        matched_pair_conditional_logit_fit(xp, xn[:10])
    with pytest.raises(FeedbackError):
        matched_pair_conditional_logit_fit(xp, xn, nuisance_features=xp, nuisance_cov=np.eye(4))
    with pytest.raises(FeedbackError):
        matched_pair_conditional_logit_fit(xp, xn, lam=-1.0)
    with pytest.raises(FeedbackError):
        matched_pair_conditional_logit_fit(xp, xn, beta_nuisance=-0.1)
    with pytest.raises(FeedbackError):
        matched_pair_conditional_logit_fit(xp, xn, nuisance_cov=np.diag([1.0, -1.0, 1.0, 1.0]))


# ----------------------------------------- 5. Inductive N=1 Class-Null-Space Confounder Centering


def test_null_space_confounder_center_inductive_n1_and_class_signal_preservation() -> None:
    rng = np.random.default_rng(202605)
    n, p, q = 240, 10, 3
    c_num = 3

    # Construct STRONG class-confounder correlation:
    # class 0 mostly site 0, class 1 mostly site 1, class 2 mostly site 2!
    y = np.repeat(np.arange(c_num, dtype=np.int64), n // c_num)
    z_site = np.zeros((n, q), dtype=np.float64)
    for i in range(n):
        probs = np.full(q, 0.1)
        probs[y[i]] = 0.8
        site = int(rng.choice(q, p=probs))
        z_site[i, site] = 1.0
    # Add continuous nuisance component too
    z_cont = rng.normal(size=(n, q)) + 1.5 * z_site

    # Orthogonal true class-signal directions (dims 0..1) and confounder-loaded nuisance dims (2..9)
    class_means_true = np.zeros((c_num, p), dtype=np.float64)
    class_means_true[0, :2] = [3.0, 0.0]
    class_means_true[1, :2] = [-1.5, 2.6]
    class_means_true[2, :2] = [-1.5, -2.6]

    conf_loading = np.zeros((q, p), dtype=np.float64)
    conf_loading[:, 2:] = rng.normal(scale=2.5, size=(q, p - 2))
    # Also inject confounder bleed into class-signal dims to verify class-signal protection!
    conf_loading[:, :2] = rng.normal(scale=0.5, size=(q, 2))

    x = class_means_true[y] + z_cont @ conf_loading + 0.15 * rng.normal(size=(n, p))

    res = null_space_confounder_center(x, y, z_cont)
    assert isinstance(res, ConfounderCenteringResult)
    assert res.operator.shape == (q, p)
    assert res.confounder_mean.shape == (q,)
    assert res.class_signal_dim == c_num - 1
    assert res.class_signal_basis.shape == (p, c_num - 1)

    # 1. Exact orthonormality of U_cls and exact orthogonality A @ U_cls == 0
    np.testing.assert_allclose(
        res.class_signal_basis.T @ res.class_signal_basis, np.eye(c_num - 1), atol=1e-14
    )
    a_proj_norm = float(np.linalg.norm(res.operator @ res.class_signal_basis, "fro"))
    assert a_proj_norm < 1e-14 * max(1.0, float(np.linalg.norm(res.operator, "fro")))

    # 2. Exact preservation of class-mean signal (< 1e-13) even under strong class-confounder link!
    assert res.class_signal_preservation_error < 1e-13
    x_clean = res.transform(x, z_cont)
    for c_i in range(c_num):
        mu_before = np.mean(x[y == c_i], axis=0)
        mu_after = np.mean(x_clean[y == c_i], axis=0)
        rel_err = float(
            np.linalg.norm((mu_after - mu_before) @ res.class_signal_basis)
            / max(1.0, float(np.linalg.norm(mu_before)))
        )
        assert rel_err < 1e-13

    # 3. Confounder variance removal inside null space (and substantial overall removal even when
    #    strong class-confounder correlation tilts U_cls into part of the confounder span!)
    assert 0.35 < res.within_class_confounder_variance_removed <= 1.0
    p_perp = np.eye(p) - res.class_signal_basis @ res.class_signal_basis.T
    x_w = np.vstack([x[y == c] - np.mean(x[y == c], axis=0, keepdims=True) for c in range(c_num)])
    x_w_clean = np.vstack(
        [x_clean[y == c] - np.mean(x_clean[y == c], axis=0, keepdims=True) for c in range(c_num)]
    )
    null_var_before = float(np.var(x_w @ p_perp))
    null_var_after = float(np.var(x_w_clean @ p_perp))
    assert null_var_after < 0.02 * null_var_before

    # 4. Purely inductive N = 1 test-sample transform matches batch transform bit-for-bit
    z_test = rng.normal(size=(15, q))
    y_test = rng.integers(0, c_num, size=15)
    x_test = class_means_true[y_test] + z_test @ conf_loading + 0.15 * rng.normal(size=(15, p))
    x_test_batch = res.transform(x_test, z_test)
    assert x_test_batch.shape == (15, p)
    for i in range(15):
        x_single = res.transform(x_test[i], z_test[i])
        assert x_single.shape == (p,)
        np.testing.assert_allclose(x_single, x_test_batch[i], rtol=0.0, atol=1e-14)
    # Out-of-sample null-space confounder variance drops dramatically on single N = 1 samples!
    var_before_test = float(np.mean(np.var((x_test - class_means_true[y_test]) @ p_perp, axis=0)))
    var_after_test = float(
        np.mean(np.var((x_test_batch - class_means_true[y_test]) @ p_perp, axis=0))
    )
    assert var_after_test < 0.05 * var_before_test

    # 5. Balanced confounders in the class null space with ridge_lam=0.0 remove ~100% of
    #    within-class confounder variance AND preserve every class mean identically!
    z_bal = rng.normal(size=(n, q))
    for c_i in range(c_num):
        z_bal[y == c_i] -= np.mean(z_bal[y == c_i], axis=0, keepdims=True)
    conf_null_only = np.zeros((q, p), dtype=np.float64)
    conf_null_only[:, 2:] = rng.normal(scale=2.0, size=(q, p - 2))
    x_pure = class_means_true[y] + z_bal @ conf_null_only
    res_pure = null_space_confounder_center(x_pure, y, z_bal, ridge_lam=0.0)
    assert res_pure.within_class_confounder_variance_removed == pytest.approx(1.0, abs=1e-12)
    assert res_pure.class_signal_preservation_error < 1e-14
    x_pure_clean = res_pure.transform(x_pure, z_bal)
    for c_i in range(c_num):
        np.testing.assert_allclose(
            np.mean(x_pure_clean[y == c_i], axis=0),
            np.mean(x_pure[y == c_i], axis=0),
            atol=1e-13,
        )
    _assert_valid_report_json(res)
    _assert_valid_report_json(res_pure)


def test_null_space_confounder_center_constants_extreme_scales_and_validation() -> None:
    rng = np.random.default_rng(202606)
    n, p, q = 40, 6, 2
    y = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    x = rng.normal(size=(n, p)) + y[:, None] * np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    z = rng.normal(size=(n, q))

    # 1-D confounder input works seamlessly
    res_1d = null_space_confounder_center(x, y, z[:, 0])
    assert res_1d.n_confounders == 1
    out_1d_batch = res_1d.transform(x, z[:, 0])
    assert out_1d_batch.shape == (n, p)
    _assert_valid_report_json(res_1d)

    # Constant non-dyadic 0.1 & 1-ULP near-constant X or Z
    for const_z in (np.full((n, q), 0.1), 0.1 + 1e-17 * rng.normal(size=(n, q))):
        res_cz = null_space_confounder_center(x, y, const_z)
        np.testing.assert_array_equal(res_cz.operator, np.zeros((q, p)))
        assert res_cz.within_class_confounder_variance_removed == 0.0
        assert res_cz.class_signal_preservation_error == 0.0
        _assert_valid_report_json(res_cz)

    for const_x in (np.full((n, p), 0.1), 0.1 + 1e-17 * rng.normal(size=(n, p))):
        res_cx = null_space_confounder_center(const_x, y, z)
        assert res_cx.class_signal_dim == 0
        np.testing.assert_array_equal(res_cx.operator, np.zeros((q, p)))
        _assert_valid_report_json(res_cx)

    # Simultaneous extreme scaling 1e-200 and 1e200 leaves operator A invariant, zero warnings!
    ref = null_space_confounder_center(x, y, z)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sc in (1e-200, 1e200):
            res_s = null_space_confounder_center(x * sc, y, z * sc)
            np.testing.assert_allclose(res_s.operator, ref.operator, rtol=1e-11, atol=1e-12)
            assert res_s.class_signal_preservation_error < 1e-13
            assert res_s.within_class_confounder_variance_removed == pytest.approx(
                ref.within_class_confounder_variance_removed, rel=1e-11
            )
            cleaned = res_s.transform(x[:3] * sc, z[:3] * sc)
            assert bool(np.all(np.isfinite(cleaned)))
            _assert_valid_report_json(res_s)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Pure class-collinear non-dyadic confounder (0.1 vs 0.2 per class) -> zero within-class Z
    z_collin = np.array([0.1] * 20 + [0.2] * 20, dtype=np.float64)
    res_collin = null_space_confounder_center(x, y, z_collin)
    np.testing.assert_array_equal(res_collin.operator, np.zeros((1, p)))
    assert res_collin.within_class_confounder_variance_removed == 0.0
    _assert_valid_report_json(res_collin)

    # Identical class means -> class_signal_dim == 0, full-space confounder removal
    x_idm = rng.normal(size=(n, p))
    x_idm[:20] -= np.mean(x_idm[:20], axis=0, keepdims=True)
    x_idm[20:] -= np.mean(x_idm[20:], axis=0, keepdims=True)
    res_idm = null_space_confounder_center(x_idm, y, z)
    assert res_idm.class_signal_dim == 0
    assert res_idm.class_signal_basis.shape == (p, 0)
    _assert_valid_report_json(res_idm)

    # C > p (class signal spans entire feature space) -> exact zero operator
    res_full_cls = null_space_confounder_center(
        rng.normal(size=(25, 3)), np.arange(25) % 5, rng.normal(size=(25, 2))
    )
    assert res_full_cls.class_signal_dim == 3
    np.testing.assert_array_equal(res_full_cls.operator, np.zeros((2, 3)))
    _assert_valid_report_json(res_full_cls)

    # Genuine overflow on X * 1e200 with Z * 1e-200
    with pytest.raises(FeedbackError) as exc_ovf:
        null_space_confounder_center(x * 1e200, y, z * 1e-200)
    assert exc_ovf.value.code == "fb.overflow"

    # Validation errors
    with pytest.raises(FeedbackError):
        null_space_confounder_center(x, np.zeros(n, dtype=np.int64), z)  # 1 class
    with pytest.raises(FeedbackError):
        null_space_confounder_center(x, y, z[:10])  # row mismatch
    with pytest.raises(FeedbackError):
        null_space_confounder_center(x, y, z, ridge_lam=-1.0)
    with pytest.raises(FeedbackError):
        ref.transform(x[:, :2], z)  # feature dim mismatch
    with pytest.raises(FeedbackError):
        ref.transform(x, z[:, :1])  # confounder dim mismatch


def test_null_space_confounder_center_huge_constant_col_invariance_and_underflow_truthfulness() -> (
    None
):
    rng = np.random.default_rng(202607)
    n, p, q = 60, 4, 4
    y = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.int64)
    z4 = rng.normal(size=(n, q))
    x4 = rng.normal(size=(n, p)) + np.eye(3, p)[y] * 2.0 + z4 @ rng.normal(scale=0.6, size=(q, p))
    const16 = np.full((n, 1), 1e16, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for rlam in (None, 0.0):
            ref = null_space_confounder_center(x4, y, z4, ridge_lam=rlam)
            res_xaug = null_space_confounder_center(np.hstack([const16, x4]), y, z4, ridge_lam=rlam)
            res_zaug = null_space_confounder_center(x4, y, np.hstack([const16, z4]), ridge_lam=rlam)
            res_both = null_space_confounder_center(
                np.hstack([const16, x4]), y, np.hstack([const16, z4]), ridge_lam=rlam
            )

            for r_aug in (res_xaug, res_zaug, res_both):
                assert r_aug.class_signal_dim == ref.class_signal_dim
                assert float(np.linalg.norm(r_aug.operator, "fro")) == pytest.approx(
                    float(np.linalg.norm(ref.operator, "fro")), rel=1e-12
                )
                assert r_aug.within_class_confounder_variance_removed == pytest.approx(
                    ref.within_class_confounder_variance_removed, rel=1e-12
                )
                _assert_valid_report_json(r_aug)

            np.testing.assert_allclose(
                res_xaug.operator[:, 1:], ref.operator, rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(
                res_zaug.operator[1:, :], ref.operator, rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(
                res_both.operator[1:, 1:], ref.operator, rtol=1e-12, atol=1e-14
            )

        # Extreme underflow of operator A (X * 1e-200, Z * 1e200): variance removed must report 0.0
        res_under = null_space_confounder_center(x4 * 1e-200, y, z4 * 1e200)
        np.testing.assert_array_equal(res_under.operator, np.zeros((q, p), dtype=np.float64))
        assert res_under.within_class_confounder_variance_removed == 0.0
        _assert_valid_report_json(res_under)

        # Row-space exact U_cls prevents cross-column leakage on mixed-scale features
        for lo, hi in ((1e-100, 1e100), (1e-10, 1e10)):
            x_mix = np.hstack([lo * x4[:, :2], hi * x4[:, 2:]])
            res_mix = null_space_confounder_center(x_mix, y, z4)
            x_mix_clean = res_mix.transform(x_mix, z4)
            assert float(np.max(np.abs(res_mix.operator[:, :2]))) < 1e3 * lo
            assert float(np.max(np.abs(x_mix_clean[:, :2]))) < 1e3 * lo
            assert res_mix.class_signal_preservation_error < 1e-13
            np.testing.assert_allclose(
                res_mix.class_signal_basis.T @ res_mix.class_signal_basis,
                np.eye(res_mix.class_signal_dim),
                atol=1e-14,
            )
            _assert_valid_report_json(res_mix)

        # Exact zero feature columns keep exact zero rows in U_cls and exact zero operator columns
        x_zero_mix = np.hstack([np.zeros((n, 2), dtype=np.float64), 1e100 * x4[:, 2:]])
        res_zmix = null_space_confounder_center(x_zero_mix, y, z4)
        np.testing.assert_array_equal(
            res_zmix.class_signal_basis[:2, :],
            np.zeros((2, res_zmix.class_signal_dim), dtype=np.float64),
        )
        np.testing.assert_array_equal(res_zmix.operator[:, :2], np.zeros((q, 2), dtype=np.float64))
        _assert_valid_report_json(res_zmix)

        # Huge class-collinear confounder column leaves active within-class operator & variance
        # removed identical to the unaugmented confounder reference
        for rlam in (None, 0.0, 0.5):
            ref_col = null_space_confounder_center(x4, y, z4, ridge_lam=rlam)
            for sc_col in (1e16, 1e200):
                z_cls_only = np.where(y == 0, -sc_col, np.where(y == 1, 0.0, sc_col))[:, None]
                z_col = np.hstack([z_cls_only, z4])
                res_col = null_space_confounder_center(x4, y, z_col, ridge_lam=rlam)
                np.testing.assert_array_equal(res_col.operator[0, :], np.zeros(p, dtype=np.float64))
                np.testing.assert_allclose(
                    res_col.operator[1:, :], ref_col.operator, rtol=1e-13, atol=1e-14
                )
                assert float(np.linalg.norm(res_col.operator, "fro")) == pytest.approx(
                    float(np.linalg.norm(ref_col.operator, "fro")), rel=1e-13
                )
                assert res_col.within_class_confounder_variance_removed == pytest.approx(
                    ref_col.within_class_confounder_variance_removed, rel=1e-13
                )
                np.testing.assert_allclose(
                    res_col.transform(x4, z_col),
                    ref_col.transform(x4, z4),
                    rtol=1e-13,
                    atol=1e-14,
                )
                _assert_valid_report_json(res_col)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


# ----------------------------------------- 6. Off-POSIX Safety & Zero Scipy/Store Imports


def test_new_solvers_off_posix_safe_and_no_scipy_or_store() -> None:
    code = """
import json
import sys
import numpy as np

sys.modules["fcntl"] = None
sys.modules["scipy"] = None

from arah.fb.solvers import (
    james_stein_shrink,
    ledoit_wolf_covariance,
    matched_pair_conditional_logit_fit,
    null_space_confounder_center,
    prior_anchored_map_fit,
    rlda_fit,
)

assert "arah.store" not in sys.modules
rng = np.random.default_rng(42)
x = rng.normal(size=(30, 4))
y = (x[:, 0] > 0.0).astype(np.int64)
z = rng.normal(size=(30, 2))

r1 = ledoit_wolf_covariance(x)
r2 = rlda_fit(x, y, shrink_gamma="ledoit_wolf", auto_loo=False)
r3 = james_stein_shrink(rng.normal(size=6), variance=1.0, prior_mean=0.0)
r4 = prior_anchored_map_fit(x, y, lam=1.0)
r5 = matched_pair_conditional_logit_fit(x[:15], x[15:], lam=1.0)
r6 = null_space_confounder_center(x, y, z)

for r in (r1, r2, r3, r4, r5, r6):
    json.dumps(r.to_json(), allow_nan=False)
assert "arah.store" not in sys.modules
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "OK" in proc.stdout
