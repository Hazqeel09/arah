"""Tests for closed-form gradient-free weight solvers: Woodbury/PRESS ridge_fit,
AlphaEdit null_space_fit, and exact rational exact_rational_ridge_fit (src/arah/fb/solvers.py)."""

from __future__ import annotations

import json
import math
import tracemalloc
import warnings
from collections.abc import Iterator
from fractions import Fraction

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps
from arah.errors import FeedbackError
from arah.eval.shift import linear_smoother_null_r2
from arah.fb.solvers import (
    ExactRationalFitResult,
    MultinomialIRLSResult,
    NullSpaceFitResult,
    RidgeFitResult,
    RLDAFitResult,
    exact_rational_ridge_fit,
    multinomial_irls_fit,
    null_space_fit,
    ridge_fit,
    rlda_fit,
    rlda_from_sufficient_stats,
    stream_ridge_fit,
)


def _brute_force_loo_mse(x: np.ndarray, y: np.ndarray, lam: float, fit_intercept: bool) -> float:
    """Reference O(n) retraining LOO MSE to verify closed-form PRESS identity."""
    n = x.shape[0]
    y2 = y[:, None] if y.ndim == 1 else y
    sq_errs: list[float] = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        xi, yi = x[mask], y2[mask]
        if fit_intercept:
            xm = xi.mean(axis=0, keepdims=True)
            ym = yi.mean(axis=0, keepdims=True)
            xc = xi - xm
            yc = yi - ym
            w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ yc)
            pred = (x[i : i + 1] - xm) @ w + ym
        else:
            w = np.linalg.solve(xi.T @ xi + lam * np.eye(x.shape[1]), xi.T @ yi)
            pred = x[i : i + 1] @ w
        sq_errs.append(float(np.mean((y2[i : i + 1] - pred) ** 2)))
    return float(np.mean(sq_errs))


def test_ridge_fit_primal_dual_woodbury_and_exact_loo() -> None:
    rng = np.random.default_rng(123)

    # 1. Primal regime (n > d), multi-output, without & with intercept
    x_primal = rng.normal(size=(24, 5))
    w_true = rng.normal(size=(5, 2))
    y_primal = x_primal @ w_true + np.array([[1.5, -0.75]]) + 0.1 * rng.normal(size=(24, 2))

    for fit_intercept in (False, True):
        lam = 0.7
        res = ridge_fit(
            x_primal, y_primal, lambdas=[lam], auto_loo=True, fit_intercept=fit_intercept
        )
        assert isinstance(res, RidgeFitResult)
        assert res.solver_branch == "primal"
        assert res.weights.requires_grad is False
        assert res.loo_mse is not None

        ref_loo = _brute_force_loo_mse(x_primal, y_primal, lam, fit_intercept)
        assert res.loo_mse == pytest.approx(ref_loo, rel=1e-10, abs=1e-12)

        # Verify hat matrix null R^2 matches linear_smoother_null_r2 directly
        if fit_intercept:
            xc = x_primal - x_primal.mean(axis=0, keepdims=True)
            h_mat = xc @ np.linalg.solve(xc.T @ xc + lam * np.eye(5), xc.T) + (
                np.ones((24, 24)) / 24.0
            )
        else:
            h_mat = x_primal @ np.linalg.solve(x_primal.T @ x_primal + lam * np.eye(5), x_primal.T)
        assert res.null_r2_floor == pytest.approx(linear_smoother_null_r2(h_mat), rel=1e-11)
        assert res.effective_dof == pytest.approx(float(np.trace(h_mat)), rel=1e-11)

    # 2. Dual Woodbury regime (n < d), 1-D Y
    x_dual = rng.normal(size=(10, 30))
    y_dual = rng.normal(size=(10,))
    lam_d = 1.25
    res_dual = ridge_fit(
        torch.tensor(x_dual, requires_grad=True),
        torch.tensor(y_dual, requires_grad=True),
        lambdas=[lam_d],
        auto_loo=True,
        fit_intercept=False,
    )
    assert res_dual.solver_branch == "dual_woodbury"
    assert res_dual.weights.shape == (30,)
    assert res_dual.weights.requires_grad is False
    # Check Woodbury identity: (X^T X + lam I)^{-1} X^T y == X^T (X X^T + lam I)^{-1} y
    w_ref_dual = x_dual.T @ np.linalg.solve(x_dual @ x_dual.T + lam_d * np.eye(10), y_dual)
    np.testing.assert_allclose(res_dual.weights.numpy(), w_ref_dual, rtol=1e-11, atol=1e-12)
    ref_loo_dual = _brute_force_loo_mse(x_dual, y_dual, lam_d, fit_intercept=False)
    assert res_dual.loo_mse == pytest.approx(ref_loo_dual, rel=1e-10, abs=1e-12)
    assert canonical_dumps(res_dual.to_json())


def test_ridge_fit_auto_loo_selects_optimal_lambda_and_obeys_lean_monotonicity() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 12))
    w_true = np.array([1.0, -0.5] + [0.0] * 10)
    y = x @ w_true + 0.5 * rng.normal(size=(40,))

    grid = [1e-4, 1e-2, 1.0, 10.0, 100.0, 1e4]
    res = ridge_fit(x, y, lambdas=grid, auto_loo=True)
    assert res.loo_mse is not None
    # Verify chosen lambda achieves exact min LOO across the grid
    valid_loos = [v for v in res.candidate_loo_mses if v is not None]
    assert res.loo_mse == pytest.approx(min(valid_loos), rel=1e-12)
    # Default grid (lambdas=None) works cleanly too
    res_auto = ridge_fit(x, y, auto_loo=True)
    assert res_auto.loo_mse is not None
    assert res_auto.loo_mse <= res.loo_mse + 1e-2

    # effective_dof & ||w||_2 are monotonically non-increasing in lam
    r_small = ridge_fit(x, y, lambdas=[0.1], auto_loo=False)
    r_large = ridge_fit(x, y, lambdas=[10.0], auto_loo=False)
    assert 0.0 <= r_large.effective_dof <= r_small.effective_dof <= 12.0 + 1e-12
    assert (
        float(torch.linalg.vector_norm(r_large.weights))
        <= float(torch.linalg.vector_norm(r_small.weights)) + 1e-12
    )

    # Exact quadratic excess at wHat
    w_hat = r_small.weights.numpy()
    delta = rng.normal(size=(12,))
    w_pert = w_hat + delta
    j_hat = float(np.sum((x @ w_hat - y) ** 2) + 0.1 * np.sum(w_hat**2))
    j_pert = float(np.sum((x @ w_pert - y) ** 2) + 0.1 * np.sum(w_pert**2))
    excess = float(np.sum((x @ delta) ** 2) + 0.1 * np.sum(delta**2))
    assert j_pert == pytest.approx(j_hat + excess, rel=1e-11)


def test_null_space_fit_exact_alphaedit_and_tikhonov_and_drift_guard() -> None:
    rng = np.random.default_rng(99)
    # Case 1: Exact null space exists (d_in=10, m_preserve=4 -> null_rank=6, m_edit=3)
    k_preserve = rng.normal(size=(10, 4))
    k_edit = rng.normal(size=(10, 3))
    r_target = rng.normal(size=(5, 3))

    res_null = null_space_fit(k_edit, r_target, k_preserve, lam=1.0, eps=1e-10)
    assert isinstance(res_null, NullSpaceFitResult)
    assert res_null.null_projection_rank == 6
    assert res_null.used_exact_null_projection is True
    assert res_null.delta_w.shape == (5, 10)
    assert res_null.delta_w.requires_grad is False
    # AlphaEdit zero-drift guarantee on preserved keys!
    assert res_null.preserve_drift_fro < 1e-11
    assert res_null.preserve_drift_max < 1e-11
    # Edit target is solved accurately in the 6D null space for 3 edit keys!
    assert res_null.edit_relative_residual < 1e-6
    assert canonical_dumps(res_null.to_json())

    # Case 2: Full-rank K_preserve (d_in=6, m_preserve=12 -> null_rank=0, Tikhonov branch)
    k_pres_full = rng.normal(size=(6, 12))
    k_edit_full = rng.normal(size=(6, 3))
    r_tgt_full = rng.normal(size=(4, 3))

    res_lo = null_space_fit(k_edit_full, r_tgt_full, k_pres_full, lam=0.1, eps=1e-6)
    res_hi = null_space_fit(k_edit_full, r_tgt_full, k_pres_full, lam=100.0, eps=1e-6)
    assert res_lo.null_projection_rank == 0
    assert res_lo.used_exact_null_projection is False
    assert res_hi.preserve_drift_fro < res_lo.preserve_drift_fro

    # Verify exact closed-form normal equation on Tikhonov branch
    gram = k_edit_full @ k_edit_full.T + 0.1 * (k_pres_full @ k_pres_full.T) + 1e-6 * np.eye(6)
    dw_ref = (r_tgt_full @ k_edit_full.T) @ np.linalg.inv(gram)
    np.testing.assert_allclose(res_lo.delta_w.numpy(), dw_ref, rtol=1e-10, atol=1e-12)

    # Case 3: max_null_drift enforcement raises fb.null_drift_exceeded
    with pytest.raises(FeedbackError) as exc_drift:
        null_space_fit(k_edit_full, r_tgt_full, k_pres_full, lam=0.1, max_null_drift=1e-6)
    assert exc_drift.value.code == "fb.null_drift_exceeded"

    # Case 4: auto_loo=True works on both branches
    res_null_loo = null_space_fit(k_edit, r_target, k_preserve, lam=1.0, auto_loo=True)
    assert res_null_loo.preserve_drift_fro < 1e-11
    res_tik_loo = null_space_fit(k_edit_full, r_tgt_full, k_pres_full, lam=1.0, auto_loo=True)
    assert res_tik_loo.delta_w.shape == (4, 6)


def test_exact_rational_ridge_fit_exact_q_and_ill_conditioned_hilbert() -> None:
    # 1. Exact rational fit on dyadic data with non-trivial rational solution
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    lam = 0.5

    res = exact_rational_ridge_fit(x, y, lam=lam, target_dtype=torch.float32)
    assert isinstance(res, ExactRationalFitResult)
    assert res.weights.dtype == torch.float32
    assert res.weights.shape == (2,)
    assert len(res.certificate_digest) == 64

    # Check exact normal equations A W = B in Q with ZERO error!
    x_q = [[Fraction(float(x[i, j])) for j in range(2)] for i in range(3)]
    y_q = [Fraction(float(y[i])) for i in range(3)]
    lam_q = Fraction(lam)
    w_q = [Fraction(res.exact_weights_num[j], res.exact_weights_den[j]) for j in range(2)]
    for k in range(2):
        lhs = (
            sum(x_q[i][k] * sum(x_q[i][j] * w_q[j] for j in range(2)) for i in range(3))
            + lam_q * w_q[k]
        )
        rhs = sum(x_q[i][k] * y_q[i] for i in range(3))
        assert lhs == rhs

    # Check exact rational residual squared certificate!
    res_sq_expected = sum(
        (sum(x_q[i][j] * w_q[j] for j in range(2)) - y_q[i]) ** 2 for i in range(3)
    )
    assert Fraction(res.exact_residual_sq_num, res.exact_residual_sq_den) == res_sq_expected

    # 2. Ill-conditioned dyadic Hilbert-like matrix: exact recovery with zero float drift
    # Use powers of 1/2^k and 1/(2k+1)-free dyadic Vandermonde [1, 1/2, 1/4, ...]
    n_dim = 6
    pts = [Fraction(k, 8) for k in range(n_dim)]
    v_mat = [[float(p**j) for j in range(n_dim)] for p in pts]
    w_exact_true = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0]
    y_exact = [sum(v_mat[i][j] * w_exact_true[j] for j in range(n_dim)) for i in range(n_dim)]
    res_v = exact_rational_ridge_fit(v_mat, y_exact, lam=0.0, target_dtype=torch.float64)
    assert res_v.exact_residual_sq_num == 0
    assert res_v.exact_residual_sq_den == 1
    for j in range(n_dim):
        assert Fraction(res_v.exact_weights_num[j], res_v.exact_weights_den[j]) == Fraction(
            w_exact_true[j]
        )

    # 3. Single rounding to bfloat16 (no double rounding!)
    # Construct 1x1 exact solve: 3 * w = 1 -> w = 1/3; cast to bfloat16 matches exact nearest
    res_bf = exact_rational_ridge_fit([[3.0]], [1.0], lam=0.0, target_dtype=torch.bfloat16)
    assert res_bf.weights.dtype == torch.bfloat16
    assert res_bf.exact_weights_num == (1,)
    assert res_bf.exact_weights_den == (3,)
    assert res_bf.float_cast_gap.max_abs > 0.0
    assert canonical_dumps(res_bf.to_json())

    # 3b. Double-rounding trap: exact w = 1 + 2^-8 + 2^-60
    # Double rounding via float64 -> bfloat16 wrongly yields 1.0; single rounding yields 1 + 2^-7!
    res_no_dr = exact_rational_ridge_fit(
        [[1 << 60]],
        [(1 << 60) + (1 << 52) + 1],
        lam=0,
        target_dtype=torch.bfloat16,
    )
    assert float(res_no_dr.weights[0].to(torch.float64).item()) == 1.0 + 2.0**-7
    assert res_no_dr.exact_weights_num == ((1 << 60) + (1 << 52) + 1,)
    assert res_no_dr.exact_weights_den == (1 << 60,)

    # 4. max_dim guard raises fb.dim_too_large with fallback hint
    with pytest.raises(FeedbackError) as exc_dim:
        exact_rational_ridge_fit(np.eye(5), np.ones(5), max_dim=4)
    assert exc_dim.value.code == "fb.dim_too_large"
    assert "ridge_fit" in str(exc_dim.value)

    # 5. Singular normal matrix raises fb.singular
    with pytest.raises(FeedbackError) as exc_sing:
        exact_rational_ridge_fit([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0], lam=0.0)
    assert exc_sing.value.code == "fb.singular"

    # 6. Multi-output 2-D Y in exact rational arithmetic + float16 cast
    res_multi = exact_rational_ridge_fit(
        [[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]],
        [[1.0, -1.0], [2.0, 0.5], [3.0, -0.5]],
        lam=0.0,
        target_dtype=torch.float16,
    )
    assert res_multi.weights.shape == (2, 2)
    assert res_multi.weights.dtype == torch.float16
    assert res_multi.exact_residual_sq_num == 0
    assert res_multi.exact_weights_num == ((1, -1), (1, 1))
    assert res_multi.exact_weights_den == ((1, 1), (1, 4))
    assert canonical_dumps(res_multi.to_json())


def test_null_space_fit_exact_null_flags_and_zero_canonicalization() -> None:
    rng = np.random.default_rng(11)
    k_p = rng.normal(size=(5, 2))  # null_rank = 3
    k_e = rng.normal(size=(5, 2))
    r_t = np.zeros((2, 2), dtype=np.float64) - 0.0

    # exact_null=False forces Tikhonov even when exact null space exists
    res_soft = null_space_fit(k_e, r_t, k_p, lam=1.0, exact_null=False)
    assert res_soft.used_exact_null_projection is False
    assert math.copysign(1.0, res_soft.edit_residual_fro) == 1.0
    assert math.copysign(1.0, res_soft.preserve_drift_fro) == 1.0

    # exact_null=True when K_preserve is full-rank raises fb.singular
    with pytest.raises(FeedbackError) as exc_s:
        null_space_fit(k_e, r_t, rng.normal(size=(5, 8)), exact_null=True)
    assert exc_s.value.code == "fb.singular"


def test_solvers_strict_validation_errors() -> None:
    x_ok = np.eye(3, dtype=np.float64)
    y_ok = np.ones(3, dtype=np.float64)

    # ridge_fit invalid inputs
    for bad_x in (
        np.array(1.0),  # 0-d
        np.array([1.0, 2.0]),  # 1-d
        np.empty((0, 3)),  # empty
        np.array([[True, False], [False, True]]),  # bool
        np.array([[1.0, math.nan], [0.0, 1.0]]),  # NaN
        np.array([[1.0, math.inf], [0.0, 1.0]]),  # Inf
        np.array([[1.0 + 1j, 0.0], [0.0, 1.0]]),  # complex
        [[10**400, 1.0], [0.0, 1.0]],  # overflow
        "not_a_matrix",
    ):
        with pytest.raises(FeedbackError):
            ridge_fit(bad_x, y_ok)  # type: ignore[arg-type]

    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, np.ones(2))  # mismatched rows
    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, y_ok, lambdas=[-1.0])
    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, y_ok, lambdas=[])
    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, y_ok, lambdas=[True])  # type: ignore[list-item]
    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, y_ok, auto_loo="yes")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        ridge_fit(x_ok, y_ok, fit_intercept=1)  # type: ignore[arg-type]

    # null_space_fit invalid inputs
    k_e = np.eye(3, 2)
    r_t = np.ones((2, 2))
    k_p = np.eye(3, 1)
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, np.ones((2, 3)), k_p)  # m_edit mismatch
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, r_t, np.eye(4, 1))  # d_in mismatch
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, r_t, k_p, lam=-0.5)
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, r_t, k_p, lam=math.nan)
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, r_t, k_p, max_null_drift=-1.0)
    with pytest.raises(FeedbackError):
        null_space_fit(k_e, r_t, k_p, eps=0.0)

    # exact_rational_ridge_fit invalid inputs
    with pytest.raises(FeedbackError):
        exact_rational_ridge_fit(x_ok, y_ok, lam=-1.0)
    with pytest.raises(FeedbackError):
        exact_rational_ridge_fit(x_ok, y_ok, max_dim=0)
    with pytest.raises(FeedbackError):
        exact_rational_ridge_fit(x_ok, y_ok, max_dim=True)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        exact_rational_ridge_fit(x_ok, y_ok, target_dtype=torch.int64)
    with pytest.raises(FeedbackError):
        exact_rational_ridge_fit([[1.0, float("nan")], [0.0, 1.0]], [1.0, 1.0])


def test_ridge_fit_extreme_scales_1e200_and_1e_200() -> None:
    rng = np.random.default_rng(2026)
    x_base = rng.normal(size=(16, 4))
    w_base = np.array([1.5, -2.0, 0.5, 0.75], dtype=np.float64)
    y_base = x_base @ w_base + 0.3 + 0.05 * rng.normal(size=(16,))

    for scale in (1e200, 1e-200):
        x_scaled = x_base * scale
        for auto_loo in (True, False):
            for fit_intercept in (False, True):
                res = ridge_fit(
                    x_scaled,
                    y_base,
                    auto_loo=auto_loo,
                    fit_intercept=fit_intercept,
                )
                assert torch.isfinite(res.weights).all()
                assert math.isfinite(res.train_mse)
                assert math.isfinite(res.best_lambda)
                assert res.loo_mse is not None
                assert math.isfinite(res.loo_mse)
                assert all(math.isfinite(v) for v in res.candidate_lambdas)
                if fit_intercept:
                    assert res.intercept is not None
                    assert torch.isfinite(res.intercept).all()
                    preds = x_scaled @ res.weights.numpy() + float(res.intercept.item())
                else:
                    preds = x_scaled @ res.weights.numpy()
                assert float(np.mean((preds - y_base) ** 2)) < 0.25
                assert canonical_dumps(res.to_json())

    # Dual regime (n < d) at 1e200 and 1e-200 with auto_loo=True & False
    x_dual_base = rng.normal(size=(6, 12))
    y_dual_base = rng.normal(size=(6,))
    for scale in (1e200, 1e-200):
        for auto_loo in (True, False):
            res_d = ridge_fit(x_dual_base * scale, y_dual_base, auto_loo=auto_loo)
            assert res_d.solver_branch == "dual_woodbury"
            assert torch.isfinite(res_d.weights).all()
            assert math.isfinite(res_d.train_mse)
            assert res_d.loo_mse is not None
            assert math.isfinite(res_d.loo_mse)

    # Zero-scale X (all zeros and constant X with fit_intercept=True)
    res_zero = ridge_fit(np.zeros((6, 3)), y_dual_base, auto_loo=True, fit_intercept=True)
    assert torch.all(res_zero.weights == 0.0)
    assert res_zero.intercept is not None
    assert float(res_zero.intercept.item()) == pytest.approx(float(np.mean(y_dual_base)))

    # Genuine weight overflow raises fb.overflow cleanly (never NaN/Inf)
    with pytest.raises(FeedbackError) as exc_ovf:
        ridge_fit(
            np.eye(4, dtype=np.float64) * 1e-200,
            np.ones(4, dtype=np.float64) * 1e200,
            lambdas=[0.0],
            auto_loo=False,
        )
    assert exc_ovf.value.code == "fb.overflow"


def test_ridge_fit_intercept_centering_null_mode_when_n_leq_d() -> None:
    rng = np.random.default_rng(77)
    # Counterexample: X shape (5, 10) with lam=1e-40 and fit_intercept=True
    x = rng.normal(size=(5, 10))
    y = rng.normal(size=(5,))
    res = ridge_fit(x, y, lambdas=[1e-40], auto_loo=False, fit_intercept=True)
    assert res.effective_dof <= 5.0
    assert res.null_r2_floor <= 1.0
    assert res.hat_diag_max is not None
    assert res.hat_diag_max <= 1.0
    assert torch.isfinite(res.weights).all()
    assert res.intercept is not None
    assert torch.isfinite(res.intercept).all()

    # Square n == d rank-deficient matrix with tiny lam and fit_intercept=True
    x_sq = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 6))
    y_sq = rng.normal(size=(6,))
    res_sq = ridge_fit(x_sq, y_sq, lambdas=[1e-40], auto_loo=False, fit_intercept=True)
    assert res_sq.effective_dof <= 6.0
    assert res_sq.null_r2_floor <= 1.0

    # Single sample n == 1 with fit_intercept=True
    res_one = ridge_fit(
        [[1.0, 2.0, 3.0]], [4.0], lambdas=[1e-40], auto_loo=False, fit_intercept=True
    )
    assert res_one.effective_dof <= 1.0
    assert res_one.null_r2_floor <= 1.0


def test_null_space_fit_extreme_scale_auto_loo_nan_guard_and_zero_col_preserve() -> None:
    rng = np.random.default_rng(314)

    # 1. Extreme scale 1e200 inputs on both exact-null and full-rank Tikhonov branches
    k_e_200 = rng.normal(size=(6, 2)) * 1e200
    r_t_1 = rng.normal(size=(3, 2))
    k_p_null_200 = rng.normal(size=(6, 2)) * 1e200
    k_p_full_200 = rng.normal(size=(6, 10)) * 1e200

    res_null_200 = null_space_fit(k_e_200, r_t_1, k_p_null_200, lam=1.0, eps=1e-8)
    assert torch.isfinite(res_null_200.delta_w).all()
    assert math.isfinite(res_null_200.edit_residual_fro)
    assert math.isfinite(res_null_200.preserve_drift_fro)
    assert res_null_200.preserve_drift_fro < 1e-10
    assert res_null_200.edit_relative_residual < 1e-6
    assert canonical_dumps(res_null_200.to_json())

    res_tik_200 = null_space_fit(k_e_200, r_t_1, k_p_full_200, lam=1.0, eps=1e-8)
    assert res_tik_200.used_exact_null_projection is False
    assert torch.isfinite(res_tik_200.delta_w).all()
    assert math.isfinite(res_tik_200.edit_residual_fro)
    assert math.isfinite(res_tik_200.preserve_drift_fro)
    assert canonical_dumps(res_tik_200.to_json())

    # 2. lam=1e307 with auto_loo=True skips overflowing cand_l candidates cleanly
    k_e_std = rng.normal(size=(5, 3))
    r_t_std = rng.normal(size=(2, 3))
    k_p_std = rng.normal(size=(5, 8))
    res_huge_lam = null_space_fit(k_e_std, r_t_std, k_p_std, lam=1e307, auto_loo=True)
    assert torch.isfinite(res_huge_lam.delta_w).all()
    assert math.isfinite(res_huge_lam.lam)
    assert math.isfinite(res_huge_lam.preserve_drift_fro)

    # 3. Genuine overflow raises fb.overflow and NEVER returns NaN or bypasses max_null_drift
    with pytest.raises(FeedbackError) as exc_ovf:
        null_space_fit(
            np.eye(3, dtype=np.float64) * 1e-100,
            np.eye(3, dtype=np.float64) * 1e250,
            np.eye(3, dtype=np.float64) * 1e-100,
            lam=1.0,
            eps=1e-300,
            exact_null=False,
            max_null_drift=1e-6,
        )
    assert exc_ovf.value.code == "fb.overflow"

    # Large representable drift still triggers fb.null_drift_exceeded cleanly
    with pytest.raises(FeedbackError) as exc_drift_big:
        null_space_fit(
            np.eye(3, dtype=np.float64) * 1e-200,
            np.eye(3, dtype=np.float64) * 1e200,
            np.eye(3, dtype=np.float64) * 1e-200,
            lam=1.0,
            eps=1e-300,
            exact_null=False,
            max_null_drift=1e-6,
        )
    assert exc_drift_big.value.code == "fb.null_drift_exceeded"

    # 4. 0-column K_preserve of shape (d_in, 0) supported cleanly as unconstrained
    k_p_empty_np = np.empty((5, 0), dtype=np.float64)
    k_p_empty_pt = torch.empty((5, 0), dtype=torch.float64)
    for k_p_empty in (k_p_empty_np, k_p_empty_pt):
        for exact_flag in (None, True, False):
            res_uncon = null_space_fit(
                k_e_std, r_t_std, k_p_empty, lam=1.0, eps=1e-10, exact_null=exact_flag
            )
            assert res_uncon.null_projection_rank == 5
            assert res_uncon.n_preserve_keys == 0
            assert res_uncon.preserve_drift_fro == 0.0
            assert res_uncon.preserve_drift_max == 0.0
            assert res_uncon.edit_relative_residual < 1e-6
            assert canonical_dumps(res_uncon.to_json())


def test_ridge_fit_auto_loo_scale_invariance_and_zero_warnings() -> None:
    rng = np.random.default_rng(2027)
    x = rng.normal(size=(32, 8))
    w_true = np.array([1.2, -0.8, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    y = x @ w_true + 0.6 * rng.normal(size=(32,))

    for fit_intercept in (False, True):
        ref = ridge_fit(x, y, auto_loo=True, fit_intercept=fit_intercept)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_tiny = ridge_fit(x * 1e-200, y * 1e-200, auto_loo=True, fit_intercept=fit_intercept)
            res_mid = ridge_fit(x * 1e100, y * 1e100, auto_loo=True, fit_intercept=fit_intercept)
            with pytest.raises(FeedbackError) as exc_ovf:
                ridge_fit(x * 1e200, y * 1e200, auto_loo=True, fit_intercept=fit_intercept)
            assert exc_ovf.value.code == "fb.overflow"
            # Zero target at 1e200 X succeeds cleanly with zero warnings
            res_z = ridge_fit(
                x * 1e200, np.zeros_like(y), auto_loo=True, fit_intercept=fit_intercept
            )
            assert torch.all(res_z.weights == 0.0)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == [], f"Unexpected RuntimeWarnings: {runtime_warns}"
        np.testing.assert_allclose(
            res_tiny.weights.numpy(), ref.weights.numpy(), rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            res_mid.weights.numpy(), ref.weights.numpy(), rtol=1e-10, atol=1e-12
        )


def test_null_space_fit_all_1e200_and_tikhonov_jacobi_up_basis_large_lam() -> None:
    rng = np.random.default_rng(2028)

    # 1. K_e, R_t, K_p ALL at 1e200 with auto_loo=False and auto_loo=True
    #    on both rank-deficient (exact-null) and full-rank (Tikhonov) K_p: zero warnings!
    k_e = rng.normal(size=(6, 3))
    r_t = rng.normal(size=(2, 3))
    k_p_null = rng.normal(size=(6, 2))
    k_p_full = rng.normal(size=(6, 10))

    # Reference solutions on unscaled matrices with eps=1e-300 (since 1e-8 / 1e400 == 0)
    ref_null = null_space_fit(k_e, r_t, k_p_null, lam=1.0, eps=1e-300, auto_loo=False)
    gram_full = k_e @ k_e.T + 1.0 * (k_p_full @ k_p_full.T)
    ref_full_dw = (r_t @ k_e.T) @ np.linalg.inv(gram_full)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for auto_loo in (False, True):
            res_null = null_space_fit(
                k_e * 1e200, r_t * 1e200, k_p_null * 1e200, lam=1.0, eps=1e-8, auto_loo=auto_loo
            )
            assert res_null.used_exact_null_projection is True
            assert torch.isfinite(res_null.delta_w).all()
            assert math.isfinite(res_null.edit_residual_fro)
            assert math.isfinite(res_null.edit_relative_residual)
            assert math.isfinite(res_null.preserve_drift_fro)
            assert res_null.preserve_drift_fro / (1e200 * float(np.linalg.norm(k_p_null))) < 1e-12
            if not auto_loo:
                np.testing.assert_allclose(
                    res_null.delta_w.numpy(), ref_null.delta_w.numpy(), rtol=1e-10, atol=1e-12
                )
            assert canonical_dumps(res_null.to_json())

            res_full = null_space_fit(
                k_e * 1e200, r_t * 1e200, k_p_full * 1e200, lam=1.0, eps=1e-8, auto_loo=auto_loo
            )
            assert res_full.used_exact_null_projection is False
            assert torch.isfinite(res_full.delta_w).all()
            assert math.isfinite(res_full.edit_residual_fro)
            assert math.isfinite(res_full.preserve_drift_fro)
            if not auto_loo:
                np.testing.assert_allclose(
                    res_full.delta_w.numpy(), ref_full_dw, rtol=1e-10, atol=1e-12
                )
            assert canonical_dumps(res_full.to_json())

        # 2. Exact reproducer for Tikhonov exact_null=False at lam=1e307: no null-space truncation!
        k_e_rep = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        r_t_rep = np.array([[2.0, 3.0]], dtype=np.float64)
        k_p_rep = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
        eps_rep = 1e-8
        res_rep = null_space_fit(
            k_e_rep,
            r_t_rep,
            k_p_rep,
            lam=1e307,
            eps=eps_rep,
            exact_null=False,
            auto_loo=False,
        )
        expected_rep = np.array([[2.0 / (1.0 + eps_rep), 3.0 / (1.0 + eps_rep), 0.0]])
        np.testing.assert_allclose(res_rep.delta_w.numpy(), expected_rep, rtol=1e-12, atol=1e-12)
        assert res_rep.preserve_drift_fro == 0.0

        # 3. Non-orthogonal K_e / K_p at lam=1e35 and lam=1e307 with exact_null=False
        ref_exact = null_space_fit(k_e, r_t, k_p_null, lam=1.0, eps=1e-8, exact_null=True)
        for big_lam in (1e35, 1e307):
            res_nonorth = null_space_fit(
                k_e, r_t, k_p_null, lam=big_lam, eps=1e-8, exact_null=False, auto_loo=False
            )
            assert res_nonorth.used_exact_null_projection is False
            np.testing.assert_allclose(
                res_nonorth.delta_w.numpy(), ref_exact.delta_w.numpy(), rtol=1e-10, atol=1e-10
            )
            assert res_nonorth.preserve_drift_fro < 1e-12

        # 4. In-range K_e at lam=1e35 retains exact 2 / (1 + lam + eps) amplitude
        res_inrange = null_space_fit(
            np.array([[0.0], [0.0], [1.0]], dtype=np.float64),
            np.array([[2.0]], dtype=np.float64),
            k_p_rep,
            lam=1e35,
            eps=1e-8,
            exact_null=False,
            auto_loo=False,
        )
        assert float(res_inrange.delta_w[0, 2].item()) == pytest.approx(
            2.0 / (1.0 + 1e35 + 1e-8), rel=1e-12
        )

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {runtime_warns}"


def test_ridge_fit_chunked_primal_gram_and_dual_gram_match_svd() -> None:
    rng = np.random.default_rng(4242)

    # 1. Tall matrix (n > 4*d) exercises Chunked Primal Gram fast path
    n_tall, d_tall, k_out = 260, 12, 3
    x_tall = rng.normal(size=(n_tall, d_tall))
    w_true = rng.normal(size=(d_tall, k_out))
    b_true = np.array([[0.8, -1.2, 0.3]])
    y_tall = x_tall @ w_true + b_true + 0.15 * rng.normal(size=(n_tall, k_out))

    for fit_intercept in (False, True):
        grid = [1e-3, 1e-1, 1.0, 10.0, 100.0]
        res = ridge_fit(
            torch.from_numpy(x_tall),
            torch.from_numpy(y_tall),
            lambdas=grid,
            auto_loo=True,
            fit_intercept=fit_intercept,
            chunk_size=64,
        )
        assert res.solver_branch == "primal"
        assert res.loo_mse is not None
        assert res.gcv_mse is not None

        # Compare directly against explicit SVD reference
        xm = x_tall.mean(axis=0, keepdims=True) if fit_intercept else np.zeros((1, d_tall))
        ym = y_tall.mean(axis=0, keepdims=True) if fit_intercept else np.zeros((1, k_out))
        xc, yc = x_tall - xm, y_tall - ym
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        lam = res.best_lambda
        filt = (s * s) / (s * s + lam)
        w_ref = vt.T @ ((s / (s * s + lam))[:, None] * (u.T @ yc))
        h_diag = (u * u) @ filt + (1.0 / n_tall if fit_intercept else 0.0)
        y_hat = xc @ w_ref
        loo_ref = float(np.mean(((yc - y_hat) / (1.0 - h_diag)[:, None]) ** 2))
        train_ref = float(np.mean((yc - y_hat) ** 2))

        np.testing.assert_allclose(res.weights.numpy(), w_ref, rtol=1e-9, atol=1e-10)
        assert res.train_mse == pytest.approx(train_ref, rel=1e-9, abs=1e-12)
        assert res.loo_mse == pytest.approx(loo_ref, rel=1e-9, abs=1e-12)
        if fit_intercept:
            assert res.intercept is not None
            b_ref = (ym - xm @ w_ref).reshape(k_out)
            np.testing.assert_allclose(res.intercept.numpy(), b_ref, rtol=1e-9, atol=1e-10)

    # Tall float32 tensor input (large aspect ratio, chunked without full float64 SVD copy)
    x_f32 = torch.from_numpy(rng.normal(size=(4096, 32)).astype(np.float32))
    y_f32 = x_f32 @ torch.randn(32, 2) + 0.1 * torch.randn(4096, 2)
    res_big = ridge_fit(x_f32, y_f32, auto_loo=True, fit_intercept=True, chunk_size=512)
    assert res_big.solver_branch == "primal"
    assert res_big.loo_mse is not None
    assert res_big.loo_mse < 0.05

    # 2. Wide matrix (d > 4*n) exercises Dual Gram fast path
    n_wide, d_wide = 24, 200
    x_wide = rng.normal(size=(n_wide, d_wide))
    y_wide = rng.normal(size=(n_wide, 2))
    for fit_intercept in (False, True):
        grid_w = [0.5, 5.0, 50.0]
        res_w = ridge_fit(
            x_wide,
            y_wide,
            lambdas=grid_w,
            auto_loo=True,
            fit_intercept=fit_intercept,
        )
        assert res_w.solver_branch == "dual_woodbury"
        assert res_w.loo_mse is not None

        # Compare against exact Woodbury dual reference
        xm = x_wide.mean(axis=0, keepdims=True) if fit_intercept else np.zeros((1, d_wide))
        ym = y_wide.mean(axis=0, keepdims=True) if fit_intercept else np.zeros((1, 2))
        xc, yc = x_wide - xm, y_wide - ym
        lam = res_w.best_lambda
        k_mat = xc @ xc.T + lam * np.eye(n_wide)
        w_ref_w = xc.T @ np.linalg.solve(k_mat, yc)
        np.testing.assert_allclose(res_w.weights.numpy(), w_ref_w, rtol=1e-9, atol=1e-10)
        ref_loo_w = _brute_force_loo_mse(x_wide, y_wide, lam, fit_intercept)
        assert res_w.loo_mse == pytest.approx(ref_loo_w, rel=1e-9, abs=1e-11)

    # Extreme scales on BOTH tall chunked primal Gram and wide dual Gram (zero RuntimeWarnings)
    with warnings.catch_warnings(record=True) as caught_g:
        warnings.simplefilter("always")
        for scale in (1e200, 1e-200):
            r_t = ridge_fit(
                x_tall[:80, :4] * scale, y_tall[:80, 0], auto_loo=True, fit_intercept=True
            )
            assert torch.isfinite(r_t.weights).all()
            assert r_t.loo_mse is not None
            assert math.isfinite(r_t.loo_mse)
            r_w = ridge_fit(x_wide[:8, :64] * scale, y_wide[:8, 0], auto_loo=True)
            assert torch.isfinite(r_w.weights).all()
            assert r_w.loo_mse is not None
            assert math.isfinite(r_w.loo_mse)
    assert [w for w in caught_g if issubclass(w.category, RuntimeWarning)] == []


def test_stream_ridge_fit_2pass_loo_and_1pass_gcv() -> None:
    rng = np.random.default_rng(777)
    n, d, k = 300, 15, 2
    x = rng.normal(size=(n, d)) + 5.0  # large mean offset tests Chan parallel centering
    w_true = rng.normal(size=(d, k))
    b_true = np.array([[2.0, -3.5]])
    y = x @ w_true + b_true + 0.2 * rng.normal(size=(n, k))
    grid = [1e-3, 1e-1, 1.0, 10.0, 100.0]

    # 1. auto_loo=True: strictly 2 passes, matches in-memory ridge_fit bit-accurately
    pass_count_2 = 0

    def factory_2pass() -> list[tuple[np.ndarray, np.ndarray]]:
        nonlocal pass_count_2
        pass_count_2 += 1
        # Deliberately uneven chunk sizes
        splits = [0, 37, 100, 189, 250, 300]
        return [(x[splits[i] : splits[i + 1]], y[splits[i] : splits[i + 1]]) for i in range(5)]

    res_stream = stream_ridge_fit(factory_2pass, lambdas=grid, fit_intercept=True, auto_loo=True)
    res_mem = ridge_fit(x, y, lambdas=grid, fit_intercept=True, auto_loo=True, chunk_size=50)
    assert pass_count_2 == 2
    assert res_stream.best_lambda == pytest.approx(res_mem.best_lambda, rel=1e-12)
    assert res_stream.loo_mse == pytest.approx(res_mem.loo_mse, rel=1e-10)
    assert res_stream.train_mse == pytest.approx(res_mem.train_mse, rel=1e-10)
    np.testing.assert_allclose(res_stream.weights.numpy(), res_mem.weights.numpy(), rtol=1e-10)
    assert res_stream.intercept is not None
    assert res_mem.intercept is not None
    np.testing.assert_allclose(res_stream.intercept.numpy(), res_mem.intercept.numpy(), rtol=1e-10)
    assert canonical_dumps(res_stream.to_json())

    # 2. auto_loo=False: strictly 1-pass GCV (factory invoked ONCE!) + custom dtype
    pass_count_1 = 0

    def factory_1pass() -> list[tuple[torch.Tensor, torch.Tensor]]:
        nonlocal pass_count_1
        pass_count_1 += 1
        return [
            (torch.from_numpy(x[:150]), torch.from_numpy(y[:150, 0])),
            (torch.from_numpy(x[150:]), torch.from_numpy(y[150:, 0])),
        ]

    res_gcv = stream_ridge_fit(
        factory_1pass,
        lambdas=grid,
        fit_intercept=True,
        auto_loo=False,
        dtype=torch.float32,
    )
    assert pass_count_1 == 1
    assert res_gcv.loo_mse is None
    assert res_gcv.gcv_mse is not None
    assert math.isfinite(res_gcv.gcv_mse)
    assert res_gcv.weights.dtype == torch.float32
    assert res_gcv.intercept is not None
    assert res_gcv.intercept.dtype == torch.float32
    assert res_gcv.train_mse < 0.1

    # Strict validation errors
    with pytest.raises(FeedbackError):
        stream_ridge_fit("not_callable")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        stream_ridge_fit(lambda: [])
    with pytest.raises(FeedbackError):
        stream_ridge_fit(factory_1pass, dtype=torch.int64)


def test_rlda_fit_and_sufficient_stats_exact_equivalence() -> None:
    rng = np.random.default_rng(1989)
    # Correlated 3-class Gaussian mixture with imbalanced class counts
    d = 6
    a_cov = rng.normal(size=(d, d))
    cov_true = a_cov @ a_cov.T + 0.5 * np.eye(d)
    chol = np.linalg.cholesky(cov_true)
    means_true = np.array(
        [
            [2.0, -1.0, 0.5, 0.0, 1.0, -0.5],
            [-2.0, 1.5, -0.5, 1.0, -1.0, 0.5],
            [0.0, -1.5, 2.0, -1.5, 0.5, 1.5],
        ]
    )
    counts_true = [120, 80, 60]
    labels_map = [-10, 0, 7]  # non-contiguous class labels
    xs = []
    ys = []
    for idx, (cnt, lbl) in enumerate(zip(counts_true, labels_map, strict=True)):
        xs.append(rng.normal(size=(cnt, d)) @ chol.T + means_true[idx])
        ys.append(np.full(cnt, lbl, dtype=np.int64))
    x_all = np.vstack(xs)
    y_all = np.concatenate(ys)

    # 1. Exact equivalence between rlda_fit and rlda_from_sufficient_stats
    gram_total = x_all.T @ x_all
    class_sums = np.vstack([x_all[y_all == lbl].sum(axis=0) for lbl in labels_map])
    class_counts = np.array(counts_true, dtype=np.int64)

    for gamma in (0.0, 0.35, 1.0):
        res_direct = rlda_fit(x_all, y_all, lambdas=[0.05], shrink_gamma=gamma, auto_loo=False)
        res_stats = rlda_from_sufficient_stats(
            gram_total,
            class_sums,
            class_counts,
            lam=0.05,
            shrink_gamma=gamma,
            classes=labels_map,
        )
        assert isinstance(res_direct, RLDAFitResult)
        assert res_direct.classes == (-10, 0, 7)
        assert res_stats.classes == (-10, 0, 7)
        np.testing.assert_allclose(
            res_direct.weights.numpy(), res_stats.weights.numpy(), rtol=1e-10, atol=1e-11
        )
        np.testing.assert_allclose(
            res_direct.bias.numpy(), res_stats.bias.numpy(), rtol=1e-10, atol=1e-11
        )
        assert res_direct.weights.requires_grad is False

    # 2. Auto-LOO achieves high accuracy and selects optimal regularization cleanly
    res_auto = rlda_fit(x_all, y_all, auto_loo=True)
    assert res_auto.train_accuracy is not None
    assert res_auto.train_accuracy > 0.90
    assert res_auto.loo_accuracy is not None
    assert res_auto.loo_accuracy > 0.88
    assert res_auto.loo_nll is not None
    assert math.isfinite(res_auto.loo_nll)
    preds = res_auto.predict(x_all).numpy()
    assert float(np.mean(preds == y_all)) == pytest.approx(res_auto.train_accuracy)
    assert canonical_dumps(res_auto.to_json())

    # 3. Strict validation errors
    with pytest.raises(FeedbackError):
        rlda_fit(x_all, np.zeros(len(y_all), dtype=np.int64))  # single class
    with pytest.raises(FeedbackError):
        rlda_fit(x_all, y_all, shrink_gamma=1.5)
    with pytest.raises(FeedbackError):
        rlda_from_sufficient_stats(
            np.zeros((d, d)), class_sums, class_counts, lam=0.1
        )  # indefinite S_w = 0 - S_b < 0


def test_multinomial_irls_fit_monotonic_nll_and_global_kkt_optimum() -> None:
    rng = np.random.default_rng(1992)
    n, d = 180, 5
    x = rng.normal(size=(n, d))

    for k_cls in (2, 4):
        w_gen = rng.normal(scale=1.5, size=(d, k_cls))
        b_gen = rng.normal(scale=0.5, size=(k_cls,))
        logits_true = x @ w_gen + b_gen
        y = np.argmax(logits_true + 0.3 * rng.normal(size=(n, k_cls)), axis=1)

        for fit_intercept in (True, False):
            res = multinomial_irls_fit(
                x, y, lam=0.5, max_iter=80, tol=1e-8, fit_intercept=fit_intercept
            )
            assert isinstance(res, MultinomialIRLSResult)
            assert res.weights.requires_grad is False
            assert res.converged is True
            assert res.grad_norm <= 1e-7
            assert res.train_accuracy > 0.80
            assert len(res.objective_history) >= 2
            # Strictly monotonically non-increasing objective at EVERY step (0.0 tolerance)!
            for t in range(len(res.objective_history) - 1):
                assert res.objective_history[t + 1] <= res.objective_history[t]

            # Verify global optimum: random perturbation strictly increases convex objective!
            probs = res.predict_proba(x).numpy()
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(n), rtol=1e-12)
            w_opt = res.weights.numpy()
            b_opt = res.bias.numpy() if res.bias is not None else np.zeros(k_cls)
            pert = 0.05 * rng.normal(size=w_opt.shape)
            pert -= pert.mean(axis=1, keepdims=True)
            w_bad = w_opt + pert
            z_bad = x @ w_bad + (b_opt[None, :] if fit_intercept else 0.0)
            z_bad -= z_bad.max(axis=1, keepdims=True)
            lp_bad = z_bad - np.log(np.exp(z_bad).sum(axis=1, keepdims=True))
            obj_bad = float(-np.sum(lp_bad[np.arange(n), y]) + 0.5 * 0.5 * np.sum(w_bad**2))
            assert obj_bad > res.final_objective
            assert canonical_dumps(res.to_json())

    # Strict validation errors
    with pytest.raises(FeedbackError):
        multinomial_irls_fit(x, np.ones(n, dtype=np.int64))  # single class
    with pytest.raises(FeedbackError):
        multinomial_irls_fit(x, np.arange(n) % 2, lam=-1.0)
    with pytest.raises(FeedbackError):
        multinomial_irls_fit(x, np.arange(n) % 2, max_iter=0)
    with pytest.raises(FeedbackError):
        multinomial_irls_fit(x, np.arange(n) % 2, tol=0.0)


def test_null_space_fit_norm_amplification_and_inconsistent_keys() -> None:
    # K_preserve spans e0 ([1, 0, 0]^T) -> null space is span(e1, e2)
    k_pres = np.array([[1.0], [0.0], [0.0]], dtype=np.float64)

    # Key 0: purely in null space [0, 1, 0] -> ratio == 1.0
    # Key 1: angle theta = 0.1 rad from e0 -> [cos(0.1), sin(0.1), 0], ratio == 1 / sin^2(0.1)
    theta = 0.1
    k_edit = np.array(
        [
            [0.0, math.cos(theta)],
            [1.0, math.sin(theta)],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_target = np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float64)
    res = null_space_fit(k_edit, r_target, k_pres, lam=1.0, eps=1e-10)
    expected_ratio_1 = 1.0 / (math.sin(theta) ** 2)
    assert res.norm_amplification_ratio == pytest.approx(expected_ratio_1, rel=1e-10)
    assert res.norm_amplification_ratio_mean == pytest.approx(
        0.5 * (1.0 + expected_ratio_1), rel=1e-10
    )
    assert res.inconsistent_key_indices == ()
    assert canonical_dumps(res.to_json())

    # Inconsistent key detection:
    # Key 0: in range(K_preserve) (k_perp=0) AND r_0 != 0 -> INCONSISTENT (index 0)
    # Key 1: in null space -> consistent
    # Key 2: in range(K_preserve) (k_perp=0) AND r_2 == 0 -> consistent (0 == 0)
    k_edit_inc = np.array(
        [
            [2.0, 0.0, 3.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_target_inc = np.array(
        [
            [1.0, 2.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_inc = null_space_fit(k_edit_inc, r_target_inc, k_pres, lam=1.0, eps=1e-10)
    assert res_inc.inconsistent_key_indices == (0,)
    assert res_inc.norm_amplification_ratio is None
    assert res_inc.norm_amplification_ratio_mean is None
    assert json.dumps(res_inc.to_json(), allow_nan=False)
    assert canonical_dumps(res_inc.to_json())

    # M4: noise-floor-aware inconsistency check and k_perp==0 with zero target -> amp=1.0
    r_noise_floor = np.array(
        [
            [2.0, 1e-15],
            [-1.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_nf = null_space_fit(k_edit_inc[:, 1:], r_noise_floor, k_pres, lam=1.0, eps=1e-10)
    assert res_nf.inconsistent_key_indices == ()
    assert res_nf.norm_amplification_ratio == pytest.approx(1.0)
    assert res_nf.norm_amplification_ratio_mean == pytest.approx(1.0)
    assert json.dumps(res_nf.to_json(), allow_nan=False)

    # H1: null_rank == 0 with nonzero target produces None (never inf) and valid strict JSON
    res_full = null_space_fit(k_edit, r_target, np.eye(3, dtype=np.float64), lam=1.0, eps=1e-8)
    assert res_full.null_projection_rank == 0
    assert res_full.norm_amplification_ratio is None
    assert res_full.norm_amplification_ratio_mean is None
    assert json.dumps(res_full.to_json(), allow_nan=False)


def test_ridge_fit_ill_conditioned_tsqr_and_dual_qr_match_thin_svd() -> None:
    rng = np.random.default_rng(202601)

    # H2 Repro 1: ill-conditioned tall matrix (kappa = 1e9) triggers TSQR fallback
    n_t, d_t = 120, 4
    x_ill = rng.normal(size=(n_t, d_t)) * np.array([1.0, 1e-9, 1e-9, 1e-9])
    w_true = np.array([1.0, 1e8, -2e8, 3e8], dtype=np.float64)
    y_ill = x_ill @ w_true
    res_ill = ridge_fit(
        x_ill, y_ill, lambdas=[0.0], auto_loo=False, fit_intercept=False, chunk_size=32
    )
    assert res_ill.train_mse < 1e-24
    np.testing.assert_allclose(res_ill.weights.numpy(), w_true, rtol=1e-5, atol=1e-5)
    assert json.dumps(res_ill.to_json(), allow_nan=False)

    # H2 Repro 2: offset-heavy tall matrix X = 1e8 + 1e-4 * Z (both fit_intercept=False and True)
    z_mat = rng.normal(size=(n_t, d_t))
    x_off = 1e8 + 1e-4 * z_mat
    y_off = z_mat @ np.array([1.0, -2.0, 0.5, 3.0]) + 5.0
    for fi in (False, True):
        res_off = ridge_fit(
            x_off, y_off, lambdas=[1e-6], auto_loo=False, fit_intercept=fi, chunk_size=32
        )
        xm = x_off.mean(axis=0, keepdims=True) if fi else np.zeros((1, d_t))
        ym = float(y_off.mean()) if fi else 0.0
        xc, yc = x_off - xm, y_off - ym
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        w_ref = vt.T @ ((s / (s * s + 1e-6)) * (u.T @ yc))
        filt_ref = (s * s) / (s * s + 1e-6)
        h_ref = (u * u) @ filt_ref + (1.0 / n_t if fi else 0.0)
        y_hat_ref = u @ (filt_ref * (u.T @ yc))
        mse_ref = float(np.mean((yc - y_hat_ref) ** 2))
        loo_ref = float(np.mean(((yc - y_hat_ref) / (1.0 - h_ref)) ** 2))
        w_rel = float(np.linalg.norm(res_off.weights.numpy() - w_ref) / np.linalg.norm(w_ref))
        assert w_rel < (1e-5 if fi else 1e-4)
        assert res_off.train_mse == pytest.approx(mse_ref, rel=1e-4)
        assert res_off.loo_mse is not None
        assert res_off.loo_mse == pytest.approx(loo_ref, rel=1e-4)
        assert json.dumps(res_off.to_json(), allow_nan=False)

    # H2 Dual QR + SVD fast path (d > 4*n): kappa = 1e12 and offset 1e8 + 1e-4 * Z
    n_w, d_w = 10, 80
    x_w_raw = rng.normal(size=(n_w, d_w))
    u_w, _, vt_w = np.linalg.svd(x_w_raw, full_matrices=False)
    s_w = np.geomspace(1.0, 1e-12, n_w)
    x_w = (u_w * s_w) @ vt_w
    y_w = rng.normal(size=(n_w,))
    res_dw = ridge_fit(x_w, y_w, lambdas=[0.0], auto_loo=False, fit_intercept=False)
    assert res_dw.solver_branch == "dual_woodbury"
    assert res_dw.train_mse < 1e-24
    u_r, s_r, vt_r = np.linalg.svd(x_w, full_matrices=False)
    w_ref_w = vt_r.T @ ((u_r.T @ y_w) / s_r)
    w_rel_w = float(np.linalg.norm(res_dw.weights.numpy() - w_ref_w) / np.linalg.norm(w_ref_w))
    assert w_rel_w < 1e-3
    assert json.dumps(res_dw.to_json(), allow_nan=False)

    x_w_off = 1e8 + 1e-4 * rng.normal(size=(n_w, d_w))
    y_w_off = rng.normal(size=(n_w,))
    res_dw_off = ridge_fit(x_w_off, y_w_off, lambdas=[1e-6], auto_loo=False, fit_intercept=False)
    u_o, s_o, vt_o = np.linalg.svd(x_w_off, full_matrices=False)
    w_ref_o = vt_o.T @ ((s_o / (s_o * s_o + 1e-6)) * (u_o.T @ y_w_off))
    assert (
        float(np.linalg.norm(res_dw_off.weights.numpy() - w_ref_o) / np.linalg.norm(w_ref_o)) < 1e-3
    )
    assert json.dumps(res_dw_off.to_json(), allow_nan=False)


def test_stream_ridge_fit_non_iterable_overflow_gcv_hat_and_branch() -> None:
    rng = np.random.default_rng(303)

    # M3: non-iterable factory raises FeedbackError(code="fb.invalid")
    with pytest.raises(FeedbackError) as exc_int:
        stream_ridge_fit(lambda: 42)  # type: ignore[arg-type,return-value]
    assert exc_int.value.code == "fb.invalid"

    with pytest.raises(FeedbackError) as exc_str:
        stream_ridge_fit(lambda: "not_batches")  # type: ignore[arg-type,return-value]
    assert exc_str.value.code == "fb.invalid"

    # M3 + L1: 1-pass GCV sets hat_diag_max=None and n < d reports solver_branch="primal_gram"
    x_small = rng.normal(size=(5, 12))
    y_small = rng.normal(size=(5,))
    res_1p = stream_ridge_fit(
        lambda: [(x_small, y_small)], lambdas=[1.0, 10.0], auto_loo=False, fit_intercept=True
    )
    assert res_1p.solver_branch == "primal_gram"
    assert res_1p.hat_diag_max is None
    assert res_1p.loo_mse is None
    assert res_1p.gcv_mse is not None
    assert json.dumps(res_1p.to_json(), allow_nan=False)

    res_2p = stream_ridge_fit(
        lambda: [(x_small, y_small)], lambdas=[1.0, 10.0], auto_loo=True, fit_intercept=True
    )
    assert res_2p.solver_branch == "primal_gram"
    assert res_2p.hat_diag_max is not None
    assert json.dumps(res_2p.to_json(), allow_nan=False)

    # M3: Y = 1e160 triggers zero RuntimeWarnings (raises clean fb.overflow or stays finite)
    x_ovf = rng.normal(size=(24, 4))
    y_ovf = rng.normal(size=(24,)) * 1e160
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FeedbackError) as exc_ovf:
            stream_ridge_fit(lambda: [(x_ovf, y_ovf)], lambdas=[1.0], auto_loo=True)
        assert exc_ovf.value.code == "fb.overflow"
        with pytest.raises(FeedbackError) as exc_ovf1:
            stream_ridge_fit(lambda: [(x_ovf, y_ovf)], lambdas=[1.0], auto_loo=False)
        assert exc_ovf1.value.code == "fb.overflow"
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


def test_rlda_fit_exact_loo_all_gammas_and_scale_invariance() -> None:
    rng = np.random.default_rng(198902)
    d = 6
    a_cov = rng.normal(size=(d, d))
    chol = np.linalg.cholesky(a_cov @ a_cov.T + 0.2 * np.eye(d))
    x_all = np.vstack(
        [
            rng.normal(size=(16, d)) @ chol.T + np.array([2.0, -1.0, 0.5, 0.0, 1.0, -0.5]),
            rng.normal(size=(14, d)) @ chol.T + np.array([-1.5, 1.2, -0.5, 1.0, -1.0, 0.5]),
            rng.normal(size=(12, d)) @ chol.T + np.array([0.0, -1.0, 2.0, -1.5, 0.5, 1.5]),
        ]
    )
    y_all = np.array([0] * 16 + [1] * 14 + [2] * 12, dtype=np.int64)
    n = len(y_all)

    # H3: Exact brute-force LOO agreement (< 1e-10) for EVERY gamma in [0, 1]
    for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
        res = rlda_fit(x_all, y_all, lambdas=[0.05], shrink_gamma=gamma, auto_loo=False)
        assert res.loo_nll is not None
        assert res.loo_accuracy is not None
        logits = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            ri = rlda_fit(
                x_all[mask], y_all[mask], lambdas=[0.05], shrink_gamma=gamma, auto_loo=False
            )
            logits[i] = ri.predict_logits(x_all[i : i + 1]).numpy()[0]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        bf_nll = float(-np.mean(log_p[np.arange(n), y_all]))
        bf_acc = float(np.mean(np.argmax(logits, axis=1) == y_all))
        assert res.loo_nll == pytest.approx(bf_nll, rel=1e-10, abs=1e-11)
        assert res.loo_accuracy == pytest.approx(bf_acc, abs=1e-12)
        assert json.dumps(res.to_json(), allow_nan=False)

    # H3: Scale invariance across 1e-10, 1e-100, and 1e160 (zero warnings, strict JSON)
    res_base = rlda_fit(x_all, y_all, auto_loo=True)
    assert json.dumps(res_base.to_json(), allow_nan=False)
    for scale in (1e-10, 1e-100, 1e160):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_s = rlda_fit(x_all * scale, y_all, auto_loo=True)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert res_s.best_shrink_gamma == res_base.best_shrink_gamma
        assert res_s.train_nll == pytest.approx(res_base.train_nll, rel=1e-10, abs=1e-11)
        assert res_s.loo_nll == pytest.approx(res_base.loo_nll, rel=1e-10, abs=1e-11)
        assert res_s.train_accuracy == pytest.approx(res_base.train_accuracy, abs=1e-12)
        assert res_s.loo_accuracy == pytest.approx(res_base.loo_accuracy, abs=1e-12)
        assert json.dumps(res_s.to_json(), allow_nan=False)


def test_multinomial_irls_fit_honest_converged_and_preconditioning() -> None:
    rng = np.random.default_rng(199204)
    n, d, k_cls = 120, 4, 3
    z = rng.normal(size=(n, d))
    y = np.argmax(z @ rng.normal(size=(d, k_cls)) + 0.5 * rng.normal(size=(n, k_cls)), axis=1)
    y_oh = np.zeros((n, k_cls), dtype=np.float64)
    y_oh[np.arange(n), y] = 1.0

    def _direct_unscaled_grad_norm(
        x_mat: np.ndarray, res: MultinomialIRLSResult, lam: float, fit_intercept: bool
    ) -> float:
        w_np = res.weights.numpy()
        logits = x_mat @ w_np
        if fit_intercept and res.bias is not None:
            logits = logits + res.bias.numpy()[None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        diff = probs - y_oh
        g_w = x_mat.T @ diff + lam * w_np
        g_w -= g_w.mean(axis=1, keepdims=True)
        if fit_intercept:
            g_b = diff.sum(axis=0, keepdims=True)
            g_b -= g_b.mean(axis=1, keepdims=True)
            g_full = np.vstack([g_w, g_b])
        else:
            g_full = g_w
        return float(np.linalg.norm(g_full, "fro"))

    # Exact unscaled gradient matches direct X.T @ (P - Y) + lam * W on non-converged iterates
    for x_chk, fi in (
        (z, True),
        (z, False),
        (1e-6 * z, True),
        (z[:, :3] * np.array([1e8, 1e-8, 1.0]), True),
        (np.column_stack([np.full(n, 1e10), z]), True),
        (1e10 * z, True),
    ):
        r_one = multinomial_irls_fit(x_chk, y, lam=1.0, max_iter=1, tol=1e-12, fit_intercept=fi)
        gn_dir = _direct_unscaled_grad_norm(x_chk, r_one, 1.0, fi)
        assert r_one.grad_norm == pytest.approx(gn_dir, rel=1e-10, abs=1e-12)
        assert r_one.converged == (r_one.grad_norm <= 1e-12)

    # Baseline Z
    res_base = multinomial_irls_fit(z, y, lam=1.0, max_iter=30, tol=1e-6, fit_intercept=True)
    assert res_base.converged is True
    assert res_base.grad_norm <= 1e-6
    assert _direct_unscaled_grad_norm(z, res_base, 1.0, True) <= 1e-6
    assert json.dumps(res_base.to_json(), allow_nan=False)

    # X = 1e6 + Z converges with converged=True and exact unscaled grad_norm <= 1e-6
    x_off = 1e6 + z
    res_off = multinomial_irls_fit(x_off, y, lam=1.0, max_iter=30, tol=1e-6, fit_intercept=True)
    assert res_off.converged is True
    assert res_off.grad_norm <= 1e-6
    assert res_off.final_objective == pytest.approx(res_base.final_objective, rel=1e-9, abs=1e-9)
    # Also verify direct raw unscaled gradient on 1e3 + Z (where float64 b has no 1e6 cancellation)
    res_1e3 = multinomial_irls_fit(1e3 + z, y, lam=1.0, max_iter=30, tol=1e-6, fit_intercept=True)
    assert res_1e3.converged is True
    assert res_1e3.grad_norm <= 1e-6
    assert _direct_unscaled_grad_norm(1e3 + z, res_1e3, 1.0, True) <= 1e-6
    assert json.dumps(res_off.to_json(), allow_nan=False)

    # Balanced col_scales eliminates H_0 conditioning blowup on 1e-10 * Z and 1e-6 * Z
    for tiny_scale in (1e-10, 1e-6):
        x_tiny = tiny_scale * z
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_tiny = multinomial_irls_fit(
                x_tiny, y, lam=1.0, max_iter=30, tol=1e-6, fit_intercept=True
            )
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        gn_tiny = _direct_unscaled_grad_norm(x_tiny, res_tiny, 1.0, True)
        assert res_tiny.converged is True
        assert res_tiny.grad_norm <= 1e-6
        assert gn_tiny <= 1e-6
        assert res_tiny.grad_norm == pytest.approx(gn_tiny, rel=1e-8, abs=1e-12)
        assert json.dumps(res_tiny.to_json(), allow_nan=False)

    # Constant 1e10 column + Z and mixed [1e8, 1e-8, 1.0] scales obey honest KKT convergence
    x_const10 = np.column_stack([np.full(n, 1e10), z])
    x_mixed = z[:, :3] * np.array([1e8, 1e-8, 1.0])
    for x_case in (x_const10, x_mixed):
        for tol_v in (1e-6, 1e-3):
            res_c = multinomial_irls_fit(
                x_case, y, lam=1.0, max_iter=30, tol=tol_v, fit_intercept=True
            )
            gn_c = _direct_unscaled_grad_norm(x_case, res_c, 1.0, True)
            assert res_c.converged == (res_c.grad_norm <= tol_v)
            assert res_c.converged == (gn_c <= tol_v)
            for t in range(len(res_c.objective_history) - 1):
                assert res_c.objective_history[t + 1] <= res_c.objective_history[t]
            assert json.dumps(res_c.to_json(), allow_nan=False)

    # X = 1e10 * Z: float64 ULP limits achievable unscaled gradient norm -> NEVER falsely
    # report converged=True when true unscaled grad_norm > tol; converges cleanly at tol=1e-3.
    x_big = 1e10 * z
    res_big = multinomial_irls_fit(x_big, y, lam=1.0, max_iter=30, tol=1e-6, fit_intercept=True)
    gn_big = _direct_unscaled_grad_norm(x_big, res_big, 1.0, True)
    assert gn_big > 1e-6
    assert res_big.grad_norm > 1e-6
    assert res_big.converged is False
    assert res_big.converged == (res_big.grad_norm <= 1e-6)
    for t in range(len(res_big.objective_history) - 1):
        assert res_big.objective_history[t + 1] <= res_big.objective_history[t]
    assert json.dumps(res_big.to_json(), allow_nan=False)

    res_big_ok = multinomial_irls_fit(x_big, y, lam=1.0, max_iter=30, tol=1e-3, fit_intercept=True)
    gn_big_ok = _direct_unscaled_grad_norm(x_big, res_big_ok, 1.0, True)
    assert res_big_ok.converged is True
    assert res_big_ok.grad_norm <= 1e-3
    assert gn_big_ok <= 1e-3
    for t in range(len(res_big_ok.objective_history) - 1):
        assert res_big_ok.objective_history[t + 1] <= res_big_ok.objective_history[t]
    assert json.dumps(res_big_ok.to_json(), allow_nan=False)

    # NEVER falsely set converged=True when stopped before tol
    res_short = multinomial_irls_fit(z, y, lam=1.0, max_iter=1, tol=1e-12, fit_intercept=True)
    assert res_short.converged is False
    assert res_short.grad_norm > 1e-12
    assert json.dumps(res_short.to_json(), allow_nan=False)

    # Strict zero-tolerance objective_history monotonicity across 40 seeds AND N=20,000
    for seed in range(40):
        rng_s = np.random.default_rng(seed)
        x_s = rng_s.normal(size=(200, 6))
        y_s = np.argmax(x_s @ rng_s.normal(size=(6, 4)) + 0.4 * rng_s.normal(size=(200, 4)), axis=1)
        res_s = multinomial_irls_fit(x_s, y_s, lam=0.5, max_iter=60, tol=1e-8, fit_intercept=True)
        assert res_s.converged is True
        assert res_s.grad_norm <= 1e-8
        for t in range(len(res_s.objective_history) - 1):
            assert res_s.objective_history[t + 1] <= res_s.objective_history[t]

    rng_large = np.random.default_rng(1)
    x_large = rng_large.normal(size=(20_000, 6))
    y_large = np.argmax(
        x_large @ rng_large.normal(size=(6, 3)) + 0.5 * rng_large.normal(size=(20_000, 3)),
        axis=1,
    )
    res_large = multinomial_irls_fit(
        x_large, y_large, lam=1.0, max_iter=80, tol=1e-6, fit_intercept=True
    )
    assert res_large.converged is True
    assert res_large.grad_norm <= 1e-6
    for t in range(len(res_large.objective_history) - 1):
        assert res_large.objective_history[t + 1] <= res_large.objective_history[t]
    assert json.dumps(res_large.to_json(), allow_nan=False)


def test_ridge_fit_tsqr_threshold_and_stream_1pass_chan_tsqr() -> None:
    rng = np.random.default_rng(202603)

    # 1. Tightened Primal Gram TSQR fallback (kappa >= 1e4 -> eig_min <= 1e-8 * eig_max)
    # eliminates the old 1e-5 accuracy cliff at kappa ~ 9e5.
    n_k, d_k = 120, 4
    u_k, _, vt_k = np.linalg.svd(rng.normal(size=(n_k, d_k)), full_matrices=False)
    w_k = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    for kappa in (1e5, 9e5):
        s_k = np.geomspace(1.0, 1.0 / kappa, d_k)
        x_k = (u_k * s_k) @ vt_k
        y_k = x_k @ w_k
        res_k = ridge_fit(
            x_k, y_k, lambdas=[0.0], auto_loo=False, fit_intercept=False, chunk_size=32
        )
        w_rel_k = float(np.linalg.norm(res_k.weights.numpy() - w_k) / np.linalg.norm(w_k))
        assert w_rel_k < 1e-9
        assert res_k.train_mse < 1e-24

    # 2. Strictly 1-pass streaming Chan-TSQR on ill-conditioned X * [1, 1e-9, 1e-9, 1e-9]
    x_ill = rng.normal(size=(120, 4)) * np.array([1.0, 1e-9, 1e-9, 1e-9])
    w_true = np.array([1.0, 1e8, -2e8, 3e8], dtype=np.float64)
    y_ill = x_ill @ w_true
    passes_ill = 0

    def _fac_ill() -> list[tuple[np.ndarray, np.ndarray]]:
        nonlocal passes_ill
        passes_ill += 1
        return [(x_ill[i : i + 32], y_ill[i : i + 32]) for i in range(0, 120, 32)]

    res_ill = stream_ridge_fit(_fac_ill, lambdas=[0.0], auto_loo=False, fit_intercept=False)
    assert passes_ill == 1
    assert res_ill.loo_mse is None
    assert res_ill.hat_diag_max is None
    w_rel_ill = float(np.linalg.norm(res_ill.weights.numpy() - w_true) / np.linalg.norm(w_true))
    assert w_rel_ill < 1e-12
    assert res_ill.train_mse < 1e-24
    assert json.dumps(res_ill.to_json(), allow_nan=False)

    # 3. Strictly 1-pass streaming Chan-TSQR on offset-heavy X = 1e8 + 1e-4 * Z
    #    for BOTH fit_intercept=False and fit_intercept=True, matching Thin SVD cleanly.
    z_off = rng.normal(size=(120, 4))
    x_off = 1e8 + 1e-4 * z_off
    y_off = z_off @ np.array([1.0, -2.0, 0.5, 3.0]) + 5.0
    for fi in (False, True):
        passes_off = 0

        def _fac_off() -> list[tuple[np.ndarray, np.ndarray]]:
            nonlocal passes_off
            passes_off += 1
            return [(x_off[i : i + 32], y_off[i : i + 32]) for i in range(0, 120, 32)]

        res_off = stream_ridge_fit(_fac_off, lambdas=[1e-6], auto_loo=False, fit_intercept=fi)
        assert passes_off == 1
        assert res_off.loo_mse is None
        assert res_off.hat_diag_max is None
        xm = x_off.mean(axis=0, keepdims=True) if fi else np.zeros((1, 4))
        ym = float(y_off.mean()) if fi else 0.0
        xc, yc = x_off - xm, y_off - ym
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        w_ref = vt.T @ ((s / (s * s + 1e-6)) * (u.T @ yc))
        f_ref = (s * s) / (s * s + 1e-6)
        mse_ref = float(np.mean((yc - u @ (f_ref * (u.T @ yc))) ** 2))
        dof_ref = float(np.sum(f_ref) + (1.0 if fi else 0.0))
        gcv_ref = mse_ref / ((1.0 - dof_ref / 120.0) ** 2)
        w_rel = float(np.linalg.norm(res_off.weights.numpy() - w_ref) / np.linalg.norm(w_ref))
        assert w_rel < 1e-4
        assert res_off.train_mse == pytest.approx(mse_ref, rel=1e-4)
        assert res_off.gcv_mse is not None
        assert res_off.gcv_mse == pytest.approx(gcv_ref, rel=1e-4)
        assert res_off.effective_dof == pytest.approx(dof_ref, rel=1e-4)
        assert json.dumps(res_off.to_json(), allow_nan=False)

    # 4. Wide multi-batch with leading zero columns + fit_intercept=True matches Thin SVD exactly
    x_wide = np.column_stack([np.zeros((4, 2)), rng.normal(size=(4, 3))])
    y_wide = rng.normal(size=(4, 2))
    res_wide = stream_ridge_fit(
        lambda: [(x_wide[:2], y_wide[:2]), (x_wide[2:], y_wide[2:])],
        lambdas=[0.5],
        auto_loo=False,
        fit_intercept=True,
    )
    ref_wide = ridge_fit(x_wide, y_wide, lambdas=[0.5], auto_loo=False, fit_intercept=True)
    np.testing.assert_allclose(
        res_wide.weights.numpy(), ref_wide.weights.numpy(), rtol=1e-12, atol=1e-12
    )
    assert res_wide.train_mse == pytest.approx(ref_wide.train_mse, rel=1e-12, abs=1e-12)

    # 5. Bounded O((d+k)^2 + B(d+k)) peak RAM on streaming generator (N=80k, d=16, B=1000)
    def _stream_ram() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        r_loc = np.random.default_rng(99)
        w_loc = r_loc.normal(size=(16, 2))
        for _ in range(80):
            xb = r_loc.normal(size=(1000, 16))
            yb = xb @ w_loc + 0.1 * r_loc.normal(size=(1000, 2))
            yield (xb, yb)

    tracemalloc.start()
    try:
        res_ram = stream_ridge_fit(
            _stream_ram,
            lambdas=[0.1, 1.0],
            auto_loo=False,
            fit_intercept=True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 4_000_000
    assert res_ram.n_samples == 80_000
    assert res_ram.train_mse < 0.02
    assert json.dumps(res_ram.to_json(), allow_nan=False)

    # 6. Degenerate zero-dof-denominator GCV returns None (not 0.0), matching ridge_fit:
    #    (a) n=1, d=3, fit_intercept=True (y_eff_scale == 0 and eff_dof == n == 1)
    x_one = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    y_one = np.array([4.0], dtype=np.float64)
    res_one_stream = stream_ridge_fit(
        lambda: [(x_one, y_one)], lambdas=[1.0], fit_intercept=True, auto_loo=False
    )
    res_one_mem = ridge_fit(x_one, y_one, lambdas=[1.0], fit_intercept=True, auto_loo=False)
    assert res_one_mem.gcv_mse is None
    assert res_one_stream.gcv_mse is None
    assert json.dumps(res_one_stream.to_json(), allow_nan=False)

    #    (b) n=4, d=5, Y=zeros((4, 2)), lam=0.0, fit_intercept=False
    #        (y_eff_scale == 0 and eff_dof == n == 4)
    x_deg = rng.normal(size=(4, 5))
    y_deg = np.zeros((4, 2), dtype=np.float64)
    res_deg_stream = stream_ridge_fit(
        lambda: [(x_deg[:2], y_deg[:2]), (x_deg[2:], y_deg[2:])],
        lambdas=[0.0],
        fit_intercept=False,
        auto_loo=False,
    )
    res_deg_mem = ridge_fit(x_deg, y_deg, lambdas=[0.0], fit_intercept=False, auto_loo=False)
    assert res_deg_mem.gcv_mse is None
    assert res_deg_stream.gcv_mse is None
    assert json.dumps(res_deg_stream.to_json(), allow_nan=False)
