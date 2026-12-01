"""Closed-form gradient-free weight solvers: Woodbury/SVD ridge regression with exact PRESS/LOO
regularization selection, AlphaEdit null-space-projected updates, and exact dyadic-rational
Bareiss fitting in Q.

All solvers run strictly under ``torch.no_grad()`` (zero autograd / backpropagation), return
frozen dataclasses with canonical JSON ``to_json()``, and are off-POSIX safe (zero imports of
``arah.store`` or ``fcntl``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah._exact import _FLOAT_FORMATS, Dyadic
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.errors import ClaimError, CompressionError, EvalError, FeedbackError
from arah.eval.shift import linear_smoother_null_r2, loo_leverage_residuals
from arah.tensor_id import dtype_name

__all__ = [
    "ExactRationalFitResult",
    "NullSpaceFitResult",
    "RidgeFitResult",
    "exact_rational_ridge_fit",
    "null_space_fit",
    "ridge_fit",
]

_SUPPORTED_TARGET_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float64, torch.float32, torch.float16, torch.bfloat16}
)
_MAX_EXACT_HAT_N = 2048


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise FeedbackError(
            f"{name} must be a bool, got {type(value).__name__}",
            code="fb.invalid",
        )
    return value


def _check_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise FeedbackError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code="fb.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise FeedbackError(
            f"{name} overflows float64, got {value!r}",
            code="fb.overflow",
        ) from exc
    if not math.isfinite(out):
        raise FeedbackError(f"{name} must be finite, got {value!r}", code="fb.nonfinite")
    return _canonical_zero(out)


def _check_nonneg_float(value: object, name: str) -> float:
    x = _check_finite_float(value, name)
    if x < 0.0:
        raise FeedbackError(f"{name} must be >= 0, got {x!r}", code="fb.invalid")
    return x


def _check_pos_float(value: object, name: str) -> float:
    x = _check_finite_float(value, name)
    if x <= 0.0:
        raise FeedbackError(f"{name} must be > 0, got {x!r}", code="fb.invalid")
    return x


def _check_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise FeedbackError(
            f"{name} must be a positive int, got {type(value).__name__}",
            code="fb.invalid",
        )
    n = int(value)
    if n < 1:
        raise FeedbackError(f"{name} must be >= 1, got {n!r}", code="fb.invalid")
    return n


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, torch.Tensor):
        return obj.dtype == torch.bool
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_f64_array(values: object, name: str) -> NDArray[np.float64]:
    if isinstance(values, str | bytes):
        raise FeedbackError(
            f"{name} must be a numeric tensor/array/sequence, got {type(values).__name__}",
            code="fb.invalid",
        )
    if _contains_bool(values):
        raise FeedbackError(f"{name} must not contain bool values", code="fb.invalid")
    if isinstance(values, torch.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch.bool or t.is_complex():
            raise FeedbackError(
                f"{name} must be real numeric (not bool/complex), got {t.dtype}",
                code="fb.invalid",
            )
        if t.ndim == 0:
            raise FeedbackError(f"{name} must not be a 0-D scalar tensor", code="fb.invalid")
        arr = t.to(torch.float64).numpy()
    else:
        try:
            raw = np.asarray(values)
        except (ValueError, TypeError) as exc:
            raise FeedbackError(
                f"{name} could not be converted to a numeric array: {exc}",
                code="fb.invalid",
            ) from exc
        if raw.ndim == 0:
            raise FeedbackError(f"{name} must not be a 0-D scalar array", code="fb.invalid")
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise FeedbackError(
                f"{name} must contain finite real numeric values, got dtype {raw.dtype}",
                code="fb.invalid",
            )
        try:
            arr = raw.astype(np.float64, copy=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise FeedbackError(
                f"{name} overflows or cannot convert to float64: {exc}",
                code="fb.overflow",
            ) from exc
    if arr.size == 0:
        raise FeedbackError(f"{name} must be non-empty", code="fb.invalid")
    if not bool(np.all(np.isfinite(arr))):
        raise FeedbackError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="fb.nonfinite",
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_2d_matrix(values: object, name: str) -> NDArray[np.float64]:
    arr = _to_f64_array(values, name)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise FeedbackError(
            f"{name} must be a non-empty 2-D matrix, got shape {arr.shape}",
            code="fb.invalid",
        )
    return arr


def _as_targets(values: object, name: str, expected_rows: int) -> tuple[NDArray[np.float64], bool]:
    arr = _to_f64_array(values, name)
    if arr.ndim == 1:
        if arr.shape[0] != expected_rows:
            raise FeedbackError(
                f"{name} length ({arr.shape[0]}) must match X rows ({expected_rows})",
                code="fb.invalid",
            )
        return arr[:, None], True
    if arr.ndim == 2:
        if arr.shape[0] != expected_rows or arr.shape[1] < 1:
            raise FeedbackError(
                f"{name} shape {arr.shape} must have {expected_rows} rows and >= 1 column",
                code="fb.invalid",
            )
        return arr, False
    raise FeedbackError(
        f"{name} must be 1-D or 2-D, got shape {arr.shape}",
        code="fb.invalid",
    )


def _check_lambda_grid(lambdas: object) -> list[float]:
    if isinstance(lambdas, bool | np.bool_):
        raise FeedbackError("lambdas must not be bool", code="fb.invalid")
    if isinstance(lambdas, int | float | np.integer | np.floating):
        return [_check_nonneg_float(lambdas, "lambdas")]
    if isinstance(lambdas, str | bytes) or not isinstance(lambdas, Sequence | np.ndarray):
        raise FeedbackError(
            f"lambdas must be a non-negative float or sequence of floats, "
            f"got {type(lambdas).__name__}",
            code="fb.invalid",
        )
    if isinstance(lambdas, np.ndarray) and lambdas.ndim != 1:
        raise FeedbackError(
            f"lambdas ndarray must be 1-D, got shape {lambdas.shape}",
            code="fb.invalid",
        )
    out = [_check_nonneg_float(v, f"lambdas[{i}]") for i, v in enumerate(lambdas)]
    if not out:
        raise FeedbackError("lambdas must be non-empty", code="fb.invalid")
    return out


# --------------------------------------------------- 1. Woodbury/SVD Ridge Fit with Exact LOO


@dataclass(frozen=True)
class RidgeFitResult:
    """Closed-form ridge regression result with exact PRESS/LOO and smoother diagnostics."""

    weights: torch.Tensor
    intercept: torch.Tensor | None
    best_lambda: float
    train_mse: float
    loo_mse: float | None
    effective_dof: float
    null_r2_floor: float
    hat_diag_max: float
    n_samples: int
    n_features: int
    n_targets: int
    solver_branch: Literal["primal", "dual_woodbury"]
    candidate_lambdas: tuple[float, ...]
    candidate_loo_mses: tuple[float | None, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "best_lambda": self.best_lambda,
            "candidate_lambdas": list(self.candidate_lambdas),
            "candidate_loo_mses": list(self.candidate_loo_mses),
            "effective_dof": self.effective_dof,
            "hat_diag_max": self.hat_diag_max,
            "intercept": None if self.intercept is None else self.intercept.tolist(),
            "loo_mse": self.loo_mse,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "n_targets": self.n_targets,
            "null_r2_floor": self.null_r2_floor,
            "solver_branch": self.solver_branch,
            "train_mse": self.train_mse,
            "weights": self.weights.tolist(),
        }


def _evaluate_ridge_candidate(
    u: NDArray[np.float64],
    s: NDArray[np.float64],
    s2: NDArray[np.float64],
    uty: NDArray[np.float64],
    y_orig: NDArray[np.float64],
    y_mean: NDArray[np.float64] | None,
    lam: float,
    fit_intercept: bool,
    s_max: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float | None, float]:
    n = y_orig.shape[0]
    if lam == 0.0:
        tol = max(n, s.size) * 2.220446049250313e-16 * s_max if s_max > 0.0 else 0.0
        filt = np.where(s > tol, 1.0, 0.0)
    else:
        filt = s2 / (s2 + lam)

    y_hat_w = u @ (filt[:, None] * uty)
    hat_diag_w = (u * u) @ filt
    if fit_intercept:
        assert y_mean is not None
        y_hat = y_hat_w + y_mean
        hat_diag = hat_diag_w + (1.0 / float(n))
    else:
        y_hat = y_hat_w
        hat_diag = hat_diag_w

    hat_diag = np.clip(hat_diag, 0.0, 1.0)
    hat_diag_max = _canonical_zero(float(np.max(hat_diag)))

    raw_res = y_orig - y_hat
    train_mse = _canonical_zero(
        math.fsum((raw_res * raw_res).ravel().tolist()) / float(raw_res.size)
    )

    loo_mse: float | None = None
    if hat_diag_max < 1.0 - 1e-12:
        col_loos: list[float] = []
        singular = False
        for c in range(y_orig.shape[1]):
            try:
                loo_res = loo_leverage_residuals(y_orig[:, c], y_hat[:, c], hat_diag)
            except EvalError:
                singular = True
                break
            col_loos.append(loo_res.loo_mse)
        if not singular:
            loo_mse = _canonical_zero(math.fsum(col_loos) / float(len(col_loos)))

    return filt, hat_diag, train_mse, loo_mse, hat_diag_max


def ridge_fit(
    X: Any,
    Y: Any,
    *,
    lambdas: float | Sequence[float] | None = None,
    auto_loo: bool = True,
    fit_intercept: bool = False,
) -> RidgeFitResult:
    """Closed-form float64 SVD/Woodbury ridge regression with exact PRESS/LOO selection.

    Automatically operates in dimension ``min(n, d)`` via thin SVD (mathematically equivalent to
    primal ``(X^T X + lam I)^{-1} X^T Y`` when ``n >= d`` and Woodbury dual
    ``X^T (X X^T + lam I)^{-1} Y`` when ``n < d``). Reuses
    :func:`arah.eval.shift.loo_leverage_residuals` and
    :func:`arah.eval.shift.linear_smoother_null_r2`.
    """
    _check_bool(auto_loo, "auto_loo")
    _check_bool(fit_intercept, "fit_intercept")
    x_arr = _as_2d_matrix(X, "X")
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_arr, y_was_1d = _as_targets(Y, "Y", n)
    k = int(y_arr.shape[1])

    with torch.no_grad():
        if fit_intercept:
            x_mean = np.mean(x_arr, axis=0, keepdims=True)
            y_mean = np.mean(y_arr, axis=0, keepdims=True)
            x_work = x_arr - x_mean
            y_work = y_arr - y_mean
        else:
            x_mean = None
            y_mean = None
            x_work = x_arr
            y_work = y_arr

        u, s, vt = np.linalg.svd(x_work, full_matrices=False)
        s2 = s * s
        s_max = float(s[0]) if s.size > 0 else 0.0
        uty = u.T @ y_work

        if lambdas is None:
            if s_max == 0.0:
                cand_lams = [1.0]
            elif auto_loo:
                s2_max = s_max * s_max
                cand_lams = [
                    _canonical_zero(float(v))
                    for v in np.geomspace(1e-6 * s2_max, 1e2 * s2_max, num=25).tolist()
                ]
            else:
                cand_lams = [_canonical_zero(max(1e-12, 1e-4 * s_max * s_max))]
        else:
            cand_lams = _check_lambda_grid(lambdas)

        eval_lams = cand_lams if auto_loo else [cand_lams[0]]
        cand_loos: list[float | None] = []
        best_idx: int | None = None
        best_loo_val = math.inf
        best_pack: (
            tuple[NDArray[np.float64], NDArray[np.float64], float, float | None, float] | None
        ) = None

        for idx, lam in enumerate(eval_lams):
            pack = _evaluate_ridge_candidate(
                u, s, s2, uty, y_arr, y_mean, lam, fit_intercept, s_max
            )
            loo_val = pack[3]
            cand_loos.append(loo_val)
            if auto_loo:
                if loo_val is not None and loo_val < best_loo_val:
                    best_loo_val = loo_val
                    best_idx = idx
                    best_pack = pack
            else:
                best_idx = 0
                best_pack = pack

        if best_idx is None or best_pack is None:
            raise FeedbackError(
                "all candidate lambdas produced singular LOO leverage (H_ii >= 1.0)",
                code="fb.singular",
                hint="provide strictly positive lambdas or set auto_loo=False",
            )

        best_lam = eval_lams[best_idx]
        filt_star, _, train_mse, loo_mse, hat_diag_max = best_pack

        # Compute closed-form weights W = V diag(s / (s^2 + lam)) U^T Y
        if best_lam == 0.0:
            tol = max(n, s.size) * 2.220446049250313e-16 * s_max if s_max > 0.0 else 0.0
            inv_s = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
        else:
            inv_s = s / (s2 + best_lam)

        w_np = vt.T @ (inv_s[:, None] * uty)
        w_np = np.where(w_np == 0.0, 0.0, w_np)

        intercept_tensor: torch.Tensor | None = None
        if fit_intercept:
            assert x_mean is not None
            assert y_mean is not None
            b_np = (y_mean - x_mean @ w_np).reshape(k)
            b_np = np.where(b_np == 0.0, 0.0, b_np)
            intercept_tensor = torch.from_numpy(b_np.reshape(()) if y_was_1d else b_np.copy()).to(
                torch.float64
            )

        eff_dof = _canonical_zero(math.fsum(filt_star.tolist()) + (1.0 if fit_intercept else 0.0))

        # Reuse arah.eval.shift.linear_smoother_null_r2 directly for moderate n; exact spectral
        # identity tr(H^T H)/n for very large n to keep memory bounded.
        if n <= _MAX_EXACT_HAT_N:
            h_mat = (u * filt_star[None, :]) @ u.T
            if fit_intercept:
                h_mat = h_mat + (1.0 / float(n))
            null_r2 = _canonical_zero(linear_smoother_null_r2(h_mat))
        else:
            f_sq = math.fsum((filt_star * filt_star).tolist()) + (1.0 if fit_intercept else 0.0)
            null_r2 = _canonical_zero(f_sq / float(n))

        w_out = w_np.reshape(d) if y_was_1d else w_np
        weights_tensor = torch.from_numpy(w_out.copy()).to(torch.float64)

    branch: Literal["primal", "dual_woodbury"] = "primal" if n >= d else "dual_woodbury"
    return RidgeFitResult(
        weights=weights_tensor,
        intercept=intercept_tensor,
        best_lambda=_canonical_zero(best_lam),
        train_mse=train_mse,
        loo_mse=loo_mse,
        effective_dof=eff_dof,
        null_r2_floor=null_r2,
        hat_diag_max=hat_diag_max,
        n_samples=n,
        n_features=d,
        n_targets=k,
        solver_branch=branch,
        candidate_lambdas=tuple(_canonical_zero(v) for v in eval_lams),
        candidate_loo_mses=tuple(cand_loos),
    )


# --------------------------------------------------- 2. AlphaEdit Null-Space-Projected Fit


@dataclass(frozen=True)
class NullSpaceFitResult:
    """Closed-form AlphaEdit null-space-projected or Tikhonov-damped weight update."""

    delta_w: torch.Tensor
    edit_residual_fro: float
    edit_relative_residual: float
    preserve_drift_fro: float
    preserve_drift_max: float
    null_projection_rank: int
    used_exact_null_projection: bool
    lam: float
    eps: float
    d_out: int
    d_in: int
    n_edit_keys: int
    n_preserve_keys: int

    def to_json(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "d_out": self.d_out,
            "delta_w": self.delta_w.tolist(),
            "edit_relative_residual": self.edit_relative_residual,
            "edit_residual_fro": self.edit_residual_fro,
            "eps": self.eps,
            "lam": self.lam,
            "n_edit_keys": self.n_edit_keys,
            "n_preserve_keys": self.n_preserve_keys,
            "null_projection_rank": self.null_projection_rank,
            "preserve_drift_fro": self.preserve_drift_fro,
            "preserve_drift_max": self.preserve_drift_max,
            "used_exact_null_projection": self.used_exact_null_projection,
        }


def _solve_tikhonov_delta_w(
    k_edit: NDArray[np.float64],
    r_target: NDArray[np.float64],
    k_preserve: NDArray[np.float64],
    lam: float,
    eps: float,
) -> NDArray[np.float64]:
    d_in = k_edit.shape[0]
    gram = k_edit @ k_edit.T + lam * (k_preserve @ k_preserve.T) + eps * np.eye(d_in)
    # Solve gram @ X = (r_target @ k_edit.T).T using symmetric positive definite solver
    rhs_t = k_edit @ r_target.T
    try:
        sol_t = np.linalg.solve(gram, rhs_t)
    except np.linalg.LinAlgError:
        sol_t, *_ = np.linalg.lstsq(gram, rhs_t, rcond=None)
    return sol_t.T


def null_space_fit(
    K_edit: Any,
    R_target: Any,
    K_preserve: Any,
    *,
    lam: float = 1.0,
    auto_loo: bool = False,
    max_null_drift: float | None = None,
    eps: float = 1e-8,
    exact_null: bool | None = None,
) -> NullSpaceFitResult:
    """AlphaEdit / Woodbury closed-form null-space-projected weight update.

    Solves ``min_{DeltaW} ||DeltaW K_edit - R_target||_F^2 + lam ||DeltaW K_preserve||_F^2
    + eps ||DeltaW||_F^2``. When ``K_preserve`` has a non-trivial exact null space (and
    ``lam > 0`` and ``P_null K_edit`` is non-zero), projects onto ``P_null = U_null U_null^T``
    so ``DeltaW K_preserve == 0`` to machine precision; otherwise solves the Tikhonov-damped
    normal system directly. Raises :class:`FeedbackError` (``fb.null_drift_exceeded``) when
    ``preserve_drift_fro > max_null_drift``.
    """
    k_e = _as_2d_matrix(K_edit, "K_edit")
    r_t = _as_2d_matrix(R_target, "R_target")
    k_p = _as_2d_matrix(K_preserve, "K_preserve")

    d_in, m_edit = int(k_e.shape[0]), int(k_e.shape[1])
    d_out, m_edit_r = int(r_t.shape[0]), int(r_t.shape[1])
    d_in_p, m_pres = int(k_p.shape[0]), int(k_p.shape[1])

    if m_edit_r != m_edit:
        raise FeedbackError(
            f"R_target columns ({m_edit_r}) must match K_edit columns ({m_edit})",
            code="fb.invalid",
        )
    if d_in_p != d_in:
        raise FeedbackError(
            f"K_preserve rows ({d_in_p}) must match K_edit rows ({d_in})",
            code="fb.invalid",
        )

    lam_f = _check_nonneg_float(lam, "lam")
    eps_f = _check_pos_float(eps, "eps")
    _check_bool(auto_loo, "auto_loo")
    if exact_null is not None:
        _check_bool(exact_null, "exact_null")
    max_drift = (
        None if max_null_drift is None else _check_nonneg_float(max_null_drift, "max_null_drift")
    )

    with torch.no_grad():
        # Compute full left singular vectors of K_preserve to identify exact null space
        u_p, s_p, _ = np.linalg.svd(k_p, full_matrices=True)
        s_p_max = float(s_p[0]) if s_p.size > 0 else 0.0
        tol_p = max(d_in, m_pres) * 2.220446049250313e-16 * s_p_max if s_p_max > 0.0 else 0.0
        rank_p = int(np.sum(s_p > tol_p))
        null_rank = d_in - rank_p

        u_null = u_p[:, rank_p:]  # shape (d_in, null_rank)
        k_tilde = u_null.T @ k_e if null_rank > 0 else np.empty((0, m_edit), dtype=np.float64)
        k_e_norm = float(np.linalg.norm(k_e, ord="fro"))
        k_tilde_norm = float(np.linalg.norm(k_tilde, ord="fro")) if null_rank > 0 else 0.0

        can_exact_null = (
            null_rank > 0 and lam_f > 0.0 and (k_e_norm == 0.0 or k_tilde_norm > 1e-12 * k_e_norm)
        )
        if exact_null is True:
            if null_rank == 0:
                raise FeedbackError(
                    "exact_null=True requested, but K_preserve has full row rank (null_rank=0)",
                    code="fb.singular",
                    hint=(
                        "set exact_null=False or exact_null=None to use Tikhonov-damped projection"
                    ),
                )
            use_exact_null = True
        elif exact_null is False:
            use_exact_null = False
        else:
            use_exact_null = can_exact_null

        chosen_eps = eps_f
        chosen_lam = lam_f

        if use_exact_null:
            # Solve min_A ||A K_tilde - R_target||_F^2 + eps ||A||_F^2, then DeltaW = A U_null^T.
            # Transpose to ridge_fit: min_{A^T} ||K_tilde^T A^T - R_target^T||_F^2 + eps ||A^T||_F^2
            if auto_loo and m_edit >= 2:
                try:
                    rf = ridge_fit(k_tilde.T, r_t.T, auto_loo=True, fit_intercept=False)
                    a_mat = rf.weights.numpy().T
                    chosen_eps = rf.best_lambda
                except FeedbackError:
                    rf = ridge_fit(
                        k_tilde.T, r_t.T, lambdas=[eps_f], auto_loo=False, fit_intercept=False
                    )
                    a_mat = rf.weights.numpy().T
            else:
                rf = ridge_fit(
                    k_tilde.T, r_t.T, lambdas=[eps_f], auto_loo=False, fit_intercept=False
                )
                a_mat = rf.weights.numpy().T
            delta_w_np = a_mat @ u_null.T
        else:
            if auto_loo and m_edit >= 2:
                base_lams = (
                    [lam_f * factor for factor in (1e-2, 1e-1, 1.0, 1e1, 1e2)]
                    if lam_f > 0.0
                    else [0.0, 1e-4, 1e-2, 1.0]
                )
                best_loo = math.inf
                best_dw: NDArray[np.float64] | None = None
                best_l = lam_f
                for cand_l in base_lams:
                    dw_cand = _solve_tikhonov_delta_w(k_e, r_t, k_p, cand_l, eps_f)
                    gram = k_e @ k_e.T + cand_l * (k_p @ k_p.T) + eps_f * np.eye(d_in)
                    try:
                        h_edit = k_e.T @ np.linalg.solve(gram, k_e)
                    except np.linalg.LinAlgError:
                        continue
                    h_diag = np.diag(h_edit)
                    if float(np.max(h_diag)) >= 1.0 - 1e-12:
                        continue
                    y_hat_e = dw_cand @ k_e
                    col_loos: list[float] = []
                    ok = True
                    for r_idx in range(d_out):
                        try:
                            lr = loo_leverage_residuals(r_t[r_idx], y_hat_e[r_idx], h_diag)
                        except EvalError:
                            ok = False
                            break
                        col_loos.append(lr.loo_mse)
                    if ok:
                        mean_loo = math.fsum(col_loos) / float(len(col_loos))
                        if mean_loo < best_loo:
                            best_loo = mean_loo
                            best_dw = dw_cand
                            best_l = cand_l
                if best_dw is not None:
                    delta_w_np = best_dw
                    chosen_lam = best_l
                else:
                    delta_w_np = _solve_tikhonov_delta_w(k_e, r_t, k_p, lam_f, eps_f)
            else:
                delta_w_np = _solve_tikhonov_delta_w(k_e, r_t, k_p, lam_f, eps_f)

        delta_w_np = np.where(delta_w_np == 0.0, 0.0, delta_w_np)
        edit_res = delta_w_np @ k_e - r_t
        edit_res_fro = _canonical_zero(float(np.linalg.norm(edit_res, ord="fro")))
        r_norm = float(np.linalg.norm(r_t, ord="fro"))
        edit_rel_res = _canonical_zero(edit_res_fro / r_norm if r_norm > 0.0 else edit_res_fro)

        pres_drift = delta_w_np @ k_p
        pres_drift_fro = _canonical_zero(float(np.linalg.norm(pres_drift, ord="fro")))
        pres_drift_max = _canonical_zero(float(np.max(np.abs(pres_drift))))

        if max_drift is not None and pres_drift_fro > max_drift:
            raise FeedbackError(
                f"null-space preservation drift {pres_drift_fro:.6g} exceeds "
                f"max_null_drift={max_drift:.6g}",
                code="fb.null_drift_exceeded",
                hint="increase lam, reduce edit scope, or collect more null-space dimensions",
            )

        dw_tensor = torch.from_numpy(delta_w_np.copy()).to(torch.float64)

    return NullSpaceFitResult(
        delta_w=dw_tensor,
        edit_residual_fro=edit_res_fro,
        edit_relative_residual=edit_rel_res,
        preserve_drift_fro=pres_drift_fro,
        preserve_drift_max=pres_drift_max,
        null_projection_rank=null_rank,
        used_exact_null_projection=use_exact_null,
        lam=_canonical_zero(chosen_lam),
        eps=_canonical_zero(chosen_eps),
        d_out=d_out,
        d_in=d_in,
        n_edit_keys=m_edit,
        n_preserve_keys=m_pres,
    )


# ----------------------------------------- 3. Moonshot M2: Exact-Fit in Dyadic Rationals Q


@dataclass(frozen=True)
class ExactRationalFitResult:
    """Exact dyadic-rational ridge regression solution in Q with single final rounding."""

    weights: torch.Tensor
    exact_weights_num: tuple[Any, ...]
    exact_weights_den: tuple[Any, ...]
    exact_residual_sq_num: int
    exact_residual_sq_den: int
    exact_cast_gap_max_num: int
    exact_cast_gap_max_den: int
    float_cast_gap: WeightGapCertificate
    target_dtype: str
    lam_num: int
    lam_den: int
    n_samples: int
    n_features: int
    n_targets: int
    certificate_digest: str

    def to_json(self) -> dict[str, Any]:
        def _to_lists(obj: Any) -> Any:
            if isinstance(obj, tuple):
                return [_to_lists(x) for x in obj]
            return obj

        return {
            "certificate_digest": self.certificate_digest,
            "exact_cast_gap_max_den": self.exact_cast_gap_max_den,
            "exact_cast_gap_max_num": self.exact_cast_gap_max_num,
            "exact_residual_sq_den": self.exact_residual_sq_den,
            "exact_residual_sq_num": self.exact_residual_sq_num,
            "exact_weights_den": _to_lists(self.exact_weights_den),
            "exact_weights_num": _to_lists(self.exact_weights_num),
            "float_cast_gap": self.float_cast_gap.to_json(),
            "lam_den": self.lam_den,
            "lam_num": self.lam_num,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "n_targets": self.n_targets,
            "target_dtype": self.target_dtype,
            "weights": self.weights.to(torch.float64).tolist(),
        }


def _scalar_to_exact_fraction(value: object, name: str) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating):
        raise FeedbackError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code="fb.invalid",
        )
    if isinstance(value, int | np.integer):
        return Fraction(int(value))
    if isinstance(value, float | np.floating):
        fv = float(value)
        if not math.isfinite(fv):
            raise FeedbackError(f"{name} must be finite, got {fv!r}", code="fb.nonfinite")
        try:
            return Dyadic.from_float(fv).to_fraction()
        except CompressionError as exc:
            raise FeedbackError(str(exc), code="fb.nonfinite") from exc
    raise FeedbackError(
        f"{name} must be a finite real number or Fraction, got {type(value).__name__}",
        code="fb.invalid",
    )


def _to_exact_fraction_matrix(
    values: object, name: str, *, allow_1d: bool = False
) -> tuple[list[list[Fraction]], bool]:
    if isinstance(values, str | bytes):
        raise FeedbackError(
            f"{name} must be a numeric tensor/array/sequence, got {type(values).__name__}",
            code="fb.invalid",
        )
    if _contains_bool(values):
        raise FeedbackError(f"{name} must not contain bool values", code="fb.invalid")

    if isinstance(values, torch.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch.bool or t.is_complex():
            raise FeedbackError(
                f"{name} must be real numeric (not bool/complex), got {t.dtype}",
                code="fb.invalid",
            )
        if t.ndim == 0 or t.numel() == 0:
            raise FeedbackError(
                f"{name} must be a non-empty 1-D/2-D tensor, got shape {tuple(t.shape)}",
                code="fb.invalid",
            )
        if t.ndim == 1:
            if not allow_1d:
                raise FeedbackError(f"{name} must be 2-D, got 1-D", code="fb.invalid")
            raw_list = t.to(torch.float64).tolist() if t.is_floating_point() else t.tolist()
            return [
                [_scalar_to_exact_fraction(v, f"{name}[{i}]")] for i, v in enumerate(raw_list)
            ], True
        if t.ndim == 2:
            raw_rows = t.to(torch.float64).tolist() if t.is_floating_point() else t.tolist()
            return [
                [_scalar_to_exact_fraction(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)]
                for i, row in enumerate(raw_rows)
            ], False
        raise FeedbackError(f"{name} must be 1-D or 2-D, got {t.ndim}-D", code="fb.invalid")

    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or np.iscomplexobj(values) or values.dtype.kind not in "iuf":
            raise FeedbackError(
                f"{name} must be real numeric (not bool/complex), got dtype {values.dtype}",
                code="fb.invalid",
            )
        if values.ndim == 0 or values.size == 0:
            raise FeedbackError(
                f"{name} must be non-empty 1-D/2-D, got shape {values.shape}",
                code="fb.invalid",
            )
        if values.ndim == 1:
            if not allow_1d:
                raise FeedbackError(f"{name} must be 2-D, got 1-D", code="fb.invalid")
            return [
                [_scalar_to_exact_fraction(v, f"{name}[{i}]")]
                for i, v in enumerate(values.tolist())
            ], True
        if values.ndim == 2:
            return [
                [_scalar_to_exact_fraction(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)]
                for i, row in enumerate(values.tolist())
            ], False
        raise FeedbackError(f"{name} must be 1-D or 2-D, got {values.ndim}-D", code="fb.invalid")

    if isinstance(values, Sequence):
        if not values:
            raise FeedbackError(f"{name} must be non-empty", code="fb.invalid")
        first = values[0]
        is_nested = isinstance(first, Sequence | np.ndarray | torch.Tensor) and not isinstance(
            first, str | bytes
        )
        if not is_nested:
            if not allow_1d:
                raise FeedbackError(f"{name} must be a 2-D matrix", code="fb.invalid")
            return [
                [_scalar_to_exact_fraction(v, f"{name}[{i}]")] for i, v in enumerate(values)
            ], True
        rows: list[list[Fraction]] = []
        n_cols: int | None = None
        for i, row in enumerate(values):
            if isinstance(row, str | bytes) or not isinstance(
                row, Sequence | np.ndarray | torch.Tensor
            ):
                raise FeedbackError(f"{name}[{i}] must be a 1-D row sequence", code="fb.invalid")
            row_items = row.tolist() if isinstance(row, np.ndarray | torch.Tensor) else list(row)
            if not row_items:
                raise FeedbackError(f"{name}[{i}] must be non-empty", code="fb.invalid")
            if n_cols is None:
                n_cols = len(row_items)
            elif len(row_items) != n_cols:
                raise FeedbackError(
                    f"ragged matrix in {name}: row 0 has {n_cols} cols, row {i} has "
                    f"{len(row_items)}",
                    code="fb.invalid",
                )
            rows.append(
                [_scalar_to_exact_fraction(v, f"{name}[{i}][{j}]") for j, v in enumerate(row_items)]
            )
        return rows, False

    raise FeedbackError(
        f"{name} must be a tensor, ndarray, or sequence, got {type(values).__name__}",
        code="fb.invalid",
    )


def _bareiss_solve_exact(
    a_frac: list[list[Fraction]], b_frac: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Exact fraction-free Bareiss Gauss-Jordan elimination for ``A W = B`` over Q."""
    d = len(a_frac)
    k = len(b_frac[0])

    # Clear denominators per row to obtain an exact integer augmented matrix [A_Z | B_Z]
    m: list[list[int]] = []
    for i in range(d):
        row_f = a_frac[i] + b_frac[i]
        row_lcm = math.lcm(*(f.denominator for f in row_f))
        m.append([f.numerator * (row_lcm // f.denominator) for f in row_f])

    p_prev = 1
    for col in range(d):
        # Partial pivoting: pick nonzero pivot with smallest magnitude to minimize bit growth
        pivot_row: int | None = None
        best_abs: int | None = None
        for r in range(col, d):
            val = abs(m[r][col])
            if val != 0 and (best_abs is None or val < best_abs):
                best_abs = val
                pivot_row = r
        if pivot_row is None:
            raise FeedbackError(
                "normal matrix X^T X + lam * I is singular in exact rational arithmetic Q",
                code="fb.singular",
                hint="pass a strictly positive lam > 0 or remove collinear features",
            )
        if pivot_row != col:
            m[col], m[pivot_row] = m[pivot_row], m[col]

        p = m[col][col]
        piv_row = m[col]
        for i in range(d):
            if i == col:
                continue
            row_i = m[i]
            mik = row_i[col]
            for j in range(col + 1, d + k):
                num = p * row_i[j] - mik * piv_row[j]
                q_val, rem = divmod(num, p_prev)
                if rem != 0:  # pragma: no cover - Sylvester identity guarantees exact division
                    raise FeedbackError("Bareiss exact division invariant failed", code="fb.error")
                row_i[j] = q_val
            row_i[col] = 0
            if i < col:
                row_i[i] = p
        p_prev = p

    return [[Fraction(m[i][d + c], p_prev) for c in range(k)] for i in range(d)]


def _round_fraction_to_dtype(frac: Fraction, dtype: torch.dtype) -> float:
    """Single IEEE round-to-nearest-even rounding of exact ``Fraction`` to ``dtype`` (no double
    rounding). Returned Python float is already an exact representable value of ``dtype``."""
    if frac == 0:
        return 0.0
    _, _, eb, mb, bias, _ = _FLOAT_FORMATS[dtype]
    max_exp = (1 << eb) - 2 - bias
    min_sub_exp = 1 - bias - mb

    neg = frac < 0
    n = abs(frac.numerator)
    d = frac.denominator

    k = n.bit_length() - d.bit_length()
    at_least = (n >= (d << k)) if k >= 0 else ((n << -k) >= d)
    b = k + (1 if at_least else 0)  # 2**(b-1) <= n/d < 2**b

    if b < min_sub_exp:
        return 0.0
    if b > max_exp + 2:
        raise FeedbackError(
            f"exact rational weight overflows target dtype {dtype}",
            code="fb.overflow",
        )

    q = max(b - (mb + 1), min_sub_exp)
    num, den = (n << -q, d) if q < 0 else (n, d << q)
    m_sig, rem = divmod(num, den)
    if rem:
        twice = 2 * rem
        if twice > den or (twice == den and (m_sig & 1)):
            m_sig += 1

    if m_sig == 0:
        return 0.0
    if m_sig >= (1 << (mb + 1)):
        m_sig >>= 1
        q += 1

    top_exp = (m_sig.bit_length() - 1) + q
    if top_exp > max_exp:
        raise FeedbackError(
            f"exact rational weight overflows target dtype {dtype}",
            code="fb.overflow",
        )

    val = math.ldexp(float(m_sig), q)
    return _canonical_zero(-val if neg else val)


def exact_rational_ridge_fit(
    X: Any,
    Y: Any,
    *,
    lam: float | Fraction = 0.0,
    max_dim: int = 256,
    target_dtype: torch.dtype = torch.float32,
) -> ExactRationalFitResult:
    """Solve ``(X^T X + lam I) W = X^T Y`` in exact dyadic rationals ``Q`` using fraction-free
    Bareiss elimination, rounding ONCE at final cast to ``target_dtype``.

    100% bit-identical across CPU, CUDA, and BLAS implementations. Refuses ``d > max_dim``
    with :class:`FeedbackError` (``fb.dim_too_large``) instructing the caller to fall back to
    :func:`ridge_fit`.
    """
    max_d = _check_pos_int(max_dim, "max_dim")
    if not isinstance(target_dtype, torch.dtype) or target_dtype not in _SUPPORTED_TARGET_DTYPES:
        raise FeedbackError(
            "target_dtype must be one of float64, float32, float16, bfloat16; "
            f"got {target_dtype!r}",
            code="fb.invalid",
        )
    lam_q = _scalar_to_exact_fraction(lam, "lam")
    if lam_q < 0:
        raise FeedbackError(f"lam must be >= 0, got {lam!r}", code="fb.invalid")

    x_q, _ = _to_exact_fraction_matrix(X, "X", allow_1d=False)
    n = len(x_q)
    d = len(x_q[0])
    if d > max_d:
        raise FeedbackError(
            f"feature dimension d={d} exceeds max_dim={max_d} for exact rational solve",
            code="fb.dim_too_large",
            hint="fall back to arah.fb.solvers.ridge_fit(X, Y) with a pinned canonical digest",
        )

    y_q, y_was_1d = _to_exact_fraction_matrix(Y, "Y", allow_1d=True)
    if len(y_q) != n:
        raise FeedbackError(
            f"Y rows ({len(y_q)}) must match X rows ({n})",
            code="fb.invalid",
        )
    k = len(y_q[0])

    # Form exact normal matrix A = X^T X + lam * I and B = X^T Y in Q
    a_q: list[list[Fraction]] = [[Fraction(0)] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            acc = sum((x_q[r][i] * x_q[r][j] for r in range(n)), Fraction(0))
            if i == j:
                acc += lam_q
            a_q[i][j] = acc
            a_q[j][i] = acc

    b_q: list[list[Fraction]] = [
        [sum((x_q[r][i] * y_q[r][c] for r in range(n)), Fraction(0)) for c in range(k)]
        for i in range(d)
    ]

    w_q = _bareiss_solve_exact(a_q, b_q)

    # Exact rational residual squared sum_{r,c} ((X W)_{r,c} - Y_{r,c})^2 in Q
    res_sq = Fraction(0)
    for r in range(n):
        for c in range(k):
            pred = sum((x_q[r][j] * w_q[j][c] for j in range(d)), Fraction(0))
            diff = pred - y_q[r][c]
            res_sq += diff * diff

    # Single exact rounding to target_dtype AND exact float64 reference for verify_weight_gap
    realized_vals: list[list[float]] = []
    ideal_f64_vals: list[list[float]] = []
    max_exact_cast_gap = Fraction(0)
    for i in range(d):
        r_row: list[float] = []
        f_row: list[float] = []
        for c in range(k):
            val_tgt = _round_fraction_to_dtype(w_q[i][c], target_dtype)
            val_f64 = _round_fraction_to_dtype(w_q[i][c], torch.float64)
            r_row.append(val_tgt)
            f_row.append(val_f64)
            gap_q = abs(Fraction(val_tgt) - w_q[i][c])
            if gap_q > max_exact_cast_gap:
                max_exact_cast_gap = gap_q
        realized_vals.append(r_row)
        ideal_f64_vals.append(f_row)

    with torch.no_grad():
        if y_was_1d:
            realized_t = torch.tensor([row[0] for row in realized_vals], dtype=target_dtype)
            ideal_t = torch.tensor([row[0] for row in ideal_f64_vals], dtype=torch.float64)
            w_num: tuple[Any, ...] = tuple(w_q[i][0].numerator for i in range(d))
            w_den: tuple[Any, ...] = tuple(w_q[i][0].denominator for i in range(d))
        else:
            realized_t = torch.tensor(realized_vals, dtype=target_dtype)
            ideal_t = torch.tensor(ideal_f64_vals, dtype=torch.float64)
            w_num = tuple(tuple(w_q[i][c].numerator for c in range(k)) for i in range(d))
            w_den = tuple(tuple(w_q[i][c].denominator for c in range(k)) for i in range(d))

    try:
        cast_gap_cert = verify_weight_gap(ideal_t, realized_t)
    except ClaimError as exc:
        raise FeedbackError(str(exc), code="fb.invalid") from exc

    dt_str = dtype_name(target_dtype)
    cert_payload = {
        "exact_residual_sq": [res_sq.numerator, res_sq.denominator],
        "exact_weights": [[[f.numerator, f.denominator] for f in row] for row in w_q],
        "lam": [lam_q.numerator, lam_q.denominator],
        "shape": [d] if y_was_1d else [d, k],
        "target_dtype": dt_str,
    }
    cert_digest = canonical_digest(cert_payload)

    return ExactRationalFitResult(
        weights=realized_t,
        exact_weights_num=w_num,
        exact_weights_den=w_den,
        exact_residual_sq_num=res_sq.numerator,
        exact_residual_sq_den=res_sq.denominator,
        exact_cast_gap_max_num=max_exact_cast_gap.numerator,
        exact_cast_gap_max_den=max_exact_cast_gap.denominator,
        float_cast_gap=cast_gap_cert,
        target_dtype=dt_str,
        lam_num=lam_q.numerator,
        lam_den=lam_q.denominator,
        n_samples=n,
        n_features=d,
        n_targets=k,
        certificate_digest=cert_digest,
    )
