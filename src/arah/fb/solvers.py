"""Closed-form gradient-free weight solvers: Woodbury/SVD ridge regression with exact PRESS/LOO
regularization selection, AlphaEdit null-space-projected updates, and exact dyadic-rational
Bareiss fitting in Q.

All solvers run strictly under ``torch.no_grad()`` (zero autograd / backpropagation), return
frozen dataclasses with canonical JSON ``to_json()``, and are off-POSIX safe (zero imports of
``arah.store`` or ``fcntl``).
"""

from __future__ import annotations

import math
import sys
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
_F64_EPS = 2.220446049250313e-16
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)
_LOG_MAX_F64 = math.log(sys.float_info.max)


def _safe_col_mean(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Column-wise mean with downscaling when max(|arr|) > 2**512 to avoid sum overflow."""
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return np.zeros((1, arr.shape[1]), dtype=np.float64)
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return np.mean(arr / scale, axis=0, keepdims=True) * scale
    return np.mean(arr, axis=0, keepdims=True)


def _safe_fro_norm(arr: NDArray[np.float64]) -> float:
    """Frobenius norm without intermediate squaring overflow or underflow."""
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    scaled = arr / max_abs
    norm_scaled = math.sqrt(math.fsum((scaled * scaled).ravel().tolist()))
    return _canonical_zero(max_abs * norm_scaled)


def _safe_mean_sq(arr: NDArray[np.float64]) -> float:
    """Mean of squared entries without false overflow during summation before division."""
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    scaled = arr / max_abs
    mean_sq_scaled = math.fsum((scaled * scaled).ravel().tolist()) / float(arr.size)
    return _canonical_zero((max_abs * mean_sq_scaled) * max_abs)


def _safe_matmul(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matrix multiply ``a @ b`` avoiding spurious overflow/underflow on extreme scales."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[1]), dtype=np.float64)
    a_s = float(np.max(np.abs(a)))
    b_s = float(np.max(np.abs(b)))
    if not (math.isfinite(a_s) and math.isfinite(b_s)):
        return np.full((a.shape[0], b.shape[1]), math.inf, dtype=np.float64)
    if a_s == 0.0 or b_s == 0.0:
        return np.zeros((a.shape[0], b.shape[1]), dtype=np.float64)
    if 1e-100 <= a_s <= 1e100 and 1e-100 <= b_s <= 1e100:
        return a @ b
    prod_s = (a / a_s) @ (b / b_s)
    p_max = float(np.max(np.abs(prod_s)))
    if p_max == 0.0:
        return np.zeros_like(prod_s)
    total_log = math.log(p_max) + math.log(a_s) + math.log(b_s)
    if total_log > _LOG_MAX_F64:
        return np.where(prod_s > 0.0, math.inf, np.where(prod_s < 0.0, -math.inf, 0.0))
    if total_log < -745.0:
        return np.zeros_like(prod_s)
    return (prod_s / p_max) * math.exp(total_log)


def _safe_scale(arr: NDArray[np.float64], factor: float) -> NDArray[np.float64]:
    """Multiply ``arr * factor`` without NumPy overflow/underflow RuntimeWarnings."""
    if arr.size == 0 or factor == 0.0:
        return np.zeros_like(arr)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return np.zeros_like(arr)
    if not (math.isfinite(max_abs) and math.isfinite(factor)):
        return np.where(arr > 0.0, math.inf, np.where(arr < 0.0, -math.inf, 0.0))
    abs_f = abs(factor)
    if 1e-100 <= max_abs <= 1e100 and 1e-100 <= abs_f <= 1e100:
        return arr * factor
    log_prod = math.log(max_abs) + math.log(abs_f)
    if log_prod > _LOG_MAX_F64:
        sgn = 1.0 if factor > 0.0 else -1.0
        return np.where(arr * sgn > 0.0, math.inf, np.where(arr * sgn < 0.0, -math.inf, 0.0))
    if log_prod < -745.0:
        return np.zeros_like(arr)
    return (arr / max_abs) * math.copysign(math.exp(log_prod), factor)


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


def _to_f64_array(values: object, name: str, *, allow_empty: bool = False) -> NDArray[np.float64]:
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
    if arr.size == 0 and not allow_empty:
        raise FeedbackError(f"{name} must be non-empty", code="fb.invalid")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise FeedbackError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="fb.nonfinite",
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_2d_matrix(
    values: object, name: str, *, allow_zero_cols: bool = False
) -> NDArray[np.float64]:
    arr = _to_f64_array(values, name, allow_empty=allow_zero_cols)
    min_cols = 0 if allow_zero_cols else 1
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < min_cols:
        raise FeedbackError(
            f"{name} must be a 2-D matrix with >= 1 row and >= {min_cols} col(s), "
            f"got shape {arr.shape}",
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


def _ridge_filter_vector(
    s_scaled: NDArray[np.float64],
    s_scaled_max: float,
    x_scale: float,
    n: int,
    d: int,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> NDArray[np.float64]:
    """Compute Tikhonov filter factors ``s^2 / (s^2 + lam)`` stably in scaled/log space."""
    r = s_scaled.size
    if r == 0 or x_scale == 0.0 or s_scaled_max == 0.0:
        return np.zeros(r, dtype=np.float64)

    if lam_scaled is not None:
        if lam_scaled == 0.0:
            tol = max(n, d) * _F64_EPS * s_scaled_max
            return np.where(s_scaled > tol, 1.0, 0.0)
        s2_s = s_scaled * s_scaled
        return np.where(s_scaled > 0.0, s2_s / (s2_s + lam_scaled), 0.0)

    assert lam_orig is not None
    if lam_orig == 0.0:
        tol = max(n, d) * _F64_EPS * s_scaled_max
        return np.where(s_scaled > tol, 1.0, 0.0)

    log_x = math.log(x_scale)
    log_lam = math.log(lam_orig)
    filt = np.zeros(r, dtype=np.float64)
    for j in range(r):
        sj = float(s_scaled[j])
        if sj <= 0.0:
            continue
        diff = log_lam - 2.0 * (log_x + math.log(sj))
        if diff > 709.0:
            filt[j] = 0.0
        elif diff < -709.0:
            filt[j] = 1.0
        else:
            filt[j] = 1.0 / (1.0 + math.exp(diff))
    return filt


def _ridge_weight_factors(
    s_scaled: NDArray[np.float64],
    s_scaled_max: float,
    x_scale: float,
    y_scale: float,
    n: int,
    d: int,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> NDArray[np.float64]:
    """Compute ``(s / (s^2 + lam)) * y_scale`` stably in log/scaled space."""
    r = s_scaled.size
    if r == 0 or x_scale == 0.0 or s_scaled_max == 0.0 or y_scale == 0.0:
        return np.zeros(r, dtype=np.float64)

    log_x = math.log(x_scale)
    log_y = math.log(y_scale)
    factors = np.zeros(r, dtype=np.float64)

    if lam_scaled is not None:
        if lam_scaled == 0.0:
            tol = max(n, d) * _F64_EPS * s_scaled_max
            for j in range(r):
                sj = float(s_scaled[j])
                if sj <= tol:
                    continue
                log_f = log_y - log_x - math.log(sj)
                if log_f > _LOG_MAX_F64:
                    factors[j] = math.inf
                elif log_f < -745.0:
                    factors[j] = 0.0
                else:
                    factors[j] = math.exp(log_f)
            return factors

        for j in range(r):
            sj = float(s_scaled[j])
            if sj <= 0.0:
                continue
            inv_s_scaled = sj / (sj * sj + lam_scaled)
            if inv_s_scaled <= 0.0:
                continue
            log_f = math.log(inv_s_scaled) - log_x + log_y
            if log_f > _LOG_MAX_F64:
                factors[j] = math.inf
            elif log_f < -745.0:
                factors[j] = 0.0
            else:
                factors[j] = math.exp(log_f)
        return factors

    assert lam_orig is not None
    if lam_orig == 0.0:
        tol = max(n, d) * _F64_EPS * s_scaled_max
        for j in range(r):
            sj = float(s_scaled[j])
            if sj <= tol:
                continue
            log_f = log_y - log_x - math.log(sj)
            if log_f > _LOG_MAX_F64:
                factors[j] = math.inf
            elif log_f < -745.0:
                factors[j] = 0.0
            else:
                factors[j] = math.exp(log_f)
        return factors

    log_lam = math.log(lam_orig)
    for j in range(r):
        sj = float(s_scaled[j])
        if sj <= 0.0:
            continue
        log_s = log_x + math.log(sj)
        diff = log_lam - 2.0 * log_s
        if diff <= 0.0:
            log_inv_s = -log_s - (0.0 if diff < -745.0 else math.log1p(math.exp(diff)))
        else:
            log_inv_s = log_s - log_lam - (0.0 if diff > 745.0 else math.log1p(math.exp(-diff)))
        log_f = log_inv_s + log_y
        if log_f > _LOG_MAX_F64:
            factors[j] = math.inf
        elif log_f < -745.0:
            factors[j] = 0.0
        else:
            factors[j] = math.exp(log_f)
    return factors


def _evaluate_ridge_candidate(
    u: NDArray[np.float64],
    s_scaled: NDArray[np.float64],
    s_scaled_max: float,
    x_scale: float,
    y_scale: float,
    uty_scaled: NDArray[np.float64],
    y_work_unit: NDArray[np.float64],
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
    fit_intercept: bool,
    n_features: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], float, float | None, float | None, float, bool
]:
    n = y_work_unit.shape[0]
    filt = _ridge_filter_vector(
        s_scaled,
        s_scaled_max,
        x_scale,
        n,
        n_features,
        lam_orig=lam_orig,
        lam_scaled=lam_scaled,
    )

    if y_scale == 0.0:
        y_hat_w_unit = np.zeros_like(y_work_unit)
    else:
        y_hat_w_unit = u @ (filt[:, None] * uty_scaled)
    hat_diag_w = (u * u) @ filt
    hat_diag = hat_diag_w + (1.0 / float(n)) if fit_intercept else hat_diag_w

    hat_diag = np.clip(hat_diag, 0.0, 1.0)
    hat_diag_max = _canonical_zero(float(np.max(hat_diag)))

    # Note: y_orig - y_hat == y_work - y_hat_w == y_scale * (y_work_unit - y_hat_w_unit).
    # Evaluate train/LOO MSE in unit-scaled coordinates so 1e200 never emits RuntimeWarnings
    # and 1e-200 never underflows LOO model selection to 0.0.
    if y_scale == 0.0:
        train_mse = 0.0
    else:
        raw_res_unit = y_work_unit - y_hat_w_unit
        train_mse_scaled = _safe_mean_sq(raw_res_unit)
        train_mse = _canonical_zero((y_scale * train_mse_scaled) * y_scale)

    loo_mse: float | None = None
    loo_mse_scaled: float | None = None
    loo_overflow = False
    if hat_diag_max < 1.0 - 1e-12:
        col_loos_scaled: list[float] = []
        singular = False
        for c in range(y_work_unit.shape[1]):
            try:
                loo_res = loo_leverage_residuals(y_work_unit[:, c], y_hat_w_unit[:, c], hat_diag)
            except EvalError:
                singular = True
                break
            if not math.isfinite(loo_res.loo_mse):
                loo_overflow = True
                break
            col_loos_scaled.append(loo_res.loo_mse)
        if not singular and not loo_overflow:
            max_cl = max(abs(v) for v in col_loos_scaled)
            if max_cl > _MEAN_DOWNSCALE_THRESHOLD:
                _, exp = math.frexp(max_cl)
                sc = math.ldexp(1.0, max(0, exp - 512))
                loo_mse_scaled = _canonical_zero(
                    (math.fsum(v / sc for v in col_loos_scaled) / float(len(col_loos_scaled))) * sc
                )
            else:
                loo_mse_scaled = _canonical_zero(
                    math.fsum(col_loos_scaled) / float(len(col_loos_scaled))
                )
            if not math.isfinite(loo_mse_scaled):
                loo_mse_scaled = None
                loo_overflow = True
            elif y_scale == 0.0:
                loo_mse = 0.0
            else:
                loo_mse = _canonical_zero((y_scale * loo_mse_scaled) * y_scale)
                if not math.isfinite(loo_mse):
                    loo_mse = None
                    loo_overflow = True

    return filt, hat_diag, train_mse, loo_mse, loo_mse_scaled, hat_diag_max, loo_overflow


def _report_orig_lambda(lam_scaled: float, x_scale: float) -> float:
    """Convert scaled lambda to a finite float64 original-space value for reporting."""
    if lam_scaled == 0.0 or x_scale == 0.0:
        return 0.0
    log_orig = math.log(lam_scaled) + 2.0 * math.log(x_scale)
    if log_orig > _LOG_MAX_F64:
        return sys.float_info.max
    if log_orig < -745.0:
        return 0.0
    return _canonical_zero(math.exp(log_orig))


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
            x_mean = _safe_col_mean(x_arr)
            y_mean = _safe_col_mean(y_arr)
            x_work = x_arr - x_mean
            y_work = y_arr - y_mean
            if not (bool(np.all(np.isfinite(x_work))) and bool(np.all(np.isfinite(y_work)))):
                raise FeedbackError(
                    "centering X or Y overflowed float64",
                    code="fb.overflow",
                )
        else:
            x_mean = None
            y_mean = None
            x_work = x_arr
            y_work = y_arr

        r_dim = min(n, d)
        x_scale = float(np.max(np.abs(x_work)))
        if x_scale == 0.0:
            u = np.zeros((n, r_dim), dtype=np.float64)
            s_scaled = np.zeros(r_dim, dtype=np.float64)
            vt = np.zeros((r_dim, d), dtype=np.float64)
        else:
            x_scaled = x_work / x_scale
            u, s_scaled, vt = np.linalg.svd(x_scaled, full_matrices=False)
            s_scaled = s_scaled.copy()

            # Centered X satisfies 1^T X = 0, so exact rank <= min(n - 1, d).
            # Zero the centering null mode explicitly so eff_dof <= n and null_r2 <= 1.0.
            if fit_intercept and s_scaled.size > 0:
                s_raw_max = float(s_scaled[0])
                if s_scaled.size == n:
                    s_scaled[n - 1] = 0.0
                if s_raw_max > 0.0:
                    null_tol = max(n, d) * _F64_EPS * s_raw_max
                    ones_unit = np.full(n, 1.0 / math.sqrt(float(n)), dtype=np.float64)
                    align = np.abs(u.T @ ones_unit)
                    centering_null = (s_scaled <= null_tol) & (align > 1e-8)
                    if bool(np.any(centering_null)):
                        s_scaled[centering_null] = 0.0

        s_scaled_max = float(np.max(s_scaled)) if s_scaled.size > 0 else 0.0
        y_scale = float(np.max(np.abs(y_work)))
        if y_scale == 0.0:
            y_work_unit = np.zeros_like(y_work)
            uty_scaled = np.zeros((r_dim, k), dtype=np.float64)
        else:
            y_work_unit = y_work / y_scale
            uty_scaled = u.T @ y_work_unit

        use_scaled_grid = False
        eval_lams_scaled: list[float] | None = None
        if lambdas is None:
            if x_scale == 0.0 or s_scaled_max == 0.0:
                eval_lams = [1.0]
            else:
                use_scaled_grid = True
                s2_scaled_max = s_scaled_max * s_scaled_max
                if auto_loo:
                    eval_lams_scaled = [
                        _canonical_zero(float(v))
                        for v in np.geomspace(
                            1e-6 * s2_scaled_max, 1e2 * s2_scaled_max, num=25
                        ).tolist()
                    ]
                else:
                    eval_lams_scaled = [_canonical_zero(1e-4 * s2_scaled_max)]
                eval_lams = [_report_orig_lambda(ls, x_scale) for ls in eval_lams_scaled]
        else:
            cand_lams = _check_lambda_grid(lambdas)
            eval_lams = cand_lams if auto_loo else [cand_lams[0]]

        cand_loos: list[float | None] = []
        best_idx: int | None = None
        best_loo_scaled = math.inf
        best_pack: (
            tuple[
                NDArray[np.float64],
                NDArray[np.float64],
                float,
                float | None,
                float | None,
                float,
                bool,
            ]
            | None
        ) = None
        any_loo_overflow = False

        for idx, lam_rep in enumerate(eval_lams):
            lam_sc = (
                eval_lams_scaled[idx]
                if (use_scaled_grid and eval_lams_scaled is not None)
                else None
            )
            lam_or = None if use_scaled_grid else lam_rep
            pack = _evaluate_ridge_candidate(
                u,
                s_scaled,
                s_scaled_max,
                x_scale,
                y_scale,
                uty_scaled,
                y_work_unit,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
                fit_intercept=fit_intercept,
                n_features=d,
            )
            loo_val = pack[3]
            loo_scaled_val = pack[4]
            if pack[6]:
                any_loo_overflow = True
            cand_loos.append(loo_val)
            if auto_loo:
                if loo_scaled_val is not None and loo_scaled_val < best_loo_scaled:
                    best_loo_scaled = loo_scaled_val
                    best_idx = idx
                    best_pack = pack
            else:
                best_idx = 0
                best_pack = pack

        if best_idx is None or best_pack is None:
            if any_loo_overflow:
                raise FeedbackError(
                    "LOO MSE overflowed float64 for all candidate lambdas",
                    code="fb.overflow",
                )
            raise FeedbackError(
                "all candidate lambdas produced singular LOO leverage (H_ii >= 1.0)",
                code="fb.singular",
                hint="provide strictly positive lambdas or set auto_loo=False",
            )

        best_lam = eval_lams[best_idx]
        best_lam_sc = (
            eval_lams_scaled[best_idx]
            if (use_scaled_grid and eval_lams_scaled is not None)
            else None
        )
        best_lam_or = None if use_scaled_grid else best_lam
        filt_star, _, train_mse, loo_mse, _, hat_diag_max, loo_ovf = best_pack

        if (
            not math.isfinite(train_mse)
            or loo_ovf
            or (loo_mse is not None and not math.isfinite(loo_mse))
        ):
            raise FeedbackError(
                "ridge_fit MSE overflowed float64",
                code="fb.overflow",
            )

        # Compute closed-form weights W = V diag(s / (s^2 + lam)) U^T Y stably
        w_factors = _ridge_weight_factors(
            s_scaled,
            s_scaled_max,
            x_scale,
            y_scale,
            n,
            d,
            lam_orig=best_lam_or,
            lam_scaled=best_lam_sc,
        )
        # Guard against overflow in active modes where uty_scaled is nonzero
        scaled_coeff = np.zeros_like(uty_scaled)
        for j in range(r_dim):
            fj = float(w_factors[j])
            if fj == 0.0:
                continue
            if not math.isfinite(fj):
                if bool(np.any(uty_scaled[j] != 0.0)):
                    raise FeedbackError(
                        "ridge_fit weights overflowed float64",
                        code="fb.overflow",
                    )
                continue
            scaled_coeff[j] = fj * uty_scaled[j]

        w_np = _safe_matmul(vt.T, scaled_coeff)
        if not bool(np.all(np.isfinite(w_np))):
            raise FeedbackError("ridge_fit weights overflowed float64", code="fb.overflow")
        w_np = np.where(w_np == 0.0, 0.0, w_np)

        intercept_tensor: torch.Tensor | None = None
        if fit_intercept:
            assert x_mean is not None
            assert y_mean is not None
            b_np = (y_mean - _safe_matmul(x_mean, w_np)).reshape(k)
            if not bool(np.all(np.isfinite(b_np))):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = np.where(b_np == 0.0, 0.0, b_np)
            intercept_tensor = torch.from_numpy(b_np.reshape(()) if y_was_1d else b_np.copy()).to(
                torch.float64
            )

        eff_dof = _canonical_zero(
            min(float(n), math.fsum(filt_star.tolist()) + (1.0 if fit_intercept else 0.0))
        )

        # Reuse arah.eval.shift.linear_smoother_null_r2 directly for moderate n; exact spectral
        # identity tr(H^T H)/n for very large n to keep memory bounded.
        if n <= _MAX_EXACT_HAT_N:
            h_mat = (u * filt_star[None, :]) @ u.T
            if fit_intercept:
                h_mat = h_mat + (1.0 / float(n))
            null_r2 = _canonical_zero(min(1.0, linear_smoother_null_r2(h_mat)))
        else:
            f_sq = math.fsum((filt_star * filt_star).tolist()) + (1.0 if fit_intercept else 0.0)
            null_r2 = _canonical_zero(min(1.0, f_sq / float(n)))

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


def _solve_tikhonov_in_up_basis(
    k_edit: NDArray[np.float64],
    r_target_unit: NDArray[np.float64],
    r_scale: float,
    u_p: NDArray[np.float64],
    s_p_unit: NDArray[np.float64],
    kp_scale: float,
    rank_p: int,
    lam: float,
    eps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve Tikhonov system ``(K_e K_e^T + lam K_p K_p^T + eps I) W^T = K_e R_t^T`` in the
    orthonormal basis ``U_p = [U_range, U_null]`` using symmetric Jacobi/diagonal preconditioning
    ``D = diag(sqrt(diag(M)))`` in log-space.

    Because ``U_p^T (K_p K_p^T) U_p = diag(s_p^2, 0)``, ``sqrt(lam)`` preconditions ONLY
    ``range(K_p)`` and never contaminates or truncates ``null(K_p)``, keeping ``D^{-1} M D^{-1}``
    well-conditioned (unit diagonal) even as ``lam -> 1e307`` or inputs scale to ``1e+-200``.
    Returns ``(delta_w, h_diag, y_hat_unit)``.
    """
    d_in, m_edit = int(k_edit.shape[0]), int(k_edit.shape[1])
    d_out = int(r_target_unit.shape[0])

    s_e = float(np.max(np.abs(k_edit))) if k_edit.size > 0 else 0.0
    if s_e == 0.0:
        return (
            np.zeros((d_out, d_in), dtype=np.float64),
            np.zeros(m_edit, dtype=np.float64),
            np.zeros((d_out, m_edit), dtype=np.float64),
        )

    k_tilde_unit = u_p.T @ (k_edit / s_e)
    log_se = math.log(s_e)
    log_eps = math.log(eps)
    log_kp = math.log(kp_scale) if kp_scale > 0.0 else -math.inf
    log_lam = math.log(lam) if lam > 0.0 else -math.inf

    log_d = np.empty(d_in, dtype=np.float64)
    e_hat = np.zeros((d_in, m_edit), dtype=np.float64)
    sqrt_alpha = np.zeros(d_in, dtype=np.float64)

    for i in range(d_in):
        row = k_tilde_unit[i]
        row_norm = float(np.linalg.norm(row))
        log_t1 = 2.0 * (log_se + math.log(row_norm)) if row_norm > 0.0 else -math.inf
        if i < rank_p and lam > 0.0 and kp_scale > 0.0:
            log_t2 = log_lam + 2.0 * (log_kp + math.log(float(s_p_unit[i])))
        else:
            log_t2 = -math.inf
        log_t23 = float(np.logaddexp(log_t2, log_eps))
        log_mii = float(np.logaddexp(log_t1, log_t23))
        log_d[i] = 0.5 * log_mii
        if row_norm > 0.0:
            log_e_scale = 0.5 * (log_t1 - log_mii)
            if log_e_scale >= -745.0:
                e_hat[i] = (row / row_norm) * math.exp(log_e_scale)
        log_sa = 0.5 * (log_t23 - log_mii)
        sqrt_alpha[i] = 0.0 if log_sa < -745.0 else math.exp(log_sa)

    # Stack [diag(sqrt_alpha); e_hat^T] so Householder reflectors pivot on the O(1) diagonal
    # entries first and preserve tiny e_hat entries (e.g. 1e-18 at lam=1e35) without cancellation.
    a_hat = np.vstack([np.diag(sqrt_alpha), e_hat.T])
    u_a, s_a, vt_a = np.linalg.svd(a_hat, full_matrices=False)
    s_a_max = float(s_a[0]) if s_a.size > 0 else 0.0
    tol_a = max(a_hat.shape) * _F64_EPS * s_a_max if s_a_max > 0.0 else 0.0
    active = s_a > tol_a

    z = u_a[d_in:, active]  # shape (m_edit, n_active); K_e^T G^{-1} K_e = Z Z^T
    h_diag = np.clip(np.sum(z * z, axis=1), 0.0, 1.0)

    if r_scale == 0.0:
        return (
            np.zeros((d_out, d_in), dtype=np.float64),
            h_diag,
            np.zeros((d_out, m_edit), dtype=np.float64),
        )

    y_hat_unit = (r_target_unit @ z) @ z.T
    q = (vt_a[active].T / s_a[active][None, :]) @ (z.T @ r_target_unit.T)
    log_r = math.log(r_scale)
    y_mat = np.zeros_like(q)
    for i in range(d_in):
        q_max = float(np.max(np.abs(q[i])))
        if q_max == 0.0:
            continue
        log_sc = math.log(q_max) + log_r - float(log_d[i])
        if log_sc > _LOG_MAX_F64:
            y_mat[i] = np.where(q[i] > 0.0, math.inf, np.where(q[i] < 0.0, -math.inf, 0.0))
        elif log_sc < -745.0:
            y_mat[i] = 0.0
        else:
            y_mat[i] = (q[i] / q_max) * math.exp(log_sc)

    return _safe_matmul(y_mat.T, u_p.T), h_diag, y_hat_unit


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
    k_p = _as_2d_matrix(K_preserve, "K_preserve", allow_zero_cols=True)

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
        # Compute full left singular vectors of scaled K_preserve to identify exact null space
        if m_pres == 0:
            kp_scale = 0.0
            u_p = np.eye(d_in, dtype=np.float64)
            s_p_unit = np.zeros(0, dtype=np.float64)
            rank_p = 0
            null_rank = d_in
            u_null = u_p
        else:
            kp_scale = float(np.max(np.abs(k_p)))
            if kp_scale == 0.0:
                u_p = np.eye(d_in, dtype=np.float64)
                s_p_unit = np.zeros(0, dtype=np.float64)
                rank_p = 0
                null_rank = d_in
                u_null = u_p
            else:
                u_p, s_p_unit, _ = np.linalg.svd(k_p / kp_scale, full_matrices=True)
                s_p_max = float(s_p_unit[0]) if s_p_unit.size > 0 else 0.0
                tol_p = max(d_in, m_pres) * _F64_EPS * s_p_max if s_p_max > 0.0 else 0.0
                rank_p = int(np.sum(s_p_unit > tol_p))
                null_rank = d_in - rank_p
                u_null = u_p[:, rank_p:]  # shape (d_in, null_rank)

        k_e_scale = float(np.max(np.abs(k_e)))
        if null_rank > 0:
            if k_e_scale > 0.0:
                k_e_unit = k_e / k_e_scale
                k_tilde_unit = u_null.T @ k_e_unit
                k_tilde = _safe_scale(k_tilde_unit, k_e_scale)
                k_e_norm_s = _safe_fro_norm(k_e_unit)
                k_tilde_norm_s = _safe_fro_norm(k_tilde_unit)
            else:
                k_tilde = np.zeros((null_rank, m_edit), dtype=np.float64)
                k_e_norm_s = 0.0
                k_tilde_norm_s = 0.0
        else:
            k_tilde = np.empty((0, m_edit), dtype=np.float64)
            k_e_norm_s = _safe_fro_norm(k_e / k_e_scale) if k_e_scale > 0.0 else 0.0
            k_tilde_norm_s = 0.0

        can_exact_null = (
            null_rank > 0
            and (m_pres == 0 or lam_f > 0.0)
            and (k_e_norm_s == 0.0 or k_tilde_norm_s > 1e-12 * k_e_norm_s)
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

        # Normalize R_target by r_scale so extreme scales (1e200 / 1e-200) never overflow or
        # underflow ridge_fit MSE or loo_leverage_residuals.
        r_scale = float(np.max(np.abs(r_t)))
        r_t_unit = r_t / r_scale if r_scale > 0.0 else np.zeros_like(r_t)

        if r_scale == 0.0:
            delta_w_np = np.zeros((d_out, d_in), dtype=np.float64)
        elif use_exact_null:
            # Solve min_A ||A K_tilde - R_t_unit||_F^2 + eps ||A||_F^2, then rescale A by r_scale
            # and set DeltaW = A U_null^T.
            if auto_loo and m_edit >= 2:
                try:
                    rf = ridge_fit(k_tilde.T, r_t_unit.T, auto_loo=True, fit_intercept=False)
                    a_mat_unit = rf.weights.numpy().T
                    chosen_eps = rf.best_lambda
                except FeedbackError as exc:
                    if exc.code == "fb.overflow":
                        raise
                    rf = ridge_fit(
                        k_tilde.T,
                        r_t_unit.T,
                        lambdas=[eps_f],
                        auto_loo=False,
                        fit_intercept=False,
                    )
                    a_mat_unit = rf.weights.numpy().T
            else:
                rf = ridge_fit(
                    k_tilde.T, r_t_unit.T, lambdas=[eps_f], auto_loo=False, fit_intercept=False
                )
                a_mat_unit = rf.weights.numpy().T
            a_mat = _safe_scale(a_mat_unit, r_scale)
            delta_w_np = _safe_matmul(a_mat, u_null.T)
        else:
            if auto_loo and m_edit >= 2:
                raw_lams = (
                    [lam_f * factor for factor in (1e-2, 1e-1, 1.0, 1e1, 1e2)]
                    if lam_f > 0.0
                    else [0.0, 1e-4, 1e-2, 1.0]
                )
                base_lams = [c for c in raw_lams if math.isfinite(c)]
                best_loo = math.inf
                best_dw: NDArray[np.float64] | None = None
                best_l = lam_f
                for cand_l in base_lams:
                    if not math.isfinite(cand_l):
                        continue
                    dw_cand, h_diag, y_hat_unit = _solve_tikhonov_in_up_basis(
                        k_e,
                        r_t_unit,
                        r_scale,
                        u_p,
                        s_p_unit,
                        kp_scale,
                        rank_p,
                        cand_l,
                        eps_f,
                    )
                    if not bool(np.all(np.isfinite(dw_cand))):
                        continue
                    if float(np.max(h_diag)) >= 1.0 - 1e-12:
                        continue
                    if not bool(np.all(np.isfinite(y_hat_unit))):
                        continue
                    col_loos: list[float] = []
                    ok = True
                    for r_idx in range(d_out):
                        try:
                            lr = loo_leverage_residuals(r_t_unit[r_idx], y_hat_unit[r_idx], h_diag)
                        except EvalError:
                            ok = False
                            break
                        if not math.isfinite(lr.loo_mse):
                            ok = False
                            break
                        col_loos.append(lr.loo_mse)
                    if ok:
                        mean_loo = math.fsum(col_loos) / float(len(col_loos))
                        if math.isfinite(mean_loo) and mean_loo < best_loo:
                            best_loo = mean_loo
                            best_dw = dw_cand
                            best_l = cand_l
                if best_dw is not None:
                    delta_w_np = best_dw
                    chosen_lam = best_l
                else:
                    delta_w_np, _, _ = _solve_tikhonov_in_up_basis(
                        k_e, r_t_unit, r_scale, u_p, s_p_unit, kp_scale, rank_p, lam_f, eps_f
                    )
            else:
                delta_w_np, _, _ = _solve_tikhonov_in_up_basis(
                    k_e, r_t_unit, r_scale, u_p, s_p_unit, kp_scale, rank_p, lam_f, eps_f
                )

        if not bool(np.all(np.isfinite(delta_w_np))):
            raise FeedbackError(
                "null_space_fit delta_w overflowed float64",
                code="fb.overflow",
            )
        delta_w_np = np.where(delta_w_np == 0.0, 0.0, delta_w_np)

        edit_pred = _safe_matmul(delta_w_np, k_e)
        if not bool(np.all(np.isfinite(edit_pred))):
            raise FeedbackError(
                "null_space_fit edit residual overflowed float64",
                code="fb.overflow",
            )
        ep_scale = float(np.max(np.abs(edit_pred))) if edit_pred.size > 0 else 0.0
        res_scale = max(ep_scale, r_scale)
        if res_scale == 0.0:
            edit_res_fro = 0.0
        else:
            edit_res_scaled = (edit_pred / res_scale) - (r_t / res_scale)
            edit_res_fro = _canonical_zero(res_scale * _safe_fro_norm(edit_res_scaled))
        r_norm = 0.0 if r_scale == 0.0 else _canonical_zero(r_scale * _safe_fro_norm(r_t_unit))
        if not (math.isfinite(edit_res_fro) and math.isfinite(r_norm)):
            raise FeedbackError(
                "null_space_fit edit residual norm overflowed float64",
                code="fb.overflow",
            )
        edit_rel_res = _canonical_zero(edit_res_fro / r_norm if r_norm > 0.0 else edit_res_fro)
        if not math.isfinite(edit_rel_res):
            raise FeedbackError(
                "null_space_fit relative residual overflowed float64",
                code="fb.overflow",
            )

        if m_pres == 0:
            pres_drift_fro = 0.0
            pres_drift_max = 0.0
        else:
            pres_drift = _safe_matmul(delta_w_np, k_p)
            if not bool(np.all(np.isfinite(pres_drift))):
                raise FeedbackError(
                    "null_space_fit preservation drift overflowed float64",
                    code="fb.overflow",
                )
            pres_drift_fro = _safe_fro_norm(pres_drift)
            pres_drift_max = _canonical_zero(float(np.max(np.abs(pres_drift))))
            if not (math.isfinite(pres_drift_fro) and math.isfinite(pres_drift_max)):
                raise FeedbackError(
                    "null_space_fit preservation drift overflowed float64",
                    code="fb.overflow",
                )

        if max_drift is not None and (
            not math.isfinite(pres_drift_fro) or pres_drift_fro > max_drift
        ):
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
