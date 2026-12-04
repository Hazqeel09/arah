"""Closed-form gradient-free weight solvers: Woodbury/SVD/Gram & streaming ridge regression with
exact PRESS/LOO regularization selection, Friedman (1989) Regularized LDA, Ledoit-Wolf (2004)
analytical covariance shrinkage, empirical-Bayes positive-part James-Stein shrinkage, Böhning
(1992) single-Cholesky multinomial & prior-anchored MAP MM-IRLS, Chamberlain (1980) matched-pair
conditional logistic regression, inductive class-null-space confounder centering, AlphaEdit
null-space-projected updates, and exact dyadic-rational Bareiss fitting in Q.

All solvers run strictly under ``torch.no_grad()`` (zero autograd / backpropagation), return
frozen dataclasses with canonical JSON ``to_json()``, and are off-POSIX safe (zero imports of
``arah.store`` or ``fcntl``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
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
    "ConditionalLogitResult",
    "ConfounderCenteringResult",
    "ExactRationalFitResult",
    "JamesSteinResult",
    "LedoitWolfResult",
    "MultinomialIRLSResult",
    "NullSpaceFitResult",
    "PriorAnchoredMAPResult",
    "RLDAFitResult",
    "RidgeFitResult",
    "exact_rational_ridge_fit",
    "james_stein_shrink",
    "ledoit_wolf_covariance",
    "matched_pair_conditional_logit_fit",
    "multinomial_irls_fit",
    "null_space_confounder_center",
    "null_space_fit",
    "prior_anchored_map_fit",
    "ridge_fit",
    "rlda_fit",
    "rlda_from_sufficient_stats",
    "stream_ridge_fit",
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
    hat_diag_max: float | None
    n_samples: int
    n_features: int
    n_targets: int
    solver_branch: Literal["primal", "primal_gram", "dual_woodbury"]
    candidate_lambdas: tuple[float, ...]
    candidate_loo_mses: tuple[float | None, ...]
    gcv_mse: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "best_lambda": self.best_lambda,
            "candidate_lambdas": list(self.candidate_lambdas),
            "candidate_loo_mses": list(self.candidate_loo_mses),
            "effective_dof": self.effective_dof,
            "gcv_mse": self.gcv_mse,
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
        train_mse = _scale_sq_metric(train_mse_scaled, y_scale)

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
                loo_mse = _scale_sq_metric(loo_mse_scaled, y_scale)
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


def _safe_ratio(a: float, b: float) -> float:
    """Compute ``a / b`` safely for ``0 <= a <= b`` without underflow RuntimeWarnings."""
    if a == 0.0 or b == 0.0:
        return 0.0
    log_r = math.log(a) - math.log(b)
    if log_r < -745.0:
        return 0.0
    return math.exp(log_r)


def _pow2_scale(max_abs: float) -> float:
    """Return an exact normal power of 2 >= max_abs so dividing introduces zero mantissa loss."""
    if max_abs <= 0.0:
        return 0.0
    _, exp = math.frexp(max_abs)
    return math.ldexp(1.0, max(-1022, min(exp, 1023)))


def _pow2_exp(scale: float) -> int:
    """Return integer exponent ``e`` for a positive power-of-2 float ``scale == 2**e``."""
    _, exp = math.frexp(scale)
    return exp - 1


def _scale_sq_metric(val_scaled: float, scale: float) -> float:
    """Compute ``val_scaled * scale^2`` in Python log-space with zero RuntimeWarnings."""
    v = float(val_scaled)
    s = float(scale)
    if not (math.isfinite(v) and math.isfinite(s)):
        return math.inf
    if v <= 0.0 or s == 0.0:
        return 0.0
    log_res = math.log(v) + 2.0 * math.log(abs(s))
    if log_res > _LOG_MAX_F64:
        return math.inf
    if log_res < -745.0:
        return 0.0
    return _canonical_zero(math.exp(log_res))


def _open_batch_iter(
    batch_iter_factory: Callable[[], Iterable[tuple[Any, Any]]],
) -> Iterator[tuple[Any, Any]]:
    """Invoke ``batch_iter_factory()`` and return an iterator, raising ``fb.invalid`` if invalid."""
    raw = batch_iter_factory()
    if isinstance(raw, str | bytes):
        raise FeedbackError(
            f"batch_iter_factory() must return an iterable of (X_batch, Y_batch) pairs, "
            f"got {type(raw).__name__}",
            code="fb.invalid",
        )
    try:
        return iter(raw)
    except TypeError as exc:
        raise FeedbackError(
            f"batch_iter_factory() must return an iterable of (X_batch, Y_batch) pairs, "
            f"got {type(raw).__name__}",
            code="fb.invalid",
        ) from exc


def _safe_div_scale(arr: NDArray[np.float64], scale: float) -> NDArray[np.float64]:
    """Divide ``arr`` by positive ``scale >= max(|arr|)`` with zero NumPy warnings."""
    if scale == 0.0:
        return np.zeros_like(arr)
    with np.errstate(under="ignore"):
        return arr / scale


def _compute_gcv_mse(train_mse: float, eff_dof: float, n: int) -> float | None:
    """Compute Generalized Cross-Validation score ``train_mse / (1 - eff_dof / n)^2``."""
    if not math.isfinite(train_mse):
        return None
    denom = 1.0 - (eff_dof / float(n))
    if denom <= 1e-12:
        return None
    if train_mse == 0.0:
        return 0.0
    log_gcv = math.log(train_mse) - 2.0 * math.log(denom)
    if log_gcv > _LOG_MAX_F64:
        return None
    if log_gcv < -745.0:
        return 0.0
    return _canonical_zero(math.exp(log_gcv))


def _gram_inv_eig_factors(
    eigvals: NDArray[np.float64],
    eig_max: float,
    x_scale: float,
    n: int,
    d: int,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Tikhonov filters ``filt_j = eig_j / (eig_j + lam_s)`` and inverse scaled
    eigenvalues ``inv_j = 1 / (eig_j + lam_s)`` stably in scaled/log space."""
    r = eigvals.size
    if r == 0 or x_scale == 0.0 or eig_max == 0.0:
        z = np.zeros(r, dtype=np.float64)
        return z, z.copy()

    tol_eig = max(n, d) * _F64_EPS * eig_max
    filt = np.zeros(r, dtype=np.float64)
    inv_eig = np.zeros(r, dtype=np.float64)

    if lam_scaled is not None:
        if lam_scaled == 0.0:
            active = eigvals > tol_eig
            filt[active] = 1.0
            inv_eig[active] = 1.0 / eigvals[active]
            return filt, inv_eig
        active = eigvals > 0.0
        denom = eigvals[active] + lam_scaled
        filt[active] = eigvals[active] / denom
        inv_eig[active] = 1.0 / denom
        return filt, inv_eig

    assert lam_orig is not None
    if lam_orig == 0.0:
        active = eigvals > tol_eig
        filt[active] = 1.0
        inv_eig[active] = 1.0 / eigvals[active]
        return filt, inv_eig

    log_lam_s = math.log(lam_orig) - 2.0 * math.log(x_scale)
    for j in range(r):
        ej = float(eigvals[j])
        if ej <= 0.0:
            continue
        log_e = math.log(ej)
        diff = log_lam_s - log_e
        if diff > 709.0:
            filt[j] = 0.0
        elif diff < -709.0:
            filt[j] = 1.0
        else:
            filt[j] = 1.0 / (1.0 + math.exp(diff))
        log_den = float(np.logaddexp(log_e, log_lam_s))
        neg_log_den = -log_den
        if neg_log_den > _LOG_MAX_F64:
            inv_eig[j] = math.inf
        elif neg_log_den < -745.0:
            inv_eig[j] = 0.0
        else:
            inv_eig[j] = math.exp(neg_log_den)
    return filt, inv_eig


def _gram_weight_factors(
    eigvals: NDArray[np.float64],
    eig_max: float,
    x_scale: float,
    y_scale: float,
    n: int,
    d: int,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> NDArray[np.float64]:
    """Compute ``(y_scale / x_scale) / (eig_j + lam_s)`` stably in log space for Gram solvers."""
    r = eigvals.size
    if r == 0 or x_scale == 0.0 or eig_max == 0.0 or y_scale == 0.0:
        return np.zeros(r, dtype=np.float64)

    tol_eig = max(n, d) * _F64_EPS * eig_max
    log_yx = math.log(y_scale) - math.log(x_scale)
    factors = np.zeros(r, dtype=np.float64)

    if lam_scaled is not None:
        if lam_scaled == 0.0:
            for j in range(r):
                ej = float(eigvals[j])
                if ej <= tol_eig:
                    continue
                log_f = log_yx - math.log(ej)
                if log_f > _LOG_MAX_F64:
                    factors[j] = math.inf
                elif log_f < -745.0:
                    factors[j] = 0.0
                else:
                    factors[j] = math.exp(log_f)
            return factors
        for j in range(r):
            ej = float(eigvals[j])
            if ej <= 0.0:
                continue
            log_f = log_yx - math.log(ej + lam_scaled)
            if log_f > _LOG_MAX_F64:
                factors[j] = math.inf
            elif log_f < -745.0:
                factors[j] = 0.0
            else:
                factors[j] = math.exp(log_f)
        return factors

    assert lam_orig is not None
    if lam_orig == 0.0:
        for j in range(r):
            ej = float(eigvals[j])
            if ej <= tol_eig:
                continue
            log_f = log_yx - math.log(ej)
            if log_f > _LOG_MAX_F64:
                factors[j] = math.inf
            elif log_f < -745.0:
                factors[j] = 0.0
            else:
                factors[j] = math.exp(log_f)
        return factors

    log_lam_s = math.log(lam_orig) - 2.0 * math.log(x_scale)
    for j in range(r):
        ej = float(eigvals[j])
        if ej <= 0.0:
            continue
        log_den = float(np.logaddexp(math.log(ej), log_lam_s))
        log_f = log_yx - log_den
        if log_f > _LOG_MAX_F64:
            factors[j] = math.inf
        elif log_f < -745.0:
            factors[j] = 0.0
        else:
            factors[j] = math.exp(log_f)
    return factors


def _inspect_in_memory_dims(
    X: Any,
    Y: Any,
) -> tuple[int, int, int, bool, bool]:
    """Inspect ``(n, d, k, y_was_1d, supports_chunking)`` without forcing a full float64 copy
    for large ``torch.Tensor`` or ``np.ndarray`` inputs."""
    if isinstance(X, torch.Tensor):
        if X.dtype == torch.bool or X.is_complex():
            raise FeedbackError(
                f"X must be real numeric (not bool/complex), got {X.dtype}",
                code="fb.invalid",
            )
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
            raise FeedbackError(
                f"X must be a 2-D matrix with >= 1 row and >= 1 col(s), got shape {tuple(X.shape)}",
                code="fb.invalid",
            )
        n, d = int(X.shape[0]), int(X.shape[1])
        x_chunkable = True
    elif isinstance(X, np.ndarray):
        if X.dtype == np.bool_ or X.dtype.kind not in {"i", "u", "f"}:
            raise FeedbackError(
                f"X must contain finite real numeric values, got dtype {X.dtype}",
                code="fb.invalid",
            )
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
            raise FeedbackError(
                f"X must be a 2-D matrix with >= 1 row and >= 1 col(s), got shape {X.shape}",
                code="fb.invalid",
            )
        n, d = int(X.shape[0]), int(X.shape[1])
        x_chunkable = True
    else:
        return -1, -1, -1, False, False

    if isinstance(Y, torch.Tensor):
        if Y.dtype == torch.bool or Y.is_complex():
            raise FeedbackError(
                f"Y must be real numeric (not bool/complex), got {Y.dtype}",
                code="fb.invalid",
            )
        if Y.ndim == 1:
            if int(Y.shape[0]) != n:
                raise FeedbackError(
                    f"Y length ({int(Y.shape[0])}) must match X rows ({n})",
                    code="fb.invalid",
                )
            return n, d, 1, True, x_chunkable
        if Y.ndim == 2:
            if int(Y.shape[0]) != n or int(Y.shape[1]) < 1:
                raise FeedbackError(
                    f"Y shape {tuple(Y.shape)} must have {n} rows and >= 1 column",
                    code="fb.invalid",
                )
            return n, d, int(Y.shape[1]), False, x_chunkable
        raise FeedbackError(f"Y must be 1-D or 2-D, got shape {tuple(Y.shape)}", code="fb.invalid")

    if isinstance(Y, np.ndarray):
        if Y.dtype == np.bool_ or Y.dtype.kind not in {"i", "u", "f"}:
            raise FeedbackError(
                f"Y must contain finite real numeric values, got dtype {Y.dtype}",
                code="fb.invalid",
            )
        if Y.ndim == 1:
            if int(Y.shape[0]) != n:
                raise FeedbackError(
                    f"Y length ({int(Y.shape[0])}) must match X rows ({n})",
                    code="fb.invalid",
                )
            return n, d, 1, True, x_chunkable
        if Y.ndim == 2:
            if int(Y.shape[0]) != n or int(Y.shape[1]) < 1:
                raise FeedbackError(
                    f"Y shape {Y.shape} must have {n} rows and >= 1 column",
                    code="fb.invalid",
                )
            return n, d, int(Y.shape[1]), False, x_chunkable
        raise FeedbackError(f"Y must be 1-D or 2-D, got shape {Y.shape}", code="fb.invalid")

    return -1, -1, -1, False, False


def _tsqr_leverage_factors(
    s_scaled: NDArray[np.float64],
    s_scaled_max: float,
    x_scale: float,
    n: int,
    d: int,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> NDArray[np.float64]:
    """Compute ``1 / sqrt(s_scaled^2 + lam_s)`` stably in log-space for TSQR leverage ``h_ii``."""
    r = s_scaled.size
    if r == 0 or x_scale == 0.0 or s_scaled_max == 0.0:
        return np.zeros(r, dtype=np.float64)

    tol_s = max(n, d) * _F64_EPS * s_scaled_max
    out = np.zeros(r, dtype=np.float64)

    if lam_scaled is not None:
        if lam_scaled == 0.0:
            active = s_scaled > tol_s
            out[active] = 1.0 / s_scaled[active]
            return out
        sqrt_lam = math.sqrt(lam_scaled)
        for j in range(r):
            sj = float(s_scaled[j])
            if sj <= 0.0:
                continue
            out[j] = 1.0 / math.hypot(sj, sqrt_lam)
        return out

    assert lam_orig is not None
    if lam_orig == 0.0:
        active = s_scaled > tol_s
        out[active] = 1.0 / s_scaled[active]
        return out

    log_lam_s = math.log(lam_orig) - 2.0 * math.log(x_scale)
    for j in range(r):
        sj = float(s_scaled[j])
        if sj <= 0.0:
            continue
        log_a = -0.5 * float(np.logaddexp(2.0 * math.log(sj), log_lam_s))
        if log_a > _LOG_MAX_F64:
            out[j] = math.inf
        elif log_a < -745.0:
            out[j] = 0.0
        else:
            out[j] = math.exp(log_a)
    return out


def _solve_ridge_primal_tsqr(
    batch_iter_factory: Callable[[], Iterable[tuple[Any, Any]]],
    *,
    n: int,
    d: int,
    k: int,
    y_was_1d: bool,
    x_scale_p1: float,
    y_scale_p1: float,
    x_mean_s_p1: NDArray[np.float64],
    y_mean_s_p1: NDArray[np.float64],
    lambdas: float | Sequence[float] | None,
    auto_loo: bool,
    fit_intercept: bool,
    target_dtype: torch.dtype,
    solver_branch: Literal["primal", "primal_gram"],
) -> RidgeFitResult:
    """Chunked Tall-Skinny QR (TSQR) fallback for ill-conditioned or offset-heavy primal ridge.

    Accumulates an upper-triangular ``(<= d+k, d+k)`` factor ``R`` via streaming
    ``qr(vstack([R, [X_b, Y_b]]))`` with ``O((d+k)^2 + B(d+k))`` peak RAM — never allocating
    an ``N x d`` float64 copy and never squaring ``kappa(X)`` — then runs thin SVD on ``R_xx``
    and a second chunked streaming pass for exact PRESS / LOO.
    """
    with torch.no_grad():
        exp_xp1 = _pow2_exp(x_scale_p1) if x_scale_p1 > 0.0 else 0
        exp_yp1 = _pow2_exp(y_scale_p1) if y_scale_p1 > 0.0 else 0
        xr_scale = 0.0
        yr_scale = 0.0
        r_aug = np.zeros((0, d + k), dtype=np.float64)
        n_tsqr = 0

        for batch_idx, pair in enumerate(_open_batch_iter(batch_iter_factory)):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise FeedbackError(
                    f"TSQR batch {batch_idx} must be a 2-tuple (X_batch, Y_batch)",
                    code="fb.invalid",
                )
            xb_raw, yb_raw = pair
            xb = _as_2d_matrix(xb_raw, f"X_batch[{batch_idx}]")
            m = int(xb.shape[0])
            yb, _ = _as_targets(yb_raw, f"Y_batch[{batch_idx}]", m)
            if int(xb.shape[1]) != d or int(yb.shape[1]) != k:
                raise FeedbackError(
                    f"TSQR batch {batch_idx} shape mismatch with pass 1",
                    code="fb.invalid",
                )
            n_tsqr += m

            xs_p1 = _safe_div_scale(xb, x_scale_p1)
            ys_p1 = _safe_div_scale(yb, y_scale_p1)
            xw_p1 = (xs_p1 - x_mean_s_p1[None, :]) if fit_intercept else xs_p1
            yw_p1 = (ys_p1 - y_mean_s_p1[None, :]) if fit_intercept else ys_p1

            cx = float(np.max(np.abs(xw_p1)))
            if cx > xr_scale and x_scale_p1 > 0.0:
                raw_er = _pow2_exp(_pow2_scale(cx))
                clamped_tot = max(-1022, min(1023, exp_xp1 + raw_er))
                new_xr = math.ldexp(1.0, clamped_tot - exp_xp1)
                if new_xr > xr_scale:
                    rx = _safe_ratio(xr_scale, new_xr)
                    if r_aug.shape[0] > 0:
                        r_aug[:, :d] = r_aug[:, :d] * rx
                    xr_scale = new_xr

            cy = float(np.max(np.abs(yw_p1)))
            if cy > yr_scale and y_scale_p1 > 0.0:
                raw_ey = _pow2_exp(_pow2_scale(cy))
                clamped_tot_y = max(-1022, min(1023, exp_yp1 + raw_ey))
                new_yr = math.ldexp(1.0, clamped_tot_y - exp_yp1)
                if new_yr > yr_scale:
                    ry = _safe_ratio(yr_scale, new_yr)
                    if r_aug.shape[0] > 0:
                        r_aug[:, d:] = r_aug[:, d:] * ry
                    yr_scale = new_yr

            xs_b = _safe_div_scale(xw_p1, xr_scale)
            ys_b = _safe_div_scale(yw_p1, yr_scale)
            chunk_aug = np.hstack([xs_b, ys_b])
            stacked = chunk_aug if r_aug.shape[0] == 0 else np.vstack([r_aug, chunk_aug])
            r_aug = np.linalg.qr(stacked, mode="r")

        if n_tsqr != n:
            raise FeedbackError(
                f"TSQR pass sample count ({n_tsqr}) does not match pass 1 ({n})",
                code="fb.invalid",
            )

        x_eff_scale = (
            math.ldexp(1.0, exp_xp1 + _pow2_exp(xr_scale))
            if (x_scale_p1 > 0.0 and xr_scale > 0.0)
            else 0.0
        )
        y_eff_scale = (
            math.ldexp(1.0, exp_yp1 + _pow2_exp(yr_scale))
            if (y_scale_p1 > 0.0 and yr_scale > 0.0)
            else 0.0
        )

        r_x = min(n, d)
        if x_eff_scale == 0.0 or r_aug.shape[0] == 0:
            s_scaled = np.zeros(r_x, dtype=np.float64)
            v_mat = np.eye(d, dtype=np.float64)[:, :r_x].copy()
            uty_scaled = np.zeros((r_x, k), dtype=np.float64)
        else:
            r_xx = r_aug[:r_x, :d]
            r_xy = r_aug[:r_x, d:]
            u_r, s_raw, vt = np.linalg.svd(r_xx, full_matrices=False)
            s_scaled = s_raw.copy()
            if fit_intercept and s_scaled.size == n and s_scaled.size > 0:
                s_scaled[n - 1] = 0.0
            v_mat = np.ascontiguousarray(vt.T, dtype=np.float64)
            uty_scaled = (
                np.zeros((r_x, k), dtype=np.float64) if y_eff_scale == 0.0 else u_r.T @ r_xy
            )

        s_scaled_max = float(np.max(s_scaled)) if s_scaled.size > 0 else 0.0

        use_scaled_grid = False
        eval_lams_scaled: list[float] | None = None
        if lambdas is None:
            if x_eff_scale == 0.0 or s_scaled_max == 0.0:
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
                eval_lams = [_report_orig_lambda(ls, x_eff_scale) for ls in eval_lams_scaled]
        else:
            cand_lams = _check_lambda_grid(lambdas)
            eval_lams = cand_lams if auto_loo else [cand_lams[0]]

        m_cands = len(eval_lams)
        filts = np.zeros((m_cands, r_x), dtype=np.float64)
        a_vecs = np.zeros((m_cands, r_x), dtype=np.float64)
        c_mats = np.zeros((m_cands, r_x, k), dtype=np.float64)
        finite_mask = np.ones(m_cands, dtype=np.bool_)

        for idx, lam_rep in enumerate(eval_lams):
            lam_sc = (
                eval_lams_scaled[idx]
                if (use_scaled_grid and eval_lams_scaled is not None)
                else None
            )
            lam_or = None if use_scaled_grid else lam_rep
            filts[idx] = _ridge_filter_vector(
                s_scaled,
                s_scaled_max,
                x_eff_scale,
                n,
                d,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
            )
            a_vec = _tsqr_leverage_factors(
                s_scaled,
                s_scaled_max,
                x_eff_scale,
                n,
                d,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
            )
            c_vec = _ridge_weight_factors(
                s_scaled,
                s_scaled_max,
                x_eff_scale,
                x_eff_scale,
                n,
                d,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
            )
            if not (bool(np.all(np.isfinite(a_vec))) and bool(np.all(np.isfinite(c_vec)))):
                finite_mask[idx] = False
            else:
                a_vecs[idx] = a_vec
                if y_eff_scale > 0.0:
                    c_mats[idx] = c_vec[:, None] * uty_scaled

        train_rss: list[float] = [0.0] * m_cands
        loo_rss: list[float] = [0.0] * m_cands
        hat_max: list[float] = [0.0] * m_cands
        singular_flags: list[bool] = [not bool(finite_mask[idx]) for idx in range(m_cands)]
        loo_overflow_flags: list[bool] = [False] * m_cands

        n_pass2 = 0
        intercept_h = (1.0 / float(n)) if fit_intercept else 0.0

        for batch_idx, pair in enumerate(_open_batch_iter(batch_iter_factory)):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise FeedbackError(
                    f"pass 2 batch {batch_idx} must be a 2-tuple (X_batch, Y_batch)",
                    code="fb.invalid",
                )
            xb_raw, yb_raw = pair
            xb = _as_2d_matrix(xb_raw, f"X_batch[{batch_idx}]")
            m = int(xb.shape[0])
            yb, _ = _as_targets(yb_raw, f"Y_batch[{batch_idx}]", m)
            if int(xb.shape[1]) != d or int(yb.shape[1]) != k:
                raise FeedbackError(
                    f"pass 2 batch {batch_idx} shape mismatch with pass 1",
                    code="fb.invalid",
                )
            n_pass2 += m

            xs_p1 = _safe_div_scale(xb, x_scale_p1)
            ys_p1 = _safe_div_scale(yb, y_scale_p1)
            xw_p1 = (xs_p1 - x_mean_s_p1[None, :]) if fit_intercept else xs_p1
            yw_p1 = (ys_p1 - y_mean_s_p1[None, :]) if fit_intercept else ys_p1
            xc_s = _safe_div_scale(xw_p1, xr_scale)
            yc_s = _safe_div_scale(yw_p1, yr_scale)

            z_chunk = xc_s @ v_mat  # shape (m, r_x)
            for idx in range(m_cands):
                if not finite_mask[idx]:
                    continue
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    za = z_chunk * a_vecs[idx][None, :]
                    h_col = np.sum(za * za, axis=1) + intercept_h
                h_col = np.clip(h_col, 0.0, 1.0)
                c_h_max = float(np.max(h_col))
                if c_h_max > hat_max[idx]:
                    hat_max[idx] = c_h_max
                if c_h_max >= 1.0 - 1e-12:
                    singular_flags[idx] = True

                if y_eff_scale > 0.0:
                    y_hat_s = z_chunk @ c_mats[idx]
                    res_s = yc_s - y_hat_s
                    train_rss[idx] += float(np.sum(res_s * res_s))
                    if not singular_flags[idx] and not loo_overflow_flags[idx]:
                        denom = 1.0 - h_col
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            loo_res = res_s / denom[:, None]
                            sq_sum = float(np.sum(loo_res * loo_res))
                        if math.isfinite(sq_sum):
                            loo_rss[idx] += sq_sum
                        else:
                            loo_overflow_flags[idx] = True

        if n_pass2 != n:
            raise FeedbackError(
                f"pass 2 sample count ({n_pass2}) does not match pass 1 ({n})",
                code="fb.invalid",
            )

        cand_loos_out: list[float | None] = []
        best_idx_opt: int | None = None
        best_loo_scaled = math.inf
        best_train_mse_val = 0.0
        best_loo_mse_val: float | None = None
        best_hat_max_val = 0.0
        best_loo_ovf = False
        any_loo_overflow = False

        nk = float(n * k)
        for idx in range(m_cands):
            if y_eff_scale == 0.0:
                tr_mse = 0.0
                loo_s: float | None = None if singular_flags[idx] else 0.0
                loo_orig: float | None = None if singular_flags[idx] else 0.0
                ovf = False
            else:
                tr_mse_s = train_rss[idx] / nk
                tr_mse = _scale_sq_metric(tr_mse_s, y_eff_scale)
                if singular_flags[idx]:
                    loo_s = None
                    loo_orig = None
                    ovf = False
                elif loo_overflow_flags[idx] or not math.isfinite(loo_rss[idx]):
                    loo_s = None
                    loo_orig = None
                    ovf = True
                else:
                    loo_s = _canonical_zero(loo_rss[idx] / nk)
                    loo_orig = _scale_sq_metric(loo_s, y_eff_scale)
                    if not math.isfinite(loo_orig):
                        loo_orig = None
                        ovf = True
                    else:
                        ovf = False
            if ovf:
                any_loo_overflow = True
            cand_loos_out.append(loo_orig)
            if auto_loo:
                if loo_s is not None and not ovf and loo_s < best_loo_scaled:
                    best_loo_scaled = loo_s
                    best_idx_opt = idx
                    best_train_mse_val = tr_mse
                    best_loo_mse_val = loo_orig
                    best_hat_max_val = _canonical_zero(hat_max[idx])
                    best_loo_ovf = ovf
            else:
                best_idx_opt = 0
                best_train_mse_val = tr_mse
                best_loo_mse_val = loo_orig
                best_hat_max_val = _canonical_zero(hat_max[idx])
                best_loo_ovf = ovf

        if best_idx_opt is None:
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

        if (
            not math.isfinite(best_train_mse_val)
            or best_loo_ovf
            or (best_loo_mse_val is not None and not math.isfinite(best_loo_mse_val))
        ):
            raise FeedbackError("ridge_fit MSE overflowed float64", code="fb.overflow")

        best_idx = best_idx_opt
        best_lam = eval_lams[best_idx]
        best_lam_sc = (
            eval_lams_scaled[best_idx]
            if (use_scaled_grid and eval_lams_scaled is not None)
            else None
        )
        best_lam_or = None if use_scaled_grid else best_lam
        filt_star = filts[best_idx]
        eff_dof_out = _canonical_zero(
            min(float(n), math.fsum(filt_star.tolist()) + (1.0 if fit_intercept else 0.0))
        )
        gcv_mse_out = _compute_gcv_mse(best_train_mse_val, eff_dof_out, n)

        w_factors = _ridge_weight_factors(
            s_scaled,
            s_scaled_max,
            x_eff_scale,
            y_eff_scale,
            n,
            d,
            lam_orig=best_lam_or,
            lam_scaled=best_lam_sc,
        )
        scaled_coeff = np.zeros_like(uty_scaled)
        for j in range(r_x):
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

        w_np = _safe_matmul(v_mat, scaled_coeff)
        if not bool(np.all(np.isfinite(w_np))):
            raise FeedbackError("ridge_fit weights overflowed float64", code="fb.overflow")
        w_np = np.where(w_np == 0.0, 0.0, w_np)

        intercept_tensor: torch.Tensor | None = None
        if fit_intercept:
            x_mean_orig = _safe_scale(x_mean_s_p1.reshape(1, d), x_scale_p1)
            y_mean_orig = _safe_scale(y_mean_s_p1.reshape(1, k), y_scale_p1)
            if not (
                bool(np.all(np.isfinite(x_mean_orig))) and bool(np.all(np.isfinite(y_mean_orig)))
            ):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = (y_mean_orig - _safe_matmul(x_mean_orig, w_np)).reshape(k)
            if not bool(np.all(np.isfinite(b_np))):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = np.where(b_np == 0.0, 0.0, b_np)
            intercept_f64 = torch.from_numpy(b_np.reshape(()) if y_was_1d else b_np.copy()).to(
                torch.float64
            )
            intercept_tensor = intercept_f64.to(target_dtype)
            if not bool(torch.isfinite(intercept_tensor).all().item()):
                raise FeedbackError(
                    f"ridge_fit intercept overflowed target dtype {target_dtype}",
                    code="fb.overflow",
                )

        f_sq = math.fsum((filt_star * filt_star).tolist()) + (1.0 if fit_intercept else 0.0)
        null_r2 = _canonical_zero(min(1.0, f_sq / float(n)))

        w_out = w_np.reshape(d) if y_was_1d else w_np
        weights_tensor = torch.from_numpy(w_out.copy()).to(torch.float64).to(target_dtype)
        if not bool(torch.isfinite(weights_tensor).all().item()):
            raise FeedbackError(
                f"ridge_fit weights overflowed target dtype {target_dtype}",
                code="fb.overflow",
            )

    return RidgeFitResult(
        weights=weights_tensor,
        intercept=intercept_tensor,
        best_lambda=_canonical_zero(best_lam),
        train_mse=best_train_mse_val,
        loo_mse=best_loo_mse_val,
        effective_dof=eff_dof_out,
        null_r2_floor=null_r2,
        hat_diag_max=best_hat_max_val,
        n_samples=n,
        n_features=d,
        n_targets=k,
        solver_branch=solver_branch,
        candidate_lambdas=tuple(_canonical_zero(v) for v in eval_lams),
        candidate_loo_mses=tuple(cand_loos_out),
        gcv_mse=gcv_mse_out,
    )


def _solve_ridge_stream_chan_tsqr_one_pass(
    batch_iter_factory: Callable[[], Iterable[tuple[Any, Any]]],
    *,
    lambdas: float | Sequence[float] | None,
    fit_intercept: bool,
    target_dtype: torch.dtype = torch.float64,
    solver_branch: Literal["primal", "primal_gram"] = "primal_gram",
) -> RidgeFitResult:
    """Strictly 1-pass streaming Chan-TSQR ridge solver with exact 1-pass GCV selection.

    Accumulates an upper-triangular ``(<= d+k, d+k)`` QR factor ``R`` in a single pass with
    ``O((d+k)^2 + B(d+k))`` peak RAM and exact power-of-2 dynamic scaling — never squaring
    ``kappa(X)``:

    * ``fit_intercept=False``: stacks ``[xs_b, ys_b]`` into ``R`` via ``qr(vstack([R, ...]))``.
    * ``fit_intercept=True``: maintains ``(n_total, x_mean_s, y_mean_s, R_c)`` and folds each
      batch's centered block ``[xs_b - mu_xb, ys_b - mu_yb]`` plus Chan's exact rank-1 mean-shift
      row ``sqrt(n_acc * m / (n_acc + m)) * [mu_xb - mu_x, mu_yb - mu_y]`` via QR.

    Solves via thin SVD of ``R_xx`` and evaluates exact non-subtractive
    ``train_rss = ||(1 - filt) * (U_r^T R_xy)||_F^2 + ||R_yy||_F^2`` and 1-pass GCV.
    """
    n_total = 0
    d_dim: int | None = None
    k_dim: int | None = None
    y_was_1d_flag: bool | None = None
    x_scale = 0.0
    y_scale = 0.0
    x_mean_s: NDArray[np.float64] | None = None
    y_mean_s: NDArray[np.float64] | None = None
    r_aug: NDArray[np.float64] | None = None

    with torch.no_grad():
        for batch_idx, pair in enumerate(_open_batch_iter(batch_iter_factory)):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise FeedbackError(
                    f"batch {batch_idx} must be a 2-tuple (X_batch, Y_batch)",
                    code="fb.invalid",
                )
            xb_raw, yb_raw = pair
            xb = _as_2d_matrix(xb_raw, f"X_batch[{batch_idx}]")
            m, d_cur = int(xb.shape[0]), int(xb.shape[1])
            yb, y1d_cur = _as_targets(yb_raw, f"Y_batch[{batch_idx}]", m)
            k_cur = int(yb.shape[1])

            if d_dim is None:
                d_dim = d_cur
                k_dim = k_cur
                y_was_1d_flag = y1d_cur
                x_mean_s = np.zeros(d_dim, dtype=np.float64)
                y_mean_s = np.zeros(k_dim, dtype=np.float64)
                r_aug = np.zeros((0, d_dim + k_dim), dtype=np.float64)
            else:
                if d_cur != d_dim:
                    raise FeedbackError(
                        f"batch {batch_idx} feature dim ({d_cur}) does not match initial ({d_dim})",
                        code="fb.invalid",
                    )
                if k_cur != k_dim or y1d_cur != y_was_1d_flag:
                    raise FeedbackError(
                        f"batch {batch_idx} target shape inconsistent with initial batches",
                        code="fb.invalid",
                    )

            assert x_mean_s is not None
            assert y_mean_s is not None
            assert r_aug is not None

            cx = float(np.max(np.abs(xb)))
            cy = float(np.max(np.abs(yb)))
            if cx > x_scale:
                new_x_scale = _pow2_scale(cx)
                if new_x_scale > x_scale:
                    rx = _safe_ratio(x_scale, new_x_scale)
                    with np.errstate(under="ignore"):
                        x_mean_s = x_mean_s * rx
                        if r_aug.shape[0] > 0:
                            r_aug[:, :d_dim] = r_aug[:, :d_dim] * rx
                    x_scale = new_x_scale
            if cy > y_scale:
                new_y_scale = _pow2_scale(cy)
                if new_y_scale > y_scale:
                    ry = _safe_ratio(y_scale, new_y_scale)
                    with np.errstate(under="ignore"):
                        y_mean_s = y_mean_s * ry
                        if r_aug.shape[0] > 0:
                            r_aug[:, d_dim:] = r_aug[:, d_dim:] * ry
                    y_scale = new_y_scale

            xs_b = _safe_div_scale(xb, x_scale)
            ys_b = _safe_div_scale(yb, y_scale)

            if not fit_intercept:
                chunk_aug = np.hstack([xs_b, ys_b])
                stacked = chunk_aug if r_aug.shape[0] == 0 else np.vstack([r_aug, chunk_aug])
                r_aug = np.linalg.qr(stacked, mode="r")
                n_total += m
            else:
                mx_b = np.mean(xs_b, axis=0)
                my_b = np.mean(ys_b, axis=0)
                xc_b = xs_b - mx_b[None, :]
                yc_b = ys_b - my_b[None, :]
                chunk_aug = np.hstack([xc_b, yc_b])
                if n_total == 0:
                    x_mean_s = mx_b
                    y_mean_s = my_b
                    r_aug = np.linalg.qr(chunk_aug, mode="r")
                    n_total = m
                else:
                    n_new = n_total + m
                    dx = mx_b - x_mean_s
                    dy = my_b - y_mean_s
                    sqrt_w_chan = math.sqrt((float(n_total) * float(m)) / float(n_new))
                    x_mean_s = x_mean_s + (float(m) / float(n_new)) * dx
                    y_mean_s = y_mean_s + (float(m) / float(n_new)) * dy
                    chan_row = np.concatenate([sqrt_w_chan * dx, sqrt_w_chan * dy]).reshape(
                        1, d_dim + k_dim
                    )
                    stacked = np.vstack([r_aug, chunk_aug, chan_row])
                    r_aug = np.linalg.qr(stacked, mode="r")
                    n_total = n_new

        if n_total == 0 or d_dim is None or k_dim is None or y_was_1d_flag is None:
            raise FeedbackError("batch_iter_factory yielded zero batches", code="fb.invalid")
        assert x_mean_s is not None
        assert y_mean_s is not None
        assert r_aug is not None

        n, d, k = n_total, d_dim, k_dim
        y_was_1d = y_was_1d_flag

        # Split upper-triangular R at min(rows, d) so R[r_split:, :d] is identically zero even
        # when n < d with multiple batches and leading zero feature columns.
        r_split = min(int(r_aug.shape[0]), d)
        r_xx_raw = r_aug[:r_split, :d]
        r_xy_raw = r_aug[:r_split, d:]
        r_yy_raw = r_aug[r_split:, d:]

        rx_max = float(np.max(np.abs(r_xx_raw))) if r_xx_raw.size > 0 else 0.0
        if x_scale > 0.0 and rx_max > 0.0:
            exp_x = _pow2_exp(x_scale)
            raw_er = _pow2_exp(_pow2_scale(rx_max))
            clamped_x = max(-1022, min(1023, exp_x + raw_er))
            post_exp_x = max(-1022, min(1023, clamped_x - exp_x))
            rx_post = math.ldexp(1.0, post_exp_x)
            x_eff_scale = math.ldexp(1.0, exp_x + post_exp_x)
            r_xx_u = _safe_div_scale(r_xx_raw, rx_post)
            u_r, s_raw, vt = np.linalg.svd(r_xx_u, full_matrices=False)
            s_scaled = s_raw.copy()
            max_rank = min(n - 1, d) if fit_intercept else min(n, d)
            if s_scaled.size > max_rank:
                s_scaled[max_rank:] = 0.0
            v_mat = np.ascontiguousarray(vt.T, dtype=np.float64)
        else:
            x_eff_scale = 0.0
            s_scaled = np.zeros(r_split, dtype=np.float64)
            v_mat = np.eye(d, dtype=np.float64)[:, :r_split].copy()
            u_r = np.eye(r_split, dtype=np.float64)

        ry_max = max(
            float(np.max(np.abs(r_xy_raw))) if r_xy_raw.size > 0 else 0.0,
            float(np.max(np.abs(r_yy_raw))) if r_yy_raw.size > 0 else 0.0,
        )
        if y_scale > 0.0 and ry_max > 0.0:
            exp_y = _pow2_exp(y_scale)
            raw_ey = _pow2_exp(_pow2_scale(ry_max))
            clamped_y = max(-1022, min(1023, exp_y + raw_ey))
            post_exp_y = max(-1022, min(1023, clamped_y - exp_y))
            ry_post = math.ldexp(1.0, post_exp_y)
            y_eff_scale = math.ldexp(1.0, exp_y + post_exp_y)
            r_xy_u = _safe_div_scale(r_xy_raw, ry_post)
            r_yy_u = _safe_div_scale(r_yy_raw, ry_post)
            uty_scaled = u_r.T @ r_xy_u
            with np.errstate(under="ignore"):
                ryy_sq_s = (
                    float(math.fsum((r_yy_u * r_yy_u).ravel().tolist())) if r_yy_u.size > 0 else 0.0
                )
        else:
            y_eff_scale = 0.0
            uty_scaled = np.zeros((r_split, k), dtype=np.float64)
            ryy_sq_s = 0.0

        s_scaled_max = float(np.max(s_scaled)) if s_scaled.size > 0 else 0.0

        use_scaled_grid = False
        eval_lams_scaled: list[float] | None = None
        if lambdas is None:
            if x_eff_scale == 0.0 or s_scaled_max == 0.0:
                eval_lams = [1.0]
            else:
                use_scaled_grid = True
                s2_scaled_max = s_scaled_max * s_scaled_max
                eval_lams_scaled = [
                    _canonical_zero(float(v))
                    for v in np.geomspace(
                        1e-6 * s2_scaled_max, 1e2 * s2_scaled_max, num=25
                    ).tolist()
                ]
                eval_lams = [_report_orig_lambda(ls, x_eff_scale) for ls in eval_lams_scaled]
        else:
            eval_lams = _check_lambda_grid(lambdas)

        m_cands = len(eval_lams)
        with np.errstate(under="ignore"):
            uty_row_sq = np.sum(uty_scaled * uty_scaled, axis=1)

        best_idx = 0
        best_gcv_scaled = math.inf
        best_train_mse = 0.0
        best_gcv_mse: float | None = None
        best_eff_dof = 0.0
        best_filt = np.zeros(r_split, dtype=np.float64)
        any_valid_gcv = False
        nk = float(n * k)

        for idx, lam_rep in enumerate(eval_lams):
            lam_sc = (
                eval_lams_scaled[idx]
                if (use_scaled_grid and eval_lams_scaled is not None)
                else None
            )
            lam_or = None if use_scaled_grid else lam_rep
            f_vec = _ridge_filter_vector(
                s_scaled,
                s_scaled_max,
                x_eff_scale,
                n,
                d,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
            )
            eff_d = _canonical_zero(
                min(float(n), math.fsum(f_vec.tolist()) + (1.0 if fit_intercept else 0.0))
            )
            if y_eff_scale == 0.0:
                tr_mse_s = 0.0
                tr_mse = 0.0
            else:
                one_minus_f = 1.0 - f_vec
                with np.errstate(under="ignore"):
                    proj_rss_s = float(
                        math.fsum(((one_minus_f * one_minus_f) * uty_row_sq).tolist())
                    )
                tr_rss_s = proj_rss_s + ryy_sq_s
                tr_mse_s = tr_rss_s / nk
                tr_mse = _scale_sq_metric(tr_mse_s, y_eff_scale)

            gcv_s = _compute_gcv_mse(tr_mse_s, eff_d, n)
            gcv_orig = (
                None
                if gcv_s is None
                else (
                    0.0
                    if (gcv_s == 0.0 or y_eff_scale == 0.0)
                    else _scale_sq_metric(gcv_s, y_eff_scale)
                )
            )
            if gcv_orig is not None and not math.isfinite(gcv_orig):
                gcv_orig = None

            if gcv_s is not None and gcv_s < best_gcv_scaled:
                any_valid_gcv = True
                best_gcv_scaled = gcv_s
                best_idx = idx
                best_train_mse = tr_mse
                best_gcv_mse = gcv_orig
                best_eff_dof = eff_d
                best_filt = f_vec
            elif not any_valid_gcv and idx == 0:
                best_train_mse = tr_mse
                best_gcv_mse = gcv_orig
                best_eff_dof = eff_d
                best_filt = f_vec

        if not math.isfinite(best_train_mse):
            raise FeedbackError("stream_ridge_fit MSE overflowed float64", code="fb.overflow")

        best_lam = eval_lams[best_idx]
        best_lam_sc = (
            eval_lams_scaled[best_idx]
            if (use_scaled_grid and eval_lams_scaled is not None)
            else None
        )
        best_lam_or = None if use_scaled_grid else best_lam

        w_factors = _ridge_weight_factors(
            s_scaled,
            s_scaled_max,
            x_eff_scale,
            y_eff_scale,
            n,
            d,
            lam_orig=best_lam_or,
            lam_scaled=best_lam_sc,
        )
        scaled_coeff = np.zeros_like(uty_scaled)
        for j in range(r_split):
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

        w_np = _safe_matmul(v_mat, scaled_coeff)
        if not bool(np.all(np.isfinite(w_np))):
            raise FeedbackError("ridge_fit weights overflowed float64", code="fb.overflow")
        w_np = np.where(w_np == 0.0, 0.0, w_np)

        intercept_tensor: torch.Tensor | None = None
        if fit_intercept:
            x_mean_orig = _safe_scale(x_mean_s.reshape(1, d), x_scale)
            y_mean_orig = _safe_scale(y_mean_s.reshape(1, k), y_scale)
            if not (
                bool(np.all(np.isfinite(x_mean_orig))) and bool(np.all(np.isfinite(y_mean_orig)))
            ):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = (y_mean_orig - _safe_matmul(x_mean_orig, w_np)).reshape(k)
            if not bool(np.all(np.isfinite(b_np))):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = np.where(b_np == 0.0, 0.0, b_np)
            intercept_f64 = torch.from_numpy(b_np.reshape(()) if y_was_1d else b_np.copy()).to(
                torch.float64
            )
            intercept_tensor = intercept_f64.to(target_dtype)
            if not bool(torch.isfinite(intercept_tensor).all().item()):
                raise FeedbackError(
                    f"ridge_fit intercept overflowed target dtype {target_dtype}",
                    code="fb.overflow",
                )

        f_sq = math.fsum((best_filt * best_filt).tolist()) + (1.0 if fit_intercept else 0.0)
        null_r2 = _canonical_zero(min(1.0, f_sq / float(n)))

        w_out = w_np.reshape(d) if y_was_1d else w_np
        weights_tensor = torch.from_numpy(w_out.copy()).to(torch.float64).to(target_dtype)
        if not bool(torch.isfinite(weights_tensor).all().item()):
            raise FeedbackError(
                f"ridge_fit weights overflowed target dtype {target_dtype}",
                code="fb.overflow",
            )

    return RidgeFitResult(
        weights=weights_tensor,
        intercept=intercept_tensor,
        best_lambda=_canonical_zero(best_lam),
        train_mse=best_train_mse,
        loo_mse=None,
        effective_dof=best_eff_dof,
        null_r2_floor=null_r2,
        hat_diag_max=None,
        n_samples=n,
        n_features=d,
        n_targets=k,
        solver_branch=solver_branch,
        candidate_lambdas=tuple(_canonical_zero(v) for v in eval_lams),
        candidate_loo_mses=tuple([None] * m_cands),
        gcv_mse=best_gcv_mse,
    )


def _solve_ridge_primal_gram(
    batch_iter_factory: Callable[[], Iterable[tuple[Any, Any]]],
    *,
    lambdas: float | Sequence[float] | None,
    auto_loo: bool,
    fit_intercept: bool,
    target_dtype: torch.dtype = torch.float64,
    solver_branch: Literal["primal", "primal_gram"] = "primal",
) -> RidgeFitResult:
    """Chunked / out-of-core primal Gram ridge solver with automatic TSQR conditioning fallback.

    Accumulates exact centered or uncentered sufficient statistics ``G = X^T X`` (``d x d``)
    and ``B = X^T Y`` (``d x k``) in mini-batch chunks using Chan's parallel covariance update
    with exact power-of-2 dynamic scale normalization so peak RAM stays
    ``O(d^2 + chunk_size * d)``.

    Checks for ill-conditioning (``kappa(X) >= 1e4``) or offset cancellation after Pass 1 and
    automatically falls back to chunked Tall-Skinny QR (:func:`_solve_ridge_primal_tsqr`)
    whenever needed so ``kappa(X)`` is never squared; for well-conditioned data, runs a
    second chunked pass to compute exact streaming PRESS / LOO without storing ``H``.
    """
    n_total = 0
    d_dim: int | None = None
    k_dim: int | None = None
    y_was_1d_flag: bool | None = None
    x_scale = 0.0
    y_scale = 0.0
    x_mean_s: NDArray[np.float64] | None = None
    y_mean_s: NDArray[np.float64] | None = None
    x_m2_s: NDArray[np.float64] | None = None
    g_s: NDArray[np.float64] | None = None
    b_s: NDArray[np.float64] | None = None

    with torch.no_grad():
        # --- Pass 1: accumulate exact Gram sufficient statistics in chunks ---
        for batch_idx, pair in enumerate(_open_batch_iter(batch_iter_factory)):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise FeedbackError(
                    f"batch {batch_idx} must be a 2-tuple (X_batch, Y_batch)",
                    code="fb.invalid",
                )
            xb_raw, yb_raw = pair
            xb = _as_2d_matrix(xb_raw, f"X_batch[{batch_idx}]")
            m, d_cur = int(xb.shape[0]), int(xb.shape[1])
            yb, y1d_cur = _as_targets(yb_raw, f"Y_batch[{batch_idx}]", m)
            k_cur = int(yb.shape[1])

            if d_dim is None:
                d_dim = d_cur
                k_dim = k_cur
                y_was_1d_flag = y1d_cur
                x_mean_s = np.zeros(d_dim, dtype=np.float64)
                y_mean_s = np.zeros(k_dim, dtype=np.float64)
                x_m2_s = np.zeros(d_dim, dtype=np.float64)
                g_s = np.zeros((d_dim, d_dim), dtype=np.float64)
                b_s = np.zeros((d_dim, k_dim), dtype=np.float64)
            else:
                if d_cur != d_dim:
                    raise FeedbackError(
                        f"batch {batch_idx} feature dim ({d_cur}) does not match initial ({d_dim})",
                        code="fb.invalid",
                    )
                if k_cur != k_dim or y1d_cur != y_was_1d_flag:
                    raise FeedbackError(
                        f"batch {batch_idx} target shape inconsistent with initial batches",
                        code="fb.invalid",
                    )

            assert x_mean_s is not None
            assert y_mean_s is not None
            assert x_m2_s is not None
            assert g_s is not None
            assert b_s is not None

            cx = float(np.max(np.abs(xb)))
            cy = float(np.max(np.abs(yb)))
            if cx > x_scale:
                new_x_scale = _pow2_scale(cx)
                if new_x_scale > x_scale:
                    rx = _safe_ratio(x_scale, new_x_scale)
                    rx2 = 0.0 if rx == 0.0 else (0.0 if 2.0 * math.log(rx) < -745.0 else rx * rx)
                    x_mean_s = x_mean_s * rx
                    x_m2_s = x_m2_s * rx2
                    g_s = g_s * rx2
                    b_s = b_s * rx
                    x_scale = new_x_scale
            if cy > y_scale:
                new_y_scale = _pow2_scale(cy)
                if new_y_scale > y_scale:
                    ry = _safe_ratio(y_scale, new_y_scale)
                    y_mean_s = y_mean_s * ry
                    b_s = b_s * ry
                    y_scale = new_y_scale

            xs_b = _safe_div_scale(xb, x_scale)
            ys_b = _safe_div_scale(yb, y_scale)
            mx_b = np.mean(xs_b, axis=0)
            my_b = np.mean(ys_b, axis=0)
            xc_b = xs_b - mx_b[None, :]
            m2_b = np.sum(xc_b * xc_b, axis=0)

            if not fit_intercept:
                g_s += xs_b.T @ xs_b
                b_s += xs_b.T @ ys_b
                if n_total == 0:
                    x_mean_s = mx_b
                    y_mean_s = my_b
                    x_m2_s = m2_b
                    n_total = m
                else:
                    n_new = n_total + m
                    dx = mx_b - x_mean_s
                    dy = my_b - y_mean_s
                    w_chan = (float(n_total) * float(m)) / float(n_new)
                    x_mean_s = x_mean_s + (float(m) / float(n_new)) * dx
                    y_mean_s = y_mean_s + (float(m) / float(n_new)) * dy
                    x_m2_s = x_m2_s + m2_b + w_chan * (dx * dx)
                    n_total = n_new
            else:
                yc_b = ys_b - my_b[None, :]
                g_b = xc_b.T @ xc_b
                b_b = xc_b.T @ yc_b
                if n_total == 0:
                    x_mean_s = mx_b
                    y_mean_s = my_b
                    x_m2_s = m2_b
                    g_s = g_b
                    b_s = b_b
                    n_total = m
                else:
                    n_new = n_total + m
                    dx = mx_b - x_mean_s
                    dy = my_b - y_mean_s
                    w_chan = (float(n_total) * float(m)) / float(n_new)
                    x_mean_s = x_mean_s + (float(m) / float(n_new)) * dx
                    y_mean_s = y_mean_s + (float(m) / float(n_new)) * dy
                    x_m2_s = x_m2_s + m2_b + w_chan * (dx * dx)
                    g_s += g_b + w_chan * np.outer(dx, dx)
                    b_s += b_b + w_chan * np.outer(dx, dy)
                    n_total = n_new

        if n_total == 0 or d_dim is None or k_dim is None or y_was_1d_flag is None:
            raise FeedbackError("batch_iter_factory yielded zero batches", code="fb.invalid")
        assert x_mean_s is not None
        assert y_mean_s is not None
        assert x_m2_s is not None
        assert g_s is not None
        assert b_s is not None

        n, d, k = n_total, d_dim, k_dim
        y_was_1d = y_was_1d_flag

        # Symmetrize G_s and eigendecompose in descending order
        g_sym = 0.5 * (g_s + g_s.T)
        if x_scale == 0.0 or float(np.max(np.abs(g_sym))) == 0.0:
            eigvals_raw = np.zeros(d, dtype=np.float64)
            v_mat = np.eye(d, dtype=np.float64)
        else:
            raw_eigs, raw_v = np.linalg.eigh(g_sym)
            eigvals_raw = np.maximum(raw_eigs[::-1], 0.0).copy()
            v_mat = np.ascontiguousarray(raw_v[:, ::-1], dtype=np.float64)

        eig_max_raw = float(eigvals_raw[0]) if eigvals_raw.size > 0 else 0.0
        eig_min_raw = float(eigvals_raw[-1]) if eigvals_raw.size > 0 else 0.0
        mean_norm_sq = float(math.fsum((x_mean_s * x_mean_s).tolist()))
        centered_var = float(math.fsum(x_m2_s.tolist())) / float(n)
        ill_conditioned = (eig_max_raw > 0.0 and eig_min_raw <= 1e-8 * eig_max_raw) or (
            x_scale > 0.0 and mean_norm_sq > 1e6 * max(centered_var, 0.0)
        )
        if ill_conditioned:
            return _solve_ridge_primal_tsqr(
                batch_iter_factory,
                n=n,
                d=d,
                k=k,
                y_was_1d=y_was_1d,
                x_scale_p1=x_scale,
                y_scale_p1=y_scale,
                x_mean_s_p1=x_mean_s,
                y_mean_s_p1=y_mean_s,
                lambdas=lambdas,
                auto_loo=auto_loo,
                fit_intercept=fit_intercept,
                target_dtype=target_dtype,
                solver_branch=solver_branch,
            )

        eigvals = eigvals_raw.copy()
        eig_max = eig_max_raw
        tol_eig = max(n, d) * _F64_EPS * eig_max if eig_max > 0.0 else 0.0
        if eig_max > 0.0:
            eigvals[eigvals <= tol_eig] = 0.0
        eig_max = float(eigvals[0]) if eigvals.size > 0 else 0.0
        vtb_scaled = v_mat.T @ b_s  # shape (d, k)

        # Build candidate lambda grid
        use_scaled_grid = False
        eval_lams_scaled: list[float] | None = None
        if lambdas is None:
            if x_scale == 0.0 or eig_max == 0.0:
                eval_lams = [1.0]
            else:
                use_scaled_grid = True
                if auto_loo:
                    eval_lams_scaled = [
                        _canonical_zero(float(v))
                        for v in np.geomspace(1e-6 * eig_max, 1e2 * eig_max, num=25).tolist()
                    ]
                else:
                    eval_lams_scaled = [_canonical_zero(1e-4 * eig_max)]
                eval_lams = [_report_orig_lambda(ls, x_scale) for ls in eval_lams_scaled]
        else:
            cand_lams = _check_lambda_grid(lambdas)
            eval_lams = cand_lams if auto_loo else [cand_lams[0]]

        m_cands = len(eval_lams)
        filts = np.zeros((m_cands, d), dtype=np.float64)
        inv_eigs = np.zeros((m_cands, d), dtype=np.float64)
        for idx, lam_rep in enumerate(eval_lams):
            lam_sc = (
                eval_lams_scaled[idx]
                if (use_scaled_grid and eval_lams_scaled is not None)
                else None
            )
            lam_or = None if use_scaled_grid else lam_rep
            f_vec, inv_vec = _gram_inv_eig_factors(
                eigvals,
                eig_max,
                x_scale,
                n,
                d,
                lam_orig=lam_or,
                lam_scaled=lam_sc,
            )
            filts[idx] = f_vec
            inv_eigs[idx] = inv_vec

        # --- Pass 2: exact streaming PRESS / LOO without storing H ---
        # Precompute V-space coefficient matrices C_m = inv_eigs[m] * (V^T B_s) for all lambdas.
        c_mats = np.zeros((m_cands, d, k), dtype=np.float64)
        inv_finite_mask = np.all(np.isfinite(inv_eigs), axis=1)
        for idx in range(m_cands):
            if inv_finite_mask[idx] and y_scale > 0.0:
                c_mats[idx] = inv_eigs[idx, :, None] * vtb_scaled

        # Safe inv_eigs for matmul (replace inf with 0 for invalid candidates)
        inv_eigs_safe = np.where(np.isfinite(inv_eigs), inv_eigs, 0.0)
        train_rss: list[float] = [0.0] * m_cands
        loo_rss: list[float] = [0.0] * m_cands
        hat_max = np.zeros(m_cands, dtype=np.float64)
        singular_flags = ~inv_finite_mask
        loo_overflow_flags = np.zeros(m_cands, dtype=np.bool_)

        n_pass2 = 0
        intercept_h = (1.0 / float(n)) if fit_intercept else 0.0

        for batch_idx, pair in enumerate(_open_batch_iter(batch_iter_factory)):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise FeedbackError(
                    f"pass 2 batch {batch_idx} must be a 2-tuple (X_batch, Y_batch)",
                    code="fb.invalid",
                )
            xb_raw, yb_raw = pair
            xb = _as_2d_matrix(xb_raw, f"X_batch[{batch_idx}]")
            m = int(xb.shape[0])
            yb, _ = _as_targets(yb_raw, f"Y_batch[{batch_idx}]", m)
            if int(xb.shape[1]) != d or int(yb.shape[1]) != k:
                raise FeedbackError(
                    f"pass 2 batch {batch_idx} shape mismatch with pass 1",
                    code="fb.invalid",
                )
            n_pass2 += m

            xs_b = _safe_div_scale(xb, x_scale)
            ys_b = _safe_div_scale(yb, y_scale)
            xc_s = (xs_b - x_mean_s[None, :]) if fit_intercept else xs_b
            yc_s = (ys_b - y_mean_s[None, :]) if fit_intercept else ys_b

            # Project chunk into eigenbasis ONCE across all M candidate lambdas
            z_chunk = xc_s @ v_mat  # shape (m, d)
            h_chunk = (z_chunk * z_chunk) @ inv_eigs_safe.T  # shape (m, M)
            if fit_intercept:
                h_chunk = h_chunk + intercept_h
            h_chunk = np.clip(h_chunk, 0.0, 1.0)

            chunk_h_max = np.max(h_chunk, axis=0)
            hat_max = np.maximum(hat_max, chunk_h_max)
            singular_flags |= chunk_h_max >= 1.0 - 1e-12

            if y_scale > 0.0:
                for idx in range(m_cands):
                    if not inv_finite_mask[idx]:
                        continue
                    y_hat_s = z_chunk @ c_mats[idx]
                    res_s = yc_s - y_hat_s
                    train_rss[idx] += float(np.sum(res_s * res_s))
                    if not singular_flags[idx] and not loo_overflow_flags[idx]:
                        denom = 1.0 - h_chunk[:, idx]
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            loo_res = res_s / denom[:, None]
                            sq_sum = float(np.sum(loo_res * loo_res))
                        if math.isfinite(sq_sum):
                            loo_rss[idx] += sq_sum
                        else:
                            loo_overflow_flags[idx] = True

        if n_pass2 != n:
            raise FeedbackError(
                f"pass 2 sample count ({n_pass2}) does not match pass 1 ({n})",
                code="fb.invalid",
            )

        cand_loos_out: list[float | None] = []
        best_idx_opt: int | None = None
        best_loo_scaled = math.inf
        best_train_mse_val = 0.0
        best_loo_mse_val: float | None = None
        best_hat_max_val = 0.0
        best_loo_ovf = False
        any_loo_overflow = False

        nk = float(n * k)
        for idx in range(m_cands):
            if y_scale == 0.0:
                tr_mse = 0.0
                loo_s: float | None = None if singular_flags[idx] else 0.0
                loo_orig: float | None = None if singular_flags[idx] else 0.0
                ovf = False
            else:
                tr_mse_s = train_rss[idx] / nk
                tr_mse = _scale_sq_metric(tr_mse_s, y_scale)
                if singular_flags[idx]:
                    loo_s = None
                    loo_orig = None
                    ovf = False
                elif loo_overflow_flags[idx] or not math.isfinite(loo_rss[idx]):
                    loo_s = None
                    loo_orig = None
                    ovf = True
                else:
                    loo_s = _canonical_zero(loo_rss[idx] / nk)
                    loo_orig = _scale_sq_metric(loo_s, y_scale)
                    if not math.isfinite(loo_orig):
                        loo_orig = None
                        ovf = True
                    else:
                        ovf = False
            if ovf:
                any_loo_overflow = True
            cand_loos_out.append(loo_orig)
            if auto_loo:
                if loo_s is not None and not ovf and loo_s < best_loo_scaled:
                    best_loo_scaled = loo_s
                    best_idx_opt = idx
                    best_train_mse_val = tr_mse
                    best_loo_mse_val = loo_orig
                    best_hat_max_val = _canonical_zero(float(hat_max[idx]))
                    best_loo_ovf = ovf
            else:
                best_idx_opt = 0
                best_train_mse_val = tr_mse
                best_loo_mse_val = loo_orig
                best_hat_max_val = _canonical_zero(float(hat_max[idx]))
                best_loo_ovf = ovf

        if best_idx_opt is None:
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

        if (
            not math.isfinite(best_train_mse_val)
            or best_loo_ovf
            or (best_loo_mse_val is not None and not math.isfinite(best_loo_mse_val))
        ):
            raise FeedbackError("ridge_fit MSE overflowed float64", code="fb.overflow")

        best_idx = best_idx_opt
        best_lam = eval_lams[best_idx]
        best_lam_sc = (
            eval_lams_scaled[best_idx]
            if (use_scaled_grid and eval_lams_scaled is not None)
            else None
        )
        best_lam_or = None if use_scaled_grid else best_lam
        filt_star = filts[best_idx]
        train_mse_out = best_train_mse_val
        loo_mse_out = best_loo_mse_val
        hat_diag_max_out: float | None = best_hat_max_val
        eff_dof_out = _canonical_zero(
            min(float(n), math.fsum(filt_star.tolist()) + (1.0 if fit_intercept else 0.0))
        )
        gcv_mse_out = _compute_gcv_mse(train_mse_out, eff_dof_out, n)

        # Recover primal weights W = V diag((y_scale / x_scale) / (eig + lam_s)) (V^T B_s) stably
        w_factors = _gram_weight_factors(
            eigvals,
            eig_max,
            x_scale,
            y_scale,
            n,
            d,
            lam_orig=best_lam_or,
            lam_scaled=best_lam_sc,
        )
        scaled_coeff = np.zeros_like(vtb_scaled)
        for j in range(d):
            fj = float(w_factors[j])
            if fj == 0.0:
                continue
            if not math.isfinite(fj):
                if bool(np.any(vtb_scaled[j] != 0.0)):
                    raise FeedbackError(
                        "ridge_fit weights overflowed float64",
                        code="fb.overflow",
                    )
                continue
            scaled_coeff[j] = fj * vtb_scaled[j]

        w_np = _safe_matmul(v_mat, scaled_coeff)
        if not bool(np.all(np.isfinite(w_np))):
            raise FeedbackError("ridge_fit weights overflowed float64", code="fb.overflow")
        w_np = np.where(w_np == 0.0, 0.0, w_np)

        intercept_tensor: torch.Tensor | None = None
        if fit_intercept:
            x_mean_orig = _safe_scale(x_mean_s.reshape(1, d), x_scale)
            y_mean_orig = _safe_scale(y_mean_s.reshape(1, k), y_scale)
            if not (
                bool(np.all(np.isfinite(x_mean_orig))) and bool(np.all(np.isfinite(y_mean_orig)))
            ):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = (y_mean_orig - _safe_matmul(x_mean_orig, w_np)).reshape(k)
            if not bool(np.all(np.isfinite(b_np))):
                raise FeedbackError("ridge_fit intercept overflowed float64", code="fb.overflow")
            b_np = np.where(b_np == 0.0, 0.0, b_np)
            intercept_f64 = torch.from_numpy(b_np.reshape(()) if y_was_1d else b_np.copy()).to(
                torch.float64
            )
            intercept_tensor = intercept_f64.to(target_dtype)
            if not bool(torch.isfinite(intercept_tensor).all().item()):
                raise FeedbackError(
                    f"ridge_fit intercept overflowed target dtype {target_dtype}",
                    code="fb.overflow",
                )

        f_sq = math.fsum((filt_star * filt_star).tolist()) + (1.0 if fit_intercept else 0.0)
        null_r2 = _canonical_zero(min(1.0, f_sq / float(n)))

        w_out = w_np.reshape(d) if y_was_1d else w_np
        weights_tensor = torch.from_numpy(w_out.copy()).to(torch.float64).to(target_dtype)
        if not bool(torch.isfinite(weights_tensor).all().item()):
            raise FeedbackError(
                f"ridge_fit weights overflowed target dtype {target_dtype}",
                code="fb.overflow",
            )

    return RidgeFitResult(
        weights=weights_tensor,
        intercept=intercept_tensor,
        best_lambda=_canonical_zero(best_lam),
        train_mse=train_mse_out,
        loo_mse=loo_mse_out,
        effective_dof=eff_dof_out,
        null_r2_floor=null_r2,
        hat_diag_max=hat_diag_max_out,
        n_samples=n,
        n_features=d,
        n_targets=k,
        solver_branch=solver_branch,
        candidate_lambdas=tuple(_canonical_zero(v) for v in eval_lams),
        candidate_loo_mses=tuple(cand_loos_out),
        gcv_mse=gcv_mse_out,
    )


def _solve_ridge_dual_gram(
    x_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    y_was_1d: bool,
    *,
    lambdas: float | Sequence[float] | None,
    auto_loo: bool,
    fit_intercept: bool,
) -> RidgeFitResult:
    """Dual fast path for wide matrices (``d > 4 * n``): reduced QR of ``X_scaled.T`` plus
    thin SVD of the small ``n x n`` factor ``R.T`` so ``kappa(X)`` is never squared."""
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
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

        x_scale = float(np.max(np.abs(x_work)))
        if x_scale == 0.0:
            q_d = np.zeros((d, n), dtype=np.float64)
            u = np.eye(n, dtype=np.float64)
            s_scaled = np.zeros(n, dtype=np.float64)
            vt_r = np.zeros((n, n), dtype=np.float64)
        else:
            x_scaled = _safe_div_scale(x_work, x_scale)
            # X_scaled.T = Q_d @ R_d  =>  X_scaled = R_d.T @ Q_d.T (never squares kappa(X)!)
            q_d, r_d = np.linalg.qr(x_scaled.T, mode="reduced")  # q_d: (d, n), r_d: (n, n)
            u, s_raw, vt_r = np.linalg.svd(r_d.T, full_matrices=False)
            s_scaled = s_raw.copy()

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
            uty_scaled = np.zeros((n, k), dtype=np.float64)
        else:
            y_work_unit = _safe_div_scale(y_work, y_scale)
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
            raise FeedbackError("ridge_fit MSE overflowed float64", code="fb.overflow")

        # Recover primal weights W = Q_d (V_r diag(s / (s^2 + lam)) U^T Y) stably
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
        scaled_coeff = np.zeros_like(uty_scaled)
        for j in range(n):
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

        w_in_q = _safe_matmul(vt_r.T, scaled_coeff)
        w_np = _safe_matmul(q_d, w_in_q)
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
        gcv_mse = _compute_gcv_mse(train_mse, eff_dof, n)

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
        solver_branch="dual_woodbury",
        candidate_lambdas=tuple(_canonical_zero(v) for v in eval_lams),
        candidate_loo_mses=tuple(cand_loos),
        gcv_mse=gcv_mse,
    )


def stream_ridge_fit(
    batch_iter_factory: Callable[[], Iterable[tuple[Any, Any]]],
    *,
    lambdas: float | Sequence[float] | None = None,
    fit_intercept: bool = True,
    auto_loo: bool = True,
    dtype: torch.dtype | None = None,
) -> RidgeFitResult:
    """Out-of-core mini-batch streaming ridge solver accepting a callable returning an iterable
    of ``(X_batch, Y_batch)`` chunks without ever materializing the full ``(N, d)`` matrix.

    * ``auto_loo=True``: runs 2 streaming passes on well-conditioned data (Pass 1 accumulates
      ``G = X^T X`` and ``B = X^T Y`` via Chan's block algorithm; Pass 2 computes exact
      streaming PRESS/LOO without storing the ``N x N`` hat matrix), automatically falling back
      to chunked Tall-Skinny QR if ill-conditioning (``kappa(X) >= 1e4``) or offset cancellation
      is detected.
    * ``auto_loo=False``: runs strictly 1 pass over ``batch_iter_factory()`` via exact streaming
      Chan-TSQR (never squaring ``kappa(X)``) and selects/scores regularization via exact 1-pass
      Generalized Cross-Validation (GCV), reporting ``hat_diag_max=None``.
    """
    if not callable(batch_iter_factory):
        raise FeedbackError(
            f"batch_iter_factory must be callable, got {type(batch_iter_factory).__name__}",
            code="fb.invalid",
        )
    _check_bool(fit_intercept, "fit_intercept")
    _check_bool(auto_loo, "auto_loo")
    out_dtype = torch.float64 if dtype is None else dtype
    if not isinstance(out_dtype, torch.dtype) or out_dtype not in _SUPPORTED_TARGET_DTYPES:
        raise FeedbackError(
            f"dtype must be None or one of float64, float32, float16, bfloat16; got {dtype!r}",
            code="fb.invalid",
        )
    if not auto_loo:
        return _solve_ridge_stream_chan_tsqr_one_pass(
            batch_iter_factory,
            lambdas=lambdas,
            fit_intercept=fit_intercept,
            target_dtype=out_dtype,
            solver_branch="primal_gram",
        )
    return _solve_ridge_primal_gram(
        batch_iter_factory,
        lambdas=lambdas,
        auto_loo=auto_loo,
        fit_intercept=fit_intercept,
        target_dtype=out_dtype,
        solver_branch="primal_gram",
    )


def ridge_fit(
    X: Any,
    Y: Any,
    *,
    lambdas: float | Sequence[float] | None = None,
    auto_loo: bool = True,
    fit_intercept: bool = False,
    chunk_size: int = 2048,
) -> RidgeFitResult:
    """Closed-form float64 ridge regression with exact PRESS/LOO selection.

    Automatically dispatches across three algebraically equivalent exact solvers:

    * **Chunked Primal Gram** (``n > 4 * d``): accumulates ``G = X^T X`` and ``B = X^T Y``
      in chunks of ``chunk_size`` rows without allocating a full ``(N, d)`` float64 SVD copy,
      eigendecomposes ``G``, and computes exact streaming PRESS/LOO in a second chunked pass.
    * **Dual Gram** (``d > 4 * n``): eigendecomposes the ``n x n`` dual Gram matrix
      ``X X^T`` and recovers exact primal weights and LOO PRESS without forming ``V^T``.
    * **Thin SVD** (balanced aspect ratios): operates in dimension ``min(n, d)``.
    """
    _check_bool(auto_loo, "auto_loo")
    _check_bool(fit_intercept, "fit_intercept")
    c_size = _check_pos_int(chunk_size, "chunk_size")

    # Fast zero-copy dimension inspection for tensor/ndarray inputs so tall (n > 4*d) matrices
    # never allocate a full (N, d) float64 copy before chunked primal Gram accumulation.
    n_insp, d_insp, _, _y1d_insp, chunkable = _inspect_in_memory_dims(X, Y)
    if chunkable and n_insp > 4 * d_insp:

        def _chunk_factory() -> Iterable[tuple[Any, Any]]:
            for start in range(0, n_insp, c_size):
                end = min(start + c_size, n_insp)
                yield (X[start:end], Y[start:end])

        return _solve_ridge_primal_gram(
            _chunk_factory,
            lambdas=lambdas,
            auto_loo=auto_loo,
            fit_intercept=fit_intercept,
            target_dtype=torch.float64,
        )

    x_arr = _as_2d_matrix(X, "X")
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_arr, y_was_1d = _as_targets(Y, "Y", n)
    k = int(y_arr.shape[1])

    if n > 4 * d:
        y_src: Any = y_arr[:, 0] if y_was_1d else y_arr

        def _arr_chunk_factory() -> Iterable[tuple[Any, Any]]:
            for start in range(0, n, c_size):
                end = min(start + c_size, n)
                yield (x_arr[start:end], y_src[start:end])

        return _solve_ridge_primal_gram(
            _arr_chunk_factory,
            lambdas=lambdas,
            auto_loo=auto_loo,
            fit_intercept=fit_intercept,
            target_dtype=torch.float64,
        )

    if d > 4 * n:
        return _solve_ridge_dual_gram(
            x_arr,
            y_arr,
            y_was_1d,
            lambdas=lambdas,
            auto_loo=auto_loo,
            fit_intercept=fit_intercept,
        )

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
        gcv_mse = _compute_gcv_mse(train_mse, eff_dof, n)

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
        gcv_mse=gcv_mse,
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
    norm_amplification_ratio: float | None = 1.0
    norm_amplification_ratio_mean: float | None = 1.0
    inconsistent_key_indices: tuple[int, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "d_out": self.d_out,
            "delta_w": self.delta_w.tolist(),
            "edit_relative_residual": self.edit_relative_residual,
            "edit_residual_fro": self.edit_residual_fro,
            "eps": self.eps,
            "inconsistent_key_indices": list(self.inconsistent_key_indices),
            "lam": self.lam,
            "n_edit_keys": self.n_edit_keys,
            "n_preserve_keys": self.n_preserve_keys,
            "norm_amplification_ratio": self.norm_amplification_ratio,
            "norm_amplification_ratio_mean": self.norm_amplification_ratio_mean,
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

        # Per-key norm amplification ratio ||k||^2 / ||k_perp||^2 and inconsistent-key detection
        # (detecting when k_perp == 0 yet target residual r != 0 relative to r_scale noise floor).
        key_amp_ratios: list[float | None] = []
        inconsistent_keys: list[int] = []
        r_tol = 1e-12 * max(r_scale, 1e-300)
        for j in range(m_edit):
            kj = k_e[:, j]
            rj_nonzero = float(np.max(np.abs(r_t[:, j]))) > r_tol
            sj = float(np.max(np.abs(kj)))
            if sj == 0.0:
                if rj_nonzero:
                    inconsistent_keys.append(j)
                    key_amp_ratios.append(None)
                else:
                    key_amp_ratios.append(1.0)
                continue
            ku = _safe_div_scale(kj, sj)
            ku_sq = float(math.fsum((ku * ku).tolist()))
            if null_rank > 0:
                kp_u = u_null.T @ ku
                kp_sq = float(math.fsum((kp_u * kp_u).tolist()))
            else:
                kp_sq = 0.0
            if kp_sq <= (1e-12 * 1e-12) * ku_sq:
                if rj_nonzero:
                    inconsistent_keys.append(j)
                    key_amp_ratios.append(None)
                else:
                    key_amp_ratios.append(1.0)
            else:
                ratio = max(1.0, ku_sq / kp_sq)
                key_amp_ratios.append(ratio if math.isfinite(ratio) else None)

        amp_ratio_max: float | None
        amp_ratio_mean: float | None
        if any(v is None or not math.isfinite(v) for v in key_amp_ratios):
            amp_ratio_max = None
            amp_ratio_mean = None
        else:
            finite_ratios = [v for v in key_amp_ratios if v is not None]
            max_v = max(finite_ratios)
            mean_v = math.fsum(finite_ratios) / float(len(finite_ratios))
            if math.isfinite(max_v) and math.isfinite(mean_v):
                amp_ratio_max = _canonical_zero(max_v)
                amp_ratio_mean = _canonical_zero(mean_v)
            else:
                amp_ratio_max = None
                amp_ratio_mean = None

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
        norm_amplification_ratio=amp_ratio_max,
        norm_amplification_ratio_mean=amp_ratio_mean,
        inconsistent_key_indices=tuple(inconsistent_keys),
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


# ----------------------------------------- 4. Friedman (1989) Regularized LDA (RLDA)


def _as_class_labels(
    values: object, name: str, expected_rows: int
) -> tuple[NDArray[np.int64], tuple[int, ...]]:
    """Validate 1-D integer class labels with >= 2 distinct classes; return ``(y_idx, classes)``."""
    arr = _to_f64_array(values, name)
    if arr.ndim != 1 or int(arr.shape[0]) != expected_rows:
        raise FeedbackError(
            f"{name} must be a 1-D array of length {expected_rows}, got shape {arr.shape}",
            code="fb.invalid",
        )
    if not bool(np.all(np.floor(arr) == arr)):
        raise FeedbackError(
            f"{name} must contain integer class labels, got non-integer values",
            code="fb.invalid",
        )
    y_int = arr.astype(np.int64)
    uniq = np.unique(y_int)
    if uniq.size < 2:
        raise FeedbackError(
            f"{name} must contain at least 2 distinct classes, got {int(uniq.size)}",
            code="fb.invalid",
        )
    classes = tuple(int(c) for c in uniq.tolist())
    y_idx = np.searchsorted(uniq, y_int).astype(np.int64)
    return y_idx, classes


def _check_gamma_grid(shrink_gamma: object) -> list[float]:
    if isinstance(shrink_gamma, bool | np.bool_):
        raise FeedbackError("shrink_gamma must not be bool", code="fb.invalid")
    if isinstance(shrink_gamma, int | float | np.integer | np.floating):
        g = _check_finite_float(shrink_gamma, "shrink_gamma")
        if not (0.0 <= g <= 1.0):
            raise FeedbackError(f"shrink_gamma must lie in [0, 1], got {g!r}", code="fb.invalid")
        return [g]
    if isinstance(shrink_gamma, str | bytes) or not isinstance(shrink_gamma, Sequence | np.ndarray):
        raise FeedbackError(
            f"shrink_gamma must be a float in [0, 1] or sequence of floats, "
            f"got {type(shrink_gamma).__name__}",
            code="fb.invalid",
        )
    if isinstance(shrink_gamma, np.ndarray) and shrink_gamma.ndim != 1:
        raise FeedbackError(
            f"shrink_gamma ndarray must be 1-D, got shape {shrink_gamma.shape}",
            code="fb.invalid",
        )
    out: list[float] = []
    for i, v in enumerate(shrink_gamma):
        g = _check_finite_float(v, f"shrink_gamma[{i}]")
        if not (0.0 <= g <= 1.0):
            raise FeedbackError(
                f"shrink_gamma[{i}] must lie in [0, 1], got {g!r}", code="fb.invalid"
            )
        out.append(g)
    if not out:
        raise FeedbackError("shrink_gamma must be non-empty", code="fb.invalid")
    return out


def _log_softmax_f64(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable row-wise log-softmax in float64."""
    with np.errstate(over="ignore", under="ignore"):
        row_max = np.max(logits, axis=1, keepdims=True)
        shifted = logits - row_max
        log_sum = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return shifted - log_sum


@dataclass(frozen=True)
class RLDAFitResult:
    """Closed-form Friedman (1989) Regularized Linear Discriminant Analysis classifier."""

    weights: torch.Tensor
    bias: torch.Tensor
    classes: tuple[int, ...]
    class_counts: tuple[int, ...]
    class_priors: tuple[float, ...]
    best_lambda: float
    best_shrink_gamma: float
    train_accuracy: float | None
    train_nll: float | None
    loo_accuracy: float | None
    loo_nll: float | None
    n_samples: int
    n_features: int
    n_classes: int

    def predict_logits(self, X: Any) -> torch.Tensor:
        """Compute discriminant logits ``X @ W + b`` under ``torch.no_grad()``."""
        x_arr = _as_2d_matrix(X, "X")
        if int(x_arr.shape[1]) != self.n_features:
            raise FeedbackError(
                f"X has {int(x_arr.shape[1])} features, expected {self.n_features}",
                code="fb.invalid",
            )
        with torch.no_grad():
            w_np = self.weights.detach().cpu().to(torch.float64).numpy()
            b_np = self.bias.detach().cpu().to(torch.float64).numpy()
            logits_np = _safe_matmul(x_arr, w_np) + b_np[None, :]
            if not bool(np.all(np.isfinite(logits_np))):
                raise FeedbackError("RLDA predict_logits overflowed float64", code="fb.overflow")
            return torch.from_numpy(np.ascontiguousarray(logits_np, dtype=np.float64))

    def predict(self, X: Any) -> torch.Tensor:
        """Return predicted class labels under ``torch.no_grad()``."""
        with torch.no_grad():
            logits = self.predict_logits(X)
            idx = torch.argmax(logits, dim=1)
            cls_t = torch.tensor(self.classes, dtype=torch.int64)
            return cls_t[idx]

    def to_json(self) -> dict[str, Any]:
        return {
            "best_lambda": self.best_lambda,
            "best_shrink_gamma": self.best_shrink_gamma,
            "bias": self.bias.tolist(),
            "class_counts": list(self.class_counts),
            "class_priors": list(self.class_priors),
            "classes": list(self.classes),
            "loo_accuracy": self.loo_accuracy,
            "loo_nll": self.loo_nll,
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "train_accuracy": self.train_accuracy,
            "train_nll": self.train_nll,
            "weights": self.weights.tolist(),
        }


def _solve_rlda_weights_from_eigs(
    eigs_g: NDArray[np.float64],
    v_g: NDArray[np.float64],
    means: NDArray[np.float64],
    priors: NDArray[np.float64],
    lam: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve ``W = (Sigma_reg)^{-1} M^T`` and ``b_k = ln(pi_k) - 0.5 mu_k^T w_k``."""
    d = int(eigs_g.size)
    e_max = float(np.max(eigs_g)) if d > 0 else 0.0
    if lam == 0.0:
        tol = max(d, 1) * _F64_EPS * e_max
        if e_max == 0.0 or bool(np.any(eigs_g <= tol)):
            raise FeedbackError(
                "within-class covariance is singular with lam=0.0",
                code="fb.singular",
                hint="provide strictly positive lam > 0 or positive shrink_gamma",
            )
        inv_e = 1.0 / eigs_g
    else:
        inv_e = 1.0 / (eigs_g + lam)

    mt_proj = v_g.T @ means.T  # shape (D, C)
    w_np = v_g @ (inv_e[:, None] * mt_proj)
    if not bool(np.all(np.isfinite(w_np))):
        raise FeedbackError("RLDA weights overflowed float64", code="fb.overflow")
    w_np = np.where(w_np == 0.0, 0.0, w_np)

    quad = np.sum(means.T * w_np, axis=0)  # shape (C,)
    b_np = np.log(priors) - 0.5 * quad
    if not bool(np.all(np.isfinite(b_np))):
        raise FeedbackError("RLDA bias overflowed float64", code="fb.overflow")
    b_np = np.where(b_np == 0.0, 0.0, b_np)
    return w_np, b_np


def rlda_from_sufficient_stats(
    gram_total: Any,
    class_sums: Any,
    class_counts: Any,
    *,
    lam: float = 1e-2,
    shrink_gamma: float = 0.0,
    classes: Sequence[int] | None = None,
) -> RLDAFitResult:
    """Closed-form Friedman (1989) RLDA directly from lossless streaming sufficient statistics.

    Accepts ``gram_total = X^T X`` (shape ``(D, D)``), ``class_sums[k] = sum_{y_i = k} x_i``
    (shape ``(C, D)``), and ``class_counts[k] = n_k`` (shape ``(C,)``). Computes pooled
    within-class scatter ``S_w = G - sum_k n_k mu_k mu_k^T``, normalizes to pooled covariance
    ``Sigma_w = S_w / dof``, applies Friedman diagonal shrinkage
    ``(1 - gamma) Sigma_w + gamma diag(Sigma_w) + lam I``, and solves
    ``W = Sigma_{w,reg}^{-1} M^T``, ``b_k = ln(pi_k) - 0.5 mu_k^T w_k`` in float64.
    """
    g_arr = _as_2d_matrix(gram_total, "gram_total")
    d = int(g_arr.shape[0])
    if int(g_arr.shape[1]) != d:
        raise FeedbackError(
            f"gram_total must be square (D, D), got shape {g_arr.shape}",
            code="fb.invalid",
        )
    g_max = float(np.max(np.abs(g_arr)))
    asym = float(np.max(np.abs(g_arr - g_arr.T)))
    if asym > 1e-6 * max(1.0, g_max):
        raise FeedbackError(
            f"gram_total must be symmetric (max |G - G^T| = {asym:.3e})",
            code="fb.invalid",
        )
    g_sym = 0.5 * (g_arr + g_arr.T)

    s_arr = _as_2d_matrix(class_sums, "class_sums")
    c_num = int(s_arr.shape[0])
    if c_num < 2:
        raise FeedbackError(
            f"class_sums must have at least 2 classes, got {c_num}",
            code="fb.invalid",
        )
    if int(s_arr.shape[1]) != d:
        raise FeedbackError(
            f"class_sums columns ({int(s_arr.shape[1])}) must match gram_total dim ({d})",
            code="fb.invalid",
        )

    cnt_f64 = _to_f64_array(class_counts, "class_counts")
    if cnt_f64.ndim != 1 or int(cnt_f64.shape[0]) != c_num:
        raise FeedbackError(
            f"class_counts must be 1-D of length {c_num}, got shape {cnt_f64.shape}",
            code="fb.invalid",
        )
    if not bool(np.all(np.floor(cnt_f64) == cnt_f64)) or bool(np.any(cnt_f64 < 1.0)):
        raise FeedbackError(
            "class_counts must contain positive integers >= 1",
            code="fb.invalid",
        )
    counts_i = cnt_f64.astype(np.int64)
    n_total = int(np.sum(counts_i))

    lam_f = _check_nonneg_float(lam, "lam")
    gamma_f = _check_gamma_grid(shrink_gamma)[0]

    if classes is None:
        cls_tuple = tuple(range(c_num))
    else:
        if isinstance(classes, str | bytes) or not isinstance(classes, Sequence):
            raise FeedbackError("classes must be a sequence of ints or None", code="fb.invalid")
        if len(classes) != c_num:
            raise FeedbackError(
                f"classes length ({len(classes)}) must match n_classes ({c_num})",
                code="fb.invalid",
            )
        cls_list: list[int] = []
        for idx, cv in enumerate(classes):
            if isinstance(cv, bool | np.bool_) or not isinstance(cv, int | np.integer):
                raise FeedbackError(
                    f"classes[{idx}] must be an int, got {type(cv).__name__}",
                    code="fb.invalid",
                )
            cls_list.append(int(cv))
        if len(set(cls_list)) != c_num:
            raise FeedbackError("classes must contain distinct integers", code="fb.invalid")
        cls_tuple = tuple(cls_list)

    with torch.no_grad():
        priors = cnt_f64 / float(n_total)
        means = s_arr / cnt_f64[:, None]  # shape (C, D)
        scatter_between = (means * cnt_f64[:, None]).T @ means
        s_w = g_sym - scatter_between
        s_w = 0.5 * (s_w + s_w.T)

        dof = float(n_total - c_num) if n_total > c_num else float(n_total)
        cov_w = s_w / dof
        eigs_raw, v_raw = np.linalg.eigh(cov_w)
        e_max = float(np.max(eigs_raw)) if eigs_raw.size > 0 else 0.0
        e_min = float(np.min(eigs_raw)) if eigs_raw.size > 0 else 0.0
        if e_min < -1e-5 * max(1.0, abs(e_max)):
            raise FeedbackError(
                f"sufficient statistics imply indefinite within-class covariance "
                f"(min_eig={e_min:.3e}, max_eig={e_max:.3e})",
                code="fb.invalid",
            )
        eigs_psd = np.maximum(eigs_raw, 0.0)
        cov_psd = (v_raw * eigs_psd[None, :]) @ v_raw.T
        cov_psd = 0.5 * (cov_psd + cov_psd.T)

        if gamma_f == 0.0:
            cov_reg = cov_psd
        elif gamma_f == 1.0:
            cov_reg = np.diag(np.diag(cov_psd))
        else:
            cov_reg = (1.0 - gamma_f) * cov_psd + gamma_f * np.diag(np.diag(cov_psd))
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        eigs_g, v_g = np.linalg.eigh(cov_reg)
        eigs_g = np.maximum(eigs_g, 0.0)

        w_np, b_np = _solve_rlda_weights_from_eigs(eigs_g, v_g, means, priors, lam_f)
        w_t = torch.from_numpy(w_np.copy()).to(torch.float64)
        b_t = torch.from_numpy(b_np.copy()).to(torch.float64)

    return RLDAFitResult(
        weights=w_t,
        bias=b_t,
        classes=cls_tuple,
        class_counts=tuple(int(c) for c in counts_i.tolist()),
        class_priors=tuple(_canonical_zero(float(p)) for p in priors.tolist()),
        best_lambda=_canonical_zero(lam_f),
        best_shrink_gamma=_canonical_zero(gamma_f),
        train_accuracy=None,
        train_nll=None,
        loo_accuracy=None,
        loo_nll=None,
        n_samples=n_total,
        n_features=d,
        n_classes=c_num,
    )


def _solve_rlda_weights_scaled(
    eigs_g_s: NDArray[np.float64],
    v_g: NDArray[np.float64],
    means_orig: NDArray[np.float64],
    priors: NDArray[np.float64],
    x_scale: float,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve ``W = (Sigma_reg)^{-1} M^T`` and ``b_k = ln(pi_k) - 0.5 mu_k^T w_k`` stably
    in log/scaled space so extreme feature scales (``1e-100`` to ``1e160``) never overflow."""
    d = int(eigs_g_s.size)
    c_num = int(means_orig.shape[0])
    e_max = float(np.max(eigs_g_s)) if d > 0 else 0.0
    tol = max(d, 1) * _F64_EPS * e_max if e_max > 0.0 else 0.0

    log_denom = np.empty(d, dtype=np.float64)
    if lam_scaled is not None:
        if lam_scaled == 0.0:
            if x_scale == 0.0 or e_max == 0.0 or bool(np.any(eigs_g_s <= tol)):
                raise FeedbackError(
                    "within-class covariance is singular with lam=0.0",
                    code="fb.singular",
                    hint="provide strictly positive lam > 0 or positive shrink_gamma",
                )
            log_x2 = 2.0 * math.log(x_scale)
            for j in range(d):
                log_denom[j] = log_x2 + math.log(float(eigs_g_s[j]))
        else:
            if x_scale == 0.0:
                log_denom.fill(math.log(lam_scaled))
            else:
                log_x2 = 2.0 * math.log(x_scale)
                for j in range(d):
                    log_denom[j] = log_x2 + math.log(float(eigs_g_s[j]) + lam_scaled)
    else:
        assert lam_orig is not None
        if lam_orig == 0.0:
            if x_scale == 0.0 or e_max == 0.0 or bool(np.any(eigs_g_s <= tol)):
                raise FeedbackError(
                    "within-class covariance is singular with lam=0.0",
                    code="fb.singular",
                    hint="provide strictly positive lam > 0 or positive shrink_gamma",
                )
            log_x2 = 2.0 * math.log(x_scale)
            for j in range(d):
                log_denom[j] = log_x2 + math.log(float(eigs_g_s[j]))
        else:
            log_lam = math.log(lam_orig)
            log_x2 = 2.0 * math.log(x_scale) if x_scale > 0.0 else -math.inf
            for j in range(d):
                ej = float(eigs_g_s[j])
                log_ej = (log_x2 + math.log(ej)) if (x_scale > 0.0 and ej > 0.0) else -math.inf
                log_denom[j] = float(np.logaddexp(log_ej, log_lam))

    m_scale = float(np.max(np.abs(means_orig))) if means_orig.size > 0 else 0.0
    if m_scale == 0.0:
        w_np = np.zeros((d, c_num), dtype=np.float64)
        b_np = np.log(priors).astype(np.float64)
        b_np = np.where(b_np == 0.0, 0.0, b_np)
        return w_np, b_np

    means_u = _safe_div_scale(means_orig, m_scale)
    mt_proj_u = v_g.T @ means_u.T  # shape (D, C)
    log_m = math.log(m_scale)
    log_m2 = 2.0 * log_m

    w_proj = np.zeros((d, c_num), dtype=np.float64)
    quad = np.zeros(c_num, dtype=np.float64)
    for j in range(d):
        row = mt_proj_u[j]
        row_max = float(np.max(np.abs(row)))
        if row_max == 0.0:
            continue
        log_wf = log_m - float(log_denom[j])
        if log_wf + math.log(row_max) > _LOG_MAX_F64:
            raise FeedbackError("RLDA weights overflowed float64", code="fb.overflow")
        if log_wf + math.log(row_max) >= -745.0:
            w_proj[j] = (row / row_max) * math.exp(log_wf + math.log(row_max))

        log_qf = log_m2 - float(log_denom[j])
        row_sq = row * row
        rs_max = float(np.max(row_sq))
        if rs_max > 0.0:
            log_term = log_qf + math.log(rs_max)
            if log_term > _LOG_MAX_F64:
                raise FeedbackError("RLDA bias overflowed float64", code="fb.overflow")
            if log_term >= -745.0:
                quad += (row_sq / rs_max) * math.exp(log_term)

    w_np = _safe_matmul(v_g, w_proj)
    if not bool(np.all(np.isfinite(w_np))):
        raise FeedbackError("RLDA weights overflowed float64", code="fb.overflow")
    w_np = np.where(w_np == 0.0, 0.0, w_np)

    b_np = np.log(priors) - 0.5 * quad
    if not bool(np.all(np.isfinite(b_np))):
        raise FeedbackError("RLDA bias overflowed float64", code="fb.overflow")
    b_np = np.where(b_np == 0.0, 0.0, b_np)
    return w_np, b_np


def _rlda_loo_score(
    x_s: NDArray[np.float64],
    means_s: NDArray[np.float64],
    d_s: NDArray[np.float64],
    diag_sw_s: NDArray[np.float64],
    y_idx: NDArray[np.int64],
    counts: NDArray[np.int64],
    eigs_g_s: NDArray[np.float64],
    v_g: NDArray[np.float64],
    gamma: float,
    x_scale: float,
    *,
    lam_orig: float | None,
    lam_scaled: float | None,
    dof: float,
    dof_loo: float,
) -> tuple[float | None, float | None]:
    """Exact closed-form / preconditioned-CG LOO cross-entropy and accuracy for ALL
    ``gamma in [0, 1]`` with exact ``dof_loo`` rescaling in scale-normalized coordinates.

    * ``gamma == 0.0``: exact rank-1 Sherman-Morrison on
      ``(S_w - alpha_i d_i d_i^T) / dof_loo + lam I``.
    * ``gamma == 1.0``: exact ``O(n D C)`` diagonal downdate on
      ``(diag(S_w) - alpha_i d_i^2) / dof_loo + lam``.
    * ``0.0 < gamma < 1.0``: batched Preconditioned Conjugate Gradient starting from the exact
      rank-1 Sherman-Morrison inverse action ``z_0 = A_rank1^{-1} rhs`` solving
      ``(A_rank1 - diag(delta_i)) z = rhs`` to tolerance ``1e-12`` with zero Cholesky refactors.
    """
    n = int(x_s.shape[0])
    c_num = int(means_s.shape[0])
    d = int(eigs_g_s.size)

    valid_mask = counts[y_idx] >= 2
    if not bool(np.any(valid_mask)):
        return None, None

    x_v = x_s[valid_mask]
    d_v = d_s[valid_mask]
    y_v = y_idx[valid_mask]
    n_v = int(x_v.shape[0])
    cnt_v = counts[y_v].astype(np.float64)
    alpha_v = cnt_v / (cnt_v - 1.0)
    rows = np.arange(n_v)

    # Resolve lam_s = lam / x_scale^2 safely in scaled coordinates
    lam_s: float
    lam_dominates = False
    if lam_scaled is not None:
        lam_s = lam_scaled
    else:
        assert lam_orig is not None
        if lam_orig == 0.0:
            lam_s = 0.0
        elif x_scale == 0.0:
            lam_dominates = True
            lam_s = math.inf
        else:
            log_ls = math.log(lam_orig) - 2.0 * math.log(x_scale)
            if log_ls > 300.0:
                lam_dominates = True
                lam_s = math.inf
            elif log_ls < -745.0:
                lam_s = 0.0
            else:
                lam_s = math.exp(log_ls)

    log_priors = np.broadcast_to(
        np.log(counts.astype(np.float64) / float(n - 1))[None, :], (n_v, c_num)
    ).copy()
    log_priors[rows, y_v] = np.log((cnt_v - 1.0) / float(n - 1))

    if lam_dominates:
        # lam >> x_scale^2 * ||Sigma_w_s|| -> Sigma_reg^{(-i)} == lam_orig * I
        assert lam_orig is not None
        if x_scale == 0.0:
            mahal_loo = np.zeros((n_v, c_num), dtype=np.float64)
        else:
            log_inv = 2.0 * math.log(x_scale) - math.log(lam_orig)
            scale_factor = 0.0 if log_inv < -745.0 else math.exp(log_inv)
            x_sq = np.sum(x_v * x_v, axis=1)
            m_sq = np.sum(means_s * means_s, axis=1)
            xm = x_v @ means_s.T
            mahal_loo = scale_factor * np.maximum(0.0, x_sq[:, None] - 2.0 * xm + m_sq[None, :])
            mahal_loo[rows, y_v] = scale_factor * (alpha_v * alpha_v) * np.sum(d_v * d_v, axis=1)
    elif x_scale == 0.0:
        if lam_s == 0.0:
            return None, None
        mahal_loo = np.zeros((n_v, c_num), dtype=np.float64)
    elif gamma == 1.0:
        # Exact O(n D C) diagonal downdate: (diag(S_w_s) - alpha_i * d_i^2) / dof_loo + lam_s
        diag_downdated = np.maximum(diag_sw_s[None, :] - alpha_v[:, None] * (d_v * d_v), 0.0)
        diag_loo = diag_downdated / dof_loo + lam_s
        if lam_s == 0.0:
            d_max = float(np.max(diag_loo)) if diag_loo.size > 0 else 0.0
            tol_d = max(d, 1) * _F64_EPS * d_max
            if d_max == 0.0 or bool(np.any(diag_loo <= tol_d)):
                return None, None
        inv_d = 1.0 / diag_loo  # (n_v, D)
        x_norm = np.sum(inv_d * (x_v * x_v), axis=1)
        xm = (inv_d * x_v) @ means_s.T
        m_norm = inv_d @ (means_s * means_s).T
        mahal_loo = np.maximum(0.0, x_norm[:, None] - 2.0 * xm + m_norm)
        mahal_loo[rows, y_v] = (alpha_v * alpha_v) * np.sum(inv_d * (d_v * d_v), axis=1)
    else:
        rho = dof / dof_loo
        eigs_a0 = rho * eigs_g_s + lam_s
        e0_max = float(np.max(eigs_a0)) if d > 0 else 0.0
        if lam_s == 0.0:
            tol_e0 = max(d, 1) * _F64_EPS * e0_max
            if e0_max == 0.0 or bool(np.any(eigs_a0 <= tol_e0)):
                return None, None
        inv_e0 = 1.0 / eigs_a0

        if gamma == 0.0:
            # Exact rank-1 Sherman-Morrison in the eigenbasis of A_0 = rho * Sigma_w_s + lam_s * I
            x_t = x_v @ v_g
            m_t = means_s @ v_g
            d_t = d_v @ v_g
            d_r = d_t * inv_e0[None, :]
            g_v = np.sum(d_t * d_r, axis=1)
            c_v = alpha_v / dof_loo
            s_v = c_v * g_v
            if bool(np.any(s_v >= 1.0 - 1e-12)):
                return None, None

            x_r = x_t * inv_e0[None, :]
            m_r = m_t * inv_e0[None, :]
            x_norm = np.sum(x_t * x_r, axis=1)
            m_norm = np.sum(m_t * m_r, axis=1)
            xm = x_r @ m_t.T
            mahal_base = np.maximum(0.0, x_norm[:, None] - 2.0 * xm + m_norm[None, :])
            p_ik = np.sum(x_t * d_r, axis=1)[:, None] - (d_r @ m_t.T)
            kappa_v = c_v / (1.0 - s_v)
            mahal_loo = mahal_base + kappa_v[:, None] * (p_ik * p_ik)
            mahal_loo[rows, y_v] = (alpha_v * alpha_v) * (g_v / (1.0 - s_v))
        else:
            # 0 < gamma < 1: exact (A_rank1 - diag(delta_i)) z = rhs via batched PCG
            if lam_s == 0.0:
                diag_downdated = np.maximum(
                    diag_sw_s[None, :] - alpha_v[:, None] * (d_v * d_v), 0.0
                )
                d_max = float(np.max(diag_downdated)) if diag_downdated.size > 0 else 0.0
                if d_max == 0.0 or bool(np.any(diag_downdated <= max(d, 1) * _F64_EPS * d_max)):
                    return None, None

            a0_inv = (v_g * inv_e0[None, :]) @ v_g.T
            a0_inv = 0.5 * (a0_inv + a0_inv.T)
            a_v = d_v @ a0_inv  # (n_v, D)
            g_v = np.sum(d_v * a_v, axis=1)
            c_v = ((1.0 - gamma) * alpha_v) / dof_loo
            s_v = c_v * g_v
            if bool(np.any(s_v >= 1.0 - 1e-12)):
                return None, None
            kappa_v = c_v / (1.0 - s_v)
            delta_v = ((gamma * alpha_v) / dof_loo)[:, None] * (d_v * d_v)  # (n_v, D)

            mahal_loo = np.empty((n_v, c_num), dtype=np.float64)
            # Chunk over samples so peak temporary (batch, C, D) buffer stays bounded
            batch_n = max(1, min(n_v, 65536 // max(c_num * d, 1)))
            max_pcg_iters = max(40, min(d + 20, 200))

            for b_start in range(0, n_v, batch_n):
                b_end = min(b_start + batch_n, n_v)
                nb = b_end - b_start
                xb = x_v[b_start:b_end]
                db = d_v[b_start:b_end]
                yb = y_v[b_start:b_end]
                ab = a_v[b_start:b_end]
                kb = kappa_v[b_start:b_end]
                delb = delta_v[b_start:b_end]
                alpb = alpha_v[b_start:b_end]
                b_rows = np.arange(nb)

                rhs = xb[:, None, :] - means_s[None, :, :]  # (nb, C, D)
                rhs[b_rows, yb, :] = alpb[:, None] * db

                def _apply_p_inv(
                    mat: NDArray[np.float64],
                    idx_arr: NDArray[np.intp],
                    a_ref: NDArray[np.float64] = ab,
                    k_ref: NDArray[np.float64] = kb,
                ) -> NDArray[np.float64]:
                    ae = np.asarray(np.einsum("ncd,nd->nc", mat, a_ref[idx_arr]), dtype=np.float64)
                    out: NDArray[np.float64] = (mat @ a0_inv) + (k_ref[idx_arr, None] * ae)[
                        :, :, None
                    ] * a_ref[idx_arr, None, :]
                    return out

                all_b = np.arange(nb, dtype=np.intp)
                z_cur = _apply_p_inv(rhs, all_b)
                # M_i = P_i - diag(delta_i) and P_i z_0 = rhs => e_0 = rhs - M_i z_0 = delta_i * z_0
                e_cur = delb[:, None, :] * z_cur
                r_norm_sq = np.sum(rhs * rhs, axis=2)
                tol_sq = (1e-12 * 1e-12) * np.maximum(r_norm_sq, 1e-300)

                w_cur = _apply_p_inv(e_cur, all_b)
                d_dir = w_cur.copy()
                # Maintain u_dir = P_i d_dir so M_i d_dir = u_dir - delta_i * d_dir (no A_0 matmul!)
                u_dir = e_cur.copy()
                ew_cur = np.sum(e_cur * w_cur, axis=2)

                for _ in range(max_pcg_iters):
                    e_sq = np.sum(e_cur * e_cur, axis=2)
                    act_rows = np.any(e_sq > tol_sq, axis=1)
                    if not bool(np.any(act_rows)):
                        break
                    idx_a = np.flatnonzero(act_rows)
                    q_mat = u_dir[idx_a] - delb[idx_a, None, :] * d_dir[idx_a]
                    dq = np.sum(d_dir[idx_a] * q_mat, axis=2)
                    ew_a = ew_cur[idx_a]
                    need_col = e_sq[idx_a] > tol_sq[idx_a]
                    # If M_i is non-SPD along an active direction, LOO covariance is singular
                    if bool(np.any(need_col & (dq <= 1e-15 * np.maximum(ew_a, 1e-300)))):
                        return None, None
                    col_act = need_col & (dq > 0.0) & (ew_a > 0.0)
                    step = np.where(col_act, ew_a / np.where(col_act, dq, 1.0), 0.0)
                    z_cur[idx_a] += step[:, :, None] * d_dir[idx_a]
                    e_cur[idx_a] -= step[:, :, None] * q_mat
                    w_new = _apply_p_inv(e_cur[idx_a], idx_a)
                    ew_new = np.sum(e_cur[idx_a] * w_new, axis=2)
                    beta = np.where(col_act, ew_new / np.where(col_act, ew_a, 1.0), 0.0)
                    d_dir[idx_a] = w_new + beta[:, :, None] * d_dir[idx_a]
                    u_dir[idx_a] = e_cur[idx_a] + beta[:, :, None] * u_dir[idx_a]
                    ew_cur[idx_a] = ew_new

                final_e_sq = np.sum(e_cur * e_cur, axis=2)
                if not bool(np.all(np.isfinite(z_cur))) or bool(
                    np.any(final_e_sq > (1e-8 * 1e-8) * np.maximum(r_norm_sq, 1e-300))
                ):
                    return None, None
                mahal_loo[b_start:b_end] = np.maximum(0.0, np.sum(rhs * z_cur, axis=2))

    loo_logits = log_priors - 0.5 * mahal_loo
    if not bool(np.all(np.isfinite(loo_logits))):
        return None, None
    log_probs = _log_softmax_f64(loo_logits)
    loo_nll = _canonical_zero(float(-np.mean(log_probs[rows, y_v])))
    loo_preds = np.argmax(loo_logits, axis=1)
    loo_acc = _canonical_zero(float(np.mean(loo_preds == y_v)))
    return loo_nll, loo_acc


def rlda_fit(
    X: Any,
    y: Any,
    *,
    lambdas: float | Sequence[float] | None = None,
    shrink_gamma: float | Sequence[float] | Literal["ledoit_wolf"] | None = None,
    auto_loo: bool = True,
) -> RLDAFitResult:
    """Exact Friedman (1989) Regularized Linear Discriminant Analysis with exact scale-invariant
    LOO hyperparameter selection over ``(shrink_gamma, lam)`` for all ``gamma in [0, 1]``,
    or analytical Ledoit-Wolf shrinkage via ``shrink_gamma="ledoit_wolf"``.

    Zero autograd / zero backpropagation; runs entirely in float64 under ``torch.no_grad()``.
    """
    _check_bool(auto_loo, "auto_loo")
    x_arr = _as_2d_matrix(X, "X")
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_idx, classes = _as_class_labels(y, "y", n)
    c_num = len(classes)

    with torch.no_grad():
        counts = np.bincount(y_idx, minlength=c_num).astype(np.int64)
        cnt_f64 = counts.astype(np.float64)
        priors = cnt_f64 / float(n)

        mu_global = _safe_col_mean(x_arr)
        x_glob = x_arr - mu_global
        if not bool(np.all(np.isfinite(x_glob))):
            raise FeedbackError("centering features overflowed float64", code="fb.overflow")
        x_scale = float(np.max(np.abs(x_glob)))

        means_orig = np.zeros((c_num, d), dtype=np.float64)
        for c_i in range(c_num):
            means_orig[c_i] = _safe_col_mean(x_arr[y_idx == c_i]).reshape(d)

        if x_scale == 0.0:
            x_s = np.zeros((n, d), dtype=np.float64)
            means_s = np.zeros((c_num, d), dtype=np.float64)
            d_s = np.zeros((n, d), dtype=np.float64)
            s_w_s = np.zeros((d, d), dtype=np.float64)
        else:
            x_s = _safe_div_scale(x_glob, x_scale)
            means_s = np.zeros((c_num, d), dtype=np.float64)
            s_w_s = np.zeros((d, d), dtype=np.float64)
            for c_i in range(c_num):
                xc_s = x_s[y_idx == c_i]
                mu_c_s = np.mean(xc_s, axis=0)
                means_s[c_i] = mu_c_s
                diff_s = xc_s - mu_c_s[None, :]
                s_w_s += diff_s.T @ diff_s
            if not bool(np.all(np.isfinite(s_w_s))):
                raise FeedbackError("within-class scatter overflowed float64", code="fb.overflow")
            d_s = x_s - means_s[y_idx]

        s_w_s = 0.5 * (s_w_s + s_w_s.T)
        diag_sw_s = np.maximum(np.diag(s_w_s), 0.0).copy()
        dof = float(n - c_num) if n > c_num else float(n)
        dof_loo = float(n - 1 - c_num) if (n - 1) > c_num else float(max(n - 1, 1))
        cov_w_s = s_w_s / dof
        diag_cov_w_s = np.diag(np.diag(cov_w_s))
        trace_avg_s = float(np.trace(cov_w_s)) / float(d)
        s_bar_s = trace_avg_s if trace_avg_s > 0.0 else 1.0

        if shrink_gamma is None:
            gamma_grid = [0.0, 0.25, 0.5, 0.75, 1.0] if auto_loo else [0.0]
        elif isinstance(shrink_gamma, str) and shrink_gamma == "ledoit_wolf":
            gamma_grid = [_within_class_ledoit_wolf_shrinkage(x_arr, y_idx, c_num)]
        else:
            cand_gammas = _check_gamma_grid(shrink_gamma)
            gamma_grid = cand_gammas if auto_loo else [cand_gammas[0]]

        use_scaled_lam = False
        lam_grid_s: list[float] | None = None
        if lambdas is None:
            use_scaled_lam = True
            if auto_loo:
                lam_grid_s = [
                    _canonical_zero(float(v))
                    for v in np.geomspace(1e-4 * s_bar_s, 1e2 * s_bar_s, num=9).tolist()
                ]
            else:
                lam_grid_s = [_canonical_zero(1e-2 * s_bar_s)]
            lam_grid_rep = [
                (_report_orig_lambda(ls, x_scale) if x_scale > 0.0 else ls) for ls in lam_grid_s
            ]
        else:
            cand_lams = _check_lambda_grid(lambdas)
            lam_grid_rep = cand_lams if auto_loo else [cand_lams[0]]

        best_gamma = gamma_grid[0]
        best_lam_idx = 0
        best_eigs_g_s: NDArray[np.float64] | None = None
        best_v_g: NDArray[np.float64] | None = None
        best_loo_nll: float | None = None
        best_loo_acc: float | None = None

        can_loo = bool(np.any(counts >= 2)) and n > 2
        if auto_loo and can_loo:
            best_score = math.inf
            best_acc_tie = -1.0
            for g_val in gamma_grid:
                if g_val == 0.0:
                    cov_g_s = cov_w_s
                elif g_val == 1.0:
                    cov_g_s = diag_cov_w_s
                else:
                    cov_g_s = (1.0 - g_val) * cov_w_s + g_val * diag_cov_w_s
                cov_g_s = 0.5 * (cov_g_s + cov_g_s.T)
                eigs_g_s, v_g = np.linalg.eigh(cov_g_s)
                eigs_g_s = np.maximum(eigs_g_s, 0.0)

                for l_idx, l_rep in enumerate(lam_grid_rep):
                    l_sc = (
                        lam_grid_s[l_idx] if (use_scaled_lam and lam_grid_s is not None) else None
                    )
                    l_or = None if use_scaled_lam else l_rep
                    loo_nll, loo_acc = _rlda_loo_score(
                        x_s,
                        means_s,
                        d_s,
                        diag_sw_s,
                        y_idx,
                        counts,
                        eigs_g_s,
                        v_g,
                        g_val,
                        x_scale,
                        lam_orig=l_or,
                        lam_scaled=l_sc,
                        dof=dof,
                        dof_loo=dof_loo,
                    )
                    if loo_nll is None or loo_acc is None:
                        continue
                    if (loo_nll < best_score - 1e-12) or (
                        abs(loo_nll - best_score) <= 1e-12 and loo_acc > best_acc_tie
                    ):
                        best_score = loo_nll
                        best_acc_tie = loo_acc
                        best_gamma = g_val
                        best_lam_idx = l_idx
                        best_eigs_g_s = eigs_g_s
                        best_v_g = v_g
                        best_loo_nll = loo_nll
                        best_loo_acc = loo_acc

        best_lam_rep = lam_grid_rep[best_lam_idx]
        best_lam_sc = (
            lam_grid_s[best_lam_idx] if (use_scaled_lam and lam_grid_s is not None) else None
        )
        best_lam_or = None if use_scaled_lam else best_lam_rep

        if best_eigs_g_s is None or best_v_g is None:
            if best_gamma == 0.0:
                cov_g_s = cov_w_s
            elif best_gamma == 1.0:
                cov_g_s = diag_cov_w_s
            else:
                cov_g_s = (1.0 - best_gamma) * cov_w_s + best_gamma * diag_cov_w_s
            cov_g_s = 0.5 * (cov_g_s + cov_g_s.T)
            best_eigs_g_s, best_v_g = np.linalg.eigh(cov_g_s)
            best_eigs_g_s = np.maximum(best_eigs_g_s, 0.0)
            if can_loo:
                best_loo_nll, best_loo_acc = _rlda_loo_score(
                    x_s,
                    means_s,
                    d_s,
                    diag_sw_s,
                    y_idx,
                    counts,
                    best_eigs_g_s,
                    best_v_g,
                    best_gamma,
                    x_scale,
                    lam_orig=best_lam_or,
                    lam_scaled=best_lam_sc,
                    dof=dof,
                    dof_loo=dof_loo,
                )

        w_np, b_np = _solve_rlda_weights_scaled(
            best_eigs_g_s,
            best_v_g,
            means_orig,
            priors,
            x_scale,
            lam_orig=best_lam_or,
            lam_scaled=best_lam_sc,
        )
        logits = _safe_matmul(x_arr, w_np) + b_np[None, :]
        if not bool(np.all(np.isfinite(logits))):
            raise FeedbackError("RLDA logits overflowed float64", code="fb.overflow")
        log_probs = _log_softmax_f64(logits)
        train_nll = _canonical_zero(float(-np.mean(log_probs[np.arange(n), y_idx])))
        train_acc = _canonical_zero(float(np.mean(np.argmax(logits, axis=1) == y_idx)))

        w_t = torch.from_numpy(w_np.copy()).to(torch.float64)
        b_t = torch.from_numpy(b_np.copy()).to(torch.float64)

    return RLDAFitResult(
        weights=w_t,
        bias=b_t,
        classes=classes,
        class_counts=tuple(int(c) for c in counts.tolist()),
        class_priors=tuple(_canonical_zero(float(p)) for p in priors.tolist()),
        best_lambda=_canonical_zero(best_lam_rep),
        best_shrink_gamma=_canonical_zero(best_gamma),
        train_accuracy=train_acc,
        train_nll=train_nll,
        loo_accuracy=best_loo_acc,
        loo_nll=best_loo_nll,
        n_samples=n,
        n_features=d,
        n_classes=c_num,
    )


# ----------------------------------------- 5. Böhning (1992) Single-Cholesky Multinomial MM-IRLS


@dataclass(frozen=True)
class MultinomialIRLSResult:
    """Closed-form Böhning (1992) single-Cholesky multinomial MM-IRLS classifier."""

    weights: torch.Tensor
    bias: torch.Tensor | None
    classes: tuple[int, ...]
    lam: float
    n_iter: int
    converged: bool
    final_objective: float
    final_nll: float
    train_accuracy: float
    grad_norm: float
    objective_history: tuple[float, ...]
    n_samples: int
    n_features: int
    n_classes: int

    def predict_logits(self, X: Any) -> torch.Tensor:
        """Compute class logits ``X @ W (+ b)`` under ``torch.no_grad()``."""
        x_arr = _as_2d_matrix(X, "X")
        if int(x_arr.shape[1]) != self.n_features:
            raise FeedbackError(
                f"X has {int(x_arr.shape[1])} features, expected {self.n_features}",
                code="fb.invalid",
            )
        with torch.no_grad():
            w_np = self.weights.detach().cpu().to(torch.float64).numpy()
            logits_np = _safe_matmul(x_arr, w_np)
            if self.bias is not None:
                b_np = self.bias.detach().cpu().to(torch.float64).numpy()
                logits_np = logits_np + b_np[None, :]
            if not bool(np.all(np.isfinite(logits_np))):
                raise FeedbackError(
                    "multinomial_irls_fit predict_logits overflowed float64", code="fb.overflow"
                )
            return torch.from_numpy(np.ascontiguousarray(logits_np, dtype=np.float64))

    def predict_proba(self, X: Any) -> torch.Tensor:
        """Compute calibrated softmax class probabilities under ``torch.no_grad()``."""
        with torch.no_grad():
            return torch.softmax(self.predict_logits(X), dim=1)

    def predict(self, X: Any) -> torch.Tensor:
        """Return predicted class labels under ``torch.no_grad()``."""
        with torch.no_grad():
            idx = torch.argmax(self.predict_logits(X), dim=1)
            cls_t = torch.tensor(self.classes, dtype=torch.int64)
            return cls_t[idx]

    def to_json(self) -> dict[str, Any]:
        return {
            "bias": None if self.bias is None else self.bias.tolist(),
            "classes": list(self.classes),
            "converged": self.converged,
            "final_nll": self.final_nll,
            "final_objective": self.final_objective,
            "grad_norm": self.grad_norm,
            "lam": self.lam,
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "n_iter": self.n_iter,
            "n_samples": self.n_samples,
            "objective_history": list(self.objective_history),
            "train_accuracy": self.train_accuracy,
            "weights": self.weights.tolist(),
        }


def multinomial_irls_fit(
    X: Any,
    y: Any,
    *,
    lam: float = 1.0,
    max_iter: int = 25,
    tol: float = 1e-6,
    fit_intercept: bool = True,
) -> MultinomialIRLSResult:
    """Exact Böhning (1992) zero-autograd single-Cholesky multinomial MM-IRLS solver.

    Minimizes the strictly convex L2-regularized multinomial negative log-likelihood

    ``J(W) = -sum_i log softmax(X_aug W)_{i, y_i} + (lam / 2) ||W_weights||_F^2``

    subject to the exact zero-sum symmetry constraint ``sum_c W_{:, c} = 0``. Using Böhning's
    uniform global Hessian majorizer ``diag(p) - p p^T <= (1/2)(I_K - (1/K) 1 1^T)`` on the
    zero-sum subspace, the majorizer decouples into ONE shared ``P x P`` SPD matrix
    ``H_0 = (1/2) X_aug^T X_aug + Lambda`` factorized ONCE via Cholesky, guaranteeing
    monotonically non-increasing objective at every closed-form Newton-MM step.
    """
    lam_f = _check_nonneg_float(lam, "lam")
    iters = _check_pos_int(max_iter, "max_iter")
    tol_f = _check_pos_float(tol, "tol")
    _check_bool(fit_intercept, "fit_intercept")

    x_arr = _as_2d_matrix(X, "X")
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_idx, classes = _as_class_labels(y, "y", n)
    k_cls = len(classes)

    with torch.no_grad():
        # Internally precondition X by centering (when fit_intercept=True) and column RMS scaling
        # so the penalized NLL objective is IDENTICAL while the single-Cholesky majorizer stays
        # well-conditioned even on large offsets (1e6 + N(0,1)) or huge scales (1e10 * Z).
        if fit_intercept:
            x_mean = _safe_col_mean(x_arr).reshape(d)
            x_work = x_arr - x_mean[None, :]
            if not bool(np.all(np.isfinite(x_work))):
                raise FeedbackError(
                    "multinomial_irls_fit centering X overflowed float64",
                    code="fb.overflow",
                )
        else:
            x_mean = np.zeros(d, dtype=np.float64)
            x_work = x_arr

        sqrt_n = math.sqrt(float(n))
        reg_scale = math.sqrt(lam_f) / sqrt_n if lam_f > 0.0 else 0.0
        col_scales = np.ones(d, dtype=np.float64)
        for j in range(d):
            rms_j = _safe_fro_norm(x_work[:, j : j + 1]) / sqrt_n
            if not math.isfinite(rms_j):
                raise FeedbackError(
                    "multinomial_irls_fit feature RMS overflowed float64",
                    code="fb.overflow",
                )
            if rms_j > 0.0 or reg_scale > 0.0:
                sj = math.hypot(rms_j, reg_scale)
                if not math.isfinite(sj):
                    raise FeedbackError(
                        "multinomial_irls_fit column scale overflowed float64",
                        code="fb.overflow",
                    )
                col_scales[j] = sj

        x_pre = np.empty_like(x_work)
        for j in range(d):
            x_pre[:, j] = _safe_div_scale(x_work[:, j], float(col_scales[j]))

        lam_scaled = np.zeros(d, dtype=np.float64)
        if lam_f > 0.0:
            for j in range(d):
                sj = float(col_scales[j])
                if 1e-150 <= sj <= 1e150:
                    lam_scaled[j] = lam_f / (sj * sj)
                else:
                    log_lj = math.log(lam_f) - 2.0 * math.log(sj)
                    if log_lj > _LOG_MAX_F64:
                        raise FeedbackError(
                            "multinomial_irls_fit scaled regularization overflowed float64",
                            code="fb.overflow",
                        )
                    lam_scaled[j] = 0.0 if log_lj < -745.0 else math.exp(log_lj)

        if fit_intercept:
            x_aug = np.concatenate([x_pre, np.ones((n, 1), dtype=np.float64)], axis=1)
            p_dim = d + 1
        else:
            x_aug = x_pre
            p_dim = d

        # Accumulate X_aug^T X_aug cleanly (chunked for large N to bound temporary memory)
        gram = np.zeros((p_dim, p_dim), dtype=np.float64)
        chunk = 4096
        for start in range(0, n, chunk):
            xb = x_aug[start : min(start + chunk, n)]
            with np.errstate(over="ignore", invalid="ignore"):
                gram += xb.T @ xb
        if not bool(np.all(np.isfinite(gram))):
            raise FeedbackError(
                "multinomial_irls_fit Gram matrix X^T X overflowed float64",
                code="fb.overflow",
            )

        h0 = 0.5 * (0.5 * (gram + gram.T))
        for j in range(d):
            h0[j, j] += lam_scaled[j]
        if not bool(np.all(np.isfinite(h0))):
            raise FeedbackError(
                "multinomial_irls_fit majorizer matrix overflowed float64",
                code="fb.overflow",
            )

        # ONE Cholesky factorization reused across all MM-IRLS iterations
        h0_t = torch.from_numpy(np.ascontiguousarray(h0, dtype=np.float64))
        chol_l, info = torch.linalg.cholesky_ex(h0_t)
        if int(info.item()) != 0:
            raise FeedbackError(
                "multinomial_irls_fit majorizer (1/2 X^T X + lam I) is not positive definite",
                code="fb.singular",
                hint="pass strictly positive lam > 0 or remove collinear features",
            )

        def _solve_h0(mat: NDArray[np.float64]) -> NDArray[np.float64]:
            mat_t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float64))
            sol: NDArray[np.float64] = torch.cholesky_solve(mat_t, chol_l).numpy()
            sol -= np.mean(sol, axis=1, keepdims=True)
            return sol

        y_onehot = np.zeros((n, k_cls), dtype=np.float64)
        y_onehot[np.arange(n), y_idx] = 1.0
        rows = np.arange(n)

        def _eval_obj_and_grad(
            w_cur: NDArray[np.float64],
        ) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
            with np.errstate(over="ignore", invalid="ignore"):
                z_mat = x_aug @ w_cur
            if not bool(np.all(np.isfinite(z_mat))):
                raise FeedbackError(
                    "multinomial_irls_fit logits overflowed float64",
                    code="fb.overflow",
                )
            log_p = _log_softmax_f64(z_mat)
            with np.errstate(under="ignore"):
                probs = np.exp(log_p)
            log_p_y = np.ascontiguousarray(log_p[rows, y_idx], dtype=np.float64)
            data_nll = float(-math.fsum(log_p_y.tolist()))
            w_reg_part = w_cur[:d]
            reg_pen = 0.5 * float(
                math.fsum((lam_scaled[:, None] * (w_reg_part * w_reg_part)).ravel().tolist())
            )
            obj = _canonical_zero(data_nll + reg_pen)
            if not math.isfinite(obj):
                raise FeedbackError(
                    "multinomial_irls_fit objective overflowed float64",
                    code="fb.overflow",
                )
            grad = x_aug.T @ (probs - y_onehot)
            if lam_f > 0.0:
                grad[:d] += lam_scaled[:, None] * w_reg_part
            grad -= np.mean(grad, axis=1, keepdims=True)
            return obj, data_nll, grad, z_mat, log_p_y

        def _unscaled_grad(grad_pre: NDArray[np.float64]) -> NDArray[np.float64]:
            """Map preconditioned gradient ``grad_pre`` to exact unscaled objective gradient."""
            g_orig = np.empty_like(grad_pre)
            for j in range(d):
                g_j = _safe_scale(grad_pre[j], float(col_scales[j]))
                if fit_intercept:
                    g_j = g_j + _safe_scale(grad_pre[d], float(x_mean[j]))
                g_orig[j] = g_j
            if fit_intercept:
                g_orig[d] = grad_pre[d]
            if bool(np.all(np.isfinite(g_orig))):
                g_orig -= np.mean(g_orig, axis=1, keepdims=True)
            return g_orig

        w_cur = np.zeros((p_dim, k_cls), dtype=np.float64)
        obj_cur, data_nll_cur, grad_cur, logits_cur, log_p_y_cur = _eval_obj_and_grad(w_cur)
        grad_norm = _safe_fro_norm(_unscaled_grad(grad_cur))
        grad_pre_norm = _safe_fro_norm(grad_cur)
        history: list[float] = [obj_cur]
        converged = grad_norm <= tol_f
        n_iter_done = 0

        if not converged:
            s_hist: list[NDArray[np.float64]] = []
            y_hist: list[NDArray[np.float64]] = []
            rho_hist: list[float] = []
            m_lbfgs = 12

            def _exact_delta_obj(
                w_next: NDArray[np.float64],
                log_p_y_next: NDArray[np.float64],
                p_cur_mat: NDArray[np.float64],
            ) -> float:
                dw = w_next - w_cur
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    dz = x_aug @ dw
                    mean_dz = np.sum(p_cur_mat * dz, axis=1, keepdims=True)
                    dz_c = dz - mean_dz
                max_abs_dz = float(np.max(np.abs(dz_c))) if dz_c.size > 0 else 0.0
                if not math.isfinite(max_abs_dz) or max_abs_dz > 50.0:
                    delta_nll = float(math.fsum((log_p_y_cur - log_p_y_next).tolist()))
                    if lam_f > 0.0:
                        dw_reg = w_next[:d] - w_cur[:d]
                        sw_reg = w_next[:d] + w_cur[:d]
                        with np.errstate(under="ignore"):
                            delta_reg = 0.5 * float(
                                math.fsum((lam_scaled[:, None] * dw_reg * sw_reg).ravel().tolist())
                            )
                    else:
                        delta_reg = 0.0
                    return delta_nll + delta_reg

                # Exact zero-cancellation Bregman identity for Delta J = J(W_next) - J(W_cur):
                #   <grad J(W_cur), dW>
                #   + sum_i log1p(sum_c P_{cur,i,c} * psi(dZ_c_{i,c}))
                #   + 0.5 * sum_{j,c} lam_scaled_j * dW_{j,c}^2
                # where psi(u) = exp(u) - 1 - u >= 0 is evaluated via 8-term Taylor for |u| <= 1e-2
                # so neither O(N) summation rounding nor per-row log-softmax cancellation corrupts
                # the sign of Delta J even down to 1e-25.
                with np.errstate(under="ignore"):
                    lin = float(math.fsum((grad_cur * dw).ravel().tolist()))
                    u2 = dz_c * dz_c
                    psi_small = u2 * (
                        0.5
                        + dz_c
                        * (
                            1.0 / 6.0
                            + dz_c
                            * (
                                1.0 / 24.0
                                + dz_c
                                * (
                                    1.0 / 120.0
                                    + dz_c * (1.0 / 720.0 + dz_c * (1.0 / 5040.0 + dz_c / 40320.0))
                                )
                            )
                        )
                    )
                    psi = np.where(np.abs(dz_c) <= 1e-2, psi_small, np.expm1(dz_c) - dz_c)
                    breg = float(math.fsum(np.log1p(np.sum(p_cur_mat * psi, axis=1)).tolist()))
                    if lam_f > 0.0:
                        dw_reg = dw[:d]
                        reg_quad = 0.5 * float(
                            math.fsum((lam_scaled[:, None] * (dw_reg * dw_reg)).ravel().tolist())
                        )
                    else:
                        reg_quad = 0.0
                return lin + breg + reg_quad

            for _ in range(iters):
                # Preconditioned Böhning MM step using the SINGLE precomputed Cholesky factor
                s_mm = -_solve_h0(grad_cur)
                if not bool(np.all(np.isfinite(s_mm))):
                    raise FeedbackError(
                        "multinomial_irls_fit Newton-MM step overflowed float64",
                        code="fb.overflow",
                    )

                # Two-loop L-BFGS preconditioned by H_0^{-1} (still ONE shared Cholesky factor)
                q_vec = grad_cur.copy()
                alphas: list[float] = []
                for si, yi, rhoi in zip(
                    reversed(s_hist), reversed(y_hist), reversed(rho_hist), strict=True
                ):
                    a_i = rhoi * float(math.fsum((si * q_vec).ravel().tolist()))
                    alphas.append(a_i)
                    q_vec = q_vec - a_i * yi
                r_vec = _solve_h0(q_vec)
                if s_hist:
                    # Since H_0 >= H_true everywhere (Böhning bound), <s, y> / <y, H_0^{-1} y> >= 1
                    si_last, yi_last = s_hist[-1], y_hist[-1]
                    hy_last = _solve_h0(yi_last)
                    yhy = float(math.fsum((yi_last * hy_last).ravel().tolist()))
                    sy_last = float(math.fsum((si_last * yi_last).ravel().tolist()))
                    if math.isfinite(yhy) and yhy > 0.0 and sy_last > 0.0:
                        gamma_bb = min(64.0, max(1.0, sy_last / yhy))
                        r_vec = gamma_bb * r_vec
                for si, yi, rhoi, a_i in zip(
                    s_hist, y_hist, rho_hist, reversed(alphas), strict=True
                ):
                    b_i = rhoi * float(math.fsum((yi * r_vec).ravel().tolist()))
                    r_vec = r_vec + si * (a_i - b_i)
                search_dir = -r_vec
                search_dir -= np.mean(search_dir, axis=1, keepdims=True)
                if not bool(np.all(np.isfinite(search_dir))) or (
                    float(-math.fsum((grad_cur * search_dir).ravel().tolist())) <= 0.0
                ):
                    search_dir = s_mm

                with np.errstate(under="ignore"):
                    p_cur = np.exp(_log_softmax_f64(logits_cur))
                g_dot_d = float(-math.fsum((grad_cur * search_dir).ravel().tolist()))
                eta = 1.0
                if g_dot_d > 0.0:
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        dz = x_aug @ search_dir
                        mean_dz = np.sum(p_cur * dz, axis=1, keepdims=True)
                        var_dz = np.sum(p_cur * ((dz - mean_dz) ** 2), axis=1)
                        curv_data = float(math.fsum(var_dz.tolist()))
                        dir_w = search_dir[:d]
                        curv_reg = float(
                            math.fsum((lam_scaled[:, None] * (dir_w * dir_w)).ravel().tolist())
                        )
                        curv_total = curv_data + curv_reg
                    if math.isfinite(curv_total) and curv_total > 0.0:
                        eta = min(64.0, max(1e-4, g_dot_d / curv_total))

                # Strictly monotone safeguard with exact differential Delta J <= 0.0 plateau
                # verification so unscaled KKT gradient converges even at float64 precision floor.
                obj_ulp = 16.0 * _F64_EPS * max(1.0, abs(obj_cur))
                cands: list[
                    tuple[
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                    ]
                ] = []
                step_scales = (1.0, eta, 0.5 * eta) if s_hist else (eta, 1.0)
                for scale_try in step_scales:
                    w_acc = w_cur + scale_try * search_dir
                    w_acc -= np.mean(w_acc, axis=1, keepdims=True)
                    try:
                        obj_acc, data_nll_acc, grad_acc, logits_acc, log_p_y_acc = (
                            _eval_obj_and_grad(w_acc)
                        )
                    except FeedbackError:
                        continue
                    cands.append(
                        (
                            w_acc,
                            obj_acc,
                            data_nll_acc,
                            grad_acc,
                            logits_acc,
                            _safe_fro_norm(_unscaled_grad(grad_acc)),
                            _safe_fro_norm(grad_acc),
                            log_p_y_acc,
                        )
                    )

                if not cands or s_hist:
                    w_mm = w_cur + s_mm
                    w_mm -= np.mean(w_mm, axis=1, keepdims=True)
                    try:
                        obj_mm, data_nll_mm, grad_mm, logits_mm, log_p_y_mm = _eval_obj_and_grad(
                            w_mm
                        )
                    except FeedbackError:
                        pass
                    else:
                        cands.append(
                            (
                                w_mm,
                                obj_mm,
                                data_nll_mm,
                                grad_mm,
                                logits_mm,
                                _safe_fro_norm(_unscaled_grad(grad_mm)),
                                _safe_fro_norm(grad_mm),
                                log_p_y_mm,
                            )
                        )

                def _plateau_rank(
                    cand: tuple[
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                    ],
                ) -> tuple[int, float]:
                    return (0, cand[5]) if cand[5] <= tol_f else (1, cand[6])

                drop_cands = [c for c in cands if c[1] < obj_cur - obj_ulp]
                best_cand: (
                    tuple[
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                        NDArray[np.float64],
                        float,
                        float,
                        NDArray[np.float64],
                    ]
                    | None
                ) = None
                if drop_cands:
                    min_obj = min(c[1] for c in drop_cands)
                    near_best = [c for c in drop_cands if c[1] <= min_obj + obj_ulp]
                    best_cand = min(near_best, key=_plateau_rank)
                else:
                    valid_plat: list[
                        tuple[
                            tuple[
                                NDArray[np.float64],
                                float,
                                float,
                                NDArray[np.float64],
                                NDArray[np.float64],
                                float,
                                float,
                                NDArray[np.float64],
                            ],
                            float,
                        ]
                    ] = []
                    for c in cands:
                        if c[1] <= obj_cur + obj_ulp:
                            dj = _exact_delta_obj(c[0], c[7], p_cur)
                            if dj <= 0.0:
                                valid_plat.append((c, dj))

                    plat_grad = [
                        c for c, _dj in valid_plat if c[6] < grad_pre_norm or c[5] < grad_norm
                    ]
                    if plat_grad:
                        best_cand = min(plat_grad, key=_plateau_rank)
                    else:
                        strict_dec = [(c, dj) for c, dj in valid_plat if dj < 0.0]
                        if strict_dec:
                            best_cand = min(strict_dec, key=lambda pair: pair[1])[0]

                    if best_cand is None:
                        alpha_bt = 0.5
                        while alpha_bt >= 1e-6:
                            w_try = w_cur + alpha_bt * s_mm
                            w_try -= np.mean(w_try, axis=1, keepdims=True)
                            try:
                                (
                                    obj_try,
                                    data_nll_try,
                                    grad_try,
                                    logits_try,
                                    log_p_y_try,
                                ) = _eval_obj_and_grad(w_try)
                            except FeedbackError:
                                alpha_bt *= 0.5
                                continue
                            if obj_try < obj_cur - obj_ulp:
                                best_cand = (
                                    w_try,
                                    obj_try,
                                    data_nll_try,
                                    grad_try,
                                    logits_try,
                                    _safe_fro_norm(_unscaled_grad(grad_try)),
                                    _safe_fro_norm(grad_try),
                                    log_p_y_try,
                                )
                                break
                            if obj_try <= obj_cur + obj_ulp:
                                dj_try = _exact_delta_obj(w_try, log_p_y_try, p_cur)
                                if dj_try <= 0.0:
                                    gn_orig_try = _safe_fro_norm(_unscaled_grad(grad_try))
                                    gn_pre_try = _safe_fro_norm(grad_try)
                                    if (
                                        gn_pre_try < grad_pre_norm
                                        or gn_orig_try < grad_norm
                                        or dj_try < 0.0
                                    ):
                                        best_cand = (
                                            w_try,
                                            obj_try,
                                            data_nll_try,
                                            grad_try,
                                            logits_try,
                                            gn_orig_try,
                                            gn_pre_try,
                                            log_p_y_try,
                                        )
                                        break
                            alpha_bt *= 0.5

                if best_cand is None:
                    # Stalled without reaching KKT tolerance: never falsely report converged=True!
                    break

                (
                    w_next,
                    obj_next,
                    data_nll_next,
                    grad_next,
                    logits_next,
                    gn_orig_next,
                    gn_pre_next,
                    log_p_y_next,
                ) = best_cand
                obj_next = min(obj_cur, obj_next)
                sk = w_next - w_cur
                yk = grad_next - grad_cur
                sy = float(math.fsum((sk * yk).ravel().tolist()))
                sk_n = _safe_fro_norm(sk)
                yk_n = _safe_fro_norm(yk)
                if math.isfinite(sy) and sy > 1e-24 * sk_n * yk_n:
                    if len(s_hist) >= m_lbfgs:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(sk)
                    y_hist.append(yk)
                    rho_hist.append(1.0 / sy)

                w_cur = w_next
                obj_cur = obj_next
                data_nll_cur = data_nll_next
                grad_cur = grad_next
                logits_cur = logits_next
                log_p_y_cur = log_p_y_next
                grad_norm = gn_orig_next
                grad_pre_norm = gn_pre_next
                n_iter_done += 1
                history.append(obj_cur)
                if grad_norm <= tol_f:
                    break

        if not math.isfinite(grad_norm):
            raise FeedbackError(
                "multinomial_irls_fit gradient norm overflowed float64",
                code="fb.overflow",
            )
        grad_norm = _canonical_zero(grad_norm)
        # Exact unscaled KKT stationarity check: converged is True iff grad_norm <= tol_f.
        converged = grad_norm <= tol_f

        # Map preconditioned (W_tilde, b_tilde) exactly back to original feature coordinates
        w_feat = np.empty((d, k_cls), dtype=np.float64)
        for j in range(d):
            w_feat[j] = _safe_div_scale(w_cur[j], float(col_scales[j]))
        w_feat -= np.mean(w_feat, axis=1, keepdims=True)
        if not bool(np.all(np.isfinite(w_feat))):
            raise FeedbackError(
                "multinomial_irls_fit unscaled weights overflowed float64",
                code="fb.overflow",
            )
        w_feat = np.where(w_feat == 0.0, 0.0, w_feat)
        w_t = torch.from_numpy(w_feat.copy()).to(torch.float64)

        b_t: torch.Tensor | None = None
        if fit_intercept:
            shift = _safe_matmul(x_mean.reshape(1, d), w_feat).reshape(k_cls)
            b_arr = w_cur[d] - shift
            b_arr -= np.mean(b_arr)
            if not bool(np.all(np.isfinite(b_arr))):
                raise FeedbackError(
                    "multinomial_irls_fit unscaled intercept overflowed float64",
                    code="fb.overflow",
                )
            b_arr = np.where(b_arr == 0.0, 0.0, b_arr)
            b_t = torch.from_numpy(b_arr.copy()).to(torch.float64)

        final_nll = _canonical_zero(data_nll_cur / float(n))
        train_acc = _canonical_zero(float(np.mean(np.argmax(logits_cur, axis=1) == y_idx)))

    return MultinomialIRLSResult(
        weights=w_t,
        bias=b_t,
        classes=classes,
        lam=_canonical_zero(lam_f),
        n_iter=n_iter_done,
        converged=converged,
        final_objective=obj_cur,
        final_nll=final_nll,
        train_accuracy=train_acc,
        grad_norm=grad_norm,
        objective_history=tuple(history),
        n_samples=n,
        n_features=d,
        n_classes=k_cls,
    )


# ----------------------------------------- Shared pure-NumPy numerical hardening helpers


def _canon_array_f64(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return contiguous float64 array with ``-0.0`` canonicalized to ``+0.0``."""
    out = np.ascontiguousarray(arr, dtype=np.float64)
    return np.where(out == 0.0, 0.0, out)


def _sigmoid_f64(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable elementwise logistic sigmoid without overflow/underflow warnings."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        pos = x >= 0.0
        out = np.empty_like(x, dtype=np.float64)
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
        return out


def _bregman_psi_f64(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate ``exp(u) - 1 - u >= 0`` without cancellation near ``u = 0``."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        u2 = u * u
        psi_small = u2 * (
            0.5
            + u
            * (
                1.0 / 6.0
                + u
                * (
                    1.0 / 24.0
                    + u * (1.0 / 120.0 + u * (1.0 / 720.0 + u * (1.0 / 5040.0 + u / 40320.0)))
                )
            )
        )
        return np.where(np.abs(u) <= 1e-2, psi_small, np.expm1(u) - u)


def _scale_scalar_pow2(val: float, exp_shift: int, context: str) -> float:
    """Compute ``val * 2**exp_shift`` with exact overflow detection and zero warnings."""
    v = float(val)
    if not math.isfinite(v):
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    if v == 0.0:
        return 0.0
    log_mag = math.log(abs(v)) + float(exp_shift) * math.log(2.0)
    if log_mag > _LOG_MAX_F64:
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    if log_mag < -745.0:
        return 0.0
    try:
        res = math.ldexp(v, exp_shift)
    except OverflowError as exc:
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow") from exc
    if not math.isfinite(res):
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    return _canonical_zero(res)


def _scale_array_pow2(
    arr: NDArray[np.float64], exp_shift: int, context: str
) -> NDArray[np.float64]:
    """Compute ``arr * 2**exp_shift`` with exact overflow detection and zero warnings."""
    if arr.size == 0:
        return _canon_array_f64(arr)
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    if max_abs == 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    log_mag = math.log(max_abs) + float(exp_shift) * math.log(2.0)
    if log_mag > _LOG_MAX_F64:
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    if log_mag < -745.0:
        return np.zeros_like(arr, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = np.ldexp(arr, exp_shift)
    if not bool(np.all(np.isfinite(out))):
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    return _canon_array_f64(out)


def _pivot_center_and_scale(
    x_arr: NDArray[np.float64], *, centered: bool
) -> tuple[NDArray[np.float64], int, bool]:
    """Pivot-shifted centering (when ``not centered``) and exact power-of-2 scaling.

    Returns ``(x_u, scale_exp, is_zero)`` such that ``X_centered == np.ldexp(x_u, scale_exp)``
    with ``max(|x_u|) <= 2.0``. Non-dyadic constants (e.g. ``0.1``) and 1-ULP near-constants
    are cleanly zeroed without floating-point residual artifacts.
    """
    n, p = int(x_arr.shape[0]), int(x_arr.shape[1])
    if centered:
        max_abs = float(np.max(np.abs(x_arr)))
        if max_abs == 0.0:
            return np.zeros((n, p), dtype=np.float64), 0, True
        _, exp_g = math.frexp(max_abs)
        with np.errstate(over="ignore", under="ignore"):
            x_u = np.ldexp(x_arr, -exp_g)
        return _canon_array_f64(x_u), exp_g, False

    col_units: list[NDArray[np.float64] | None] = [None] * p
    col_exps: list[int] = [0] * p
    active_cols: list[int] = []

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(p):
            col = x_arr[:, j]
            c_max = float(np.max(np.abs(col)))
            if c_max == 0.0:
                continue
            _, e_col = math.frexp(c_max)
            col_s = np.ldexp(col, -e_col)
            delta = col_s - col_s[0]
            d_max = float(np.max(np.abs(delta)))
            col_s_max = float(np.max(np.abs(col_s)))
            if d_max <= 16.0 * _F64_EPS * max(1.0, col_s_max):
                continue
            m0 = float(np.mean(delta))
            r0 = delta - m0
            m1 = float(np.mean(r0))
            col_c_s = r0 - m1
            cc_max = float(np.max(np.abs(col_c_s)))
            if cc_max == 0.0:
                continue
            _, e_d = math.frexp(cc_max)
            col_units[j] = np.ldexp(col_c_s, -e_d)
            col_exps[j] = e_col + e_d
            active_cols.append(j)

    if not active_cols:
        return np.zeros((n, p), dtype=np.float64), 0, True

    scale_exp = max(col_exps[j] for j in active_cols)
    x_u = np.zeros((n, p), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        for j in active_cols:
            cu = col_units[j]
            assert cu is not None
            shift = col_exps[j] - scale_exp
            if shift >= -1074:
                x_u[:, j] = np.ldexp(cu, shift)
    return _canon_array_f64(x_u), scale_exp, False


def _pivot_weighted_center(
    x_arr: NDArray[np.float64], w_norm: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute row-permutation-invariant weighted column means and pivot-centered matrix."""
    n, p = int(x_arr.shape[0]), int(x_arr.shape[1])
    x_mean = np.zeros(p, dtype=np.float64)
    x_centered = np.zeros((n, p), dtype=np.float64)

    active = w_norm > 0.0
    active_idx = np.flatnonzero(active)
    w_act = w_norm[active_idx]
    w_max = float(np.max(w_act))
    max_w_idx = active_idx[w_act == w_max]
    has_inactive = int(active_idx.size) < n

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(p):
            col = x_arr[:, j]
            col_act = col[active_idx]
            c_act_max = float(np.max(np.abs(col_act)))
            if c_act_max == 0.0:
                if has_inactive:
                    x_centered[~active, j] = col[~active]
                continue

            # Canonical max-weight pivot (permutation-invariant across weight ties)
            if max_w_idx.size == 1:
                p_j = float(col[int(max_w_idx[0])])
            else:
                sub = col[max_w_idx]
                abs_sub = np.abs(sub)
                min_abs = float(np.min(abs_sub))
                p_j = float(np.min(sub[abs_sub == min_abs]))

            # Check constancy over active rows only
            _, e_act = math.frexp(c_act_max)
            col_act_s = np.ldexp(col_act, -e_act)
            p_j_s = math.ldexp(p_j, -e_act)
            d_act_max = float(np.max(np.abs(col_act_s - p_j_s)))
            col_act_s_max = float(np.max(np.abs(col_act_s)))
            if d_act_max <= 16.0 * _F64_EPS * max(1.0, col_act_s_max):
                mu_j = _canonical_zero(p_j)
                x_mean[j] = mu_j
                if has_inactive:
                    x_centered[~active, j] = col[~active] - mu_j
                continue

            if 1e-150 <= c_act_max <= _MEAN_DOWNSCALE_THRESHOLD:
                delta_act = col_act - p_j
                m0 = float(math.fsum((w_act * delta_act).tolist()))
                r0_act = delta_act - m0
                m1 = float(math.fsum((w_act * r0_act).tolist()))
                mu_j = _canonical_zero(p_j + (m0 + m1))
                x_mean[j] = mu_j
                x_centered[active_idx, j] = r0_act - m1
                if has_inactive:
                    x_centered[~active, j] = col[~active] - mu_j
            else:
                # Per-term power-of-2 scaled pivot summation avoids overflow/underflow
                terms: list[tuple[float, int]] = []
                deltas_scaled: list[tuple[float, int]] = []
                for idx_i, wi in zip(active_idx.tolist(), w_act.tolist(), strict=True):
                    xi = float(col[idx_i])
                    mag_i = max(abs(xi), abs(p_j))
                    if mag_i == 0.0:
                        deltas_scaled.append((0.0, 0))
                        continue
                    _, e_i = math.frexp(mag_i)
                    d_u = math.ldexp(xi, -e_i) - math.ldexp(p_j, -e_i)
                    deltas_scaled.append((d_u, e_i))
                    if d_u != 0.0:
                        wi_m, wi_e = math.frexp(float(wi))
                        tm_m, tm_de = math.frexp(wi_m * d_u)
                        terms.append((tm_m, wi_e + e_i + tm_de))
                if terms:
                    max_te = max(te for _, te in terms)
                    m0_u = float(
                        math.fsum(
                            math.ldexp(tm_m, te - max_te)
                            for tm_m, te in terms
                            if te - max_te >= -1074
                        )
                    )
                else:
                    max_te = 0
                    m0_u = 0.0

                if m0_u == 0.0:
                    mu_j = _canonical_zero(p_j)
                elif p_j == 0.0:
                    mu_j = _scale_scalar_pow2(m0_u, max_te, "weighted column mean")
                else:
                    pm, pe = math.frexp(p_j)
                    om, ode = math.frexp(m0_u)
                    oe = max_te + ode
                    ce = max(pe, oe)
                    p_sh = math.ldexp(pm, pe - ce) if (pe - ce) >= -1074 else 0.0
                    o_sh = math.ldexp(om, oe - ce) if (oe - ce) >= -1074 else 0.0
                    mu_j = _scale_scalar_pow2(p_sh + o_sh, ce, "weighted column mean")

                x_mean[j] = mu_j
                om_m, om_de = math.frexp(m0_u) if m0_u != 0.0 else (0.0, 0)
                om_e = max_te + om_de
                for idx_i, (d_u, e_i) in zip(active_idx.tolist(), deltas_scaled, strict=True):
                    if d_u == 0.0 and m0_u == 0.0:
                        x_centered[idx_i, j] = 0.0
                    elif m0_u == 0.0:
                        x_centered[idx_i, j] = _scale_scalar_pow2(
                            d_u, e_i, "weighted centered feature"
                        )
                    elif d_u == 0.0:
                        x_centered[idx_i, j] = _scale_scalar_pow2(
                            -m0_u, max_te, "weighted centered feature"
                        )
                    else:
                        dm, dde = math.frexp(d_u)
                        de = e_i + dde
                        ce = max(de, om_e)
                        d_sh = math.ldexp(dm, de - ce) if (de - ce) >= -1074 else 0.0
                        o_sh = math.ldexp(om_m, om_e - ce) if (om_e - ce) >= -1074 else 0.0
                        x_centered[idx_i, j] = _scale_scalar_pow2(
                            d_sh - o_sh, ce, "weighted centered feature"
                        )
                if has_inactive:
                    x_centered[~active, j] = col[~active] - mu_j
    return _canon_array_f64(x_centered), _canon_array_f64(x_mean)


def _validate_psd_cov(
    nuisance_cov: object, expected_dim: int, name: str = "nuisance_cov"
) -> NDArray[np.float64]:
    """Validate a square symmetric positive-semidefinite covariance matrix in scale-safe form."""
    s_arr = _as_2d_matrix(nuisance_cov, name)
    if int(s_arr.shape[0]) != expected_dim or int(s_arr.shape[1]) != expected_dim:
        raise FeedbackError(
            f"{name} must have shape ({expected_dim}, {expected_dim}), got {s_arr.shape}",
            code="fb.invalid",
        )
    max_abs = float(np.max(np.abs(s_arr)))
    if max_abs == 0.0:
        return np.zeros((expected_dim, expected_dim), dtype=np.float64)
    _, e_s = math.frexp(max_abs)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s_u = np.ldexp(s_arr, -e_s)
        asym_u = float(np.max(np.abs(s_u - s_u.T)))
    if asym_u > 1e-6:
        raise FeedbackError(
            f"{name} must be symmetric (relative max |S - S^T| = {asym_u:.3e})",
            code="fb.invalid",
        )
    if bool(np.array_equal(s_arr, s_arr.T)):
        s_sym = _canon_array_f64(s_arr)
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            s_sym = _canon_array_f64(0.5 * s_arr + 0.5 * s_arr.T)

    diag = np.diag(s_sym)
    if bool(np.any(diag < 0.0)):
        min_diag = float(np.min(diag))
        raise FeedbackError(
            f"{name} must be positive semidefinite (min diagonal entry={min_diag:.3e})",
            code="fb.invalid",
        )

    zero_diag_idx = np.flatnonzero(diag == 0.0)
    if zero_diag_idx.size > 0:
        max_zero_row = max(
            float(np.max(np.abs(s_arr[zero_diag_idx, :]))),
            float(np.max(np.abs(s_arr[:, zero_diag_idx]))),
        )
        if max_zero_row > 0.0:
            raise FeedbackError(
                f"{name} must be positive semidefinite "
                f"(nonzero off-diagonal {max_zero_row:.3e} on zero-diagonal row)",
                code="fb.invalid",
            )

    pos_idx = np.flatnonzero(diag > 0.0)
    m_pos = int(pos_idx.size)
    if m_pos <= 1:
        return s_sym

    # Scale-invariant correlation congruence matrix C_ij = S_ij / sqrt(S_ii * S_jj)
    # computed in exact mantissa/power-of-2 exponent space so 1e-300..1e300 never overflows.
    s_pos = s_sym[np.ix_(pos_idx, pos_idx)]
    d_pos = np.diag(s_pos)
    d_m, d_e = np.frexp(d_pos)
    odd = (d_e & 1) != 0
    d_m = np.where(odd, d_m * 2.0, d_m)
    h_e = np.where(odd, (d_e - 1) >> 1, d_e >> 1).astype(np.int64)
    inv_sqrt_dm = 1.0 / np.sqrt(d_m)

    s_m, s_e = np.frexp(s_pos)
    c_e = s_e.astype(np.int64) - h_e[:, None] - h_e[None, :]
    nz_pos = s_pos != 0.0
    if bool(np.any(nz_pos & (c_e > 10))):
        raise FeedbackError(
            f"{name} must be positive semidefinite (correlation magnitude exceeds 1)",
            code="fb.invalid",
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        c_m = s_m * (inv_sqrt_dm[:, None] * inv_sqrt_dm[None, :])
        c_valid = nz_pos & (c_e >= -1074)
        c_mat = np.where(c_valid, np.ldexp(c_m, np.where(c_valid, c_e, 0).astype(np.int32)), 0.0)
        c_mat = 0.5 * (c_mat + c_mat.T)
        c_mat[np.diag_indices(m_pos)] = 1.0

    c_off = c_mat.copy()
    c_off[np.diag_indices(m_pos)] = 0.0
    max_off_c = float(np.max(np.abs(c_off)))
    if max_off_c > 1.0 + 1e-10:
        raise FeedbackError(
            f"{name} must be positive semidefinite "
            f"(max off-diagonal correlation={max_off_c:.3e} > 1)",
            code="fb.invalid",
        )
    eigs_c = np.linalg.eigvalsh(c_mat)
    e_min_c = float(np.min(eigs_c))
    if e_min_c < -1e-10:
        raise FeedbackError(
            f"{name} must be positive semidefinite (correlation min_eig={e_min_c:.3e})",
            code="fb.invalid",
        )
    if e_min_c < 0.0:
        # Shrink off-diagonals by 1 / (1 + |e_min_c|) to make C strictly PSD while
        # preserving exact diagonals and exact zero off-diagonals without overflow.
        shrink = 1.0 / (1.0 + (-e_min_c))
        s_adj = s_sym.copy()
        diag_orig = np.diag(s_sym).copy()
        with np.errstate(over="ignore", under="ignore"):
            s_adj *= shrink
        s_adj[np.diag_indices(expected_dim)] = diag_orig
        return _canon_array_f64(s_adj)
    return s_sym


def _validate_sample_weights(
    sample_weights: object, n: int, name: str = "sample_weights"
) -> tuple[NDArray[np.float64], float]:
    """Validate non-negative sample weights with positive sum; return ``(w_norm, total_weight)``."""
    if sample_weights is None:
        return np.full(n, 1.0 / float(n), dtype=np.float64), float(n)
    w_arr = _to_f64_array(sample_weights, name)
    if w_arr.ndim != 1 or int(w_arr.shape[0]) != n:
        raise FeedbackError(
            f"{name} must be a 1-D array of length {n}, got shape {w_arr.shape}",
            code="fb.invalid",
        )
    if bool(np.any(w_arr < 0.0)):
        raise FeedbackError(f"{name} must be non-negative", code="fb.invalid")
    w_max = float(np.max(w_arr))
    if w_max == 0.0:
        raise FeedbackError(f"{name} must have strictly positive total weight", code="fb.invalid")
    _, e_w = math.frexp(w_max)
    with np.errstate(over="ignore", under="ignore"):
        w_u = np.ldexp(w_arr, -e_w)
        sum_u = float(math.fsum(w_u.tolist()))
        w_norm = w_u / sum_u
    total_w = _scale_scalar_pow2(sum_u, e_w, f"{name} sum")
    return _canon_array_f64(w_norm), total_w


def _compute_effective_rank_from_eigs(eigs: NDArray[np.float64]) -> float:
    """Roy-Vetterli (2007) spectral effective rank from non-negative covariance eigenvalues."""
    pos = eigs[eigs > 0.0]
    if pos.size == 0:
        return 0.0
    total = float(math.fsum(pos.tolist()))
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    probs = pos / total
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        entropy = float(-math.fsum((probs * np.log(probs)).tolist()))
    erank = math.exp(max(0.0, entropy))
    return _canonical_zero(min(float(eigs.size), max(1.0, erank)))


# ----------------------------------------- 6. Ledoit-Wolf (2004) Analytical Covariance Shrinkage


def _ledoit_wolf_core(
    x_u: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Compute scaled ``(S_u, Sigma_LW_u, alpha_star, mu_u)`` from unit-scaled centered ``x_u``."""
    n, p = int(x_u.shape[0]), int(x_u.shape[1])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s_u = (x_u.T @ x_u) / float(n)
        s_u = 0.5 * (s_u + s_u.T)
        mu_u = float(math.fsum((x_u * x_u).ravel().tolist())) / float(n * p)
        if mu_u <= 0.0:
            zeros = np.zeros((p, p), dtype=np.float64)
            return zeros, zeros.copy(), 1.0, 0.0

        diff_s = s_u.copy()
        diff_s[np.diag_indices(p)] -= mu_u
        d2_u = float(math.fsum((diff_s * diff_s).ravel().tolist())) / float(p)

        if d2_u <= 1e-30 * (mu_u * mu_u):
            sigma_u = np.zeros((p, p), dtype=np.float64)
            sigma_u[np.diag_indices(p)] = mu_u
            return s_u, sigma_u, 1.0, mu_u

        # Exact cancellation-free sum_i ||x_i x_i^T - S_u||_F^2:
        # 1. Direct chunked sum of squares when n * p^2 <= 1e7 (zero cancellation).
        # 2. Exact Gram non-negative pair decomposition when n <= 2048.
        # 3. Per-sample clamped quadratic form when both n > 2048 and p > 256.
        if p <= 256 and n * p * p <= 10_000_000:
            chunk = max(1, min(n, 2_000_000 // max(p * p, 1)))
            sum_sq_chunks: list[float] = []
            for start in range(0, n, chunk):
                xb = x_u[start : min(start + chunk, n)]
                outer_diff = xb[:, :, None] * xb[:, None, :] - s_u[None, :, :]
                sum_sq_chunks.append(float(np.sum(outer_diff * outer_diff)))
            b_num = float(math.fsum(sum_sq_chunks))
        elif n <= 2048:
            g_mat = x_u @ x_u.T
            g_diag = np.diag(g_mat)
            diag_diff_sq = 0.5 * ((g_diag[:, None] - g_diag[None, :]) ** 2)
            cauchy_gap = np.maximum(0.0, g_diag[:, None] * g_diag[None, :] - g_mat * g_mat)
            b_num = float(np.sum(diag_diff_sq + cauchy_gap)) / float(n)
        else:
            s_fro_sq = float(math.fsum((s_u * s_u).ravel().tolist()))
            chunk = max(1, min(n, 65536 // max(p, 1)))
            per_chunk: list[float] = []
            for start in range(0, n, chunk):
                xb = x_u[start : min(start + chunk, n)]
                norm2_sq = np.sum(xb * xb, axis=1)
                xsx = np.sum((xb @ s_u) * xb, axis=1)
                terms = np.maximum(0.0, norm2_sq * norm2_sq - 2.0 * xsx + s_fro_sq)
                per_chunk.append(float(np.sum(terms)))
            b_num = float(math.fsum(per_chunk))

        b2_bar = max(0.0, b_num) / float(n * n * p)
        alpha_star = min(1.0, max(0.0, b2_bar / d2_u))

        sigma_u = (1.0 - alpha_star) * s_u
        sigma_u[np.diag_indices(p)] += alpha_star * mu_u
        sigma_u = 0.5 * (sigma_u + sigma_u.T)
    return s_u, sigma_u, _canonical_zero(alpha_star), _canonical_zero(mu_u)


def _within_class_pivot_scale(
    mat: NDArray[np.float64],
    y_idx: NDArray[np.int64],
    c_num: int,
) -> tuple[NDArray[np.float64], int, bool]:
    """Compute per-class, per-column pivot-centered within-class residuals scaled onto
    one uniform power-of-2 exponent so class-collinear columns never suppress active ones.
    """
    n, d = int(mat.shape[0]), int(mat.shape[1])
    class_masks = [y_idx == c_i for c_i in range(c_num)]
    blocks: list[tuple[NDArray[np.bool_], int, NDArray[np.float64], int]] = []
    max_exp: int | None = None

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(d):
            col_all = mat[:, j]
            for mask_c in class_masks:
                col_c = col_all[mask_c]
                n_c = int(col_c.size)
                if n_c <= 1:
                    continue
                c_max = float(np.max(np.abs(col_c)))
                if c_max == 0.0:
                    continue
                _, e_c = math.frexp(c_max)
                col_s = np.ldexp(col_c, -e_c)
                delta = col_s - col_s[0]
                d_max = float(np.max(np.abs(delta)))
                col_s_max = float(np.max(np.abs(col_s)))
                if d_max <= 16.0 * _F64_EPS * max(1.0, col_s_max):
                    continue
                m0 = float(math.fsum(delta.tolist())) / float(n_c)
                r0 = delta - m0
                m1 = float(math.fsum(r0.tolist())) / float(n_c)
                res_s = r0 - m1
                r_max = float(np.max(np.abs(res_s)))
                if r_max == 0.0:
                    continue
                _, e_r = math.frexp(r_max)
                blk_exp = e_c + e_r
                blocks.append((mask_c, j, np.ldexp(res_s, -e_r), blk_exp))
                if max_exp is None or blk_exp > max_exp:
                    max_exp = blk_exp

    if max_exp is None:
        return np.zeros((n, d), dtype=np.float64), 0, True

    mat_w_u = np.zeros((n, d), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        for mask_c, j, unit_vec, blk_exp in blocks:
            shift = blk_exp - max_exp
            if shift >= -1074:
                mat_w_u[mask_c, j] = np.ldexp(unit_vec, shift)
    return _canon_array_f64(mat_w_u), max_exp, False


def _within_class_ledoit_wolf_shrinkage(
    x_arr: NDArray[np.float64],
    y_idx: NDArray[np.int64],
    c_num: int,
) -> float:
    """Return exact Ledoit-Wolf shrinkage in ``[0, 1]`` from per-class, per-column
    pivot-centered within-class residuals scaled onto one uniform power-of-2 exponent.
    """
    d_u, _, is_zero = _within_class_pivot_scale(x_arr, y_idx, c_num)
    if is_zero:
        return 1.0
    _, _, alpha_star, _ = _ledoit_wolf_core(d_u)
    return alpha_star


@dataclass(frozen=True)
class LedoitWolfResult:
    """Exact Ledoit-Wolf (2004) analytical linear covariance shrinkage result."""

    covariance: NDArray[np.float64]
    shrinkage: float
    target_scale: float
    sample_condition_number: float | None
    shrunk_condition_number: float | None
    condition_contraction_ratio: float | None
    rank_wall_hit: bool
    aspect_ratio_gamma: float
    marchenko_pastur_cond_floor: float | None
    marchenko_pastur_lower_floor: float | None
    min_eigenvalue: float
    max_eigenvalue: float
    effective_rank: float
    n_samples: int
    n_features: int
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "aspect_ratio_gamma": self.aspect_ratio_gamma,
            "condition_contraction_ratio": self.condition_contraction_ratio,
            "covariance": self.covariance.tolist(),
            "digest": self.digest,
            "effective_rank": self.effective_rank,
            "marchenko_pastur_cond_floor": self.marchenko_pastur_cond_floor,
            "marchenko_pastur_lower_floor": self.marchenko_pastur_lower_floor,
            "max_eigenvalue": self.max_eigenvalue,
            "min_eigenvalue": self.min_eigenvalue,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "rank_wall_hit": self.rank_wall_hit,
            "sample_condition_number": self.sample_condition_number,
            "shrinkage": self.shrinkage,
            "shrunk_condition_number": self.shrunk_condition_number,
            "target_scale": self.target_scale,
        }


def ledoit_wolf_covariance(X: Any, *, centered: bool = False) -> LedoitWolfResult:
    """Exact Ledoit-Wolf (2004) optimal linear shrinkage covariance estimator toward ``mu * I_p``.

    Computes ``Sigma_LW = (1 - alpha*) S + alpha* mu I_p`` in exact power-of-2 scaled coordinates
    with pivot-shifted centering (when ``not centered``) so non-dyadic constants, 1-ULP
    near-constants, and extreme magnitudes never emit warnings or suffer cancellation.
    """
    _check_bool(centered, "centered")
    x_arr = _as_2d_matrix(X, "X")
    n, p = int(x_arr.shape[0]), int(x_arr.shape[1])
    if n < 2:
        raise FeedbackError(f"X must have at least 2 samples, got {n}", code="fb.invalid")

    gamma = _canonical_zero(float(p) / float(n))
    mp_cond_floor: float | None = None
    mp_lower_floor: float | None = None
    if gamma < 1.0:
        sg = math.sqrt(gamma)
        denom = 1.0 - sg
        if denom > 0.0:
            mp_cond_floor = _canonical_zero(((1.0 + sg) ** 2) / (denom * denom))
            mp_lower_floor = _canonical_zero(1.0 / (denom * denom))

    x_u, scale_exp, is_zero = _pivot_center_and_scale(x_arr, centered=centered)
    if is_zero:
        cov_zero = np.zeros((p, p), dtype=np.float64)
        payload_z: dict[str, Any] = {
            "aspect_ratio_gamma": gamma,
            "condition_contraction_ratio": None,
            "covariance": cov_zero.tolist(),
            "effective_rank": 0.0,
            "marchenko_pastur_cond_floor": mp_cond_floor,
            "marchenko_pastur_lower_floor": mp_lower_floor,
            "max_eigenvalue": 0.0,
            "min_eigenvalue": 0.0,
            "n_features": p,
            "n_samples": n,
            "rank_wall_hit": True,
            "sample_condition_number": None,
            "shrinkage": 1.0,
            "shrunk_condition_number": None,
            "target_scale": 0.0,
        }
        return LedoitWolfResult(
            covariance=cov_zero,
            shrinkage=1.0,
            target_scale=0.0,
            sample_condition_number=None,
            shrunk_condition_number=None,
            condition_contraction_ratio=None,
            rank_wall_hit=True,
            aspect_ratio_gamma=gamma,
            marchenko_pastur_cond_floor=mp_cond_floor,
            marchenko_pastur_lower_floor=mp_lower_floor,
            min_eigenvalue=0.0,
            max_eigenvalue=0.0,
            effective_rank=0.0,
            n_samples=n,
            n_features=p,
            digest=canonical_digest(payload_z),
        )

    s_u, sigma_u, alpha_star, mu_u = _ledoit_wolf_core(x_u)
    eigs_s = np.maximum(np.linalg.eigvalsh(s_u), 0.0)
    e_s_min = float(eigs_s[0])
    e_s_max = float(eigs_s[-1])
    rank_tol = max(n, p) * _F64_EPS * e_s_max
    rank_wall_hit = (n <= p) or (e_s_max == 0.0) or (e_s_min <= rank_tol)

    eigs_lw_u = np.maximum((1.0 - alpha_star) * eigs_s + alpha_star * mu_u, 0.0)
    e_lw_min_u = float(eigs_lw_u[0])
    e_lw_max_u = float(eigs_lw_u[-1])

    cov_orig = _scale_array_pow2(sigma_u, 2 * scale_exp, "ledoit_wolf_covariance covariance")
    mu_orig = _scale_scalar_pow2(mu_u, 2 * scale_exp, "ledoit_wolf_covariance target_scale")
    min_eig_orig = _scale_scalar_pow2(
        e_lw_min_u, 2 * scale_exp, "ledoit_wolf_covariance min_eigenvalue"
    )
    max_eig_orig = _scale_scalar_pow2(
        e_lw_max_u, 2 * scale_exp, "ledoit_wolf_covariance max_eigenvalue"
    )

    sample_cond: float | None = None
    if not rank_wall_hit and e_s_min > 0.0:
        cond_s = e_s_max / e_s_min
        if math.isfinite(cond_s):
            sample_cond = _canonical_zero(max(1.0, cond_s))

    shrunk_cond: float | None = None
    if mu_u > 0.0 and e_lw_min_u > max(n, p) * _F64_EPS * e_lw_max_u:
        cond_lw = e_lw_max_u / e_lw_min_u
        if math.isfinite(cond_lw):
            shrunk_cond = _canonical_zero(max(1.0, cond_lw))

    contraction_ratio: float | None = None
    if sample_cond is not None and shrunk_cond is not None and sample_cond > 0.0:
        contraction_ratio = _canonical_zero(min(1.0, max(0.0, shrunk_cond / sample_cond)))

    eff_rank = _compute_effective_rank_from_eigs(eigs_lw_u) if mu_u > 0.0 else 0.0

    payload: dict[str, Any] = {
        "aspect_ratio_gamma": gamma,
        "condition_contraction_ratio": contraction_ratio,
        "covariance": cov_orig.tolist(),
        "effective_rank": eff_rank,
        "marchenko_pastur_cond_floor": mp_cond_floor,
        "marchenko_pastur_lower_floor": mp_lower_floor,
        "max_eigenvalue": max_eig_orig,
        "min_eigenvalue": min_eig_orig,
        "n_features": p,
        "n_samples": n,
        "rank_wall_hit": rank_wall_hit,
        "sample_condition_number": sample_cond,
        "shrinkage": alpha_star,
        "shrunk_condition_number": shrunk_cond,
        "target_scale": mu_orig,
    }
    return LedoitWolfResult(
        covariance=cov_orig,
        shrinkage=alpha_star,
        target_scale=mu_orig,
        sample_condition_number=sample_cond,
        shrunk_condition_number=shrunk_cond,
        condition_contraction_ratio=contraction_ratio,
        rank_wall_hit=rank_wall_hit,
        aspect_ratio_gamma=gamma,
        marchenko_pastur_cond_floor=mp_cond_floor,
        marchenko_pastur_lower_floor=mp_lower_floor,
        min_eigenvalue=min_eig_orig,
        max_eigenvalue=max_eig_orig,
        effective_rank=eff_rank,
        n_samples=n,
        n_features=p,
        digest=canonical_digest(payload),
    )


# ----------------------------------------- 7. Empirical-Bayes James-Stein Shrinkage


@dataclass(frozen=True)
class JamesSteinResult:
    """Empirical-Bayes positive-part James-Stein shrinkage and hierarchical pooling result."""

    shrunk_estimates: NDArray[np.float64]
    prior_mean_used: NDArray[np.float64]
    shrinkage_factor: float
    positive_part_clipped: bool
    dominance_applicable: bool
    mle_risk: float
    sure_risk: float
    risk_reduction_fraction: float
    optimal_smoothing_m: float | None
    hierarchical_estimates: NDArray[np.float64] | None
    hierarchical_posterior_variances: NDArray[np.float64] | None
    dimension: int
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "dimension": self.dimension,
            "dominance_applicable": self.dominance_applicable,
            "hierarchical_estimates": (
                None
                if self.hierarchical_estimates is None
                else self.hierarchical_estimates.tolist()
            ),
            "hierarchical_posterior_variances": (
                None
                if self.hierarchical_posterior_variances is None
                else self.hierarchical_posterior_variances.tolist()
            ),
            "mle_risk": self.mle_risk,
            "optimal_smoothing_m": self.optimal_smoothing_m,
            "positive_part_clipped": self.positive_part_clipped,
            "prior_mean_used": self.prior_mean_used.tolist(),
            "risk_reduction_fraction": self.risk_reduction_fraction,
            "shrinkage_factor": self.shrinkage_factor,
            "shrunk_estimates": self.shrunk_estimates.tolist(),
            "sure_risk": self.sure_risk,
        }


def _scale_safe_affine_comb(
    mu0: NDArray[np.float64],
    est: NDArray[np.float64],
    weight: float | NDArray[np.float64],
    context: str,
) -> NDArray[np.float64]:
    """Compute ``mu0 + weight * (est - mu0)`` per coordinate in power-of-2 scaled space,
    avoiding spurious intermediate overflow near ``+/-DBL_MAX`` and cross-coordinate underflow.
    """
    d = int(mu0.size)
    w_vec = np.full(d, float(weight), dtype=np.float64) if isinstance(weight, float) else weight
    out = np.empty(d, dtype=np.float64)
    for j in range(d):
        mj = float(mu0[j])
        ej_val = float(est[j])
        wj = float(w_vec[j])
        if wj == 0.0:
            out[j] = _canonical_zero(mj)
            continue
        if wj == 1.0:
            out[j] = _canonical_zero(ej_val)
            continue
        mag = max(abs(mj), abs(ej_val))
        if mag == 0.0:
            out[j] = 0.0
            continue
        _, exp_j = math.frexp(mag)
        m_u = math.ldexp(mj, -exp_j)
        e_u = math.ldexp(ej_val, -exp_j)
        comb_u = m_u + wj * (e_u - m_u)
        out[j] = _scale_scalar_pow2(comb_u, exp_j, context)
    return _canon_array_f64(out)


def james_stein_shrink(
    estimates: Any,
    *,
    variance: float | Sequence[float] | NDArray[np.floating[Any]] | torch.Tensor,
    prior_mean: float | Sequence[float] | NDArray[np.floating[Any]] | torch.Tensor | None = None,
    positive_part: bool = True,
    group_counts: Sequence[float] | NDArray[np.floating[Any]] | torch.Tensor | None = None,
    between_group_variance: float | None = None,
) -> JamesSteinResult:
    """Exact empirical-Bayes positive-part James-Stein estimator with optional hierarchical
    empirical-Bayes target-encoding smoothing.

    Handles both homoscedastic scalar variance and heteroscedastic per-coordinate variances
    via exact whitening, Lindley grand-mean centering when ``prior_mean is None`` (``df = d - 3``
    for ``d >= 4``), and Stein (1981) exact unbiased risk estimation (SURE).
    """
    _check_bool(positive_part, "positive_part")
    est = _to_f64_array(estimates, "estimates")
    if est.ndim != 1 or int(est.shape[0]) < 1:
        raise FeedbackError(
            f"estimates must be a 1-D non-empty vector, got shape {est.shape}",
            code="fb.invalid",
        )
    d = int(est.shape[0])

    var_is_scalar = False
    if isinstance(variance, bool | np.bool_):
        raise FeedbackError("variance must not be bool", code="fb.invalid")
    if isinstance(variance, int | float | np.integer | np.floating):
        v_s = _check_pos_float(variance, "variance")
        var_vec = np.full(d, v_s, dtype=np.float64)
        var_is_scalar = True
    else:
        var_vec = _to_f64_array(variance, "variance")
        if var_vec.ndim != 1 or int(var_vec.shape[0]) != d:
            raise FeedbackError(
                f"variance must be a positive scalar or 1-D vector of length {d}, "
                f"got shape {var_vec.shape}",
                code="fb.invalid",
            )
        if bool(np.any(var_vec <= 0.0)):
            raise FeedbackError("variance entries must be strictly > 0", code="fb.invalid")

    if (group_counts is None) != (between_group_variance is None):
        raise FeedbackError(
            "group_counts and between_group_variance must be provided together",
            code="fb.invalid",
        )

    counts_vec: NDArray[np.float64] | None = None
    tau2: float | None = None
    if group_counts is not None and between_group_variance is not None:
        counts_vec = _to_f64_array(group_counts, "group_counts")
        if counts_vec.ndim != 1 or int(counts_vec.shape[0]) != d:
            raise FeedbackError(
                f"group_counts must be a 1-D vector of length {d}, got shape {counts_vec.shape}",
                code="fb.invalid",
            )
        if bool(np.any(counts_vec <= 0.0)):
            raise FeedbackError("group_counts entries must be strictly > 0", code="fb.invalid")
        tau2 = _check_nonneg_float(between_group_variance, "between_group_variance")

    # Determine prior mean vector and degrees of freedom
    if prior_mean is not None:
        if isinstance(prior_mean, bool | np.bool_):
            raise FeedbackError("prior_mean must not be bool", code="fb.invalid")
        if isinstance(prior_mean, int | float | np.integer | np.floating):
            pm_s = _check_finite_float(prior_mean, "prior_mean")
            mu0 = np.full(d, pm_s, dtype=np.float64)
        else:
            mu0 = _to_f64_array(prior_mean, "prior_mean")
            if mu0.ndim != 1 or int(mu0.shape[0]) != d:
                raise FeedbackError(
                    f"prior_mean must be a scalar or 1-D vector of length {d}, "
                    f"got shape {mu0.shape}",
                    code="fb.invalid",
                )
        df = d - 2
        m_sub = d
        dominance_applicable = d >= 3

        # Per-coordinate scale-safe difference est - mu0 so tiny coordinates never
        # underflow alongside extreme-magnitude coordinates.
        diff_u = np.zeros(d, dtype=np.float64)
        diff_exps = np.zeros(d, dtype=np.int64)
        for j in range(d):
            ej_val = float(est[j])
            mj_val = float(mu0[j])
            mag_j = max(abs(ej_val), abs(mj_val))
            if mag_j == 0.0:
                continue
            _, exp_j = math.frexp(mag_j)
            diff_u[j] = math.ldexp(ej_val, -exp_j) - math.ldexp(mj_val, -exp_j)
            diff_exps[j] = exp_j
    else:
        # Lindley (1962) empirical grand mean (precision-weighted in heteroscedastic case)
        # Pivot on the highest-precision coordinate (with canonical tie-break for full
        # permutation invariance) and accumulate per-coordinate power-of-2 scaled offsets so
        # huge low-precision coordinates never drown O(1) high-precision coordinates.
        est_max = float(np.max(np.abs(est)))
        diff_u = np.zeros(d, dtype=np.float64)
        diff_exps = np.zeros(d, dtype=np.int64)
        if est_max == 0.0:
            mu0 = np.zeros(d, dtype=np.float64)
        else:
            min_v = float(np.min(var_vec))
            with np.errstate(under="ignore"):
                prec_w = min_v / var_vec
            max_prec_idx = np.flatnonzero(var_vec == min_v)
            if max_prec_idx.size == 1:
                idx_p = int(max_prec_idx[0])
            else:
                sub_e = est[max_prec_idx]
                abs_sub_e = np.abs(sub_e)
                min_abs_e = float(np.min(abs_sub_e))
                cand_mask = abs_sub_e == min_abs_e
                cand_idx = max_prec_idx[cand_mask]
                idx_p = int(cand_idx[int(np.argmin(est[cand_idx]))])
            piv = float(est[idx_p])

            _, e_est_max = math.frexp(est_max)
            with np.errstate(over="ignore", under="ignore"):
                est_s_all = np.ldexp(est, -e_est_max)
                d_all_max = float(np.max(np.abs(est_s_all - float(est_s_all[idx_p]))))
                est_s_max = float(np.max(np.abs(est_s_all)))
            if d_all_max <= 16.0 * _F64_EPS * max(1.0, est_s_max):
                mu0 = np.full(d, _canonical_zero(piv), dtype=np.float64)
            else:
                prec_sum = float(math.fsum(prec_w.tolist()))
                mv_m, mv_e = math.frexp(min_v)
                terms: list[tuple[float, int]] = []
                for j in range(d):
                    ej_val = float(est[j])
                    if ej_val == piv:
                        continue
                    mag_j = max(abs(ej_val), abs(piv))
                    _, exp_j = math.frexp(mag_j)
                    d_u = math.ldexp(ej_val, -exp_j) - math.ldexp(piv, -exp_j)
                    if d_u == 0.0:
                        continue
                    vj_m, vj_e = math.frexp(float(var_vec[j]))
                    tm = (mv_m / vj_m) * d_u
                    te = mv_e - vj_e + exp_j
                    tm_m, tm_de = math.frexp(tm)
                    terms.append((tm_m, te + tm_de))
                if terms:
                    max_te = max(te for _, te in terms)
                    offset_u = (
                        float(
                            math.fsum(
                                math.ldexp(tm_m, te - max_te)
                                for tm_m, te in terms
                                if te - max_te >= -1074
                            )
                        )
                        / prec_sum
                    )
                else:
                    max_te = 0
                    offset_u = 0.0

                if offset_u == 0.0:
                    mu_val = _canonical_zero(piv)
                elif piv == 0.0:
                    mu_val = _scale_scalar_pow2(offset_u, max_te, "james_stein_shrink mean")
                else:
                    pm, pe = math.frexp(piv)
                    om, ode = math.frexp(offset_u)
                    oe = max_te + ode
                    ce = max(pe, oe)
                    p_sh = math.ldexp(pm, pe - ce) if (pe - ce) >= -1074 else 0.0
                    o_sh = math.ldexp(om, oe - ce) if (oe - ce) >= -1074 else 0.0
                    mu_val = _scale_scalar_pow2(p_sh + o_sh, ce, "james_stein_shrink mean")

                mu0 = np.full(d, mu_val, dtype=np.float64)
                for j in range(d):
                    ej_val = float(est[j])
                    mag_j = max(abs(ej_val), abs(mu_val))
                    if mag_j == 0.0:
                        continue
                    _, exp_j = math.frexp(mag_j)
                    diff_u[j] = math.ldexp(ej_val, -exp_j) - math.ldexp(mu_val, -exp_j)
                    diff_exps[j] = exp_j
        df = d - 3
        m_sub = d - 1
        dominance_applicable = d >= 4

    # Scale-safe log(S) = log(sum_j (est_j - mu0_j)^2 / var_j)
    nz_mask = diff_u != 0.0
    has_nonzero_diff = bool(np.any(nz_mask))
    log_s = -math.inf
    if has_nonzero_diff:
        log_terms = 2.0 * (
            np.log(np.abs(diff_u[nz_mask])) + diff_exps[nz_mask].astype(np.float64) * math.log(2.0)
        ) - np.log(var_vec[nz_mask])
        max_lt = float(np.max(log_terms))
        with np.errstate(under="ignore"):
            sum_exp = float(math.fsum(np.exp(log_terms - max_lt).tolist()))
        log_s = max_lt + math.log(sum_exp)

    mle_risk = float(d)
    positive_part_clipped = False
    if not dominance_applicable:
        c_factor = 1.0
        sure_risk = mle_risk
        risk_red = 0.0
        shrunk = est.copy()
    elif not has_nonzero_diff:
        if positive_part:
            c_factor = 0.0
            positive_part_clipped = True
            sure_risk = float(d - 2 * m_sub)
            risk_red = 1.0
        else:
            c_factor = 1.0
            sure_risk = mle_risk
            risk_red = 0.0
        shrunk = mu0.copy()
    else:
        log_df = math.log(float(df))
        log_ratio = log_df - log_s
        if log_ratio > 709.0:
            if positive_part:
                c_factor = 0.0
                positive_part_clipped = True
            else:
                raise FeedbackError(
                    "james_stein_shrink shrinkage factor overflowed float64",
                    code="fb.overflow",
                )
        else:
            ratio = 0.0 if log_ratio < -745.0 else math.exp(log_ratio)
            c_raw = 1.0 - ratio
            if positive_part and c_raw < 0.0:
                c_factor = 0.0
                positive_part_clipped = True
            else:
                c_factor = c_raw

        if positive_part_clipped:
            s_val = 0.0 if log_s < -745.0 else math.exp(log_s)
            sure_risk = float(d) + s_val - float(2 * m_sub)
            shrunk = mu0.copy()
        else:
            log_red_num = 2.0 * log_df - log_s
            if log_red_num > _LOG_MAX_F64:
                raise FeedbackError(
                    "james_stein_shrink SURE overflowed float64",
                    code="fb.overflow",
                )
            red_num = 0.0 if log_red_num < -745.0 else math.exp(log_red_num)
            sure_risk = float(d) - red_num
            if c_factor == 1.0:
                shrunk = est.copy()
            elif c_factor == 0.0:
                shrunk = mu0.copy()
            else:
                shrunk = _scale_safe_affine_comb(
                    mu0, est, c_factor, "james_stein_shrink shrunk_estimates"
                )

        if not math.isfinite(sure_risk):
            raise FeedbackError("james_stein_shrink SURE overflowed float64", code="fb.overflow")
        raw_red = (mle_risk - sure_risk) / mle_risk
        risk_red = max(0.0, min(1.0, raw_red))

    # Optional hierarchical precision pooling / empirical-Bayes target-encoding smoothing
    opt_m: float | None = None
    hier_est: NDArray[np.float64] | None = None
    hier_var: NDArray[np.float64] | None = None
    if counts_vec is not None and tau2 is not None:
        if tau2 == 0.0:
            opt_m = None
            hier_est = mu0.copy()
            hier_var = np.zeros(d, dtype=np.float64)
        else:
            log_tau2 = math.log(tau2)
            log_v = np.log(var_vec)
            if var_is_scalar:
                log_var_sum = float(log_v[0])
            else:
                max_lv = float(np.max(log_v))
                with np.errstate(under="ignore"):
                    mean_exp_v = float(math.fsum(np.exp(log_v - max_lv).tolist())) / float(d)
                log_var_sum = max_lv + math.log(mean_exp_v)
            log_m_sum = log_var_sum - log_tau2
            if log_m_sum <= _LOG_MAX_F64:
                opt_m = _canonical_zero(0.0 if log_m_sum < -745.0 else math.exp(log_m_sum))
            else:
                opt_m = None

            log_n = np.log(counts_vec)
            # alpha_j = sigmoid(log(n_j) + log(tau2) - log(sigma_j^2)) in [0, 1]
            alpha_eb = _sigmoid_f64((log_n + log_tau2) - log_v)
            if not has_nonzero_diff:
                hier_est = _canon_array_f64(mu0.copy())
            else:
                hier_est = _scale_safe_affine_comb(
                    mu0, est, alpha_eb, "james_stein_shrink hierarchical_estimates"
                )

            # Posterior variance: (sigma_j^2 * tau2) / (n_j * tau2 + sigma_j^2)
            log_denom_eb = np.logaddexp(log_n + log_tau2, log_v)
            log_pv = log_v + log_tau2 - log_denom_eb
            hier_var_arr = np.empty(d, dtype=np.float64)
            for j in range(d):
                lpv = float(log_pv[j])
                if lpv > _LOG_MAX_F64:
                    raise FeedbackError(
                        "james_stein_shrink posterior variance overflowed float64",
                        code="fb.overflow",
                    )
                hier_var_arr[j] = 0.0 if lpv < -745.0 else _canonical_zero(math.exp(lpv))
            hier_var = _canon_array_f64(hier_var_arr)

    shrunk = _canon_array_f64(shrunk)
    mu0 = _canon_array_f64(mu0)
    c_out = _canonical_zero(c_factor)
    sure_out = _canonical_zero(sure_risk)
    red_out = _canonical_zero(risk_red)

    payload: dict[str, Any] = {
        "dimension": d,
        "dominance_applicable": dominance_applicable,
        "hierarchical_estimates": None if hier_est is None else hier_est.tolist(),
        "hierarchical_posterior_variances": None if hier_var is None else hier_var.tolist(),
        "mle_risk": mle_risk,
        "optimal_smoothing_m": opt_m,
        "positive_part_clipped": positive_part_clipped,
        "prior_mean_used": mu0.tolist(),
        "risk_reduction_fraction": red_out,
        "shrinkage_factor": c_out,
        "shrunk_estimates": shrunk.tolist(),
        "sure_risk": sure_out,
    }
    return JamesSteinResult(
        shrunk_estimates=shrunk,
        prior_mean_used=mu0,
        shrinkage_factor=c_out,
        positive_part_clipped=positive_part_clipped,
        dominance_applicable=dominance_applicable,
        mle_risk=mle_risk,
        sure_risk=sure_out,
        risk_reduction_fraction=red_out,
        optimal_smoothing_m=opt_m,
        hierarchical_estimates=hier_est,
        hierarchical_posterior_variances=hier_var,
        dimension=d,
        digest=canonical_digest(payload),
    )


# ----------------------------------------- 8. Single-Cholesky Prior-Anchored Böhning MAP MM-IRLS


def _compute_balanced_col_exps(
    x_work: NDArray[np.float64],
    w_norm: NDArray[np.float64],
    lam: float,
    nuis_weight: float,
    s_nuis: NDArray[np.float64] | None,
) -> NDArray[np.int64]:
    """Choose exact power-of-2 column scaling exponents balancing feature RMS and regularization."""
    p = int(x_work.shape[1])
    log2 = math.log(2.0)
    log_lam_half = 0.5 * math.log(lam) if lam > 0.0 else -math.inf
    log_nw = math.log(nuis_weight) if nuis_weight > 0.0 else -math.inf
    col_exps = np.zeros(p, dtype=np.int64)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(p):
            col = x_work[:, j]
            c_max = float(np.max(np.abs(col)))
            if c_max == 0.0:
                log_rms = -math.inf
            else:
                _, e_c = math.frexp(c_max)
                col_u = np.ldexp(col, -e_c)
                ms_u = float(math.fsum((w_norm * (col_u * col_u)).tolist()))
                log_rms = 0.5 * math.log(ms_u) + float(e_c) * log2 if ms_u > 0.0 else -math.inf

            log_nuis_half = -math.inf
            if s_nuis is not None and nuis_weight > 0.0:
                diag_j = float(s_nuis[j, j])
                if diag_j > 0.0:
                    log_nuis_half = 0.5 * (log_nw + math.log(diag_j))

            max_log = max(log_rms, log_lam_half, log_nuis_half)
            if math.isfinite(max_log):
                col_exps[j] = math.ceil(max_log / log2)
    return col_exps


def _scale_nuisance_matrix_balanced(
    s_nuis: NDArray[np.float64] | None,
    nuis_weight: float,
    col_exps: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute ``nuis_weight * D^{-1} s_nuis D^{-1}`` with ``D = diag(2**col_exps)``."""
    p = int(col_exps.size)
    if s_nuis is None or nuis_weight == 0.0:
        return np.zeros((p, p), dtype=np.float64)
    s_max = float(np.max(np.abs(s_nuis)))
    if s_max == 0.0:
        return np.zeros((p, p), dtype=np.float64)
    _, e_s = math.frexp(s_max)
    g_m, e_g = math.frexp(nuis_weight)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s_u = np.ldexp(s_nuis, -e_s)
        shifts = (e_g + e_s) - col_exps[:, None] - col_exps[None, :]
        valid = shifts >= -1074
        out = np.where(valid, g_m * np.ldexp(s_u, np.where(valid, shifts, 0)), 0.0)
        out = 0.5 * (out + out.T)
    if not bool(np.all(np.isfinite(out))):
        raise FeedbackError("scaled nuisance covariance overflowed float64", code="fb.overflow")
    return _canon_array_f64(out)


def _logsumexp_to_nonneg_float(log_terms: list[float], context: str) -> float:
    """Exponentiate ``log(sum(exp(log_terms)))`` safely with overflow detection."""
    if not log_terms:
        return 0.0
    max_lt = max(log_terms)
    with np.errstate(under="ignore"):
        sum_exp = float(
            math.fsum(math.exp(lt - max_lt) for lt in log_terms if lt - max_lt >= -745.0)
        )
    if sum_exp <= 0.0:
        return 0.0
    total_log = max_lt + math.log(sum_exp)
    if total_log > _LOG_MAX_F64:
        raise FeedbackError(f"{context} overflowed float64", code="fb.overflow")
    if total_log < -745.0:
        return 0.0
    return _canonical_zero(math.exp(total_log))


def _compute_nuisance_quad_half(
    weights_2d: NDArray[np.float64],
    s_nuis: NDArray[np.float64] | None,
    *,
    mult: float = 1.0,
) -> float:
    """Compute ``0.5 * mult * tr(W^T Sigma_nuis W)`` safely without intermediate overflow."""
    if s_nuis is None or mult == 0.0:
        return 0.0
    w_max = float(np.max(np.abs(weights_2d)))
    s_max = float(np.max(np.abs(s_nuis)))
    if w_max == 0.0 or s_max == 0.0:
        return 0.0
    diag_s = np.diag(s_nuis)
    if bool(np.array_equal(s_nuis, np.diag(diag_s))):
        log_pref = math.log(0.5 * mult)
        log_terms: list[float] = []
        for j in range(int(weights_2d.shape[0])):
            s_jj = float(diag_s[j])
            if s_jj <= 0.0:
                continue
            row = weights_2d[j]
            r_max = float(np.max(np.abs(row)))
            if r_max == 0.0:
                continue
            _, e_r = math.frexp(r_max)
            with np.errstate(over="ignore", under="ignore"):
                r_u = np.ldexp(row, -e_r)
                r_sq_u = float(math.fsum((r_u * r_u).tolist()))
            if r_sq_u <= 0.0:
                continue
            log_terms.append(
                log_pref + math.log(s_jj) + math.log(r_sq_u) + float(2 * e_r) * math.log(2.0)
            )
        return _logsumexp_to_nonneg_float(log_terms, "nuisance_penalty_value")
    _, e_w = math.frexp(w_max)
    _, e_s = math.frexp(s_max)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        w_u = np.ldexp(weights_2d, -e_w)
        s_u = np.ldexp(s_nuis, -e_s)
        quad_u = 0.5 * float(math.fsum((w_u * (s_u @ w_u)).ravel().tolist()))
    quad_u = max(0.0, quad_u)
    if quad_u == 0.0:
        return 0.0
    log_val = math.log(quad_u) + math.log(mult) + float(2 * e_w + e_s) * math.log(2.0)
    if log_val > _LOG_MAX_F64:
        raise FeedbackError("nuisance_penalty_value overflowed float64", code="fb.overflow")
    if log_val < -745.0:
        return 0.0
    return _canonical_zero(math.exp(log_val))


def _project_row_zero_sum(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project each row of a 2-D matrix onto the row-zero-sum subspace safely."""
    if mat.size == 0:
        return mat.copy()
    max_abs = float(np.max(np.abs(mat)))
    if not math.isfinite(max_abs):
        return np.full_like(mat, math.nan)
    if max_abs == 0.0:
        return np.zeros_like(mat)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if max_abs <= _MEAN_DOWNSCALE_THRESHOLD:
            r0 = mat - np.mean(mat, axis=1, keepdims=True)
            out = r0 - np.mean(r0, axis=1, keepdims=True)
        else:
            p_r, k_c = int(mat.shape[0]), int(mat.shape[1])
            out = np.empty((p_r, k_c), dtype=np.float64)
            inv_k = 1.0 / float(k_c)
            for j in range(p_r):
                row = mat[j]
                r_max = float(np.max(np.abs(row)))
                if r_max == 0.0:
                    out[j] = 0.0
                    continue
                _, e_r = math.frexp(r_max)
                row_s = np.ldexp(row, -e_r)
                m0 = float(math.fsum(row_s.tolist())) * inv_k
                r0_j = row_s - m0
                m1 = float(math.fsum(r0_j.tolist())) * inv_k
                out[j] = np.ldexp(r0_j - m1, e_r)
    return out


def _center_1d_zero_sum(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Subtract the exact mean from a 1-D vector without float64 fsum overflow/ValueError."""
    if vec.size == 0:
        return vec.copy()
    max_abs = float(np.max(np.abs(vec)))
    if not math.isfinite(max_abs):
        return np.full_like(vec, math.nan)
    if max_abs == 0.0:
        return np.zeros_like(vec)
    inv_k = 1.0 / float(vec.size)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if max_abs <= _MEAN_DOWNSCALE_THRESHOLD:
            m0 = float(math.fsum(vec.tolist())) * inv_k
            r0 = vec - m0
            m1 = float(math.fsum(r0.tolist())) * inv_k
            return r0 - m1
        _, e_v = math.frexp(max_abs)
        vec_s = np.ldexp(vec, -e_v)
        m0 = float(math.fsum(vec_s.tolist())) * inv_k
        r0 = vec_s - m0
        m1 = float(math.fsum(r0.tolist())) * inv_k
        return np.ldexp(r0 - m1, e_v)


def _safe_fsum_array(arr: NDArray[np.float64]) -> float:
    """Compute ``math.fsum`` over an array, returning ``nan`` on non-finite or overflow."""
    if arr.size == 0:
        return 0.0
    if not bool(np.all(np.isfinite(arr))):
        return math.nan
    try:
        return float(math.fsum(arr.ravel().tolist()))
    except (OverflowError, ValueError):
        return math.nan


def _decompose_multiclass_prior(
    theta0: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthogonally decompose ``theta0 = theta0_tilde + c0[:, None]`` with row-zero-sum."""
    p_r, k_c = int(theta0.shape[0]), int(theta0.shape[1])
    c0 = np.zeros(p_r, dtype=np.float64)
    theta0_tilde = np.zeros((p_r, k_c), dtype=np.float64)
    inv_k = 1.0 / float(k_c)
    for j in range(p_r):
        row = theta0[j]
        r_max = float(np.max(np.abs(row)))
        if r_max == 0.0:
            continue
        if bool(np.all(row == row[0])):
            c0[j] = _canonical_zero(float(row[0]))
            continue
        _, e_r = math.frexp(r_max)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            row_s = np.ldexp(row, -e_r)
        piv = float(row_s[0])
        delta = row_s - piv
        m0 = float(math.fsum(delta.tolist())) * inv_k
        r0 = delta - m0
        m1 = float(math.fsum(r0.tolist())) * inv_k
        r1 = r0 - m1
        c0[j] = _scale_scalar_pow2(piv + m0 + m1, e_r, "prior_anchored_map_fit prior row mean")
        theta0_tilde[j] = _scale_array_pow2(
            r1, e_r, "prior_anchored_map_fit prior zero-sum projection"
        )
    return _canon_array_f64(c0), _canon_array_f64(theta0_tilde)


def _solve_multiclass_mean_block(
    c0: NDArray[np.float64],
    k_cls: int,
    lam_f: float,
    gamma_f: float,
    s_nuis: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Solve ``(lam_f I + gamma_f S) c* = lam_f c0`` in closed form without Cholesky.

    Returns ``(c_star, c_diff, mean_pen_l2, mean_pen_nuis)`` where ``c_diff = c_star - c0``.
    """
    p_r = int(c0.size)
    if lam_f == 0.0 or not bool(np.any(c0 != 0.0)):
        return np.zeros(p_r, dtype=np.float64), _canon_array_f64(-c0), 0.0, 0.0
    if gamma_f == 0.0 or s_nuis is None or float(np.max(np.abs(s_nuis))) == 0.0:
        return _canon_array_f64(c0.copy()), np.zeros(p_r, dtype=np.float64), 0.0, 0.0

    log_half_k = math.log(0.5 * float(k_cls))
    log_lam = math.log(lam_f)
    log_gamma = math.log(gamma_f)
    log2 = math.log(2.0)

    diag_s = np.diag(s_nuis)
    if bool(np.array_equal(s_nuis, np.diag(diag_s))):
        c_star = np.zeros(p_r, dtype=np.float64)
        c_diff = np.zeros(p_r, dtype=np.float64)
        log_l2_terms: list[float] = []
        log_nuis_terms: list[float] = []
        for j in range(p_r):
            c0_j = float(c0[j])
            if c0_j == 0.0:
                continue
            s_jj = float(diag_s[j])
            if s_jj <= 0.0:
                c_star[j] = _canonical_zero(c0_j)
                continue
            log_rj = log_gamma + math.log(s_jj) - log_lam
            log_fj = -float(np.logaddexp(0.0, log_rj))
            log_omfj = -float(np.logaddexp(0.0, -log_rj))
            log_abs_c0 = math.log(abs(c0_j))
            log_cs = log_fj + log_abs_c0
            log_cd = log_omfj + log_abs_c0
            c_star[j] = (
                0.0 if log_cs < -745.0 else _canonical_zero(math.copysign(math.exp(log_cs), c0_j))
            )
            c_diff[j] = (
                0.0 if log_cd < -745.0 else _canonical_zero(-math.copysign(math.exp(log_cd), c0_j))
            )
            log_l2_terms.append(log_half_k + log_lam + 2.0 * log_cd)
            log_nuis_terms.append(log_half_k + log_gamma + math.log(s_jj) + 2.0 * log_cs)
        mean_pen_l2 = _logsumexp_to_nonneg_float(log_l2_terms, "prior_anchored_map_fit objective")
        mean_pen_nuis = _logsumexp_to_nonneg_float(
            log_nuis_terms, "prior_anchored_map_fit objective"
        )
        return _canon_array_f64(c_star), _canon_array_f64(c_diff), mean_pen_l2, mean_pen_nuis

    s_max = float(np.max(np.abs(s_nuis)))
    _, e_s = math.frexp(s_max)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s_u = np.ldexp(s_nuis, -e_s)
        s_u = 0.5 * (s_u + s_u.T)
    eigs_u, vecs = np.linalg.eigh(s_u)
    eigs_u = np.maximum(eigs_u, 0.0)

    c0_max = float(np.max(np.abs(c0)))
    _, e_c0 = math.frexp(c0_max)
    with np.errstate(over="ignore", under="ignore"):
        c0_u = np.ldexp(c0, -e_c0)
        z_u = vecs.T @ c0_u

    f_vec = np.ones(p_r, dtype=np.float64)
    omf_vec = np.zeros(p_r, dtype=np.float64)
    log_l2_terms = []
    log_nuis_terms = []
    for m in range(p_r):
        em = float(eigs_u[m])
        if em <= 0.0:
            continue
        log_em = float(e_s) * log2 + math.log(em)
        log_rm = log_gamma + log_em - log_lam
        log_fm = -float(np.logaddexp(0.0, log_rm))
        log_omfm = -float(np.logaddexp(0.0, -log_rm))
        f_vec[m] = 0.0 if log_fm < -745.0 else math.exp(log_fm)
        omf_vec[m] = 0.0 if log_omfm < -745.0 else math.exp(log_omfm)
        zm = float(z_u[m])
        if zm != 0.0:
            log_abs_z = math.log(abs(zm)) + float(e_c0) * log2
            log_l2_terms.append(log_half_k + log_lam + 2.0 * (log_omfm + log_abs_z))
            log_nuis_terms.append(log_half_k + log_gamma + log_em + 2.0 * (log_fm + log_abs_z))

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        c_star_u = vecs @ (f_vec * z_u)
        c_diff_u = -vecs @ (omf_vec * z_u)
    c_star = _scale_array_pow2(c_star_u, e_c0, "prior_anchored_map_fit mean weights")
    c_diff = _scale_array_pow2(c_diff_u, e_c0, "prior_anchored_map_fit mean shift")
    mean_pen_l2 = _logsumexp_to_nonneg_float(log_l2_terms, "prior_anchored_map_fit objective")
    mean_pen_nuis = _logsumexp_to_nonneg_float(log_nuis_terms, "prior_anchored_map_fit objective")
    return _canon_array_f64(c_star), _canon_array_f64(c_diff), mean_pen_l2, mean_pen_nuis


def _coerce_binary_prior_logits(prior_logits: object, n: int) -> NDArray[np.float64]:
    arr = _to_f64_array(prior_logits, "prior_logits")
    if arr.ndim == 1 and int(arr.shape[0]) == n:
        return arr[:, None]
    if arr.ndim == 2 and int(arr.shape[0]) == n and int(arr.shape[1]) == 1:
        return arr
    if arr.ndim == 2 and int(arr.shape[0]) == n and int(arr.shape[1]) == 2:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            diff = arr[:, 1] - arr[:, 0]
        if not bool(np.all(np.isfinite(diff))):
            raise FeedbackError("prior_logits difference overflowed float64", code="fb.overflow")
        return diff[:, None]
    raise FeedbackError(
        f"prior_logits for binary classification must have shape ({n},), ({n}, 1), or ({n}, 2), "
        f"got {arr.shape}",
        code="fb.invalid",
    )


@dataclass(frozen=True)
class PriorAnchoredMAPResult:
    """Single-Cholesky offset-anchored Böhning MM-IRLS MAP classification result."""

    weights: NDArray[np.float64]
    intercept: NDArray[np.float64]
    classes: NDArray[np.int64]
    n_cholesky_factorizations: int
    n_iterations: int
    converged: bool
    monotone_objective_verified: bool
    initial_objective: float
    final_objective: float
    gradient_norm: float
    weight_shift_fro: float
    nuisance_penalty_value: float
    effective_dof: float
    train_accuracy: float
    train_nll: float
    alpha_prior: float
    fit_intercept: bool
    digest: str

    def predict_logits(self, X_new: Any, prior_logits: Any = None) -> NDArray[np.float64]:
        """Compute predictive logits ``alpha_prior * z_prior + X_new @ W + b``."""
        x_arr = _as_2d_matrix(X_new, "X_new")
        m, p = int(x_arr.shape[0]), int(x_arr.shape[1])
        expected_p = int(self.weights.shape[0])
        if p != expected_p:
            raise FeedbackError(
                f"X_new has {p} features, expected {expected_p}",
                code="fb.invalid",
            )
        is_binary = self.weights.ndim == 1
        if is_binary:
            w_2d = self.weights[:, None]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                logits_2d = _safe_matmul(x_arr, w_2d) + self.intercept[None, :]
            if prior_logits is not None:
                z_p = _coerce_binary_prior_logits(prior_logits, m)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    logits_2d = logits_2d + _safe_scale(z_p, self.alpha_prior)
            if not bool(np.all(np.isfinite(logits_2d))):
                raise FeedbackError(
                    "prior_anchored_map_fit predict_logits overflowed float64",
                    code="fb.overflow",
                )
            return _canon_array_f64(logits_2d[:, 0])

        k_cls = int(self.weights.shape[1])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            logits_2d = _safe_matmul(x_arr, self.weights) + self.intercept[None, :]
        if prior_logits is not None:
            z_p = _as_2d_matrix(prior_logits, "prior_logits")
            if int(z_p.shape[0]) != m or int(z_p.shape[1]) != k_cls:
                raise FeedbackError(
                    f"prior_logits must have shape ({m}, {k_cls}), got {z_p.shape}",
                    code="fb.invalid",
                )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                logits_2d = logits_2d + _safe_scale(z_p, self.alpha_prior)
        if not bool(np.all(np.isfinite(logits_2d))):
            raise FeedbackError(
                "prior_anchored_map_fit predict_logits overflowed float64",
                code="fb.overflow",
            )
        return _canon_array_f64(logits_2d)

    def predict_proba(self, X_new: Any, prior_logits: Any = None) -> NDArray[np.float64]:
        """Compute calibrated class probabilities matching ``self.classes``."""
        logits = self.predict_logits(X_new, prior_logits=prior_logits)
        if self.weights.ndim == 1:
            p_pos = _sigmoid_f64(logits)
            p_neg = _sigmoid_f64(-logits)
            return _canon_array_f64(np.column_stack([p_neg, p_pos]))
        log_p = _log_softmax_f64(logits)
        with np.errstate(under="ignore"):
            probs = np.exp(log_p)
        return _canon_array_f64(probs)

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha_prior": self.alpha_prior,
            "classes": self.classes.tolist(),
            "converged": self.converged,
            "digest": self.digest,
            "effective_dof": self.effective_dof,
            "final_objective": self.final_objective,
            "fit_intercept": self.fit_intercept,
            "gradient_norm": self.gradient_norm,
            "initial_objective": self.initial_objective,
            "intercept": self.intercept.tolist(),
            "monotone_objective_verified": self.monotone_objective_verified,
            "n_cholesky_factorizations": self.n_cholesky_factorizations,
            "n_iterations": self.n_iterations,
            "nuisance_penalty_value": self.nuisance_penalty_value,
            "train_accuracy": self.train_accuracy,
            "train_nll": self.train_nll,
            "weight_shift_fro": self.weight_shift_fro,
            "weights": self.weights.tolist(),
        }


def prior_anchored_map_fit(
    X: Any,
    y: Any,
    *,
    prior_logits: Any = None,
    prior_weights: Any = None,
    nuisance_cov: Any = None,
    lam: float = 1.0,
    gamma_nuisance: float = 0.0,
    alpha_prior: float = 1.0,
    sample_weights: Any = None,
    fit_intercept: bool = True,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> PriorAnchoredMAPResult:
    """Exact single-Cholesky offset-anchored Böhning MM-IRLS solver for binary and multiclass
    prior-anchored MAP classification under domain shift and nuisance covariance penalties.

    Minimizes the strictly convex objective

    ``J(Theta, b) = (1/n_w) sum_i w_i l_CE(y_i, alpha_prior z_i^prior + X_i Theta + b)
                    + (lam/2) ||Theta - Theta_0||_F^2 + (gamma/2) tr(Theta^T Sigma_nuis Theta)``

    using ONE Cholesky factorization of the Böhning uniform majorizer (factor ``1/4`` for binary,
    ``1/2`` for multiclass), guaranteeing strictly monotone objective descent.
    """
    lam_f = _check_nonneg_float(lam, "lam")
    gamma_f = _check_nonneg_float(gamma_nuisance, "gamma_nuisance")
    alpha_f = _check_finite_float(alpha_prior, "alpha_prior")
    _check_bool(fit_intercept, "fit_intercept")
    iters = _check_pos_int(max_iter, "max_iter")
    tol_f = _check_pos_float(tol, "tol")

    x_arr = _as_2d_matrix(X, "X")
    n, p = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_idx, classes_tuple = _as_class_labels(y, "y", n)
    k_cls = len(classes_tuple)
    classes_arr = np.asarray(classes_tuple, dtype=np.int64)
    is_binary = k_cls == 2
    m_cols = 1 if is_binary else k_cls

    w_norm, _ = _validate_sample_weights(sample_weights, n)
    s_nuis = (
        _validate_psd_cov(nuisance_cov, p, "nuisance_cov") if nuisance_cov is not None else None
    )

    if prior_logits is None:
        offset = np.zeros((n, m_cols), dtype=np.float64)
    elif is_binary:
        z_p = _coerce_binary_prior_logits(prior_logits, n)
        offset = _safe_scale(z_p, alpha_f)
    else:
        z_p = _as_2d_matrix(prior_logits, "prior_logits")
        if int(z_p.shape[0]) != n or int(z_p.shape[1]) != k_cls:
            raise FeedbackError(
                f"prior_logits must have shape ({n}, {k_cls}), got {z_p.shape}",
                code="fb.invalid",
            )
        offset = _safe_scale(z_p, alpha_f)
    if not bool(np.all(np.isfinite(offset))):
        raise FeedbackError(
            "prior_anchored_map_fit scaled prior_logits overflowed float64",
            code="fb.overflow",
        )

    if prior_weights is None:
        theta0 = np.zeros((p, m_cols), dtype=np.float64)
    elif is_binary:
        pw_arr = _to_f64_array(prior_weights, "prior_weights")
        if pw_arr.ndim == 1 and int(pw_arr.shape[0]) == p:
            theta0 = pw_arr[:, None].copy()
        elif pw_arr.ndim == 2 and int(pw_arr.shape[0]) == p and int(pw_arr.shape[1]) == 1:
            theta0 = pw_arr.copy()
        else:
            raise FeedbackError(
                f"prior_weights for binary classification must have shape ({p},) or ({p}, 1), "
                f"got {pw_arr.shape}",
                code="fb.invalid",
            )
    else:
        pw_arr = _as_2d_matrix(prior_weights, "prior_weights")
        if int(pw_arr.shape[0]) != p or int(pw_arr.shape[1]) != k_cls:
            raise FeedbackError(
                f"prior_weights must have shape ({p}, {k_cls}), got {pw_arr.shape}",
                code="fb.invalid",
            )
        theta0 = pw_arr.copy()

    # For multiclass, softmax NLL is identically invariant to row-constant shifts
    # Theta -> Theta + c[:, None], so the row-mean block c decouples orthogonally from
    # the identifiable row-zero-sum subspace Theta_tilde and is solved in exact closed form.
    c_star: NDArray[np.float64] | None = None
    c_diff: NDArray[np.float64] | None = None
    theta0_tilde: NDArray[np.float64] | None = None
    mean_pen_const = 0.0
    if is_binary:
        theta0_opt = theta0
    else:
        c0_prior, theta0_tilde = _decompose_multiclass_prior(theta0)
        c_star, c_diff, mean_pen_l2, mean_pen_nuis = _solve_multiclass_mean_block(
            c0_prior, k_cls, lam_f, gamma_f, s_nuis
        )
        mean_pen_const = _canonical_zero(mean_pen_l2 + mean_pen_nuis)
        if not math.isfinite(mean_pen_const):
            raise FeedbackError(
                "prior_anchored_map_fit objective overflowed float64",
                code="fb.overflow",
            )
        theta0_opt = theta0_tilde

    # Weighted pivot-shifted centering decouples intercept block identically in the majorizer
    if fit_intercept:
        x_work, x_mean = _pivot_weighted_center(x_arr, w_norm)
    else:
        x_work = x_arr
        x_mean = np.zeros(p, dtype=np.float64)

    # Zero-weight rows contribute identically 0 to objective, gradient, Gram, and Fisher terms
    active_rows = w_norm > 0.0
    if not bool(np.all(active_rows)):
        x_work = x_work[active_rows]
        w_norm = w_norm[active_rows]
        y_idx = y_idx[active_rows]
        offset = offset[active_rows]
    n_eff = int(x_work.shape[0])

    col_exps = _compute_balanced_col_exps(x_work, w_norm, lam_f, gamma_f, s_nuis)
    x_u = np.empty((n_eff, p), dtype=np.float64)
    lam_u = np.zeros(p, dtype=np.float64)
    sqrt_lam_u = np.zeros(p, dtype=np.float64)
    sqrt_lam_f = math.sqrt(lam_f) if lam_f > 0.0 else 0.0
    phi0 = np.zeros((p, m_cols), dtype=np.float64)
    phi0_finite = np.ones(p, dtype=np.bool_)
    sqrt_lam_theta0 = np.zeros((p, m_cols), dtype=np.float64)
    for j in range(p):
        ej = int(col_exps[j])
        x_u[:, j] = _scale_array_pow2(x_work[:, j], -ej, "prior_anchored_map_fit scaled X")
        lam_u[j] = _scale_scalar_pow2(lam_f, -2 * ej, "prior_anchored_map_fit scaled lam")
        sqrt_lam_u[j] = _scale_scalar_pow2(
            sqrt_lam_f, -ej, "prior_anchored_map_fit scaled sqrt_lam"
        )
        sqrt_lam_theta0[j] = _safe_scale(theta0_opt[j], sqrt_lam_f)
        try:
            phi0[j] = _scale_array_pow2(
                theta0_opt[j], ej, "prior_anchored_map_fit scaled prior_weights"
            )
        except FeedbackError:
            phi0_finite[j] = False
    if not is_binary and bool(np.all(phi0_finite)):
        phi0 = _project_row_zero_sum(phi0)
    use_direct_s_diff = (~phi0_finite) | ((lam_f > 0.0) & (sqrt_lam_u == 0.0))
    has_direct_s_diff = bool(np.any(use_direct_s_diff))

    gamma_nuis_u = _scale_nuisance_matrix_balanced(s_nuis, gamma_f, col_exps)
    lambda_phi = gamma_nuis_u.copy()
    lambda_phi[np.diag_indices(p)] += lam_u

    # Build Böhning uniform majorizer H_phi = c_b * X_u^T diag(w_norm) X_u + Lambda_phi
    c_b = 0.25 if is_binary else 0.5
    sqrt_w = np.sqrt(w_norm)
    gram_u = np.zeros((p, p), dtype=np.float64)
    chunk = 4096
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for start in range(0, n_eff, chunk):
            end = min(start + chunk, n_eff)
            xb = x_u[start:end] * sqrt_w[start:end, None]
            gram_u += xb.T @ xb
    if not bool(np.all(np.isfinite(gram_u))):
        raise FeedbackError(
            "prior_anchored_map_fit Gram matrix overflowed float64",
            code="fb.overflow",
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        h_phi = c_b * 0.5 * (gram_u + gram_u.T) + lambda_phi
        h_phi = 0.5 * (h_phi + h_phi.T)
    if not bool(np.all(np.isfinite(h_phi))):
        raise FeedbackError(
            "prior_anchored_map_fit majorizer matrix overflowed float64",
            code="fb.overflow",
        )

    # ONE single Cholesky factorization reused across every iteration
    try:
        chol_l = np.linalg.cholesky(h_phi)
    except np.linalg.LinAlgError as exc:
        raise FeedbackError(
            "prior_anchored_map_fit majorizer matrix is not positive definite",
            code="fb.singular",
            hint="provide strictly positive lam > 0 or full-rank features",
        ) from exc
    n_cholesky = 1
    l_inv = np.linalg.solve(chol_l, np.eye(p, dtype=np.float64))

    def _solve_h_phi(rhs: NDArray[np.float64]) -> NDArray[np.float64]:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return l_inv.T @ (l_inv @ rhs)

    y_bin = (y_idx == 1).astype(np.float64)[:, None] if is_binary else np.empty((0, 0))
    y_onehot = np.zeros((n_eff, k_cls), dtype=np.float64) if not is_binary else np.empty((0, 0))
    if not is_binary:
        y_onehot[np.arange(n_eff), y_idx] = 1.0
    rows = np.arange(n_eff)

    def _eval_obj_and_grad(
        phi_cur: NDArray[np.float64], b_cur: NDArray[np.float64]
    ) -> tuple[
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            z_mat = offset + x_u @ phi_cur
            if fit_intercept:
                z_mat = z_mat + b_cur[None, :]
        if not bool(np.all(np.isfinite(z_mat))):
            raise FeedbackError(
                "prior_anchored_map_fit logits overflowed float64",
                code="fb.overflow",
            )
        if is_binary:
            p_pos = _sigmoid_f64(z_mat)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                per_loss = np.where(
                    y_bin == 1.0,
                    np.logaddexp(0.0, -z_mat),
                    np.logaddexp(0.0, z_mat),
                )[:, 0]
            if not bool(np.all(np.isfinite(per_loss))):
                raise FeedbackError(
                    "prior_anchored_map_fit objective overflowed float64",
                    code="fb.overflow",
                )
            try:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    data_nll = float(math.fsum((w_norm * per_loss).tolist()))
            except OverflowError as exc:
                raise FeedbackError(
                    "prior_anchored_map_fit objective overflowed float64",
                    code="fb.overflow",
                ) from exc
            resid = (p_pos - y_bin) * w_norm[:, None]
            p_state = p_pos
        else:
            log_p = _log_softmax_f64(z_mat)
            with np.errstate(under="ignore"):
                probs = np.exp(log_p)
            per_loss = -log_p[rows, y_idx]
            if not bool(np.all(np.isfinite(per_loss))):
                raise FeedbackError(
                    "prior_anchored_map_fit objective overflowed float64",
                    code="fb.overflow",
                )
            try:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    data_nll = float(math.fsum((w_norm * per_loss).tolist()))
            except OverflowError as exc:
                raise FeedbackError(
                    "prior_anchored_map_fit objective overflowed float64",
                    code="fb.overflow",
                ) from exc
            resid = (probs - y_onehot) * w_norm[:, None]
            p_state = probs

        try:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if has_direct_s_diff:
                    s_diff = np.empty((p, m_cols), dtype=np.float64)
                    for j in range(p):
                        if bool(use_direct_s_diff[j]):
                            s_diff[j] = sqrt_lam_u[j] * phi_cur[j] - sqrt_lam_theta0[j]
                        else:
                            s_diff[j] = sqrt_lam_u[j] * (phi_cur[j] - phi0[j])
                else:
                    s_diff = sqrt_lam_u[:, None] * (phi_cur - phi0)
                reg_l2 = 0.5 * float(math.fsum((s_diff * s_diff).ravel().tolist()))
                nuis_phi = (
                    gamma_nuis_u @ phi_cur if (s_nuis is not None and gamma_f > 0.0) else None
                )
                reg_nuis = (
                    0.5 * float(math.fsum((phi_cur * nuis_phi).ravel().tolist()))
                    if nuis_phi is not None
                    else 0.0
                )
                obj = _canonical_zero(data_nll + reg_l2 + reg_nuis)
                g_phi = x_u.T @ resid + sqrt_lam_u[:, None] * s_diff
                if nuis_phi is not None:
                    g_phi = g_phi + nuis_phi
                if not is_binary:
                    g_phi = _project_row_zero_sum(g_phi)
                if fit_intercept:
                    g_b = np.array(
                        [float(math.fsum(resid[:, c].tolist())) for c in range(m_cols)],
                        dtype=np.float64,
                    )
                    if not is_binary:
                        g_b = _center_1d_zero_sum(g_b)
                else:
                    g_b = np.zeros(m_cols, dtype=np.float64)
        except (OverflowError, ValueError) as exc:
            raise FeedbackError(
                "prior_anchored_map_fit objective or gradient overflowed float64",
                code="fb.overflow",
            ) from exc
        if (
            not math.isfinite(obj)
            or not bool(np.all(np.isfinite(g_phi)))
            or not bool(np.all(np.isfinite(g_b)))
        ):
            raise FeedbackError(
                "prior_anchored_map_fit objective or gradient overflowed float64",
                code="fb.overflow",
            )
        return obj, data_nll, g_phi, g_b, z_mat, p_state

    def _unscaled_grad_components(
        g_phi: NDArray[np.float64], g_b: NDArray[np.float64]
    ) -> tuple[float, float]:
        g_orig = np.empty((p, m_cols), dtype=np.float64)
        for j in range(p):
            ej = int(col_exps[j])
            gj = _scale_array_pow2(g_phi[j], ej, "prior_anchored_map_fit unscaled gradient")
            if fit_intercept:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    gj = gj + _safe_scale(g_b, float(x_mean[j]))
            g_orig[j] = gj
        g_orig_norm = _safe_fro_norm(g_orig)
        g_full = np.vstack([g_orig, g_b[None, :]]) if fit_intercept else g_orig
        gn = _safe_fro_norm(g_full)
        if not (math.isfinite(g_orig_norm) and math.isfinite(gn)):
            raise FeedbackError(
                "prior_anchored_map_fit gradient norm overflowed float64",
                code="fb.overflow",
            )
        return _canonical_zero(gn), _canonical_zero(g_orig_norm)

    def _exact_delta_obj(
        d_phi: NDArray[np.float64],
        d_b: NDArray[np.float64],
        g_phi_c: NDArray[np.float64],
        g_b_c: NDArray[np.float64],
        logits_c: NDArray[np.float64],
        p_state_c: NDArray[np.float64],
    ) -> float:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            dz = x_u @ d_phi
            if fit_intercept:
                dz = dz + d_b[None, :]
            if not bool(np.all(np.isfinite(dz))):
                return math.inf
            try:
                lin = float(math.fsum((g_phi_c * d_phi).ravel().tolist()))
                if fit_intercept:
                    lin += float(math.fsum((g_b_c * d_b).tolist()))
                if is_binary:
                    delta = dz[:, 0]
                    z_c = logits_c[:, 0]
                    p_c = p_state_c[:, 0]
                    q_c = _sigmoid_f64(-z_c)
                    small = np.abs(delta) <= 50.0
                    row_breg = np.empty(n_eff, dtype=np.float64)
                    if bool(np.any(small)):
                        d_s = delta[small]
                        p_s = p_c[small]
                        q_s = q_c[small]
                        psi_neg = _bregman_psi_f64(-p_s * d_s)
                        psi_pos = _bregman_psi_f64(q_s * d_s)
                        row_breg[small] = np.log1p(np.maximum(0.0, q_s * psi_neg + p_s * psi_pos))
                    if bool(np.any(~small)):
                        d_l = delta[~small]
                        z_l = z_c[~small]
                        p_l = p_c[~small]
                        q_l = q_c[~small]
                        z_new = z_l + d_l
                        if not bool(np.all(np.isfinite(z_new))):
                            return math.inf
                        z_pos = z_l >= 0.0
                        zn_pos = z_new >= 0.0
                        lin_b = np.where(
                            z_pos & zn_pos,
                            q_l * d_l,
                            np.where(
                                (~z_pos) & (~zn_pos),
                                -p_l * d_l,
                                np.where(
                                    (~z_pos) & zn_pos,
                                    q_l * z_new + p_l * z_l,
                                    -p_l * z_new - q_l * z_l,
                                ),
                            ),
                        )
                        row_breg[~small] = np.maximum(
                            0.0,
                            lin_b
                            + np.log1p(np.exp(-np.abs(z_new)))
                            - np.log1p(np.exp(-np.abs(z_l))),
                        )
                    breg = float(math.fsum((w_norm * row_breg).tolist()))
                else:
                    c_star_r = np.argmax(logits_c, axis=1)
                    dz_shift = dz - dz[rows, c_star_r][:, None]
                    mean_dz = np.sum(p_state_c * dz_shift, axis=1, keepdims=True)
                    dz_c = dz_shift - mean_dz
                    if not bool(np.all(np.isfinite(dz_c))):
                        return math.inf
                    large = np.max(dz_c, axis=1) > 50.0
                    row_breg = np.empty(n_eff, dtype=np.float64)
                    if bool(np.any(~large)):
                        psi = _bregman_psi_f64(dz_c[~large])
                        row_breg[~large] = np.log1p(
                            np.maximum(0.0, np.sum(p_state_c[~large] * psi, axis=1))
                        )
                    if bool(np.any(large)):
                        log_p_lg = _log_softmax_f64(logits_c[large])
                        p_lg = p_state_c[large]
                        dz_lg = dz_c[large]
                        s_lg = log_p_lg + dz_lg
                        if bool(np.any(np.isnan(s_lg))) or bool(np.any(s_lg == math.inf)):
                            return math.inf
                        m_lg = np.max(s_lg, axis=1)
                        hi = m_lg > 1.0
                        b_lg = np.empty(int(np.sum(large)), dtype=np.float64)
                        if bool(np.any(hi)):
                            b_lg[hi] = m_lg[hi] + np.log(
                                np.sum(np.exp(s_lg[hi] - m_lg[hi, None]), axis=1)
                            )
                        if bool(np.any(~hi)):
                            dz_lo = dz_lg[~hi]
                            p_lo = p_lg[~hi]
                            s_lo = s_lg[~hi]
                            safe_dz = np.where(dz_lo <= 50.0, dz_lo, 0.0)
                            terms = np.where(
                                dz_lo <= 50.0,
                                p_lo * _bregman_psi_f64(safe_dz),
                                np.maximum(
                                    0.0, np.exp(np.minimum(s_lo, 1.0)) - p_lo * (1.0 + dz_lo)
                                ),
                            )
                            b_lg[~hi] = np.log1p(np.maximum(0.0, np.sum(terms, axis=1)))
                        row_breg[large] = np.maximum(0.0, b_lg)
                    breg = float(math.fsum((w_norm * row_breg).tolist()))
                reg_q = 0.5 * float(math.fsum((d_phi * (lambda_phi @ d_phi)).ravel().tolist()))
            except (OverflowError, ValueError):
                return math.inf
        if not (math.isfinite(lin) and math.isfinite(breg) and math.isfinite(reg_q)):
            return math.inf
        total = lin + breg + reg_q
        if total == 0.0 and lin == 0.0 and breg == 0.0 and reg_q == 0.0:
            # Handle float64 underflow of O(||d||^2) on tiny-scale problems (e.g. X ~ 1e-200)
            # where Delta J = d_max * (g^T u + 0.5 * d_max * u^T H u) is nonzero in scaled space.
            d_max = max(
                float(np.max(np.abs(d_phi))) if d_phi.size > 0 else 0.0,
                float(np.max(np.abs(d_b))) if (fit_intercept and d_b.size > 0) else 0.0,
            )
            if d_max > 0.0 and math.isfinite(d_max) and float(np.max(np.abs(dz))) <= 1e-8:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_phi = d_phi / d_max
                    u_b = d_b / d_max if fit_intercept else d_b
                    lin_s = _safe_fsum_array(g_phi_c * u_phi)
                    if fit_intercept:
                        lin_s += _safe_fsum_array(g_b_c * u_b)
                    curv_s = _directional_curvature(u_phi, u_b, logits_c, p_state_c)
                    quad_s = 0.5 * d_max * curv_s
                    net_s = lin_s + quad_s
                if math.isfinite(net_s) and net_s < 0.0:
                    log_mag = math.log(d_max) + math.log(-net_s)
                    return -1e-308 / (1.0 + max(0.0, -(log_mag + 700.0)))
        return total

    # Compare prior_weights (in identifiable subspace) with b_cur = 0, prior_weights with
    # original intercept b_orig = 0 (b_cur = x_mean @ theta0_opt), and the origin (phi = 0, b = 0);
    # initialize at whichever finite candidate achieves the strictly lowest objective.
    all_phi0_finite = bool(np.all(phi0_finite))
    init_candidates: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    if all_phi0_finite:
        init_candidates.append((phi0.copy(), np.zeros(m_cols, dtype=np.float64)))
        if fit_intercept:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                b_alt = _safe_matmul(x_mean.reshape(1, p), theta0_opt).reshape(m_cols)
                if not is_binary:
                    b_alt = _center_1d_zero_sum(b_alt)
            if bool(np.all(np.isfinite(b_alt))) and float(np.max(np.abs(b_alt))) > 0.0:
                init_candidates.append((phi0.copy(), b_alt))
    if (not all_phi0_finite) or float(np.max(np.abs(phi0))) > 0.0:
        init_candidates.append(
            (np.zeros((p, m_cols), dtype=np.float64), np.zeros(m_cols, dtype=np.float64))
        )

    best_init: (
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
        | None
    ) = None
    first_init_err: FeedbackError | None = None
    for phi_cand, b_cand in init_candidates:
        try:
            cand_state = _eval_obj_and_grad(phi_cand, b_cand)
        except FeedbackError as exc:
            if first_init_err is None:
                first_init_err = exc
            continue
        if best_init is None or cand_state[0] < best_init[2]:
            best_init = (phi_cand, b_cand, *cand_state)
    if best_init is None:
        assert first_init_err is not None
        raise first_init_err
    (
        phi_cur,
        b_cur,
        obj_cur,
        nll_cur,
        g_phi_cur,
        g_b_cur,
        logits_cur,
        p_state_cur,
    ) = best_init

    def _pack(a_phi: NDArray[np.float64], a_b: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.vstack([a_phi, a_b[None, :]]) if fit_intercept else a_phi.copy()

    def _unpack(vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        phi_part = vec[:p].copy() if fit_intercept else vec.copy()
        if not is_binary:
            phi_part = _project_row_zero_sum(phi_part)
        if fit_intercept:
            b_part = vec[p].copy()
            if not is_binary:
                b_part = _center_1d_zero_sum(b_part)
            return phi_part, b_part
        return phi_part, np.zeros(m_cols, dtype=np.float64)

    def _apply_h_inv(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        v_phi, v_b = _unpack(vec)
        out_phi = _solve_h_phi(v_phi)
        if not is_binary:
            out_phi = _project_row_zero_sum(out_phi)
        if fit_intercept:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                out_b = v_b / c_b
            if not is_binary:
                out_b = _center_1d_zero_sum(out_b)
            return np.vstack([out_phi, out_b[None, :]])
        return out_phi

    init_obj = obj_cur
    grad_norm, g_orig_norm = _unscaled_grad_components(g_phi_cur, g_b_cur)
    grad_pre_norm = _safe_fro_norm(_pack(g_phi_cur, g_b_cur))
    init_g_orig_norm = g_orig_norm
    init_g_phi_norm = _safe_fro_norm(g_phi_cur)
    init_grad_pre_norm = grad_pre_norm

    max_feature_scale = float(np.max(np.abs(x_work)))
    x_u_scale = float(np.max(np.abs(x_u)))
    tol_b = max(tol_f, 16.0 * math.sqrt(float(m_cols)) * _F64_EPS)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lam_theta0_norm = _safe_fro_norm(_safe_scale(theta0_opt, lam_f))
        lam_phi0_norm = _safe_fro_norm(sqrt_lam_u[:, None] * sqrt_lam_theta0)
    reg_floor_orig = (
        min(tol_f, 16.0 * _F64_EPS * lam_theta0_norm) if math.isfinite(lam_theta0_norm) else 0.0
    )
    reg_floor_pre = (
        min(tol_f, 16.0 * _F64_EPS * lam_phi0_norm) if math.isfinite(lam_phi0_norm) else 0.0
    )

    if 0.0 < max_feature_scale < 1.0:
        orig_scale = max(max_feature_scale, init_g_orig_norm) if init_g_orig_norm < 1.0 else 1.0
        tol_orig_feat = max(tol_f * orig_scale, 16.0 * _F64_EPS * orig_scale, reg_floor_orig)
    else:
        tol_orig_feat = tol_f

    if 0.0 < x_u_scale < 1.0 and init_g_phi_norm < 1.0:
        phi_scale = max(x_u_scale, init_g_phi_norm)
        tol_phi_pre = max(tol_f * phi_scale, 16.0 * _F64_EPS * phi_scale, reg_floor_pre)
        use_block_pre = True
        tol_pre = tol_phi_pre
    else:
        tol_phi_pre = tol_f * max(1.0, init_grad_pre_norm)
        use_block_pre = False
        tol_pre = tol_phi_pre

    log_tol_f = math.log(tol_f)
    log2_const = math.log(2.0)
    slope_eps_floor = 256.0 * _F64_EPS
    log_slope_eps = math.log(slope_eps_floor)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        col_abs_sum = np.array(
            [float(math.fsum((w_norm * np.abs(x_u[:, j])).tolist())) for j in range(p)],
            dtype=np.float64,
        )
        abs_gamma_nuis_u = np.abs(gamma_nuis_u) if (s_nuis is not None and gamma_f > 0.0) else None
        phi0_abs_max = np.max(np.abs(phi0), axis=1)
        sqrt_lam_t0_abs_max = np.max(np.abs(sqrt_lam_theta0), axis=1)

    b_floor_exceeds_tol = False
    if fit_intercept:
        for j in range(p):
            xm_j = abs(float(x_mean[j]))
            if xm_j > 0.0 and math.log(xm_j) + log_slope_eps >= log_tol_f:
                b_floor_exceeds_tol = True
                break

    def _coord_grad_floors(phi_v: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-coordinate float64 rounding floor of ``g_phi`` from actual data and penalty terms."""
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            phi_abs_max = np.max(np.abs(phi_v), axis=1)
            l2_mag = np.where(
                use_direct_s_diff,
                np.maximum(lam_u * phi_abs_max, sqrt_lam_u * sqrt_lam_t0_abs_max),
                lam_u * np.maximum(phi_abs_max, phi0_abs_max),
            )
            if abs_gamma_nuis_u is not None:
                nuis_mag = np.max(abs_gamma_nuis_u @ np.abs(phi_v), axis=1)
                reg_mag = l2_mag + nuis_mag
            else:
                reg_mag = l2_mag
            coord_scale = np.maximum(col_abs_sum, reg_mag)
            return np.where(np.isfinite(coord_scale), slope_eps_floor * coord_scale, math.inf)

    def _per_coord_slopes_ok(g_phi_v: NDArray[np.float64], floors: NDArray[np.float64]) -> bool:
        for j in range(p):
            g_j = float(np.max(np.abs(g_phi_v[j])))
            if g_j <= float(floors[j]):
                continue
            ej = int(col_exps[j])
            if math.log(g_j) + float(ej) * log2_const > log_tol_f:
                return False
        return True

    def _is_converged(
        gn: float,
        g_orig_n: float,
        g_phi_v: NDArray[np.float64],
        g_b_v: NDArray[np.float64],
        gp_n: float,
        phi_v: NDArray[np.float64],
    ) -> bool:
        g_b_n = _safe_fro_norm(g_b_v) if fit_intercept else 0.0
        b_ok = (not fit_intercept) or (g_b_n <= tol_b)
        if 0.0 < max_feature_scale < 1.0:
            unscaled_ok = (g_orig_n <= tol_orig_feat) and b_ok
        else:
            unscaled_ok = (gn <= tol_f) and b_ok
        if unscaled_ok:
            return True
        floors = _coord_grad_floors(phi_v)
        floor_exceeds = b_floor_exceeds_tol
        if not floor_exceeds:
            for j in range(p):
                fl_j = float(floors[j])
                if not math.isfinite(fl_j) or (
                    fl_j > 0.0
                    and math.log(fl_j) + float(int(col_exps[j])) * log2_const >= log_tol_f
                ):
                    floor_exceeds = True
                    break
        if floor_exceeds:
            bal_ok = (
                (_safe_fro_norm(g_phi_v) <= tol_phi_pre) if use_block_pre else (gp_n <= tol_pre)
            )
            return bal_ok and b_ok and _per_coord_slopes_ok(g_phi_v, floors)
        return False

    def _directional_curvature(
        u_phi: NDArray[np.float64],
        u_b: NDArray[np.float64],
        logits_c: NDArray[np.float64],
        p_state_c: NDArray[np.float64],
    ) -> float:
        """Compute exact directional curvature ``u^T H_exact u`` without overflow or NaN."""
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            dz_u = x_u @ u_phi
            if fit_intercept:
                dz_u = dz_u + u_b[None, :]
            if is_binary:
                p_c = p_state_c[:, 0]
                q_c = _sigmoid_f64(-logits_c[:, 0])
                v_w = w_norm * p_c * q_c
                s_term = np.where(v_w > 0.0, np.sqrt(np.maximum(v_w, 0.0)) * dz_u[:, 0], 0.0)
            else:
                m_dz = np.sum(
                    np.where(p_state_c > 0.0, p_state_c * dz_u, 0.0),
                    axis=1,
                    keepdims=True,
                )
                wp = w_norm[:, None] * p_state_c
                s_term = np.where(wp > 0.0, np.sqrt(np.maximum(wp, 0.0)) * (dz_u - m_dz), 0.0)
            s_max = float(np.max(np.abs(s_term))) if s_term.size > 0 else 0.0
            if not math.isfinite(s_max):
                curv_data = math.inf
            elif s_max == 0.0:
                curv_data = 0.0
            else:
                ss = s_term / s_max
                sum_sq = float(math.fsum((ss * ss).ravel().tolist()))
                log_cd = math.log(sum_sq) + 2.0 * math.log(s_max) if sum_sq > 0.0 else -math.inf
                if log_cd > _LOG_MAX_F64:
                    curv_data = math.inf
                elif log_cd < -745.0:
                    curv_data = 0.0
                else:
                    curv_data = math.exp(log_cd)
            curv_reg_raw = _safe_fsum_array(u_phi * (lambda_phi @ u_phi))
            if not math.isfinite(curv_reg_raw):
                return math.inf
            curv_reg = max(0.0, curv_reg_raw)
            return curv_data + curv_reg

    def _eval_trial_step(
        phi_c: NDArray[np.float64],
        b_c: NDArray[np.float64],
        dp: NDArray[np.float64],
        db: NDArray[np.float64],
    ) -> (
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
            float,
            NDArray[np.float64],
            NDArray[np.float64],
        ]
        | None
    ):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            phi_t = phi_c + dp
            if not is_binary:
                phi_t = _project_row_zero_sum(phi_t)
            b_t = b_c + db
            if fit_intercept and not is_binary:
                b_t = _center_1d_zero_sum(b_t)
        if not (bool(np.all(np.isfinite(phi_t))) and bool(np.all(np.isfinite(b_t)))):
            return None
        if bool(np.array_equal(phi_t, phi_c)) and bool(np.array_equal(b_t, b_c)):
            return None
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            dp_real = phi_t - phi_c
            db_real = b_t - b_c
        try:
            o_t, nll_t, gp_t, gb_t, log_t, ps_t = _eval_obj_and_grad(phi_t, b_t)
            gn_t, go_t = _unscaled_grad_components(gp_t, gb_t)
        except FeedbackError:
            return None
        gp_norm_t = _safe_fro_norm(_pack(gp_t, gb_t))
        return (
            phi_t,
            b_t,
            o_t,
            nll_t,
            gp_t,
            gb_t,
            log_t,
            ps_t,
            gn_t,
            gp_norm_t,
            go_t,
            dp_real,
            db_real,
        )

    history: list[float] = [obj_cur]
    n_iter_done = 0

    if not _is_converged(grad_norm, g_orig_norm, g_phi_cur, g_b_cur, grad_pre_norm, phi_cur):
        s_hist: list[NDArray[np.float64]] = []
        y_hist: list[NDArray[np.float64]] = []
        rho_hist: list[float] = []
        m_lbfgs = 20
        lbfgs_precond = True

        for _ in range(iters):
            g_pack = _pack(g_phi_cur, g_b_cur)
            s_mm = -_apply_h_inv(g_pack)
            if not bool(np.all(np.isfinite(s_mm))):
                raise FeedbackError(
                    "prior_anchored_map_fit MM step overflowed float64",
                    code="fb.overflow",
                )

            # L-BFGS direction (H_MM-preconditioned using the SINGLE Cholesky factor, switching
            # to identity-scaled L-BFGS if the majorizer preconditioner stalls on saturated rows)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                q_vec = g_pack.copy()
                alphas_l: list[float] = []
                for si, yi, rhoi in zip(
                    reversed(s_hist), reversed(y_hist), reversed(rho_hist), strict=True
                ):
                    ai = rhoi * _safe_fsum_array(si * q_vec)
                    alphas_l.append(ai)
                    q_vec = q_vec - ai * yi
                if lbfgs_precond:
                    r_vec = _apply_h_inv(q_vec)
                    if s_hist:
                        si_l, yi_l = s_hist[-1], y_hist[-1]
                        hy_l = _apply_h_inv(yi_l)
                        yhy = _safe_fsum_array(yi_l * hy_l)
                        sy_l = _safe_fsum_array(si_l * yi_l)
                        if math.isfinite(yhy) and math.isfinite(sy_l) and yhy > 0.0 and sy_l > 0.0:
                            r_vec = min(1e12, max(1.0, sy_l / yhy)) * r_vec
                else:
                    r_vec = q_vec.copy()
                    if s_hist:
                        si_l, yi_l = s_hist[-1], y_hist[-1]
                        s_max_l = float(np.max(np.abs(si_l)))
                        y_max_l = float(np.max(np.abs(yi_l)))
                        if (
                            math.isfinite(s_max_l)
                            and math.isfinite(y_max_l)
                            and s_max_l > 0.0
                            and y_max_l > 0.0
                        ):
                            si_u = si_l / s_max_l
                            yi_u = yi_l / y_max_l
                            sy_u = _safe_fsum_array(si_u * yi_u)
                            yy_u = _safe_fsum_array(yi_u * yi_u)
                            if (
                                math.isfinite(sy_u)
                                and math.isfinite(yy_u)
                                and sy_u > 0.0
                                and yy_u > 0.0
                            ):
                                log_gam = (
                                    math.log(s_max_l)
                                    + math.log(sy_u)
                                    - math.log(y_max_l)
                                    - math.log(yy_u)
                                )
                                r_vec = math.exp(max(-700.0, min(700.0, log_gam))) * r_vec
                for si, yi, rhoi, ai in zip(
                    s_hist, y_hist, rho_hist, reversed(alphas_l), strict=True
                ):
                    bi = rhoi * _safe_fsum_array(yi * r_vec)
                    r_vec = r_vec + si * (ai - bi)
                search_dir = -r_vec
                if not is_binary:
                    if fit_intercept:
                        search_dir[:p] = _project_row_zero_sum(search_dir[:p])
                        search_dir[p] = _center_1d_zero_sum(search_dir[p])
                    else:
                        search_dir = _project_row_zero_sum(search_dir)

            g_max_p = float(np.max(np.abs(g_pack)))
            d_max_p = float(np.max(np.abs(search_dir)))
            if (
                math.isfinite(g_max_p)
                and math.isfinite(d_max_p)
                and g_max_p > 0.0
                and d_max_p > 0.0
            ):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    g_dot_d_unit = -_safe_fsum_array((g_pack / g_max_p) * (search_dir / d_max_p))
            else:
                g_dot_d_unit = 0.0
            if (
                not bool(np.all(np.isfinite(search_dir)))
                or not math.isfinite(g_dot_d_unit)
                or g_dot_d_unit <= 0.0
            ):
                search_dir = s_mm if lbfgs_precond else -g_pack
                d_max_p = float(np.max(np.abs(search_dir)))
                if (
                    math.isfinite(g_max_p)
                    and math.isfinite(d_max_p)
                    and g_max_p > 0.0
                    and d_max_p > 0.0
                ):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        g_dot_d_unit = -_safe_fsum_array(
                            (g_pack / g_max_p) * (search_dir / d_max_p)
                        )
                else:
                    g_dot_d_unit = 0.0

            # Curvature-matched trial step length
            d_phi_s, d_b_s = _unpack(search_dir)
            eta = 1.0
            if (
                d_max_p > 0.0
                and g_max_p > 0.0
                and math.isfinite(d_max_p)
                and math.isfinite(g_max_p)
                and math.isfinite(g_dot_d_unit)
                and g_dot_d_unit > 0.0
            ):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    d_phi_u = d_phi_s / d_max_p
                    d_b_u = d_b_s / d_max_p
                curv_u = _directional_curvature(d_phi_u, d_b_u, logits_cur, p_state_cur)
                if math.isfinite(curv_u) and curv_u > 0.0:
                    log_eta = (
                        math.log(g_max_p)
                        + math.log(g_dot_d_unit)
                        - math.log(d_max_p)
                        - math.log(curv_u)
                    )
                    if log_eta >= math.log(1e12):
                        eta = 1e12
                    elif log_eta <= math.log(1e-4):
                        eta = 1e-4
                    else:
                        eta = math.exp(log_eta)

            obj_ulp = 16.0 * _F64_EPS * max(1.0, abs(obj_cur))
            dir_scales: tuple[float, ...]
            if s_hist:
                dir_scales = (
                    (1.0, eta, 0.5 * eta, math.sqrt(eta)) if eta > 4.0 else (1.0, eta, 0.5 * eta)
                )
            else:
                dir_scales = (eta, math.sqrt(eta), 1.0) if eta > 4.0 else (eta, 1.0)
            dp_mm, db_mm = _unpack(s_mm)

            best_cand: (
                tuple[
                    NDArray[np.float64],
                    NDArray[np.float64],
                    float,
                    float,
                    NDArray[np.float64],
                    NDArray[np.float64],
                    NDArray[np.float64],
                    NDArray[np.float64],
                    float,
                    float,
                    float,
                ]
                | None
            ) = None

            cands = []
            dir_dropped = False
            for sc in dir_scales:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    scaled_dir = sc * search_dir
                dp_s, db_s = _unpack(scaled_dir)
                cand_s = _eval_trial_step(phi_cur, b_cur, dp_s, db_s)
                if cand_s is not None:
                    cands.append(cand_s)
                    if cand_s[2] < obj_cur - obj_ulp:
                        dir_dropped = True
            if not dir_dropped:
                sc_bt = 0.5 * min(1.0, eta)
                for step_i in range(20):
                    if sc_bt < 1e-12:
                        break
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        scaled_bt = sc_bt * search_dir
                    dp_s, db_s = _unpack(scaled_bt)
                    cand_s = _eval_trial_step(phi_cur, b_cur, dp_s, db_s)
                    if cand_s is not None:
                        cands.append(cand_s)
                        if cand_s[2] < obj_cur - obj_ulp:
                            break
                    sc_bt *= 0.5 if step_i < 4 else 0.25
            cand_mm = _eval_trial_step(phi_cur, b_cur, dp_mm, db_mm)
            if cand_mm is not None:
                cands.append(cand_mm)

            drop_cands = [c for c in cands if c[2] < obj_cur - obj_ulp]
            if drop_cands:
                min_o = min(c[2] for c in drop_cands)
                near_b = [c for c in drop_cands if c[2] <= min_o + obj_ulp]
                chosen = min(
                    near_b,
                    key=lambda c: (
                        (0, c[9])
                        if _is_converged(c[8], c[10], c[4], c[5], c[9], c[0])
                        else (1, c[9])
                    ),
                )
                best_cand = chosen[:11]
            else:
                valid_plat: list[tuple[Any, float, bool]] = []
                for c in cands:
                    if c[2] <= obj_cur + obj_ulp:
                        dj = _exact_delta_obj(
                            c[11], c[12], g_phi_cur, g_b_cur, logits_cur, p_state_cur
                        )
                        if dj < 0.0:
                            valid_plat.append((c, dj, False))

                if not valid_plat:
                    alpha_bt = 0.5
                    while alpha_bt >= 1e-6:
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            dp_bt = alpha_bt * dp_mm
                            db_bt = alpha_bt * db_mm
                        cand_bt = _eval_trial_step(phi_cur, b_cur, dp_bt, db_bt)
                        if cand_bt is not None:
                            if cand_bt[2] < obj_cur - obj_ulp:
                                best_cand = cand_bt[:11]
                                break
                            if cand_bt[2] <= obj_cur + obj_ulp:
                                dj_bt = _exact_delta_obj(
                                    cand_bt[11],
                                    cand_bt[12],
                                    g_phi_cur,
                                    g_b_cur,
                                    logits_cur,
                                    p_state_cur,
                                )
                                if dj_bt < 0.0:
                                    valid_plat.append((cand_bt, dj_bt, False))
                                    break
                        alpha_bt *= 0.5

                # Curvature-matched steepest-descent fallback + L-BFGS reset when
                # preconditioned directions stall or fail to make a macroscopic drop.
                if best_cand is None and g_max_p > 0.0:
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        u_sd = -g_pack / g_max_p
                    u_phi_sd, u_b_sd = _unpack(u_sd)
                    u_sd = _pack(u_phi_sd, u_b_sd)
                    curv_sd = _directional_curvature(u_phi_sd, u_b_sd, logits_cur, p_state_cur)
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        u_sq = _safe_fsum_array(u_sd * u_sd)
                    if (
                        math.isfinite(curv_sd)
                        and curv_sd > 0.0
                        and math.isfinite(u_sq)
                        and u_sq > 0.0
                    ):
                        log_eta_sd = math.log(g_max_p) + math.log(u_sq) - math.log(curv_sd)
                        eta_u_sd = math.exp(max(-700.0, min(700.0, log_eta_sd)))
                    else:
                        eta_u_sd = g_max_p

                    if not valid_plat:
                        s_hist.clear()
                        y_hist.clear()
                        rho_hist.clear()
                        lbfgs_precond = False
                        sc_sd = eta_u_sd
                        for step_i in range(60):
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                dp_sd = sc_sd * u_phi_sd
                                db_sd = sc_sd * u_b_sd
                            cand_sd = _eval_trial_step(phi_cur, b_cur, dp_sd, db_sd)
                            if cand_sd is not None:
                                if cand_sd[2] < obj_cur - obj_ulp:
                                    best_cand = cand_sd[:11]
                                    break
                                if cand_sd[2] <= obj_cur + obj_ulp:
                                    dj_sd = _exact_delta_obj(
                                        cand_sd[11],
                                        cand_sd[12],
                                        g_phi_cur,
                                        g_b_cur,
                                        logits_cur,
                                        p_state_cur,
                                    )
                                    if dj_sd < 0.0:
                                        best_cand = cand_sd[:11]
                                        break
                            sc_sd *= 0.5 if step_i < 12 else 0.25
                            if sc_sd == 0.0:
                                break
                    else:
                        min_pre_dj = min(dj for _c, dj, _sd in valid_plat)
                        pre_has_conv = any(
                            _is_converged(c[8], c[10], c[4], c[5], c[9], c[0])
                            for c, _dj, _sd in valid_plat
                        )
                        sd_macro: list[Any] = []
                        sd_plat: list[tuple[Any, float, bool]] = []
                        for mult_sd in (1.0, 0.5):
                            sc_sd = mult_sd * eta_u_sd
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                dp_sd = sc_sd * u_phi_sd
                                db_sd = sc_sd * u_b_sd
                            cand_sd = _eval_trial_step(phi_cur, b_cur, dp_sd, db_sd)
                            if cand_sd is None:
                                continue
                            if cand_sd[2] < obj_cur - obj_ulp:
                                sd_macro.append(cand_sd)
                            elif cand_sd[2] <= obj_cur + obj_ulp:
                                dj_sd = _exact_delta_obj(
                                    cand_sd[11],
                                    cand_sd[12],
                                    g_phi_cur,
                                    g_b_cur,
                                    logits_cur,
                                    p_state_cur,
                                )
                                if dj_sd < 0.0 and (
                                    dj_sd < 0.01 * min_pre_dj
                                    or (
                                        not pre_has_conv
                                        and _is_converged(
                                            cand_sd[8],
                                            cand_sd[10],
                                            cand_sd[4],
                                            cand_sd[5],
                                            cand_sd[9],
                                            cand_sd[0],
                                        )
                                    )
                                ):
                                    sd_plat.append((cand_sd, dj_sd, True))
                        if sd_macro:
                            s_hist.clear()
                            y_hist.clear()
                            rho_hist.clear()
                            lbfgs_precond = False
                            best_cand = min(sd_macro, key=lambda c: c[2])[:11]
                        elif sd_plat:
                            valid_plat.extend(sd_plat)

                if best_cand is None and valid_plat:
                    conv_plat = [
                        (c, dj, is_sd)
                        for c, dj, is_sd in valid_plat
                        if _is_converged(c[8], c[10], c[4], c[5], c[9], c[0])
                    ]
                    if conv_plat:
                        chosen_p, _dj_p, used_sd = min(conv_plat, key=lambda item: item[0][9])
                    else:
                        min_dj = min(dj for _c, dj, _sd in valid_plat)
                        near_dj = [
                            (c, dj, is_sd) for c, dj, is_sd in valid_plat if dj <= 0.5 * min_dj
                        ]
                        chosen_p, _dj_p, used_sd = min(near_dj, key=lambda item: item[0][9])
                    if used_sd and lbfgs_precond:
                        s_hist.clear()
                        y_hist.clear()
                        rho_hist.clear()
                        lbfgs_precond = False
                    best_cand = chosen_p[:11]

            if best_cand is None:
                break

            (
                phi_next,
                b_next,
                obj_next,
                nll_next,
                g_phi_next,
                g_b_next,
                logits_next,
                p_state_next,
                gn_next,
                gp_norm_next,
                go_next,
            ) = best_cand
            obj_next = min(obj_cur, obj_next)

            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                sk = _pack(phi_next - phi_cur, b_next - b_cur)
                yk = _pack(g_phi_next - g_phi_cur, g_b_next - g_b_cur)
                sy = _safe_fsum_array(sk * yk)
            sk_n = _safe_fro_norm(sk)
            yk_n = _safe_fro_norm(yk)
            if math.isfinite(sy) and sy > 1e-24 * sk_n * yk_n:
                if len(s_hist) >= m_lbfgs:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
                s_hist.append(sk)
                y_hist.append(yk)
                rho_hist.append(1.0 / sy)

            phi_cur = phi_next
            b_cur = b_next
            obj_cur = obj_next
            nll_cur = nll_next
            g_phi_cur = g_phi_next
            g_b_cur = g_b_next
            logits_cur = logits_next
            p_state_cur = p_state_next
            grad_norm = gn_next
            g_orig_norm = go_next
            grad_pre_norm = gp_norm_next
            n_iter_done += 1
            history.append(obj_cur)
            if _is_converged(grad_norm, g_orig_norm, g_phi_cur, g_b_cur, grad_pre_norm, phi_cur):
                break

    converged = _is_converged(grad_norm, g_orig_norm, g_phi_cur, g_b_cur, grad_pre_norm, phi_cur)
    monotone_ok = all(history[t + 1] <= history[t] for t in range(len(history) - 1))

    # Map scaled parameters back to original feature coordinates
    theta_tilde_orig = np.empty((p, m_cols), dtype=np.float64)
    for j in range(p):
        theta_tilde_orig[j] = _scale_array_pow2(
            phi_cur[j], -int(col_exps[j]), "prior_anchored_map_fit weights"
        )
    if is_binary:
        theta_orig = _canon_array_f64(theta_tilde_orig)
    else:
        assert c_star is not None
        assert c_diff is not None
        assert theta0_tilde is not None
        theta_tilde_orig = _canon_array_f64(_project_row_zero_sum(theta_tilde_orig))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            theta_orig = theta_tilde_orig + c_star[:, None]
        if not bool(np.all(np.isfinite(theta_orig))):
            raise FeedbackError(
                "prior_anchored_map_fit weights overflowed float64",
                code="fb.overflow",
            )
        theta_orig = _canon_array_f64(theta_orig)

    if fit_intercept:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shift_target = theta_orig if is_binary else theta_tilde_orig
            shift_b = _safe_matmul(x_mean.reshape(1, p), shift_target).reshape(m_cols)
            b_orig = b_cur - shift_b
            if not is_binary:
                b_orig = _center_1d_zero_sum(b_orig)
        if not bool(np.all(np.isfinite(b_orig))):
            raise FeedbackError(
                "prior_anchored_map_fit intercept overflowed float64",
                code="fb.overflow",
            )
        b_orig = _canon_array_f64(b_orig)
    else:
        b_orig = np.zeros(m_cols, dtype=np.float64)

    # Effective degrees of freedom at converged Fisher weights (no extra Cholesky call)
    def _fisher_trace_dof(f_data_m: NDArray[np.float64], f_tot_m: NDArray[np.float64]) -> float:
        dim = int(f_tot_m.shape[0])
        if dim == 0:
            return 0.0
        f_max = max(float(np.max(np.abs(f_tot_m))), float(np.max(np.abs(f_data_m))))
        if not math.isfinite(f_max) or f_max == 0.0:
            return 0.0
        _, e_sc = math.frexp(f_max)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            f_tot_s = np.ldexp(f_tot_m, -e_sc)
            f_tot_s = 0.5 * (f_tot_s + f_tot_s.T)
            f_data_s = np.ldexp(f_data_m, -e_sc)
        if not (bool(np.all(np.isfinite(f_tot_s))) and bool(np.all(np.isfinite(f_data_s)))):
            return 0.0
        eigs_t, vecs_t = np.linalg.eigh(f_tot_s)
        e_max_t = float(np.max(eigs_t))
        if not math.isfinite(e_max_t) or e_max_t <= 0.0:
            return 0.0
        tol_t = max(dim, 1) * _F64_EPS * e_max_t
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            inv_t = np.where(eigs_t > tol_t, 1.0 / np.where(eigs_t > tol_t, eigs_t, 1.0), 0.0)
            quad_f = np.sum(vecs_t * (f_data_s @ vecs_t), axis=0)
            val = _safe_fsum_array(inv_t * np.maximum(quad_f, 0.0))
        return val if math.isfinite(val) else 0.0

    eff_dof_acc = 0.0
    if is_binary:
        p_c = p_state_cur[:, 0]
        v_w = w_norm * p_c * (1.0 - p_c)
        f_data = np.zeros((p, p), dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            sv = np.sqrt(np.maximum(v_w, 0.0))
            for start in range(0, n_eff, chunk):
                end = min(start + chunk, n_eff)
                xb = x_u[start:end] * sv[start:end, None]
                f_data += xb.T @ xb
            f_data = 0.5 * (f_data + f_data.T)
            f_tot = 0.5 * ((f_data + lambda_phi) + (f_data + lambda_phi).T)
        eff_dof_acc = _fisher_trace_dof(f_data, f_tot) + (1.0 if fit_intercept else 0.0)
        max_dof = float(p + (1 if fit_intercept else 0))
    else:
        kp = k_cls * p
        max_dof = float((k_cls - 1) * (p + (1 if fit_intercept else 0)))
        if kp <= 1024:
            f_coupled = np.zeros((kp, kp), dtype=np.float64)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                for c_i in range(k_cls):
                    pi = p_state_cur[:, c_i]
                    v_ii = w_norm * pi * (1.0 - pi)
                    sv_ii = np.sqrt(np.maximum(v_ii, 0.0))
                    blk_ii = np.zeros((p, p), dtype=np.float64)
                    for start in range(0, n_eff, chunk):
                        end = min(start + chunk, n_eff)
                        xb = x_u[start:end] * sv_ii[start:end, None]
                        blk_ii += xb.T @ xb
                    blk_ii = 0.5 * (blk_ii + blk_ii.T)
                    r0, r1 = c_i * p, (c_i + 1) * p
                    f_coupled[r0:r1, r0:r1] = blk_ii
                    for c_j in range(c_i + 1, k_cls):
                        pj = p_state_cur[:, c_j]
                        v_ij = w_norm * pi * pj
                        sv_ij = np.sqrt(np.maximum(v_ij, 0.0))
                        blk_ij = np.zeros((p, p), dtype=np.float64)
                        for start in range(0, n_eff, chunk):
                            end = min(start + chunk, n_eff)
                            xb = x_u[start:end] * sv_ij[start:end, None]
                            blk_ij -= xb.T @ xb
                        blk_ij = 0.5 * (blk_ij + blk_ij.T)
                        c0, c1 = c_j * p, (c_j + 1) * p
                        f_coupled[r0:r1, c0:c1] = blk_ij
                        f_coupled[c0:c1, r0:r1] = blk_ij
                f_coupled = 0.5 * (f_coupled + f_coupled.T)
                f_tot = f_coupled.copy()
                for c_i in range(k_cls):
                    r0, r1 = c_i * p, (c_i + 1) * p
                    f_tot[r0:r1, r0:r1] += lambda_phi
                f_tot = 0.5 * (f_tot + f_tot.T)
            eff_dof_acc = _fisher_trace_dof(f_coupled, f_tot)
        else:
            for c_i in range(k_cls):
                pc = p_state_cur[:, c_i]
                v_w = w_norm * pc * (1.0 - pc)
                f_data = np.zeros((p, p), dtype=np.float64)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    sv = np.sqrt(np.maximum(v_w, 0.0))
                    for start in range(0, n_eff, chunk):
                        end = min(start + chunk, n_eff)
                        xb = x_u[start:end] * sv[start:end, None]
                        f_data += xb.T @ xb
                    f_data = 0.5 * (f_data + f_data.T)
                    f_tot = 0.5 * ((f_data + lambda_phi) + (f_data + lambda_phi).T)
                eff_dof_acc += _fisher_trace_dof(f_data, f_tot)
            eff_dof_acc *= float(k_cls - 1) / float(k_cls)
        if fit_intercept:
            eff_dof_acc += float(k_cls - 1)
    eff_dof = _canonical_zero(max(0.0, min(max_dof, eff_dof_acc)))

    # Metrics
    if is_binary:
        preds = (logits_cur[:, 0] >= 0.0).astype(np.int64)
    else:
        preds = np.argmax(logits_cur, axis=1).astype(np.int64)
    train_acc = _canonical_zero(float(math.fsum((w_norm * (preds == y_idx)).tolist())))
    train_nll = _canonical_zero(nll_cur)

    init_obj_full = _canonical_zero(init_obj + mean_pen_const)
    final_obj_full = _canonical_zero(obj_cur + mean_pen_const)
    if not (math.isfinite(init_obj_full) and math.isfinite(final_obj_full)):
        raise FeedbackError(
            "prior_anchored_map_fit objective overflowed float64",
            code="fb.overflow",
        )

    if is_binary:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            w_diff_orig = theta_orig - theta0
        weight_shift_fro = _safe_fro_norm(w_diff_orig)
        nuis_pen_val = _compute_nuisance_quad_half(theta_orig, s_nuis)
    else:
        assert c_star is not None
        assert c_diff is not None
        assert theta0_tilde is not None
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            w_diff_tilde = theta_tilde_orig - theta0_tilde
        shift_tilde = _safe_fro_norm(w_diff_tilde)
        shift_mean = math.sqrt(float(k_cls)) * _safe_fro_norm(c_diff)
        weight_shift_fro = _canonical_zero(math.hypot(shift_tilde, shift_mean))
        nuis_tilde = _compute_nuisance_quad_half(theta_tilde_orig, s_nuis)
        nuis_mean = _compute_nuisance_quad_half(c_star[:, None], s_nuis, mult=float(k_cls))
        nuis_pen_val = _canonical_zero(nuis_tilde + nuis_mean)
        if not math.isfinite(nuis_pen_val):
            raise FeedbackError(
                "prior_anchored_map_fit nuisance_penalty_value overflowed float64",
                code="fb.overflow",
            )
    if not math.isfinite(weight_shift_fro):
        raise FeedbackError(
            "prior_anchored_map_fit weight_shift_fro overflowed float64",
            code="fb.overflow",
        )

    weights_out = _canon_array_f64(theta_orig[:, 0]) if is_binary else theta_orig
    payload: dict[str, Any] = {
        "alpha_prior": alpha_f,
        "classes": classes_arr.tolist(),
        "converged": converged,
        "effective_dof": eff_dof,
        "final_objective": final_obj_full,
        "fit_intercept": fit_intercept,
        "gradient_norm": grad_norm,
        "initial_objective": init_obj_full,
        "intercept": b_orig.tolist(),
        "monotone_objective_verified": monotone_ok,
        "n_cholesky_factorizations": n_cholesky,
        "n_iterations": n_iter_done,
        "nuisance_penalty_value": nuis_pen_val,
        "train_accuracy": train_acc,
        "train_nll": train_nll,
        "weight_shift_fro": weight_shift_fro,
        "weights": weights_out.tolist(),
    }
    return PriorAnchoredMAPResult(
        weights=weights_out,
        intercept=b_orig,
        classes=classes_arr,
        n_cholesky_factorizations=n_cholesky,
        n_iterations=n_iter_done,
        converged=converged,
        monotone_objective_verified=monotone_ok,
        initial_objective=init_obj_full,
        final_objective=final_obj_full,
        gradient_norm=grad_norm,
        weight_shift_fro=weight_shift_fro,
        nuisance_penalty_value=nuis_pen_val,
        effective_dof=eff_dof,
        train_accuracy=train_acc,
        train_nll=train_nll,
        alpha_prior=alpha_f,
        fit_intercept=fit_intercept,
        digest=canonical_digest(payload),
    )


# ----------------------------------------- 9. Chamberlain (1980) Matched-Pair Conditional Logit


def _coerce_pair_inputs(
    x_pos: object, x_neg: object, expected_dim: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    xp = _to_f64_array(x_pos, "x_pos")
    xn = _to_f64_array(x_neg, "x_neg")
    if xp.shape != xn.shape:
        raise FeedbackError(
            f"x_pos shape {xp.shape} must match x_neg shape {xn.shape}",
            code="fb.invalid",
        )
    if xp.ndim == 1:
        if int(xp.shape[0]) != expected_dim:
            raise FeedbackError(
                f"x_pos length ({int(xp.shape[0])}) must match n_features ({expected_dim})",
                code="fb.invalid",
            )
        return xp[None, :], xn[None, :]
    if xp.ndim == 2:
        if int(xp.shape[1]) != expected_dim or int(xp.shape[0]) < 1:
            raise FeedbackError(
                f"x_pos shape {xp.shape} must have >= 1 row and {expected_dim} features",
                code="fb.invalid",
            )
        return xp, xn
    raise FeedbackError(
        f"x_pos and x_neg must be 1-D or 2-D, got shape {xp.shape}",
        code="fb.invalid",
    )


@dataclass(frozen=True)
class ConditionalLogitResult:
    """Chamberlain (1980) matched-pair conditional logistic regression result."""

    weights: NDArray[np.float64]
    standard_errors: NDArray[np.float64] | None
    hessian_condition_number: float | None
    pair_concordance: float
    conditional_log_likelihood: float
    conditional_nll: float
    initial_objective: float
    final_objective: float
    gradient_norm: float
    n_iterations: int
    converged: bool
    monotone_objective_verified: bool
    nuisance_penalty_value: float
    n_pairs: int
    n_features: int
    digest: str

    def score_pair(self, x_pos: Any, x_neg: Any) -> NDArray[np.float64]:
        """Return matched-pair linear score ``w^T (x_pos - x_neg)`` (shape ``(m,)`` or ``(1,)``)."""
        xp, xn = _coerce_pair_inputs(x_pos, x_neg, self.n_features)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            diff = xp - xn
        if not bool(np.all(np.isfinite(diff))):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit score_pair difference overflowed float64",
                code="fb.overflow",
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scores = _safe_matmul(diff, self.weights[:, None])[:, 0]
        if not bool(np.all(np.isfinite(scores))):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit score_pair overflowed float64",
                code="fb.overflow",
            )
        return _canon_array_f64(scores)

    def predict_pair_proba(self, x_pos: Any, x_neg: Any) -> NDArray[np.float64]:
        """Return matched-pair conditional probability ``sigmoid(w^T (x_pos - x_neg))``."""
        return _canon_array_f64(_sigmoid_f64(self.score_pair(x_pos, x_neg)))

    def to_json(self) -> dict[str, Any]:
        return {
            "conditional_log_likelihood": self.conditional_log_likelihood,
            "conditional_nll": self.conditional_nll,
            "converged": self.converged,
            "digest": self.digest,
            "final_objective": self.final_objective,
            "gradient_norm": self.gradient_norm,
            "hessian_condition_number": self.hessian_condition_number,
            "initial_objective": self.initial_objective,
            "monotone_objective_verified": self.monotone_objective_verified,
            "n_features": self.n_features,
            "n_iterations": self.n_iterations,
            "n_pairs": self.n_pairs,
            "nuisance_penalty_value": self.nuisance_penalty_value,
            "pair_concordance": self.pair_concordance,
            "standard_errors": (
                None if self.standard_errors is None else self.standard_errors.tolist()
            ),
            "weights": self.weights.tolist(),
        }


def matched_pair_conditional_logit_fit(
    X_pos: Any,
    X_neg: Any,
    *,
    nuisance_features: Any = None,
    nuisance_cov: Any = None,
    lam: float = 1.0,
    beta_nuisance: float = 0.0,
    sample_weights: Any = None,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> ConditionalLogitResult:
    """Exact Chamberlain (1980) conditional logistic regression for matched pairs ``(x_i+, x_i-)``.

    Cancels arbitrary unobserved pair-specific fixed effects ``u_i`` via exact differences
    ``D_i = x_i+ - x_i-`` and solves the penalized conditional negative log-likelihood via
    exact damped Newton-IRLS with Armijo backtracking line search.
    """
    lam_f = _check_nonneg_float(lam, "lam")
    beta_f = _check_nonneg_float(beta_nuisance, "beta_nuisance")
    iters = _check_pos_int(max_iter, "max_iter")
    tol_f = _check_pos_float(tol, "tol")

    xp = _as_2d_matrix(X_pos, "X_pos")
    xn = _as_2d_matrix(X_neg, "X_neg")
    if xp.shape != xn.shape:
        raise FeedbackError(
            f"X_pos shape {xp.shape} must match X_neg shape {xn.shape}",
            code="fb.invalid",
        )
    n_pairs, p = int(xp.shape[0]), int(xp.shape[1])

    if nuisance_features is not None and nuisance_cov is not None:
        raise FeedbackError(
            "provide at most one of nuisance_features or nuisance_cov",
            code="fb.invalid",
        )

    s_nuis: NDArray[np.float64] | None = None
    if nuisance_cov is not None:
        s_nuis = _validate_psd_cov(nuisance_cov, p, "nuisance_cov")
    elif nuisance_features is not None:
        z_arr = _as_2d_matrix(nuisance_features, "nuisance_features")
        if int(z_arr.shape[1]) != p:
            raise FeedbackError(
                f"nuisance_features has {int(z_arr.shape[1])} columns, expected {p}",
                code="fb.invalid",
            )
        m_z = int(z_arr.shape[0])
        z_u, z_exp, z_is_zero = _pivot_center_and_scale(z_arr, centered=False)
        if z_is_zero:
            s_nuis = np.zeros((p, p), dtype=np.float64)
        else:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                cov_zu = (z_u.T @ z_u) / float(m_z)
                cov_zu = 0.5 * (cov_zu + cov_zu.T)
            s_nuis = _scale_array_pow2(cov_zu, 2 * z_exp, "nuisance_features covariance")

    w_norm, total_weight = _validate_sample_weights(sample_weights, n_pairs)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff_mat = xp - xn
    if not bool(np.all(np.isfinite(diff_mat))):
        raise FeedbackError(
            "matched_pair_conditional_logit_fit pair differences overflowed float64",
            code="fb.overflow",
        )

    col_exps = _compute_balanced_col_exps(diff_mat, w_norm, lam_f, beta_f, s_nuis)
    d_u = np.empty((n_pairs, p), dtype=np.float64)
    lam_u = np.zeros(p, dtype=np.float64)
    for j in range(p):
        ej = int(col_exps[j])
        d_u[:, j] = _scale_array_pow2(
            diff_mat[:, j], -ej, "matched_pair_conditional_logit_fit scaled differences"
        )
        lam_u[j] = _scale_scalar_pow2(
            lam_f, -2 * ej, "matched_pair_conditional_logit_fit scaled lam"
        )

    beta_nuis_u = _scale_nuisance_matrix_balanced(s_nuis, beta_f, col_exps)
    reg_u = beta_nuis_u.copy()
    reg_u[np.diag_indices(p)] += lam_u

    def _eval_state(
        v_cur: NDArray[np.float64],
    ) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            eta = d_u @ v_cur
        if not bool(np.all(np.isfinite(eta))):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit scores overflowed float64",
                code="fb.overflow",
            )
        q_prob = _sigmoid_f64(-eta)
        p_prob = _sigmoid_f64(eta)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            losses = np.logaddexp(0.0, -eta)
            nll = float(math.fsum((w_norm * losses).tolist()))
            rv = reg_u @ v_cur
            reg_pen = 0.5 * float(math.fsum((v_cur * rv).tolist()))
            obj = _canonical_zero(nll + reg_pen)
            g_v = -(d_u.T @ (w_norm * q_prob)) + rv
        if not math.isfinite(obj) or not bool(np.all(np.isfinite(g_v))):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit objective overflowed float64",
                code="fb.overflow",
            )
        return obj, nll, g_v, eta, p_prob

    def _unscaled_grad_norm_v(g_v: NDArray[np.float64]) -> float:
        g_w = np.empty(p, dtype=np.float64)
        for j in range(p):
            g_w[j] = _scale_scalar_pow2(
                float(g_v[j]), int(col_exps[j]), "matched_pair_conditional_logit_fit gradient"
            )
        gn = _safe_fro_norm(g_w)
        if not math.isfinite(gn):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit gradient norm overflowed float64",
                code="fb.overflow",
            )
        return _canonical_zero(gn)

    def _exact_delta_obj_v(
        dv: NDArray[np.float64], g_v_c: NDArray[np.float64], p_c: NDArray[np.float64]
    ) -> float:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            d_eta = d_u @ dv
            if float(np.max(np.abs(d_eta))) > 50.0:
                return math.inf
            lin = float(math.fsum((g_v_c * dv).tolist()))
            q_c = 1.0 - p_c
            psi_neg = _bregman_psi_f64(-p_c * d_eta)
            psi_pos = _bregman_psi_f64(q_c * d_eta)
            breg = float(math.fsum((w_norm * np.log1p(q_c * psi_neg + p_c * psi_pos)).tolist()))
            reg_q = 0.5 * float(math.fsum((dv * (reg_u @ dv)).tolist()))
        return lin + breg + reg_q

    def _compute_hessian_v(eta: NDArray[np.float64]) -> NDArray[np.float64]:
        p_prob = _sigmoid_f64(eta)
        q_prob = _sigmoid_f64(-eta)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            weights_h = w_norm * p_prob * q_prob
            sw = np.sqrt(np.maximum(weights_h, 0.0))
            ds = d_u * sw[:, None]
            h_v = ds.T @ ds + reg_u
            h_v = 0.5 * (h_v + h_v.T)
        if not bool(np.all(np.isfinite(h_v))):
            raise FeedbackError(
                "matched_pair_conditional_logit_fit Hessian overflowed float64",
                code="fb.overflow",
            )
        return h_v

    v_cur = np.zeros(p, dtype=np.float64)
    obj_cur, nll_cur, g_v_cur, eta_cur, p_cur = _eval_state(v_cur)
    init_obj = obj_cur
    grad_norm = _unscaled_grad_norm_v(g_v_cur)
    init_grad_norm = grad_norm
    grad_pre_norm = _safe_fro_norm(g_v_cur)
    init_grad_pre_norm = grad_pre_norm

    max_feature_scale = float(np.max(np.abs(diff_mat)))
    d_u_scale = float(np.max(np.abs(d_u)))
    if 0.0 < max_feature_scale < 1.0 and init_grad_norm < 1.0:
        orig_scale = max(max_feature_scale, init_grad_norm)
        tol_eff = max(tol_f * orig_scale, 16.0 * _F64_EPS * orig_scale)
    else:
        tol_eff = tol_f

    if 0.0 < d_u_scale < 1.0 and init_grad_pre_norm < 1.0:
        pre_scale = max(d_u_scale, init_grad_pre_norm)
        tol_pre = max(tol_f * pre_scale, 16.0 * _F64_EPS * pre_scale)
    else:
        tol_pre = tol_f * max(1.0, init_grad_pre_norm)

    log2_amp_max = max(0.0, float(int(np.max(col_exps)))) if p > 0 else 0.0
    unscaled_floor_exceeds_tol = (log2_amp_max + math.log2(256.0 * _F64_EPS)) >= math.log2(tol_f)

    def _is_converged_v(gn: float, gp: float) -> bool:
        if gn <= tol_eff:
            return True
        return unscaled_floor_exceeds_tol and gp <= tol_pre

    history: list[float] = [obj_cur]
    n_iter_done = 0

    if not _is_converged_v(grad_norm, grad_pre_norm):
        for _ in range(iters):
            h_v = _compute_hessian_v(eta_cur)
            step: NDArray[np.float64] | None = None
            h_scale = max(1.0, float(np.trace(h_v)) / float(p))
            for jitter in (0.0, 1e-12, 1e-9, 1e-6, 1e-3):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    h_try = h_v if jitter == 0.0 else h_v + (jitter * h_scale) * np.eye(p)
                try:
                    chol_h = np.linalg.cholesky(h_try)
                    y_sol = np.linalg.solve(chol_h, -g_v_cur)
                    step = np.linalg.solve(chol_h.T, y_sol)
                    break
                except np.linalg.LinAlgError:
                    continue
            if step is None or not bool(np.all(np.isfinite(step))):
                step = -g_v_cur.copy()

            g_max_v = float(np.max(np.abs(g_v_cur)))
            s_max_v = float(np.max(np.abs(step)))
            if g_max_v == 0.0:
                break
            if s_max_v > 0.0:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    slope_unit = float(math.fsum(((g_v_cur / g_max_v) * (step / s_max_v)).tolist()))
            else:
                slope_unit = 0.0
            if not math.isfinite(slope_unit) or slope_unit >= 0.0:
                step = -g_v_cur.copy()
                s_max_v = g_max_v
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    slope_unit = float(math.fsum(((g_v_cur / g_max_v) * (step / s_max_v)).tolist()))
            if slope_unit >= 0.0:
                break
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                slope = float(math.fsum((g_v_cur * step).tolist()))

            obj_ulp = 16.0 * _F64_EPS * max(1.0, abs(obj_cur))
            alpha_ls = 1.0
            accepted = False
            for _ls in range(45):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    dv = alpha_ls * step
                    v_try = v_cur + dv
                try:
                    o_try, nll_try, g_try, eta_try, p_try = _eval_state(v_try)
                    gn_try = _unscaled_grad_norm_v(g_try)
                except FeedbackError:
                    alpha_ls *= 0.5
                    continue
                gp_try = _safe_fro_norm(g_try)
                if o_try <= obj_cur + 1e-4 * alpha_ls * slope and o_try <= obj_cur:
                    accepted = True
                elif o_try <= obj_cur + obj_ulp:
                    dj = _exact_delta_obj_v(dv, g_v_cur, p_cur)
                    if dj <= 0.0 and (gp_try < grad_pre_norm or gn_try < grad_norm or dj < 0.0):
                        o_try = min(obj_cur, o_try)
                        accepted = True
                if accepted:
                    v_cur = v_try
                    obj_cur = o_try
                    nll_cur = nll_try
                    g_v_cur = g_try
                    eta_cur = eta_try
                    p_cur = p_try
                    grad_norm = gn_try
                    grad_pre_norm = gp_try
                    break
                alpha_ls *= 0.5

            if not accepted:
                break
            n_iter_done += 1
            history.append(obj_cur)
            if _is_converged_v(grad_norm, grad_pre_norm):
                break

    converged = _is_converged_v(grad_norm, grad_pre_norm)
    monotone_ok = all(history[t + 1] <= history[t] for t in range(len(history) - 1))

    # Map scaled v back to original w
    w_orig = np.empty(p, dtype=np.float64)
    for j in range(p):
        w_orig[j] = _scale_scalar_pow2(
            float(v_cur[j]), -int(col_exps[j]), "matched_pair_conditional_logit_fit weights"
        )
    w_orig = _canon_array_f64(w_orig)

    # Exact final Hessian, standard errors sqrt(diag((n_w * H)^{-1})), and condition number
    h_final_v = _compute_hessian_v(eta_cur)
    eigs_hv, vecs_hv = np.linalg.eigh(h_final_v)
    e_hv_max = float(np.max(eigs_hv)) if p > 0 else 0.0
    e_hv_min = float(np.min(eigs_hv)) if p > 0 else 0.0
    hv_tol = max(p, 1) * _F64_EPS * max(e_hv_max, 0.0)

    std_errs: NDArray[np.float64] | None = None
    if e_hv_max > 0.0 and e_hv_min > hv_tol:
        inv_hv = (vecs_hv / eigs_hv[None, :]) @ vecs_hv.T
        diag_inv = np.maximum(np.diag(inv_hv), 0.0)
        se_arr = np.empty(p, dtype=np.float64)
        se_ok = True
        log_nw = math.log(total_weight)
        for j in range(p):
            dj = float(diag_inv[j])
            if dj <= 0.0:
                se_arr[j] = 0.0
            else:
                log_se = 0.5 * (math.log(dj) - log_nw) - float(int(col_exps[j])) * math.log(2.0)
                if log_se > _LOG_MAX_F64:
                    se_ok = False
                    break
                se_arr[j] = 0.0 if log_se < -745.0 else _canonical_zero(math.exp(log_se))
        if se_ok:
            std_errs = _canon_array_f64(se_arr)

    # Unscaled Hessian condition number (scale-safe via uniform shift by max column exponent)
    hess_cond: float | None = None
    if e_hv_max > 0.0 and e_hv_min > hv_tol:
        max_ce = int(np.max(col_exps))
        rel_exps = col_exps - max_ce
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shift_mat = rel_exps[:, None] + rel_exps[None, :]
            valid_s = shift_mat >= -1074
            h_rel = np.where(valid_s, np.ldexp(h_final_v, np.where(valid_s, shift_mat, 0)), 0.0)
            h_rel = 0.5 * (h_rel + h_rel.T)
        if bool(np.all(np.isfinite(h_rel))):
            eigs_hr = np.linalg.eigvalsh(h_rel)
            er_max = float(np.max(eigs_hr))
            er_min = float(np.min(eigs_hr))
            if er_max > 0.0 and er_min > max(p, 1) * _F64_EPS * er_max:
                cond_val = er_max / er_min
                if math.isfinite(cond_val):
                    hess_cond = _canonical_zero(max(1.0, cond_val))

    concordance = _canonical_zero(float(math.fsum((w_norm * (eta_cur > 0.0)).tolist())))
    cond_nll = _canonical_zero(nll_cur)
    if cond_nll == 0.0:
        cond_ll = 0.0
    else:
        log_ll_mag = math.log(cond_nll) + math.log(total_weight)
        if log_ll_mag > _LOG_MAX_F64:
            raise FeedbackError(
                "matched_pair_conditional_logit_fit log-likelihood overflowed float64",
                code="fb.overflow",
            )
        cond_ll = _canonical_zero(0.0 if log_ll_mag < -745.0 else -math.exp(log_ll_mag))
    nuis_pen_val = _compute_nuisance_quad_half(w_orig[:, None], s_nuis)

    payload: dict[str, Any] = {
        "conditional_log_likelihood": cond_ll,
        "conditional_nll": cond_nll,
        "converged": converged,
        "final_objective": _canonical_zero(obj_cur),
        "gradient_norm": grad_norm,
        "hessian_condition_number": hess_cond,
        "initial_objective": _canonical_zero(init_obj),
        "monotone_objective_verified": monotone_ok,
        "n_features": p,
        "n_iterations": n_iter_done,
        "n_pairs": n_pairs,
        "nuisance_penalty_value": nuis_pen_val,
        "pair_concordance": concordance,
        "standard_errors": None if std_errs is None else std_errs.tolist(),
        "weights": w_orig.tolist(),
    }
    return ConditionalLogitResult(
        weights=w_orig,
        standard_errors=std_errs,
        hessian_condition_number=hess_cond,
        pair_concordance=concordance,
        conditional_log_likelihood=cond_ll,
        conditional_nll=cond_nll,
        initial_objective=_canonical_zero(init_obj),
        final_objective=_canonical_zero(obj_cur),
        gradient_norm=grad_norm,
        n_iterations=n_iter_done,
        converged=converged,
        monotone_objective_verified=monotone_ok,
        nuisance_penalty_value=nuis_pen_val,
        n_pairs=n_pairs,
        n_features=p,
        digest=canonical_digest(payload),
    )


# ----------------------------------------- 10. Inductive N=1 Class-Null-Space Confounder Centering


def _pivot_col_means(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute column means via per-column power-of-2 pivot shifting with zero constant drift."""
    n, d = int(mat.shape[0]), int(mat.shape[1])
    col_mean = np.zeros(d, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(d):
            col = mat[:, j]
            c_max = float(np.max(np.abs(col)))
            if c_max == 0.0:
                continue
            _, e_col = math.frexp(c_max)
            col_s = np.ldexp(col, -e_col)
            pivot = float(col_s[0])
            delta = col_s - pivot
            d_max = float(np.max(np.abs(delta)))
            col_s_max = float(np.max(np.abs(col_s)))
            if d_max <= 16.0 * _F64_EPS * max(1.0, col_s_max):
                col_mean[j] = _canonical_zero(float(col[0]))
                continue
            m0 = float(math.fsum(delta.tolist())) / float(n)
            r0 = delta - m0
            m1 = float(math.fsum(r0.tolist())) / float(n)
            col_mean[j] = _scale_scalar_pow2(pivot + m0 + m1, e_col, "confounder column mean")
    return _canon_array_f64(col_mean)


def _uniform_pivot_scale(
    mat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], int, bool, NDArray[np.float64]]:
    """Pivot-shift each column in its own power-of-2 scale to zero out non-dyadic and 1-ULP
    constants without suppressing smaller active columns, then scale all active centered
    columns uniformly by a single power of 2 so Euclidean orthogonality is preserved exactly.

    Returns ``(mat_u, scale_exp, is_zero, col_mean_orig)``.
    """
    n, d = int(mat.shape[0]), int(mat.shape[1])
    col_mean = np.zeros(d, dtype=np.float64)
    col_units: list[NDArray[np.float64] | None] = [None] * d
    col_exps: list[int] = [0] * d
    active_cols: list[int] = []

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(d):
            col = mat[:, j]
            c_max = float(np.max(np.abs(col)))
            if c_max == 0.0:
                continue
            _, e_col = math.frexp(c_max)
            col_s = np.ldexp(col, -e_col)
            pivot = float(col_s[0])
            delta = col_s - pivot
            d_max = float(np.max(np.abs(delta)))
            col_s_max = float(np.max(np.abs(col_s)))
            if d_max <= 16.0 * _F64_EPS * max(1.0, col_s_max):
                col_mean[j] = _canonical_zero(float(col[0]))
                continue
            m0 = float(math.fsum(delta.tolist())) / float(n)
            r0 = delta - m0
            m1 = float(math.fsum(r0.tolist())) / float(n)
            col_c_s = r0 - m1
            col_mean[j] = _scale_scalar_pow2(pivot + m0 + m1, e_col, "confounder column mean")
            cc_max = float(np.max(np.abs(col_c_s)))
            if cc_max == 0.0:
                continue
            _, e_d = math.frexp(cc_max)
            col_units[j] = np.ldexp(col_c_s, -e_d)
            col_exps[j] = e_col + e_d
            active_cols.append(j)

    col_mean = _canon_array_f64(col_mean)
    if not active_cols:
        return np.zeros((n, d), dtype=np.float64), 0, True, col_mean

    scale_exp = max(col_exps[j] for j in active_cols)
    mat_u = np.zeros((n, d), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        for j in active_cols:
            cu = col_units[j]
            assert cu is not None
            shift = col_exps[j] - scale_exp
            if shift >= -1074:
                mat_u[:, j] = np.ldexp(cu, shift)
    return _canon_array_f64(mat_u), scale_exp, False, col_mean


@dataclass(frozen=True)
class ConfounderCenteringResult:
    """Inductive ``N = 1`` class-null-space virtual confounder centering operator."""

    operator: NDArray[np.float64]
    confounder_mean: NDArray[np.float64]
    class_signal_basis: NDArray[np.float64]
    class_signal_dim: int
    ridge_lam: float
    class_signal_preservation_error: float
    within_class_confounder_variance_removed: float
    n_samples: int
    n_features: int
    n_confounders: int
    n_classes: int
    digest: str

    def transform(self, X_new: Any, confounder_new: Any) -> NDArray[np.float64]:
        """Inductively remove confounder variation in the class-mean null space:
        ``x_clean = x_new - (z_new - z_bar) @ A``.

        Supports both single-sample 1-D inputs ``((p,), (q,))`` and 2-D batches
        ``((m, p), (m, q))``.
        """
        x_arr = _to_f64_array(X_new, "X_new")
        z_arr = _to_f64_array(confounder_new, "confounder_new")

        if x_arr.ndim == 1:
            if int(x_arr.shape[0]) != self.n_features:
                raise FeedbackError(
                    f"X_new length ({int(x_arr.shape[0])}) must match n_features "
                    f"({self.n_features})",
                    code="fb.invalid",
                )
            if z_arr.ndim == 1 and int(z_arr.shape[0]) == self.n_confounders:
                z_2d = z_arr[None, :]
            else:
                raise FeedbackError(
                    f"for 1-D X_new, confounder_new must be 1-D of length {self.n_confounders}, "
                    f"got shape {z_arr.shape}",
                    code="fb.invalid",
                )
            x_2d = x_arr[None, :]
            is_1d = True
        elif x_arr.ndim == 2:
            if int(x_arr.shape[0]) < 1 or int(x_arr.shape[1]) != self.n_features:
                raise FeedbackError(
                    f"X_new shape {x_arr.shape} must have >= 1 row and {self.n_features} features",
                    code="fb.invalid",
                )
            m = int(x_arr.shape[0])
            if (
                z_arr.ndim == 2
                and int(z_arr.shape[0]) == m
                and int(z_arr.shape[1]) == self.n_confounders
            ):
                z_2d = z_arr
            elif z_arr.ndim == 1 and int(z_arr.shape[0]) == m and self.n_confounders == 1:
                z_2d = z_arr[:, None]
            else:
                raise FeedbackError(
                    f"confounder_new must have shape ({m}, {self.n_confounders}), "
                    f"got {z_arr.shape}",
                    code="fb.invalid",
                )
            x_2d = x_arr
            is_1d = False
        else:
            raise FeedbackError(
                f"X_new must be 1-D or 2-D, got shape {x_arr.shape}",
                code="fb.invalid",
            )

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            z_centered = z_2d - self.confounder_mean[None, :]
        if not bool(np.all(np.isfinite(z_centered))):
            raise FeedbackError(
                "null_space_confounder_center transform confounder centering overflowed float64",
                code="fb.overflow",
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            active_rows = np.any(self.operator != 0.0, axis=1)
            if bool(np.any(active_rows)):
                corr = _safe_matmul(z_centered[:, active_rows], self.operator[active_rows])
            else:
                corr = np.zeros_like(x_2d)
            out_2d = x_2d - corr
        if not bool(np.all(np.isfinite(out_2d))):
            raise FeedbackError(
                "null_space_confounder_center transform overflowed float64",
                code="fb.overflow",
            )
        out_2d = _canon_array_f64(out_2d)
        return out_2d[0] if is_1d else out_2d

    def to_json(self) -> dict[str, Any]:
        return {
            "class_signal_basis": self.class_signal_basis.tolist(),
            "class_signal_dim": self.class_signal_dim,
            "class_signal_preservation_error": self.class_signal_preservation_error,
            "confounder_mean": self.confounder_mean.tolist(),
            "digest": self.digest,
            "n_classes": self.n_classes,
            "n_confounders": self.n_confounders,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "operator": self.operator.tolist(),
            "ridge_lam": self.ridge_lam,
            "within_class_confounder_variance_removed": (
                self.within_class_confounder_variance_removed
            ),
        }


def null_space_confounder_center(
    X: Any,
    y: Any,
    confounder_features: Any,
    *,
    ridge_lam: float | None = None,
) -> ConfounderCenteringResult:
    """Construct an inductive ``N = 1`` linear confounder-centering operator ``A`` in the
    exact orthogonal complement (null space) of the between-class mean signal subspace.

    Single test samples ``(x_new, z_new)`` are transformed inductively via
    ``x_clean = x_new - (z_new - z_bar) @ A`` with zero transductive peeking and exact
    preservation of all linear between-class mean projections ``U_cls``.
    """
    x_arr = _as_2d_matrix(X, "X")
    n, p = int(x_arr.shape[0]), int(x_arr.shape[1])
    y_idx, classes_tuple = _as_class_labels(y, "y", n)
    c_num = len(classes_tuple)

    z_raw = _to_f64_array(confounder_features, "confounder_features")
    if z_raw.ndim == 1:
        if int(z_raw.shape[0]) != n:
            raise FeedbackError(
                f"confounder_features length ({int(z_raw.shape[0])}) must match X rows ({n})",
                code="fb.invalid",
            )
        z_arr = z_raw[:, None]
    elif z_raw.ndim == 2:
        if int(z_raw.shape[0]) != n or int(z_raw.shape[1]) < 1:
            raise FeedbackError(
                f"confounder_features shape {z_raw.shape} must have {n} rows and >= 1 column",
                code="fb.invalid",
            )
        z_arr = z_raw
    else:
        raise FeedbackError(
            f"confounder_features must be 1-D or 2-D, got shape {z_raw.shape}",
            code="fb.invalid",
        )
    q = int(z_arr.shape[1])

    lam_orig: float | None = None
    if ridge_lam is not None:
        lam_orig = _check_nonneg_float(ridge_lam, "ridge_lam")

    x_u, exp_x, x_is_zero, _ = _uniform_pivot_scale(x_arr)
    z_mean = _pivot_col_means(z_arr)

    # 1. Orthonormal basis U_cls for the between-class mean subspace span{mu_c - mu_bar}
    if x_is_zero:
        u_cls = np.zeros((p, 0), dtype=np.float64)
        r_c = 0
        x_w_u = np.zeros((n, p), dtype=np.float64)
    else:
        mu_x_u = np.zeros((c_num, p), dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for c_i in range(c_num):
                xc = x_u[y_idx == c_i]
                piv_x = xc[0]
                dx = xc - piv_x[None, :]
                m0 = np.mean(dx, axis=0)
                m1 = np.mean(dx - m0[None, :], axis=0)
                mu_x_u[c_i] = piv_x + m0 + m1
            mu_bar_u = np.mean(mu_x_u, axis=0, keepdims=True)
            m_centered = mu_x_u - mu_bar_u
        u_m, sv_m, _ = np.linalg.svd(m_centered, full_matrices=False)
        sv_max = float(sv_m[0]) if sv_m.size > 0 else 0.0
        tol_m = max(max(c_num, p) * _F64_EPS * sv_max, 16.0 * max(n, p) * _F64_EPS)
        r_c_raw = min(int(np.sum(sv_m > tol_m)) if sv_max > tol_m else 0, c_num - 1, p)
        if r_c_raw == 0:
            u_cls = np.zeros((p, 0), dtype=np.float64)
            r_c = 0
        else:
            # Construct right singular vectors strictly in the row space of m_centered via
            # M^T (U / S) followed by two-pass Modified Gram-Schmidt so exact-zero and
            # tiny-scale feature columns never absorb right-Householder cross-column noise.
            cols_u: list[NDArray[np.float64]] = []
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                v_raw = m_centered.T @ (u_m[:, :r_c_raw] / sv_m[:r_c_raw][None, :])
                for k in range(r_c_raw):
                    vk = v_raw[:, k].copy()
                    for _ in range(2):
                        for q_prev in cols_u:
                            proj = float(math.fsum((q_prev * vk).tolist()))
                            vk = vk - proj * q_prev
                    nrm = _safe_fro_norm(vk)
                    if nrm > 0.0 and math.isfinite(nrm):
                        cols_u.append(vk / nrm)
            u_cls = (
                _canon_array_f64(np.column_stack(cols_u))
                if cols_u
                else np.zeros((p, 0), dtype=np.float64)
            )
            r_c = int(u_cls.shape[1])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            x_w_u = x_u - mu_x_u[y_idx]

    # 2. Within-class confounder residuals Z_w = Z - z_bar_{y} via per-class per-column
    #    pivot centering scaled onto one uniform power-of-2 exponent exp_zw.
    z_w_u, exp_zw, zw_is_zero = _within_class_pivot_scale(z_arr, y_idx, c_num)

    # 3. Fit ridge confounder map B_u = (Z_w_u^T Z_w_u + lam_u I_q)^{-1} Z_w_u^T X_w_u via SVD
    #    on active within-class confounder columns so class-collinear and constant columns
    #    produce exact zero operator rows without suppressing smaller active confounders.
    active_z_mask = np.any(z_w_u != 0.0, axis=0)
    q_active = int(np.sum(active_z_mask))
    if zw_is_zero or q_active == 0:
        u_z = np.zeros((n, 0), dtype=np.float64)
        s_z = np.zeros(0, dtype=np.float64)
        vt_z_act = np.zeros((0, 0), dtype=np.float64)
        s_z_max = 0.0
        tol_z = 0.0
        has_zw_signal = False
        tr_zw_u = 0.0
    else:
        z_w_act = z_w_u[:, active_z_mask]
        u_z, s_z, vt_z_act = np.linalg.svd(z_w_act, full_matrices=False)
        s_z_max = float(s_z[0]) if s_z.size > 0 else 0.0
        tol_z = max(max(n, q_active) * _F64_EPS * s_z_max, 16.0 * max(n, q_active) * _F64_EPS)
        has_zw_signal = s_z_max > tol_z
        tr_zw_u = float(math.fsum((s_z * s_z).tolist())) if has_zw_signal else 0.0

    if lam_orig is None:
        lam_u = (1e-4 * tr_zw_u / float(max(1, q_active))) if tr_zw_u > 0.0 else 1e-4
        if not has_zw_signal:
            lam_rep = _canonical_zero(lam_u)
        else:
            log_lrep = math.log(lam_u) + 2.0 * float(exp_zw) * math.log(2.0)
            if log_lrep > _LOG_MAX_F64:
                lam_rep = sys.float_info.max
            elif log_lrep < -745.0:
                lam_rep = 0.0
            else:
                lam_rep = _canonical_zero(math.exp(log_lrep))
        use_lam_u = True
    else:
        lam_rep = _canonical_zero(lam_orig)
        use_lam_u = False
        lam_u = 0.0

    r_z = int(s_z.size)
    factors = np.zeros(r_z, dtype=np.float64)
    if has_zw_signal:
        if use_lam_u:
            for j in range(r_z):
                sj = float(s_z[j])
                if sj > tol_z:
                    factors[j] = sj / (sj * sj + lam_u)
        else:
            assert lam_orig is not None
            if lam_orig == 0.0:
                for j in range(r_z):
                    sj = float(s_z[j])
                    if sj > tol_z:
                        factors[j] = 1.0 / sj
            else:
                log_lam = math.log(lam_orig)
                log_2z = float(exp_zw) * math.log(2.0)
                for j in range(r_z):
                    sj = float(s_z[j])
                    if sj <= tol_z:
                        continue
                    log_s_orig = math.log(sj) + log_2z
                    diff_l = log_lam - 2.0 * log_s_orig
                    if diff_l <= 0.0:
                        log_inv_s = -log_s_orig - (
                            0.0 if diff_l < -745.0 else math.log1p(math.exp(diff_l))
                        )
                    else:
                        log_inv_s = (
                            log_s_orig
                            - log_lam
                            - (0.0 if diff_l > 745.0 else math.log1p(math.exp(-diff_l)))
                        )
                    # Convert factor back to Z_w_u coordinates: factor_u = factor_orig * 2**exp_zw
                    log_fu = log_inv_s + log_2z
                    if log_fu > _LOG_MAX_F64:
                        raise FeedbackError(
                            "null_space_confounder_center ridge factor overflowed float64",
                            code="fb.overflow",
                        )
                    factors[j] = 0.0 if log_fu < -745.0 else math.exp(log_fu)

    if x_is_zero or (not has_zw_signal) or r_c >= p:
        a_u = np.zeros((q, p), dtype=np.float64)
        a_orig = np.zeros((q, p), dtype=np.float64)
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            uz_t_xw = u_z.T @ x_w_u
            b_act_u = vt_z_act.T @ (factors[:, None] * uz_t_xw)
            if r_c > 0:
                # Double Gram-Schmidt projection onto exact orthogonal complement of U_cls
                a_act_u = b_act_u - (b_act_u @ u_cls) @ u_cls.T
                a_act_u = a_act_u - (a_act_u @ u_cls) @ u_cls.T
            else:
                a_act_u = b_act_u
        a_u = np.zeros((q, p), dtype=np.float64)
        a_u[active_z_mask] = a_act_u
        a_orig = _scale_array_pow2(a_u, exp_x - exp_zw, "null_space_confounder_center operator")

    # 4. Exact diagnostics
    # (a) Class-signal preservation error:
    #     max_c ||(mu_c_after - mu_c_before) U_cls||_2 / max(1, ||mu_c||_2)
    pres_err = 0.0
    if r_c > 0 and not x_is_zero and has_zw_signal and float(np.max(np.abs(a_orig))) > 0.0:
        a_act_orig = a_orig[active_z_mask]
        # Compute per-class original means for normalization denominator max(1, ||mu_c||_2)
        for c_i in range(c_num):
            xc_orig = x_arr[y_idx == c_i]
            mu_c_orig = _safe_col_mean(xc_orig).reshape(p)
            mu_c_norm = _safe_fro_norm(mu_c_orig)
            denom_c = max(1.0, mu_c_norm) if math.isfinite(mu_c_norm) else math.inf
            # Exact shift in class mean: -(zbar_c - z_bar) @ A (inactive rows of A are 0)
            zc_orig = z_arr[y_idx == c_i]
            zbar_c_orig = _safe_col_mean(zc_orig).reshape(q)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                dz_c = zbar_c_orig[active_z_mask] - z_mean[active_z_mask]
            shift_c = _safe_matmul(dz_c.reshape(1, q_active), a_act_orig)
            proj_c = _safe_matmul(shift_c, u_cls)
            err_num = _safe_fro_norm(proj_c)
            if math.isfinite(err_num) and math.isfinite(denom_c) and denom_c > 0.0:
                pres_err = max(pres_err, err_num / denom_c)
    pres_err = _canonical_zero(pres_err)

    # (b) Fraction of confounder-explained within-class variance removed by actual returned operator
    var_removed = 0.0
    if not x_is_zero and has_zw_signal and float(np.max(np.abs(a_orig))) > 0.0:
        nz_z = s_z > tol_z
        if bool(np.any(nz_z)):
            u_z_act = u_z[:, nz_z]
            shift_back = exp_zw - exp_x
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if shift_back == 0:
                    a_eff_u = a_orig
                else:
                    s1 = shift_back // 2
                    s2 = shift_back - s1
                    a_eff_u = np.ldexp(np.ldexp(a_orig, s1), s2)
                if not bool(np.all(np.isfinite(a_eff_u))):
                    a_eff_u = a_u
                proj_before = u_z_act.T @ x_w_u
                v_before = float(math.fsum((proj_before * proj_before).ravel().tolist()))
                if v_before > 0.0:
                    x_w_after_u = x_w_u - z_w_u[:, active_z_mask] @ a_eff_u[active_z_mask]
                    proj_after = u_z_act.T @ x_w_after_u
                    v_after = float(math.fsum((proj_after * proj_after).ravel().tolist()))
                    var_removed = max(0.0, min(1.0, 1.0 - (v_after / v_before)))
    var_removed = _canonical_zero(var_removed)

    payload: dict[str, Any] = {
        "class_signal_basis": u_cls.tolist(),
        "class_signal_dim": r_c,
        "class_signal_preservation_error": pres_err,
        "confounder_mean": z_mean.tolist(),
        "n_classes": c_num,
        "n_confounders": q,
        "n_features": p,
        "n_samples": n,
        "operator": a_orig.tolist(),
        "ridge_lam": lam_rep,
        "within_class_confounder_variance_removed": var_removed,
    }
    return ConfounderCenteringResult(
        operator=a_orig,
        confounder_mean=z_mean,
        class_signal_basis=u_cls,
        class_signal_dim=r_c,
        ridge_lam=lam_rep,
        class_signal_preservation_error=pres_err,
        within_class_confounder_variance_removed=var_removed,
        n_samples=n,
        n_features=p,
        n_confounders=q,
        n_classes=c_num,
        digest=canonical_digest(payload),
    )
