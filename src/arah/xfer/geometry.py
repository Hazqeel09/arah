"""Automatic attention-sink and geometric cleanliness preflight audit (XFER.1).

Provides representation-geometry diagnostics before fitting cross-model alignment maps:

* **Participation Ratio (effective rank):** ``PR = (sum sigma_i^2)^2 / sum sigma_i^4`` on
  centered states, detecting collapsed 1-D attention-sink needles (``PR < 2.0``);
* **Entity Superposition Interference:** mean off-diagonal absolute cosine similarity among
  centered entity representations;
* **Debiased Linear CKA** (unbiased HSIC estimator for ``N >= 4``) together with a
  **CKA-vs-Direct-Transfer Decoupling Warning** flagging high CKA accompanied by large
  unaligned MSE ``||X_c - Y_c||_F^2 / ||Y_c||_F^2``;
* **Native MLP Neuron Selectivity:** per-neuron peak-to-RMS ratio and top-5% energy
  concentration on centered intermediate keys.

All SVD, norm, and CKA computations use power-of-2 exponent rescaling so extreme scales
(``1e200``, ``1e-200``, ``1e308``) never overflow, underflow spuriously, or emit
``RuntimeWarning``. Off-POSIX safe (zero eager imports of ``arah.store``, ``fcntl``, or
``torch``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import XferError

__all__ = [
    "GeometricCleanlinessReport",
    "audit_geometric_cleanliness",
]

_F64_EPS = 2.220446049250313e-16
_LOG_MAX_F64 = math.log(sys.float_info.max)


# --------------------------------------------------------------------------- Shared numerical utils


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _pow2_scale(max_abs: float) -> float:
    """Return an exact power-of-2 scale ``2^k`` so dividing by it shifts only exponents."""
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return math.ldexp(1.0, clamped)


def _check_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise XferError(
            f"{name} must be a str, got {type(value).__name__}",
            code="xfer.invalid",
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise XferError(
            f"{name} contains a lone UTF-16 surrogate and cannot be encoded as UTF-8",
            code="xfer.invalid",
        ) from None
    if not allow_empty and not value.strip():
        raise XferError(f"{name} must be a non-empty str", code="xfer.invalid")
    return value


def _check_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise XferError(
            f"{name} must be a bool, got {type(value).__name__}",
            code="xfer.invalid",
        )
    return value


def _check_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise XferError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code="xfer.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise XferError(f"{name} overflows float64, got {value!r}", code="xfer.overflow") from exc
    if not math.isfinite(out):
        raise XferError(f"{name} must be finite, got {value!r}", code="xfer.nonfinite")
    return _canonical_zero(out)


def _check_nonneg_float(value: object, name: str) -> float:
    x = _check_finite_float(value, name)
    if x < 0.0:
        raise XferError(f"{name} must be >= 0, got {x!r}", code="xfer.invalid")
    return x


def _check_pos_float(value: object, name: str) -> float:
    x = _check_finite_float(value, name)
    if x <= 0.0:
        raise XferError(f"{name} must be > 0, got {x!r}", code="xfer.invalid")
    return x


def _check_unit_float(value: object, name: str) -> float:
    x = _check_finite_float(value, name)
    if not (0.0 <= x <= 1.0):
        raise XferError(f"{name} must lie in [0, 1], got {x!r}", code="xfer.invalid")
    return x


def _check_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise XferError(
            f"{name} must be an int, got {type(value).__name__}",
            code="xfer.invalid",
        )
    n = int(value)
    if min_value is not None and n < min_value:
        raise XferError(f"{name} must be >= {min_value}, got {n!r}", code="xfer.invalid")
    if max_value is not None and n > max_value:
        raise XferError(f"{name} must be <= {max_value}, got {n!r}", code="xfer.invalid")
    return n


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        return bool(obj.dtype == torch_mod.bool)
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_f64_array(
    values: object,
    name: str,
    *,
    allow_empty: bool = False,
) -> NDArray[np.float64]:
    """Validate and copy a numeric array/sequence/tensor to contiguous float64."""
    if isinstance(values, str | bytes):
        raise XferError(
            f"{name} must be a numeric array/sequence/tensor, got {type(values).__name__}",
            code="xfer.invalid",
        )
    if _contains_bool(values):
        raise XferError(f"{name} must not contain bool values", code="xfer.invalid")

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(values, torch_mod.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch_mod.bool or t.is_complex():
            raise XferError(
                f"{name} must be real numeric (not bool/complex), got {t.dtype}",
                code="xfer.invalid",
            )
        if t.ndim == 0:
            raise XferError(f"{name} must not be a 0-D scalar tensor", code="xfer.invalid")
        arr = t.to(torch_mod.float64).numpy().copy()
    else:
        try:
            raw = np.asarray(values)
        except (ValueError, TypeError) as exc:
            raise XferError(
                f"{name} could not be converted to a numeric array: {exc}",
                code="xfer.invalid",
            ) from exc
        if raw.ndim == 0:
            raise XferError(f"{name} must not be a 0-D scalar array", code="xfer.invalid")
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise XferError(
                f"{name} must contain finite real numeric values, got dtype {raw.dtype}",
                code="xfer.invalid",
            )
        try:
            arr = raw.astype(np.float64, copy=True)
        except (ValueError, TypeError, OverflowError) as exc:
            raise XferError(
                f"{name} overflows or cannot convert to float64: {exc}",
                code="xfer.overflow",
            ) from exc

    if arr.size == 0 and not allow_empty:
        raise XferError(f"{name} must be non-empty", code="xfer.invalid")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise XferError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="xfer.nonfinite",
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_2d_matrix(
    values: object,
    name: str,
    *,
    min_rows: int = 1,
    min_cols: int = 1,
    allow_zero_cols: bool = False,
) -> NDArray[np.float64]:
    arr = _to_f64_array(values, name, allow_empty=allow_zero_cols)
    eff_min_cols = 0 if allow_zero_cols else min_cols
    if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < eff_min_cols:
        raise XferError(
            f"{name} must be a 2-D matrix with >= {min_rows} row(s) and >= {eff_min_cols} col(s), "
            f"got shape {arr.shape}",
            code="xfer.invalid",
        )
    return arr


def _freeze_array(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a contiguous read-only float64 copy with canonical +0.0."""
    out = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype=np.float64).copy()
    out.flags.writeable = False
    return out


def _center_scaled(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Center rows of ``arr`` in power-of-2 scaled coordinates.

    Returns ``(x_unit, mu_orig, total_scale)`` where:
    * ``mu_orig`` is the exact column mean of ``arr`` (shape ``(d,)``, guaranteed finite);
    * ``x_unit`` is centered with ``max(|x_unit|) in [1.0, 2.0)`` (or all zeros if constant);
    * ``arr - mu_orig == total_scale * x_unit`` up to power-of-2 exponent shifts.
    """
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs == 0.0:
        d = int(arr.shape[1])
        return np.zeros_like(arr), np.zeros(d, dtype=np.float64), 0.0
    s0 = _pow2_scale(max_abs)
    arr_s = arr / s0
    mu_s = np.mean(arr_s, axis=0)
    mu_orig = mu_s * s0
    mu_orig = np.where(mu_orig == 0.0, 0.0, mu_orig)
    c_s = arr_s - mu_s[None, :]
    c_max = float(np.max(np.abs(c_s)))
    if c_max == 0.0:
        return np.zeros_like(arr), mu_orig, 0.0
    s1 = _pow2_scale(c_max)
    # Check if s0 * s1 overflows/underflows float64; keep log-exact scale when possible.
    _, e0 = math.frexp(s0)
    _, e1 = math.frexp(s1)
    total_exp = (e0 - 1) + (e1 - 1)
    if -1022 <= total_exp <= 1023:
        total_scale = math.ldexp(1.0, total_exp)
        return c_s / s1, mu_orig, total_scale
    # Extreme cancellation/expansion edge case: stay in s0 scale directly
    return c_s, mu_orig, s0


def _safe_fro_norm(arr: NDArray[np.float64]) -> float:
    """Frobenius norm using power-of-2 scaling without squaring overflow/underflow."""
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    s = _pow2_scale(max_abs)
    scaled = arr / s
    norm_s = math.sqrt(math.fsum((scaled * scaled).ravel().tolist()))
    log_norm = math.log(s) + math.log(norm_s)
    if log_norm > _LOG_MAX_F64:
        return math.inf
    return _canonical_zero(s * norm_s)


def _safe_fro_norm_log(arr: NDArray[np.float64]) -> tuple[float, float]:
    """Return ``(norm_unit, log_scale)`` such that ``||arr||_F = norm_unit * exp(log_scale)``."""
    if arr.size == 0:
        return 0.0, 0.0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return 0.0, 0.0
    s = _pow2_scale(max_abs)
    scaled = arr / s
    norm_s = math.sqrt(math.fsum((scaled * scaled).ravel().tolist()))
    return norm_s, math.log(s)


def _safe_scale(arr: NDArray[np.float64], factor: float) -> NDArray[np.float64]:
    """Multiply ``arr * factor`` without overflow/underflow RuntimeWarnings."""
    if arr.size == 0 or factor == 0.0:
        return np.zeros_like(arr)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return np.zeros_like(arr)
    if not (math.isfinite(max_abs) and math.isfinite(factor)):
        raise XferError("non-finite operand in array scaling", code="xfer.nonfinite")
    abs_f = abs(factor)
    if 1e-100 <= max_abs <= 1e100 and 1e-100 <= abs_f <= 1e100:
        return arr * factor
    s_a = _pow2_scale(max_abs)
    arr_u = arr / s_a
    log_total = math.log(s_a) + math.log(abs_f)
    if log_total + math.log(float(np.max(np.abs(arr_u)))) > _LOG_MAX_F64:
        raise XferError("array scaling overflowed float64", code="xfer.overflow")
    if log_total < -745.0:
        return np.zeros_like(arr)
    scale_eff = math.copysign(math.exp(log_total), factor)
    out = arr_u * scale_eff
    if not bool(np.all(np.isfinite(out))):
        raise XferError("array scaling overflowed float64", code="xfer.overflow")
    return out


def _safe_matmul(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matrix multiply ``a @ b`` via power-of-2 scaling with zero spurious overflow/warnings."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[1]), dtype=np.float64)
    a_max = float(np.max(np.abs(a)))
    b_max = float(np.max(np.abs(b)))
    if a_max == 0.0 or b_max == 0.0:
        return np.zeros((a.shape[0], b.shape[1]), dtype=np.float64)
    if 1e-100 <= a_max <= 1e100 and 1e-100 <= b_max <= 1e100:
        out = a @ b
        if not bool(np.all(np.isfinite(out))):
            raise XferError("matrix multiplication overflowed float64", code="xfer.overflow")
        return out
    sa = _pow2_scale(a_max)
    sb = _pow2_scale(b_max)
    prod_u = (a / sa) @ (b / sb)
    p_max = float(np.max(np.abs(prod_u)))
    if p_max == 0.0:
        return np.zeros_like(prod_u)
    log_p = math.log(p_max) + math.log(sa) + math.log(sb)
    if log_p > _LOG_MAX_F64:
        raise XferError("matrix multiplication overflowed float64", code="xfer.overflow")
    if log_p < -745.0:
        return np.zeros_like(prod_u)
    sp = _pow2_scale(p_max)
    log_rest = math.log(sp) + math.log(sa) + math.log(sb)
    return (prod_u / sp) * math.exp(log_rest)


# --------------------------------------------------------------------------- Geometric metrics


def _participation_ratio_from_unit(x_unit: NDArray[np.float64]) -> tuple[float, float]:
    """Compute ``(PR, top1_variance_share)`` from power-of-2 scaled centered matrix ``x_unit``."""
    if x_unit.size == 0 or float(np.max(np.abs(x_unit))) == 0.0:
        return 0.0, 0.0
    svals = np.linalg.svd(x_unit, compute_uv=False)
    if svals.size == 0 or float(svals[0]) == 0.0:
        return 0.0, 0.0
    s_norm = svals / float(svals[0])
    s2 = s_norm * s_norm
    s4 = s2 * s2
    sum_s2 = math.fsum(s2.tolist())
    sum_s4 = math.fsum(s4.tolist())
    if sum_s2 <= 0.0 or sum_s4 <= 0.0:
        return 0.0, 0.0
    pr = (sum_s2 * sum_s2) / sum_s4
    top1_share = float(s2[0]) / sum_s2
    return _canonical_zero(pr), _canonical_zero(min(1.0, max(0.0, top1_share)))


def _entity_interference_from_unit(x_unit: NDArray[np.float64]) -> float:
    """Mean off-diagonal ``|cos(x_i - mu, x_j - mu)|`` for ``N >= 2``."""
    n = int(x_unit.shape[0])
    if n < 2 or float(np.max(np.abs(x_unit))) == 0.0:
        return 0.0
    row_max = np.max(np.abs(x_unit), axis=1)
    nonzero = row_max > 0.0
    if not bool(np.any(nonzero)):
        return 0.0
    unit_rows = np.zeros_like(x_unit)
    scaled_rows = x_unit[nonzero] / row_max[nonzero, None]
    row_norms = np.sqrt(np.sum(scaled_rows * scaled_rows, axis=1))
    unit_rows[nonzero] = scaled_rows / row_norms[:, None]
    gram = np.abs(unit_rows @ unit_rows.T)
    np.fill_diagonal(gram, 0.0)
    off_diag_sum = math.fsum(gram.ravel().tolist())
    ie = off_diag_sum / float(n * (n - 1))
    return _canonical_zero(min(1.0, max(0.0, ie)))


def _unbiased_hsic_linear(g_mat: NDArray[np.float64], h_mat: NDArray[np.float64]) -> float:
    """Exact Song et al. (2012) unbiased HSIC estimator on O(1)-scaled Gram matrices (N >= 4)."""
    n = int(g_mat.shape[0])
    k_tilde = g_mat.copy()
    l_tilde = h_mat.copy()
    np.fill_diagonal(k_tilde, 0.0)
    np.fill_diagonal(l_tilde, 0.0)

    term1 = math.fsum((k_tilde * l_tilde).ravel().tolist())
    k_row = np.sum(k_tilde, axis=1)
    l_row = np.sum(l_tilde, axis=1)
    k_sum = math.fsum(k_row.tolist())
    l_sum = math.fsum(l_row.tolist())
    term2 = (k_sum * l_sum) / float((n - 1) * (n - 2))
    term3 = (2.0 / float(n - 2)) * math.fsum((k_row * l_row).tolist())
    return (term1 + term2 - term3) / float(n * (n - 3))


def _debiased_linear_cka_from_unit(
    x_unit: NDArray[np.float64],
    y_unit: NDArray[np.float64],
) -> float:
    """Debiased linear CKA (exact unbiased HSIC for N >= 4; standard linear CKA for N < 4)."""
    n = int(x_unit.shape[0])
    x_zero = float(np.max(np.abs(x_unit))) == 0.0
    y_zero = float(np.max(np.abs(y_unit))) == 0.0
    if x_zero or y_zero:
        return 0.0

    # Normalize Frobenius norms of x_unit, y_unit to O(1) so Gram matrices never overflow
    x_norm = _safe_fro_norm(x_unit)
    y_norm = _safe_fro_norm(y_unit)
    xn = x_unit / x_norm
    yn = y_unit / y_norm

    if n >= 4:
        k_mat = xn @ xn.T
        l_mat = yn @ yn.T
        hsic_xy = _unbiased_hsic_linear(k_mat, l_mat)
        hsic_xx = _unbiased_hsic_linear(k_mat, k_mat)
        hsic_yy = _unbiased_hsic_linear(l_mat, l_mat)
        if hsic_xx <= 0.0 or hsic_yy <= 0.0:
            return 0.0
        cka = hsic_xy / math.sqrt(hsic_xx * hsic_yy)
        return _canonical_zero(min(1.0, max(-1.0, cka)))

    # Fallback for N in {2, 3} where unbiased HSIC denominator n(n-3) <= 0
    cross = xn.T @ yn
    xx = xn.T @ xn
    yy = yn.T @ yn
    num = math.fsum((cross * cross).ravel().tolist())
    den_x = math.sqrt(math.fsum((xx * xx).ravel().tolist()))
    den_y = math.sqrt(math.fsum((yy * yy).ravel().tolist()))
    if den_x <= 0.0 or den_y <= 0.0:
        return 0.0
    return _canonical_zero(min(1.0, max(0.0, num / (den_x * den_y))))


def _direct_unaligned_mse(
    x_unit: NDArray[np.float64],
    x_scale: float,
    y_unit: NDArray[np.float64],
    y_scale: float,
) -> float | None:
    """Compute scale-safe ``||X_c - Y_c||_F^2 / ||Y_c||_F^2`` when dims match."""
    if x_unit.shape != y_unit.shape:
        return None
    if y_scale == 0.0:
        return 0.0 if x_scale == 0.0 else None
    if x_scale == 0.0:
        return 1.0
    # Compute ratio in log-space / common power-of-2 scale so 1e308 and 1e-200 never overflow
    log_ratio = math.log(x_scale) - math.log(y_scale)
    y_norm_u = _safe_fro_norm(y_unit)
    if y_norm_u == 0.0:
        return None
    if log_ratio > 350.0:
        # ||X_c|| >> ||Y_c|| -> ratio = (||X_c|| / ||Y_c||)^2; may overflow float64
        x_norm_u = _safe_fro_norm(x_unit)
        log_val = 2.0 * (log_ratio + math.log(x_norm_u) - math.log(y_norm_u))
        if log_val > _LOG_MAX_F64:
            return None
        return _canonical_zero(math.exp(log_val))
    if log_ratio < -350.0:
        # ||X_c|| << ||Y_c|| -> ||X_c - Y_c||^2 / ||Y_c||^2 == 1.0
        return 1.0
    ratio = math.exp(log_ratio)
    # Normalize by max(1, ratio) so subtraction stays O(1)
    common = max(1.0, ratio)
    diff = (x_unit * (ratio / common)) - (y_unit / common)
    diff_norm = _safe_fro_norm(diff)
    y_scaled_norm = y_norm_u / common
    val = (diff_norm / y_scaled_norm) ** 2
    if not math.isfinite(val):
        return None
    return _canonical_zero(val)


def _mlp_selectivity_from_unit(k_unit: NDArray[np.float64]) -> tuple[float, float, float]:
    """Compute ``(peak_to_rms_mean, peak_to_rms_max, top5pct_energy_concentration)``."""
    n, d_ff = int(k_unit.shape[0]), int(k_unit.shape[1])
    if n == 0 or d_ff == 0 or float(np.max(np.abs(k_unit))) == 0.0:
        return 0.0, 0.0, 0.0

    col_peak = np.max(np.abs(k_unit), axis=0)
    active = col_peak > 0.0
    if not bool(np.any(active)):
        return 0.0, 0.0, 0.0

    k_norm = k_unit[:, active] / col_peak[None, active]
    k_sq = k_norm * k_norm
    col_energy = np.sum(k_sq, axis=0)
    col_rms = np.sqrt(col_energy / float(n))
    ratios = 1.0 / col_rms
    peak_to_rms_mean = _canonical_zero(float(np.mean(ratios)))
    peak_to_rms_max = _canonical_zero(float(np.max(ratios)))

    # Top-5% sample energy concentration per active neuron, averaged across active neurons
    top_k = max(1, math.ceil(0.05 * n))
    sorted_sq = np.sort(k_sq, axis=0)
    top_energy = np.sum(sorted_sq[n - top_k :, :], axis=0)
    conc = top_energy / col_energy
    top5_conc = _canonical_zero(min(1.0, max(0.0, float(np.mean(conc)))))
    return peak_to_rms_mean, peak_to_rms_max, top5_conc


# --------------------------------------------------------------------------- Public report & API


@dataclass(frozen=True)
class GeometricCleanlinessReport:
    """Preflight representation-geometry cleanliness and attention-sink audit report."""

    n_samples: int
    donor_dim: int
    recipient_dim: int | None
    participation_ratio: float
    recipient_participation_ratio: float | None
    donor_top1_variance_share: float
    entity_interference: float
    debiased_linear_cka: float | None
    direct_unaligned_mse: float | None
    cka_transfer_decoupled: bool
    mlp_neuron_peak_to_rms_mean: float | None
    mlp_neuron_peak_to_rms_max: float | None
    mlp_top5pct_energy_concentration: float | None
    sink_pr_threshold: float
    sink_collapse_detected: bool
    recommendation: str
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "cka_transfer_decoupled": self.cka_transfer_decoupled,
            "debiased_linear_cka": self.debiased_linear_cka,
            "direct_unaligned_mse": self.direct_unaligned_mse,
            "donor_dim": self.donor_dim,
            "donor_top1_variance_share": self.donor_top1_variance_share,
            "entity_interference": self.entity_interference,
            "mlp_neuron_peak_to_rms_max": self.mlp_neuron_peak_to_rms_max,
            "mlp_neuron_peak_to_rms_mean": self.mlp_neuron_peak_to_rms_mean,
            "mlp_top5pct_energy_concentration": self.mlp_top5pct_energy_concentration,
            "n_samples": self.n_samples,
            "participation_ratio": self.participation_ratio,
            "recipient_dim": self.recipient_dim,
            "recipient_participation_ratio": self.recipient_participation_ratio,
            "recommendation": self.recommendation,
            "report_digest": self.report_digest,
            "sink_collapse_detected": self.sink_collapse_detected,
            "sink_pr_threshold": self.sink_pr_threshold,
        }


def audit_geometric_cleanliness(
    donor_states: Any,
    recipient_states: Any | None = None,
    *,
    mlp_keys: Any | None = None,
    sink_pr_threshold: float = 2.0,
    cka_high_threshold: float = 0.8,
    direct_mse_threshold: float = 0.5,
) -> GeometricCleanlinessReport:
    """Audit representation geometry for attention-sink collapse, superposition interference,
    CKA-vs-direct-transfer decoupling, and MLP neuron selectivity.

    Parameters
    ----------
    donor_states:
        2-D array/sequence/tensor of shape ``(N, d_donor)`` with ``N >= 2``.
    recipient_states:
        Optional 2-D array/sequence/tensor of shape ``(N, d_recipient)`` paired with
        ``donor_states`` row-for-row.
    mlp_keys:
        Optional 2-D array/sequence/tensor of shape ``(N, d_ff)`` of intermediate MLP keys.
    sink_pr_threshold:
        Participation-ratio ceiling below which attention-sink collapse is flagged (default 2.0).
    cka_high_threshold:
        Debiased linear CKA threshold for triggering the CKA-vs-direct-transfer decoupling check.
    direct_mse_threshold:
        Unaligned normalized MSE threshold above which high-CKA representations are flagged as
        decoupled (requiring explicit alignment before transfer).
    """
    pr_thresh = _check_pos_float(sink_pr_threshold, "sink_pr_threshold")
    cka_thresh = _check_unit_float(cka_high_threshold, "cka_high_threshold")
    mse_thresh = _check_nonneg_float(direct_mse_threshold, "direct_mse_threshold")

    x_arr = _as_2d_matrix(donor_states, "donor_states", min_rows=2, min_cols=1)
    n, d_donor = int(x_arr.shape[0]), int(x_arr.shape[1])

    x_unit, _, x_scale = _center_scaled(x_arr)
    donor_pr, donor_top1 = _participation_ratio_from_unit(x_unit)
    entity_ie = _entity_interference_from_unit(x_unit)

    recipient_dim: int | None = None
    recipient_pr: float | None = None
    cka: float | None = None
    unaligned_mse: float | None = None
    cka_decoupled = False

    if recipient_states is not None:
        y_arr = _as_2d_matrix(recipient_states, "recipient_states", min_rows=2, min_cols=1)
        if int(y_arr.shape[0]) != n:
            raise XferError(
                f"recipient_states rows ({y_arr.shape[0]}) must match donor_states rows ({n})",
                code="xfer.shape_mismatch",
            )
        recipient_dim = int(y_arr.shape[1])
        y_unit, _, y_scale = _center_scaled(y_arr)
        recipient_pr, _ = _participation_ratio_from_unit(y_unit)
        cka = _debiased_linear_cka_from_unit(x_unit, y_unit)
        unaligned_mse = _direct_unaligned_mse(x_unit, x_scale, y_unit, y_scale)
        if cka >= cka_thresh and (
            recipient_dim != d_donor or unaligned_mse is None or unaligned_mse > mse_thresh
        ):
            cka_decoupled = True

    mlp_mean: float | None = None
    mlp_max: float | None = None
    mlp_top5: float | None = None
    if mlp_keys is not None:
        k_arr = _as_2d_matrix(mlp_keys, "mlp_keys", min_rows=2, min_cols=1)
        if int(k_arr.shape[0]) != n:
            raise XferError(
                f"mlp_keys rows ({k_arr.shape[0]}) must match donor_states rows ({n})",
                code="xfer.shape_mismatch",
            )
        k_unit, _, _ = _center_scaled(k_arr)
        mlp_mean, mlp_max, mlp_top5 = _mlp_selectivity_from_unit(k_unit)

    sink_collapsed = donor_pr < pr_thresh or (recipient_pr is not None and recipient_pr < pr_thresh)
    if sink_collapsed:
        recommendation = "use_whitened_procrustes_or_neutral_sink_prefix"
    elif cka_decoupled:
        recommendation = "fit_orthogonal_procrustes_before_transfer"
    else:
        recommendation = "geometry_clean_for_procrustes_transfer"

    payload: dict[str, Any] = {
        "cka_transfer_decoupled": cka_decoupled,
        "debiased_linear_cka": cka,
        "direct_unaligned_mse": unaligned_mse,
        "donor_dim": d_donor,
        "donor_top1_variance_share": donor_top1,
        "entity_interference": entity_ie,
        "mlp_neuron_peak_to_rms_max": mlp_max,
        "mlp_neuron_peak_to_rms_mean": mlp_mean,
        "mlp_top5pct_energy_concentration": mlp_top5,
        "n_samples": n,
        "participation_ratio": donor_pr,
        "recipient_dim": recipient_dim,
        "recipient_participation_ratio": recipient_pr,
        "recommendation": recommendation,
        "sink_collapse_detected": sink_collapsed,
        "sink_pr_threshold": pr_thresh,
    }
    digest = canonical_digest(payload)

    return GeometricCleanlinessReport(
        n_samples=n,
        donor_dim=d_donor,
        recipient_dim=recipient_dim,
        participation_ratio=donor_pr,
        recipient_participation_ratio=recipient_pr,
        donor_top1_variance_share=donor_top1,
        entity_interference=entity_ie,
        debiased_linear_cka=cka,
        direct_unaligned_mse=unaligned_mse,
        cka_transfer_decoupled=cka_decoupled,
        mlp_neuron_peak_to_rms_mean=mlp_mean,
        mlp_neuron_peak_to_rms_max=mlp_max,
        mlp_top5pct_energy_concentration=mlp_top5,
        sink_pr_threshold=pr_thresh,
        sink_collapse_detected=sink_collapsed,
        recommendation=recommendation,
        report_digest=digest,
    )
