"""Centered and spectrally whitened trajectory Procrustes alignment, N-model cycle
consistency, and reusable intervention-verified causal interfaces (XFER.2).

Implements:

* :func:`fit_procrustes_map` and :func:`apply_procrustes_map`: centered Orthogonal Procrustes
  with Pythagorean-optimal or Frobenius scalar scaling, plus spectrally whitened Procrustes
  with scale-invariant Tikhonov damping for attention-sink regimes;
* :func:`fit_trajectory_maps`: proportional multi-layer band alignment with automatic
  attention-sink preflight detection (activating spectral whitening when ``PR < 2.0``);
* :func:`check_n_model_cycle_consistency`: exact verification of self-consistency
  ``T_{m->m} = I``, triple composition ``T_{a->b} T_{b->c} = T_{a->c}``, and chained
  spectral-Frobenius triangle bounds across ``N`` models mapped to a canonical space;
* :class:`CausalInterface` (alias :class:`CausalABI`), :class:`CausalCapabilityModule`,
  :func:`fit_causal_interface`, and :func:`compose_via_causal_interface`: typed,
  intervention-verified canonical contracts fitted once per recipient so independently built
  capabilities compose end-to-end.

Off-POSIX safe (zero eager imports of ``arah.store``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import XferError
from arah.xfer.geometry import (
    _LOG_MAX_F64,
    GeometricCleanlinessReport,
    _as_2d_matrix,
    _canonical_zero,
    _center_scaled,
    _check_bool,
    _check_finite_float,
    _check_int,
    _check_pos_float,
    _check_str,
    _check_unit_float,
    _freeze_array,
    _pow2_scale,
    _safe_fro_norm,
    _safe_fro_norm_log,
    _safe_matmul,
    _safe_scale,
    _to_f64_array,
    audit_geometric_cleanliness,
)

__all__ = [
    "CausalABI",
    "CausalCapabilityModule",
    "CausalCompositionReport",
    "CausalInterface",
    "CycleConsistencyReport",
    "LayerAlignmentEntry",
    "ProcrustesMap",
    "TrajectoryAlignment",
    "apply_procrustes_map",
    "check_n_model_cycle_consistency",
    "compose_via_causal_interface",
    "fit_causal_interface",
    "fit_procrustes_map",
    "fit_trajectory_maps",
]

_PORTABILITY_SCOPE = "recipe-slot-refittable-not-baked-universal"
_SCALE_MODES = frozenset({"pythagorean", "frobenius", "unit"})
_LOG_MIN_F64 = math.log(sys.float_info.min)
_LOG_GAMMA_INF_RATIO = math.log(1e30)


def _log_damped_s2(s_arr: NDArray[np.float64], log_gamma_eff: float) -> NDArray[np.float64]:
    """Compute ``log(s^2 + exp(log_gamma_eff))`` stably in log-space without underflow/overflow."""
    out = np.full(s_arr.shape, log_gamma_eff, dtype=np.float64)
    pos = s_arr > 0.0
    if bool(np.any(pos)):
        out[pos] = np.logaddexp(2.0 * np.log(s_arr[pos]), log_gamma_eff)
    return out


def _safe_diff_fro_norm_log(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> tuple[float, float]:
    """Return ``(norm_unit, log_scale)`` with ``||a - b||_F = norm_unit * exp(log_scale)``."""
    if a.size == 0:
        return 0.0, 0.0
    a_max = float(np.max(np.abs(a)))
    b_max = float(np.max(np.abs(b)))
    m_max = max(a_max, b_max)
    if m_max == 0.0:
        return 0.0, 0.0
    sc = _pow2_scale(m_max)
    diff_s = (a / sc) - (b / sc)
    norm_u, log_u = _safe_fro_norm_log(diff_s)
    if norm_u == 0.0:
        return 0.0, 0.0
    return norm_u, log_u + math.log(sc)


def _log_norm_to_float(norm_u: float, log_s: float, what: str) -> float:
    """Materialize ``norm_u * exp(log_s)`` or raise ``XferError(code='xfer.overflow')``."""
    if norm_u == 0.0:
        return 0.0
    log_val = math.log(norm_u) + log_s
    if log_val > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_val < -745.0:
        return 0.0
    val = math.exp(log_val)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _log_norm_ratio(
    num_u: float,
    num_log: float,
    den_u: float,
    den_log: float,
    what: str,
) -> float:
    """Compute ``(num_u * exp(num_log)) / (den_u * exp(den_log))`` cleanly in log-space."""
    if num_u == 0.0:
        return 0.0
    log_r = (math.log(num_u) + num_log) - (math.log(den_u) + den_log)
    if log_r > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_r < -745.0:
        return 0.0
    val = math.exp(log_r)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _deep_freeze_metadata(obj: object) -> Any:
    """Recursively freeze metadata mappings/sequences and validate UTF-8 / finite values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _check_finite_float(obj, "metadata value")
    if isinstance(obj, str):
        return _check_str(obj, "metadata string", allow_empty=True)
    if isinstance(obj, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = _check_str(k, "metadata key", allow_empty=False)
            frozen[key_s] = _deep_freeze_metadata(v)
        return MappingProxyType(frozen)
    if isinstance(obj, list | tuple):
        return tuple(_deep_freeze_metadata(v) for v in obj)
    raise XferError(
        f"unsupported metadata value type {type(obj).__name__}",
        code="xfer.invalid",
    )


def _unfreeze_metadata(obj: object) -> Any:
    if isinstance(obj, Mapping):
        return {k: _unfreeze_metadata(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_unfreeze_metadata(v) for v in obj]
    return obj


def _orthogonality_defect(r_mat: NDArray[np.float64]) -> float:
    """Exact Frobenius orthogonality defect ``||R^T R - I||_F`` (or ``||R R^T - I||_F``)."""
    m, n = int(r_mat.shape[0]), int(r_mat.shape[1])
    if m == 0 or n == 0:
        return 0.0
    if m >= n:
        gram = _safe_matmul(r_mat.T, r_mat)
        eye = np.eye(n, dtype=np.float64)
    else:
        gram = _safe_matmul(r_mat, r_mat.T)
        eye = np.eye(m, dtype=np.float64)
    return _canonical_zero(_safe_fro_norm(gram - eye))


# --------------------------------------------------------------------------- 1. ProcrustesMap


@dataclass(frozen=True)
class ProcrustesMap:
    """Fitted centered or spectrally whitened Procrustes affine map ``h -> mu_t + (h - mu_s) M``."""

    mu_source: NDArray[np.float64]
    mu_target: NDArray[np.float64]
    matrix_m: NDArray[np.float64]
    scale_s: float
    whitening_alpha: float
    damping_gamma: float
    orthogonality_defect: float
    fit_mse: float | None
    fit_rmse: float
    fit_relative_mse: float
    fit_r2: float
    rank: int
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"]
    source_dim: int
    target_dim: int
    n_samples: int
    portability_scope: str = _PORTABILITY_SCOPE
    map_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu_source", _freeze_array(self.mu_source))
        object.__setattr__(self, "mu_target", _freeze_array(self.mu_target))
        object.__setattr__(self, "matrix_m", _freeze_array(self.matrix_m))
        if not self.map_digest:
            digest = canonical_digest(self._digest_payload())
            object.__setattr__(self, "map_digest", digest)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "damping_gamma": self.damping_gamma,
            "fit_mse": self.fit_mse,
            "fit_r2": self.fit_r2,
            "fit_relative_mse": self.fit_relative_mse,
            "fit_rmse": self.fit_rmse,
            "matrix_m": self.matrix_m.tolist(),
            "mu_source": self.mu_source.tolist(),
            "mu_target": self.mu_target.tolist(),
            "n_samples": self.n_samples,
            "optimal_scale_mode": self.optimal_scale_mode,
            "orthogonality_defect": self.orthogonality_defect,
            "portability_scope": self.portability_scope,
            "rank": self.rank,
            "scale_s": self.scale_s,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "whitening_alpha": self.whitening_alpha,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["map_digest"] = self.map_digest
        return out


def fit_procrustes_map(
    X_source: Any,
    Y_target: Any,
    *,
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
) -> ProcrustesMap:
    """Fit a centered Orthogonal or Spectrally Whitened Procrustes alignment map.

    When ``whitening_alpha == 0.0``, reduces identically to centered Orthogonal Procrustes
    (``R = U V^T``) with scalar scaling chosen by ``optimal_scale_mode``:

    * ``"pythagorean"``: exact Pythagorean-optimal scalar
      ``s* = <X_c R, Y_c> / ||X_c R||_F^2``;
    * ``"frobenius"``: Frobenius radius ratio ``||Y_c||_F / ||X_c||_F``;
    * ``"unit"``: ``s = 1.0``.

    When ``whitening_alpha in (0, 1]``, computes rank-``r`` thin SVDs with scale-invariant
    damping ``gamma_A = gamma * mean(Sigma_A^2)``, solves ``R = U V^T`` on whitened
    cross-covariance ``X_tilde^T Y_tilde``, and builds
    ``M = s * V_A (Sigma_A^2 + gamma_A I)^{-alpha/2} R (Sigma_B^2 + gamma_B I)^{+alpha/2} V_B^T``.
    """
    x_arr = _as_2d_matrix(X_source, "X_source", min_rows=2, min_cols=1)
    y_arr = _as_2d_matrix(Y_target, "Y_target", min_rows=2, min_cols=1)
    n, d_src = int(x_arr.shape[0]), int(x_arr.shape[1])
    n_y, d_tgt = int(y_arr.shape[0]), int(y_arr.shape[1])
    if n_y != n:
        raise XferError(
            f"Y_target rows ({n_y}) must match X_source rows ({n})",
            code="xfer.shape_mismatch",
        )

    alpha = _check_unit_float(whitening_alpha, "whitening_alpha")
    gamma = _check_pos_float(damping_gamma, "damping_gamma")
    if type(optimal_scale_mode) is not str or optimal_scale_mode not in _SCALE_MODES:
        raise XferError(
            f"optimal_scale_mode must be one of {sorted(_SCALE_MODES)}, got {optimal_scale_mode!r}",
            code="xfer.invalid",
        )
    max_possible_rank = min(n, d_src, d_tgt)
    eff_rank_req: int | None = None
    if rank is not None:
        eff_rank_req = _check_int(rank, "rank", min_value=1, max_value=max_possible_rank)

    x_unit, mu_src, x_scale = _center_scaled(x_arr)
    y_unit, mu_tgt, y_scale = _center_scaled(y_arr)

    # Degenerate zero-variance cases
    if x_scale == 0.0 or y_scale == 0.0:
        m_zero = np.zeros((d_src, d_tgt), dtype=np.float64)
        used_rank = eff_rank_req if eff_rank_req is not None else min(d_src, d_tgt)
        if y_scale == 0.0:
            fit_mse: float | None = 0.0
            fit_rmse = 0.0
            fit_rel_mse = 0.0
            fit_r2 = 1.0
        else:
            y_norm_u = _safe_fro_norm(y_unit)
            rmse_log = math.log(y_scale) + math.log(y_norm_u) - 0.5 * math.log(float(n * d_tgt))
            fit_rmse = _canonical_zero(math.exp(rmse_log)) if rmse_log <= _LOG_MAX_F64 else math.inf
            if not math.isfinite(fit_rmse):
                raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
            mse_log = 2.0 * rmse_log
            fit_mse = _canonical_zero(math.exp(mse_log)) if mse_log <= _LOG_MAX_F64 else None
            fit_rel_mse = 1.0
            fit_r2 = 0.0
        return ProcrustesMap(
            mu_source=mu_src,
            mu_target=mu_tgt,
            matrix_m=m_zero,
            scale_s=0.0,
            whitening_alpha=alpha,
            damping_gamma=gamma,
            orthogonality_defect=0.0,
            fit_mse=fit_mse,
            fit_rmse=fit_rmse,
            fit_relative_mse=fit_rel_mse,
            fit_r2=fit_r2,
            rank=used_rank,
            optimal_scale_mode=optimal_scale_mode,
            source_dim=d_src,
            target_dim=d_tgt,
            n_samples=n,
        )

    log_ratio = math.log(y_scale) - math.log(x_scale)

    if alpha == 0.0 and eff_rank_req is None:
        cross = x_unit.T @ y_unit
        u_c, _, vt_c = np.linalg.svd(cross, full_matrices=False)
        r_mat = u_c @ vt_c
        orth_defect = _orthogonality_defect(r_mat)
        used_rank = min(d_src, d_tgt)
        m_unit = r_mat
        z_unit = x_unit @ m_unit
    else:
        u_a, s_a_all, vt_a = np.linalg.svd(x_unit, full_matrices=False)
        u_b, s_b_all, vt_b = np.linalg.svd(y_unit, full_matrices=False)
        r_avail = min(int(s_a_all.size), int(s_b_all.size))
        used_rank = r_avail if eff_rank_req is None else min(eff_rank_req, r_avail)

        u_a_r = u_a[:, :used_rank]
        s_a = s_a_all[:used_rank]
        v_a = vt_a[:used_rank, :].T  # (d_src, r)

        u_b_r = u_b[:, :used_rank]
        s_b = s_b_all[:used_rank]
        v_b = vt_b[:used_rank, :].T  # (d_tgt, r)

        if alpha == 0.0:
            x_tilde = u_a_r * s_a[None, :]
            y_tilde = u_b_r * s_b[None, :]
            c_tilde = _safe_matmul(x_tilde.T, y_tilde)
            u_r, _, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
            r_mat = u_r @ vt_r
            orth_defect = _orthogonality_defect(r_mat)
            m_unit = v_a @ r_mat @ v_b.T
        else:
            s_a2 = s_a * s_a
            s_b2 = s_b * s_b
            mean_sa2 = math.fsum(s_a2.tolist()) / float(used_rank)
            mean_sb2 = math.fsum(s_b2.tolist()) / float(used_rank)
            s_a_max = float(s_a[0]) if s_a.size > 0 else 0.0
            s_b_max = float(s_b[0]) if s_b.size > 0 else 0.0
            log_gamma = math.log(gamma)
            log_ga = log_gamma + math.log(mean_sa2) if mean_sa2 > 0.0 else log_gamma
            log_gb = log_gamma + math.log(mean_sb2) if mean_sb2 > 0.0 else log_gamma
            log_ratio_a = log_ga - 2.0 * math.log(s_a_max) if s_a_max > 0.0 else math.inf
            log_ratio_b = log_gb - 2.0 * math.log(s_b_max) if s_b_max > 0.0 else math.inf

            if (
                log_ga > _LOG_MAX_F64
                or log_gb > _LOG_MAX_F64
                or (log_ratio_a > _LOG_GAMMA_INF_RATIO and log_ratio_b > _LOG_GAMMA_INF_RATIO)
            ):
                # Exact gamma -> inf unwhitened limit: avoids 0 * inf = NaN and overflow
                x_tilde = u_a_r * s_a[None, :]
                y_tilde = u_b_r * s_b[None, :]
                c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                u_r, _, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                r_mat = u_r @ vt_r
                orth_defect = _orthogonality_defect(r_mat)
                m_unit = v_a @ r_mat @ v_b.T
            else:
                # Floor underflowing gamma_a/gamma_b to sys.float_info.min and evaluate in log-space
                log_ga_eff = max(log_ga, _LOG_MIN_F64)
                log_gb_eff = max(log_gb, _LOG_MIN_F64)
                log_da = _log_damped_s2(s_a, log_ga_eff)
                log_db = _log_damped_s2(s_b, log_gb_eff)

                w_a_inv = np.exp(-0.5 * alpha * log_da)
                w_b_pos = np.exp(0.5 * alpha * log_db)

                s_w_a = np.zeros_like(s_a)
                pos_a = s_a > 0.0
                if bool(np.any(pos_a)):
                    s_w_a[pos_a] = np.exp(np.log(s_a[pos_a]) - 0.5 * alpha * log_da[pos_a])

                s_w_b = np.zeros_like(s_b)
                pos_b = s_b > 0.0
                if bool(np.any(pos_b)):
                    s_w_b[pos_b] = np.exp(np.log(s_b[pos_b]) - 0.5 * alpha * log_db[pos_b])

                x_tilde = u_a_r * s_w_a[None, :]
                y_tilde = u_b_r * s_w_b[None, :]
                c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                u_r, _, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                r_mat = u_r @ vt_r
                orth_defect = _orthogonality_defect(r_mat)

                m_unit = _safe_matmul(
                    _safe_matmul(v_a * w_a_inv[None, :], r_mat),
                    w_b_pos[:, None] * v_b.T,
                )
        z_unit = _safe_matmul(x_unit, m_unit)

    # Solve optimal scalar s in unit coordinates then lift by exact log_ratio
    y_norm_sq = math.fsum((y_unit * y_unit).ravel().tolist())
    x_norm_sq = math.fsum((x_unit * x_unit).ravel().tolist())
    y_norm_u = math.sqrt(y_norm_sq)
    z_max = float(np.max(np.abs(z_unit))) if z_unit.size > 0 else 0.0
    if z_max == 0.0:
        sz = 1.0
        z_s = z_unit
        z_norm_s_sq = 0.0
    else:
        sz = _pow2_scale(z_max)
        z_s = z_unit / sz
        z_norm_s_sq = math.fsum((z_s * z_s).ravel().tolist())

    if optimal_scale_mode == "unit":
        # M = (y_scale / x_scale)^alpha * M_unit, scale_s = 1.0
        scale_s = 1.0
        log_m_factor = alpha * log_ratio
        sgn_m = 1.0
        # For prediction in y_unit space: pred_y_unit = (x_scale / y_scale)^(1 - alpha) * z_unit
        log_pred_factor = -(1.0 - alpha) * log_ratio
        sgn_pred = 1.0
    elif optimal_scale_mode == "frobenius":
        sgn_m = 1.0
        sgn_pred = 1.0
        if alpha == 0.0 and eff_rank_req is None:
            has_s = x_norm_sq > 0.0 and y_norm_sq > 0.0
            log_su = 0.5 * (math.log(y_norm_sq) - math.log(x_norm_sq)) if has_s else -math.inf
        else:
            has_s = z_norm_s_sq > 0.0 and y_norm_sq > 0.0
            log_su = (
                0.5 * (math.log(y_norm_sq) - math.log(z_norm_s_sq)) - math.log(sz)
                if has_s
                else -math.inf
            )
        if not math.isfinite(log_su):
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = 0.0 if log_scale_s < -745.0 else _canonical_zero(math.exp(log_scale_s))
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su
    else:
        # "pythagorean": exact global minimizer s* = <X_c M_raw, Y_c> / ||X_c M_raw||_F^2
        inner_s = math.fsum((z_s * y_unit).ravel().tolist()) if z_norm_s_sq > 0.0 else 0.0
        s_u_scaled = (inner_s / z_norm_s_sq) if z_norm_s_sq > 0.0 else 0.0
        sgn_m = 1.0 if s_u_scaled >= 0.0 else -1.0
        sgn_pred = sgn_m
        abs_su_scaled = abs(s_u_scaled)
        if abs_su_scaled == 0.0:
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_su = math.log(abs_su_scaled) - math.log(sz)
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = (
                0.0
                if log_scale_s < -745.0
                else _canonical_zero(math.copysign(math.exp(log_scale_s), sgn_m))
            )
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su

    # Materialize matrix_m stably
    if not math.isfinite(log_m_factor):
        m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
    else:
        m_u_max = float(np.max(np.abs(m_unit)))
        if m_u_max == 0.0:
            m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
        else:
            log_m_max = log_m_factor + math.log(m_u_max)
            if log_m_max > _LOG_MAX_F64:
                raise XferError("Procrustes matrix_m overflowed float64", code="xfer.overflow")
            if log_m_max < -745.0:
                m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
            else:
                sm = _pow2_scale(m_u_max)
                m_mat = (m_unit / sm) * math.copysign(math.exp(log_m_factor + math.log(sm)), sgn_m)

    # Compute fit residual metrics strictly in unit-scaled target coordinates (zero 1e200 overflow!)
    if not math.isfinite(log_pred_factor) or z_norm_s_sq == 0.0:
        diff_norm_u = y_norm_u
        rel_mse = 1.0
    else:
        log_pred_s = log_pred_factor + math.log(sz)
        if log_pred_s > 350.0:
            z_norm_s = math.sqrt(z_norm_s_sq)
            log_rel = 2.0 * (log_pred_s + math.log(z_norm_s) - math.log(y_norm_u))
            if log_rel > _LOG_MAX_F64:
                raise XferError("Procrustes relative MSE overflowed float64", code="xfer.overflow")
            rel_mse = math.exp(log_rel)
            diff_norm_u = math.sqrt(rel_mse * y_norm_sq)
        elif log_pred_s < -350.0:
            diff_norm_u = y_norm_u
            rel_mse = 1.0
        else:
            pred_s = math.copysign(math.exp(log_pred_s), sgn_pred)
            common = max(1.0, abs(pred_s))
            diff_scaled = z_s * (pred_s / common) - y_unit / common
            diff_norm_scaled = _safe_fro_norm(diff_scaled)
            diff_norm_u = diff_norm_scaled * common
            rel_mse = (diff_norm_u / y_norm_u) ** 2 if y_norm_u > 0.0 else 0.0

    fit_rel_mse = _canonical_zero(rel_mse)
    fit_r2 = _canonical_zero(1.0 - fit_rel_mse)

    if diff_norm_u == 0.0:
        fit_rmse = 0.0
        fit_mse_out: float | None = 0.0
    else:
        log_rmse = math.log(y_scale) + math.log(diff_norm_u) - 0.5 * math.log(float(n * d_tgt))
        if log_rmse > _LOG_MAX_F64:
            raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
        fit_rmse = 0.0 if log_rmse < -745.0 else _canonical_zero(math.exp(log_rmse))
        log_mse = 2.0 * log_rmse
        if log_mse > _LOG_MAX_F64:
            fit_mse_out = None
        elif log_mse < -745.0:
            fit_mse_out = 0.0
        else:
            fit_mse_out = _canonical_zero(math.exp(log_mse))

    return ProcrustesMap(
        mu_source=mu_src,
        mu_target=mu_tgt,
        matrix_m=m_mat,
        scale_s=_canonical_zero(scale_s),
        whitening_alpha=alpha,
        damping_gamma=gamma,
        orthogonality_defect=orth_defect,
        fit_mse=fit_mse_out,
        fit_rmse=fit_rmse,
        fit_relative_mse=fit_rel_mse,
        fit_r2=fit_r2,
        rank=used_rank,
        optimal_scale_mode=optimal_scale_mode,
        source_dim=d_src,
        target_dim=d_tgt,
        n_samples=n,
    )


def apply_procrustes_map(h_source: Any, pmap: ProcrustesMap) -> NDArray[np.float64]:
    """Apply a fitted :class:`ProcrustesMap`: ``mu_target + (h_source - mu_source) @ matrix_m``."""
    if not isinstance(pmap, ProcrustesMap):
        raise XferError(
            f"pmap must be a ProcrustesMap, got {type(pmap).__name__}",
            code="xfer.invalid",
        )
    arr = _to_f64_array(h_source, "h_source")
    was_1d = arr.ndim == 1
    if was_1d:
        h2 = arr.reshape(1, -1)
    elif arr.ndim == 2:
        h2 = arr
    else:
        raise XferError(
            f"h_source must be 1-D or 2-D, got shape {arr.shape}",
            code="xfer.invalid",
        )
    if int(h2.shape[1]) != pmap.source_dim:
        raise XferError(
            f"h_source trailing dimension ({h2.shape[1]}) must match "
            f"pmap.source_dim ({pmap.source_dim})",
            code="xfer.shape_mismatch",
        )

    # Subtract mu_source safely at extreme scales
    h_max = float(np.max(np.abs(h2)))
    mu_s_max = float(np.max(np.abs(pmap.mu_source)))
    common_max = max(h_max, mu_s_max)
    if common_max == 0.0:
        mapped = np.zeros((h2.shape[0], pmap.target_dim), dtype=np.float64)
    elif common_max > 1e100 or common_max < 1e-100:
        s_in = _pow2_scale(common_max)
        diff_u = (h2 / s_in) - (pmap.mu_source / s_in)[None, :]
        prod_u = _safe_matmul(diff_u, pmap.matrix_m)
        mapped = _safe_scale(prod_u, s_in)
    else:
        diff = h2 - pmap.mu_source[None, :]
        mapped = _safe_matmul(diff, pmap.matrix_m)

    # Add mu_target safely
    m_max = float(np.max(np.abs(mapped)))
    mu_t_max = float(np.max(np.abs(pmap.mu_target)))
    out_max = max(m_max, mu_t_max)
    if out_max > 1e100:
        s_out = _pow2_scale(out_max)
        sum_u = (mapped / s_out) + (pmap.mu_target / s_out)[None, :]
        out = _safe_scale(sum_u, s_out)
    else:
        out = mapped + pmap.mu_target[None, :]
        if not bool(np.all(np.isfinite(out))):
            raise XferError("apply_procrustes_map output overflowed float64", code="xfer.overflow")

    out = np.where(out == 0.0, 0.0, out)
    if was_1d:
        return np.ascontiguousarray(out.reshape(pmap.target_dim), dtype=np.float64)
    return np.ascontiguousarray(out, dtype=np.float64)


# --------------------------------------------------------------------------- 2. Trajectory maps


@dataclass(frozen=True)
class LayerAlignmentEntry:
    """Single paired layer alignment entry within a :class:`TrajectoryAlignment`."""

    recipient_layer: int
    donor_layer: int
    procrustes_map: ProcrustesMap
    geometry_report: GeometricCleanlinessReport
    auto_whitened: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "auto_whitened": self.auto_whitened,
            "donor_layer": self.donor_layer,
            "geometry_report": self.geometry_report.to_json(),
            "procrustes_map": self.procrustes_map.to_json(),
            "recipient_layer": self.recipient_layer,
        }


@dataclass(frozen=True)
class TrajectoryAlignment:
    """Multi-layer contiguous trajectory alignment with preflight sink-collapse handling."""

    entries: tuple[LayerAlignmentEntry, ...]
    layer_mapping: tuple[tuple[int, int], ...]
    donor_num_layers: int
    recipient_num_layers: int
    effective_whitening_alphas: tuple[float, ...]
    any_sink_collapse_detected: bool
    mean_fit_r2: float
    max_orthogonality_defect: float
    alignment_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alignment_digest": self.alignment_digest,
            "any_sink_collapse_detected": self.any_sink_collapse_detected,
            "donor_num_layers": self.donor_num_layers,
            "effective_whitening_alphas": list(self.effective_whitening_alphas),
            "entries": [e.to_json() for e in self.entries],
            "layer_mapping": [list(pair) for pair in self.layer_mapping],
            "max_orthogonality_defect": self.max_orthogonality_defect,
            "mean_fit_r2": self.mean_fit_r2,
            "recipient_num_layers": self.recipient_num_layers,
        }


def fit_trajectory_maps(
    donor_layer_states: Sequence[Any],
    recipient_layer_states: Sequence[Any],
    *,
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
    auto_whiten_on_sink: bool = True,
    sink_pr_threshold: float = 2.0,
    recipient_layer_indices: Sequence[int] | None = None,
) -> TrajectoryAlignment:
    """Proportionally align a contiguous band of layers from donor to recipient.

    Maps each recipient layer ``l_B`` to donor layer
    ``l_A = round(l_B * (L_A - 1) / (L_B - 1))`` (or ``0`` when ``L_B == 1``). When
    ``auto_whiten_on_sink=True`` and :func:`audit_geometric_cleanliness` detects attention-sink
    collapse (``PR < sink_pr_threshold``), automatically activates ``whitening_alpha=0.5``.
    """
    if isinstance(donor_layer_states, str | bytes) or not isinstance(donor_layer_states, Sequence):
        raise XferError(
            "donor_layer_states must be a non-empty sequence of 2-D arrays",
            code="xfer.invalid",
        )
    if isinstance(recipient_layer_states, str | bytes) or not isinstance(
        recipient_layer_states, Sequence
    ):
        raise XferError(
            "recipient_layer_states must be a non-empty sequence of 2-D arrays",
            code="xfer.invalid",
        )
    l_a = len(donor_layer_states)
    l_b = len(recipient_layer_states)
    if l_a < 1 or l_b < 1:
        raise XferError(
            "donor_layer_states and recipient_layer_states must each contain >= 1 layer",
            code="xfer.invalid",
        )

    base_alpha = _check_unit_float(whitening_alpha, "whitening_alpha")
    gamma = _check_pos_float(damping_gamma, "damping_gamma")
    _check_bool(auto_whiten_on_sink, "auto_whiten_on_sink")
    pr_thresh = _check_pos_float(sink_pr_threshold, "sink_pr_threshold")

    donor_mats = [
        _as_2d_matrix(st, f"donor_layer_states[{i}]", min_rows=2, min_cols=1)
        for i, st in enumerate(donor_layer_states)
    ]
    recip_mats = [
        _as_2d_matrix(st, f"recipient_layer_states[{i}]", min_rows=2, min_cols=1)
        for i, st in enumerate(recipient_layer_states)
    ]

    n_ref = int(donor_mats[0].shape[0])
    for i, m in enumerate(donor_mats):
        if int(m.shape[0]) != n_ref:
            raise XferError(
                f"donor_layer_states[{i}] rows ({m.shape[0]}) != {n_ref}",
                code="xfer.shape_mismatch",
            )
    for i, m in enumerate(recip_mats):
        if int(m.shape[0]) != n_ref:
            raise XferError(
                f"recipient_layer_states[{i}] rows ({m.shape[0]}) != {n_ref}",
                code="xfer.shape_mismatch",
            )

    if recipient_layer_indices is None:
        target_indices = list(range(l_b))
    else:
        if isinstance(recipient_layer_indices, str | bytes) or not isinstance(
            recipient_layer_indices, Sequence
        ):
            raise XferError(
                "recipient_layer_indices must be a non-empty sequence of ints",
                code="xfer.invalid",
            )
        target_indices = [
            _check_int(idx, f"recipient_layer_indices[{i}]", min_value=0, max_value=l_b - 1)
            for i, idx in enumerate(recipient_layer_indices)
        ]
        if not target_indices:
            raise XferError("recipient_layer_indices must be non-empty", code="xfer.invalid")

    entries: list[LayerAlignmentEntry] = []
    mapping_pairs: list[tuple[int, int]] = []
    eff_alphas: list[float] = []

    for idx_b in target_indices:
        idx_a = 0 if l_b == 1 else round(idx_b * (l_a - 1) / (l_b - 1))
        geom = audit_geometric_cleanliness(
            donor_mats[idx_a],
            recip_mats[idx_b],
            sink_pr_threshold=pr_thresh,
        )
        auto_whitened = auto_whiten_on_sink and geom.sink_collapse_detected and base_alpha == 0.0
        eff_alpha = 0.5 if auto_whitened else base_alpha
        pmap = fit_procrustes_map(
            donor_mats[idx_a],
            recip_mats[idx_b],
            whitening_alpha=eff_alpha,
            damping_gamma=gamma,
            rank=rank,
            optimal_scale_mode=optimal_scale_mode,
        )
        entries.append(
            LayerAlignmentEntry(
                recipient_layer=idx_b,
                donor_layer=idx_a,
                procrustes_map=pmap,
                geometry_report=geom,
                auto_whitened=auto_whitened,
            )
        )
        mapping_pairs.append((idx_b, idx_a))
        eff_alphas.append(eff_alpha)

    any_sink = any(e.geometry_report.sink_collapse_detected for e in entries)
    mean_r2 = _canonical_zero(
        math.fsum(e.procrustes_map.fit_r2 for e in entries) / float(len(entries))
    )
    max_orth = _canonical_zero(max(e.procrustes_map.orthogonality_defect for e in entries))

    digest = canonical_digest(
        {
            "any_sink_collapse_detected": any_sink,
            "donor_num_layers": l_a,
            "effective_whitening_alphas": eff_alphas,
            "entry_digests": [e.procrustes_map.map_digest for e in entries],
            "layer_mapping": [list(p) for p in mapping_pairs],
            "max_orthogonality_defect": max_orth,
            "mean_fit_r2": mean_r2,
            "recipient_num_layers": l_b,
        }
    )

    return TrajectoryAlignment(
        entries=tuple(entries),
        layer_mapping=tuple(mapping_pairs),
        donor_num_layers=l_a,
        recipient_num_layers=l_b,
        effective_whitening_alphas=tuple(eff_alphas),
        any_sink_collapse_detected=any_sink,
        mean_fit_r2=mean_r2,
        max_orthogonality_defect=max_orth,
        alignment_digest=digest,
    )


# --------------------------------------------------------------------------- 3. N-Model Cycle Check


@dataclass(frozen=True)
class CycleConsistencyReport:
    """Exact N-model canonical-space cycle consistency and chained triangle-bound report."""

    model_names: tuple[str, ...]
    dim: int
    n_models: int
    n_triples_checked: int
    self_defects: Mapping[str, float]
    max_self_defect: float
    max_orthogonality_defect: float
    max_cycle_defect: float
    worst_triple: tuple[str, str, str] | None
    chained_triangle_bound: float
    tolerance: float
    consistent: bool
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "chained_triangle_bound": self.chained_triangle_bound,
            "consistent": self.consistent,
            "dim": self.dim,
            "max_cycle_defect": self.max_cycle_defect,
            "max_orthogonality_defect": self.max_orthogonality_defect,
            "max_self_defect": self.max_self_defect,
            "model_names": list(self.model_names),
            "n_models": self.n_models,
            "n_triples_checked": self.n_triples_checked,
            "report_digest": self.report_digest,
            "self_defects": dict(self.self_defects),
            "tolerance": self.tolerance,
            "worst_triple": None if self.worst_triple is None else list(self.worst_triple),
        }


def check_n_model_cycle_consistency(
    canonical_maps: Mapping[str, Any],
    *,
    tol: float = 1e-6,
) -> CycleConsistencyReport:
    """Verify exact N-model cycle consistency across orthogonal canonical maps ``Omega_m``.

    Given square maps ``Omega_m`` (each mapping model ``m`` to a shared canonical space),
    defines pairwise transfer ``T_{a->b} = Omega_a @ Omega_b^T`` and verifies:

    * Self-consistency: ``||T_{m->m} - I||_F`` for every model ``m``;
    * Triple composition: ``||T_{a->b} T_{b->c} - T_{a->c}||_F`` for every ordered triple
      ``(a, b, c)``;
    * Exact chained spectral-Frobenius bound:
      ``||T_{a->b} T_{b->c} - T_{a->c}||_F <=
      ||Omega_a||_2 ||Omega_b^T Omega_b - I||_F ||Omega_c||_2``.
    """
    if not isinstance(canonical_maps, Mapping) or len(canonical_maps) < 2:
        raise XferError(
            "canonical_maps must be a mapping of at least 2 model_name -> square matrix entries",
            code="xfer.invalid",
        )
    tol_f = _check_pos_float(tol, "tol")

    names = sorted(_check_str(k, "canonical_maps key") for k in canonical_maps)
    mats: dict[str, NDArray[np.float64]] = {}
    dim: int | None = None
    for name in names:
        mat = _as_2d_matrix(canonical_maps[name], f"canonical_maps[{name!r}]", min_rows=1)
        if mat.shape[0] != mat.shape[1]:
            raise XferError(
                f"canonical_maps[{name!r}] must be square, got shape {mat.shape}",
                code="xfer.shape_mismatch",
            )
        if dim is None:
            dim = int(mat.shape[0])
        elif int(mat.shape[0]) != dim:
            raise XferError(
                f"canonical_maps[{name!r}] dim ({mat.shape[0]}) != expected dim ({dim})",
                code="xfer.shape_mismatch",
            )
        mats[name] = mat

    assert dim is not None
    eye = np.eye(dim, dtype=np.float64)

    self_defects: dict[str, float] = {}
    orth_defects: dict[str, float] = {}
    spec_norms: dict[str, float] = {}
    for name in names:
        om = mats[name]
        t_mm = _safe_matmul(om, om.T)
        self_defects[name] = _canonical_zero(_safe_fro_norm(t_mm - eye))
        orth_defects[name] = _canonical_zero(_safe_fro_norm(_safe_matmul(om.T, om) - eye))
        s_om = float(np.max(np.abs(om)))
        if s_om == 0.0:
            spec_norms[name] = 0.0
        else:
            sc = _pow2_scale(s_om)
            sv = np.linalg.svd(om / sc, compute_uv=False)
            spec_norms[name] = _canonical_zero(sc * float(sv[0]))

    # Precompute pairwise T_{a->b} = Omega_a @ Omega_b^T
    pair_t: dict[tuple[str, str], NDArray[np.float64]] = {}
    for a in names:
        for b in names:
            pair_t[(a, b)] = _safe_matmul(mats[a], mats[b].T)

    max_cycle = 0.0
    worst_triple: tuple[str, str, str] | None = None
    chained_bound = 0.0
    n_triples = 0

    for a in names:
        for b in names:
            for c in names:
                n_triples += 1
                composed = _safe_matmul(pair_t[(a, b)], pair_t[(b, c)])
                direct = pair_t[(a, c)]
                defect = _canonical_zero(_safe_fro_norm(composed - direct))
                bound_abc = _canonical_zero(spec_norms[a] * orth_defects[b] * spec_norms[c])
                if not (math.isfinite(defect) and math.isfinite(bound_abc)):
                    raise XferError(
                        "cycle consistency defect overflowed float64", code="xfer.overflow"
                    )
                if bound_abc > chained_bound:
                    chained_bound = bound_abc
                if worst_triple is None or defect > max_cycle:
                    max_cycle = defect
                    worst_triple = (a, b, c)

    max_self = _canonical_zero(max(self_defects.values()))
    max_orth = _canonical_zero(max(orth_defects.values()))
    consistent = max_self <= tol_f and max_cycle <= tol_f

    payload: dict[str, Any] = {
        "chained_triangle_bound": chained_bound,
        "consistent": consistent,
        "dim": dim,
        "max_cycle_defect": max_cycle,
        "max_orthogonality_defect": max_orth,
        "max_self_defect": max_self,
        "model_names": names,
        "n_models": len(names),
        "n_triples_checked": n_triples,
        "self_defects": self_defects,
        "tolerance": tol_f,
        "worst_triple": None if worst_triple is None else list(worst_triple),
    }
    digest = canonical_digest(payload)

    return CycleConsistencyReport(
        model_names=tuple(names),
        dim=dim,
        n_models=len(names),
        n_triples_checked=n_triples,
        self_defects=MappingProxyType(self_defects),
        max_self_defect=max_self,
        max_orthogonality_defect=max_orth,
        max_cycle_defect=max_cycle,
        worst_triple=worst_triple,
        chained_triangle_bound=chained_bound,
        tolerance=tol_f,
        consistent=consistent,
        report_digest=digest,
    )


# --------------------------------------------------------------------------- 4. Causal Interface


@dataclass(frozen=True)
class CausalInterface:
    """Typed, intervention-verified reusable causal contract fitted once per recipient.

    Allows multiple independently built :class:`CausalCapabilityModule` instances to plug into
    the same canonical interface and compose end-to-end without refitting per capability.
    """

    interface_id: str
    canonical_dim: int
    recipient_dim: int
    recipient_to_canonical: ProcrustesMap
    canonical_to_recipient: ProcrustesMap
    roundtrip_mse: float | None
    roundtrip_r2: float
    intervention_sensitivity_score: float
    invariance_defect: float
    verified_capabilities: tuple[str, ...] = ()
    interface_digest: str = ""

    def __post_init__(self) -> None:
        _check_str(self.interface_id, "interface_id")
        if not isinstance(self.recipient_to_canonical, ProcrustesMap) or not isinstance(
            self.canonical_to_recipient, ProcrustesMap
        ):
            raise XferError(
                "CausalInterface maps must be ProcrustesMap instances",
                code="xfer.invalid",
            )
        if (
            self.recipient_to_canonical.source_dim != self.recipient_dim
            or self.recipient_to_canonical.target_dim != self.canonical_dim
            or self.canonical_to_recipient.source_dim != self.canonical_dim
            or self.canonical_to_recipient.target_dim != self.recipient_dim
        ):
            raise XferError(
                "CausalInterface map dimensions are inconsistent with recipient_dim/canonical_dim",
                code="xfer.shape_mismatch",
            )
        checked_caps = tuple(
            _check_str(c, "verified_capability") for c in self.verified_capabilities
        )
        object.__setattr__(self, "verified_capabilities", checked_caps)
        if not self.interface_digest:
            digest = canonical_digest(self._digest_payload())
            object.__setattr__(self, "interface_digest", digest)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "canonical_to_recipient_digest": self.canonical_to_recipient.map_digest,
            "interface_id": self.interface_id,
            "intervention_sensitivity_score": self.intervention_sensitivity_score,
            "invariance_defect": self.invariance_defect,
            "recipient_dim": self.recipient_dim,
            "recipient_to_canonical_digest": self.recipient_to_canonical.map_digest,
            "roundtrip_mse": self.roundtrip_mse,
            "roundtrip_r2": self.roundtrip_r2,
            "verified_capabilities": list(self.verified_capabilities),
        }

    def with_verified_capabilities(self, capability_names: Sequence[str]) -> CausalInterface:
        """Return a new frozen :class:`CausalInterface` recording verified capability names."""
        if isinstance(capability_names, str | bytes) or not isinstance(capability_names, Sequence):
            raise XferError("capability_names must be a sequence of str", code="xfer.invalid")
        merged = sorted(
            set(self.verified_capabilities)
            | {_check_str(n, "capability_name") for n in capability_names}
        )
        return CausalInterface(
            interface_id=self.interface_id,
            canonical_dim=self.canonical_dim,
            recipient_dim=self.recipient_dim,
            recipient_to_canonical=self.recipient_to_canonical,
            canonical_to_recipient=self.canonical_to_recipient,
            roundtrip_mse=self.roundtrip_mse,
            roundtrip_r2=self.roundtrip_r2,
            intervention_sensitivity_score=self.intervention_sensitivity_score,
            invariance_defect=self.invariance_defect,
            verified_capabilities=tuple(merged),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "canonical_to_recipient": self.canonical_to_recipient.to_json(),
            "interface_digest": self.interface_digest,
            "interface_id": self.interface_id,
            "intervention_sensitivity_score": self.intervention_sensitivity_score,
            "invariance_defect": self.invariance_defect,
            "recipient_dim": self.recipient_dim,
            "recipient_to_canonical": self.recipient_to_canonical.to_json(),
            "roundtrip_mse": self.roundtrip_mse,
            "roundtrip_r2": self.roundtrip_r2,
            "verified_capabilities": list(self.verified_capabilities),
        }


CausalABI = CausalInterface


@dataclass(frozen=True)
class CausalCapabilityModule:
    """Independently built capability operating strictly inside a canonical interface space."""

    name: str
    canonical_dim: int
    transform: Callable[[NDArray[np.float64]], Any]
    donor_id: str = "independent"
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _check_str(self.name, "CausalCapabilityModule.name")
        _check_int(self.canonical_dim, "CausalCapabilityModule.canonical_dim", min_value=1)
        if not callable(self.transform):
            raise XferError(
                "CausalCapabilityModule.transform must be callable",
                code="xfer.invalid",
            )
        _check_str(self.donor_id, "CausalCapabilityModule.donor_id")
        _check_str(self.description, "CausalCapabilityModule.description", allow_empty=True)
        if not isinstance(self.metadata, Mapping):
            raise XferError(
                "CausalCapabilityModule.metadata must be a mapping",
                code="xfer.invalid",
            )
        object.__setattr__(self, "metadata", _deep_freeze_metadata(self.metadata))

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "description": self.description,
            "donor_id": self.donor_id,
            "metadata": _unfreeze_metadata(self.metadata),
            "name": self.name,
        }


@dataclass(frozen=True)
class CausalCompositionReport:
    """End-to-end composition report for multiple capabilities plugged into one CausalInterface."""

    interface_id: str
    capability_names: tuple[str, ...]
    n_samples: int
    canonical_dim: int
    recipient_dim: int
    composed_canonical_states: NDArray[np.float64]
    composed_recipient_states: NDArray[np.float64]
    composed_outputs: NDArray[np.float64] | None
    per_step_canonical_deltas: tuple[float, ...]
    intervention_propagation_score: float
    single_capability_errors: Mapping[str, float]
    composed_error: float | None
    composition_gain_over_singles: float | None
    composition_beats_all_singles: bool | None
    report_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "composed_canonical_states", _freeze_array(self.composed_canonical_states)
        )
        object.__setattr__(
            self, "composed_recipient_states", _freeze_array(self.composed_recipient_states)
        )
        if self.composed_outputs is not None:
            object.__setattr__(self, "composed_outputs", _freeze_array(self.composed_outputs))

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "capability_names": list(self.capability_names),
            "composed_canonical_states": self.composed_canonical_states.tolist(),
            "composed_error": self.composed_error,
            "composed_outputs": (
                None if self.composed_outputs is None else self.composed_outputs.tolist()
            ),
            "composed_recipient_states": self.composed_recipient_states.tolist(),
            "composition_beats_all_singles": self.composition_beats_all_singles,
            "composition_gain_over_singles": self.composition_gain_over_singles,
            "interface_id": self.interface_id,
            "intervention_propagation_score": self.intervention_propagation_score,
            "n_samples": self.n_samples,
            "per_step_canonical_deltas": list(self.per_step_canonical_deltas),
            "recipient_dim": self.recipient_dim,
            "report_digest": self.report_digest,
            "single_capability_errors": dict(self.single_capability_errors),
        }


def _evaluate_intervention_propagation(
    z_base: NDArray[np.float64],
    interface: CausalInterface,
    *,
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None,
    intervention_scale: float,
) -> tuple[float, float]:
    """Perturb canonical coordinates and measure ``(invariance_defect, sensitivity_score)``."""
    n, d_canon = int(z_base.shape[0]), int(z_base.shape[1])
    z_max = float(np.max(np.abs(z_base))) if z_base.size > 0 else 0.0
    z_unit, _, z_scale = _center_scaled(z_base)
    max_safe_step = 0.25 * sys.float_info.max
    if z_scale > 0.0:
        rms_u = math.sqrt(math.fsum((z_unit * z_unit).ravel().tolist()) / float(n * d_canon))
        log_step = math.log(intervention_scale) + math.log(z_scale) + math.log(max(rms_u, 1e-6))
        if log_step > math.log(max_safe_step):
            step = max_safe_step
        elif log_step < math.log(1e-12):
            step = 1e-12
        else:
            step = math.exp(log_step)
    else:
        step = min(intervention_scale, max_safe_step)
    # Keep z_base + delta_z strictly inside float64 range even when z_base is at 1e308
    use_inward_sign = z_max > 0.5 * sys.float_info.max or (z_max + step) > 0.9 * sys.float_info.max
    if use_inward_sign and z_max > 0.0:
        step = min(step, 0.25 * z_max)

    h_base = apply_procrustes_map(z_base, interface.canonical_to_recipient)
    z_rt_base = apply_procrustes_map(h_base, interface.recipient_to_canonical)

    y_base: NDArray[np.float64] | None = None
    y_base_u, y_base_log = 0.0, 0.0
    if recipient_readout is not None:
        y_base = _to_f64_array(recipient_readout(h_base.copy()), "recipient_readout(h_base)")
        y_base_u, y_base_log = _safe_fro_norm_log(y_base)

    # Probe every canonical coordinate (cap at 32 evenly spaced directions for huge dims)
    n_dirs = min(d_canon, 32)
    dir_indices = (
        list(range(d_canon))
        if d_canon <= 32
        else [round(i * (d_canon - 1) / (n_dirs - 1)) for i in range(n_dirs)]
    )

    max_defect = 0.0
    sens_scores: list[float] = []
    log_expected_delta = math.log(step) + 0.5 * math.log(float(n)) if step > 0.0 else -math.inf
    log_base_ref = 0.0 if y_base_u == 0.0 else max(0.0, math.log(y_base_u) + y_base_log)
    log_active_tol = math.log(1e-12) + log_base_ref

    for k in dir_indices:
        delta_z = np.zeros_like(z_base)
        if use_inward_sign:
            delta_z[:, k] = np.where(z_base[:, k] >= 0.0, -step, step)
        else:
            delta_z[:, k] = step
        z_pert = z_base + delta_z
        h_pert = apply_procrustes_map(z_pert, interface.canonical_to_recipient)
        z_rt_pert = apply_procrustes_map(h_pert, interface.recipient_to_canonical)

        m_scale = max(
            float(np.max(np.abs(z_rt_pert))),
            float(np.max(np.abs(z_rt_base))),
            float(np.max(np.abs(delta_z))),
        )
        if m_scale == 0.0:
            err_u, err_log = 0.0, 0.0
        else:
            sc_m = _pow2_scale(m_scale)
            err_s = ((z_rt_pert / sc_m) - (z_rt_base / sc_m)) - (delta_z / sc_m)
            eu, el = _safe_fro_norm_log(err_s)
            err_u, err_log = (0.0, 0.0) if eu == 0.0 else (eu, el + math.log(sc_m))

        if err_u == 0.0 or not math.isfinite(log_expected_delta):
            defect_k = 0.0
        else:
            log_defect_k = (math.log(err_u) + err_log) - log_expected_delta
            if log_defect_k > _LOG_MAX_F64:
                raise XferError(
                    "CausalInterface invariance_defect overflowed float64",
                    code="xfer.overflow",
                )
            defect_k = 0.0 if log_defect_k < -745.0 else math.exp(log_defect_k)
        if defect_k > max_defect:
            max_defect = defect_k
        fidelity_k = max(0.0, 1.0 - min(1.0, defect_k))

        if recipient_readout is not None and y_base is not None:
            y_pert = _to_f64_array(recipient_readout(h_pert.copy()), "recipient_readout(h_pert)")
            if y_pert.shape != y_base.shape:
                raise XferError(
                    f"recipient_readout output shape {y_pert.shape} != baseline {y_base.shape}",
                    code="xfer.shape_mismatch",
                )
            y_shift_u, y_shift_log = _safe_diff_fro_norm_log(y_pert, y_base)
            is_active = y_shift_u > 0.0 and (math.log(y_shift_u) + y_shift_log) > log_active_tol
            sens_scores.append(fidelity_k if is_active else 0.0)
        else:
            sens_scores.append(fidelity_k)

    sensitivity = _canonical_zero(math.fsum(sens_scores) / float(len(sens_scores)))
    return _canonical_zero(max_defect), min(1.0, max(0.0, sensitivity))


def fit_causal_interface(
    recipient_states: Any,
    canonical_states: Any,
    *,
    interface_id: str = "causal-abi-v1",
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None = None,
    intervention_scale: float = 0.1,
) -> CausalInterface:
    """Fit and intervention-verify a reusable :class:`CausalInterface` once per recipient."""
    iface_id = _check_str(interface_id, "interface_id")
    int_scale = _check_pos_float(intervention_scale, "intervention_scale")
    if recipient_readout is not None and not callable(recipient_readout):
        raise XferError("recipient_readout must be callable or None", code="xfer.invalid")

    h_rec = _as_2d_matrix(recipient_states, "recipient_states", min_rows=2, min_cols=1)
    h_can = _as_2d_matrix(canonical_states, "canonical_states", min_rows=2, min_cols=1)
    if h_rec.shape[0] != h_can.shape[0]:
        raise XferError(
            f"canonical_states rows ({h_can.shape[0]}) must match "
            f"recipient_states rows ({h_rec.shape[0]})",
            code="xfer.shape_mismatch",
        )

    r2c = fit_procrustes_map(
        h_rec,
        h_can,
        whitening_alpha=whitening_alpha,
        damping_gamma=damping_gamma,
        rank=rank,
        optimal_scale_mode=optimal_scale_mode,
    )
    c2r = fit_procrustes_map(
        h_can,
        h_rec,
        whitening_alpha=whitening_alpha,
        damping_gamma=damping_gamma,
        rank=rank,
        optimal_scale_mode=optimal_scale_mode,
    )

    z_mapped = apply_procrustes_map(h_rec, r2c)
    h_rt = apply_procrustes_map(z_mapped, c2r)

    # Round-trip MSE & R^2 in scale-safe log coordinates
    h_unit, _, h_scale = _center_scaled(h_rec)
    if h_scale == 0.0:
        rt_mse: float | None = 0.0
        rt_r2 = 1.0
    else:
        d_u, d_log = _safe_diff_fro_norm_log(h_rt, h_rec)
        hc_u, hc_log_u = _safe_fro_norm_log(h_unit)
        hc_log = hc_log_u + math.log(h_scale)
        if d_u == 0.0:
            rt_rel = 0.0
            rt_mse = 0.0
        else:
            log_d = math.log(d_u) + d_log
            if hc_u > 0.0:
                log_hc = math.log(hc_u) + hc_log
                log_rt_rel = 2.0 * (log_d - log_hc)
                if log_rt_rel > _LOG_MAX_F64:
                    raise XferError(
                        "CausalInterface roundtrip_r2 overflowed float64",
                        code="xfer.overflow",
                    )
                rt_rel = 0.0 if log_rt_rel < -745.0 else math.exp(log_rt_rel)
            else:
                rt_rel = 0.0
            log_mse = 2.0 * log_d - math.log(float(h_rec.size))
            if log_mse > _LOG_MAX_F64:
                rt_mse = None
            elif log_mse < -745.0:
                rt_mse = 0.0
            else:
                rt_mse = _canonical_zero(math.exp(log_mse))
        rt_r2 = _canonical_zero(1.0 - rt_rel)

    provisional = CausalInterface(
        interface_id=iface_id,
        canonical_dim=int(h_can.shape[1]),
        recipient_dim=int(h_rec.shape[1]),
        recipient_to_canonical=r2c,
        canonical_to_recipient=c2r,
        roundtrip_mse=rt_mse,
        roundtrip_r2=rt_r2,
        intervention_sensitivity_score=0.0,
        invariance_defect=0.0,
    )
    inv_defect, sens_score = _evaluate_intervention_propagation(
        z_mapped,
        provisional,
        recipient_readout=recipient_readout,
        intervention_scale=int_scale,
    )

    return CausalInterface(
        interface_id=iface_id,
        canonical_dim=int(h_can.shape[1]),
        recipient_dim=int(h_rec.shape[1]),
        recipient_to_canonical=r2c,
        canonical_to_recipient=c2r,
        roundtrip_mse=rt_mse,
        roundtrip_r2=rt_r2,
        intervention_sensitivity_score=sens_score,
        invariance_defect=inv_defect,
    )


def _normalized_error(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    if pred.shape != target.shape:
        raise XferError(
            f"prediction shape {pred.shape} does not match target shape {target.shape}",
            code="xfer.shape_mismatch",
        )
    t_u, t_log = _safe_fro_norm_log(target)
    d_u, d_log = _safe_diff_fro_norm_log(pred, target)
    if t_u == 0.0:
        return _log_norm_to_float(d_u, d_log, "normalized error")
    return _log_norm_ratio(d_u, d_log, t_u, t_log, "normalized error")


def compose_via_causal_interface(
    interface: CausalInterface,
    recipient_states: Any,
    capabilities: Sequence[CausalCapabilityModule],
    *,
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None = None,
    target_states: Any | None = None,
    target_outputs: Any | None = None,
    intervention_scale: float = 0.1,
) -> CausalCompositionReport:
    """Plug multiple independently built capabilities into ONE :class:`CausalInterface`
    and compose them end-to-end, verifying canonical-space causal intervention propagation.
    """
    if not isinstance(interface, CausalInterface):
        raise XferError(
            f"interface must be a CausalInterface, got {type(interface).__name__}",
            code="xfer.invalid",
        )
    if isinstance(capabilities, str | bytes) or not isinstance(capabilities, Sequence):
        raise XferError(
            "capabilities must be a non-empty sequence of CausalCapabilityModule",
            code="xfer.invalid",
        )
    if len(capabilities) == 0:
        raise XferError("capabilities must be non-empty", code="xfer.invalid")
    if recipient_readout is not None and not callable(recipient_readout):
        raise XferError("recipient_readout must be callable or None", code="xfer.invalid")
    if target_outputs is not None and recipient_readout is None:
        raise XferError(
            "target_outputs requires recipient_readout to be provided",
            code="xfer.invalid",
        )
    int_scale = _check_pos_float(intervention_scale, "intervention_scale")

    seen_names: set[str] = set()
    cap_names: list[str] = []
    for idx, cap in enumerate(capabilities):
        if not isinstance(cap, CausalCapabilityModule):
            raise XferError(
                f"capabilities[{idx}] must be a CausalCapabilityModule, got {type(cap).__name__}",
                code="xfer.invalid",
            )
        if cap.canonical_dim != interface.canonical_dim:
            raise XferError(
                f"capability {cap.name!r} canonical_dim ({cap.canonical_dim}) != "
                f"interface.canonical_dim ({interface.canonical_dim})",
                code="xfer.shape_mismatch",
            )
        if cap.name in seen_names:
            raise XferError(
                f"duplicate capability name {cap.name!r} in composition",
                code="xfer.invalid",
            )
        seen_names.add(cap.name)
        cap_names.append(cap.name)

    h_rec = _as_2d_matrix(recipient_states, "recipient_states", min_rows=1, min_cols=1)
    if int(h_rec.shape[1]) != interface.recipient_dim:
        raise XferError(
            f"recipient_states dim ({h_rec.shape[1]}) != interface.recipient_dim "
            f"({interface.recipient_dim})",
            code="xfer.shape_mismatch",
        )
    n = int(h_rec.shape[0])

    z_initial = apply_procrustes_map(h_rec, interface.recipient_to_canonical)
    z_curr = z_initial.copy()
    step_deltas: list[float] = []

    for cap in capabilities:
        z_next = _to_f64_array(cap.transform(z_curr.copy()), f"capability[{cap.name!r}] output")
        if z_next.shape != z_curr.shape:
            raise XferError(
                f"capability {cap.name!r} returned shape {z_next.shape}, expected {z_curr.shape}",
                code="xfer.shape_mismatch",
            )
        d_u, d_log = _safe_diff_fro_norm_log(z_next, z_curr)
        step_deltas.append(
            _log_norm_to_float(d_u, d_log, f"step delta for capability {cap.name!r}")
        )
        z_curr = z_next

    h_composed = apply_procrustes_map(z_curr, interface.canonical_to_recipient)
    composed_outputs: NDArray[np.float64] | None = None
    if recipient_readout is not None:
        composed_outputs = _to_f64_array(
            recipient_readout(h_composed.copy()), "recipient_readout(h_composed)"
        )

    # Verify causal intervention propagation on the composed canonical states
    _, prop_score = _evaluate_intervention_propagation(
        z_curr,
        interface,
        recipient_readout=recipient_readout,
        intervention_scale=int_scale,
    )

    # Optional comparison against every single capability run alone
    single_errors: dict[str, float] = {}
    composed_error: float | None = None
    gain_over_singles: float | None = None
    beats_all: bool | None = None

    if (
        target_outputs is not None
        and recipient_readout is not None
        and composed_outputs is not None
    ):
        tgt_out = _to_f64_array(target_outputs, "target_outputs")
        composed_error = _normalized_error(composed_outputs, tgt_out)
        for cap in capabilities:
            z_one = _to_f64_array(
                cap.transform(z_initial.copy()), f"capability[{cap.name!r}] single output"
            )
            if z_one.shape != z_initial.shape:
                raise XferError(
                    f"capability {cap.name!r} returned shape {z_one.shape}, "
                    f"expected {z_initial.shape}",
                    code="xfer.shape_mismatch",
                )
            h_one = apply_procrustes_map(z_one, interface.canonical_to_recipient)
            y_one = _to_f64_array(
                recipient_readout(h_one.copy()), f"recipient_readout({cap.name!r})"
            )
            single_errors[cap.name] = _normalized_error(y_one, tgt_out)
        best_single = min(single_errors.values())
        gain_over_singles = _canonical_zero(best_single - composed_error)
        beats_all = composed_error < best_single
    elif target_states is not None:
        tgt_st = _as_2d_matrix(target_states, "target_states", min_rows=1, min_cols=1)
        composed_error = _normalized_error(h_composed, tgt_st)
        for cap in capabilities:
            z_one = _to_f64_array(
                cap.transform(z_initial.copy()), f"capability[{cap.name!r}] single output"
            )
            if z_one.shape != z_initial.shape:
                raise XferError(
                    f"capability {cap.name!r} returned shape {z_one.shape}, "
                    f"expected {z_initial.shape}",
                    code="xfer.shape_mismatch",
                )
            h_one = apply_procrustes_map(z_one, interface.canonical_to_recipient)
            single_errors[cap.name] = _normalized_error(h_one, tgt_st)
        best_single = min(single_errors.values())
        gain_over_singles = _canonical_zero(best_single - composed_error)
        beats_all = composed_error < best_single

    digest = canonical_digest(
        {
            "canonical_dim": interface.canonical_dim,
            "capability_names": cap_names,
            "composed_error": composed_error,
            "composition_beats_all_singles": beats_all,
            "composition_gain_over_singles": gain_over_singles,
            "interface_digest": interface.interface_digest,
            "interface_id": interface.interface_id,
            "intervention_propagation_score": prop_score,
            "n_samples": n,
            "per_step_canonical_deltas": step_deltas,
            "recipient_dim": interface.recipient_dim,
            "single_capability_errors": single_errors,
        }
    )

    return CausalCompositionReport(
        interface_id=interface.interface_id,
        capability_names=tuple(cap_names),
        n_samples=n,
        canonical_dim=interface.canonical_dim,
        recipient_dim=interface.recipient_dim,
        composed_canonical_states=z_curr,
        composed_recipient_states=h_composed,
        composed_outputs=composed_outputs,
        per_step_canonical_deltas=tuple(step_deltas),
        intervention_propagation_score=prop_score,
        single_capability_errors=MappingProxyType(single_errors),
        composed_error=composed_error,
        composition_gain_over_singles=gain_over_singles,
        composition_beats_all_singles=beats_all,
        report_digest=digest,
    )
