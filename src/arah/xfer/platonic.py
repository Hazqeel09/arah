"""Cross-model latent key interoperability, dark memory unlocking, and few-pair
multimodal platonic reasoning bridges (XFER.5).

Implements:

* **Part A — Plato's Key Latent Interoperability & Dark Memory Unlocking:**
  :class:`PlatosKeyMap`, :func:`fit_platos_key`, :func:`chain_platos_keys`, and
  :func:`unlock_dark_memories` (minimal orthogonal rotation + global scale with optional
  factored top-``k`` PCA bottleneck, closed-form multi-hop chaining, and mandatory matched
  Mezzadri Haar random-rotation & deranged shuffled-key controls);
* **Part B — Few-Pair Multimodal Attachment Without Paired Pretraining:**
  :func:`audit_anchor_alignment_ceiling` (exact Anchor Ceiling Theorem canonical-correlation
  decomposition into predictable world signal, irreducible anchor nuisance, and rotation-only
  penalty), :func:`select_anchor_labeling_samples` (deterministic farthest-first, D-optimal
  leverage, and k-medoids active anchor selection), :func:`platonic_view_search` (leak-free
  K-fold cross-validated view selection), and :func:`fit_platonic_bridge` (auto-selected
  orthogonal vs ridge/polar closed-form cross-modal bridge with cosine context retrieval).

Pure NumPy + stdlib. Off-POSIX safe (zero eager imports of ``torch``, ``arah.store``, or
``fcntl``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import FeedbackError, XferError
from arah.fb.epistasis import select_active_probes_d_optimal
from arah.xfer.geometry import (
    _F64_EPS,
    _LOG_MAX_F64,
    _as_2d_matrix,
    _canonical_zero,
    _check_bool,
    _check_int,
    _check_nonneg_float,
    _check_str,
    _freeze_array,
    _participation_ratio_from_unit,
    _pow2_scale,
    _safe_fro_norm,
    _safe_fro_norm_log,
    _safe_matmul,
    _safe_scale,
    _to_f64_array,
)
from arah.xfer.procrustes import (
    _array_sha256,
    _compute_top_k_right_basis,
    _haar_random_orthogonal,
    _kabsch_rotation_and_gap,
    _log_norm_to_float,
    _orthogonality_defect,
    _row_normalize_unit_sphere,
    fit_procrustes_map,
)

__all__ = [
    "AnchorActiveSelectionResult",
    "AnchorCeilingReport",
    "ChainedKeyReport",
    "DarkMemoryUnlockReport",
    "PlatonicBridge",
    "PlatonicViewSearchResult",
    "PlatosKeyMap",
    "ViewSearchScore",
    "audit_anchor_alignment_ceiling",
    "chain_platos_keys",
    "fit_platonic_bridge",
    "fit_platos_key",
    "platonic_view_search",
    "select_anchor_labeling_samples",
    "unlock_dark_memories",
]

_PLATO_SCALE_MODES = frozenset({"rms_ratio", "optimal"})
_SELECTION_STRATEGIES = frozenset({"farthest_first", "leverage_d_opt", "k_medoids"})
_BRIDGE_MODES = frozenset({"auto", "orthogonal", "polar_linear", "ridge"})
_RIDGE_LOO_GRID: tuple[float, ...] = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


# --------------------------------------------------------------------------- Shared Helpers


def _center_scaled_clean(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Center rows per column via pivot-shifted power-of-2 rescaling with dust suppression.

    Operates independently per column so a large constant offset in one column (e.g. ``1e16``)
    never masks unit-scale or small-scale signals in other columns, exact constant non-dyadic
    columns (e.g. ``0.1``) and sub-ULP quantization dust (e.g. ``0.1 + 1e-17 * Z``) produce
    exact zero centered columns, and genuine signals across ``1e-300..1e307`` stay finite
    without overflow or underflow warnings.
    """
    n_rows = int(arr.shape[0])
    d_cols = int(arr.shape[1]) if arr.ndim >= 2 else 0
    if n_rows == 0 or arr.size == 0:
        return np.zeros_like(arr, dtype=np.float64), np.zeros(d_cols, dtype=np.float64), 0.0

    c_max = np.max(np.abs(arr), axis=0)
    nz_idx = np.flatnonzero(c_max > 0.0)
    if nz_idx.size == 0:
        return np.zeros_like(arr, dtype=np.float64), np.zeros(d_cols, dtype=np.float64), 0.0

    mu_orig = np.zeros(d_cols, dtype=np.float64)
    _, exp0_raw = np.frexp(c_max[nz_idx])
    e0 = np.clip(exp0_raw.astype(np.int64) - 1, -1022, 1023)
    s0 = np.ldexp(np.ones(nz_idx.size, dtype=np.float64), e0.astype(np.int32))

    arr_s = arr[:, nz_idx] / s0[None, :]
    col_s_max = np.max(np.abs(arr_s), axis=0)
    c_nz = arr_s - arr_s[0:1, :]
    d_max = np.max(np.abs(c_nz), axis=0)
    mu_delta = np.mean(c_nz, axis=0)

    mu_nz = (arr_s[0] + mu_delta) * s0
    mu_orig[nz_idx] = np.where(mu_nz == 0.0, 0.0, mu_nz)

    c_nz -= mu_delta[None, :]
    cj_max = np.max(np.abs(c_nz), axis=0)
    dust_tol = np.minimum(1.0, col_s_max) * (16.0 * _F64_EPS)
    active = (d_max > dust_tol) & (cj_max > 0.0)
    if not bool(np.any(active)):
        return np.zeros_like(arr, dtype=np.float64), mu_orig, 0.0

    act_local = np.flatnonzero(active)
    act_cols = nz_idx[act_local]
    _, exp1_raw = np.frexp(cj_max[act_local])
    e1 = np.clip(exp1_raw.astype(np.int64) - 1, -1022, 1023)
    s1 = np.ldexp(np.ones(act_local.size, dtype=np.float64), e1.astype(np.int32))
    c_act_unit = c_nz[:, act_local] / s1[None, :]

    exp_act = e0[act_local] + e1
    max_exp = int(np.max(exp_act))
    scale_exp = max(-1022, min(1023, max_exp))
    shifts = exp_act - scale_exp

    c_out = np.zeros_like(arr, dtype=np.float64)
    keep = shifts >= -1074
    if bool(np.any(keep)):
        with np.errstate(under="ignore"):
            c_out[:, act_cols[keep]] = np.ldexp(
                c_act_unit[:, keep],
                shifts[keep].astype(np.int32)[None, :],
            )
    return c_out, mu_orig, math.ldexp(1.0, scale_exp)


def _safe_diff_fro_norm_log_colwise(
    pred: NDArray[np.float64],
    target: NDArray[np.float64],
) -> tuple[float, float]:
    """Return ``(norm_unit, log_scale)`` with ``||pred - target||_F = norm_unit * exp(log_scale)``
    computed per column so huge constant columns never underflow small signal columns."""
    if pred.size == 0:
        return 0.0, 0.0
    col_max = np.maximum(np.max(np.abs(pred), axis=0), np.max(np.abs(target), axis=0))
    nz_idx = np.flatnonzero(col_max > 0.0)
    if nz_idx.size == 0:
        return 0.0, 0.0
    _, exp0_raw = np.frexp(col_max[nz_idx])
    e0 = np.clip(exp0_raw.astype(np.int64) - 1, -1022, 1023)
    s0 = np.ldexp(np.ones(nz_idx.size, dtype=np.float64), e0.astype(np.int32))
    diff_s = (pred[:, nz_idx] / s0[None, :]) - (target[:, nz_idx] / s0[None, :])
    dj_max = np.max(np.abs(diff_s), axis=0)
    act = np.flatnonzero(dj_max > 0.0)
    if act.size == 0:
        return 0.0, 0.0
    _, exp1_raw = np.frexp(dj_max[act])
    e1 = np.clip(exp1_raw.astype(np.int64) - 1, -1022, 1023)
    s1 = np.ldexp(np.ones(act.size, dtype=np.float64), e1.astype(np.int32))
    diff_u = diff_s[:, act] / s1[None, :]
    col_sq = np.sum(diff_u * diff_u, axis=0)
    ln2 = math.log(2.0)
    log_cols = 0.5 * np.log(col_sq) + (e0[act] + e1).astype(np.float64) * ln2
    l_max = float(np.max(log_cols))
    deltas = 2.0 * (log_cols - l_max)
    with np.errstate(under="ignore"):
        terms = np.where(deltas > -700.0, np.exp(np.maximum(deltas, -700.0)), 0.0)
    sum_sq = math.fsum(terms.tolist())
    return math.sqrt(sum_sq), l_max


def _mean_row_cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Scale-invariant mean row-wise cosine similarity between matching 2-D arrays."""
    n = int(a.shape[0])
    if n == 0:
        return 0.0
    ua, mza = _row_normalize_unit_sphere(a)
    ub, mzb = _row_normalize_unit_sphere(b)
    dots = np.clip(np.sum(ua * ub, axis=1), -1.0, 1.0)
    both_zero = (~mza) & (~mzb)
    scores = np.where(both_zero, 1.0, np.where(mza & mzb, dots, 0.0))
    return _canonical_zero(math.fsum(scores.tolist()) / float(n))


def _safe_r2_and_rel_mse(
    pred: NDArray[np.float64],
    target: NDArray[np.float64],
) -> tuple[float, float]:
    """Scale-safe ``(r2, rel_mse)`` using log-space norms across ``1e-300..1e307``."""
    y_u, _, y_scale = _center_scaled_clean(target)
    d_u, d_log = _safe_diff_fro_norm_log_colwise(pred, target)
    if y_scale == 0.0:
        if d_u == 0.0:
            return 1.0, 0.0
        d_cols = int(pred.shape[1]) if pred.ndim >= 2 else 0
        for j in range(d_cols):
            p_j = pred[:, j]
            t_j = target[:, j]
            col_ref = max(float(np.max(np.abs(p_j))), float(np.max(np.abs(t_j))))
            if col_ref == 0.0:
                if not bool(np.all(p_j == t_j)):
                    return 0.0, 1.0
            else:
                sc_j = _pow2_scale(col_ref)
                tol_j = min(1.0, col_ref / sc_j) * 32.0 * _F64_EPS
                if float(np.max(np.abs((p_j / sc_j) - (t_j / sc_j)))) > tol_j:
                    return 0.0, 1.0
        return 1.0, 0.0
    if d_u == 0.0:
        return 1.0, 0.0
    yc_u, yc_log_u = _safe_fro_norm_log(y_u)
    yc_log = yc_log_u + math.log(y_scale)
    log_rel = 2.0 * ((math.log(d_u) + d_log) - (math.log(yc_u) + yc_log))
    if log_rel > _LOG_MAX_F64:
        raise XferError("relative MSE overflowed float64", code="xfer.overflow")
    rel_mse = 0.0 if log_rel < -745.0 else _canonical_zero(math.exp(log_rel))
    return _canonical_zero(1.0 - rel_mse), rel_mse


def _safe_add_mean(
    mapped: NDArray[np.float64],
    mean_vec: NDArray[np.float64],
    what: str,
) -> NDArray[np.float64]:
    """Compute ``mapped + mean_vec[None, :]`` without overflow warnings at extreme scales."""
    m_max = float(np.max(np.abs(mapped))) if mapped.size > 0 else 0.0
    mu_max = float(np.max(np.abs(mean_vec))) if mean_vec.size > 0 else 0.0
    out_max = max(m_max, mu_max)
    if out_max == 0.0:
        return np.zeros_like(mapped)
    if out_max <= 1e100:
        out = mapped + mean_vec[None, :]
        if not bool(np.all(np.isfinite(out))):
            raise XferError(f"{what} overflowed float64", code="xfer.overflow")
        return np.where(out == 0.0, 0.0, out)
    d_cols = int(mapped.shape[1])
    out = np.empty_like(mapped, dtype=np.float64)
    for j in range(d_cols):
        col_max = max(float(np.max(np.abs(mapped[:, j]))), abs(float(mean_vec[j])))
        if col_max == 0.0:
            out[:, j] = 0.0
        elif col_max > 1e100:
            _, exp_raw = math.frexp(col_max)
            e_j = max(-1022, min(1023, exp_raw - 1))
            s_j = math.ldexp(1.0, e_j)
            with np.errstate(over="ignore", under="ignore"):
                sum_u = (mapped[:, j] / s_j) + (float(mean_vec[j]) / s_j)
                col_out = np.ldexp(sum_u, e_j)
            if not bool(np.all(np.isfinite(col_out))):
                raise XferError(f"{what} overflowed float64", code="xfer.overflow")
            out[:, j] = col_out
        else:
            col_out = mapped[:, j] + float(mean_vec[j])
            if not bool(np.all(np.isfinite(col_out))):
                raise XferError(f"{what} overflowed float64", code="xfer.overflow")
            out[:, j] = col_out
    return np.where(out == 0.0, 0.0, out)


def _safe_subtract_mean(
    arr: NDArray[np.float64],
    mean_vec: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Compute ``(diff_u, scale)`` per column so ``arr - mean_vec[None, :] == scale * diff_u``."""
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float64), 0.0
    col_max = np.maximum(np.max(np.abs(arr), axis=0), np.abs(mean_vec))
    nz_idx = np.flatnonzero(col_max > 0.0)
    if nz_idx.size == 0:
        return np.zeros_like(arr, dtype=np.float64), 0.0

    _, exp0_raw = np.frexp(col_max[nz_idx])
    e0 = np.clip(exp0_raw.astype(np.int64) - 1, -1022, 1023)
    s0 = np.ldexp(np.ones(nz_idx.size, dtype=np.float64), e0.astype(np.int32))
    diff_s = (arr[:, nz_idx] / s0[None, :]) - (mean_vec[nz_idx] / s0)[None, :]
    dj_max = np.max(np.abs(diff_s), axis=0)
    act_local = np.flatnonzero(dj_max > 0.0)
    if act_local.size == 0:
        return np.zeros_like(arr, dtype=np.float64), 0.0

    act_cols = nz_idx[act_local]
    _, exp1_raw = np.frexp(dj_max[act_local])
    e1 = np.clip(exp1_raw.astype(np.int64) - 1, -1022, 1023)
    s1 = np.ldexp(np.ones(act_local.size, dtype=np.float64), e1.astype(np.int32))
    diff_act_unit = diff_s[:, act_local] / s1[None, :]

    exp_act = e0[act_local] + e1
    max_exp = int(np.max(exp_act))
    scale_exp = max(-1022, min(1023, max_exp))
    shifts = exp_act - scale_exp

    diff_out = np.zeros_like(arr, dtype=np.float64)
    keep = shifts >= -1074
    if bool(np.any(keep)):
        with np.errstate(under="ignore"):
            diff_out[:, act_cols[keep]] = np.ldexp(
                diff_act_unit[:, keep],
                shifts[keep].astype(np.int32)[None, :],
            )
    return diff_out, math.ldexp(1.0, scale_exp)


def _apply_affine_map(
    z: Any,
    source_mean: NDArray[np.float64],
    target_mean: NDArray[np.float64],
    core_mat: NDArray[np.float64],
    global_scale: float,
    source_basis: NDArray[np.float64] | None,
    target_basis: NDArray[np.float64] | None,
    source_dim: int,
    target_dim: int,
    what: str,
) -> NDArray[np.float64]:
    """Scale-safe affine operator supporting both dense and bottleneck-factored maps."""
    arr = _to_f64_array(z, "z")
    was_1d = arr.ndim == 1
    if was_1d:
        h2 = arr.reshape(1, -1)
    elif arr.ndim == 2:
        h2 = arr
    else:
        raise XferError(f"z must be 1-D or 2-D, got shape {arr.shape}", code="xfer.invalid")
    if int(h2.shape[1]) != source_dim:
        raise XferError(
            f"z trailing dimension ({h2.shape[1]}) must match source_dim ({source_dim})",
            code="xfer.shape_mismatch",
        )

    diff_u, sc_in = _safe_subtract_mean(h2, source_mean)
    if sc_in == 0.0 or global_scale == 0.0:
        mapped = np.zeros((h2.shape[0], target_dim), dtype=np.float64)
    else:
        if source_basis is not None and target_basis is not None:
            proj = _safe_matmul(diff_u, source_basis)
            core = _safe_matmul(proj, core_mat)
            prod_u = _safe_matmul(core, target_basis.T)
        else:
            prod_u = _safe_matmul(diff_u, core_mat)

        # Combine sc_in * global_scale in log-space before scaling prod_u
        p_max = float(np.max(np.abs(prod_u))) if prod_u.size > 0 else 0.0
        if p_max == 0.0:
            mapped = np.zeros((h2.shape[0], target_dim), dtype=np.float64)
        else:
            abs_g = abs(global_scale)
            sgn_g = 1.0 if global_scale >= 0.0 else -1.0
            log_eff = math.log(sc_in) + math.log(abs_g)
            log_total_max = log_eff + math.log(p_max)
            if log_total_max > _LOG_MAX_F64:
                raise XferError(f"{what} overflowed float64", code="xfer.overflow")
            if log_total_max < -745.0:
                mapped = np.zeros((h2.shape[0], target_dim), dtype=np.float64)
            else:
                sp = _pow2_scale(p_max)
                log_rest = log_eff + math.log(sp)
                with np.errstate(over="ignore", under="ignore"):
                    if abs(log_rest) > 700.0:
                        half = 0.5 * log_rest
                        mapped = ((prod_u / sp) * math.copysign(math.exp(half), sgn_g)) * math.exp(
                            log_rest - half
                        )
                    else:
                        mapped = (prod_u / sp) * math.copysign(math.exp(log_rest), sgn_g)
                if not bool(np.all(np.isfinite(mapped))):
                    raise XferError(f"{what} overflowed float64", code="xfer.overflow")

    out = _safe_add_mean(mapped, target_mean, what)
    if was_1d:
        return np.ascontiguousarray(out.reshape(target_dim), dtype=np.float64)
    return np.ascontiguousarray(out, dtype=np.float64)


def _sattolo_derangement(rng: np.random.Generator, n: int) -> list[int]:
    """Draw a uniformly random n-cycle derangement (strictly zero fixed points for ``n >= 2``)."""
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def _tie_aware_retrieval_metrics(
    queries: NDArray[np.float64],
    gallery: NDArray[np.float64],
    *,
    top_k: int,
) -> tuple[float, float]:
    """Compute exact tie-aware ``(recall@k, mrr)`` for 1-to-1 row-paired cosine retrieval."""
    n = int(queries.shape[0])
    if n == 0:
        return 0.0, 0.0
    uq, _ = _row_normalize_unit_sphere(queries)
    ug, _ = _row_normalize_unit_sphere(gallery)
    sims = np.clip(uq @ ug.T, -1.0, 1.0)
    k_eff = min(top_k, n)

    recalls: list[float] = []
    mrrs: list[float] = []
    for i in range(n):
        row = sims[i]
        s_ii = float(row[i])
        n_gt = int(np.sum(row > s_ii))
        n_eq = int(np.sum(row == s_ii))
        if n_gt >= k_eff:
            recalls.append(0.0)
        elif n_gt + n_eq <= k_eff:
            recalls.append(1.0)
        else:
            recalls.append(float(k_eff - n_gt) / float(n_eq))
        # Exact expected reciprocal rank over all tied positions [n_gt + 1 .. n_gt + n_eq]
        rr_sum = math.fsum(1.0 / float(r) for r in range(n_gt + 1, n_gt + n_eq + 1))
        mrrs.append(rr_sum / float(n_eq))

    return (
        _canonical_zero(math.fsum(recalls) / float(n)),
        _canonical_zero(math.fsum(mrrs) / float(n)),
    )


def _fit_scaled_orthogonal_operator(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fit a centered Pythagorean orthogonal Procrustes map using per-column clean centering."""
    n_tr, d_x = int(x_train.shape[0]), int(x_train.shape[1])
    d_y = int(y_train.shape[1])
    x_u, mu_x, x_scale = _center_scaled_clean(x_train)
    y_u, mu_y, y_scale = _center_scaled_clean(y_train)
    if n_tr < 2 or x_scale == 0.0 or y_scale == 0.0:
        return mu_x, mu_y, np.zeros((d_x, d_y), dtype=np.float64)

    rank_req = n_tr - 1 if (n_tr - 1) < min(d_x, d_y) else None
    pm_u = fit_procrustes_map(
        x_u,
        y_u,
        whitening_alpha=0.0,
        rank=rank_req,
        optimal_scale_mode="pythagorean",
    )
    m_unit = pm_u.matrix_m
    m_u_max = float(np.max(np.abs(m_unit))) if m_unit.size > 0 else 0.0
    if m_u_max == 0.0:
        return mu_x, mu_y, np.zeros((d_x, d_y), dtype=np.float64)

    log_ratio = math.log(y_scale) - math.log(x_scale)
    log_m_max = log_ratio + math.log(m_u_max)
    if log_m_max > _LOG_MAX_F64:
        raise XferError("orthogonal alignment linear_map overflowed float64", code="xfer.overflow")
    if log_m_max < -745.0:
        return mu_x, mu_y, np.zeros((d_x, d_y), dtype=np.float64)
    sm = _pow2_scale(m_u_max)
    log_rest = log_ratio + math.log(sm)
    with np.errstate(over="ignore", under="ignore"):
        if abs(log_rest) > 700.0:
            half = 0.5 * log_rest
            m_mat = ((m_unit / sm) * math.exp(half)) * math.exp(log_rest - half)
        else:
            m_mat = (m_unit / sm) * math.exp(log_rest)
    if not bool(np.all(np.isfinite(m_mat))):
        raise XferError("orthogonal alignment linear_map overflowed float64", code="xfer.overflow")
    return mu_x, mu_y, np.ascontiguousarray(m_mat, dtype=np.float64)


def _fit_scaled_ridge_operator(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    *,
    ridge_lam: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Fit a scale-invariant centered SVD ridge map ``Y_hat = mu_y + (X - mu_x) @ W``.

    When ``ridge_lam is None``, chooses the scale-invariant relative regularization parameter via
    exact closed-form Allen PRESS / leave-one-out cross-validation inside the training SVD.
    Returns ``(mu_x, mu_y, W, chosen_ridge_lam)``.
    """
    n_tr, d_x = int(x_train.shape[0]), int(x_train.shape[1])
    d_y = int(y_train.shape[1])
    x_u, mu_x, x_scale = _center_scaled_clean(x_train)
    y_u, mu_y, y_scale = _center_scaled_clean(y_train)

    if n_tr < 2 or x_scale == 0.0 or y_scale == 0.0:
        lam_out = 0.0 if ridge_lam is None else float(ridge_lam)
        return mu_x, mu_y, np.zeros((d_x, d_y), dtype=np.float64), _canonical_zero(lam_out)

    try:
        u_x, s_x, vt_x = np.linalg.svd(x_u, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(f"ridge alignment SVD failed: {exc}", code="xfer.linalg") from exc

    s_max = float(s_x[0]) if s_x.size > 0 else 0.0
    tol = max(n_tr, d_x) * _F64_EPS * s_max if s_max > 0.0 else 0.0
    r = int(np.sum(s_x > tol))
    if r == 0:
        lam_out = 0.0 if ridge_lam is None else float(ridge_lam)
        return mu_x, mu_y, np.zeros((d_x, d_y), dtype=np.float64), _canonical_zero(lam_out)

    u_r = u_x[:, :r]
    s_r = s_x[:r]
    vt_r = vt_x[:r, :]
    s2 = s_r * s_r
    mean_s2 = math.fsum(s2.tolist()) / float(r)
    uy = u_r.T @ y_u  # (r, d_y)

    if ridge_lam is not None:
        chosen_rel = float(ridge_lam)
    else:
        # Exact closed-form Allen PRESS / LOO over scale-invariant grid on training fold only
        best_loo = math.inf
        chosen_rel = _RIDGE_LOO_GRID[0]
        u_sq = u_r * u_r  # (n_tr, r)
        inv_n = 1.0 / float(n_tr)
        for cand in _RIDGE_LOO_GRID:
            lam_abs = cand * mean_s2
            shrink = s2 / (s2 + lam_abs) if lam_abs > 0.0 else np.ones_like(s2)
            y_hat_u = u_r @ (shrink[:, None] * uy)
            resid = y_u - y_hat_u
            row_err_sq = np.sum(resid * resid, axis=1)
            h_diag = inv_n + u_sq @ shrink
            denom = np.maximum(1.0 - h_diag, 1e-12)
            loo_err = math.fsum((row_err_sq / (denom * denom)).tolist())
            if loo_err < best_loo:
                best_loo = loo_err
                chosen_rel = cand

    lam_eff = chosen_rel * mean_s2
    filt = 1.0 / s_r if lam_eff == 0.0 else s_r / (s2 + lam_eff)
    # W_unit = V_r @ diag(filt) @ (U_r^T @ Y_u)
    w_unit = vt_r.T @ (filt[:, None] * uy)

    log_ratio = math.log(y_scale) - math.log(x_scale)
    w_u_max = float(np.max(np.abs(w_unit))) if w_unit.size > 0 else 0.0
    if w_u_max == 0.0:
        w_mat = np.zeros((d_x, d_y), dtype=np.float64)
    else:
        log_w_max = log_ratio + math.log(w_u_max)
        if log_w_max > _LOG_MAX_F64:
            raise XferError("ridge alignment linear_map overflowed float64", code="xfer.overflow")
        if log_w_max < -745.0:
            w_mat = np.zeros((d_x, d_y), dtype=np.float64)
        else:
            sw = _pow2_scale(w_u_max)
            log_rest = log_ratio + math.log(sw)
            with np.errstate(over="ignore", under="ignore"):
                if abs(log_rest) > 700.0:
                    half = 0.5 * log_rest
                    w_mat = ((w_unit / sw) * math.exp(half)) * math.exp(log_rest - half)
                else:
                    w_mat = (w_unit / sw) * math.exp(log_rest)
            if not bool(np.all(np.isfinite(w_mat))):
                raise XferError(
                    "ridge alignment linear_map overflowed float64", code="xfer.overflow"
                )
    return mu_x, mu_y, np.ascontiguousarray(w_mat, dtype=np.float64), _canonical_zero(chosen_rel)


def _make_kfold_splits(n: int, n_folds: int, seed: int) -> list[tuple[list[int], list[int]]]:
    """Deterministic balanced K-fold splits with ``eff_folds = min(n_folds, n)``."""
    eff_k = min(n_folds, n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    folds: list[list[int]] = [[] for _ in range(eff_k)]
    for pos, idx in enumerate(perm):
        folds[pos % eff_k].append(int(idx))
    splits: list[tuple[list[int], list[int]]] = []
    for f_idx in range(eff_k):
        val_idx = folds[f_idx]
        tr_idx = [i for j, fld in enumerate(folds) if j != f_idx for i in fld]
        splits.append((tr_idx, val_idx))
    return splits


# --------------------------------------------------------------------------- Part A: Plato's Key


@dataclass(frozen=True)
class PlatosKeyMap:
    """Minimal orthogonal-rotation + single-scalar cross-model latent key alignment map.

    Maps donor latent keys ``z_A`` into recipient key space via:

    * Dense form (``bottleneck_dim is None``):
      ``z_hat_B = target_mean + global_scale * (z_A - source_mean) @ rotation``;
    * Factored top-``k`` PCA bottleneck form (``bottleneck_dim is not None``):
      ``z_hat_B = target_mean + global_scale * ((z_A - source_mean) @ V_A) @ R @ V_B^T``
      without ever materializing a dense ``d_A x d_B`` matrix.
    """

    source_mean: NDArray[np.float64]
    target_mean: NDArray[np.float64]
    rotation: NDArray[np.float64]
    global_scale: float
    source_basis: NDArray[np.float64] | None
    target_basis: NDArray[np.float64] | None
    bottleneck_dim: int | None
    source_dim: int
    target_dim: int
    n_samples: int
    scale_mode: Literal["rms_ratio", "optimal"]
    proper_rotation: bool
    orthogonality_defect: float
    fit_r2: float
    fit_cosine: float
    map_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_mean", _freeze_array(self.source_mean))
        object.__setattr__(self, "target_mean", _freeze_array(self.target_mean))
        object.__setattr__(self, "rotation", _freeze_array(self.rotation))
        if self.source_basis is not None:
            object.__setattr__(self, "source_basis", _freeze_array(self.source_basis))
        if self.target_basis is not None:
            object.__setattr__(self, "target_basis", _freeze_array(self.target_basis))
        if (self.source_basis is None) != (self.target_basis is None):
            raise XferError(
                "PlatosKeyMap source_basis and target_basis must both be set or both be None",
                code="xfer.invalid",
            )
        if not self.map_digest:
            object.__setattr__(
                self,
                "map_digest",
                canonical_digest(self._digest_payload()),
            )

    @property
    def is_bottleneck_factored(self) -> bool:
        """True when stored in factored ``(source_basis, rotation, target_basis)`` form."""
        return self.source_basis is not None and self.target_basis is not None

    def apply(self, z: Any) -> NDArray[np.float64]:
        """Map 1-D ``(source_dim,)`` or 2-D ``(N, source_dim)`` donor keys to recipient space."""
        return _apply_affine_map(
            z,
            self.source_mean,
            self.target_mean,
            self.rotation,
            self.global_scale,
            self.source_basis,
            self.target_basis,
            self.source_dim,
            self.target_dim,
            "PlatosKeyMap.apply",
        )

    def _digest_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "bottleneck_dim": self.bottleneck_dim,
            "fit_cosine": self.fit_cosine,
            "fit_r2": self.fit_r2,
            "global_scale": self.global_scale,
            "n_samples": self.n_samples,
            "orthogonality_defect": self.orthogonality_defect,
            "proper_rotation": self.proper_rotation,
            "rotation_sha256": _array_sha256(self.rotation),
            "scale_mode": self.scale_mode,
            "source_dim": self.source_dim,
            "source_mean_sha256": _array_sha256(self.source_mean),
            "target_dim": self.target_dim,
            "target_mean_sha256": _array_sha256(self.target_mean),
        }
        if self.source_basis is not None and self.target_basis is not None:
            payload["source_basis_sha256"] = _array_sha256(self.source_basis)
            payload["target_basis_sha256"] = _array_sha256(self.target_basis)
        return payload

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "bottleneck_dim": self.bottleneck_dim,
            "fit_cosine": self.fit_cosine,
            "fit_r2": self.fit_r2,
            "global_scale": self.global_scale,
            "map_digest": self.map_digest,
            "n_samples": self.n_samples,
            "orthogonality_defect": self.orthogonality_defect,
            "proper_rotation": self.proper_rotation,
            "rotation": self.rotation.tolist(),
            "scale_mode": self.scale_mode,
            "source_dim": self.source_dim,
            "source_mean": self.source_mean.tolist(),
            "target_dim": self.target_dim,
            "target_mean": self.target_mean.tolist(),
        }
        if self.source_basis is not None and self.target_basis is not None:
            out["source_basis"] = self.source_basis.tolist()
            out["target_basis"] = self.target_basis.tolist()
        return out


def fit_platos_key(
    donor_keys: Any,
    recipient_keys: Any,
    *,
    bottleneck_dim: int | None = None,
    proper_rotation: bool = False,
    scale_mode: Literal["rms_ratio", "optimal"] = "rms_ratio",
) -> PlatosKeyMap:
    """Fit a minimal cross-model Plato's Key map (orthogonal rotation + global scale).

    Parameters
    ----------
    donor_keys, recipient_keys:
        Paired 2-D arrays ``(N, d_A)`` and ``(N, d_B)`` with ``N >= 2``.
    bottleneck_dim:
        Optional PCA bottleneck dimension ``k`` (``1 <= k <= min(d_A, d_B)``). When set,
        projects both spaces into top-``k`` principal components and fits a ``k x k``
        orthogonal rotation without ever materializing a ``d_A x d_B`` matrix.
    proper_rotation:
        When ``True``, enforces proper ambient ``SO(d)`` orientation ``det(M) = +1``
        (requires square ``d_A == d_B`` and, if ``bottleneck_dim`` is set, full ambient rank
        ``min(bottleneck_dim, N, d_A, d_B) == d_A``).
    scale_mode:
        ``"rms_ratio"`` sets ``s = ||Z_B_c||_F / ||Z_A_c||_F`` (or bottleneck equivalent);
        ``"optimal"`` sets the exact Pythagorean-optimal scalar
        ``s* = <Z_A_c R, Z_B_c> / ||Z_A_c R||_F^2``.
    """
    x_arr = _as_2d_matrix(donor_keys, "donor_keys", min_rows=2, min_cols=1)
    y_arr = _as_2d_matrix(recipient_keys, "recipient_keys", min_rows=2, min_cols=1)
    n, d_a = int(x_arr.shape[0]), int(x_arr.shape[1])
    n_y, d_b = int(y_arr.shape[0]), int(y_arr.shape[1])
    if n_y != n:
        raise XferError(
            f"recipient_keys rows ({n_y}) must match donor_keys rows ({n})",
            code="xfer.shape_mismatch",
        )

    proper_rot = _check_bool(proper_rotation, "proper_rotation")
    if proper_rot and d_a != d_b:
        raise XferError(
            f"proper_rotation=True requires square dimensions "
            f"(donor_dim={d_a} != recipient_dim={d_b})",
            code="xfer.invalid",
        )
    if type(scale_mode) is not str or scale_mode not in _PLATO_SCALE_MODES:
        raise XferError(
            f"scale_mode must be one of {sorted(_PLATO_SCALE_MODES)}, got {scale_mode!r}",
            code="xfer.invalid",
        )
    b_dim: int | None = None
    if bottleneck_dim is not None:
        b_dim = _check_int(
            bottleneck_dim,
            "bottleneck_dim",
            min_value=1,
            max_value=min(d_a, d_b),
        )
        if proper_rot and min(b_dim, n, d_a, d_b) < d_a:
            eff_req = min(b_dim, n, d_a, d_b)
            raise XferError(
                f"proper_rotation=True with bottleneck_dim requires full ambient rank "
                f"(min(bottleneck_dim, n, d_a, d_b)={eff_req} < dim={d_a})",
                code="xfer.invalid",
            )

    x_unit, mu_a, x_scale = _center_scaled_clean(x_arr)
    y_unit, mu_b, y_scale = _center_scaled_clean(y_arr)

    # Degenerate zero-variance source or target
    if x_scale == 0.0 or y_scale == 0.0:
        if b_dim is None:
            r_mat = np.eye(d_a, d_b, dtype=np.float64)
            v_a: NDArray[np.float64] | None = None
            v_b: NDArray[np.float64] | None = None
            eff_k_out: int | None = None
        else:
            eff_k = min(b_dim, n, d_a, d_b)
            v_a = np.eye(d_a, eff_k, dtype=np.float64)
            v_b = np.eye(d_b, eff_k, dtype=np.float64)
            r_mat = np.eye(eff_k, dtype=np.float64)
            eff_k_out = eff_k
        pred_const = np.broadcast_to(mu_b[None, :], (n, d_b))
        fit_r2 = 1.0 if y_scale == 0.0 else 0.0
        fit_cos = _mean_row_cosine(pred_const, y_arr)
        return PlatosKeyMap(
            source_mean=mu_a,
            target_mean=mu_b,
            rotation=r_mat,
            global_scale=0.0,
            source_basis=v_a,
            target_basis=v_b,
            bottleneck_dim=eff_k_out,
            source_dim=d_a,
            target_dim=d_b,
            n_samples=n,
            scale_mode=scale_mode,
            proper_rotation=proper_rot,
            orthogonality_defect=0.0,
            fit_r2=fit_r2,
            fit_cosine=fit_cos,
        )

    log_ratio = math.log(y_scale) - math.log(x_scale)
    log_xy = math.log(x_scale) + math.log(y_scale)

    try:
        if b_dim is None:
            cross = x_unit.T @ y_unit
            u_c, s_c, vt_c = np.linalg.svd(cross, full_matrices=False)
            r_mat, _, _ = _kabsch_rotation_and_gap(
                u_c,
                s_c,
                vt_c,
                proper_rotation=proper_rot,
                log_sigma_scale=log_xy,
            )
            v_a = None
            v_b = None
            eff_k_out = None
            x_eff = x_unit
            y_eff = y_unit
            z_eff = x_unit @ r_mat
        else:
            eff_k = min(b_dim, n, d_a, d_b)
            ov_a = min(n, d_a) if min(n, d_a) <= 512 else 16
            ov_b = min(n, d_b) if min(n, d_b) <= 512 else 16
            v_a = _compute_top_k_right_basis(x_unit, eff_k, oversample=ov_a, seed=0)
            v_b = _compute_top_k_right_basis(y_unit, eff_k, oversample=ov_b, seed=1)
            if proper_rot:
                # Orient both square bases into SO(d) before projecting so ambient
                # det(V_A @ R @ V_B^T) == det(V_A) * det(R) * det(V_B) == +1.
                if float(np.linalg.slogdet(v_a)[0]) < 0.0:
                    v_a = v_a.copy()
                    v_a[:, 0] *= -1.0
                if float(np.linalg.slogdet(v_b)[0]) < 0.0:
                    v_b = v_b.copy()
                    v_b[:, 0] *= -1.0
            x_eff = x_unit @ v_a  # (n, eff_k)
            y_eff = y_unit @ v_b  # (n, eff_k)
            cross_k = x_eff.T @ y_eff  # (eff_k, eff_k)
            u_c, s_c, vt_c = np.linalg.svd(cross_k, full_matrices=False)
            r_mat, _, _ = _kabsch_rotation_and_gap(
                u_c,
                s_c,
                vt_c,
                proper_rotation=proper_rot,
                log_sigma_scale=log_xy,
            )
            z_eff = x_eff @ r_mat
            eff_k_out = eff_k
    except np.linalg.LinAlgError as exc:
        raise XferError(f"Plato's Key SVD failed: {exc}", code="xfer.linalg") from exc

    orth_defect = _orthogonality_defect(r_mat)

    # Exact scale factor in log-space (scale-invariant across 1e-200..1e200)
    x_eff_sq = float(np.sum(x_eff * x_eff))
    y_eff_sq = float(np.sum(y_eff * y_eff))
    z_eff_sq = float(np.sum(z_eff * z_eff))

    if scale_mode == "rms_ratio":
        if x_eff_sq <= 0.0 or y_eff_sq <= 0.0:
            global_scale = 0.0
        else:
            log_s = log_ratio + 0.5 * (math.log(y_eff_sq) - math.log(x_eff_sq))
            if log_s > _LOG_MAX_F64:
                raise XferError(
                    "PlatosKeyMap global_scale overflowed float64", code="xfer.overflow"
                )
            global_scale = 0.0 if log_s < -745.0 else _canonical_zero(math.exp(log_s))
    else:
        # Pythagorean-optimal scalar s* = <Z_A_c R, Z_B_c> / ||Z_A_c R||_F^2
        if z_eff_sq <= 0.0:
            global_scale = 0.0
        else:
            inner = float(np.sum(z_eff * y_eff))
            s_unit = inner / z_eff_sq
            if proper_rot and s_unit < 0.0:
                s_unit = 0.0
            abs_su = abs(s_unit)
            if abs_su == 0.0:
                global_scale = 0.0
            else:
                log_s = log_ratio + math.log(abs_su)
                if log_s > _LOG_MAX_F64:
                    raise XferError(
                        "PlatosKeyMap global_scale overflowed float64", code="xfer.overflow"
                    )
                global_scale = (
                    0.0
                    if log_s < -745.0
                    else _canonical_zero(math.copysign(math.exp(log_s), s_unit))
                )

    provisional = PlatosKeyMap(
        source_mean=mu_a,
        target_mean=mu_b,
        rotation=r_mat,
        global_scale=global_scale,
        source_basis=v_a,
        target_basis=v_b,
        bottleneck_dim=eff_k_out,
        source_dim=d_a,
        target_dim=d_b,
        n_samples=n,
        scale_mode=scale_mode,
        proper_rotation=proper_rot,
        orthogonality_defect=orth_defect,
        fit_r2=0.0,
        fit_cosine=0.0,
        map_digest="provisional",
    )
    pred = provisional.apply(x_arr)
    fit_r2, _ = _safe_r2_and_rel_mse(pred, y_arr)
    fit_cos = _mean_row_cosine(pred, y_arr)

    return PlatosKeyMap(
        source_mean=mu_a,
        target_mean=mu_b,
        rotation=r_mat,
        global_scale=global_scale,
        source_basis=v_a,
        target_basis=v_b,
        bottleneck_dim=eff_k_out,
        source_dim=d_a,
        target_dim=d_b,
        n_samples=n,
        scale_mode=scale_mode,
        proper_rotation=proper_rot,
        orthogonality_defect=orth_defect,
        fit_r2=fit_r2,
        fit_cosine=fit_cos,
    )


@dataclass(frozen=True)
class ChainedKeyReport:
    """Closed-form multi-hop ``A -> B -> C`` Plato's Key composition and fidelity report."""

    chained_key: PlatosKeyMap
    key_ab_digest: str
    key_bc_digest: str
    direct_key_ac_digest: str | None
    source_dim: int
    intermediate_dim: int
    target_dim: int
    global_scale: float
    orthogonality_defect: float
    is_bottleneck_factored: bool
    chain_r2: float | None
    chain_cosine: float | None
    direct_r2: float | None
    direct_cosine: float | None
    chain_retention_ratio: float | None
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "chain_cosine": self.chain_cosine,
            "chain_r2": self.chain_r2,
            "chain_retention_ratio": self.chain_retention_ratio,
            "chained_key_digest": self.chained_key.map_digest,
            "direct_cosine": self.direct_cosine,
            "direct_key_ac_digest": self.direct_key_ac_digest,
            "direct_r2": self.direct_r2,
            "global_scale": self.global_scale,
            "intermediate_dim": self.intermediate_dim,
            "is_bottleneck_factored": self.is_bottleneck_factored,
            "key_ab_digest": self.key_ab_digest,
            "key_bc_digest": self.key_bc_digest,
            "orthogonality_defect": self.orthogonality_defect,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["chained_key"] = self.chained_key.to_json()
        out["report_digest"] = self.report_digest
        return out


def chain_platos_keys(
    key_ab: PlatosKeyMap,
    key_bc: PlatosKeyMap,
    *,
    eval_donor_keys: Any | None = None,
    eval_target_keys: Any | None = None,
    direct_key_ac: PlatosKeyMap | None = None,
) -> ChainedKeyReport:
    """Compose ``A -> B -> C`` Plato's Key maps in closed form and audit chaining fidelity.

    Preserves exact orthogonality for square dense maps and factored bottleneck representation
    without ever materializing a ``d_A x d_C`` dense matrix when either hop uses a bottleneck.
    """
    if not isinstance(key_ab, PlatosKeyMap):
        raise XferError(
            f"key_ab must be a PlatosKeyMap, got {type(key_ab).__name__}",
            code="xfer.invalid",
        )
    if not isinstance(key_bc, PlatosKeyMap):
        raise XferError(
            f"key_bc must be a PlatosKeyMap, got {type(key_bc).__name__}",
            code="xfer.invalid",
        )
    if key_ab.target_dim != key_bc.source_dim:
        raise XferError(
            f"key_ab.target_dim ({key_ab.target_dim}) must match "
            f"key_bc.source_dim ({key_bc.source_dim})",
            code="xfer.shape_mismatch",
        )
    if (eval_donor_keys is None) != (eval_target_keys is None):
        raise XferError(
            "eval_donor_keys and eval_target_keys must either both be provided or both be None",
            code="xfer.invalid",
        )
    if direct_key_ac is not None:
        if not isinstance(direct_key_ac, PlatosKeyMap):
            raise XferError(
                f"direct_key_ac must be a PlatosKeyMap, got {type(direct_key_ac).__name__}",
                code="xfer.invalid",
            )
        if (
            direct_key_ac.source_dim != key_ab.source_dim
            or direct_key_ac.target_dim != key_bc.target_dim
        ):
            raise XferError(
                f"direct_key_ac dims ({direct_key_ac.source_dim}, {direct_key_ac.target_dim}) "
                f"must match chained dims ({key_ab.source_dim}, {key_bc.target_dim})",
                code="xfer.shape_mismatch",
            )

    # Compose global_scale stably in log-space
    if key_ab.global_scale == 0.0 or key_bc.global_scale == 0.0:
        s_ac = 0.0
    else:
        log_s_ac = math.log(abs(key_ab.global_scale)) + math.log(abs(key_bc.global_scale))
        if log_s_ac > _LOG_MAX_F64:
            raise XferError("chained global_scale overflowed float64", code="xfer.overflow")
        sgn = (1.0 if key_ab.global_scale >= 0.0 else -1.0) * (
            1.0 if key_bc.global_scale >= 0.0 else -1.0
        )
        s_ac = 0.0 if log_s_ac < -745.0 else _canonical_zero(math.copysign(math.exp(log_s_ac), sgn))

    # Exact composed target mean: mu_C + s_BC * (mu_B1 - mu_B2) @ L_BC == key_bc.apply(mu_B1)
    mu_ac_target = key_bc.apply(key_ab.target_mean)

    # Compose linear operators cleanly across all 4 dense/bottleneck combinations
    ab_fact = key_ab.source_basis is not None and key_ab.target_basis is not None
    bc_fact = key_bc.source_basis is not None and key_bc.target_basis is not None

    if not ab_fact and not bc_fact:
        r_ac = _safe_matmul(key_ab.rotation, key_bc.rotation)
        v_a_ac: NDArray[np.float64] | None = None
        v_c_ac: NDArray[np.float64] | None = None
        b_dim_ac: int | None = None
    elif ab_fact and bc_fact:
        assert key_ab.source_basis is not None
        assert key_ab.target_basis is not None
        assert key_bc.source_basis is not None
        assert key_bc.target_basis is not None
        bridge = _safe_matmul(key_ab.target_basis.T, key_bc.source_basis)
        core = _safe_matmul(_safe_matmul(key_ab.rotation, bridge), key_bc.rotation)
        k1, k2 = int(core.shape[0]), int(core.shape[1])
        if k1 == k2:
            v_a_ac = key_ab.source_basis
            v_c_ac = key_bc.target_basis
            r_ac = core
            b_dim_ac = k1
        else:
            try:
                u_m, s_m, vt_m = np.linalg.svd(core, full_matrices=False)
            except np.linalg.LinAlgError as exc:
                raise XferError(f"bottleneck chain SVD failed: {exc}", code="xfer.linalg") from exc
            k_eff = int(s_m.size)
            v_a_ac = _safe_matmul(key_ab.source_basis, u_m)
            v_c_ac = _safe_matmul(key_bc.target_basis, vt_m.T)
            r_ac = np.diag(s_m)
            b_dim_ac = k_eff
    elif ab_fact:
        assert key_ab.source_basis is not None
        assert key_ab.target_basis is not None
        m_right = _safe_matmul(key_ab.target_basis.T, key_bc.rotation)  # (k1, d_c)
        q_c, r_c = np.linalg.qr(m_right.T, mode="reduced")
        v_a_ac = key_ab.source_basis
        v_c_ac = np.ascontiguousarray(q_c, dtype=np.float64)
        r_ac = _safe_matmul(key_ab.rotation, r_c.T)
        b_dim_ac = int(q_c.shape[1])
    else:
        assert key_bc.source_basis is not None
        assert key_bc.target_basis is not None
        m_left = _safe_matmul(key_ab.rotation, key_bc.source_basis)  # (d_a, k2)
        q_a, r_a = np.linalg.qr(m_left, mode="reduced")
        v_a_ac = np.ascontiguousarray(q_a, dtype=np.float64)
        v_c_ac = key_bc.target_basis
        r_ac = _safe_matmul(r_a, key_bc.rotation)
        b_dim_ac = int(q_a.shape[1])

    if v_a_ac is not None and v_c_ac is not None and r_ac.shape[0] != r_ac.shape[1]:
        try:
            u_m, s_m, vt_m = np.linalg.svd(r_ac, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise XferError(f"bottleneck chain SVD failed: {exc}", code="xfer.linalg") from exc
        k_eff = int(s_m.size)
        v_a_ac = _safe_matmul(v_a_ac, u_m)
        v_c_ac = _safe_matmul(v_c_ac, vt_m.T)
        r_ac = np.diag(s_m)
        b_dim_ac = k_eff

    proper_ac = key_ab.proper_rotation and key_bc.proper_rotation
    if proper_ac and v_a_ac is not None and v_c_ac is not None:
        # Enforce individual SO(d) orientation on every square factor while keeping
        # V_A @ R @ V_C^T exact (negating a basis column and its paired core row/col cancels).
        if v_a_ac.shape[0] == v_a_ac.shape[1] and float(np.linalg.slogdet(v_a_ac)[0]) < 0.0:
            v_a_ac = v_a_ac.copy()
            r_ac = r_ac.copy()
            v_a_ac[:, 0] *= -1.0
            r_ac[0, :] *= -1.0
        if v_c_ac.shape[0] == v_c_ac.shape[1] and float(np.linalg.slogdet(v_c_ac)[0]) < 0.0:
            v_c_ac = v_c_ac.copy()
            r_ac = r_ac.copy()
            v_c_ac[:, 0] *= -1.0
            r_ac[:, 0] *= -1.0

    orth_def = _orthogonality_defect(r_ac)

    provisional = PlatosKeyMap(
        source_mean=key_ab.source_mean,
        target_mean=mu_ac_target,
        rotation=r_ac,
        global_scale=s_ac,
        source_basis=v_a_ac,
        target_basis=v_c_ac,
        bottleneck_dim=b_dim_ac,
        source_dim=key_ab.source_dim,
        target_dim=key_bc.target_dim,
        n_samples=min(key_ab.n_samples, key_bc.n_samples),
        scale_mode=key_ab.scale_mode,
        proper_rotation=proper_ac,
        orthogonality_defect=orth_def,
        fit_r2=0.0,
        fit_cosine=0.0,
        map_digest="provisional",
    )

    chain_r2: float | None = None
    chain_cos: float | None = None
    direct_r2: float | None = None
    direct_cos: float | None = None
    retention: float | None = None

    if eval_donor_keys is not None and eval_target_keys is not None:
        ev_x = _as_2d_matrix(eval_donor_keys, "eval_donor_keys", min_rows=2, min_cols=1)
        ev_y = _as_2d_matrix(eval_target_keys, "eval_target_keys", min_rows=2, min_cols=1)
        if int(ev_x.shape[0]) != int(ev_y.shape[0]):
            raise XferError(
                f"eval_target_keys rows ({ev_y.shape[0]}) must match "
                f"eval_donor_keys rows ({ev_x.shape[0]})",
                code="xfer.shape_mismatch",
            )
        if int(ev_x.shape[1]) != key_ab.source_dim or int(ev_y.shape[1]) != key_bc.target_dim:
            raise XferError(
                "eval_donor_keys / eval_target_keys dims do not match chained key dims",
                code="xfer.shape_mismatch",
            )
        pred_chain = provisional.apply(ev_x)
        chain_r2, _ = _safe_r2_and_rel_mse(pred_chain, ev_y)
        chain_cos = _mean_row_cosine(pred_chain, ev_y)
        if direct_key_ac is not None:
            pred_direct = direct_key_ac.apply(ev_x)
            direct_r2, _ = _safe_r2_and_rel_mse(pred_direct, ev_y)
            direct_cos = _mean_row_cosine(pred_direct, ev_y)
            if direct_r2 > 1e-12:
                ratio = chain_r2 / direct_r2
                if math.isfinite(ratio):
                    retention = _canonical_zero(ratio)
        fit_r2_val = chain_r2
        fit_cos_val = chain_cos
        n_eff = int(ev_x.shape[0])
    else:
        if direct_key_ac is not None:
            direct_r2 = direct_key_ac.fit_r2
            direct_cos = direct_key_ac.fit_cosine
        fit_r2_val = _canonical_zero(min(key_ab.fit_r2, key_bc.fit_r2))
        fit_cos_val = _canonical_zero(min(key_ab.fit_cosine, key_bc.fit_cosine))
        n_eff = min(key_ab.n_samples, key_bc.n_samples)

    chained_key = PlatosKeyMap(
        source_mean=key_ab.source_mean,
        target_mean=mu_ac_target,
        rotation=r_ac,
        global_scale=s_ac,
        source_basis=v_a_ac,
        target_basis=v_c_ac,
        bottleneck_dim=b_dim_ac,
        source_dim=key_ab.source_dim,
        target_dim=key_bc.target_dim,
        n_samples=n_eff,
        scale_mode=key_ab.scale_mode,
        proper_rotation=proper_ac,
        orthogonality_defect=orth_def,
        fit_r2=fit_r2_val,
        fit_cosine=fit_cos_val,
    )

    return ChainedKeyReport(
        chained_key=chained_key,
        key_ab_digest=key_ab.map_digest,
        key_bc_digest=key_bc.map_digest,
        direct_key_ac_digest=None if direct_key_ac is None else direct_key_ac.map_digest,
        source_dim=key_ab.source_dim,
        intermediate_dim=key_ab.target_dim,
        target_dim=key_bc.target_dim,
        global_scale=s_ac,
        orthogonality_defect=orth_def,
        is_bottleneck_factored=chained_key.is_bottleneck_factored,
        chain_r2=chain_r2,
        chain_cosine=chain_cos,
        direct_r2=direct_r2,
        direct_cosine=direct_cos,
        chain_retention_ratio=retention,
    )


@dataclass(frozen=True)
class DarkMemoryUnlockReport:
    """Dark-memory unlocking evaluation with matched Mezzadri Haar & shuffled-key controls."""

    n_samples: int
    own_accuracy: float
    swapped_accuracy: float
    donor_accuracy: float | None
    total_recipient_misses: int
    n_recipient_misses: int
    n_dark_memories_recovered: int
    dark_memory_recovery_rate: float
    random_control_recovery_rate: float
    random_control_recovery_std: float
    random_control_accuracy: float
    shuffled_control_recovery_rate: float
    shuffled_control_recovery_std: float
    shuffled_control_accuracy: float
    lift_over_control: float
    beats_controls: bool
    n_random_controls: int
    seed: int
    key_map_digest: str
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "beats_controls": self.beats_controls,
            "dark_memory_recovery_rate": self.dark_memory_recovery_rate,
            "donor_accuracy": self.donor_accuracy,
            "key_map_digest": self.key_map_digest,
            "lift_over_control": self.lift_over_control,
            "n_dark_memories_recovered": self.n_dark_memories_recovered,
            "n_random_controls": self.n_random_controls,
            "n_recipient_misses": self.n_recipient_misses,
            "n_samples": self.n_samples,
            "own_accuracy": self.own_accuracy,
            "random_control_accuracy": self.random_control_accuracy,
            "random_control_recovery_rate": self.random_control_recovery_rate,
            "random_control_recovery_std": self.random_control_recovery_std,
            "seed": self.seed,
            "shuffled_control_accuracy": self.shuffled_control_accuracy,
            "shuffled_control_recovery_rate": self.shuffled_control_recovery_rate,
            "shuffled_control_recovery_std": self.shuffled_control_recovery_std,
            "swapped_accuracy": self.swapped_accuracy,
            "total_recipient_misses": self.total_recipient_misses,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["report_digest"] = self.report_digest
        return out


def _validate_answer_sequence(raw: object, expected_len: int, label: str) -> list[Any]:
    """Validate a 1-D sequence or 1-D ndarray of length ``expected_len``."""
    if isinstance(raw, str | bytes):
        raise XferError(
            f"{label} must be a sequence or 1-D array of predictions, got {type(raw).__name__}",
            code="xfer.invalid",
        )
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise XferError(
                f"{label} must be 1-D, got shape {raw.shape}",
                code="xfer.shape_mismatch",
            )
        items: list[Any] = list(raw.tolist())
    elif isinstance(raw, Sequence):
        items = list(raw)
    else:
        raise XferError(
            f"{label} must be a sequence or 1-D array, got {type(raw).__name__}",
            code="xfer.invalid",
        )
    if len(items) != expected_len:
        raise XferError(
            f"{label} length ({len(items)}) must match sample count ({expected_len})",
            code="xfer.shape_mismatch",
        )
    return items


def _validate_bool_mask(raw: object, expected_len: int, label: str) -> list[bool]:
    if isinstance(raw, str | bytes):
        raise XferError(f"{label} must be a 1-D boolean sequence/array", code="xfer.invalid")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.dtype != np.bool_:
            raise XferError(
                f"{label} must be a 1-D bool array, got shape {raw.shape} dtype {raw.dtype}",
                code="xfer.invalid",
            )
        items: Sequence[object] = raw.tolist()
    elif isinstance(raw, Sequence):
        items = raw
    else:
        raise XferError(f"{label} must be a 1-D boolean sequence/array", code="xfer.invalid")
    if len(items) != expected_len:
        raise XferError(
            f"{label} length ({len(items)}) must match sample count ({expected_len})",
            code="xfer.shape_mismatch",
        )
    out: list[bool] = []
    for i, val in enumerate(items):
        if not isinstance(val, bool | np.bool_):
            raise XferError(
                f"{label}[{i}] must be a bool, got {type(val).__name__}",
                code="xfer.invalid",
            )
        out.append(bool(val))
    return out


def unlock_dark_memories(
    key_map: PlatosKeyMap,
    donor_keys: Any,
    recipient_keys: Any,
    recipient_retrieve_fn: Callable[[NDArray[np.float64]], Sequence[Any]],
    ground_truth_answers: Sequence[Any],
    *,
    donor_retrieve_fn: Callable[[NDArray[np.float64]], Sequence[Any]] | None = None,
    dark_memory_mask: Sequence[bool] | NDArray[np.bool_] | None = None,
    n_random_controls: int = 16,
    seed: int = 0,
) -> DarkMemoryUnlockReport:
    """Unlock latent recipient dark memories by swapping rotated donor keys, with matched controls.

    Identifies recipient misses (optionally restricted to ``dark_memory_mask`` and/or items
    where ``donor_retrieve_fn`` succeeds), injects ``key_map.apply(donor_keys)`` into
    ``recipient_retrieve_fn``, and certifies lift over both:

    1. **Matched Mezzadri Haar random-rotation controls** preserving exact target mean, norms,
       spectrum, and pairwise distances around ``key_map.target_mean``;
    2. **Zero-fixed-point deranged shuffled-key controls** permuting swapped keys across queries.
    """
    if not isinstance(key_map, PlatosKeyMap):
        raise XferError(
            f"key_map must be a PlatosKeyMap, got {type(key_map).__name__}",
            code="xfer.invalid",
        )
    if not callable(recipient_retrieve_fn):
        raise XferError("recipient_retrieve_fn must be callable", code="xfer.invalid")
    if donor_retrieve_fn is not None and not callable(donor_retrieve_fn):
        raise XferError("donor_retrieve_fn must be callable or None", code="xfer.invalid")
    n_ctrl = _check_int(n_random_controls, "n_random_controls", min_value=1)
    seed_i = _check_int(seed, "seed", min_value=0)

    d_keys = _as_2d_matrix(donor_keys, "donor_keys", min_rows=2, min_cols=1)
    r_keys = _as_2d_matrix(recipient_keys, "recipient_keys", min_rows=2, min_cols=1)
    n = int(d_keys.shape[0])
    if int(r_keys.shape[0]) != n:
        raise XferError(
            f"recipient_keys rows ({r_keys.shape[0]}) must match donor_keys rows ({n})",
            code="xfer.shape_mismatch",
        )
    if int(d_keys.shape[1]) != key_map.source_dim:
        raise XferError(
            f"donor_keys dim ({d_keys.shape[1]}) must match key_map.source_dim "
            f"({key_map.source_dim})",
            code="xfer.shape_mismatch",
        )
    if int(r_keys.shape[1]) != key_map.target_dim:
        raise XferError(
            f"recipient_keys dim ({r_keys.shape[1]}) must match key_map.target_dim "
            f"({key_map.target_dim})",
            code="xfer.shape_mismatch",
        )

    gt = _validate_answer_sequence(ground_truth_answers, n, "ground_truth_answers")
    mask_flags = (
        None
        if dark_memory_mask is None
        else _validate_bool_mask(dark_memory_mask, n, "dark_memory_mask")
    )

    # 1. Recipient own accuracy & misses
    own_preds = _validate_answer_sequence(
        recipient_retrieve_fn(r_keys.copy()), n, "recipient_retrieve_fn(own)"
    )
    own_correct = [own_preds[i] == gt[i] for i in range(n)]
    own_acc = _canonical_zero(float(sum(own_correct)) / float(n))
    total_misses = sum(1 for c in own_correct if not c)

    eligible = [not c for c in own_correct]
    donor_acc: float | None = None
    if donor_retrieve_fn is not None:
        donor_preds = _validate_answer_sequence(
            donor_retrieve_fn(d_keys.copy()), n, "donor_retrieve_fn"
        )
        donor_correct = [donor_preds[i] == gt[i] for i in range(n)]
        donor_acc = _canonical_zero(float(sum(donor_correct)) / float(n))
        eligible = [eligible[i] and donor_correct[i] for i in range(n)]
    if mask_flags is not None:
        eligible = [eligible[i] and mask_flags[i] for i in range(n)]

    n_misses = sum(1 for e in eligible if e)

    # 2. Swapped Plato's Key retrieval
    swapped_keys = key_map.apply(d_keys)
    swapped_preds = _validate_answer_sequence(
        recipient_retrieve_fn(swapped_keys.copy()), n, "recipient_retrieve_fn(swapped)"
    )
    swapped_correct = [swapped_preds[i] == gt[i] for i in range(n)]
    swapped_acc = _canonical_zero(float(sum(swapped_correct)) / float(n))
    n_recovered = sum(1 for i in range(n) if eligible[i] and swapped_correct[i])
    rec_rate = _canonical_zero(float(n_recovered) / float(n_misses)) if n_misses > 0 else 0.0

    # 3. Matched Mezzadri Haar random-rotation control around key_map.target_mean
    mu_t = key_map.target_mean
    sw_centered_u, sw_sc = _safe_subtract_mean(swapped_keys, mu_t)
    use_subspace_rot = key_map.target_basis is not None and key_map.target_dim > 512 and sw_sc > 0.0
    if use_subspace_rot:
        assert key_map.target_basis is not None
        sub_coords = _safe_matmul(sw_centered_u, key_map.target_basis)
        rot_dim = int(key_map.target_basis.shape[1])
    else:
        sub_coords = sw_centered_u
        rot_dim = key_map.target_dim

    rng = np.random.default_rng(seed_i)
    rand_rec_rates: list[float] = []
    rand_accs: list[float] = []
    for _ in range(n_ctrl):
        q_rand = _haar_random_orthogonal(rng, rot_dim)
        if sw_sc == 0.0:
            rand_keys = np.broadcast_to(mu_t[None, :], (n, key_map.target_dim)).copy()
        else:
            rot_u = _safe_matmul(sub_coords, q_rand)
            if use_subspace_rot:
                assert key_map.target_basis is not None
                rot_u = _safe_matmul(rot_u, key_map.target_basis.T)
            rand_keys = _safe_add_mean(
                _safe_scale(rot_u, sw_sc), mu_t, "random-rotation control keys"
            )
        r_preds = _validate_answer_sequence(
            recipient_retrieve_fn(rand_keys.copy()), n, "recipient_retrieve_fn(random_control)"
        )
        r_corr = [r_preds[i] == gt[i] for i in range(n)]
        rand_accs.append(float(sum(r_corr)) / float(n))
        if n_misses > 0:
            r_rec = sum(1 for i in range(n) if eligible[i] and r_corr[i])
            rand_rec_rates.append(float(r_rec) / float(n_misses))
        else:
            rand_rec_rates.append(0.0)

    # 4. Zero-fixed-point deranged shuffled-key control
    shuf_rec_rates: list[float] = []
    shuf_accs: list[float] = []
    for _ in range(n_ctrl):
        perm = _sattolo_derangement(rng, n)
        shuf_keys = np.ascontiguousarray(swapped_keys[perm], dtype=np.float64)
        s_preds = _validate_answer_sequence(
            recipient_retrieve_fn(shuf_keys.copy()), n, "recipient_retrieve_fn(shuffled_control)"
        )
        s_corr = [s_preds[i] == gt[i] for i in range(n)]
        shuf_accs.append(float(sum(s_corr)) / float(n))
        if n_misses > 0:
            s_rec = sum(1 for i in range(n) if eligible[i] and s_corr[i])
            shuf_rec_rates.append(float(s_rec) / float(n_misses))
        else:
            shuf_rec_rates.append(0.0)

    rand_rate_mean = _canonical_zero(math.fsum(rand_rec_rates) / float(n_ctrl))
    rand_rate_var = math.fsum((r - rand_rate_mean) ** 2 for r in rand_rec_rates) / float(n_ctrl)
    rand_rate_std = _canonical_zero(math.sqrt(max(0.0, rand_rate_var)))
    rand_acc_mean = _canonical_zero(math.fsum(rand_accs) / float(n_ctrl))

    shuf_rate_mean = _canonical_zero(math.fsum(shuf_rec_rates) / float(n_ctrl))
    shuf_rate_var = math.fsum((r - shuf_rate_mean) ** 2 for r in shuf_rec_rates) / float(n_ctrl)
    shuf_rate_std = _canonical_zero(math.sqrt(max(0.0, shuf_rate_var)))
    shuf_acc_mean = _canonical_zero(math.fsum(shuf_accs) / float(n_ctrl))

    max_ctrl_rate = max(rand_rate_mean, shuf_rate_mean)
    lift = _canonical_zero(rec_rate - max_ctrl_rate)
    beats = bool(n_misses > 0 and rec_rate > rand_rate_mean and rec_rate > shuf_rate_mean)

    return DarkMemoryUnlockReport(
        n_samples=n,
        own_accuracy=own_acc,
        swapped_accuracy=swapped_acc,
        donor_accuracy=donor_acc,
        total_recipient_misses=total_misses,
        n_recipient_misses=n_misses,
        n_dark_memories_recovered=n_recovered,
        dark_memory_recovery_rate=rec_rate,
        random_control_recovery_rate=rand_rate_mean,
        random_control_recovery_std=rand_rate_std,
        random_control_accuracy=rand_acc_mean,
        shuffled_control_recovery_rate=shuf_rate_mean,
        shuffled_control_recovery_std=shuf_rate_std,
        shuffled_control_accuracy=shuf_acc_mean,
        lift_over_control=lift,
        beats_controls=beats,
        n_random_controls=n_ctrl,
        seed=seed_i,
        key_map_digest=key_map.map_digest,
    )


# ----------------------------------------------------------------------- Part B: Platonic Reasoning


@dataclass(frozen=True)
class AnchorCeilingReport:
    """Exact Anchor Ceiling Theorem canonical-correlation decomposition report.

    Decomposes anchor energy in whitened canonical coordinates into:

    * **Predictable world signal:** ``C = diag(rho_i^2)`` with mean ``(1/k) sum rho_i^2``;
    * **Irreducible anchor nuisance floor:** ``N(g) = (1/k) tr(I - C) = 1 - (1/k) sum rho_i^2``
      (exact linear-map MSE floor no target encoder or pair budget can overcome);
    * **Rotation-only penalty:** ``(1/k) tr((I - C^{1/2})^2) = (1/k) sum (1 - rho_i)^2``,
      equal to the exact MSE gap between orthogonal rotation and polar linear alignment.
    """

    n_samples: int
    anchor_dim: int
    target_dim: int
    effective_dim: int
    ridge_lam: float
    canonical_correlations: tuple[float, ...]
    predictable_signal_spectrum: tuple[float, ...]
    predictable_signal_fraction: float
    irreducible_anchor_nuisance: float
    linear_map_mse_floor: float
    rotation_only_mse_floor: float
    rotation_only_penalty: float
    linear_vs_rotation_gap: float
    recommendation: Literal["orthogonal_rotation", "polar_linear_map"]
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "anchor_dim": self.anchor_dim,
            "canonical_correlations": list(self.canonical_correlations),
            "effective_dim": self.effective_dim,
            "irreducible_anchor_nuisance": self.irreducible_anchor_nuisance,
            "linear_map_mse_floor": self.linear_map_mse_floor,
            "linear_vs_rotation_gap": self.linear_vs_rotation_gap,
            "n_samples": self.n_samples,
            "predictable_signal_fraction": self.predictable_signal_fraction,
            "predictable_signal_spectrum": list(self.predictable_signal_spectrum),
            "recommendation": self.recommendation,
            "ridge_lam": self.ridge_lam,
            "rotation_only_mse_floor": self.rotation_only_mse_floor,
            "rotation_only_penalty": self.rotation_only_penalty,
            "target_dim": self.target_dim,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["report_digest"] = self.report_digest
        return out


def audit_anchor_alignment_ceiling(
    anchor_embeddings: Any,
    target_embeddings: Any,
    *,
    ridge_lam: float = 1e-4,
) -> AnchorCeilingReport:
    """Audit the exact theoretical Anchor Alignment Ceiling via stable thin-SVD CCA.

    Scale-invariant across ``1e-200..1e200`` and never forms ``X^T X`` (never squares
    condition number ``kappa``).

    Notes
    -----
    Empirical CCA is evaluated in-sample: when ``n <= d_a + d_b``, weak regularization can
    exhibit finite-sample CCA upward inflation (approaching ``1.0`` as ``n - 1 <= d_a + d_b``).
    In that regime, use a stronger ``ridge_lam`` or evaluate held-out alignment via
    cross-validation with :func:`fit_platonic_bridge` or :func:`platonic_view_search`.
    """
    a_arr = _as_2d_matrix(anchor_embeddings, "anchor_embeddings", min_rows=2, min_cols=1)
    b_arr = _as_2d_matrix(target_embeddings, "target_embeddings", min_rows=2, min_cols=1)
    n, d_a = int(a_arr.shape[0]), int(a_arr.shape[1])
    n_b, d_b = int(b_arr.shape[0]), int(b_arr.shape[1])
    if n_b != n:
        raise XferError(
            f"target_embeddings rows ({n_b}) must match anchor_embeddings rows ({n})",
            code="xfer.shape_mismatch",
        )
    lam = _check_nonneg_float(ridge_lam, "ridge_lam")

    a_unit, _, a_scale = _center_scaled_clean(a_arr)
    b_unit, _, b_scale = _center_scaled_clean(b_arr)

    if a_scale == 0.0 or b_scale == 0.0:
        return AnchorCeilingReport(
            n_samples=n,
            anchor_dim=d_a,
            target_dim=d_b,
            effective_dim=0,
            ridge_lam=lam,
            canonical_correlations=(),
            predictable_signal_spectrum=(),
            predictable_signal_fraction=0.0,
            irreducible_anchor_nuisance=1.0,
            linear_map_mse_floor=1.0,
            rotation_only_mse_floor=1.0,
            rotation_only_penalty=0.0,
            linear_vs_rotation_gap=0.0,
            recommendation="polar_linear_map",
        )

    try:
        u_a, s_a, _ = np.linalg.svd(a_unit, full_matrices=False)
        u_b, s_b, _ = np.linalg.svd(b_unit, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"anchor ceiling whitening SVD failed: {exc}",
            code="xfer.linalg",
        ) from exc

    tol_a = max(n, d_a) * _F64_EPS * float(s_a[0]) if s_a.size > 0 else 0.0
    tol_b = max(n, d_b) * _F64_EPS * float(s_b[0]) if s_b.size > 0 else 0.0
    r_a = int(np.sum(s_a > tol_a))
    r_b = int(np.sum(s_b > tol_b))
    k_eff = min(r_a, r_b)
    if k_eff == 0:
        return AnchorCeilingReport(
            n_samples=n,
            anchor_dim=d_a,
            target_dim=d_b,
            effective_dim=0,
            ridge_lam=lam,
            canonical_correlations=(),
            predictable_signal_spectrum=(),
            predictable_signal_fraction=0.0,
            irreducible_anchor_nuisance=1.0,
            linear_map_mse_floor=1.0,
            rotation_only_mse_floor=1.0,
            rotation_only_penalty=0.0,
            linear_vs_rotation_gap=0.0,
            recommendation="polar_linear_map",
        )

    sa_r = s_a[:r_a]
    sb_r = s_b[:r_b]
    if lam == 0.0:
        q_a = u_a[:, :r_a]
        q_b = u_b[:, :r_b]
    else:
        mean_sa2 = math.fsum((sa_r * sa_r).tolist()) / float(r_a)
        mean_sb2 = math.fsum((sb_r * sb_r).tolist()) / float(r_b)
        sqrt_la = math.sqrt(lam * mean_sa2)
        sqrt_lb = math.sqrt(lam * mean_sb2)
        w_a = sa_r / np.hypot(sa_r, sqrt_la)
        w_b = sb_r / np.hypot(sb_r, sqrt_lb)
        q_a = u_a[:, :r_a] * w_a[None, :]
        q_b = u_b[:, :r_b] * w_b[None, :]

    try:
        s_cca = np.linalg.svd(q_a.T @ q_b, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"canonical correlation SVD failed: {exc}",
            code="xfer.linalg",
        ) from exc

    rhos = tuple(_canonical_zero(min(1.0, max(0.0, float(v)))) for v in s_cca[:k_eff].tolist())
    rho_sq = tuple(_canonical_zero(r * r) for r in rhos)
    k_f = float(k_eff)

    sig_frac = _canonical_zero(min(1.0, max(0.0, math.fsum(rho_sq) / k_f)))
    nuisance = _canonical_zero(min(1.0, max(0.0, 1.0 - sig_frac)))
    rot_mse = _canonical_zero(math.fsum(2.0 * (1.0 - r) for r in rhos) / k_f)
    rot_penalty = _canonical_zero(math.fsum((1.0 - r) ** 2 for r in rhos) / k_f)
    gap = _canonical_zero(max(0.0, rot_mse - nuisance))

    rec: Literal["orthogonal_rotation", "polar_linear_map"] = (
        "orthogonal_rotation" if (rot_penalty <= 0.05 and nuisance <= 0.25) else "polar_linear_map"
    )

    return AnchorCeilingReport(
        n_samples=n,
        anchor_dim=d_a,
        target_dim=d_b,
        effective_dim=k_eff,
        ridge_lam=lam,
        canonical_correlations=rhos,
        predictable_signal_spectrum=rho_sq,
        predictable_signal_fraction=sig_frac,
        irreducible_anchor_nuisance=nuisance,
        linear_map_mse_floor=nuisance,
        rotation_only_mse_floor=rot_mse,
        rotation_only_penalty=rot_penalty,
        linear_vs_rotation_gap=gap,
        recommendation=rec,
    )


@dataclass(frozen=True)
class AnchorActiveSelectionResult:
    """Anchor-driven active labeling-pair selection result."""

    strategy: Literal["farthest_first", "leverage_d_opt", "k_medoids"]
    n_candidates: int
    budget_k: int
    embedding_dim: int
    selected_indices: tuple[int, ...]
    coverage_radius: float
    quantization_distortion: float
    selected_condition_number: float | None
    effective_rank: float
    random_baseline_coverage_radius: float
    random_baseline_distortion: float
    coverage_reduction_fraction: float
    beats_random_coverage: bool
    seed: int
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "beats_random_coverage": self.beats_random_coverage,
            "budget_k": self.budget_k,
            "coverage_radius": self.coverage_radius,
            "coverage_reduction_fraction": self.coverage_reduction_fraction,
            "effective_rank": self.effective_rank,
            "embedding_dim": self.embedding_dim,
            "n_candidates": self.n_candidates,
            "quantization_distortion": self.quantization_distortion,
            "random_baseline_coverage_radius": self.random_baseline_coverage_radius,
            "random_baseline_distortion": self.random_baseline_distortion,
            "seed": self.seed,
            "selected_condition_number": self.selected_condition_number,
            "selected_indices": list(self.selected_indices),
            "strategy": self.strategy,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["report_digest"] = self.report_digest
        return out


def _subset_coverage_and_distortion_unit(
    x_unit: NDArray[np.float64],
    indices: Sequence[int],
) -> tuple[float, float]:
    """Compute ``(coverage_radius_unit, mean_distortion_unit)`` for a subset of rows."""
    n = int(x_unit.shape[0])
    min_d = np.full(n, math.inf, dtype=np.float64)
    for idx in indices:
        diff = x_unit - x_unit[idx][None, :]
        d_i = np.linalg.norm(diff, axis=1)
        min_d = np.minimum(min_d, d_i)
    cov_u = float(np.max(min_d)) if n > 0 else 0.0
    dist_u = math.fsum(min_d.tolist()) / float(n) if n > 0 else 0.0
    return cov_u, dist_u


def _farthest_first_indices(x_unit: NDArray[np.float64], budget_k: int) -> list[int]:
    """Deterministic Gonzalez max-min k-center selection seeded at farthest point from centroid."""
    n = int(x_unit.shape[0])
    centroid_dists = np.linalg.norm(x_unit, axis=1)
    first = int(np.argmax(centroid_dists))
    selected = [first]
    chosen = np.zeros(n, dtype=np.bool_)
    chosen[first] = True
    min_d = np.linalg.norm(x_unit - x_unit[first][None, :], axis=1)
    for _ in range(1, budget_k):
        scores = np.where(chosen, -1.0, min_d)
        nxt = int(np.argmax(scores))
        selected.append(nxt)
        chosen[nxt] = True
        d_new = np.linalg.norm(x_unit - x_unit[nxt][None, :], axis=1)
        min_d = np.minimum(min_d, d_new)
    return selected


def _k_medoids_indices(x_unit: NDArray[np.float64], budget_k: int) -> list[int]:
    """Deterministic farthest-first seeded k-medoids minimizing quantization distortion."""
    n = int(x_unit.shape[0])
    medoids = _farthest_first_indices(x_unit, budget_k)
    if budget_k == n:
        return medoids

    for _ in range(25):
        # Assign every candidate to its nearest current medoid
        dist_mat = np.empty((n, budget_k), dtype=np.float64)
        for m_pos, m_idx in enumerate(medoids):
            dist_mat[:, m_pos] = np.linalg.norm(x_unit - x_unit[m_idx][None, :], axis=1)
        assign = np.argmin(dist_mat, axis=1)

        changed = False
        medoid_set = set(medoids)
        for m_pos in range(budget_k):
            members = np.flatnonzero(assign == m_pos)
            if members.size <= 1:
                continue
            pts = x_unit[members]
            if members.size <= 512:
                # Exact medoid minimizing sum of pairwise Euclidean distances inside cluster
                # Gram-based O(m^2) memory avoids O(m^2 * d) 3-D broadcast blowup
                n2 = np.sum(pts * pts, axis=1)
                pw_sq = np.maximum(0.0, n2[:, None] + n2[None, :] - 2.0 * (pts @ pts.T))
                pw = np.sqrt(pw_sq)
                np.fill_diagonal(pw, 0.0)
                tot = np.sum(pw, axis=1)
                best_local = int(np.argmin(tot))
            else:
                centroid = np.mean(pts, axis=0)
                best_local = int(np.argmin(np.linalg.norm(pts - centroid[None, :], axis=1)))
            cand_idx = int(members[best_local])
            if cand_idx != medoids[m_pos] and cand_idx not in medoid_set:
                medoid_set.remove(medoids[m_pos])
                medoids[m_pos] = cand_idx
                medoid_set.add(cand_idx)
                changed = True
        if not changed:
            break
    return medoids


def select_anchor_labeling_samples(
    unlabeled_anchor_embeddings: Any,
    budget_k: int,
    *,
    strategy: Literal["farthest_first", "leverage_d_opt", "k_medoids"] = "farthest_first",
    seed: int = 0,
) -> AnchorActiveSelectionResult:
    """Select ``budget_k`` maximally informative unlabeled anchor samples prior to labeling.

    Strategies (all strictly deterministic given ``unlabeled_anchor_embeddings``):

    * ``"farthest_first"``: max-min k-center greedy covering seeded at farthest from centroid;
    * ``"leverage_d_opt"``: D-optimal log-det volume maximization via
      :func:`arah.fb.epistasis.select_active_probes_d_optimal` for optimal linear-map conditioning;
    * ``"k_medoids"``: farthest-first seeded k-medoids minimizing quantization distortion.
    """
    x_arr = _as_2d_matrix(
        unlabeled_anchor_embeddings, "unlabeled_anchor_embeddings", min_rows=1, min_cols=1
    )
    n, d = int(x_arr.shape[0]), int(x_arr.shape[1])
    k = _check_int(budget_k, "budget_k", min_value=1, max_value=n)
    if type(strategy) is not str or strategy not in _SELECTION_STRATEGIES:
        raise XferError(
            f"strategy must be one of {sorted(_SELECTION_STRATEGIES)}, got {strategy!r}",
            code="xfer.invalid",
        )
    seed_i = _check_int(seed, "seed", min_value=0)

    x_unit, _, x_scale = _center_scaled_clean(x_arr)
    if x_scale == 0.0:
        sel = tuple(range(k))
        return AnchorActiveSelectionResult(
            strategy=strategy,
            n_candidates=n,
            budget_k=k,
            embedding_dim=d,
            selected_indices=sel,
            coverage_radius=0.0,
            quantization_distortion=0.0,
            selected_condition_number=None,
            effective_rank=0.0,
            random_baseline_coverage_radius=0.0,
            random_baseline_distortion=0.0,
            coverage_reduction_fraction=0.0,
            beats_random_coverage=False,
            seed=seed_i,
        )

    if strategy == "farthest_first":
        selected_list = _farthest_first_indices(x_unit, k)
    elif strategy == "k_medoids":
        selected_list = _k_medoids_indices(x_unit, k)
    else:
        # "leverage_d_opt": scale-normalized coordinates, reduced to thin SVD when d > n
        row_sq = np.sum(x_unit * x_unit, axis=1)
        rms = math.sqrt(math.fsum(row_sq.tolist()) / float(n))
        coords = x_unit / rms if rms > 0.0 else x_unit
        if d > n:
            try:
                u_c, s_c, _ = np.linalg.svd(coords, full_matrices=False)
            except np.linalg.LinAlgError as exc:
                raise XferError(f"leverage_d_opt SVD failed: {exc}", code="xfer.linalg") from exc
            coords = u_c * s_c[None, :]
        try:
            plan = select_active_probes_d_optimal(coords, k, reg=1e-6)
        except FeedbackError as exc:
            raise XferError(str(exc), code="xfer.invalid") from None
        selected_list = list(plan.selected_indices)

    selected_tuple = tuple(int(i) for i in selected_list)

    # Coverage radius and quantization distortion in original units (log-space overflow check)
    cov_u, dist_u = _subset_coverage_and_distortion_unit(x_unit, selected_tuple)
    log_xs = math.log(x_scale)
    cov_rad = _log_norm_to_float(cov_u, log_xs, "coverage_radius")
    quant_dist = _log_norm_to_float(dist_u, log_xs, "quantization_distortion")

    # Selected subset conditioning & effective rank (participation ratio)
    x_sel_u = x_unit[list(selected_tuple)]
    if k == 1:
        s_norm = _safe_fro_norm(x_sel_u)
        cond_num: float | None = 1.0 if s_norm > 0.0 else None
        eff_rank = 1.0 if s_norm > 0.0 else 0.0
    else:
        sel_c, _, sel_sc = _center_scaled_clean(x_sel_u)
        if sel_sc == 0.0:
            cond_num = None
            eff_rank = 0.0
        else:
            eff_rank, _ = _participation_ratio_from_unit(sel_c)
            try:
                sv = np.linalg.svd(sel_c, compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise XferError(
                    f"selected subset conditioning SVD failed: {exc}", code="xfer.linalg"
                ) from exc
            r_target = min(k - 1, d)
            s_max = float(sv[0]) if sv.size > 0 else 0.0
            s_min = float(sv[r_target - 1]) if sv.size >= r_target else 0.0
            if s_max <= 0.0 or s_min <= 1e-15 * s_max:
                cond_num = None
            else:
                ratio_c = s_max / s_min
                cond_num = _canonical_zero(ratio_c) if math.isfinite(ratio_c) else None

    # Random-subset baseline comparison (16 trials)
    rng = np.random.default_rng(seed_i)
    n_rand = 16
    rand_covs_u: list[float] = []
    rand_dists_u: list[float] = []
    for _ in range(n_rand):
        r_idx = rng.choice(n, size=k, replace=False).tolist()
        rc_u, rd_u = _subset_coverage_and_distortion_unit(x_unit, r_idx)
        rand_covs_u.append(rc_u)
        rand_dists_u.append(rd_u)
    mean_rc_u = math.fsum(rand_covs_u) / float(n_rand)
    mean_rd_u = math.fsum(rand_dists_u) / float(n_rand)
    rand_cov = _log_norm_to_float(mean_rc_u, log_xs, "random_baseline_coverage_radius")
    rand_dist = _log_norm_to_float(mean_rd_u, log_xs, "random_baseline_distortion")

    red_frac = _canonical_zero((mean_rc_u - cov_u) / mean_rc_u) if mean_rc_u > 0.0 else 0.0
    beats_rand = bool(k < n and cov_u < mean_rc_u)

    return AnchorActiveSelectionResult(
        strategy=strategy,
        n_candidates=n,
        budget_k=k,
        embedding_dim=d,
        selected_indices=selected_tuple,
        coverage_radius=cov_rad,
        quantization_distortion=quant_dist,
        selected_condition_number=cond_num,
        effective_rank=eff_rank,
        random_baseline_coverage_radius=rand_cov,
        random_baseline_distortion=rand_dist,
        coverage_reduction_fraction=red_frac,
        beats_random_coverage=beats_rand,
        seed=seed_i,
    )


@dataclass(frozen=True)
class ViewSearchScore:
    """Leak-free K-fold cross-validated score for a single candidate view generator."""

    view_name: str
    target_dim: int
    recall_at_k: float
    mrr: float
    alignment_r2: float
    mean_cosine: float
    anchor_ceiling_signal: float
    irreducible_anchor_nuisance: float
    gap_to_anchor_ceiling: float
    rank: int

    def to_json(self) -> dict[str, Any]:
        return {
            "alignment_r2": self.alignment_r2,
            "anchor_ceiling_signal": self.anchor_ceiling_signal,
            "gap_to_anchor_ceiling": self.gap_to_anchor_ceiling,
            "irreducible_anchor_nuisance": self.irreducible_anchor_nuisance,
            "mean_cosine": self.mean_cosine,
            "mrr": self.mrr,
            "rank": self.rank,
            "recall_at_k": self.recall_at_k,
            "target_dim": self.target_dim,
            "view_name": self.view_name,
        }


@dataclass(frozen=True)
class PlatonicViewSearchResult:
    """Platonic View Search (PVS) ranking across candidate unpaired view generators."""

    best_view_name: str
    ranked_view_names: tuple[str, ...]
    view_scores: Mapping[str, ViewSearchScore]
    n_pairs: int
    anchor_dim: int
    n_folds: int
    top_k: int
    seed: int
    gap_to_anchor_ceiling: float
    report_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "view_scores", MappingProxyType(dict(self.view_scores)))
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "anchor_dim": self.anchor_dim,
            "best_view_name": self.best_view_name,
            "gap_to_anchor_ceiling": self.gap_to_anchor_ceiling,
            "n_folds": self.n_folds,
            "n_pairs": self.n_pairs,
            "ranked_view_names": list(self.ranked_view_names),
            "seed": self.seed,
            "top_k": self.top_k,
            "view_scores": {k: v.to_json() for k, v in sorted(self.view_scores.items())},
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["report_digest"] = self.report_digest
        return out


def platonic_view_search(
    anchor_paired: Any,
    candidate_view_embeddings: Mapping[str, Any],
    *,
    n_folds: int = 5,
    top_k: int = 1,
    ridge_lam: float | None = None,
    seed: int = 0,
) -> PlatonicViewSearchResult:
    """Rank candidate unpaired view generators via leak-free K-fold CV alignment & retrieval.

    Parameters
    ----------
    anchor_paired:
        2-D array ``(n_pairs, d_a)`` of paired anchor embeddings (``n_pairs >= 2``).
    candidate_view_embeddings:
        Non-empty mapping ``{view_name: target_embeddings (n_pairs, d_t)}``.
    n_folds:
        Number of cross-validation folds (``>= 2``, clamped to ``min(n_folds, n_pairs)``).
    top_k:
        Retrieval cutoff ``k >= 1`` for held-out ``recall@k``.
    ridge_lam:
        Optional non-negative relative ridge regularization; when ``None``, selected strictly
        inside each training fold via exact closed-form Allen PRESS / LOO.
    seed:
        Deterministic RNG seed for fold partitioning.
    """
    x_arr = _as_2d_matrix(anchor_paired, "anchor_paired", min_rows=2, min_cols=1)
    n, d_a = int(x_arr.shape[0]), int(x_arr.shape[1])
    if not isinstance(candidate_view_embeddings, Mapping) or len(candidate_view_embeddings) == 0:
        raise XferError(
            "candidate_view_embeddings must be a non-empty mapping of view_name -> 2-D array",
            code="xfer.invalid",
        )
    k_folds_req = _check_int(n_folds, "n_folds", min_value=2)
    k_top = _check_int(top_k, "top_k", min_value=1)
    seed_i = _check_int(seed, "seed", min_value=0)
    lam_opt = None if ridge_lam is None else _check_nonneg_float(ridge_lam, "ridge_lam")

    parsed_views: dict[str, NDArray[np.float64]] = {}
    for raw_name, raw_emb in candidate_view_embeddings.items():
        v_name = _check_str(raw_name, "candidate_view_embeddings key")
        v_mat = _as_2d_matrix(
            raw_emb, f"candidate_view_embeddings[{v_name!r}]", min_rows=2, min_cols=1
        )
        if int(v_mat.shape[0]) != n:
            raise XferError(
                f"candidate_view_embeddings[{v_name!r}] rows ({v_mat.shape[0]}) != "
                f"anchor_paired rows ({n})",
                code="xfer.shape_mismatch",
            )
        parsed_views[v_name] = v_mat

    splits = _make_kfold_splits(n, k_folds_req, seed_i)
    eff_folds = len(splits)

    provisional_scores: list[tuple[str, int, float, float, float, float, float, float, float]] = []
    for v_name in sorted(parsed_views):
        y_mat = parsed_views[v_name]
        d_t = int(y_mat.shape[1])
        _, _, y_scale_view = _center_scaled_clean(y_mat)
        is_const_view = y_scale_view == 0.0

        k_eff = min(k_top, n)
        if is_const_view:
            # Zero-variance / constant collapsed view: never award spurious R^2 = 1 or cos = 1
            r2_oof = 0.0
            mean_cos = 0.0
            recall_k = _canonical_zero(float(k_eff) / float(n))
            mrr_val = _canonical_zero(math.fsum(1.0 / float(r) for r in range(1, n + 1)) / float(n))
            ceil_sig = 0.0
            ceil_nuis = 1.0
            gap_ceil = 0.0
        else:
            y_oof = np.empty((n, d_t), dtype=np.float64)
            fold_means = np.empty((n, d_t), dtype=np.float64)

            for tr_idx, val_idx in splits:
                mu_x, mu_y, w_mat, _ = _fit_scaled_ridge_operator(
                    x_arr[tr_idx], y_mat[tr_idx], ridge_lam=lam_opt
                )
                preds_val = _apply_affine_map(
                    x_arr[val_idx],
                    mu_x,
                    mu_y,
                    w_mat,
                    1.0,
                    None,
                    None,
                    d_a,
                    d_t,
                    f"platonic_view_search[{v_name!r}]",
                )
                y_oof[val_idx] = preds_val
                fold_means[val_idx] = mu_y[None, :]

            r2_oof, _ = _safe_r2_and_rel_mse(y_oof, y_mat)

            # Leak-free retrieval: center each OOF prediction and gallery by that query's train mean
            ug_rows_list: list[float] = []
            recalls_q: list[float] = []
            mrrs_q: list[float] = []
            for i in range(n):
                mu_i = fold_means[i]
                q_c, _ = _safe_subtract_mean(y_oof[i : i + 1], mu_i)
                g_c, _ = _safe_subtract_mean(y_mat, mu_i)
                uq_i, mza = _row_normalize_unit_sphere(q_c)
                ug_i, mzb = _row_normalize_unit_sphere(g_c)
                sims_i = np.clip((uq_i @ ug_i.T).ravel(), -1.0, 1.0)
                s_ii = float(sims_i[i])
                if bool(mza[0]) and bool(mzb[i]):
                    ug_rows_list.append(s_ii)
                else:
                    ug_rows_list.append(0.0)
                n_gt = int(np.sum(sims_i > s_ii))
                n_eq = int(np.sum(sims_i == s_ii))
                if n_gt >= k_eff:
                    recalls_q.append(0.0)
                elif n_gt + n_eq <= k_eff:
                    recalls_q.append(1.0)
                else:
                    recalls_q.append(float(k_eff - n_gt) / float(n_eq))
                rr_sum = math.fsum(1.0 / float(r) for r in range(n_gt + 1, n_gt + n_eq + 1))
                mrrs_q.append(rr_sum / float(n_eq))

            recall_k = _canonical_zero(math.fsum(recalls_q) / float(n))
            mrr_val = _canonical_zero(math.fsum(mrrs_q) / float(n))
            mean_cos = _canonical_zero(math.fsum(ug_rows_list) / float(n))

            ceiling = audit_anchor_alignment_ceiling(
                x_arr,
                y_mat,
                ridge_lam=1e-4 if lam_opt is None else lam_opt,
            )
            ceil_sig = ceiling.predictable_signal_fraction
            ceil_nuis = ceiling.irreducible_anchor_nuisance
            gap_ceil = _canonical_zero(max(0.0, ceil_sig - max(0.0, r2_oof)))
        provisional_scores.append(
            (
                v_name,
                d_t,
                recall_k,
                mrr_val,
                r2_oof,
                mean_cos,
                ceil_sig,
                ceil_nuis,
                gap_ceil,
            )
        )

    # Sort descending by (recall@k, mrr, alignment_r2), tie-breaking deterministically by view_name
    provisional_scores.sort(key=lambda item: (-item[2], -item[3], -item[4], item[0]))

    scores_map: dict[str, ViewSearchScore] = {}
    ranked_names: list[str] = []
    for rank_idx, item in enumerate(provisional_scores, start=1):
        v_name, d_t, rec_k, mrr_v, r2_v, cos_v, ceil_sig, ceil_nuis, gap_c = item
        ranked_names.append(v_name)
        scores_map[v_name] = ViewSearchScore(
            view_name=v_name,
            target_dim=d_t,
            recall_at_k=rec_k,
            mrr=mrr_v,
            alignment_r2=r2_v,
            mean_cosine=cos_v,
            anchor_ceiling_signal=ceil_sig,
            irreducible_anchor_nuisance=ceil_nuis,
            gap_to_anchor_ceiling=gap_c,
            rank=rank_idx,
        )

    best_name = ranked_names[0]
    best_gap = scores_map[best_name].gap_to_anchor_ceiling

    return PlatonicViewSearchResult(
        best_view_name=best_name,
        ranked_view_names=tuple(ranked_names),
        view_scores=scores_map,
        n_pairs=n,
        anchor_dim=d_a,
        n_folds=eff_folds,
        top_k=k_top,
        seed=seed_i,
        gap_to_anchor_ceiling=best_gap,
    )


@dataclass(frozen=True)
class PlatonicBridge:
    """Few-pair closed-form cross-modal bridge aligning frozen anchors to frozen LM text space."""

    source_mean: NDArray[np.float64]
    target_mean: NDArray[np.float64]
    linear_map: NDArray[np.float64]
    requested_mode: str
    selected_mode: Literal["orthogonal", "polar_linear"]
    ridge_lam: float | None
    anchor_dim: int
    text_dim: int
    n_pairs: int
    fit_r2: float
    cv_orthogonal_rel_mse: float | None
    cv_linear_rel_mse: float | None
    cv_orthogonal_mrr: float | None
    cv_linear_mrr: float | None
    anchor_nuisance_floor: float
    corpus_text_embeddings: NDArray[np.float64] | None
    corpus_texts: tuple[str, ...] | None
    bridge_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_mean", _freeze_array(self.source_mean))
        object.__setattr__(self, "target_mean", _freeze_array(self.target_mean))
        object.__setattr__(self, "linear_map", _freeze_array(self.linear_map))
        if self.corpus_text_embeddings is not None:
            object.__setattr__(
                self, "corpus_text_embeddings", _freeze_array(self.corpus_text_embeddings)
            )
        if not self.bridge_digest:
            object.__setattr__(
                self,
                "bridge_digest",
                canonical_digest(self._digest_payload()),
            )

    def align_anchor(self, query_anchor_embeddings: Any) -> NDArray[np.float64]:
        """Map 1-D ``(anchor_dim,)`` or 2-D ``(Q, anchor_dim)`` anchors into text space."""
        return _apply_affine_map(
            query_anchor_embeddings,
            self.source_mean,
            self.target_mean,
            self.linear_map,
            1.0,
            None,
            None,
            self.anchor_dim,
            self.text_dim,
            "PlatonicBridge.align_anchor",
        )

    def retrieve_context(
        self,
        query_anchor_embeddings: Any,
        *,
        top_k: int = 5,
        corpus_text_embeddings: Any | None = None,
        corpus_texts: Sequence[str] | None = None,
    ) -> tuple[list[tuple[int, float, str | None]], ...]:
        """Retrieve top-``k`` cosine-similar text corpus entries per aligned anchor query."""
        k_req = _check_int(top_k, "top_k", min_value=1)

        if corpus_text_embeddings is not None:
            corpus_mat = _as_2d_matrix(
                corpus_text_embeddings, "corpus_text_embeddings", min_rows=1, min_cols=1
            )
            if int(corpus_mat.shape[1]) != self.text_dim:
                raise XferError(
                    f"corpus_text_embeddings dim ({corpus_mat.shape[1]}) must match "
                    f"bridge text_dim ({self.text_dim})",
                    code="xfer.shape_mismatch",
                )
            texts_tuple: tuple[str, ...] | None = None
            if corpus_texts is not None:
                texts_tuple = _validate_corpus_texts(corpus_texts, int(corpus_mat.shape[0]))
        else:
            if corpus_texts is not None:
                raise XferError(
                    "corpus_texts cannot be overridden without corpus_text_embeddings",
                    code="xfer.invalid",
                )
            if self.corpus_text_embeddings is None:
                raise XferError(
                    "no corpus_text_embeddings configured on PlatonicBridge",
                    code="xfer.invalid",
                )
            corpus_mat = self.corpus_text_embeddings
            texts_tuple = self.corpus_texts

        q_arr = _to_f64_array(query_anchor_embeddings, "query_anchor_embeddings")
        if q_arr.ndim == 1:
            q_2d = q_arr.reshape(1, -1)
        elif q_arr.ndim == 2:
            q_2d = q_arr
        else:
            raise XferError(
                f"query_anchor_embeddings must be 1-D or 2-D, got shape {q_arr.shape}",
                code="xfer.invalid",
            )
        if int(q_2d.shape[1]) != self.anchor_dim:
            raise XferError(
                f"query_anchor_embeddings dim ({q_2d.shape[1]}) must match "
                f"bridge anchor_dim ({self.anchor_dim})",
                code="xfer.shape_mismatch",
            )

        aligned = self.align_anchor(q_2d)
        uq, _ = _row_normalize_unit_sphere(aligned)
        uc, _ = _row_normalize_unit_sphere(corpus_mat)
        sims = np.clip(uq @ uc.T, -1.0, 1.0)

        n_q = int(aligned.shape[0])
        m_corpus = int(corpus_mat.shape[0])
        k_eff = min(k_req, m_corpus)
        results: list[list[tuple[int, float, str | None]]] = []
        for qi in range(n_q):
            row = sims[qi]
            ranked_idx = sorted(range(m_corpus), key=lambda idx: (-float(row[idx]), idx))[:k_eff]
            hits: list[tuple[int, float, str | None]] = [
                (
                    int(idx),
                    _canonical_zero(float(row[idx])),
                    None if texts_tuple is None else texts_tuple[idx],
                )
                for idx in ranked_idx
            ]
            results.append(hits)
        return tuple(results)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "anchor_dim": self.anchor_dim,
            "anchor_nuisance_floor": self.anchor_nuisance_floor,
            "corpus_digest": (
                None
                if self.corpus_text_embeddings is None
                else _array_sha256(self.corpus_text_embeddings)
            ),
            "corpus_size": (
                0
                if self.corpus_text_embeddings is None
                else int(self.corpus_text_embeddings.shape[0])
            ),
            "cv_linear_mrr": self.cv_linear_mrr,
            "cv_linear_rel_mse": self.cv_linear_rel_mse,
            "cv_orthogonal_mrr": self.cv_orthogonal_mrr,
            "cv_orthogonal_rel_mse": self.cv_orthogonal_rel_mse,
            "fit_r2": self.fit_r2,
            "has_corpus_texts": self.corpus_texts is not None,
            "linear_map_sha256": _array_sha256(self.linear_map),
            "n_pairs": self.n_pairs,
            "requested_mode": self.requested_mode,
            "ridge_lam": self.ridge_lam,
            "selected_mode": self.selected_mode,
            "source_mean_sha256": _array_sha256(self.source_mean),
            "target_mean_sha256": _array_sha256(self.target_mean),
            "text_dim": self.text_dim,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["bridge_digest"] = self.bridge_digest
        out["linear_map"] = self.linear_map.tolist()
        out["source_mean"] = self.source_mean.tolist()
        out["target_mean"] = self.target_mean.tolist()
        return out


def _validate_corpus_texts(corpus_texts: Sequence[str], expected_len: int) -> tuple[str, ...]:
    if isinstance(corpus_texts, str | bytes) or not isinstance(corpus_texts, Sequence):
        raise XferError("corpus_texts must be a sequence of strings", code="xfer.invalid")
    if len(corpus_texts) != expected_len:
        raise XferError(
            f"corpus_texts length ({len(corpus_texts)}) must match "
            f"corpus_text_embeddings rows ({expected_len})",
            code="xfer.shape_mismatch",
        )
    return tuple(
        _check_str(t, f"corpus_texts[{i}]", allow_empty=True) for i, t in enumerate(corpus_texts)
    )


def fit_platonic_bridge(
    anchor_pairs: Any,
    text_pairs: Any,
    *,
    mode: Literal["auto", "orthogonal", "polar_linear", "ridge"] = "auto",
    ridge_lam: float | None = None,
    corpus_text_embeddings: Any | None = None,
    corpus_texts: Sequence[str] | None = None,
    n_folds: int = 5,
) -> PlatonicBridge:
    """Fit a few-pair closed-form cross-modal bridge from anchor embeddings to text space.

    When ``mode="auto"``, compares centered Orthogonal Procrustes vs closed-form SVD
    ridge/polar linear alignment via strictly leak-free K-fold / LOO cross-validation and
    automatically selects the winning map.
    """
    x_arr = _as_2d_matrix(anchor_pairs, "anchor_pairs", min_rows=2, min_cols=1)
    y_arr = _as_2d_matrix(text_pairs, "text_pairs", min_rows=2, min_cols=1)
    n, d_a = int(x_arr.shape[0]), int(x_arr.shape[1])
    n_y, d_t = int(y_arr.shape[0]), int(y_arr.shape[1])
    if n_y != n:
        raise XferError(
            f"text_pairs rows ({n_y}) must match anchor_pairs rows ({n})",
            code="xfer.shape_mismatch",
        )
    if type(mode) is not str or mode not in _BRIDGE_MODES:
        raise XferError(
            f"mode must be one of {sorted(_BRIDGE_MODES)}, got {mode!r}",
            code="xfer.invalid",
        )
    lam_opt = None if ridge_lam is None else _check_nonneg_float(ridge_lam, "ridge_lam")
    k_folds_req = _check_int(n_folds, "n_folds", min_value=2)

    corpus_mat: NDArray[np.float64] | None = None
    corpus_txt_tuple: tuple[str, ...] | None = None
    if corpus_text_embeddings is not None:
        corpus_mat = _as_2d_matrix(
            corpus_text_embeddings, "corpus_text_embeddings", min_rows=1, min_cols=1
        )
        if int(corpus_mat.shape[1]) != d_t:
            raise XferError(
                f"corpus_text_embeddings dim ({corpus_mat.shape[1]}) must match "
                f"text_pairs dim ({d_t})",
                code="xfer.shape_mismatch",
            )
        if corpus_texts is not None:
            corpus_txt_tuple = _validate_corpus_texts(corpus_texts, int(corpus_mat.shape[0]))
    elif corpus_texts is not None:
        raise XferError(
            "corpus_texts requires corpus_text_embeddings to be provided",
            code="xfer.invalid",
        )

    ceiling = audit_anchor_alignment_ceiling(
        x_arr,
        y_arr,
        ridge_lam=1e-4 if lam_opt is None else lam_opt,
    )

    cv_orth_rel: float | None = None
    cv_lin_rel: float | None = None
    cv_orth_mrr: float | None = None
    cv_lin_mrr: float | None = None

    if mode == "auto":
        splits = _make_kfold_splits(n, k_folds_req, seed=0)
        oof_orth = np.empty((n, d_t), dtype=np.float64)
        oof_lin = np.empty((n, d_t), dtype=np.float64)

        for tr_idx, val_idx in splits:
            x_tr, y_tr = x_arr[tr_idx], y_arr[tr_idx]
            x_val = x_arr[val_idx]
            n_tr = len(tr_idx)
            if n_tr >= 2:
                mu_x_o, mu_y_o, w_o = _fit_scaled_orthogonal_operator(x_tr, y_tr)
                oof_orth[val_idx] = _apply_affine_map(
                    x_val,
                    mu_x_o,
                    mu_y_o,
                    w_o,
                    1.0,
                    None,
                    None,
                    d_a,
                    d_t,
                    "fit_platonic_bridge(cv_orthogonal)",
                )
            else:
                oof_orth[val_idx] = np.broadcast_to(y_tr[0][None, :], (len(val_idx), d_t))

            mu_x_tr, mu_y_tr, w_tr, _ = _fit_scaled_ridge_operator(x_tr, y_tr, ridge_lam=lam_opt)
            oof_lin[val_idx] = _apply_affine_map(
                x_val,
                mu_x_tr,
                mu_y_tr,
                w_tr,
                1.0,
                None,
                None,
                d_a,
                d_t,
                "fit_platonic_bridge(cv_linear)",
            )

        _, cv_orth_rel = _safe_r2_and_rel_mse(oof_orth, y_arr)
        _, cv_lin_rel = _safe_r2_and_rel_mse(oof_lin, y_arr)
        _, cv_orth_mrr = _tie_aware_retrieval_metrics(oof_orth, y_arr, top_k=1)
        _, cv_lin_mrr = _tie_aware_retrieval_metrics(oof_lin, y_arr, top_k=1)

        if cv_orth_rel <= cv_lin_rel * (1.0 + 1e-6):
            chosen_mode: Literal["orthogonal", "polar_linear"] = "orthogonal"
        else:
            chosen_mode = "polar_linear"
    elif mode == "orthogonal":
        chosen_mode = "orthogonal"
    else:
        chosen_mode = "polar_linear"

    _, _, x_full_sc = _center_scaled_clean(x_arr)
    _, _, y_full_sc = _center_scaled_clean(y_arr)
    chosen_lam: float | None = None

    if chosen_mode == "orthogonal":
        mu_src, mu_tgt, lin_mat = _fit_scaled_orthogonal_operator(x_arr, y_arr)
        if x_full_sc == 0.0 or y_full_sc == 0.0:
            fit_r2 = 1.0 if y_full_sc == 0.0 else 0.0
        else:
            pred_full = _apply_affine_map(
                x_arr,
                mu_src,
                mu_tgt,
                lin_mat,
                1.0,
                None,
                None,
                d_a,
                d_t,
                "fit_platonic_bridge(fit)",
            )
            fit_r2, _ = _safe_r2_and_rel_mse(pred_full, y_arr)
    else:
        mu_src, mu_tgt, lin_mat, chosen_lam_f = _fit_scaled_ridge_operator(
            x_arr, y_arr, ridge_lam=lam_opt
        )
        chosen_lam = chosen_lam_f
        if x_full_sc == 0.0 or y_full_sc == 0.0:
            fit_r2 = 1.0 if y_full_sc == 0.0 else 0.0
        else:
            pred_full = _apply_affine_map(
                x_arr,
                mu_src,
                mu_tgt,
                lin_mat,
                1.0,
                None,
                None,
                d_a,
                d_t,
                "fit_platonic_bridge(fit)",
            )
            fit_r2, _ = _safe_r2_and_rel_mse(pred_full, y_arr)

    return PlatonicBridge(
        source_mean=mu_src,
        target_mean=mu_tgt,
        linear_map=lin_mat,
        requested_mode=mode,
        selected_mode=chosen_mode,
        ridge_lam=chosen_lam,
        anchor_dim=d_a,
        text_dim=d_t,
        n_pairs=n,
        fit_r2=fit_r2,
        cv_orthogonal_rel_mse=cv_orth_rel,
        cv_linear_rel_mse=cv_lin_rel,
        cv_orthogonal_mrr=cv_orth_mrr,
        cv_linear_mrr=cv_lin_mrr,
        anchor_nuisance_floor=ceiling.irreducible_anchor_nuisance,
        corpus_text_embeddings=corpus_mat,
        corpus_texts=corpus_txt_tuple,
    )
