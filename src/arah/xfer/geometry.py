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
    "NSPCertificate",
    "audit_compressed_sensing_nsp",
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
    norm_s = (
        math.sqrt(math.fsum((scaled * scaled).ravel().tolist()))
        if arr.size <= 4096
        else float(np.linalg.norm(scaled.ravel()))
    )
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
    norm_s = (
        math.sqrt(math.fsum((scaled * scaled).ravel().tolist()))
        if arr.size <= 4096
        else float(np.linalg.norm(scaled.ravel()))
    )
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
    with np.errstate(over="ignore", under="ignore"):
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
    with np.errstate(over="ignore", under="ignore"):
        if abs(log_rest) > 700.0:
            half = 0.5 * log_rest
            out = ((prod_u / sp) * math.exp(half)) * math.exp(log_rest - half)
        else:
            out = (prod_u / sp) * math.exp(log_rest)
    if not bool(np.all(np.isfinite(out))):
        raise XferError("matrix multiplication overflowed float64", code="xfer.overflow")
    return out


# --------------------------------------------------------------------------- Geometric metrics


def _participation_ratio_from_unit(x_unit: NDArray[np.float64]) -> tuple[float, float]:
    """Compute ``(PR, top1_variance_share)`` from power-of-2 scaled centered matrix ``x_unit``."""
    if x_unit.size == 0 or float(np.max(np.abs(x_unit))) == 0.0:
        return 0.0, 0.0
    n, d = int(x_unit.shape[0]), int(x_unit.shape[1])
    if d > 2 * n or n > 2 * d:
        # Fast exact Gram eigendecomposition for high-aspect matrices:
        # PR = (sum lambda_i)^2 / sum lambda_i^2 matches SVD to full float64 precision
        # because any mode with sigma_i / sigma_1 < 1e-8 contributes < 1e-16 to sum sigma^2.
        fro = _safe_fro_norm(x_unit)
        if fro == 0.0 or not math.isfinite(fro):
            return 0.0, 0.0
        xn = x_unit / fro
        gram = (xn @ xn.T) if d > 2 * n else (xn.T @ xn)
        gram = 0.5 * (gram + gram.T)
        try:
            eigs = np.linalg.eigvalsh(gram)
        except np.linalg.LinAlgError as exc:
            raise XferError(
                f"Gram eigendecomposition failed in participation ratio: {exc}",
                code="xfer.linalg",
            ) from exc
        lam_pos = np.maximum(eigs, 0.0)
        lam_max = float(lam_pos[-1]) if lam_pos.size > 0 else 0.0
        if lam_max <= 0.0:
            return 0.0, 0.0
        lam_norm = lam_pos / lam_max
        sum_s2 = math.fsum(lam_norm.tolist())
        sum_s4 = math.fsum((lam_norm * lam_norm).tolist())
        if sum_s2 <= 0.0 or sum_s4 <= 0.0:
            return 0.0, 0.0
        pr = (sum_s2 * sum_s2) / sum_s4
        top1_share = 1.0 / sum_s2
        return _canonical_zero(pr), _canonical_zero(min(1.0, max(0.0, top1_share)))

    try:
        svals = np.linalg.svd(x_unit, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"SVD failed in participation ratio: {exc}",
            code="xfer.linalg",
        ) from exc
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


def _welch_coherence_bound(n_vectors: int, dim: int) -> float:
    """Exact Welch lower bound ``sqrt((M - d) / (d * (M - 1)))`` when ``M > d >= 1``, else 0.0."""
    if dim < 1 or n_vectors <= dim:
        return 0.0
    return _canonical_zero(math.sqrt(float(n_vectors - dim) / float(dim * (n_vectors - 1))))


def _empirical_mutual_coherence(arr: NDArray[np.float64], *, block_size: int = 512) -> float:
    """Exact scale-invariant mutual coherence ``max_{i != j} |<v_hat_i, v_hat_j>|``.

    Handles zero rows gracefully and block-computes in ``block_size x block_size`` tiles
    whenever ``M > 1024`` so peak memory stays bounded.
    """
    m = int(arr.shape[0])
    if m < 2 or arr.size == 0:
        return 0.0
    row_max = np.max(np.abs(arr), axis=1)
    nonzero = row_max > 0.0
    nz_count = int(np.sum(nonzero))
    if nz_count < 2:
        return 0.0

    # Normalize only nonzero rows using per-row max scaling (scale-invariant across 1e-308..1e308)
    nz_rows = arr[nonzero]
    scaled = nz_rows / row_max[nonzero, None]
    norms = np.sqrt(np.sum(scaled * scaled, axis=1))
    valid = norms > 0.0
    if int(np.sum(valid)) < 2:
        return 0.0
    unit_rows = np.ascontiguousarray(scaled[valid] / norms[valid, None], dtype=np.float64)
    k = int(unit_rows.shape[0])

    if k <= 1024:
        gram = np.abs(unit_rows @ unit_rows.T)
        np.fill_diagonal(gram, 0.0)
        mu = float(np.max(gram))
    else:
        mu = 0.0
        for i0 in range(0, k, block_size):
            i1 = min(i0 + block_size, k)
            ui = unit_rows[i0:i1]
            for j0 in range(i0, k, block_size):
                j1 = min(j0 + block_size, k)
                uj = unit_rows[j0:j1]
                blk = np.abs(ui @ uj.T)
                if i0 == j0:
                    np.fill_diagonal(blk, 0.0)
                blk_max = float(np.max(blk))
                if blk_max > mu:
                    mu = blk_max
    return _canonical_zero(min(1.0, max(0.0, mu)))


def _donoho_elad_max_sparsity(mu: float) -> int | None:
    """Exact Donoho--Elad unique sparse recovery ceiling ``floor(0.5 * (1 + 1 / mu))``.

    Returns ``None`` when ``mu == 0.0`` (orthogonal dictionary with no coherence wall)
    or when ``1 / mu`` overflows float64 (never returns ``inf``).
    """
    if mu <= 0.0 or not math.isfinite(mu):
        return None
    with np.errstate(over="ignore", divide="ignore"):
        inv_mu = 1.0 / mu
        ceiling = 0.5 * (1.0 + inv_mu)
    if not math.isfinite(ceiling):
        return None
    # Guard exact integer boundaries (e.g. simplex ETF mu = 1 / (2k - 1)) against few-ULP roundoff
    if ceiling < 1e10:
        nearest = round(ceiling)
        tol = 64.0 * _F64_EPS * max(1.0, abs(ceiling))
        if abs(ceiling - nearest) <= tol:
            return nearest
    return math.floor(ceiling)


def _exact_mann_whitney_auroc_arrays(
    scores: NDArray[np.float64],
    labels_bin: NDArray[np.int8],
) -> float:
    """Exact tie-aware Mann--Whitney U AUROC using integer doubled mid-ranks.

    Rank-invariant across arbitrary finite float64 scales (e.g. ``1e308`` or ``1e-308``)
    because only total order comparisons on ``scores`` are performed.
    """
    n = int(scores.shape[0])
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels_bin[order]

    doubled_pos_rank_sum = 0
    n_pos = 0
    i = 0
    while i < n:
        j = i + 1
        si = float(s_sorted[i])
        while j < n and float(s_sorted[j]) == si:
            j += 1
        doubled_mid_rank = i + j + 1
        pos_in_group = int(np.sum(y_sorted[i:j] == 1))
        if pos_in_group > 0:
            doubled_pos_rank_sum += pos_in_group * doubled_mid_rank
            n_pos += pos_in_group
        i = j

    n_neg = n - n_pos
    doubled_u = doubled_pos_rank_sum - n_pos * (n_pos + 1)
    denom = 2 * n_pos * n_neg
    auroc = doubled_u / denom
    return _canonical_zero(min(1.0, max(0.0, float(auroc))))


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
    d_x = int(xn.shape[1])
    d_y = int(yn.shape[1])
    if n < max(d_x, d_y):
        k_mat = xn @ xn.T
        l_mat = yn @ yn.T
        num = math.fsum((k_mat * l_mat).ravel().tolist())
        den_x = _safe_fro_norm(k_mat)
        den_y = _safe_fro_norm(l_mat)
    else:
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
    """Preflight representation-geometry cleanliness, attention-sink, and coherence report."""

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
    welch_coherence_bound: float = 0.0
    empirical_mutual_coherence: float = 0.0
    welch_excess: float = 0.0
    donoho_elad_max_sparsity: int | None = None
    overcomplete_ratio: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "cka_transfer_decoupled": self.cka_transfer_decoupled,
            "debiased_linear_cka": self.debiased_linear_cka,
            "direct_unaligned_mse": self.direct_unaligned_mse,
            "donoho_elad_max_sparsity": self.donoho_elad_max_sparsity,
            "donor_dim": self.donor_dim,
            "donor_top1_variance_share": self.donor_top1_variance_share,
            "empirical_mutual_coherence": self.empirical_mutual_coherence,
            "entity_interference": self.entity_interference,
            "mlp_neuron_peak_to_rms_max": self.mlp_neuron_peak_to_rms_max,
            "mlp_neuron_peak_to_rms_mean": self.mlp_neuron_peak_to_rms_mean,
            "mlp_top5pct_energy_concentration": self.mlp_top5pct_energy_concentration,
            "n_samples": self.n_samples,
            "overcomplete_ratio": self.overcomplete_ratio,
            "participation_ratio": self.participation_ratio,
            "recipient_dim": self.recipient_dim,
            "recipient_participation_ratio": self.recipient_participation_ratio,
            "recommendation": self.recommendation,
            "report_digest": self.report_digest,
            "sink_collapse_detected": self.sink_collapse_detected,
            "sink_pr_threshold": self.sink_pr_threshold,
            "welch_coherence_bound": self.welch_coherence_bound,
            "welch_excess": self.welch_excess,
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
    welch_bound = _welch_coherence_bound(n, d_donor)
    emp_coherence = _empirical_mutual_coherence(x_arr)
    welch_exc = _canonical_zero(max(0.0, emp_coherence - welch_bound))
    donoho_elad = _donoho_elad_max_sparsity(emp_coherence)
    overcomplete = _canonical_zero(float(n) / float(d_donor))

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
        "donoho_elad_max_sparsity": donoho_elad,
        "donor_dim": d_donor,
        "donor_top1_variance_share": donor_top1,
        "empirical_mutual_coherence": emp_coherence,
        "entity_interference": entity_ie,
        "mlp_neuron_peak_to_rms_max": mlp_max,
        "mlp_neuron_peak_to_rms_mean": mlp_mean,
        "mlp_top5pct_energy_concentration": mlp_top5,
        "n_samples": n,
        "overcomplete_ratio": overcomplete,
        "participation_ratio": donor_pr,
        "recipient_dim": recipient_dim,
        "recipient_participation_ratio": recipient_pr,
        "recommendation": recommendation,
        "sink_collapse_detected": sink_collapsed,
        "sink_pr_threshold": pr_thresh,
        "welch_coherence_bound": welch_bound,
        "welch_excess": welch_exc,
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
        welch_coherence_bound=welch_bound,
        empirical_mutual_coherence=emp_coherence,
        welch_excess=welch_exc,
        donoho_elad_max_sparsity=donoho_elad,
        overcomplete_ratio=overcomplete,
    )


# --------------------------------------------------------------------------- Compressed-Sensing NSP


def _column_mutual_coherence_and_pair(
    arr: NDArray[np.float64],
    *,
    block_size: int = 512,
) -> tuple[float, tuple[int, int] | None, int]:
    """Scale-safe column-normalized mutual coherence ``(mu, (i, j), zero_column_count)``.

    Normalizes every nonzero column via power-of-2 exponent rescaling (safe across
    ``1e-323..1e308`` without overflow/underflow warnings) and returns the maximum
    off-diagonal absolute inner product ``mu in [0, 1]`` together with its column pair
    ``(i, j)`` (``i < j``) and the count of all-zero columns.
    """
    n = int(arr.shape[1])
    col_max = np.max(np.abs(arr), axis=0)
    nz_idx = np.flatnonzero(col_max > 0.0)
    zero_col_count = n - int(nz_idx.size)
    k = int(nz_idx.size)
    if k < 2:
        return 0.0, None, zero_col_count

    _, exp_raw = np.frexp(col_max[nz_idx])
    e_col = np.clip(exp_raw.astype(np.int64) - 1, -1022, 1023)
    s_col = np.ldexp(np.ones(k, dtype=np.float64), e_col.astype(np.int32))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        scaled = arr[:, nz_idx] / s_col[None, :]
        norms = np.sqrt(np.sum(scaled * scaled, axis=0))
        unit_cols = np.ascontiguousarray(scaled / norms[None, :], dtype=np.float64)

        if k <= 1024:
            gram = np.abs(unit_cols.T @ unit_cols)
            np.fill_diagonal(gram, -1.0)
            flat_idx = int(np.argmax(gram))
            r_loc, c_loc = divmod(flat_idx, k)
            mu = float(gram[r_loc, c_loc])
            orig_i, orig_j = int(nz_idx[r_loc]), int(nz_idx[c_loc])
            best_pair: tuple[int, int] | None = (
                (orig_i, orig_j) if orig_i < orig_j else (orig_j, orig_i)
            )
        else:
            mu = -1.0
            best_pair = None
            for i0 in range(0, k, block_size):
                i1 = min(i0 + block_size, k)
                ui = unit_cols[:, i0:i1]
                for j0 in range(i0, k, block_size):
                    j1 = min(j0 + block_size, k)
                    uj = unit_cols[:, j0:j1]
                    blk = np.abs(ui.T @ uj)
                    if i0 == j0:
                        blk[np.tril_indices(i1 - i0)] = -1.0
                    flat_idx = int(np.argmax(blk))
                    rl, cl = divmod(flat_idx, j1 - j0)
                    val = float(blk[rl, cl])
                    if val > mu:
                        mu = val
                        best_pair = (int(nz_idx[i0 + rl]), int(nz_idx[j0 + cl]))

    return _canonical_zero(min(1.0, max(0.0, mu))), best_pair, zero_col_count


@dataclass(frozen=True)
class NSPCertificate:
    """Compressed-sensing mutual coherence, Welch bound, NSP sufficiency, and tail contraction."""

    n_measurements: int
    n_atoms: int
    sparsity_k: int
    zero_column_count: int
    mutual_coherence: float
    max_coherence_pair: tuple[int, int] | None
    welch_bound: float
    welch_bound_holds: bool
    welch_ratio: float | None
    nsp_lhs: float
    nsp_margin: float
    nsp_certified: bool
    max_certified_sparsity_k: int
    theoretical_tail_contraction: float
    empirical_tail_ratio: float | None
    tail_contraction_verified: bool | None
    digest: str = ""

    def __post_init__(self) -> None:
        if not self.digest:
            object.__setattr__(self, "digest", canonical_digest(self._digest_payload()))

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "empirical_tail_ratio": (
                None
                if self.empirical_tail_ratio is None
                else _canonical_zero(self.empirical_tail_ratio)
            ),
            "max_certified_sparsity_k": self.max_certified_sparsity_k,
            "max_coherence_pair": (
                None if self.max_coherence_pair is None else list(self.max_coherence_pair)
            ),
            "mutual_coherence": _canonical_zero(self.mutual_coherence),
            "n_atoms": self.n_atoms,
            "n_measurements": self.n_measurements,
            "nsp_certified": self.nsp_certified,
            "nsp_lhs": _canonical_zero(self.nsp_lhs),
            "nsp_margin": _canonical_zero(self.nsp_margin),
            "sparsity_k": self.sparsity_k,
            "tail_contraction_verified": self.tail_contraction_verified,
            "theoretical_tail_contraction": _canonical_zero(self.theoretical_tail_contraction),
            "welch_bound": _canonical_zero(self.welch_bound),
            "welch_bound_holds": self.welch_bound_holds,
            "welch_ratio": (
                None if self.welch_ratio is None else _canonical_zero(self.welch_ratio)
            ),
            "zero_column_count": self.zero_column_count,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["digest"] = self.digest
        return out

    def canonical_digest(self) -> str:
        return self.digest


def audit_compressed_sensing_nsp(
    dictionary: Any,
    *,
    sparsity_k: int,
    signal: Any | None = None,
) -> NSPCertificate:
    """Certify sparse-dictionary mutual coherence, Welch bound, Null Space Property (NSP),
    and top-``k`` discarded tail energy contraction.

    Parameters
    ----------
    dictionary:
        2-D measurement/dictionary matrix ``A`` of shape ``(m, n)`` with ``m >= 1, n >= 2``.
    sparsity_k:
        Target sparsity order ``k`` (``1 <= k <= n``).
    signal:
        Optional 1-D ``(n,)`` or 2-D ``(b, n)`` signal(s) to empirically verify the universal
        top-``k`` discarded tail energy contraction ``||x - H_k(x)||_2^2 <= (1 - k/n)||x||_2^2``.
    """
    a_arr = _as_2d_matrix(dictionary, "dictionary", min_rows=1, min_cols=2)
    m, n = int(a_arr.shape[0]), int(a_arr.shape[1])
    k = _check_int(sparsity_k, "sparsity_k", min_value=1, max_value=n)

    mu, max_pair, zero_col_count = _column_mutual_coherence_and_pair(a_arr)
    welch_bound = _welch_coherence_bound(n, m)
    welch_bound_holds = bool(zero_col_count == 0 and mu >= welch_bound - 1e-12)
    welch_ratio: float | None = _canonical_zero(mu / welch_bound) if welch_bound > 0.0 else None

    nsp_lhs = _canonical_zero(mu * float(2 * k - 1))
    nsp_margin = _canonical_zero(1.0 - nsp_lhs)
    strict_tol = 64.0 * _F64_EPS
    nsp_certified = bool(zero_col_count == 0 and nsp_lhs < 1.0 - strict_tol)

    if zero_col_count > 0:
        max_k = 0
    elif mu == 0.0 or mu * float(2 * n - 1) < 1.0 - strict_tol:
        max_k = n
    else:
        raw_k = min(n, math.floor(0.5 * (1.0 / mu + 1.0)) + 1)
        max_k = max(0, raw_k)
        while max_k > 0 and mu * float(2 * max_k - 1) >= 1.0 - strict_tol:
            max_k -= 1

    tail_bound = _canonical_zero(1.0 - float(k) / float(n))
    emp_tail_ratio: float | None = None
    tail_verified: bool | None = None

    if signal is not None:
        sig_arr = _to_f64_array(signal, "signal")
        if sig_arr.ndim == 1:
            if int(sig_arr.shape[0]) != n:
                raise XferError(
                    f"signal length ({sig_arr.shape[0]}) must match dictionary atoms ({n})",
                    code="xfer.shape_mismatch",
                )
            sig_2d = sig_arr.reshape(1, n)
        elif sig_arr.ndim == 2:
            if int(sig_arr.shape[1]) != n:
                raise XferError(
                    f"signal trailing dim ({sig_arr.shape[1]}) must match dictionary atoms ({n})",
                    code="xfer.shape_mismatch",
                )
            sig_2d = sig_arr
        else:
            raise XferError(
                f"signal must be 1-D (n,) or 2-D (b, n), got shape {sig_arr.shape}",
                code="xfer.invalid",
            )

        worst_ratio = 0.0
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            for r_idx in range(int(sig_2d.shape[0])):
                row = sig_2d[r_idx]
                rmax = float(np.max(np.abs(row)))
                if rmax == 0.0 or k == n:
                    row_ratio = 0.0
                else:
                    sc = _pow2_scale(rmax)
                    row_u = row / sc
                    sq_sorted = np.sort(row_u * row_u)
                    total_e = math.fsum(sq_sorted.tolist())
                    tail_e = math.fsum(sq_sorted[: n - k].tolist())
                    row_ratio = (
                        _canonical_zero(min(1.0, max(0.0, tail_e / total_e)))
                        if total_e > 0.0
                        else 0.0
                    )
                if row_ratio > worst_ratio:
                    worst_ratio = row_ratio
        emp_tail_ratio = _canonical_zero(worst_ratio)
        tail_verified = bool(emp_tail_ratio <= tail_bound + 1e-12)

    return NSPCertificate(
        n_measurements=m,
        n_atoms=n,
        sparsity_k=k,
        zero_column_count=zero_col_count,
        mutual_coherence=mu,
        max_coherence_pair=max_pair,
        welch_bound=welch_bound,
        welch_bound_holds=welch_bound_holds,
        welch_ratio=welch_ratio,
        nsp_lhs=nsp_lhs,
        nsp_margin=nsp_margin,
        nsp_certified=nsp_certified,
        max_certified_sparsity_k=max_k,
        theoretical_tail_contraction=tail_bound,
        empirical_tail_ratio=emp_tail_ratio,
        tail_contraction_verified=tail_verified,
    )
