"""Attention geometry barrier diagnostics (ARCH diagnostics).

Implements exact finite-dimensional geometry bounds for attention mechanisms:

* :func:`sliding_window_truncation_bound`: exact tail mass ``eps``, exact total variation
  identity ``TV(p, q) == eps``, and sharp output error ceilings ``2 * eps * M`` and ``eps * D``.
* :func:`lse_lipschitz_check`: exact ``max(z) <= LSE(z) <= max(z) + ln(n)`` sandwich,
  shift invariance, and 1-Lipschitz ``|LSE(z) - LSE(w)| <= ||z - w||_inf`` certificate.
* :func:`dobrushin_rank_collapse_diagnostic`: exact pairwise row overlap
  ``delta = min_{i1, i2} sum_j min(A_{i1,j}, A_{i2,j})`` and contraction factor ``1 - delta``.
* :func:`linear_attention_rank_wall`: exact Eckart-Young-Mirsky floor
  ``||I_n - M||_F^2 >= max(0, n - r)`` for rank-``r`` linear attention approximations of exact
  associative recall.
* :func:`multihead_pruning_bound`: exact triangle bound ``sum ||O_h||``, exact Pythagorean
  bound ``sqrt(sum ||O_h||^2)`` with pairwise orthogonality defect check, and exact error
  ``||y - y_kept||``.

Pure Python + NumPy with power-of-2 scaling for extreme numerical ranges (off-POSIX safe,
zero eager ``torch``, ``arah.store``, or ``fcntl`` imports).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from arah.arch.spec import (
    _canonical_zero,
    _pow2_scale,
    _req_bool,
    _req_finite_float,
    _req_int,
    _req_nonneg_float,
)
from arah.errors import ArchError

__all__ = [
    "DobrushinResult",
    "HeadPruningBound",
    "LSELipschitzResult",
    "LinearAttentionWallResult",
    "WindowTruncationResult",
    "dobrushin_rank_collapse_diagnostic",
    "linear_attention_rank_wall",
    "lse_lipschitz_check",
    "multihead_pruning_bound",
    "sliding_window_truncation_bound",
]

_STOCHASTIC_TOL = 1e-6


# --------------------------------------------------------------------------- Array helpers


def _maybe_detach_tensor(obj: Any) -> Any:
    """Convert a torch.Tensor to a NumPy array without eagerly importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        if obj.dtype == torch_mod.bool or obj.is_complex():
            raise ArchError(
                f"tensor input must be real numeric (not bool/complex), got {obj.dtype}",
                code="arch.invalid",
            )
        return obj.detach().cpu().to(torch_mod.float64).numpy()
    return obj


def _to_real_ndarray(
    value: object,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1, 2),
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Validate and convert an array-like input to a finite float64 NumPy ndarray."""
    obj = _maybe_detach_tensor(value)
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_ or np.iscomplexobj(obj) or obj.dtype.kind not in "iuf":
            raise ArchError(
                f"{name} must be real numeric (not bool/complex), got dtype {obj.dtype}",
                code="arch.invalid",
            )
        if obj.ndim not in allowed_ndims:
            raise ArchError(
                f"{name} must have ndim in {allowed_ndims}, got {obj.ndim} with shape {obj.shape}",
                code="arch.invalid",
            )
        if obj.size == 0:
            raise ArchError(f"{name} must not be empty", code="arch.invalid")
        try:
            arr = np.asarray(obj, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ArchError(
                f"{name} cannot be converted to float64: {exc}",
                code="arch.invalid",
            ) from exc
        if not bool(np.isfinite(arr).all()):
            raise ArchError(f"{name} must contain only finite values", code="arch.invalid")
        return arr

    if isinstance(obj, str | bytes) or not isinstance(obj, Sequence):
        raise ArchError(
            f"{name} must be a numeric array or sequence, got {type(obj).__name__}",
            code="arch.invalid",
        )
    if len(obj) == 0:
        raise ArchError(f"{name} must not be empty", code="arch.invalid")

    def _parse_nested(seq: Sequence[Any], depth: int) -> tuple[Any, tuple[int, ...]]:
        if len(seq) == 0:
            raise ArchError(f"{name} must not contain empty dimensions", code="arch.invalid")
        first = seq[0]
        is_nested = (
            isinstance(first, Sequence) and not isinstance(first, str | bytes)
        ) or isinstance(first, np.ndarray)
        if is_nested:
            parsed_rows: list[Any] = []
            expected_subshape: tuple[int, ...] | None = None
            for idx, item in enumerate(seq):
                item_obj = _maybe_detach_tensor(item)
                if isinstance(item_obj, np.ndarray):
                    sub_arr = _to_real_ndarray(
                        item_obj,
                        f"{name}[{idx}]",
                        allowed_ndims=tuple(d - depth for d in allowed_ndims if d > depth),
                    )
                    sub_shape = tuple(sub_arr.shape)
                    sub_val: Any = sub_arr.tolist()
                elif isinstance(item_obj, Sequence) and not isinstance(item_obj, str | bytes):
                    sub_val, sub_shape = _parse_nested(item_obj, depth + 1)
                else:
                    raise ArchError(
                        f"{name} has ragged/mixed element at index {idx}",
                        code="arch.invalid",
                    )
                if expected_subshape is None:
                    expected_subshape = sub_shape
                elif sub_shape != expected_subshape:
                    raise ArchError(
                        f"{name} is ragged: expected subshape {expected_subshape}, got {sub_shape}",
                        code="arch.invalid",
                    )
                parsed_rows.append(sub_val)
            assert expected_subshape is not None
            return parsed_rows, (len(seq), *expected_subshape)

        row_floats = [_req_finite_float(item, f"{name}[{i}]") for i, item in enumerate(seq)]
        return row_floats, (len(row_floats),)

    parsed, shape = _parse_nested(obj, 1)
    if len(shape) not in allowed_ndims:
        raise ArchError(
            f"{name} must have ndim in {allowed_ndims}, got {len(shape)} with shape {shape}",
            code="arch.invalid",
        )
    arr = np.asarray(parsed, dtype=np.float64)
    if not bool(np.isfinite(arr).all()):
        raise ArchError(f"{name} must contain only finite values", code="arch.invalid")
    return arr


def _to_bool_mask(
    value: object,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Validate and convert a boolean window mask matching ``expected_shape``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        if value.dtype != torch_mod.bool:
            raise ArchError(
                f"{name} must have boolean dtype, got {value.dtype}",
                code="arch.invalid",
            )
        arr = value.detach().cpu().numpy()
        if tuple(arr.shape) != expected_shape:
            raise ArchError(
                f"{name} shape {tuple(arr.shape)} does not match expected {expected_shape}",
                code="arch.dim_mismatch",
            )
        return np.asarray(arr, dtype=np.bool_)

    if isinstance(value, np.ndarray):
        if value.dtype != np.bool_:
            raise ArchError(
                f"{name} must have boolean dtype, got {value.dtype}",
                code="arch.invalid",
            )
        if tuple(value.shape) != expected_shape:
            raise ArchError(
                f"{name} shape {tuple(value.shape)} does not match expected {expected_shape}",
                code="arch.dim_mismatch",
            )
        return value

    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ArchError(
            f"{name} must be a boolean array or sequence, got {type(value).__name__}",
            code="arch.invalid",
        )

    def _parse_bool(seq: Sequence[Any], dims: tuple[int, ...]) -> list[Any]:
        if len(seq) != dims[0]:
            raise ArchError(
                f"{name} length {len(seq)} does not match expected {dims[0]}",
                code="arch.dim_mismatch",
            )
        if len(dims) == 1:
            out: list[bool] = []
            for idx, item in enumerate(seq):
                if not isinstance(item, bool | np.bool_):
                    raise ArchError(
                        f"{name}[{idx}] must be bool, got {type(item).__name__}",
                        code="arch.invalid",
                    )
                out.append(bool(item))
            return out
        nested: list[Any] = []
        for idx, item in enumerate(seq):
            if isinstance(item, np.ndarray):
                if item.dtype != np.bool_:
                    raise ArchError(
                        f"{name}[{idx}] must have boolean dtype, got {item.dtype}",
                        code="arch.invalid",
                    )
                if tuple(item.shape) != dims[1:]:
                    raise ArchError(
                        f"{name}[{idx}] shape {tuple(item.shape)} != {dims[1:]}",
                        code="arch.dim_mismatch",
                    )
                nested.append(item.tolist())
            elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
                nested.append(_parse_bool(item, dims[1:]))
            else:
                raise ArchError(
                    f"{name}[{idx}] must be a sequence of bools",
                    code="arch.invalid",
                )
        return nested

    return np.asarray(_parse_bool(value, expected_shape), dtype=np.bool_)


def _validate_row_stochastic(
    arr: np.ndarray[Any, np.dtype[np.float64]],
    name: str,
) -> None:
    if bool(np.any(arr < 0.0)):
        raise ArchError(
            f"{name} must have nonnegative entries (probability distribution)",
            code="arch.invalid_distribution",
        )
    for idx in range(arr.shape[0]):
        try:
            row_sum = math.fsum(arr[idx].tolist())
        except OverflowError as exc:
            raise ArchError(
                f"{name} row {idx} sum overflowed float64, expected 1.0 within {_STOCHASTIC_TOL}",
                code="arch.invalid_distribution",
            ) from exc
        if not math.isfinite(row_sum) or abs(row_sum - 1.0) > _STOCHASTIC_TOL:
            raise ArchError(
                f"{name} row {idx} sums to {row_sum!r}, expected 1.0 within {_STOCHASTIC_TOL}",
                code="arch.invalid_distribution",
            )


def _scaled_l2_norm(vec: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[float, float, float]:
    """Return ``(scale, scaled_norm, full_norm)`` via power-of-2 scaling without overflow."""
    flat = vec.reshape(-1)
    max_abs = float(np.max(np.abs(flat))) if flat.size > 0 else 0.0
    if max_abs == 0.0:
        return 1.0, 0.0, 0.0
    scale = _pow2_scale(max_abs)
    scaled = flat / scale
    try:
        sum_sq = math.fsum(float(v * v) for v in scaled.tolist())
    except OverflowError as exc:
        raise ArchError("L2 norm overflowed float64", code="arch.overflow") from exc
    scaled_norm = math.sqrt(sum_sq)
    full_norm = scaled_norm * scale
    if not math.isfinite(full_norm):
        raise ArchError("L2 norm overflowed float64", code="arch.overflow")
    return scale, _canonical_zero(scaled_norm), _canonical_zero(full_norm)


def _safe_diff(a: float, b: float, label: str) -> float:
    scale = _pow2_scale(max(abs(a), abs(b)))
    diff_s = (a / scale) - (b / scale)
    val = diff_s * scale
    if not math.isfinite(val):
        raise ArchError(f"{label} overflowed float64", code="arch.overflow")
    return _canonical_zero(val)


# --------------------------------------------------------------------------- 1. Sliding-Window


@dataclass(frozen=True)
class WindowTruncationResult:
    """Exact sliding-window attention truncation bound certificate."""

    tail_mass_eps: float
    tv_distance: float
    tv_identity_residual: float
    value_max_norm: float
    value_diameter: float | None
    max_norm_error_bound: float
    diameter_error_bound: float | None
    tightest_error_bound: float
    per_row_tail_mass: tuple[float, ...]
    n_rows: int
    seq_len: int

    def to_json(self) -> dict[str, Any]:
        return {
            "tail_mass_eps": self.tail_mass_eps,
            "tv_distance": self.tv_distance,
            "tv_identity_residual": self.tv_identity_residual,
            "value_max_norm": self.value_max_norm,
            "value_diameter": self.value_diameter,
            "max_norm_error_bound": self.max_norm_error_bound,
            "diameter_error_bound": self.diameter_error_bound,
            "tightest_error_bound": self.tightest_error_bound,
            "per_row_tail_mass": list(self.per_row_tail_mass),
            "n_rows": self.n_rows,
            "seq_len": self.seq_len,
        }


def sliding_window_truncation_bound(
    attn_weights: Any,
    window_mask: Any,
    value_max_norm: float,
    value_diameter: float | None = None,
) -> WindowTruncationResult:
    """Compute exact sliding-window truncation tail mass, TV distance, and sharp output bounds.

    For row-stochastic attention weights ``p`` and boolean keep-mask ``W`` (with positive kept
    mass ``1 - eps > 0``), renormalized windowed attention ``q_j = p_j / (1 - eps)`` on ``W``
    satisfies:

    * ``TV(p, q) == eps`` identically;
    * ``||sum_j (p_j - q_j) v_j|| <= 2 * eps * M`` for ``max_j ||v_j|| <= M``;
    * ``||sum_j (p_j - q_j) v_j|| <= eps * D`` for ``max_{j,k} ||v_j - v_k|| <= D``.
    """
    raw_p = _to_real_ndarray(attn_weights, "attn_weights", allowed_ndims=(1, 2))
    mask_raw = _to_bool_mask(window_mask, tuple(raw_p.shape), "window_mask")
    m_val = _req_nonneg_float(value_max_norm, "value_max_norm")
    d_val = None if value_diameter is None else _req_nonneg_float(value_diameter, "value_diameter")

    p = raw_p.reshape(1, -1) if raw_p.ndim == 1 else raw_p
    mask = mask_raw.reshape(1, -1) if mask_raw.ndim == 1 else mask_raw
    _validate_row_stochastic(p, "attn_weights")

    n_rows, seq_len = int(p.shape[0]), int(p.shape[1])
    row_eps: list[float] = []
    row_tv: list[float] = []
    max_tv_resid = 0.0

    for i in range(n_rows):
        p_row = p[i].tolist()
        m_row = mask[i].tolist()
        kept_mass = math.fsum(val for val, keep in zip(p_row, m_row, strict=True) if keep)
        tail_mass = math.fsum(val for val, keep in zip(p_row, m_row, strict=True) if not keep)
        if kept_mass <= 0.0:
            raise ArchError(
                f"window_mask row {i} retains zero attention mass; cannot renormalize",
                code="arch.empty_window",
            )
        eps_i = max(0.0, min(1.0, tail_mass))
        diffs: list[float] = []
        for val, keep in zip(p_row, m_row, strict=True):
            q_val = (val / kept_mass) if keep else 0.0
            diffs.append(abs(val - q_val))
        tv_i = 0.5 * math.fsum(diffs)
        resid_i = abs(tv_i - eps_i)
        if resid_i > max_tv_resid:
            max_tv_resid = resid_i
        row_eps.append(_canonical_zero(eps_i))
        row_tv.append(_canonical_zero(tv_i))

    worst_eps = max(row_eps)
    worst_tv = max(row_tv)

    # Compute 2 * eps * M safely
    if worst_eps == 0.0 or m_val == 0.0:
        max_norm_bound = 0.0
    else:
        # Check potential float64 overflow when M is near float_info.max
        half_m = m_val * worst_eps
        max_norm_bound = half_m * 2.0
        if not math.isfinite(max_norm_bound):
            raise ArchError(
                "2 * eps * value_max_norm overflowed float64",
                code="arch.overflow",
            )

    diam_bound: float | None = None
    if d_val is not None:
        if worst_eps == 0.0 or d_val == 0.0:
            diam_bound = 0.0
        else:
            diam_bound = worst_eps * d_val
            if not math.isfinite(diam_bound):
                raise ArchError(
                    "eps * value_diameter overflowed float64",
                    code="arch.overflow",
                )

    tightest = max_norm_bound if diam_bound is None else min(max_norm_bound, diam_bound)

    return WindowTruncationResult(
        tail_mass_eps=_canonical_zero(worst_eps),
        tv_distance=_canonical_zero(worst_tv),
        tv_identity_residual=_canonical_zero(max_tv_resid),
        value_max_norm=m_val,
        value_diameter=d_val,
        max_norm_error_bound=_canonical_zero(max_norm_bound),
        diameter_error_bound=None if diam_bound is None else _canonical_zero(diam_bound),
        tightest_error_bound=_canonical_zero(tightest),
        per_row_tail_mass=tuple(row_eps),
        n_rows=n_rows,
        seq_len=seq_len,
    )


# --------------------------------------------------------------------------- 2. LSE Lipschitz


@dataclass(frozen=True)
class LSELipschitzResult:
    """Exact log-sum-exp sandwich, shift-invariance, and 1-Lipschitz certificate."""

    lse_a: float
    lse_b: float
    max_a: float
    max_b: float
    log_n: float
    sandwich_a_holds: bool
    sandwich_b_holds: bool
    shift: float
    shift_invariance_error: float
    shift_invariance_holds: bool
    lse_abs_diff: float
    logits_linf_diff: float
    lipschitz_holds: bool
    n: int

    def to_json(self) -> dict[str, Any]:
        return {
            "lse_a": self.lse_a,
            "lse_b": self.lse_b,
            "max_a": self.max_a,
            "max_b": self.max_b,
            "log_n": self.log_n,
            "sandwich_a_holds": self.sandwich_a_holds,
            "sandwich_b_holds": self.sandwich_b_holds,
            "shift": self.shift,
            "shift_invariance_error": self.shift_invariance_error,
            "shift_invariance_holds": self.shift_invariance_holds,
            "lse_abs_diff": self.lse_abs_diff,
            "logits_linf_diff": self.logits_linf_diff,
            "lipschitz_holds": self.lipschitz_holds,
            "n": self.n,
        }


def _safe_lse_parts(z: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[float, float, float]:
    """Compute ``(max(z), log(sum exp(z - max)), LSE(z))`` with zero overflow/underflow warnings."""
    m = float(np.max(z))
    terms: list[float] = []
    for val in z.tolist():
        if val == m:
            terms.append(1.0)
            continue
        # Guard against float64 overflow in (val - m) when m > 0 and val < 0 are huge
        if m > 0.0 and val < 0.0 and (m > 750.0 or val < -750.0):
            continue
        diff = val - m
        if diff < -745.0:
            continue
        terms.append(math.exp(diff))
    residual = math.log(math.fsum(terms))
    lse = m + residual
    if not math.isfinite(lse):
        raise ArchError("LSE value overflowed float64", code="arch.overflow")
    return _canonical_zero(m), _canonical_zero(residual), _canonical_zero(lse)


def lse_lipschitz_check(
    logits_a: Any,
    logits_b: Any,
    *,
    shift: float = 1.0,
) -> LSELipschitzResult:
    """Verify LSE sandwich bounds, shift invariance, and 1-Lipschitz continuity in ``L_inf``.

    Numerically stable across extreme logit magnitudes (e.g. ``1e200``, ``1e-200``, ``1e308``)
    without emitting ``RuntimeWarning``.
    """
    a = _to_real_ndarray(logits_a, "logits_a", allowed_ndims=(1,))
    b = _to_real_ndarray(logits_b, "logits_b", allowed_ndims=(1,))
    if a.shape != b.shape:
        raise ArchError(
            f"logits_a shape {a.shape} must match logits_b shape {b.shape}",
            code="arch.dim_mismatch",
        )
    sh = _req_finite_float(shift, "shift")
    n = int(a.shape[0])
    log_n = math.log(n)

    max_a, res_a, lse_a = _safe_lse_parts(a)
    max_b, res_b, lse_b = _safe_lse_parts(b)

    sandwich_tol = 1e-12 * max(1.0, log_n)
    sandwich_a = -sandwich_tol <= res_a <= log_n + sandwich_tol
    sandwich_b = -sandwich_tol <= res_b <= log_n + sandwich_tol

    # Shift invariance: pick an effective shift that does not overflow a + shift at 1e308
    eff_shift = sh
    if eff_shift != 0.0:
        max_abs_a = float(np.max(np.abs(a)))
        if max_abs_a > sys.float_info.max - abs(eff_shift):
            eff_shift = -abs(eff_shift) if max_a > 0.0 else abs(eff_shift)
    shifted_list: list[float] = []
    for val in a.tolist():
        sv = val + eff_shift
        if not math.isfinite(sv):
            # If extreme entries of opposite sign still can't be shifted, test with shift=0
            eff_shift = 0.0
            shifted_list = a.tolist()
            break
        shifted_list.append(sv)
    shifted_a = np.asarray(shifted_list, dtype=np.float64)
    m_sh, r_sh, _ = _safe_lse_parts(shifted_a)
    # Compare (m_sh + r_sh) - (max_a + eff_shift + res_a) without catastrophic cancellation
    shift_m_err = _safe_diff(_safe_diff(m_sh, max_a, "shift max diff"), eff_shift, "shift err")
    shift_err = abs(shift_m_err + (r_sh - res_a))
    shift_tol = max(
        1e-9 * max(1.0, abs(eff_shift)),
        4.0 * math.ulp(max(abs(max_a), abs(eff_shift), abs(max_a + eff_shift))),
    )
    shift_ok = shift_err <= shift_tol

    # 1-Lipschitz check: |LSE(a) - LSE(b)| <= ||a - b||_inf
    # Use (max_a - max_b) + (res_a - res_b) to preserve full precision even when max_a ~ 1e200
    delta_m = _safe_diff(max_a, max_b, "max logit difference")
    lse_diff = abs(delta_m + (res_a - res_b))
    if not math.isfinite(lse_diff):
        raise ArchError("LSE difference overflowed float64", code="arch.overflow")

    linf_diff = 0.0
    for va, vb in zip(a.tolist(), b.tolist(), strict=True):
        d_i = abs(_safe_diff(va, vb, "logits difference"))
        if d_i > linf_diff:
            linf_diff = d_i

    lip_tol = 1e-12 * max(1.0, linf_diff, lse_diff)
    lipschitz_ok = lse_diff <= linf_diff + lip_tol

    return LSELipschitzResult(
        lse_a=lse_a,
        lse_b=lse_b,
        max_a=max_a,
        max_b=max_b,
        log_n=_canonical_zero(log_n),
        sandwich_a_holds=bool(sandwich_a),
        sandwich_b_holds=bool(sandwich_b),
        shift=_canonical_zero(eff_shift),
        shift_invariance_error=_canonical_zero(shift_err),
        shift_invariance_holds=bool(shift_ok),
        lse_abs_diff=_canonical_zero(lse_diff),
        logits_linf_diff=_canonical_zero(linf_diff),
        lipschitz_holds=bool(lipschitz_ok),
        n=n,
    )


# --------------------------------------------------------------------------- 3. Dobrushin


@dataclass(frozen=True)
class DobrushinResult:
    """Dobrushin ergodicity / rank-collapse diagnostic for row-stochastic attention."""

    delta: float
    contraction_factor: float
    rank_collapse_risk: bool
    has_residual_skip: bool
    min_entry: float
    min_entry_lower_bound: float
    worst_pair: tuple[int, int]
    estimated_half_life_layers: float | None
    n_queries: int
    n_keys: int

    def to_json(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "contraction_factor": self.contraction_factor,
            "rank_collapse_risk": self.rank_collapse_risk,
            "has_residual_skip": self.has_residual_skip,
            "min_entry": self.min_entry,
            "min_entry_lower_bound": self.min_entry_lower_bound,
            "worst_pair": list(self.worst_pair),
            "estimated_half_life_layers": self.estimated_half_life_layers,
            "n_queries": self.n_queries,
            "n_keys": self.n_keys,
        }


def dobrushin_rank_collapse_diagnostic(
    attn_matrix: Any,
    *,
    has_residual_skip: bool = False,
) -> DobrushinResult:
    """Compute exact Dobrushin row-overlap ``delta`` and contraction factor ``1 - delta``.

    For a row-stochastic attention matrix ``A``, the exact pairwise row overlap is:
    ``delta = min_{i1, i2} sum_j min(A_{i1, j}, A_{i2, j})``, giving Dobrushin contraction
    coefficient ``tau_1(A) = 1 - delta``. Flags ``rank_collapse_risk = True`` whenever
    ``(1 - delta) < 0.5`` and ``has_residual_skip`` is ``False``.
    """
    a = _to_real_ndarray(attn_matrix, "attn_matrix", allowed_ndims=(2,))
    skip_flag = _req_bool(has_residual_skip, "has_residual_skip")
    _validate_row_stochastic(a, "attn_matrix")

    n_q, n_k = int(a.shape[0]), int(a.shape[1])
    rows = a.tolist()

    if n_q == 1:
        delta = 1.0
        worst_pair = (0, 0)
    else:
        delta = 1.0
        worst_pair = (0, 1)
        for i1 in range(n_q):
            r1 = rows[i1]
            for i2 in range(i1 + 1, n_q):
                r2 = rows[i2]
                overlap = math.fsum(x if x <= y else y for x, y in zip(r1, r2, strict=True))
                if overlap < delta:
                    delta = overlap
                    worst_pair = (i1, i2)

    delta = max(0.0, min(1.0, delta))
    contraction = max(0.0, min(1.0, 1.0 - delta))
    min_entry = float(np.min(a))
    min_entry_lb = min(1.0, n_k * min_entry)

    risk = (not skip_flag) and (contraction < 0.5)
    if contraction == 0.0:
        half_life: float | None = 0.0
    elif contraction >= 1.0:
        half_life = None
    else:
        half_life = _canonical_zero(math.log(0.5) / math.log(contraction))

    return DobrushinResult(
        delta=_canonical_zero(delta),
        contraction_factor=_canonical_zero(contraction),
        rank_collapse_risk=risk,
        has_residual_skip=skip_flag,
        min_entry=_canonical_zero(min_entry),
        min_entry_lower_bound=_canonical_zero(min_entry_lb),
        worst_pair=worst_pair,
        estimated_half_life_layers=half_life,
        n_queries=n_q,
        n_keys=n_k,
    )


# ------------------------------------------------------------------------- 4. Linear Attention Wall


@dataclass(frozen=True)
class LinearAttentionWallResult:
    """Eckart-Young-Mirsky rank floor for linear attention associative recall."""

    seq_len_n: int
    feature_dim_r: int
    frobenius_sq_floor: float
    frobenius_floor: float
    spectral_floor: float
    impossible_exact_recall: bool
    actual_frobenius_sq: float | None = None
    actual_frobenius: float | None = None
    actual_rank: int | None = None
    floor_satisfied: bool | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "seq_len_n": self.seq_len_n,
            "feature_dim_r": self.feature_dim_r,
            "frobenius_sq_floor": self.frobenius_sq_floor,
            "frobenius_floor": self.frobenius_floor,
            "spectral_floor": self.spectral_floor,
            "impossible_exact_recall": self.impossible_exact_recall,
            "actual_frobenius_sq": self.actual_frobenius_sq,
            "actual_frobenius": self.actual_frobenius,
            "actual_rank": self.actual_rank,
            "floor_satisfied": self.floor_satisfied,
        }


def linear_attention_rank_wall(
    seq_len_n: int,
    feature_dim_r: int,
    attn_approx: Any = None,
) -> LinearAttentionWallResult:
    """Compute the exact Eckart-Young-Mirsky floor ``||I_n - M||_F^2 >= max(0, n - r)``.

    Proves when any rank-``<= r`` linear attention matrix ``M`` over sequence length ``n``
    cannot represent exact identity/associative recall (whenever ``r < n``).
    """
    n = _req_int(seq_len_n, "seq_len_n", min_value=1)
    r = _req_int(feature_dim_r, "feature_dim_r", min_value=0)

    gap = max(0, n - r)
    fro_sq_floor = float(gap)
    fro_floor = math.sqrt(fro_sq_floor)
    spec_floor = 1.0 if r < n else 0.0
    impossible = r < n

    actual_fro_sq: float | None = None
    actual_fro: float | None = None
    actual_rank: int | None = None
    floor_ok: bool | None = None

    if attn_approx is not None:
        m = _to_real_ndarray(attn_approx, "attn_approx", allowed_ndims=(2,))
        if m.shape != (n, n):
            raise ArchError(
                f"attn_approx must have shape ({n}, {n}), got {m.shape}",
                code="arch.dim_mismatch",
            )
        # Power-of-2 scaled difference ||I_n - M||_F
        max_m = float(np.max(np.abs(m)))
        scale = _pow2_scale(max(1.0, max_m))
        eye_scaled = np.eye(n, dtype=np.float64) / scale
        diff_scaled = eye_scaled - (m / scale)
        sum_sq_scaled = math.fsum(float(v * v) for v in diff_scaled.reshape(-1).tolist())
        fro_scaled = math.sqrt(sum_sq_scaled)
        fro_val = fro_scaled * scale
        if not math.isfinite(fro_val):
            raise ArchError("||I_n - M||_F overflowed float64", code="arch.overflow")
        fro_sq_val = fro_val * fro_val
        if not math.isfinite(fro_sq_val):
            raise ArchError("||I_n - M||_F^2 overflowed float64", code="arch.overflow")

        # Rank via scaled SVD
        if max_m == 0.0:
            actual_rank = 0
        else:
            m_scale = _pow2_scale(max_m)
            svals = np.linalg.svd(m / m_scale, compute_uv=False)
            tol = float(n) * np.finfo(np.float64).eps * float(svals[0])
            actual_rank = int(np.sum(svals > tol))

        actual_fro = _canonical_zero(fro_val)
        actual_fro_sq = _canonical_zero(fro_sq_val)
        floor_ok = bool(actual_fro_sq + 1e-9 * max(1.0, fro_sq_floor) >= fro_sq_floor)

    return LinearAttentionWallResult(
        seq_len_n=n,
        feature_dim_r=r,
        frobenius_sq_floor=_canonical_zero(fro_sq_floor),
        frobenius_floor=_canonical_zero(fro_floor),
        spectral_floor=spec_floor,
        impossible_exact_recall=impossible,
        actual_frobenius_sq=actual_fro_sq,
        actual_frobenius=actual_fro,
        actual_rank=actual_rank,
        floor_satisfied=floor_ok,
    )


# --------------------------------------------------------------------------- 5. Multi-Head Pruning


@dataclass(frozen=True)
class HeadPruningBound:
    """Exact triangle and Pythagorean error bounds for multi-head attention pruning."""

    n_heads: int
    dropped_indices: tuple[int, ...]
    kept_indices: tuple[int, ...]
    per_dropped_head_norms: tuple[float, ...]
    triangle_bound: float
    pythagorean_bound: float
    actual_error: float
    orthogonality_defect: float
    heads_orthogonal: bool
    triangle_holds: bool
    pythagorean_holds: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "n_heads": self.n_heads,
            "dropped_indices": list(self.dropped_indices),
            "kept_indices": list(self.kept_indices),
            "per_dropped_head_norms": list(self.per_dropped_head_norms),
            "triangle_bound": self.triangle_bound,
            "pythagorean_bound": self.pythagorean_bound,
            "actual_error": self.actual_error,
            "orthogonality_defect": self.orthogonality_defect,
            "heads_orthogonal": self.heads_orthogonal,
            "triangle_holds": self.triangle_holds,
            "pythagorean_holds": self.pythagorean_holds,
        }


def _parse_head_outputs(head_outputs: Any) -> list[np.ndarray[Any, np.dtype[np.float64]]]:
    obj = _maybe_detach_tensor(head_outputs)
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_ or np.iscomplexobj(obj) or obj.dtype.kind not in "iuf":
            raise ArchError(
                f"head_outputs must be real numeric (not bool/complex), got dtype {obj.dtype}",
                code="arch.invalid",
            )
        if obj.ndim < 2 or obj.shape[0] < 1 or obj.size == 0:
            raise ArchError(
                f"stacked head_outputs must have ndim >= 2 and shape[0] >= 1, got {obj.shape}",
                code="arch.invalid",
            )
        arr = np.asarray(obj, dtype=np.float64)
        if not bool(np.isfinite(arr).all()):
            raise ArchError("head_outputs must contain only finite values", code="arch.invalid")
        return [arr[h].reshape(-1) for h in range(arr.shape[0])]

    if isinstance(obj, str | bytes) or not isinstance(obj, Sequence):
        raise ArchError(
            f"head_outputs must be a non-empty sequence of arrays or a stacked ndarray, "
            f"got {type(obj).__name__}",
            code="arch.invalid",
        )
    if len(obj) == 0:
        raise ArchError("head_outputs must not be empty", code="arch.invalid")

    heads: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    expected_shape: tuple[int, ...] | None = None
    for idx, item in enumerate(obj):
        arr = _to_real_ndarray(item, f"head_outputs[{idx}]", allowed_ndims=(1, 2, 3, 4))
        if expected_shape is None:
            expected_shape = tuple(arr.shape)
        elif tuple(arr.shape) != expected_shape:
            raise ArchError(
                f"head_outputs[{idx}] shape {tuple(arr.shape)} != head_outputs[0] shape "
                f"{expected_shape}",
                code="arch.dim_mismatch",
            )
        heads.append(arr.reshape(-1))
    return heads


def multihead_pruning_bound(
    head_outputs: Any,
    dropped_indices: Sequence[int],
) -> HeadPruningBound:
    """Compute exact triangle and Pythagorean bounds for pruning a subset of attention heads.

    Uses power-of-2 scaling so extreme head magnitudes (``1e200``, ``1e-200``, ``1e308``) never
    overflow or underflow intermediate squares or emit ``RuntimeWarning``.
    """
    heads = _parse_head_outputs(head_outputs)
    n_heads = len(heads)

    if isinstance(dropped_indices, str | bytes) or not isinstance(dropped_indices, Sequence):
        raise ArchError(
            "dropped_indices must be a sequence of head indices",
            code="arch.invalid",
        )
    dropped: list[int] = []
    seen: set[int] = set()
    for idx, raw_h in enumerate(dropped_indices):
        h = _req_int(raw_h, f"dropped_indices[{idx}]", min_value=0, max_value=n_heads - 1)
        if h in seen:
            raise ArchError(f"duplicate head index {h} in dropped_indices", code="arch.invalid")
        seen.add(h)
        dropped.append(h)

    dropped_tuple = tuple(dropped)
    kept_tuple = tuple(i for i in range(n_heads) if i not in seen)

    if not dropped_tuple:
        return HeadPruningBound(
            n_heads=n_heads,
            dropped_indices=(),
            kept_indices=kept_tuple,
            per_dropped_head_norms=(),
            triangle_bound=0.0,
            pythagorean_bound=0.0,
            actual_error=0.0,
            orthogonality_defect=0.0,
            heads_orthogonal=True,
            triangle_holds=True,
            pythagorean_holds=True,
        )

    dropped_vecs = [heads[h] for h in dropped_tuple]
    global_max = max(float(np.max(np.abs(v))) for v in dropped_vecs)
    if global_max == 0.0:
        return HeadPruningBound(
            n_heads=n_heads,
            dropped_indices=dropped_tuple,
            kept_indices=kept_tuple,
            per_dropped_head_norms=tuple(0.0 for _ in dropped_tuple),
            triangle_bound=0.0,
            pythagorean_bound=0.0,
            actual_error=0.0,
            orthogonality_defect=0.0,
            heads_orthogonal=True,
            triangle_holds=True,
            pythagorean_holds=True,
        )

    full_norms: list[float] = []
    unit_vecs: list[np.ndarray[Any, np.dtype[np.float64]] | None] = []
    for v in dropped_vecs:
        h_scale, h_scaled_norm, h_full_norm = _scaled_l2_norm(v)
        full_norms.append(h_full_norm)
        if h_scaled_norm == 0.0:
            unit_vecs.append(None)
        else:
            unit_vecs.append((v / h_scale) / h_scaled_norm)

    scale = _pow2_scale(global_max)
    scaled_norms = [n_full / scale for n_full in full_norms]
    scaled_vecs = [v / scale for v in dropped_vecs]

    tri_scaled = math.fsum(scaled_norms)
    pyth_scaled = math.sqrt(math.fsum(n_s * n_s for n_s in scaled_norms))

    # Exact dropped sum y - y_kept = sum_{h in S} O_h
    sum_scaled = np.zeros_like(scaled_vecs[0])
    for sv in scaled_vecs:
        sum_scaled = sum_scaled + sv
    actual_scaled = math.sqrt(math.fsum(float(x * x) for x in sum_scaled.tolist()))

    triangle_bound = tri_scaled * scale
    pythagorean_bound = pyth_scaled * scale
    actual_error = actual_scaled * scale
    for label, val in (
        ("triangle_bound", triangle_bound),
        ("pythagorean_bound", pythagorean_bound),
        ("actual_error", actual_error),
    ):
        if not math.isfinite(val):
            raise ArchError(f"{label} overflowed float64", code="arch.overflow")

    # Pairwise scale-invariant orthogonality defect: max |<O_i, O_j>| / (||O_i|| ||O_j||)
    max_cos = 0.0
    m = len(unit_vecs)
    for i in range(m):
        ui = unit_vecs[i]
        if ui is None:
            continue
        for j in range(i + 1, m):
            uj = unit_vecs[j]
            if uj is None:
                continue
            dot = abs(
                math.fsum(float(a * b) for a, b in zip(ui.tolist(), uj.tolist(), strict=True))
            )
            if dot > max_cos:
                max_cos = min(1.0, dot)

    tol_tri = 1e-12 * max(1.0, tri_scaled)
    tol_pyth = 1e-12 * max(1.0, pyth_scaled)
    triangle_ok = actual_scaled <= tri_scaled + tol_tri
    pythagorean_ok = actual_scaled <= pyth_scaled + tol_pyth
    heads_ortho = max_cos <= 1e-6

    return HeadPruningBound(
        n_heads=n_heads,
        dropped_indices=dropped_tuple,
        kept_indices=kept_tuple,
        per_dropped_head_norms=tuple(full_norms),
        triangle_bound=_canonical_zero(triangle_bound),
        pythagorean_bound=_canonical_zero(pythagorean_bound),
        actual_error=_canonical_zero(actual_error),
        orthogonality_defect=_canonical_zero(max_cos),
        heads_orthogonal=heads_ortho,
        triangle_holds=bool(triangle_ok),
        pythagorean_holds=bool(pythagorean_ok),
    )
