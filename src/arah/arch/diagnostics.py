"""Attention geometry barrier, SSM stability, loop self-correction, and bottleneck diagnostics.

Implements exact finite-dimensional geometry bounds and active architecture diagnostics:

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
* :func:`ssm_stability_diagnostic`: exact continuous-to-discrete stability analysis for Euler,
  ZOH, and Bilinear (Tustin) state-space discretizations, analytical Euler ceiling, BIBO L1
  gain bound, and memory horizon.
* :func:`audit_loop_self_correction`: 4-trajectory recurrent self-correction audit measuring
  whether extra clean loops attenuate or undo an applied edit or steering intervention.
* :func:`diagnose_architecture_bottlenecks`: quantitative scale-invariant bottleneck diagnosis
  ranking capacity starvation, representation anisotropy, redundant depth, recurrence
  instability, readout limits, attention efficiency, and hardware VRAM constraints.

Pure Python + NumPy with power-of-2 scaling for extreme numerical ranges (off-POSIX safe,
zero eager ``torch``, ``arah.store``, or ``fcntl`` imports).
"""

from __future__ import annotations

import contextlib
import math
import numbers
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah.arch.spec import (
    ArchSpec,
    _canonical_zero,
    _pow2_scale,
    _req_bool,
    _req_finite_float,
    _req_int,
    _req_nonneg_float,
    _req_open_unit_float,
    _req_pos_float,
)
from arah.errors import ArchError
from arah.tgt.profile import TargetProfile

__all__ = [
    "ArchitectureBottleneckReport",
    "BottleneckFinding",
    "BottleneckFindingKind",
    "DobrushinResult",
    "HeadPruningBound",
    "LSELipschitzResult",
    "LinearAttentionWallResult",
    "LoopSelfCorrectionReport",
    "SSMDiscretization",
    "SSMStabilityReport",
    "WindowTruncationResult",
    "audit_loop_self_correction",
    "diagnose_architecture_bottlenecks",
    "dobrushin_rank_collapse_diagnostic",
    "linear_attention_rank_wall",
    "lse_lipschitz_check",
    "multihead_pruning_bound",
    "sliding_window_truncation_bound",
    "ssm_stability_diagnostic",
]

SSMDiscretization = Literal["euler", "zoh", "bilinear"]
BottleneckFindingKind = Literal[
    "capacity_rank_starved",
    "representation_anisotropy",
    "redundant_depth",
    "recurrence_instability",
    "readout_limited",
    "attention_efficiency",
    "hardware_budget_exceeded",
]

_SSM_DIAG_DISCRETIZATIONS = frozenset({"euler", "zoh", "bilinear"})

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


# --------------------------------------------------------------------------- 6. SSM Stability


def _pow2_exp_scale(max_abs: float) -> tuple[int, float]:
    if max_abs == 0.0:
        return 0, 1.0
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return clamped, math.ldexp(1.0, clamped)


def _safe_prod_pair(a: float, b: float) -> tuple[float, int]:
    """Represent ``a * b = mantissa * 2**exp`` without intermediate overflow/underflow."""
    if a == 0.0 or b == 0.0:
        return 0.0, 0
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    prod_m = ma * mb
    mm, em = math.frexp(prod_m)
    return mm, ea + eb + em


def _ldexp_or_none(m: float, exp: int) -> float | None:
    """Evaluate ``m * 2**exp`` returning ``None`` on float64 overflow and ``0.0`` on underflow."""
    if m == 0.0 or exp < -1075:
        return 0.0
    if exp > 1024:
        return None
    try:
        val = math.ldexp(m, exp)
    except OverflowError:
        return None
    if not math.isfinite(val):
        return None
    return _canonical_zero(val)


def _maybe_detach_numeric_tensor(obj: Any, *, allow_complex: bool = False) -> Any:
    """Convert a torch.Tensor to a NumPy array without eagerly importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        if obj.dtype == torch_mod.bool:
            raise ArchError(
                f"tensor input must be numeric (not bool), got {obj.dtype}",
                code="arch.invalid",
            )
        if obj.is_complex():
            if not allow_complex:
                raise ArchError(
                    f"tensor input must be real numeric (not bool/complex), got {obj.dtype}",
                    code="arch.invalid",
                )
            return obj.detach().cpu().to(torch_mod.complex128).numpy()
        return obj.detach().cpu().to(torch_mod.float64).numpy()
    return obj


def _req_finite_complex(value: object, name: str) -> complex:
    if isinstance(value, bool | np.bool_):
        raise ArchError(
            f"{name} must be a finite real or complex number (not bool), "
            f"got {type(value).__name__}",
            code="arch.invalid",
        )
    if isinstance(value, numbers.Real):
        re = _req_finite_float(value, name)
        return complex(re, 0.0)
    if isinstance(value, numbers.Complex):
        try:
            re_f = float(value.real)
            im_f = float(value.imag)
        except OverflowError as exc:
            raise ArchError(
                f"{name} overflows float64, got {value!r}",
                code="arch.overflow",
            ) from exc
        except (ValueError, TypeError) as exc:
            raise ArchError(
                f"{name} cannot be converted to complex128: {value!r}",
                code="arch.invalid",
            ) from exc
        if not (math.isfinite(re_f) and math.isfinite(im_f)):
            raise ArchError(
                f"{name} must have finite real and imag parts, got {value!r}",
                code="arch.invalid",
            )
        return complex(_canonical_zero(re_f), _canonical_zero(im_f))
    raise ArchError(
        f"{name} must be a finite real or complex number, got {type(value).__name__}",
        code="arch.invalid",
    )


def _to_complex_ndarray(
    value: object,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] = (1,),
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Validate and convert real or complex array-like input to a finite complex128 ndarray."""
    obj = _maybe_detach_numeric_tensor(value, allow_complex=True)
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_ or obj.dtype.kind not in "iufc":
            raise ArchError(
                f"{name} must be real or complex numeric (not bool), got dtype {obj.dtype}",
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
            arr = np.asarray(obj, dtype=np.complex128)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ArchError(
                f"{name} cannot be converted to complex128: {exc}",
                code="arch.invalid",
            ) from exc
        if not (bool(np.isfinite(arr.real).all()) and bool(np.isfinite(arr.imag).all())):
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
        first = _maybe_detach_numeric_tensor(seq[0], allow_complex=True)
        is_nested = (
            isinstance(first, Sequence) and not isinstance(first, str | bytes)
        ) or isinstance(first, np.ndarray)
        if is_nested:
            parsed_rows: list[Any] = []
            expected_subshape: tuple[int, ...] | None = None
            for idx, item in enumerate(seq):
                item_obj = _maybe_detach_numeric_tensor(item, allow_complex=True)
                if isinstance(item_obj, np.ndarray):
                    sub_arr = _to_complex_ndarray(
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

        row_vals = [_req_finite_complex(item, f"{name}[{i}]") for i, item in enumerate(seq)]
        return row_vals, (len(row_vals),)

    parsed, shape = _parse_nested(obj, 1)
    if len(shape) not in allowed_ndims:
        raise ArchError(
            f"{name} must have ndim in {allowed_ndims}, got {len(shape)} with shape {shape}",
            code="arch.invalid",
        )
    arr = np.asarray(parsed, dtype=np.complex128)
    if not (bool(np.isfinite(arr.real).all()) and bool(np.isfinite(arr.imag).all())):
        raise ArchError(f"{name} must contain only finite values", code="arch.invalid")
    return arr


_PADE13_COEFFS: tuple[float, ...] = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
_PADE13_THETA: float = 5.371920351148152


def _scale_complex_pow2(
    mat: np.ndarray[Any, np.dtype[np.complex128]],
    exp: int,
) -> np.ndarray[Any, np.dtype[np.complex128]] | None:
    """Multiply a complex128 matrix by ``2**exp`` safely without overflow warnings."""
    if exp < -1075:
        return np.zeros_like(mat)
    if exp > 2048:
        if bool(np.all(mat == 0.0)):
            return np.zeros_like(mat)
        return None
    with np.errstate(over="ignore", under="ignore"):
        re = np.ldexp(mat.real, exp)
        im = np.ldexp(mat.imag, exp)
    if not (bool(np.isfinite(re).all()) and bool(np.isfinite(im).all())):
        return None
    return np.asarray(re + 1j * im, dtype=np.complex128)


def _expm_pade13_scaled(
    base: np.ndarray[Any, np.dtype[np.complex128]],
    e_total: int,
) -> np.ndarray[Any, np.dtype[np.complex128]] | None:
    """Compute ``exp(base * 2**e_total)`` via trace-shifted Padé [13/13] scaling-and-squaring."""
    n = int(base.shape[0])
    eye = np.eye(n, dtype=np.complex128)
    mu_base = complex(np.trace(base)) / float(n)
    b0 = base - mu_base * eye
    norm1_b0 = float(np.linalg.norm(b0, ord=1))

    if norm1_b0 == 0.0:
        r_mat = eye.copy()
        s_sq = 0
        e_r = 0
    else:
        m_n, e_n = math.frexp(norm1_b0)
        log2_ratio = float(e_total + e_n) + math.log2(m_n / _PADE13_THETA)
        s_sq = max(0, math.ceil(log2_ratio))
        x_mat = _scale_complex_pow2(b0, e_total - s_sq)
        if x_mat is None:
            return None
        b = _PADE13_COEFFS
        with np.errstate(over="ignore", under="ignore"):
            x2 = x_mat @ x_mat
            x4 = x2 @ x2
            x6 = x2 @ x4
            u_mat = x_mat @ (
                x6 @ (b[13] * x6 + b[11] * x4 + b[9] * x2)
                + b[7] * x6
                + b[5] * x4
                + b[3] * x2
                + b[1] * eye
            )
            v_mat = (
                x6 @ (b[12] * x6 + b[10] * x4 + b[8] * x2)
                + b[6] * x6
                + b[4] * x4
                + b[2] * x2
                + b[0] * eye
            )
        try:
            r_mat = np.linalg.solve(v_mat - u_mat, v_mat + u_mat)
        except np.linalg.LinAlgError:
            return None
        if not (bool(np.isfinite(r_mat.real).all()) and bool(np.isfinite(r_mat.imag).all())):
            return None
        m_abs = float(max(np.max(np.abs(r_mat.real)), np.max(np.abs(r_mat.imag))))
        if m_abs == 0.0:
            return None
        sc_e, sc_v = _pow2_exp_scale(m_abs)
        r_mat = r_mat / sc_v
        e_r = sc_e
        for _ in range(s_sq):
            with np.errstate(over="ignore", under="ignore"):
                r_mat = r_mat @ r_mat
            if not (bool(np.isfinite(r_mat.real).all()) and bool(np.isfinite(r_mat.imag).all())):
                return None
            m_abs = float(max(np.max(np.abs(r_mat.real)), np.max(np.abs(r_mat.imag))))
            if m_abs == 0.0:
                return None
            sc_e, sc_v = _pow2_exp_scale(m_abs)
            r_mat = r_mat / sc_v
            e_r = 2 * e_r + sc_e
            if e_r > 0 and e_r.bit_length() > 2100:
                return None

    mu_re = _ldexp_or_none(float(mu_base.real), e_total)
    if mu_re is None:
        if mu_base.real < 0.0 and (e_r <= 0 or e_r.bit_length() < e_total - 2):
            return np.zeros((n, n), dtype=np.complex128)
        return None
    if e_r != 0 and e_r.bit_length() > 1000:
        return None
    final_log = float(e_r) * math.log(2.0) + mu_re
    if final_log < -746.0:
        return np.zeros((n, n), dtype=np.complex128)
    if final_log > 709.0:
        return None
    mu_im = _ldexp_or_none(float(mu_base.imag), e_total)
    phase = 1.0 + 0.0j if mu_im is None else complex(math.cos(mu_im), math.sin(mu_im))
    with np.errstate(over="ignore", under="ignore"):
        out = np.asarray(r_mat * (math.exp(final_log) * phase), dtype=np.complex128)
    if not (bool(np.isfinite(out.real).all()) and bool(np.isfinite(out.imag).all())):
        return None
    return out


def _discrete_operator_scaled(
    a_s: np.ndarray[Any, np.dtype[np.complex128]],
    exp_s: int,
    dt_val: float,
    discretization: SSMDiscretization,
) -> np.ndarray[Any, np.dtype[np.complex128]] | None:
    """Compute exact discrete transition operator ``A_bar`` from ``A = a_s * 2**exp_s``."""
    n = int(a_s.shape[0])
    eye = np.eye(n, dtype=np.complex128)
    m_dt, e_dt = math.frexp(dt_val)
    base = np.asarray(m_dt * a_s, dtype=np.complex128)
    e_total = e_dt + exp_s

    if discretization == "euler":
        dt_a = _scale_complex_pow2(base, e_total)
        if dt_a is None:
            return None
        with np.errstate(over="ignore", under="ignore"):
            out = np.asarray(eye + dt_a, dtype=np.complex128)
        if not (bool(np.isfinite(out.real).all()) and bool(np.isfinite(out.imag).all())):
            return None
        return out

    if discretization == "bilinear":
        if e_total <= 0:
            half_dt_a = _scale_complex_pow2(base, e_total - 1)
            if half_dt_a is None:
                return None
            lhs = eye - half_dt_a
            rhs = eye + half_dt_a
        else:
            inv_s = _ldexp_or_none(1.0, 1 - e_total)
            assert inv_s is not None
            lhs = inv_s * eye - base
            rhs = inv_s * eye + base
        try:
            out = np.asarray(np.linalg.solve(lhs, rhs), dtype=np.complex128)
        except np.linalg.LinAlgError:
            return None
        if not (bool(np.isfinite(out.real).all()) and bool(np.isfinite(out.imag).all())):
            return None
        return out

    # zoh: expm(dt * A)
    return _expm_pade13_scaled(base, e_total)


def _non_normal_bibo_and_horizon(
    a_bar: np.ndarray[Any, np.dtype[np.complex128]],
    eps_val: float,
    rho: float,
) -> tuple[float | None, int | None]:
    """Compute certified submultiplicative block-geometric BIBO gain and memory horizon."""
    max_ab = float(max(np.max(np.abs(a_bar.real)), np.max(np.abs(a_bar.imag))))
    if max_ab == 0.0:
        if rho > 0.0:
            return None, None
        return 1.0, 0

    n = int(a_bar.shape[0])
    cap = 2048 if n <= 32 else 256
    log_rho = None if rho <= 0.0 else (math.log1p(rho - 1.0) if rho > 0.5 else math.log(rho))
    e_ab, s_ab = _pow2_exp_scale(max_ab)
    if rho > 0.0:
        _, e_rho = math.frexp(rho)
        # If ||A_bar|| / rho > 2^450, float64 matrix powers would underflow the diagonal modes
        if (e_ab - e_rho) > 450:
            return None, None
    ab_u = a_bar / s_ab

    p_u = np.eye(n, dtype=np.complex128)
    e_p = 0
    norms: list[float] = [1.0]
    first_k: int | None = None
    best_k: int | None = None
    best_bibo: float | None = None
    best_log_r: float | None = None
    tighten_limit = cap

    def _step_power() -> tuple[float | None, float | None, bool]:
        nonlocal p_u, e_p
        with np.errstate(over="ignore", under="ignore"):
            p_next = p_u @ ab_u
        if not (bool(np.isfinite(p_next.real).all()) and bool(np.isfinite(p_next.imag).all())):
            return None, None, False
        m_p = float(max(np.max(np.abs(p_next.real)), np.max(np.abs(p_next.imag))))
        if m_p == 0.0:
            return 0.0, None, True
        sc_e, sc_v = _pow2_exp_scale(m_p)
        p_u = p_next / sc_v
        e_p = e_p + e_ab + sc_e
        s0 = float(np.linalg.svd(p_u, compute_uv=False)[0])
        if s0 == 0.0:
            return 0.0, None, True
        n_k = _ldexp_or_none(s0, e_p)
        log_nk = math.log(s0) + float(e_p) * math.log(2.0)
        return n_k, log_nk, False

    for k in range(1, cap + 1):
        n_k, log_nk, exact_zero = _step_power()
        if exact_zero:
            # By Gelfand's theorem ||A_bar^k||_2 >= rho^k; unexpected zero implies float64 underflow
            if log_rho is not None and float(k) * log_rho > -700.0:
                return None, None
            total_sum = math.fsum(norms)
            bibo_exact = _canonical_zero(total_sum) if math.isfinite(total_sum) else None
            h_exact = max((j for j, nj in enumerate(norms) if nj > eps_val), default=0)
            return bibo_exact, h_exact
        if n_k is None or log_nk is None:
            return None, None
        if (
            log_rho is not None
            and float(k) * log_rho > -700.0
            and log_nk < float(k) * log_rho - 1e-3
        ):
            return None, None
        norms.append(n_k)

        if n_k < 1.0 - 1e-12:
            if first_k is None:
                first_k = k
                tighten_limit = min(cap, max(2 * first_k, first_k + 32))
            prefix_sum = math.fsum(norms[:k])
            cand_bibo = prefix_sum / (1.0 - n_k) if math.isfinite(prefix_sum) else float("inf")
            if math.isfinite(cand_bibo) and (best_bibo is None or cand_bibo < best_bibo):
                best_bibo = cand_bibo
                best_k = k
                best_log_r = log_nk
            if k >= tighten_limit or n_k < 1e-3:
                break

    if best_k is None or best_bibo is None or best_log_r is None:
        return None, None

    # Certified memory horizon via tail envelope r_K^m * n_j <= eps_val for all k = m*K + j
    log_eps = math.log(eps_val)
    h_env: int | None = 0
    for j in range(best_k):
        nj = norms[j]
        if nj > eps_val:
            ratio = (log_eps - math.log(nj)) / best_log_r
            if not math.isfinite(ratio):
                h_env = None
                break
            m_j = max(0, math.floor(ratio))
            cand_h = m_j * best_k + j
            if h_env is not None and cand_h > h_env:
                h_env = cand_h

    if h_env is None:
        return _canonical_zero(best_bibo), None

    # When certified tail cutoff lies within cap, inspect exact norms up to h_env so
    # the reported step is tight while remaining permanently certified for all k > h.
    if h_env <= cap:
        while len(norms) - 1 < h_env:
            next_idx = len(norms)
            n_k, log_nk, exact_zero = _step_power()
            if exact_zero:
                if log_rho is not None and float(next_idx) * log_rho > -700.0:
                    return _canonical_zero(best_bibo), h_env
                break
            if n_k is None or (
                log_rho is not None
                and log_nk is not None
                and float(next_idx) * log_rho > -700.0
                and log_nk < float(next_idx) * log_rho - 1e-3
            ):
                return _canonical_zero(best_bibo), h_env
            norms.append(n_k)
        limit = min(h_env, len(norms) - 1)
        h_cert = max((k for k in range(limit + 1) if norms[k] > eps_val), default=0)
        return _canonical_zero(best_bibo), h_cert

    return _canonical_zero(best_bibo), h_env


@dataclass(frozen=True)
class SSMStabilityReport:
    """Exact continuous-to-discrete stability report for state-space discretizations."""

    discretization: SSMDiscretization
    dt: float
    horizon_eps: float
    n_modes: int
    max_continuous_real_part: float
    continuous_hurwitz_stable: bool
    discrete_spectral_radius: float | None
    is_schur_stable: bool
    has_pole: bool
    spectral_radius_unbounded: bool
    euler_max_stable_dt: float
    bibo_l1_gain_bound: float | None
    memory_horizon_steps: int | None
    discretization_safe: bool
    recommendation: str
    is_normal_operator: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "discretization": self.discretization,
            "dt": self.dt,
            "horizon_eps": self.horizon_eps,
            "n_modes": self.n_modes,
            "max_continuous_real_part": self.max_continuous_real_part,
            "continuous_hurwitz_stable": self.continuous_hurwitz_stable,
            "discrete_spectral_radius": self.discrete_spectral_radius,
            "is_schur_stable": self.is_schur_stable,
            "has_pole": self.has_pole,
            "spectral_radius_unbounded": self.spectral_radius_unbounded,
            "euler_max_stable_dt": self.euler_max_stable_dt,
            "bibo_l1_gain_bound": self.bibo_l1_gain_bound,
            "memory_horizon_steps": self.memory_horizon_steps,
            "discretization_safe": self.discretization_safe,
            "recommendation": self.recommendation,
            "is_normal_operator": self.is_normal_operator,
        }


def ssm_stability_diagnostic(
    eigenvalues: Any = None,
    *,
    a_matrix: Any = None,
    dt: float = 0.1,
    discretization: SSMDiscretization = "zoh",
    horizon_eps: float = 1e-2,
) -> SSMStabilityReport:
    """Evaluate exact Schur stability, Euler ceiling, BIBO gain, and memory horizon for an SSM.

    Accepts either continuous-time eigenvalues ``eigenvalues`` (1-D real or complex) or a
    square continuous transition matrix ``a_matrix`` (2-D real or complex), step size
    ``dt > 0``, discretization scheme (``"euler"``, ``"zoh"``, or ``"bilinear"``), and decay
    horizon threshold ``horizon_eps`` in ``(0, 1)``.
    """
    if (eigenvalues is None) == (a_matrix is None):
        raise ArchError(
            "pass exactly one of eigenvalues or a_matrix",
            code="arch.invalid",
        )
    dt_val = _req_pos_float(dt, "dt")
    if type(discretization) is not str or discretization not in _SSM_DIAG_DISCRETIZATIONS:
        raise ArchError(
            f"discretization must be one of {sorted(_SSM_DIAG_DISCRETIZATIONS)}, "
            f"got {discretization!r}",
            code="arch.invalid",
        )
    eps_val = _req_open_unit_float(horizon_eps, "horizon_eps")

    # Extract continuous modes as (real_part_scaled, imag_part_scaled, scale_exp)
    modes: list[tuple[float, float, int]] = []
    is_normal = True
    is_skew_hermitian = False
    scaled_a: np.ndarray[Any, np.dtype[np.complex128]] | None = None
    scaled_a_exp = 0
    from_matrix = a_matrix is not None

    if eigenvalues is not None:
        eig_arr = _to_complex_ndarray(eigenvalues, "eigenvalues", allowed_ndims=(1,))
        for z in eig_arr.tolist():
            modes.append((_canonical_zero(float(z.real)), _canonical_zero(float(z.imag)), 0))
    else:
        a_arr = _to_complex_ndarray(a_matrix, "a_matrix", allowed_ndims=(2,))
        if a_arr.shape[0] != a_arr.shape[1]:
            raise ArchError(
                f"a_matrix must be square, got shape {a_arr.shape}",
                code="arch.dim_mismatch",
            )
        max_abs = float(max(np.max(np.abs(a_arr.real)), np.max(np.abs(a_arr.imag))))
        if max_abs == 0.0:
            for _ in range(int(a_arr.shape[0])):
                modes.append((0.0, 0.0, 0))
        else:
            exp_s, scale_s = _pow2_exp_scale(max_abs)
            a_s = np.asarray(a_arr / scale_s, dtype=np.complex128)
            scaled_a = a_s
            scaled_a_exp = exp_s

            # Scale-invariant normality and skew-Hermitian checks
            ah = a_s.conj().T
            frob_a_sq = math.fsum(
                float(v.real * v.real + v.imag * v.imag) for v in a_s.reshape(-1).tolist()
            )
            comm = ah @ a_s - a_s @ ah
            frob_comm = math.sqrt(
                math.fsum(
                    float(v.real * v.real + v.imag * v.imag) for v in comm.reshape(-1).tolist()
                )
            )
            is_normal = frob_comm <= 1e-12 * frob_a_sq

            sym_part = a_s + ah
            frob_sym = math.sqrt(
                math.fsum(
                    float(v.real * v.real + v.imag * v.imag) for v in sym_part.reshape(-1).tolist()
                )
            )
            frob_a = math.sqrt(frob_a_sq)
            is_skew_hermitian = (frob_a > 0.0) and (frob_sym <= 1e-14 * frob_a)

            if is_skew_hermitian:
                with np.errstate(over="ignore", under="ignore"):
                    eig_im = -np.linalg.eigvalsh(0.5j * (a_s - ah))
                if not bool(np.isfinite(eig_im).all()):
                    raise ArchError(
                        "eigendecomposition of a_matrix produced non-finite values",
                        code="arch.invalid",
                    )
                for w in eig_im.tolist():
                    modes.append((0.0, _canonical_zero(float(w)), exp_s))
            else:
                with np.errstate(over="ignore", under="ignore"):
                    eig_scaled = np.linalg.eigvals(a_s)
                if not (
                    bool(np.isfinite(eig_scaled.real).all())
                    and bool(np.isfinite(eig_scaled.imag).all())
                ):
                    raise ArchError(
                        "eigendecomposition of a_matrix produced non-finite values",
                        code="arch.invalid",
                    )
                for z in eig_scaled.tolist():
                    modes.append(
                        (_canonical_zero(float(z.real)), _canonical_zero(float(z.imag)), exp_s)
                    )

    n_modes = len(modes)

    # Hurwitz stability and exact max continuous real part
    hurwitz = not is_skew_hermitian
    max_re: float | None = None
    for re_s, im_s, exp_s in modes:
        mode_max = max(abs(re_s), abs(im_s))
        re_tol = -1e-14 * max(1.0, mode_max) if from_matrix else -1e-14 * mode_max
        if re_s >= re_tol:
            hurwitz = False
        re_full = _ldexp_or_none(re_s, exp_s)
        if re_full is None:
            re_full = sys.float_info.max if re_s > 0.0 else -sys.float_info.max
        if max_re is None or re_full > max_re:
            max_re = re_full
    assert max_re is not None

    # Exact analytical Euler max stable step size: min_{Re < 0} (-2 * Re(lam) / |lam|^2)
    if not hurwitz:
        euler_max_dt = 0.0
    else:
        euler_min_dt: float | None = None
        for re_s, im_s, exp_s in modes:
            mode_max = max(abs(re_s), abs(im_s))
            sub_exp, sub_scale = _pow2_exp_scale(mode_max)
            re_u = re_s / sub_scale
            im_u = im_s / sub_scale
            denom_u = re_u * re_u + im_u * im_u
            # (-2 * re_s * 2^exp_s) / (|lam_s|^2 * 2^(2*exp_s))
            # = (-2 * re_u / denom_u) * 2^(-(exp_s + sub_exp))
            ratio_u = (-2.0 * re_u) / denom_u
            mr, er = math.frexp(ratio_u)
            dt_bound = _ldexp_or_none(mr, er - (exp_s + sub_exp))
            if dt_bound is None:
                dt_bound = sys.float_info.max
            if euler_min_dt is None or dt_bound < euler_min_dt:
                euler_min_dt = dt_bound
        euler_max_dt = 0.0 if euler_min_dt is None else _canonical_zero(euler_min_dt)

    # Exact discrete multiplier magnitudes |g(dt * lam_i)|
    has_pole = False
    unbounded = False
    max_mag = 0.0

    for re_s, im_s, exp_s in modes:
        m_re, e_re = _safe_prod_pair(dt_val, re_s)
        e_re += exp_s
        m_im, e_im = _safe_prod_pair(dt_val, im_s)
        e_im += exp_s

        z_re = _ldexp_or_none(m_re, e_re)
        z_im = _ldexp_or_none(m_im, e_im)

        if discretization == "euler":
            if z_re is None or z_im is None:
                unbounded = True
                continue
            gx = 1.0 + z_re
            if not math.isfinite(gx):
                unbounded = True
                continue
            mag = math.hypot(gx, z_im)
            if not math.isfinite(mag):
                unbounded = True
                continue
        elif discretization == "zoh":
            if z_re is None:
                if m_re > 0.0:
                    unbounded = True
                    continue
                mag = 0.0
            elif z_re > 709.78:
                unbounded = True
                continue
            elif z_re < -745.0:
                mag = 0.0
            else:
                mag = math.exp(z_re)
        else:  # bilinear (Tustin): (1 + 0.5*z) / (1 - 0.5*z)
            hz_re = _ldexp_or_none(m_re, e_re - 1)
            hz_im = _ldexp_or_none(m_im, e_im - 1)
            if hz_re is None or hz_im is None:
                # |z| -> inf gives |(1 + 0.5*z)/(1 - 0.5*z)| -> 1.0 (not a pole)
                mag = 1.0
            else:
                num_re = 1.0 + hz_re
                num_im = hz_im
                den_re = 1.0 - hz_re
                den_im = -hz_im
                if not (math.isfinite(num_re) and math.isfinite(den_re)):
                    mag = 1.0
                else:
                    den_mag = math.hypot(den_re, den_im)
                    if den_mag <= 1e-14:
                        has_pole = True
                        unbounded = True
                        continue
                    s_bil = _pow2_scale(
                        max(abs(num_re), abs(num_im), abs(den_re), abs(den_im), 1.0)
                    )
                    num_mag_s = math.hypot(num_re / s_bil, num_im / s_bil)
                    den_mag_s = math.hypot(den_re / s_bil, den_im / s_bil)
                    mag = num_mag_s / den_mag_s
                    if not math.isfinite(mag):
                        unbounded = True
                        continue

        if mag > max_mag:
            max_mag = mag

    rho: float | None = None if unbounded else _canonical_zero(max_mag)
    schur_stable = hurwitz and (rho is not None) and (rho < 1.0 - 1e-12)

    bibo_gain: float | None = None
    horizon_steps: int | None = None
    if schur_stable:
        assert rho is not None
        if is_normal or scaled_a is None:
            one_minus_rho = 1.0 - rho
            if one_minus_rho > 0.0:
                gain_val = 1.0 / one_minus_rho
                if math.isfinite(gain_val):
                    bibo_gain = _canonical_zero(gain_val)
            if rho == 0.0:
                horizon_steps = 0
            else:
                log_rho = math.log1p(rho - 1.0) if rho > 0.5 else math.log(rho)
                if log_rho < 0.0:
                    steps_f = math.log(eps_val) / log_rho
                    if math.isfinite(steps_f):
                        horizon_steps = max(0, math.floor(steps_f))
        else:
            a_bar = _discrete_operator_scaled(scaled_a, scaled_a_exp, dt_val, discretization)
            if a_bar is not None:
                bibo_gain, horizon_steps = _non_normal_bibo_and_horizon(a_bar, eps_val, rho)

    discretization_safe = bool(schur_stable)
    if has_pole:
        recommendation = "bilinear_pole_detected_reduce_dt_or_enforce_hurwitz"
    elif not hurwitz:
        recommendation = "enforce_negative_real_eigenvalues_hurwitz_constraint"
    elif not schur_stable:
        if discretization == "euler":
            recommendation = "switch_to_zoh_or_bilinear"
        else:
            recommendation = "reduce_dt_or_increase_decay_rate"
    elif horizon_steps is not None and horizon_steps < 2:
        recommendation = "stable_but_short_memory_horizon_decrease_dt_or_decay"
    else:
        recommendation = "stable"

    return SSMStabilityReport(
        discretization=discretization,
        dt=dt_val,
        horizon_eps=eps_val,
        n_modes=n_modes,
        max_continuous_real_part=_canonical_zero(max_re),
        continuous_hurwitz_stable=hurwitz,
        discrete_spectral_radius=rho,
        is_schur_stable=schur_stable,
        has_pole=has_pole,
        spectral_radius_unbounded=unbounded,
        euler_max_stable_dt=euler_max_dt,
        bibo_l1_gain_bound=bibo_gain,
        memory_horizon_steps=horizon_steps,
        discretization_safe=discretization_safe,
        recommendation=recommendation,
        is_normal_operator=is_normal,
    )


# ------------------------------------------------------------------------- 7. Loop Self-Correction


def _clone_state(state: Any) -> Any:
    """Create a detached copy of a NumPy array, PyTorch tensor, or container without eager torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(state, torch_mod.Tensor):
        return state.detach().clone()
    if isinstance(state, np.ndarray):
        return state.copy()
    if isinstance(state, list):
        return [_clone_state(v) for v in state]
    if isinstance(state, tuple):
        return tuple(_clone_state(v) for v in state)
    if isinstance(state, dict):
        return {k: _clone_state(v) for k, v in state.items()}
    return state


def _state_to_flat_f64(
    value: Any,
    name: str,
) -> tuple[tuple[int, ...], np.ndarray[Any, np.dtype[np.float64]]]:
    """Convert any real numeric scalar/array/tensor state to (shape, 1-D float64 vector)."""
    obj = _maybe_detach_tensor(value)
    if isinstance(obj, bool | np.bool_):
        raise ArchError(f"{name} must be real numeric (not bool)", code="arch.invalid")
    if isinstance(obj, numbers.Real):
        f = _req_finite_float(obj, name)
        return (), np.asarray([f], dtype=np.float64)
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_ or np.iscomplexobj(obj) or obj.dtype.kind not in "iuf":
            raise ArchError(
                f"{name} must be real numeric (not bool/complex), got dtype {obj.dtype}",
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
        return tuple(arr.shape), arr.reshape(-1)
    arr = _to_real_ndarray(obj, name, allowed_ndims=(1, 2, 3, 4))
    return tuple(arr.shape), arr.reshape(-1)


def _scaled_state_l2_diff(state_a: Any, state_b: Any, label: str) -> float:
    """Overflow-safe, scale-invariant L2 norm ``||state_a - state_b||_2``."""
    shape_a, vec_a = _state_to_flat_f64(state_a, f"{label}_a")
    shape_b, vec_b = _state_to_flat_f64(state_b, f"{label}_b")
    if shape_a != shape_b:
        raise ArchError(
            f"{label} state shape mismatch: {shape_a} != {shape_b}",
            code="arch.dim_mismatch",
        )
    max_abs = float(max(np.max(np.abs(vec_a)), np.max(np.abs(vec_b))))
    if max_abs == 0.0:
        return 0.0
    scale = _pow2_scale(max_abs)
    diff_s = (vec_a / scale) - (vec_b / scale)
    _, _, norm_diff_s = _scaled_l2_norm(diff_s)
    val = norm_diff_s * scale
    if not math.isfinite(val):
        raise ArchError(f"{label} L2 difference overflowed float64", code="arch.overflow")
    return _canonical_zero(val)


def _safe_ratio_nonneg(num: float, den: float, label: str) -> float:
    """Compute ``num / den`` for finite nonnegative floats without intermediate overflow."""
    if num == 0.0:
        return 0.0
    mn, en = math.frexp(num)
    md, ed = math.frexp(den)
    r_m = mn / md
    mr, er = math.frexp(r_m)
    out = _ldexp_or_none(mr, er + en - ed)
    if out is None:
        raise ArchError(f"{label} overflowed float64", code="arch.overflow")
    return _canonical_zero(out)


@dataclass(frozen=True)
class LoopSelfCorrectionReport:
    """Four-trajectory audit measuring whether extra recurrent loops undo an applied edit."""

    base_loops: int
    extra_clean_loops: int
    undo_threshold: float
    immediate_edit_effect: float
    single_loop_retained_effect: float
    single_loop_retention_ratio: float | None
    all_loop_effect: float
    extra_clean_loop_effect: float
    retention_ratio: float | None
    self_correction_rate: float | None
    edit_undone: bool
    decay_trajectory: tuple[float, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "base_loops": self.base_loops,
            "extra_clean_loops": self.extra_clean_loops,
            "undo_threshold": self.undo_threshold,
            "immediate_edit_effect": self.immediate_edit_effect,
            "single_loop_retained_effect": self.single_loop_retained_effect,
            "single_loop_retention_ratio": self.single_loop_retention_ratio,
            "all_loop_effect": self.all_loop_effect,
            "extra_clean_loop_effect": self.extra_clean_loop_effect,
            "retention_ratio": self.retention_ratio,
            "self_correction_rate": self.self_correction_rate,
            "edit_undone": self.edit_undone,
            "decay_trajectory": list(self.decay_trajectory),
        }


def audit_loop_self_correction(
    base_step_fn: Callable[[Any], Any],
    edited_step_fn: Callable[[Any], Any],
    init_state: Any,
    *,
    base_loops: int,
    extra_clean_loops: int = 4,
    metric_fn: Callable[[Any], float] | None = None,
    undo_threshold: float = 0.5,
) -> LoopSelfCorrectionReport:
    """Audit whether extra clean recurrent iterations attenuate or undo an applied edit.

    Evaluates four trajectories from ``init_state`` (under ``torch.no_grad()`` if PyTorch is
    already loaded, with zero eager ``torch`` import):

    1. ``unedited``: ``base_loops + extra_clean_loops`` steps of ``base_step_fn``;
    2. ``single_loop_edit``: 1 step of ``edited_step_fn`` followed by ``base_loops - 1`` steps
       of ``base_step_fn`` (also recording immediate step-1 delta);
    3. ``all_loop_edit``: ``base_loops`` steps of ``edited_step_fn``;
    4. ``extra_clean_loops``: starting from the ``all_loop_edit`` state, ``extra_clean_loops``
       clean steps of ``base_step_fn`` compared step-by-step against the matched ``unedited``
       continuation trajectory.
    """
    if not callable(base_step_fn):
        raise ArchError("base_step_fn must be callable", code="arch.invalid")
    if not callable(edited_step_fn):
        raise ArchError("edited_step_fn must be callable", code="arch.invalid")
    if metric_fn is not None and not callable(metric_fn):
        raise ArchError("metric_fn must be callable or None", code="arch.invalid")

    k_loops = _req_int(base_loops, "base_loops", min_value=1)
    e_loops = _req_int(extra_clean_loops, "extra_clean_loops", min_value=0)
    thresh = _req_finite_float(undo_threshold, "undo_threshold")
    if not (0.0 < thresh <= 1.0):
        raise ArchError(
            f"undo_threshold must be in (0, 1], got {thresh!r}",
            code="arch.invalid",
        )

    def _measure(state_edit: Any, state_base: Any, label: str) -> float:
        if metric_fn is not None:
            m_edit = _req_finite_float(metric_fn(state_edit), f"{label} metric_fn(edited)")
            m_base = _req_finite_float(metric_fn(state_base), f"{label} metric_fn(base)")
            return _canonical_zero(abs(_safe_diff(m_edit, m_base, label)))
        return _scaled_state_l2_diff(state_edit, state_base, label)

    torch_mod = sys.modules.get("torch")
    grad_ctx = torch_mod.no_grad() if torch_mod is not None else contextlib.nullcontext()

    with grad_ctx:
        # 1. Unedited trajectory: u_1, ..., u_{K + E}
        u_states: list[Any] = []
        u_cur = _clone_state(init_state)
        for _ in range(k_loops + e_loops):
            u_cur = base_step_fn(u_cur)
            u_states.append(_clone_state(u_cur))

        u_step1 = u_states[0]
        u_base_end = u_states[k_loops - 1]

        # 2. Single-loop edit trajectory: 1 edited step + (K - 1) clean steps
        s_cur = edited_step_fn(_clone_state(init_state))
        immediate_effect = _measure(s_cur, u_step1, "immediate_edit_effect")
        for _ in range(k_loops - 1):
            s_cur = base_step_fn(s_cur)
        single_retained = _measure(s_cur, u_base_end, "single_loop_retained_effect")

        # 3. All-loop edit trajectory: K edited steps
        a_cur = _clone_state(init_state)
        for _ in range(k_loops):
            a_cur = edited_step_fn(a_cur)
        all_loop_eff = _measure(a_cur, u_base_end, "all_loop_effect")

        # 4. Extra clean loops continuation from all-loop edited state
        decay_vals: list[float] = [all_loop_eff]
        c_cur = _clone_state(a_cur)
        for j in range(e_loops):
            c_cur = base_step_fn(c_cur)
            decay_vals.append(_measure(c_cur, u_states[k_loops + j], f"extra_clean_loop[{j + 1}]"))

    extra_eff = decay_vals[-1]

    single_ret_ratio: float | None = (
        None
        if immediate_effect == 0.0
        else _safe_ratio_nonneg(single_retained, immediate_effect, "single_loop_retention_ratio")
    )

    if all_loop_eff == 0.0:
        ret_ratio: float | None = None
        corr_rate: float | None = None
        undone = False
    else:
        ret_ratio = _safe_ratio_nonneg(extra_eff, all_loop_eff, "retention_ratio")
        corr_rate = _canonical_zero(max(0.0, 1.0 - ret_ratio))
        undone = bool(corr_rate >= thresh)

    return LoopSelfCorrectionReport(
        base_loops=k_loops,
        extra_clean_loops=e_loops,
        undo_threshold=thresh,
        immediate_edit_effect=immediate_effect,
        single_loop_retained_effect=single_retained,
        single_loop_retention_ratio=single_ret_ratio,
        all_loop_effect=all_loop_eff,
        extra_clean_loop_effect=extra_eff,
        retention_ratio=ret_ratio,
        self_correction_rate=corr_rate,
        edit_undone=undone,
        decay_trajectory=tuple(decay_vals),
    )


# --------------------------------------------------------------------------- 8. Active Diagnosis


@dataclass(frozen=True)
class BottleneckFinding:
    """Single quantitatively diagnosed architecture bottleneck with prescribed remedy."""

    kind: BottleneckFindingKind
    severity: float
    evidence: str
    affected_nodes: tuple[str, ...]
    prescribed_action: str
    metrics: Mapping[str, float]

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "evidence": self.evidence,
            "affected_nodes": list(self.affected_nodes),
            "prescribed_action": self.prescribed_action,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class ArchitectureBottleneckReport:
    """Ranked quantitative architecture bottleneck diagnosis and mutation prescriptions."""

    spec_name: str
    spec_digest: str
    bottlenecks: tuple[BottleneckFinding, ...]
    primary_bottleneck: str
    prescribed_mutations: tuple[str, ...]
    recommended_width_multiplier: float | None
    metrics: Mapping[str, float]
    brief_summary: str

    def to_json(self) -> dict[str, Any]:
        return {
            "spec_name": self.spec_name,
            "spec_digest": self.spec_digest,
            "bottlenecks": [b.to_json() for b in self.bottlenecks],
            "primary_bottleneck": self.primary_bottleneck,
            "prescribed_mutations": list(self.prescribed_mutations),
            "recommended_width_multiplier": self.recommended_width_multiplier,
            "metrics": dict(self.metrics),
            "brief_summary": self.brief_summary,
        }


def _shift_by_row0_pow2(
    mat: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], int]:
    """Shift each column by row 0 without overflow or mixed-scale underflow.

    Any constant column (including non-binary constants like ``0.1``, ``0.3``, ``1/3``,
    ``1e300``) becomes identically ``0.0`` with zero IEEE-754 1-ULP rounding artifact.
    """
    with np.errstate(over="ignore"):
        d = mat - mat[:1, :]
    if bool(np.isfinite(d).all()):
        return d, 0
    d_half = (mat * 0.5) - (mat[:1, :] * 0.5)
    return d_half, 1


def _activation_spectral_stats(
    mat: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[float, float, float, float]:
    """Return ``(top1_energy_ratio, effective_rank, erank_over_min_dim, erank_over_width)``.

    Scale-invariant and overflow-safe across extreme activation magnitudes and constant offsets.
    """
    n_samples, width = int(mat.shape[0]), int(mat.shape[1])
    min_dim = min(n_samples, width)
    if n_samples <= 1:
        return 1.0, 0.0, 0.0, 0.0

    d, _ = _shift_by_row0_pow2(mat)
    d_max = float(np.max(np.abs(d)))
    if d_max == 0.0:
        # Constant activations across all samples -> complete cone/rank collapse
        return 1.0, 0.0, 0.0, 0.0

    d_s = d / _pow2_scale(d_max)
    xc = d_s - np.mean(d_s, axis=0, keepdims=True)
    c_max = float(np.max(np.abs(xc)))
    if c_max == 0.0:
        return 1.0, 0.0, 0.0, 0.0

    s_c = _pow2_scale(c_max)
    svals = np.linalg.svd(xc / s_c, compute_uv=False)
    sq_list = [float(v * v) for v in svals.tolist()]
    total_energy = math.fsum(sq_list)
    if total_energy <= 0.0:
        return 1.0, 0.0, 0.0, 0.0

    probs = [e / total_energy for e in sq_list if e > 0.0]
    top1 = probs[0]
    entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
    erank = math.exp(entropy)
    erank_min = erank / float(max(1, min_dim))
    erank_width = erank / float(max(1, width))
    return (
        _canonical_zero(min(1.0, max(0.0, top1))),
        _canonical_zero(erank),
        _canonical_zero(min(1.0, max(0.0, erank_min))),
        _canonical_zero(min(1.0, max(0.0, erank_width))),
    )


def _mean_row_cosine_similarity(
    a: np.ndarray[Any, np.dtype[np.float64]],
    b: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Scale-invariant mean row-wise cosine similarity between same-shape 2-D activations."""
    n_rows = int(a.shape[0])
    cos_vals: list[float] = []
    for i in range(n_rows):
        sa, na_s, _ = _scaled_l2_norm(a[i])
        sb, nb_s, _ = _scaled_l2_norm(b[i])
        if na_s == 0.0 and nb_s == 0.0:
            cos_vals.append(1.0)
            continue
        if na_s == 0.0 or nb_s == 0.0:
            cos_vals.append(0.0)
            continue
        ua = (a[i] / sa) / na_s
        ub = (b[i] / sb) / nb_s
        dot = math.fsum(float(x * y) for x, y in zip(ua.tolist(), ub.tolist(), strict=True))
        cos_vals.append(max(-1.0, min(1.0, dot)))
    return _canonical_zero(math.fsum(cos_vals) / float(max(1, len(cos_vals))))


def _scale_standardize_2d(
    arr: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Center and unit-RMS standardize columns safely across extreme scales and offsets."""
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    if n_rows <= 1:
        return out
    for j in range(n_cols):
        col = arr[:, j]
        col_max = float(np.max(np.abs(col)))
        if col_max == 0.0:
            continue
        # Per-column power-of-2 scaling prevents mixed-scale underflow and overflow
        col_s = col / _pow2_scale(col_max)
        # Shift by row 0 before centering so any constant column is identically 0.0
        d = col_s - col_s[0]
        d_max = float(np.max(np.abs(d)))
        if d_max == 0.0:
            continue
        d_u = d / _pow2_scale(d_max)
        dc = d_u - (math.fsum(d_u.tolist()) / float(n_rows))
        c_max = float(np.max(np.abs(dc)))
        if c_max == 0.0:
            continue
        col_u = dc / _pow2_scale(c_max)
        rms_u = math.sqrt(math.fsum(float(v * v) for v in col_u.tolist()) / float(n_rows))
        if rms_u > 0.0:
            out[:, j] = col_u / rms_u
    return out


def _residual_nonlinear_loo_r2(
    features: np.ndarray[Any, np.dtype[np.float64]],
    residuals: np.ndarray[Any, np.dtype[np.float64]],
    *,
    seed: int = 0,
) -> float:
    """Deterministic scale-invariant random orthogonal ReLU feature LOO-ridge R^2."""
    n_samples, d_in = int(features.shape[0]), int(features.shape[1])
    x_std = _scale_standardize_2d(features)
    if float(np.max(np.abs(x_std))) == 0.0:
        return 0.0

    # Shift per column by row 0 before scaling/centering to zero constant cols and avoid underflow
    r_d, _ = _shift_by_row0_pow2(residuals)
    r_d_max = float(np.max(np.abs(r_d)))
    if r_d_max == 0.0:
        return 0.0
    r_d_s = r_d / _pow2_scale(r_d_max)
    r_c = r_d_s - np.mean(r_d_s, axis=0, keepdims=True)
    r_c_scale, r_c_norm_s, _ = _scaled_l2_norm(r_c)
    if r_c_norm_s == 0.0:
        return 0.0
    e_unit = (r_c / r_c_scale) / r_c_norm_s

    rng = np.random.default_rng(seed)
    hidden = min(96, max(32, 4 * d_in), max(4, n_samples - 2))
    # Build deterministic orthogonal-block random projection of shape (d_in, hidden)
    blocks: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    cols_built = 0
    while cols_built < hidden:
        take = min(d_in, hidden - cols_built)
        g = rng.standard_normal((d_in, take))
        q, _ = np.linalg.qr(g, mode="reduced")
        blocks.append(q)
        cols_built += int(q.shape[1])
    w_proj = np.concatenate(blocks, axis=1)
    bias = rng.uniform(-1.2, 1.2, size=(1, hidden))

    # Concatenate linear, random orthogonal ReLU, and (when d_in <= 32) coordinate ReLU hinges
    feats: list[np.ndarray[Any, np.dtype[np.float64]]] = [
        x_std,
        np.maximum(0.0, x_std @ w_proj + bias),
    ]
    if d_in <= 32:
        for knot in (-0.5, 0.0, 0.5):
            feats.append(np.maximum(0.0, x_std - knot))
            feats.append(np.maximum(0.0, -x_std - knot))
    phi = np.concatenate(feats, axis=1)
    phi_d, _ = _shift_by_row0_pow2(phi)
    p_d_max = float(np.max(np.abs(phi_d)))
    if p_d_max == 0.0:
        return 0.0
    phi_ds = phi_d / _pow2_scale(p_d_max)
    phi_c = phi_ds - np.mean(phi_ds, axis=0, keepdims=True)
    p_max = float(np.max(np.abs(phi_c)))
    if p_max == 0.0:
        return 0.0
    phi_s = phi_c / _pow2_scale(p_max)

    u, svals, _ = np.linalg.svd(phi_s, full_matrices=False)
    if svals.size == 0 or float(svals[0]) == 0.0:
        return 0.0
    keep = svals > (1e-12 * float(svals[0]))
    if not bool(np.any(keep)):
        return 0.0
    u_k = u[:, keep]
    s_k = svals[keep]
    s_sq = s_k * s_k
    s0_sq = float(s_sq[0])

    ut_e = u_k.T @ e_unit
    u_sq = u_k * u_k
    inv_n = 1.0 / float(n_samples)

    best_r2 = 0.0
    for alpha_rel in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        lam = alpha_rel * s0_sq
        w_shrink = s_sq / (s_sq + lam)
        pred = u_k @ (w_shrink[:, None] * ut_e)
        h_diag = inv_n + (u_sq @ w_shrink)
        denom = np.maximum(1.0 - h_diag, 1e-6)
        loo_resid = (e_unit - pred) / denom[:, None]
        press = math.fsum(float(v * v) for v in loo_resid.reshape(-1).tolist())
        r2 = 1.0 - press
        if math.isfinite(r2) and r2 > best_r2:
            best_r2 = r2
    return _canonical_zero(min(1.0, max(0.0, best_r2)))


def _extract_importance_entry(item: Any, idx: int) -> tuple[str, float, float]:
    """Return ``(node_id, importance_per_flop, individual_drift)`` from importance item."""
    if isinstance(item, Mapping):
        if "node_id" not in item or "importance_per_flop" not in item:
            raise ArchError(
                f"layer_importances[{idx}] mapping must contain 'node_id' and "
                f"'importance_per_flop'",
                code="arch.invalid",
            )
        nid = item["node_id"]
        if type(nid) is not str or not nid.strip():
            raise ArchError(
                f"layer_importances[{idx}]['node_id'] must be a non-empty str",
                code="arch.invalid",
            )
        ipf = _req_nonneg_float(
            item["importance_per_flop"], f"layer_importances[{idx}]['importance_per_flop']"
        )
        drift_raw = item.get("individual_drift", item.get("drift", ipf))
        drift = _req_nonneg_float(drift_raw, f"layer_importances[{idx}]['individual_drift']")
        return nid, ipf, drift

    nid_attr = getattr(item, "node_id", None)
    ipf_attr = getattr(item, "importance_per_flop", None)
    if type(nid_attr) is not str or not nid_attr.strip() or ipf_attr is None:
        raise ArchError(
            f"layer_importances[{idx}] must be a SublayerImportance or mapping with "
            f"'node_id' and 'importance_per_flop'",
            code="arch.invalid",
        )
    ipf = _req_nonneg_float(ipf_attr, f"layer_importances[{idx}].importance_per_flop")
    drift_attr = getattr(item, "individual_drift", ipf)
    drift = _req_nonneg_float(drift_attr, f"layer_importances[{idx}].individual_drift")
    return nid_attr, ipf, drift


def diagnose_architecture_bottlenecks(
    spec: ArchSpec,
    *,
    activations: Any = None,
    features: Any = None,
    residuals: Any = None,
    layer_importances: Sequence[Any] | None = None,
    target: TargetProfile | None = None,
    failure_report: Any = None,
    ssm_report: SSMStabilityReport | None = None,
    readout_diagnosis: Any = None,
    bytes_per_param: int = 4,
    seed: int = 0,
) -> ArchitectureBottleneckReport:
    """Quantitatively diagnose and rank structural, spectral, and hardware bottlenecks.

    Pure Python + NumPy (zero eager ``torch`` import) and scale-invariant across extreme float
    magnitudes. Inspects the :class:`ArchSpec` together with any supplied activation spectra,
    residual nonlinear predictability, sublayer importance scores, :class:`TargetProfile`,
    :class:`SSMStabilityReport`, failure analysis report, or readout diagnosis.
    """
    if not isinstance(spec, ArchSpec):
        raise ArchError(
            f"spec must be an ArchSpec, got {type(spec).__name__}",
            code="arch.invalid",
        )
    if target is not None and not isinstance(target, TargetProfile):
        raise ArchError(
            f"target must be a TargetProfile or None, got {type(target).__name__}",
            code="arch.invalid",
        )
    if ssm_report is not None and not isinstance(ssm_report, SSMStabilityReport):
        raise ArchError(
            f"ssm_report must be an SSMStabilityReport or None, got {type(ssm_report).__name__}",
            code="arch.invalid",
        )
    bpp = _req_int(bytes_per_param, "bytes_per_param", min_value=1)
    seed_int = _req_int(seed, "seed", min_value=0)

    if (features is None) != (residuals is None):
        raise ArchError(
            "pass both features and residuals together, or neither",
            code="arch.invalid",
        )

    total_params_int = spec.total_params()
    param_bytes_int = total_params_int * bpp
    try:
        total_params_f = float(total_params_int)
        param_bytes_f = float(param_bytes_int)
    except OverflowError as exc:
        raise ArchError(
            "spec parameter count or byte footprint overflows float64",
            code="arch.overflow",
        ) from exc
    if not (math.isfinite(total_params_f) and math.isfinite(param_bytes_f)):
        raise ArchError(
            "spec parameter count or byte footprint overflows float64",
            code="arch.overflow",
        )

    metrics: dict[str, float] = {
        "total_params": _canonical_zero(total_params_f),
        "param_bytes": _canonical_zero(param_bytes_f),
        "n_nodes": float(len(spec.nodes)),
    }
    findings: list[BottleneckFinding] = []

    # 1. Activation spectral analysis & consecutive-layer cosine redundancy
    act_layers: list[tuple[str, np.ndarray[Any, np.dtype[np.float64]]]] = []
    if activations is not None:
        if isinstance(activations, Mapping):
            if len(activations) == 0:
                raise ArchError("activations mapping must not be empty", code="arch.invalid")
            for k, v in activations.items():
                if type(k) is not str or not k.strip():
                    raise ArchError(
                        "activations mapping keys must be non-empty str",
                        code="arch.invalid",
                    )
                arr = _to_real_ndarray(v, f"activations[{k!r}]", allowed_ndims=(2,))
                act_layers.append((k, arr))
        else:
            arr = _to_real_ndarray(activations, "activations", allowed_ndims=(2,))
            act_layers.append((spec.output_node, arr))

    max_top1 = 0.0
    min_erank_min = 1.0
    max_rank_util = 0.0
    aniso_nodes: list[str] = []
    saturated_nodes: list[str] = []
    redundant_cosine_nodes: list[str] = []
    max_consec_cos: float | None = None

    if act_layers:
        for lname, mat in act_layers:
            top1, _erank, erank_min, erank_width = _activation_spectral_stats(mat)
            if top1 > max_top1:
                max_top1 = top1
            if erank_min < min_erank_min:
                min_erank_min = erank_min
            if erank_width > max_rank_util:
                max_rank_util = erank_width
            min_dim = min(int(mat.shape[0]), int(mat.shape[1]))
            if top1 > 0.75 or (min_dim >= 4 and erank_min < 0.15) or _erank == 0.0:
                aniso_nodes.append(lname)
            if erank_width > 0.85 and int(mat.shape[0]) >= int(mat.shape[1]):
                saturated_nodes.append(lname)

        metrics["max_top1_energy_ratio"] = _canonical_zero(max_top1)
        metrics["min_effective_rank_ratio"] = _canonical_zero(min_erank_min)
        metrics["max_rank_utilization"] = _canonical_zero(max_rank_util)

        # Consecutive-layer cosine similarity
        for idx in range(len(act_layers) - 1):
            _prev_name, prev_mat = act_layers[idx]
            cur_name, cur_mat = act_layers[idx + 1]
            if prev_mat.shape == cur_mat.shape:
                cos_val = _mean_row_cosine_similarity(prev_mat, cur_mat)
                if max_consec_cos is None or cos_val > max_consec_cos:
                    max_consec_cos = cos_val
                if cos_val > 0.97:
                    redundant_cosine_nodes.append(cur_name)
        if max_consec_cos is not None:
            metrics["max_consecutive_cosine"] = _canonical_zero(max_consec_cos)

    # 2. Residual nonlinear predictability (random orthogonal ReLU feature LOO ridge R^2)
    residual_r2: float | None = None
    if features is not None and residuals is not None:
        x_feat = _to_real_ndarray(features, "features", allowed_ndims=(2,))
        e_res = _to_real_ndarray(residuals, "residuals", allowed_ndims=(1, 2))
        if e_res.ndim == 1:
            e_res = e_res.reshape(-1, 1)
        if x_feat.shape[0] != e_res.shape[0]:
            raise ArchError(
                f"features rows ({x_feat.shape[0]}) must match residuals rows ({e_res.shape[0]})",
                code="arch.dim_mismatch",
            )
        if int(x_feat.shape[0]) < 4:
            raise ArchError(
                f"features and residuals require at least 4 samples, got {int(x_feat.shape[0])}",
                code="arch.invalid",
            )
        residual_r2 = _residual_nonlinear_loo_r2(x_feat, e_res, seed=seed_int)
        metrics["residual_nonlinear_r2"] = residual_r2

    # Detector A: capacity_rank_starved
    recommended_width_mult: float | None = None
    starved_by_r2 = residual_r2 is not None and residual_r2 > 0.15
    starved_by_sat = bool(saturated_nodes) and (residual_r2 is None or residual_r2 > 0.10)
    if starved_by_r2 or starved_by_sat:
        r2_val = 0.0 if residual_r2 is None else residual_r2
        if starved_by_sat and starved_by_r2:
            if r2_val > 0.70:
                recommended_width_mult = 2.0
            elif r2_val > 0.40:
                recommended_width_mult = 1.75
            else:
                recommended_width_mult = 1.5
            sev = min(1.0, max(0.70, 0.55 + 0.45 * r2_val))
        elif starved_by_r2:
            if r2_val > 0.65:
                recommended_width_mult = 2.0
            elif r2_val > 0.30:
                recommended_width_mult = 1.5
            else:
                recommended_width_mult = 1.25
            sev = min(1.0, 0.45 + 0.50 * r2_val)
        else:
            recommended_width_mult = 1.5
            sev = min(1.0, 0.50 + 0.40 * max(0.0, max_rank_util - 0.85) / 0.15)

        affected = tuple(saturated_nodes) if saturated_nodes else (spec.output_node,)
        f_metrics: dict[str, float] = {"recommended_width_multiplier": recommended_width_mult}
        if residual_r2 is not None:
            f_metrics["residual_nonlinear_r2"] = residual_r2
        if act_layers:
            f_metrics["max_rank_utilization"] = _canonical_zero(max_rank_util)
        findings.append(
            BottleneckFinding(
                kind="capacity_rank_starved",
                severity=_canonical_zero(sev),
                evidence=(
                    f"Nonlinear residual LOO R^2={r2_val:.3f} and/or saturated rank utilization "
                    f"({max_rank_util:.3f}) indicates width/nonlinearity starvation."
                ),
                affected_nodes=affected,
                prescribed_action="widen_bottleneck / insert_solved_residual",
                metrics=MappingProxyType(f_metrics),
            )
        )

    # Detector B: representation_anisotropy
    if aniso_nodes:
        sev_aniso = min(1.0, max(max_top1, 1.0 - min_erank_min))
        findings.append(
            BottleneckFinding(
                kind="representation_anisotropy",
                severity=_canonical_zero(sev_aniso),
                evidence=(
                    f"High top-singular dominance (top1={max_top1:.3f}) or low effective rank "
                    f"ratio ({min_erank_min:.3f}) indicates representation cone collapse."
                ),
                affected_nodes=tuple(aniso_nodes),
                prescribed_action="insert_solved_residual / upgrade_attention_mla_glu",
                metrics=MappingProxyType(
                    {
                        "max_top1_energy_ratio": _canonical_zero(max_top1),
                        "min_effective_rank_ratio": _canonical_zero(min_erank_min),
                    }
                ),
            )
        )

    # Detector C: redundant_depth
    low_imp_nodes: list[str] = []
    min_ipf: float | None = None
    if layer_importances is not None:
        if isinstance(layer_importances, str | bytes) or not isinstance(
            layer_importances, Sequence
        ):
            raise ArchError(
                "layer_importances must be a sequence of SublayerImportance or mappings",
                code="arch.invalid",
            )
        parsed_imps = [
            _extract_importance_entry(item, idx) for idx, item in enumerate(layer_importances)
        ]
        if parsed_imps:
            ipf_vals = sorted(v[1] for v in parsed_imps)
            med_ipf = ipf_vals[len(ipf_vals) // 2]
            min_ipf = ipf_vals[0]
            metrics["min_importance_per_flop"] = _canonical_zero(min_ipf)
            metrics["median_importance_per_flop"] = _canonical_zero(med_ipf)
            for nid, ipf, drift in parsed_imps:
                rel_low = len(parsed_imps) >= 2 and med_ipf > 0.0 and ipf < 0.1 * med_ipf
                if drift < 0.02 or rel_low:
                    low_imp_nodes.append(nid)

    redundant_all = list(dict.fromkeys([*low_imp_nodes, *redundant_cosine_nodes]))
    if redundant_all:
        cos_sev = (
            0.0 if max_consec_cos is None else min(1.0, max(0.0, (max_consec_cos - 0.90) * 8.0))
        )
        imp_sev = 0.72 if low_imp_nodes else 0.0
        sev_red = max(0.55, cos_sev, imp_sev)
        r_metrics: dict[str, float] = {"redundant_layer_count": float(len(redundant_all))}
        if max_consec_cos is not None:
            r_metrics["max_consecutive_cosine"] = _canonical_zero(max_consec_cos)
        if min_ipf is not None:
            r_metrics["min_importance_per_flop"] = _canonical_zero(min_ipf)
        findings.append(
            BottleneckFinding(
                kind="redundant_depth",
                severity=_canonical_zero(min(1.0, sev_red)),
                evidence=(
                    f"Detected {len(redundant_all)} low-importance or near-identity layer(s): "
                    f"{', '.join(redundant_all)}."
                ),
                affected_nodes=tuple(redundant_all),
                prescribed_action="carve_sublayers / carve_and_reinvest",
                metrics=MappingProxyType(r_metrics),
            )
        )

    # Detector D: recurrence_instability
    if ssm_report is not None:
        short_horizon = (
            ssm_report.memory_horizon_steps is not None and ssm_report.memory_horizon_steps < 4
        )
        if not ssm_report.discretization_safe or short_horizon:
            ssm_nodes = tuple(n.node_id for n in spec.nodes if n.op_kind == "ssm")
            sev_ssm = 0.95 if not ssm_report.discretization_safe else 0.55
            s_metrics: dict[str, float] = {"dt": ssm_report.dt}
            if ssm_report.discrete_spectral_radius is not None:
                s_metrics["discrete_spectral_radius"] = ssm_report.discrete_spectral_radius
                metrics["ssm_discrete_spectral_radius"] = ssm_report.discrete_spectral_radius
            if ssm_report.memory_horizon_steps is not None:
                s_metrics["memory_horizon_steps"] = float(ssm_report.memory_horizon_steps)
                metrics["ssm_memory_horizon_steps"] = float(ssm_report.memory_horizon_steps)
            findings.append(
                BottleneckFinding(
                    kind="recurrence_instability",
                    severity=sev_ssm,
                    evidence=(
                        f"SSM discretization={ssm_report.discretization!r} is "
                        f"{'unstable' if not ssm_report.discretization_safe else 'short-horizon'} "
                        f"(recommendation={ssm_report.recommendation!r})."
                    ),
                    affected_nodes=ssm_nodes or (spec.output_node,),
                    prescribed_action="replace_with_ssm",
                    metrics=MappingProxyType(s_metrics),
                )
            )

    # Detector E: readout_limited (duck-typed for ReadoutDiagnosis and FailureAnalysisReport)
    readout_triggered = False
    readout_sev = 0.0
    readout_ev_parts: list[str] = []
    readout_metrics: dict[str, float] = {}

    if readout_diagnosis is not None:
        raw_verdict = getattr(readout_diagnosis, "verdict", None)
        verdict_str = str(getattr(raw_verdict, "value", raw_verdict))
        inf_rec = bool(getattr(readout_diagnosis, "inference_only_recovers", False))
        lift = getattr(readout_diagnosis, "native_probe_lift", None)
        out_auc = getattr(readout_diagnosis, "output_auroc", None)
        probe_auc = getattr(readout_diagnosis, "native_probe_auroc", None)
        if (
            out_auc is not None
            and not isinstance(out_auc, bool | np.bool_)
            and isinstance(out_auc, numbers.Real)
            and math.isfinite(float(out_auc))
        ):
            readout_metrics["output_auroc"] = _canonical_zero(float(out_auc))
        if (
            probe_auc is not None
            and not isinstance(probe_auc, bool | np.bool_)
            and isinstance(probe_auc, numbers.Real)
            and math.isfinite(float(probe_auc))
        ):
            readout_metrics["native_probe_auroc"] = _canonical_zero(float(probe_auc))
        if (
            lift is not None
            and not isinstance(lift, bool | np.bool_)
            and isinstance(lift, numbers.Real)
            and math.isfinite(float(lift))
        ):
            lift_f = _canonical_zero(float(lift))
            readout_metrics["native_probe_lift"] = lift_f
            metrics["readout_probe_lift"] = lift_f
        if verdict_str == "readout_failure_recoverable" or inf_rec:
            readout_triggered = True
            readout_sev = max(readout_sev, 0.85)
            readout_ev_parts.append(f"readout_diagnosis verdict={verdict_str!r}")

    if failure_report is not None:
        raw_mode = getattr(failure_report, "primary_mode", None)
        primary_str = str(getattr(raw_mode, "value", raw_mode))
        raw_modes = getattr(failure_report, "detected_modes", ())
        mode_strs = {str(getattr(m, "value", m)) for m in raw_modes} if raw_modes else set()
        raw_levers = getattr(failure_report, "prescribed_levers", ())
        lever_strs = {str(lv) for lv in raw_levers} if raw_levers else set()
        ece_val = getattr(failure_report, "ece", None)
        if (
            ece_val is not None
            and not isinstance(ece_val, bool | np.bool_)
            and isinstance(ece_val, numbers.Real)
            and math.isfinite(float(ece_val))
        ):
            readout_metrics["ece"] = _canonical_zero(float(ece_val))
            metrics["failure_ece"] = _canonical_zero(float(ece_val))
        readout_levers = {"fit_temperature_oof", "rlda_fit", "multinomial_irls_fit", "ridge_fit"}
        if (
            primary_str == "calibration_fault"
            or "calibration_fault" in mode_strs
            or (lever_strs & readout_levers)
        ):
            readout_triggered = True
            readout_sev = max(readout_sev, 0.78 if primary_str == "calibration_fault" else 0.65)
            readout_ev_parts.append(f"failure_report primary_mode={primary_str!r}")

    if readout_triggered:
        findings.append(
            BottleneckFinding(
                kind="readout_limited",
                severity=_canonical_zero(readout_sev),
                evidence=(
                    "Backbone features carry linearly separable signal blocked by readout "
                    f"or calibration ({'; '.join(readout_ev_parts)})."
                ),
                affected_nodes=(spec.output_node,),
                prescribed_action=(
                    "swap_readout_solver (rlda_fit / multinomial_irls_fit / fit_temperature_oof)"
                ),
                metrics=MappingProxyType(readout_metrics),
            )
        )

    # Detector F: attention_efficiency (legacy MHA / MLP + LayerNorm in ArchSpec)
    mha_nodes = [n.node_id for n in spec.nodes if n.op_kind == "mha"]
    mlp_nodes = [n.node_id for n in spec.nodes if n.op_kind == "mlp"]
    ln_nodes = [n.node_id for n in spec.nodes if n.op_kind == "layernorm"]
    if mha_nodes or (mlp_nodes and ln_nodes):
        legacy_nodes = tuple(dict.fromkeys([*mha_nodes, *mlp_nodes, *ln_nodes]))
        sev_attn = 0.65 if mha_nodes else 0.42
        findings.append(
            BottleneckFinding(
                kind="attention_efficiency",
                severity=sev_attn,
                evidence=(
                    f"Legacy attention/FFN blocks detected ({len(mha_nodes)} mha, "
                    f"{len(mlp_nodes)} mlp, {len(ln_nodes)} layernorm); upgradeable to "
                    f"MLA + SwiGLU + RMSNorm at matched parameters."
                ),
                affected_nodes=legacy_nodes,
                prescribed_action="propose_better_bert_spec / upgrade_attention_mla_glu",
                metrics=MappingProxyType(
                    {
                        "mha_count": float(len(mha_nodes)),
                        "mlp_count": float(len(mlp_nodes)),
                        "layernorm_count": float(len(ln_nodes)),
                    }
                ),
            )
        )

    # Detector G: hardware_budget_exceeded
    if target is not None and target.vram_bytes > 0:
        try:
            target_vram_f = float(target.vram_bytes)
        except OverflowError as exc:
            raise ArchError(
                "target.vram_bytes overflows float64",
                code="arch.overflow",
            ) from exc
        if not math.isfinite(target_vram_f) or target_vram_f <= 0.0:
            raise ArchError(
                "target.vram_bytes overflows float64",
                code="arch.overflow",
            )
        vram_ratio = param_bytes_f / target_vram_f
        if not math.isfinite(vram_ratio):
            raise ArchError(
                "vram_param_ratio overflows float64",
                code="arch.overflow",
            )
        metrics["vram_param_ratio"] = _canonical_zero(vram_ratio)
        if param_bytes_int > target.vram_bytes:
            sev_hw = min(1.0, 0.78 + 0.22 * min(1.0, vram_ratio - 1.0))
            findings.append(
                BottleneckFinding(
                    kind="hardware_budget_exceeded",
                    severity=_canonical_zero(sev_hw),
                    evidence=(
                        f"Parameter footprint ({param_bytes_int} B at {bpp} B/param) exceeds "
                        f"target {target.name!r} VRAM budget ({target.vram_bytes} B, "
                        f"ratio={vram_ratio:.2f}x)."
                    ),
                    affected_nodes=tuple(n.node_id for n in spec.nodes if n.param_count() > 0),
                    prescribed_action="carve_sublayers + water_filling_bit_allocation",
                    metrics=MappingProxyType(
                        {
                            "param_bytes": _canonical_zero(param_bytes_f),
                            "target_vram_bytes": _canonical_zero(target_vram_f),
                            "vram_param_ratio": _canonical_zero(vram_ratio),
                        }
                    ),
                )
            )

    # Deterministic ranking by (-severity, kind)
    findings.sort(key=lambda f: (-f.severity, f.kind))
    primary = findings[0].kind if findings else "none"

    mutation_map: dict[BottleneckFindingKind, tuple[str, ...]] = {
        "capacity_rank_starved": ("widen_bottleneck", "insert_solved_residual"),
        "representation_anisotropy": ("insert_solved_residual", "upgrade_attention_mla_glu"),
        "redundant_depth": ("carve_and_reinvest", "insert_trmp_recurrence"),
        "recurrence_instability": ("replace_with_ssm",),
        "readout_limited": ("swap_readout_solver",),
        "attention_efficiency": ("upgrade_attention_mla_glu",),
        "hardware_budget_exceeded": ("carve_and_reinvest", "insert_trmp_recurrence"),
    }
    ordered_mutations: list[str] = []
    seen_mut: set[str] = set()
    for f in findings:
        for mk in mutation_map[f.kind]:
            if mk not in seen_mut:
                seen_mut.add(mk)
                ordered_mutations.append(mk)

    if not findings:
        summary = f"{spec.name}: no structural, spectral, or hardware bottlenecks detected."
    else:
        top_names = ", ".join(f"{f.kind}({f.severity:.2f})" for f in findings[:3])
        summary = (
            f"{spec.name}: primary={primary}; detected {len(findings)} bottleneck(s) "
            f"[{top_names}]; prescribed={', '.join(ordered_mutations[:4])}."
        )

    return ArchitectureBottleneckReport(
        spec_name=spec.name,
        spec_digest=spec.digest,
        bottlenecks=tuple(findings),
        primary_bottleneck=primary,
        prescribed_mutations=tuple(ordered_mutations),
        recommended_width_multiplier=recommended_width_mult,
        metrics=MappingProxyType(metrics),
        brief_summary=summary,
    )
