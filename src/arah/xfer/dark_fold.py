"""Readout-vs-reasoning diagnosis, linear probe transfer, and zero-hook permanent folding of
self-gated projection amplification into linear layer weights (``XFER.5``).

Provides:

* :class:`ReadoutVerdict`, :class:`ReadoutDiagnosis`, :func:`compute_auroc`, and
  :func:`diagnose_readout_vs_reasoning`: exact tie-aware Mann--Whitney U AUROC diagnosis
  separating already-solved outputs, recoverable readout failures (aligned or native-only),
  inference/prompt-recoverable cases, and genuine reasoning absence before modifying weights;
* :class:`TransferredProbeResult` and :func:`transfer_linear_probe`: exact transport of a
  donor linear probe / concept direction ``w_A`` through a fitted :class:`ProcrustesMap` via
  ``w_B = w_A @ matrix_m`` with power-of-2 overflow-safe unit normalization;
* :class:`FoldedAmplificationResult` and :func:`fold_self_gated_amplification`: exact
  zero-hook permanent folding of ``h' = h + gamma * (u^T h - tau) * u`` into a linear layer
  ``(W, b)`` as a rebuildable rank-1 weight update (:class:`~arah.edit.algebra.Rank1UpdateOp`),
  with optional null-space preservation against anchor keys
  (:func:`~arah.fb.solvers.null_space_fit`) and exact dyadic weight-gap certification
  (:func:`~arah.claim.two_layer.verify_weight_gap`).

Off-POSIX safe (zero eager imports of ``arah.store``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import ClaimError, FeedbackError, RecipeError, TransactionError, XferError
from arah.xfer.geometry import (
    _LOG_MAX_F64,
    _as_2d_matrix,
    _canonical_zero,
    _check_finite_float,
    _check_nonneg_float,
    _check_str,
    _check_unit_float,
    _exact_mann_whitney_auroc_arrays,
    _freeze_array,
    _pow2_scale,
    _safe_fro_norm_log,
    _safe_matmul,
    _to_f64_array,
)
from arah.xfer.procrustes import ProcrustesMap

if TYPE_CHECKING:
    import torch

    from arah.claim.two_layer import WeightGapCertificate
    from arah.edit.algebra import Rank1UpdateOp

__all__ = [
    "FoldedAmplificationResult",
    "ReadoutDiagnosis",
    "ReadoutVerdict",
    "TransferredProbeResult",
    "compute_auroc",
    "diagnose_readout_vs_reasoning",
    "fold_self_gated_amplification",
    "transfer_linear_probe",
]

_NULL_SPACE_EPS = 1e-12


# --------------------------------------------------------------------------- Helpers


def _check_extended_float_overflow(values: object, name: str) -> None:
    """Reject extended-precision floats (e.g. ``np.longdouble``) that overflow float64 cleanly."""
    if (
        isinstance(values, np.ndarray)
        and values.dtype.kind == "f"
        and values.dtype.itemsize > 8
        and values.size > 0
    ):
        if not bool(np.all(np.isfinite(values))):
            raise XferError(
                f"{name} contains non-finite values (NaN or Inf)",
                code="xfer.nonfinite",
            )
        if bool(np.any(np.abs(values) > np.longdouble(sys.float_info.max))):
            raise XferError(f"{name} overflows float64", code="xfer.overflow")


def _to_1d_f64(values: object, name: str) -> NDArray[np.float64]:
    """Validate and copy a 1-D non-empty finite real vector (rejecting bool/complex)."""
    _check_extended_float_overflow(values, name)
    arr = _to_f64_array(values, name)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise XferError(
            f"{name} must be a non-empty 1-D vector, got shape {arr.shape}",
            code="xfer.invalid",
        )
    return arr


def _to_2d_f64(
    values: object,
    name: str,
    *,
    min_rows: int = 1,
    min_cols: int = 1,
    allow_zero_cols: bool = False,
) -> NDArray[np.float64]:
    """Validate and copy a 2-D finite real matrix with clean extended-precision overflow checks."""
    _check_extended_float_overflow(values, name)
    return _as_2d_matrix(
        values,
        name,
        min_rows=min_rows,
        min_cols=min_cols,
        allow_zero_cols=allow_zero_cols,
    )


def _parse_binary_labels(labels: object, name: str = "labels") -> NDArray[np.int8]:
    """Validate 1-D binary ``{0, 1}`` labels containing at least one positive and one negative."""
    if isinstance(labels, str | bytes):
        raise XferError(
            f"{name} must be a 1-D binary sequence/array/tensor of {{0, 1}}, "
            f"got {type(labels).__name__}",
            code="xfer.dark_invalid_labels",
        )

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(labels, torch_mod.Tensor):
        t = labels.detach().cpu()
        if t.is_complex():
            raise XferError(
                f"{name} must not be complex, got {t.dtype}",
                code="xfer.dark_invalid_labels",
            )
        if t.ndim != 1 or t.numel() == 0:
            raise XferError(
                f"{name} must be a non-empty 1-D binary vector, got shape {tuple(t.shape)}",
                code="xfer.dark_invalid_labels",
            )
        raw_items: Sequence[object] = t.tolist()
    elif isinstance(labels, np.ndarray):
        if np.iscomplexobj(labels):
            raise XferError(
                f"{name} must not be complex, got dtype {labels.dtype}",
                code="xfer.dark_invalid_labels",
            )
        if labels.ndim != 1 or labels.size == 0:
            raise XferError(
                f"{name} must be a non-empty 1-D binary vector, got shape {labels.shape}",
                code="xfer.dark_invalid_labels",
            )
        raw_items = labels.tolist()
    elif isinstance(labels, Sequence):
        if len(labels) == 0:
            raise XferError(f"{name} must be non-empty", code="xfer.dark_invalid_labels")
        raw_items = labels
    else:
        raise XferError(
            f"{name} must be a 1-D binary sequence/array/tensor of {{0, 1}}, "
            f"got {type(labels).__name__}",
            code="xfer.dark_invalid_labels",
        )

    parsed = np.empty(len(raw_items), dtype=np.int8)
    for idx, val in enumerate(raw_items):
        if isinstance(val, bool | np.bool_):
            parsed[idx] = 1 if bool(val) else 0
        elif isinstance(val, int | np.integer):
            iv = int(val)
            if iv not in (0, 1):
                raise XferError(
                    f"{name}[{idx}] must be 0 or 1, got {val!r}",
                    code="xfer.dark_invalid_labels",
                )
            parsed[idx] = iv
        elif isinstance(val, float | np.floating):
            fv = float(val)
            if not math.isfinite(fv) or fv not in (0.0, 1.0):
                raise XferError(
                    f"{name}[{idx}] must be 0 or 1, got {val!r}",
                    code="xfer.dark_invalid_labels",
                )
            parsed[idx] = 1 if fv == 1.0 else 0
        else:
            raise XferError(
                f"{name}[{idx}] must be binary 0 or 1, got {type(val).__name__}",
                code="xfer.dark_invalid_labels",
            )

    n_pos = int(np.sum(parsed == 1))
    n_neg = int(parsed.shape[0]) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise XferError(
            f"{name} must contain at least one positive (1) and one negative (0) example; "
            f"got n_positives={n_pos}, n_negatives={n_neg}",
            code="xfer.dark_invalid_labels",
        )
    return parsed


_exact_mann_whitney_auroc = _exact_mann_whitney_auroc_arrays


def _log_norm_to_float(norm_u: float, log_s: float, what: str) -> float:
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


def _log_ratio_to_float(
    num_u: float,
    num_log: float,
    den_u: float,
    den_log: float,
    what: str,
) -> float:
    if num_u == 0.0:
        return 0.0
    log_val = (math.log(num_u) + num_log) - (math.log(den_u) + den_log)
    if log_val > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_val < -745.0:
        return 0.0
    val = math.exp(log_val)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _normalize_unit_pow2(vec: NDArray[np.float64], what: str) -> NDArray[np.float64]:
    """Normalize a 1-D vector to exact unit L2 norm via power-of-2 scaling."""
    max_abs = float(np.max(np.abs(vec)))
    if max_abs == 0.0:
        raise XferError(f"{what} must have non-zero norm", code="xfer.dark_zero_direction")
    sc = _pow2_scale(max_abs)
    scaled = vec / sc
    norm_s = math.sqrt(math.fsum((scaled * scaled).tolist()))
    if norm_s == 0.0 or not math.isfinite(norm_s):
        raise XferError(f"{what} failed unit normalization", code="xfer.dark_zero_direction")
    unit = scaled / norm_s
    if not bool(np.all(np.isfinite(unit))):
        raise XferError(
            f"{what} unit normalization produced non-finite values",
            code="xfer.overflow",
        )
    return np.ascontiguousarray(np.where(unit == 0.0, 0.0, unit), dtype=np.float64)


def _safe_add(a: NDArray[np.float64], b: NDArray[np.float64], what: str) -> NDArray[np.float64]:
    """Compute ``a + b`` without spurious overflow/RuntimeWarning on extreme scales."""
    max_a = float(np.max(np.abs(a))) if a.size > 0 else 0.0
    max_b = float(np.max(np.abs(b))) if b.size > 0 else 0.0
    m = max(max_a, max_b)
    if m == 0.0:
        return np.zeros_like(a)
    if m <= 1e150:
        out = a + b
        if not bool(np.all(np.isfinite(out))):
            raise XferError(f"{what} overflowed float64", code="xfer.overflow")
        return np.where(out == 0.0, 0.0, out)
    s = _pow2_scale(m)
    sum_u = (a / s) + (b / s)
    d_max = float(np.max(np.abs(sum_u)))
    if d_max == 0.0:
        return np.zeros_like(a)
    if math.log(s) + math.log(d_max) > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    out = sum_u * s
    if not bool(np.all(np.isfinite(out))):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return np.where(out == 0.0, 0.0, out)


def _safe_scalar_sub(a: float, b: float, what: str) -> float:
    m = max(abs(a), abs(b))
    if m == 0.0:
        return 0.0
    if m <= 1e150:
        val = a - b
        if not math.isfinite(val):
            raise XferError(f"{what} overflowed float64", code="xfer.overflow")
        return _canonical_zero(val)
    s = _pow2_scale(m)
    diff_u = (a / s) - (b / s)
    if diff_u == 0.0:
        return 0.0
    if math.log(s) + math.log(abs(diff_u)) > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    val = diff_u * s
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _checked_matmul(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    what: str,
) -> NDArray[np.float64]:
    """Run ``_safe_matmul`` under ``np.errstate(over='ignore')`` and assert finite output."""
    with np.errstate(over="ignore", under="ignore"):
        try:
            out = _safe_matmul(a, b)
        except OverflowError:
            raise XferError(f"{what} overflowed float64", code="xfer.overflow") from None
    if not bool(np.all(np.isfinite(out))):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return np.ascontiguousarray(np.where(out == 0.0, 0.0, out), dtype=np.float64)


def _scaled_gamma_wt_u(
    w_f64: NDArray[np.float64],
    u_hat: NDArray[np.float64],
    gamma_f: float,
) -> NDArray[np.float64]:
    """Compute ``gamma * (W^T @ u_hat)`` via joint binary-exponent scaling.

    Avoids premature subnormal ``gamma`` underflow (e.g. ``gamma=5e-324`` with ``W ~ 1e200``)
    and intermediate ``W^T @ u_hat`` overflow before multiplying by ``gamma``.
    """
    d_in = int(w_f64.shape[1])
    if gamma_f == 0.0:
        return np.zeros(d_in, dtype=np.float64)

    nz_rows = u_hat != 0.0
    w_active = w_f64[nz_rows]
    u_active = u_hat[nz_rows]
    w_max = float(np.max(np.abs(w_active)))
    if w_max == 0.0:
        return np.zeros(d_in, dtype=np.float64)

    abs_g = abs(gamma_f)
    if 1e-100 <= w_max <= 1e100 and 1e-100 <= abs_g <= 1e100:
        with np.errstate(over="ignore", under="ignore"):
            v_eff = (w_active.T @ u_active.reshape(-1, 1)).reshape(d_in) * gamma_f
        if not bool(np.all(np.isfinite(v_eff))):
            raise XferError("folded weight projection overflowed float64", code="xfer.overflow")
        return np.ascontiguousarray(np.where(v_eff == 0.0, 0.0, v_eff), dtype=np.float64)

    col_max = np.max(np.abs(w_active), axis=0)
    nz_cols = col_max > 0.0
    if not bool(np.any(nz_cols)):
        return np.zeros(d_in, dtype=np.float64)

    _, ew_arr = np.frexp(col_max[nz_cols])
    neg_ew = -ew_arr
    e1 = neg_ew // 2
    e2 = neg_ew - e1
    w_nz = w_active[:, nz_cols]
    w_u = np.ldexp(np.ldexp(w_nz, e1[None, :]), e2[None, :])

    v_u = (w_u.T @ u_active.reshape(-1, 1)).reshape(-1)
    v_eff = np.zeros(d_in, dtype=np.float64)

    nz_v = v_u != 0.0
    if not bool(np.any(nz_v)):
        return v_eff

    v_u_nz = v_u[nz_v]
    ew_nz = ew_arr[nz_v]
    v_norm, ev_arr = np.frexp(v_u_nz)
    g_mant, eg = math.frexp(gamma_f)

    v_mant = v_norm * g_mant
    v_unit, em_arr = np.frexp(v_mant)
    total_exp = ew_nz + ev_arr + eg + em_arr

    if bool(np.any(total_exp > 1024)):
        raise XferError("folded weight projection overflowed float64", code="xfer.overflow")

    keep = total_exp >= -1075
    vals = np.zeros(v_u_nz.shape, dtype=np.float64)
    if bool(np.any(keep)):
        exp_k = total_exp[keep]
        h1 = exp_k // 2
        h2 = exp_k - h1
        with np.errstate(over="ignore", under="ignore"):
            scaled_k = np.ldexp(np.ldexp(v_unit[keep], h1), h2)
        if not bool(np.all(np.isfinite(scaled_k))):
            raise XferError("folded weight projection overflowed float64", code="xfer.overflow")
        vals[keep] = scaled_k

    nz_col_indices = np.flatnonzero(nz_cols)
    v_eff[nz_col_indices[nz_v]] = vals
    return np.ascontiguousarray(np.where(v_eff == 0.0, 0.0, v_eff), dtype=np.float64)


def _safe_scalar_mul(a: float, b: float, what: str) -> float:
    if a == 0.0 or b == 0.0:
        return 0.0
    if 1e-150 <= abs(a) <= 1e150 and 1e-150 <= abs(b) <= 1e150:
        return _canonical_zero(a * b)
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    m = ma * mb
    mm, em = math.frexp(m)
    exp = ea + eb + em
    if exp > 1024:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if exp < -1075:
        return 0.0
    h1 = exp // 2
    h2 = exp - h1
    val = math.ldexp(math.ldexp(mm, h1), h2)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _canonicalize_nested_floats(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_canonicalize_nested_floats(x) for x in obj]
    if isinstance(obj, float | np.floating):
        return _canonical_zero(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _array_or_tensor_to_json(val: Any) -> Any:
    if val is None:
        return None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(val, torch_mod.Tensor):
        return _canonicalize_nested_floats(val.detach().cpu().tolist())
    if isinstance(val, np.ndarray):
        if val.dtype.kind == "f":
            return _canonicalize_nested_floats(val.astype(np.float64).tolist())
        return _canonicalize_nested_floats(val.tolist())
    return _canonicalize_nested_floats(val)


def _freeze_ndarray_typed(arr: NDArray[Any]) -> NDArray[Any]:
    out = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype=arr.dtype).copy()
    out.flags.writeable = False
    return out


# --------------------------------------------------------------------------- 1. Readout Diagnosis


class ReadoutVerdict(StrEnum):
    """Diagnostic classification separating readout failure from reasoning absence."""

    ALREADY_SOLVED = "already_solved"
    READOUT_FAILURE_RECOVERABLE = "readout_failure_recoverable"
    NATIVE_ONLY_REPRESENTATION = "native_only_representation"
    REASONING_ABSENCE = "reasoning_absence"


def compute_auroc(scores: Any, labels: Any) -> float:
    """Compute exact tie-aware Mann--Whitney U AUROC for 1-D scores and binary ``{0, 1}`` labels."""
    s_arr = _to_1d_f64(scores, "scores")
    y_arr = _parse_binary_labels(labels, "labels")
    if int(s_arr.shape[0]) != int(y_arr.shape[0]):
        raise XferError(
            f"scores length ({s_arr.shape[0]}) must match labels length ({y_arr.shape[0]})",
            code="xfer.shape_mismatch",
        )
    return _exact_mann_whitney_auroc(s_arr, y_arr)


@dataclass(frozen=True)
class ReadoutDiagnosis:
    """Frozen report distinguishing readout failure, native-only signal, and reasoning absence."""

    verdict: ReadoutVerdict
    output_auroc: float
    native_probe_auroc: float
    transferred_probe_auroc: float | None
    inference_only_auroc: float | None
    native_probe_lift: float
    transferred_probe_lift: float | None
    inference_only_lift: float | None
    inference_only_recovers: bool
    cross_model_transfer_aligned: bool | None
    recommended_action: str
    n_samples: int
    n_positives: int
    n_negatives: int
    solved_threshold: float
    probe_threshold: float
    min_probe_lift: float
    diagnosis_digest: str = ""

    def __post_init__(self) -> None:
        if not self.diagnosis_digest:
            object.__setattr__(
                self,
                "diagnosis_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "cross_model_transfer_aligned": self.cross_model_transfer_aligned,
            "inference_only_auroc": self.inference_only_auroc,
            "inference_only_lift": self.inference_only_lift,
            "inference_only_recovers": self.inference_only_recovers,
            "min_probe_lift": self.min_probe_lift,
            "n_negatives": self.n_negatives,
            "n_positives": self.n_positives,
            "n_samples": self.n_samples,
            "native_probe_auroc": self.native_probe_auroc,
            "native_probe_lift": self.native_probe_lift,
            "output_auroc": self.output_auroc,
            "probe_threshold": self.probe_threshold,
            "recommended_action": self.recommended_action,
            "solved_threshold": self.solved_threshold,
            "transferred_probe_auroc": self.transferred_probe_auroc,
            "transferred_probe_lift": self.transferred_probe_lift,
            "verdict": self.verdict.value,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["diagnosis_digest"] = self.diagnosis_digest
        return out

    def digest(self) -> str:
        """Return deterministic SHA-256 canonical-JSON digest of this diagnosis."""
        return self.diagnosis_digest


def diagnose_readout_vs_reasoning(
    output_scores: Any,
    native_probe_scores: Any,
    labels: Any,
    *,
    transferred_probe_scores: Any | None = None,
    inference_only_scores: Any | None = None,
    solved_threshold: float = 0.85,
    probe_threshold: float = 0.70,
    min_probe_lift: float = 0.05,
) -> ReadoutDiagnosis:
    """Diagnose whether a task failure is a recoverable readout bottleneck, a native-only
    internal representation, or genuine reasoning absence before modifying model weights.
    """
    solved_t = _check_unit_float(solved_threshold, "solved_threshold")
    probe_t = _check_unit_float(probe_threshold, "probe_threshold")
    min_lift = _check_unit_float(min_probe_lift, "min_probe_lift")

    y_bin = _parse_binary_labels(labels, "labels")
    n = int(y_bin.shape[0])
    n_pos = int(np.sum(y_bin == 1))
    n_neg = n - n_pos

    out_s = _to_1d_f64(output_scores, "output_scores")
    nat_s = _to_1d_f64(native_probe_scores, "native_probe_scores")
    if int(out_s.shape[0]) != n:
        raise XferError(
            f"output_scores length ({out_s.shape[0]}) must match labels length ({n})",
            code="xfer.shape_mismatch",
        )
    if int(nat_s.shape[0]) != n:
        raise XferError(
            f"native_probe_scores length ({nat_s.shape[0]}) must match labels length ({n})",
            code="xfer.shape_mismatch",
        )

    xfer_s: NDArray[np.float64] | None = None
    if transferred_probe_scores is not None:
        xfer_s = _to_1d_f64(transferred_probe_scores, "transferred_probe_scores")
        if int(xfer_s.shape[0]) != n:
            raise XferError(
                f"transferred_probe_scores length ({xfer_s.shape[0]}) must match "
                f"labels length ({n})",
                code="xfer.shape_mismatch",
            )

    inf_s: NDArray[np.float64] | None = None
    if inference_only_scores is not None:
        inf_s = _to_1d_f64(inference_only_scores, "inference_only_scores")
        if int(inf_s.shape[0]) != n:
            raise XferError(
                f"inference_only_scores length ({inf_s.shape[0]}) must match labels length ({n})",
                code="xfer.shape_mismatch",
            )

    out_auc = _exact_mann_whitney_auroc(out_s, y_bin)
    nat_auc = _exact_mann_whitney_auroc(nat_s, y_bin)
    xfer_auc = None if xfer_s is None else _exact_mann_whitney_auroc(xfer_s, y_bin)
    inf_auc = None if inf_s is None else _exact_mann_whitney_auroc(inf_s, y_bin)

    nat_lift = _canonical_zero(nat_auc - out_auc)
    xfer_lift = None if xfer_auc is None else _canonical_zero(xfer_auc - out_auc)
    inf_lift = None if inf_auc is None else _canonical_zero(inf_auc - out_auc)

    native_recovers = (nat_auc >= probe_t) and (nat_lift >= min_lift)
    if xfer_auc is None or xfer_lift is None:
        xfer_aligned: bool | None = None
    elif out_auc >= solved_t:
        xfer_aligned = bool(xfer_auc >= probe_t)
    else:
        xfer_aligned = bool((xfer_auc >= probe_t) and (xfer_lift >= min_lift))
    inf_recovers = (
        False
        if inf_auc is None or inf_lift is None
        else bool(
            (out_auc < solved_t)
            and ((inf_auc >= solved_t) or ((inf_auc >= probe_t) and (inf_lift >= min_lift)))
        )
    )

    if out_auc >= solved_t:
        verdict = ReadoutVerdict.ALREADY_SOLVED
        action = "no_edit_needed: model output AUROC already meets solved_threshold"
    elif native_recovers:
        if xfer_aligned is False:
            verdict = ReadoutVerdict.NATIVE_ONLY_REPRESENTATION
            if inf_recovers:
                action = (
                    "try_inference_or_prompt_fix_first: inference-only intervention recovers "
                    "output AUROC; otherwise fold native probe direction (not transferred probe)"
                )
            else:
                action = (
                    "fold_native_probe_not_transferred: signal is represented natively but does "
                    "not align linearly with donor; apply fold_self_gated_amplification with the "
                    "native probe direction"
                )
        else:
            verdict = ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
            if inf_recovers:
                action = (
                    "try_inference_or_prompt_fix_first: inference-only intervention recovers "
                    "output AUROC before editing weights; otherwise fold self-gated amplification"
                )
            elif xfer_aligned is True:
                action = (
                    "fold_transferred_or_native_probe: signal is linearly represented internally "
                    "and cross-model aligned; apply fold_self_gated_amplification"
                )
            else:
                action = (
                    "fold_native_probe: signal is linearly represented internally; apply "
                    "fold_self_gated_amplification"
                )
    elif xfer_aligned is True:
        verdict = ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
        if inf_recovers:
            action = (
                "try_inference_or_prompt_fix_first: inference-only intervention recovers "
                "output AUROC before editing weights; otherwise fold transferred probe direction"
            )
        else:
            action = (
                "fold_transferred_probe: transferred probe recovers signal linearly despite "
                "weak native probe; apply fold_self_gated_amplification with the transferred "
                "probe direction"
            )
    else:
        verdict = ReadoutVerdict.REASONING_ABSENCE
        if inf_recovers:
            action = (
                "try_inference_or_prompt_fix_first: inference-only intervention recovers output "
                "AUROC despite weak linear probe at this layer"
            )
        else:
            action = (
                "require_structural_or_data_change: signal is not linearly present at the probed "
                "layer; neither readout steering nor linear probe transfer can recover it"
            )

    return ReadoutDiagnosis(
        verdict=verdict,
        output_auroc=out_auc,
        native_probe_auroc=nat_auc,
        transferred_probe_auroc=xfer_auc,
        inference_only_auroc=inf_auc,
        native_probe_lift=nat_lift,
        transferred_probe_lift=xfer_lift,
        inference_only_lift=inf_lift,
        inference_only_recovers=inf_recovers,
        cross_model_transfer_aligned=xfer_aligned,
        recommended_action=action,
        n_samples=n,
        n_positives=n_pos,
        n_negatives=n_neg,
        solved_threshold=solved_t,
        probe_threshold=probe_t,
        min_probe_lift=min_lift,
    )


# --------------------------------------------------------------------------- 2. Probe Transfer


@dataclass(frozen=True)
class TransferredProbeResult:
    """Result of transporting a donor linear probe direction through a :class:`ProcrustesMap`."""

    unit_direction_u: NDArray[np.float64]
    raw_direction: NDArray[np.float64]
    source_norm: float
    transferred_norm: float
    norm_preservation_ratio: float
    source_dim: int
    target_dim: int
    map_digest: str
    probe_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit_direction_u", _freeze_array(self.unit_direction_u))
        object.__setattr__(self, "raw_direction", _freeze_array(self.raw_direction))
        if not self.probe_digest:
            object.__setattr__(
                self,
                "probe_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "map_digest": self.map_digest,
            "norm_preservation_ratio": self.norm_preservation_ratio,
            "raw_direction": self.raw_direction.tolist(),
            "source_dim": self.source_dim,
            "source_norm": self.source_norm,
            "target_dim": self.target_dim,
            "transferred_norm": self.transferred_norm,
            "unit_direction_u": self.unit_direction_u.tolist(),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["probe_digest"] = self.probe_digest
        return out

    def digest(self) -> str:
        """Return deterministic SHA-256 canonical-JSON digest of this transferred probe."""
        return self.probe_digest


def transfer_linear_probe(
    source_direction: Any,
    procrustes_map: ProcrustesMap,
) -> TransferredProbeResult:
    """Map a donor linear probe / concept direction ``w_A`` into recipient space via
    ``w_B_raw = w_A @ procrustes_map.matrix_m`` and normalize safely to unit norm.

    Consistent with :func:`~arah.xfer.procrustes.apply_procrustes_map`
    (``h -> mu_target + (h - mu_source) @ matrix_m``), transporting any donor difference vector
    ``w_A = h_A^+ - h_A^-`` yields ``apply_procrustes_map(h_A^+) - apply_procrustes_map(h_A^-)
    == w_A @ matrix_m``.
    """
    if not isinstance(procrustes_map, ProcrustesMap):
        raise XferError(
            f"procrustes_map must be a ProcrustesMap, got {type(procrustes_map).__name__}",
            code="xfer.invalid",
        )

    w_a = _to_1d_f64(source_direction, "source_direction")
    if int(w_a.shape[0]) != procrustes_map.source_dim:
        raise XferError(
            f"source_direction length ({w_a.shape[0]}) must match "
            f"procrustes_map.source_dim ({procrustes_map.source_dim})",
            code="xfer.shape_mismatch",
        )

    src_u, src_log = _safe_fro_norm_log(w_a)
    if src_u == 0.0:
        raise XferError(
            "source_direction must have non-zero norm",
            code="xfer.dark_zero_direction",
        )
    source_norm = _log_norm_to_float(src_u, src_log, "source_direction norm")

    if procrustes_map.source_basis is not None and procrustes_map.target_basis is not None:
        w_proj = _checked_matmul(
            w_a.reshape(1, -1),
            procrustes_map.source_basis,
            "transferred probe subspace projection",
        )
        w_core = _checked_matmul(
            w_proj,
            procrustes_map.matrix_m,
            "transferred probe core map",
        )
        raw_b = _checked_matmul(
            w_core,
            procrustes_map.target_basis.T,
            "transferred probe direction",
        ).reshape(procrustes_map.target_dim)
    else:
        raw_b = _checked_matmul(
            w_a.reshape(1, -1),
            procrustes_map.matrix_m,
            "transferred probe direction",
        ).reshape(procrustes_map.target_dim)

    tgt_u, tgt_log = _safe_fro_norm_log(raw_b)
    if tgt_u == 0.0:
        raise XferError(
            "transferred probe direction has zero norm under procrustes_map.matrix_m",
            code="xfer.dark_zero_direction",
        )
    transferred_norm = _log_norm_to_float(tgt_u, tgt_log, "transferred direction norm")
    ratio = _log_ratio_to_float(
        tgt_u,
        tgt_log,
        src_u,
        src_log,
        "transferred norm preservation ratio",
    )
    unit_u = _normalize_unit_pow2(raw_b, "transferred direction")

    return TransferredProbeResult(
        unit_direction_u=unit_u,
        raw_direction=raw_b,
        source_norm=source_norm,
        transferred_norm=transferred_norm,
        norm_preservation_ratio=ratio,
        source_dim=procrustes_map.source_dim,
        target_dim=procrustes_map.target_dim,
        map_digest=procrustes_map.map_digest,
    )


# --------------------------------------------------------------------------- 3. Permanent Folding


@dataclass(frozen=True)
class FoldedAmplificationResult:
    """Result of permanently folding ``h' = h + gamma * (u^T h - tau) * u`` into ``(W, b)``.

    Requires zero runtime hooks and zero donor access at inference time.
    """

    new_weight: Any
    new_bias: Any | None
    delta_weight: Any
    delta_bias: Any | None
    unit_direction_u: NDArray[np.float64]
    rank1_op: Rank1UpdateOp
    weight_gap: WeightGapCertificate
    param_name: str
    gamma: float
    anchor_mean_tau: float
    d_out: int
    d_in: int
    used_null_space_projection: bool
    used_exact_null_projection: bool | None
    null_projection_rank: int | None
    n_preserve_keys: int
    lam: float | None
    preserve_drift_fro: float | None
    preserve_drift_max: float | None
    requires_runtime_hooks: bool = False
    requires_donor_at_inference: bool = False
    fold_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit_direction_u", _freeze_array(self.unit_direction_u))
        if isinstance(self.new_weight, np.ndarray):
            object.__setattr__(self, "new_weight", _freeze_ndarray_typed(self.new_weight))
        if isinstance(self.delta_weight, np.ndarray):
            object.__setattr__(self, "delta_weight", _freeze_ndarray_typed(self.delta_weight))
        if isinstance(self.new_bias, np.ndarray):
            object.__setattr__(self, "new_bias", _freeze_ndarray_typed(self.new_bias))
        if isinstance(self.delta_bias, np.ndarray):
            object.__setattr__(self, "delta_bias", _freeze_ndarray_typed(self.delta_bias))
        if not self.fold_digest:
            object.__setattr__(
                self,
                "fold_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "anchor_mean_tau": self.anchor_mean_tau,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "delta_bias": _array_or_tensor_to_json(self.delta_bias),
            "delta_weight": _array_or_tensor_to_json(self.delta_weight),
            "gamma": self.gamma,
            "lam": self.lam,
            "n_preserve_keys": self.n_preserve_keys,
            "new_bias": _array_or_tensor_to_json(self.new_bias),
            "new_weight": _array_or_tensor_to_json(self.new_weight),
            "null_projection_rank": self.null_projection_rank,
            "param_name": self.param_name,
            "preserve_drift_fro": self.preserve_drift_fro,
            "preserve_drift_max": self.preserve_drift_max,
            "rank1_op": self.rank1_op.to_json(),
            "requires_donor_at_inference": self.requires_donor_at_inference,
            "requires_runtime_hooks": self.requires_runtime_hooks,
            "unit_direction_u": self.unit_direction_u.tolist(),
            "used_exact_null_projection": self.used_exact_null_projection,
            "used_null_space_projection": self.used_null_space_projection,
            "weight_gap": self.weight_gap.to_json(),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["fold_digest"] = self.fold_digest
        return out

    def digest(self) -> str:
        """Return deterministic SHA-256 canonical-JSON digest of this folded weight edit."""
        return self.fold_digest

    def to_torch(
        self,
        dtype: Any = None,
        device: Any = None,
    ) -> dict[str, torch.Tensor | None]:
        """Return writable PyTorch tensors for folded weights, biases, and unit direction.

        Always copies read-only NumPy buffers via ``torch.from_numpy(np.array(..., copy=True))``
        so PyTorch never emits a non-writable buffer ``UserWarning``.
        """
        import torch

        if dtype is not None and (
            not isinstance(dtype, torch.dtype) or not dtype.is_floating_point
        ):
            raise XferError(
                f"dtype must be a real floating torch.dtype or None, got {dtype!r}",
                code="xfer.invalid",
            )

        target_dev: torch.device | None = None
        if device is not None:
            try:
                target_dev = torch.device(device)
            except (TypeError, RuntimeError, ValueError) as exc:
                raise XferError(
                    f"invalid target device {device!r}: {exc}",
                    code="xfer.invalid",
                ) from exc

        def _convert(val: Any, what: str) -> torch.Tensor | None:
            if val is None:
                return None
            if isinstance(val, torch.Tensor):
                t = val.detach().clone()
            elif isinstance(val, np.ndarray):
                if val.dtype == np.dtype(np.longdouble):
                    t = torch.from_numpy(np.array(val, dtype=np.float64, copy=True))
                else:
                    t = torch.from_numpy(np.array(val, copy=True))
            else:
                t = torch.from_numpy(np.array(val, dtype=np.float64, copy=True))

            try:
                if target_dev is not None and target_dev.type == "meta":
                    if dtype is not None:
                        t = t.to(dtype=dtype)
                    if (
                        t.device.type != "meta"
                        and t.is_floating_point()
                        and not bool(torch.isfinite(t).all().item())
                    ):
                        raise XferError(
                            f"{what} overflowed target dtype {dtype!r}",
                            code="xfer.overflow",
                        )
                    t = t.to(device=target_dev)
                else:
                    if dtype is not None and target_dev is not None:
                        t = t.to(dtype=dtype, device=target_dev)
                    elif dtype is not None:
                        t = t.to(dtype=dtype)
                    elif target_dev is not None:
                        t = t.to(device=target_dev)
                    if (
                        t.device.type != "meta"
                        and t.is_floating_point()
                        and not bool(torch.isfinite(t).all().item())
                    ):
                        raise XferError(
                            f"{what} overflowed target dtype {dtype!r}",
                            code="xfer.overflow",
                        )
            except XferError:
                raise
            except (TypeError, RuntimeError, ValueError, NotImplementedError) as exc:
                raise XferError(
                    f"failed to convert {what} to dtype={dtype!r}, device={device!r}: {exc}",
                    code="xfer.invalid",
                ) from exc

            return t

        return {
            "delta_bias": _convert(self.delta_bias, "delta_bias"),
            "delta_weight": _convert(self.delta_weight, "delta_weight"),
            "new_bias": _convert(self.new_bias, "new_bias"),
            "new_weight": _convert(self.new_weight, "new_weight"),
            "unit_direction_u": _convert(self.unit_direction_u, "unit_direction_u"),
        }


def _materialize_like(
    arr_f64: NDArray[np.float64],
    *,
    is_torch: bool,
    torch_dtype: Any,
    torch_device: Any,
    np_dtype: np.dtype[Any],
    what: str,
) -> tuple[Any, torch.Tensor]:
    """Cast ``arr_f64`` once to the caller's type/dtype and also return its CPU float tensor."""
    import torch

    from arah.recipe._cast import cast_exact

    t64 = torch.from_numpy(np.ascontiguousarray(arr_f64, dtype=np.float64).copy())
    if is_torch:
        target_dtype = torch_dtype if torch_dtype.is_floating_point else torch.float64
        try:
            cast_cpu = cast_exact(t64, target_dtype)
        except RecipeError as exc:
            raise XferError(
                f"{what} overflowed target dtype {target_dtype}: {exc}",
                code="xfer.overflow",
            ) from None
        if not bool(torch.isfinite(cast_cpu).all().item()):
            raise XferError(f"{what} overflowed target dtype {target_dtype}", code="xfer.overflow")
        return cast_cpu.to(device=torch_device), cast_cpu

    # NumPy / Python sequence path: preserve floating dtype cleanly via single-round cast_exact
    if np_dtype == np.dtype(np.float64) or np_dtype.kind not in ("f",):
        return arr_f64.copy(), t64
    torch_map: dict[np.dtype[Any], torch.dtype] = {
        np.dtype(np.float32): torch.float32,
        np.dtype(np.float16): torch.float16,
    }
    mapped_td = torch_map.get(np_dtype)
    if mapped_td is not None:
        try:
            cast_cpu = cast_exact(t64, mapped_td)
        except RecipeError as exc:
            raise XferError(
                f"{what} overflowed target dtype {np_dtype}: {exc}",
                code="xfer.overflow",
            ) from None
        out_np = cast_cpu.numpy().copy()
        if not bool(np.all(np.isfinite(out_np))):
            raise XferError(f"{what} overflowed target dtype {np_dtype}", code="xfer.overflow")
        return out_np, cast_cpu

    with np.errstate(over="ignore", invalid="ignore"):
        out_np = arr_f64.astype(np_dtype, copy=True)
    if not bool(np.all(np.isfinite(out_np))):
        raise XferError(f"{what} overflowed target dtype {np_dtype}", code="xfer.overflow")
    return out_np, t64


def fold_self_gated_amplification(
    weight: Any,
    direction_u: Any,
    *,
    bias: Any | None = None,
    anchor_mean_tau: float = 0.0,
    gamma: float = 0.2,
    param_name: str = "layer.weight",
    preserve_keys: Any | None = None,
    lam: float = 1.0,
) -> FoldedAmplificationResult:
    """Permanently fold self-gated projection amplification ``h' = h + gamma * (u^T h - tau) * u``
    into linear layer parameters ``(W, b)`` with zero runtime hooks and zero donor dependence.

    Given ``h = W x + b`` with ``W`` of shape ``(d_out, d_in)`` and unit direction ``u`` of shape
    ``(d_out,)``:

    * Unconstrained fold:
      ``delta_W = gamma * outer(u, W^T @ u)``,
      ``W_new = W + delta_W``,
      ``b_new = b + gamma * (u^T b - anchor_mean_tau) * u`` (or
      ``-gamma * anchor_mean_tau * u`` when ``bias is None`` and ``anchor_mean_tau != 0``).
    * Null-space-preserved fold (when ``preserve_keys`` of shape ``(d_in, m)`` is provided):
      projects ``delta_W`` via :func:`arah.fb.solvers.null_space_fit` so clean anchor activations
      in ``preserve_keys`` experience near-zero drift while remaining strictly rank-1.

    Supports both NumPy arrays and PyTorch tensors (preserving input type, dtype, and device,
    never mutating caller inputs), emits a rebuildable :class:`~arah.edit.algebra.Rank1UpdateOp`,
    and certifies the exact weight perturbation via :func:`~arah.claim.two_layer.verify_weight_gap`.
    """
    import torch

    from arah.claim.two_layer import verify_weight_gap
    from arah.edit.algebra import Rank1UpdateOp

    p_name = _check_str(param_name, "param_name")
    tau_f = _check_finite_float(anchor_mean_tau, "anchor_mean_tau")
    gamma_f = _check_finite_float(gamma, "gamma")
    lam_f = _check_nonneg_float(lam, "lam")

    w_is_torch = isinstance(weight, torch.Tensor)
    w_torch_dtype = weight.dtype if w_is_torch else None
    w_torch_device = weight.device if w_is_torch else None
    w_np_dtype = weight.dtype if isinstance(weight, np.ndarray) else np.dtype(np.float64)

    w_f64 = _to_2d_f64(weight, "weight", min_rows=1, min_cols=1)
    d_out, d_in = int(w_f64.shape[0]), int(w_f64.shape[1])

    u_raw = _to_1d_f64(direction_u, "direction_u")
    if int(u_raw.shape[0]) != d_out:
        raise XferError(
            f"direction_u length ({u_raw.shape[0]}) must match weight rows d_out ({d_out})",
            code="xfer.shape_mismatch",
        )
    u_hat = _normalize_unit_pow2(u_raw, "direction_u")

    b_f64: NDArray[np.float64] | None = None
    b_is_torch = w_is_torch
    b_torch_dtype = w_torch_dtype
    b_torch_device = w_torch_device
    b_np_dtype = w_np_dtype
    if bias is not None:
        b_is_torch = isinstance(bias, torch.Tensor)
        b_torch_dtype = bias.dtype if b_is_torch else None
        b_torch_device = bias.device if b_is_torch else None
        b_np_dtype = bias.dtype if isinstance(bias, np.ndarray) else np.dtype(np.float64)
        b_f64 = _to_1d_f64(bias, "bias")
        if int(b_f64.shape[0]) != d_out:
            raise XferError(
                f"bias length ({b_f64.shape[0]}) must match weight rows d_out ({d_out})",
                code="xfer.shape_mismatch",
            )

    # Exact rank-1 unconstrained fold: delta_W = outer(u_hat, gamma * (W^T @ u_hat))
    v_eff = _scaled_gamma_wt_u(w_f64, u_hat, gamma_f)
    with np.errstate(over="ignore", under="ignore"):
        delta_w_ideal = u_hat[:, None] * v_eff[None, :]
    if not bool(np.all(np.isfinite(delta_w_ideal))):
        raise XferError("folded weight delta overflowed float64", code="xfer.overflow")
    delta_w_ideal = np.ascontiguousarray(
        np.where(delta_w_ideal == 0.0, 0.0, delta_w_ideal),
        dtype=np.float64,
    )

    used_ns = False
    used_exact_ns: bool | None = None
    null_rank: int | None = None
    n_pres = 0
    lam_used: float | None = None
    pres_drift_fro: float | None = None
    pres_drift_max: float | None = None

    if preserve_keys is not None:
        from arah.fb.solvers import null_space_fit

        k_pres = _to_2d_f64(preserve_keys, "preserve_keys", min_rows=1, allow_zero_cols=True)
        if int(k_pres.shape[0]) != d_in:
            raise XferError(
                f"preserve_keys rows ({k_pres.shape[0]}) must match weight cols d_in ({d_in})",
                code="xfer.shape_mismatch",
            )
        n_pres = int(k_pres.shape[1])
        try:
            ns_res = null_space_fit(
                np.eye(d_in, dtype=np.float64),
                delta_w_ideal,
                k_pres,
                lam=lam_f,
                auto_loo=False,
                eps=_NULL_SPACE_EPS,
            )
        except FeedbackError as exc:
            code_map = {
                "fb.overflow": "xfer.overflow",
                "fb.nonfinite": "xfer.nonfinite",
                "fb.singular": "xfer.singular",
                "fb.null_drift_exceeded": "xfer.null_drift_exceeded",
            }
            raise XferError(
                str(exc),
                code=code_map.get(exc.code or "", "xfer.invalid"),
                hint=exc.hint,
            ) from None

        delta_w_f64 = np.ascontiguousarray(
            ns_res.delta_w.detach().cpu().numpy(),
            dtype=np.float64,
        )
        delta_w_f64 = np.where(delta_w_f64 == 0.0, 0.0, delta_w_f64)
        used_ns = True
        used_exact_ns = ns_res.used_exact_null_projection
        null_rank = ns_res.null_projection_rank
        lam_used = ns_res.lam
        pres_drift_fro = ns_res.preserve_drift_fro
        pres_drift_max = ns_res.preserve_drift_max

        # Every column of delta_w_f64 lies along u_hat -> delta_w_f64 = outer(u_hat, row_vec).
        row_vec = _checked_matmul(
            u_hat.reshape(1, -1),
            delta_w_f64,
            "null-space rank-1 factor",
        ).reshape(d_in)
        if gamma_f == 0.0:
            op_u = np.zeros(d_out, dtype=np.float64)
            op_v = np.zeros(d_in, dtype=np.float64)
        else:
            op_u = u_hat
            op_v = row_vec
    else:
        delta_w_f64 = delta_w_ideal
        if gamma_f == 0.0:
            op_u = np.zeros(d_out, dtype=np.float64)
            op_v = np.zeros(d_in, dtype=np.float64)
        else:
            op_u = u_hat
            op_v = v_eff

    w_new_f64 = _safe_add(w_f64, delta_w_f64, "folded weight")

    # Rebuildable Rank1UpdateOp(param_name, u=op_u, v=op_v, alpha=1.0)
    try:
        rank1_op = Rank1UpdateOp(
            param_name=p_name,
            u=tuple(float(x) for x in op_u.tolist()),
            v=tuple(float(x) for x in op_v.tolist()),
            alpha=1.0,
        )
    except TransactionError as exc:
        raise XferError(str(exc), code="xfer.invalid") from None

    # Exact bias fold: b_new = b + gamma * (u^T b - anchor_mean_tau) * u
    new_bias_out: Any | None = None
    delta_bias_out: Any | None = None
    if b_f64 is not None or tau_f != 0.0:
        if b_f64 is not None:
            ut_b_mat = _checked_matmul(
                u_hat.reshape(1, -1),
                b_f64.reshape(-1, 1),
                "bias projection u^T b",
            )
            ut_b = _canonical_zero(float(ut_b_mat[0, 0]))
        else:
            ut_b = 0.0
        inner = _safe_scalar_sub(ut_b, tau_f, "bias projection (u^T b - tau)")
        bias_coeff = _safe_scalar_mul(gamma_f, inner, "bias fold scale gamma * (u^T b - tau)")
        with np.errstate(over="ignore", under="ignore"):
            delta_b_f64 = u_hat * bias_coeff
        if not bool(np.all(np.isfinite(delta_b_f64))):
            raise XferError("delta bias overflowed float64", code="xfer.overflow")
        delta_b_f64 = np.ascontiguousarray(
            np.where(delta_b_f64 == 0.0, 0.0, delta_b_f64),
            dtype=np.float64,
        )
        b_new_f64 = (
            _safe_add(b_f64, delta_b_f64, "folded bias") if b_f64 is not None else delta_b_f64
        )
        new_bias_out, _ = _materialize_like(
            b_new_f64,
            is_torch=b_is_torch,
            torch_dtype=b_torch_dtype,
            torch_device=b_torch_device,
            np_dtype=b_np_dtype,
            what="folded bias",
        )
        delta_bias_out, _ = _materialize_like(
            delta_b_f64,
            is_torch=b_is_torch,
            torch_dtype=b_torch_dtype,
            torch_device=b_torch_device,
            np_dtype=b_np_dtype,
            what="delta bias",
        )

    # Materialize weights preserving caller type/dtype/device without mutating caller inputs
    new_weight_out, new_weight_cpu = _materialize_like(
        w_new_f64,
        is_torch=w_is_torch,
        torch_dtype=w_torch_dtype,
        torch_device=w_torch_device,
        np_dtype=w_np_dtype,
        what="folded weight",
    )
    delta_weight_out, _ = _materialize_like(
        delta_w_f64,
        is_torch=w_is_torch,
        torch_dtype=w_torch_dtype,
        torch_device=w_torch_device,
        np_dtype=w_np_dtype,
        what="delta weight",
    )

    if w_is_torch and weight.is_floating_point():
        orig_weight_cpu = weight.detach().cpu()
    elif isinstance(weight, np.ndarray) and weight.dtype in (
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        orig_weight_cpu = torch.from_numpy(np.ascontiguousarray(weight).copy())
    else:
        orig_weight_cpu = torch.from_numpy(w_f64.copy())

    try:
        w_gap = verify_weight_gap(orig_weight_cpu, new_weight_cpu)
    except ClaimError as exc:
        code = "xfer.overflow" if exc.code == "claim.overflow" else "xfer.invalid"
        raise XferError(str(exc), code=code) from None

    return FoldedAmplificationResult(
        new_weight=new_weight_out,
        new_bias=new_bias_out,
        delta_weight=delta_weight_out,
        delta_bias=delta_bias_out,
        unit_direction_u=u_hat,
        rank1_op=rank1_op,
        weight_gap=w_gap,
        param_name=p_name,
        gamma=gamma_f,
        anchor_mean_tau=tau_f,
        d_out=d_out,
        d_in=d_in,
        used_null_space_projection=used_ns,
        used_exact_null_projection=used_exact_ns,
        null_projection_rank=null_rank,
        n_preserve_keys=n_pres,
        lam=lam_used,
        preserve_drift_fro=pres_drift_fro,
        preserve_drift_max=pres_drift_max,
        requires_runtime_hooks=False,
        requires_donor_at_inference=False,
    )
