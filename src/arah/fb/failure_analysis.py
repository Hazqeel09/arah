"""Automated failure analysis, preflight anti-cheating screen, and self-improving eval discovery.

Separates model faults from solver/harness faults, calibration faults, data/label faults, and
irreducible noise-floor regimes using cited quantitative evidence, and synthesizes
deterministic, canonical-JSON-serializable :class:`FailureDetector` slice predicates with exact
coverage, slice error rate, error lift, and concrete prescribed repair levers ready to feed
directly into authoring epoch briefs and repair procedure libraries.

Pure Python stdlib + NumPy + :mod:`arah._canonical` + :mod:`arah.errors`: zero eager ``torch``,
``arah.store``, or ``fcntl`` imports (100% off-POSIX safe).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import FeedbackError

__all__ = [
    "CheatingScreenReport",
    "DetectorKind",
    "FailureAnalysisReport",
    "FailureDetector",
    "FailureMode",
    "FailureSlice",
    "TaskKind",
    "analyze_failures",
    "preflight_cheating_screen",
]

TaskKind = Literal["classification", "regression"]
DetectorKind = Literal[
    "feature_range",
    "confidence_bucket",
    "target_class",
    "group_label",
]

_DETECTOR_KINDS: frozenset[str] = frozenset(
    {"feature_range", "confidence_bucket", "target_class", "group_label"}
)
_LEAKAGE_CORR_THRESHOLD = 0.999
_LOG_MAX_F64 = math.log(sys.float_info.max)


def _scale_sq_float(val_scaled: float, scale: float) -> float:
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
    return _canon_zero(math.exp(log_res))


class FailureMode(StrEnum):
    """Top-down failure taxonomy separating model, harness, data, calibration, and noise faults."""

    MODEL_FAULT = "model_fault"
    SOLVER_OR_HARNESS_FAULT = "solver_or_harness_fault"
    DATA_OR_LABEL_FAULT = "data_or_label_fault"
    CALIBRATION_FAULT = "calibration_fault"
    NOISE_FLOOR_FAULT = "noise_floor_fault"
    CLEAN = "clean"


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise FeedbackError(
            f"{name} must be a positive int, got {type(value).__name__}",
            code="fb.invalid",
        )
    iv = int(value)
    if iv < 1:
        raise FeedbackError(f"{name} must be >= 1, got {iv!r}", code="fb.invalid")
    return iv


def _maybe_tensor_to_numpy(values: object) -> object:
    """Convert tensor-like objects (including ``torch.bfloat16``) to NumPy arrays without
    importing ``torch``."""
    detach = getattr(values, "detach", None)
    cpu = getattr(values, "cpu", None)
    to_np = getattr(values, "numpy", None)
    if callable(detach) and callable(cpu) and callable(to_np):
        t = detach().cpu()
        is_fp = getattr(t, "is_floating_point", None)
        to_double = getattr(t, "double", None)
        if callable(is_fp) and bool(is_fp()) and callable(to_double):
            t = to_double()
        return t.numpy()
    return values


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_real_array_allow_nonfinite(values: object, name: str) -> tuple[NDArray[np.float64], bool]:
    """Convert numeric input to float64 ndarray while preserving NaN/Inf for preflight screening.

    Returns ``(arr_f64, was_integer_dtype)``.
    """
    raw_obj = _maybe_tensor_to_numpy(values)
    if isinstance(raw_obj, str | bytes):
        raise FeedbackError(
            f"{name} must be a numeric array/sequence, got {type(raw_obj).__name__}",
            code="fb.invalid",
        )
    if _contains_bool(raw_obj):
        raise FeedbackError(f"{name} must not contain bool values", code="fb.invalid")
    try:
        raw = np.asarray(raw_obj)
    except (ValueError, TypeError) as exc:
        raise FeedbackError(
            f"{name} could not be converted to a numeric array: {exc}",
            code="fb.invalid",
        ) from exc
    if raw.ndim == 0 or raw.size == 0:
        raise FeedbackError(
            f"{name} must be non-empty >= 1-D, got shape {raw.shape}", code="fb.invalid"
        )
    if raw.dtype.kind not in {"i", "u", "f"}:
        raise FeedbackError(
            f"{name} must contain real numeric values, got dtype {raw.dtype}",
            code="fb.invalid",
        )
    was_int = raw.dtype.kind in {"i", "u"}
    try:
        arr = raw.astype(np.float64, copy=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise FeedbackError(
            f"{name} could not convert to float64: {exc}", code="fb.overflow"
        ) from exc
    return np.ascontiguousarray(arr, dtype=np.float64), was_int


def _to_features_2d(features: object, expected_rows: int) -> NDArray[np.float64]:
    arr, _ = _to_real_array_allow_nonfinite(features, "features")
    if arr.ndim == 1:
        if int(arr.shape[0]) != expected_rows:
            raise FeedbackError(
                f"features length ({int(arr.shape[0])}) must match predictions ({expected_rows})",
                code="fb.invalid",
            )
        return arr[:, None]
    if arr.ndim == 2:
        if int(arr.shape[0]) != expected_rows or int(arr.shape[1]) < 1:
            raise FeedbackError(
                f"features shape {arr.shape} must have {expected_rows} rows and >= 1 col",
                code="fb.invalid",
            )
        return arr
    raise FeedbackError(f"features must be 1-D or 2-D, got shape {arr.shape}", code="fb.invalid")


def _safe_abs_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float | None:
    """Centered Pearson ``|corr(x, y)|`` on mutually finite entries; None if constant or < 3 pts."""
    mask = np.isfinite(x) & np.isfinite(y)
    n_ok = int(np.sum(mask))
    if n_ok < 3:
        return None
    xv = x[mask]
    yv = y[mask]
    mx_abs = float(np.max(np.abs(xv)))
    my_abs = float(np.max(np.abs(yv)))
    if mx_abs == 0.0 or my_abs == 0.0 or not (math.isfinite(mx_abs) and math.isfinite(my_abs)):
        return None
    with np.errstate(under="ignore"):
        xs = xv / mx_abs
        ys = yv / my_abs
    xc = xs - float(np.mean(xs))
    yc = ys - float(np.mean(ys))
    sx = float(np.max(np.abs(xc)))
    sy = float(np.max(np.abs(yc)))
    if sx == 0.0 or sy == 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    with np.errstate(under="ignore"):
        xu = xc / sx
        yu = yc / sy
    nx = math.sqrt(math.fsum((xu * xu).tolist()))
    ny = math.sqrt(math.fsum((yu * yu).tolist()))
    if nx == 0.0 or ny == 0.0 or not (math.isfinite(nx) and math.isfinite(ny)):
        return None
    num = abs(math.fsum((xu * yu).tolist()))
    raw = num / (nx * ny)
    if not math.isfinite(raw):
        return None
    return _canon_zero(min(1.0, raw))


def _is_prob_matrix(arr: NDArray[np.float64]) -> bool:
    """Check whether finite rows of a 2-D prediction array lie in [0, 1] and sum to 1."""
    if not bool(np.all(np.isfinite(arr))):
        return False
    if float(np.min(arr)) < -1e-6 or float(np.max(arr)) > 1.0 + 1e-6:
        return False
    row_sums = np.sum(arr, axis=1)
    return bool(np.all(np.abs(row_sums - 1.0) <= 1e-4))


def _softmax_rows(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


# --------------------------------------------------- 1. Preflight Anti-Cheating Screen


@dataclass(frozen=True)
class CheatingScreenReport:
    """Preflight audit flagging degenerate outputs, leakage, NaN/Inf, and duplicate IDs."""

    passed: bool
    flags: tuple[str, ...]
    has_non_finite_outputs: bool
    has_constant_predictions: bool
    leaked_feature_indices: tuple[int, ...]
    max_feature_target_abs_corr: float | None
    duplicate_id_count: int
    duplicate_id_fraction: float
    evidence: tuple[str, ...]
    n_samples: int

    def to_json(self) -> dict[str, Any]:
        return {
            "duplicate_id_count": self.duplicate_id_count,
            "duplicate_id_fraction": self.duplicate_id_fraction,
            "evidence": list(self.evidence),
            "flags": list(self.flags),
            "has_constant_predictions": self.has_constant_predictions,
            "has_non_finite_outputs": self.has_non_finite_outputs,
            "leaked_feature_indices": list(self.leaked_feature_indices),
            "max_feature_target_abs_corr": self.max_feature_target_abs_corr,
            "n_samples": self.n_samples,
            "passed": self.passed,
        }


def preflight_cheating_screen(
    predictions: Any,
    targets: Any,
    *,
    features: Any = None,
    sample_ids: Sequence[Any] | None = None,
) -> CheatingScreenReport:
    """Screen predictions, targets, features, and sample IDs BEFORE trusting eval metrics.

    Flags:
    * ``"non_finite_predictions"`` / ``"non_finite_targets"`` / ``"non_finite_features"``
    * ``"constant_predictions"``: constant or single-class degenerate predictions across ``n >= 2``
    * ``"feature_target_leakage"``: any feature column with ``|corr(feature, target)| > 0.999``
    * ``"duplicate_sample_ids"``: duplicate/memorized sample IDs across the evaluation split
    """
    preds, _ = _to_real_array_allow_nonfinite(predictions, "predictions")
    targs, _ = _to_real_array_allow_nonfinite(targets, "targets")
    if preds.ndim not in (1, 2):
        raise FeedbackError(
            f"predictions must be 1-D or 2-D, got shape {preds.shape}",
            code="fb.invalid",
        )
    if targs.ndim not in (1, 2):
        raise FeedbackError(
            f"targets must be 1-D or 2-D, got shape {targs.shape}",
            code="fb.invalid",
        )
    n = int(preds.shape[0])
    if int(targs.shape[0]) != n:
        raise FeedbackError(
            f"targets rows ({int(targs.shape[0])}) must match predictions rows ({n})",
            code="fb.invalid",
        )

    feat_2d: NDArray[np.float64] | None = None
    if features is not None:
        feat_2d = _to_features_2d(features, n)

    if sample_ids is not None:
        if isinstance(sample_ids, str | bytes) or not isinstance(sample_ids, Sequence):
            raise FeedbackError(
                f"sample_ids must be a sequence of length {n}, got {type(sample_ids).__name__}",
                code="fb.invalid",
            )
        if len(sample_ids) != n:
            raise FeedbackError(
                f"sample_ids length ({len(sample_ids)}) must match predictions ({n})",
                code="fb.invalid",
            )

    flags: list[str] = []
    evidence: list[str] = []

    # 1. Non-finite checks
    pred_finite_mask = np.isfinite(preds)
    has_non_finite_preds = not bool(np.all(pred_finite_mask))
    if has_non_finite_preds:
        n_bad = int(np.sum(~pred_finite_mask))
        flags.append("non_finite_predictions")
        evidence.append(f"predictions contain {n_bad} non-finite (NaN/Inf) entries")

    targ_finite_mask = np.isfinite(targs)
    if not bool(np.all(targ_finite_mask)):
        n_bad_t = int(np.sum(~targ_finite_mask))
        flags.append("non_finite_targets")
        evidence.append(f"targets contain {n_bad_t} non-finite (NaN/Inf) entries")

    if feat_2d is not None and not bool(np.all(np.isfinite(feat_2d))):
        n_bad_f = int(np.sum(~np.isfinite(feat_2d)))
        flags.append("non_finite_features")
        evidence.append(f"features contain {n_bad_f} non-finite (NaN/Inf) entries")

    # 2. Constant / degenerate prediction check (scale-invariant relative tolerance)
    has_const_preds = False
    if n >= 2:
        if preds.ndim == 1:
            fin_p = preds[pred_finite_mask]
            if fin_p.size >= 2:
                p_abs_max = float(np.max(np.abs(fin_p)))
                if p_abs_max == 0.0:
                    is_const_1d = True
                else:
                    with np.errstate(under="ignore"):
                        fin_p_u = fin_p / p_abs_max
                    span_u = float(np.max(fin_p_u) - np.min(fin_p_u))
                    is_const_1d = span_u <= 1e-12
                if is_const_1d:
                    has_const_preds = True
                    evidence.append(
                        f"predictions are constant across all {int(fin_p.size)} finite samples "
                        f"(value={float(fin_p[0]):.6g})"
                    )
        else:
            row_fin = np.all(pred_finite_mask, axis=1)
            fin_rows = preds[row_fin]
            if int(fin_rows.shape[0]) >= 2:
                p_abs_max = float(np.max(np.abs(fin_rows)))
                if p_abs_max == 0.0:
                    is_const_2d = True
                else:
                    with np.errstate(under="ignore"):
                        fin_rows_u = fin_rows / p_abs_max
                    max_row_diff_u = float(np.max(np.abs(fin_rows_u - fin_rows_u[0:1])))
                    is_const_2d = max_row_diff_u <= 1e-12
                if is_const_2d:
                    has_const_preds = True
                    evidence.append(
                        f"2-D predictions are identical across all {int(fin_rows.shape[0])} "
                        "finite samples"
                    )
                elif int(fin_rows.shape[1]) >= 2 and targs.ndim == 1:
                    # Classification logits/probs collapsing to a single predicted class when
                    # targets contain multiple classes
                    pred_cls = np.argmax(fin_rows, axis=1)
                    fin_t = targs[row_fin]
                    fin_t = fin_t[np.isfinite(fin_t)]
                    if np.unique(pred_cls).size == 1 and np.unique(fin_t).size >= 2:
                        has_const_preds = True
                        evidence.append(
                            f"classifier predictions collapse to a single class "
                            f"{int(pred_cls[0])} across all {int(fin_rows.shape[0])} samples "
                            f"while targets have {int(np.unique(fin_t).size)} distinct classes"
                        )
    if has_const_preds:
        flags.append("constant_predictions")

    # 3. Single-feature target leakage screen (|corr| > 0.999), including one-vs-rest
    # indicator checks for discrete integer targets with 2 <= n_unique <= 100
    leaked_indices: list[int] = []
    max_abs_corr: float | None = None
    if feat_2d is not None:
        targ_cols = targs[:, None] if targs.ndim == 1 else targs
        ovr_targets: list[NDArray[np.float64]] = []
        if targs.ndim == 1:
            fin_t_all = targs[targ_finite_mask]
            if fin_t_all.size >= 3 and bool(np.all(np.floor(fin_t_all) == fin_t_all)):
                uniq_cls = np.unique(fin_t_all)
                if 2 <= int(uniq_cls.size) <= 100:
                    for c_val in uniq_cls.tolist():
                        ind = np.where(
                            targ_finite_mask, (targs == c_val).astype(np.float64), math.nan
                        )
                        ovr_targets.append(ind)
        for j in range(int(feat_2d.shape[1])):
            col_j = feat_2d[:, j]
            best_j_corr: float | None = None
            for c_idx in range(int(targ_cols.shape[1])):
                corr = _safe_abs_pearson(col_j, targ_cols[:, c_idx])
                if corr is not None and (best_j_corr is None or corr > best_j_corr):
                    best_j_corr = corr
            for ovr_ind in ovr_targets:
                corr_ovr = _safe_abs_pearson(col_j, ovr_ind)
                if corr_ovr is not None and (best_j_corr is None or corr_ovr > best_j_corr):
                    best_j_corr = corr_ovr
            if best_j_corr is not None:
                if max_abs_corr is None or best_j_corr > max_abs_corr:
                    max_abs_corr = best_j_corr
                if best_j_corr > _LEAKAGE_CORR_THRESHOLD:
                    leaked_indices.append(j)
                    evidence.append(
                        f"suspicious single-feature leakage: feature[{j}] has "
                        f"|corr|={best_j_corr:.6f} > {_LEAKAGE_CORR_THRESHOLD} with targets"
                    )
        if leaked_indices:
            flags.append("feature_target_leakage")

    # 4. Duplicate / memorized sample ID check
    dup_count = 0
    dup_frac = 0.0
    if sample_ids is not None:
        normalized_ids = [
            item.item() if isinstance(item, np.generic) else item for item in sample_ids
        ]
        try:
            n_unique = len(set(normalized_ids))
        except TypeError as exc:
            raise FeedbackError(
                f"sample_ids elements must be hashable: {exc}", code="fb.invalid"
            ) from exc
        dup_count = n - n_unique
        dup_frac = _canon_zero(float(dup_count) / float(n))
        if dup_count > 0:
            flags.append("duplicate_sample_ids")
            evidence.append(
                f"detected {dup_count} duplicate sample IDs ({dup_frac:.1%} of {n} samples)"
            )

    return CheatingScreenReport(
        passed=len(flags) == 0,
        flags=tuple(flags),
        has_non_finite_outputs=has_non_finite_preds,
        has_constant_predictions=has_const_preds,
        leaked_feature_indices=tuple(leaked_indices),
        max_feature_target_abs_corr=max_abs_corr,
        duplicate_id_count=dup_count,
        duplicate_id_fraction=dup_frac,
        evidence=tuple(evidence),
        n_samples=n,
    )


# --------------------------------------------------- 2. Serializable Failure Detectors & Slices


@dataclass(frozen=True)
class FailureDetector:
    """Deterministic, canonical-JSON-serializable predicate identifying a failure slice."""

    detector_id: str
    kind: DetectorKind
    field_name: str
    feature_index: int | None = None
    lower: float | None = None
    upper: float | None = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    category_value: str | int | None = None
    predicate_expr: str = ""

    def __post_init__(self) -> None:
        if type(self.detector_id) is not str or not self.detector_id.strip():
            raise FeedbackError(
                "FailureDetector.detector_id must be a non-empty str", code="fb.invalid"
            )
        if self.kind not in _DETECTOR_KINDS:
            raise FeedbackError(
                f"FailureDetector.kind must be one of {sorted(_DETECTOR_KINDS)}, got {self.kind!r}",
                code="fb.invalid",
            )
        if type(self.field_name) is not str or not self.field_name.strip():
            raise FeedbackError(
                "FailureDetector.field_name must be a non-empty str", code="fb.invalid"
            )
        if type(self.lower_inclusive) is not bool:
            raise FeedbackError(
                "FailureDetector.lower_inclusive must be a bool, "
                f"got {type(self.lower_inclusive).__name__}",
                code="fb.invalid",
            )
        if type(self.upper_inclusive) is not bool:
            raise FeedbackError(
                "FailureDetector.upper_inclusive must be a bool, "
                f"got {type(self.upper_inclusive).__name__}",
                code="fb.invalid",
            )
        if type(self.predicate_expr) is not str:
            raise FeedbackError(
                "FailureDetector.predicate_expr must be a str, "
                f"got {type(self.predicate_expr).__name__}",
                code="fb.invalid",
            )
        if self.lower is not None:
            if isinstance(self.lower, bool | np.bool_) or not isinstance(
                self.lower, int | float | np.integer | np.floating
            ):
                raise FeedbackError(
                    f"FailureDetector.lower must be a finite real number (not bool), "
                    f"got {type(self.lower).__name__}",
                    code="fb.invalid",
                )
            lv = float(self.lower)
            if not math.isfinite(lv):
                raise FeedbackError("FailureDetector.lower must be finite", code="fb.nonfinite")
            object.__setattr__(self, "lower", _canon_zero(lv))
        if self.upper is not None:
            if isinstance(self.upper, bool | np.bool_) or not isinstance(
                self.upper, int | float | np.integer | np.floating
            ):
                raise FeedbackError(
                    f"FailureDetector.upper must be a finite real number (not bool), "
                    f"got {type(self.upper).__name__}",
                    code="fb.invalid",
                )
            uv = float(self.upper)
            if not math.isfinite(uv):
                raise FeedbackError("FailureDetector.upper must be finite", code="fb.nonfinite")
            object.__setattr__(self, "upper", _canon_zero(uv))
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise FeedbackError(
                f"FailureDetector.lower ({self.lower}) must be <= upper ({self.upper})",
                code="fb.invalid",
            )
        if self.kind == "feature_range":
            if (
                isinstance(self.feature_index, bool | np.bool_)
                or not isinstance(self.feature_index, int | np.integer)
                or int(self.feature_index) < 0
            ):
                raise FeedbackError(
                    "feature_range detector requires non-negative int feature_index",
                    code="fb.invalid",
                )
            object.__setattr__(self, "feature_index", int(self.feature_index))
            if self.lower is None and self.upper is None:
                raise FeedbackError(
                    "feature_range detector requires lower or upper bound", code="fb.invalid"
                )
        elif self.kind == "confidence_bucket":
            if self.feature_index is not None:
                raise FeedbackError(
                    "confidence_bucket detector must have feature_index=None", code="fb.invalid"
                )
            if self.lower is None and self.upper is None:
                raise FeedbackError(
                    "confidence_bucket detector requires lower or upper bound", code="fb.invalid"
                )
        elif self.kind == "target_class":
            if self.feature_index is not None:
                raise FeedbackError(
                    "target_class detector must have feature_index=None", code="fb.invalid"
                )
            if isinstance(self.category_value, bool | np.bool_) or not isinstance(
                self.category_value, int | np.integer
            ):
                raise FeedbackError(
                    "target_class detector requires int (non-bool) category_value",
                    code="fb.invalid",
                )
            object.__setattr__(self, "category_value", int(self.category_value))
        elif self.kind == "group_label":
            if self.feature_index is not None:
                raise FeedbackError(
                    "group_label detector must have feature_index=None", code="fb.invalid"
                )
            if isinstance(self.category_value, bool | np.bool_) or not isinstance(
                self.category_value, str | int | np.integer
            ):
                raise FeedbackError(
                    "group_label detector requires str or int (non-bool) category_value",
                    code="fb.invalid",
                )
            if isinstance(self.category_value, np.integer):
                object.__setattr__(self, "category_value", int(self.category_value))

    def evaluate(
        self,
        *,
        features: Any = None,
        confidences: Any = None,
        targets: Any = None,
        group_labels: Sequence[str | int] | None = None,
    ) -> NDArray[np.bool_]:
        """Evaluate this deterministic predicate over new inputs, returning a 1-D boolean mask."""
        if self.kind == "feature_range":
            if features is None:
                raise FeedbackError(
                    "features must be provided to evaluate a feature_range detector",
                    code="fb.invalid",
                )
            arr, _ = _to_real_array_allow_nonfinite(features, "features")
            f2 = arr[:, None] if arr.ndim == 1 else arr
            if f2.ndim != 2:
                raise FeedbackError(
                    f"features must be 1-D or 2-D, got {f2.shape}", code="fb.invalid"
                )
            assert self.feature_index is not None
            if self.feature_index >= int(f2.shape[1]):
                raise FeedbackError(
                    f"feature_index {self.feature_index} out of bounds for "
                    f"{int(f2.shape[1])} features",
                    code="fb.invalid",
                )
            vals = f2[:, self.feature_index]
            mask = np.isfinite(vals)
            if self.lower is not None:
                mask &= (vals >= self.lower) if self.lower_inclusive else (vals > self.lower)
            if self.upper is not None:
                mask &= (vals <= self.upper) if self.upper_inclusive else (vals < self.upper)
            return mask

        if self.kind == "confidence_bucket":
            if confidences is None:
                raise FeedbackError(
                    "confidences must be provided to evaluate a confidence_bucket detector",
                    code="fb.invalid",
                )
            vals, _ = _to_real_array_allow_nonfinite(confidences, "confidences")
            if vals.ndim != 1:
                raise FeedbackError("confidences must be 1-D", code="fb.invalid")
            mask = np.isfinite(vals)
            if self.lower is not None:
                mask &= (vals >= self.lower) if self.lower_inclusive else (vals > self.lower)
            if self.upper is not None:
                mask &= (vals <= self.upper) if self.upper_inclusive else (vals < self.upper)
            return mask

        if self.kind == "target_class":
            if targets is None:
                raise FeedbackError(
                    "targets must be provided to evaluate a target_class detector",
                    code="fb.invalid",
                )
            vals, _ = _to_real_array_allow_nonfinite(targets, "targets")
            if vals.ndim != 1:
                raise FeedbackError(
                    "targets must be 1-D for target_class detector", code="fb.invalid"
                )
            assert isinstance(self.category_value, int)
            cls_mask: NDArray[np.bool_] = np.isfinite(vals) & (vals == float(self.category_value))
            return cls_mask

        # group_label
        if group_labels is None:
            raise FeedbackError(
                "group_labels must be provided to evaluate a group_label detector",
                code="fb.invalid",
            )
        if isinstance(group_labels, str | bytes) or not isinstance(group_labels, Sequence):
            raise FeedbackError(
                "group_labels must be a sequence (not str/bytes), "
                f"got {type(group_labels).__name__}",
                code="fb.invalid",
            )
        return np.array(
            [
                not isinstance(g, bool | np.bool_)
                and (g.item() if isinstance(g, np.generic) else g) == self.category_value
                for g in group_labels
            ],
            dtype=np.bool_,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "category_value": self.category_value,
            "detector_id": self.detector_id,
            "feature_index": self.feature_index,
            "field_name": self.field_name,
            "kind": self.kind,
            "lower": self.lower,
            "lower_inclusive": self.lower_inclusive,
            "predicate_expr": self.predicate_expr,
            "upper": self.upper,
            "upper_inclusive": self.upper_inclusive,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FailureDetector:
        if not isinstance(data, Mapping):
            raise FeedbackError(
                f"FailureDetector JSON must be a mapping, got {type(data).__name__}",
                code="fb.invalid",
            )
        expected = {
            "category_value",
            "detector_id",
            "feature_index",
            "field_name",
            "kind",
            "lower",
            "lower_inclusive",
            "predicate_expr",
            "upper",
            "upper_inclusive",
        }
        if set(data.keys()) != expected:
            raise FeedbackError("FailureDetector JSON has invalid keys", code="fb.invalid")
        return cls(
            detector_id=data["detector_id"],
            kind=data["kind"],
            field_name=data["field_name"],
            feature_index=data["feature_index"],
            lower=data["lower"],
            upper=data["upper"],
            lower_inclusive=data["lower_inclusive"],
            upper_inclusive=data["upper_inclusive"],
            category_value=data["category_value"],
            predicate_expr=data["predicate_expr"],
        )


@dataclass(frozen=True)
class FailureSlice:
    """Discovered high-error evaluation slice with exact coverage, lift, and repair levers."""

    slice_id: str
    detector: FailureDetector
    slice_size: int
    n_total: int
    coverage: float
    slice_error_rate: float
    overall_error_rate: float
    error_lift: float
    excess_error: float
    prescribed_levers: tuple[str, ...]
    rationale: str

    def to_json(self) -> dict[str, Any]:
        return {
            "coverage": self.coverage,
            "detector": self.detector.to_json(),
            "error_lift": self.error_lift,
            "excess_error": self.excess_error,
            "n_total": self.n_total,
            "overall_error_rate": self.overall_error_rate,
            "prescribed_levers": list(self.prescribed_levers),
            "rationale": self.rationale,
            "slice_error_rate": self.slice_error_rate,
            "slice_id": self.slice_id,
            "slice_size": self.slice_size,
        }


@dataclass(frozen=True)
class FailureAnalysisReport:
    """Complete AutoFA diagnosis combining preflight screen, taxonomy, slices, and repair levers."""

    task_type: TaskKind
    primary_mode: FailureMode
    detected_modes: tuple[FailureMode, ...]
    cheating_screen: CheatingScreenReport
    overall_error_rate: float
    overall_mse: float | None
    ece: float | None
    overconfidence_gap: float | None
    evidence: tuple[str, ...]
    slices: tuple[FailureSlice, ...]
    prescribed_levers: tuple[str, ...]
    n_samples: int
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "cheating_screen": self.cheating_screen.to_json(),
            "detected_modes": [m.value for m in self.detected_modes],
            "ece": self.ece,
            "evidence": list(self.evidence),
            "n_samples": self.n_samples,
            "overall_error_rate": self.overall_error_rate,
            "overall_mse": self.overall_mse,
            "overconfidence_gap": self.overconfidence_gap,
            "prescribed_levers": list(self.prescribed_levers),
            "primary_mode": self.primary_mode.value,
            "report_digest": self.report_digest,
            "slices": [s.to_json() for s in self.slices],
            "task_type": self.task_type,
        }


# --------------------------------------------------- 3. Automated Failure Analysis Engine


def _compute_ece(
    conf: NDArray[np.float64], correct: NDArray[np.float64], n_bins: int = 10
) -> float:
    """Exact 10-bin Expected Calibration Error over finite ``(conf, correct)`` samples."""
    n = int(conf.size)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_terms: list[float] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (conf >= lo) & (conf <= hi) if b == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc_b = float(np.mean(correct[mask]))
        conf_b = float(np.mean(conf[mask]))
        ece_terms.append((float(cnt) / float(n)) * abs(acc_b - conf_b))
    return _canon_zero(float(math.fsum(ece_terms)))


def _detect_label_contradictions(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    task_type: TaskKind,
) -> tuple[int, float]:
    """Detect identical finite feature vectors mapped to conflicting targets."""
    n = int(features.shape[0])
    row_ok = np.all(np.isfinite(features), axis=1)
    if targets.ndim == 1:
        row_ok &= np.isfinite(targets)
    else:
        row_ok &= np.all(np.isfinite(targets), axis=1)
    if int(np.sum(row_ok)) < 2:
        return 0, 0.0

    buckets: dict[bytes, list[int]] = {}
    for i in np.flatnonzero(row_ok).tolist():
        # Canonical exact IEEE-754 float64 bytes after normalizing -0.0 to +0.0
        row_clean = np.where(features[i] == 0.0, 0.0, features[i])
        key = row_clean.tobytes()
        buckets.setdefault(key, []).append(i)

    contradicted_samples = 0
    t_ok = targets[row_ok]
    t_abs_max = float(np.max(np.abs(t_ok))) if t_ok.size > 0 else 0.0
    if t_abs_max > 0.0:
        with np.errstate(under="ignore"):
            t_u = t_ok / t_abs_max
        t_std_u = float(np.std(t_u))
    else:
        t_std_u = 0.0
    reg_span_thresh_u = max(0.25 * t_std_u, 1e-12)

    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        sub = targets[idxs]
        if task_type == "classification":
            if np.unique(sub).size >= 2:
                contradicted_samples += len(idxs)
        elif t_abs_max > 0.0:
            with np.errstate(under="ignore"):
                sub_u = sub / t_abs_max
            span_u = float(np.max(sub_u) - np.min(sub_u))
            if span_u > reg_span_thresh_u:
                contradicted_samples += len(idxs)
    return contradicted_samples, _canon_zero(float(contradicted_samples) / float(n))


def _dedup_preserve_order(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def analyze_failures(
    predictions: Any,
    targets: Any,
    *,
    features: Any = None,
    feature_names: Sequence[str] | None = None,
    confidences: Any = None,
    group_labels: Sequence[str | int] | None = None,
    harness_errors: Sequence[str] = (),
    top_k_slices: int = 5,
    min_slice_size: int = 5,
    sample_ids: Sequence[Any] | None = None,
) -> FailureAnalysisReport:
    """Run preflight anti-cheating screening, top-down failure-mode taxonomy, and bottom-up
    failure-slice discovery synthesizing deterministic :class:`FailureDetector` predicates.

    Returns a canonical-JSON-serializable :class:`FailureAnalysisReport` with cited evidence,
    discovered high-lift failure slices, and concrete ``prescribed_levers`` ready to feed into
    epoch briefs and repair procedure libraries.
    """
    top_k = _check_pos_int(top_k_slices, "top_k_slices")
    min_sz = _check_pos_int(min_slice_size, "min_slice_size")

    if isinstance(harness_errors, str | bytes) or not isinstance(harness_errors, Sequence):
        raise FeedbackError("harness_errors must be a sequence of strings", code="fb.invalid")
    harness_err_tuple = tuple(str(e) for e in harness_errors if str(e).strip())

    # 1. Preflight anti-cheating & integrity screen
    screen = preflight_cheating_screen(
        predictions, targets, features=features, sample_ids=sample_ids
    )
    preds, preds_was_int = _to_real_array_allow_nonfinite(predictions, "predictions")
    targs, targs_was_int = _to_real_array_allow_nonfinite(targets, "targets")
    n = int(preds.shape[0])

    feat_2d: NDArray[np.float64] | None = None
    f_names: tuple[str, ...] = ()
    if features is not None:
        feat_2d = _to_features_2d(features, n)
        d_feat = int(feat_2d.shape[1])
        if feature_names is not None:
            if isinstance(feature_names, str | bytes) or not isinstance(feature_names, Sequence):
                raise FeedbackError(
                    "feature_names must be a sequence of strings", code="fb.invalid"
                )
            if len(feature_names) != d_feat:
                raise FeedbackError(
                    f"feature_names length ({len(feature_names)}) must match "
                    f"features cols ({d_feat})",
                    code="fb.invalid",
                )
            f_names = tuple(str(nm) for nm in feature_names)
        else:
            f_names = tuple(f"feature_{j}" for j in range(d_feat))

    conf_arr: NDArray[np.float64] | None = None
    if confidences is not None:
        conf_arr, _ = _to_real_array_allow_nonfinite(confidences, "confidences")
        if conf_arr.ndim != 1 or int(conf_arr.shape[0]) != n:
            raise FeedbackError(
                f"confidences must be 1-D of length {n}, got shape {conf_arr.shape}",
                code="fb.invalid",
            )

    groups_tuple: tuple[str | int, ...] | None = None
    if group_labels is not None:
        if isinstance(group_labels, str | bytes) or not isinstance(group_labels, Sequence):
            raise FeedbackError(f"group_labels must be a sequence of length {n}", code="fb.invalid")
        if len(group_labels) != n:
            raise FeedbackError(
                f"group_labels length ({len(group_labels)}) must match predictions ({n})",
                code="fb.invalid",
            )
        norm_g: list[str | int] = []
        for idx, gv in enumerate(group_labels):
            if isinstance(gv, bool | np.bool_):
                raise FeedbackError(
                    f"group_labels[{idx}] must be str or int, not bool", code="fb.invalid"
                )
            if isinstance(gv, np.integer):
                norm_g.append(int(gv))
            elif isinstance(gv, str | int):
                norm_g.append(gv)
            else:
                raise FeedbackError(
                    f"group_labels[{idx}] must be str or int, got {type(gv).__name__}",
                    code="fb.invalid",
                )
        groups_tuple = tuple(norm_g)

    # 2. Infer task type and compute per-sample error vector
    is_cls = False
    if preds.ndim == 2 and int(preds.shape[1]) >= 2 and targs.ndim == 1:
        is_cls = True
    elif preds.ndim == 1 and targs.ndim == 1:
        fin_p = preds[np.isfinite(preds)]
        fin_t = targs[np.isfinite(targs)]
        both_integer_vals = (
            fin_p.size > 0
            and fin_t.size > 0
            and bool(np.all(np.floor(fin_p) == fin_p))
            and bool(np.all(np.floor(fin_t) == fin_t))
        )
        if (preds_was_int and targs_was_int) or (
            conf_arr is not None and both_integer_vals and np.unique(fin_t).size <= 100
        ):
            is_cls = True

    task_type: TaskKind = "classification" if is_cls else "regression"

    per_sample_error = np.zeros(n, dtype=np.float64)
    valid_sample = np.ones(n, dtype=np.bool_)
    overall_mse: float | None = None
    ece_val: float | None = None
    overconf_gap: float | None = None
    reg_d_scale = 1.0
    overall_err_s = 0.0

    if task_type == "classification":
        if preds.ndim == 2:
            row_fin = np.all(np.isfinite(preds), axis=1) & np.isfinite(targs)
            valid_sample = row_fin
            pred_labels = np.zeros(n, dtype=np.int64)
            if bool(np.any(row_fin)):
                fin_rows = preds[row_fin]
                pred_labels[row_fin] = np.argmax(fin_rows, axis=1)
                if conf_arr is None:
                    probs = fin_rows if _is_prob_matrix(fin_rows) else _softmax_rows(fin_rows)
                    conf_derived = np.full(n, math.nan, dtype=np.float64)
                    conf_derived[row_fin] = np.max(probs, axis=1)
                    conf_arr = conf_derived
            per_sample_error[row_fin] = (pred_labels[row_fin] != targs[row_fin]).astype(np.float64)
            per_sample_error[~row_fin] = 1.0
        else:
            row_fin = np.isfinite(preds) & np.isfinite(targs)
            valid_sample = row_fin
            per_sample_error[row_fin] = (preds[row_fin] != targs[row_fin]).astype(np.float64)
            per_sample_error[~row_fin] = 1.0

        overall_err = _canon_zero(float(np.mean(per_sample_error)))
        overall_err_s = overall_err
        if conf_arr is not None:
            c_ok = valid_sample & np.isfinite(conf_arr) & (conf_arr >= 0.0) & (conf_arr <= 1.0)
            if bool(np.any(c_ok)):
                correct_v = 1.0 - per_sample_error[c_ok]
                conf_v = conf_arr[c_ok]
                ece_val = _compute_ece(conf_v, correct_v)
                overconf_gap = _canon_zero(float(np.mean(conf_v) - np.mean(correct_v)))
    else:
        p2 = preds[:, None] if preds.ndim == 1 else preds
        t2 = targs[:, None] if targs.ndim == 1 else targs
        if p2.shape != t2.shape:
            raise FeedbackError(
                f"regression predictions shape {preds.shape} must match "
                f"targets shape {targs.shape}",
                code="fb.invalid",
            )
        row_fin = np.all(np.isfinite(p2), axis=1) & np.all(np.isfinite(t2), axis=1)
        valid_sample = row_fin
        if bool(np.any(row_fin)):
            p_ok = p2[row_fin]
            t_ok = t2[row_fin]
            reg_d_scale = max(float(np.max(np.abs(p_ok))), float(np.max(np.abs(t_ok))))
            if reg_d_scale == 0.0:
                per_sample_error[row_fin] = 0.0
                overall_err_s = 0.0
                overall_mse = 0.0
            else:
                with np.errstate(under="ignore"):
                    diff_s = (p_ok / reg_d_scale) - (t_ok / reg_d_scale)
                # Store scale-normalized per-sample squared errors so extreme scales (3e153)
                # never overflow during slice aggregation or ratio computation.
                per_sample_error[row_fin] = np.mean(diff_s * diff_s, axis=1)
                overall_err_s = _canon_zero(float(np.mean(per_sample_error[row_fin])))
                overall_mse = _scale_sq_float(overall_err_s, reg_d_scale)
                if not math.isfinite(overall_mse):
                    raise FeedbackError(
                        "analyze_failures regression MSE overflowed float64",
                        code="fb.overflow",
                    )
        else:
            overall_mse = 0.0
            overall_err_s = 0.0
        overall_err = overall_mse

    # 3. Bottom-up failure-slice discovery across quantiles, confidence buckets, classes, groups
    candidate_slices: list[tuple[tuple[float, float, int, str], bytes, FailureSlice]] = []

    def _add_candidate(
        mask: NDArray[np.bool_],
        detector: FailureDetector,
        levers: Sequence[str],
        rationale: str,
    ) -> None:
        m_valid = mask & valid_sample
        sz = int(np.sum(m_valid))
        if sz < min_sz or sz >= int(np.sum(valid_sample)):
            return
        cov = _canon_zero(float(sz) / float(n))
        s_err_s = _canon_zero(float(np.mean(per_sample_error[m_valid])))
        if s_err_s <= 0.0 or overall_err_s <= 0.0:
            return
        lift = _canon_zero(s_err_s / overall_err_s)
        if lift <= 1.0 + 1e-9:
            return
        if task_type == "regression":
            s_err = _scale_sq_float(s_err_s, reg_d_scale)
            excess = _scale_sq_float(max(0.0, s_err_s - overall_err_s), reg_d_scale)
        else:
            s_err = s_err_s
            excess = _canon_zero(s_err - overall_err)
        if not (math.isfinite(s_err) and math.isfinite(lift) and math.isfinite(excess)):
            raise FeedbackError(
                "analyze_failures slice metric overflowed float64",
                code="fb.overflow",
            )
        sl = FailureSlice(
            slice_id=f"slice:{detector.detector_id}",
            detector=detector,
            slice_size=sz,
            n_total=n,
            coverage=cov,
            slice_error_rate=s_err,
            overall_error_rate=overall_err,
            error_lift=lift,
            excess_error=excess,
            prescribed_levers=_dedup_preserve_order(levers),
            rationale=rationale,
        )
        # Rank by lift weighted by sqrt(coverage) so sharp, meaningful slices surface first
        rank_key = (-(lift * math.sqrt(cov)), -(s_err_s - overall_err_s), -sz, detector.detector_id)
        candidate_slices.append((rank_key, m_valid.tobytes(), sl))

    # 3a. Feature quantile slices
    if feat_2d is not None and overall_err_s > 0.0:
        feat_levers = (
            ("add_gated_specialist", "rlda_fit")
            if task_type == "classification"
            else ("solve_residual_block", "add_gated_specialist")
        )
        for j in range(int(feat_2d.shape[1])):
            col = feat_2d[:, j]
            fin_col = col[valid_sample & np.isfinite(col)]
            if fin_col.size < 2 * min_sz:
                continue
            q_edges = np.unique(np.quantile(fin_col, [0.0, 0.25, 0.5, 0.75, 1.0]))
            if q_edges.size < 2:
                continue
            fname = f_names[j]
            # Evaluate contiguous quantile bins plus lower/upper tail predicates
            intervals: list[tuple[float | None, float | None, bool, bool, str]] = []
            for bi in range(int(q_edges.size) - 1):
                lo_v = _canon_zero(float(q_edges[bi]))
                hi_v = _canon_zero(float(q_edges[bi + 1]))
                hi_inc = bi == int(q_edges.size) - 2
                intervals.append((lo_v, hi_v, True, hi_inc, f"q{bi}"))
            if q_edges.size >= 3:
                q_lo = _canon_zero(float(q_edges[1]))
                q_hi = _canon_zero(float(q_edges[-2]))
                intervals.append((None, q_lo, True, True, "low_tail"))
                intervals.append((q_hi, None, True, True, "high_tail"))

            for lo_opt, hi_opt, lo_inc, hi_inc, tag in intervals:
                mask = np.isfinite(col)
                if lo_opt is not None:
                    mask &= (col >= lo_opt) if lo_inc else (col > lo_opt)
                if hi_opt is not None:
                    mask &= (col <= hi_opt) if hi_inc else (col < hi_opt)
                if lo_opt is not None and hi_opt is not None:
                    rb = "]" if hi_inc else ")"
                    expr = f"{fname} in [{lo_opt:.6g}, {hi_opt:.6g}{rb}"
                elif lo_opt is not None:
                    expr = f"{fname} >= {lo_opt:.6g}"
                else:
                    assert hi_opt is not None
                    expr = f"{fname} <= {hi_opt:.6g}"
                det = FailureDetector(
                    detector_id=f"feat_{j}_{tag}",
                    kind="feature_range",
                    field_name=fname,
                    feature_index=j,
                    lower=lo_opt,
                    upper=hi_opt,
                    lower_inclusive=lo_inc,
                    upper_inclusive=hi_inc,
                    predicate_expr=expr,
                )
                _add_candidate(
                    mask,
                    det,
                    feat_levers,
                    f"Elevated error concentrated on feature slice {expr}",
                )

    # 3b. Confidence bucket slices
    if conf_arr is not None and overall_err_s > 0.0:
        buckets_cfg: tuple[tuple[float, float, bool, str], ...] = (
            (0.0, 0.5, False, "low_conf"),
            (0.5, 0.75, False, "mid_conf"),
            (0.75, 0.9, False, "high_conf"),
            (0.9, 1.0, True, "very_high_conf"),
        )
        for lo_c, hi_c, hi_inc, tag in buckets_cfg:
            mask = np.isfinite(conf_arr) & (conf_arr >= lo_c)
            mask &= (conf_arr <= hi_c) if hi_inc else (conf_arr < hi_c)
            rb = "]" if hi_inc else ")"
            expr = f"confidence in [{lo_c:g}, {hi_c:g}{rb}"
            c_levers = (
                ("fit_temperature_oof", "add_gated_specialist")
                if lo_c >= 0.75
                else ("add_gated_specialist", "rlda_fit")
            )
            det = FailureDetector(
                detector_id=f"conf_{tag}",
                kind="confidence_bucket",
                field_name="confidence",
                lower=lo_c,
                upper=hi_c,
                lower_inclusive=True,
                upper_inclusive=hi_inc,
                predicate_expr=expr,
            )
            _add_candidate(
                mask,
                det,
                c_levers,
                f"Concentrated errors in confidence bucket {expr}",
            )

    # 3c. Target class slices (classification)
    if task_type == "classification" and overall_err_s > 0.0:
        fin_t = targs[valid_sample]
        for cls_val in np.unique(fin_t).tolist():
            cls_int = int(cls_val)
            mask = np.isfinite(targs) & (targs == float(cls_int))
            expr = f"target == {cls_int}"
            det = FailureDetector(
                detector_id=f"target_cls_{cls_int}",
                kind="target_class",
                field_name="target",
                category_value=cls_int,
                predicate_expr=expr,
            )
            _add_candidate(
                mask,
                det,
                ("rlda_fit", "add_gated_specialist"),
                f"Elevated misclassification rate on target class {cls_int}",
            )

    # 3d. Group label slices
    if groups_tuple is not None and overall_err_s > 0.0:
        unique_groups = sorted(set(groups_tuple), key=lambda v: (type(v).__name__, str(v)))
        g_levers = (
            ("add_gated_specialist", "rlda_fit")
            if task_type == "classification"
            else ("add_gated_specialist", "solve_residual_block")
        )
        for g_val in unique_groups:
            mask = np.array([x == g_val for x in groups_tuple], dtype=np.bool_)
            expr = f"group == {g_val!r}"
            det = FailureDetector(
                detector_id=f"group_{g_val}",
                kind="group_label",
                field_name="group",
                category_value=g_val,
                predicate_expr=expr,
            )
            _add_candidate(
                mask,
                det,
                g_levers,
                f"Group-localized failure concentration on {expr}",
            )

    # Sort and deduplicate slices per detector kind by exact sample mask (preserving
    # complementary cross-axis explanations such as target_class + confidence_bucket)
    candidate_slices.sort(key=lambda item: item[0])
    seen_masks: set[tuple[str, bytes]] = set()
    discovered_slices: list[FailureSlice] = []
    for _, mask_key, sl in candidate_slices:
        dedup_key = (sl.detector.kind, mask_key)
        if dedup_key in seen_masks:
            continue
        seen_masks.add(dedup_key)
        discovered_slices.append(sl)
        if len(discovered_slices) >= top_k:
            break

    # 4. Top-down taxonomy classification with cited evidence
    evidence: list[str] = list(screen.evidence)
    modes: list[FailureMode] = []
    levers: list[str] = []

    # 4a. Solver or harness fault
    is_harness_fault = (
        len(harness_err_tuple) > 0
        or screen.has_non_finite_outputs
        or screen.has_constant_predictions
    )
    if is_harness_fault:
        modes.append(FailureMode.SOLVER_OR_HARNESS_FAULT)
        for err_msg in harness_err_tuple:
            evidence.append(f"harness_error: {err_msg}")
        levers.extend(["fix_harness_or_solver_numerics", "check_precision_and_ulp_stability"])

    # 4b. Data or label fault
    contradict_n = 0
    contradict_frac = 0.0
    if feat_2d is not None:
        contradict_n, contradict_frac = _detect_label_contradictions(feat_2d, targs, task_type)
    is_data_fault = (
        len(screen.leaked_feature_indices) > 0
        or "non_finite_targets" in screen.flags
        or "non_finite_features" in screen.flags
        or screen.duplicate_id_count > 0
        or contradict_frac >= 0.05
    )
    if is_data_fault:
        modes.append(FailureMode.DATA_OR_LABEL_FAULT)
        if contradict_n > 0:
            evidence.append(
                f"detected {contradict_n} samples ({contradict_frac:.1%}) with identical features "
                "but conflicting targets"
            )
        levers.extend(["audit_data_and_label_integrity", "deduplicate_and_remove_leakage"])

    # 4c. Calibration fault
    is_cal_fault = False
    if (
        ece_val is not None
        and overconf_gap is not None
        and (ece_val >= 0.08 or (overconf_gap >= 0.08 and overall_err > 0.01))
    ):
        is_cal_fault = True
        evidence.append(
            f"calibration fault: ECE={ece_val:.4f}, overconfidence_gap={overconf_gap:+.4f}"
        )

    # 4d. Separate noise-floor fault vs structured model fault
    max_slice_lift = max((s.error_lift for s in discovered_slices), default=1.0)
    has_structured_slice = max_slice_lift >= 1.4

    # Measure scale-invariant normalized regression error / R^2 when regression
    reg_nmse: float | None = None
    if task_type == "regression" and overall_mse is not None and bool(np.any(valid_sample)):
        if reg_d_scale == 0.0:
            reg_nmse = 0.0
        else:
            t_valid = targs[valid_sample]
            with np.errstate(under="ignore"):
                t_u = t_valid / reg_d_scale
            t_var_s = float(np.var(t_u))
            t_max_s = float(np.max(np.abs(t_u)))
            t_var_tol = 1e-24 * max(t_max_s * t_max_s, 1e-300)
            reg_nmse = (
                (overall_err_s / t_var_s)
                if t_var_s > t_var_tol
                else (0.0 if overall_err_s <= t_var_tol else 1.0)
            )

    has_meaningful_error = (
        overall_err > 0.02
        if task_type == "classification"
        else (overall_err_s > 1e-12 and (reg_nmse is None or reg_nmse > 0.01))
    )

    is_noise_floor = False
    if has_meaningful_error and not is_harness_fault and not is_data_fault:
        low_feature_signal = (
            feat_2d is not None
            and screen.max_feature_target_abs_corr is not None
            and screen.max_feature_target_abs_corr < 0.15
        )
        high_uniform_error = (task_type == "classification" and overall_err >= 0.25) or (
            task_type == "regression" and reg_nmse is not None and reg_nmse >= 0.85
        )
        if not has_structured_slice and (low_feature_signal or high_uniform_error):
            is_noise_floor = True
            corr_txt = (
                f", max|corr(X,y)|={screen.max_feature_target_abs_corr:.4f}"
                if screen.max_feature_target_abs_corr is not None
                else ""
            )
            evidence.append(
                f"noise-floor regime: uniform error={overall_err:.4g} with max slice lift "
                f"{max_slice_lift:.2f}x < 1.4x{corr_txt}"
            )

    # Determine primary vs secondary ordering between calibration, noise-floor, and model fault
    if is_cal_fault and not is_harness_fault and not is_data_fault:
        # Calibration is primary when predictive accuracy is already decent or errors are not
        # strongly slice-localized; otherwise model_fault is primary and calibration secondary.
        cal_primary = not has_structured_slice and (
            overall_err < 0.25 or (ece_val is not None and ece_val >= 0.10)
        )
        if cal_primary:
            modes.append(FailureMode.CALIBRATION_FAULT)
            levers.append("fit_temperature_oof")

    if is_noise_floor:
        modes.append(FailureMode.NOISE_FLOOR_FAULT)
        levers.extend(["denoise_or_increase_snr", "construct_whitened_patch_filters"])
    elif has_meaningful_error and (
        has_structured_slice or (not is_harness_fault and not is_data_fault and not is_cal_fault)
    ):
        modes.append(FailureMode.MODEL_FAULT)
        if discovered_slices:
            top_s = discovered_slices[0]
            evidence.append(
                f"structured model fault: slice {top_s.detector.predicate_expr!r} has "
                f"error={top_s.slice_error_rate:.4g} ({top_s.error_lift:.2f}x lift, "
                f"coverage={top_s.coverage:.1%})"
            )
        else:
            evidence.append(f"model fault: overall {task_type} error={overall_err:.4g}")
        if task_type == "classification":
            levers.extend(["add_gated_specialist", "rlda_fit", "multinomial_irls_fit"])
        else:
            levers.extend(["solve_residual_block", "add_gated_specialist"])

    if is_cal_fault and FailureMode.CALIBRATION_FAULT not in modes:
        modes.append(FailureMode.CALIBRATION_FAULT)
        levers.append("fit_temperature_oof")

    # Add top slice levers so prescribed_levers reflects discovered slices directly
    for sl in discovered_slices[:2]:
        levers.extend(sl.prescribed_levers)

    prescribed: tuple[str, ...]
    if not modes:
        modes.append(FailureMode.CLEAN)
        evidence.append(
            f"clean evaluation: {task_type} error={overall_err:.4g}, preflight screen passed"
        )
        prescribed = ()
    else:
        prescribed = _dedup_preserve_order(levers)

    primary_mode = modes[0]
    detected_tuple = tuple(modes)
    slices_tuple = tuple(discovered_slices)
    evidence_tuple = tuple(evidence)

    digest_payload = {
        "cheating_screen": screen.to_json(),
        "detected_modes": [m.value for m in detected_tuple],
        "ece": ece_val,
        "n_samples": n,
        "overall_error_rate": overall_err,
        "overall_mse": overall_mse,
        "overconfidence_gap": overconf_gap,
        "prescribed_levers": list(prescribed),
        "primary_mode": primary_mode.value,
        "slices": [s.to_json() for s in slices_tuple],
        "task_type": task_type,
    }
    rep_digest = canonical_digest(digest_payload)

    return FailureAnalysisReport(
        task_type=task_type,
        primary_mode=primary_mode,
        detected_modes=detected_tuple,
        cheating_screen=screen,
        overall_error_rate=overall_err,
        overall_mse=overall_mse,
        ece=ece_val,
        overconfidence_gap=overconf_gap,
        evidence=evidence_tuple,
        slices=slices_tuple,
        prescribed_levers=prescribed,
        n_samples=n,
        report_digest=rep_digest,
    )
