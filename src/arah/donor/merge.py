"""Multi-parent model merges (Krogh-Vedelsby ambiguity identity + float64 single-cast weight
averaging), end-to-end parameter accounting, and isolated subprocess zero-dependency standalone
certification (INH.7 + Standalone Gate).

Reuses :func:`arah.claim.two_layer.verify_weight_gap`, :mod:`arah._canonical`, and
:mod:`arah.tensor_id` with zero eager ``arah.store`` or ``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import secrets
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch

from arah._canonical import canonical_digest
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.errors import ClaimError, DonorError, RecipeError
from arah.tensor_id import dtype_name

__all__ = [
    "BezierSimplexManifold",
    "CorrelatedFusionResult",
    "GatedSpecialistResult",
    "KroghVedelsbyResult",
    "ManifoldEnsembleResult",
    "MergeRecipeResult",
    "ParameterAccounting",
    "StandaloneCertResult",
    "TaskVectorMergeAudit",
    "audit_task_vector_merge",
    "certify_standalone_subprocess",
    "evaluate_manifold_ensemble",
    "fit_bezier_simplex",
    "krogh_vedelsby_check",
    "merge_parent_weights",
    "optimal_correlated_fusion",
    "reweight_subset_mass",
    "sample_manifold_weights",
]

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_PKG_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_MERGE_FLOAT_DTYPES = frozenset({torch.float64, torch.float32, torch.float16, torch.bfloat16})
_POW2_THRESHOLD = math.ldexp(1.0, 480)
_POW2_LOWER_THRESHOLD = math.ldexp(1.0, -480)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(value: object, name: str, *, code: str = "donor.merge_invalid") -> str:
    if type(value) is not str or not value.strip():
        raise DonorError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DonorError(f"{name} must be valid UTF-8 (no lone surrogates)", code=code) from exc
    return value


def _req_hex64(value: object, name: str, *, code: str = "donor.merge_invalid") -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise DonorError(
            f"{name} must be 64 lowercase hex characters, got {value!r}",
            code=code,
        )
    return value


def _req_finite_float(value: object, name: str, *, code: str = "donor.merge_invalid") -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise DonorError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DonorError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise DonorError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _req_nonneg_float(value: object, name: str, *, code: str = "donor.merge_invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x < 0.0:
        raise DonorError(f"{name} must be >= 0, got {x!r}", code=code)
    return x


def _req_pos_float(value: object, name: str, *, code: str = "donor.merge_invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x <= 0.0:
        raise DonorError(f"{name} must be > 0, got {x!r}", code=code)
    return x


def _req_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    code: str = "donor.merge_invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise DonorError(f"{name} must be an int (not bool), got {type(value).__name__}", code=code)
    n = int(value)
    if min_value is not None and n < min_value:
        raise DonorError(f"{name} must be >= {min_value}, got {n}", code=code)
    return n


def _float_seq_1d(values: object, name: str, *, code: str = "donor.merge_invalid") -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise DonorError(
            f"{name} must be a non-empty 1-D sequence of finite numbers, "
            f"got {type(values).__name__}",
            code=code,
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise DonorError(
            f"{name} must be 1-D, got {values.ndim}-D array with shape {values.shape}",
            code=code,
        )
    out = [_req_finite_float(v, f"{name}[{i}]", code=code) for i, v in enumerate(values)]
    if not out:
        raise DonorError(f"{name} must be non-empty", code=code)
    return out


def _safe_fsum(values: Iterable[float], label: str, *, code: str = "donor.merge_invalid") -> float:
    try:
        out = math.fsum(values)
    except OverflowError as exc:
        raise DonorError(f"{label} overflowed float64", code=code) from exc
    if not math.isfinite(out):
        raise DonorError(f"{label} overflowed float64", code=code)
    return out


def _req_finite_output(value: float, label: str, *, code: str = "donor.merge_overflow") -> float:
    if not math.isfinite(value):
        raise DonorError(f"{label} overflowed float64", code=code)
    return _canonical_zero(value)


def _safe_norm(t: torch.Tensor, label: str) -> float:
    """Overflow-safe L2 / Frobenius norm of a float64 tensor without intermediate squaring."""
    if t.numel() == 0:
        return 0.0
    max_abs = float(t.abs().max().item())
    if not math.isfinite(max_abs):
        raise DonorError(f"{label} overflowed float64", code="donor.merge_overflow")
    if max_abs == 0.0:
        return 0.0
    scaled = t / max_abs
    sq_sum = float(torch.sum(scaled * scaled).item())
    if not math.isfinite(sq_sum):
        raise DonorError(f"{label} overflowed float64", code="donor.merge_overflow")
    norm = max_abs * math.sqrt(max(0.0, sq_sum))
    return _req_finite_output(norm, label)


def _safe_norm_multi(tensors: Iterable[torch.Tensor], label: str) -> float:
    """Overflow-safe combined Frobenius norm ``sqrt(sum ||t_i||_F^2)`` across tensors."""
    norms = [_safe_norm(t, label) for t in tensors]
    if not norms:
        return 0.0
    m = max(norms)
    if m == 0.0:
        return 0.0
    scaled_sq = _safe_fsum(((x / m) ** 2 for x in norms), label, code="donor.merge_overflow")
    return _req_finite_output(m * math.sqrt(max(0.0, scaled_sq)), label)


def _mse(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    diffs: list[float] = []
    max_abs = 0.0
    for x, y in zip(a, b, strict=True):
        d = x - y
        if not math.isfinite(d):
            raise DonorError("prediction difference overflowed float64", code="donor.merge_invalid")
        diffs.append(d)
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
    if max_abs == 0.0:
        return 0.0
    if max_abs > _POW2_THRESHOLD or max_abs < _POW2_LOWER_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, exp - 1)
        s = _safe_fsum(((d / scale) ** 2 for d in diffs), "mean squared error") / n
        out = (s * scale) * scale
    else:
        out = _safe_fsum((d * d for d in diffs), "mean squared error") / n
    if not math.isfinite(out):
        raise DonorError("mean squared error overflowed float64", code="donor.merge_invalid")
    return _canonical_zero(out)


# --------------------------------------------------------- Section 1: Krogh-Vedelsby Identity


@dataclass(frozen=True)
class KroghVedelsbyResult:
    """Exact Krogh-Vedelsby ambiguity decomposition ``E_ens = sum w_i E_i - sum w_i A_i``."""

    n_parents: int
    n_samples: int
    weights: tuple[float, ...]
    parent_errors: tuple[float, ...]
    parent_ambiguities: tuple[float, ...]
    weighted_parent_error: float
    ensemble_ambiguity: float
    ensemble_error: float
    best_parent_error: float
    identity_residual: float
    identity_verified: bool
    can_beat_best_parent: bool
    improvement_over_best_parent: float

    def to_json(self) -> dict[str, Any]:
        return {
            "best_parent_error": self.best_parent_error,
            "can_beat_best_parent": self.can_beat_best_parent,
            "ensemble_ambiguity": self.ensemble_ambiguity,
            "ensemble_error": self.ensemble_error,
            "identity_residual": self.identity_residual,
            "identity_verified": self.identity_verified,
            "improvement_over_best_parent": self.improvement_over_best_parent,
            "n_parents": self.n_parents,
            "n_samples": self.n_samples,
            "parent_ambiguities": list(self.parent_ambiguities),
            "parent_errors": list(self.parent_errors),
            "weighted_parent_error": self.weighted_parent_error,
            "weights": list(self.weights),
        }


def krogh_vedelsby_check(
    parent_predictions: Sequence[Sequence[float]] | np.ndarray[Any, Any],
    targets: Sequence[float] | np.ndarray[Any, Any],
    weights: Sequence[float] | np.ndarray[Any, Any],
    *,
    tol: float = 1e-9,
) -> KroghVedelsbyResult:
    """Verify the exact Krogh-Vedelsby ensemble ambiguity identity before merging (INH.7).

    Computes:
    * ``E_i = E[(f_i - y)^2]`` (each parent's MSE),
    * ``f_bar = sum_i w_i f_i``,
    * ``A_i = E[(f_i - f_bar)^2]`` (each parent's ambiguity around the ensemble),
    * ``E_ens = E[(f_bar - y)^2]``,
    * verifies ``|E_ens - (sum w_i E_i - sum w_i A_i)| <= tol``, and
    * reports ``can_beat_best_parent = (E_ens < min_i E_i)``.
    """
    t_val = _req_nonneg_float(tol, "tol")
    ys = _float_seq_1d(targets, "targets")
    n = len(ys)

    if isinstance(parent_predictions, np.ndarray):
        if parent_predictions.ndim != 2 or parent_predictions.shape[0] == 0:
            raise DonorError(
                f"parent_predictions ndarray must be non-empty 2-D (M, N), "
                f"got shape {parent_predictions.shape}",
                code="donor.merge_invalid",
            )
        preds = [
            _float_seq_1d(parent_predictions[i], f"parent_predictions[{i}]")
            for i in range(parent_predictions.shape[0])
        ]
    elif isinstance(parent_predictions, str | bytes) or not isinstance(
        parent_predictions, Sequence
    ):
        raise DonorError(
            "parent_predictions must be a non-empty sequence of prediction sequences",
            code="donor.merge_invalid",
        )
    else:
        if len(parent_predictions) == 0:
            raise DonorError("parent_predictions must be non-empty", code="donor.merge_invalid")
        preds = [
            _float_seq_1d(row, f"parent_predictions[{i}]")
            for i, row in enumerate(parent_predictions)
        ]

    m = len(preds)
    for i, row in enumerate(preds):
        if len(row) != n:
            raise DonorError(
                f"parent_predictions[{i}] length ({len(row)}) must equal targets length ({n})",
                code="donor.merge_invalid",
            )

    ws = _float_seq_1d(weights, "weights", code="donor.merge_invalid_weights")
    if len(ws) != m:
        raise DonorError(
            f"weights length ({len(ws)}) must equal number of parents ({m})",
            code="donor.merge_invalid_weights",
        )
    if any(w < 0.0 for w in ws):
        raise DonorError("weights must be nonnegative", code="donor.merge_invalid_weights")
    w_sum = math.fsum(ws)
    if abs(w_sum - 1.0) > 1e-9:
        raise DonorError(
            f"convex weights must sum to 1.0 within 1e-9, got {w_sum!r}",
            code="donor.merge_invalid_weights",
        )

    f_bar: list[float] = []
    for j in range(n):
        val = _safe_fsum((ws[i] * preds[i][j] for i in range(m)), "ensemble prediction")
        f_bar.append(_canonical_zero(val))

    parent_errs = tuple(_mse(preds[i], ys) for i in range(m))
    parent_ambs = tuple(_mse(preds[i], f_bar) for i in range(m))
    e_ens = _mse(f_bar, ys)
    weighted_err = _canonical_zero(
        _safe_fsum((ws[i] * parent_errs[i] for i in range(m)), "weighted parent error")
    )
    ambiguity = _canonical_zero(
        _safe_fsum((ws[i] * parent_ambs[i] for i in range(m)), "ensemble ambiguity")
    )

    residual = _canonical_zero(abs(e_ens - (weighted_err - ambiguity)))
    if not math.isfinite(residual):
        raise DonorError("identity residual overflowed float64", code="donor.merge_invalid")
    scale = max(1.0, abs(weighted_err), abs(ambiguity))
    verified = residual <= t_val * scale
    best_parent = min(parent_errs)
    can_beat = e_ens < best_parent
    improvement = _canonical_zero(best_parent - e_ens)
    if not math.isfinite(improvement):
        raise DonorError(
            "improvement_over_best_parent overflowed float64", code="donor.merge_invalid"
        )

    return KroghVedelsbyResult(
        n_parents=m,
        n_samples=n,
        weights=tuple(ws),
        parent_errors=parent_errs,
        parent_ambiguities=parent_ambs,
        weighted_parent_error=weighted_err,
        ensemble_ambiguity=ambiguity,
        ensemble_error=e_ens,
        best_parent_error=best_parent,
        identity_residual=residual,
        identity_verified=verified,
        can_beat_best_parent=can_beat,
        improvement_over_best_parent=improvement,
    )


# --------------------------------------------------------- Section 2: Multi-Parent Weight Merge


@dataclass(frozen=True)
class MergeRecipeResult:
    """Result of linear float64 multi-parent weight merge with single final cast and exact gaps."""

    merged_state_dict: Mapping[str, torch.Tensor]
    parent_digests: tuple[str, ...]
    alignment_digests: tuple[str, ...] | None
    coefficients: tuple[float, ...]
    seed: int
    parent_weight_gaps: tuple[Mapping[str, WeightGapCertificate], ...]
    cast_weight_gaps: Mapping[str, WeightGapCertificate]
    alignment_claim_kind: Literal["exact"] = "exact"
    averaging_claim_kind: Literal["empirical"] = "empirical"
    extrapolation_variance_factor: float = 0.0
    has_negative_coefficients: bool = False
    two_parent_extrapolation_reference: float = 1.0
    variance_inflation_warning: str | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "alignment_claim_kind": self.alignment_claim_kind,
            "alignment_digests": (
                None if self.alignment_digests is None else list(self.alignment_digests)
            ),
            "averaging_claim_kind": self.averaging_claim_kind,
            "cast_weight_gaps": {k: v.to_json() for k, v in sorted(self.cast_weight_gaps.items())},
            "coefficients": list(self.coefficients),
            "merged_tensor_meta": {
                k: {"dtype": dtype_name(v.dtype), "shape": list(v.shape)}
                for k, v in sorted(self.merged_state_dict.items())
            },
            "parent_digests": list(self.parent_digests),
            "parent_weight_gaps": [
                {k: v.to_json() for k, v in sorted(gap_map.items())}
                for gap_map in self.parent_weight_gaps
            ],
            "seed": self.seed,
        }
        if self.has_negative_coefficients:
            out["extrapolation_variance_factor"] = self.extrapolation_variance_factor
            out["has_negative_coefficients"] = self.has_negative_coefficients
            out["two_parent_extrapolation_reference"] = self.two_parent_extrapolation_reference
            out["variance_inflation_warning"] = self.variance_inflation_warning
        return out

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def merge_parent_weights(
    parent_state_dicts: Sequence[Mapping[str, torch.Tensor]],
    coefficients: Sequence[float],
    *,
    parent_digests: Sequence[str],
    alignment_digests: Sequence[str] | None = None,
    seed: int = 0,
    target_dtype: torch.dtype | None = None,
) -> MergeRecipeResult:
    """Linearly merge aligned parent state dicts in ``float64`` with a single final cast (INH.7).

    Records parent digests, optional alignment digests, coefficients, seed, and exact dyadic
    :class:`~arah.claim.two_layer.WeightGapCertificate` values versus each parent and versus
    the uncast ``float64`` linear combination.
    """
    if (
        isinstance(parent_state_dicts, str | bytes)
        or not isinstance(parent_state_dicts, Sequence)
        or len(parent_state_dicts) == 0
    ):
        raise DonorError(
            "parent_state_dicts must be a non-empty sequence of state_dict mappings",
            code="donor.merge_invalid",
        )
    m = len(parent_state_dicts)
    for i, sd in enumerate(parent_state_dicts):
        if not isinstance(sd, Mapping) or len(sd) == 0:
            raise DonorError(
                f"parent_state_dicts[{i}] must be a non-empty mapping",
                code="donor.merge_invalid",
            )

    coeffs = _float_seq_1d(coefficients, "coefficients")
    if len(coeffs) != m:
        raise DonorError(
            f"coefficients length ({len(coeffs)}) must match parent_state_dicts length ({m})",
            code="donor.merge_invalid",
        )

    if isinstance(parent_digests, str | bytes) or not isinstance(parent_digests, Sequence):
        raise DonorError(
            "parent_digests must be a sequence of 64-hex digests",
            code="donor.merge_invalid",
        )
    if len(parent_digests) != m:
        raise DonorError(
            f"parent_digests length ({len(parent_digests)}) must match parent count ({m})",
            code="donor.merge_invalid",
        )
    checked_parent_digests = tuple(
        _req_hex64(d, f"parent_digests[{i}]") for i, d in enumerate(parent_digests)
    )

    checked_align_digests: tuple[str, ...] | None = None
    if alignment_digests is not None:
        if isinstance(alignment_digests, str | bytes) or not isinstance(
            alignment_digests, Sequence
        ):
            raise DonorError(
                "alignment_digests must be a sequence of 64-hex digests",
                code="donor.merge_invalid",
            )
        if len(alignment_digests) != m:
            raise DonorError(
                f"alignment_digests length ({len(alignment_digests)}) must match "
                f"parent count ({m})",
                code="donor.merge_invalid",
            )
        checked_align_digests = tuple(
            _req_hex64(d, f"alignment_digests[{i}]") for i, d in enumerate(alignment_digests)
        )

    sd_int = _req_int(seed, "seed")
    if target_dtype is not None:
        if target_dtype not in _MERGE_FLOAT_DTYPES:
            raise DonorError(
                f"target_dtype must be a supported real floating-point dtype, got {target_dtype!r}",
                code="donor.merge_invalid",
            )
        try:
            dtype_name(target_dtype)
        except RecipeError as exc:
            raise DonorError(str(exc), code="donor.merge_invalid") from exc

    # Verify identical key sets, shapes, and finite real float tensors across all parents
    ref_keys = set(parent_state_dicts[0].keys())
    for k in ref_keys:
        _req_nonempty_str(k, "state_dict key", code="donor.merge_invalid")
    for i in range(1, m):
        if set(parent_state_dicts[i].keys()) != ref_keys:
            raise DonorError(
                f"parent_state_dicts[{i}] keys do not match parent_state_dicts[0]",
                code="donor.merge_invalid",
            )

    sorted_keys = sorted(ref_keys)
    merged: dict[str, torch.Tensor] = {}
    parent_gaps_list: list[dict[str, WeightGapCertificate]] = [{} for _ in range(m)]
    cast_gaps: dict[str, WeightGapCertificate] = {}

    for key in sorted_keys:
        ref_t = parent_state_dicts[0][key]
        if not isinstance(ref_t, torch.Tensor) or ref_t.dtype not in _MERGE_FLOAT_DTYPES:
            raise DonorError(
                f"parent_state_dicts[0][{key!r}] must be a real floating-point torch.Tensor",
                code="donor.merge_invalid",
            )
        ref_shape = tuple(ref_t.shape)
        out_dtype = target_dtype if target_dtype is not None else ref_t.dtype

        acc = torch.zeros(ref_shape, dtype=torch.float64)
        detached_parents: list[torch.Tensor] = []
        for i, (sd, c) in enumerate(zip(parent_state_dicts, coeffs, strict=True)):
            t = sd[key]
            if not isinstance(t, torch.Tensor) or t.dtype not in _MERGE_FLOAT_DTYPES:
                raise DonorError(
                    f"parent_state_dicts[{i}][{key!r}] must be a real floating-point torch.Tensor",
                    code="donor.merge_invalid",
                )
            if tuple(t.shape) != ref_shape:
                raise DonorError(
                    f"shape mismatch for {key!r}: parent 0 has {ref_shape}, "
                    f"parent {i} has {tuple(t.shape)}",
                    code="donor.merge_invalid",
                )
            t_cpu = t.detach().cpu()
            if not bool(torch.isfinite(t_cpu).all().item()):
                raise DonorError(
                    f"parent_state_dicts[{i}][{key!r}] contains non-finite values (NaN or Inf)",
                    code="donor.merge_nonfinite",
                )
            detached_parents.append(t_cpu)
            acc = acc + c * t_cpu.to(torch.float64)

        if not bool(torch.isfinite(acc).all().item()):
            raise DonorError(
                f"float64 merge accumulation overflowed for tensor {key!r}",
                code="donor.merge_overflow",
            )

        merged_k = acc.to(dtype=out_dtype)
        if not bool(torch.isfinite(merged_k).all().item()):
            raise DonorError(
                f"single final cast to {dtype_name(out_dtype)} overflowed for tensor {key!r}",
                code="donor.merge_overflow",
            )

        merged[key] = merged_k
        try:
            cast_gaps[key] = verify_weight_gap(acc, merged_k)
            for i, p_t in enumerate(detached_parents):
                parent_gaps_list[i][key] = verify_weight_gap(p_t, merged_k)
        except ClaimError as exc:
            raise DonorError(str(exc), code="donor.merge_invalid") from exc

    var_factor = _canonical_zero(
        _safe_fsum(
            (c * c for c in coeffs),
            "extrapolation variance factor",
            code="donor.merge_overflow",
        )
    )
    has_neg = any(c < 0.0 for c in coeffs)
    neg_mass = _canonical_zero(
        _safe_fsum(
            (-c for c in coeffs if c < 0.0),
            "negative coefficient mass",
            code="donor.merge_overflow",
        )
    )
    ref_2p = _canonical_zero(1.0 + 2.0 * neg_mass + 2.0 * neg_mass * neg_mass)
    if not math.isfinite(ref_2p):
        raise DonorError(
            "extrapolation variance reference overflowed float64",
            code="donor.merge_overflow",
        )
    warn_msg: str | None = None
    if has_neg:
        warn_msg = (
            f"negative merge coefficient(s) detected: extrapolation variance factor "
            f"sum(c_i^2)={var_factor:.6g} (2-parent affine reference 1+2a+2a^2={ref_2p:.6g}); "
            "extrapolation inflates independent parent variance"
        )
        warnings.warn(warn_msg, UserWarning, stacklevel=2)

    return MergeRecipeResult(
        merged_state_dict=MappingProxyType(merged),
        parent_digests=checked_parent_digests,
        alignment_digests=checked_align_digests,
        coefficients=tuple(coeffs),
        seed=sd_int,
        parent_weight_gaps=tuple(MappingProxyType(g) for g in parent_gaps_list),
        cast_weight_gaps=MappingProxyType(cast_gaps),
        alignment_claim_kind="exact",
        averaging_claim_kind="empirical",
        extrapolation_variance_factor=var_factor,
        has_negative_coefficients=has_neg,
        two_parent_extrapolation_reference=ref_2p,
        variance_inflation_warning=warn_msg,
    )


# ----------------------------------------- Section 3: Parameter Accounting & Standalone Gate


@dataclass(frozen=True)
class ParameterAccounting:
    """Complete end-to-end runtime parameter accounting (forbidding hidden frozen encoders)."""

    owned_inference_params: int
    train_only_aux_params: int
    external_runtime_params: int
    unaccounted_params: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        owned = _req_int(
            self.owned_inference_params,
            "ParameterAccounting.owned_inference_params",
            min_value=0,
            code="donor.accounting_invalid",
        )
        aux = _req_int(
            self.train_only_aux_params,
            "ParameterAccounting.train_only_aux_params",
            min_value=0,
            code="donor.accounting_invalid",
        )
        ext = _req_int(
            self.external_runtime_params,
            "ParameterAccounting.external_runtime_params",
            min_value=0,
            code="donor.accounting_invalid",
        )
        if isinstance(self.unaccounted_params, str | bytes) or not isinstance(
            self.unaccounted_params, Sequence
        ):
            raise DonorError(
                "ParameterAccounting.unaccounted_params must be a sequence of str",
                code="donor.accounting_invalid",
            )
        unacc: list[str] = []
        for idx, name in enumerate(self.unaccounted_params):
            unacc.append(
                _req_nonempty_str(
                    name,
                    f"ParameterAccounting.unaccounted_params[{idx}]",
                    code="donor.accounting_invalid",
                )
            )
        object.__setattr__(self, "owned_inference_params", owned)
        object.__setattr__(self, "train_only_aux_params", aux)
        object.__setattr__(self, "external_runtime_params", ext)
        object.__setattr__(self, "unaccounted_params", tuple(unacc))

    @property
    def total_runtime_params(self) -> int:
        return self.owned_inference_params + self.external_runtime_params

    @property
    def total_all_params(self) -> int:
        return (
            self.owned_inference_params + self.train_only_aux_params + self.external_runtime_params
        )

    @property
    def is_truly_standalone(self) -> bool:
        return self.external_runtime_params == 0 and len(self.unaccounted_params) == 0

    @property
    def all_accounted(self) -> bool:
        return len(self.unaccounted_params) == 0

    def to_json(self) -> dict[str, Any]:
        return {
            "all_accounted": self.all_accounted,
            "external_runtime_params": self.external_runtime_params,
            "is_truly_standalone": self.is_truly_standalone,
            "owned_inference_params": self.owned_inference_params,
            "total_all_params": self.total_all_params,
            "total_runtime_params": self.total_runtime_params,
            "train_only_aux_params": self.train_only_aux_params,
            "unaccounted_params": list(self.unaccounted_params),
        }


@dataclass(frozen=True)
class StandaloneCertResult:
    """Result of isolated subprocess ``sys.meta_path`` zero-dependency standalone certification."""

    passed: bool
    blocked_packages: tuple[str, ...]
    attempted_blocked_imports: tuple[str, ...]
    wall_seconds: float
    stdout_digest: str
    error: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "attempted_blocked_imports": list(self.attempted_blocked_imports),
            "blocked_packages": list(self.blocked_packages),
            "error": self.error,
            "passed": self.passed,
            "stdout_digest": self.stdout_digest,
            "wall_seconds": self.wall_seconds,
        }


_SUBPROCESS_HARNESS = r"""
def _run_standalone_cert():
    import importlib.abc as _iabc
    import json as _json
    import operator as _op
    import os as _os
    import sys as _sys
    import traceback as _tb

    _cfg_path = _sys.argv[1]
    _report_path = _sys.argv[2]
    _sys.argv = ["<standalone_cert>"]

    with open(_cfg_path, "r", encoding="utf-8") as _fh:
        _cfg = _json.load(_fh)
    try:
        _os.unlink(_cfg_path)
    except OSError:
        pass

    _blocked = tuple(_cfg["blocked_packages"])
    _code = _cfg["code"]
    _nonce = _cfg["nonce"]
    del _cfg
    _attempted = []

    def _matches_blocked(_name):
        for _pkg in _blocked:
            if _name == _pkg or _name.startswith(_pkg + "."):
                return _pkg
        return None

    class _BlockedImportFinder(_iabc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            _pkg = _matches_blocked(fullname)
            if _pkg is not None:
                if fullname not in _attempted:
                    _attempted.append(fullname)
                raise ImportError(
                    f"blocked standalone dependency import: {fullname!r} (matched {_pkg!r})"
                )
            return None

    _blocker = _BlockedImportFinder()
    _meta_path_tampered = False

    class _GuardedMetaPath(list):
        def _check(self):
            nonlocal _meta_path_tampered
            if len(self) == 0 or self[0] is not _blocker:
                _meta_path_tampered = True

        def pop(self, index=-1):
            _res = super().pop(index)
            self._check()
            return _res

        def remove(self, value):
            super().remove(value)
            self._check()

        def clear(self):
            super().clear()
            self._check()

        def insert(self, index, obj):
            _idx = _op.index(index)
            if len(self) > 0 and self[0] is _blocker:
                if _idx < 0:
                    _idx = max(1, len(self) + _idx)
                else:
                    _idx = max(1, _idx)
            super().insert(_idx, obj)
            self._check()

        def append(self, value):
            super().append(value)
            self._check()

        def extend(self, values):
            super().extend(values)
            self._check()

        def reverse(self):
            super().reverse()
            self._check()

        def sort(self, *args, **kwargs):
            super().sort(*args, **kwargs)
            self._check()

        def __delitem__(self, index):
            super().__delitem__(index)
            self._check()

        def __setitem__(self, index, value):
            super().__setitem__(index, value)
            self._check()

        def __imul__(self, n):
            _res = super().__imul__(n)
            self._check()
            return _res

        def __iadd__(self, other):
            _res = super().__iadd__(other)
            self._check()
            return _res

    # Purge any matching modules already imported before user code runs
    for _mod_name in list(_sys.modules):
        if _matches_blocked(_mod_name) is not None:
            _sys.modules.pop(_mod_name, None)

    _orig_meta_path = _GuardedMetaPath([_blocker, *_sys.meta_path])
    _sys.meta_path = _orig_meta_path

    _audit_active = False

    def _import_audit_hook(_event, _args):
        nonlocal _meta_path_tampered
        if _audit_active and _event == "import" and _args:
            if (
                _sys.meta_path is not _orig_meta_path
                or len(_sys.meta_path) == 0
                or _sys.meta_path[0] is not _blocker
            ):
                _meta_path_tampered = True
            _mod = _args[0]
            if isinstance(_mod, str):
                _pkg = _matches_blocked(_mod)
                if _pkg is not None:
                    if _mod not in _attempted:
                        _attempted.append(_mod)
                    raise ImportError(
                        f"blocked standalone dependency import: {_mod!r} (matched {_pkg!r})"
                    )

    _sys.addaudithook(_import_audit_hook)

    _error = None
    _passed = True
    try:
        _audit_active = True
        _ns = {"__name__": "__main__"}
        exec(compile(_code, "<standalone_cert>", "exec"), _ns, _ns)
    except SystemExit as _se:
        if _se.code not in (None, 0):
            _passed = False
            _error = f"SystemExit({_se.code!r})"
    except BaseException as _exc:
        _passed = False
        _error = "".join(_tb.format_exception(type(_exc), _exc, _exc.__traceback__)).strip()
    finally:
        _audit_active = False

    _tampered = (
        _meta_path_tampered
        or _sys.meta_path is not _orig_meta_path
        or len(_sys.meta_path) == 0
        or _sys.meta_path[0] is not _blocker
    )
    if _tampered:
        _passed = False
        if _error is None:
            _error = "standalone script tampered with sys.meta_path import blocker"

    _leaked = sorted(
        _mod_name
        for _mod_name, _mod_obj in list(_sys.modules.items())
        if _mod_obj is not None and _matches_blocked(_mod_name) is not None
    )
    if _leaked:
        for _mod_name in _leaked:
            if _mod_name not in _attempted:
                _attempted.append(_mod_name)
        _passed = False
        if _error is None:
            _error = "blocked standalone package(s) loaded in sys.modules: " + ", ".join(_leaked)

    with open(_report_path, "w", encoding="utf-8") as _out:
        _json.dump(
            {
                "nonce": _nonce,
                "passed": _passed,
                "attempted": _attempted,
                "error": _error,
            },
            _out,
        )

_run_standalone_cert()
"""


def certify_standalone_subprocess(
    run_script_code: str,
    *,
    blocked_packages: Sequence[str],
    timeout_s: float = 30.0,
) -> StandaloneCertResult:
    """Execute ``run_script_code`` inside an isolated fresh Python subprocess with a
    ``sys.meta_path`` import blocker raising ``ImportError`` on any import of
    ``blocked_packages`` (including submodules).

    Verifies that the script completes cleanly without depending on blocked donor packages
    and without tampering with ``sys.meta_path``. Off-POSIX safe (no ``fcntl``).
    """
    code_str = _req_nonempty_str(
        run_script_code, "run_script_code", code="donor.standalone_invalid"
    )
    if isinstance(blocked_packages, str | bytes) or not isinstance(blocked_packages, Sequence):
        raise DonorError(
            "blocked_packages must be a non-empty sequence of package name strings",
            code="donor.standalone_invalid",
        )
    if len(blocked_packages) == 0:
        raise DonorError(
            "blocked_packages must be non-empty",
            code="donor.standalone_invalid",
        )
    pkgs: list[str] = []
    seen: set[str] = set()
    for idx, pkg in enumerate(blocked_packages):
        if type(pkg) is not str or _PKG_NAME_RE.fullmatch(pkg) is None:
            raise DonorError(
                f"blocked_packages[{idx}] must be a valid Python package identifier, got {pkg!r}",
                code="donor.standalone_invalid",
            )
        if pkg not in seen:
            seen.add(pkg)
            pkgs.append(pkg)
    blocked_tuple = tuple(pkgs)
    timeout = _req_pos_float(timeout_s, "timeout_s", code="donor.standalone_invalid")
    nonce = secrets.token_hex(32)

    with tempfile.TemporaryDirectory(prefix="arah_standalone_") as tmpdir:
        tmp_path = Path(tmpdir)
        cfg_path = tmp_path / "config.json"
        report_path = tmp_path / "report.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "blocked_packages": list(blocked_tuple),
                    "code": code_str,
                    "nonce": nonce,
                }
            ),
            encoding="utf-8",
        )

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SUBPROCESS_HARNESS, str(cfg_path), str(report_path)],
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            wall = _canonical_zero(max(0.0, time.monotonic() - t0))
            raw_out = exc.stdout if isinstance(exc.stdout, bytes) else b""
            stdout_dig = hashlib.sha256(raw_out).hexdigest()
            return StandaloneCertResult(
                passed=False,
                blocked_packages=blocked_tuple,
                attempted_blocked_imports=(),
                wall_seconds=wall,
                stdout_digest=stdout_dig,
                error=f"standalone subprocess timed out after {timeout:g}s",
            )

        wall = _canonical_zero(max(0.0, time.monotonic() - t0))
        stdout_bytes = proc.stdout if isinstance(proc.stdout, bytes) else b""
        stdout_dig = hashlib.sha256(stdout_bytes).hexdigest()

        if report_path.exists():
            try:
                rep = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return StandaloneCertResult(
                    passed=False,
                    blocked_packages=blocked_tuple,
                    attempted_blocked_imports=(),
                    wall_seconds=wall,
                    stdout_digest=stdout_dig,
                    error=f"malformed standalone certification report: {exc}",
                )
            if not isinstance(rep, dict):
                return StandaloneCertResult(
                    passed=False,
                    blocked_packages=blocked_tuple,
                    attempted_blocked_imports=(),
                    wall_seconds=wall,
                    stdout_digest=stdout_dig,
                    error="malformed standalone certification report: expected JSON object",
                )
            rep_nonce = rep.get("nonce")
            if type(rep_nonce) is not str or not secrets.compare_digest(rep_nonce, nonce):
                return StandaloneCertResult(
                    passed=False,
                    blocked_packages=blocked_tuple,
                    attempted_blocked_imports=(),
                    wall_seconds=wall,
                    stdout_digest=stdout_dig,
                    error="standalone certification report failed nonce authentication",
                )
            raw_attempted = rep.get("attempted")
            raw_passed = rep.get("passed")
            if not isinstance(raw_attempted, list) or type(raw_passed) is not bool:
                return StandaloneCertResult(
                    passed=False,
                    blocked_packages=blocked_tuple,
                    attempted_blocked_imports=(),
                    wall_seconds=wall,
                    stdout_digest=stdout_dig,
                    error="malformed standalone certification report fields",
                )
            attempted = tuple(str(x) for x in raw_attempted)
            passed = raw_passed and proc.returncode == 0
            err = rep.get("error")
            if not passed and err is None:
                stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                err = stderr_txt or f"subprocess exited with code {proc.returncode}"
            return StandaloneCertResult(
                passed=passed,
                blocked_packages=blocked_tuple,
                attempted_blocked_imports=attempted,
                wall_seconds=wall,
                stdout_digest=stdout_dig,
                error=err if err is None else str(err),
            )

        stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        return StandaloneCertResult(
            passed=False,
            blocked_packages=blocked_tuple,
            attempted_blocked_imports=(),
            wall_seconds=wall,
            stdout_digest=stdout_dig,
            error=stderr_txt or f"subprocess exited with code {proc.returncode} without report",
        )


# ----------------------------- Section 4: Task-Vector / LoRA Subspace Interference Audit


def _extract_delta_vector_and_matrix(
    raw: object,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Flatten a task delta (tensor/ndarray or state_dict) to 1-D float64 + optional 2-D matrix."""
    if isinstance(raw, torch.Tensor):
        if raw.dtype == torch.bool or raw.is_complex() or not raw.dtype.is_floating_point:
            raise DonorError(
                f"{label} must be a real floating-point tensor, got {raw.dtype}",
                code="donor.merge_invalid",
            )
        t = raw.detach().to("cpu", dtype=torch.float64)
        if not bool(torch.isfinite(t).all().item()):
            raise DonorError(f"{label} contains non-finite values", code="donor.merge_nonfinite")
        mat = t if t.ndim == 2 else None
        return t.reshape(-1), mat
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
            raise DonorError(
                f"{label} ndarray must be real numeric, got {raw.dtype}",
                code="donor.merge_invalid",
            )
        t = torch.from_numpy(np.asarray(raw, dtype=np.float64))
        if not bool(torch.isfinite(t).all().item()):
            raise DonorError(f"{label} contains non-finite values", code="donor.merge_nonfinite")
        mat = t if t.ndim == 2 else None
        return t.reshape(-1), mat
    if isinstance(raw, Mapping):
        if not raw:
            raise DonorError(f"{label} state dict must be non-empty", code="donor.merge_invalid")
        parts: list[torch.Tensor] = []
        for k in sorted(raw):
            _req_nonempty_str(k, f"{label} key")
            v, _ = _extract_delta_vector_and_matrix(raw[k], f"{label}[{k!r}]")
            parts.append(v)
        return torch.cat(parts), None
    raise DonorError(
        f"{label} must be a tensor, ndarray, or state_dict mapping, got {type(raw).__name__}",
        code="donor.merge_invalid",
    )


@dataclass(frozen=True)
class TaskVectorMergeAudit:
    """Exact multi-task interference decomposition for task-vector / LoRA subspace merges."""

    task_names: tuple[str, ...]
    n_tasks: int
    n_params: int
    individual_norm_sq: tuple[float, ...]
    sum_individual_norm_sq: float
    cross_term_sum: float
    merged_norm_sq: float
    decomposition_residual: float
    pairwise_cosines: tuple[tuple[float, ...], ...]
    max_abs_pairwise_cosine: float
    pairwise_cancellation_energy: Mapping[str, float]
    pairwise_sign_conflict_energy: Mapping[str, float]
    pairwise_sign_conflict_fraction: Mapping[str, float]
    total_averaging_cancellation_energy: float
    weight_subspaces_orthogonal: bool
    functional_cross_interference: tuple[tuple[float, ...], ...] | None
    functional_zero_interference: bool | None
    disjoint_subspace_zero_interference: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "cross_term_sum": self.cross_term_sum,
            "decomposition_residual": self.decomposition_residual,
            "disjoint_subspace_zero_interference": self.disjoint_subspace_zero_interference,
            "functional_cross_interference": (
                None
                if self.functional_cross_interference is None
                else [list(row) for row in self.functional_cross_interference]
            ),
            "functional_zero_interference": self.functional_zero_interference,
            "individual_norm_sq": list(self.individual_norm_sq),
            "max_abs_pairwise_cosine": self.max_abs_pairwise_cosine,
            "merged_norm_sq": self.merged_norm_sq,
            "n_params": self.n_params,
            "n_tasks": self.n_tasks,
            "pairwise_cancellation_energy": dict(self.pairwise_cancellation_energy),
            "pairwise_cosines": [list(row) for row in self.pairwise_cosines],
            "pairwise_sign_conflict_energy": dict(self.pairwise_sign_conflict_energy),
            "pairwise_sign_conflict_fraction": dict(self.pairwise_sign_conflict_fraction),
            "sum_individual_norm_sq": self.sum_individual_norm_sq,
            "task_names": list(self.task_names),
            "total_averaging_cancellation_energy": self.total_averaging_cancellation_energy,
            "weight_subspaces_orthogonal": self.weight_subspaces_orthogonal,
        }


def audit_task_vector_merge(
    deltas: Sequence[torch.Tensor | np.ndarray[Any, Any] | Mapping[str, torch.Tensor]]
    | Mapping[str, torch.Tensor | np.ndarray[Any, Any] | Mapping[str, torch.Tensor]],
    *,
    inputs_by_task: Sequence[torch.Tensor | np.ndarray[Any, Any]]
    | Mapping[str, torch.Tensor | np.ndarray[Any, Any]]
    | None = None,
    tol: float = 1e-9,
) -> TaskVectorMergeAudit:
    """Audit multi-task interference across task vectors / LoRA updates ``Delta_1, ..., Delta_K``.

    Computes:
    * exact norm-squared decomposition
      ``||sum Delta_i||^2 = sum ||Delta_i||^2 + sum_{i!=j} <Delta_i, Delta_j>``;
    * exact pairwise cosine interference matrix;
    * exact pairwise averaging cancellation energy ``sum (delta_i - delta_j)^2 / 4`` and its
      sign-conflicting subset ``delta_i * delta_j < 0``;
    * disjoint-subspace zero-interference check (weight orthogonality plus optional functional
      cross-task output interference ``||Delta_i X_j^T||_F^2`` when ``inputs_by_task`` is given).
    """
    t_val = _req_nonneg_float(tol, "tol")
    names: list[str]
    raw_items: list[Any]
    if isinstance(deltas, Mapping):
        if not deltas:
            raise DonorError("deltas mapping must be non-empty", code="donor.merge_invalid")
        names = []
        for raw_key in deltas:
            nm = _req_nonempty_str(raw_key, "deltas key")
            if "|" in nm:
                raise DonorError(
                    f"deltas task name {nm!r} must not contain '|'",
                    code="donor.merge_invalid",
                )
            names.append(nm)
        raw_items = [deltas[nm] for nm in names]
    elif isinstance(deltas, (str, bytes, bytearray)) or not isinstance(deltas, Sequence):
        raise DonorError(
            f"deltas must be a non-empty sequence or mapping, got {type(deltas).__name__}",
            code="donor.merge_invalid",
        )
    else:
        if len(deltas) == 0:
            raise DonorError("deltas sequence must be non-empty", code="donor.merge_invalid")
        names = [f"task_{i}" for i in range(len(deltas))]
        raw_items = list(deltas)

    # Validate state-dict key consistency if mappings were passed.
    first_is_map = isinstance(raw_items[0], Mapping)
    if first_is_map:
        ref_keys = set(raw_items[0].keys())
        for i, item in enumerate(raw_items[1:], start=1):
            if not isinstance(item, Mapping) or set(item.keys()) != ref_keys:
                raise DonorError(
                    f"deltas[{i}] must be a state_dict with identical keys to deltas[0]",
                    code="donor.merge_invalid",
                )

    vecs: list[torch.Tensor] = []
    mats: list[torch.Tensor | None] = []
    for name, item in zip(names, raw_items, strict=True):
        v, m_opt = _extract_delta_vector_and_matrix(item, f"deltas[{name!r}]")
        vecs.append(v)
        mats.append(m_opt)

    n_params = int(vecs[0].numel())
    for name, v in zip(names, vecs, strict=True):
        if int(v.numel()) != n_params:
            raise DonorError(
                f"deltas[{name!r}] has {int(v.numel())} elements, expected {n_params}",
                code="donor.merge_invalid",
            )

    k = len(vecs)
    with torch.no_grad():
        norms = [_safe_norm(v, f"deltas[{names[i]!r}] norm") for i, v in enumerate(vecs)]
        indiv_sq = [
            _req_finite_output(n_val * n_val, f"deltas[{names[i]!r}] norm_sq")
            for i, n_val in enumerate(norms)
        ]
        sum_indiv = _canonical_zero(
            _safe_fsum(indiv_sq, "sum_individual_norm_sq", code="donor.merge_overflow")
        )
        stack = torch.stack(vecs, dim=0)  # (K, D) float64
        total_vec = stack.sum(dim=0)
        if not bool(torch.isfinite(total_vec).all().item()):
            raise DonorError(
                "merged task vector sum overflowed float64", code="donor.merge_overflow"
            )
        merged_norm = _safe_norm(total_vec, "merged_norm")
        merged_sq = _req_finite_output(merged_norm * merged_norm, "merged_norm_sq")
        units = [
            (vecs[i] / norms[i]) if norms[i] > 0.0 else torch.zeros_like(vecs[i]) for i in range(k)
        ]

        cross_terms: list[float] = []
        cos_rows: list[tuple[float, ...]] = []
        max_abs_cos = 0.0
        pair_cancel: dict[str, float] = {}
        pair_sign_energy: dict[str, float] = {}
        pair_sign_frac: dict[str, float] = {}
        pair_diff_sq_terms: list[float] = []

        for i in range(k):
            row: list[float] = []
            norm_i = norms[i]
            for j in range(k):
                if i == j:
                    row.append(1.0 if norm_i > 0.0 else 0.0)
                else:
                    norm_j = norms[j]
                    if norm_i > 0.0 and norm_j > 0.0:
                        raw_cos = float(torch.dot(units[i], units[j]).item())
                        cos = _canonical_zero(max(-1.0, min(1.0, raw_cos)))
                        ip = _req_finite_output(
                            (norm_i * norm_j) * raw_cos,
                            f"cross inner product ({names[i]}, {names[j]})",
                        )
                    else:
                        cos = 0.0
                        ip = 0.0
                    cross_terms.append(ip)
                    row.append(cos)
                    if j > i:
                        if abs(cos) > max_abs_cos:
                            max_abs_cos = abs(cos)
                        diff = vecs[i] - vecs[j]
                        if not bool(torch.isfinite(diff).all().item()):
                            raise DonorError(
                                f"task difference ({names[i]} - {names[j]}) overflowed float64",
                                code="donor.merge_overflow",
                            )
                        diff_norm = _safe_norm(diff, f"task difference ({names[i]}, {names[j]})")
                        diff_sq_val = _req_finite_output(
                            diff_norm * diff_norm,
                            f"task difference norm_sq ({names[i]}, {names[j]})",
                        )
                        cancel_e = _req_finite_output(
                            diff_sq_val * 0.25,
                            f"pairwise cancellation energy ({names[i]}, {names[j]})",
                        )
                        pair_diff_sq_terms.append(diff_sq_val)
                        conflict_mask = (vecs[i] > 0.0) ^ (vecs[j] > 0.0)
                        conflict_mask = conflict_mask & (vecs[i] != 0.0) & (vecs[j] != 0.0)
                        sign_diff = diff[conflict_mask]
                        sign_norm = _safe_norm(
                            sign_diff, f"sign conflict energy ({names[i]}, {names[j]})"
                        )
                        sign_e = _req_finite_output(
                            (sign_norm * sign_norm) * 0.25,
                            f"sign conflict energy ({names[i]}, {names[j]})",
                        )
                        sign_f = (
                            _canonical_zero(float(conflict_mask.to(torch.float64).mean().item()))
                            if n_params > 0
                            else 0.0
                        )
                        pkey = f"{names[i]}|{names[j]}"
                        pair_cancel[pkey] = cancel_e
                        pair_sign_energy[pkey] = sign_e
                        pair_sign_frac[pkey] = sign_f
            cos_rows.append(tuple(row))

        cross_sum = _canonical_zero(
            _safe_fsum(cross_terms, "cross_term_sum", code="donor.merge_overflow")
        )
        decomp_res = _req_finite_output(
            abs(merged_sq - (sum_indiv + cross_sum)), "decomposition_residual"
        )
        # Exact K-way averaging energy loss:
        # (1/K) sum ||v_i||^2 - ||mean(v_i)||^2 = (1/K^2) sum_{i<j} ||v_i - v_j||^2
        pair_diff_sq_sum = _safe_fsum(
            pair_diff_sq_terms, "total_averaging_cancellation_energy", code="donor.merge_overflow"
        )
        total_cancel = (
            _req_finite_output(pair_diff_sq_sum / (k * k), "total_averaging_cancellation_energy")
            if k >= 2
            else 0.0
        )
        weight_ortho = (max_abs_cos <= t_val) if k >= 2 else True

        func_matrix: tuple[tuple[float, ...], ...] | None = None
        func_zero: bool | None = None
        if inputs_by_task is not None:
            if any(m_opt is None for m_opt in mats):
                raise DonorError(
                    "inputs_by_task requires each delta to be a 2-D matrix (d_out, d_in)",
                    code="donor.merge_invalid",
                )
            if isinstance(inputs_by_task, Mapping):
                if set(inputs_by_task) != set(names):
                    raise DonorError(
                        "inputs_by_task keys must match deltas task names",
                        code="donor.merge_invalid",
                    )
                raw_xs = [inputs_by_task[n] for n in names]
            elif isinstance(inputs_by_task, (str, bytes, bytearray)) or not isinstance(
                inputs_by_task, Sequence
            ):
                raise DonorError(
                    "inputs_by_task must be a sequence or mapping matching deltas",
                    code="donor.merge_invalid",
                )
            else:
                if len(inputs_by_task) != k:
                    raise DonorError(
                        f"inputs_by_task length ({len(inputs_by_task)}) must equal n_tasks ({k})",
                        code="donor.merge_invalid",
                    )
                raw_xs = list(inputs_by_task)

            xs: list[torch.Tensor] = []
            d_in = int(mats[0].shape[1])  # type: ignore[union-attr]
            for name, raw_x in zip(names, raw_xs, strict=True):
                if isinstance(raw_x, torch.Tensor):
                    if raw_x.dtype == torch.bool or raw_x.is_complex():
                        raise DonorError(
                            f"inputs_by_task[{name!r}] must be a real numeric tensor "
                            f"(not bool/complex), got {raw_x.dtype}",
                            code="donor.merge_invalid",
                        )
                    xt = raw_x.detach().to("cpu", dtype=torch.float64)
                elif isinstance(raw_x, np.ndarray):
                    if (
                        raw_x.dtype == np.bool_
                        or np.iscomplexobj(raw_x)
                        or raw_x.dtype.kind not in "fiu"
                    ):
                        raise DonorError(
                            f"inputs_by_task[{name!r}] ndarray must be real numeric "
                            f"(not bool/complex), got {raw_x.dtype}",
                            code="donor.merge_invalid",
                        )
                    xt = torch.from_numpy(np.asarray(raw_x, dtype=np.float64))
                else:
                    raise DonorError(
                        f"inputs_by_task[{name!r}] must be a tensor or ndarray",
                        code="donor.merge_invalid",
                    )
                if xt.ndim == 1:
                    xt = xt.unsqueeze(0)
                if xt.ndim != 2 or int(xt.shape[1]) != d_in:
                    raise DonorError(
                        f"inputs_by_task[{name!r}] must have shape (n, {d_in}), "
                        f"got {tuple(xt.shape)}",
                        code="donor.merge_invalid",
                    )
                if not bool(torch.isfinite(xt).all().item()):
                    raise DonorError(
                        f"inputs_by_task[{name!r}] contains non-finite values",
                        code="donor.merge_nonfinite",
                    )
                xs.append(xt)

            f_rows: list[tuple[float, ...]] = []
            max_cross = 0.0
            max_self = 0.0
            for i in range(k):
                mi = mats[i]
                assert mi is not None
                f_row: list[float] = []
                for j in range(k):
                    out_ij = mi @ xs[j].T
                    if not bool(torch.isfinite(out_ij).all().item()):
                        raise DonorError(
                            f"functional interference ({names[i]}, {names[j]}) overflowed float64",
                            code="donor.merge_overflow",
                        )
                    out_norm = _safe_norm(
                        out_ij, f"functional interference ({names[i]}, {names[j]})"
                    )
                    val_sq = _req_finite_output(
                        out_norm * out_norm,
                        f"functional interference ({names[i]}, {names[j]})",
                    )
                    f_row.append(val_sq)
                    if i == j:
                        max_self = max(max_self, out_norm)
                    else:
                        max_cross = max(max_cross, out_norm)
                f_rows.append(tuple(f_row))
            func_matrix = tuple(f_rows)
            func_zero = (max_cross <= t_val * max_self) if max_self > 0.0 else (max_cross == 0.0)

    disjoint_zero = weight_ortho if func_zero is None else (weight_ortho and func_zero)
    return TaskVectorMergeAudit(
        task_names=tuple(names),
        n_tasks=k,
        n_params=n_params,
        individual_norm_sq=tuple(indiv_sq),
        sum_individual_norm_sq=sum_indiv,
        cross_term_sum=cross_sum,
        merged_norm_sq=merged_sq,
        decomposition_residual=decomp_res,
        pairwise_cosines=tuple(cos_rows),
        max_abs_pairwise_cosine=_canonical_zero(max_abs_cos),
        pairwise_cancellation_energy=MappingProxyType(pair_cancel),
        pairwise_sign_conflict_energy=MappingProxyType(pair_sign_energy),
        pairwise_sign_conflict_fraction=MappingProxyType(pair_sign_frac),
        total_averaging_cancellation_energy=total_cancel,
        weight_subspaces_orthogonal=weight_ortho,
        functional_cross_interference=func_matrix,
        functional_zero_interference=func_zero,
        disjoint_subspace_zero_interference=disjoint_zero,
    )


# ------------------------------------ Section 5: Gated Specialist & Correlated Fusion


@dataclass(frozen=True)
class GatedSpecialistResult:
    """Result of exact mass-preserving gated specialist subset reweighting."""

    composed_probs: tuple[float, ...]
    base_subset_mass: float
    composed_subset_mass: float
    gate_threshold: float
    gate_active: bool
    subset_indices: tuple[int, ...]
    max_outside_delta: float
    total_mass: float

    def to_json(self) -> dict[str, Any]:
        return {
            "base_subset_mass": self.base_subset_mass,
            "composed_probs": list(self.composed_probs),
            "composed_subset_mass": self.composed_subset_mass,
            "gate_active": self.gate_active,
            "gate_threshold": self.gate_threshold,
            "max_outside_delta": self.max_outside_delta,
            "subset_indices": list(self.subset_indices),
            "total_mass": self.total_mass,
        }


def _check_prob_vector(values: object, name: str) -> list[float]:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise DonorError(
                f"{name} must be a real numeric tensor (not bool/complex), got {values.dtype}",
                code="donor.merge_invalid",
            )
        if values.ndim != 1 or values.numel() == 0:
            raise DonorError(
                f"{name} tensor must be non-empty 1-D, got shape {tuple(values.shape)}",
                code="donor.merge_invalid",
            )
        probs = _float_seq_1d(values.detach().to("cpu", dtype=torch.float64).tolist(), name)
    elif isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or np.iscomplexobj(values) or values.dtype.kind not in "fiu":
            raise DonorError(
                f"{name} ndarray must be real numeric (not bool/complex), got {values.dtype}",
                code="donor.merge_invalid",
            )
        probs = _float_seq_1d(values, name)
    else:
        probs = _float_seq_1d(values, name)
    if any(p < 0.0 for p in probs):
        raise DonorError(f"{name} probabilities must be >= 0", code="donor.merge_invalid")
    s = math.fsum(probs)
    if abs(s - 1.0) > 1e-6:
        raise DonorError(
            f"{name} must sum to 1.0 within 1e-6, got {s!r}",
            code="donor.merge_invalid",
        )
    return probs


def reweight_subset_mass(
    base_probs: Sequence[float] | np.ndarray[Any, Any] | torch.Tensor,
    specialist_probs: Sequence[float] | np.ndarray[Any, Any] | torch.Tensor,
    subset_indices: Sequence[int],
    *,
    gate_threshold: float = 0.2,
) -> GatedSpecialistResult:
    """Exact mass-preserving gated specialist composition over a target class subset.

    When the base model's total probability mass on ``subset_indices`` satisfies
    ``p_subset >= gate_threshold``, re-splits ONLY ``p_subset`` according to
    ``specialist_probs`` while leaving all out-of-subset class probabilities untouched.
    When ``p_subset < gate_threshold``, returns ``base_probs`` unchanged.
    """
    base = _check_prob_vector(base_probs, "base_probs")
    c_total = len(base)
    thresh = _req_finite_float(gate_threshold, "gate_threshold")
    if not (0.0 <= thresh <= 1.0):
        raise DonorError(
            f"gate_threshold must lie in [0, 1], got {thresh!r}",
            code="donor.merge_invalid",
        )
    if isinstance(subset_indices, (str, bytes, bytearray)) or not isinstance(
        subset_indices, Sequence
    ):
        raise DonorError(
            "subset_indices must be a non-empty sequence of distinct class indices",
            code="donor.merge_invalid",
        )
    if len(subset_indices) == 0:
        raise DonorError("subset_indices must be non-empty", code="donor.merge_invalid")
    idx_list: list[int] = []
    seen_idx: set[int] = set()
    for i, raw_idx in enumerate(subset_indices):
        idx = _req_int(raw_idx, f"subset_indices[{i}]", min_value=0)
        if idx >= c_total:
            raise DonorError(
                f"subset_indices[{i}]={idx} out of bounds for {c_total} classes",
                code="donor.merge_invalid",
            )
        if idx in seen_idx:
            raise DonorError(
                f"duplicate index {idx} in subset_indices",
                code="donor.merge_invalid",
            )
        seen_idx.add(idx)
        idx_list.append(idx)

    spec_raw = _check_prob_vector(specialist_probs, "specialist_probs")
    if len(spec_raw) == len(idx_list):
        spec_sub = spec_raw
    elif len(spec_raw) == c_total:
        sub_vals = [spec_raw[i] for i in idx_list]
        sub_sum = math.fsum(sub_vals)
        if sub_sum <= 0.0:
            raise DonorError(
                "specialist_probs places zero total mass on subset_indices",
                code="donor.merge_invalid",
            )
        spec_sub = [v / sub_sum for v in sub_vals]
    else:
        raise DonorError(
            f"specialist_probs length ({len(spec_raw)}) must equal len(subset_indices) "
            f"({len(idx_list)}) or len(base_probs) ({c_total})",
            code="donor.merge_invalid",
        )

    p_subset = _canonical_zero(math.fsum(base[i] for i in idx_list))
    gate_active = p_subset >= thresh
    composed = list(base)
    if gate_active:
        for pos, cls_idx in enumerate(idx_list):
            composed[cls_idx] = _canonical_zero(p_subset * spec_sub[pos])

    composed_subset = _canonical_zero(math.fsum(composed[i] for i in idx_list))
    outside_deltas = [abs(composed[c] - base[c]) for c in range(c_total) if c not in seen_idx]
    max_out_delta = _canonical_zero(max(outside_deltas)) if outside_deltas else 0.0
    total_mass = _canonical_zero(math.fsum(composed))

    return GatedSpecialistResult(
        composed_probs=tuple(composed),
        base_subset_mass=p_subset,
        composed_subset_mass=composed_subset,
        gate_threshold=thresh,
        gate_active=gate_active,
        subset_indices=tuple(idx_list),
        max_outside_delta=max_out_delta,
        total_mass=total_mass,
    )


@dataclass(frozen=True)
class CorrelatedFusionResult:
    """Exact minimum-variance linear fusion ``(1 - w*) A + w* B`` of two correlated estimators."""

    var_a: float
    var_b: float
    corr_rho: float
    weight_a: float
    weight_b: float
    min_variance: float
    variance_reduction_vs_best: float
    is_convex: bool
    convex_weight_b: float
    convex_min_variance: float
    degenerate: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "convex_min_variance": self.convex_min_variance,
            "convex_weight_b": self.convex_weight_b,
            "corr_rho": self.corr_rho,
            "degenerate": self.degenerate,
            "is_convex": self.is_convex,
            "min_variance": self.min_variance,
            "var_a": self.var_a,
            "var_b": self.var_b,
            "variance_reduction_vs_best": self.variance_reduction_vs_best,
            "weight_a": self.weight_a,
            "weight_b": self.weight_b,
        }


def optimal_correlated_fusion(
    var_a: float,
    var_b: float,
    corr_rho: float,
) -> CorrelatedFusionResult:
    """Exact minimum-variance weight ``w*`` for fusing two correlated estimators ``A, B``.

    For ``F(w) = (1 - w) A + w B`` with ``Var(A) = sigma_0^2``, ``Var(B) = sigma_r^2``, and
    ``Corr(A, B) = rho``, computes:

        ``w* = (s0^2 - rho*s0*sr) / (s0^2 + sr^2 - 2*rho*s0*sr)``
        ``V(w*) = s0^2 * sr^2 * (1 - rho^2) / (s0^2 + sr^2 - 2*rho*s0*sr)``
    """
    v0 = _req_nonneg_float(var_a, "var_a")
    vr = _req_nonneg_float(var_b, "var_b")
    rho = _req_finite_float(corr_rho, "corr_rho")
    if not (-1.0 <= rho <= 1.0):
        raise DonorError(f"corr_rho must lie in [-1, 1], got {rho!r}", code="donor.merge_invalid")

    scale = max(v0, vr)
    if scale == 0.0:
        w_star = 0.5
        w_a = 0.5
        v_star = 0.0
        is_convex = True
        c_w = 0.5
        c_v = 0.0
        reduction = 0.0
        degenerate = True
    else:
        u0 = v0 / scale
        ur = vr / scale
        su0 = math.sqrt(u0)
        sur = math.sqrt(ur)
        geom = math.sqrt(u0 * ur)
        denom = (su0 - sur) ** 2 + 2.0 * (1.0 - rho) * geom

        def _var_at(w: float) -> float:
            if w == 0.0:
                return _canonical_zero(v0)
            if w == 1.0:
                return _canonical_zero(vr)
            val_u = (1.0 - w) * (1.0 - w) * u0 + w * w * ur + 2.0 * w * (1.0 - w) * rho * geom
            return _req_finite_output(max(0.0, scale * val_u), "convex_min_variance")

        if denom <= 0.0:
            # Degenerate case: rho == 1 and var_a == var_b.
            w_star = 0.5
            v_star = _canonical_zero(v0)
            degenerate = True
        else:
            w_star = _req_finite_output((u0 - rho * geom) / denom, "weight_b")
            one_minus_rho_sq = (1.0 - rho) * (1.0 + rho)
            v_star = _req_finite_output(
                max(0.0, scale * ((u0 * ur * one_minus_rho_sq) / denom)),
                "min_variance",
            )
            degenerate = False

        w_a = _req_finite_output(1.0 - w_star, "weight_a")
        is_convex = 0.0 <= w_star <= 1.0
        c_w = _canonical_zero(min(1.0, max(0.0, w_star)))
        c_v = v_star if is_convex else _var_at(c_w)
        best_single = min(v0, vr)
        reduction = _req_finite_output(max(0.0, best_single - v_star), "variance_reduction_vs_best")

    return CorrelatedFusionResult(
        var_a=v0,
        var_b=vr,
        corr_rho=rho,
        weight_a=w_a,
        weight_b=w_star,
        min_variance=v_star,
        variance_reduction_vs_best=reduction,
        is_convex=is_convex,
        convex_weight_b=c_w,
        convex_min_variance=c_v,
        degenerate=degenerate,
    )


# ------------------------------------ Section 6: Quadratic Bezier-Simplex Weight Manifold


@dataclass(frozen=True)
class BezierSimplexManifold:
    """Closed-form quadratic Bezier-simplex weight surface over ``K`` vertex models.

    Evaluates ``W(alpha) = sum_i alpha_i W_i + sum_{i<j} 2 alpha_i alpha_j B_{ij}`` in
    ``float64`` for any barycentric simplex coordinate ``alpha in Delta^{K-1}``.
    """

    vertex_names: tuple[str, ...]
    vertices: tuple[Mapping[str, torch.Tensor], ...]
    edge_bends: Mapping[tuple[int, int], Mapping[str, torch.Tensor]]
    tensor_keys: tuple[str, ...]
    fit_residual_fro: float

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    def _check_alpha(self, alpha: Sequence[float] | np.ndarray[Any, Any]) -> list[float]:
        ws = _float_seq_1d(alpha, "alpha", code="donor.merge_invalid_weights")
        if len(ws) != self.n_vertices:
            raise DonorError(
                f"alpha length ({len(ws)}) must equal n_vertices ({self.n_vertices})",
                code="donor.merge_invalid_weights",
            )
        if any(a < -1e-12 for a in ws):
            raise DonorError(
                "simplex weights alpha must be nonnegative", code="donor.merge_invalid_weights"
            )
        ws = [0.0 if a < 0.0 else a for a in ws]
        if abs(math.fsum(ws) - 1.0) > 1e-6:
            raise DonorError(
                f"simplex weights alpha must sum to 1.0 within 1e-6, got {math.fsum(ws)!r}",
                code="donor.merge_invalid_weights",
            )
        return ws

    def evaluate(
        self,
        alpha: Sequence[float] | np.ndarray[Any, Any],
        *,
        target_dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate ``W(alpha) = sum_i alpha_i W_i + sum_{i<j} 2 alpha_i alpha_j B_{ij}``."""
        ws = self._check_alpha(alpha)
        if target_dtype is not None and target_dtype not in _MERGE_FLOAT_DTYPES:
            raise DonorError(
                f"target_dtype must be a supported real float dtype, got {target_dtype!r}",
                code="donor.merge_invalid",
            )
        k = self.n_vertices
        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key in self.tensor_keys:
                acc = torch.zeros_like(self.vertices[0][key], dtype=torch.float64)
                for i in range(k):
                    if ws[i] != 0.0:
                        acc = acc + ws[i] * self.vertices[i][key]
                for i in range(k):
                    for j in range(i + 1, k):
                        coeff = 2.0 * ws[i] * ws[j]
                        if coeff != 0.0:
                            acc = acc + coeff * self.edge_bends[(i, j)][key]
                if not bool(torch.isfinite(acc).all().item()):
                    raise DonorError(
                        f"Bezier simplex evaluation overflowed float64 for tensor {key!r}",
                        code="donor.merge_overflow",
                    )
                res_t = acc if target_dtype is None else acc.to(dtype=target_dtype)
                if not bool(torch.isfinite(res_t).all().item()):
                    raise DonorError(
                        f"Bezier simplex cast overflowed for tensor {key!r}",
                        code="donor.merge_overflow",
                    )
                out[key] = res_t
        return out

    def gradient_norm_at(self, alpha: Sequence[float] | np.ndarray[Any, Any]) -> float:
        """Frobenius norm of the simplex-projected Jacobian ``dW / d alpha`` at ``alpha``."""
        ws = self._check_alpha(alpha)
        k = self.n_vertices
        projs: list[torch.Tensor] = []
        with torch.no_grad():
            for key in self.tensor_keys:
                partials: list[torch.Tensor] = []
                for m in range(k):
                    g = self.vertices[m][key].clone()
                    for j in range(k):
                        if j == m:
                            continue
                        pair = (m, j) if m < j else (j, m)
                        g = g + (2.0 * ws[j]) * self.edge_bends[pair][key]
                    if not bool(torch.isfinite(g).all().item()):
                        raise DonorError(
                            f"Bezier simplex Jacobian overflowed float64 for tensor {key!r}",
                            code="donor.merge_overflow",
                        )
                    partials.append(g)
                mean_g = sum(partials[1:], partials[0]) / float(k)
                if not bool(torch.isfinite(mean_g).all().item()):
                    raise DonorError(
                        f"Bezier simplex Jacobian mean overflowed float64 for tensor {key!r}",
                        code="donor.merge_overflow",
                    )
                for g in partials:
                    proj = g - mean_g
                    if not bool(torch.isfinite(proj).all().item()):
                        raise DonorError(
                            f"Bezier simplex projected Jacobian overflowed float64 for {key!r}",
                            code="donor.merge_overflow",
                        )
                    projs.append(proj)
        return _safe_norm_multi(projs, "Bezier simplex gradient_norm_at")

    def to_json(self) -> dict[str, Any]:
        edge_norms = {}
        for (i, j), b_map in sorted(self.edge_bends.items()):
            edge_norms[f"{i},{j}"] = _safe_norm_multi(
                b_map.values(), f"edge_bend_fro_norms[{i},{j}]"
            )
        return {
            "edge_bend_fro_norms": edge_norms,
            "fit_residual_fro": _req_finite_output(self.fit_residual_fro, "fit_residual_fro"),
            "n_vertices": self.n_vertices,
            "tensor_meta": {k: list(self.vertices[0][k].shape) for k in self.tensor_keys},
            "vertex_names": list(self.vertex_names),
        }

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def fit_bezier_simplex(
    vertex_state_dicts: Sequence[Mapping[str, torch.Tensor]],
    *,
    edge_midpoints: Mapping[tuple[int, int], Mapping[str, torch.Tensor]] | None = None,
    samples: Sequence[tuple[Sequence[float], Mapping[str, torch.Tensor]]] | None = None,
    ridge: float = 0.0,
    vertex_names: Sequence[str] | None = None,
) -> BezierSimplexManifold:
    """Fit a closed-form quadratic :class:`BezierSimplexManifold` over ``K >= 2`` vertex models.

    * If neither ``edge_midpoints`` nor ``samples`` is given, builds a flat linear simplex
      (``B_{ij} = 0``).
    * If ``edge_midpoints`` is given (mapping ``(i, j)`` with ``0 <= i < j < K`` to the
      midpoint state dict at ``alpha = 0.5 e_i + 0.5 e_j``), computes the exact closed-form
      edge control bends ``B_{ij} = 2 M_{ij} - W_i - W_j``.
    * If ``samples`` is given (sequence of ``(alpha, state_dict)`` observations on the
      simplex), solves the exact closed-form least-squares normal system in ``float64``
      (with optional ``ridge >= 0`` Tikhonov regularization).
    """
    if (
        isinstance(vertex_state_dicts, (str, bytes, bytearray))
        or not isinstance(vertex_state_dicts, Sequence)
        or len(vertex_state_dicts) < 2
    ):
        raise DonorError(
            "fit_bezier_simplex requires a sequence of at least 2 vertex state dicts",
            code="donor.merge_invalid",
        )
    if edge_midpoints is not None and samples is not None:
        raise DonorError(
            "pass either edge_midpoints or samples to fit_bezier_simplex, not both",
            code="donor.merge_invalid",
        )
    ridge_val = _req_nonneg_float(ridge, "ridge")
    k = len(vertex_state_dicts)

    if vertex_names is not None:
        if (
            isinstance(vertex_names, (str, bytes, bytearray))
            or not isinstance(vertex_names, Sequence)
            or len(vertex_names) != k
        ):
            raise DonorError(
                f"vertex_names must be a sequence of length {k}",
                code="donor.merge_invalid",
            )
        v_names = tuple(
            _req_nonempty_str(n, f"vertex_names[{i}]") for i, n in enumerate(vertex_names)
        )
    else:
        v_names = tuple(f"vertex_{i}" for i in range(k))

    def _validate_sd(
        sd: object,
        label: str,
        ref_shapes: Mapping[str, tuple[int, ...]] | None,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(sd, Mapping) or len(sd) == 0:
            raise DonorError(
                f"{label} must be a non-empty state_dict mapping", code="donor.merge_invalid"
            )
        if ref_shapes is not None and set(sd.keys()) != set(ref_shapes.keys()):
            raise DonorError(
                f"{label} keys do not match vertex_state_dicts[0]",
                code="donor.merge_invalid",
            )
        out_sd: dict[str, torch.Tensor] = {}
        for key in sorted(sd):
            _req_nonempty_str(key, f"{label} key")
            t = sd[key]
            if not isinstance(t, torch.Tensor) or t.dtype not in _MERGE_FLOAT_DTYPES:
                raise DonorError(
                    f"{label}[{key!r}] must be a real floating-point torch.Tensor",
                    code="donor.merge_invalid",
                )
            t64 = t.detach().to("cpu", dtype=torch.float64, copy=True)
            if not bool(torch.isfinite(t64).all().item()):
                raise DonorError(
                    f"{label}[{key!r}] contains non-finite values",
                    code="donor.merge_nonfinite",
                )
            if ref_shapes is not None and tuple(t64.shape) != ref_shapes[key]:
                raise DonorError(
                    f"{label}[{key!r}] shape {tuple(t64.shape)} != expected {ref_shapes[key]}",
                    code="donor.merge_invalid",
                )
            out_sd[key] = t64
        return out_sd

    v0 = _validate_sd(vertex_state_dicts[0], "vertex_state_dicts[0]", None)
    ref_shapes = {key: tuple(t.shape) for key, t in v0.items()}
    tensor_keys = tuple(sorted(ref_shapes))
    verts: list[dict[str, torch.Tensor]] = [v0]
    for i in range(1, k):
        verts.append(_validate_sd(vertex_state_dicts[i], f"vertex_state_dicts[{i}]", ref_shapes))

    edge_pairs: list[tuple[int, int]] = [(i, j) for i in range(k) for j in range(i + 1, k)]
    bends: dict[tuple[int, int], dict[str, torch.Tensor]] = {
        pair: {key: torch.zeros(ref_shapes[key], dtype=torch.float64) for key in tensor_keys}
        for pair in edge_pairs
    }
    fit_err_tensors: list[torch.Tensor] = []

    with torch.no_grad():
        if edge_midpoints is not None:
            if not isinstance(edge_midpoints, Mapping):
                raise DonorError("edge_midpoints must be a mapping", code="donor.merge_invalid")
            for raw_pair, mid_sd in edge_midpoints.items():
                if (
                    not isinstance(raw_pair, tuple)
                    or len(raw_pair) != 2
                    or type(raw_pair[0]) is not int
                    or type(raw_pair[1]) is not int
                ):
                    raise DonorError(
                        f"edge_midpoints key must be an (i, j) int tuple, got {raw_pair!r}",
                        code="donor.merge_invalid",
                    )
                i, j = raw_pair
                if not (0 <= i < j < k):
                    raise DonorError(
                        f"edge_midpoints key {(i, j)} must satisfy 0 <= i < j < {k}",
                        code="donor.merge_invalid",
                    )
                mid_clean = _validate_sd(mid_sd, f"edge_midpoints[{(i, j)}]", ref_shapes)
                for key in tensor_keys:
                    bend_k = 2.0 * mid_clean[key] - verts[i][key] - verts[j][key]
                    if not bool(torch.isfinite(bend_k).all().item()):
                        raise DonorError(
                            f"edge bend {(i, j)}[{key!r}] overflowed float64",
                            code="donor.merge_overflow",
                        )
                    bends[(i, j)][key] = bend_k
        elif samples is not None:
            if isinstance(samples, (str, bytes, bytearray)) or not isinstance(samples, Sequence):
                raise DonorError(
                    "samples must be a sequence of (alpha, state_dict)", code="donor.merge_invalid"
                )
            if len(samples) == 0:
                raise DonorError(
                    "samples must be non-empty when provided", code="donor.merge_invalid"
                )
            n_obs = len(samples)
            n_edges = len(edge_pairs)
            phi = torch.zeros((n_obs, n_edges), dtype=torch.float64)
            obs_alphas: list[list[float]] = []
            obs_sds: list[dict[str, torch.Tensor]] = []
            for n_idx, entry in enumerate(samples):
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise DonorError(
                        f"samples[{n_idx}] must be an (alpha, state_dict) tuple",
                        code="donor.merge_invalid",
                    )
                raw_a, raw_sd = entry
                a = _float_seq_1d(
                    raw_a, f"samples[{n_idx}].alpha", code="donor.merge_invalid_weights"
                )
                if len(a) != k or any(x < -1e-12 for x in a) or abs(math.fsum(a) - 1.0) > 1e-6:
                    raise DonorError(
                        f"samples[{n_idx}].alpha must be a valid {k}-simplex vector",
                        code="donor.merge_invalid_weights",
                    )
                obs_alphas.append([0.0 if x < 0.0 else x for x in a])
                obs_sds.append(_validate_sd(raw_sd, f"samples[{n_idx}].state_dict", ref_shapes))
                for e_idx, (i, j) in enumerate(edge_pairs):
                    phi[n_idx, e_idx] = 2.0 * obs_alphas[-1][i] * obs_alphas[-1][j]

            # Solve closed-form normal / least-squares system per tensor key.
            try:
                if ridge_val > 0.0:
                    gram_phi = phi.T @ phi + ridge_val * torch.eye(n_edges, dtype=torch.float64)
                    if not bool(torch.isfinite(gram_phi).all().item()):
                        raise DonorError(
                            "Bezier simplex ridge normal matrix overflowed float64",
                            code="donor.merge_overflow",
                        )
                    solve_mat = torch.linalg.solve(gram_phi, phi.T)  # (n_edges, n_obs)
                else:
                    solve_mat = torch.linalg.pinv(phi)  # (n_edges, n_obs)
            except RuntimeError as exc:
                raise DonorError(
                    f"Bezier simplex least-squares solve failed: {exc}",
                    code="donor.merge_invalid",
                ) from exc
            if not bool(torch.isfinite(solve_mat).all().item()):
                raise DonorError(
                    "Bezier simplex least-squares operator overflowed float64",
                    code="donor.merge_overflow",
                )

            for key in tensor_keys:
                shape_k = ref_shapes[key]
                numel_k = math.prod(shape_k)
                res_mat = torch.empty((n_obs, numel_k), dtype=torch.float64)
                for n_idx in range(n_obs):
                    lin = torch.zeros(shape_k, dtype=torch.float64)
                    for i in range(k):
                        lin = lin + obs_alphas[n_idx][i] * verts[i][key]
                    diff_k = obs_sds[n_idx][key] - lin
                    if not bool(torch.isfinite(diff_k).all().item()):
                        raise DonorError(
                            f"Bezier simplex sample residual overflowed float64 for {key!r}",
                            code="donor.merge_overflow",
                        )
                    res_mat[n_idx] = diff_k.reshape(-1)
                sol = solve_mat @ res_mat  # (n_edges, numel_k)
                pred_res = phi @ sol
                err = pred_res - res_mat
                if not (
                    bool(torch.isfinite(sol).all().item())
                    and bool(torch.isfinite(err).all().item())
                ):
                    raise DonorError(
                        f"Bezier simplex fit overflowed float64 for {key!r}",
                        code="donor.merge_overflow",
                    )
                fit_err_tensors.append(err)
                for e_idx, pair in enumerate(edge_pairs):
                    bends[pair][key] = sol[e_idx].reshape(shape_k).clone()

    fit_residual_fro = _safe_norm_multi(fit_err_tensors, "fit_residual_fro")
    return BezierSimplexManifold(
        vertex_names=v_names,
        vertices=tuple(MappingProxyType(v) for v in verts),
        edge_bends=MappingProxyType({pair: MappingProxyType(m) for pair, m in bends.items()}),
        tensor_keys=tensor_keys,
        fit_residual_fro=fit_residual_fro,
    )


def sample_manifold_weights(
    n_vertices: int,
    n_samples: int,
    *,
    concentration: float = 1.0,
    seed: int = 0,
    include_vertices: bool = False,
    include_center: bool = False,
) -> tuple[tuple[float, ...], ...]:
    """Deterministically sample barycentric coordinates on the ``(n_vertices - 1)``-simplex."""
    k = _req_int(n_vertices, "n_vertices", min_value=2)
    n = _req_int(n_samples, "n_samples", min_value=0)
    conc = _req_pos_float(concentration, "concentration")
    sd = _req_int(seed, "seed")
    if type(include_vertices) is not bool:
        raise DonorError("include_vertices must be a bool", code="donor.merge_invalid")
    if type(include_center) is not bool:
        raise DonorError("include_center must be a bool", code="donor.merge_invalid")

    center = tuple([1.0 / k] * k)
    points: list[tuple[float, ...]] = []
    if include_vertices:
        for i in range(k):
            v = [0.0] * k
            v[i] = 1.0
            points.append(tuple(v))
    if include_center:
        points.append(center)

    rng = random.Random(sd)
    for _ in range(n):
        if conc > 1e20:
            pt = center
        elif conc > 1e12:
            # Exact asymptotic Gaussian around the simplex center projected onto Delta^{K-1};
            # avoids Cheng gammavariate overflow/infinite-loop at extreme concentration.
            zs = [rng.gauss(0.0, 1.0) for _ in range(k)]
            z_mean = math.fsum(zs) / k
            denom_scale = k * math.sqrt(conc)
            pt = _project_simplex([(1.0 / k) + (z - z_mean) / denom_scale for z in zs])
        elif conc < 1e-12:
            # Extreme sparse limit concentrates onto uniform simplex vertices.
            winner = rng.randrange(k)
            vec = [0.0] * k
            vec[winner] = 1.0
            pt = tuple(vec)
        elif conc < 0.1:
            # Exact identity: Gamma(a, 1) = Gamma(a + 1, 1) * U^(1/a) evaluated in log-space.
            log_g = [
                math.log(max(rng.gammavariate(conc + 1.0, 1.0), 1e-300))
                + math.log(max(rng.random(), 1e-300)) / conc
                for _ in range(k)
            ]
            m_log = max(log_g)
            exps = [math.exp(lg - m_log) for lg in log_g]
            s = math.fsum(exps)
            pt = tuple(_canonical_zero(e / s) for e in exps) if s > 0.0 else center
        else:
            draws = [rng.gammavariate(conc, 1.0) for _ in range(k)]
            s = math.fsum(draws)
            if not math.isfinite(s) or s <= 0.0:
                pt = center
            else:
                pt = tuple(_canonical_zero(d / s) for d in draws)

        if (
            len(pt) != k
            or any(not math.isfinite(x) or x < 0.0 for x in pt)
            or abs(math.fsum(pt) - 1.0) > 1e-9
        ):
            raise DonorError(
                "sampled simplex weight violated finiteness or probability simplex constraints",
                code="donor.merge_overflow",
            )
        points.append(pt)

    if not points:
        raise DonorError(
            "sample_manifold_weights must produce at least one simplex point",
            code="donor.merge_invalid",
        )
    return tuple(points)


@dataclass(frozen=True)
class ManifoldEnsembleResult:
    """Evaluation and local flatness / perturbation-robustness report on a Bezier simplex."""

    n_evaluated: int
    vertex_scores: tuple[float, ...]
    best_vertex_score: float
    sampled_alphas: tuple[tuple[float, ...], ...]
    sampled_scores: tuple[float, ...]
    best_alpha: tuple[float, ...]
    best_score: float
    manifold_gain_over_best_vertex: float
    local_gradient_norm: float
    perturbation_radius: float
    perturbation_scores: tuple[float, ...]
    perturbation_mean_drop: float
    perturbation_max_drop: float
    higher_is_better: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "best_alpha": list(self.best_alpha),
            "best_score": self.best_score,
            "best_vertex_score": self.best_vertex_score,
            "higher_is_better": self.higher_is_better,
            "local_gradient_norm": self.local_gradient_norm,
            "manifold_gain_over_best_vertex": self.manifold_gain_over_best_vertex,
            "n_evaluated": self.n_evaluated,
            "perturbation_max_drop": self.perturbation_max_drop,
            "perturbation_mean_drop": self.perturbation_mean_drop,
            "perturbation_radius": self.perturbation_radius,
            "perturbation_scores": list(self.perturbation_scores),
            "sampled_alphas": [list(a) for a in self.sampled_alphas],
            "sampled_scores": list(self.sampled_scores),
            "vertex_scores": list(self.vertex_scores),
        }


def _project_simplex(v: Sequence[float]) -> tuple[float, ...]:
    """Euclidean projection onto the probability simplex ``Delta^{K-1}`` (Duchi et al. 2008)."""
    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = -1
    theta = 0.0
    for idx, val in enumerate(u, start=1):
        cssv += val
        t = (cssv - 1.0) / idx
        if val - t > 0.0:
            rho = idx
            theta = t
    if rho < 0:
        return tuple([1.0 / len(v)] * len(v))
    proj = [max(0.0, x - theta) for x in v]
    s = math.fsum(proj)
    return tuple(_canonical_zero(x / s) for x in proj)


def evaluate_manifold_ensemble(
    manifold: BezierSimplexManifold,
    eval_fn: Callable[[Mapping[str, torch.Tensor]], float],
    *,
    alphas: Sequence[Sequence[float]] | None = None,
    n_samples: int = 16,
    concentration: float = 1.0,
    seed: int = 0,
    perturbation_radius: float = 0.05,
    n_perturbations: int = 4,
    higher_is_better: bool = True,
    target_dtype: torch.dtype | None = None,
) -> ManifoldEnsembleResult:
    """Evaluate candidate points on ``manifold`` and certify flatness / perturbation robustness."""
    if not isinstance(manifold, BezierSimplexManifold):
        raise DonorError(
            f"manifold must be a BezierSimplexManifold, got {type(manifold).__name__}",
            code="donor.merge_invalid",
        )
    if not callable(eval_fn):
        raise DonorError("eval_fn must be callable", code="donor.merge_invalid")
    radius = _req_nonneg_float(perturbation_radius, "perturbation_radius")
    n_pert = _req_int(n_perturbations, "n_perturbations", min_value=0)
    if type(higher_is_better) is not bool:
        raise DonorError("higher_is_better must be a bool", code="donor.merge_invalid")
    sd = _req_int(seed, "seed")

    k = manifold.n_vertices
    if alphas is None:
        alpha_list = list(
            sample_manifold_weights(
                k,
                n_samples,
                concentration=concentration,
                seed=sd,
                include_vertices=True,
                include_center=True,
            )
        )
    else:
        if (
            isinstance(alphas, (str, bytes, bytearray))
            or not isinstance(alphas, Sequence)
            or not alphas
        ):
            raise DonorError(
                "alphas must be a non-empty sequence of simplex vectors", code="donor.merge_invalid"
            )
        alpha_list = [tuple(manifold._check_alpha(a)) for a in alphas]

    # Evaluate vertices to establish the single-parent baseline.
    v_scores: list[float] = []
    for i in range(k):
        e_i = [0.0] * k
        e_i[i] = 1.0
        sc = _req_finite_float(
            eval_fn(manifold.evaluate(e_i, target_dtype=target_dtype)),
            f"eval_fn(vertex_{i})",
        )
        v_scores.append(sc)
    best_vertex = max(v_scores) if higher_is_better else min(v_scores)

    s_scores: list[float] = []
    for idx, a in enumerate(alpha_list):
        sc = _req_finite_float(
            eval_fn(manifold.evaluate(a, target_dtype=target_dtype)),
            f"eval_fn(alpha[{idx}])",
        )
        s_scores.append(sc)

    best_idx = (
        max(range(len(s_scores)), key=lambda i: s_scores[i])
        if higher_is_better
        else min(range(len(s_scores)), key=lambda i: s_scores[i])
    )
    best_alpha = alpha_list[best_idx]
    best_score = s_scores[best_idx]
    gain = _req_finite_output(
        (best_score - best_vertex) if higher_is_better else (best_vertex - best_score),
        "manifold_gain_over_best_vertex",
    )
    grad_norm = manifold.gradient_norm_at(best_alpha)

    # Perturbation robustness around best_alpha on the simplex.
    rng = random.Random(sd + 1_000_003)
    pert_scores: list[float] = []
    pert_drops: list[float] = []
    if n_pert > 0 and radius > 0.0:
        for p_idx in range(n_pert):
            raw_dir = [rng.gauss(0.0, 1.0) for _ in range(k)]
            mean_d = math.fsum(raw_dir) / k
            tan_dir = [x - mean_d for x in raw_dir]
            d_norm = math.sqrt(math.fsum(x * x for x in tan_dir))
            if d_norm == 0.0:
                p_alpha = best_alpha
            else:
                step = [best_alpha[i] + radius * tan_dir[i] / d_norm for i in range(k)]
                if any(not math.isfinite(x) for x in step):
                    raise DonorError(
                        "perturbation step overflowed float64", code="donor.merge_overflow"
                    )
                p_alpha = _project_simplex(step)
            p_sc = _req_finite_float(
                eval_fn(manifold.evaluate(p_alpha, target_dtype=target_dtype)),
                f"eval_fn(perturbation[{p_idx}])",
            )
            pert_scores.append(p_sc)
            drop = _req_finite_output(
                (best_score - p_sc) if higher_is_better else (p_sc - best_score),
                f"perturbation[{p_idx}] drop",
            )
            pert_drops.append(max(0.0, drop))

    mean_drop = (
        _req_finite_output(
            _safe_fsum(pert_drops, "perturbation_mean_drop", code="donor.merge_overflow")
            / len(pert_drops),
            "perturbation_mean_drop",
        )
        if pert_drops
        else 0.0
    )
    max_drop = _req_finite_output(max(pert_drops), "perturbation_max_drop") if pert_drops else 0.0

    return ManifoldEnsembleResult(
        n_evaluated=len(alpha_list),
        vertex_scores=tuple(v_scores),
        best_vertex_score=best_vertex,
        sampled_alphas=tuple(alpha_list),
        sampled_scores=tuple(s_scores),
        best_alpha=best_alpha,
        best_score=best_score,
        manifold_gain_over_best_vertex=gain,
        local_gradient_norm=grad_norm,
        perturbation_radius=radius,
        perturbation_scores=tuple(pert_scores),
        perturbation_mean_drop=mean_drop,
        perturbation_max_drop=max_drop,
        higher_is_better=higher_is_better,
    )
