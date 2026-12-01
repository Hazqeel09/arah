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
import re
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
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
    "KroghVedelsbyResult",
    "MergeRecipeResult",
    "ParameterAccounting",
    "StandaloneCertResult",
    "certify_standalone_subprocess",
    "krogh_vedelsby_check",
    "merge_parent_weights",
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


def _safe_fsum(values: Iterable[float], label: str) -> float:
    try:
        out = math.fsum(values)
    except OverflowError as exc:
        raise DonorError(f"{label} overflowed float64", code="donor.merge_invalid") from exc
    if not math.isfinite(out):
        raise DonorError(f"{label} overflowed float64", code="donor.merge_invalid")
    return out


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

    def to_json(self) -> dict[str, Any]:
        return {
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
            super().insert(index, obj)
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

    # Purge any matching modules already imported before user code runs
    for _mod_name in list(_sys.modules):
        if _matches_blocked(_mod_name) is not None:
            _sys.modules.pop(_mod_name, None)

    _orig_meta_path = _GuardedMetaPath([_blocker, *_sys.meta_path])
    _sys.meta_path = _orig_meta_path

    _error = None
    _passed = True
    try:
        _ns = {"__name__": "__main__"}
        exec(compile(_code, "<standalone_cert>", "exec"), _ns, _ns)
    except SystemExit as _se:
        if _se.code not in (None, 0):
            _passed = False
            _error = f"SystemExit({_se.code!r})"
    except BaseException as _exc:
        _passed = False
        _error = "".join(_tb.format_exception(type(_exc), _exc, _exc.__traceback__)).strip()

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
