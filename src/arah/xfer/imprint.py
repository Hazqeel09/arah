"""Sequential Woodbury null-space trajectory imprinting, shuffled-target dark-memory controls,
preservation-plasticity capacity curves, post-freeze strict-absence verification, and
multi-donor joint-null-space imprinting (XFER.4).

Reuses :func:`arah.fb.solvers.null_space_fit`,
:func:`arah.fb.epistasis.select_active_probes_d_optimal`,
:func:`arah.eval.shift.multi_target_bayes_conflict`,
:func:`arah.eval.sequential.grapa_eprocess`, and
:func:`arah.claim.two_layer.verify_weight_gap` with zero algorithmic duplication.

Off-POSIX safe (zero imports of ``arah.store`` or ``fcntl``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah._util import HEX64_RE
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.errors import ClaimError, EvalError, FeedbackError, XferError
from arah.eval.sequential import grapa_eprocess
from arah.eval.shift import multi_target_bayes_conflict
from arah.fb.epistasis import select_active_probes_d_optimal
from arah.fb.solvers import NullSpaceFitResult, null_space_fit
from arah.xfer.geometry import (
    _F64_EPS,
    _LOG_MAX_F64,
    _as_2d_matrix,
    _canonical_zero,
    _check_bool,
    _check_int,
    _check_nonneg_float,
    _check_pos_float,
    _check_str,
    _check_unit_float,
    _freeze_array,
    _pow2_scale,
    _safe_fro_norm,
    _safe_matmul,
    _safe_scale,
    _to_f64_array,
)

__all__ = [
    "DonorImprintSpec",
    "DonorStepRecord",
    "FreshFactSpec",
    "ImprintResult",
    "LayerImprintRecord",
    "MultiDonorImprintResult",
    "PreservationPlasticityCurve",
    "PreservationPlasticityPoint",
    "ShuffledControlResult",
    "StrictAbsenceReport",
    "generate_post_freeze_facts",
    "imprint_multi_donor_joint_null_space",
    "imprint_trajectory_into_layers",
    "preservation_plasticity_curve",
    "run_shuffled_imprint_control",
    "verify_strict_absence_transfer",
]


# --------------------------------------------------------------------------- Helpers


def _translate_fb_error(exc: FeedbackError) -> XferError:
    code_map = {
        "fb.null_drift_exceeded": "xfer.null_drift_exceeded",
        "fb.overflow": "xfer.overflow",
        "fb.nonfinite": "xfer.nonfinite",
        "fb.singular": "xfer.singular",
    }
    return XferError(str(exc), code=code_map.get(exc.code or "", "xfer.invalid"), hint=exc.hint)


def _check_hex64(value: object, name: str) -> str:
    s = _check_str(value, name)
    if HEX64_RE.fullmatch(s) is None:
        raise XferError(
            f"{name} must be a 64-character lowercase hex digest, got {s!r}",
            code="xfer.invalid",
        )
    return s


def _validate_eval_fn_scores(raw: object, label: str) -> list[float]:
    if isinstance(raw, str | bytes):
        raise XferError(
            f"{label} must return a sequence or 1-D array/tensor of scores, "
            f"got {type(raw).__name__}",
            code="xfer.invalid",
        )
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise XferError(
                f"{label} must return a 1-D array of scores, got shape {raw.shape}",
                code="xfer.shape_mismatch",
            )
        items: Sequence[object] = raw.tolist()
    elif isinstance(raw, torch.Tensor):
        if raw.ndim != 1:
            raise XferError(
                f"{label} must return a 1-D tensor of scores, got shape {tuple(raw.shape)}",
                code="xfer.shape_mismatch",
            )
        items = raw.detach().cpu().tolist()
    elif isinstance(raw, Sequence):
        items = raw
    else:
        raise XferError(
            f"{label} must return a sequence or 1-D array/tensor of scores, "
            f"got {type(raw).__name__}",
            code="xfer.invalid",
        )
    return [_check_unit_float(v, f"{label}[{i}]") for i, v in enumerate(items)]


def _numerical_rank(mat: NDArray[np.float64]) -> int:
    if mat.size == 0:
        return 0
    max_abs = float(np.max(np.abs(mat)))
    if max_abs == 0.0:
        return 0
    sc = _pow2_scale(max_abs)
    svals = np.linalg.svd(mat / sc, compute_uv=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    tol = max(mat.shape) * _F64_EPS * s_max if s_max > 0.0 else 0.0
    return int(np.sum(svals > tol))


def _orthonormal_col_basis(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal column basis ``(d, r)`` for ``col(mat)`` using power-of-2 scaling."""
    d = int(mat.shape[0])
    if mat.size == 0:
        return np.zeros((d, 0), dtype=np.float64)
    max_abs = float(np.max(np.abs(mat)))
    if max_abs == 0.0:
        return np.zeros((d, 0), dtype=np.float64)
    sc = _pow2_scale(max_abs)
    u, svals, _ = np.linalg.svd(mat / sc, full_matrices=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    tol = max(mat.shape) * _F64_EPS * s_max if s_max > 0.0 else 0.0
    r = int(np.sum(svals > tol))
    return np.ascontiguousarray(u[:, :r], dtype=np.float64)


def _safe_mean(arr: NDArray[np.float64], *, axis: int) -> NDArray[np.float64]:
    """Compute ``np.mean(arr, axis=axis)`` via power-of-2 scaling so ``1e308`` never overflows."""
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs == 0.0:
        return np.mean(arr, axis=axis)
    sc = _pow2_scale(max_abs)
    out = np.mean(arr / sc, axis=axis) * sc
    return np.where(out == 0.0, 0.0, out)


def _safe_subtract(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute ``a - b`` without overflow/RuntimeWarning on extreme scales."""
    max_a = float(np.max(np.abs(a))) if a.size > 0 else 0.0
    max_b = float(np.max(np.abs(b))) if b.size > 0 else 0.0
    m = max(max_a, max_b)
    if m == 0.0:
        return np.zeros_like(a)
    if m <= 1e150:
        out = a - b
        if not bool(np.all(np.isfinite(out))):
            raise XferError("array subtraction overflowed float64", code="xfer.overflow")
        return np.where(out == 0.0, 0.0, out)
    s = _pow2_scale(m)
    diff_u = (a / s) - (b / s)
    d_max = float(np.max(np.abs(diff_u)))
    if d_max == 0.0:
        return np.zeros_like(a)
    if math.log(s) + math.log(d_max) > _LOG_MAX_F64:
        raise XferError("array subtraction overflowed float64", code="xfer.overflow")
    out = diff_u * s
    return np.where(out == 0.0, 0.0, out)


def _safe_add_tensors(w: torch.Tensor, delta_w: torch.Tensor) -> torch.Tensor:
    w_np = w.detach().cpu().to(torch.float64).numpy()
    d_np = delta_w.detach().cpu().to(torch.float64).numpy()
    out_np = _safe_subtract(w_np, -d_np)
    return torch.from_numpy(out_np.copy()).to(torch.float64)


def _call_null_space_fit(
    k_edit: NDArray[np.float64],
    r_target: NDArray[np.float64],
    k_preserve: NDArray[np.float64],
    *,
    lam: float,
    auto_loo: bool,
    max_null_drift: float | None,
    eps: float,
    exact_null: bool | None = None,
) -> NullSpaceFitResult:
    try:
        return null_space_fit(
            k_edit,
            r_target,
            k_preserve,
            lam=lam,
            auto_loo=auto_loo,
            max_null_drift=max_null_drift,
            eps=eps,
            exact_null=exact_null,
        )
    except FeedbackError as exc:
        raise _translate_fb_error(exc) from None


def _call_verify_weight_gap(orig: torch.Tensor, updated: torch.Tensor) -> WeightGapCertificate:
    try:
        return verify_weight_gap(orig, updated)
    except ClaimError as exc:
        code = "xfer.overflow" if exc.code == "claim.overflow" else "xfer.invalid"
        raise XferError(str(exc), code=code) from None


def _parse_keys_and_targets(
    k_raw: Any,
    h_curr_raw: Any,
    h_donor_raw: Any,
    *,
    d_in: int,
    d_out: int,
    multi_phrasing_average: bool,
    phrasing_groups: Sequence[int] | None,
    layer_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate and optionally multi-phrasing-average ``(K_edit, H_curr, H_donor)``."""
    k_arr = _to_f64_array(k_raw, f"layer[{layer_idx}].K_edit")
    h_curr = _to_f64_array(h_curr_raw, f"layer[{layer_idx}].H_curr")
    h_donor = _to_f64_array(h_donor_raw, f"aligned_donor_targets[{layer_idx}]")

    if k_arr.ndim == 3:
        if h_curr.ndim != 3 or h_donor.ndim != 3:
            raise XferError(
                f"layer {layer_idx}: 3-D K_edit requires 3-D H_curr and aligned_donor_targets",
                code="xfer.shape_mismatch",
            )
        if k_arr.shape[0] != d_in or h_curr.shape[0] != d_out or h_donor.shape[0] != d_out:
            raise XferError(
                f"layer {layer_idx}: dimension mismatch for 3-D tensors "
                f"(K={k_arr.shape}, H_curr={h_curr.shape}, H_donor={h_donor.shape}, "
                f"expected d_in={d_in}, d_out={d_out})",
                code="xfer.shape_mismatch",
            )
        if k_arr.shape[1:] != h_curr.shape[1:] or k_arr.shape[1:] != h_donor.shape[1:]:
            raise XferError(
                f"layer {layer_idx}: trailing (n_facts, n_phrasings) shapes must match",
                code="xfer.shape_mismatch",
            )
        if multi_phrasing_average:
            k_2d = _safe_mean(k_arr, axis=2)
            hc_2d = _safe_mean(h_curr, axis=2)
            hd_2d = _safe_mean(h_donor, axis=2)
        else:
            n_tot = int(k_arr.shape[1] * k_arr.shape[2])
            k_2d = k_arr.reshape(d_in, n_tot)
            hc_2d = h_curr.reshape(d_out, n_tot)
            hd_2d = h_donor.reshape(d_out, n_tot)
        return (
            np.ascontiguousarray(k_2d, dtype=np.float64),
            np.ascontiguousarray(hc_2d, dtype=np.float64),
            np.ascontiguousarray(hd_2d, dtype=np.float64),
        )

    if k_arr.ndim != 2 or h_curr.ndim != 2 or h_donor.ndim != 2:
        raise XferError(
            f"layer {layer_idx}: K_edit, H_curr, and aligned_donor_targets must be 2-D or 3-D",
            code="xfer.invalid",
        )
    if k_arr.shape[0] != d_in:
        raise XferError(
            f"layer {layer_idx}: K_edit rows ({k_arr.shape[0]}) != d_in ({d_in})",
            code="xfer.shape_mismatch",
        )
    if h_curr.shape[0] != d_out or h_donor.shape[0] != d_out:
        raise XferError(
            f"layer {layer_idx}: H_curr/aligned_donor_targets rows must equal d_out ({d_out})",
            code="xfer.shape_mismatch",
        )
    m = int(k_arr.shape[1])
    if int(h_curr.shape[1]) != m or int(h_donor.shape[1]) != m:
        raise XferError(
            f"layer {layer_idx}: column count mismatch between K_edit ({m}), "
            f"H_curr ({h_curr.shape[1]}), and aligned_donor_targets ({h_donor.shape[1]})",
            code="xfer.shape_mismatch",
        )

    if phrasing_groups is not None and multi_phrasing_average:
        if isinstance(phrasing_groups, str | bytes) or not isinstance(phrasing_groups, Sequence):
            raise XferError("phrasing_groups must be a sequence of ints", code="xfer.invalid")
        if len(phrasing_groups) != m:
            raise XferError(
                f"phrasing_groups length ({len(phrasing_groups)}) != columns ({m})",
                code="xfer.shape_mismatch",
            )
        groups = [_check_int(g, f"phrasing_groups[{i}]") for i, g in enumerate(phrasing_groups)]
        order: list[int] = []
        buckets: dict[int, list[int]] = {}
        for col_idx, g in enumerate(groups):
            if g not in buckets:
                order.append(g)
                buckets[g] = []
            buckets[g].append(col_idx)
        n_g = len(order)
        k_avg = np.empty((d_in, n_g), dtype=np.float64)
        hc_avg = np.empty((d_out, n_g), dtype=np.float64)
        hd_avg = np.empty((d_out, n_g), dtype=np.float64)
        for out_col, g in enumerate(order):
            cols = buckets[g]
            k_avg[:, out_col] = _safe_mean(k_arr[:, cols], axis=1)
            hc_avg[:, out_col] = _safe_mean(h_curr[:, cols], axis=1)
            hd_avg[:, out_col] = _safe_mean(h_donor[:, cols], axis=1)
        return k_avg, hc_avg, hd_avg

    return k_arr, h_curr, h_donor


def _make_derangement(n: int, seed: int) -> tuple[int, ...]:
    """Build a deterministic permutation with zero fixed points whenever ``n >= 2``."""
    if n <= 1:
        return tuple(range(n))
    rng = np.random.default_rng(seed)
    # Sattolo's algorithm produces a single uniform random n-cycle (strictly no fixed points)
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    return tuple(perm)


# --------------------------------------------------------------------------- 1. Sequential Imprint


@dataclass(frozen=True)
class LayerImprintRecord:
    """Per-layer null-space imprint diagnostics and exact dyadic weight gap."""

    layer_index: int
    d_out: int
    d_in: int
    n_edit_keys: int
    n_background_keys: int
    protected_rank: int
    edit_rank_consumed: int
    initial_null_dim: int
    remaining_null_dim: int
    capacity_consumed_fraction: float
    edit_residual_fro: float
    edit_relative_residual: float
    preserve_drift_fro: float
    preserve_drift_max: float
    used_exact_null_projection: bool
    chosen_lam: float
    chosen_eps: float
    weight_gap: WeightGapCertificate

    def to_json(self) -> dict[str, Any]:
        return {
            "capacity_consumed_fraction": self.capacity_consumed_fraction,
            "chosen_eps": self.chosen_eps,
            "chosen_lam": self.chosen_lam,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "edit_rank_consumed": self.edit_rank_consumed,
            "edit_relative_residual": self.edit_relative_residual,
            "edit_residual_fro": self.edit_residual_fro,
            "initial_null_dim": self.initial_null_dim,
            "layer_index": self.layer_index,
            "n_background_keys": self.n_background_keys,
            "n_edit_keys": self.n_edit_keys,
            "preserve_drift_fro": self.preserve_drift_fro,
            "preserve_drift_max": self.preserve_drift_max,
            "protected_rank": self.protected_rank,
            "remaining_null_dim": self.remaining_null_dim,
            "used_exact_null_projection": self.used_exact_null_projection,
            "weight_gap": self.weight_gap.to_json(),
        }


@dataclass(frozen=True)
class ImprintResult:
    """Result of sequential Woodbury null-space trajectory imprinting across a layer band."""

    updated_layers: tuple[torch.Tensor, ...]
    delta_weights: tuple[torch.Tensor, ...]
    layer_records: tuple[LayerImprintRecord, ...]
    total_edit_residual_fro: float
    total_preserve_drift_fro: float
    min_remaining_null_dim: int
    max_capacity_consumed_fraction: float
    imprint_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "imprint_digest": self.imprint_digest,
            "layer_records": [r.to_json() for r in self.layer_records],
            "max_capacity_consumed_fraction": self.max_capacity_consumed_fraction,
            "min_remaining_null_dim": self.min_remaining_null_dim,
            "total_edit_residual_fro": self.total_edit_residual_fro,
            "total_preserve_drift_fro": self.total_preserve_drift_fro,
        }


def _run_sequential_imprint(
    recipient_layers: Sequence[Any],
    layer_keys_fn: Callable[[int, Sequence[torch.Tensor]], tuple[Any, Any]],
    aligned_donor_targets: Sequence[Any],
    background_keys_per_layer: Sequence[Any],
    *,
    auto_loo: bool,
    lam: float,
    max_null_drift: float | None,
    multi_phrasing_average: bool,
    phrasing_groups: Sequence[int] | None,
    eps: float,
    mutate_in_place: bool,
    max_background_probes: int | None,
    residual_permutation: Sequence[int] | None,
) -> ImprintResult:
    if isinstance(recipient_layers, str | bytes) or not isinstance(recipient_layers, Sequence):
        raise XferError(
            "recipient_layers must be a non-empty sequence of 2-D weights", code="xfer.invalid"
        )
    if not callable(layer_keys_fn):
        raise XferError("layer_keys_fn must be callable", code="xfer.invalid")
    if isinstance(aligned_donor_targets, str | bytes) or not isinstance(
        aligned_donor_targets, Sequence
    ):
        raise XferError(
            "aligned_donor_targets must be a sequence matching recipient_layers",
            code="xfer.invalid",
        )
    if isinstance(background_keys_per_layer, str | bytes) or not isinstance(
        background_keys_per_layer, Sequence
    ):
        raise XferError(
            "background_keys_per_layer must be a sequence matching recipient_layers",
            code="xfer.invalid",
        )

    n_layers = len(recipient_layers)
    if n_layers < 1:
        raise XferError("recipient_layers must be non-empty", code="xfer.invalid")
    if len(aligned_donor_targets) != n_layers:
        raise XferError(
            f"aligned_donor_targets length ({len(aligned_donor_targets)}) != "
            f"recipient_layers length ({n_layers})",
            code="xfer.shape_mismatch",
        )
    if len(background_keys_per_layer) != n_layers:
        raise XferError(
            f"background_keys_per_layer length ({len(background_keys_per_layer)}) != "
            f"recipient_layers length ({n_layers})",
            code="xfer.shape_mismatch",
        )

    _check_bool(auto_loo, "auto_loo")
    _check_bool(multi_phrasing_average, "multi_phrasing_average")
    _check_bool(mutate_in_place, "mutate_in_place")
    lam_f = _check_nonneg_float(lam, "lam")
    eps_f = _check_pos_float(eps, "eps")
    max_drift_f = (
        None if max_null_drift is None else _check_nonneg_float(max_null_drift, "max_null_drift")
    )
    max_bg_k = (
        None
        if max_background_probes is None
        else _check_int(max_background_probes, "max_background_probes", min_value=1)
    )

    # Validate and clone all layers to float64 tensors without mutating caller inputs
    orig_tensors: list[torch.Tensor] = []
    working_layers: list[torch.Tensor] = []
    for idx, layer in enumerate(recipient_layers):
        mat = _as_2d_matrix(layer, f"recipient_layers[{idx}]", min_rows=1, min_cols=1)
        t_copy = torch.from_numpy(mat.copy()).to(torch.float64)
        orig_tensors.append(t_copy)
        working_layers.append(t_copy.clone())

    delta_list: list[torch.Tensor] = []
    records: list[LayerImprintRecord] = []

    with torch.no_grad():
        for l_idx in range(n_layers):
            w_orig = orig_tensors[l_idx]
            d_out, d_in = int(w_orig.shape[0]), int(w_orig.shape[1])

            # Pass cloned snapshot of current working_layers so layer_keys_fn cannot corrupt state
            snapshot = tuple(w.clone() for w in working_layers)
            fn_out = layer_keys_fn(l_idx, snapshot)
            if not isinstance(fn_out, tuple) or len(fn_out) != 2:
                raise XferError(
                    f"layer_keys_fn({l_idx}, ...) must return a 2-tuple (K_edit, H_curr)",
                    code="xfer.invalid",
                )
            k_edit, h_curr, h_donor = _parse_keys_and_targets(
                fn_out[0],
                fn_out[1],
                aligned_donor_targets[l_idx],
                d_in=d_in,
                d_out=d_out,
                multi_phrasing_average=multi_phrasing_average,
                phrasing_groups=phrasing_groups,
                layer_idx=l_idx,
            )

            k_bg = _as_2d_matrix(
                background_keys_per_layer[l_idx],
                f"background_keys_per_layer[{l_idx}]",
                min_rows=1,
                allow_zero_cols=True,
            )
            if int(k_bg.shape[0]) != d_in:
                raise XferError(
                    f"background_keys_per_layer[{l_idx}] rows ({k_bg.shape[0]}) != d_in ({d_in})",
                    code="xfer.shape_mismatch",
                )

            if max_bg_k is not None and int(k_bg.shape[1]) > max_bg_k:
                try:
                    plan = select_active_probes_d_optimal(k_bg.T, k=max_bg_k)
                    k_bg = np.ascontiguousarray(k_bg[:, list(plan.selected_indices)])
                except FeedbackError as exc:
                    raise _translate_fb_error(exc) from None

            r_l = _safe_subtract(h_donor, h_curr)
            if residual_permutation is not None:
                if len(residual_permutation) != int(r_l.shape[1]):
                    raise XferError(
                        f"residual_permutation length ({len(residual_permutation)}) != "
                        f"fact columns ({r_l.shape[1]})",
                        code="xfer.shape_mismatch",
                    )
                r_l = np.ascontiguousarray(r_l[:, list(residual_permutation)], dtype=np.float64)

            ns = _call_null_space_fit(
                k_edit,
                r_l,
                k_bg,
                lam=lam_f,
                auto_loo=auto_loo,
                max_null_drift=max_drift_f,
                eps=eps_f,
            )

            w_new = _safe_add_tensors(w_orig, ns.delta_w)
            w_gap = _call_verify_weight_gap(w_orig, w_new)

            # Compute exact null-space capacity consumption after imprinting K_edit
            # without amplifying O(eps) projection roundoff into spurious full rank.
            q_bg = _orthonormal_col_basis(k_bg)
            protected_rank = d_in - ns.null_projection_rank
            if q_bg.shape[1] >= d_in or ns.null_projection_rank == 0:
                edit_rank_consumed = 0
            elif q_bg.shape[1] > 0:
                k_e_max = float(np.max(np.abs(k_edit)))
                if k_e_max > 0.0:
                    sc_e = _pow2_scale(k_e_max)
                    ke_u = k_edit / sc_e
                    s_ke = np.linalg.svd(ke_u, compute_uv=False)
                    s_ke_max = float(s_ke[0]) if s_ke.size > 0 else 0.0
                    k_perp = ke_u - q_bg @ (q_bg.T @ ke_u)
                    s_perp = np.linalg.svd(k_perp, compute_uv=False)
                    tol = (
                        max(d_in, int(k_edit.shape[1]), int(k_bg.shape[1]))
                        * 16.0
                        * _F64_EPS
                        * s_ke_max
                    )
                    edit_rank_consumed = min(ns.null_projection_rank, int(np.sum(s_perp > tol)))
                else:
                    edit_rank_consumed = 0
            else:
                edit_rank_consumed = min(ns.null_projection_rank, _numerical_rank(k_edit))

            remaining_null_dim = max(0, ns.null_projection_rank - edit_rank_consumed)
            cap_frac = _canonical_zero(float(d_in - remaining_null_dim) / float(d_in))

            working_layers[l_idx] = w_new
            delta_list.append(ns.delta_w.clone())
            records.append(
                LayerImprintRecord(
                    layer_index=l_idx,
                    d_out=d_out,
                    d_in=d_in,
                    n_edit_keys=int(k_edit.shape[1]),
                    n_background_keys=int(k_bg.shape[1]),
                    protected_rank=protected_rank,
                    edit_rank_consumed=edit_rank_consumed,
                    initial_null_dim=ns.null_projection_rank,
                    remaining_null_dim=remaining_null_dim,
                    capacity_consumed_fraction=cap_frac,
                    edit_residual_fro=ns.edit_residual_fro,
                    edit_relative_residual=ns.edit_relative_residual,
                    preserve_drift_fro=ns.preserve_drift_fro,
                    preserve_drift_max=ns.preserve_drift_max,
                    used_exact_null_projection=ns.used_exact_null_projection,
                    chosen_lam=ns.lam,
                    chosen_eps=ns.eps,
                    weight_gap=w_gap,
                )
            )

        if mutate_in_place:
            for orig_obj, updated in zip(recipient_layers, working_layers, strict=True):
                if isinstance(orig_obj, torch.Tensor):
                    orig_obj.copy_(updated.to(dtype=orig_obj.dtype, device=orig_obj.device))
                elif isinstance(orig_obj, np.ndarray) and orig_obj.flags.writeable:
                    orig_obj[...] = updated.numpy().astype(orig_obj.dtype, copy=False)

    edit_arr = np.asarray([r.edit_residual_fro for r in records], dtype=np.float64)
    pres_arr = np.asarray([r.preserve_drift_fro for r in records], dtype=np.float64)
    total_edit_res = _safe_fro_norm(edit_arr)
    total_pres_drift = _safe_fro_norm(pres_arr)
    if not (math.isfinite(total_edit_res) and math.isfinite(total_pres_drift)):
        raise XferError("imprint aggregate norm overflowed float64", code="xfer.overflow")

    min_rem_null = min(r.remaining_null_dim for r in records)
    max_cap_frac = max(r.capacity_consumed_fraction for r in records)
    digest = canonical_digest(
        {
            "layer_records": [r.to_json() for r in records],
            "max_capacity_consumed_fraction": max_cap_frac,
            "min_remaining_null_dim": min_rem_null,
            "total_edit_residual_fro": total_edit_res,
            "total_preserve_drift_fro": total_pres_drift,
        }
    )

    return ImprintResult(
        updated_layers=tuple(w.clone() for w in working_layers),
        delta_weights=tuple(delta_list),
        layer_records=tuple(records),
        total_edit_residual_fro=total_edit_res,
        total_preserve_drift_fro=total_pres_drift,
        min_remaining_null_dim=min_rem_null,
        max_capacity_consumed_fraction=max_cap_frac,
        imprint_digest=digest,
    )


def imprint_trajectory_into_layers(
    recipient_layers: Sequence[Any],
    layer_keys_fn: Callable[[int, Sequence[torch.Tensor]], tuple[Any, Any]],
    aligned_donor_targets: Sequence[Any],
    background_keys_per_layer: Sequence[Any],
    *,
    auto_loo: bool = True,
    lam: float = 1.0,
    max_null_drift: float | None = None,
    multi_phrasing_average: bool = True,
    phrasing_groups: Sequence[int] | None = None,
    eps: float = 1e-8,
    seed: int = 0,
    mutate_in_place: bool = False,
    max_background_probes: int | None = None,
) -> ImprintResult:
    """Sequentially imprint aligned donor trajectory targets across a contiguous layer band.

    Walks ``l = 0 .. L - 1``, recomputing the propagated remaining residual
    ``R_l = h_hat_donor^(l) - h_curr^(l)`` after each earlier layer's closed-form null-space
    update via :func:`arah.fb.solvers.null_space_fit`, and certifying every layer's exact
    dyadic perturbation via :func:`arah.claim.two_layer.verify_weight_gap`.
    """
    _check_int(seed, "seed", min_value=0)
    return _run_sequential_imprint(
        recipient_layers,
        layer_keys_fn,
        aligned_donor_targets,
        background_keys_per_layer,
        auto_loo=auto_loo,
        lam=lam,
        max_null_drift=max_null_drift,
        multi_phrasing_average=multi_phrasing_average,
        phrasing_groups=phrasing_groups,
        eps=eps,
        mutate_in_place=mutate_in_place,
        max_background_probes=max_background_probes,
        residual_permutation=None,
    )


# --------------------------------------------------------------------------- 2. Shuffled Control


@dataclass(frozen=True)
class ShuffledControlResult:
    """Mandatory shuffled-target (``R -> R_pi``) dark-memory vs strict-absence control result."""

    seed: int
    permutation: tuple[int, ...]
    n_facts: int
    baseline_recovery: float
    imprinted_recovery: float
    shuffled_control_recovery: float
    dark_memory_recovery: float
    strictly_absent_recovery: float
    e_value: float
    e_process_rejected: bool
    alpha: float
    true_imprint: ImprintResult
    shuffled_imprint: ImprintResult
    control_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "baseline_recovery": self.baseline_recovery,
            "control_digest": self.control_digest,
            "dark_memory_recovery": self.dark_memory_recovery,
            "e_process_rejected": self.e_process_rejected,
            "e_value": self.e_value,
            "imprinted_recovery": self.imprinted_recovery,
            "n_facts": self.n_facts,
            "permutation": list(self.permutation),
            "seed": self.seed,
            "shuffled_control_recovery": self.shuffled_control_recovery,
            "shuffled_imprint_digest": self.shuffled_imprint.imprint_digest,
            "strictly_absent_recovery": self.strictly_absent_recovery,
            "true_imprint_digest": self.true_imprint.imprint_digest,
        }


def _default_per_fact_recovery(
    layers: Sequence[torch.Tensor],
    layer_keys_fn: Callable[[int, Sequence[torch.Tensor]], tuple[Any, Any]],
    final_donor_target: NDArray[np.float64],
    base_err_norms: NDArray[np.float64],
    *,
    last_idx: int,
    d_in: int,
    d_out: int,
    multi_phrasing_average: bool,
    phrasing_groups: Sequence[int] | None,
) -> list[float]:
    fn_out = layer_keys_fn(last_idx, tuple(w.clone() for w in layers))
    _, h_curr, h_donor = _parse_keys_and_targets(
        fn_out[0],
        fn_out[1],
        final_donor_target,
        d_in=d_in,
        d_out=d_out,
        multi_phrasing_average=multi_phrasing_average,
        phrasing_groups=phrasing_groups,
        layer_idx=last_idx,
    )
    diff = _safe_subtract(h_donor, h_curr)
    scores: list[float] = []
    for j in range(int(diff.shape[1])):
        err_j = _safe_fro_norm(diff[:, j])
        denom = float(base_err_norms[j])
        if denom <= 0.0:
            score = 1.0 if err_j == 0.0 else 0.0
        else:
            score = min(1.0, max(0.0, 1.0 - (err_j / denom)))
        scores.append(_canonical_zero(score))
    return scores


def run_shuffled_imprint_control(
    recipient_layers: Sequence[Any],
    layer_keys_fn: Callable[[int, Sequence[torch.Tensor]], tuple[Any, Any]],
    aligned_donor_targets: Sequence[Any],
    background_keys_per_layer: Sequence[Any],
    *,
    eval_fn: Callable[[Sequence[torch.Tensor]], Sequence[float]] | None = None,
    auto_loo: bool = True,
    lam: float = 1.0,
    max_null_drift: float | None = None,
    multi_phrasing_average: bool = True,
    phrasing_groups: Sequence[int] | None = None,
    eps: float = 1e-8,
    seed: int = 0,
    alpha: float = 0.05,
    max_background_probes: int | None = None,
) -> ShuffledControlResult:
    """Run true trajectory imprinting alongside a deranged shuffled-target control ``R -> R_pi``.

    Separates non-specific dark-memory elicitation (``dark_memory_recovery``) from genuine
    fact-specific transfer (``strictly_absent_recovery``) and gates the paired per-fact
    difference with an anytime-valid GRAPA e-process (:func:`arah.eval.sequential.grapa_eprocess`).
    """
    seed_i = _check_int(seed, "seed", min_value=0)
    alpha_f = _check_pos_float(alpha, "alpha")
    if alpha_f >= 1.0:
        raise XferError(f"alpha must lie in (0, 1), got {alpha_f!r}", code="xfer.invalid")
    if eval_fn is not None and not callable(eval_fn):
        raise XferError("eval_fn must be callable or None", code="xfer.invalid")

    true_res = _run_sequential_imprint(
        recipient_layers,
        layer_keys_fn,
        aligned_donor_targets,
        background_keys_per_layer,
        auto_loo=auto_loo,
        lam=lam,
        max_null_drift=max_null_drift,
        multi_phrasing_average=multi_phrasing_average,
        phrasing_groups=phrasing_groups,
        eps=eps,
        mutate_in_place=False,
        max_background_probes=max_background_probes,
        residual_permutation=None,
    )

    n_facts = true_res.layer_records[-1].n_edit_keys
    if n_facts < 2:
        raise XferError(
            "run_shuffled_imprint_control requires at least 2 facts to construct a derangement",
            code="xfer.invalid",
        )
    perm = _make_derangement(n_facts, seed_i)

    shuf_res = _run_sequential_imprint(
        recipient_layers,
        layer_keys_fn,
        aligned_donor_targets,
        background_keys_per_layer,
        auto_loo=auto_loo,
        lam=lam,
        max_null_drift=max_null_drift,
        multi_phrasing_average=multi_phrasing_average,
        phrasing_groups=phrasing_groups,
        eps=eps,
        mutate_in_place=False,
        max_background_probes=max_background_probes,
        residual_permutation=perm,
    )

    base_tensors = tuple(
        torch.from_numpy(_as_2d_matrix(w, f"recipient_layers[{i}]").copy()).to(torch.float64)
        for i, w in enumerate(recipient_layers)
    )

    if eval_fn is not None:
        base_scores = _validate_eval_fn_scores(
            eval_fn(tuple(w.clone() for w in base_tensors)), "eval_fn(base)"
        )
        imp_scores = _validate_eval_fn_scores(
            eval_fn(tuple(w.clone() for w in true_res.updated_layers)), "eval_fn(imprinted)"
        )
        shuf_scores = _validate_eval_fn_scores(
            eval_fn(tuple(w.clone() for w in shuf_res.updated_layers)), "eval_fn(shuffled)"
        )
        if not (len(base_scores) == len(imp_scores) == len(shuf_scores)) or not base_scores:
            raise XferError(
                "eval_fn must return matching non-empty score sequences for "
                "base, imprinted, and shuffled layers",
                code="xfer.shape_mismatch",
            )
    else:
        last_idx = len(base_tensors) - 1
        d_out_last, d_in_last = (
            int(base_tensors[last_idx].shape[0]),
            int(base_tensors[last_idx].shape[1]),
        )
        fn_base = layer_keys_fn(last_idx, tuple(w.clone() for w in base_tensors))
        _, h_base_last, h_donor_last = _parse_keys_and_targets(
            fn_base[0],
            fn_base[1],
            aligned_donor_targets[last_idx],
            d_in=d_in_last,
            d_out=d_out_last,
            multi_phrasing_average=multi_phrasing_average,
            phrasing_groups=phrasing_groups,
            layer_idx=last_idx,
        )
        base_diff = _safe_subtract(h_donor_last, h_base_last)
        base_err_norms = np.asarray(
            [_safe_fro_norm(base_diff[:, j]) for j in range(int(base_diff.shape[1]))],
            dtype=np.float64,
        )
        base_scores = [0.0] * int(base_diff.shape[1])
        imp_scores = _default_per_fact_recovery(
            true_res.updated_layers,
            layer_keys_fn,
            aligned_donor_targets[last_idx],
            base_err_norms,
            last_idx=last_idx,
            d_in=d_in_last,
            d_out=d_out_last,
            multi_phrasing_average=multi_phrasing_average,
            phrasing_groups=phrasing_groups,
        )
        shuf_scores = _default_per_fact_recovery(
            shuf_res.updated_layers,
            layer_keys_fn,
            aligned_donor_targets[last_idx],
            base_err_norms,
            last_idx=last_idx,
            d_in=d_in_last,
            d_out=d_out_last,
            multi_phrasing_average=multi_phrasing_average,
            phrasing_groups=phrasing_groups,
        )

    n_eval = len(imp_scores)
    base_rec = _canonical_zero(math.fsum(base_scores) / float(n_eval))
    imp_rec = _canonical_zero(math.fsum(imp_scores) / float(n_eval))
    shuf_rec = _canonical_zero(math.fsum(shuf_scores) / float(n_eval))
    dark_rec = _canonical_zero(max(0.0, shuf_rec - base_rec))
    strict_rec = _canonical_zero(max(0.0, imp_rec - shuf_rec))

    deltas = [float(a - b) for a, b in zip(imp_scores, shuf_scores, strict=True)]
    try:
        ep = grapa_eprocess(
            deltas, alpha=alpha_f, mu0=0.0, low=-1.0, high=1.0, record_history=False
        )
    except EvalError as exc:
        raise XferError(str(exc), code="xfer.invalid") from None
    e_val = ep.e_value if math.isfinite(ep.e_value) else float(math.exp(min(ep.log_e_value, 700.0)))

    digest = canonical_digest(
        {
            "alpha": alpha_f,
            "baseline_recovery": base_rec,
            "dark_memory_recovery": dark_rec,
            "e_process_rejected": ep.rejected,
            "e_value": _canonical_zero(e_val),
            "imprinted_recovery": imp_rec,
            "n_facts": n_facts,
            "permutation": list(perm),
            "seed": seed_i,
            "shuffled_control_recovery": shuf_rec,
            "shuffled_imprint_digest": shuf_res.imprint_digest,
            "strictly_absent_recovery": strict_rec,
            "true_imprint_digest": true_res.imprint_digest,
        }
    )

    return ShuffledControlResult(
        seed=seed_i,
        permutation=perm,
        n_facts=n_facts,
        baseline_recovery=base_rec,
        imprinted_recovery=imp_rec,
        shuffled_control_recovery=shuf_rec,
        dark_memory_recovery=dark_rec,
        strictly_absent_recovery=strict_rec,
        e_value=_canonical_zero(e_val),
        e_process_rejected=ep.rejected,
        alpha=alpha_f,
        true_imprint=true_res,
        shuffled_imprint=shuf_res,
        control_digest=digest,
    )


# --------------------------------------------------------------------------- 3. Capacity Curve


@dataclass(frozen=True)
class PreservationPlasticityPoint:
    """Single point on the finite-capacity preservation-plasticity Pareto frontier."""

    lam: float
    protected_rank: int
    remaining_null_dim: int
    null_space_saturated: bool
    new_fact_error: float
    new_fact_relative_error: float
    anchor_drift: float
    unseen_input_drift: float | None
    delta_w_fro: float

    def to_json(self) -> dict[str, Any]:
        return {
            "anchor_drift": self.anchor_drift,
            "delta_w_fro": self.delta_w_fro,
            "lam": self.lam,
            "new_fact_error": self.new_fact_error,
            "new_fact_relative_error": self.new_fact_relative_error,
            "null_space_saturated": self.null_space_saturated,
            "protected_rank": self.protected_rank,
            "remaining_null_dim": self.remaining_null_dim,
            "unseen_input_drift": self.unseen_input_drift,
        }


@dataclass(frozen=True)
class PreservationPlasticityCurve:
    """Full preservation-plasticity curve quantifying finite null-space capacity."""

    d_in: int
    d_out: int
    n_edit_keys: int
    n_anchor_keys: int
    n_unseen_keys: int
    full_anchor_rank: int
    full_remaining_null_dim: int
    null_space_saturated: bool
    points: tuple[PreservationPlasticityPoint, ...]
    curve_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "curve_digest": self.curve_digest,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "full_anchor_rank": self.full_anchor_rank,
            "full_remaining_null_dim": self.full_remaining_null_dim,
            "n_anchor_keys": self.n_anchor_keys,
            "n_edit_keys": self.n_edit_keys,
            "n_unseen_keys": self.n_unseen_keys,
            "null_space_saturated": self.null_space_saturated,
            "points": [p.to_json() for p in self.points],
        }


def preservation_plasticity_curve(
    K_edit: Any,
    R_target: Any,
    K_anchors: Any,
    *,
    K_unseen: Any | None = None,
    lam_values: Sequence[float] = (0.0, 1e-3, 1e-1, 1.0, 1e2, 1e4),
    protected_ranks: Sequence[int] | None = None,
    eps: float = 1e-8,
) -> PreservationPlasticityCurve:
    """Quantify finite null-space capacity by sweeping ``lam_values`` and/or ``protected_ranks``.

    Reports exact ``protected_rank``, ``remaining_null_dim = max(0, d_in - protected_rank)``,
    ``null_space_saturated`` (when protected keys span full row rank so exact ``DeltaW K_0 = 0``
    forces ``DeltaW = 0``), ``new_fact_error``, ``anchor_drift``, and ``unseen_input_drift``
    separately.
    """
    k_e = _as_2d_matrix(K_edit, "K_edit", min_rows=1, min_cols=1)
    r_t = _as_2d_matrix(R_target, "R_target", min_rows=1, min_cols=1)
    k_a = _as_2d_matrix(K_anchors, "K_anchors", min_rows=1, allow_zero_cols=True)

    d_in, m_edit = int(k_e.shape[0]), int(k_e.shape[1])
    d_out, m_r = int(r_t.shape[0]), int(r_t.shape[1])
    if m_r != m_edit:
        raise XferError(
            f"R_target columns ({m_r}) must match K_edit columns ({m_edit})",
            code="xfer.shape_mismatch",
        )
    if int(k_a.shape[0]) != d_in:
        raise XferError(
            f"K_anchors rows ({k_a.shape[0]}) must match K_edit rows ({d_in})",
            code="xfer.shape_mismatch",
        )

    k_u: NDArray[np.float64] | None = None
    if K_unseen is not None:
        k_u = _as_2d_matrix(K_unseen, "K_unseen", min_rows=1, min_cols=1)
        if int(k_u.shape[0]) != d_in:
            raise XferError(
                f"K_unseen rows ({k_u.shape[0]}) must match K_edit rows ({d_in})",
                code="xfer.shape_mismatch",
            )

    eps_f = _check_pos_float(eps, "eps")
    if isinstance(lam_values, str | bytes) or not isinstance(lam_values, Sequence):
        raise XferError("lam_values must be a non-empty sequence of floats", code="xfer.invalid")
    lams = [_check_nonneg_float(v, f"lam_values[{i}]") for i, v in enumerate(lam_values)]
    if not lams:
        raise XferError("lam_values must be non-empty", code="xfer.invalid")

    # Compute thin SVD of K_anchors with power-of-2 scaling for rank inspection / truncation
    m_anc = int(k_a.shape[1])
    if m_anc == 0 or float(np.max(np.abs(k_a))) == 0.0:
        full_rank = 0
        u_anc = np.zeros((d_in, 0), dtype=np.float64)
        s_anc_u = np.zeros(0, dtype=np.float64)
        sc_anc = 1.0
    else:
        sc_anc = _pow2_scale(float(np.max(np.abs(k_a))))
        u_anc, s_anc_u, _ = np.linalg.svd(k_a / sc_anc, full_matrices=False)
        s_max = float(s_anc_u[0]) if s_anc_u.size > 0 else 0.0
        tol = max(d_in, m_anc) * _F64_EPS * s_max if s_max > 0.0 else 0.0
        full_rank = int(np.sum(s_anc_u > tol))

    full_rem = max(0, d_in - full_rank)
    full_sat = full_rem == 0

    if protected_ranks is None:
        rank_targets: list[tuple[int, NDArray[np.float64]]] = [(full_rank, k_a)]
    else:
        if isinstance(protected_ranks, str | bytes) or not isinstance(protected_ranks, Sequence):
            raise XferError(
                "protected_ranks must be a non-empty sequence of ints", code="xfer.invalid"
            )
        ranks_checked = [
            _check_int(r, f"protected_ranks[{i}]", min_value=0, max_value=full_rank)
            for i, r in enumerate(protected_ranks)
        ]
        if not ranks_checked:
            raise XferError("protected_ranks must be non-empty", code="xfer.invalid")
        rank_targets = []
        for r in ranks_checked:
            if r == 0:
                k_r = np.zeros((d_in, 0), dtype=np.float64)
            else:
                k_r = (u_anc[:, :r] * s_anc_u[:r][None, :]) * sc_anc
            rank_targets.append((r, k_r))

    points: list[PreservationPlasticityPoint] = []
    for p_rank, k_prot in rank_targets:
        rem_null = max(0, d_in - p_rank)
        is_sat = rem_null == 0
        for lam_val in lams:
            ns = _call_null_space_fit(
                k_e,
                r_t,
                k_prot,
                lam=lam_val,
                auto_loo=False,
                max_null_drift=None,
                eps=eps_f,
                exact_null=False,
            )
            dw_np = ns.delta_w.numpy()
            dw_fro = _safe_fro_norm(dw_np)
            if not math.isfinite(dw_fro):
                raise XferError(
                    "preservation_plasticity_curve delta_w norm overflowed float64",
                    code="xfer.overflow",
                )
            unseen_drift: float | None = None
            if k_u is not None:
                u_pred = _safe_matmul(dw_np, k_u)
                unseen_drift = _safe_fro_norm(u_pred)
                if not math.isfinite(unseen_drift):
                    raise XferError("unseen_input_drift overflowed float64", code="xfer.overflow")
            points.append(
                PreservationPlasticityPoint(
                    lam=_canonical_zero(lam_val),
                    protected_rank=p_rank,
                    remaining_null_dim=rem_null,
                    null_space_saturated=is_sat,
                    new_fact_error=ns.edit_residual_fro,
                    new_fact_relative_error=ns.edit_relative_residual,
                    anchor_drift=ns.preserve_drift_fro,
                    unseen_input_drift=unseen_drift,
                    delta_w_fro=dw_fro,
                )
            )

    digest = canonical_digest(
        {
            "d_in": d_in,
            "d_out": d_out,
            "full_anchor_rank": full_rank,
            "full_remaining_null_dim": full_rem,
            "n_anchor_keys": m_anc,
            "n_edit_keys": m_edit,
            "n_unseen_keys": 0 if k_u is None else int(k_u.shape[1]),
            "null_space_saturated": full_sat,
            "points": [p.to_json() for p in points],
        }
    )

    return PreservationPlasticityCurve(
        d_in=d_in,
        d_out=d_out,
        n_edit_keys=m_edit,
        n_anchor_keys=m_anc,
        n_unseen_keys=0 if k_u is None else int(k_u.shape[1]),
        full_anchor_rank=full_rank,
        full_remaining_null_dim=full_rem,
        null_space_saturated=full_sat,
        points=tuple(points),
        curve_digest=digest,
    )


# --------------------------------------------------------------------------- 4. Strict Absence


@dataclass(frozen=True)
class FreshFactSpec:
    """Post-freeze deterministic novel key-value fact sealed after recipient checkpoint freeze."""

    fact_id: str
    entity_key: str
    relation: str
    target_value: str
    key_vector: NDArray[np.float64]
    target_vector: NDArray[np.float64]
    recipient_checkpoint_digest: str
    post_freeze_nonce: str
    fact_digest: str

    def __post_init__(self) -> None:
        _check_str(self.fact_id, "FreshFactSpec.fact_id")
        _check_str(self.entity_key, "FreshFactSpec.entity_key")
        _check_str(self.relation, "FreshFactSpec.relation")
        _check_str(self.target_value, "FreshFactSpec.target_value")
        _check_hex64(self.recipient_checkpoint_digest, "FreshFactSpec.recipient_checkpoint_digest")
        _check_str(self.post_freeze_nonce, "FreshFactSpec.post_freeze_nonce")
        _check_str(self.fact_digest, "FreshFactSpec.fact_digest")
        object.__setattr__(self, "key_vector", _freeze_array(self.key_vector))
        object.__setattr__(self, "target_vector", _freeze_array(self.target_vector))

    def to_json(self) -> dict[str, Any]:
        return {
            "entity_key": self.entity_key,
            "fact_digest": self.fact_digest,
            "fact_id": self.fact_id,
            "key_vector": self.key_vector.tolist(),
            "post_freeze_nonce": self.post_freeze_nonce,
            "recipient_checkpoint_digest": self.recipient_checkpoint_digest,
            "relation": self.relation,
            "target_value": self.target_value,
            "target_vector": self.target_vector.tolist(),
        }


def generate_post_freeze_facts(
    recipient_checkpoint_digest: str,
    post_freeze_nonce: str,
    *,
    n_facts: int = 8,
    key_dim: int = 16,
    value_dim: int = 16,
) -> tuple[FreshFactSpec, ...]:
    """Deterministically synthesize post-freeze fresh facts seeded by
    ``(recipient_checkpoint_digest, post_freeze_nonce)``.

    Because the nonce is revealed strictly *after* sealing the recipient checkpoint digest,
    pre-freeze leakage into the recipient is cryptographically excluded.
    """
    ckpt_dig = _check_hex64(recipient_checkpoint_digest, "recipient_checkpoint_digest")
    nonce = _check_str(post_freeze_nonce, "post_freeze_nonce")
    nf = _check_int(n_facts, "n_facts", min_value=1)
    kd = _check_int(key_dim, "key_dim", min_value=1)
    vd = _check_int(value_dim, "value_dim", min_value=1)

    root_hex = canonical_digest(
        {
            "key_dim": kd,
            "n_facts": nf,
            "post_freeze_nonce": nonce,
            "recipient_checkpoint_digest": ckpt_dig,
            "value_dim": vd,
        }
    )
    rng = np.random.default_rng(int(root_hex[:16], 16))

    # Generate well-conditioned unit-norm key and target vectors
    raw_keys = rng.normal(size=(kd, nf))
    if nf <= kd:
        q_k, _ = np.linalg.qr(raw_keys, mode="reduced")
        key_mat = q_k
    else:
        norms_k = np.linalg.norm(raw_keys, axis=0, keepdims=True)
        norms_k = np.where(norms_k > 0.0, norms_k, 1.0)
        key_mat = raw_keys / norms_k

    raw_vals = rng.normal(size=(vd, nf))
    norms_v = np.linalg.norm(raw_vals, axis=0, keepdims=True)
    norms_v = np.where(norms_v > 0.0, norms_v, 1.0)
    val_mat = raw_vals / norms_v

    specs: list[FreshFactSpec] = []
    for idx in range(nf):
        tag_hash = hashlib.sha256(f"{root_hex}:{idx}".encode()).hexdigest()
        fact_id = f"pf-{tag_hash[:12]}"
        entity_key = f"ent_{tag_hash[12:24]}"
        relation = f"rel_{tag_hash[24:32]}"
        target_value = f"val_{tag_hash[32:44]}"
        k_vec = np.ascontiguousarray(key_mat[:, idx], dtype=np.float64)
        v_vec = np.ascontiguousarray(val_mat[:, idx], dtype=np.float64)
        f_digest = canonical_digest(
            {
                "entity_key": entity_key,
                "fact_id": fact_id,
                "key_vector": k_vec.tolist(),
                "post_freeze_nonce": nonce,
                "recipient_checkpoint_digest": ckpt_dig,
                "relation": relation,
                "target_value": target_value,
                "target_vector": v_vec.tolist(),
            }
        )
        specs.append(
            FreshFactSpec(
                fact_id=fact_id,
                entity_key=entity_key,
                relation=relation,
                target_value=target_value,
                key_vector=k_vec,
                target_vector=v_vec,
                recipient_checkpoint_digest=ckpt_dig,
                post_freeze_nonce=nonce,
                fact_digest=f_digest,
            )
        )
    return tuple(specs)


@dataclass(frozen=True)
class StrictAbsenceReport:
    """Honest post-freeze strict-absence transfer classification report."""

    recipient_checkpoint_digest: str
    post_freeze_nonce: str
    n_facts: int
    pre_imprint_recipient_accuracy: float
    donor_accuracy: float
    imprinted_recipient_accuracy: float
    shuffled_control_accuracy: float
    dark_memory_recovery: float
    strictly_absent_recovery: float
    donor_unplugged: bool
    e_value: float
    e_process_rejected: bool
    classification: Literal["imprinted_strictly_absent", "dark_memory_elicited", "transfer_failed"]
    fact_digests: tuple[str, ...]
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "dark_memory_recovery": self.dark_memory_recovery,
            "donor_accuracy": self.donor_accuracy,
            "donor_unplugged": self.donor_unplugged,
            "e_process_rejected": self.e_process_rejected,
            "e_value": self.e_value,
            "fact_digests": list(self.fact_digests),
            "imprinted_recipient_accuracy": self.imprinted_recipient_accuracy,
            "n_facts": self.n_facts,
            "post_freeze_nonce": self.post_freeze_nonce,
            "pre_imprint_recipient_accuracy": self.pre_imprint_recipient_accuracy,
            "recipient_checkpoint_digest": self.recipient_checkpoint_digest,
            "report_digest": self.report_digest,
            "shuffled_control_accuracy": self.shuffled_control_accuracy,
            "strictly_absent_recovery": self.strictly_absent_recovery,
        }


def _check_score_vec(values: Any, name: str, expected_len: int) -> list[float]:
    arr = _to_f64_array(values, name)
    if arr.ndim != 1 or int(arr.size) != expected_len:
        raise XferError(
            f"{name} must be 1-D of length {expected_len}, got shape {arr.shape}",
            code="xfer.shape_mismatch",
        )
    out: list[float] = []
    for idx, val in enumerate(arr.tolist()):
        out.append(_check_unit_float(val, f"{name}[{idx}]"))
    return out


def verify_strict_absence_transfer(
    recipient_checkpoint_digest: str,
    post_freeze_nonce: str,
    fresh_facts: Sequence[FreshFactSpec],
    *,
    pre_imprint_scores: Any,
    donor_scores: Any,
    imprinted_scores: Any,
    shuffled_control_scores: Any,
    recovery_threshold: float = 0.25,
    dark_memory_threshold: float = 0.15,
    alpha: float = 0.05,
    donor_unplugged: bool = True,
    require_eprocess: bool = False,
) -> StrictAbsenceReport:
    """Verify post-freeze strict-absence transfer with donor unplugged and shuffled control.

    Honestly classifies the outcome into one of:

    * ``"imprinted_strictly_absent"``: imprinted recipient exceeds shuffled-target control by
      at least ``recovery_threshold`` (and optionally passes GRAPA e-process gating);
    * ``"dark_memory_elicited"``: shuffled control itself recovers at least
      ``dark_memory_threshold`` above pre-imprint baseline without specific imprinted gain;
    * ``"transfer_failed"``: neither strict-absence imprinting nor dark-memory elicitation.
    """
    ckpt_dig = _check_hex64(recipient_checkpoint_digest, "recipient_checkpoint_digest")
    nonce = _check_str(post_freeze_nonce, "post_freeze_nonce")
    _check_bool(donor_unplugged, "donor_unplugged")
    _check_bool(require_eprocess, "require_eprocess")
    if not donor_unplugged:
        raise XferError(
            "strict-absence verification requires donor_unplugged=True during post-imprint eval",
            code="xfer.protocol_violation",
        )

    rec_thresh = _check_unit_float(recovery_threshold, "recovery_threshold")
    dark_thresh = _check_unit_float(dark_memory_threshold, "dark_memory_threshold")
    alpha_f = _check_pos_float(alpha, "alpha")
    if alpha_f >= 1.0:
        raise XferError(f"alpha must lie in (0, 1), got {alpha_f!r}", code="xfer.invalid")

    if isinstance(fresh_facts, str | bytes) or not isinstance(fresh_facts, Sequence):
        raise XferError(
            "fresh_facts must be a non-empty sequence of FreshFactSpec", code="xfer.invalid"
        )
    if len(fresh_facts) < 1:
        raise XferError("fresh_facts must be non-empty", code="xfer.invalid")

    fact_digests: list[str] = []
    seen_ids: set[str] = set()
    for idx, f in enumerate(fresh_facts):
        if not isinstance(f, FreshFactSpec):
            raise XferError(
                f"fresh_facts[{idx}] must be a FreshFactSpec, got {type(f).__name__}",
                code="xfer.invalid",
            )
        if f.recipient_checkpoint_digest != ckpt_dig or f.post_freeze_nonce != nonce:
            raise XferError(
                f"fresh_facts[{idx}] ({f.fact_id!r}) was not sealed against "
                f"(recipient_checkpoint_digest, post_freeze_nonce)",
                code="xfer.protocol_violation",
            )
        if f.fact_id in seen_ids:
            raise XferError(f"duplicate fact_id {f.fact_id!r} in fresh_facts", code="xfer.invalid")
        seen_ids.add(f.fact_id)
        fact_digests.append(f.fact_digest)

    n = len(fresh_facts)
    pre_s = _check_score_vec(pre_imprint_scores, "pre_imprint_scores", n)
    don_s = _check_score_vec(donor_scores, "donor_scores", n)
    imp_s = _check_score_vec(imprinted_scores, "imprinted_scores", n)
    shuf_s = _check_score_vec(shuffled_control_scores, "shuffled_control_scores", n)

    pre_acc = _canonical_zero(math.fsum(pre_s) / float(n))
    don_acc = _canonical_zero(math.fsum(don_s) / float(n))
    imp_acc = _canonical_zero(math.fsum(imp_s) / float(n))
    shuf_acc = _canonical_zero(math.fsum(shuf_s) / float(n))

    dark_rec = _canonical_zero(max(0.0, shuf_acc - pre_acc))
    strict_rec = _canonical_zero(max(0.0, imp_acc - shuf_acc))

    deltas = [float(a - b) for a, b in zip(imp_s, shuf_s, strict=True)]
    try:
        ep = grapa_eprocess(
            deltas, alpha=alpha_f, mu0=0.0, low=-1.0, high=1.0, record_history=False
        )
    except EvalError as exc:
        raise XferError(str(exc), code="xfer.invalid") from None
    e_val = ep.e_value if math.isfinite(ep.e_value) else float(math.exp(min(ep.log_e_value, 700.0)))
    e_val = _canonical_zero(e_val)

    classification: Literal["imprinted_strictly_absent", "dark_memory_elicited", "transfer_failed"]
    if strict_rec >= rec_thresh and (not require_eprocess or ep.rejected):
        classification = "imprinted_strictly_absent"
    elif dark_rec >= dark_thresh and strict_rec < rec_thresh:
        classification = "dark_memory_elicited"
    else:
        classification = "transfer_failed"

    digest = canonical_digest(
        {
            "classification": classification,
            "dark_memory_recovery": dark_rec,
            "donor_accuracy": don_acc,
            "donor_unplugged": donor_unplugged,
            "e_process_rejected": ep.rejected,
            "e_value": e_val,
            "fact_digests": fact_digests,
            "imprinted_recipient_accuracy": imp_acc,
            "n_facts": n,
            "post_freeze_nonce": nonce,
            "pre_imprint_recipient_accuracy": pre_acc,
            "recipient_checkpoint_digest": ckpt_dig,
            "shuffled_control_accuracy": shuf_acc,
            "strictly_absent_recovery": strict_rec,
        }
    )

    return StrictAbsenceReport(
        recipient_checkpoint_digest=ckpt_dig,
        post_freeze_nonce=nonce,
        n_facts=n,
        pre_imprint_recipient_accuracy=pre_acc,
        donor_accuracy=don_acc,
        imprinted_recipient_accuracy=imp_acc,
        shuffled_control_accuracy=shuf_acc,
        dark_memory_recovery=dark_rec,
        strictly_absent_recovery=strict_rec,
        donor_unplugged=donor_unplugged,
        e_value=e_val,
        e_process_rejected=ep.rejected,
        classification=classification,
        fact_digests=tuple(fact_digests),
        report_digest=digest,
    )


# --------------------------------------------------------------------------- 5. Multi-Donor Joint


@dataclass(frozen=True)
class DonorImprintSpec:
    """Single donor specification ``(donor_name, k_edit, r_target)`` for a layer."""

    donor_name: str
    k_edit: NDArray[np.float64]
    r_target: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_str(self.donor_name, "DonorImprintSpec.donor_name")
        k_arr = _as_2d_matrix(self.k_edit, f"donor[{self.donor_name!r}].k_edit")
        r_arr = _as_2d_matrix(self.r_target, f"donor[{self.donor_name!r}].r_target")
        if int(k_arr.shape[1]) != int(r_arr.shape[1]):
            raise XferError(
                f"donor {self.donor_name!r}: k_edit columns ({k_arr.shape[1]}) != "
                f"r_target columns ({r_arr.shape[1]})",
                code="xfer.shape_mismatch",
            )
        object.__setattr__(self, "k_edit", _freeze_array(k_arr))
        object.__setattr__(self, "r_target", _freeze_array(r_arr))


@dataclass(frozen=True)
class DonorStepRecord:
    """Per-donor step diagnostics inside growing joint null-space imprinting."""

    donor_name: str
    edit_residual_fro: float
    edit_relative_residual: float
    background_drift_fro: float
    earlier_donor_max_forgetting_fro: float
    initial_null_dim: int
    remaining_null_dim: int
    used_exact_null_projection: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "background_drift_fro": self.background_drift_fro,
            "donor_name": self.donor_name,
            "earlier_donor_max_forgetting_fro": self.earlier_donor_max_forgetting_fro,
            "edit_relative_residual": self.edit_relative_residual,
            "edit_residual_fro": self.edit_residual_fro,
            "initial_null_dim": self.initial_null_dim,
            "remaining_null_dim": self.remaining_null_dim,
            "used_exact_null_projection": self.used_exact_null_projection,
        }


@dataclass(frozen=True)
class MultiDonorImprintResult:
    """Result of conflict-audited multi-donor joint-null-space layer imprinting."""

    updated_weight: torch.Tensor
    delta_w: torch.Tensor
    donor_names: tuple[str, ...]
    conflict_floor: float
    conflict_threshold: float
    conflict_detected: bool
    recommendation: str
    step_records: tuple[DonorStepRecord, ...]
    background_drift_fro: float
    max_earlier_donor_forgetting_fro: float
    final_remaining_null_dim: int
    weight_gap: WeightGapCertificate
    result_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "background_drift_fro": self.background_drift_fro,
            "conflict_detected": self.conflict_detected,
            "conflict_floor": self.conflict_floor,
            "conflict_threshold": self.conflict_threshold,
            "donor_names": list(self.donor_names),
            "final_remaining_null_dim": self.final_remaining_null_dim,
            "max_earlier_donor_forgetting_fro": self.max_earlier_donor_forgetting_fro,
            "recommendation": self.recommendation,
            "result_digest": self.result_digest,
            "step_records": [r.to_json() for r in self.step_records],
            "weight_gap": self.weight_gap.to_json(),
        }


def _safe_bayes_conflict(
    weights: NDArray[np.float64],
    target_mat: NDArray[np.float64],
    *,
    d_out: int = 1,
) -> float:
    """Call :func:`arah.eval.shift.multi_target_bayes_conflict` scaled by ``d_out`` safely."""
    max_abs = float(np.max(np.abs(target_mat))) if target_mat.size > 0 else 0.0
    if max_abs == 0.0:
        return 0.0
    if 1e-100 <= max_abs <= 1e100:
        try:
            c_raw = multi_target_bayes_conflict(weights, target_mat)
        except EvalError as exc:
            raise XferError(str(exc), code="xfer.invalid") from None
        out = float(d_out) * c_raw
        if not math.isfinite(out):
            raise XferError(
                "multi-target Bayes conflict floor overflowed float64", code="xfer.overflow"
            )
        return _canonical_zero(out)
    sc = _pow2_scale(max_abs)
    try:
        c_unit = multi_target_bayes_conflict(weights, target_mat / sc)
    except EvalError as exc:
        raise XferError(str(exc), code="xfer.invalid") from None
    if c_unit == 0.0:
        return 0.0
    log_c = math.log(c_unit) + 2.0 * math.log(sc) + math.log(float(d_out))
    if log_c > _LOG_MAX_F64:
        raise XferError(
            "multi-target Bayes conflict floor overflowed float64", code="xfer.overflow"
        )
    if log_c < -745.0:
        return 0.0
    out = math.exp(log_c)
    if not math.isfinite(out):
        raise XferError(
            "multi-target Bayes conflict floor overflowed float64", code="xfer.overflow"
        )
    return _canonical_zero(out)


def _compute_donor_conflict_floor(
    specs: Sequence[DonorImprintSpec],
    k_bg: NDArray[np.float64],
    *,
    lam: float,
    eps: float,
    shared_probe_keys: NDArray[np.float64] | None,
    donor_weights: NDArray[np.float64],
) -> float:
    """Compute exact multi-target Bayes-conflict floor across donors on shared/overlapping keys."""
    n_donors = len(specs)
    if n_donors < 2:
        return 0.0

    # Fit each donor individually against B_bg to obtain each donor's proposed linear map DeltaW_s
    indiv_deltas: list[NDArray[np.float64]] = []
    for sp in specs:
        ns = _call_null_space_fit(
            sp.k_edit,
            sp.r_target,
            k_bg,
            lam=lam,
            auto_loo=False,
            max_null_drift=None,
            eps=eps,
        )
        indiv_deltas.append(ns.delta_w.numpy())

    d_out = int(specs[0].r_target.shape[0])
    if shared_probe_keys is not None:
        # Evaluate every donor's proposed output on caller-supplied shared probe keys
        rows: list[NDArray[np.float64]] = []
        for dw in indiv_deltas:
            y_s = _safe_matmul(dw, shared_probe_keys)
            rows.append(y_s.ravel())
        target_mat = np.vstack(rows)
        return _safe_bayes_conflict(donor_weights, target_mat, d_out=d_out)

    # Automatic conflict detection on genuine subspace intersections col(K_a) \cap col(K_b):
    # principal cosines s_ab >= 1 - 1e-6 identify shared directions where both donors constrain
    # the exact same key subspace; linearly independent subspaces have empty intersection and
    # zero conflict (can be imprinted jointly without forgetting).
    bases = [_orthonormal_col_basis(sp.k_edit) for sp in specs]
    max_pair_conflict = 0.0
    for a in range(n_donors):
        if bases[a].shape[1] == 0:
            continue
        for b in range(a + 1, n_donors):
            if bases[b].shape[1] == 0:
                continue
            cross = bases[a].T @ bases[b]
            u_ab, s_ab, vt_ab = np.linalg.svd(cross, full_matrices=False)
            overlap_mask = s_ab >= 1.0 - 1e-6
            if not bool(np.any(overlap_mask)):
                continue
            # Symmetric intersection basis: p_a[:, i]^T p_b[:, i] = s_ab[i] > 0, so p_a + p_b
            # is strictly invariant under swapping donors a and b.
            p_a = bases[a] @ u_ab[:, overlap_mask]
            p_b = bases[b] @ vt_ab[overlap_mask, :].T
            p_dirs = _orthonormal_col_basis(p_a + p_b)
            if p_dirs.shape[1] == 0:
                continue
            # Weight by donor key norms projected onto p_dirs so conflict matches target scale
            k_a_proj = _safe_matmul(p_dirs.T, specs[a].k_edit)
            k_b_proj = _safe_matmul(p_dirs.T, specs[b].k_edit)
            amp = max(_safe_fro_norm(k_a_proj), _safe_fro_norm(k_b_proj))
            if not math.isfinite(amp):
                raise XferError(
                    "multi-target Bayes conflict probe amplitude overflowed float64",
                    code="xfer.overflow",
                )
            if amp == 0.0:
                continue
            probes = _safe_scale(p_dirs, amp / math.sqrt(float(p_dirs.shape[1])))
            y_a = _safe_matmul(indiv_deltas[a], probes).ravel()
            y_b = _safe_matmul(indiv_deltas[b], probes).ravel()
            pair_w = np.asarray([donor_weights[a], donor_weights[b]], dtype=np.float64)
            w_sum = float(pair_w[0] + pair_w[1])
            pair_w = pair_w / w_sum if w_sum > 0.0 else np.asarray([0.5, 0.5], dtype=np.float64)
            c_ab = _safe_bayes_conflict(pair_w, np.vstack([y_a, y_b]), d_out=d_out)
            if c_ab > max_pair_conflict:
                max_pair_conflict = c_ab

    return _canonical_zero(max_pair_conflict)


def imprint_multi_donor_joint_null_space(
    base_weight: Any,
    donor_specs: Sequence[DonorImprintSpec | tuple[str, Any, Any]],
    background_keys: Any,
    *,
    conflict_threshold: float = 0.1,
    lam: float = 1.0,
    auto_loo: bool = False,
    eps: float = 1e-8,
    shared_probe_keys: Any | None = None,
    donor_weights: Sequence[float] | None = None,
    allow_conflict_override: bool = False,
) -> MultiDonorImprintResult:
    """Audit multi-donor Bayes conflict and sequentially imprint compatible donors into growing
    joint null spaces.

    1. Evaluates the multi-target Bayes-conflict floor ``C(pi, y)`` via
       :func:`arah.eval.shift.multi_target_bayes_conflict`. When ``C > conflict_threshold``,
       flags ``conflict_detected=True`` and recommends ``"route_via_moe_or_branch"`` without
       overwriting ``base_weight`` (unless ``allow_conflict_override=True``).
    2. For compatible donors, imprints sequentially into growing protected key subspaces
       (``B_bg``, ``[B_bg, K_1]``, ``[B_bg, K_1, K_2]``, ...), tracking ``remaining_null_dim``
       and verifying zero forgetting of both background keys and every earlier donor.
    """
    w_base_np = _as_2d_matrix(base_weight, "base_weight", min_rows=1, min_cols=1)
    d_out, d_in = int(w_base_np.shape[0]), int(w_base_np.shape[1])
    k_bg = _as_2d_matrix(background_keys, "background_keys", min_rows=1, allow_zero_cols=True)
    if int(k_bg.shape[0]) != d_in:
        raise XferError(
            f"background_keys rows ({k_bg.shape[0]}) must match base_weight cols ({d_in})",
            code="xfer.shape_mismatch",
        )

    c_thresh = _check_nonneg_float(conflict_threshold, "conflict_threshold")
    lam_f = _check_nonneg_float(lam, "lam")
    eps_f = _check_pos_float(eps, "eps")
    _check_bool(auto_loo, "auto_loo")
    _check_bool(allow_conflict_override, "allow_conflict_override")

    if isinstance(donor_specs, str | bytes) or not isinstance(donor_specs, Sequence):
        raise XferError(
            "donor_specs must be a non-empty sequence of DonorImprintSpec or (name, K, R) tuples",
            code="xfer.invalid",
        )
    if len(donor_specs) < 1:
        raise XferError("donor_specs must be non-empty", code="xfer.invalid")

    parsed_specs: list[DonorImprintSpec] = []
    seen_names: set[str] = set()
    for idx, raw_sp in enumerate(donor_specs):
        if isinstance(raw_sp, DonorImprintSpec):
            sp = raw_sp
        elif isinstance(raw_sp, tuple) and len(raw_sp) == 3:
            sp = DonorImprintSpec(donor_name=raw_sp[0], k_edit=raw_sp[1], r_target=raw_sp[2])
        else:
            raise XferError(
                f"donor_specs[{idx}] must be DonorImprintSpec or (donor_name, K_edit, R_target)",
                code="xfer.invalid",
            )
        if sp.donor_name in seen_names:
            raise XferError(f"duplicate donor_name {sp.donor_name!r}", code="xfer.invalid")
        if int(sp.k_edit.shape[0]) != d_in:
            raise XferError(
                f"donor {sp.donor_name!r} k_edit rows ({sp.k_edit.shape[0]}) != d_in ({d_in})",
                code="xfer.shape_mismatch",
            )
        if int(sp.r_target.shape[0]) != d_out:
            raise XferError(
                f"donor {sp.donor_name!r} r_target rows ({sp.r_target.shape[0]}) != "
                f"d_out ({d_out})",
                code="xfer.shape_mismatch",
            )
        seen_names.add(sp.donor_name)
        parsed_specs.append(sp)

    n_donors = len(parsed_specs)
    if donor_weights is None:
        d_weights = np.full(n_donors, 1.0 / float(n_donors), dtype=np.float64)
    else:
        w_arr = _to_f64_array(donor_weights, "donor_weights")
        if w_arr.ndim != 1 or int(w_arr.size) != n_donors:
            raise XferError(
                f"donor_weights must be 1-D of length {n_donors}, got shape {w_arr.shape}",
                code="xfer.shape_mismatch",
            )
        if bool(np.any(w_arr < 0.0)) or float(np.max(w_arr)) <= 0.0:
            raise XferError(
                "donor_weights must be non-negative with positive sum", code="xfer.invalid"
            )
        m_w = float(np.max(w_arr))
        w_s = w_arr / m_w
        d_weights = w_s / math.fsum(w_s.tolist())

    probe_mat: NDArray[np.float64] | None = None
    if shared_probe_keys is not None:
        probe_mat = _as_2d_matrix(shared_probe_keys, "shared_probe_keys", min_rows=1, min_cols=1)
        if int(probe_mat.shape[0]) != d_in:
            raise XferError(
                f"shared_probe_keys rows ({probe_mat.shape[0]}) != d_in ({d_in})",
                code="xfer.shape_mismatch",
            )

    conflict_floor = _compute_donor_conflict_floor(
        parsed_specs,
        k_bg,
        lam=lam_f,
        eps=eps_f,
        shared_probe_keys=probe_mat,
        donor_weights=d_weights,
    )
    conflict_detected = conflict_floor > c_thresh

    w_base_t = torch.from_numpy(w_base_np.copy()).to(torch.float64)
    donor_names = tuple(sp.donor_name for sp in parsed_specs)

    if conflict_detected and not allow_conflict_override:
        zero_dw = torch.zeros_like(w_base_t)
        w_gap = _call_verify_weight_gap(w_base_t, w_base_t.clone())
        init_null = max(0, d_in - _numerical_rank(k_bg))
        rec_str = "route_via_moe_or_branch"
        digest = canonical_digest(
            {
                "background_drift_fro": 0.0,
                "conflict_detected": True,
                "conflict_floor": conflict_floor,
                "conflict_threshold": c_thresh,
                "donor_names": list(donor_names),
                "final_remaining_null_dim": init_null,
                "max_earlier_donor_forgetting_fro": 0.0,
                "recommendation": rec_str,
                "step_records": [],
                "weight_gap": w_gap.to_json(),
            }
        )
        return MultiDonorImprintResult(
            updated_weight=w_base_t.clone(),
            delta_w=zero_dw,
            donor_names=donor_names,
            conflict_floor=conflict_floor,
            conflict_threshold=c_thresh,
            conflict_detected=True,
            recommendation=rec_str,
            step_records=(),
            background_drift_fro=0.0,
            max_earlier_donor_forgetting_fro=0.0,
            final_remaining_null_dim=init_null,
            weight_gap=w_gap,
            result_digest=digest,
        )

    # Sequential growing joint-null-space imprinting
    total_delta_np = np.zeros((d_out, d_in), dtype=np.float64)
    # Track orthonormal basis of protected keys [B_bg, K_1, ..., K_{j-1}] to stay O(d_in) columns
    protected_basis = _orthonormal_col_basis(k_bg)
    prior_realized: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    step_records: list[DonorStepRecord] = []

    for sp in parsed_specs:
        # Remaining residual relative to already-applied donor updates
        prev_effect = _safe_matmul(total_delta_np, sp.k_edit)
        r_rem = _safe_subtract(sp.r_target, prev_effect)

        ns = _call_null_space_fit(
            sp.k_edit,
            r_rem,
            protected_basis,
            lam=lam_f,
            auto_loo=auto_loo,
            max_null_drift=None,
            eps=eps_f,
        )
        dw_step = ns.delta_w.numpy()
        total_delta_np = _safe_subtract(total_delta_np, -dw_step)

        # Measure background drift & forgetting of EVERY earlier donor
        bg_drift = 0.0 if k_bg.shape[1] == 0 else _safe_fro_norm(_safe_matmul(total_delta_np, k_bg))
        max_forget = 0.0
        for prev_k, prev_out in prior_realized:
            curr_out = _safe_matmul(total_delta_np, prev_k)
            f_err = _safe_fro_norm(_safe_subtract(curr_out, prev_out))
            if f_err > max_forget:
                max_forget = f_err

        # Record realized output on current donor's keys and grow joint protected basis
        realized_out = _safe_matmul(total_delta_np, sp.k_edit)
        prior_realized.append((sp.k_edit, realized_out))

        k_e_basis = _orthonormal_col_basis(sp.k_edit)
        if protected_basis.shape[1] == 0:
            protected_basis = k_e_basis
        elif k_e_basis.shape[1] > 0:
            protected_basis = _orthonormal_col_basis(np.hstack([protected_basis, k_e_basis]))
        rem_null = max(0, d_in - int(protected_basis.shape[1]))

        step_records.append(
            DonorStepRecord(
                donor_name=sp.donor_name,
                edit_residual_fro=ns.edit_residual_fro,
                edit_relative_residual=ns.edit_relative_residual,
                background_drift_fro=_canonical_zero(bg_drift),
                earlier_donor_max_forgetting_fro=_canonical_zero(max_forget),
                initial_null_dim=ns.null_projection_rank,
                remaining_null_dim=rem_null,
                used_exact_null_projection=ns.used_exact_null_projection,
            )
        )

    delta_t = torch.from_numpy(total_delta_np.copy()).to(torch.float64)
    w_updated = _safe_add_tensors(w_base_t, delta_t)
    w_gap = _call_verify_weight_gap(w_base_t, w_updated)

    final_bg_drift = (
        0.0
        if k_bg.shape[1] == 0
        else _canonical_zero(_safe_fro_norm(_safe_matmul(total_delta_np, k_bg)))
    )
    max_earlier_forget = _canonical_zero(
        max((r.earlier_donor_max_forgetting_fro for r in step_records), default=0.0)
    )
    final_rem_null = step_records[-1].remaining_null_dim
    rec_str = "route_via_moe_or_branch" if conflict_detected else "imprinted_in_joint_null_space"

    digest = canonical_digest(
        {
            "background_drift_fro": final_bg_drift,
            "conflict_detected": conflict_detected,
            "conflict_floor": conflict_floor,
            "conflict_threshold": c_thresh,
            "donor_names": list(donor_names),
            "final_remaining_null_dim": final_rem_null,
            "max_earlier_donor_forgetting_fro": max_earlier_forget,
            "recommendation": rec_str,
            "step_records": [r.to_json() for r in step_records],
            "weight_gap": w_gap.to_json(),
        }
    )

    return MultiDonorImprintResult(
        updated_weight=w_updated,
        delta_w=delta_t,
        donor_names=donor_names,
        conflict_floor=conflict_floor,
        conflict_threshold=c_thresh,
        conflict_detected=conflict_detected,
        recommendation=rec_str,
        step_records=tuple(step_records),
        background_drift_fro=final_bg_drift,
        max_earlier_donor_forgetting_fro=max_earlier_forget,
        final_remaining_null_dim=final_rem_null,
        weight_gap=w_gap,
        result_digest=digest,
    )
