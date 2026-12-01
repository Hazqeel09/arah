"""Exact RMSNorm orthogonal gauge rotation for residual blocks (XFER.3).

Transforms ``(W_in, W_out) -> (W_in Q^T, Q W_out)`` for any square orthogonal matrix ``Q``
(``Q^T Q = I``), refusing non-orthogonal transforms whose Frobenius defect
``||Q^T Q - I||_F`` exceeds ``max_orthogonality_defect`` (default ``1e-4``) with
:class:`~arah.errors.XferError` (code ``xfer.non_orthogonal``).

Because orthogonal transformations preserve Euclidean norms (``||Q x||_2 == ||x||_2``),
RMSNorm commutes identically with ``Q`` (``RMSNorm(Q x) = Q RMSNorm(x)``), guaranteeing exact
probe equivalence ``Q^T (Q W_out) f((W_in Q^T) RMSNorm(Q x)) == W_out f(W_in RMSNorm(x))``
for any elementwise activation ``f``.

Off-POSIX safe (zero eager imports of ``arah.store``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import XferError
from arah.xfer.geometry import (
    _LOG_MAX_F64,
    _as_2d_matrix,
    _canonical_zero,
    _check_nonneg_float,
    _check_pos_float,
    _freeze_array,
    _pow2_scale,
    _safe_fro_norm,
    _safe_matmul,
    _to_f64_array,
)

__all__ = [
    "ResidualRotationResult",
    "rotate_residual_block",
]

_PORTABILITY_NOTE = (
    "baked-tensor-is-model-local; export recipe-with-refittable-slots for cross-model transfer"
)


def _rmsnorm_rows(x: NDArray[np.float64], eps: float) -> NDArray[np.float64]:
    """Scale-safe row-wise ``x / sqrt(mean(x^2) + eps)`` avoiding squaring overflow/underflow."""
    n, d = int(x.shape[0]), int(x.shape[1])
    out = np.zeros((n, d), dtype=np.float64)
    for i in range(n):
        row = x[i]
        m = float(np.max(np.abs(row)))
        if m == 0.0:
            continue
        s = _pow2_scale(m)
        row_u = row / s
        mean_sq_u = math.fsum((row_u * row_u).tolist()) / float(d)
        if eps == 0.0:
            denom_u = math.sqrt(mean_sq_u)
            out[i] = row_u / denom_u if denom_u > 0.0 else 0.0
        else:
            log_eps_scaled = math.log(eps) - 2.0 * math.log(s)
            if log_eps_scaled < -745.0:
                # eps / s^2 underflows below float64 subnormal: mean_sq_u dominates completely
                denom_u = math.sqrt(mean_sq_u)
                out[i] = row_u / denom_u if denom_u > 0.0 else 0.0
            elif log_eps_scaled > 700.0:
                # eps dominates mean(x^2) completely: x / sqrt(eps)
                out[i] = row / math.sqrt(eps)
            else:
                denom_u = math.sqrt(mean_sq_u + math.exp(log_eps_scaled))
                out[i] = row_u / denom_u if denom_u > 0.0 else 0.0
    return np.where(out == 0.0, 0.0, out)


def _apply_activation(
    z: NDArray[np.float64],
    activation: Literal["silu", "relu", "tanh", "identity"] | Callable[[NDArray[np.float64]], Any],
) -> NDArray[np.float64]:
    if callable(activation):
        out = _to_f64_array(activation(z.copy()), "activation(z)")
        if out.shape != z.shape:
            raise XferError(
                f"activation returned shape {out.shape}, expected {z.shape}",
                code="xfer.shape_mismatch",
            )
        return out
    if type(activation) is not str:
        raise XferError(
            f"activation must be 'silu', 'relu', 'tanh', 'identity', or a callable, "
            f"got {type(activation).__name__}",
            code="xfer.invalid",
        )
    if activation == "identity":
        return z.copy()
    if activation == "relu":
        return np.maximum(z, 0.0)
    if activation == "tanh":
        return np.tanh(z)
    if activation == "silu":
        # Overflow-free exact SiLU: x * sigmoid(x)
        pos = z >= 0.0
        sig = np.empty_like(z)
        sig[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        neg_z = z[~pos]
        ez = np.exp(np.maximum(neg_z, -745.0))
        sig[~pos] = ez / (1.0 + ez)
        return z * sig
    raise XferError(
        f"unknown activation {activation!r}; choose 'silu', 'relu', 'tanh', 'identity', "
        "or pass a callable",
        code="xfer.invalid",
    )


@dataclass(frozen=True)
class ResidualRotationResult:
    """Result of an exact RMSNorm orthogonal gauge rotation on a residual block."""

    w_in_rotated: NDArray[np.float64]
    w_out_rotated: NDArray[np.float64]
    d_model: int
    d_hidden: int
    eps: float
    orthogonality_defect: float
    max_probe_abs_error: float | None
    max_probe_rel_error: float | None
    probes_verified: bool | None
    n_probes: int
    portability_note: str = _PORTABILITY_NOTE
    rotation_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "w_in_rotated", _freeze_array(self.w_in_rotated))
        object.__setattr__(self, "w_out_rotated", _freeze_array(self.w_out_rotated))
        if not self.rotation_digest:
            digest = canonical_digest(self._digest_payload())
            object.__setattr__(self, "rotation_digest", digest)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "d_hidden": self.d_hidden,
            "d_model": self.d_model,
            "eps": self.eps,
            "max_probe_abs_error": self.max_probe_abs_error,
            "max_probe_rel_error": self.max_probe_rel_error,
            "n_probes": self.n_probes,
            "orthogonality_defect": self.orthogonality_defect,
            "portability_note": self.portability_note,
            "probes_verified": self.probes_verified,
            "w_in_rotated": self.w_in_rotated.tolist(),
            "w_out_rotated": self.w_out_rotated.tolist(),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["rotation_digest"] = self.rotation_digest
        return out


def rotate_residual_block(
    w_in: Any,
    w_out: Any,
    q_matrix: Any,
    *,
    eps: float = 1e-6,
    verify_probes: Any | None = None,
    activation: Literal["silu", "relu", "tanh", "identity"]
    | Callable[[NDArray[np.float64]], Any] = "silu",
    rmsnorm_weight: Any | None = None,
    max_orthogonality_defect: float = 1e-4,
    probe_rtol: float = 1e-6,
    probe_atol: float = 1e-6,
) -> ResidualRotationResult:
    """Apply an exact orthogonal gauge rotation ``(W_in, W_out) -> (W_in Q^T, Q W_out)``.

    Parameters
    ----------
    w_in:
        Input projection weight of shape ``(d_hidden, d_model)``.
    w_out:
        Output projection weight of shape ``(d_model, d_hidden)``.
    q_matrix:
        Square orthogonal gauge matrix ``Q`` of shape ``(d_model, d_model)`` satisfying
        ``||Q^T Q - I||_F <= max_orthogonality_defect``.
    eps:
        RMSNorm epsilon (finite ``>= 0.0``; default ``1e-6``).
    verify_probes:
        Optional 1-D ``(d_model,)`` or 2-D ``(N, d_model)`` probe inputs on which to verify
        exact output equivalence ``Q^T (Q W_out) f((W_in Q^T) RMSNorm(Q x)) ==
        W_out f(W_in RMSNorm(x))``.
    activation:
        Elementwise nonlinearity ``f`` for probe verification (default ``"silu"``).
    rmsnorm_weight:
        Optional 1-D ``(d_model,)`` learnable RMSNorm gain vector absorbed into ``W_in``
        before rotation so orthogonal gauge invariance remains exact.
    max_orthogonality_defect:
        Maximum allowed ``||Q^T Q - I||_F`` before refusing with
        :class:`~arah.errors.XferError` (code ``xfer.non_orthogonal``).
    """
    eps_f = _check_nonneg_float(eps, "eps")
    max_def = _check_pos_float(max_orthogonality_defect, "max_orthogonality_defect")
    rtol_f = _check_nonneg_float(probe_rtol, "probe_rtol")
    atol_f = _check_nonneg_float(probe_atol, "probe_atol")

    win = _as_2d_matrix(w_in, "w_in", min_rows=1, min_cols=1)
    wout = _as_2d_matrix(w_out, "w_out", min_rows=1, min_cols=1)
    q = _as_2d_matrix(q_matrix, "q_matrix", min_rows=1, min_cols=1)

    d_hid, d_model = int(win.shape[0]), int(win.shape[1])
    if wout.shape != (d_model, d_hid):
        raise XferError(
            f"w_out shape {wout.shape} must be ({d_model}, {d_hid}) matching w_in ({d_hid}, "
            f"{d_model})",
            code="xfer.shape_mismatch",
        )
    if q.shape != (d_model, d_model):
        raise XferError(
            f"q_matrix shape {q.shape} must be square ({d_model}, {d_model})",
            code="xfer.shape_mismatch",
        )

    # Check exact orthogonality defect ||Q^T Q - I||_F (and ||Q Q^T - I||_F)
    eye = np.eye(d_model, dtype=np.float64)
    q_max = float(np.max(np.abs(q)))
    if q_max > 1e100:
        raise XferError(
            "q_matrix entries are too large to be orthogonal",
            code="xfer.non_orthogonal",
        )
    qtq = _safe_matmul(q.T, q)
    qqt = _safe_matmul(q, q.T)
    defect = _canonical_zero(max(_safe_fro_norm(qtq - eye), _safe_fro_norm(qqt - eye)))
    if not math.isfinite(defect) or defect > max_def:
        raise XferError(
            f"q_matrix is not orthogonal: ||Q^T Q - I||_F = {defect:.6g} > {max_def:.6g}",
            code="xfer.non_orthogonal",
            hint="project q_matrix onto O(d) via polar/SVD decomposition (U V^T) before rotating",
        )

    if rmsnorm_weight is not None:
        gain = _to_f64_array(rmsnorm_weight, "rmsnorm_weight")
        if gain.ndim != 1 or int(gain.shape[0]) != d_model:
            raise XferError(
                f"rmsnorm_weight must be 1-D of length {d_model}, got shape {gain.shape}",
                code="xfer.shape_mismatch",
            )
        # Scale-safe column scaling W_in_eff = W_in * diag(gain)
        g_max = float(np.max(np.abs(gain)))
        w_max = float(np.max(np.abs(win)))
        if g_max == 0.0 or w_max == 0.0:
            w_in_eff = np.zeros_like(win)
        elif math.log(g_max) + math.log(w_max) > _LOG_MAX_F64:
            raise XferError(
                "absorbing rmsnorm_weight into w_in overflowed float64",
                code="xfer.overflow",
            )
        else:
            w_in_eff = win * gain[None, :]
            if not bool(np.all(np.isfinite(w_in_eff))):
                raise XferError(
                    "absorbing rmsnorm_weight into w_in overflowed float64",
                    code="xfer.overflow",
                )
    else:
        w_in_eff = win

    w_in_rot = _safe_matmul(w_in_eff, q.T)
    w_out_rot = _safe_matmul(q, wout)

    max_abs_err: float | None = None
    max_rel_err: float | None = None
    probes_ok: bool | None = None
    n_probes = 0

    if verify_probes is not None:
        p_arr = _to_f64_array(verify_probes, "verify_probes")
        if p_arr.ndim == 1:
            probes = p_arr.reshape(1, -1)
        elif p_arr.ndim == 2:
            probes = p_arr
        else:
            raise XferError(
                f"verify_probes must be 1-D or 2-D, got shape {p_arr.shape}",
                code="xfer.invalid",
            )
        if int(probes.shape[1]) != d_model:
            raise XferError(
                f"verify_probes trailing dim ({probes.shape[1]}) != d_model ({d_model})",
                code="xfer.shape_mismatch",
            )
        n_probes = int(probes.shape[0])

        # Original forward: W_out f(W_in_eff RMSNorm(x))
        x_norm = _rmsnorm_rows(probes, eps_f)
        h_orig = _apply_activation(_safe_matmul(x_norm, w_in_eff.T), activation)
        y_orig = _safe_matmul(h_orig, wout.T)

        # Rotated forward: Q^T (Q W_out) f((W_in_eff Q^T) RMSNorm(Q x))
        x_rot = _safe_matmul(probes, q.T)
        x_rot_norm = _rmsnorm_rows(x_rot, eps_f)
        h_rot = _apply_activation(_safe_matmul(x_rot_norm, w_in_rot.T), activation)
        y_rot = _safe_matmul(h_rot, w_out_rot.T)
        y_unrot = _safe_matmul(y_rot, q)

        diff = y_unrot - y_orig
        if not bool(np.all(np.isfinite(diff))):
            raise XferError("probe equivalence check overflowed float64", code="xfer.overflow")
        max_abs_err = _canonical_zero(float(np.max(np.abs(diff))))
        diff_fro = _safe_fro_norm(diff)
        orig_fro = _safe_fro_norm(y_orig)
        if orig_fro > 0.0:
            max_rel_err = _canonical_zero(diff_fro / orig_fro)
        else:
            max_rel_err = _canonical_zero(diff_fro)
        probes_ok = bool(max_abs_err <= atol_f + rtol_f * max(1.0, float(np.max(np.abs(y_orig)))))

    return ResidualRotationResult(
        w_in_rotated=w_in_rot,
        w_out_rotated=w_out_rot,
        d_model=d_model,
        d_hidden=d_hid,
        eps=eps_f,
        orthogonality_defect=defect,
        max_probe_abs_error=max_abs_err,
        max_probe_rel_error=max_rel_err,
        probes_verified=probes_ok,
        n_probes=n_probes,
    )
