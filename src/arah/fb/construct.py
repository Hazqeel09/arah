"""Active closed-form gradient-free weight and feature constructors.

Builds accuracy-improving nonlinear layers and spatial/volumetric convolutional filter banks
strictly in closed form under ``torch.no_grad()`` (zero autograd / backpropagation):

* :func:`solve_residual_block`: fits a real 2-layer nonlinear residual correction block
  ``alpha * (W_out phi(W_in x + b_in) + b_out)`` to model residual errors ``E = Y - f(X)``
  via orthogonal/SVD-whitened hidden projections, chunked Gram LOO ridge regression, and
  closed-form optimal LOO damping ``alpha*``.
* :func:`construct_whitened_patch_filters`: domain-agnostic 2D and 3D Coates-Ng ZCA-whitened
  spatial/volumetric convolutional filter constructor returning a ready-to-run ``nn.Conv2d``
  or ``nn.Conv3d`` layer with explained-variance and SNR conditioning diagnostics.

Off-POSIX safe: zero imports of ``arah.store`` or ``fcntl``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from arah.errors import FeedbackError
from arah.fb.solvers import (
    _LOG_MAX_F64,
    _SUPPORTED_TARGET_DTYPES,
    _as_2d_matrix,
    _as_targets,
    _canonical_zero,
    _check_pos_float,
    _check_pos_int,
    _gram_inv_eig_factors,
    _inspect_in_memory_dims,
    _pow2_scale,
    _report_orig_lambda,
    _safe_col_mean,
    _safe_div_scale,
    _safe_matmul,
    _safe_ratio,
    _safe_scale,
    _scale_sq_metric,
    ridge_fit,
    stream_ridge_fit,
)

__all__ = [
    "ActivationKind",
    "FilterMethod",
    "PatchFilterBank",
    "ProjectionKind",
    "ResidualBlockSolution",
    "SolvedResidualBlock",
    "construct_whitened_patch_filters",
    "solve_residual_block",
]

ActivationKind = Literal["relu", "gelu", "tanh", "silu", "cos"]
ProjectionKind = Literal["orthogonal_random", "svd_whitened", "gaussian_random"]
FilterMethod = Literal["zca_svd", "spherical_kmeans"]

_ACTIVATIONS: frozenset[str] = frozenset({"relu", "gelu", "tanh", "silu", "cos"})
_PROJECTIONS: frozenset[str] = frozenset({"orthogonal_random", "svd_whitened", "gaussian_random"})
_FILTER_METHODS: frozenset[str] = frozenset({"zca_svd", "spherical_kmeans"})
_MAX_SEED = (1 << 63) - 1


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer):
        raise FeedbackError(
            f"seed must be an int in [0, {_MAX_SEED}], got {type(seed).__name__}",
            code="fb.invalid",
        )
    s = int(seed)
    if s < 0 or s > _MAX_SEED:
        raise FeedbackError(f"seed must lie in [0, {_MAX_SEED}], got {s!r}", code="fb.invalid")
    return s


def _apply_activation_np(z: NDArray[np.float64], activation: ActivationKind) -> NDArray[np.float64]:
    if activation == "relu":
        return np.maximum(z, 0.0)
    if activation == "tanh":
        return np.tanh(z)
    if activation == "cos":
        return np.cos(z)
    if activation == "silu":
        with np.errstate(over="ignore", under="ignore"):
            sig = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
        return z * sig
    # Exact GELU using torch.nn.functional.gelu in float64 to match SolvedResidualBlock bit-for-bit
    with torch.no_grad():
        return F.gelu(torch.from_numpy(z)).numpy()


def _apply_activation_torch(z: torch.Tensor, activation: ActivationKind) -> torch.Tensor:
    if activation == "relu":
        return F.relu(z)
    if activation == "gelu":
        return F.gelu(z)
    if activation == "tanh":
        return torch.tanh(z)
    if activation == "silu":
        return F.silu(z)
    return torch.cos(z)


# --------------------------------------------------- 1. Closed-Form Nonlinear Residual Block


class SolvedResidualBlock(nn.Module):
    """Ready-to-use 2-layer closed-form nonlinear residual correction block.

    Computes ``damping * linear_out(activation(linear_in(x)))``. When ``squeeze_1d=True``
    (matching 1-D residual targets), squeezes the trailing unit dimension so
    ``residuals - block(X)`` aligns without accidental broadcasting.
    """

    damping: torch.Tensor

    def __init__(
        self,
        w_in: torch.Tensor,
        b_in: torch.Tensor,
        w_out: torch.Tensor,
        b_out: torch.Tensor,
        *,
        alpha: float = 1.0,
        activation: ActivationKind = "relu",
        squeeze_1d: bool = False,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise FeedbackError(
                f"activation must be one of {sorted(_ACTIVATIONS)}, got {activation!r}",
                code="fb.invalid",
            )
        hidden_dim, d_in = int(w_in.shape[0]), int(w_in.shape[1])
        d_out = int(w_out.shape[0])
        self.activation: ActivationKind = activation
        self.squeeze_1d = bool(squeeze_1d)
        self.linear_in = nn.Linear(d_in, hidden_dim, bias=True, dtype=dtype, device=device)
        self.linear_out = nn.Linear(hidden_dim, d_out, bias=True, dtype=dtype, device=device)
        self.register_buffer("damping", torch.tensor(float(alpha), dtype=dtype, device=device))
        with torch.no_grad():
            self.linear_in.weight.copy_(w_in.detach().to(device=device, dtype=dtype))
            self.linear_in.bias.copy_(b_in.detach().to(device=device, dtype=dtype))
            self.linear_out.weight.copy_(w_out.detach().to(device=device, dtype=dtype))
            self.linear_out.bias.copy_(b_out.detach().to(device=device, dtype=dtype))

    @property
    def alpha(self) -> float:
        return _canonical_zero(float(self.damping.item()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _apply_activation_torch(self.linear_in(x), self.activation)
        out: torch.Tensor = self.damping * self.linear_out(h)
        if self.squeeze_1d and out.ndim >= 2 and out.shape[-1] == 1:
            return out.squeeze(-1)
        return out


@dataclass(frozen=True)
class ResidualBlockSolution:
    """Closed-form nonlinear residual block solution with before/after MSE and LOO R^2 gain."""

    module: SolvedResidualBlock
    w_in: torch.Tensor
    b_in: torch.Tensor
    w_out: torch.Tensor
    b_out: torch.Tensor
    alpha: float
    best_lambda: float
    activation: ActivationKind
    projection_kind: ProjectionKind
    before_mse: float
    after_mse: float
    after_loo_mse: float
    train_r2_gain: float
    loo_r2_gain: float
    effective_dof: float
    n_samples: int
    d_in: int
    hidden_dim: int
    d_out: int

    def to_json(self) -> dict[str, Any]:
        return {
            "activation": self.activation,
            "after_loo_mse": self.after_loo_mse,
            "after_mse": self.after_mse,
            "alpha": self.alpha,
            "b_in": self.b_in.tolist(),
            "b_out": self.b_out.tolist(),
            "before_mse": self.before_mse,
            "best_lambda": self.best_lambda,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "effective_dof": self.effective_dof,
            "hidden_dim": self.hidden_dim,
            "loo_r2_gain": self.loo_r2_gain,
            "n_samples": self.n_samples,
            "projection_kind": self.projection_kind,
            "train_r2_gain": self.train_r2_gain,
            "w_in": self.w_in.tolist(),
            "w_out": self.w_out.tolist(),
        }


def _orthogonal_random_rows(
    n_rows: int, d_in: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Generate ``(n_rows, d_in)`` stacked unit-norm Haar-orthogonal random projection rows
    (each row has L2 norm 1 so unit-variance standardized inputs keep O(1) pre-activation
    variance)."""
    blocks: list[NDArray[np.float64]] = []
    remaining = n_rows
    while remaining > 0:
        g = rng.standard_normal((d_in, d_in))
        q, r = np.linalg.qr(g)
        diag_sign = np.sign(np.diag(r))
        diag_sign = np.where(diag_sign == 0.0, 1.0, diag_sign)
        q = q * diag_sign[None, :]
        take = min(remaining, d_in)
        blocks.append(q[:take])
        remaining -= take
    p_mat = np.vstack(blocks)
    # Match unit pre-activation variance for unit-variance standardized inputs:
    # each row of q has norm 1, so q @ z has variance 1 already!
    return np.ascontiguousarray(p_mat, dtype=np.float64)


def _sample_hidden_biases(
    hidden_dim: int, activation: ActivationKind, rng: np.random.Generator
) -> NDArray[np.float64]:
    if activation == "cos":
        return rng.uniform(0.0, 2.0 * math.pi, size=hidden_dim).astype(np.float64)
    return rng.uniform(-1.0, 1.0, size=hidden_dim).astype(np.float64)


def _compute_input_stats_and_cov(
    X: Any,
    n: int,
    d_in: int,
    chunk_size: int,
    *,
    need_cov: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64] | None]:
    """Chunked Chan-parallel mean, scale-invariant std, active-feature mask, and optional
    standardized covariance of ``X``."""
    count = 0
    mean = np.zeros(d_in, dtype=np.float64)
    m2 = np.zeros(d_in, dtype=np.float64)
    col_max_s = np.zeros(d_in, dtype=np.float64)
    cov_acc: NDArray[np.float64] | None = (
        np.zeros((d_in, d_in), dtype=np.float64) if need_cov else None
    )
    x_scale = 0.0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xb = _as_2d_matrix(X[start:end], "X")
        m = int(xb.shape[0])
        cx = float(np.max(np.abs(xb)))
        if cx > x_scale:
            new_x_scale = _pow2_scale(cx)
            if new_x_scale > x_scale:
                rx = _safe_ratio(x_scale, new_x_scale)
                rx2 = 0.0 if rx == 0.0 else (0.0 if 2.0 * math.log(rx) < -745.0 else rx * rx)
                with np.errstate(under="ignore"):
                    mean = mean * rx
                    m2 = m2 * rx2
                    col_max_s = col_max_s * rx
                    if cov_acc is not None:
                        cov_acc = cov_acc * rx2
                x_scale = new_x_scale
        if x_scale == 0.0:
            count += m
            continue
        xs = _safe_div_scale(xb, x_scale)
        col_max_s = np.maximum(col_max_s, np.max(np.abs(xs), axis=0))
        mb = np.mean(xs, axis=0)
        xc = xs - mb[None, :]
        with np.errstate(under="ignore"):
            m2_b = np.sum(xc * xc, axis=0)
        if count == 0:
            mean = mb
            m2 = m2_b
            if cov_acc is not None:
                with np.errstate(under="ignore"):
                    cov_acc = xc.T @ xc
            count = m
        else:
            n_new = count + m
            dx = mb - mean
            w_chan = (float(count) * float(m)) / float(n_new)
            mean = mean + (float(m) / float(n_new)) * dx
            with np.errstate(under="ignore"):
                m2 = m2 + m2_b + w_chan * (dx * dx)
                if cov_acc is not None:
                    cov_acc = cov_acc + (xc.T @ xc) + w_chan * np.outer(dx, dx)
            count = n_new

    if x_scale == 0.0:
        return (
            np.zeros(d_in, dtype=np.float64),
            np.ones(d_in, dtype=np.float64),
            np.zeros(d_in, dtype=np.bool_),
            np.zeros((d_in, d_in), dtype=np.float64) if need_cov else None,
        )
    mean_orig = _safe_scale(mean, x_scale)
    var_s = m2 / float(max(n, 1))
    std_s = np.sqrt(np.maximum(var_s, 0.0))
    std_orig = _safe_scale(std_s, x_scale)
    # Per-column scale-invariant constant-feature detection so a huge constant or
    # extreme-scale column never masks normal-scale active columns.
    with np.errstate(under="ignore"):
        active_mask: NDArray[np.bool_] = (std_s > 1e-12 * col_max_s) & (std_orig > 0.0)
    safe_std = np.where(active_mask, std_orig, 1.0)

    std_cov: NDArray[np.float64] | None = None
    if cov_acc is not None:
        inv_std_s = np.where(active_mask, 1.0 / np.where(active_mask, std_s, 1.0), 0.0)
        with np.errstate(under="ignore"):
            std_cov = ((cov_acc / float(max(n, 1))) * inv_std_s[:, None]) * inv_std_s[None, :]
        std_cov = 0.5 * (std_cov + std_cov.T)
    return mean_orig, safe_std, active_mask, std_cov


def solve_residual_block(
    X: Any,
    residuals: Any,
    *,
    hidden_dim: int = 256,
    activation: ActivationKind = "relu",
    projection_kind: ProjectionKind = "orthogonal_random",
    lambdas: float | Sequence[float] | None = None,
    seed: int = 0,
    chunk_size: int = 2048,
    dtype: torch.dtype | None = None,
) -> ResidualBlockSolution:
    """Construct a real nonlinear hidden layer and closed-form output projection to reduce
    model residual error ``E = Y - f(X)`` with zero gradient descent.

    Steps:
    1. Builds standardized input projection ``(W_in, b_in)`` using ``projection_kind``
       (``"orthogonal_random"``, ``"svd_whitened"``, or ``"gaussian_random"``).
    2. Computes hidden activations ``H = phi(X W_in^T + b_in)`` in chunks of ``chunk_size``.
    3. Solves ``(W_out, b_out)`` via exact LOO ridge regression (:func:`ridge_fit` or
       out-of-core :func:`stream_ridge_fit` when ``n > 4 * hidden_dim``).
    4. Solves closed-form optimal LOO damping ``alpha* in [0, 1]`` minimizing exact PRESS/LOO
       residual MSE so out-of-sample error never increases over the zero-residual baseline.
    """
    h_dim = _check_pos_int(hidden_dim, "hidden_dim")
    if activation not in _ACTIVATIONS:
        raise FeedbackError(
            f"activation must be one of {sorted(_ACTIVATIONS)}, got {activation!r}",
            code="fb.invalid",
        )
    if projection_kind not in _PROJECTIONS:
        raise FeedbackError(
            f"projection_kind must be one of {sorted(_PROJECTIONS)}, got {projection_kind!r}",
            code="fb.invalid",
        )
    s_int = _check_seed(seed)
    c_size = _check_pos_int(chunk_size, "chunk_size")

    if dtype is not None:
        if not isinstance(dtype, torch.dtype) or dtype not in _SUPPORTED_TARGET_DTYPES:
            raise FeedbackError(
                f"dtype must be None or one of float64/float32/float16/bfloat16, got {dtype!r}",
                code="fb.invalid",
            )
        mod_dtype = dtype
    elif isinstance(X, torch.Tensor) and X.dtype in _SUPPORTED_TARGET_DTYPES:
        mod_dtype = X.dtype
    else:
        mod_dtype = torch.float64

    n_insp, d_insp, k_insp, y1d_insp, chunkable = _inspect_in_memory_dims(X, residuals)
    if chunkable:
        n, d_in, d_out, y_was_1d = n_insp, d_insp, k_insp, y1d_insp
        x_src: Any = X
        e_src: Any = residuals
    else:
        x_arr = _as_2d_matrix(X, "X")
        n, d_in = int(x_arr.shape[0]), int(x_arr.shape[1])
        e_arr, y_was_1d = _as_targets(residuals, "residuals", n)
        d_out = int(e_arr.shape[1])
        x_src = x_arr
        e_src = e_arr[:, 0] if y_was_1d else e_arr

    if n < 2:
        raise FeedbackError(
            f"solve_residual_block requires at least 2 samples for LOO selection, got n={n}",
            code="fb.invalid",
        )

    mod_device = X.device if isinstance(X, torch.Tensor) else torch.device("cpu")

    rng = np.random.default_rng(s_int)

    with torch.no_grad():
        # 1. Input standardization stats (+ standardized covariance for svd_whitened)
        x_mean, x_std, active_mask, std_cov = _compute_input_stats_and_cov(
            x_src, n, d_in, c_size, need_cov=(projection_kind == "svd_whitened")
        )

        # 2. Construct projection matrix P (h_dim, d_in) and bias c (h_dim,) in standardized coords
        if projection_kind == "orthogonal_random":
            p_mat = _orthogonal_random_rows(h_dim, d_in, rng)
            c_vec = _sample_hidden_biases(h_dim, activation, rng)
        elif projection_kind == "gaussian_random":
            p_mat = rng.standard_normal((h_dim, d_in)) / math.sqrt(float(d_in))
            c_vec = _sample_hidden_biases(h_dim, activation, rng)
        else:
            # svd_whitened: top whitened principal directions + bidirectional & random completions
            assert std_cov is not None
            raw_eigs, raw_v = np.linalg.eigh(std_cov)
            eigs_desc = np.maximum(raw_eigs[::-1], 0.0)
            v_desc = raw_v[:, ::-1]
            r_take = min(d_in, h_dim)
            whitened = v_desc[:, :r_take].T / np.sqrt(eigs_desc[:r_take] + 1e-4)[:, None]
            rows_list: list[NDArray[np.float64]] = [whitened]
            rem = h_dim - r_take
            if rem > 0:
                neg_take = min(r_take, rem)
                rows_list.append(-whitened[:neg_take])
                rem -= neg_take
            if rem > 0:
                q_extra = _orthogonal_random_rows(rem, r_take, rng)
                rows_list.append(q_extra @ whitened)
            p_mat = np.ascontiguousarray(np.vstack(rows_list), dtype=np.float64)
            # Normalize each row so pre-activations stay O(1)
            row_norms = np.linalg.norm(p_mat, axis=1, keepdims=True)
            p_mat = np.where(row_norms > 1e-12, p_mat / np.maximum(row_norms, 1e-12), p_mat)
            c_vec = _sample_hidden_biases(h_dim, activation, rng)

        # Fold input standardization (x - x_mean) / x_std directly into (W_in, b_in),
        # zeroing out constant/near-constant feature columns so huge constant features
        # (e.g. 1e10 in float32) contribute exactly 0 and never fold into b_in.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            w_in_np = np.where(active_mask[None, :], p_mat / x_std[None, :], 0.0)
        w_in_np = np.ascontiguousarray(w_in_np, dtype=np.float64)
        active_x_mean = np.where(active_mask, x_mean, 0.0)
        b_shift = _safe_matmul(w_in_np, active_x_mean[:, None]).reshape(h_dim)
        b_in_np = np.ascontiguousarray(c_vec - b_shift, dtype=np.float64)
        if not (bool(np.all(np.isfinite(w_in_np))) and bool(np.all(np.isfinite(b_in_np)))):
            raise FeedbackError(
                "residual block input projection overflowed float64", code="fb.overflow"
            )

        def _hidden_chunk(xb: NDArray[np.float64]) -> NDArray[np.float64]:
            pre = _safe_matmul(xb, w_in_np.T) + b_in_np[None, :]
            if not bool(np.all(np.isfinite(pre))):
                raise FeedbackError(
                    "residual block pre-activations overflowed float64", code="fb.overflow"
                )
            return _apply_activation_np(pre, activation)

        # 3. Solve output projection W_out via streaming/chunked LOO ridge regression
        use_streaming = n > 4 * h_dim
        if use_streaming:

            def _hidden_iter() -> Iterable[tuple[NDArray[np.float64], NDArray[np.float64]]]:
                for start in range(0, n, c_size):
                    end = min(start + c_size, n)
                    xb = _as_2d_matrix(x_src[start:end], "X")
                    eb, _ = _as_targets(e_src[start:end], "residuals", int(xb.shape[0]))
                    yield (_hidden_chunk(xb), eb)

            rf = stream_ridge_fit(
                _hidden_iter,
                lambdas=lambdas,
                fit_intercept=True,
                auto_loo=True,
            )
        else:
            h_full = np.empty((n, h_dim), dtype=np.float64)
            e_full = np.empty((n, d_out), dtype=np.float64)
            for start in range(0, n, c_size):
                end = min(start + c_size, n)
                xb = _as_2d_matrix(x_src[start:end], "X")
                eb, _ = _as_targets(e_src[start:end], "residuals", int(xb.shape[0]))
                h_full[start:end] = _hidden_chunk(xb)
                e_full[start:end] = eb
            rf = ridge_fit(
                h_full,
                e_full,
                lambdas=lambdas,
                auto_loo=True,
                fit_intercept=True,
                chunk_size=c_size,
            )

        w_out_ridge = rf.weights.numpy()  # shape (h_dim, d_out)
        if w_out_ridge.ndim == 1:
            w_out_ridge = w_out_ridge[:, None]
        assert rf.intercept is not None
        b_out_np = rf.intercept.numpy().reshape(d_out).copy()
        best_lam = rf.best_lambda

        # 4. Compute exact optimal LOO damping alpha* in [0, 1] and before/after MSEs in
        # scale-normalized chunks so extreme residuals (e.g. 3e153 * Z) never overflow sums.
        h_scale = 0.0
        h_mean_s = np.zeros(h_dim, dtype=np.float64)
        g_h_s = np.zeros((h_dim, h_dim), dtype=np.float64)
        cnt_h = 0
        for start in range(0, n, c_size):
            end = min(start + c_size, n)
            xb = _as_2d_matrix(x_src[start:end], "X")
            hb = _hidden_chunk(xb)
            m = int(hb.shape[0])
            ch = float(np.max(np.abs(hb)))
            if ch > h_scale:
                new_h_scale = _pow2_scale(ch)
                if new_h_scale > h_scale:
                    rh = _safe_ratio(h_scale, new_h_scale)
                    rh2 = 0.0 if rh == 0.0 else (0.0 if 2.0 * math.log(rh) < -745.0 else rh * rh)
                    h_mean_s = h_mean_s * rh
                    g_h_s = g_h_s * rh2
                    h_scale = new_h_scale
            hs = _safe_div_scale(hb, h_scale)
            mb = np.mean(hs, axis=0)
            hc = hs - mb[None, :]
            if cnt_h == 0:
                h_mean_s = mb
                g_h_s = hc.T @ hc
                cnt_h = m
            else:
                n_new = cnt_h + m
                dx = mb - h_mean_s
                w_chan = (float(cnt_h) * float(m)) / float(n_new)
                h_mean_s = h_mean_s + (float(m) / float(n_new)) * dx
                g_h_s += (hc.T @ hc) + w_chan * np.outer(dx, dx)
                cnt_h = n_new

        g_h_s = 0.5 * (g_h_s + g_h_s.T)
        if h_scale == 0.0 or float(np.max(np.abs(g_h_s))) == 0.0:
            eigs_h_s = np.zeros(h_dim, dtype=np.float64)
            v_h = np.eye(h_dim, dtype=np.float64)
        else:
            raw_eh, raw_vh = np.linalg.eigh(g_h_s)
            eigs_h_s = np.maximum(raw_eh[::-1], 0.0).copy()
            v_h = np.ascontiguousarray(raw_vh[:, ::-1], dtype=np.float64)
        e_h_max = float(eigs_h_s[0]) if eigs_h_s.size > 0 else 0.0
        _, inv_h_s = _gram_inv_eig_factors(
            eigs_h_s,
            e_h_max,
            h_scale,
            n,
            h_dim,
            lam_orig=best_lam,
            lam_scaled=None,
        )
        inv_h_finite = bool(np.all(np.isfinite(inv_h_s)))
        inv_h_safe = np.where(np.isfinite(inv_h_s), inv_h_s, 0.0)

        e_scale = 0.0
        before_ss_s = 0.0
        dot_e_ehat_s = 0.0
        norm2_ehat_s = 0.0
        dot_e_eloo_s = 0.0
        norm2_eloo_s = 0.0
        loo_singular = not inv_h_finite
        intercept_h = 1.0 / float(n)

        for start in range(0, n, c_size):
            end = min(start + c_size, n)
            xb = _as_2d_matrix(x_src[start:end], "X")
            eb, _ = _as_targets(e_src[start:end], "residuals", int(xb.shape[0]))
            hb = _hidden_chunk(xb)
            ehat_b = _safe_matmul(hb, w_out_ridge) + b_out_np[None, :]
            if not bool(np.all(np.isfinite(ehat_b))):
                raise FeedbackError(
                    "residual block predictions overflowed float64", code="fb.overflow"
                )

            ce = max(float(np.max(np.abs(eb))), float(np.max(np.abs(ehat_b))))
            if ce > e_scale:
                new_e_scale = _pow2_scale(ce)
                if new_e_scale > e_scale:
                    re = _safe_ratio(e_scale, new_e_scale)
                    re2 = 0.0 if re == 0.0 else (0.0 if 2.0 * math.log(re) < -745.0 else re * re)
                    before_ss_s *= re2
                    dot_e_ehat_s *= re2
                    norm2_ehat_s *= re2
                    dot_e_eloo_s *= re2
                    norm2_eloo_s *= re2
                    e_scale = new_e_scale

            eb_s = _safe_div_scale(eb, e_scale)
            ehat_s = _safe_div_scale(ehat_b, e_scale)
            before_ss_s += float(np.sum(eb_s * eb_s))
            dot_e_ehat_s += float(np.sum(eb_s * ehat_s))
            norm2_ehat_s += float(np.sum(ehat_s * ehat_s))

            hs = _safe_div_scale(hb, h_scale)
            z_b = (hs - h_mean_s[None, :]) @ v_h
            h_diag_b = np.clip((z_b * z_b) @ inv_h_safe + intercept_h, 0.0, 1.0)
            if float(np.max(h_diag_b)) >= 1.0 - 1e-12:
                loo_singular = True
            elif not loo_singular:
                res_s = eb_s - ehat_s
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    eloo_s = eb_s - (res_s / (1.0 - h_diag_b)[:, None])
                    d_term = float(np.sum(eb_s * eloo_s))
                    n_term = float(np.sum(eloo_s * eloo_s))
                if math.isfinite(d_term) and math.isfinite(n_term):
                    dot_e_eloo_s += d_term
                    norm2_eloo_s += n_term
                else:
                    loo_singular = True

        nk = float(n * d_out)
        before_mse_s = before_ss_s / nk
        before_mse = _scale_sq_metric(before_mse_s, e_scale)
        if not math.isfinite(before_mse):
            raise FeedbackError("solve_residual_block MSE overflowed float64", code="fb.overflow")

        if before_mse_s == 0.0 or e_scale == 0.0:
            alpha_star = 0.0
            after_mse = 0.0
            after_loo_mse = 0.0
            train_r2_gain = 0.0
            loo_r2_gain = 0.0
        else:
            if (
                not loo_singular
                and norm2_eloo_s > 0.0
                and math.isfinite(dot_e_eloo_s)
                and math.isfinite(norm2_eloo_s)
            ):
                raw_alpha = dot_e_eloo_s / norm2_eloo_s
                alpha_star = _canonical_zero(min(1.0, max(0.0, raw_alpha)))
                loo_ss_damped_s = max(
                    0.0,
                    before_ss_s
                    - 2.0 * alpha_star * dot_e_eloo_s
                    + (alpha_star * alpha_star) * norm2_eloo_s,
                )
                after_loo_mse_s = loo_ss_damped_s / nk
                after_loo_mse = _scale_sq_metric(after_loo_mse_s, e_scale)
            else:
                # Safe zero-op when LOO leverage is singular or non-finite
                alpha_star = 0.0
                after_loo_mse_s = before_mse_s
                after_loo_mse = before_mse

            train_ss_damped_s = max(
                0.0,
                before_ss_s
                - 2.0 * alpha_star * dot_e_ehat_s
                + (alpha_star * alpha_star) * norm2_ehat_s,
            )
            after_mse_s = train_ss_damped_s / nk
            after_mse = _scale_sq_metric(after_mse_s, e_scale)
            if not (math.isfinite(after_mse) and math.isfinite(after_loo_mse)):
                raise FeedbackError(
                    "solve_residual_block MSE overflowed float64", code="fb.overflow"
                )
            train_r2_gain = _canonical_zero((before_mse_s - after_mse_s) / before_mse_s)
            loo_r2_gain = _canonical_zero((before_mse_s - after_loo_mse_s) / before_mse_s)

        w_in_t = torch.from_numpy(np.where(w_in_np == 0.0, 0.0, w_in_np).copy()).to(torch.float64)
        b_in_t = torch.from_numpy(np.where(b_in_np == 0.0, 0.0, b_in_np).copy()).to(torch.float64)
        w_out_t_np = np.ascontiguousarray(w_out_ridge.T, dtype=np.float64)  # (d_out, h_dim)
        w_out_t = torch.from_numpy(np.where(w_out_t_np == 0.0, 0.0, w_out_t_np).copy()).to(
            torch.float64
        )
        b_out_t = torch.from_numpy(np.where(b_out_np == 0.0, 0.0, b_out_np).copy()).to(
            torch.float64
        )

        module = SolvedResidualBlock(
            w_in_t,
            b_in_t,
            w_out_t,
            b_out_t,
            alpha=alpha_star,
            activation=activation,
            squeeze_1d=y_was_1d,
            dtype=mod_dtype,
            device=mod_device,
        )
        if not (
            bool(torch.isfinite(module.linear_in.weight).all().item())
            and bool(torch.isfinite(module.linear_in.bias).all().item())
            and bool(torch.isfinite(module.linear_out.weight).all().item())
            and bool(torch.isfinite(module.linear_out.bias).all().item())
            and bool(torch.isfinite(module.damping).all().item())
        ):
            raise FeedbackError(
                f"solve_residual_block parameters overflowed target dtype {mod_dtype}",
                code="fb.overflow",
            )

    return ResidualBlockSolution(
        module=module,
        w_in=w_in_t,
        b_in=b_in_t,
        w_out=w_out_t,
        b_out=b_out_t,
        alpha=alpha_star,
        best_lambda=best_lam,
        activation=activation,
        projection_kind=projection_kind,
        before_mse=before_mse,
        after_mse=after_mse,
        after_loo_mse=after_loo_mse,
        train_r2_gain=train_r2_gain,
        loo_r2_gain=loo_r2_gain,
        effective_dof=rf.effective_dof,
        n_samples=n,
        d_in=d_in,
        hidden_dim=h_dim,
        d_out=d_out,
    )


# ----------------------------------------- 2. 2D/3D Whitened Spatial/Volumetric Patch Filters


@dataclass(frozen=True)
class PatchFilterBank:
    """Closed-form 2D/3D ZCA-whitened convolutional filter bank with SNR diagnostics."""

    conv: nn.Conv2d | nn.Conv3d
    kernels: torch.Tensor
    bias: torch.Tensor
    patch_mean: torch.Tensor
    zca_matrix: torch.Tensor
    eigenvalues: tuple[float, ...]
    explained_variance_ratio: float
    condition_number_before: float
    condition_number_after: float
    effective_rank: float
    estimated_snr: float
    spatial_dims: Literal[2, 3]
    patch_shape: tuple[int, ...]
    in_channels: int
    n_filters: int
    n_patches_used: int
    method: FilterMethod
    eps: float

    def to_json(self) -> dict[str, Any]:
        return {
            "bias": self.bias.tolist(),
            "condition_number_after": self.condition_number_after,
            "condition_number_before": self.condition_number_before,
            "effective_rank": self.effective_rank,
            "eigenvalues": list(self.eigenvalues),
            "eps": self.eps,
            "estimated_snr": self.estimated_snr,
            "explained_variance_ratio": self.explained_variance_ratio,
            "in_channels": self.in_channels,
            "kernels": self.kernels.tolist(),
            "method": self.method,
            "n_filters": self.n_filters,
            "n_patches_used": self.n_patches_used,
            "patch_mean": self.patch_mean.tolist(),
            "patch_shape": list(self.patch_shape),
            "spatial_dims": self.spatial_dims,
        }


def _to_nd_f64(samples: object) -> tuple[NDArray[np.float64], torch.dtype, torch.device]:
    if isinstance(samples, torch.Tensor):
        if samples.dtype == torch.bool or samples.is_complex():
            raise FeedbackError(
                f"samples must be real numeric (not bool/complex), got {samples.dtype}",
                code="fb.invalid",
            )
        if samples.ndim not in (4, 5) or samples.numel() == 0:
            raise FeedbackError(
                f"samples must be a non-empty 4-D (N,C,H,W) or 5-D (N,C,D,H,W) tensor, "
                f"got shape {tuple(samples.shape)}",
                code="fb.invalid",
            )
        out_dtype = samples.dtype if samples.dtype in _SUPPORTED_TARGET_DTYPES else torch.float64
        out_device = samples.device
        arr = samples.detach().cpu().to(torch.float64).numpy()
    elif isinstance(samples, np.ndarray):
        if samples.dtype == np.bool_ or samples.dtype.kind not in {"i", "u", "f"}:
            raise FeedbackError(
                f"samples must be real numeric (not bool/complex), got dtype {samples.dtype}",
                code="fb.invalid",
            )
        if samples.ndim not in (4, 5) or samples.size == 0:
            raise FeedbackError(
                f"samples must be a non-empty 4-D (N,C,H,W) or 5-D (N,C,D,H,W) array, "
                f"got shape {samples.shape}",
                code="fb.invalid",
            )
        out_dtype = torch.float64
        out_device = torch.device("cpu")
        arr = np.ascontiguousarray(samples, dtype=np.float64)
    else:
        raise FeedbackError(
            f"samples must be a torch.Tensor or np.ndarray, got {type(samples).__name__}",
            code="fb.invalid",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise FeedbackError("samples contains non-finite values (NaN or Inf)", code="fb.nonfinite")
    return arr, out_dtype, out_device


def _spherical_kmeans(
    z_white: NDArray[np.float64],
    n_filters: int,
    rng: np.random.Generator,
    *,
    n_iter: int = 15,
) -> NDArray[np.float64]:
    """Coates-Ng (2012) spherical k-means on ZCA-whitened patches (zero autograd)."""
    m, p_dim = int(z_white.shape[0]), int(z_white.shape[1])
    # Scale-normalize by max row norm at entry so small-scale inputs work identically
    norms = np.linalg.norm(z_white, axis=1)
    max_norm = float(np.max(norms)) if norms.size > 0 else 0.0
    if max_norm > 0.0 and math.isfinite(max_norm):
        z_white = _safe_div_scale(z_white, max_norm)
        norms = np.linalg.norm(z_white, axis=1)
    nonzero_idx = np.flatnonzero(norms > 1e-12)

    # Initialize dictionary D (n_filters, p_dim) with unit-norm rows
    if nonzero_idx.size >= n_filters:
        init_idx = rng.choice(nonzero_idx, size=n_filters, replace=False)
        d_mat = z_white[init_idx] / norms[init_idx, None]
    elif nonzero_idx.size > 0:
        d_mat = rng.standard_normal((n_filters, p_dim))
        k_nz = nonzero_idx.size
        d_mat[:k_nz] = z_white[nonzero_idx] / norms[nonzero_idx, None]
        d_norms = np.linalg.norm(d_mat, axis=1, keepdims=True)
        d_mat = d_mat / np.maximum(d_norms, 1e-12)
    else:
        d_mat = _orthogonal_random_rows(n_filters, p_dim, rng)
        d_norms = np.linalg.norm(d_mat, axis=1, keepdims=True)
        d_mat = d_mat / np.maximum(d_norms, 1e-12)
        return d_mat

    for _ in range(n_iter):
        # Soft-assignment inner products S = Z @ D^T (m, n_filters)
        dots = z_white @ d_mat.T
        best_j = np.argmax(np.abs(dots), axis=1)
        best_s = dots[np.arange(m), best_j]
        new_d = np.zeros_like(d_mat)
        for j in range(n_filters):
            mask_j = best_j == j
            if bool(np.any(mask_j)):
                new_d[j] = (best_s[mask_j, None] * z_white[mask_j]).sum(axis=0)
        row_norms = np.linalg.norm(new_d, axis=1)
        dead = row_norms <= 1e-12
        if bool(np.any(dead)):
            n_dead = int(np.sum(dead))
            repl = rng.standard_normal((n_dead, p_dim))
            repl /= np.maximum(np.linalg.norm(repl, axis=1, keepdims=True), 1e-12)
            new_d[dead] = repl
            row_norms = np.linalg.norm(new_d, axis=1)
        d_mat = new_d / row_norms[:, None]

    return np.ascontiguousarray(d_mat, dtype=np.float64)


def construct_whitened_patch_filters(
    samples: Any,
    *,
    patch_shape: Sequence[int],
    n_filters: int = 32,
    method: FilterMethod = "zca_svd",
    eps: float = 1e-2,
    max_patches: int = 4096,
    seed: int = 0,
    stride: int | tuple[int, ...] = 1,
    padding: int | tuple[int, ...] = 0,
    dtype: torch.dtype | None = None,
) -> PatchFilterBank:
    """Domain-agnostic 2D and 3D closed-form spatial/volumetric patch filter constructor.

    Accepts 4-D ``(N, C, H, W)`` or 5-D ``(N, C, D, H, W)`` tensors/arrays, samples up to
    ``max_patches`` patches deterministically, centers and ZCA-whitens them with regularization
    ``eps``, extracts ``n_filters`` unit-normalized convolutional kernels of shape
    ``(n_filters, C, *patch_shape)`` via ``"zca_svd"`` or ``"spherical_kmeans"``, and returns
    a ready-to-run :class:`torch.nn.Conv2d` or :class:`torch.nn.Conv3d` layer with explained
    variance and SNR conditioning diagnostics.
    """
    arr, inferred_dtype, conv_device = _to_nd_f64(samples)
    spatial_dims: Literal[2, 3] = 2 if arr.ndim == 4 else 3

    if isinstance(patch_shape, str | bytes) or not isinstance(patch_shape, Sequence):
        raise FeedbackError(
            f"patch_shape must be a sequence of {spatial_dims} positive ints",
            code="fb.invalid",
        )
    if len(patch_shape) != spatial_dims:
        raise FeedbackError(
            f"patch_shape length ({len(patch_shape)}) must match spatial dims ({spatial_dims})",
            code="fb.invalid",
        )
    p_shape = tuple(_check_pos_int(v, f"patch_shape[{i}]") for i, v in enumerate(patch_shape))
    n_filt = _check_pos_int(n_filters, "n_filters")
    if method not in _FILTER_METHODS:
        raise FeedbackError(
            f"method must be one of {sorted(_FILTER_METHODS)}, got {method!r}",
            code="fb.invalid",
        )
    eps_f = _check_pos_float(eps, "eps")
    max_p = _check_pos_int(max_patches, "max_patches")
    s_int = _check_seed(seed)

    if dtype is not None:
        if not isinstance(dtype, torch.dtype) or dtype not in _SUPPORTED_TARGET_DTYPES:
            raise FeedbackError(
                f"dtype must be None or one of float64/float32/float16/bfloat16, got {dtype!r}",
                code="fb.invalid",
            )
        conv_dtype = dtype
    else:
        conv_dtype = inferred_dtype

    def _norm_spatial_int(val: object, name: str, *, min_val: int) -> tuple[int, ...]:
        if isinstance(val, bool | np.bool_):
            raise FeedbackError(f"{name} must not be bool", code="fb.invalid")
        if isinstance(val, int | np.integer):
            iv = int(val)
            if iv < min_val:
                raise FeedbackError(f"{name} must be >= {min_val}, got {iv}", code="fb.invalid")
            return tuple(iv for _ in range(spatial_dims))
        if isinstance(val, str | bytes) or not isinstance(val, Sequence):
            raise FeedbackError(
                f"{name} must be an int or {spatial_dims}-tuple of ints", code="fb.invalid"
            )
        if len(val) != spatial_dims:
            raise FeedbackError(
                f"{name} length ({len(val)}) must match spatial dims ({spatial_dims})",
                code="fb.invalid",
            )
        out_t: list[int] = []
        for idx, elem in enumerate(val):
            if isinstance(elem, bool | np.bool_) or not isinstance(elem, int | np.integer):
                raise FeedbackError(
                    f"{name}[{idx}] must be an int, got {type(elem).__name__}", code="fb.invalid"
                )
            iv = int(elem)
            if iv < min_val:
                raise FeedbackError(
                    f"{name}[{idx}] must be >= {min_val}, got {iv}", code="fb.invalid"
                )
            out_t.append(iv)
        return tuple(out_t)

    stride_t = _norm_spatial_int(stride, "stride", min_val=1)
    padding_t = _norm_spatial_int(padding, "padding", min_val=0)

    n_samples, in_c = int(arr.shape[0]), int(arr.shape[1])
    spatial_sizes = tuple(int(v) for v in arr.shape[2:])
    for ax, (ps, ss) in enumerate(zip(p_shape, spatial_sizes, strict=True)):
        if ps > ss:
            raise FeedbackError(
                f"patch_shape[{ax}]={ps} exceeds sample spatial size {ss}",
                code="fb.invalid",
            )

    starts = tuple(ss - ps + 1 for ss, ps in zip(spatial_sizes, p_shape, strict=True))
    total_avail = n_samples * math.prod(starts)
    m_patches = min(total_avail, max_p)
    p_dim = in_c * math.prod(p_shape)
    rng = np.random.default_rng(s_int)

    with torch.no_grad():
        # Extract up to max_patches deterministically with O(max_patches * p_dim) memory
        patches = np.empty((m_patches, p_dim), dtype=np.float64)
        if total_avail <= max_p:
            idx_out = 0
            if spatial_dims == 2:
                kh, kw = p_shape
                oh, ow = starts
                for ni in range(n_samples):
                    for hi in range(oh):
                        for wi in range(ow):
                            patches[idx_out] = arr[ni, :, hi : hi + kh, wi : wi + kw].reshape(p_dim)
                            idx_out += 1
            else:
                kd, kh, kw = p_shape
                od, oh, ow = starts
                for ni in range(n_samples):
                    for di in range(od):
                        for hi in range(oh):
                            for wi in range(ow):
                                patches[idx_out] = arr[
                                    ni, :, di : di + kd, hi : hi + kh, wi : wi + kw
                                ].reshape(p_dim)
                                idx_out += 1
        else:
            # Sample m_patches unique coordinates in O(m_patches) without allocating total_avail
            chosen_flat: set[int] = set()
            coords_flat: list[int] = []
            while len(coords_flat) < m_patches:
                need = m_patches - len(coords_flat)
                draw = rng.integers(0, total_avail, size=max(need * 2, 16), dtype=np.int64)
                for flat_id in draw.tolist():
                    if flat_id not in chosen_flat:
                        chosen_flat.add(flat_id)
                        coords_flat.append(flat_id)
                        if len(coords_flat) >= m_patches:
                            break
            if spatial_dims == 2:
                kh, kw = p_shape
                oh, ow = starts
                per_sample = oh * ow
                for idx_out, flat_id in enumerate(coords_flat):
                    ni, rem = divmod(flat_id, per_sample)
                    hi, wi = divmod(rem, ow)
                    patches[idx_out] = arr[ni, :, hi : hi + kh, wi : wi + kw].reshape(p_dim)
            else:
                kd, kh, kw = p_shape
                od, oh, ow = starts
                plane = oh * ow
                per_sample = od * plane
                for idx_out, flat_id in enumerate(coords_flat):
                    ni, rem = divmod(flat_id, per_sample)
                    di, rem2 = divmod(rem, plane)
                    hi, wi = divmod(rem2, ow)
                    patches[idx_out] = arr[ni, :, di : di + kd, hi : hi + kh, wi : wi + kw].reshape(
                        p_dim
                    )

        # Center patches and compute scale-invariant covariance + ZCA whitening transform
        mu = _safe_col_mean(patches).reshape(p_dim)
        p_centered = patches - mu[None, :]
        if not bool(np.all(np.isfinite(p_centered))):
            raise FeedbackError("centering patches overflowed float64", code="fb.overflow")
        denom_cov = float(max(m_patches - 1, 1))
        p_scale = float(np.max(np.abs(p_centered)))

        if p_scale == 0.0:
            p_unit = np.zeros_like(p_centered)
            eigs_u = np.zeros(p_dim, dtype=np.float64)
            e_desc = np.eye(p_dim, dtype=np.float64)
            white_eigs = np.zeros(p_dim, dtype=np.float64)
            zca_norm_mat = np.eye(p_dim, dtype=np.float64)
            zca_mat = (1.0 / math.sqrt(eps_f)) * np.eye(p_dim, dtype=np.float64)
            z_white_norm = np.zeros_like(p_centered)
        else:
            p_unit = _safe_div_scale(p_centered, p_scale)
            cov_u = (p_unit.T @ p_unit) / denom_cov
            cov_u = 0.5 * (cov_u + cov_u.T)
            raw_eigs_u, raw_e = np.linalg.eigh(cov_u)
            eigs_u = np.maximum(raw_eigs_u[::-1], 0.0).copy()
            e_desc = np.ascontiguousarray(raw_e[:, ::-1], dtype=np.float64)

            log_p2 = 2.0 * math.log(p_scale)
            log_eps = math.log(eps_f)
            log_inv_sqrt = np.empty(p_dim, dtype=np.float64)
            white_eigs = np.zeros(p_dim, dtype=np.float64)
            for j in range(p_dim):
                eu = float(eigs_u[j])
                if eu <= 0.0:
                    log_inv_sqrt[j] = -0.5 * log_eps
                    white_eigs[j] = 0.0
                else:
                    log_eig = log_p2 + math.log(eu)
                    log_denom = float(np.logaddexp(log_eig, log_eps))
                    log_inv_sqrt[j] = -0.5 * log_denom
                    diff = log_eps - log_eig
                    if diff > 709.0:
                        white_eigs[j] = 0.0
                    elif diff < -709.0:
                        white_eigs[j] = 1.0
                    else:
                        white_eigs[j] = 1.0 / (1.0 + math.exp(diff))

            max_log_inv = float(np.max(log_inv_sqrt))
            inv_sqrt_rel = np.array(
                [
                    0.0 if (float(lv) - max_log_inv) < -745.0 else math.exp(float(lv) - max_log_inv)
                    for lv in log_inv_sqrt.tolist()
                ],
                dtype=np.float64,
            )
            zca_norm_mat = (e_desc * inv_sqrt_rel[None, :]) @ e_desc.T
            zca_norm_mat = 0.5 * (zca_norm_mat + zca_norm_mat.T)
            if max_log_inv > _LOG_MAX_F64:
                raise FeedbackError("ZCA matrix overflowed float64", code="fb.overflow")
            zca_scale_factor = 0.0 if max_log_inv < -745.0 else math.exp(max_log_inv)
            zca_mat = _safe_scale(zca_norm_mat, zca_scale_factor)
            z_white_norm = p_unit @ zca_norm_mat

        # Diagnostics: strictly scale-invariant across 1e-100, 1e80, and 1e160
        e_u_max = float(eigs_u[0]) if eigs_u.size > 0 else 0.0
        k_ev = min(n_filt, p_dim)
        if p_scale > 0.0 and e_u_max > 0.0:
            e_rel = eigs_u / e_u_max
            rel_sum = float(math.fsum(e_rel.tolist()))
            rel_sq_sum = float(math.fsum((e_rel * e_rel).tolist()))
            ev_ratio = _canonical_zero(min(1.0, float(math.fsum(e_rel[:k_ev].tolist())) / rel_sum))
            eff_rank = _canonical_zero(
                (rel_sum * rel_sum) / rel_sq_sum if rel_sq_sum > 0.0 else 0.0
            )
            min_pos_floor = max(float(e_rel[-1]), 1e-12)
            cond_before = _canonical_zero(1.0 / min_pos_floor)
            w_max = float(white_eigs[0]) if white_eigs.size > 0 else 0.0
            if w_max > 0.0:
                min_white_floor = max(float(white_eigs[-1]), 1e-12 * w_max)
                cond_after = _canonical_zero(w_max / min_white_floor)
            else:
                cond_after = 1.0
            split_idx = max(1, p_dim // 2)
            noise_u = float(np.mean(eigs_u[split_idx:])) if split_idx < p_dim else float(eigs_u[-1])
            sig_u = float(np.mean(eigs_u[: min(k_ev, split_idx)]))
            log_eps_u = math.log(eps_f) - 2.0 * math.log(p_scale)
            eps_u = (
                math.inf
                if log_eps_u > _LOG_MAX_F64
                else (0.0 if log_eps_u < -745.0 else math.exp(log_eps_u))
            )
            snr_denom = max(noise_u, eps_u, 1e-12 * e_u_max)
            est_snr = (
                0.0
                if not math.isfinite(snr_denom)
                else _canonical_zero(max(0.0, sig_u - noise_u) / snr_denom)
            )
        else:
            ev_ratio = 0.0
            eff_rank = 0.0
            cond_before = 1.0
            cond_after = 1.0
            est_snr = 0.0

        # Extract n_filters normalized conv kernels in input space
        if method == "zca_svd":
            # Select maximally informative, low-correlation rows of the ZCA whitening matrix via
            # pivoted Cholesky on the whitened covariance C_w = E diag(white_eigs) E^T so conv(imgs)
            # genuinely whitens correlated patches and reflects eps cleanly.
            c_w = (e_desc * white_eigs[None, :]) @ e_desc.T
            c_w = 0.5 * (c_w + c_w.T)
            take_pos = min(n_filt, p_dim)
            rem_diag = np.maximum(np.diag(c_w).copy(), 0.0)
            chol_l = np.zeros((p_dim, take_pos), dtype=np.float64)
            chosen_rows: list[int] = []
            chosen_set: set[int] = set()
            zca_row_norms = np.linalg.norm(zca_norm_mat, axis=1)
            for k_i in range(take_pos):
                idx_p = int(np.argmax(rem_diag))
                if rem_diag[idx_p] <= 1e-15 or idx_p in chosen_set:
                    avail = [i for i in range(p_dim) if i not in chosen_set]
                    idx_p = max(avail, key=lambda i: float(zca_row_norms[i]))
                    chosen_rows.append(idx_p)
                    chosen_set.add(idx_p)
                    rem_diag[idx_p] = -1.0
                    continue
                chosen_rows.append(idx_p)
                chosen_set.add(idx_p)
                piv = math.sqrt(float(rem_diag[idx_p]))
                col = (c_w[:, idx_p] - chol_l[:, :k_i] @ chol_l[idx_p, :k_i]) / piv
                chol_l[:, k_i] = col
                rem_diag = np.maximum(rem_diag - col * col, 0.0)
                rem_diag[idx_p] = -1.0

            filt_rows: list[NDArray[np.float64]] = [zca_norm_mat[chosen_rows].copy()]
            rem_f = n_filt - take_pos
            if rem_f > 0:
                take_neg = min(rem_f, len(chosen_rows))
                filt_rows.append(-zca_norm_mat[chosen_rows[:take_neg]].copy())
                rem_f -= take_neg
            if rem_f > 0:
                extra_proto = _spherical_kmeans(z_white_norm, rem_f, rng)
                filt_rows.append(extra_proto @ zca_norm_mat)
            k_flat = np.vstack(filt_rows)
        else:
            prototypes = _spherical_kmeans(z_white_norm, n_filt, rng)
            k_flat = prototypes @ zca_norm_mat

        # Unit L2 normalize each conv kernel cleanly
        k_norms = np.linalg.norm(k_flat, axis=1)
        for j in range(n_filt):
            if k_norms[j] > 1e-12:
                k_flat[j] = k_flat[j] / k_norms[j]
            else:
                unit_v = rng.standard_normal(p_dim)
                unit_v /= max(float(np.linalg.norm(unit_v)), 1e-12)
                k_flat[j] = unit_v

        k_flat = np.where(k_flat == 0.0, 0.0, k_flat)
        b_np = -_safe_matmul(k_flat, mu[:, None]).reshape(n_filt)
        if not bool(np.all(np.isfinite(b_np))):
            raise FeedbackError("patch filter bias overflowed float64", code="fb.overflow")
        b_np = np.where(b_np == 0.0, 0.0, b_np)

        kernels_np = k_flat.reshape((n_filt, in_c, *p_shape))
        kernels_t = torch.from_numpy(kernels_np.copy()).to(torch.float64)
        bias_t = torch.from_numpy(b_np.copy()).to(torch.float64)
        mu_t = torch.from_numpy(np.where(mu == 0.0, 0.0, mu).copy()).to(torch.float64)
        zca_t = torch.from_numpy(np.where(zca_mat == 0.0, 0.0, zca_mat).copy()).to(torch.float64)

        conv_layer: nn.Conv2d | nn.Conv3d
        if spatial_dims == 2:
            conv_layer = nn.Conv2d(
                in_channels=in_c,
                out_channels=n_filt,
                kernel_size=(p_shape[0], p_shape[1]),
                stride=(stride_t[0], stride_t[1]),
                padding=(padding_t[0], padding_t[1]),
                bias=True,
                dtype=conv_dtype,
                device=conv_device,
            )
        else:
            conv_layer = nn.Conv3d(
                in_channels=in_c,
                out_channels=n_filt,
                kernel_size=(p_shape[0], p_shape[1], p_shape[2]),
                stride=(stride_t[0], stride_t[1], stride_t[2]),
                padding=(padding_t[0], padding_t[1], padding_t[2]),
                bias=True,
                dtype=conv_dtype,
                device=conv_device,
            )

        conv_layer.weight.copy_(kernels_t.to(device=conv_device, dtype=conv_dtype))
        assert conv_layer.bias is not None
        conv_layer.bias.copy_(bias_t.to(device=conv_device, dtype=conv_dtype))
        if not (
            bool(torch.isfinite(conv_layer.weight).all().item())
            and bool(torch.isfinite(conv_layer.bias).all().item())
        ):
            raise FeedbackError(
                f"construct_whitened_patch_filters parameters overflowed target dtype {conv_dtype}",
                code="fb.overflow",
            )

        reported_eigs = tuple(_report_orig_lambda(float(v), p_scale) for v in eigs_u.tolist())

    return PatchFilterBank(
        conv=conv_layer,
        kernels=kernels_t,
        bias=bias_t,
        patch_mean=mu_t,
        zca_matrix=zca_t,
        eigenvalues=reported_eigs,
        explained_variance_ratio=ev_ratio,
        condition_number_before=cond_before,
        condition_number_after=cond_after,
        effective_rank=eff_rank,
        estimated_snr=est_snr,
        spatial_dims=spatial_dims,
        patch_shape=p_shape,
        in_channels=in_c,
        n_filters=n_filt,
        n_patches_used=m_patches,
        method=method,
        eps=_canonical_zero(eps_f),
    )
