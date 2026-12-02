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
    _F64_EPS,
    _SUPPORTED_TARGET_DTYPES,
    _as_2d_matrix,
    _as_targets,
    _canonical_zero,
    _check_pos_float,
    _check_pos_int,
    _inspect_in_memory_dims,
    _safe_ratio,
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
        self.linear_in = nn.Linear(d_in, hidden_dim, bias=True, dtype=dtype)
        self.linear_out = nn.Linear(hidden_dim, d_out, bias=True, dtype=dtype)
        self.register_buffer("damping", torch.tensor(float(alpha), dtype=dtype))
        with torch.no_grad():
            self.linear_in.weight.copy_(w_in.detach().to(dtype=dtype))
            self.linear_in.bias.copy_(b_in.detach().to(dtype=dtype))
            self.linear_out.weight.copy_(w_out.detach().to(dtype=dtype))
            self.linear_out.bias.copy_(b_out.detach().to(dtype=dtype))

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
    """Generate ``(n_rows, d_in)`` stacked Haar-orthogonal random projection rows scaled by
    ``1 / sqrt(d_in)`` so standardized inputs keep O(1) pre-activation variance."""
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
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    """Chunked Chan-parallel mean, std, and optional standardized covariance of ``X``."""
    count = 0
    mean = np.zeros(d_in, dtype=np.float64)
    m2 = np.zeros(d_in, dtype=np.float64)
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
            rx = _safe_ratio(x_scale, cx)
            rx2 = 0.0 if rx == 0.0 else (0.0 if 2.0 * math.log(rx) < -745.0 else rx * rx)
            mean = mean * rx
            m2 = m2 * rx2
            if cov_acc is not None:
                cov_acc = cov_acc * rx2
            x_scale = cx
        if x_scale == 0.0:
            count += m
            continue
        with np.errstate(under="ignore"):
            xs = xb / x_scale
        mb = np.mean(xs, axis=0)
        xc = xs - mb[None, :]
        m2_b = np.sum(xc * xc, axis=0)
        if count == 0:
            mean = mb
            m2 = m2_b
            if cov_acc is not None:
                cov_acc = xc.T @ xc
            count = m
        else:
            n_new = count + m
            dx = mb - mean
            w_chan = (float(count) * float(m)) / float(n_new)
            mean = mean + (float(m) / float(n_new)) * dx
            m2 = m2 + m2_b + w_chan * (dx * dx)
            if cov_acc is not None:
                cov_acc = cov_acc + (xc.T @ xc) + w_chan * np.outer(dx, dx)
            count = n_new

    if x_scale == 0.0:
        return (
            np.zeros(d_in, dtype=np.float64),
            np.ones(d_in, dtype=np.float64),
            np.zeros((d_in, d_in), dtype=np.float64) if need_cov else None,
        )
    mean_orig = mean * x_scale
    var_s = m2 / float(max(n, 1))
    std_s = np.sqrt(np.maximum(var_s, 0.0))
    std_orig = std_s * x_scale
    safe_std = np.where(std_orig > 1e-12 * max(1.0, x_scale), std_orig, 1.0)

    std_cov: NDArray[np.float64] | None = None
    if cov_acc is not None:
        # Standardized covariance: diag(1/std_s) @ (cov_acc / n) @ diag(1/std_s)
        inv_std_s = np.where(std_s > 1e-12, 1.0 / std_s, 0.0)
        std_cov = (cov_acc / float(max(n, 1))) * np.outer(inv_std_s, inv_std_s)
        std_cov = 0.5 * (std_cov + std_cov.T)
    return mean_orig, safe_std, std_cov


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

    rng = np.random.default_rng(s_int)

    with torch.no_grad():
        # 1. Input standardization stats (+ standardized covariance for svd_whitened)
        x_mean, x_std, std_cov = _compute_input_stats_and_cov(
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

        # Fold input standardization (x - x_mean) / x_std directly into (W_in, b_in)
        w_in_np = np.ascontiguousarray(p_mat / x_std[None, :], dtype=np.float64)
        b_in_np = np.ascontiguousarray(c_vec - (w_in_np @ x_mean), dtype=np.float64)
        if not (bool(np.all(np.isfinite(w_in_np))) and bool(np.all(np.isfinite(b_in_np)))):
            raise FeedbackError(
                "residual block input projection overflowed float64", code="fb.overflow"
            )

        def _hidden_chunk(xb: NDArray[np.float64]) -> NDArray[np.float64]:
            pre = xb @ w_in_np.T + b_in_np[None, :]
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

        # 4. Compute exact optimal LOO damping alpha* in [0, 1] and before/after MSEs in chunks
        # Accumulate centered hidden Gram G_h = H_c^T H_c (h_dim x h_dim) to obtain exact h_ii
        h_mean = np.zeros(h_dim, dtype=np.float64)
        g_h = np.zeros((h_dim, h_dim), dtype=np.float64)
        cnt_h = 0
        for start in range(0, n, c_size):
            end = min(start + c_size, n)
            xb = _as_2d_matrix(x_src[start:end], "X")
            hb = _hidden_chunk(xb)
            m = int(hb.shape[0])
            mb = np.mean(hb, axis=0)
            hc = hb - mb[None, :]
            if cnt_h == 0:
                h_mean = mb
                g_h = hc.T @ hc
                cnt_h = m
            else:
                n_new = cnt_h + m
                dx = mb - h_mean
                w_chan = (float(cnt_h) * float(m)) / float(n_new)
                h_mean = h_mean + (float(m) / float(n_new)) * dx
                g_h += (hc.T @ hc) + w_chan * np.outer(dx, dx)
                cnt_h = n_new

        g_h = 0.5 * (g_h + g_h.T)
        eigs_h, v_h = np.linalg.eigh(g_h)
        eigs_h = np.maximum(eigs_h, 0.0)
        e_h_max = float(np.max(eigs_h)) if eigs_h.size > 0 else 0.0
        tol_h = max(n, h_dim) * _F64_EPS * e_h_max if e_h_max > 0.0 else 0.0
        if best_lam == 0.0:
            inv_h = np.where(eigs_h > tol_h, 1.0 / np.maximum(eigs_h, tol_h + 1e-300), 0.0)
        else:
            inv_h = np.where(eigs_h > tol_h, 1.0 / (eigs_h + best_lam), 0.0)

        before_ss = 0.0
        dot_e_ehat = 0.0
        norm2_ehat = 0.0
        dot_e_eloo = 0.0
        norm2_eloo = 0.0
        loo_singular = False
        intercept_h = 1.0 / float(n)

        for start in range(0, n, c_size):
            end = min(start + c_size, n)
            xb = _as_2d_matrix(x_src[start:end], "X")
            eb, _ = _as_targets(e_src[start:end], "residuals", int(xb.shape[0]))
            hb = _hidden_chunk(xb)
            ehat_b = hb @ w_out_ridge + b_out_np[None, :]
            before_ss += float(np.sum(eb * eb))
            dot_e_ehat += float(np.sum(eb * ehat_b))
            norm2_ehat += float(np.sum(ehat_b * ehat_b))

            z_b = (hb - h_mean[None, :]) @ v_h
            h_diag_b = np.clip((z_b * z_b) @ inv_h + intercept_h, 0.0, 1.0)
            if float(np.max(h_diag_b)) >= 1.0 - 1e-12:
                loo_singular = True
            elif not loo_singular:
                res_b = eb - ehat_b
                eloo_b = eb - (res_b / (1.0 - h_diag_b)[:, None])
                dot_e_eloo += float(np.sum(eb * eloo_b))
                norm2_eloo += float(np.sum(eloo_b * eloo_b))

        nk = float(n * d_out)
        before_mse = _canonical_zero(before_ss / nk)
        if before_mse == 0.0:
            alpha_star = 0.0
            after_mse = 0.0
            after_loo_mse = 0.0
            train_r2_gain = 0.0
            loo_r2_gain = 0.0
        else:
            if not loo_singular and norm2_eloo > 0.0 and math.isfinite(dot_e_eloo):
                raw_alpha = dot_e_eloo / norm2_eloo
                alpha_star = _canonical_zero(min(1.0, max(0.0, raw_alpha)))
                loo_ss_damped = max(
                    0.0,
                    before_ss - 2.0 * alpha_star * dot_e_eloo + (alpha_star**2) * norm2_eloo,
                )
                after_loo_mse = _canonical_zero(loo_ss_damped / nk)
            else:
                alpha_star = 1.0 if norm2_ehat > 0.0 else 0.0
                after_loo_mse = (
                    rf.loo_mse
                    if (rf.loo_mse is not None and math.isfinite(rf.loo_mse))
                    else before_mse
                )
            train_ss_damped = max(
                0.0,
                before_ss - 2.0 * alpha_star * dot_e_ehat + (alpha_star**2) * norm2_ehat,
            )
            after_mse = _canonical_zero(train_ss_damped / nk)
            train_r2_gain = _canonical_zero((before_mse - after_mse) / before_mse)
            loo_r2_gain = _canonical_zero((before_mse - after_loo_mse) / before_mse)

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


def _to_nd_f64(samples: object) -> tuple[NDArray[np.float64], torch.dtype]:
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
        arr = np.ascontiguousarray(samples, dtype=np.float64)
    else:
        raise FeedbackError(
            f"samples must be a torch.Tensor or np.ndarray, got {type(samples).__name__}",
            code="fb.invalid",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise FeedbackError("samples contains non-finite values (NaN or Inf)", code="fb.nonfinite")
    return arr, out_dtype


def _spherical_kmeans(
    z_white: NDArray[np.float64],
    n_filters: int,
    rng: np.random.Generator,
    *,
    n_iter: int = 15,
) -> NDArray[np.float64]:
    """Coates-Ng (2012) spherical k-means on ZCA-whitened patches (zero autograd)."""
    m, p_dim = int(z_white.shape[0]), int(z_white.shape[1])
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
    arr, inferred_dtype = _to_nd_f64(samples)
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

        # Center patches and compute covariance + ZCA whitening transform
        mu = np.mean(patches, axis=0)
        p_centered = patches - mu[None, :]
        denom_cov = float(max(m_patches - 1, 1))
        cov = (p_centered.T @ p_centered) / denom_cov
        cov = 0.5 * (cov + cov.T)

        raw_eigs, raw_e = np.linalg.eigh(cov)
        eigs_desc = np.maximum(raw_eigs[::-1], 0.0).copy()
        e_desc = np.ascontiguousarray(raw_e[:, ::-1], dtype=np.float64)

        inv_sqrt = 1.0 / np.sqrt(eigs_desc + eps_f)
        zca_mat = (e_desc * inv_sqrt[None, :]) @ e_desc.T
        zca_mat = 0.5 * (zca_mat + zca_mat.T)
        z_white = p_centered @ zca_mat

        # Diagnostics: explained variance, conditioning before/after whitening, effective rank, SNR
        total_var = float(math.fsum(eigs_desc.tolist()))
        k_ev = min(n_filt, p_dim)
        if total_var > 0.0:
            ev_ratio = _canonical_zero(
                min(1.0, float(math.fsum(eigs_desc[:k_ev].tolist())) / total_var)
            )
            e_sq_sum = float(math.fsum((eigs_desc * eigs_desc).tolist()))
            eff_rank = _canonical_zero(
                (total_var * total_var) / e_sq_sum if e_sq_sum > 0.0 else 0.0
            )
            min_pos_floor = max(float(eigs_desc[-1]), 1e-12 * float(eigs_desc[0]))
            cond_before = _canonical_zero(float(eigs_desc[0]) / min_pos_floor)
            white_eigs = eigs_desc / (eigs_desc + eps_f)
            min_white_floor = max(float(white_eigs[-1]), 1e-12 * float(white_eigs[0]))
            cond_after = _canonical_zero(float(white_eigs[0]) / min_white_floor)
            split_idx = max(1, p_dim // 2)
            noise_floor = (
                float(np.mean(eigs_desc[split_idx:])) if split_idx < p_dim else float(eigs_desc[-1])
            )
            sig_top = float(np.mean(eigs_desc[: min(k_ev, split_idx)]))
            est_snr = _canonical_zero(max(0.0, sig_top - noise_floor) / max(noise_floor, eps_f))
        else:
            ev_ratio = 0.0
            eff_rank = 0.0
            cond_before = 1.0
            cond_after = 1.0
            est_snr = 0.0

        # Extract n_filters normalized conv kernels in input space
        if method == "zca_svd":
            filt_rows: list[NDArray[np.float64]] = []
            take_pos = min(n_filt, p_dim)
            filt_rows.append(e_desc[:, :take_pos].T.copy())
            rem_f = n_filt - take_pos
            if rem_f > 0:
                take_neg = min(rem_f, p_dim)
                filt_rows.append(-e_desc[:, :take_neg].T.copy())
                rem_f -= take_neg
            if rem_f > 0:
                extra_proto = _spherical_kmeans(z_white, rem_f, rng)
                filt_rows.append(extra_proto @ zca_mat)
            k_flat = np.vstack(filt_rows)
        else:
            prototypes = _spherical_kmeans(z_white, n_filt, rng)
            k_flat = prototypes @ zca_mat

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
        b_np = -(k_flat @ mu)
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
            )

        conv_layer.weight.copy_(kernels_t.to(dtype=conv_dtype))
        assert conv_layer.bias is not None
        conv_layer.bias.copy_(bias_t.to(dtype=conv_dtype))

    return PatchFilterBank(
        conv=conv_layer,
        kernels=kernels_t,
        bias=bias_t,
        patch_mean=mu_t,
        zca_matrix=zca_t,
        eigenvalues=tuple(_canonical_zero(float(v)) for v in eigs_desc.tolist()),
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
