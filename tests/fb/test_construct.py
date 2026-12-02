"""Tests for active closed-form weight and feature constructors (src/arah/fb/construct.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps
from arah.errors import FeedbackError
from arah.fb.construct import (
    PatchFilterBank,
    ResidualBlockSolution,
    SolvedResidualBlock,
    construct_whitened_patch_filters,
    solve_residual_block,
)


def test_solve_residual_block_reduces_nonlinear_residual_mse_and_loo() -> None:
    rng = np.random.default_rng(1234)
    n, d_in = 240, 4
    x = rng.normal(size=(n, d_in))
    # Purely nonlinear residual (zero linear correlation with X on average!)
    e_1d = np.sin(2.0 * x[:, 0]) + 0.8 * (x[:, 1] ** 2 - 1.0) - 0.6 * x[:, 2] * x[:, 3]
    e_2d = np.column_stack([e_1d, np.cos(1.5 * x[:, 1]) + 0.5 * np.abs(x[:, 0])])

    for proj in ("orthogonal_random", "svd_whitened", "gaussian_random"):
        sol = solve_residual_block(
            x,
            e_1d,
            hidden_dim=128,
            activation="relu",
            projection_kind=proj,
            seed=7,
        )
        assert isinstance(sol, ResidualBlockSolution)
        assert isinstance(sol.module, SolvedResidualBlock)
        assert sol.alpha > 0.5
        assert sol.before_mse > 0.5
        assert sol.after_mse < 0.25 * sol.before_mse
        assert sol.after_loo_mse < 0.40 * sol.before_mse
        assert sol.loo_r2_gain > 0.60
        assert sol.train_r2_gain > 0.75
        assert torch.linalg.vector_norm(sol.w_out) > 0.0

        # Verify module forward matches reported after_mse and never requires autograd
        with torch.no_grad():
            pred = sol.module(torch.from_numpy(x))
        assert pred.shape == (n,)
        assert pred.requires_grad is False
        measured_mse = float(np.mean((e_1d - pred.numpy()) ** 2))
        assert measured_mse == pytest.approx(sol.after_mse, rel=1e-7, abs=1e-9)
        assert canonical_dumps(sol.to_json())

    # Multi-output 2-D residuals, float32 input dtype preservation, and all activations
    x_f32 = torch.from_numpy(x.astype(np.float32))
    e_f32 = torch.from_numpy(e_2d.astype(np.float32))
    for act in ("relu", "gelu", "tanh", "silu", "cos"):
        sol_m = solve_residual_block(
            x_f32,
            e_f32,
            hidden_dim=96,
            activation=act,
            projection_kind="orthogonal_random",
            seed=11,
        )
        assert sol_m.module.linear_in.weight.dtype == torch.float32
        assert sol_m.loo_r2_gain > 0.5
        with torch.no_grad():
            out_m = sol_m.module(x_f32)
        assert out_m.shape == (n, 2)
        assert out_m.dtype == torch.float32


def test_solve_residual_block_streaming_regime_noise_guard_and_determinism() -> None:
    rng = np.random.default_rng(55)
    # Streaming regime: n = 320 > 4 * hidden_dim (4 * 32 = 128)
    x = rng.normal(size=(320, 3)) * np.array([[100.0, 0.01, 5.0]]) + np.array([[50.0, -2.0, 1.0]])
    z0 = (x[:, 0] - 50.0) / 100.0
    z1 = (x[:, 1] + 2.0) / 0.01
    e = np.sin(2.0 * z0) + 0.5 * (z1**2)

    s1 = solve_residual_block(x, e, hidden_dim=32, activation="tanh", chunk_size=64, seed=9)
    s2 = solve_residual_block(x, e, hidden_dim=32, activation="tanh", chunk_size=64, seed=9)
    assert s1.loo_r2_gain > 0.5
    assert s1.after_mse == s2.after_mse
    assert torch.equal(s1.w_in, s2.w_in)
    assert torch.equal(s1.w_out, s2.w_out)

    # Pure white-noise residuals: optimal LOO damping prevents out-of-sample degradation
    e_noise = rng.normal(size=(160,))
    sol_noise = solve_residual_block(
        rng.normal(size=(160, 4)), e_noise, hidden_dim=48, activation="relu", seed=0
    )
    assert sol_noise.after_loo_mse <= sol_noise.before_mse + 1e-12
    assert 0.0 <= sol_noise.alpha <= 1.0

    # Zero residuals handled cleanly without division by zero
    sol_zero = solve_residual_block(rng.normal(size=(20, 3)), np.zeros(20), hidden_dim=8, seed=0)
    assert sol_zero.before_mse == 0.0
    assert sol_zero.after_mse == 0.0
    assert sol_zero.alpha == 0.0

    # Strict validation errors
    with pytest.raises(FeedbackError):
        solve_residual_block(x, e, hidden_dim=0)
    with pytest.raises(FeedbackError):
        solve_residual_block(x, e, activation="sigmoid")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        solve_residual_block(x, e, projection_kind="unknown")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        solve_residual_block([[1.0, 2.0]], [0.5], hidden_dim=4)  # n < 2


def test_construct_whitened_patch_filters_2d_and_3d_both_methods() -> None:
    rng = np.random.default_rng(2026)

    # 1. 2D images (N, C, H, W) with strong oriented spatial stripe structure + low noise
    n2, c2, h2, w2 = 12, 2, 16, 16
    yy, xx = np.meshgrid(
        np.linspace(0, 2 * math.pi, h2), np.linspace(0, 2 * math.pi, w2), indexing="ij"
    )
    imgs = np.zeros((n2, c2, h2, w2), dtype=np.float32)
    for i in range(n2):
        angle = (i / n2) * math.pi
        wave = np.sin(2.0 * (math.cos(angle) * xx + math.sin(angle) * yy))
        imgs[i, 0] = wave + 0.05 * rng.normal(size=(h2, w2))
        imgs[i, 1] = np.cos(
            2.0 * (math.cos(angle) * xx - math.sin(angle) * yy)
        ) + 0.05 * rng.normal(size=(h2, w2))
    imgs_t = torch.from_numpy(imgs)

    for method in ("zca_svd", "spherical_kmeans"):
        bank2 = construct_whitened_patch_filters(
            imgs_t,
            patch_shape=(5, 5),
            n_filters=16,
            method=method,
            eps=1e-2,
            max_patches=512,
            seed=3,
        )
        assert isinstance(bank2, PatchFilterBank)
        assert isinstance(bank2.conv, nn.Conv2d)
        assert bank2.spatial_dims == 2
        assert bank2.kernels.shape == (16, 2, 5, 5)
        assert bank2.conv.weight.dtype == torch.float32
        # Every filter kernel is unit-L2-normalized
        norms = torch.linalg.vector_norm(bank2.kernels.reshape(16, -1), dim=1).numpy()
        np.testing.assert_allclose(norms, np.ones(16), rtol=1e-10, atol=1e-10)
        # Whitening improves conditioning on correlated spatial patches
        assert bank2.condition_number_after < bank2.condition_number_before
        assert 0.0 < bank2.explained_variance_ratio <= 1.0
        assert bank2.estimated_snr > 1.0
        with torch.no_grad():
            feats2 = bank2.conv(imgs_t)
        assert feats2.shape == (n2, 16, h2 - 4, w2 - 4)
        assert torch.isfinite(feats2).all()
        assert canonical_dumps(bank2.to_json())

    # Compare SNR diagnostic: structured patches >> pure white noise
    noise_imgs = torch.from_numpy(rng.normal(size=(n2, c2, h2, w2)).astype(np.float32))
    bank_noise = construct_whitened_patch_filters(
        noise_imgs, patch_shape=(5, 5), n_filters=16, method="zca_svd", eps=1e-2, seed=3
    )
    assert bank2.estimated_snr > 3.0 * bank_noise.estimated_snr

    # Overcomplete n_filters > p_dim (e.g. 1x3x3 -> p_dim=9, n_filters=32) works cleanly
    bank_over = construct_whitened_patch_filters(
        imgs_t[:, :1], patch_shape=(3, 3), n_filters=32, method="zca_svd", seed=0
    )
    assert bank_over.kernels.shape == (32, 1, 3, 3)
    norms_over = torch.linalg.vector_norm(bank_over.kernels.reshape(32, -1), dim=1).numpy()
    np.testing.assert_allclose(norms_over, np.ones(32), rtol=1e-10)

    # 2. 3D volumetric samples (N, C, D, H, W)
    n3, c3, d3, h3, w3 = 4, 1, 8, 8, 8
    zz, yy3, xx3 = np.meshgrid(
        np.linspace(-1, 1, d3), np.linspace(-1, 1, h3), np.linspace(-1, 1, w3), indexing="ij"
    )
    vols = np.zeros((n3, c3, d3, h3, w3), dtype=np.float32)
    for i in range(n3):
        vols[i, 0] = np.exp(-3.0 * ((zz - 0.1 * i) ** 2 + yy3**2 + xx3**2)) + 0.05 * rng.normal(
            size=(d3, h3, w3)
        )
    vols_t = torch.from_numpy(vols)

    for method in ("zca_svd", "spherical_kmeans"):
        bank3 = construct_whitened_patch_filters(
            vols_t,
            patch_shape=(3, 3, 3),
            n_filters=12,
            method=method,
            eps=1e-2,
            max_patches=256,
            seed=5,
        )
        assert isinstance(bank3.conv, nn.Conv3d)
        assert bank3.spatial_dims == 3
        assert bank3.kernels.shape == (12, 1, 3, 3, 3)
        with torch.no_grad():
            feats3 = bank3.conv(vols_t)
        assert feats3.shape == (n3, 12, d3 - 2, h3 - 2, w3 - 2)
        assert torch.isfinite(feats3).all()
        assert canonical_dumps(bank3.to_json())

    # Strict validation errors
    with pytest.raises(FeedbackError):
        construct_whitened_patch_filters(imgs_t, patch_shape=(3, 3, 3))  # 3D patch on 2D input
    with pytest.raises(FeedbackError):
        construct_whitened_patch_filters(imgs_t, patch_shape=(32, 32))  # patch > image
    with pytest.raises(FeedbackError):
        construct_whitened_patch_filters(imgs_t, patch_shape=(3, 3), eps=0.0)
    with pytest.raises(FeedbackError):
        construct_whitened_patch_filters(imgs_t, patch_shape=(3, 3), method="bad")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        construct_whitened_patch_filters(np.zeros((2, 3, 4)), patch_shape=(2, 2))  # 3D array
