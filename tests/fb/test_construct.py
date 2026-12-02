"""Tests for active closed-form weight and feature constructors (src/arah/fb/construct.py)."""

from __future__ import annotations

import json
import math
import warnings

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


def test_solve_residual_block_constant_features_tiny_huge_scales_and_dtype_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(707)

    # H5: constant 1e10 feature in float32 is zeroed out cleanly (never folded into b_in)
    x_const = np.column_stack([rng.normal(size=120), np.full(120, 1e10)]).astype(np.float32)
    e_const = np.sin(2.0 * x_const[:, 0]).astype(np.float32)
    sol_c = solve_residual_block(
        torch.from_numpy(x_const), torch.from_numpy(e_const), hidden_dim=32, seed=0
    )
    assert np.all(sol_c.w_in[:, 1].numpy() == 0.0)
    assert float(sol_c.b_in.abs().max().item()) < 10.0
    assert sol_c.loo_r2_gain > 0.7
    assert sol_c.module.linear_in.weight.device == torch.device("cpu")
    assert json.dumps(sol_c.to_json(), allow_nan=False)

    # H5: scale-invariant standardization at X = 1e-15 * Z matches unscaled Z identically
    z_unit = rng.normal(size=(120, 3))
    x_tiny = 1e-15 * z_unit
    e_tiny = np.sin(2.0 * z_unit[:, 0])
    sol_unit = solve_residual_block(z_unit, e_tiny, hidden_dim=32, seed=0)
    sol_tiny = solve_residual_block(x_tiny, e_tiny, hidden_dim=32, seed=0)
    assert sol_tiny.loo_r2_gain > 0.25
    assert sol_tiny.loo_r2_gain == pytest.approx(sol_unit.loo_r2_gain, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(
        sol_tiny.w_in.numpy() * 1e-15, sol_unit.w_in.numpy(), rtol=1e-10, atol=1e-10
    )
    assert json.dumps(sol_tiny.to_json(), allow_nan=False)

    # H5: huge residuals E = 3e153 * Z stay finite with zero RuntimeWarnings & valid strict JSON
    x_h = rng.normal(size=(80, 3))
    e_h = 3e153 * np.sin(2.0 * x_h[:, 0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_h = solve_residual_block(x_h, e_h, hidden_dim=16, seed=0)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert math.isfinite(sol_h.before_mse)
    assert math.isfinite(sol_h.after_mse)
    assert math.isfinite(sol_h.after_loo_mse)
    assert json.dumps(sol_h.to_json(), allow_nan=False)

    # H5: singular LOO defaults alpha to safe zero-op 0.0 (never 1.0)
    x_sing = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    e_sing = np.array([1.0, -1.0], dtype=np.float64)
    with pytest.raises(FeedbackError) as exc_sing:
        solve_residual_block(x_sing, e_sing, hidden_dim=8, lambdas=[0.0], seed=0)
    assert exc_sing.value.code == "fb.singular"

    import arah.fb.construct as _construct_mod

    orig_ridge_fit = _construct_mod.ridge_fit

    def _ridge_no_auto_loo(*args: object, **kwargs: object) -> object:
        kwargs["auto_loo"] = False
        return orig_ridge_fit(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_construct_mod, "ridge_fit", _ridge_no_auto_loo)
    try:
        sol_sing = solve_residual_block(x_sing, e_sing, hidden_dim=8, lambdas=[0.0], seed=0)
    finally:
        monkeypatch.undo()
    assert sol_sing.alpha == 0.0
    assert sol_sing.after_loo_mse == pytest.approx(sol_sing.before_mse, rel=1e-12)
    assert sol_sing.loo_r2_gain == 0.0
    assert json.dumps(sol_sing.to_json(), allow_nan=False)

    # H5: float16 parameter overflow raises FeedbackError(code="fb.overflow")
    with pytest.raises(FeedbackError) as exc_fp16:
        solve_residual_block(x_tiny, e_tiny, hidden_dim=8, seed=0, dtype=torch.float16)
    assert exc_fp16.value.code == "fb.overflow"


def test_solve_residual_block_per_column_activity_gating_huge_constant_and_mixed_scales() -> None:
    rng = np.random.default_rng(202602)
    n = 200
    z = rng.normal(size=(n, 3))
    e = np.sin(2.0 * z[:, 1]) + 0.8 * (z[:, 2] ** 2 - 1.0)

    # 1. Huge constant columns (1e12 and 1e15) alongside O(1) active features:
    # constant col is zeroed out while active cols retain full weights and > 0.90 train R^2 gain.
    for const_val in (1e12, 1e15):
        x_const = np.column_stack([np.full(n, const_val), z])
        for proj in ("orthogonal_random", "svd_whitened"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sol = solve_residual_block(x_const, e, hidden_dim=128, projection_kind=proj, seed=0)
            assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
            assert np.all(sol.w_in[:, 0].numpy() == 0.0)
            assert float(torch.linalg.vector_norm(sol.w_in[:, 1:])) > 0.0
            assert sol.train_r2_gain > 0.90
            assert sol.loo_r2_gain > 0.75
            assert json.dumps(sol.to_json(), allow_nan=False)

    # 2. Extreme mixed active feature scales: [1e13 * z0, z1, z2]
    x_mixed = np.column_stack([1e13 * z[:, 0], z[:, 1], z[:, 2]])
    for proj in ("orthogonal_random", "svd_whitened"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sol_m = solve_residual_block(x_mixed, e, hidden_dim=128, projection_kind=proj, seed=0)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert float(torch.linalg.vector_norm(sol_m.w_in[:, 0])) > 0.0
        assert float(torch.linalg.vector_norm(sol_m.w_in[:, 1:])) > 0.0
        assert sol_m.train_r2_gain > 0.90
        assert sol_m.loo_r2_gain > 0.80
        assert json.dumps(sol_m.to_json(), allow_nan=False)

    # 3. Ultra-extreme mixed active feature scale [1e155 * z0, z1, z2] under svd_whitened:
    # factored std_cov scaling avoids np.outer(inv_std_s, inv_std_s) overflow (1e155^2 > f64 max)
    x_extreme = np.column_stack([1e155 * z[:, 0], z[:, 1], z[:, 2]])
    with warnings.catch_warnings(record=True) as caught_ext:
        warnings.simplefilter("always")
        sol_ext = solve_residual_block(
            x_extreme, e, hidden_dim=128, projection_kind="svd_whitened", seed=0
        )
    assert [w for w in caught_ext if issubclass(w.category, RuntimeWarning)] == []
    assert torch.isfinite(sol_ext.w_in).all()
    assert torch.isfinite(sol_ext.b_in).all()
    assert float(torch.linalg.vector_norm(sol_ext.w_in[:, 0])) > 0.0
    assert float(torch.linalg.vector_norm(sol_ext.w_in[:, 1:])) > 0.0
    assert sol_ext.train_r2_gain > 0.90
    assert sol_ext.loo_r2_gain > 0.80
    with torch.no_grad():
        pred_ext = sol_ext.module(torch.from_numpy(x_extreme))
    assert torch.isfinite(pred_ext).all()
    assert float(np.mean((e - pred_ext.numpy()) ** 2)) == pytest.approx(
        sol_ext.after_mse, rel=1e-7, abs=1e-9
    )
    assert json.dumps(sol_ext.to_json(), allow_nan=False)


def test_construct_whitened_patch_filters_zca_whitening_scales_kmeans_and_overflow() -> None:
    rng = np.random.default_rng(808)

    # H6: zca_svd genuinely applies ZCA whitening, depends on eps, and reduces actual output cond
    # on BOTH 2D and 3D correlated inputs
    n2, c2, h2, w2 = 10, 2, 14, 14
    yy, xx = np.meshgrid(
        np.linspace(0, 2 * math.pi, h2), np.linspace(0, 2 * math.pi, w2), indexing="ij"
    )
    imgs = np.zeros((n2, c2, h2, w2), dtype=np.float64)
    for i in range(n2):
        angle = (i / n2) * math.pi
        imgs[i, 0] = np.sin(
            2.0 * (math.cos(angle) * xx + math.sin(angle) * yy)
        ) + 0.05 * rng.normal(size=(h2, w2))
        imgs[i, 1] = np.cos(
            2.0 * (math.cos(angle) * xx - math.sin(angle) * yy)
        ) + 0.05 * rng.normal(size=(h2, w2))

    b2_lo = construct_whitened_patch_filters(
        imgs, patch_shape=(5, 5), n_filters=16, method="zca_svd", eps=1e-8, seed=0
    )
    b2_hi = construct_whitened_patch_filters(
        imgs, patch_shape=(5, 5), n_filters=16, method="zca_svd", eps=1e2, seed=0
    )
    assert float((b2_lo.kernels - b2_hi.kernels).abs().max().item()) > 0.1
    with torch.no_grad():
        out2 = b2_lo.conv(torch.from_numpy(imgs)).numpy().transpose(0, 2, 3, 1).reshape(-1, 16)
    out2_c = out2 - out2.mean(axis=0)
    e2 = np.maximum(np.linalg.eigvalsh((out2_c.T @ out2_c) / max(len(out2) - 1, 1)), 0.0)
    actual_cond_2d = float(e2[-1] / max(float(e2[0]), 1e-12 * float(e2[-1])))
    assert actual_cond_2d < 0.1 * b2_lo.condition_number_before
    assert json.dumps(b2_lo.to_json(), allow_nan=False)

    # 3D volumetric correlated check
    n3, c3, d3, h3, w3 = 4, 1, 8, 8, 8
    zz, yy3, xx3 = np.meshgrid(
        np.linspace(-1, 1, d3), np.linspace(-1, 1, h3), np.linspace(-1, 1, w3), indexing="ij"
    )
    vols = np.zeros((n3, c3, d3, h3, w3), dtype=np.float64)
    for i in range(n3):
        vols[i, 0] = np.exp(-3.0 * ((zz - 0.1 * i) ** 2 + yy3**2 + xx3**2)) + 0.05 * rng.normal(
            size=(d3, h3, w3)
        )
    b3_lo = construct_whitened_patch_filters(
        vols, patch_shape=(3, 3, 3), n_filters=12, method="zca_svd", eps=1e-8, seed=0
    )
    b3_hi = construct_whitened_patch_filters(
        vols, patch_shape=(3, 3, 3), n_filters=12, method="zca_svd", eps=1e2, seed=0
    )
    assert float((b3_lo.kernels - b3_hi.kernels).abs().max().item()) > 0.1
    with torch.no_grad():
        out3 = b3_lo.conv(torch.from_numpy(vols)).numpy().transpose(0, 2, 3, 4, 1).reshape(-1, 12)
    out3_c = out3 - out3.mean(axis=0)
    e3 = np.maximum(np.linalg.eigvalsh((out3_c.T @ out3_c) / max(len(out3) - 1, 1)), 0.0)
    actual_cond_3d = float(e3[-1] / max(float(e3[0]), 1e-12 * float(e3[-1])))
    assert actual_cond_3d < b3_lo.condition_number_before
    assert json.dumps(b3_lo.to_json(), allow_nan=False)

    # H6: scale invariance across 1e-100, 1e80, 1e160 (zero NaN / LinAlgError / RuntimeWarning)
    b_ref = construct_whitened_patch_filters(
        imgs, patch_shape=(3, 3), n_filters=8, method="zca_svd", eps=1e-2, seed=0
    )
    for sc in (1e-100, 1e80, 1e160):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b_sc = construct_whitened_patch_filters(
                imgs * sc, patch_shape=(3, 3), n_filters=8, method="zca_svd", eps=1e-2, seed=0
            )
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert b_sc.effective_rank == pytest.approx(b_ref.effective_rank, rel=1e-10, abs=1e-10)
        assert b_sc.condition_number_before == pytest.approx(
            b_ref.condition_number_before, rel=1e-8
        )
        assert json.dumps(b_sc.to_json(), allow_nan=False)

    # M5: _spherical_kmeans scale-normalized for small inputs (imgs * 1e-8)
    b_km1 = construct_whitened_patch_filters(
        imgs, patch_shape=(3, 3), n_filters=8, method="spherical_kmeans", eps=1e-2, seed=3
    )
    b_km2 = construct_whitened_patch_filters(
        imgs * 1e-8, patch_shape=(3, 3), n_filters=8, method="spherical_kmeans", eps=1e-18, seed=3
    )
    np.testing.assert_allclose(b_km1.kernels.numpy(), b_km2.kernels.numpy(), rtol=1e-10, atol=1e-10)
    assert json.dumps(b_km2.to_json(), allow_nan=False)

    # Degenerate constant images pass strict JSON
    b_const = construct_whitened_patch_filters(
        np.ones((2, 1, 6, 6), dtype=np.float64), patch_shape=(3, 3), n_filters=4, seed=0
    )
    assert json.dumps(b_const.to_json(), allow_nan=False)

    # H6: float16 overflow raises FeedbackError(code="fb.overflow")
    with pytest.raises(FeedbackError) as exc_ovf:
        construct_whitened_patch_filters(
            torch.from_numpy(imgs + 1e6), patch_shape=(3, 3), n_filters=8, dtype=torch.float16
        )
    assert exc_ovf.value.code == "fb.overflow"
