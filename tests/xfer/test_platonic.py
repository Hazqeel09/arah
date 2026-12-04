"""Tests for arah.xfer.platonic: Plato's Key latent interoperability, multi-hop chaining,
dark-memory unlocking with matched Mezzadri Haar & shuffled controls, Anchor Ceiling Theorem,
anchor-driven active selection, Platonic View Search, and few-pair Platonic Bridges."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.platonic import (
    AnchorActiveSelectionResult,
    AnchorCeilingReport,
    ChainedKeyReport,
    DarkMemoryUnlockReport,
    PlatonicBridge,
    PlatonicViewSearchResult,
    PlatosKeyMap,
    audit_anchor_alignment_ceiling,
    chain_platos_keys,
    fit_platonic_bridge,
    fit_platos_key,
    platonic_view_search,
    select_anchor_labeling_samples,
    unlock_dark_memories,
)


def _rand_orth(rng: np.random.Generator, d: int, *, proper: bool = False) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    if proper and float(np.linalg.slogdet(q)[0]) < 0.0:
        q[:, -1] *= -1.0
    return q


# ----------------------------------------------------------------------- Part A: Plato's Key


def test_fit_platos_key_exact_recovery_and_scale_modes() -> None:
    rng = np.random.default_rng(101)
    n, d = 60, 12
    z_a = rng.standard_normal((n, d)) + np.linspace(-2.0, 2.0, d)
    rot_true = _rand_orth(rng, d, proper=True)
    true_scale = 2.4
    shift_b = rng.standard_normal(d) * 3.0
    z_b = shift_b + true_scale * (z_a - np.mean(z_a, axis=0)) @ rot_true

    z_a_orig = z_a.copy()
    z_b_orig = z_b.copy()

    km_rms = fit_platos_key(z_a, z_b, scale_mode="rms_ratio")
    km_opt = fit_platos_key(z_a, z_b, scale_mode="optimal")

    assert np.array_equal(z_a, z_a_orig)
    assert np.array_equal(z_b, z_b_orig)

    for km in (km_rms, km_opt):
        assert isinstance(km, PlatosKeyMap)
        assert km.bottleneck_dim is None
        assert km.is_bottleneck_factored is False
        assert km.orthogonality_defect < 1e-12
        assert km.global_scale == pytest.approx(true_scale, rel=1e-11)
        assert km.fit_r2 == pytest.approx(1.0, abs=1e-11)
        assert km.fit_cosine == pytest.approx(1.0, abs=1e-11)
        assert np.allclose(km.apply(z_a), z_b, atol=1e-10)
        assert np.allclose(km.apply(z_a[0]), z_b[0], atol=1e-10)
        assert json.dumps(km.to_json(), allow_nan=False)
        assert canonical_dumps(km.to_json())

    # Frozen read-only arrays
    with pytest.raises(ValueError, match="read-only"):
        km_rms.rotation[0, 0] = 0.0

    # On noisy target, optimal Pythagorean scale strictly achieves higher fit_r2 than rms_ratio
    z_b_noisy = z_b + 1.5 * rng.standard_normal((n, d))
    km_n_rms = fit_platos_key(z_a, z_b_noisy, scale_mode="rms_ratio")
    km_n_opt = fit_platos_key(z_a, z_b_noisy, scale_mode="optimal")
    assert km_n_opt.fit_r2 > km_n_rms.fit_r2

    # Proper SO(d) rotation enforces det(R) = +1 even under reflection target
    refl = rot_true.copy()
    refl[:, 0] *= -1.0
    z_b_refl = (z_a - np.mean(z_a, axis=0)) @ refl
    km_so = fit_platos_key(z_a, z_b_refl, proper_rotation=True)
    assert float(np.linalg.det(km_so.rotation)) == pytest.approx(1.0, abs=1e-12)
    assert km_so.proper_rotation is True


def test_fit_platos_key_high_dim_bottleneck_factored_and_rectangular() -> None:
    rng = np.random.default_rng(102)
    n, d_a, d_b, latent_k = 80, 1024, 1536, 24

    # Shared low-rank semantic latent coordinates embedded in distinct high-dim model spaces
    z_lat = rng.standard_normal((n, latent_k))
    va_true, _ = np.linalg.qr(rng.standard_normal((d_a, latent_k)), mode="reduced")
    vb_true, _ = np.linalg.qr(rng.standard_normal((d_b, latent_k)), mode="reduced")
    rot_k = _rand_orth(rng, latent_k)
    true_scale = 1.75
    mu_a = rng.standard_normal(d_a) * 0.5
    mu_b = rng.standard_normal(d_b) * 0.5

    donor_keys = mu_a + z_lat @ va_true.T
    recipient_keys = mu_b + true_scale * (z_lat @ rot_k) @ vb_true.T

    km = fit_platos_key(donor_keys, recipient_keys, bottleneck_dim=latent_k, scale_mode="rms_ratio")
    assert km.is_bottleneck_factored is True
    assert km.bottleneck_dim == latent_k
    assert km.rotation.shape == (latent_k, latent_k)
    assert km.source_basis is not None
    assert km.target_basis is not None
    assert km.source_basis.shape == (d_a, latent_k)
    assert km.target_basis.shape == (d_b, latent_k)
    assert km.orthogonality_defect < 1e-12
    assert km.global_scale == pytest.approx(true_scale, rel=1e-10)
    assert km.fit_r2 == pytest.approx(1.0, abs=1e-10)
    assert km.fit_cosine == pytest.approx(1.0, abs=1e-10)

    # Verify held-out generalization on fresh latent keys without materializing d_a x d_b
    z_test = rng.standard_normal((16, latent_k))
    d_test = mu_a + z_test @ va_true.T
    r_test = mu_b + true_scale * (z_test @ rot_k) @ vb_true.T
    pred_test = km.apply(d_test)
    assert np.allclose(pred_test, r_test, atol=1e-9)
    assert km.apply(d_test[0]).shape == (d_b,)

    # Truncated bottleneck (k < full rank) still recovers exact global scale on scaled rotation
    x_full = rng.standard_normal((60, 40))
    q_full = _rand_orth(rng, 40)
    y_full = 2.5 * x_full @ q_full
    km_trunc = fit_platos_key(x_full, y_full, bottleneck_dim=12, scale_mode="rms_ratio")
    assert km_trunc.global_scale == pytest.approx(2.5, rel=1e-10)
    km_trunc_opt = fit_platos_key(x_full, y_full, bottleneck_dim=12, scale_mode="optimal")
    assert km_trunc_opt.global_scale == pytest.approx(2.5, rel=1e-10)

    # Dense rectangular dims (d_a != d_b)
    km_rect = fit_platos_key(rng.standard_normal((30, 8)), rng.standard_normal((30, 12)))
    assert km_rect.rotation.shape == (8, 12)
    assert km_rect.orthogonality_defect < 1e-12
    assert json.dumps(km_rect.to_json(), allow_nan=False)

    # 5120-d bottleneck_dim=256 stress check (never materializes 5120 x 5120!)
    n_hi, d_hi, k_hi = 64, 5120, 256
    z_hi = rng.standard_normal((n_hi, 32))
    va_hi, _ = np.linalg.qr(rng.standard_normal((d_hi, 32)), mode="reduced")
    vb_hi, _ = np.linalg.qr(rng.standard_normal((d_hi, 32)), mode="reduced")
    km_5120 = fit_platos_key(z_hi @ va_hi.T, (z_hi * 1.3) @ vb_hi.T, bottleneck_dim=k_hi)
    assert km_5120.is_bottleneck_factored is True
    assert km_5120.bottleneck_dim == min(k_hi, n_hi)
    assert km_5120.fit_r2 == pytest.approx(1.0, abs=1e-10)
    assert km_5120.fit_cosine == pytest.approx(1.0, abs=1e-10)
    assert km_5120.apply((z_hi[:2]) @ va_hi.T).shape == (2, d_hi)


def test_chain_platos_keys_all_modes_and_retention_fidelity() -> None:
    rng = np.random.default_rng(103)
    n, d = 50, 10
    z_base = rng.standard_normal((n, d))
    z_eval = rng.standard_normal((25, d))

    q_ab = _rand_orth(rng, d)
    q_bc = _rand_orth(rng, d)
    s_ab, s_bc = 1.6, 0.75
    mu_a = rng.standard_normal(d)
    mu_b = rng.standard_normal(d) * 2.0
    mu_c = rng.standard_normal(d) * -1.5

    za_tr, za_ev = mu_a + z_base, mu_a + z_eval
    zb_tr, zb_ev = mu_b + s_ab * z_base @ q_ab, mu_b + s_ab * z_eval @ q_ab
    zc_tr = mu_c + s_bc * (zb_tr - mu_b) @ q_bc
    zc_ev = mu_c + s_bc * (zb_ev - mu_b) @ q_bc

    # 1. Dense + Dense with distinct calibration subsets (so mu_B1 != mu_B2!)
    k_ab = fit_platos_key(za_tr[:35], zb_tr[:35], scale_mode="rms_ratio")
    k_bc = fit_platos_key(zb_tr[15:], zc_tr[15:], scale_mode="rms_ratio")
    k_ac_direct = fit_platos_key(za_tr, zc_tr, scale_mode="rms_ratio")

    rep = chain_platos_keys(
        k_ab,
        k_bc,
        eval_donor_keys=za_ev,
        eval_target_keys=zc_ev,
        direct_key_ac=k_ac_direct,
    )
    assert isinstance(rep, ChainedKeyReport)
    assert rep.is_bottleneck_factored is False
    assert rep.orthogonality_defect < 1e-12
    assert rep.chain_r2 == pytest.approx(1.0, abs=1e-10)
    assert rep.direct_r2 == pytest.approx(1.0, abs=1e-10)
    assert rep.chain_retention_ratio == pytest.approx(1.0, abs=1e-10)
    # Exact algebraic equality with two-step application even when mu_B1 != mu_B2
    assert np.allclose(rep.chained_key.apply(za_ev), k_bc.apply(k_ab.apply(za_ev)), atol=1e-10)
    assert json.dumps(rep.to_json(), allow_nan=False)

    # 2. Bottleneck + Bottleneck (equal k and unequal k1 != k2)
    kb_ab = fit_platos_key(za_tr, zb_tr, bottleneck_dim=8)
    kb_bc_same = fit_platos_key(zb_tr, zc_tr, bottleneck_dim=8)
    kb_bc_diff = fit_platos_key(zb_tr, zc_tr, bottleneck_dim=6)

    rep_same = chain_platos_keys(kb_ab, kb_bc_same, eval_donor_keys=za_ev, eval_target_keys=zc_ev)
    assert rep_same.is_bottleneck_factored is True
    assert rep_same.chained_key.bottleneck_dim == 8
    assert np.allclose(
        rep_same.chained_key.apply(za_ev), kb_bc_same.apply(kb_ab.apply(za_ev)), atol=1e-10
    )

    rep_diff = chain_platos_keys(kb_ab, kb_bc_diff)
    assert rep_diff.is_bottleneck_factored is True
    assert rep_diff.chained_key.bottleneck_dim == 6
    assert np.allclose(
        rep_diff.chained_key.apply(za_ev), kb_bc_diff.apply(kb_ab.apply(za_ev)), atol=1e-10
    )

    # 3. Mixed bottleneck + dense and dense + bottleneck
    rep_fd = chain_platos_keys(kb_ab, k_bc)
    assert rep_fd.is_bottleneck_factored is True
    assert np.allclose(rep_fd.chained_key.apply(za_ev), k_bc.apply(kb_ab.apply(za_ev)), atol=1e-10)
    rep_df = chain_platos_keys(k_ab, kb_bc_same)
    assert rep_df.is_bottleneck_factored is True
    assert np.allclose(
        rep_df.chained_key.apply(za_ev), kb_bc_same.apply(k_ab.apply(za_ev)), atol=1e-10
    )
    assert json.dumps(rep_df.to_json(), allow_nan=False)


def test_unlock_dark_memories_recovers_misses_and_beats_controls() -> None:
    rng = np.random.default_rng(104)
    n_cal, n_eval, d = 60, 40, 16
    rot = _rand_orth(rng, d)
    scale = 1.4
    mu_b = rng.standard_normal(d)

    # Fit Plato's Key on clean calibration keys
    cal_a = rng.standard_normal((n_cal, d))
    cal_b = mu_b + scale * cal_a @ rot
    key_map = fit_platos_key(cal_a, cal_b)

    # Ground-truth recipient value-memory bank (40 distinct concepts stored cleanly in recipient!)
    true_donor_eval = rng.standard_normal((n_eval, d))
    # Make keys well separated
    true_donor_eval = true_donor_eval / np.linalg.norm(true_donor_eval, axis=1, keepdims=True)
    memory_bank_b = mu_b + scale * true_donor_eval @ rot
    gt_answers = [f"fact_{i}" for i in range(n_eval)]

    # Recipient's own key encoding is corrupted on half of the facts (dark memories: stored in
    # recipient memory_bank_b, but recipient's own key misses them!)
    recipient_own_keys = memory_bank_b.copy()
    dark_mask = [i % 2 == 0 for i in range(n_eval)]
    for i, is_dark in enumerate(dark_mask):
        if is_dark:
            # Flip/corrupt recipient's own key so it retrieves the wrong fact
            recipient_own_keys[i] = memory_bank_b[(i + 1) % n_eval]

    def recipient_retrieve(keys: np.ndarray) -> list[str]:
        # Nearest-neighbor lookup in recipient's stored value-memory bank
        dists = np.linalg.norm(keys[:, None, :] - memory_bank_b[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        return [gt_answers[int(idx)] for idx in nearest]

    def donor_retrieve(keys: np.ndarray) -> list[str]:
        dists = np.linalg.norm(keys[:, None, :] - true_donor_eval[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        return [gt_answers[int(idx)] for idx in nearest]

    rep = unlock_dark_memories(
        key_map,
        true_donor_eval,
        recipient_own_keys,
        recipient_retrieve,
        gt_answers,
        donor_retrieve_fn=donor_retrieve,
        dark_memory_mask=dark_mask,
        n_random_controls=16,
        seed=7,
    )
    assert isinstance(rep, DarkMemoryUnlockReport)
    assert rep.own_accuracy == pytest.approx(0.5)
    assert rep.donor_accuracy == pytest.approx(1.0)
    assert rep.swapped_accuracy == pytest.approx(1.0)
    assert rep.n_recipient_misses == 20
    assert rep.n_dark_memories_recovered == 20
    assert rep.dark_memory_recovery_rate == pytest.approx(1.0)
    assert rep.random_control_recovery_rate < 0.25
    assert rep.shuffled_control_recovery_rate < 0.15
    assert rep.lift_over_control > 0.75
    assert rep.beats_controls is True
    assert json.dumps(rep.to_json(), allow_nan=False)
    assert canonical_dumps(rep.to_json())

    # Determinism check
    rep2 = unlock_dark_memories(
        key_map,
        true_donor_eval,
        recipient_own_keys,
        recipient_retrieve,
        gt_answers,
        donor_retrieve_fn=donor_retrieve,
        dark_memory_mask=dark_mask,
        n_random_controls=16,
        seed=7,
    )
    assert rep.report_digest == rep2.report_digest

    # Pure noise donor keys do NOT unlock dark memories and do NOT beat controls
    noise_donor = rng.standard_normal((n_eval, d))
    rep_noise = unlock_dark_memories(
        key_map,
        noise_donor,
        recipient_own_keys,
        recipient_retrieve,
        gt_answers,
        n_random_controls=12,
        seed=7,
    )
    assert rep_noise.dark_memory_recovery_rate < 0.25
    assert json.dumps(rep_noise.to_json(), allow_nan=False)

    # Zero-miss recipient edge case (own_accuracy == 1.0 -> beats_controls is False)
    rep_zero_miss = unlock_dark_memories(
        key_map,
        true_donor_eval,
        memory_bank_b,
        recipient_retrieve,
        gt_answers,
        n_random_controls=4,
        seed=0,
    )
    assert rep_zero_miss.n_recipient_misses == 0
    assert rep_zero_miss.dark_memory_recovery_rate == 0.0
    assert rep_zero_miss.beats_controls is False
    assert json.dumps(rep_zero_miss.to_json(), allow_nan=False)

    # High-dim bottleneck (> 512) dark memory unlocking uses subspace Haar rotations cleanly
    d_big, k_big = 600, 16
    v_a_big, _ = np.linalg.qr(rng.standard_normal((d_big, k_big)), mode="reduced")
    v_b_big, _ = np.linalg.qr(rng.standard_normal((d_big, k_big)), mode="reduced")
    r_big = _rand_orth(rng, k_big)
    z_cal_big = rng.standard_normal((40, k_big))
    km_big = fit_platos_key(
        z_cal_big @ v_a_big.T, (z_cal_big @ r_big) @ v_b_big.T, bottleneck_dim=k_big
    )
    z_ev_big = rng.standard_normal((20, k_big))
    z_ev_big /= np.linalg.norm(z_ev_big, axis=1, keepdims=True)
    d_ev_big = z_ev_big @ v_a_big.T
    bank_big = (z_ev_big @ r_big) @ v_b_big.T
    rec_own_big = bank_big.copy()
    rec_own_big[:10] = bank_big[10:]
    ans_big = [f"k_{i}" for i in range(20)]

    def retrieve_big(keys: np.ndarray) -> list[str]:
        sims = keys @ bank_big.T
        return [ans_big[int(i)] for i in np.argmax(sims, axis=1)]

    rep_big = unlock_dark_memories(
        km_big, d_ev_big, rec_own_big, retrieve_big, ans_big, n_random_controls=8, seed=1
    )
    assert rep_big.n_recipient_misses == 10
    assert rep_big.dark_memory_recovery_rate == pytest.approx(1.0)
    assert rep_big.beats_controls is True
    assert json.dumps(rep_big.to_json(), allow_nan=False)


# ----------------------------------------------------------------------- Part B: Platonic Reasoning


def test_audit_anchor_alignment_ceiling_exact_theorem_identities() -> None:
    rng = np.random.default_rng(201)
    n, k = 120, 6

    # Build exact centered orthonormal matrices Z_signal, Z_nuisance (Z_signal^T Z_nuisance = 0)
    raw = rng.standard_normal((n, 2 * k))
    raw -= np.mean(raw, axis=0, keepdims=True)
    q, _ = np.linalg.qr(raw, mode="reduced")
    z_sig = q[:, :k]
    z_nui = q[:, k:]

    # Case 1: Known exact canonical correlations -> verify every Anchor Ceiling Theorem identity
    true_rhos = np.array([0.98, 0.90, 0.75, 0.50, 0.30, 0.10], dtype=np.float64)
    rot_a = _rand_orth(rng, k)
    rot_b = _rand_orth(rng, k)
    # Apply arbitrary invertible linear transforms (CCA is affine invariant at ridge_lam=0!)
    a_emb = (z_sig * true_rhos[None, :] + z_nui * np.sqrt(1.0 - true_rhos**2)[None, :]) @ (
        rot_a * np.linspace(0.5, 4.0, k)[None, :]
    ) + 5.0
    b_emb = z_sig @ (rot_b * np.linspace(3.0, 0.3, k)[None, :]) - 2.0

    rep = audit_anchor_alignment_ceiling(a_emb, b_emb, ridge_lam=0.0)
    assert isinstance(rep, AnchorCeilingReport)
    assert rep.effective_dim == k
    assert np.allclose(rep.canonical_correlations, true_rhos, atol=1e-11)
    expected_sig = float(np.mean(true_rhos**2))
    expected_nuis = 1.0 - expected_sig
    expected_pen = float(np.mean((1.0 - true_rhos) ** 2))
    expected_rot_mse = float(np.mean(2.0 * (1.0 - true_rhos)))

    assert rep.predictable_signal_fraction == pytest.approx(expected_sig, abs=1e-11)
    assert rep.irreducible_anchor_nuisance == pytest.approx(expected_nuis, abs=1e-11)
    assert rep.linear_map_mse_floor == pytest.approx(expected_nuis, abs=1e-11)
    assert rep.rotation_only_penalty == pytest.approx(expected_pen, abs=1e-11)
    assert rep.rotation_only_mse_floor == pytest.approx(expected_rot_mse, abs=1e-11)
    # Exact Pythagorean gap: E_rot = N(g) + rotation_only_penalty
    assert rep.rotation_only_mse_floor == pytest.approx(
        rep.linear_map_mse_floor + rep.rotation_only_penalty, abs=1e-12
    )
    assert rep.linear_vs_rotation_gap == pytest.approx(rep.rotation_only_penalty, abs=1e-12)
    assert rep.recommendation == "polar_linear_map"
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Case 2: Clean low-nuisance anchor recommends "orthogonal_rotation"
    clean_rhos = np.full(k, 0.96, dtype=np.float64)
    a_clean = (z_sig * clean_rhos[None, :] + z_nui * np.sqrt(1.0 - clean_rhos**2)[None, :]) @ rot_a
    rep_clean = audit_anchor_alignment_ceiling(a_clean, b_emb, ridge_lam=1e-4)
    assert rep_clean.irreducible_anchor_nuisance < 0.10
    assert rep_clean.rotation_only_penalty < 0.01
    assert rep_clean.recommendation == "orthogonal_rotation"


def test_select_anchor_labeling_samples_all_strategies() -> None:
    rng = np.random.default_rng(202)
    # Clustered anchor cloud with a few distant sparse modes -> farthest_first crushes random
    centers = rng.standard_normal((10, 12)) * 4.0
    pts: list[np.ndarray] = []
    # Heavy imbalance: 80 points around first 2 centers, 2 points each around remaining 8 centers
    for c_idx in range(2):
        pts.append(centers[c_idx] + 0.15 * rng.standard_normal((40, 12)))
    for c_idx in range(2, 10):
        pts.append(centers[c_idx] + 0.15 * rng.standard_normal((2, 12)))
    unlabeled = np.vstack(pts)

    res_ff = select_anchor_labeling_samples(unlabeled, 10, strategy="farthest_first", seed=3)
    res_ff2 = select_anchor_labeling_samples(unlabeled, 10, strategy="farthest_first", seed=3)
    assert isinstance(res_ff, AnchorActiveSelectionResult)
    assert res_ff.selected_indices == res_ff2.selected_indices
    assert res_ff.report_digest == res_ff2.report_digest
    assert len(set(res_ff.selected_indices)) == 10
    assert res_ff.beats_random_coverage is True
    assert res_ff.coverage_radius < res_ff.random_baseline_coverage_radius
    assert res_ff.effective_rank > 1.0
    assert json.dumps(res_ff.to_json(), allow_nan=False)

    res_dopt = select_anchor_labeling_samples(unlabeled, 10, strategy="leverage_d_opt", seed=3)
    assert len(set(res_dopt.selected_indices)) == 10
    assert res_dopt.selected_condition_number is not None
    assert math.isfinite(res_dopt.selected_condition_number)
    assert json.dumps(res_dopt.to_json(), allow_nan=False)

    res_km = select_anchor_labeling_samples(unlabeled, 10, strategy="k_medoids", seed=3)
    assert len(set(res_km.selected_indices)) == 10
    assert res_km.quantization_distortion <= res_ff.quantization_distortion + 1e-9
    assert json.dumps(res_km.to_json(), allow_nan=False)

    # High-dimensional d > N leverage_d_opt uses thin-SVD reduction cleanly
    wide_anchors = rng.standard_normal((20, 128))
    res_wide = select_anchor_labeling_samples(wide_anchors, 6, strategy="leverage_d_opt", seed=0)
    assert len(res_wide.selected_indices) == 6
    assert json.dumps(res_wide.to_json(), allow_nan=False)

    # Edge cases: budget_k = 1 and budget_k = N
    res_one = select_anchor_labeling_samples(unlabeled[:12], 1, strategy="farthest_first")
    assert len(res_one.selected_indices) == 1
    assert res_one.effective_rank == pytest.approx(1.0)
    res_all = select_anchor_labeling_samples(unlabeled[:12], 12, strategy="k_medoids")
    assert res_all.coverage_radius == 0.0
    assert res_all.beats_random_coverage is False


def test_platonic_view_search_ranks_views_leak_free() -> None:
    rng = np.random.default_rng(203)
    n_pairs, d_a, d_t = 24, 10, 12
    anchor = rng.standard_normal((n_pairs, d_a))
    w_true = rng.standard_normal((d_a, d_t))

    views = {
        "imagined": anchor @ w_true + 0.05 * rng.standard_normal((n_pairs, d_t)),
        "paraphrase": anchor @ w_true + 1.2 * rng.standard_normal((n_pairs, d_t)),
        "masked": rng.standard_normal((n_pairs, d_t)),  # pure unrelated noise
    }

    res = platonic_view_search(anchor, views, n_folds=6, top_k=1, seed=42)
    assert isinstance(res, PlatonicViewSearchResult)
    assert res.best_view_name == "imagined"
    assert res.ranked_view_names[0] == "imagined"
    assert res.ranked_view_names[-1] == "masked"
    assert res.view_scores["imagined"].recall_at_k > res.view_scores["paraphrase"].recall_at_k
    assert res.view_scores["imagined"].alignment_r2 > 0.85
    # Leak-free guarantee: pure noise view does not get spurious high OOF R^2
    assert res.view_scores["masked"].alignment_r2 < 0.2
    assert res.gap_to_anchor_ceiling >= 0.0
    assert json.dumps(res.to_json(), allow_nan=False)
    assert canonical_dumps(res.to_json())


def test_fit_platonic_bridge_few_pair_auto_selection_and_retrieval() -> None:
    rng = np.random.default_rng(204)

    # 1. Clean rotated few-pair regime (n_pairs = 10!): auto chooses orthogonal & retrieves cleanly
    n_pairs, d = 10, 16
    rot = _rand_orth(rng, d)
    corpus_size = 40
    all_anchors = rng.standard_normal((corpus_size, d))
    all_anchors /= np.linalg.norm(all_anchors, axis=1, keepdims=True)
    all_texts = (all_anchors @ rot) * 1.5
    corpus_labels = [f"caption_{i}" for i in range(corpus_size)]

    bridge = fit_platonic_bridge(
        all_anchors[:n_pairs],
        all_texts[:n_pairs],
        mode="auto",
        corpus_text_embeddings=all_texts,
        corpus_texts=corpus_labels,
        n_folds=5,
    )
    assert isinstance(bridge, PlatonicBridge)
    assert bridge.selected_mode == "orthogonal"
    assert bridge.n_pairs == 10
    assert bridge.cv_orthogonal_rel_mse is not None
    assert bridge.cv_linear_rel_mse is not None
    assert json.dumps(bridge.to_json(), allow_nan=False)

    # Zero-training multimodal retrieval on HELD-OUT unseen anchors (indices 10..24)
    # Even underdetermined (10 pairs in 16-D), retrieval strongly beats 1/40 chance
    hits_batch = bridge.retrieve_context(all_anchors[10:25], top_k=5)
    assert len(hits_batch) == 15
    top1_correct = sum(1 for offset, hits in enumerate(hits_batch) if hits[0][0] == 10 + offset)
    top5_correct = sum(
        1 for offset, hits in enumerate(hits_batch) if (10 + offset) in {h[0] for h in hits}
    )
    assert top1_correct >= 10
    assert top5_correct >= 12
    assert hits_batch[0][0][2] == f"caption_{hits_batch[0][0][0]}"
    assert len(hits_batch[0]) == 5

    # Full-span few-pair regime (n_pairs = 10, d = 8): exact 100% held-out top-1 retrieval
    d_full = 8
    rot_f = _rand_orth(rng, d_full)
    anc_f = rng.standard_normal((30, d_full))
    anc_f /= np.linalg.norm(anc_f, axis=1, keepdims=True)
    txt_f = (anc_f @ rot_f) * 2.0
    br_full = fit_platonic_bridge(
        anc_f[:10], txt_f[:10], mode="auto", corpus_text_embeddings=txt_f, n_folds=5
    )
    assert br_full.selected_mode == "orthogonal"
    hits_f = br_full.retrieve_context(anc_f[10:], top_k=1)
    assert all(hits[0][0] == 10 + off for off, hits in enumerate(hits_f))

    # Single 1-D query works identically
    single_hits = bridge.retrieve_context(all_anchors[10], top_k=3)
    assert len(single_hits) == 1
    assert single_hits[0][0][0] == hits_batch[0][0][0]
    assert bridge.align_anchor(all_anchors[10]).shape == (d,)

    # 2. High-nuisance anisotropic regime: auto chooses polar_linear over orthogonal
    n_aniso, d_aniso = 40, 8
    x_aniso = rng.standard_normal((n_aniso, d_aniso))
    # First 3 coordinates carry strong linear signal with unequal scales; last 5 are pure nuisance
    w_aniso = np.zeros((d_aniso, d_aniso), dtype=np.float64)
    w_aniso[0, 0] = 6.0
    w_aniso[1, 1] = 2.0
    w_aniso[2, 2] = 0.5
    y_aniso = x_aniso @ w_aniso + 0.05 * rng.standard_normal((n_aniso, d_aniso))
    bridge_lin = fit_platonic_bridge(x_aniso, y_aniso, mode="auto", n_folds=5)
    assert bridge_lin.selected_mode == "polar_linear"
    assert bridge_lin.cv_linear_rel_mse is not None
    assert bridge_lin.cv_orthogonal_rel_mse is not None
    assert bridge_lin.cv_linear_rel_mse < bridge_lin.cv_orthogonal_rel_mse
    assert json.dumps(bridge_lin.to_json(), allow_nan=False)

    # Explicit ridge mode + query-time corpus override without corpus_texts
    bridge_exp = fit_platonic_bridge(x_aniso, y_aniso, mode="ridge", ridge_lam=1e-2)
    assert bridge_exp.selected_mode == "polar_linear"
    overridden = bridge_exp.retrieve_context(x_aniso[:3], top_k=2, corpus_text_embeddings=y_aniso)
    assert len(overridden) == 3
    assert overridden[0][0][2] is None


# -------------------------------------------------------------------- Extreme, Degenerate & Hygiene


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_platonic_extreme_scales_and_degenerate_json_safety(scale: float) -> None:
    rng = np.random.default_rng(301)
    x = np.clip(rng.standard_normal((12, 5)), -1.0, 1.0) * scale
    q = _rand_orth(rng, 5)
    y = x @ q

    # Plato's Key dense & bottleneck + chaining
    km = fit_platos_key(x, y, scale_mode="rms_ratio")
    assert km.fit_r2 == pytest.approx(1.0, abs=1e-9)
    assert km.fit_cosine == pytest.approx(1.0, abs=1e-9)
    assert json.dumps(km.to_json(), allow_nan=False)
    assert np.all(np.isfinite(km.apply(x)))

    km_b = fit_platos_key(x, y, bottleneck_dim=4, scale_mode="optimal")
    assert km_b.fit_r2 > 0.5
    assert json.dumps(km_b.to_json(), allow_nan=False)

    ch = chain_platos_keys(km, km, eval_donor_keys=x, eval_target_keys=x @ (q @ q))
    assert ch.chain_r2 == pytest.approx(1.0, abs=1e-9)
    assert json.dumps(ch.to_json(), allow_nan=False)

    # Anchor Ceiling
    ceil = audit_anchor_alignment_ceiling(x, y, ridge_lam=1e-4)
    assert ceil.predictable_signal_fraction > 0.99
    assert json.dumps(ceil.to_json(), allow_nan=False)

    # Active Selection (all 3 strategies)
    for strat in ("farthest_first", "leverage_d_opt", "k_medoids"):
        sel = select_anchor_labeling_samples(x, 4, strategy=strat, seed=0)
        assert math.isfinite(sel.coverage_radius)
        assert json.dumps(sel.to_json(), allow_nan=False)

    # View Search & Bridge
    pvs = platonic_view_search(x, {"v_good": y, "v_noise": x[::-1]}, n_folds=4)
    assert json.dumps(pvs.to_json(), allow_nan=False)

    br = fit_platonic_bridge(x, y, mode="auto", corpus_text_embeddings=y)
    assert np.all(np.isfinite(br.align_anchor(x)))
    assert len(br.retrieve_context(x[:2], top_k=2)) == 2
    assert json.dumps(br.to_json(), allow_nan=False)


def test_platonic_zero_matrices_and_n_pairs_2_and_validation() -> None:
    z0 = np.zeros((4, 3), dtype=np.float64)
    z_nz = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

    # Zero matrices across every API -> strictly valid finite JSON
    assert json.dumps(fit_platos_key(z0, z0).to_json(), allow_nan=False)
    assert json.dumps(fit_platos_key(z0, z_nz, bottleneck_dim=2).to_json(), allow_nan=False)
    assert json.dumps(audit_anchor_alignment_ceiling(z0, z_nz).to_json(), allow_nan=False)
    assert json.dumps(select_anchor_labeling_samples(z0, 2).to_json(), allow_nan=False)
    assert json.dumps(platonic_view_search(z0, {"zero": z0}).to_json(), allow_nan=False)
    br0 = fit_platonic_bridge(z0, z0, corpus_text_embeddings=z0)
    assert json.dumps(br0.to_json(), allow_nan=False)
    assert len(br0.retrieve_context(z0[:1], top_k=2)) == 1

    # n_pairs = 2 minimal sample edge case across all APIs
    x2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y2 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    km2 = fit_platos_key(x2, y2)
    assert json.dumps(km2.to_json(), allow_nan=False)
    assert json.dumps(audit_anchor_alignment_ceiling(x2, y2).to_json(), allow_nan=False)
    assert json.dumps(select_anchor_labeling_samples(x2, 2).to_json(), allow_nan=False)
    assert json.dumps(platonic_view_search(x2, {"v": y2}, n_folds=5).to_json(), allow_nan=False)
    assert json.dumps(fit_platonic_bridge(x2, y2, n_folds=5).to_json(), allow_nan=False)

    # Genuine overflow raises xfer.overflow cleanly
    with pytest.raises(XferError) as exc_ovf:
        fit_platos_key(x2 * 1e-200, y2 * 1e200)
    assert exc_ovf.value.code == "xfer.overflow"

    # Reject bool, complex, NaN, bad enum, shape mismatch
    with pytest.raises(XferError):
        fit_platos_key(np.array([[True, False], [False, True]]), x2[:, :2])
    with pytest.raises(XferError):
        fit_platos_key(np.array([[1 + 2j, 0j], [0j, 1j]]), x2[:, :2])
    with pytest.raises(XferError):
        fit_platos_key(x2, y2, scale_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        select_anchor_labeling_samples(x2, 1, strategy="bogus")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fit_platonic_bridge(x2, y2, mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        audit_anchor_alignment_ceiling(x2, np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_platonic_procrustes_imprint_ast_and_off_posix_zero_eager_torch() -> None:
    """AST + subprocess check: zero eager torch/store/fcntl in platonic, procrustes, imprint."""
    xfer_dir = Path(__file__).resolve().parents[2] / "src" / "arah" / "xfer"
    for fname in ("platonic.py", "procrustes.py", "imprint.py"):
        tree = ast.parse((xfer_dir / fname).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("fcntl", "torch", "arah.store"), (
                        f"{fname} eagerly imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                forbidden = mod in ("fcntl", "torch", "arah.store") or mod.startswith(
                    ("torch.", "arah.store.")
                )
                assert not forbidden, f"{fname} eagerly imports from {mod}"

    src_path = str(Path(__file__).resolve().parents[2] / "src")
    code = f"""
import json
import sys
import types
from pathlib import Path

src_root = Path({src_path!r})
sys.path.insert(0, str(src_root))
sys.modules["fcntl"] = None
sys.modules["torch"] = None

arah_pkg = types.ModuleType("arah")
arah_pkg.__path__ = [str(src_root / "arah")]
sys.modules["arah"] = arah_pkg

import numpy as np
from arah.xfer.platonic import (
    audit_anchor_alignment_ceiling,
    chain_platos_keys,
    fit_platonic_bridge,
    fit_platos_key,
    platonic_view_search,
    select_anchor_labeling_samples,
    unlock_dark_memories,
)
from arah.xfer.procrustes import audit_contrastive_alignment_uniformity
from arah.xfer.imprint import audit_subspace_imprint_interference

rng = np.random.default_rng(0)
x = rng.standard_normal((12, 4))
y = x[:, [1, 2, 3, 0]]
km = fit_platos_key(x, y)
assert json.dumps(km.to_json(), allow_nan=False)
assert json.dumps(chain_platos_keys(km, km).to_json(), allow_nan=False)
assert json.dumps(audit_anchor_alignment_ceiling(x, y).to_json(), allow_nan=False)
assert json.dumps(select_anchor_labeling_samples(x, 4).to_json(), allow_nan=False)
assert json.dumps(platonic_view_search(x, {{"v": y}}).to_json(), allow_nan=False)
assert json.dumps(fit_platonic_bridge(x, y).to_json(), allow_nan=False)
assert json.dumps(audit_contrastive_alignment_uniformity(x, y).to_json(), allow_nan=False)
sub_rep = audit_subspace_imprint_interference(x[:4, :2], y[:4, :2])
assert json.dumps(sub_rep.to_json(), allow_nan=False)
assert sys.modules.get("torch") is None
assert sys.modules.get("fcntl") is None
assert "arah.store" not in sys.modules
print("OK_PURE_NUMPY_OFF_POSIX")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "OK_PURE_NUMPY_OFF_POSIX"


# -------------------------------------------------------------------- Adversarial Regression Tests


def test_fit_platos_key_proper_rotation_ambient_so_d_and_rejections() -> None:
    """proper_rotation=True enforces ambient det(V_A R V_B^T) == +1 and rejects non-square or
    truncated bottleneck dims."""
    rng = np.random.default_rng(901)

    # Unconditionally reject non-square dims (both dense and bottleneck)
    x_rect = rng.standard_normal((20, 4))
    y_rect = rng.standard_normal((20, 6))
    for b_dim in (None, 4):
        with pytest.raises(XferError) as exc_nsq:
            fit_platos_key(x_rect, y_rect, bottleneck_dim=b_dim, proper_rotation=True)
        assert exc_nsq.value.code == "xfer.invalid"

    # Reject truncated bottleneck_dim < d and underdetermined n < d with bottleneck_dim
    x_sq = rng.standard_normal((20, 5))
    with pytest.raises(XferError) as exc_trunc:
        fit_platos_key(x_sq, x_sq, bottleneck_dim=4, proper_rotation=True)
    assert exc_trunc.value.code == "xfer.invalid"
    with pytest.raises(XferError) as exc_under:
        fit_platos_key(x_sq[:3], x_sq[:3], bottleneck_dim=5, proper_rotation=True)
    assert exc_under.value.code == "xfer.invalid"

    # 20 random SO(d) rotations + 20 reflections for d in (2, 3, 5) with bottleneck_dim=d
    for d in (2, 3, 5):
        n = 25
        for trial in range(20):
            x = rng.standard_normal((n, d)) + rng.standard_normal(d)
            q_so = _rand_orth(rng, d, proper=True)
            assert float(np.linalg.det(q_so)) == pytest.approx(1.0, abs=1e-12)
            q_refl = q_so.copy()
            q_refl[:, 0] *= -1.0
            assert float(np.linalg.det(q_refl)) == pytest.approx(-1.0, abs=1e-12)

            scale_mode: str = "rms_ratio" if trial % 2 == 0 else "optimal"

            # Proper rotation target: exact SO(d) recovery with ambient det == +1
            y_so = 1.7 * (x - np.mean(x, axis=0)) @ q_so + rng.standard_normal(d)
            km_so = fit_platos_key(
                x,
                y_so,
                bottleneck_dim=d,
                proper_rotation=True,
                scale_mode=scale_mode,  # type: ignore[arg-type]
            )
            assert km_so.source_basis is not None
            assert km_so.target_basis is not None
            ambient_so = km_so.source_basis @ km_so.rotation @ km_so.target_basis.T
            assert float(np.linalg.det(ambient_so)) == pytest.approx(1.0, abs=1e-12)
            assert km_so.global_scale == pytest.approx(1.7, rel=1e-10)
            assert np.allclose(ambient_so, q_so, atol=1e-10)
            assert km_so.fit_r2 == pytest.approx(1.0, abs=1e-10)

            # Reflection target: ambient det == +1, non-negative scale, matches dense SO(d) Kabsch
            y_refl = 1.3 * (x - np.mean(x, axis=0)) @ q_refl + rng.standard_normal(d)
            km_r_fact = fit_platos_key(
                x,
                y_refl,
                bottleneck_dim=d,
                proper_rotation=True,
                scale_mode=scale_mode,  # type: ignore[arg-type]
            )
            km_r_dense = fit_platos_key(
                x,
                y_refl,
                bottleneck_dim=None,
                proper_rotation=True,
                scale_mode=scale_mode,  # type: ignore[arg-type]
            )
            assert km_r_fact.source_basis is not None
            assert km_r_fact.target_basis is not None
            ambient_r = km_r_fact.source_basis @ km_r_fact.rotation @ km_r_fact.target_basis.T
            assert float(np.linalg.det(ambient_r)) == pytest.approx(1.0, abs=1e-12)
            assert km_r_fact.global_scale >= 0.0
            assert km_r_dense.global_scale >= 0.0
            assert float(np.linalg.det(km_r_fact.global_scale * ambient_r)) >= 0.0
            assert np.allclose(km_r_fact.apply(x), km_r_dense.apply(x), atol=1e-9)

    # Odd d=1 inversion with scale_mode="optimal" and proper_rotation=True clamps negative scale
    x_1d = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    y_1d_inv = -2.0 * x_1d
    for b_opt in (None, 1):
        km_1d = fit_platos_key(
            x_1d, y_1d_inv, bottleneck_dim=b_opt, proper_rotation=True, scale_mode="optimal"
        )
        assert km_1d.global_scale == 0.0
        assert float(np.linalg.det(km_1d.rotation)) == pytest.approx(1.0, abs=1e-12)


def test_chain_platos_keys_negative_direct_r2_returns_none_retention() -> None:
    """Negative or near-zero direct_r2 (<= 1e-12) yields chain_retention_ratio is None."""
    rng = np.random.default_rng(902)
    n, d = 30, 6
    z_a = rng.standard_normal((n, d))
    z_b = z_a @ _rand_orth(rng, d)
    z_c = z_b @ _rand_orth(rng, d)

    k_ab = fit_platos_key(z_a, z_b)
    k_bc = fit_platos_key(z_b, z_c)
    k_ac_direct = fit_platos_key(z_a, z_c)

    # Adversarial negated evaluation targets make both direct_r2 and chain_r2 negative
    ev_a = rng.standard_normal((20, d))
    ev_c_neg = -k_ac_direct.apply(ev_a)
    rep = chain_platos_keys(
        k_ab,
        k_bc,
        eval_donor_keys=ev_a,
        eval_target_keys=ev_c_neg,
        direct_key_ac=k_ac_direct,
    )
    assert rep.direct_r2 is not None
    assert rep.direct_r2 < 0.0
    assert rep.chain_r2 is not None
    assert rep.chain_r2 < 0.0
    assert rep.chain_retention_ratio is None
    assert json.dumps(rep.to_json(), allow_nan=False)


def test_platonic_view_search_constant_collapsed_view_never_outranks_informative() -> None:
    """Constant zero/nonzero views score r2=0.0, mean_cosine=0.0 and never beat informative
    views."""
    rng = np.random.default_rng(903)
    n, d_a, d_t = 24, 6, 8
    anchor = rng.standard_normal((n, d_a))
    w = rng.standard_normal((d_a, d_t))
    informative = anchor @ w + 0.4 * rng.standard_normal((n, d_t))

    views = {
        "const_zero": np.zeros((n, d_t), dtype=np.float64),
        "const_ones": np.ones((n, d_t), dtype=np.float64),
        "const_0p3": np.full((n, d_t), 0.3, dtype=np.float64),
        "informative": informative,
    }

    for k_top in (1, 5, n):
        res = platonic_view_search(anchor, views, n_folds=4, top_k=k_top, seed=0)
        assert res.best_view_name == "informative"
        assert res.ranked_view_names[0] == "informative"
        for c_name in ("const_zero", "const_ones", "const_0p3"):
            sc = res.view_scores[c_name]
            assert sc.alignment_r2 == 0.0
            assert sc.mean_cosine == 0.0
            assert sc.anchor_ceiling_signal == 0.0
            assert sc.irreducible_anchor_nuisance == 1.0
        assert json.dumps(res.to_json(), allow_nan=False)

    # Zero-vs-zero centered vectors inside a non-constant view also score 0.0 cosine (never 1.0)
    zero_anchor = np.zeros((6, 4), dtype=np.float64)
    sym_view = np.array(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
        dtype=np.float64,
    )
    res_zvz = platonic_view_search(zero_anchor, {"sym": sym_view}, n_folds=3, top_k=1, seed=0)
    assert res_zvz.view_scores["sym"].mean_cosine == 0.0
    assert json.dumps(res_zvz.to_json(), allow_nan=False)


def test_select_anchor_labeling_samples_k_medoids_bounded_memory() -> None:
    """k_medoids avoids (m, m, d) 3-D broadcast blowup and keeps peak RAM bounded."""
    import tracemalloc

    rng = np.random.default_rng(904)
    x_big = rng.standard_normal((200, 2048))

    tracemalloc.start()
    try:
        res = select_anchor_labeling_samples(x_big, budget_k=4, strategy="k_medoids", seed=0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Old (200, 200, 2048) float64 broadcast allocated ~492 MB; Gram-based stays far under 40 MB
    assert peak_bytes < 40 * 1024 * 1024, f"k_medoids peak allocation too high: {peak_bytes}"
    assert len(set(res.selected_indices)) == 4
    assert math.isfinite(res.quantization_distortion)
    assert json.dumps(res.to_json(), allow_nan=False)


def test_chain_platos_keys_mixed_bottleneck_and_rectangular_dense_shapes() -> None:
    """Mixed bottleneck and rectangular dense chains always produce a square core rotation
    (k_eff, k_eff) with matching basis column counts equal to bottleneck_dim."""
    rng = np.random.default_rng(905)
    n = 40
    z_a_wide = rng.standard_normal((n, 12))
    z_b = rng.standard_normal((n, 10))
    z_c_narrow = rng.standard_normal((n, 4))

    # Case 1: ab is bottleneck (k1=8), bc is rectangular dense (10 -> 4, d_c < k1)
    k_ab_fact = fit_platos_key(z_a_wide, z_b, bottleneck_dim=8)
    k_bc_rect = fit_platos_key(z_b, z_c_narrow)
    rep1 = chain_platos_keys(k_ab_fact, k_bc_rect)
    ck1 = rep1.chained_key
    assert ck1.is_bottleneck_factored is True
    assert ck1.bottleneck_dim == 4
    assert ck1.source_basis is not None
    assert ck1.target_basis is not None
    assert ck1.source_basis.shape == (12, 4)
    assert ck1.target_basis.shape == (4, 4)
    assert ck1.rotation.shape == (4, 4)
    assert np.allclose(ck1.apply(z_a_wide), k_bc_rect.apply(k_ab_fact.apply(z_a_wide)), atol=1e-10)
    assert json.dumps(rep1.to_json(), allow_nan=False)

    # Case 2: ab is rectangular dense (4 -> 10), bc is bottleneck (k2=8, d_a < k2)
    z_a_narrow = rng.standard_normal((n, 4))
    z_c_wide = rng.standard_normal((n, 12))
    k_ab_rect = fit_platos_key(z_a_narrow, z_b)
    k_bc_fact = fit_platos_key(z_b, z_c_wide, bottleneck_dim=8)
    rep2 = chain_platos_keys(k_ab_rect, k_bc_fact)
    ck2 = rep2.chained_key
    assert ck2.is_bottleneck_factored is True
    assert ck2.bottleneck_dim == 4
    assert ck2.source_basis is not None
    assert ck2.target_basis is not None
    assert ck2.source_basis.shape == (4, 4)
    assert ck2.target_basis.shape == (12, 4)
    assert ck2.rotation.shape == (4, 4)
    assert np.allclose(
        ck2.apply(z_a_narrow), k_bc_fact.apply(k_ab_rect.apply(z_a_narrow)), atol=1e-10
    )
    assert json.dumps(rep2.to_json(), allow_nan=False)


def test_constant_non_dyadic_platos_key_and_platonic_bridge() -> None:
    """Exact non-dyadic constant arrays (e.g. 0.1) yield zero scale/map and exact R^2
    without fitting to float64 mean-rounding dust in either donor or target position."""
    rng = np.random.default_rng(906)
    n, d = 30, 5
    y = rng.standard_normal((n, d))
    x01 = np.full((n, d), 0.1, dtype=np.float64)
    query = rng.standard_normal((8, d))

    # Plato's Key: both dense and bottleneck, both scale modes, both directions
    for b_dim in (None, d):
        for s_mode in ("rms_ratio", "optimal"):
            km_yx = fit_platos_key(
                y,
                x01,
                bottleneck_dim=b_dim,
                scale_mode=s_mode,  # type: ignore[arg-type]
            )
            assert km_yx.global_scale == 0.0
            assert km_yx.fit_r2 == 1.0
            assert np.allclose(km_yx.target_mean, 0.1, atol=0.0)
            assert np.allclose(km_yx.apply(query), 0.1, atol=0.0)
            assert json.dumps(km_yx.to_json(), allow_nan=False)

            km_xy = fit_platos_key(
                x01,
                y,
                bottleneck_dim=b_dim,
                scale_mode=s_mode,  # type: ignore[arg-type]
            )
            assert km_xy.global_scale == 0.0
            assert km_xy.fit_r2 == 0.0
            pred_q = km_xy.apply(query)
            assert np.allclose(pred_q, km_xy.target_mean[None, :], atol=1e-14)
            assert json.dumps(km_xy.to_json(), allow_nan=False)

    # Platonic Bridge: all modes, both donor/target positions
    for mode in ("auto", "orthogonal", "polar_linear", "ridge"):
        br_xy = fit_platonic_bridge(
            x01,
            y,
            mode=mode,  # type: ignore[arg-type]
            n_folds=5,
        )
        assert np.all(br_xy.linear_map == 0.0)
        assert br_xy.fit_r2 == 0.0
        assert np.allclose(br_xy.align_anchor(query), br_xy.target_mean[None, :], atol=1e-14)
        assert json.dumps(br_xy.to_json(), allow_nan=False)

        br_yx = fit_platonic_bridge(
            y,
            x01,
            mode=mode,  # type: ignore[arg-type]
            n_folds=5,
        )
        assert np.all(br_yx.linear_map == 0.0)
        assert br_yx.fit_r2 == 1.0
        assert np.allclose(br_yx.align_anchor(query), 0.1, atol=0.0)
        if mode == "auto":
            assert br_yx.cv_orthogonal_rel_mse == 0.0
            assert br_yx.cv_linear_rel_mse == 0.0
        assert json.dumps(br_yx.to_json(), allow_nan=False)

    # Single constant-0.1 training fold inside CV never explodes
    x_partial = np.array([[0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [2.0, -1.0]], dtype=np.float64)
    y_partial = rng.standard_normal((4, 2))
    br_partial = fit_platonic_bridge(x_partial, y_partial, mode="auto", n_folds=4)
    assert math.isfinite(br_partial.fit_r2)
    assert br_partial.cv_orthogonal_rel_mse is not None
    assert br_partial.cv_orthogonal_rel_mse < 100.0
    assert json.dumps(br_partial.to_json(), allow_nan=False)


def test_sub_ulp_quantization_dust_suppressed_and_shifted_signal_preserved() -> None:
    """Pivot-shifted centering suppresses 1-ULP quantization dust around 0.1 while preserving
    genuine high-offset signals such as 1e6 + 1e-3 * Z across all platonic entrypoints."""
    rng = np.random.default_rng(907)
    n, d = 100, 6
    z1 = rng.standard_normal((n, d))
    z2 = rng.standard_normal((n, d))

    # 1. Sub-ULP quantization dust around 0.1 yields zero signal in ceiling, PVS, and selection
    dust_a = 0.1 + 1e-17 * z1
    dust_b = 0.1 + 1e-17 * z2
    ceil_dust = audit_anchor_alignment_ceiling(dust_a, dust_b)
    assert ceil_dust.effective_dim == 0
    assert ceil_dust.predictable_signal_fraction == 0.0
    assert ceil_dust.irreducible_anchor_nuisance == 1.0
    assert json.dumps(ceil_dust.to_json(), allow_nan=False)

    pvs_dust = platonic_view_search(z1, {"near_1d": dust_b}, n_folds=5, seed=0)
    sc_dust = pvs_dust.view_scores["near_1d"]
    assert sc_dust.alignment_r2 == 0.0
    assert sc_dust.anchor_ceiling_signal == 0.0
    assert sc_dust.mean_cosine == 0.0
    assert json.dumps(pvs_dust.to_json(), allow_nan=False)

    # Informative view strictly outranks sub-ULP dust view
    w_true = rng.standard_normal((d, d))
    informative = z1 @ w_true + 0.3 * rng.standard_normal((n, d))
    pvs_cmp = platonic_view_search(
        z1, {"near_1d": dust_b, "informative": informative}, n_folds=5, seed=0
    )
    assert pvs_cmp.best_view_name == "informative"
    assert pvs_cmp.view_scores["near_1d"].alignment_r2 == 0.0
    assert pvs_cmp.view_scores["near_1d"].anchor_ceiling_signal == 0.0

    sel_dust = select_anchor_labeling_samples(dust_a, budget_k=5)
    assert sel_dust.coverage_radius == 0.0
    assert sel_dust.effective_rank == 0.0
    assert json.dumps(sel_dust.to_json(), allow_nan=False)

    # 2. Genuine high-offset signal (1e6 + 1e-3 * Z) is NOT falsely zeroed out
    z_sig = rng.standard_normal((60, 4))
    q_sig = _rand_orth(rng, 4, proper=True)
    x_shift = 1e6 + 1e-3 * z_sig
    y_shift = -5e5 + 2e-3 * (z_sig @ q_sig)

    ceil_shift = audit_anchor_alignment_ceiling(x_shift, y_shift)
    assert ceil_shift.effective_dim == 4
    assert ceil_shift.predictable_signal_fraction > 0.999

    pvs_shift = platonic_view_search(x_shift, {"shifted": y_shift}, n_folds=5, seed=0)
    assert pvs_shift.view_scores["shifted"].alignment_r2 > 0.999
    assert pvs_shift.view_scores["shifted"].anchor_ceiling_signal > 0.999

    km_shift = fit_platos_key(x_shift, y_shift)
    assert km_shift.fit_r2 > 0.999
    assert km_shift.global_scale == pytest.approx(2.0, rel=1e-4)

    br_shift = fit_platonic_bridge(x_shift, y_shift, n_folds=5)
    assert br_shift.fit_r2 > 0.999
    assert json.dumps(br_shift.to_json(), allow_nan=False)


def test_chain_platos_keys_mixed_dense_and_bottleneck_so_d_factor_orientations() -> None:
    """Chaining proper SO(d) keys across mixed dense/bottleneck hops keeps det == +1 on
    source_basis, target_basis, and rotation individually while preserving V_A @ R @ V_C^T."""
    rng = np.random.default_rng(908)

    for d in (1, 2, 3, 5):
        n = max(20, 4 * d)
        for _ in range(15):
            z_a = rng.standard_normal((n, d)) + rng.standard_normal(d)
            q_ab = _rand_orth(rng, d, proper=True)
            q_bc = _rand_orth(rng, d, proper=True)
            z_b = 1.4 * (z_a - np.mean(z_a, axis=0)) @ q_ab + rng.standard_normal(d)
            z_c = 0.7 * (z_b - np.mean(z_b, axis=0)) @ q_bc + rng.standard_normal(d)

            for b_ab, b_bc in ((d, None), (None, d), (d, d)):
                k_ab = fit_platos_key(z_a, z_b, bottleneck_dim=b_ab, proper_rotation=True)
                k_bc = fit_platos_key(z_b, z_c, bottleneck_dim=b_bc, proper_rotation=True)
                rep = chain_platos_keys(k_ab, k_bc, eval_donor_keys=z_a, eval_target_keys=z_c)
                ck = rep.chained_key

                assert ck.proper_rotation is True
                assert ck.source_basis is not None
                assert ck.target_basis is not None
                assert float(np.linalg.det(ck.source_basis)) == pytest.approx(1.0, abs=1e-12)
                assert float(np.linalg.det(ck.target_basis)) == pytest.approx(1.0, abs=1e-12)
                assert float(np.linalg.det(ck.rotation)) == pytest.approx(1.0, abs=1e-12)

                ambient = ck.source_basis @ ck.rotation @ ck.target_basis.T
                assert np.allclose(ambient, q_ab @ q_bc, atol=1e-10)
                assert np.allclose(ck.apply(z_a), k_bc.apply(k_ab.apply(z_a)), atol=1e-10)
                assert rep.chain_r2 == pytest.approx(1.0, abs=1e-10)
                assert json.dumps(rep.to_json(), allow_nan=False)


def test_per_column_pivot_centering_preserves_signal_beside_large_constant_and_dust() -> None:
    """Per-column pivot-shifted centering prevents a large constant column or sub-ULP dust column
    from masking unit-scale or small-scale signals, and per-column constant R^2 rejects mismatch."""
    from arah.xfer.platonic import _safe_r2_and_rel_mse

    rng = np.random.default_rng(909)
    n = 60
    z4 = rng.standard_normal((n, 4))
    z4 -= np.mean(z4, axis=0, keepdims=True)
    q4 = _rand_orth(rng, 4, proper=True)

    # 1. [const 1e16, Z_4] -> [const 1e16, Z_4 @ Q]: all entrypoints recover exact 4-D signal
    x16 = np.column_stack([np.full(n, 1e16), z4])
    y16 = np.column_stack([np.full(n, 1e16), z4 @ q4])

    for b_dim in (None, 4):
        km = fit_platos_key(x16, y16, bottleneck_dim=b_dim)
        assert km.fit_r2 == pytest.approx(1.0, abs=1e-11)
        assert km.global_scale == pytest.approx(1.0, rel=1e-11)
        assert np.allclose(km.apply(x16), y16, atol=1e-10)
        assert json.dumps(km.to_json(), allow_nan=False)

    for mode in ("auto", "orthogonal", "polar_linear", "ridge"):
        br = fit_platonic_bridge(
            x16,
            y16,
            mode=mode,  # type: ignore[arg-type]
            n_folds=5,
        )
        assert br.fit_r2 > 0.99999
        assert np.allclose(br.align_anchor(x16), y16, atol=1e-5)
        assert json.dumps(br.to_json(), allow_nan=False)

    ceil16 = audit_anchor_alignment_ceiling(x16, y16)
    assert ceil16.effective_dim == 4
    assert ceil16.predictable_signal_fraction > 0.999
    assert ceil16.irreducible_anchor_nuisance < 1e-3
    assert json.dumps(ceil16.to_json(), allow_nan=False)

    pvs16 = platonic_view_search(x16, {"rot": y16}, n_folds=5, seed=0)
    sc16 = pvs16.view_scores["rot"]
    assert sc16.alignment_r2 > 0.99999
    assert sc16.recall_at_k == pytest.approx(1.0)
    assert sc16.mrr == pytest.approx(1.0)
    assert json.dumps(pvs16.to_json(), allow_nan=False)

    # 2. _safe_r2_and_rel_mse: per-column constant mismatch & exact negative R^2 beside 1e16 const
    r2_const_bad, rel_const_bad = _safe_r2_and_rel_mse(
        np.array([[1e16, 1.0], [1e16, 1.0]], dtype=np.float64),
        np.array([[1e16, 0.0], [1e16, 0.0]], dtype=np.float64),
    )
    assert (r2_const_bad, rel_const_bad) == (0.0, 1.0)

    r2_neg, rel_neg = _safe_r2_and_rel_mse(
        np.column_stack([np.full(n, 1e16), -z4]),
        np.column_stack([np.full(n, 1e16), z4]),
    )
    assert r2_neg == pytest.approx(-3.0, abs=1e-11)
    assert rel_neg == pytest.approx(4.0, rel=1e-11)

    # 3. [const 1e10, 1e-6 * Z_4] preserves full 4-D signal across all APIs
    x10 = np.column_stack([np.full(n, 1e10), 1e-6 * z4])
    y10 = np.column_stack([np.full(n, 1e10), 1e-6 * (z4 @ q4)])
    assert audit_anchor_alignment_ceiling(x10, y10).effective_dim == 4
    assert fit_platos_key(x10, y10).fit_r2 > 0.99999
    assert fit_platonic_bridge(x10, y10, mode="auto", n_folds=5).fit_r2 > 0.99999
    assert (
        platonic_view_search(x10, {"v": y10}, n_folds=5, seed=0).view_scores["v"].alignment_r2
        > 0.99999
    )

    # 4. Mixed [0.1 + 1e-17 * Z_2, 1e-6 * Z_sig] suppresses 1-ULP dust while keeping 2-D signal
    z_sig = rng.standard_normal((n, 2))
    x_mix = np.column_stack([0.1 + 1e-17 * rng.standard_normal((n, 2)), 1e-6 * z_sig])
    y_mix = np.column_stack([0.1 + 1e-17 * rng.standard_normal((n, 2)), 1e-6 * z_sig])
    ceil_mix = audit_anchor_alignment_ceiling(x_mix, y_mix)
    assert ceil_mix.effective_dim == 2
    assert ceil_mix.predictable_signal_fraction > 0.999
    assert ceil_mix.irreducible_anchor_nuisance < 1e-3
    assert json.dumps(ceil_mix.to_json(), allow_nan=False)

    # 5. Extreme scales and extreme shifted scales stay finite with zero warnings
    extreme_cases = [
        (1e-300 * z4, 1e-300 * (z4 @ q4)),
        (1e300 * z4, 1e300 * (z4 @ q4)),
        (1e-300 + 1e-310 * z4, 1e-300 + 1e-310 * (z4 @ q4)),
        (1e307 + 1e297 * z4, 1e307 + 1e297 * (z4 @ q4)),
    ]
    for xs, ys in extreme_cases:
        km_e = fit_platos_key(xs, ys)
        br_e = fit_platonic_bridge(xs, ys, mode="auto", n_folds=5)
        ceil_e = audit_anchor_alignment_ceiling(xs, ys)
        pvs_e = platonic_view_search(xs, {"v": ys}, n_folds=5, seed=0)
        sel_e = select_anchor_labeling_samples(xs, 4)
        assert km_e.fit_r2 > 0.9999
        assert br_e.fit_r2 > 0.9999
        assert ceil_e.effective_dim == 4
        assert ceil_e.predictable_signal_fraction > 0.999
        assert pvs_e.view_scores["v"].alignment_r2 > 0.9999
        assert json.dumps(km_e.to_json(), allow_nan=False)
        assert json.dumps(br_e.to_json(), allow_nan=False)
        assert json.dumps(ceil_e.to_json(), allow_nan=False)
        assert json.dumps(pvs_e.to_json(), allow_nan=False)
        assert json.dumps(sel_e.to_json(), allow_nan=False)


def test_safe_add_mean_exact_ldexp_beyond_1e100_and_underflow_warning_free() -> None:
    """Power-of-2 ldexp rescaling in _safe_add_mean preserves bit-exact offsets beyond 1e100
    without corrupting constant columns, mode selection, or emitting subnormal exp warnings."""
    from arah.xfer.platonic import _safe_r2_and_rel_mse

    rng = np.random.default_rng(77)
    n = 32
    z4 = rng.standard_normal((n, 4))
    z4 -= np.mean(z4, axis=0, keepdims=True)
    q4 = _rand_orth(rng, 4, proper=True)

    # 1. Pure constant matrix at 1e200 and 1e305
    for val in (1e200, 1e305):
        c = np.full((n, 2), val, dtype=np.float64)
        km_c = fit_platos_key(c, c)
        assert _safe_r2_and_rel_mse(km_c.apply(c), c) == (1.0, 0.0)

    # 2. Mixed constant > 1e100 + unit signal across 1e101 and 1e200
    for offset in (1e101, 1e200):
        x_hi = np.column_stack([np.full(n, offset), z4])
        y_hi = np.column_stack([np.full(n, offset), z4 @ q4])
        km_hi = fit_platos_key(x_hi, y_hi)
        assert km_hi.fit_r2 == pytest.approx(1.0, abs=1e-11)
        br_hi = fit_platonic_bridge(x_hi, y_hi, mode="auto", n_folds=5)
        assert br_hi.fit_r2 > 0.99999
        pvs_hi = platonic_view_search(x_hi, {"v": y_hi}, n_folds=5, seed=0)
        assert pvs_hi.view_scores["v"].alignment_r2 > 0.99999

    # 3. Non-orthogonal target beside 1e101 constant offset selects polar_linear (not orthogonal)
    x101 = np.column_stack([np.full(n, 1e101), z4])
    y_lin = np.column_stack([np.full(n, 1e101), z4 @ np.diag([10.0, 0.1, 2.0, 0.5])])
    br_lin = fit_platonic_bridge(x101, y_lin, mode="auto", n_folds=5)
    assert br_lin.selected_mode == "polar_linear"
    assert br_lin.fit_r2 > 0.99999

    # 4. Mixed 1e-305..1e305 columns stay accurate and warning-free under np.errstate(all="warn")
    z1 = rng.standard_normal(n)
    arr_305 = np.column_stack([1e-305 + 1e-315 * z1, 1e305 + 1e295 * z1])
    arr_250 = np.column_stack([1e-250 * z1, 1e250 * z1])
    with np.errstate(all="warn"):
        km_305 = fit_platos_key(arr_305, arr_305)
        assert km_305.fit_r2 == pytest.approx(1.0, abs=1e-11)
        km_250 = fit_platos_key(arr_250, arr_250)
        assert km_250.fit_r2 == pytest.approx(1.0, abs=1e-11)

    # 5. Overflow in _safe_add_mean still raises XferError(code="xfer.overflow")
    from arah.xfer.platonic import _safe_add_mean

    with pytest.raises(XferError) as exc_info:
        _safe_add_mean(
            np.full((8, 2), 1e308, dtype=np.float64),
            np.full(2, 1e308, dtype=np.float64),
            "overflow probe",
        )
    assert exc_info.value.code == "xfer.overflow"
    # Also verify bit-exact 0.89e308 + 0.89e308 == 1.78e308 without overflow
    half_max = _safe_add_mean(
        np.full((4, 2), 0.89e308, dtype=np.float64),
        np.full(2, 0.89e308, dtype=np.float64),
        "near max probe",
    )
    assert np.allclose(half_max, 1.78e308, rtol=1e-15, atol=0.0)
