"""Tests for arah.xfer.procrustes: Procrustes, Trajectory Maps, Cycle Consistency & Causal ABI."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.procrustes import (
    CausalABI,
    CausalCapabilityModule,
    CausalInterface,
    apply_procrustes_map,
    check_n_model_cycle_consistency,
    compose_via_causal_interface,
    fit_causal_interface,
    fit_procrustes_map,
    fit_trajectory_maps,
)


def _rand_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q


def test_centered_procrustes_exact_recovery_and_immutability() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(30, 6)) + np.array([3.0, -2.0, 1.5, 0.0, 4.0, -1.0])
    q = _rand_orth(rng, 6)
    shift = np.array([-5.0, 2.0, 0.5, 7.0, -3.0, 1.0])
    true_scale = 2.75
    y = shift + true_scale * (x - np.mean(x, axis=0)) @ q

    x_orig = x.copy()
    y_orig = y.copy()
    pmap = fit_procrustes_map(x, y, whitening_alpha=0.0, optimal_scale_mode="pythagorean")

    assert np.array_equal(x, x_orig)
    assert np.array_equal(y, y_orig)
    assert pmap.portability_scope == "recipe-slot-refittable-not-baked-universal"
    assert pmap.orthogonality_defect < 1e-13
    assert pmap.scale_s == pytest.approx(true_scale, rel=1e-12)
    assert pmap.fit_r2 == pytest.approx(1.0, abs=1e-12)
    assert pmap.fit_mse is not None
    assert pmap.fit_mse < 1e-24
    assert np.allclose(pmap.matrix_m, true_scale * q, atol=1e-12)

    # Read-only frozen arrays
    with pytest.raises(ValueError, match="read-only"):
        pmap.matrix_m[0, 0] = 999.0

    # Apply to both 2-D batch and 1-D single vector
    y_hat = apply_procrustes_map(x, pmap)
    assert np.allclose(y_hat, y, atol=1e-11)
    y_hat_0 = apply_procrustes_map(x[0], pmap)
    assert y_hat_0.shape == (6,)
    assert np.allclose(y_hat_0, y[0], atol=1e-11)

    payload = pmap.to_json()
    assert json.dumps(payload, allow_nan=False)
    assert canonical_dumps(payload)


def test_pythagorean_scale_optimality_vs_frobenius_and_unit() -> None:
    rng = np.random.default_rng(22)
    x = rng.normal(size=(40, 5))
    q = _rand_orth(rng, 5)
    y = 1.5 * (x @ q) + 0.8 * rng.normal(size=(40, 5))

    p_pyth = fit_procrustes_map(x, y, optimal_scale_mode="pythagorean")
    p_frob = fit_procrustes_map(x, y, optimal_scale_mode="frobenius")
    p_unit = fit_procrustes_map(x, y, optimal_scale_mode="unit")

    assert p_pyth.fit_mse is not None
    assert p_frob.fit_mse is not None
    assert p_unit.fit_mse is not None
    assert p_pyth.fit_mse < p_frob.fit_mse
    assert p_pyth.fit_mse < p_unit.fit_mse

    # Verify exact Pythagorean identity:
    # ||s X_c R - Y_c||_F^2 = ||s* X_c R - Y_c||_F^2 + (s - s*)^2 ||X_c R||_F^2
    x_c = x - np.mean(x, axis=0)
    y_c = y - np.mean(y, axis=0)
    r_mat = p_pyth.matrix_m / p_pyth.scale_s
    xr = x_c @ r_mat
    s_star = p_pyth.scale_s
    for delta in (-0.4, 0.3, 1.1):
        s_alt = s_star + delta
        lhs = float(np.sum((s_alt * xr - y_c) ** 2))
        rhs = float(np.sum((s_star * xr - y_c) ** 2)) + (delta**2) * float(np.sum(xr**2))
        assert lhs == pytest.approx(rhs, rel=1e-12)


def test_spectrally_whitened_procrustes_recovers_semantic_subspace_under_sink() -> None:
    rng = np.random.default_rng(33)
    n, d = 60, 6
    # Shared latent coordinates u (orthonormal columns)
    u, _ = np.linalg.qr(rng.normal(size=(n, d)))
    u = u - np.mean(u, axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(u, full_matrices=False)

    q_a = _rand_orth(rng, d)
    q_b = _rand_orth(rng, d)

    # Donor has isotropic spectrum; recipient has a massive 1-D attention-sink spike on mode 0
    # plus subtle perturbation on mode 0, while modes 1..5 are clean semantic axes.
    sig_a = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    sig_b = np.array([500.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    x_donor = (u * sig_a[None, :]) @ q_a.T
    y_recip = (u * sig_b[None, :]) @ q_b.T

    p_unwhitened = fit_procrustes_map(x_donor, y_recip, whitening_alpha=0.0)
    p_whitened = fit_procrustes_map(x_donor, y_recip, whitening_alpha=1.0, damping_gamma=1e-6)

    assert p_whitened.orthogonality_defect < 1e-12
    assert p_whitened.fit_r2 > 0.9999
    assert p_whitened.fit_relative_mse < p_unwhitened.fit_relative_mse * 0.05

    # Cross-dimensional whitened map with explicit rank truncation
    y_wider = np.hstack([y_recip, rng.normal(scale=1e-3, size=(n, 3))])
    p_wide = fit_procrustes_map(x_donor, y_wider, whitening_alpha=0.5, rank=4)
    assert p_wide.rank == 4
    assert p_wide.matrix_m.shape == (6, 9)
    assert p_wide.orthogonality_defect < 1e-12


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e308])
def test_procrustes_extreme_scales_and_genuine_overflow(scale: float) -> None:
    rng = np.random.default_rng(44)
    x = np.clip(rng.normal(scale=0.15, size=(18, 4)), -0.5, 0.5)
    q = _rand_orth(rng, 4)
    y = x @ q

    for alpha in (0.0, 0.5):
        pmap = fit_procrustes_map(x * scale, y * scale, whitening_alpha=alpha)
        assert pmap.fit_r2 == pytest.approx(1.0, abs=1e-9)
        assert pmap.orthogonality_defect < 1e-12
        assert math.isfinite(pmap.scale_s)
        assert math.isfinite(pmap.fit_rmse)
        assert json.dumps(pmap.to_json(), allow_nan=False)
        mapped = apply_procrustes_map(x * scale, pmap)
        assert np.all(np.isfinite(mapped))

    # Genuine scale overflow (1e-200 -> 1e200 requires M ~ 1e400) raises xfer.overflow
    with pytest.raises(XferError) as exc_ovf:
        fit_procrustes_map(x * 1e-200, y * 1e200)
    assert exc_ovf.value.code == "xfer.overflow"


def test_procrustes_constant_states_and_cross_dim_causal_interface() -> None:
    rng = np.random.default_rng(99)
    # Zero-variance source and target
    x_const = np.ones((6, 4), dtype=np.float64) * 3.0
    y_const = np.ones((6, 4), dtype=np.float64) * -2.0
    pm_zero = fit_procrustes_map(x_const, y_const)
    assert pm_zero.fit_r2 == 1.0
    assert pm_zero.scale_s == 0.0
    assert np.allclose(apply_procrustes_map(x_const, pm_zero), y_const)

    # Rank-truncated unwhitened Procrustes
    x = rng.normal(size=(20, 6))
    y = rng.normal(size=(20, 5))
    pm_r3 = fit_procrustes_map(x, y, whitening_alpha=0.0, rank=3)
    assert pm_r3.rank == 3
    assert pm_r3.orthogonality_defect < 1e-12

    # Cross-dimensional CausalInterface (d_recip=10, d_canon=6) with target_states
    q_embed, _ = np.linalg.qr(rng.normal(size=(10, 6)))
    z_cal = rng.normal(size=(24, 6))
    h_cal = z_cal @ q_embed.T
    iface = fit_causal_interface(h_cal, z_cal, interface_id="cross-dim-abi")
    assert iface.canonical_dim == 6
    assert iface.recipient_dim == 10
    assert iface.invariance_defect < 1e-12
    assert iface.intervention_sensitivity_score == pytest.approx(1.0, abs=1e-12)

    cap1 = CausalCapabilityModule("shift_first", 6, lambda z: z + np.array([1, 1, 1, 0, 0, 0]))
    cap2 = CausalCapabilityModule("shift_second", 6, lambda z: z + np.array([0, 0, 0, -2, -2, -2]))
    z_test = rng.normal(size=(8, 6))
    h_test = z_test @ q_embed.T
    h_tgt = (z_test + np.array([1, 1, 1, -2, -2, -2])) @ q_embed.T
    comp = compose_via_causal_interface(iface, h_test, [cap1, cap2], target_states=h_tgt)
    assert comp.composed_outputs is None
    assert comp.composed_error is not None
    assert comp.composed_error < 1e-11
    assert comp.composition_beats_all_singles is True


def test_fit_trajectory_maps_proportional_and_auto_whiten_on_sink() -> None:
    rng = np.random.default_rng(55)
    n, d_a, d_b = 32, 6, 6
    u, _ = np.linalg.qr(rng.normal(size=(n, 6)))
    u = u - np.mean(u, axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(u, full_matrices=False)

    donor_layers = []
    for l_idx in range(6):
        q = _rand_orth(rng, d_a)
        # Inject a 1-D sink at donor layer 2 (which aligns to recipient layer 1)
        sig = np.array([300.0, 1.0, 1.0, 1.0, 1.0, 1.0]) if l_idx == 2 else np.ones(6)
        donor_layers.append((u * sig[None, :]) @ q.T)

    recip_layers = [u @ _rand_orth(rng, d_b).T for _ in range(4)]

    traj = fit_trajectory_maps(donor_layers, recip_layers, auto_whiten_on_sink=True)
    # Proportional mapping: round(l_B * 5 / 3) for l_B = 0,1,2,3 -> (0,0), (1,2), (2,3), (3,5)
    assert traj.layer_mapping == ((0, 0), (1, 2), (2, 3), (3, 5))
    assert traj.any_sink_collapse_detected is True
    assert traj.entries[1].auto_whitened is True
    assert traj.effective_whitening_alphas[1] == pytest.approx(0.5)
    assert traj.entries[0].auto_whitened is False
    assert traj.effective_whitening_alphas[0] == 0.0
    assert json.dumps(traj.to_json(), allow_nan=False)

    # Disabling auto_whiten_on_sink keeps whitening_alpha == 0.0 everywhere
    traj_no_auto = fit_trajectory_maps(donor_layers, recip_layers, auto_whiten_on_sink=False)
    assert all(a == 0.0 for a in traj_no_auto.effective_whitening_alphas)
    assert all(not e.auto_whitened for e in traj_no_auto.entries)


def test_n_model_cycle_consistency_exact_and_perturbed() -> None:
    rng = np.random.default_rng(66)
    maps = {name: _rand_orth(rng, 6) for name in ("alpha", "beta", "gamma", "delta")}
    rep = check_n_model_cycle_consistency(maps)
    assert rep.consistent is True
    assert rep.n_models == 4
    assert rep.n_triples_checked == 64
    assert rep.max_self_defect < 1e-13
    assert rep.max_cycle_defect < 1e-13
    assert rep.max_cycle_defect <= rep.chained_triangle_bound + 1e-13
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Perturb one map so it is no longer orthogonal
    bad_maps = dict(maps)
    bad_maps["beta"] = maps["beta"] + 0.15 * np.eye(6)
    rep_bad = check_n_model_cycle_consistency(bad_maps, tol=1e-6)
    assert rep_bad.consistent is False
    assert rep_bad.max_cycle_defect > 0.05
    # Exact chained spectral-Frobenius bound MUST hold universally
    assert rep_bad.max_cycle_defect <= rep_bad.chained_triangle_bound + 1e-12


def test_causal_interface_single_fit_multi_capability_composition() -> None:
    assert CausalABI is CausalInterface
    rng = np.random.default_rng(77)
    n, d_rec, d_can = 32, 8, 8
    z_cal = rng.normal(size=(n, d_can))
    q_rec = _rand_orth(rng, d_rec)
    shift_rec = rng.normal(size=(d_rec,))
    h_cal = shift_rec + z_cal @ q_rec.T

    w_readout = _rand_orth(rng, d_rec)

    def active_readout(h: np.ndarray) -> np.ndarray:
        return h @ w_readout

    def dead_readout(h: np.ndarray) -> np.ndarray:
        return np.ones((h.shape[0], 3), dtype=np.float64)

    iface = fit_causal_interface(
        h_cal,
        z_cal,
        interface_id="recip-v1-canon8",
        recipient_readout=active_readout,
    )
    assert iface.roundtrip_r2 == pytest.approx(1.0, abs=1e-12)
    assert iface.invariance_defect < 1e-12
    assert iface.intervention_sensitivity_score == pytest.approx(1.0, abs=1e-12)
    assert json.dumps(iface.to_json(), allow_nan=False)

    # Dead readout yields zero causal intervention sensitivity
    iface_dead = fit_causal_interface(h_cal, z_cal, recipient_readout=dead_readout)
    assert iface_dead.intervention_sensitivity_score == 0.0

    # Two independently authored capabilities in canonical space:
    # Cap A shifts the first 4 canonical coordinates by +2.0
    # Cap B rotates & scales the last 4 canonical coordinates
    delta_a = np.array([2.0, -1.5, 1.0, 2.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rot_b = _rand_orth(rng, 4)

    def cap_a_fn(z: np.ndarray) -> np.ndarray:
        return z + delta_a[None, :]

    def cap_b_fn(z: np.ndarray) -> np.ndarray:
        out = z.copy()
        out[:, 4:] = out[:, 4:] @ rot_b + 1.5
        return out

    cap_a = CausalCapabilityModule(
        name="donor_a_shift_head",
        canonical_dim=d_can,
        transform=cap_a_fn,
        donor_id="donor-a",
        metadata={"slot": "first_half", "version": 1},
    )
    cap_b = CausalCapabilityModule(
        name="donor_b_rotate_tail",
        canonical_dim=d_can,
        transform=cap_b_fn,
        donor_id="donor-b",
        metadata={"slot": "second_half", "version": 1},
    )

    # Metadata is deep-frozen
    with pytest.raises(TypeError):
        cap_a.metadata["slot"] = "mutated"  # type: ignore[index]

    # Ground-truth composed target (neither donor A nor donor B achieves this alone!)
    z_test = rng.normal(size=(12, d_can))
    h_test = shift_rec + z_test @ q_rec.T
    z_target = cap_b_fn(cap_a_fn(z_test))
    h_target = shift_rec + z_target @ q_rec.T
    y_target = active_readout(h_target)

    comp = compose_via_causal_interface(
        iface,
        h_test,
        [cap_a, cap_b],
        recipient_readout=active_readout,
        target_outputs=y_target,
    )
    assert comp.capability_names == ("donor_a_shift_head", "donor_b_rotate_tail")
    assert all(d > 1.0 for d in comp.per_step_canonical_deltas)
    assert comp.intervention_propagation_score == pytest.approx(1.0, abs=1e-12)
    assert comp.composed_error is not None
    assert comp.composed_error < 1e-11
    assert comp.single_capability_errors["donor_a_shift_head"] > 0.25
    assert comp.single_capability_errors["donor_b_rotate_tail"] > 0.25
    assert comp.composition_beats_all_singles is True
    assert comp.composition_gain_over_singles is not None
    assert comp.composition_gain_over_singles > 0.2

    iface_ver = iface.with_verified_capabilities(comp.capability_names)
    assert iface.verified_capabilities == ()
    assert iface_ver.verified_capabilities == ("donor_a_shift_head", "donor_b_rotate_tail")
    assert json.dumps(comp.to_json(), allow_nan=False)
    assert canonical_dumps(comp.to_json())


def test_procrustes_strict_validation() -> None:
    rng = np.random.default_rng(88)
    x = rng.normal(size=(8, 4))
    y = rng.normal(size=(8, 4))

    with pytest.raises(XferError):
        fit_procrustes_map(x, y[:6])
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, whitening_alpha=1.5)
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, damping_gamma=0.0)
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, optimal_scale_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, rank=10)
    with pytest.raises(XferError):
        check_n_model_cycle_consistency({})
    with pytest.raises(XferError):
        check_n_model_cycle_consistency({"bad\ud800": np.eye(3)})
    with pytest.raises(XferError):
        fit_causal_interface(x, y, interface_id="bad\ud800")
    with pytest.raises(XferError):
        CausalCapabilityModule(
            name="ok", canonical_dim=4, transform=lambda z: z, metadata={"k": "\ud800"}
        )
