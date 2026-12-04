"""Tests for arah.xfer.procrustes: Procrustes, Trajectory Maps, Cycle Consistency & Causal ABI."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.procrustes import (
    CausalABI,
    CausalCapabilityModule,
    CausalInterface,
    ContrastiveAlignmentReport,
    SharedCanonicalProbe,
    SharedProbeTransferResult,
    apply_procrustes_map,
    audit_contrastive_alignment_uniformity,
    check_n_model_cycle_consistency,
    compose_via_causal_interface,
    fit_causal_interface,
    fit_procrustes_map,
    fit_shared_canonical_probe,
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
    # damping_gamma == 0.0 is allowed when whitening_alpha == 0.0, rejected when > 0
    pm_zero_gamma = fit_procrustes_map(x, y, whitening_alpha=0.0, damping_gamma=0.0)
    assert pm_zero_gamma.damping_gamma == 0.0
    assert pm_zero_gamma.orthogonality_defect < 1e-12
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, whitening_alpha=0.5, damping_gamma=0.0)
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, whitening_alpha=0.0, damping_gamma=-1e-3)
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, optimal_scale_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fit_procrustes_map(x, y, rank=10)
    with pytest.raises(XferError):
        check_n_model_cycle_consistency({})
    with pytest.raises(XferError) as exc_one:
        check_n_model_cycle_consistency({"only_one": np.eye(3)})
    assert exc_one.value.code == "xfer.invalid"
    with pytest.raises(XferError):
        check_n_model_cycle_consistency({"bad\ud800": np.eye(3), "ok": np.eye(3)})
    with pytest.raises(XferError):
        fit_causal_interface(x, y, interface_id="bad\ud800")
    with pytest.raises(XferError):
        CausalCapabilityModule(
            name="ok", canonical_dim=4, transform=lambda z: z, metadata={"k": "\ud800"}
        )


@pytest.mark.parametrize("damping_gamma", [5e-324, 1e308])
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_procrustes_extreme_damping_gamma_on_rank1_input(
    damping_gamma: float,
    alpha: float,
) -> None:
    rng = np.random.default_rng(141)
    # Rank-1 source and target with exact zero singular values in null directions
    u = rng.normal(size=(12, 1))
    v_x = rng.normal(size=(1, 4))
    v_y = rng.normal(size=(1, 4))
    x_rank1 = u @ v_x
    y_rank1 = u @ v_y

    for mode in ("pythagorean", "frobenius", "unit"):
        pmap = fit_procrustes_map(
            x_rank1,
            y_rank1,
            whitening_alpha=alpha,
            damping_gamma=damping_gamma,
            optimal_scale_mode=mode,  # type: ignore[arg-type]
        )
        assert np.all(np.isfinite(pmap.matrix_m))
        assert math.isfinite(pmap.scale_s)
        assert math.isfinite(pmap.fit_r2)
        assert math.isfinite(pmap.fit_rmse)
        assert pmap.orthogonality_defect < 1e-12
        assert json.dumps(pmap.to_json(), allow_nan=False)

    # Axis-aligned rank-1 input (exact 0.0 null singular values) against full-rank target
    x_axis = np.zeros((12, 4), dtype=np.float64)
    x_axis[:, 0] = rng.normal(size=12)
    y_full = rng.normal(size=(12, 4))
    pm_axis = fit_procrustes_map(
        x_axis,
        y_full,
        whitening_alpha=alpha,
        damping_gamma=damping_gamma,
    )
    assert np.all(np.isfinite(pm_axis.matrix_m))
    assert math.isfinite(pm_axis.fit_r2)
    assert json.dumps(pm_axis.to_json(), allow_nan=False)

    # At damping_gamma=1e308, whitened map converges to the exact unwhitened limit
    if damping_gamma == 1e308:
        p_inf = fit_procrustes_map(
            x_rank1,
            y_rank1,
            whitening_alpha=alpha,
            damping_gamma=1e308,
            optimal_scale_mode="pythagorean",
        )
        p_unw = fit_procrustes_map(
            x_rank1,
            y_rank1,
            whitening_alpha=0.0,
            optimal_scale_mode="pythagorean",
        )
        assert p_inf.fit_r2 == pytest.approx(p_unw.fit_r2, abs=1e-10)
        assert np.allclose(
            apply_procrustes_map(x_rank1, p_inf),
            apply_procrustes_map(x_rank1, p_unw),
            atol=1e-10,
        )


def test_causal_interface_extreme_1e308_scale_and_overflow() -> None:
    rng = np.random.default_rng(142)
    scale = 1e308

    # 1. Independent random 1e308 matrices must NEVER falsely report roundtrip_r2 == 1.0 or NaN
    h_rand_unit = np.clip(rng.normal(scale=0.15, size=(16, 4)), -0.4, 0.4)
    z_rand_unit = np.clip(rng.normal(scale=0.15, size=(16, 4)), -0.4, 0.4)
    iface_unit = fit_causal_interface(h_rand_unit, z_rand_unit, interface_id="rand-unit")
    iface_big = fit_causal_interface(
        h_rand_unit * scale, z_rand_unit * scale, interface_id="rand-1e308"
    )
    assert math.isfinite(iface_big.roundtrip_r2)
    assert iface_big.roundtrip_r2 < 0.99
    assert iface_big.roundtrip_r2 == pytest.approx(iface_unit.roundtrip_r2, abs=1e-9)
    assert math.isfinite(iface_big.invariance_defect)
    assert math.isfinite(iface_big.intervention_sensitivity_score)
    assert json.dumps(iface_big.to_json(), allow_nan=False)

    # 2. Orthogonal 1e308 states with active readout: exact round-trip, propagation & composition
    z_orth_unit = np.clip(rng.normal(scale=0.12, size=(12, 4)), -0.3, 0.3)
    q = _rand_orth(rng, 4)
    h_orth_unit = z_orth_unit @ q.T
    iface_orth = fit_causal_interface(
        h_orth_unit * scale,
        z_orth_unit * scale,
        interface_id="orth-1e308",
        recipient_readout=lambda h: h,
    )
    assert iface_orth.roundtrip_r2 == pytest.approx(1.0, abs=1e-9)
    assert iface_orth.invariance_defect < 1e-9
    assert iface_orth.intervention_sensitivity_score == pytest.approx(1.0, abs=1e-9)
    assert json.dumps(iface_orth.to_json(), allow_nan=False)

    # Composition with modest shift at 1e308 stays finite and exact (including sign-flipped target)
    cap_small = CausalCapabilityModule("tiny_scale", 4, lambda z: z * 0.9)
    comp_ok = compose_via_causal_interface(
        iface_orth,
        h_orth_unit * scale,
        [cap_small],
        recipient_readout=lambda h: h,
        target_outputs=(h_orth_unit * 0.9) * scale,
    )
    assert comp_ok.composed_error is not None
    assert math.isfinite(comp_ok.composed_error)
    assert comp_ok.composed_error < 1e-9
    assert all(math.isfinite(d) for d in comp_ok.per_step_canonical_deltas)
    assert json.dumps(comp_ok.to_json(), allow_nan=False)

    # Opposite-sign 1e308 target exercises scaled subtraction without inf/inf = NaN
    comp_opp = compose_via_causal_interface(
        iface_orth,
        h_orth_unit * scale,
        [cap_small],
        target_states=-(h_orth_unit * 0.9) * scale,
    )
    assert comp_opp.composed_error is not None
    assert math.isfinite(comp_opp.composed_error)
    assert comp_opp.composed_error == pytest.approx(2.0, rel=1e-9)

    # 3. Genuine float64 overflow in step delta (||2*z||_F > float_info.max) -> xfer.overflow
    z_huge = np.full((16, 4), 0.5, dtype=np.float64) * scale
    h_huge = z_huge @ q.T
    cap_flip = CausalCapabilityModule("flip_sign", 4, lambda z: -z)
    with pytest.raises(XferError) as exc_ovf:
        compose_via_causal_interface(iface_orth, h_huge, [cap_flip])
    assert exc_ovf.value.code == "xfer.overflow"


def test_proper_rotation_so_d_kabsch_and_exact_4sigma_min_gap() -> None:
    """Verify SO(d)/SO(3) Kabsch-Umeyama det=+1, chiral 4*sigma_min identity, and v1 JSON compat."""
    rng = np.random.default_rng(314)

    for d in (3, 5, 6):
        x = rng.normal(size=(36, d)) + rng.normal(size=(1, d))
        q = _rand_orth(rng, d)
        # Ensure q is an improper reflection (det = -1)
        if np.linalg.det(q) > 0:
            q[:, -1] *= -1.0
        assert np.linalg.det(q) == pytest.approx(-1.0, abs=1e-12)

        y_reflected = (x - np.mean(x, axis=0)) @ q + 0.2 * rng.normal(size=(36, d)) + 2.0

        pm_o = fit_procrustes_map(
            x, y_reflected, optimal_scale_mode="unit", proper_rotation=False, damping_gamma=0.0
        )
        pm_so = fit_procrustes_map(
            x, y_reflected, optimal_scale_mode="unit", proper_rotation=True, damping_gamma=0.0
        )

        # Unconstrained O(d) picks the reflection (det = -1); SO(d) enforces det = +1
        assert pm_o.proper_rotation is False
        assert pm_o.det_r == pytest.approx(-1.0, abs=1e-12)
        assert pm_o.chiral_reflection_gap is None

        assert pm_so.proper_rotation is True
        assert pm_so.det_r == pytest.approx(1.0, abs=1e-12)
        assert np.linalg.det(pm_so.matrix_m) == pytest.approx(1.0, abs=1e-12)
        assert pm_so.orthogonality_defect < 1e-12
        assert pm_so.chiral_reflection_gap is not None
        assert pm_so.chiral_reflection_gap > 0.0

        # Exact algebraic identity to 1e-12:
        # ||X_c R_+ - Y_c||_F^2 - ||X_c R_+- - Y_c||_F^2 == 4 * sigma_min(X_c^T Y_c)
        x_c = x - np.mean(x, axis=0)
        y_c = y_reflected - np.mean(y_reflected, axis=0)
        r_plus = pm_so.matrix_m
        r_pm = pm_o.matrix_m
        fro_gap = float(np.sum((x_c @ r_plus - y_c) ** 2) - np.sum((x_c @ r_pm - y_c) ** 2))
        sigma_min = float(np.linalg.svd(x_c.T @ y_c, compute_uv=False)[-1])
        assert pm_so.chiral_reflection_gap == pytest.approx(4.0 * sigma_min, rel=1e-12, abs=1e-12)
        assert fro_gap == pytest.approx(pm_so.chiral_reflection_gap, rel=1e-12, abs=1e-12)

        # v1 JSON backwards compatibility: omit new fields when proper_rotation=False
        j_o = pm_o.to_json()
        assert "proper_rotation" not in j_o
        assert "det_r" not in j_o
        assert "chiral_reflection_gap" not in j_o
        assert json.dumps(j_o, allow_nan=False)

        j_so = pm_so.to_json()
        assert j_so["proper_rotation"] is True
        assert j_so["det_r"] == pytest.approx(1.0, abs=1e-12)
        assert j_so["chiral_reflection_gap"] == pytest.approx(fro_gap, rel=1e-12, abs=1e-12)
        assert json.dumps(j_so, allow_nan=False)
        assert canonical_dumps(j_so)

    # Proper rotation input (det(U V^T) > 0): chiral_reflection_gap == 0.0, R_+ == R_+-
    x3 = rng.normal(size=(24, 3))
    q_prop = _rand_orth(rng, 3)
    if np.linalg.det(q_prop) < 0:
        q_prop[:, -1] *= -1.0
    y3_prop = x3 @ q_prop
    pm_prop = fit_procrustes_map(x3, y3_prop, optimal_scale_mode="unit", proper_rotation=True)
    assert pm_prop.det_r == pytest.approx(1.0, abs=1e-12)
    assert pm_prop.chiral_reflection_gap == 0.0
    assert np.allclose(pm_prop.matrix_m, q_prop, atol=1e-12)

    # Non-square with proper_rotation=True raises xfer.invalid
    with pytest.raises(XferError) as exc_rect:
        fit_procrustes_map(rng.normal(size=(10, 3)), rng.normal(size=(10, 4)), proper_rotation=True)
    assert exc_rect.value.code == "xfer.invalid"

    # Extreme scale 1e200 stays JSON-safe (no inf/NaN)
    pm_big = fit_procrustes_map(
        x3 * 1e200, (x3 @ np.diag([1.0, 1.0, -1.0])) * 1e200, proper_rotation=True
    )
    assert pm_big.det_r == pytest.approx(1.0, abs=1e-12)
    assert json.dumps(pm_big.to_json(), allow_nan=False)


def test_fast_subspace_trajectory_maps_speedup_and_exact_accuracy() -> None:
    """Verify >50x speedup on (n=128, d=2048) with subspace_dim=32 and exact reconstruction."""
    rng = np.random.default_rng(2048)
    n, d, k_true = 128, 2048, 32
    u, _ = np.linalg.qr(rng.normal(size=(n, k_true)))
    v_src, _ = np.linalg.qr(rng.normal(size=(d, k_true)))
    v_tgt, _ = np.linalg.qr(rng.normal(size=(d, k_true)))
    q_k = _rand_orth(rng, k_true)
    scales = np.linspace(5.0, 1.0, k_true)
    x_big = (u * scales[None, :]) @ v_src.T + 0.5
    y_big = 2.0 * ((u * scales[None, :]) @ q_k @ v_tgt.T) - 1.0

    # Warmup tiny call
    _ = fit_trajectory_maps([x_big[:8, :16]], [y_big[:8, :16]], subspace_dim=8)

    t0 = time.perf_counter()
    traj_sub = fit_trajectory_maps(
        [x_big],
        [y_big],
        subspace_dim=32,
        subspace_oversample=8,
        subspace_seed=0,
    )
    t_sub = time.perf_counter() - t0

    t1 = time.perf_counter()
    traj_full = fit_trajectory_maps([x_big], [y_big])
    t_full = time.perf_counter() - t1

    assert traj_full.entries[0].procrustes_map.fit_r2 == pytest.approx(1.0, abs=1e-12)
    speedup = t_full / t_sub
    assert speedup > 50.0, (
        f"expected >50x speedup, got {speedup:.1f}x (sub={t_sub:.3f}s, full={t_full:.3f}s)"
    )

    pm_sub = traj_sub.entries[0].procrustes_map
    assert pm_sub.is_subspace_factored is True
    assert pm_sub.subspace_dim == 32
    assert pm_sub.source_dim == d
    assert pm_sub.target_dim == d
    assert pm_sub.matrix_m.shape == (32, 32)
    assert pm_sub.source_basis is not None
    assert pm_sub.source_basis.shape == (d, 32)
    assert pm_sub.target_basis is not None
    assert pm_sub.target_basis.shape == (d, 32)
    assert pm_sub.fit_r2 == pytest.approx(1.0, abs=1e-12)
    assert pm_sub.scale_s == pytest.approx(2.0, rel=1e-12)

    y_hat = apply_procrustes_map(x_big, pm_sub)
    rel_err = float(np.linalg.norm(y_hat - y_big) / np.linalg.norm(y_big))
    assert rel_err < 1e-12
    assert json.dumps(traj_sub.to_json(), allow_nan=False)


def test_fast_subspace_trajectory_maps_clamping_whitening_and_validation() -> None:
    rng = np.random.default_rng(2049)
    # 1. Clamping when subspace_dim >= min(n, d) -> exact thin SVD (n=12, d=32, subspace_dim=24)
    u, _ = np.linalg.qr(rng.normal(size=(12, 6)))
    v_a, _ = np.linalg.qr(rng.normal(size=(32, 6)))
    v_b, _ = np.linalg.qr(rng.normal(size=(40, 6)))
    x = u @ v_a.T
    y = (u @ _rand_orth(rng, 6)) @ v_b.T

    traj_clamp = fit_trajectory_maps([x], [y], subspace_dim=24, subspace_oversample=4)
    pm_c = traj_clamp.entries[0].procrustes_map
    assert pm_c.subspace_dim == 12  # clamped to min(24, n=12, d_src=32, d_tgt=40)
    assert pm_c.fit_r2 == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(apply_procrustes_map(x, pm_c), y, atol=1e-11)

    # 2. Subspace mode with auto-whitening on sink (non-square rejects proper_rotation=True)
    sig_sink = np.array([400.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    x_sink = (u * sig_sink[None, :]) @ v_a.T
    with pytest.raises(XferError) as exc_sub_pr:
        fit_trajectory_maps(
            [x_sink], [y], subspace_dim=6, auto_whiten_on_sink=True, proper_rotation=True
        )
    assert exc_sub_pr.value.code == "xfer.invalid"

    traj_sink_rect = fit_trajectory_maps(
        [x_sink], [y], subspace_dim=6, auto_whiten_on_sink=True, proper_rotation=False
    )
    assert traj_sink_rect.any_sink_collapse_detected is True
    assert traj_sink_rect.entries[0].auto_whitened is True
    assert json.dumps(traj_sink_rect.to_json(), allow_nan=False)

    # Full-dimension square subspace with auto-whitening on sink + proper_rotation=True
    q6 = _rand_orth(rng, 6)
    x_sink_sq = (u * sig_sink[None, :]) @ q6.T
    y_sq = u @ _rand_orth(rng, 6).T
    traj_sink = fit_trajectory_maps(
        [x_sink_sq], [y_sq], subspace_dim=6, auto_whiten_on_sink=True, proper_rotation=True
    )
    assert traj_sink.any_sink_collapse_detected is True
    assert traj_sink.entries[0].auto_whitened is True
    assert traj_sink.entries[0].procrustes_map.det_r == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.det(traj_sink.entries[0].procrustes_map.dense_matrix()) > 0.0
    assert json.dumps(traj_sink.to_json(), allow_nan=False)

    # 3. Validation errors
    with pytest.raises(XferError):
        fit_trajectory_maps([x], [y], subspace_dim=0)
    with pytest.raises(XferError):
        fit_trajectory_maps([x], [y], subspace_dim=33)  # > min(32, 40)
    with pytest.raises(XferError):
        fit_trajectory_maps([x], [y], subspace_dim=True)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fit_trajectory_maps([x], [y], subspace_dim=4, subspace_oversample=-1)


def test_cycle_consistency_accepts_procrustes_maps_directly() -> None:
    """check_n_model_cycle_consistency accepts orthogonal, whitened, subspace & mixed maps."""
    rng = np.random.default_rng(606)
    z_canon = rng.normal(size=(36, 6))
    x_a = z_canon @ _rand_orth(rng, 6)
    x_b = z_canon @ _rand_orth(rng, 6)
    x_c = z_canon @ _rand_orth(rng, 6)

    pm_a = fit_procrustes_map(x_a, z_canon, optimal_scale_mode="unit")
    pm_b = fit_procrustes_map(x_b, z_canon, optimal_scale_mode="unit")
    pm_c = fit_procrustes_map(x_c, z_canon, optimal_scale_mode="unit")

    # 1. Pure ProcrustesMap dict matches raw matrix_m dict identically
    rep_pm = check_n_model_cycle_consistency({"a": pm_a, "b": pm_b, "c": pm_c})
    rep_arr = check_n_model_cycle_consistency(
        {"a": pm_a.matrix_m, "b": pm_b.matrix_m, "c": pm_c.matrix_m}
    )
    assert rep_pm.consistent is True
    assert rep_pm.max_self_defect < 1e-12
    assert rep_pm.max_cycle_defect < 1e-12
    assert rep_pm.report_digest == rep_arr.report_digest
    assert json.dumps(rep_pm.to_json(), allow_nan=False)

    # 2. Mixed ProcrustesMap and 2D ndarray
    rep_mix = check_n_model_cycle_consistency({"a": pm_a, "b": pm_b.matrix_m, "c": pm_c})
    assert rep_mix.consistent is True
    assert rep_mix.report_digest == rep_arr.report_digest

    # 3. Whitened ProcrustesMaps satisfy exact chained triangle bound
    pm_wa = fit_procrustes_map(x_a * np.array([5.0, 1, 1, 1, 1, 1]), z_canon, whitening_alpha=0.5)
    pm_wb = fit_procrustes_map(x_b * np.array([1, 4.0, 1, 1, 1, 1]), z_canon, whitening_alpha=0.5)
    rep_w = check_n_model_cycle_consistency({"a": pm_wa, "b": pm_wb})
    assert rep_w.max_cycle_defect <= rep_w.chained_triangle_bound + 1e-12
    assert json.dumps(rep_w.to_json(), allow_nan=False)

    # 4. Subspace-factored ProcrustesMaps work cleanly
    traj_a = fit_trajectory_maps([x_a], [z_canon], subspace_dim=4, optimal_scale_mode="unit")
    traj_b = fit_trajectory_maps([x_b], [z_canon], subspace_dim=4, optimal_scale_mode="unit")
    pm_sa = traj_a.entries[0].procrustes_map
    pm_sb = traj_b.entries[0].procrustes_map
    rep_sub = check_n_model_cycle_consistency({"a": pm_sa, "b": pm_sb})
    assert rep_sub.dim == 6
    assert rep_sub.max_cycle_defect <= rep_sub.chained_triangle_bound + 1e-12
    assert json.dumps(rep_sub.to_json(), allow_nan=False)

    # 5. Non-square ProcrustesMap raises xfer.shape_mismatch
    pm_rect = fit_procrustes_map(rng.normal(size=(12, 4)), rng.normal(size=(12, 6)))
    with pytest.raises(XferError) as exc_nsq:
        check_n_model_cycle_consistency({"a": pm_rect, "b": pm_rect})
    assert exc_nsq.value.code == "xfer.shape_mismatch"


@pytest.mark.parametrize("method", ["rlda", "logistic", "ridge"])
def test_shared_canonical_probe_zero_retrain_binary_and_multiclass(
    method: str,
) -> None:
    """Fit ONE probe in shared canonical space and evaluate zero-retrain across model families."""
    rng = np.random.default_rng(909)
    d_canon = 12
    d_src = 16
    d_tgt = 20

    # Embedding frames for two distinct model families into shared canonical space
    q_src, _ = np.linalg.qr(rng.normal(size=(d_src, d_canon)))
    q_tgt, _ = np.linalg.qr(rng.normal(size=(d_tgt, d_canon)))
    shift_src = rng.normal(size=(d_src,))
    shift_tgt = rng.normal(size=(d_tgt,))

    # Unlabeled parallel calibration anchor set to fit family -> canonical Procrustes maps
    z_cal = rng.normal(size=(48, d_canon))
    h_src_cal = shift_src + z_cal @ q_src.T
    h_tgt_cal = shift_tgt + z_cal @ q_tgt.T

    pm_src = fit_procrustes_map(h_src_cal, z_cal)
    iface_tgt = fit_causal_interface(h_tgt_cal, z_cal, interface_id="family-b")

    # 1. Binary task: linearly separable in canonical space
    n_bin = 80
    y_bin = np.array([0] * (n_bin // 2) + [1] * (n_bin // 2), dtype=np.int64)
    sep_dir = np.zeros(d_canon, dtype=np.float64)
    sep_dir[0] = 2.5
    z_src_bin = rng.normal(scale=0.6, size=(n_bin, d_canon)) + np.where(
        y_bin[:, None] == 1, sep_dir[None, :], -sep_dir[None, :]
    )
    z_tgt_bin = rng.normal(scale=0.6, size=(n_bin, d_canon)) + np.where(
        y_bin[:, None] == 1, sep_dir[None, :], -sep_dir[None, :]
    )
    x_src_bin = shift_src + z_src_bin @ q_src.T
    x_tgt_bin = shift_tgt + z_tgt_bin @ q_tgt.T

    probe = fit_shared_canonical_probe(
        {"family_a": pm_src, "family_b": iface_tgt},
        x_src_bin,
        y_bin,
        source_name="family_a",
        method=method,  # type: ignore[arg-type]
    )
    assert isinstance(probe, SharedCanonicalProbe)
    assert probe.canonical_dim == d_canon
    assert probe.classes == (0, 1)
    assert probe.source_train_accuracy >= 0.95
    assert probe.source_train_auroc is not None
    assert probe.source_train_auroc >= 0.98
    assert json.dumps(probe.to_json(), allow_nan=False)

    # Zero-retrain transfer to family_b via registered map
    res = probe.evaluate_on_target("family_b", x_tgt_bin, y_bin, n_random_rotations=24, seed=42)
    assert isinstance(res, SharedProbeTransferResult)
    assert res.target_accuracy >= 0.95
    assert res.target_auroc is not None
    assert res.target_auroc >= 0.98
    assert res.random_control_auroc_mean is not None
    assert 0.3 <= res.random_control_accuracy_mean <= 0.7
    assert res.gain_over_random_control > 0.30
    assert res.auroc_gain_over_random_control is not None
    assert res.auroc_gain_over_random_control > 0.30
    assert res.beats_random_control is True
    assert json.dumps(res.to_json(), allow_nan=False)
    assert canonical_dumps(res.to_json())

    # 2. Multiclass (3 classes) using single CausalInterface + explicit target_map
    n_mc = 90
    y_mc = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
    centers = np.zeros((3, d_canon), dtype=np.float64)
    centers[0, 0] = 3.0
    centers[1, 1] = 3.0
    centers[2, 2] = 3.0
    z_src_mc = rng.normal(scale=0.5, size=(n_mc, d_canon)) + centers[y_mc]
    z_tgt_mc = rng.normal(scale=0.5, size=(n_mc, d_canon)) + centers[y_mc]
    x_src_mc = shift_src + z_src_mc @ q_src.T
    x_tgt_mc = shift_tgt + z_tgt_mc @ q_tgt.T

    iface_src = fit_causal_interface(h_src_cal, z_cal, interface_id="family-a")
    pm_tgt = fit_procrustes_map(h_tgt_cal, z_cal)
    probe_mc = fit_shared_canonical_probe(
        iface_src,
        x_src_mc,
        y_mc,
        method=method,  # type: ignore[arg-type]
    )
    assert probe_mc.classes == (0, 1, 2)
    assert probe_mc.source_train_auroc is None
    res_mc = probe_mc.evaluate_on_target(
        "family_b_direct", x_tgt_mc, y_mc, target_map=pm_tgt, n_random_rotations=16, seed=7
    )
    assert res_mc.target_accuracy >= 0.95
    assert res_mc.target_auroc is None
    assert res_mc.random_control_auroc_mean is None
    assert res_mc.gain_over_random_control > 0.45
    assert res_mc.beats_random_control is True
    assert json.dumps(res_mc.to_json(), allow_nan=False)

    # Scrambled/unaligned target map fails to beat random control cleanly
    x_tgt_scrambled = shift_tgt + rng.normal(scale=1.5, size=(n_bin, d_canon)) @ q_tgt.T
    res_unaligned = probe.evaluate_on_target(
        "family_b", x_tgt_scrambled, y_bin, n_random_rotations=16, seed=99
    )
    assert abs(res_unaligned.gain_over_random_control) < 0.25


def test_shared_canonical_probe_validation_errors() -> None:
    rng = np.random.default_rng(910)
    z = rng.normal(size=(16, 4))
    pm = fit_procrustes_map(z, z)
    y_bin = [0, 1] * 8

    with pytest.raises(XferError):
        fit_shared_canonical_probe(pm, z, y_bin, method="svm")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fit_shared_canonical_probe(pm, z, [0] * 16)  # single class
    with pytest.raises(XferError):
        fit_shared_canonical_probe({}, z, y_bin)
    with pytest.raises(XferError):
        fit_shared_canonical_probe({"a": pm, "b": pm}, z, y_bin)  # missing source_name

    probe = fit_shared_canonical_probe(pm, z, y_bin, method="rlda")
    with pytest.raises(XferError):
        probe.evaluate_on_target("missing", z, y_bin)
    with pytest.raises(XferError):
        probe.evaluate_on_target("source", z, [0, 2] * 8)  # unknown class label
    with pytest.raises(XferError):
        probe.evaluate_on_target("source", z, y_bin, n_random_rotations=0)


def test_proper_rotation_so_d_ambient_orientation_and_rejections() -> None:
    """H1 regression: ambient SO(d) orientation across whitened/rank/subspace paths & rejections."""
    rng = np.random.default_rng(2026)

    # 1. Strict xfer.invalid rejections whenever ambient SO(d) is undefined
    x_rect_a = rng.normal(size=(16, 4))
    y_rect_b = rng.normal(size=(16, 6))
    with pytest.raises(XferError) as exc_nsq:
        fit_procrustes_map(x_rect_a, y_rect_b, proper_rotation=True)
    assert exc_nsq.value.code == "xfer.invalid"

    with pytest.raises(XferError) as exc_traj_nsq:
        fit_trajectory_maps([x_rect_a], [y_rect_b], proper_rotation=True)
    assert exc_traj_nsq.value.code == "xfer.invalid"

    with pytest.raises(XferError) as exc_traj_sub_nsq:
        fit_trajectory_maps([x_rect_a], [y_rect_b], subspace_dim=4, proper_rotation=True)
    assert exc_traj_sub_nsq.value.code == "xfer.invalid"

    x_sq = rng.normal(size=(16, 5))
    y_sq = rng.normal(size=(16, 5))
    for alpha in (0.0, 0.5):
        with pytest.raises(XferError) as exc_rank:
            fit_procrustes_map(x_sq, y_sq, whitening_alpha=alpha, rank=3, proper_rotation=True)
        assert exc_rank.value.code == "xfer.invalid"

    with pytest.raises(XferError) as exc_sub_lt:
        fit_trajectory_maps([x_sq], [y_sq], subspace_dim=3, proper_rotation=True)
    assert exc_sub_lt.value.code == "xfer.invalid"

    # n < d_src with alpha > 0 or subspace_dim=d_src has rank < d_src -> det(M) == 0 -> xfer.invalid
    x_thin = rng.normal(size=(3, 5))
    y_thin = rng.normal(size=(3, 5))
    with pytest.raises(XferError) as exc_thin_w:
        fit_procrustes_map(x_thin, y_thin, whitening_alpha=0.5, proper_rotation=True)
    assert exc_thin_w.value.code == "xfer.invalid"

    with pytest.raises(XferError) as exc_thin_sub:
        fit_trajectory_maps([x_thin], [y_thin], subspace_dim=5, proper_rotation=True)
    assert exc_thin_sub.value.code == "xfer.invalid"

    # 2. 20 random trials across d=2, 3, 5 with whitening_alpha=0.5, rank=d, and subspace_dim=d
    for d in (2, 3, 5):
        for trial in range(20):
            x = rng.normal(size=(24, d)) + rng.normal(size=(1, d))
            q_so = _rand_orth(rng, d)
            if np.linalg.det(q_so) < 0.0:
                q_so[:, 0] *= -1.0
            assert np.linalg.det(q_so) == pytest.approx(1.0, abs=1e-12)

            q_refl = q_so.copy()
            q_refl[:, -1] *= -1.0
            assert np.linalg.det(q_refl) == pytest.approx(-1.0, abs=1e-12)

            y_so = (x - np.mean(x, axis=0)) @ q_so + 1.25
            y_refl = (x - np.mean(x, axis=0)) @ q_refl - 0.75

            # (a) Whitened (alpha=0.5, rank=d)
            pm_w_so = fit_procrustes_map(x, y_so, whitening_alpha=0.5, rank=d, proper_rotation=True)
            assert np.linalg.det(pm_w_so.matrix_m) > 0.0
            assert pm_w_so.det_r == pytest.approx(1.0, abs=1e-12)
            assert pm_w_so.fit_r2 == pytest.approx(1.0, abs=1e-10)
            assert pm_w_so.chiral_reflection_gap == 0.0

            pm_w_refl = fit_procrustes_map(
                x, y_refl, whitening_alpha=0.5, rank=d, proper_rotation=True
            )
            assert np.linalg.det(pm_w_refl.matrix_m) > 0.0
            assert pm_w_refl.det_r == pytest.approx(1.0, abs=1e-12)
            assert pm_w_refl.chiral_reflection_gap is not None
            assert pm_w_refl.chiral_reflection_gap > 0.0

            # (b) Unwhitened explicit rank=d
            pm_r_so = fit_procrustes_map(x, y_so, whitening_alpha=0.0, rank=d, proper_rotation=True)
            assert np.linalg.det(pm_r_so.matrix_m) > 0.0
            assert pm_r_so.fit_r2 == pytest.approx(1.0, abs=1e-10)
            assert pm_r_so.chiral_reflection_gap == 0.0

            pm_r_refl = fit_procrustes_map(
                x, y_refl, whitening_alpha=0.0, rank=d, proper_rotation=True
            )
            assert np.linalg.det(pm_r_refl.matrix_m) > 0.0
            assert pm_r_refl.chiral_reflection_gap is not None
            assert pm_r_refl.chiral_reflection_gap > 0.0

            # (c) Subspace path (subspace_dim=d) with whitening_alpha=0.5
            traj_so = fit_trajectory_maps(
                [x],
                [y_so],
                whitening_alpha=0.5,
                subspace_dim=d,
                subspace_seed=trial,
                proper_rotation=True,
                auto_whiten_on_sink=False,
            )
            pm_s_so = traj_so.entries[0].procrustes_map
            assert np.linalg.det(pm_s_so.dense_matrix()) > 0.0
            assert np.linalg.det(pm_s_so.matrix_m) > 0.0
            assert pm_s_so.fit_r2 == pytest.approx(1.0, abs=1e-10)
            assert pm_s_so.chiral_reflection_gap == 0.0

            traj_refl = fit_trajectory_maps(
                [x],
                [y_refl],
                whitening_alpha=0.5,
                subspace_dim=d,
                subspace_seed=trial,
                proper_rotation=True,
                auto_whiten_on_sink=False,
            )
            pm_s_refl = traj_refl.entries[0].procrustes_map
            assert np.linalg.det(pm_s_refl.dense_matrix()) > 0.0
            assert np.linalg.det(pm_s_refl.matrix_m) > 0.0
            assert pm_s_refl.chiral_reflection_gap is not None
            assert pm_s_refl.chiral_reflection_gap > 0.0

    # 3. Odd d with alpha > 0 and pythagorean scale: negative s_u_scaled clamped to 0.0
    # Construct mismatched spectra where mode 0 dominates unwhitened inner product negatively,
    # while modes 1, 2 dominate whitened alignment positively (forcing mode 0 flip in SO(3)).
    u_odd, _ = np.linalg.qr(rng.normal(size=(30, 3)))
    u_odd = u_odd - np.mean(u_odd, axis=0, keepdims=True)
    u_odd, _, _ = np.linalg.svd(u_odd, full_matrices=False)
    x_odd = u_odd * np.array([100.0, 2.0, 2.0])[None, :]
    y_odd = u_odd * np.array([-100.0, 2.0, 2.0])[None, :]
    pm_odd = fit_procrustes_map(
        x_odd,
        y_odd,
        whitening_alpha=0.95,
        damping_gamma=1e-4,
        optimal_scale_mode="pythagorean",
        proper_rotation=True,
    )
    assert pm_odd.scale_s >= 0.0
    assert np.linalg.det(pm_odd.matrix_m) >= 0.0

    traj_odd = fit_trajectory_maps(
        [x_odd],
        [y_odd],
        whitening_alpha=0.95,
        damping_gamma=1e-4,
        subspace_dim=3,
        optimal_scale_mode="pythagorean",
        proper_rotation=True,
        auto_whiten_on_sink=False,
    )
    pm_odd_sub = traj_odd.entries[0].procrustes_map
    assert pm_odd_sub.scale_s >= 0.0
    assert np.linalg.det(pm_odd_sub.dense_matrix()) >= 0.0


def test_whitened_chiral_reflection_gap_exact_scale_covariance() -> None:
    """H2 regression: whitened chiral_reflection_gap scales strictly as (c_x*c_y)^(1-alpha)."""
    rng = np.random.default_rng(2027)
    d = 4
    x = rng.normal(size=(28, d))
    q_refl = _rand_orth(rng, d)
    if np.linalg.det(q_refl) > 0.0:
        q_refl[:, -1] *= -1.0
    y = x @ q_refl + 0.1 * rng.normal(size=(28, d))

    for alpha in (0.25, 0.5, 0.75, 1.0):
        base_dense = fit_procrustes_map(x, y, whitening_alpha=alpha, proper_rotation=True)
        base_sub = (
            fit_trajectory_maps(
                [x],
                [y],
                whitening_alpha=alpha,
                subspace_dim=d,
                proper_rotation=True,
                auto_whiten_on_sink=False,
            )
            .entries[0]
            .procrustes_map
        )

        assert base_dense.chiral_reflection_gap is not None
        assert base_dense.chiral_reflection_gap > 0.0
        assert base_sub.chiral_reflection_gap is not None
        assert base_sub.chiral_reflection_gap == pytest.approx(
            base_dense.chiral_reflection_gap, rel=1e-12
        )

        # Symmetric scales including non-power-of-2 (1.5, 3.7) and exact power-of-2 (2.0)
        for c in (1.5, 2.0, 3.7, 1e-4, 1e4):
            expected_ratio = c ** (2.0 * (1.0 - alpha))
            pm_d = fit_procrustes_map(x * c, y * c, whitening_alpha=alpha, proper_rotation=True)
            pm_s = (
                fit_trajectory_maps(
                    [x * c],
                    [y * c],
                    whitening_alpha=alpha,
                    subspace_dim=d,
                    proper_rotation=True,
                    auto_whiten_on_sink=False,
                )
                .entries[0]
                .procrustes_map
            )
            assert pm_d.chiral_reflection_gap is not None
            assert pm_s.chiral_reflection_gap is not None
            assert pm_d.chiral_reflection_gap / base_dense.chiral_reflection_gap == pytest.approx(
                expected_ratio, rel=1e-12
            )
            assert pm_s.chiral_reflection_gap / base_sub.chiral_reflection_gap == pytest.approx(
                expected_ratio, rel=1e-12
            )

        # Asymmetric scales (c_x * X, c_y * Y) -> (c_x * c_y)^(1 - alpha)
        pm_asym = fit_procrustes_map(x * 1.5, y * 4.0, whitening_alpha=alpha, proper_rotation=True)
        assert pm_asym.chiral_reflection_gap is not None
        assert pm_asym.chiral_reflection_gap / base_dense.chiral_reflection_gap == pytest.approx(
            (1.5 * 4.0) ** (1.0 - alpha), rel=1e-12
        )


def test_fit_trajectory_maps_sink_auto_whiten_zero_damping_gamma() -> None:
    """M1 regression: sink auto-whitening with damping_gamma=0.0 substitutes default 1e-3."""
    rng = np.random.default_rng(2028)
    u, _ = np.linalg.qr(rng.normal(size=(24, 6)))
    u = u - np.mean(u, axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(u, full_matrices=False)

    sig_sink = np.array([500.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    x_sink = (u * sig_sink[None, :]) @ _rand_orth(rng, 6).T
    y_sink = (u * sig_sink[None, :]) @ _rand_orth(rng, 6).T
    x_clean = u @ _rand_orth(rng, 6).T
    y_clean = u @ _rand_orth(rng, 6).T

    # Dense path: clean layer keeps damping_gamma=0.0; sink layer gets eff_gamma=1e-3
    traj = fit_trajectory_maps(
        [x_clean, x_sink],
        [y_clean, y_sink],
        whitening_alpha=0.0,
        damping_gamma=0.0,
        auto_whiten_on_sink=True,
    )
    assert traj.entries[0].auto_whitened is False
    assert traj.entries[0].procrustes_map.damping_gamma == 0.0
    assert traj.entries[1].auto_whitened is True
    assert traj.entries[1].procrustes_map.whitening_alpha == pytest.approx(0.5)
    assert traj.entries[1].procrustes_map.damping_gamma == pytest.approx(1e-3)
    assert traj.entries[1].procrustes_map.fit_r2 == pytest.approx(1.0, abs=1e-6)
    assert json.dumps(traj.to_json(), allow_nan=False)

    # Subspace path also succeeds cleanly with damping_gamma=0.0
    traj_sub = fit_trajectory_maps(
        [x_sink],
        [y_sink],
        whitening_alpha=0.0,
        damping_gamma=0.0,
        subspace_dim=4,
        auto_whiten_on_sink=True,
    )
    assert traj_sub.entries[0].auto_whitened is True
    assert traj_sub.entries[0].procrustes_map.damping_gamma == pytest.approx(1e-3)
    assert json.dumps(traj_sub.to_json(), allow_nan=False)


def test_shared_canonical_probe_extreme_1e308_logits_zero_warnings() -> None:
    """L2 regression: ±1e308 binary logits & bias addition emit zero RuntimeWarnings."""
    from arah.xfer.procrustes import _score_canonical_probe

    z_ext = np.array([[-1e308], [-0.5e308], [0.5e308], [1e308]], dtype=np.float64)
    w_bin = np.array([[-1.0, 1.0]], dtype=np.float64)
    b_zero = np.array([0.0, 0.0], dtype=np.float64)
    y_bin = np.array([0, 0, 1, 1], dtype=np.int64)

    # Binary score difference (0.5 * logits[:, 1]) - (0.5 * logits[:, 0]) avoids ±2e308 overflow
    acc, auroc = _score_canonical_probe(z_ext, w_bin, b_zero, (0, 1), y_bin)
    assert acc == pytest.approx(1.0)
    assert auroc == pytest.approx(1.0)

    # SharedCanonicalProbe.predict_logits_canonical handles ±1e308 with zero RuntimeWarnings
    pm = fit_procrustes_map(np.array([[1.0], [2.0], [3.0]]), np.array([[1.0], [2.0], [3.0]]))
    probe = SharedCanonicalProbe(
        source_name="src",
        method="rlda",
        canonical_dim=1,
        classes=(0, 1),
        weights=w_bin,
        bias=b_zero,
        source_train_accuracy=1.0,
        source_train_auroc=1.0,
        n_source_samples=4,
        canonical_maps={"src": pm},
    )
    logits = probe.predict_logits_canonical(z_ext)
    assert np.all(np.isfinite(logits))
    assert np.array_equal(probe.predict_canonical(z_ext), y_bin)

    # Genuine logits + bias overflow (+1e308 + +1e308) raises clean xfer.overflow (zero warnings)
    b_huge = np.array([1e308, 1e308], dtype=np.float64)
    with pytest.raises(XferError) as exc_ovf:
        _score_canonical_probe(z_ext, w_bin, b_huge, (0, 1), y_bin)
    assert exc_ovf.value.code == "xfer.overflow"

    probe_ovf = SharedCanonicalProbe(
        source_name="src",
        method="rlda",
        canonical_dim=1,
        classes=(0, 1),
        weights=w_bin,
        bias=b_huge,
        source_train_accuracy=1.0,
        source_train_auroc=1.0,
        n_source_samples=4,
        canonical_maps={"src": pm},
    )
    with pytest.raises(XferError) as exc_pred_ovf:
        probe_ovf.predict_logits_canonical(z_ext)
    assert exc_pred_ovf.value.code == "xfer.overflow"


# ----------------------------------------------------------------------- Contrastive & EWC


def test_contrastive_alignment_uniformity_sphere_infonce_and_ewc() -> None:
    # 1. Exact orthonormal perfectly aligned uniform pairs
    n = 8
    eye = np.eye(n, dtype=np.float64)
    fisher = np.array([2.0, 4.0, 0.0, 6.0], dtype=np.float64)
    delta = np.array([0.5, -1.0, 3.0, 0.25], dtype=np.float64)
    expected_ewc = 0.5 * (2.0 * 0.25 + 4.0 * 1.0 + 0.0 + 6.0 * 0.0625)

    rep = audit_contrastive_alignment_uniformity(
        eye, eye, temperature=0.1, ewc_fisher_diag=fisher, param_delta=delta
    )
    assert isinstance(rep, ContrastiveAlignmentReport)
    assert rep.alignment_loss == pytest.approx(0.0, abs=1e-14)
    assert rep.mean_positive_cosine == pytest.approx(1.0, abs=1e-14)
    assert rep.sphere_identity_error < 1e-14
    # All off-diagonal orthogonal pairs have ||u_i - u_j||^2 = 2 => uniformity = -2*2 = -4.0
    assert rep.uniformity_loss == pytest.approx(-4.0, abs=1e-13)
    assert rep.log_k_cap == pytest.approx(math.log(n), rel=1e-14)
    assert rep.infonce_loss < 0.01
    assert rep.mutual_info_lower_bound == pytest.approx(rep.log_k_cap - rep.infonce_loss, rel=1e-14)
    assert rep.top1_retrieval_accuracy == pytest.approx(1.0)
    assert rep.tied_logit_collapsed is False
    assert rep.ewc_penalty == pytest.approx(expected_ewc, rel=1e-14)
    assert rep.ewc_active_param_count == 3
    assert rep.ewc_max_term == pytest.approx(0.5 * 4.0 * 1.0, rel=1e-14)
    assert json.dumps(rep.to_json(), allow_nan=False)
    assert canonical_dumps(rep.to_json())

    # 2. General noisy pairs: exact unit-sphere identity ||u - v||^2 = 2 - 2<u, v>
    rng = np.random.default_rng(801)
    a = rng.standard_normal((24, 12))
    p = a + 0.4 * rng.standard_normal((24, 12))
    rep_noisy = audit_contrastive_alignment_uniformity(a, p, temperature=0.15)
    assert rep_noisy.sphere_identity_error < 1e-14
    assert rep_noisy.alignment_loss == pytest.approx(
        2.0 - 2.0 * rep_noisy.mean_positive_cosine, abs=1e-13
    )
    assert rep_noisy.ewc_penalty is None
    assert rep_noisy.mutual_info_lower_bound > 0.0

    # 3. Representation collapse (all rows identical) hits exact ln(K) tied-logit cap!
    collapsed = np.tile(np.array([[1.0, 2.0, -1.0, 0.5]]), (n, 1))
    rep_col = audit_contrastive_alignment_uniformity(collapsed, collapsed, temperature=0.1)
    assert rep_col.uniformity_loss == pytest.approx(0.0, abs=1e-14)
    assert rep_col.infonce_loss == pytest.approx(math.log(n), abs=1e-13)
    assert rep_col.mutual_info_lower_bound == pytest.approx(0.0, abs=1e-13)
    assert rep_col.tied_logit_collapsed is True
    assert rep_col.top1_retrieval_accuracy == pytest.approx(1.0 / n, abs=1e-14)
    assert json.dumps(rep_col.to_json(), allow_nan=False)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_contrastive_alignment_extreme_scales_zeros_and_validation(scale: float) -> None:
    rng = np.random.default_rng(802)
    a = rng.standard_normal((6, 5)) * scale
    p = a + 0.1 * rng.standard_normal((6, 5)) * scale

    rep = audit_contrastive_alignment_uniformity(a, p, temperature=0.1)
    assert rep.sphere_identity_error < 1e-14
    assert rep.mutual_info_lower_bound > 0.0
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Cross-extreme EWC: F = 1e-200, Delta = 1e200 => 0.5 * F * Delta^2 = 0.5 * 1e200 (finite!)
    rep_ewc = audit_contrastive_alignment_uniformity(
        a,
        p,
        ewc_fisher_diag=np.array([1e-200, 2e-200]),
        param_delta=np.array([1e200, 1e200]),
    )
    assert rep_ewc.ewc_penalty == pytest.approx(1.5e200, rel=1e-12)
    assert json.dumps(rep_ewc.to_json(), allow_nan=False)

    # Zero matrices -> strictly finite JSON at exact ln(K) tied-logit cap
    z = np.zeros((4, 3), dtype=np.float64)
    rep_z = audit_contrastive_alignment_uniformity(z, z)
    assert rep_z.infonce_loss == pytest.approx(math.log(4.0), abs=1e-13)
    assert rep_z.mutual_info_lower_bound == 0.0
    assert rep_z.tied_logit_collapsed is True
    assert rep_z.n_zero_norm_anchors == 4
    assert json.dumps(rep_z.to_json(), allow_nan=False)

    # Minimal n_pairs = 2 case
    rep2 = audit_contrastive_alignment_uniformity(
        np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])
    )
    assert rep2.log_k_cap == pytest.approx(math.log(2.0), rel=1e-14)
    assert rep2.top1_retrieval_accuracy == pytest.approx(1.0)
    assert json.dumps(rep2.to_json(), allow_nan=False)

    # Validation & overflow errors
    with pytest.raises(XferError) as exc_ovf:
        audit_contrastive_alignment_uniformity(
            a, p, ewc_fisher_diag=np.array([1e200]), param_delta=np.array([1e200])
        )
    assert exc_ovf.value.code == "xfer.overflow"

    with pytest.raises(XferError) as exc_temp:
        audit_contrastive_alignment_uniformity(a, p, temperature=1e-308)
    assert exc_temp.value.code == "xfer.overflow"

    with pytest.raises(XferError):
        audit_contrastive_alignment_uniformity(
            a, p, ewc_fisher_diag=np.array([-1.0]), param_delta=np.array([1.0])
        )
    with pytest.raises(XferError):
        audit_contrastive_alignment_uniformity(a, p, ewc_fisher_diag=np.array([1.0]))
    with pytest.raises(XferError):
        audit_contrastive_alignment_uniformity(np.array([[True, False], [False, True]]), z[:2, :2])
    with pytest.raises(XferError):
        audit_contrastive_alignment_uniformity(np.array([[1 + 1j, 0j], [0j, 1j]]), z[:2, :2])


def test_contrastive_ewc_mixed_extreme_scales_log_space() -> None:
    """Per-element log-space EWC handles mixed 1e200 / 1e-200 terms accurately."""
    eye = np.eye(4, dtype=np.float64)

    # Opposing extreme scales: 0.5 * (1e200 * 1e-400 + 1e-200 * 1e400) == 5e199
    rep = audit_contrastive_alignment_uniformity(
        eye,
        eye,
        ewc_fisher_diag=np.array([1e200, 1e-200], dtype=np.float64),
        param_delta=np.array([1e-200, 1e200], dtype=np.float64),
    )
    assert rep.ewc_penalty == pytest.approx(5e199, rel=1e-12)
    assert rep.ewc_max_term == pytest.approx(5e199, rel=1e-12)
    assert rep.ewc_active_param_count == 2
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Multiple mixed extreme terms sum accurately in log-space
    rep_multi = audit_contrastive_alignment_uniformity(
        eye,
        eye,
        ewc_fisher_diag=np.array([1e-200, 1e200, 1e-200], dtype=np.float64),
        param_delta=np.array([1e200, 1e-200, 1e200], dtype=np.float64),
    )
    assert rep_multi.ewc_penalty == pytest.approx(1e200, rel=1e-12)
    assert rep_multi.ewc_max_term == pytest.approx(5e199, rel=1e-12)
    assert rep_multi.ewc_active_param_count == 3

    # Deep underflow clamps cleanly to 0.0 without warnings
    rep_under = audit_contrastive_alignment_uniformity(
        eye,
        eye,
        ewc_fisher_diag=np.array([1e-200], dtype=np.float64),
        param_delta=np.array([1e-200], dtype=np.float64),
    )
    assert rep_under.ewc_penalty == 0.0
    assert rep_under.ewc_max_term == 0.0
    assert rep_under.ewc_active_param_count == 1

    # Sum overflow across multiple near-max terms raises clean xfer.overflow
    with pytest.raises(XferError) as exc_ovf:
        audit_contrastive_alignment_uniformity(
            eye,
            eye,
            ewc_fisher_diag=np.array([1e308, 1e308, 1e308, 1e308], dtype=np.float64),
            param_delta=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        )
    assert exc_ovf.value.code == "xfer.overflow"


@pytest.mark.parametrize("tau", [1e-12, 1e-15, 1e-100])
def test_contrastive_infonce_no_catastrophic_cancellation_tiny_temperature(tau: float) -> None:
    """Log-sum-exp shift (mi - logits[i, i]) + log_sum avoids cancellation at tiny temperatures."""
    n = 8
    collapsed = np.tile(np.array([[1.0, 2.0, -1.0, 0.5]]), (n, 1))
    rep_col = audit_contrastive_alignment_uniformity(collapsed, collapsed, temperature=tau)
    assert rep_col.infonce_loss == pytest.approx(math.log(n), rel=1e-13, abs=1e-14)
    assert rep_col.mutual_info_lower_bound == pytest.approx(0.0, abs=1e-13)
    assert rep_col.tied_logit_collapsed is True
    assert json.dumps(rep_col.to_json(), allow_nan=False)

    # Partially tied rows: first 2 rows identical, remaining 6 mutually orthogonal
    partial = np.eye(n, dtype=np.float64)
    partial[1] = partial[0]
    rep_part = audit_contrastive_alignment_uniformity(partial, partial, temperature=tau)
    expected_loss = (2.0 * math.log(2.0)) / float(n)
    assert rep_part.infonce_loss == pytest.approx(expected_loss, rel=1e-13, abs=1e-14)
    assert rep_part.mutual_info_lower_bound == pytest.approx(math.log(n) - expected_loss, rel=1e-13)

    # Perfectly aligned distinct orthonormal rows at tiny temperature achieve exact 0 loss
    eye = np.eye(n, dtype=np.float64)
    rep_orth = audit_contrastive_alignment_uniformity(eye, eye, temperature=tau)
    assert rep_orth.infonce_loss == pytest.approx(0.0, abs=1e-14)
    assert rep_orth.mutual_info_lower_bound == pytest.approx(math.log(n), rel=1e-13)
