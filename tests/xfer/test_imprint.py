"""Tests for arah.xfer.imprint: Sequential Imprinting, Shuffled Control, Capacity Curve,
Post-Freeze Strict-Absence Protocol & Multi-Donor Joint-Null-Space Imprinting."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import XferError
from arah.xfer.imprint import (
    DonorImprintSpec,
    FreshFactSpec,
    SubspaceImprintReport,
    audit_subspace_imprint_interference,
    generate_post_freeze_facts,
    imprint_multi_donor_joint_null_space,
    imprint_trajectory_into_layers,
    preservation_plasticity_curve,
    run_shuffled_imprint_control,
    verify_strict_absence_transfer,
)


def _forward_residual_stack(
    layers: tuple[torch.Tensor, ...] | list[torch.Tensor],
    x0: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Simple 3-layer residual MLP stack: h_{l+1} = h_l + W_l @ tanh(h_l)."""
    keys: list[np.ndarray] = []
    states: list[np.ndarray] = []
    h = x0.copy()
    for w in layers:
        k_l = np.tanh(h)
        w_np = w.detach().cpu().to(torch.float64).numpy()
        h = h + w_np @ k_l
        keys.append(k_l)
        states.append(h.copy())
    return keys, states


def test_sequential_trajectory_imprint_propagates_and_preserves_background() -> None:
    rng = np.random.default_rng(1001)
    d, n_layers, n_facts, n_bg = 12, 3, 4, 4

    # Construct orthogonal background keys and edit keys in separate subspaces
    q_all, _ = np.linalg.qr(rng.normal(size=(d, n_bg + n_facts)))
    k_bg_base = q_all[:, :n_bg]
    x0_edit = q_all[:, n_bg:]

    base_layers = [
        torch.from_numpy(rng.normal(scale=0.15, size=(d, d)).astype(np.float64))
        for _ in range(n_layers)
    ]
    donor_layers = [
        w + torch.from_numpy(rng.normal(scale=0.35, size=(d, d)).astype(np.float64))
        for w in base_layers
    ]
    _, donor_targets = _forward_residual_stack(donor_layers, x0_edit)

    orig_snaps = [w.clone() for w in base_layers]
    seen_layer_calls: list[int] = []

    def layer_keys_fn(
        l_idx: int, current_layers: tuple[torch.Tensor, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        seen_layer_calls.append(l_idx)
        ks, hs = _forward_residual_stack(current_layers, x0_edit)
        return ks[l_idx], hs[l_idx]

    bg_per_layer = [k_bg_base.copy() for _ in range(n_layers)]
    res = imprint_trajectory_into_layers(
        base_layers,
        layer_keys_fn,
        donor_targets,
        bg_per_layer,
        auto_loo=False,
        lam=1.0,
        eps=1e-10,
    )

    assert seen_layer_calls == [0, 1, 2]
    # Caller input weights were NOT mutated
    for orig, snap in zip(base_layers, orig_snaps, strict=True):
        assert torch.equal(orig, snap)

    # Final recipient trajectory matches donor target closely while background drift is ~0
    _, final_states = _forward_residual_stack(res.updated_layers, x0_edit)
    final_err = float(np.linalg.norm(final_states[-1] - donor_targets[-1]))
    base_keys_init, base_states_init = _forward_residual_stack(base_layers, x0_edit)
    init_err = float(np.linalg.norm(base_states_init[-1] - donor_targets[-1]))
    assert final_err < init_err * 0.05

    for rec in res.layer_records:
        assert rec.preserve_drift_fro < 1e-11
        assert rec.protected_rank == n_bg
        assert rec.initial_null_dim == d - n_bg
        assert rec.remaining_null_dim <= rec.initial_null_dim
        assert 0.0 <= rec.capacity_consumed_fraction <= 1.0
        assert rec.weight_gap.frobenius > 0.0

    payload = res.to_json()
    assert json.dumps(payload, allow_nan=False)
    assert canonical_dumps(payload)

    # Verify auto_loo=True and mutate_in_place=True work cleanly
    mutable_layers = [w.clone() for w in base_layers]
    res_inplace = imprint_trajectory_into_layers(
        mutable_layers,
        layer_keys_fn,
        donor_targets,
        bg_per_layer,
        auto_loo=True,
        mutate_in_place=True,
    )
    for m_w, upd_w in zip(mutable_layers, res_inplace.updated_layers, strict=True):
        assert torch.allclose(m_w, upd_w, atol=1e-12)
    assert not torch.equal(mutable_layers[0], orig_snaps[0])

    # Verify max_null_drift enforcement raises xfer.null_drift_exceeded on saturated full-rank bg
    full_bg = [np.eye(d, dtype=np.float64) for _ in range(n_layers)]
    with pytest.raises(XferError) as exc_drift:
        imprint_trajectory_into_layers(
            base_layers,
            layer_keys_fn,
            donor_targets,
            full_bg,
            auto_loo=False,
            lam=1e-6,
            max_null_drift=1e-12,
        )
    assert exc_drift.value.code == "xfer.null_drift_exceeded"
    _ = base_keys_init


def test_imprint_multi_phrasing_3d_and_phrasing_groups_and_d_optimal_bg() -> None:
    rng = np.random.default_rng(1002)
    d, n_facts, n_phr = 10, 3, 2
    w0 = torch.zeros((d, d), dtype=torch.float64)

    q, _ = np.linalg.qr(rng.normal(size=(d, n_facts + 3)))
    base_k = q[:, :n_facts]
    k_bg = q[:, n_facts:]
    # Create 3-D multi-phrasing keys & donor targets
    k_3d = np.stack([base_k + 0.01 * rng.normal(size=(d, n_facts)) for _ in range(n_phr)], axis=2)
    t_3d = np.stack(
        [rng.normal(size=(d, n_facts)) for _ in range(n_phr)],
        axis=2,
    )

    def keys_3d_fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        w_np = layers[0].numpy()
        h = np.einsum("ij,jfp->ifp", w_np, k_3d)
        return k_3d, h

    res_3d = imprint_trajectory_into_layers(
        [w0],
        keys_3d_fn,
        [t_3d],
        [np.hstack([k_bg, k_bg * 0.5])],
        auto_loo=False,
        multi_phrasing_average=True,
        max_background_probes=3,
    )
    assert res_3d.layer_records[0].n_edit_keys == n_facts
    assert res_3d.layer_records[0].n_background_keys == 3

    # 2-D phrasing_groups averaging
    k_2d = k_3d.reshape(d, n_facts * n_phr)
    t_2d = t_3d.reshape(d, n_facts * n_phr)
    groups = [0, 0, 1, 1, 2, 2]

    def keys_2d_fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_2d, layers[0].numpy() @ k_2d

    res_grp = imprint_trajectory_into_layers(
        [w0],
        keys_2d_fn,
        [t_2d],
        [k_bg],
        auto_loo=False,
        multi_phrasing_average=True,
        phrasing_groups=groups,
    )
    assert res_grp.layer_records[0].n_edit_keys == n_facts


def test_shuffled_imprint_control_distinguishes_strict_absence_vs_dark_memory() -> None:
    rng = np.random.default_rng(1003)
    d, n_facts, n_bg = 20, 10, 4
    q, _ = np.linalg.qr(rng.normal(size=(d, n_facts + n_bg)))
    k_edit = q[:, :n_facts]
    k_bg = q[:, n_facts:]
    r_targets = rng.normal(size=(d, n_facts))
    w0 = torch.zeros((d, d), dtype=torch.float64)

    def keys_fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_edit, layers[0].numpy() @ k_edit

    # 1. Genuine fact-specific imprint (default residual-recovery scorer)
    ctrl = run_shuffled_imprint_control(
        [w0],
        keys_fn,
        [r_targets],
        [k_bg],
        auto_loo=False,
        eps=1e-10,
        seed=7,
    )
    assert len(ctrl.permutation) == n_facts
    assert all(p != i for i, p in enumerate(ctrl.permutation))
    assert ctrl.imprinted_recovery > 0.99
    assert ctrl.shuffled_control_recovery < 0.25
    assert ctrl.strictly_absent_recovery > 0.75
    assert ctrl.e_process_rejected is True
    assert ctrl.e_value >= 20.0
    assert json.dumps(ctrl.to_json(), allow_nan=False)

    # 2. Dark-memory evaluator: ANY nonzero perturbation unlocks the answer equally!
    def dark_memory_eval(layers: tuple[torch.Tensor, ...]) -> list[float]:
        norm = float(torch.linalg.norm(layers[0]).item())
        return [0.9 if norm > 1e-6 else 0.0 for _ in range(n_facts)]

    ctrl_dark = run_shuffled_imprint_control(
        [w0],
        keys_fn,
        [r_targets],
        [k_bg],
        eval_fn=dark_memory_eval,
        auto_loo=False,
        seed=7,
    )
    assert ctrl_dark.dark_memory_recovery == pytest.approx(0.9, abs=1e-12)
    assert ctrl_dark.strictly_absent_recovery == pytest.approx(0.0, abs=1e-12)
    assert ctrl_dark.e_process_rejected is False


def test_preservation_plasticity_curve_unsaturated_and_saturated() -> None:
    rng = np.random.default_rng(1004)
    d_in, d_out = 8, 6
    k_edit = rng.normal(size=(d_in, 3))
    r_target = rng.normal(size=(d_out, 3))
    k_unseen = rng.normal(size=(d_in, 5))

    # 1. Saturated full row rank (12 anchors in R^8 -> rank 8, remaining_null_dim = 0)
    k_anc_full = rng.normal(size=(d_in, 12))
    curve_sat = preservation_plasticity_curve(
        k_edit,
        r_target,
        k_anc_full,
        K_unseen=k_unseen,
        lam_values=(0.0, 1e-2, 1.0, 1e2, 1e4),
    )
    assert curve_sat.full_anchor_rank == d_in
    assert curve_sat.full_remaining_null_dim == 0
    assert curve_sat.null_space_saturated is True
    assert len(curve_sat.points) == 5

    # Anchor drift decreases monotonically while new_fact_error increases monotonically with lam
    drifts = [p.anchor_drift for p in curve_sat.points]
    errs = [p.new_fact_error for p in curve_sat.points]
    assert all(drifts[i] >= drifts[i + 1] - 1e-12 for i in range(len(drifts) - 1))
    assert all(errs[i] <= errs[i + 1] + 1e-12 for i in range(len(errs) - 1))
    assert all(p.unseen_input_drift is not None for p in curve_sat.points)
    assert json.dumps(curve_sat.to_json(), allow_nan=False)

    # 2. Protected-rank sweep showing transition from unsaturated -> saturated
    curve_ranks = preservation_plasticity_curve(
        k_edit,
        r_target,
        k_anc_full,
        K_unseen=k_unseen,
        lam_values=(1e3,),
        protected_ranks=(0, 4, 8),
    )
    assert [p.protected_rank for p in curve_ranks.points] == [0, 4, 8]
    assert [p.remaining_null_dim for p in curve_ranks.points] == [8, 4, 0]
    assert [p.null_space_saturated for p in curve_ranks.points] == [False, False, True]
    assert curve_ranks.points[0].new_fact_error < curve_ranks.points[2].new_fact_error


def test_post_freeze_strict_absence_protocol_all_three_verdicts_and_e2e() -> None:
    ckpt_digest = canonical_digest({"checkpoint": "recipient-frozen-v1", "weights_sha": "abc123"})
    nonce = "2026-12-01-post-freeze-nonce-99"

    facts_a = generate_post_freeze_facts(ckpt_digest, nonce, n_facts=12, key_dim=16, value_dim=16)
    facts_b = generate_post_freeze_facts(ckpt_digest, nonce, n_facts=12, key_dim=16, value_dim=16)
    facts_diff_nonce = generate_post_freeze_facts(
        ckpt_digest, "other-nonce", n_facts=12, key_dim=16, value_dim=16
    )

    assert len(facts_a) == 12
    assert [f.fact_digest for f in facts_a] == [f.fact_digest for f in facts_b]
    assert [f.fact_digest for f in facts_a] != [f.fact_digest for f in facts_diff_nonce]
    assert json.dumps(facts_a[0].to_json(), allow_nan=False)

    # End-to-end strict-absence transfer:
    # Recipient frozen at W=0 -> reveal fresh facts ONLY to donor -> imprint -> unplug donor
    k_mat = np.column_stack([f.key_vector for f in facts_a])  # (16, 12)
    v_mat = np.column_stack([f.target_vector for f in facts_a])  # (16, 12)
    w_recip = torch.zeros((16, 16), dtype=torch.float64)

    def keys_fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_mat, layers[0].numpy() @ k_mat

    ctrl = run_shuffled_imprint_control(
        [w_recip],
        keys_fn,
        [v_mat],
        [np.zeros((16, 0), dtype=np.float64)],
        auto_loo=False,
        eps=1e-10,
        seed=42,
    )

    # Score per-fact cosine alignment in [0, 1] with donor unplugged
    def cos_scores(w_t: torch.Tensor) -> list[float]:
        pred = w_t.numpy() @ k_mat
        out: list[float] = []
        for j in range(len(facts_a)):
            pn = float(np.linalg.norm(pred[:, j]))
            vn = float(np.linalg.norm(v_mat[:, j]))
            c = float(np.dot(pred[:, j], v_mat[:, j]) / (pn * vn)) if pn > 0 and vn > 0 else 0.0
            out.append(max(0.0, min(1.0, c)))
        return out

    rep_ok = verify_strict_absence_transfer(
        ckpt_digest,
        nonce,
        facts_a,
        pre_imprint_scores=cos_scores(w_recip),
        donor_scores=[1.0] * 12,
        imprinted_scores=cos_scores(ctrl.true_imprint.updated_layers[0]),
        shuffled_control_scores=cos_scores(ctrl.shuffled_imprint.updated_layers[0]),
        donor_unplugged=True,
        require_eprocess=True,
    )
    assert rep_ok.classification == "imprinted_strictly_absent"
    assert rep_ok.e_process_rejected is True
    assert rep_ok.strictly_absent_recovery > 0.7
    assert json.dumps(rep_ok.to_json(), allow_nan=False)

    # Dark-memory verdict
    rep_dark = verify_strict_absence_transfer(
        ckpt_digest,
        nonce,
        facts_a,
        pre_imprint_scores=[0.0] * 12,
        donor_scores=[1.0] * 12,
        imprinted_scores=[0.8] * 12,
        shuffled_control_scores=[0.75] * 12,
    )
    assert rep_dark.classification == "dark_memory_elicited"

    # Transfer-failed verdict
    rep_fail = verify_strict_absence_transfer(
        ckpt_digest,
        nonce,
        facts_a,
        pre_imprint_scores=[0.0] * 12,
        donor_scores=[1.0] * 12,
        imprinted_scores=[0.1] * 12,
        shuffled_control_scores=[0.05] * 12,
    )
    assert rep_fail.classification == "transfer_failed"

    # Protocol violations rejected cleanly
    with pytest.raises(XferError) as exc_unplug:
        verify_strict_absence_transfer(
            ckpt_digest,
            nonce,
            facts_a,
            pre_imprint_scores=[0.0] * 12,
            donor_scores=[1.0] * 12,
            imprinted_scores=[1.0] * 12,
            shuffled_control_scores=[0.0] * 12,
            donor_unplugged=False,
        )
    assert exc_unplug.value.code == "xfer.protocol_violation"

    with pytest.raises(XferError) as exc_mismatch:
        verify_strict_absence_transfer(
            ckpt_digest,
            "wrong-nonce",
            facts_a,
            pre_imprint_scores=[0.0] * 12,
            donor_scores=[1.0] * 12,
            imprinted_scores=[1.0] * 12,
            shuffled_control_scores=[0.0] * 12,
        )
    assert exc_mismatch.value.code == "xfer.protocol_violation"


def test_multi_donor_joint_null_space_compatible_and_conflicting() -> None:
    rng = np.random.default_rng(1005)
    d_in, d_out = 16, 8
    q, _ = np.linalg.qr(rng.normal(size=(d_in, 13)))
    k_bg = q[:, 0:4]
    k_d1 = q[:, 4:7]
    k_d2 = q[:, 7:10]
    k_d3 = q[:, 10:13]

    r_d1 = rng.normal(size=(d_out, 3))
    r_d2 = rng.normal(size=(d_out, 3))
    r_d3 = rng.normal(size=(d_out, 3))
    base_w = torch.from_numpy(rng.normal(scale=0.1, size=(d_out, d_in)).astype(np.float64))
    base_snap = base_w.clone()

    # 1. Three compatible donors on orthogonal subspaces -> growing joint null space
    res = imprint_multi_donor_joint_null_space(
        base_w,
        [
            DonorImprintSpec("donor_1", k_d1, r_d1),
            ("donor_2", k_d2, r_d2),
            ("donor_3", k_d3, r_d3),
        ],
        k_bg,
        conflict_threshold=0.1,
        eps=1e-10,
    )
    assert torch.equal(base_w, base_snap)  # never mutated
    assert res.conflict_detected is False
    assert res.conflict_floor == 0.0
    assert res.recommendation == "imprinted_in_joint_null_space"
    assert [s.remaining_null_dim for s in res.step_records] == [9, 6, 3]
    assert res.final_remaining_null_dim == 3
    assert res.background_drift_fro < 1e-11
    assert res.max_earlier_donor_forgetting_fro < 1e-11
    assert res.weight_gap.frobenius > 0.0

    # Verify all 3 donors are simultaneously recalled with zero interference
    dw = res.delta_w.numpy()
    assert float(np.linalg.norm(dw @ k_d1 - r_d1)) < 1e-8
    assert float(np.linalg.norm(dw @ k_d2 - r_d2)) < 1e-8
    assert float(np.linalg.norm(dw @ k_d3 - r_d3)) < 1e-8
    assert float(np.linalg.norm(dw @ k_bg)) < 1e-11
    assert json.dumps(res.to_json(), allow_nan=False)

    # 2. Conflicting donors (same keys, opposite targets) -> Bayes conflict detected!
    res_conflict = imprint_multi_donor_joint_null_space(
        base_w,
        [
            ("donor_pos", k_d1, r_d1),
            ("donor_neg", k_d1, -r_d1),
        ],
        k_bg,
        conflict_threshold=0.1,
        eps=1e-10,
    )
    assert res_conflict.conflict_detected is True
    assert res_conflict.conflict_floor > 0.1
    assert res_conflict.recommendation == "route_via_moe_or_branch"
    assert torch.equal(res_conflict.updated_weight, base_w)
    assert float(torch.linalg.norm(res_conflict.delta_w).item()) == 0.0
    assert json.dumps(res_conflict.to_json(), allow_nan=False)

    # Identical compatible donors on same keys -> zero Bayes conflict
    res_same = imprint_multi_donor_joint_null_space(
        base_w,
        [("d_a", k_d1, r_d1), ("d_b", k_d1, r_d1)],
        k_bg,
        conflict_threshold=1e-9,
        eps=1e-10,
    )
    assert res_same.conflict_detected is False
    assert res_same.conflict_floor < 1e-12
    assert float(np.linalg.norm(res_same.delta_w.numpy() @ k_d1 - r_d1)) < 1e-8

    # Explicit shared_probe_keys conflict detection
    res_probe_conf = imprint_multi_donor_joint_null_space(
        base_w,
        [("donor_pos", k_d1, r_d1), ("donor_neg", k_d1, -r_d1)],
        k_bg,
        shared_probe_keys=k_d1,
        conflict_threshold=0.1,
    )
    assert res_probe_conf.conflict_detected is True
    assert res_probe_conf.recommendation == "route_via_moe_or_branch"


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_imprint_extreme_scales_zero_warnings(scale: float) -> None:
    rng = np.random.default_rng(1006)
    d = 6
    q, _ = np.linalg.qr(rng.normal(size=(d, 4)))
    k_e = q[:, :2] * scale
    k_bg = q[:, 2:4] * scale
    r_t = rng.normal(size=(d, 2)) * scale
    w0 = np.zeros((d, d), dtype=np.float64)

    res = imprint_multi_donor_joint_null_space(
        w0,
        [("donor_a", k_e, r_t)],
        k_bg,
        eps=1e-8,
    )
    assert torch.isfinite(res.updated_weight).all()
    assert json.dumps(res.to_json(), allow_nan=False)


def test_imprint_strict_validation_surrogates_bools_and_nonfinite() -> None:
    valid_hex = "a" * 64
    with pytest.raises(XferError):
        generate_post_freeze_facts("bad\ud800digest", "nonce")
    with pytest.raises(XferError):
        generate_post_freeze_facts(valid_hex, "bad\ud800nonce")
    with pytest.raises(XferError):
        generate_post_freeze_facts(valid_hex, "nonce", n_facts=True)  # type: ignore[arg-type]
    with pytest.raises(XferError) as exc_hex1:
        generate_post_freeze_facts("not-a-64-hex-digest", "nonce")
    assert exc_hex1.value.code == "xfer.invalid"
    with pytest.raises(XferError) as exc_hex2:
        generate_post_freeze_facts("A" * 64, "nonce")
    assert exc_hex2.value.code == "xfer.invalid"
    with pytest.raises(XferError) as exc_hex3:
        FreshFactSpec(
            fact_id="f1",
            entity_key="e1",
            relation="r1",
            target_value="v1",
            key_vector=np.ones(2, dtype=np.float64),
            target_vector=np.ones(2, dtype=np.float64),
            recipient_checkpoint_digest="not-a-64-hex-digest",
            post_freeze_nonce="n1",
            fact_digest=valid_hex,
        )
    assert exc_hex3.value.code == "xfer.invalid"
    valid_facts = generate_post_freeze_facts(valid_hex, "nonce", n_facts=2, key_dim=4, value_dim=4)
    with pytest.raises(XferError) as exc_hex4:
        verify_strict_absence_transfer(
            "not-a-64-hex-digest",
            "nonce",
            valid_facts,
            pre_imprint_scores=[0.0, 0.0],
            donor_scores=[1.0, 1.0],
            imprinted_scores=[1.0, 1.0],
            shuffled_control_scores=[0.0, 0.0],
        )
    assert exc_hex4.value.code == "xfer.invalid"
    with pytest.raises(XferError):
        preservation_plasticity_curve(
            np.array([[1.0, float("nan")]]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0]]),
        )
    with pytest.raises(XferError):
        imprint_multi_donor_joint_null_space(
            np.eye(3),
            [("bad\ud800", np.ones((3, 1)), np.ones((3, 1)))],
            np.zeros((3, 0)),
        )


def test_multi_donor_conflict_dout_overflow_raises_xfer_overflow() -> None:
    d_in, d_out = 4, 8
    k_shared = np.eye(d_in, 1, dtype=np.float64)
    k_bg = np.zeros((d_in, 0), dtype=np.float64)
    r_big = np.full((d_out, 1), 1e154, dtype=np.float64)
    base_w = np.zeros((d_out, d_in), dtype=np.float64)

    # Automatic subspace-intersection conflict path at d_out=8, 1e154
    with pytest.raises(XferError) as exc_auto:
        imprint_multi_donor_joint_null_space(
            base_w,
            [("pos", k_shared, r_big), ("neg", k_shared, -r_big)],
            k_bg,
            eps=1e-8,
        )
    assert exc_auto.value.code == "xfer.overflow"

    # Explicit shared_probe_keys conflict path at d_out=8, 1e154
    with pytest.raises(XferError) as exc_probe:
        imprint_multi_donor_joint_null_space(
            base_w,
            [("pos", k_shared, r_big), ("neg", k_shared, -r_big)],
            k_bg,
            shared_probe_keys=k_shared,
            eps=1e-8,
        )
    assert exc_probe.value.code == "xfer.overflow"


def test_multi_donor_compatible_gaussian_donors_and_conflict_symmetry() -> None:
    rng = np.random.default_rng(1007)
    d_in, d_out = 16, 8
    k_bg = rng.normal(size=(d_in, 4))
    k_a = rng.normal(size=(d_in, 3))
    k_b = rng.normal(size=(d_in, 3))
    r_a = rng.normal(size=(d_out, 3))
    r_b = rng.normal(size=(d_out, 3))
    base_w = torch.zeros((d_out, d_in), dtype=torch.float64)

    # (a) Two compatible random Gaussian donors in R^16 (3 keys each + 4 bg keys):
    # subspaces are linearly independent (non-orthogonal, empty intersection) -> no conflict!
    res = imprint_multi_donor_joint_null_space(
        base_w,
        [("gauss_a", k_a, r_a), ("gauss_b", k_b, r_b)],
        k_bg,
        conflict_threshold=0.1,
        eps=1e-10,
    )
    assert res.conflict_detected is False
    assert res.conflict_floor == 0.0
    assert res.recommendation == "imprinted_in_joint_null_space"
    assert res.background_drift_fro < 1e-10
    assert res.max_earlier_donor_forgetting_fro < 1e-10
    dw = res.delta_w.numpy()
    assert float(np.linalg.norm(dw @ k_a - r_a)) < 1e-7
    assert float(np.linalg.norm(dw @ k_b - r_b)) < 1e-7

    # (b) Swapping donor order yields identical conflict_floor on overlapping conflicting donors
    q, _ = np.linalg.qr(rng.normal(size=(d_in, 9)))
    k_bg_ov = q[:, :4]
    k_shared_dir = q[:, 4:5]
    # Donor 1 and Donor 2 share k_shared_dir plus distinct private directions
    k_1 = np.hstack([k_shared_dir, q[:, 5:7]])
    k_2 = np.hstack([k_shared_dir, q[:, 7:9]])
    r_1 = rng.normal(size=(d_out, 3))
    r_2 = rng.normal(size=(d_out, 3))
    r_2[:, 0] = -r_1[:, 0]

    res_ab = imprint_multi_donor_joint_null_space(
        base_w,
        [("d1", k_1, r_1), ("d2", k_2, r_2)],
        k_bg_ov,
        donor_weights=[0.3, 0.7],
        conflict_threshold=1e-6,
        eps=1e-10,
    )
    res_ba = imprint_multi_donor_joint_null_space(
        base_w,
        [("d2", k_2, r_2), ("d1", k_1, r_1)],
        k_bg_ov,
        donor_weights=[0.7, 0.3],
        conflict_threshold=1e-6,
        eps=1e-10,
    )
    assert res_ab.conflict_detected is True
    assert res_ba.conflict_detected is True
    assert res_ab.conflict_floor == pytest.approx(res_ba.conflict_floor, rel=1e-12, abs=1e-12)


def test_sequential_imprint_edit_rank_consumed_roundoff_and_full_rank_bg() -> None:
    rng = np.random.default_rng(1008)
    d = 12
    rank_bg = 4
    k_bg = rng.normal(size=(d, rank_bg))
    # (a) K_edit = K_bg @ A is 100% inside col(K_bg) -> edit_rank_consumed == 0
    a_mix = rng.normal(size=(rank_bg, 3))
    k_edit_in_bg = k_bg @ a_mix
    r_tgt = rng.normal(size=(d, 3))
    w0 = torch.zeros((d, d), dtype=torch.float64)

    def fn_in_bg(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_edit_in_bg, layers[0].numpy() @ k_edit_in_bg

    res_in_bg = imprint_trajectory_into_layers(
        [w0],
        fn_in_bg,
        [r_tgt],
        [k_bg],
        auto_loo=False,
        lam=1.0,
        eps=1e-8,
    )
    rec_in = res_in_bg.layer_records[0]
    assert rec_in.protected_rank == rank_bg
    assert rec_in.edit_rank_consumed == 0
    assert rec_in.remaining_null_dim == d - rank_bg

    # (b) Full-rank K_bg -> edit_rank_consumed == 0 and remaining_null_dim == 0
    k_bg_full = rng.normal(size=(d, d + 2))
    k_edit_any = rng.normal(size=(d, 3))

    def fn_full(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_edit_any, layers[0].numpy() @ k_edit_any

    res_full = imprint_trajectory_into_layers(
        [w0],
        fn_full,
        [r_tgt],
        [k_bg_full],
        auto_loo=False,
        lam=1.0,
        eps=1e-8,
    )
    rec_full = res_full.layer_records[0]
    assert rec_full.protected_rank == d
    assert rec_full.edit_rank_consumed == 0
    assert rec_full.remaining_null_dim == 0


def test_imprint_total_norms_no_underflow_at_1e_200() -> None:
    rng = np.random.default_rng(1009)
    d = 6
    scale = 1e-200
    k_bg_full = np.eye(d, dtype=np.float64)
    k_edit = np.eye(d, 2, dtype=np.float64)
    r_tgt = rng.normal(size=(d, 2)) * scale
    w0 = torch.zeros((d, d), dtype=torch.float64)

    def fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_edit, layers[_idx].numpy() @ k_edit

    res = imprint_trajectory_into_layers(
        [w0, w0.clone()],
        fn,
        [r_tgt, r_tgt.copy()],
        [k_bg_full, k_bg_full.copy()],
        auto_loo=False,
        lam=1.0,
        eps=1e-8,
    )
    per_edit = [r.edit_residual_fro for r in res.layer_records]
    per_pres = [r.preserve_drift_fro for r in res.layer_records]
    assert all(v > 0.0 for v in per_edit)
    assert all(v > 0.0 for v in per_pres)
    assert res.total_edit_residual_fro > 0.0
    assert res.total_preserve_drift_fro > 0.0
    assert res.total_edit_residual_fro == pytest.approx(math.hypot(*per_edit), rel=1e-12)
    assert res.total_preserve_drift_fro == pytest.approx(math.hypot(*per_pres), rel=1e-12)


def test_imprint_seed_nonneg_and_eval_fn_return_validation() -> None:
    d = 6
    k_edit = np.eye(d, 3, dtype=np.float64)
    k_bg = np.eye(d, dtype=np.float64)[:, 3:5]
    r_tgt = np.ones((d, 3), dtype=np.float64)
    w0 = torch.zeros((d, d), dtype=torch.float64)

    def fn(_idx: int, layers: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray]:
        return k_edit, layers[0].numpy() @ k_edit

    with pytest.raises(XferError) as exc_seed:
        imprint_trajectory_into_layers([w0], fn, [r_tgt], [k_bg], seed=-1)
    assert exc_seed.value.code == "xfer.invalid"

    bad_returns: list[object] = [
        None,
        42,
        "0.5",
        b"0.5",
        {"a": 0.5},
        np.ones((2, 2), dtype=np.float64),
        torch.tensor(0.5, dtype=torch.float64),
        np.array([True, False, True]),
    ]
    for bad_ret in bad_returns:
        with pytest.raises(XferError):
            run_shuffled_imprint_control(
                [w0],
                fn,
                [r_tgt],
                [k_bg],
                eval_fn=lambda _layers, _r=bad_ret: _r,  # type: ignore[arg-type, return-value]
                auto_loo=False,
                seed=0,
            )


# ----------------------------------------------------------------------- Subspace Interference


def test_subspace_imprint_interference_all_five_exact_theorems() -> None:
    rng = np.random.default_rng(1201)
    d = 10

    # 1. Rank-1 exact identities: projector distance 2*(1 - <u,v>^2), Gram-Schmidt norm
    #    conservation, exact opposing-target simultaneous norm 2/(1 - c), Pythagorean excess.
    for theta in (0.5 * math.pi, math.pi / 3.0, 0.1, 1e-5):
        u = np.zeros(d, dtype=np.float64)
        v = np.zeros(d, dtype=np.float64)
        u[0] = 1.0
        v[0] = math.cos(theta)
        v[1] = math.sin(theta)
        c = math.cos(theta)
        delta = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        rep = audit_subspace_imprint_interference(u, v, target_delta_u=delta, target_delta_v=-delta)
        assert isinstance(rep, SubspaceImprintReport)
        assert rep.rank_u == 1
        assert rep.rank_v == 1
        assert rep.principal_angles[0] == pytest.approx(theta, rel=1e-12, abs=1e-15)
        assert rep.max_principal_cosine == pytest.approx(c, rel=1e-12, abs=1e-15)

        # Theorem 2: ||u u^T - v v^T||_F^2 = 2 * (1 - <u, v>^2) = 2 * sin^2(theta)
        proj_diff = np.outer(u, u) - np.outer(v, v)
        direct_proj_sq = float(np.sum(proj_diff * proj_diff))
        assert rep.projector_frobenius_sq == pytest.approx(2.0 * (math.sin(theta) ** 2), rel=1e-12)
        assert rep.projector_frobenius_sq == pytest.approx(direct_proj_sq, abs=1e-13)

        # Theorem 3: Gram-Schmidt orthogonal residual & exact norm conservation
        assert rep.orthogonal_residual.shape == (d, 1)
        assert abs(float(np.dot(u, rep.orthogonal_residual[:, 0]))) < 1e-14
        assert rep.orthogonal_residual_fro == pytest.approx(math.sin(theta), rel=1e-12)
        assert rep.parallel_projection_fro == pytest.approx(c, rel=1e-12)
        assert rep.norm_conservation_error < 1e-14

        # Theorem 4 & 5: Opposing unit targets achieve exact ||DeltaW_uv||_F^2 = 2 / (1 - c)
        expected_blowup = 2.0 / (2.0 * (math.sin(0.5 * theta) ** 2))
        assert rep.collinear_blowup_factor is not None
        assert rep.collinear_blowup_factor == pytest.approx(expected_blowup, rel=1e-11)
        assert rep.simultaneous_edit_norm is not None
        assert rep.simultaneous_edit_norm**2 == pytest.approx(expected_blowup, rel=1e-9)
        assert rep.donor_u_edit_norm == pytest.approx(1.0, rel=1e-12)
        assert rep.donor_v_edit_norm == pytest.approx(1.0, rel=1e-12)
        assert rep.orthogonal_baseline_norm == pytest.approx(math.sqrt(2.0), rel=1e-12)
        assert rep.sequential_orthogonal_step_norm is not None
        # Exact sequential identity: ||DeltaW_uv||_F^2 = ||DeltaW_u||_F^2 + ||DeltaW_{v|u}||_F^2
        assert rep.simultaneous_edit_norm**2 == pytest.approx(
            rep.donor_u_edit_norm**2 + rep.sequential_orthogonal_step_norm**2, rel=1e-9
        )
        assert rep.pythagorean_excess_sq is not None
        assert rep.pythagorean_excess_sq == pytest.approx(expected_blowup - 2.0, rel=1e-9)
        assert rep.targets_inconsistent is False
        assert json.dumps(rep.to_json(), allow_nan=False)

    # 2. Multi-dimensional subspaces with known principal angles & unequal ranks
    q_full, _ = np.linalg.qr(rng.standard_normal((d, d)))
    true_angles = [0.2, 0.7, 1.3]
    u_cols = q_full[:, :3]
    v_cols = np.column_stack(
        [
            math.cos(a) * q_full[:, i] + math.sin(a) * q_full[:, 3 + i]
            for i, a in enumerate(true_angles)
        ]
    )
    rep_multi = audit_subspace_imprint_interference(u_cols, v_cols)
    assert np.allclose(rep_multi.principal_angles, true_angles, atol=1e-12)
    p_u = u_cols @ u_cols.T
    p_v = v_cols @ v_cols.T
    assert rep_multi.projector_frobenius_sq == pytest.approx(
        float(np.sum((p_u - p_v) ** 2)), rel=1e-12
    )
    assert float(np.linalg.norm(u_cols.T @ rep_multi.orthogonal_residual)) < 1e-14
    assert rep_multi.norm_conservation_error < 1e-14

    # Unequal ranks: |r_u - r_v| + 2 * sum sin^2(theta_i) matches ||P_U - P_V||_F^2
    v_wider = np.column_stack([v_cols, q_full[:, 6:8]])
    rep_uneq = audit_subspace_imprint_interference(u_cols, v_wider)
    p_vw = v_wider @ v_wider.T
    assert rep_uneq.projector_frobenius_sq == pytest.approx(
        float(np.sum((p_u - p_vw) ** 2)), rel=1e-12
    )

    # 3. Exact collinear c = 1.0: collinear_blowup_factor is None (NEVER inf in JSON!)
    u_col = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    d_pos = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    rep_col_opp = audit_subspace_imprint_interference(
        u_col, u_col, target_delta_u=d_pos, target_delta_v=-d_pos
    )
    assert rep_col_opp.collinear_singular is True
    assert rep_col_opp.collinear_blowup_factor is None
    assert rep_col_opp.opposing_constraint_risk is True
    assert rep_col_opp.targets_inconsistent is True
    assert rep_col_opp.simultaneous_residual_fro is not None
    assert rep_col_opp.simultaneous_residual_fro > 0.0
    assert json.dumps(rep_col_opp.to_json(), allow_nan=False)

    # Compatible targets on collinear keys have zero residual
    rep_col_same = audit_subspace_imprint_interference(
        u_col, u_col, target_delta_u=d_pos, target_delta_v=d_pos
    )
    assert rep_col_same.collinear_blowup_factor is None
    assert rep_col_same.targets_inconsistent is False
    assert rep_col_same.simultaneous_residual_fro == pytest.approx(0.0, abs=1e-13)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_subspace_imprint_interference_extreme_scales_and_edge_cases(scale: float) -> None:
    u = np.array([1.0, 0.0, 0.0, 0.0]) * scale
    v = np.array([0.6, 0.8, 0.0, 0.0]) * scale
    du = np.array([1.0, -1.0]) * scale
    dv = np.array([-1.0, 1.0]) * scale
    rep = audit_subspace_imprint_interference(u, v, target_delta_u=du, target_delta_v=dv)
    assert rep.max_principal_cosine == pytest.approx(0.6, rel=1e-12)
    assert rep.collinear_blowup_factor == pytest.approx(2.0 / 0.4, rel=1e-12)
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Zero matrices -> strictly finite JSON
    z = np.zeros((4, 2), dtype=np.float64)
    rep_z = audit_subspace_imprint_interference(z, z)
    assert rep_z.rank_u == 0
    assert rep_z.rank_v == 0
    assert rep_z.projector_frobenius_sq == 0.0
    assert json.dumps(rep_z.to_json(), allow_nan=False)

    # Unit keys with 1e200 targets: linear norms finite, squared pythagorean_excess_sq safely None
    rep_sq_ovf = audit_subspace_imprint_interference(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.6, 0.8, 0.0, 0.0]),
        target_delta_u=np.array([1e200, 0.0]),
        target_delta_v=np.array([-1e200, 0.0]),
    )
    assert rep_sq_ovf.simultaneous_edit_norm is not None
    assert math.isfinite(rep_sq_ovf.simultaneous_edit_norm)
    assert rep_sq_ovf.pythagorean_excess_sq is None
    assert json.dumps(rep_sq_ovf.to_json(), allow_nan=False)

    # Validation errors
    with pytest.raises(XferError):
        audit_subspace_imprint_interference(u, v, target_delta_u=du)
    with pytest.raises(XferError):
        audit_subspace_imprint_interference(np.array([True, False]), np.array([1.0, 0.0]))
    with pytest.raises(XferError):
        audit_subspace_imprint_interference(np.array([1 + 1j, 0j]), np.array([1.0, 0.0]))


def test_subspace_imprint_interference_collinear_dust_and_partial_overlap() -> None:
    """CGS2 rounding dust in span(U) is zeroed so sequential_orthogonal_step_norm is exact 0.0
    on collinear donors and 1.0 on partial-overlap [q0, q1] vs [q0, 1e-8 * q2]."""
    # 1. Non-axis collinear donor with opposing & compatible targets -> strictly 0.0
    u_col = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    d_pos = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    for dv in (-d_pos, d_pos):
        rep_col = audit_subspace_imprint_interference(
            u_col, u_col, target_delta_u=d_pos, target_delta_v=dv
        )
        assert rep_col.sequential_orthogonal_step_norm == 0.0
        assert json.dumps(rep_col.to_json(), allow_nan=False)

    # 2. Multi-column exact collinear subspaces from random QR basis -> strictly 0.0
    rng = np.random.default_rng(1202)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    u_sub = np.column_stack([q[:, 0], q[:, 1]])
    v_sub = np.column_stack([q[:, 0] + 2.0 * q[:, 1], 3.0 * q[:, 0] - q[:, 1]])
    e_out = np.eye(4, dtype=np.float64)
    rep_sub = audit_subspace_imprint_interference(
        u_sub,
        v_sub,
        target_delta_u=e_out[:, :2],
        target_delta_v=-e_out[:, :2],
    )
    assert rep_sub.sequential_orthogonal_step_norm == 0.0
    assert rep_sub.targets_inconsistent is True

    # 3. Partial overlap repro: [q0, q1] vs [q0, 1e-8 * q2]
    k_u = np.column_stack([q[:, 0], q[:, 1]])
    k_v = np.column_stack([q[:, 0], 1e-8 * q[:, 2]])
    d_u = np.column_stack([e_out[:, 0], e_out[:, 1]])

    # Opposing on shared q0, unit-norm edit on orthogonal 1e-8 * q2
    d_v_opp = np.column_stack([-e_out[:, 0], 1e-8 * e_out[:, 2]])
    rep_part_opp = audit_subspace_imprint_interference(
        k_u, k_v, target_delta_u=d_u, target_delta_v=d_v_opp
    )
    assert rep_part_opp.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-11)
    assert rep_part_opp.targets_inconsistent is True
    assert json.dumps(rep_part_opp.to_json(), allow_nan=False)

    # Consistent on shared q0 -> sequential_orthogonal_step_norm == 1.0, simultaneous == sqrt(3)
    d_v_ok = np.column_stack([e_out[:, 0], 1e-8 * e_out[:, 2]])
    rep_part_ok = audit_subspace_imprint_interference(
        k_u, k_v, target_delta_u=d_u, target_delta_v=d_v_ok
    )
    assert rep_part_ok.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-11)
    assert rep_part_ok.simultaneous_edit_norm == pytest.approx(math.sqrt(3.0), rel=1e-11)
    assert rep_part_ok.targets_inconsistent is False

    # 4. Linear-combination overlap: [q0] vs [q0 + 1e-8 * q2, q0 - 1e-8 * q2]
    k_v_comb = np.column_stack([q[:, 0] + 1e-8 * q[:, 2], q[:, 0] - 1e-8 * q[:, 2]])
    d_v_comb_opp = np.column_stack(
        [-e_out[:, 0] + 1e-8 * e_out[:, 2], -e_out[:, 0] - 1e-8 * e_out[:, 2]]
    )
    rep_comb_opp = audit_subspace_imprint_interference(
        q[:, 0], k_v_comb, target_delta_u=e_out[:, 0], target_delta_v=d_v_comb_opp
    )
    # Dust singular value (~1e-16) is dropped by min_singular_tol (returns ~1.0, NEVER ~1e16)
    assert rep_comb_opp.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-2)
    assert json.dumps(rep_comb_opp.to_json(), allow_nan=False)

    d_v_comb_ok = np.column_stack(
        [e_out[:, 0] + 1e-8 * e_out[:, 2], e_out[:, 0] - 1e-8 * e_out[:, 2]]
    )
    rep_comb_ok = audit_subspace_imprint_interference(
        q[:, 0], k_v_comb, target_delta_u=e_out[:, 0], target_delta_v=d_v_comb_ok
    )
    assert rep_comb_ok.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-7)
    assert json.dumps(rep_comb_ok.to_json(), allow_nan=False)


@pytest.mark.parametrize(("scale_u", "scale_v"), [(1e-10, 1e10), (1e-100, 1e100), (1e-200, 1e200)])
def test_subspace_imprint_interference_mismatched_donor_scales_equilibration(
    scale_u: float, scale_v: float
) -> None:
    """Column equilibration preserves orthogonal donors across extreme scale gaps."""
    rng = np.random.default_rng(1203)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    f, _ = np.linalg.qr(rng.standard_normal((6, 6)))

    k_u = scale_u * q[:, 0]
    k_v = scale_v * q[:, 1]
    d_u = scale_u * f[:, 0]
    d_v = scale_v * f[:, 1]

    rep = audit_subspace_imprint_interference(k_u, k_v, target_delta_u=d_u, target_delta_v=d_v)
    assert rep.donor_u_edit_norm == pytest.approx(1.0, rel=1e-12)
    assert rep.donor_v_edit_norm == pytest.approx(1.0, rel=1e-12)
    assert rep.orthogonal_baseline_norm == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert rep.simultaneous_edit_norm == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert rep.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-12)
    assert rep.pythagorean_excess_sq == pytest.approx(0.0, abs=1e-12)
    assert rep.simultaneous_residual_fro == pytest.approx(0.0, abs=1e-12)
    assert rep.targets_inconsistent is False
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Collinear opposing donors across mismatched scales still detect inconsistency cleanly
    if scale_v <= 1e100:
        rep_opp = audit_subspace_imprint_interference(
            scale_u * q[:, 0],
            scale_v * q[:, 0],
            target_delta_u=scale_u * f[:, 0],
            target_delta_v=-scale_v * f[:, 0],
        )
        assert rep_opp.targets_inconsistent is True
        assert rep_opp.opposing_constraint_risk is True
        assert rep_opp.sequential_orthogonal_step_norm == 0.0
        assert json.dumps(rep_opp.to_json(), allow_nan=False)


def test_subspace_imprint_interference_inter_column_scale_gaps_and_ulp_dust() -> None:
    """Column-equilibrated orthonormal bases preserve orthogonal directions across extreme
    inter-column scale gaps without amplifying 1-ULP collinear dust."""
    rng = np.random.default_rng(1204)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    e_out = np.eye(4, dtype=np.float64)

    # Case A: large scale gap inside donor_v preserves rank_v == 2 and orthogonal component
    for eps_scale in (1e-20, 1e-150):
        k_u = np.column_stack([q[:, 0], q[:, 1]])
        k_v = np.column_stack([q[:, 0], eps_scale * q[:, 2]])
        d_u = np.column_stack([e_out[:, 0], e_out[:, 1]])
        d_v = np.column_stack([e_out[:, 0], eps_scale * e_out[:, 2]])

        rep_a = audit_subspace_imprint_interference(
            k_u, k_v, target_delta_u=d_u, target_delta_v=d_v
        )
        assert rep_a.rank_u == 2
        assert rep_a.rank_v == 2
        assert rep_a.orthogonal_residual_fro == pytest.approx(1.0, rel=1e-12)
        assert rep_a.simultaneous_edit_norm == pytest.approx(math.sqrt(3.0), rel=1e-11)
        assert rep_a.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-11)
        assert rep_a.targets_inconsistent is False
        assert json.dumps(rep_a.to_json(), allow_nan=False)

    # Case B: large scale gap inside donor_u preserves rank_u == 2 and detects collinearity
    for eps_scale in (1e-20, 1e-150):
        k_u = np.column_stack([q[:, 0], eps_scale * q[:, 1]])
        k_v = q[:, 1:2]
        d_u = np.column_stack([e_out[:, 0], eps_scale * e_out[:, 1]])

        # Opposing target on q1 -> inconsistent, zero orthogonal residual & sequential step
        rep_b_opp = audit_subspace_imprint_interference(
            k_u, k_v, target_delta_u=d_u, target_delta_v=-e_out[:, 1:2]
        )
        assert rep_b_opp.rank_u == 2
        assert rep_b_opp.rank_v == 1
        assert rep_b_opp.collinear_singular is True
        assert rep_b_opp.orthogonal_residual_fro == 0.0
        assert rep_b_opp.sequential_orthogonal_step_norm == 0.0
        assert rep_b_opp.targets_inconsistent is True
        assert rep_b_opp.opposing_constraint_risk is True
        assert json.dumps(rep_b_opp.to_json(), allow_nan=False)

        # Consistent target on q1 -> consistent, simultaneous norm == sqrt(2)
        rep_b_ok = audit_subspace_imprint_interference(
            k_u, k_v, target_delta_u=d_u, target_delta_v=e_out[:, 1:2]
        )
        assert rep_b_ok.rank_u == 2
        assert rep_b_ok.collinear_singular is True
        assert rep_b_ok.orthogonal_residual_fro == 0.0
        assert rep_b_ok.sequential_orthogonal_step_norm == 0.0
        assert rep_b_ok.targets_inconsistent is False
        assert rep_b_ok.simultaneous_edit_norm == pytest.approx(math.sqrt(2.0), rel=1e-11)
        assert json.dumps(rep_b_ok.to_json(), allow_nan=False)

    # Extreme 600-order inter-column gap with interleaved zero columns stays finite and exact
    k_u_ext = np.column_stack([np.zeros(8), 1e-300 * q[:, 0], 1e300 * q[:, 1]])
    k_v_ext = np.column_stack([1e300 * q[:, 0], np.zeros(8), 1e-300 * q[:, 2]])
    rep_ext = audit_subspace_imprint_interference(k_u_ext, k_v_ext)
    assert rep_ext.rank_u == 2
    assert rep_ext.rank_v == 2
    assert rep_ext.orthogonal_residual_fro == pytest.approx(1.0, rel=1e-12)
    assert json.dumps(rep_ext.to_json(), allow_nan=False)

    # 1-ULP collinear dust inside unit/extreme columns must still yield rank == 1
    for scale in (1e-200, 1.0, 1e200):
        k_dust = np.column_stack([scale * q[:, 0], scale * (q[:, 0] + 1e-17 * q[:, 1])])
        rep_dust = audit_subspace_imprint_interference(k_dust, scale * q[:, 0:1])
        assert rep_dust.rank_u == 1
        assert rep_dust.rank_v == 1
        assert rep_dust.collinear_singular is True
        assert rep_dust.orthogonal_residual_fro == 0.0
        assert json.dumps(rep_dust.to_json(), allow_nan=False)


def test_subspace_imprint_interference_high_dim_nearly_collinear_and_collinear_dust() -> None:
    """Sqrt(d)-scaled CGS2 dust thresholds preserve 1e-12 nearly-collinear residuals and
    Theorem 4 Pythagorean identity at LLM widths (d=512, 4096) while zeroing collinear dust."""
    rng = np.random.default_rng(1205)
    angle = 1e-12

    for d_width in (512, 4096):
        q_hi, _ = np.linalg.qr(rng.standard_normal((d_width, 2)))
        u_vec = q_hi[:, 0]
        v_vec = math.cos(angle) * q_hi[:, 0] + math.sin(angle) * q_hi[:, 1]
        du = np.array([1.0, 0.0], dtype=np.float64)
        dv = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)

        rep = audit_subspace_imprint_interference(
            u_vec, v_vec, target_delta_u=du, target_delta_v=dv
        )
        assert rep.min_principal_angle == pytest.approx(angle, rel=1e-3)
        assert rep.orthogonal_residual_fro == pytest.approx(angle, rel=1e-3)
        assert rep.donor_u_edit_norm == pytest.approx(1.0, rel=1e-12)
        assert rep.simultaneous_edit_norm is not None
        assert rep.sequential_orthogonal_step_norm is not None
        assert rep.simultaneous_edit_norm == pytest.approx(math.sqrt(2.0), rel=1e-3)
        assert rep.sequential_orthogonal_step_norm == pytest.approx(1.0, rel=1e-3)
        assert rep.simultaneous_edit_norm**2 == pytest.approx(
            rep.donor_u_edit_norm**2 + rep.sequential_orthogonal_step_norm**2,
            rel=1e-3,
        )
        assert json.dumps(rep.to_json(), allow_nan=False)

    # Exact collinear d=4096, r=64 with 300-order scale disparity still zeroes rounding dust to 0.0
    q64, _ = np.linalg.qr(rng.standard_normal((4096, 64)))
    scales_u = np.geomspace(1e-150, 1e150, 64)
    scales_v = np.geomspace(1e150, 1e-150, 64)
    ku_64 = q64 * scales_u[None, :]
    kv_64 = q64 * scales_v[None, :]
    du_64 = np.eye(64, dtype=np.float64) * scales_u[None, :]
    dv_64 = -np.eye(64, dtype=np.float64) * scales_v[None, :]

    rep_col = audit_subspace_imprint_interference(
        ku_64, kv_64, target_delta_u=du_64, target_delta_v=dv_64
    )
    assert rep_col.rank_u == 64
    assert rep_col.rank_v == 64
    assert rep_col.orthogonal_residual_fro == 0.0
    assert rep_col.sequential_orthogonal_step_norm == 0.0
    assert rep_col.targets_inconsistent is True
    assert json.dumps(rep_col.to_json(), allow_nan=False)

    mix = rng.standard_normal((64, 64))
    kv_64_mix = (q64 @ mix) * scales_v[None, :]
    rep_col_mix = audit_subspace_imprint_interference(
        ku_64, kv_64_mix, target_delta_u=du_64, target_delta_v=dv_64
    )
    assert rep_col_mix.rank_u == 64
    assert rep_col_mix.rank_v == 64
    assert rep_col_mix.orthogonal_residual_fro == 0.0
    assert rep_col_mix.sequential_orthogonal_step_norm == 0.0
    assert json.dumps(rep_col_mix.to_json(), allow_nan=False)
