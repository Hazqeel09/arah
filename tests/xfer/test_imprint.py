"""Tests for arah.xfer.imprint: Sequential Imprinting, Shuffled Control, Capacity Curve,
Post-Freeze Strict-Absence Protocol & Multi-Donor Joint-Null-Space Imprinting."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import XferError
from arah.xfer.imprint import (
    DonorImprintSpec,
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
    with pytest.raises(XferError):
        generate_post_freeze_facts("bad\ud800digest", "nonce")
    with pytest.raises(XferError):
        generate_post_freeze_facts("digest", "bad\ud800nonce")
    with pytest.raises(XferError):
        generate_post_freeze_facts("digest", "nonce", n_facts=True)  # type: ignore[arg-type]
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
