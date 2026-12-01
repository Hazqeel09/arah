"""Milestone 5a end-to-end walking skeleton vertical slices (zero mocks).

Exercises the complete located-feedback, closed-form solver, capacity diagnosis,
epoch authoring runner, exploratory branch promotion, HIST store commit DAG,
behavioral git-bisect, single-use holdout guard, artifact-bound & two-layer claims,
capability registry, and WSP-12 report guard pipeline on real PyTorch modules.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import arah
from arah._canonical import canonical_digest
from arah.cap import (
    CapacityDiagnosis,
    CapacityVerdict,
    DiagnosticExperiment,
    Hypothesis,
    diagnose_capacity,
    plan_diagnostic_experiment,
)
from arah.claim import (
    CapabilityRegistry,
    CapabilityState,
    FloatLayer,
    LedgerRecord,
    PromotionRecord,
    RealLayer,
    ReportGuard,
    TwoLayerClaim,
    bind_artifact_claim,
    certify_topk_margin,
    verify_artifact_claim,
    verify_weight_gap,
)
from arah.errors import HoldoutError, RunnerError
from arah.eval import (
    HardwareEnv,
    HoldoutGuard,
    TierItem,
    matched_random_overlay,
    split_tiers,
)
from arah.fb import (
    decompose_location_construction,
    exact_rational_ridge_fit,
    locate_causal_regions,
    null_space_fit,
    preview_edit,
    ridge_fit,
    ulp_stability_spectrum,
)
from arah.meter import ExposureLedger
from arah.recipe import eye, full, literal, zeros
from arah.run import (
    AuthoringRun,
    EditFamilyPrior,
    RunLimits,
    bisect_store_commits,
    build_epoch_brief,
)

# --------------------------------------------------------------------------- Shared model & data


# Ground-truth linear decision weights (2 classes x 6 features):
# - Columns 0..2: preserved background anchor subspace
# - Columns 3..5: target task subspace (deliberately mis-authored initially)
_W_TRUE = torch.tensor(
    [
        [2.0, -1.5, 1.0, 2.5, -1.5, 1.0],
        [-2.0, 1.5, -1.0, -2.5, 1.5, -1.0],
    ],
    dtype=torch.float32,
)

# Initial authored head gets background anchors (cols 0..2) exact, but has a deliberate
# fault on task columns (cols 3..5: inverted sign & wrong magnitude).
_W_INIT_HEAD = torch.tensor(
    [
        [2.0, -1.5, 1.0, -1.5, 1.0, -0.5],
        [-2.0, 1.5, -1.0, 1.5, -1.0, 0.5],
    ],
    dtype=torch.float32,
)


class TaskMLP(arah.Module):
    """Small authored PyTorch model with a preserved anchor subspace, a faulty task head,
    a matched-shape auxiliary sibling head, and an explicitly unreached parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Linear(6, 6, bias=False)
        self.head = nn.Linear(6, 2, bias=False)
        self.aux = nn.Linear(6, 2, bias=False)
        arah.author(
            self,
            {
                "trunk.weight": arah.weight(
                    eye(6),
                    why="identity feature pass-through",
                    author="alice",
                    dtype=torch.float32,
                ),
                "head.weight": arah.weight(
                    literal(_W_INIT_HEAD.tolist()),
                    why="initial readout preserving anchor dims 0..2 with faulty task dims 3..5",
                    author="alice",
                    dtype=torch.float32,
                ),
                "aux.weight": arah.weight(
                    zeros(),
                    why="auxiliary zero sibling branch for location x construction control",
                    author="alice",
                    shape=(2, 6),
                    dtype=torch.float32,
                ),
            },
        )
        self.unused = arah.weight(
            zeros(),
            why="deliberately unreached parameter to verify trace_reach skipping",
            author="alice",
            shape=(2, 6),
            dtype=torch.float32,
        )

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.head(h) + 0.05 * self.aux(h)


def _make_synthetic_dataset(
    n_clusters: int = 40,
    items_per_cluster: int = 6,
    seed: int = 123,
) -> tuple[list[TierItem], dict[str, tuple[torch.Tensor, torch.Tensor, int]]]:
    """Build 240 cluster-grouped task items (X in R^6, target logits in R^2, class label)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    items: list[TierItem] = []
    data_by_id: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}

    for c_idx in range(n_clusters):
        cid = f"cluster-{c_idx:02d}"
        # Cluster centroid supported strongly in task subspace (dims 3..5) so faulty head fails
        for j in range(items_per_cluster):
            item_id = f"item-{c_idx:02d}-{j}"
            x = torch.zeros(6, dtype=torch.float32)
            # Small anchor coordinates + strong task coordinates so initial head gets ~0% on task
            x[:3] = 0.15 * torch.randn(3, generator=gen)
            task_vec = torch.randn(3, generator=gen)
            # Keep clear margin away from decision boundary for clean discrete top-k margins
            while abs(float((task_vec * torch.tensor([2.5, -1.5, 1.0])).sum().item())) < 1.2:
                task_vec = torch.randn(3, generator=gen)
            x[3:] = task_vec
            y_logits = _W_TRUE @ x
            label = int(torch.argmax(y_logits).item())
            payload = f"{item_id}:{x.tolist()}".encode()
            items.append(TierItem.from_bytes(item_id, payload, cluster_id=cid))
            data_by_id[item_id] = (x, y_logits, label)

    return items, data_by_id


def _gather_tier(
    tier_items: tuple[TierItem, ...],
    data_by_id: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = torch.stack([data_by_id[it.item_id][0] for it in tier_items], dim=0)
    ys = torch.stack([data_by_id[it.item_id][1] for it in tier_items], dim=0)
    labels = torch.tensor([data_by_id[it.item_id][2] for it in tier_items], dtype=torch.long)
    return xs, ys, labels


def _per_item_accuracy(model: nn.Module, xs: torch.Tensor, labels: torch.Tensor) -> list[float]:
    with torch.no_grad():
        preds = torch.argmax(model(xs), dim=-1)
        return [1.0 if bool(preds[i].item() == labels[i].item()) else 0.0 for i in range(len(xs))]


# ------------------------------------------- Walking Skeleton #1: Full End-to-End Real Task


def test_walking_skeleton_real_task_end_to_end(tmp_path: Path) -> None:
    """Zero-mock end-to-end vertical slice across tiers, FB, CAP, solvers, RUN, HIST, and CLAIM."""
    items, data_by_id = _make_synthetic_dataset(n_clusters=40, items_per_cluster=6, seed=123)
    split = split_tiers(
        items,
        fractions=(0.25, 0.25, 0.15, 0.35),
        seed=42,
        cluster_by="cluster_id",
    )
    assert len(split.practice) >= 48
    assert len(split.gate) >= 48
    assert len(split.calibration) >= 24
    assert len(split.holdout) >= 60  # powered at alpha=0.05, delta=0.05 (n_min = 59)

    x_prac, y_prac, lbl_prac = _gather_tier(split.practice, data_by_id)
    x_gate, _y_gate, lbl_gate = _gather_tier(split.gate, data_by_id)
    x_cal, y_cal, _lbl_cal = _gather_tier(split.calibration, data_by_id)
    x_hold, _y_hold, lbl_hold = _gather_tier(split.holdout, data_by_id)

    # Background anchor dataset (purely supported on dims 0..2, must be preserved identically)
    gen_anc = torch.Generator(device="cpu")
    gen_anc.manual_seed(999)
    x_anchor = torch.zeros((24, 6), dtype=torch.float32)
    x_anchor[:, :3] = torch.randn((24, 3), generator=gen_anc)
    y_anchor_true = x_anchor @ _W_TRUE.T

    # 1. Initialize HIST Store, track model, commit root, wire Store-backed ExposureLedger & Guard
    model = TaskMLP()
    assert arah.audit(model).ok

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    with arah.Store.init(repo_dir) as store:
        arah.track(model, store)
        with model.edit("root authored model with task fault", author="alice") as root_tx:
            pass
        assert root_tx.commit_id is not None

        init_ledger = ExposureLedger()
        tier_refs = split.to_dataset_refs(prefix="ws1")
        for tier_name in ("practice", "gate", "calibration", "holdout"):
            init_ledger.register(tier_refs[tier_name], [it.digest for it in split.tier(tier_name)])
        init_ledger.save(store)
        ledger_anchor = init_ledger.head
        ledger = ExposureLedger.load(store, digest=ledger_anchor)
        holdout_guard = HoldoutGuard.from_split(
            split,
            prefix="ws1",
            threshold=0.80,
            ledger=ledger,
            ledger_target=store,
            higher_is_better=True,
            alpha=0.05,
            delta=0.05,
            require_power=True,
        )
        assert holdout_guard.power.powered

        # 2. Located feedback & capacity diagnostics (trace_reach, locate, ULP, CAP, planner)
        reach = arah.trace_reach(model, lambda: model(x_prac), max_ablations=32)
        assert "head.weight" in reach.reached
        assert "trunk.weight" in reach.reached
        assert "unused" in reach.never_read

        def prac_mse(m: nn.Module) -> float:
            return float(((m(x_prac) - y_prac) ** 2).mean().item())

        def prac_acc(m: nn.Module) -> float:
            return float((torch.argmax(m(x_prac), dim=-1) == lbl_prac).to(torch.float64).mean())

        def anchor_mse(m: nn.Module) -> float:
            return float(((m(x_anchor) - y_anchor_true) ** 2).mean().item())

        base_prac_mse = prac_mse(model)
        base_prac_acc = prac_acc(model)
        base_anchor_mse = anchor_mse(model)
        assert base_anchor_mse < 1e-10
        assert base_prac_acc < 0.25

        head_before_digest = arah.digest(model.head.weight.detach())
        loc = locate_causal_regions(model, prac_mse, reach_report=reach, seed=0)
        assert "unused" in loc.skipped_never_read
        assert "head.weight" in loc.causal_ranking
        assert arah.digest(model.head.weight.detach()) == head_before_digest

        ulp = ulp_stability_spectrum(
            model,
            lambda m: m(x_prac),
            params=["head.weight", "trunk.weight"],
            seed=0,
            n_probes=4,
        )
        assert len(ulp.entries) == 2
        assert arah.digest(model.head.weight.detach()) == head_before_digest

        # 3. Closed-form solvers: ridge_fit (Woodbury/PRESS), null_space_fit (AlphaEdit),
        #    exact_rational_ridge_fit (exact dyadic Q, bit-identical), preview_edit, 2x2 decomp
        with torch.no_grad():
            h_prac = model.features(x_prac)
            h_cal = model.features(x_cal)
            h_anchor = model.features(x_anchor)

        rf = ridge_fit(h_prac, y_prac, auto_loo=True, fit_intercept=False)
        assert rf.loo_mse is not None
        assert rf.loo_mse < 1e-4
        assert rf.effective_dof > 0.0
        assert 0.0 <= rf.null_r2_floor <= 1.0

        # Capacity diagnosis + competing-hypothesis diagnostic planner
        cal_mse = float(((model(x_cal) - y_cal) ** 2).mean().item())
        lin_probe_cal_mse = float(
            ((h_cal.to(torch.float64) @ rf.weights - y_cal.to(torch.float64)) ** 2).mean().item()
        )
        cap_diag = diagnose_capacity(
            train_loss=base_prac_mse,
            val_loss=cal_mse,
            loo_loss=rf.loo_mse,
            linear_probe_val_loss=lin_probe_cal_mse,
            nonlinear_probe_val_loss=lin_probe_cal_mse,
            n_eff=float(len(x_prac)),
            dof_count=rf.effective_dof,
            target_loss=0.05,
            probe_class_scope="linear-ridge-probe",
        )
        assert isinstance(cap_diag, CapacityDiagnosis)
        assert cap_diag.probe_class_scope == "linear-ridge-probe"
        assert cap_diag.verdict is CapacityVerdict.UNRESOLVED_COMPETING_HYPOTHESES

        exp_rec = plan_diagnostic_experiment(
            hypotheses=[
                Hypothesis("faulty_readout", 0.5, "Task readout head has inverted weights"),
                Hypothesis("representation_bottleneck", 0.5, "Trunk loses task signal"),
            ],
            experiments=[
                DiagnosticExperiment(
                    name="closed_form_ridge_probe",
                    cost=0.005,
                    pass_rate=0.5,
                    likelihoods={"faulty_readout": 0.95, "representation_bottleneck": 0.10},
                ),
                DiagnosticExperiment(
                    name="full_trunk_ablation",
                    cost=0.03,
                    pass_rate=0.7,
                    likelihoods={"faulty_readout": 0.80, "representation_bottleneck": 0.30},
                ),
            ],
            current_gap_delta=0.01,
            prior_sigma=0.2,
            obs_noise_tau=0.05,
        )
        assert exp_rec.action == "run_experiment"
        assert exp_rec.recommended_experiment == "closed_form_ridge_probe"
        assert exp_rec.expected_info_gain_bits > 0.4
        assert exp_rec.smith_ordered_cascade[0] == "closed_form_ridge_probe"

        # AlphaEdit null-space solve preserving anchor subspace K_preserve (rank 3 in R^6)
        with torch.no_grad():
            r_target_direct = (y_prac - model.head(h_prac)).T  # (2, N_prac)
        nsf_direct = null_space_fit(
            h_prac.T,
            r_target_direct,
            h_anchor.T,
            lam=10.0,
            max_null_drift=1e-6,
        )
        assert nsf_direct.used_exact_null_projection is True
        assert nsf_direct.null_projection_rank == 3
        assert nsf_direct.preserve_drift_fro < 1e-10
        assert nsf_direct.edit_relative_residual < 1e-3

        # Exact dyadic rational Q solve verified bit-identical across repeats
        q_fit_a = exact_rational_ridge_fit(
            h_prac[:16], y_prac[:16], lam=0.25, target_dtype=torch.float32
        )
        q_fit_b = exact_rational_ridge_fit(
            h_prac[:16], y_prac[:16], lam=0.25, target_dtype=torch.float32
        )
        assert torch.equal(q_fit_a.weights, q_fit_b.weights)
        assert q_fit_a.certificate_digest == q_fit_b.certificate_digest
        assert q_fit_a.exact_weights_num == q_fit_b.exact_weights_num
        assert q_fit_a.exact_weights_den == q_fit_b.exact_weights_den

        # Counterfactual preview_edit & 2x2 Location x Construction decomposition
        delta_preview = nsf_direct.delta_w.to(torch.float32)
        prev = preview_edit(
            model,
            prac_acc,
            "head.weight",
            delta_preview,
            preserve_fn=anchor_mse,
        )
        assert prev.predicted_gain > 0.70
        assert prev.preservation_delta is not None
        assert abs(prev.preservation_delta) < 1e-6
        assert prev.weight_gap.frobenius > 0.0
        assert arah.digest(model.head.weight.detach()) == head_before_digest

        decomp = decompose_location_construction(
            model,
            prac_acc,
            chosen_param="head.weight",
            construction_delta=delta_preview,
            candidate_params=["head.weight", "aux.weight"],
            seed=0,
            n_random_locations=1,
            higher_is_better=True,
        )
        assert decomp.gain_chosen_construction > 0.70
        assert decomp.gain_chosen_construction > decomp.gain_chosen_random_noise
        assert decomp.dominant_driver != "no_clear_effect"

        # Precompute baseline + WSP-12 controls on gate tier before editing the live model
        baseline_gate_scores = _per_item_accuracy(model, x_gate, lbl_gate)
        with torch.no_grad():
            # WSP-12 inference-only baseline: logit temperature/bias shift without weight edits
            base_gate_logits = model(x_gate)
            inf_only_logits = base_gate_logits + torch.tensor([0.05, -0.05])
            inf_preds = torch.argmax(inf_only_logits, dim=-1)
            inference_only_scores = [
                1.0 if bool(inf_preds[i].item() == lbl_gate[i].item()) else 0.0
                for i in range(len(x_gate))
            ]

            # Matched random overlay control (same shape & norm as delta_preview on head.weight)
            rand_delta = matched_random_overlay(delta_preview, seed=77, preserve_norm=True)
            w_orig = model.head.weight.detach().clone()
            model.head.weight.copy_(w_orig + rand_delta)
            matched_rand_scores = _per_item_accuracy(model, x_gate, lbl_gate)

            # WSP-12 mechanical edit baseline: uniform 1.25x rescaling of head.weight
            model.head.weight.copy_(w_orig * 1.25)
            mechanical_scores = _per_item_accuracy(model, x_gate, lbl_gate)
            model.head.weight.copy_(w_orig)

        # 4. AuthoringRun with RunLimits, EditFamilyPrior, EpochBrief, and exploratory 2-step branch
        #    Step 1 dips temporarily (flips trunk task-subspace signs without yet updating head),
        #    Step 2 completes the coordinated fix via null_space_fit preserving background anchors!
        prior = EditFamilyPrior(horizon=10)
        limits = RunLimits(
            max_epochs=10,
            max_forward_passes=500,
            alpha=0.05,
            higher_is_better=True,
            pathway="no-training-observed",
        )
        run = AuthoringRun(
            limits,
            gate_threshold=0.75,
            prior=prior,
            holdout_guard=holdout_guard,
            store=store,
            store_author="alice",
        )

        run.begin_exploratory_branch(
            "coordinated-fix",
            notes="2-step trunk sign re-orientation + null-space readout solve",
        )
        arah.switch(model, "coordinated-fix")

        # Step 1: amplify task subspace (dims 3..5) by 2x -> temporary dip in practice quality
        # before step 2 solves the coordinated null-space readout on the new trunk representation.
        with model.edit("step 1: amplify task subspace (temporary dip)", author="alice") as tx1:
            tx1.overlay(
                "trunk.weight",
                (slice(3, 6), slice(3, 6)),
                literal([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]),
                why="recondition task feature subspace before null-space readout solve",
            )
        assert tx1.commit_id is not None
        step1_prac_acc = prac_acc(model)
        assert prac_mse(model) > base_prac_mse  # genuine temporary dip before step 2
        assert step1_prac_acc <= base_prac_acc
        assert anchor_mse(model) < 1e-10  # anchor dims 0..2 untouched

        run.record_exploratory_step(
            edit_family="scale_region",
            practice_metric=step1_prac_acc,
            forward_passes=2,
            dof_delta=1.0,
            notes="step 1 reconditions task subspace",
        )

        # Deterministic sanitized EpochBrief mid-branch (must leak zero raw gate scores)
        brief = build_epoch_brief(
            run,
            top_error_regions=[
                {
                    "region": "head.weight",
                    "direction": "null_space_fit",
                    "magnitude": round(prev.weight_gap.frobenius, 4),
                    "counterfactual_preview": f"+{prev.predicted_gain:.2f} practice acc",
                }
            ],
            ulp_fragility_warnings=[
                {
                    "tensor": e.param_name,
                    "amplification": e.amplification_factor,
                    "fragile": e.fragile,
                }
                for e in ulp.entries
            ],
            capacity_diagnosis=cap_diag.verdict.value,
            notes="mid-branch check; <script>ignored</script>",
        )
        brief_md = brief.to_markdown(max_chars=4000)
        assert len(brief_md) <= 4000
        assert brief.active_branch == "coordinated-fix"
        assert "&lt;script&gt;" in brief_md
        assert brief.to_markdown(max_chars=4000) == brief_md  # deterministic

        # Step 2: compute AlphaEdit null_space_fit on updated trunk features and commit to branch
        with torch.no_grad():
            h_prac_2 = model.features(x_prac)
            h_anc_2 = model.features(x_anchor)
            r_target_2 = (y_prac - model.head(h_prac_2)).T
        nsf_step2 = null_space_fit(
            h_prac_2.T,
            r_target_2,
            h_anc_2.T,
            lam=10.0,
            max_null_drift=1e-6,
        )
        assert nsf_step2.used_exact_null_projection is True
        assert nsf_step2.preserve_drift_fro < 1e-10

        with model.edit("step 2: null-space readout solve", author="alice") as tx2:
            tx2.overlay(
                "head.weight",
                (slice(None), slice(None)),
                literal(nsf_step2.delta_w.to(torch.float32).tolist()),
                op="add",
                why="AlphaEdit null-space update solving task while preserving anchors",
            )
        assert tx2.commit_id is not None

        step2_prac_acc = prac_acc(model)
        assert step2_prac_acc > 0.95
        assert anchor_mse(model) < 1e-9  # background anchors preserved!

        tf_verdict = run.certify_step_training_free(lambda: model(x_prac), model=model)
        assert tf_verdict.verdict == "no-training-observed"

        run.record_exploratory_step(
            edit_family="null_space_fit",
            practice_metric=step2_prac_acc,
            forward_passes=2,
            dof_delta=float(rf.effective_dof),
            notes="step 2 completes coordinated fix",
        )

        # Promote exploratory branch through matched + WSP-12 controls & OnlineEController (e-gai)
        edit_gate_scores = _per_item_accuracy(model, x_gate, lbl_gate)
        promo = run.promote_exploratory_branch(
            practice_metric=step2_prac_acc,
            baseline_gate_scores=baseline_gate_scores,
            edit_gate_scores=edit_gate_scores,
            matched_control_scores={"matched_random": matched_rand_scores},
            inference_only_scores=inference_only_scores,
            mechanical_edit_scores=mechanical_scores,
            forward_passes=4,
            notes="coordinated branch beats matched random, inference-only, mechanical controls",
        )
        assert promo.committed is True
        assert promo.action == "promote_branch"
        assert promo.control_verdict == "beat_controls"
        assert promo.online_rejected is True
        assert promo.e_value is not None
        assert promo.e_value > 20.0
        assert store.resolve("main") == tx2.commit_id
        arah.switch(model, "main")

        # Raw gate diagnostics stay sealed while search is open
        with pytest.raises(RunnerError) as sealed_err:
            run.sealed_gate_diagnostics()
        assert sealed_err.value.code == "run.sealed"

        # 5. Close search, single-use HoldoutGuard, certify claims + registry + ReportGuard + fsck
        summary = run.close_search(reason="coordinated_fix_promoted")
        assert summary.search_closed is True
        assert summary.n_committed == 1
        assert summary.n_exploratory_promoted == 1

        sealed_diags = run.sealed_gate_diagnostics()
        assert len(sealed_diags) == 1
        assert sealed_diags[0]["passed"] is True

        config_digest = canonical_digest(
            {
                "head": arah.digest(model.head.weight.detach()),
                "trunk": arah.digest(model.trunk.weight.detach()),
                "aux": arah.digest(model.aux.weight.detach()),
            }
        )
        holdout_scores = _per_item_accuracy(model, x_hold, lbl_hold)
        holdout_acc = sum(holdout_scores) / len(holdout_scores)
        assert holdout_acc > 0.95

        holdout_dec = run.evaluate_holdout(holdout_acc, config_digest=config_digest)
        assert holdout_dec.passed is True
        assert holdout_dec.verdict == "pass"
        assert holdout_dec.power.powered is True
        assert holdout_dec.exposure_label == "fresh-to-author"

        # Single-use HoldoutGuard must refuse a second query
        with pytest.raises(HoldoutError) as reuse_err:
            run.evaluate_holdout(holdout_acc, config_digest=config_digest)
        assert reuse_err.value.code == "eval.holdout_exposed"

        # Artifact-bound claim with reach check & verified control receipts
        reach_final = arah.trace_reach(model, lambda: model(x_prac), max_ablations=32)
        control_receipts = {
            "matched_random": {
                "passed": True,
                "config_digest": config_digest,
                "e_value": promo.e_value,
            },
            "inference_only": {
                "passed": True,
                "config_digest": config_digest,
            },
            "mechanical_edit": {
                "passed": True,
                "config_digest": config_digest,
            },
        }
        artifact_payload = {
            "commit_id": tx2.commit_id,
            "holdout_verdict": holdout_dec.verdict,
            "holdout_passed": holdout_dec.passed,
            "e_value": round(promo.e_value, 2),
            "anchor_mse": round(anchor_mse(model), 12),
            "control_receipts": control_receipts,
        }
        art_claim = bind_artifact_claim(
            "ws1_task_fix",
            "Coordinated null-space edit passes holdout and beats all WSP-12 controls",
            artifact_payload,
            "e_value",
            config_digest=config_digest,
            required_controls=("matched_random", "inference_only", "mechanical_edit"),
            controls_present=("matched_random", "inference_only", "mechanical_edit"),
            cited_weights=("head.weight", "trunk.weight"),
            reach_report=reach_final,
            shipped_config_digest=config_digest,
        )
        assert art_claim.claim.status is arah.Status.checked
        assert verify_artifact_claim(
            art_claim,
            artifact_payload,
            shipped_config_digest=config_digest,
            reach_report=reach_final,
        )

        # TwoLayerClaim separating R-statement from exact float weight gap & 2*delta margin cert
        w_ideal = _W_INIT_HEAD.to(torch.float64) + nsf_step2.delta_w
        w_realized = model.head.weight.detach().clone()
        w_gap = verify_weight_gap(w_ideal, w_realized)
        with torch.no_grad():
            holdout_logits = model(x_hold)
        margin_cert = certify_topk_margin(holdout_logits, delta_inf=1e-4, k=1)
        assert margin_cert.stable is True
        two_layer = TwoLayerClaim(
            claim_id="ws1_nullspace_stability",
            real_layer=RealLayer(
                statement="Null-space projection leaves anchor activations invariant in R",
            ),
            float_layer=FloatLayer(
                bounded_quantity="head.weight cast gap and holdout top-1 margin",
                norm="frobenius+linf",
                input_domain="holdout tier (80 items)",
                method="exact-dyadic",
                dtype="float32",
                hardware_env=HardwareEnv.capture(),
                weight_gap=w_gap,
                margin_cert=margin_cert,
                error_bound=w_gap.max_abs,
            ),
        )
        assert two_layer.float_layer.weight_gap is not None
        assert two_layer.float_layer.margin_cert is not None

        # CapabilityRegistry promotion + ReportGuard with require_wsp12=True
        ctrl_digests = tuple(canonical_digest(r) for r in control_receipts.values())
        freeze_digest = canonical_digest({"split_digest": split.digest, "threshold": 0.80})
        registry = CapabilityRegistry()
        registry.register("task_head_repair", config_digest, CapabilityState.prototype)
        promoted_entry = registry.promote(
            PromotionRecord(
                capability="task_head_repair",
                target_state=CapabilityState.competitive,
                config_digest=config_digest,
                artifact_digests=(art_claim.artifact_digest, two_layer.canonical_digest()),
                control_receipt_digests=ctrl_digests,
                benchmark_freeze_digest=freeze_digest,
                benchmark_name="walking-skeleton-v1",
                e_value=promo.e_value,
            )
        )
        assert promoted_entry.state is CapabilityState.competitive

        ledger_rec = LedgerRecord.from_artifact_claim(
            "ws1_rec",
            art_claim,
            exposure_label=holdout_dec.exposure_label,
            capability="task_head_repair",
            capability_state=CapabilityState.competitive,
            registry=registry,
        )
        wsp12_meta = {
            "donor_provenance": "authored-from-scratch (no external donor)",
            "dataset_tier_isolation": f"4-tier cluster split {split.digest[:12]}",
            "matched_random_controls": "matched_random_overlay(preserve_norm=True)",
            "inference_only_baseline": "logit-shift inference-only arm",
            "mechanical_baseline": "uniform 1.25x weight-scale mechanical arm",
            "compute_budget": f"{summary.total_forward_passes} metered forward passes",
            "training_free_verdict": tf_verdict.verdict,
            "multiplicity_correction": "OnlineEController(method='e-gai', alpha=0.05)",
        }
        guard = ReportGuard([ledger_rec], registry=registry, reach_report=reach_final)
        rendered = guard.render(
            "Verified competitive repair on fresh-to-author items with composite e-value "
            "{{record:ws1_rec.e_value}}.",
            declared_claims=("task_head_repair",),
            require_wsp12=True,
            wsp12_metadata=wsp12_meta,
        )
        assert rendered.wsp12 is not None
        assert rendered.wsp12.passed is True
        assert f"{round(promo.e_value, 2):g}" in rendered.text
        assert rendered.rendered_bindings["ws1_rec.e_value"] == round(promo.e_value, 2)

        # Final full store integrity verification
        fsck = store.fsck(full=True)
        assert fsck.ok is True


# ------------------------------------------- Walking Skeleton #2: Pure-Noise Null Task


def test_walking_skeleton_null_task_refuses_noise() -> None:
    """On a pure-noise null task with zero signal, AuthoringRun refuses to commit noise edits
    and recommends 'stop' or 'acquire'."""
    rng = np.random.default_rng(2026)
    n_prac = 40
    n_gate = 80
    x_prac = torch.from_numpy(rng.standard_normal((n_prac, 6)).astype(np.float32))
    y_prac_labels = torch.from_numpy(rng.integers(0, 2, size=n_prac).astype(np.int64))
    y_prac_onehot = torch.nn.functional.one_hot(y_prac_labels, num_classes=2).to(torch.float32)

    x_gate = torch.from_numpy(rng.standard_normal((n_gate, 6)).astype(np.float32))
    y_gate_labels = torch.from_numpy(rng.integers(0, 2, size=n_gate).astype(np.int64))

    model = TaskMLP()
    base_gate_scores = _per_item_accuracy(model, x_gate, y_gate_labels)

    run = AuthoringRun(
        RunLimits(
            max_epochs=6,
            max_forward_passes=200,
            alpha=0.05,
            higher_is_better=True,
            pathway="no-training-observed",
        ),
        gate_threshold=0.70,
    )

    with torch.no_grad():
        h_prac = model.features(x_prac)
        orig_w = model.head.weight.detach().clone()

    # Propose 4 candidate edits (ridge fit to pure noise + random overlays): none may commit!
    for trial in range(4):
        if trial == 0:
            rf_noise = ridge_fit(h_prac, y_prac_onehot, auto_loo=True)
            cand_w = rf_noise.weights.T.to(torch.float32)
            fam = "ridge_fit"
        else:
            cand_w = orig_w + matched_random_overlay(orig_w, seed=100 + trial, preserve_norm=True)
            fam = "scale_region"

        with torch.no_grad():
            model.head.weight.copy_(cand_w)
            prac_acc = float(
                (torch.argmax(model(x_prac), dim=-1) == y_prac_labels).to(torch.float64).mean()
            )
            edit_gate = _per_item_accuracy(model, x_gate, y_gate_labels)

            # Matched random + WSP-12 controls on the same pure-noise gate tier
            ctrl_w = orig_w + matched_random_overlay(orig_w, seed=500 + trial, preserve_norm=True)
            model.head.weight.copy_(ctrl_w)
            rand_ctrl_gate = _per_item_accuracy(model, x_gate, y_gate_labels)

            model.head.weight.copy_(orig_w)
            inf_logits = model(x_gate) + torch.tensor([0.05, -0.05])
            inf_preds = torch.argmax(inf_logits, dim=-1)
            inf_gate = [
                1.0 if bool(inf_preds[i].item() == y_gate_labels[i].item()) else 0.0
                for i in range(n_gate)
            ]

            model.head.weight.copy_(orig_w * 1.1)
            mech_gate = _per_item_accuracy(model, x_gate, y_gate_labels)
            model.head.weight.copy_(orig_w)

        rec = run.record_epoch(
            edit_family=fam,
            practice_metric=prac_acc,
            baseline_gate_scores=base_gate_scores,
            edit_gate_scores=edit_gate,
            matched_control_scores={"matched_random": rand_ctrl_gate},
            inference_only_scores=inf_gate,
            mechanical_edit_scores=mech_gate,
            forward_passes=4,
        )
        assert rec.committed is False

    summary = run.summary()
    assert summary.n_committed == 0
    assert summary.n_rejected == 4

    # Under noisy/flat evidence (low VoI relative to step cost), runner recommends "stop" or
    # "acquire" (never blindly continuing to fit noise).
    rec_stop = run.recommend_next_action(
        prior_sigma=0.02,
        obs_noise_tau=0.20,
        gap_delta=0.05,
        step_cost=0.05,
    )
    assert rec_stop.action in ("stop", "acquire")

    rec_acq = run.recommend_next_action(
        prior_sigma=0.15,
        obs_noise_tau=0.05,
        gap_delta=0.0,
        step_cost=0.005,
        panel_underpowered=True,
    )
    assert rec_acq.action in ("stop", "acquire")


# ------------------------------------------- Walking Skeleton #3: Behavioral Git-Bisect


def test_walking_skeleton_behavioral_git_bisect(tmp_path: Path) -> None:
    """7-commit HIST Store history where commit #4 injects a real behavioral regression:
    bisect_store_commits pinpoints commit #4 in O(log N) evaluations with a replayable spec."""
    items, data_by_id = _make_synthetic_dataset(n_clusters=20, items_per_cluster=6, seed=321)
    xs = torch.stack([data_by_id[it.item_id][0] for it in items], dim=0)
    labels = torch.tensor([data_by_id[it.item_id][2] for it in items], dtype=torch.long)

    model = TaskMLP()
    bisect_dir = tmp_path / "bisect_repo"
    bisect_dir.mkdir()
    with arah.Store.init(bisect_dir) as store:
        arah.track(model, store)

        # Commit 0 (root): healthy model with exact ground-truth head weights
        with model.edit("c0: healthy authored model", author="alice") as tx0:
            tx0.overlay(
                "head.weight",
                (slice(None), slice(None)),
                literal(_W_TRUE.tolist()),
                why="set exact healthy task weights",
            )
        assert tx0.commit_id is not None
        commits: list[str] = [tx0.commit_id]

        # Commits 1, 2, 3: benign tiny adjustments on aux.weight (accuracy remains 1.0)
        for idx in (1, 2, 3):
            with model.edit(f"c{idx}: benign aux tweak", author="alice") as tx:
                tx.overlay(
                    "aux.weight",
                    (0, idx % 6),
                    full(0.01 * idx),
                    why=f"harmless aux tweak {idx}",
                )
            assert tx.commit_id is not None
            commits.append(tx.commit_id)

        # Commit 4 (culprit!): injects a severe behavioral regression by flipping task head signs
        with model.edit("c4: regression in head task columns", author="bob") as tx4:
            tx4.overlay(
                "head.weight",
                (slice(None), slice(3, 6)),
                literal((-_W_TRUE[:, 3:6]).tolist()),
                why="accidental sign flip on task columns",
            )
        assert tx4.commit_id is not None
        commits.append(tx4.commit_id)

        # Commits 5, 6: further benign tweaks on top of the regressed commit
        for idx in (5, 6):
            with model.edit(f"c{idx}: post-regression aux tweak", author="alice") as tx:
                tx.overlay(
                    "aux.weight",
                    (1, idx % 6),
                    full(0.01 * idx),
                    why=f"harmless aux tweak {idx}",
                )
            assert tx.commit_id is not None
            commits.append(tx.commit_id)

        assert len(commits) == 7

        eval_model = TaskMLP()
        evaluated_commits: list[str] = []

        def eval_commit_fn(commit_id: str) -> list[float]:
            evaluated_commits.append(commit_id)
            arah.checkout(eval_model, commit_id, store=store)
            return _per_item_accuracy(eval_model, xs, labels)

        res = bisect_store_commits(
            store,
            commits[0],
            commits[6],
            eval_commit_fn,
            alpha=0.05,
            low=-1.0,
            high=1.0,
            min_degradation=0.0,
            method="grapa",
            higher_is_better=True,
        )

        assert res.good_commit == commits[0]
        assert res.bad_commit == commits[6]
        assert res.culprit_commit == commits[4]
        assert res.parent_of_culprit == commits[3]
        assert res.n_commits_in_range == 7

        # O(log N) evaluations: 1 bad endpoint + <= ceil(log2(N - 1)) interior probes
        max_steps = 1 + math.ceil(math.log2(len(commits) - 1))
        assert len(res.steps) <= max_steps

        # Replayable regression_contract_spec matches direct checkout of parent vs culprit
        spec = res.regression_contract_spec
        assert spec["version"] == "arah-regression-contract-v1"
        assert spec["culprit_commit"] == commits[4]
        assert spec["parent_of_culprit"] == commits[3]
        assert spec["e_value"] >= spec["threshold"]

        parent_scores = eval_commit_fn(spec["parent_of_culprit"])
        culprit_scores = eval_commit_fn(spec["culprit_commit"])
        replayed_delta = sum(p - c for p, c in zip(parent_scores, culprit_scores, strict=True)) / (
            len(parent_scores)
        )
        assert math.isclose(replayed_delta, spec["mean_delta"], rel_tol=1e-9, abs_tol=1e-9)
        assert replayed_delta > 0.75
        assert store.fsck(full=True).ok is True


# ------------------------------------------- Walking Skeleton #4: Off-POSIX Lazy Import Check


def test_off_posix_lazy_import_fb_cap_run() -> None:
    """Fresh subprocess with fcntl=None verifying arah, arah.fb, arah.cap, and arah.run
    load zero arah.store or submodules eagerly and resolve every lazy export cleanly."""
    code = """
import sys
sys.modules["fcntl"] = None

import arah

# 1. Importing arah eagerly loads none of store, fb, cap, run
for forbidden in (
    "arah.store",
    "arah.store.repo",
    "arah.fb",
    "arah.fb.ablation",
    "arah.fb.solvers",
    "arah.fb.epistasis",
    "arah.cap",
    "arah.cap.diagnose",
    "arah.cap.scaling",
    "arah.cap.planner",
    "arah.run",
    "arah.run.loop",
    "arah.run.brief",
    "arah.run.bisect",
):
    assert forbidden not in sys.modules, f"eagerly imported {forbidden}"

# 2. Importing arah.fb, arah.cap, arah.run loads zero submodules or arah.store eagerly
import arah.fb
import arah.cap
import arah.run

for sub in (
    "arah.store",
    "arah.store.repo",
    "arah.fb.ablation",
    "arah.fb.solvers",
    "arah.fb.epistasis",
    "arah.cap.diagnose",
    "arah.cap.scaling",
    "arah.cap.planner",
    "arah.run.loop",
    "arah.run.brief",
    "arah.run.bisect",
):
    assert sub not in sys.modules, f"eagerly imported {sub}"

# 3. Resolving every lazy export on arah.fb, arah.cap, arah.run and new top-level arah exports
for pkg in (arah.fb, arah.cap, arah.run):
    assert pkg.__dir__() == list(pkg.__all__)
    assert dir(pkg) == sorted(pkg.__all__)
    for name in pkg.__all__:
        assert getattr(pkg, name) is not None, f"{pkg.__name__}.{name}"

top_exports = (
    "fb",
    "cap",
    "run",
    "ridge_fit",
    "null_space_fit",
    "exact_rational_ridge_fit",
    "locate_causal_regions",
    "preview_edit",
    "ulp_stability_spectrum",
    "diagnose_capacity",
    "AuthoringRun",
    "RunLimits",
    "bisect_regression",
)
for name in top_exports:
    assert name in arah.__all__, name
    assert getattr(arah, name) is not None, name

# 4. Store remains unimported throughout; accessing arah.Store fails cleanly off-POSIX
assert "arah.store" not in sys.modules
assert "arah.store.repo" not in sys.modules
try:
    _ = arah.Store
except arah.errors.UnsupportedPlatformError:
    print("ok")
else:
    raise AssertionError("expected UnsupportedPlatformError for arah.Store without fcntl")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip() == "ok"
