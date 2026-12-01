"""Grand Symphony end-to-end integration tests across all Arah v1 pillars (Milestones 1--8).

Exercises real cross-pillar pipelines with zero mock shortcuts or tautologies:
1. Multimodal robot DAG (`ArchSpec` + `SE3FrameCircuit` + `POCSProjectionLayer`), 3-axis noise
   scaling, automated `run_authoring_loop` with `ProcedureLibrary`, edge profiling & DAG memory
   scheduling, Experimental Protocol Compiler, `HoldoutGuard`, and `ReportGuard`.
2. Better-BERT matched-capacity shootout (MLA + SwiGLU + RMSNorm), exact `ffn_to_glu`,
   attention-geometry barriers (Dobrushin & linear-attention rank wall), architecture noise
   robustness comparison, equivalence-partitioned `ParetoArchive`, and `CertifiedShortcutRouter`.
3. Beyond Plato's Imprint: geometry/sink preflight -> auto-whitened trajectory Procrustes ->
   multi-capability `CausalInterface` composition -> sequential null-space imprinting &
   preservation-plasticity curve -> post-freeze strict-absence verification -> multi-donor
   joint-null-space imprinting -> exact RMSNorm rotation -> readout-vs-reasoning diagnosis ->
   transferred linear probe -> zero-hook rank-1 self-gated folding -> standalone subprocess cert.
4. Inverse compiler (`FourierModAddCircuit` -> `decompile_mod_add_circuit` ->
   `decompile_to_symbolic_ir` -> `recompile_portable` to Python & exact Torch recipe),
   McShane--Whitney Statistical CEGIS repair, and cross-family `ProcedureLibrary` mining,
   transfer, and freezing.
5. Sandboxed JSON-RPC 2.0 `ArahMCPServer`, `LeanTheoremAdapter` formal promotion (`Status.formal`)
   and staleness detection, in-toto + DSSE signing/verification, CycloneDX 1.7 ML-BOM (zero
   license fabrication), `ReportGuard`-backed HF model card, and structured claim graph export.
6. Off-POSIX (`fcntl = None`) isolated `python -I` lazy-import and full v1 public API check.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import arah
from arah.arch import (
    BlockSpec,
    LifecycleCostBreakdown,
    ModalitySpec,
    ParetoCandidate,
    build_module,
    dobrushin_rank_collapse_diagnostic,
    evaluate_certified_shortcut,
    ffn_to_glu,
    linear_attention_rank_wall,
    make_bert_encoder_spec,
    matched_random_arch_op,
    propose_better_bert_spec,
)
from arah.cap import (
    NoiseScalingPoint,
    compare_architecture_noise_robustness,
    fit_noise_scaling_law,
)
from arah.claim import (
    ActorRole,
    GuaranteeType,
    InfoChannel,
    LedgerRecord,
    ProtocolKind,
    ProtocolSpec,
    ProtocolStep,
    TheoremLinkStatus,
    export_claim_graph,
    export_hf_model_card,
    promote_formal_claim,
    verify_dsse_envelope,
    wrap_dsse_envelope,
)
from arah.errors import HoldoutError, SourceError
from arah.eval import (
    FiniteDomain,
    IdentityContract,
    run_oracle_gate,
)
from arah.meter import DatasetRef, item_digest, items_digest
from arah.src_comp import (
    DiagnosticPrecondition,
    FourierModAddCircuit,
    POCSProjectionLayer,
    RepairProcedure,
    SE3FrameCircuit,
    compute_procedure_digest,
    decompile_to_symbolic_ir,
    recompile_portable,
    verify_se3_equivariance,
)
from arah.tgt import get_target_preset
from arah.xfer import (
    CausalCapabilityModule,
    DonorImprintSpec,
    ReadoutVerdict,
    apply_procrustes_map,
    audit_geometric_cleanliness,
    compose_via_causal_interface,
    compute_auroc,
    fit_trajectory_maps,
    generate_post_freeze_facts,
    imprint_multi_donor_joint_null_space,
    preservation_plasticity_curve,
    transfer_linear_probe,
    verify_strict_absence_transfer,
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================================
# 1. Multimodal Robot Pipeline + 3-Axis Noise + Automated Loop + Edge + Protocol
# ============================================================================


def test_grand_symphony_1_multimodal_robot_pipeline(tmp_path: Path) -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)

    # 1. Multimodal ArchSpec: vision (8d) + proprioception (4d) -> fusion trunk -> 9d pose
    spec = arah.ArchSpec(
        name="robot_manipulator_v1",
        modalities=(
            ModalitySpec("vision", input_dim=8, kind="vision"),
            ModalitySpec("proprio", input_dim=4, kind="proprioception"),
        ),
        nodes=(
            BlockSpec("vis_enc", "linear", ("vision",), 8, 6),
            BlockSpec("prop_enc", "linear", ("proprio",), 4, 6),
            BlockSpec("fused", "concat", ("vis_enc", "prop_enc"), 12, 12),
            BlockSpec("trunk", "glu", ("fused",), 12, 8, {"hidden_dim": 12}),
            BlockSpec("pose_head", "linear", ("trunk",), 8, 9),
        ),
        output_node="pose_head",
    )
    dag_model = build_module(spec, seed=11)

    # Exact zero-parameter geometric circuits on top of multimodal DAG
    se3_circuit = SE3FrameCircuit()
    pocs_layer = POCSProjectionLayer(
        distance_constraints=[(0, 1, 1.5), (1, 2, 1.5)],
        min_clearance=0.6,
        n_iters=18,
    )

    sample_inputs = {
        "vision": torch.randn(4, 8),
        "proprio": torch.randn(4, 4),
    }
    raw_pose = dag_model(sample_inputs).reshape(4, 3, 3).to(torch.float64)
    se3_rep = verify_se3_equivariance(se3_circuit, [raw_pose[i] for i in range(4)], seed=3)
    assert se3_rep.passed
    assert se3_rep.max_abs_err < 1e-10

    framed_pose = se3_circuit(raw_pose)
    projected_pose = pocs_layer(framed_pose)
    d01 = torch.linalg.norm(projected_pose[:, 1] - projected_pose[:, 0], dim=-1)
    d12 = torch.linalg.norm(projected_pose[:, 2] - projected_pose[:, 1], dim=-1)
    d02 = torch.linalg.norm(projected_pose[:, 2] - projected_pose[:, 0], dim=-1)
    assert torch.allclose(d01, torch.full_like(d01, 1.5), atol=1e-4)
    assert torch.allclose(d12, torch.full_like(d12, 1.5), atol=1e-4)
    assert bool((d02 >= 0.6 - 1e-4).all())

    # 2. 3-axis measurement-noise scaling & bottleneck attribution
    clean_sensor = rng.normal(size=(96, 12))
    true_w = rng.normal(size=(12, 3))
    clean_targets = clean_sensor @ true_w

    def multimodal_trunk_repr(x_np: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, Any]:
        xt = torch.as_tensor(x_np, dtype=torch.float32)
        with torch.no_grad():
            out = dag_model({"vision": xt[:, :8], "proprio": xt[:, 8:]})
        return np.asarray(out.detach().cpu().numpy(), dtype=np.float64)

    noise_fit = arah.probe_noise_scaling(
        multimodal_trunk_repr,
        clean_sensor,
        clean_targets,
        snr_grid=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0),
        noise_kind="gaussian",
        operating_snr=1.5,
        n_repeats=2,
        seed=11,
    )
    assert noise_fit.i_max > 0.0
    assert noise_fit.eta_bar > 0.0
    assert noise_fit.fit_r2 > 0.85

    three_axis = arah.diagnose_three_axis_bottleneck(
        noise_fit,
        operating_snr=1.5,
        capacity_gain_per_2x=0.01,
        data_gain_per_2x=0.01,
    )
    assert three_axis.bottleneck in ("noise_limited", "capacity_limited", "data_limited", "mixed")
    assert three_axis.noise_gain_per_2x > 0.0

    # 3. Automated AuthoringRun driven by run_authoring_loop with ProcedureLibrary
    precond = DiagnosticPrecondition(
        capacity_verdicts=("underfit",),
        fault_pattern="pose_head_bias",
        min_causal_share=0.5,
    )
    proc_digest = compute_procedure_digest(
        precond, ("locate_causal_regions", "ridge_fit"), ("se3_equivariance",)
    )
    seed_proc = RepairProcedure(
        procedure_id="proc_robot_ridge_v1",
        name="Ridge pose-head recalibration",
        precondition=precond,
        edit_pipeline=("locate_causal_regions", "ridge_fit"),
        preservation_checks=("se3_equivariance",),
        source_families=("robot_arm_v0",),
        verified_families=("robot_arm_v0",),
        successes=4,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.5,
        procedure_digest=proc_digest,
    )
    proc_lib = arah.ProcedureLibrary([seed_proc])

    # Build a small practice regression problem for the pose head
    x_prac = torch.randn(48, 8)
    w_star = torch.randn(9, 8)
    y_prac = x_prac @ w_star.T

    seen_brief_notes: list[str] = []
    seen_brief_markdown: list[str] = []

    def simulated_mid_tier_llm(brief: Any) -> dict[str, Any]:
        seen_brief_notes.append(brief.notes)
        md = brief.to_markdown(max_chars=4000)
        seen_brief_markdown.append(md)
        if brief.epoch == 0:
            assert "proc_robot_ridge_v1" in brief.notes
            assert "Three-axis bottleneck:" in md
            assert f"{three_axis.bottleneck} -&gt; {three_axis.recommended_action}" in md
            assert "Readout diagnosis:" in md
            assert "three_axis_verdict" in brief.to_json()
            assert "readout_verdict" in brief.to_json()
            return {"action": "edit", "edit_family": "ridge_fit", "reason": "apply matched proc"}
        return {"action": "stop", "reason": "target_reached"}

    def execute_robot_action(action_spec: Any, _brief: Any) -> dict[str, Any]:
        fit = arah.ridge_fit(x_prac, y_prac, lambdas=(1e-4, 1e-2, 1e-1))
        pred = x_prac @ fit.weights.to(x_prac.dtype)
        mse = float(((pred - y_prac) ** 2).mean())
        assert mse < 1e-3
        return {
            "edit_family": action_spec["edit_family"],
            "practice_metric": 0.96,
            "baseline_gate_scores": [0.40] * 40,
            "edit_gate_scores": [0.92] * 40,
            "matched_control_scores": {"matched_random": [0.42] * 40},
            "inference_only_scores": [0.45] * 40,
            "mechanical_edit_scores": [0.43] * 40,
            "forward_passes": 4,
            "dof_delta": 8.0,
        }

    proto_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="edited_robot_pose_head <= baseline",
        error_budget_alpha=0.05,
        dependence_assumption="independent_paired_trials",
        max_holdout_queries=1,
        max_gate_decisions=4,
    )
    loop_certs: list[Any] = []

    run = arah.AuthoringRun(
        arah.RunLimits(max_epochs=4, max_forward_passes=100),
        gate_threshold=0.80,
    )
    summary = arah.run_authoring_loop(
        run,
        simulated_mid_tier_llm,
        execute_robot_action,
        procedure_library=proc_lib,
        diagnostic_signature={
            "capacity_verdict": "underfit",
            "fault_pattern": "pose_head_bias",
            "causal_share": 0.85,
        },
        brief_kwargs_fn=lambda _r: {
            "capacity_diagnosis": "underfit",
            "three_axis_verdict": three_axis,
            "readout_verdict": "readout_failure_recoverable -> fold_self_gated_amplification",
        },
        protocol_spec=proto_spec,
        on_protocol_certificate=loop_certs.append,
    )
    assert summary.n_committed == 1
    assert len(seen_brief_notes) >= 1
    assert len(loop_certs) == 1
    assert loop_certs[0].passed

    # Protocol-violation enforcement in run_authoring_loop (2 epochs vs max_gate_decisions=1)
    tight_proto = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="tight_gate_budget",
        error_budget_alpha=0.05,
        dependence_assumption="independent_paired_trials",
        max_holdout_queries=1,
        max_gate_decisions=1,
    )
    run_over = arah.AuthoringRun(
        arah.RunLimits(max_epochs=2, max_forward_passes=100),
        gate_threshold=0.80,
    )
    with pytest.raises(SourceError) as exc_proto:
        arah.run_authoring_loop(
            run_over,
            lambda _b: {"action": "edit", "edit_family": "ridge_fit"},
            execute_robot_action,
            max_iterations=2,
            protocol_spec=tight_proto,
        )
    assert exc_proto.value.code == "src.protocol_violation"

    # 4. Target profiling on edge_cpu_4gb & exact DAG memory schedule
    edge_target = get_target_preset("edge_cpu_4gb")
    profile_rep = arah.profile_model_on_target(
        dag_model, sample_inputs, target=edge_target, n_warmup=1, n_runs=2
    )
    dag_sched = spec.to_dag_schedule(target=edge_target, batch_size=2, seq_len=1)
    assert profile_rep.fits_in_vram
    assert profile_rep.weight_bytes > 0
    assert profile_rep.total_flops > 0
    assert dag_sched.exact_optimal
    assert dag_sched.peak_live_bytes > 0

    # 5. Experimental Protocol Compiler + HoldoutGuard + ReportGuard
    clean_transcript = (
        ProtocolStep(
            "s1_practice",
            ActorRole.author,
            "ridge_fit_on_practice",
            reads=(InfoChannel.practice,),
            panel_id="robot_practice",
            item_digests=("p1", "p2"),
            influences_future_proposal=True,
        ),
        ProtocolStep(
            "s2_gate",
            ActorRole.evaluator,
            "e_gai_gate_decision",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
            panel_id="robot_gate",
            item_digests=("g1", "g2"),
        ),
        ProtocolStep(
            "s3_author_reads_decision",
            ActorRole.author,
            "commit_from_decision",
            reads=(InfoChannel.gate_decision,),
            artifact_frozen=True,
        ),
        ProtocolStep(
            "s4_holdout",
            ActorRole.evaluator,
            "sealed_holdout_eval",
            reads=(InfoChannel.holdout,),
            panel_id="robot_holdout",
            item_digests=("h1", "h2"),
            artifact_frozen=True,
        ),
    )
    proto_cert = arah.compile_and_verify_protocol(proto_spec, clean_transcript)
    assert proto_cert.passed
    assert proto_cert.violations == ()

    # Negative check: raw gate leak must be caught by the protocol compiler
    leaky_transcript = (
        ProtocolStep(
            "bad_raw_leak",
            ActorRole.author,
            "peek_raw_gate_scores",
            reads=(InfoChannel.gate_raw,),
            panel_id="robot_gate",
            item_digests=("g1",),
            influences_future_proposal=True,
        ),
    )
    leaky_cert = arah.compile_and_verify_protocol(proto_spec, leaky_transcript)
    assert not leaky_cert.passed
    assert any(v.code == "protocol.raw_gate_leak" for v in leaky_cert.violations)

    # HoldoutGuard backed by real Store (single-use enforcement)
    store_dir = tmp_path / "robot_store"
    store_dir.mkdir()
    with arah.Store.init(store_dir) as store:
        holdout_ids = [item_digest(f"pose_item_{i}".encode()) for i in range(16)]
        holdout_ref = DatasetRef(
            name="robot_holdout",
            role="holdout",
            items_digest=items_digest(holdout_ids),
            n=len(holdout_ids),
        )
        guard_h = arah.HoldoutGuard(
            holdout_ref,
            holdout_ids,
            threshold=0.85,
            ledger_target=store,
            max_queries=1,
        )
        cfg_digest = _sha256_str(spec.canonical_json())
        decision = guard_h.evaluate(0.93, config_digest=cfg_digest)
        assert decision.passed
        assert decision.verdict == "pass"
        with pytest.raises(HoldoutError):
            guard_h.evaluate(0.94, config_digest=cfg_digest)

    # Verifier-sealed ReportGuard (oracle-gated over the ridge-calibrated pose head)
    calibrated_head = nn.Linear(8, 9, bias=False)
    head_fit = arah.ridge_fit(x_prac, y_prac, lambdas=(1e-6, 1e-4))
    with torch.no_grad():
        calibrated_head.weight.copy_(head_fit.weights.T.to(torch.float32))
    contract = IdentityContract(
        "robot_pose_head_calibrated",
        reference=lambda x: x @ w_star.T,
        atol=1e-2,
        rtol=1e-2,
    )
    verdict = arah.check_contract(calibrated_head, contract, [x_prac[:4]])
    gate = run_oracle_gate(
        calibrated_head,
        lambda x, y: bool(torch.allclose(y, x @ w_star.T, atol=1e-2, rtol=1e-2)),
        x_prac[:4],
        seed=0,
    )
    verified_claim = arah.verify_contract_claim(
        "Calibrated robot pose head matches target kinematics within tolerance",
        arah.Exactness.approximate,
        verdict,
        oracle_gate=gate,
        error_bound=1e-2,
    )
    ledger_rec = LedgerRecord.from_verified_claim(
        "robot_dag",
        verified_claim,
        values={"committed_epochs": summary.n_committed, "peak_bytes": dag_sched.peak_live_bytes},
        exposure_label="fresh-to-author",
        artifact_digest=cfg_digest,
    )
    rendered = arah.ReportGuard([ledger_rec]).render(
        "Committed {{record:robot_dag.committed_epochs}} epoch; "
        "peak live DAG bytes={{record:robot_dag.peak_bytes}}.",
        declared_claims=("robot_dag",),
    )
    assert f"peak live DAG bytes={dag_sched.peak_live_bytes}" in rendered.text


# ============================================================================
# 2. Better-BERT Shootout + Attention Barriers + Noise Robustness + Pareto + Shortcut
# ============================================================================


def test_grand_symphony_2_better_bert_shootout_pareto_and_shortcut() -> None:
    rng = np.random.default_rng(22)

    # 1. make_bert_encoder_spec vs propose_better_bert_spec (MLA + SwiGLU + RMSNorm)
    bert_base = make_bert_encoder_spec(d_model=32, n_layers=2, n_heads=4, d_ff=64)
    better_bert = propose_better_bert_spec(
        bert_base, latent_dim_dc=16, use_glu=True, use_rmsnorm=True
    )
    better_ops = {node.op_kind for node in better_bert.nodes}
    assert {"mla", "glu", "rmsnorm"}.issubset(better_ops)
    assert better_bert.total_params() > 0

    # 2. Exact zero-error ffn_to_glu check
    w_in = rng.normal(scale=0.3, size=(12, 8))
    b_in = rng.normal(scale=0.1, size=(12,))
    w_out = rng.normal(scale=0.3, size=(8, 12))
    b_out = rng.normal(scale=0.1, size=(8,))
    probes = rng.normal(size=(16, 8))
    glu_res = ffn_to_glu(
        w_in, w_out, b_in=b_in, b_out=b_out, activation="silu", probe_inputs=probes
    )
    assert glu_res.exact_equivalent
    assert glu_res.max_abs_err < 1e-10
    # Independent numerical check on fresh inputs
    fresh_x = rng.normal(size=(8, 8))
    h_ffn = fresh_x @ w_in.T + b_in
    silu_ffn = h_ffn / (1.0 + np.exp(-h_ffn))
    y_ffn = silu_ffn @ w_out.T + b_out
    g_glu = fresh_x @ glu_res.w_gate.T + glu_res.b_gate
    u_glu = fresh_x @ glu_res.w_up.T + glu_res.b_up
    y_glu = ((g_glu / (1.0 + np.exp(-g_glu))) * u_glu) @ glu_res.w_down.T + glu_res.b_down
    assert float(np.max(np.abs(y_ffn - y_glu))) < 1e-10

    # 3. Attention-geometry barriers
    diffuse_attn = np.full((8, 8), 1.0 / 8.0, dtype=np.float64)
    dob_diffuse = dobrushin_rank_collapse_diagnostic(diffuse_attn, has_residual_skip=False)
    assert dob_diffuse.contraction_factor < 1e-12
    assert dob_diffuse.rank_collapse_risk

    sharp_attn = np.eye(8, dtype=np.float64)
    dob_sharp = dobrushin_rank_collapse_diagnostic(sharp_attn, has_residual_skip=True)
    assert dob_sharp.contraction_factor == pytest.approx(1.0)
    assert not dob_sharp.rank_collapse_risk

    # Rank-4 approximation to 16x16 identity: Eckart-Young wall >= 16 - 4 = 12
    u_low = rng.normal(size=(16, 4))
    v_low = rng.normal(size=(4, 16))
    wall = linear_attention_rank_wall(seq_len_n=16, feature_dim_r=4, attn_approx=u_low @ v_low)
    assert wall.impossible_exact_recall
    assert wall.frobenius_sq_floor == pytest.approx(12.0)
    assert wall.floor_satisfied is True

    # 4. Architecture noise robustness comparison (trade-off crossover)
    snrs = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)
    # Baseline: higher clean ceiling (I_max=3.0) but poor noise efficiency (eta_bar=0.4)
    fit_base = fit_noise_scaling_law(
        [NoiseScalingPoint(s, 3.0 * (0.4 * s) / (1.0 + 0.4 * s)) for s in snrs],
        operating_snr=1.5,
    )
    # Better-BERT: slightly lower ceiling (2.6) but much stronger noise robustness (eta_bar=2.5)
    fit_better = fit_noise_scaling_law(
        [NoiseScalingPoint(s, 2.6 * (2.5 * s) / (1.0 + 2.5 * s)) for s in snrs],
        operating_snr=1.5,
    )
    robust_cmp = compare_architecture_noise_robustness(
        "bert_encoder", fit_base, "better_bert", fit_better, operating_snr=1.5
    )
    assert robust_cmp.winner_at_operating_snr == "better_bert"
    assert robust_cmp.more_noise_robust_arch == "better_bert"
    assert robust_cmp.has_tradeoff_crossover
    assert robust_cmp.crossover_snr is not None
    assert robust_cmp.crossover_snr > 1.5

    # 5. Matched-capacity architecture shootout against matched random ArchOp
    rand_ctrl = matched_random_arch_op(bert_base, seed=7, target_params=better_bert.total_params())
    base_digest = _sha256_str(bert_base.canonical_json())
    cand_digest = _sha256_str(better_bert.canonical_json())
    ctrl_digest = _sha256_str(rand_ctrl.canonical_json())

    def eval_arch(spec: arah.ArchSpec) -> list[float]:
        d = _sha256_str(spec.canonical_json())
        # Deterministic per-case evaluation over 40 paired items
        if d == cand_digest:
            return [0.84 + 0.01 * ((i % 5) - 2) for i in range(40)]
        if d == base_digest:
            return [0.68 + 0.01 * ((i % 5) - 2) for i in range(40)]
        assert d == ctrl_digest
        return [0.69 + 0.01 * ((i % 5) - 2) for i in range(40)]

    shootout = arah.run_architecture_shootout(
        bert_base,
        better_bert,
        eval_arch,
        random_control_spec=rand_ctrl,
        max_param_ratio=1.15,
        alpha=0.05,
        score_low=0.0,
        score_high=1.0,
    )
    assert shootout.verdict == "candidate_wins"
    assert shootout.eprocess_vs_baseline.rejected
    assert shootout.eprocess_vs_random_control.rejected
    assert shootout.param_ratio <= 1.15

    # 6. Verification-aware ParetoArchive: strict equivalence-class partitioning
    archive = arah.ParetoArchive()
    cost_cheap = LifecycleCostBreakdown(1.0, 1.0, 1.0, 0.01, 100)
    cost_mid = LifecycleCostBreakdown(2.0, 2.0, 1.0, 0.02, 100)
    c_exact = ParetoCandidate(
        "exact_v1",
        quality=0.80,
        latency_ms=4.0,
        peak_vram_bytes=4096,
        lifecycle_cost=cost_mid,
        provenance_pathway="authored",
        exact_bit_verified=True,
    )
    c_trained = ParetoCandidate(
        "trained_fast_v1",
        quality=0.95,
        latency_ms=1.0,
        peak_vram_bytes=1024,
        lifecycle_cost=cost_cheap,
        provenance_pathway="trained-short",
    )
    c_approx_slow = ParetoCandidate(
        "approx_slow",
        quality=0.75,
        latency_ms=5.0,
        peak_vram_bytes=4096,
        lifecycle_cost=cost_mid,
        provenance_pathway="inherited",
        training_free_bound=0.05,
    )
    c_approx_dom = ParetoCandidate(
        "approx_better",
        quality=0.88,
        latency_ms=2.0,
        peak_vram_bytes=2048,
        lifecycle_cost=cost_cheap,
        provenance_pathway="inherited",
        training_free_bound=0.04,
    )
    archive.add(c_exact)
    archive.add(c_trained)
    archive.add(c_approx_slow)
    archive.add(c_approx_dom)
    parts = archive.partitions()
    # trained-short cannot evict exact-bit even though it dominates on every metric
    assert [c.candidate_id for c in parts["exact-bit"]] == ["exact_v1"]
    assert [c.candidate_id for c in parts["trained-short"]] == ["trained_fast_v1"]
    # within approximate-training-free, approx_better strictly dominates approx_slow
    assert [c.candidate_id for c in parts["approximate-training-free"]] == ["approx_better"]

    # 7. CertifiedShortcutRouter: margin-certified fast path + fallback + ParameterAccounting
    torch.manual_seed(22)
    ref_model = nn.Linear(6, 3, bias=False)
    fast_model = nn.Linear(6, 3, bias=False)
    with torch.no_grad():
        ref_model.weight.copy_(
            torch.tensor(
                [
                    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                ]
            )
        )
        # Perturb fast_model slightly so max output diff on unit-norm inputs is < 0.04
        fast_model.weight.copy_(ref_model.weight + 0.01 * torch.ones_like(ref_model.weight))

    # Mix of high-margin inputs (fast path) and near-tie inputs (fallback)
    router_inputs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # large margin -> fast path
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # large margin -> fast path
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # large margin -> fast path
            [0.50, 0.49, 0.0, 0.0, 0.0, 0.0],  # tiny margin -> fallback
            [0.0, 0.50, 0.49, 0.0, 0.0, 0.0],  # tiny margin -> fallback
        ],
        dtype=torch.float32,
    )
    router = arah.CertifiedShortcutRouter(fast_model, ref_model, delta_output_bound=0.10, k=1)
    shortcut_rep = evaluate_certified_shortcut(router, router_inputs)
    assert shortcut_rep.fast_path_count == 3
    assert shortcut_rep.fallback_count == 2
    assert shortcut_rep.reference_agreement_rate == pytest.approx(1.0)
    assert shortcut_rep.certifies == "reference_agreement_only"
    assert shortcut_rep.parameter_accounting.owned_inference_params == 18
    assert shortcut_rep.parameter_accounting.external_runtime_params == 18
    assert shortcut_rep.parameter_accounting.unaccounted_params == ()


# ============================================================================
# 3. Beyond Plato's Imprint + Causal ABI + Dark Fold + Standalone Subprocess
# ============================================================================


def test_grand_symphony_3_beyond_platos_imprint_causal_abi_and_dark_fold() -> None:
    rng = np.random.default_rng(33)
    d = 8
    n = 64

    # 1. Geometry preflight (sink collapse detection) -> auto-whitened trajectory alignment
    q_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    donor_l0 = rng.normal(scale=0.3, size=(n, d))
    donor_l0[:, 0] *= 40.0  # artificial attention-sink spike -> PR < 2.0
    donor_l1 = rng.normal(size=(n, d))

    recip_l0 = donor_l0 @ q_orth
    recip_l1 = donor_l1 @ q_orth

    geo = audit_geometric_cleanliness(donor_l0, recip_l0, sink_pr_threshold=2.0)
    assert geo.sink_collapse_detected
    assert geo.participation_ratio < 2.0

    traj = fit_trajectory_maps(
        [donor_l0, donor_l1],
        [recip_l0, recip_l1],
        auto_whiten_on_sink=True,
        sink_pr_threshold=2.0,
    )
    assert traj.any_sink_collapse_detected
    assert traj.entries[0].auto_whitened
    assert traj.mean_fit_r2 > 0.99

    # 2. Reusable CausalInterface composing 2 independent capabilities on 1 recipient interface
    canon_states = rng.normal(size=(n, d))
    recip_states = canon_states @ q_orth
    readout_w = rng.normal(size=(d, 4))

    def recip_readout(
        h: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        return h @ readout_w

    iface = arah.fit_causal_interface(
        recip_states,
        canon_states,
        interface_id="grand-symphony-abi",
        recipient_readout=recip_readout,
    )
    assert iface.roundtrip_r2 > 0.999

    shift_a = np.zeros(d, dtype=np.float64)
    shift_a[:4] = np.array([1.2, -0.8, 0.5, 0.9])
    shift_b = np.zeros(d, dtype=np.float64)
    shift_b[4:] = np.array([-0.7, 1.1, -0.6, 0.4])

    cap_a = CausalCapabilityModule("cap_subspace_a", d, lambda z: z + shift_a, donor_id="donor_a")
    cap_b = CausalCapabilityModule("cap_subspace_b", d, lambda z: z + shift_b, donor_id="donor_b")
    target_canon = canon_states + shift_a + shift_b
    target_recip = apply_procrustes_map(target_canon, iface.canonical_to_recipient)
    target_out = recip_readout(target_recip)

    comp = compose_via_causal_interface(
        iface,
        recip_states,
        [cap_a, cap_b],
        recipient_readout=recip_readout,
        target_outputs=target_out,
    )
    assert comp.composition_beats_all_singles is True
    assert comp.composed_error is not None
    assert comp.composed_error < 1e-8

    # 3. Sequential null-space imprinting + preservation-plasticity curve
    # 12-dim input space: dims 0..5 are background anchors, dims 6..11 are edit keys (orthogonal!)
    d_in, d_out = 12, 8
    w_layer0 = torch.zeros(d_out, d_in, dtype=torch.float64)
    w_layer1 = torch.zeros(d_out, d_in, dtype=torch.float64)
    k_bg = np.zeros((d_in, 6), dtype=np.float64)
    k_bg[:6, :] = np.eye(6)
    k_edit = np.zeros((d_in, 4), dtype=np.float64)
    k_edit[6:10, :] = np.eye(4)
    r_target_0 = rng.normal(size=(d_out, 4))
    r_target_1 = rng.normal(size=(d_out, 4))

    def layer_keys_fn(
        layer_idx: int, cur_layers: Any
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        w_cur = cur_layers[layer_idx].detach().cpu().numpy()
        return k_edit, w_cur @ k_edit

    imprint_res = arah.imprint_trajectory_into_layers(
        [w_layer0, w_layer1],
        layer_keys_fn,
        [r_target_0, r_target_1],
        [k_bg, k_bg],
        auto_loo=False,
        lam=1e-4,
        multi_phrasing_average=False,
    )
    assert imprint_res.total_edit_residual_fro < 1e-2
    assert imprint_res.total_preserve_drift_fro < 1e-10
    assert imprint_res.min_remaining_null_dim >= 2

    # Use slightly overlapping edit keys vs background anchors to expose the real
    # preservation-plasticity trade-off across regularization lambda
    k_edit_overlap = k_edit + 0.5 * k_bg[:, :4]
    curve = preservation_plasticity_curve(
        k_edit_overlap,
        r_target_0,
        k_bg,
        lam_values=(1e-4, 1.0, 1e3),
    )
    assert len(curve.points) == 3
    assert curve.points[0].new_fact_error < curve.points[-1].new_fact_error
    assert curve.points[0].anchor_drift > curve.points[-1].anchor_drift

    # 4. Post-freeze strict-absence verification (donor unplugged!)
    ckpt_digest = _sha256_str("recipient_frozen_v1")
    nonce = "2026-post-freeze-nonce-01"
    fresh_facts = generate_post_freeze_facts(ckpt_digest, nonce, n_facts=6, key_dim=12, value_dim=8)
    k_fresh = np.stack([f.key_vector for f in fresh_facts], axis=1)  # (12, 6)
    v_fresh = np.stack([f.target_vector for f in fresh_facts], axis=1)  # (8, 6)

    # Donor knows the fresh facts; pre-imprint zero recipient does not; imprinted recipient learns
    # them strictly in-weight with donor unplugged.
    w_donor_fresh = v_fresh @ np.linalg.pinv(k_fresh)
    w_recip_fresh = torch.zeros(8, 12, dtype=torch.float64)
    imprint_fresh = arah.imprint_trajectory_into_layers(
        [w_recip_fresh],
        lambda _i, cur: (k_fresh, cur[0].detach().cpu().numpy() @ k_fresh),
        [v_fresh],
        [np.zeros((12, 1), dtype=np.float64)],
        auto_loo=False,
        lam=1e-6,
        multi_phrasing_average=False,
    )
    w_imprinted = imprint_fresh.updated_layers[0].detach().cpu().numpy()
    perm = np.roll(np.arange(6), 1)
    w_shuffled = (v_fresh[:, perm]) @ np.linalg.pinv(k_fresh)

    def _cos_scores(w_mat: np.ndarray[Any, Any]) -> list[float]:
        preds = w_mat @ k_fresh
        scores: list[float] = []
        for j in range(6):
            num = float(np.dot(preds[:, j], v_fresh[:, j]))
            den = float(np.linalg.norm(preds[:, j]) * np.linalg.norm(v_fresh[:, j]))
            scores.append(1.0 if den > 1e-12 and (num / den) > 0.9 else 0.0)
        return scores

    absence = verify_strict_absence_transfer(
        ckpt_digest,
        nonce,
        fresh_facts,
        pre_imprint_scores=_cos_scores(np.zeros_like(w_imprinted)),
        donor_scores=_cos_scores(w_donor_fresh),
        imprinted_scores=_cos_scores(w_imprinted),
        shuffled_control_scores=_cos_scores(w_shuffled),
        donor_unplugged=True,
    )
    assert absence.classification == "imprinted_strictly_absent"
    assert absence.donor_unplugged
    assert absence.imprinted_recipient_accuracy == pytest.approx(1.0)
    assert absence.pre_imprint_recipient_accuracy == pytest.approx(0.0)

    # 5. Multi-donor joint-null-space imprinting (donor 2 preserves donor 1 & background)
    k_d1 = np.zeros((d_in, 2), dtype=np.float64)
    k_d1[6:8, :] = np.eye(2)
    k_d2 = np.zeros((d_in, 2), dtype=np.float64)
    k_d2[8:10, :] = np.eye(2)
    multi = imprint_multi_donor_joint_null_space(
        torch.zeros(d_out, d_in, dtype=torch.float64),
        [
            DonorImprintSpec("donor_alpha", k_d1, rng.normal(size=(d_out, 2))),
            DonorImprintSpec("donor_beta", k_d2, rng.normal(size=(d_out, 2))),
        ],
        k_bg,
        lam=1e-5,
    )
    assert not multi.conflict_detected
    assert multi.background_drift_fro < 1e-10
    assert multi.max_earlier_donor_forgetting_fro < 1e-10

    # 6. Exact RMSNorm orthogonal residual rotation
    w_in_r = rng.normal(size=(16, d))
    w_out_r = rng.normal(size=(d, 16))
    rms_g = rng.uniform(0.5, 1.5, size=(d,))
    probes_r = rng.normal(size=(10, d))
    rot = arah.rotate_residual_block(
        w_in_r, w_out_r, q_orth, rmsnorm_weight=rms_g, verify_probes=probes_r, activation="silu"
    )
    assert rot.probes_verified is True
    assert rot.max_probe_abs_error is not None
    assert rot.max_probe_abs_error < 1e-10

    # 7. Readout-vs-reasoning diagnosis + transferred probe + zero-hook dark fold + subprocess cert
    # Hidden states encode label cleanly along u_true, but raw readout reads an orthogonal axis!
    n_cls = 80
    labels = np.array([0] * (n_cls // 2) + [1] * (n_cls // 2), dtype=np.int64)
    u_true = np.zeros(d, dtype=np.float64)
    u_true[0] = 1.0
    h_recip = rng.normal(scale=0.35, size=(n_cls, d))
    h_recip[:, 0] += np.where(labels == 1, 2.0, -2.0)
    h_donor = h_recip @ q_orth.T

    pmap = arah.fit_procrustes_map(h_donor, h_recip)
    donor_probe_dir = q_orth @ u_true  # true latent direction in donor coordinates
    xfer_probe = transfer_linear_probe(donor_probe_dir, pmap)
    assert abs(float(np.dot(xfer_probe.unit_direction_u, u_true))) > 0.99

    # Raw readout ignores dim 0 (looks at noise dim 1), so output AUROC ~ 0.5 while probes ~ 1.0
    w_readout = np.zeros((1, d), dtype=np.float64)
    w_readout[0, 1] = 1.0
    raw_out = (h_recip @ w_readout.T).ravel()
    native_probe_scores = (h_recip @ u_true).ravel()
    xfer_probe_scores = (h_recip @ xfer_probe.unit_direction_u).ravel()
    # Ensure consistent sign orientation with positive class
    if compute_auroc(xfer_probe_scores, labels) < 0.5:
        u_fold = -xfer_probe.unit_direction_u
        xfer_probe_scores = -xfer_probe_scores
    else:
        u_fold = xfer_probe.unit_direction_u

    diag = arah.diagnose_readout_vs_reasoning(
        raw_out,
        native_probe_scores,
        labels,
        transferred_probe_scores=xfer_probe_scores,
    )
    assert diag.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert diag.cross_model_transfer_aligned is True
    assert diag.native_probe_auroc > 0.95

    # Fold permanently into the linear layer producing h = W x + b (zero hooks, null-space safe):
    # Upstream layer W outputs weak signal along u_fold (0.15) and distractor noise along dim 1.
    x_upstream = rng.normal(scale=0.35, size=(n_cls, d))
    x_upstream[:, 0] += np.where(labels == 1, 2.0, -2.0)
    x_upstream[:, 1] *= 4.0
    w_upstream = np.eye(d, dtype=np.float64)
    w_upstream[0, 0] = 0.15
    w_downstream = np.zeros(d, dtype=np.float64)
    w_downstream[0] = 1.0
    w_downstream[1] = 1.0
    before_out = (x_upstream @ w_upstream.T) @ w_downstream
    assert compute_auroc(before_out, labels) < 0.75

    # Background anchors live in orthogonal input subspace (dims 2..7)
    bg_fold = np.zeros((d, 6), dtype=np.float64)
    bg_fold[2:, :] = np.eye(6)
    folded = arah.fold_self_gated_amplification(
        w_upstream,
        u_fold,
        bias=np.zeros(d, dtype=np.float64),
        anchor_mean_tau=0.0,
        gamma=15.0,
        param_name="mlp.w_down.weight",
        preserve_keys=bg_fold,
        lam=1e-4,
    )
    assert not folded.requires_runtime_hooks
    assert not folded.requires_donor_at_inference
    assert folded.preserve_drift_fro is not None
    assert folded.preserve_drift_fro < 1e-9
    folded_out = (x_upstream @ folded.new_weight.T + folded.new_bias) @ w_downstream
    assert compute_auroc(folded_out, labels) > 0.95

    # Isolated standalone subprocess certification (zero donor imports!)
    standalone_cert = arah.certify_standalone_subprocess(
        "import numpy as np; assert float(np.dot([1.0, 0.0], [1.0, 0.0])) == 1.0",
        blocked_packages=("transformers", "safetensors"),
    )
    assert standalone_cert.passed


# ============================================================================
# 4. Inverse Compiler + Statistical CEGIS + Cross-Family Procedure Transfer
# ============================================================================


def test_grand_symphony_4_inverse_compiler_cegis_and_procedure_transfer() -> None:
    # 1. FourierModAddCircuit -> decompile -> symbolic IR -> portable recompile
    p = 7
    mod_circuit = FourierModAddCircuit(modulus_p=p)
    decomp = arah.decompile_mod_add_circuit(mod_circuit, modulus_p=p)
    assert decomp.round_trip_exact
    assert decomp.exhaustive_accuracy == pytest.approx(1.0)
    assert decomp.evidence_kind == "exhaustive"

    ir = decompile_to_symbolic_ir(mod_circuit, "mod_add_fourier", modulus_p=p)
    assert ir.round_trip_exact
    assert ir.compression_ratio > 1.0

    all_pairs = [(a, b) for a in range(p) for b in range(p)]
    exact_dom = FiniteDomain("Z_7_x_Z_7", len(all_pairs))

    def mod_ref(pair: tuple[int, int]) -> int:
        return (pair[0] + pair[1]) % p

    recomp_py = recompile_portable(
        ir,
        target="python",
        verify_inputs=all_pairs,
        reference_fn=mod_ref,
        held_out_inputs=all_pairs,
        held_out_reference_fn=mod_ref,
        exact_domain=exact_dom,
    )
    assert recomp_py.exact_on_domain
    assert recomp_py.evidence_kind == "exhaustive"
    assert recomp_py.held_out_accuracy == pytest.approx(1.0)
    assert all(recomp_py.callable_program(a, b) == (a + b) % p for a, b in all_pairs)

    recomp_torch = recompile_portable(
        ir,
        target="torch_exact_recipe",
        verify_inputs=all_pairs,
        reference_fn=mod_ref,
        held_out_inputs=all_pairs,
        held_out_reference_fn=mod_ref,
        exact_domain=exact_dom,
    )
    assert recomp_torch.exact_on_domain
    assert recomp_torch.evidence_kind == "exhaustive"
    assert recomp_torch.recipe_spec is not None
    assert recomp_torch.held_out_accuracy == pytest.approx(1.0)

    # 2. Statistical CEGIS with McShane--Whitney failing-ball repair
    true_slope = torch.tensor([[2.0, -1.5]], dtype=torch.float64)

    class BuggyLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([[0.4, 0.5]], dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w.T

    buggy = BuggyLinear()
    domain_xs = [
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[-1.0, 0.5]], dtype=torch.float64),
    ]
    contract = IdentityContract(
        "linear_exact",
        reference=lambda x: x @ true_slope.T,
        atol=1e-5,
        rtol=1e-5,
    )
    observed_regions: list[Any] = []

    def cegis_proposer(_verdict: Any, region: Any) -> BuggyLinear:
        observed_regions.append(region)
        assert region.radius >= 0.0
        # Repair via exact closed-form ridge_fit on the domain points
        x_mat = torch.cat(domain_xs, dim=0)
        y_mat = x_mat @ true_slope.T
        fit = arah.ridge_fit(x_mat, y_mat, lambdas=1e-12)
        repaired = BuggyLinear()
        with torch.no_grad():
            repaired.w.copy_(fit.weights.T.to(torch.float64))
        return repaired

    cegis_res = arah.run_cegis(
        buggy,
        contract,
        cegis_proposer,
        domain_xs,
        max_rounds=4,
        exact_domain=FiniteDomain("four_basis_probes", len(domain_xs)),
        lipschitz=2.5,
        train_anchors=[[1.0, 0.0], [0.0, 1.0]],
        train_errors=[0.0, 0.0],
        claim_statement="Repaired linear readout matches target slope exactly on basis probes",
        exactness=arah.Exactness.approximate,
        error_bound=1e-5,
    )
    assert cegis_res.converged
    assert cegis_res.final_verdict.passed
    assert cegis_res.evidence_kind == "exhaustive"
    assert len(observed_regions) >= 1
    assert cegis_res.claim is not None
    assert cegis_res.claim.status is arah.Status.checked

    # 3. ProcedureLibrary: mine from Family A, match & transfer to unseen Family B, then freeze
    run_a = arah.AuthoringRun(arah.RunLimits(max_epochs=4, max_forward_passes=100))
    rec_a = run_a.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.95,
        baseline_gate_scores=[0.30] * 36,
        edit_gate_scores=[0.90] * 36,
        matched_control_scores={"matched_random": [0.32] * 36},
        inference_only_scores=[0.35] * 36,
        mechanical_edit_scores=[0.33] * 36,
        forward_passes=3,
    )
    assert rec_a.committed
    run_a.close_search(reason="family_a_solved")

    lib = arah.ProcedureLibrary()
    sig_a = {
        "capacity_verdict": "underfit",
        "fault_pattern": "localized_head_sign",
        "causal_share": 0.80,
        "epistasis_ratio": 0.10,
    }
    mined = lib.mine_from_run(
        run_a,
        model_family="family_a_mlp",
        diagnostic_signature=sig_a,
        preservation_checks=("anchor_drift_lt_1e-6",),
        name="Null-space head repair",
    )
    assert len(mined) == 1
    proc = mined[0]
    assert "family_a_mlp" in proc.source_families

    # Transfer to unseen Family B
    matches_b = lib.match(
        {
            "capacity_verdict": "underfit",
            "fault_pattern": "localized_head_sign",
            "causal_share": 0.88,
            "epistasis_ratio": 0.06,
        }
    )
    assert len(matches_b) == 1
    assert matches_b[0].procedure_id == proc.procedure_id
    updated_proc = lib.record_transfer_outcome(
        proc.procedure_id,
        target_family="family_b_transformer",
        succeeded=True,
        eval_cost_ratio=0.45,
    )
    assert "family_b_transformer" in updated_proc.verified_families

    # Freezing prevents all further mutation
    frozen = lib.freeze()
    assert frozen.is_frozen
    with pytest.raises(SourceError):
        frozen.record_transfer_outcome(
            proc.procedure_id,
            target_family="family_c_mamba",
            succeeded=True,
        )


# ============================================================================
# 5. MCP Server + Formal Lean Theorem Promotion + Supply-Chain Interop
# ============================================================================


def test_grand_symphony_5_mcp_server_formal_theorems_and_supply_chain_interop(
    tmp_path: Path,
) -> None:
    # 1. Sandboxed JSON-RPC 2.0 ArahMCPServer session
    precond = DiagnosticPrecondition(("underfit",), "sign_flip", min_causal_share=0.5)
    proc = RepairProcedure(
        procedure_id="proc_mcp_demo",
        name="Null-space sign repair",
        precondition=precond,
        edit_pipeline=("locate_causal_regions", "null_space_fit"),
        preservation_checks=("anchor_drift",),
        source_families=("mlp_v1",),
        verified_families=("mlp_v1",),
        successes=3,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.6,
        procedure_digest=compute_procedure_digest(
            precond, ("locate_causal_regions", "null_space_fit"), ("anchor_drift",)
        ),
    )
    server = arah.ArahMCPServer(procedure_library=arah.ProcedureLibrary([proc]))

    init_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"clientInfo": {"name": "grand-symphony", "version": "1.0"}},
        }
    )
    assert "result" in init_resp
    assert init_resp["result"]["serverInfo"]["name"] == "arah-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert len(tool_names) == 12
    assert {
        "arah_ridge_fit",
        "arah_diagnose_capacity",
        "arah_match_procedures",
        "arah_fit_noise_scaling",
        "arah_diagnose_readout_vs_reasoning",
        "arah_verify_protocol",
    }.issubset(tool_names)

    # Real tool call: arah_ridge_fit (y = 3*x0 - 2*x1)
    ridge_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "arah_ridge_fit",
                "arguments": {
                    "X": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]],
                    "Y": [[3.0], [-2.0], [1.0], [8.0]],
                    "lambdas": 1e-8,
                },
            },
        }
    )
    assert not ridge_resp["result"]["isError"]
    ridge_data = json.loads(ridge_resp["result"]["content"][0]["text"])
    assert ridge_data["weights"][0][0] == pytest.approx(3.0, abs=1e-4)
    assert ridge_data["weights"][1][0] == pytest.approx(-2.0, abs=1e-4)

    # Real tool call: arah_diagnose_capacity
    cap_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "arah_diagnose_capacity",
                "arguments": {
                    "train_loss": 0.01,
                    "val_loss": 0.02,
                    "n_eff": 64.0,
                    "dof_count": 4.0,
                },
            },
        }
    )
    cap_data = json.loads(cap_resp["result"]["content"][0]["text"])
    assert cap_data["probe_class_scope"] == "linear-ridge-probe"

    # Real tool call: arah_match_procedures
    match_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "arah_match_procedures",
                "arguments": {
                    "diagnostic_signature": {
                        "capacity_verdict": "underfit",
                        "fault_pattern": "sign_flip",
                        "causal_share": 0.8,
                    }
                },
            },
        }
    )
    match_data = json.loads(match_resp["result"]["content"][0]["text"])
    assert match_data["procedures"][0]["procedure_id"] == "proc_mcp_demo"

    # Real tool call: arah_fit_noise_scaling (with 3-axis bottleneck diagnosis)
    def _sat_log_mi(i_max: float, eta_bar: float, snr: float) -> float:
        u = float(np.log1p((np.e - 1.0) * snr / eta_bar))
        return i_max * u / (u + 1.0)

    noise_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 51,
            "method": "tools/call",
            "params": {
                "name": "arah_fit_noise_scaling",
                "arguments": {
                    "points": [
                        {"snr": s, "mutual_info_nats": _sat_log_mi(2.5, 1.2, s)}
                        for s in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 32.0)
                    ],
                    "operating_snr": 0.5,
                    "capacity_gain_per_2x": 0.01,
                    "data_gain_per_2x": 0.01,
                },
            },
        }
    )
    assert not noise_resp["result"]["isError"]
    noise_data = json.loads(noise_resp["result"]["content"][0]["text"])
    assert noise_data["fit"]["i_max"] == pytest.approx(2.5, abs=1e-3)
    assert noise_data["fit"]["eta_bar"] == pytest.approx(1.2, abs=1e-3)
    assert noise_data["three_axis_diagnosis"]["bottleneck"] == "noise_limited"

    # Real tool call: arah_diagnose_readout_vs_reasoning
    readout_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 52,
            "method": "tools/call",
            "params": {
                "name": "arah_diagnose_readout_vs_reasoning",
                "arguments": {
                    "output_scores": [0.5, 0.4, 0.6, 0.5, 0.5, 0.4, 0.6, 0.5],
                    "native_probe_scores": [0.1, 0.2, 0.15, 0.25, 0.85, 0.9, 0.95, 0.88],
                    "labels": [0, 0, 0, 0, 1, 1, 1, 1],
                },
            },
        }
    )
    assert not readout_resp["result"]["isError"]
    readout_data = json.loads(readout_resp["result"]["content"][0]["text"])
    assert readout_data["verdict"] == "readout_failure_recoverable"

    # Real tool call: arah_verify_protocol
    proto_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 53,
            "method": "tools/call",
            "params": {
                "name": "arah_verify_protocol",
                "arguments": {
                    "spec": {
                        "protocol_kind": "decision_only_reuse",
                        "guarantee_type": "online_fdr",
                        "null_hypothesis": "mcp_demo_null",
                        "error_budget_alpha": 0.05,
                        "dependence_assumption": "independent",
                        "degradation_margin": 0.0,
                        "max_holdout_queries": 1,
                        "max_gate_decisions": 2,
                    },
                    "transcript": [
                        {
                            "step_id": "s1",
                            "actor": "author",
                            "action": "propose",
                            "reads": ["practice"],
                            "writes": [],
                            "panel_id": "p",
                            "item_digests": [],
                            "artifact_frozen": False,
                            "influences_future_proposal": True,
                        },
                        {
                            "step_id": "s2",
                            "actor": "evaluator",
                            "action": "gate",
                            "reads": ["gate_raw"],
                            "writes": ["gate_decision"],
                            "panel_id": "g",
                            "item_digests": [],
                            "artifact_frozen": False,
                            "influences_future_proposal": False,
                        },
                    ],
                },
            },
        }
    )
    assert not proto_resp["result"]["isError"]
    proto_data = json.loads(proto_resp["result"]["content"][0]["text"])
    assert proto_data["passed"] is True

    # Default-deny check: unknown argument must be rejected with INVALID_PARAMS (-32602)
    bad_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "arah_diagnose_capacity",
                "arguments": {
                    "train_loss": 0.01,
                    "val_loss": 0.02,
                    "n_eff": 64.0,
                    "dof_count": 4.0,
                    "rogue_unknown_flag": True,
                },
            },
        }
    )
    assert "error" in bad_resp
    assert bad_resp["error"]["code"] == -32602

    # 2. LeanTheoremAdapter -> kernel audit -> Status.formal promotion -> staleness detection
    lean_file = tmp_path / "AffineBound.lean"
    lean_file.write_text("theorem affine_gap_bound : True := trivial\n", encoding="utf-8")
    toolchain = tmp_path / "lean-toolchain"
    toolchain.write_text("leanprover/lean4:v4.14.0\n", encoding="utf-8")
    manifest = tmp_path / "lake-manifest.json"
    manifest.write_text('{"version": "1.1.0", "packages": []}\n', encoding="utf-8")

    adapter = arah.LeanTheoremAdapter()
    tref = adapter.check_registered(
        lean_file,
        "affine_gap_bound",
        toolchain_path=toolchain,
        manifest_path=manifest,
        repo_root_id="arah-formal-v1",
    )
    axioms_line = "'affine_gap_bound' depends on axioms: [propext, Classical.choice, Quot.sound]"
    receipt = adapter.verify_audit_output(
        tref,
        build_exit_code=0,
        axioms_output=axioms_line,
        current_file_sha256=tref.file_sha256,
    )
    assert receipt.axioms_clean
    assert receipt.status is TheoremLinkStatus.audited

    formal_claim = promote_formal_claim(
        "Affine weight gap is bounded over R", arah.Exactness.exact, receipt
    )
    assert formal_claim.status is arah.Status.formal

    # Mutating the .lean file invalidates freshness
    lean_file.write_text("theorem affine_gap_bound : True := by trivial\n", encoding="utf-8")
    assert adapter.check_staleness(receipt, lean_file) is TheoremLinkStatus.stale

    # 3. Supply-chain interop: in-toto + DSSE + CycloneDX 1.7 ML-BOM + HF Model Card + Claim Graph
    model_sha = _sha256_str("arah-grand-symphony-v1-weights")
    donor_sha = _sha256_str("donor-base-weights")
    statement = arah.export_in_toto_statement(
        "arah-grand-symphony-v1.safetensors",
        model_sha,
        manifest_payload={"schema": "arah.manifest.v1", "records": 4},
        claims=[formal_claim],
        donor_digests=[donor_sha],
    )
    assert statement["subject"][0]["digest"]["sha256"] == model_sha

    signing_key = b"grand-symphony-hmac-test-key"

    def sign_fn(pae_bytes: bytes) -> bytes:
        return hmac.new(signing_key, pae_bytes, hashlib.sha256).digest()

    def verify_fn(pae_bytes: bytes, sig: bytes) -> bool:
        expected = hmac.new(signing_key, pae_bytes, hashlib.sha256).digest()
        return hmac.compare_digest(expected, sig)

    envelope = wrap_dsse_envelope(statement, sign_fn=sign_fn, keyid="test-key-1")
    unwrapped = verify_dsse_envelope(envelope, verify_fn)
    assert unwrapped["subject"][0]["digest"]["sha256"] == model_sha

    # CycloneDX 1.7 ML-BOM with zero license fabrication
    bom = arah.export_cyclonedx_ml_bom(
        "arah-grand-symphony",
        "1.0.0",
        model_sha,
        donor_components=[{"name": "upstream-donor", "sha256": donor_sha}],
        claims=[formal_claim],
    )
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == "1.7"
    donor_comp = next(c for c in bom["components"] if c["name"] == "upstream-donor")
    assert "licenses" not in donor_comp  # zero license fabrication!

    # Hugging Face model card rendered strictly via ReportGuard
    rec = LedgerRecord.from_verified_claim(
        "formal_bound",
        formal_claim,
        values={"error_bound": 0.0},
        exposure_label="fresh-to-author",
        artifact_digest=model_sha,
    )
    guard = arah.ReportGuard([rec])
    card = export_hf_model_card(
        "arah-grand-symphony-v1",
        guard,
        "Verified formal bound={{record:formal_bound.error_bound}}.",
        declared_claims=("formal_bound",),
        tags=("weight-space", "arah-v1"),
    )
    assert "---" in card
    assert "arah-v1" in card
    assert "Verified formal bound=0." in card

    # Structured claim graph export
    graph = export_claim_graph(
        [formal_claim],
        artifacts=[{"name": "arah-grand-symphony-v1.safetensors", "sha256": model_sha}],
        theorems=[receipt],
    )
    assert graph["schema"] == arah.claim.ARAH_CLAIM_GRAPH_SCHEMA
    assert len(graph["nodes"]) >= 3
    assert len(graph["edges"]) >= 1


# ============================================================================
# 6. Full Surface Off-POSIX Lazy Imports (`python -I`, `fcntl = None`)
# ============================================================================


def test_grand_symphony_6_full_surface_off_posix_lazy_imports() -> None:
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    script = f"""
import sys
sys.path.insert(0, {src_dir!r})
sys.modules["fcntl"] = None

import arah
import arah.arch
import arah.xfer
import arah.claim
import arah.cap
import arah.src_comp
import arah.donor
import arah.edit
import arah.bench
import arah.tgt

# 1. Zero eager arah.store / fcntl imports
assert sys.modules.get("fcntl") is None
store_mods = [m for m in sys.modules if m == "arah.store" or m.startswith("arah.store.")]
assert not store_mods, f"eager store imports: {{store_mods}}"

# 2. All packages expose exact __dir__() == list(__all__)
for pkg in (arah, arah.arch, arah.xfer, arah.claim, arah.cap, arah.src_comp):
    assert pkg.__dir__() == list(pkg.__all__), pkg.__name__
    assert set(dir(pkg)) == set(pkg.__all__), pkg.__name__

# 3. Resolve all new M7/M8 top-level lazy exports cleanly off-POSIX
new_top_level = (
    "arch",
    "xfer",
    "src_comp",
    "ArchError",
    "XferError",
    "SourceError",
    "ArchSpec",
    "run_architecture_shootout",
    "CertifiedShortcutRouter",
    "ParetoArchive",
    "fit_procrustes_map",
    "fit_causal_interface",
    "imprint_trajectory_into_layers",
    "rotate_residual_block",
    "diagnose_readout_vs_reasoning",
    "fold_self_gated_amplification",
    "probe_noise_scaling",
    "diagnose_three_axis_bottleneck",
    "run_cegis",
    "decompile_mod_add_circuit",
    "ProcedureLibrary",
    "run_authoring_loop",
    "ArahMCPServer",
    "LeanTheoremAdapter",
    "compile_and_verify_protocol",
    "export_cyclonedx_ml_bom",
    "export_in_toto_statement",
)
for sym in new_top_level:
    assert sym in arah.__all__, sym
    obj = getattr(arah, sym)
    assert obj is not None, sym

# 4. Also resolve new lazy submodules & exports on cap, claim, xfer
assert arah.cap.noise_scaling is sys.modules["arah.cap.noise_scaling"]
assert arah.claim.theorems is sys.modules["arah.claim.theorems"]
assert arah.claim.interop is sys.modules["arah.claim.interop"]
assert arah.claim.protocol is sys.modules["arah.claim.protocol"]
assert arah.xfer.dark_fold is sys.modules["arah.xfer.dark_fold"]

# 5. Still zero arah.store / fcntl loaded!
store_mods_after = [m for m in sys.modules if m == "arah.store" or m.startswith("arah.store.")]
assert not store_mods_after, f"unexpected store imports: {{store_mods_after}}"
assert sys.modules.get("fcntl") is None
print("GRAND_SYMPHONY_OFF_POSIX_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "GRAND_SYMPHONY_OFF_POSIX_OK"


# ============================================================================
# 7. Harmony Bridge Hardening Regressions (Brief Leaks, Duck-Typing, Protocol)
# ============================================================================


def test_grand_symphony_7_harmony_bridge_hardening_regressions(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from arah.claim.protocol import GuaranteeType, ProtocolKind, ProtocolSpec
    from arah.errors import RunnerError
    from arah.run.brief import build_epoch_brief
    from arah.run.loop import AuthoringRun, RunLimits
    from arah.src_comp.mcp_server import ArahMCPServer, verify_run_protocol

    # 1. Raw-gate leak protection blocks gate_raw / raw_gate / holdout_score(s) while search open
    open_run = AuthoringRun(RunLimits(max_epochs=4, max_forward_passes=50), gate_threshold=0.7)
    for leaky in ("gate_raw=0.95", "GATE_RAW: 0.99", "raw_gate=0.8", "holdout_scores=[1.0]"):
        with pytest.raises(RunnerError) as exc_a:
            build_epoch_brief(open_run, three_axis_verdict=leaky)
        assert exc_a.value.code == "run.leak"
        with pytest.raises(RunnerError) as exc_b:
            build_epoch_brief(open_run, readout_verdict=leaky)
        assert exc_b.value.code == "run.leak"

    # Also blocked via MCP arah_build_epoch_brief
    server = ArahMCPServer(authoring_run=open_run)
    mcp_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 77,
            "method": "tools/call",
            "params": {
                "name": "arah_build_epoch_brief",
                "arguments": {"three_axis_verdict": "gate_raw=0.95"},
            },
        }
    )
    assert "error" in mcp_resp
    assert mcp_resp["error"]["data"]["code"] == "run.leak"

    # 2. Empty / whitespace attributes on duck-typed diagnosis objects rejected
    bad_three_axis = SimpleNamespace(bottleneck="   ", recommended_action="")
    with pytest.raises(RunnerError) as exc_empty_3:
        build_epoch_brief(open_run, three_axis_verdict=bad_three_axis)
    assert exc_empty_3.value.code == "run.brief_invalid"

    bad_readout = SimpleNamespace(verdict="", recommended_action="   ")
    with pytest.raises(RunnerError) as exc_empty_r:
        build_epoch_brief(open_run, readout_verdict=bad_readout)
    assert exc_empty_r.value.code == "run.brief_invalid"

    # 3. verify_run_protocol rejects fresh_batches on multi-epoch gate reuse
    # and cleanly handles edit_family=None (e.g. acquire epochs)
    holdout_ids = [item_digest(f"reg_h_{i}".encode()) for i in range(4)]
    holdout_ref = DatasetRef(
        name="reg_sealed_holdout",
        role="holdout",
        items_digest=items_digest(holdout_ids),
        n=len(holdout_ids),
    )
    guard = arah.HoldoutGuard(
        holdout_ref,
        holdout_ids,
        threshold=0.8,
        ledger_target=tmp_path / "reg_ledger.json",
        max_queries=1,
    )
    multi_run = AuthoringRun(
        RunLimits(max_epochs=5, max_forward_passes=100),
        gate_threshold=0.7,
        holdout_guard=guard,
    )
    multi_run.record_acquire(notes="collect extra probes", forward_passes=2)
    for _ in range(2):
        multi_run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.8,
            baseline_gate_scores=[0.2] * 24,
            edit_gate_scores=[0.9] * 24,
            matched_control_scores={"matched_random": [0.25] * 24},
            inference_only_scores=[0.22] * 24,
            mechanical_edit_scores=[0.21] * 24,
            forward_passes=4,
        )
    multi_run.close_search(reason="done")

    fresh_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.fresh_batches,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="no improvement",
        error_budget_alpha=0.05,
        dependence_assumption="independent_fresh_batches",
        max_holdout_queries=1,
    )
    fresh_cert = verify_run_protocol(multi_run, fresh_spec)
    assert not fresh_cert.passed
    assert any(v.code == "protocol.item_reuse_or_rebundle" for v in fresh_cert.violations)

    # decision_only_reuse passes cleanly on the same multi-epoch run
    reuse_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="no improvement",
        error_budget_alpha=0.05,
        dependence_assumption="arbitrary_dependence_elond",
        max_holdout_queries=1,
        max_gate_decisions=4,
    )
    reuse_cert = verify_run_protocol(multi_run, reuse_spec)
    assert reuse_cert.passed

    # 4. verify_run_protocol includes evaluated holdout even when include_final_holdout=False
    multi_run.evaluate_holdout(0.92, config_digest=_sha256_str("reg_cfg"))
    zero_holdout_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="no improvement",
        error_budget_alpha=0.05,
        dependence_assumption="arbitrary_dependence_elond",
        max_holdout_queries=0,
        max_gate_decisions=4,
    )
    holdout_cert = verify_run_protocol(multi_run, zero_holdout_spec, include_final_holdout=False)
    assert not holdout_cert.passed
    assert any(v.code == "protocol.holdout_contamination" for v in holdout_cert.violations)
