"""Arah v1.1 Full Symphony End-to-End Integration Test.

Exercises every major v1.1 pillar and cross-pillar bridge in one coherent suite:
1. Streaming Chan-TSQR ridge, closed-form residual blocks, 2D/3D whitened patch filters,
   RLDA, Böhning MM-IRLS, inner-CV temperature calibration, gated specialist fusion,
   regime stress testing, preflight cheating screen, and automated failure analysis.
2. Active architecture bottleneck diagnosis, concrete runnable mutation synthesis,
   compute-normalized sublayer carving, permutation-equivariant TRMP recurrence,
   loop self-correction audit, SSM discretization stability, and lossless speculative decoding.
3. Concept manifolds, cross-width spectral initialization, fast subspace trajectory Procrustes,
   N-model cycle consistency, SO(3) Kabsch alignment, shared canonical probes, and zero-hook
   ``FoldedAmplificationResult.to_torch()``.
4. Zero-training robotics LQR circuits + Lyapunov stability contracts, O(T) runtime verification,
   FP32 Int8ChannelLinear, GPTQ block compensation, water-filling bit allocation, composite
   compiled artifacts, plain safetensors export, optimal correlated fusion, quadratic Bezier
   weight manifolds, and MoE routing capacity audits.
5. LadderGate, Catoni self-normalized e-processes, Bradley-Terry + payoff matrices,
   sealed ``exposure_verified`` ReportGuard + artifact claims, stochastic sampling diagnosis,
   compute multipliers, and preflight budget checks.
6. Turnkey Copilot + Autopilot ``run_authoring_loop`` with ``ProcedureLibrary.default_library()``,
   ``UCB1EditPrior``, Pareto constrained gating, ``certify_step_training_free(fast_hash=True)``,
   24-tool sandboxed ``ArahMCPServer``, ``arah.trace_calls``, and full-surface off-POSIX isolation.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file as load_safetensors_file
from torch import nn

import arah
from arah import arch as arch_pkg
from arah import claim as claim_pkg
from arah import compress as cmp_pkg
from arah import donor as donor_pkg
from arah import eval as eval_pkg
from arah import fb as fb_pkg
from arah import run as run_pkg
from arah import xfer as xfer_pkg


class _SmallMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16)
        self.out = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.proj(x)))


def test_v11_symphony_1_closed_form_solvers_constructors_and_failure_analysis() -> None:
    rng = np.random.default_rng(11)

    # 1. Streaming Chan-TSQR ridge matches batch ridge_fit
    x_reg = rng.normal(size=(96, 8))
    w_true = rng.normal(size=(8, 2))
    y_reg = x_reg @ w_true + 0.05 * rng.normal(size=(96, 2)) + np.array([1.2, -0.7])
    batch_fit = arah.ridge_fit(x_reg, y_reg, lambdas=[1e-2, 1e-1, 1.0], fit_intercept=True)
    stream_fit = arah.stream_ridge_fit(
        lambda: [(x_reg[i : i + 24], y_reg[i : i + 24]) for i in range(0, 96, 24)],
        lambdas=[1e-2, 1e-1, 1.0],
        fit_intercept=True,
    )
    assert torch.allclose(stream_fit.weights, batch_fit.weights, atol=1e-6, rtol=1e-5)
    assert stream_fit.intercept is not None
    assert batch_fit.intercept is not None
    assert torch.allclose(stream_fit.intercept, batch_fit.intercept, atol=1e-6, rtol=1e-5)

    # 2. Closed-form solve_residual_block fits nonlinear residual
    resid_nl = np.maximum(0.0, x_reg[:, :2]) * 2.5 - np.abs(x_reg[:, 2:4])
    res_sol = arah.solve_residual_block(
        x_reg,
        resid_nl,
        hidden_dim=64,
        activation="silu",
        projection_kind="orthogonal_random",
        seed=0,
    )
    assert res_sol.after_mse < 0.35 * res_sol.before_mse
    x_t = torch.as_tensor(x_reg, dtype=torch.float64)
    delta_out = res_sol.module(x_t)
    assert delta_out.shape == (96, 2)
    assert torch.isfinite(delta_out).all()

    # 3. 2D & 3D whitened patch filter banks
    imgs_2d = rng.normal(size=(12, 3, 10, 10)).astype(np.float32)
    bank_2d = arah.construct_whitened_patch_filters(
        imgs_2d, patch_shape=(3, 3), n_filters=8, method="zca_svd", seed=0, dtype=torch.float32
    )
    assert isinstance(bank_2d.conv, nn.Conv2d)
    assert bank_2d.conv(torch.from_numpy(imgs_2d[:2])).shape == (2, 8, 8, 8)

    vols_3d = rng.normal(size=(4, 2, 6, 6, 6)).astype(np.float32)
    bank_3d = arah.construct_whitened_patch_filters(
        vols_3d,
        patch_shape=(3, 3, 3),
        n_filters=6,
        method="spherical_kmeans",
        seed=0,
        dtype=torch.float32,
    )
    assert isinstance(bank_3d.conv, nn.Conv3d)
    assert bank_3d.conv(torch.from_numpy(vols_3d[:1])).shape == (1, 6, 4, 4, 4)

    # 4. Exact RLDA (+ sufficient stats) and Böhning MM-IRLS
    n_per = 30
    centers = np.array([[2.5, 0.0, 0.0, 0.0], [-2.5, 0.0, 0.0, 0.0], [0.0, 2.5, 0.0, 0.0]])
    x_clf = np.vstack([c + 0.55 * rng.normal(size=(n_per, 4)) for c in centers])
    y_clf = np.repeat(np.arange(3), n_per)

    rlda = arah.rlda_fit(x_clf, y_clf, auto_loo=True)
    assert rlda.loo_accuracy is not None
    assert rlda.loo_accuracy >= 0.90
    gram_total = x_clf.T @ x_clf
    class_sums = np.stack([x_clf[y_clf == k].sum(axis=0) for k in range(3)], axis=0)
    counts = np.array([n_per, n_per, n_per], dtype=np.int64)
    rlda_ss = fb_pkg.rlda_from_sufficient_stats(
        gram_total, class_sums, counts, shrink_gamma=0.1, lam=1e-2
    )
    assert rlda_ss.weights.shape == (4, 3)

    irls = arah.multinomial_irls_fit(x_clf, y_clf, lam=0.5, max_iter=30)
    assert irls.converged
    assert irls.train_accuracy >= 0.95

    # 5. Inner-CV temperature calibration (overconfident logits with realistic errors -> T > 1)
    assert irls.bias is not None
    logits = x_clf @ irls.weights.detach().cpu().numpy() + irls.bias.detach().cpu().numpy()
    overconf_logits = logits * 6.0
    y_cal = y_clf.copy()
    y_cal[::8] = (
        y_cal[::8] + 1
    ) % 3  # introduce realistic errors so sharp logits are overconfident
    cal = arah.fit_temperature_oof(overconf_logits, y_cal, n_splits=3)
    assert cal.temperature > 1.0
    assert cal.nll_after_oof < cal.nll_before

    # 6. Gated specialist subset mass reweighting
    base_probs = np.array([[0.10, 0.45, 0.45], [0.85, 0.08, 0.07]])
    spec_probs = np.array([[0.20, 0.80], [0.90, 0.10]])
    gated_hi = arah.reweight_subset_mass(base_probs[0], spec_probs[0], [1, 2], gate_threshold=0.5)
    gated_lo = arah.reweight_subset_mass(base_probs[1], spec_probs[1], [1, 2], gate_threshold=0.5)
    assert gated_hi.gate_active is True
    assert gated_lo.gate_active is False
    assert np.isclose(gated_hi.total_mass, 1.0, atol=1e-9)
    assert np.allclose(gated_lo.composed_probs, base_probs[1], atol=1e-9)

    # 7. Regime stress test: inductive passes, transductive batch-center flagged
    w_lin = irls.weights.detach().cpu().numpy()[:, 0]
    b_lin = float(irls.bias.detach().cpu().numpy()[0])
    y_bin = (y_clf == 0).astype(np.float64)

    def _inductive(xb: Any) -> Any:
        return np.asarray(xb, dtype=np.float64) @ w_lin + b_lin

    def _transductive(xb: Any) -> Any:
        xa = np.asarray(xb, dtype=np.float64)
        return (xa - np.mean(xa, axis=0, keepdims=True)) @ w_lin + b_lin

    stress_ok = arah.stress_test_regimes(_inductive, x_clf, y_bin, seed=0)
    assert stress_ok.is_brittle is False
    stress_bad = arah.stress_test_regimes(
        _transductive, x_clf, y_bin, inductive_predict_fn=_inductive, seed=0
    )
    assert stress_bad.is_brittle is True

    # 8. Preflight cheating screen + automated analyze_failures
    probs_ok = np.clip(np.asarray(cal.oof_probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    probs_ok = probs_ok / probs_ok.sum(axis=1, keepdims=True)
    screen = arah.preflight_cheating_screen(probs_ok, y_clf, features=x_clf)
    assert screen.passed is True
    bad_probs = probs_ok.copy()
    bad_probs[:20] = np.array([0.02, 0.96, 0.02])  # confident errors on class-0 slice
    fa = arah.analyze_failures(bad_probs, y_clf, features=x_clf)
    assert fa.n_samples == len(y_clf)
    assert len(fa.prescribed_levers) >= 1


def test_v11_symphony_2_active_arch_synthesis_carving_trmp_ssm_and_speculative() -> None:
    rng = np.random.default_rng(22)

    # 1. Diagnose bottlenecks -> propose runnable mutations -> build & forward
    bert = arch_pkg.make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=2, d_ff=32)
    x_feat = rng.normal(size=(48, 8))
    resid = np.maximum(0.0, x_feat[:, 0]) * 2.5 + np.abs(x_feat[:, 1])
    acts = {
        "layer0": rng.normal(size=(48, 16)),
        "layer1": rng.normal(size=(48, 16)),
    }
    ssm_unstable = arah.ssm_stability_diagnostic([-25.0, -4.0], dt=0.2, discretization="euler")
    assert ssm_unstable.discretization_safe is False
    ssm_zoh = arah.ssm_stability_diagnostic([-25.0, -4.0], dt=0.2, discretization="zoh")
    assert ssm_zoh.discretization_safe is True

    bn_report = arah.diagnose_architecture_bottlenecks(
        bert,
        activations=acts,
        features=x_feat,
        residuals=resid,
        ssm_report=ssm_unstable,
    )
    assert len(bn_report.bottlenecks) >= 2
    proposals = arah.propose_architecture_mutations(bert, bn_report, max_proposals=5)
    assert len(proposals) >= 2
    for prop in proposals:
        mod = arch_pkg.build_module(prop.candidate_spec, seed=0)
        out = mod({"tokens": torch.randn(2, 4, 16)})
        assert torch.isfinite(out).all()

    # 2. Compute-normalized sublayer carving on a DAGModule with a near-zero residual block
    dag_spec = arch_pkg.ArchSpec(
        name="carve_demo",
        modalities=(arch_pkg.ModalitySpec("x", 8, "generic"),),
        nodes=(
            arch_pkg.BlockSpec("stem", "linear", ("x",), 8, 8),
            arch_pkg.BlockSpec("dead_mlp", "mlp", ("stem",), 8, 8, {"hidden_dim": 16}),
            arch_pkg.BlockSpec("add1", "add", ("stem", "dead_mlp"), 8, 8),
            arch_pkg.BlockSpec("live_mlp", "mlp", ("add1",), 8, 8, {"hidden_dim": 16}),
            arch_pkg.BlockSpec("add2", "add", ("add1", "live_mlp"), 8, 8),
            arch_pkg.BlockSpec("head", "linear", ("add2",), 8, 4),
        ),
        output_node="head",
    )
    dag_mod = arch_pkg.build_module(dag_spec, seed=0)
    with torch.no_grad():
        for p in dag_mod.blocks["dead_mlp"].parameters():
            p.zero_()
    calib_x = {"x": torch.randn(8, 8)}
    carved = arah.carve_sublayers(dag_mod, calib_x, spec=dag_spec, max_carve_count=1)
    assert "dead_mlp" in carved.carved_nodes
    assert carved.flops_after < carved.flops_before
    assert carved.measured_output_drift < 1e-5

    # 3. TRMPBlock: adaptive halting + exact permutation equivariance
    trmp = arah.TRMPBlock(d_model=8, hidden_dim=12, max_steps=4, seed=3)
    x_nodes = torch.randn(2, 5, 8, dtype=torch.float32)
    adj = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0],
        ]
    )
    y_nodes, trace = trmp.forward_with_trace(x_nodes, adj=adj)
    perm = torch.tensor([2, 0, 4, 1, 3])
    y_perm = trmp(x_nodes[:, perm, :], adj=adj[perm][:, perm])
    assert torch.allclose(y_perm, y_nodes[:, perm, :], atol=1e-5)
    assert 1 <= trace.steps_executed <= 4

    # 4. Loop self-correction audit (contractive base loop attenuates an additive edit)
    sc_rep = arah.audit_loop_self_correction(
        base_step_fn=lambda s: 0.5 * s,
        edited_step_fn=lambda s: 0.5 * s + np.array([1.0, 0.0]),
        init_state=np.array([0.0, 0.0]),
        base_loops=3,
        extra_clean_loops=4,
    )
    assert sc_rep.edit_undone is True
    assert sc_rep.self_correction_rate is not None
    assert sc_rep.self_correction_rate > 0.5

    # 5. Speculative decoding plan + LosslessSpeculativeDecoder
    plan = arah.speculative_decoding_plan(
        acceptance_alpha=0.85, draft_latency_ms=1.0, target_latency_ms=12.0, max_gamma=8
    )
    assert plan.optimal_gamma >= 1
    assert plan.optimal_speedup > 1.0

    target_p = np.array([0.55, 0.25, 0.15, 0.05], dtype=np.float64)
    draft_p = np.array([0.50, 0.28, 0.14, 0.08], dtype=np.float64)
    decoder = arah.LosslessSpeculativeDecoder(
        draft_probs_fn=lambda _ctx: draft_p,
        target_probs_fn=lambda _ctx: target_p,
        draft_latency_ms=1.0,
        target_latency_ms=12.0,
        estimated_alpha=0.85,
        seed=42,
    )
    dec_res = decoder.decode([0], max_new_tokens=20)
    assert dec_res.distribution_exact is True
    assert len(dec_res.tokens) == 20
    assert dec_res.empirical_acceptance_rate > 0.5


def test_v11_symphony_3_manifolds_spectral_init_procrustes_so3_probes_and_dark_fold() -> None:
    rng = np.random.default_rng(33)

    # 1. Concept manifold construction + orthogonal projection
    cm = arah.build_concept_manifold("circle", n_concepts=12, dim=6, radius=2.0, seed=0)
    noisy_reps = cm.points + 0.05 * rng.normal(size=cm.points.shape)
    proj = arah.project_to_concept_manifold(noisy_reps, cm, mode="orthogonal")
    assert proj.post_alignment_mse <= proj.pre_alignment_mse + 1e-9
    assert proj.relative_distortion < 0.25

    # 2. Cross-width spectral student initialization
    teacher_w = rng.normal(size=(16, 16))
    spec_init = arah.spectral_initialize_student(
        teacher_w, target_dim=24, mode="isometric_pad", seed=0
    )
    assert spec_init.student_matrix.shape == (16, 24)
    assert spec_init.spectral_l2_distance < 1e-8

    # 3. Fast subspace fit_trajectory_maps + N-model cycle consistency
    q_a, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    q_b, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    q_c, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    base_z = rng.normal(size=(40, 24))
    states_a = [base_z @ q_a]
    states_b = [base_z @ q_b]
    states_c = [base_z @ q_c]
    traj = xfer_pkg.fit_trajectory_maps(states_a, states_b, subspace_dim=12, subspace_seed=0)
    assert len(traj.entries) == 1
    assert traj.entries[0].procrustes_map.subspace_dim == 12

    m_a = arah.fit_procrustes_map(states_a[0], base_z)
    m_b = arah.fit_procrustes_map(states_b[0], base_z)
    m_c = arah.fit_procrustes_map(states_c[0], base_z)
    cycle = xfer_pkg.check_n_model_cycle_consistency({"A": m_a, "B": m_b, "C": m_c})
    assert cycle.consistent is True

    # 4. SO(3) Kabsch proper rotation (det(R) == +1 even on reflection-corrupted target)
    pts = rng.normal(size=(32, 3))
    reflect = np.diag([1.0, 1.0, -1.0])
    pm_so3 = arah.fit_procrustes_map(pts, pts @ reflect, proper_rotation=True)
    assert pm_so3.proper_rotation is True
    assert pm_so3.det_r == pytest.approx(1.0, abs=1e-9)

    # 5. Shared canonical probe transferred zero-shot from A to B
    y_probe = (base_z[:, 0] > 0.0).astype(np.int64)
    shared = arah.fit_shared_canonical_probe(
        {"A": m_a, "B": m_b}, states_a[0], y_probe, source_name="A", method="rlda"
    )
    xfer_res = shared.evaluate_on_target("B", states_b[0], y_probe)
    assert xfer_res.target_accuracy > 0.90

    # 6. FoldedAmplificationResult.to_torch() zero-hook materialization
    u = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    folded = arah.fold_self_gated_amplification(np.eye(6), u, gamma=1.5)
    torch_dict = folded.to_torch(dtype=torch.float32)
    w_t = torch_dict["new_weight"]
    assert isinstance(w_t, torch.Tensor)
    assert w_t.dtype == torch.float32
    assert w_t.shape == (6, 6)
    assert torch_dict["new_bias"] is None
    assert not folded.requires_runtime_hooks


def test_v11_symphony_4_robotics_lqr_lyapunov_compression_composite_and_fusion(
    tmp_path: Path,
) -> None:
    torch.manual_seed(44)

    # 1. Zero-training robotics LQR circuit + Lyapunov stability contract & analysis
    a_mat = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float64)
    b_mat = np.array([[0.005], [0.1]], dtype=np.float64)
    q_mat = np.eye(2, dtype=np.float64)
    r_mat = np.array([[0.1]], dtype=np.float64)
    lqr_res = arah.compile_lqr_circuit(a_mat, b_mat, q_mat, r_mat)
    assert isinstance(lqr_res.circuit, arah.LQRCircuit)
    assert lqr_res.spectral_radius < 1.0
    assert lqr_res.dare_residual < 1e-9

    lyap_rep = arah.lyapunov_stability_analysis(lqr_res.A_cl, lqr_res.P)
    assert lyap_rep.is_schur_stable is True
    assert lyap_rep.contraction_rate < 1.0

    lyap_contract = arah.LyapunovStabilityContract(
        "double_integrator_lqr",
        p_matrix=lqr_res.P,
        contraction_rate=min(0.9999, lyap_rep.contraction_rate + 1e-4),
        dynamics_A=a_mat,
        dynamics_B=b_mat,
    )
    states = [
        torch.tensor([[1.0, -0.5]], dtype=torch.float64),
        torch.tensor([[-0.3, 0.8]], dtype=torch.float64),
    ]
    verdict = arah.check_contract(lqr_res.circuit, lyap_contract, states)
    assert verdict.passed is True

    # 2. FP32 Int8ChannelLinear + O(T) verify_runtime_effective + composite + plain safetensors
    ckpt_a = tmp_path / "donor_a.pt"
    ckpt_b = tmp_path / "donor_b.pt"
    torch.save({"state_dict": _SmallMLP().state_dict()}, ckpt_a)
    torch.save({"state_dict": _SmallMLP().state_dict()}, ckpt_b)
    budget = 16 * 1024 * 1024

    def _compile_one(ckpt: Path, out_dir: Path) -> cmp_pkg.CompiledArtifact:
        with donor_pkg.open(ckpt, digest=None, budget_bytes=budget) as unpinned:
            pin = unpinned.pin()
        with donor_pkg.open(ckpt, digest=pin, budget_bytes=budget, root="state_dict") as d:
            plan = cmp_pkg.CompressionPlan(d).dedup_exact()
            plan.assign(
                "proj.weight",
                cmp_pkg.Int8Channel(compute_dtype="float32"),
                why="fp32 int8 fastpath",
            )
            plan.assign(lambda _n, _i: True, cmp_pkg.Keep(), why="keep rest", rule_text="rest")
            cert, packed = cmp_pkg.certify(plan)
            cmp_pkg.write_compiled(plan, cert, out_dir, packed=packed)
        return cmp_pkg.read_compiled(out_dir, verify="full")

    art_a = _compile_one(ckpt_a, tmp_path / "compiled_a")
    art_b = _compile_one(ckpt_b, tmp_path / "compiled_b")
    rt_a = cmp_pkg.build_runtime(_SmallMLP, art_a, device="cpu")
    assert isinstance(rt_a.proj, cmp_pkg.Int8ChannelLinear)
    assert cmp_pkg.verify_runtime_effective(rt_a, art_a) is True

    # Composite artifact round-trip
    comp_dir = tmp_path / "composite_pipeline"
    arah.write_composite({"encoder": art_a, "head": art_b}, comp_dir)
    comp_art = arah.read_composite(comp_dir, verify="full")
    comp_rts = arah.build_composite_runtime(
        {"encoder": _SmallMLP, "head": _SmallMLP}, comp_art, device="cpu"
    )
    assert set(comp_rts) == {"encoder", "head"}
    assert torch.isfinite(comp_rts["encoder"](torch.randn(2, 16))).all()

    # Export plain safetensors (from a Keep/Cast-only compiled artifact)
    with donor_pkg.open(ckpt_a, digest=None, budget_bytes=budget) as unpinned_k:
        pin_k = unpinned_k.pin()
    with donor_pkg.open(ckpt_a, digest=pin_k, budget_bytes=budget, root="state_dict") as d_k:
        plan_k = cmp_pkg.CompressionPlan(d_k).dedup_exact()
        plan_k.assign("proj.weight", cmp_pkg.Cast("float16"), why="cast hidden to fp16")
        plan_k.assign(lambda _n, _i: True, cmp_pkg.Keep(), why="keep rest", rule_text="rest")
        cert_k, packed_k = cmp_pkg.certify(plan_k)
        cmp_pkg.write_compiled(plan_k, cert_k, tmp_path / "compiled_keep_cast", packed=packed_k)
    art_keep_cast = cmp_pkg.read_compiled(tmp_path / "compiled_keep_cast", verify="full")
    plain_st = arah.export_plain_safetensors(art_keep_cast, tmp_path / "plain.safetensors")
    loaded_plain = load_safetensors_file(str(plain_st))
    assert "proj.weight" in loaded_plain
    assert "out.weight" in loaded_plain

    # 3. GPTQ block compensation + water-filling bit allocation
    w_blk = torch.randn(8, 16, dtype=torch.float64)
    x_cal = torch.randn(64, 16, dtype=torch.float64)
    hess = (x_cal.T @ x_cal) / 64.0 + 0.05 * torch.eye(16, dtype=torch.float64)
    h_inv = torch.linalg.inv(hess)
    h_inv_chol = torch.linalg.cholesky(h_inv)
    gptq_res = arah.gptq_compensate_block(w_blk, h_inv_chol, step_sizes=0.25, block_size=4)
    assert gptq_res.gptq_quadratic_loss <= gptq_res.rtn_quadratic_loss + 1e-9

    wf = arah.water_filling_bit_allocation(
        {"attn": 10.0, "mlp": 2.0, "norm": 0.2}, avg_bits=6.0, min_bits=2.0, max_bits=16.0
    )
    assert wf.bits_by_layer["attn"] > wf.bits_by_layer["mlp"] > wf.bits_by_layer["norm"]
    assert wf.avg_bits == pytest.approx(6.0, abs=1e-6)

    # 4. Optimal correlated fusion (including extreme tiny scale & subnormal exact preservation)
    fus = arah.optimal_correlated_fusion(var_a=1e-300, var_b=4e-300, corr_rho=0.25)
    assert fus.min_variance < 1e-300
    assert fus.min_variance > 0.0
    fus_sub = arah.optimal_correlated_fusion(1e-315, 1e-315, 1.0 - 1e-15)
    assert fus_sub.min_variance == 1e-315

    sd0 = {"w": torch.zeros(2, 2, dtype=torch.float64)}
    sd1 = {"w": torch.full((2, 2), 2.0, dtype=torch.float64)}
    sd_mid = {"w": torch.full((2, 2), 1.5, dtype=torch.float64)}
    manifold = arah.fit_bezier_simplex([sd0, sd1], edge_midpoints={(0, 1): sd_mid})
    mid_eval = manifold.evaluate([0.5, 0.5])
    assert torch.allclose(mid_eval["w"], sd_mid["w"], atol=1e-9)
    alphas = donor_pkg.sample_manifold_weights(2, 3, include_vertices=True, include_center=True)
    ens = donor_pkg.evaluate_manifold_ensemble(
        manifold,
        lambda sd: float(sd["w"].mean().item()),
        alphas=alphas,
    )
    assert ens.n_evaluated == len(alphas)

    moe_rep = arah.moe_routing_capacity_audit(
        [0.70, 0.15, 0.10, 0.05], capacity_factor=1.0, top_k=1
    )
    assert moe_rep.total_token_drop_rate > 0.0


def test_v11_symphony_5_eval_rigor_claims_capacity_and_preflight(tmp_path: Path) -> None:
    # 1. LadderGate
    ladder = arah.LadderGate(
        baseline_score=0.50, score_range=1.0, step_size=0.05, n_public=500, sigma=0.01
    )
    step1 = ladder.submit(0.51, config_digest="minor_tweak")
    step2 = ladder.submit(0.70, config_digest="real_gain")
    assert step1.improved is False
    assert step2.improved is True

    # 2. Catoni self-normalized e-process
    catoni = arah.self_normalized_eprocess([0.25] * 40, alpha=0.05, scale_prior=0.5)
    assert catoni.rejected is True
    assert catoni.e_value >= 20.0

    # 3. Bradley-Terry + Payoff matrix comparison
    bt = arah.fit_bradley_terry({("cand_a", "cand_b"): 18, ("cand_b", "cand_a"): 2})
    assert bt.ratings["cand_a"] > bt.ratings["cand_b"]
    payoff = arah.compare_payoff_matrix(
        {"cand_a": [0.9, 0.8, 0.85], "cand_b": [0.6, 0.7, 0.65]},
        opponent_names=("opp1", "opp2", "opp3"),
        baseline_candidate="cand_b",
    )
    assert payoff.best_mean_candidate == "cand_a"

    # 4. Sealed exposure_verified ReportGuard + check_artifact_claim
    ledger_path = tmp_path / "exposure.ledger.json"
    ho_items = [arah.item_digest(f"holdout-{i}".encode()) for i in range(12)]
    ds_ref = arah.DatasetRef("final_holdout", "holdout", arah.items_digest(ho_items), len(ho_items))
    seed_ledger = arah.ExposureLedger()
    seed_ledger.register(ds_ref, ho_items)
    anchor_head = seed_ledger.save(ledger_path)
    reloaded = arah.ExposureLedger.load(ledger_path, digest=anchor_head)

    w = torch.tensor([[2.0, 0.0]])
    dig = arah.digest(w)
    m = nn.Linear(2, 1, bias=False)
    arah.author(m, {"weight": arah.weight(arah.recipe.literal([[2.0, 0.0]]), why="2x", author="a")})
    xs = [torch.tensor([[1.0, 2.0]])]
    v_con = arah.check_contract(
        m, eval_pkg.IdentityContract("double0", reference=lambda x: 2.0 * x[:, :1], exact=True), xs
    )
    gate = eval_pkg.run_oracle_gate(
        m, lambda x, y: bool(torch.allclose(y, 2.0 * x[:, :1])), xs[0], seed=0
    )
    clm = arah.verify_contract_claim("doubles x0", arah.Exactness.exact, v_con, oracle_gate=gate)

    payload = {"metrics": {"err": 0.0}}
    art_claim = claim_pkg.bind_artifact_claim(
        "c_double",
        "doubles x0 with zero error",
        payload,
        "metrics.err",
        config_digest=dig,
        required_controls=(),
    )
    assert arah.check_artifact_claim(art_claim, payload, shipped_config_digest=dig) is True

    ho_guard = arah.HoldoutGuard(
        holdout_ref=ds_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=reloaded,
        ledger_target=ledger_path,
        higher_is_better=True,
        max_queries=1,
        donor_exposure=donor_pkg.DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    ho_decision = ho_guard.evaluate(0.95, config_digest=dig)
    assert ho_decision.exposure_label == "held-out"

    rec = claim_pkg.LedgerRecord.from_verified_claim(
        "final",
        clm,
        values={"err": 0.0},
        exposure_label="sealed-holdout",
        exposure_receipt=ho_decision,
        config_digest=dig,
        artifact_digest=dig,
    )
    assert rec.exposure_verified is True
    rendered = arah.ReportGuard([rec]).render(
        "err={{record:final.err}}", declared_claims=("final",)
    )
    assert rendered.text == "err=0"

    # 5. Stochastic sampling diagnosis + compute multiplier + preflight budget
    samp = arah.diagnose_stochastic_sampling(
        {"c1": [0.2, 0.85, 0.3, 0.9], "c2": [0.1, 0.8, 0.25, 0.92]},
        higher_is_better=True,
        max_k=8,
    )
    assert samp.total_samples == 8

    mult = arah.compute_multiplier_report(
        baseline_curve=[(10.0, 1.0), (100.0, 0.5), (1000.0, 0.25)],
        candidate_curve=[(5.0, 1.0), (50.0, 0.5), (500.0, 0.25)],
        target_loss=0.5,
    )
    assert mult.compute_multiplier == pytest.approx(2.0, rel=1e-2)

    pf = arah.preflight_budget(lambda: sum(range(100)), total_steps=10, time_budget_s=10.0)
    assert pf.fits_time_budget is True


def test_v11_symphony_6_copilot_autopilot_pareto_24_mcp_trace_and_off_posix(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(66)
    base_scores = [0.30] * 40
    win_scores = [0.90] * 40
    ctrl_scores = {"matched_random": [0.32] * 40}
    tiny_model = nn.Linear(4, 2)

    # 1. Copilot run_authoring_loop with failure_report + arch_bottleneck_report + fast_hash=True
    bert = arch_pkg.make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    arch_rep = arah.diagnose_architecture_bottlenecks(bert)
    fa_rep = arah.analyze_failures(
        np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]]),
        np.array([1, 1, 0, 1, 1, 0]),
        features=rng.normal(size=(6, 2)),
    )
    seen_prompts: list[str] = []

    def _copilot(brief: run_pkg.EpochBrief) -> dict[str, Any]:
        seen_prompts.append(brief.render_prompt())
        if brief.epoch == 0:
            return {"action": "edit", "edit_family": "rlda_fit"}
        return {"action": "stop", "reason": "copilot_done"}

    def _exec_copilot(spec: Any, _brief: run_pkg.EpochBrief) -> dict[str, Any]:
        with torch.no_grad():
            _ = tiny_model(torch.ones(2, 4))
        return {
            "edit_family": spec["edit_family"],
            "practice_metric": 0.94,
            "baseline_gate_scores": base_scores,
            "edit_gate_scores": win_scores,
            "matched_control_scores": ctrl_scores,
            "forward_passes": 2,
        }

    run_cp = arah.AuthoringRun(
        arah.RunLimits(max_epochs=3, max_forward_passes=100),
        edit_families=("rlda_fit", "null_space_fit"),
    )
    sum_cp = arah.run_authoring_loop(
        run_cp,
        _copilot,
        _exec_copilot,
        failure_report=fa_rep,
        arch_bottleneck_report=arch_rep,
        model=tiny_model,
        fast_hash=True,
    )
    assert sum_cp.n_committed == 1
    assert sum_cp.search_closed
    assert "Failure summary:" in seen_prompts[0]
    assert "Architecture bottlenecks:" in seen_prompts[0]

    # 2. Autopilot (author_fn=None) + ProcedureLibrary.default_library() + UCB1EditPrior
    prior = arah.UCB1EditPrior(("ridge_fit", "rlda_fit", "multinomial_irls_fit"))
    run_ap = arah.AuthoringRun(
        arah.RunLimits(max_epochs=4, max_forward_passes=200, target_metric=0.92),
        prior=prior,
    )
    ap_fams: list[str] = []

    def _exec_ap(spec: Any, _brief: run_pkg.EpochBrief) -> dict[str, Any]:
        fam = str(spec["edit_family"])
        ap_fams.append(fam)
        return {
            "edit_family": fam,
            "practice_metric": 0.96,
            "baseline_gate_scores": base_scores,
            "edit_gate_scores": win_scores,
            "matched_control_scores": ctrl_scores,
            "forward_passes": 4,
        }

    sum_ap = arah.run_authoring_loop(
        run_ap,
        None,
        _exec_ap,
        procedure_library=arah.ProcedureLibrary.default_library(),
        diagnostic_signature={"fault_pattern": "data_starved_classification"},
        model=tiny_model,
        fast_hash=True,
    )
    assert sum_ap.n_committed == 1
    assert ap_fams == ["rlda_fit"]  # guardrail blocked ridge_fit, matched rlda_fit first!

    # 3. Pareto constrained multi-objective gating directly on AuthoringRun
    run_pareto = arah.AuthoringRun(arah.RunLimits(max_epochs=3, max_forward_passes=100))
    ep_p = run_pareto.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.90,
        baseline_gate_scores=[0.50] * 100,
        edit_gate_scores=[0.50] * 100,
        matched_control_scores={"rand": [0.49] * 100},
        constraint_baseline_scores=[0.80] * 100,
        constraint_edit_scores=[0.20] * 100,
        constraint_higher_is_better=False,
        primary_non_inferiority_tol=0.10,
        constraint_non_inferiority_tol=0.05,
        forward_passes=5,
    )
    assert ep_p.committed is True
    assert ep_p.pareto_commit_mode == "constraint_pareto"

    # 4. 24-tool sandboxed ArahMCPServer + package metadata / uv.lock version consistency (H1)
    import importlib.metadata

    assert importlib.metadata.version("arah") == arah.__version__ == "1.2.0"
    lock_file = Path(__file__).resolve().parents[1] / "uv.lock"
    if lock_file.exists():
        lock_text = lock_file.read_text(encoding="utf-8")
        assert 'name = "arah"\nversion = "1.2.0"' in lock_text

    mcp = arah.ArahMCPServer(procedure_library=arah.ProcedureLibrary.default_library())
    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["version"] == "1.2.0"
    tools_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(tools_resp["result"]["tools"]) == 36

    arch_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "arah_propose_architecture_mutations",
                "arguments": {"spec": bert.to_json(), "max_proposals": 3},
            },
        }
    )
    assert arch_resp["result"]["isError"] is False
    assert arch_resp["result"]["structuredContent"]["n_proposals"] >= 1

    # 5. arah.trace_calls + arah.read_trace
    trace_file = tmp_path / "symphony_trace.jsonl"
    with arah.trace_calls(trace_file) as sess:
        _ = arah.ridge_fit(np.array([[1.0], [2.0], [3.0]]), np.array([2.0, 4.0, 6.0]), lambdas=1e-6)
        assert sess.active is True
    events = arah.read_trace(trace_file)
    assert len(events) >= 1
    assert events[0].status == "ok"
    assert all(isinstance(ev, arah.TraceEvent) for ev in events)

    # 6. Full-surface off-POSIX subprocess verification (sys.modules["fcntl"] = None)
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    off_posix_code = f"""
import sys
sys.path.insert(0, {src_path!r})
sys.modules["fcntl"] = None

import arah

assert arah.__version__ == "1.2.0"
for pkg_name in (
    "donor", "fb", "eval", "claim", "bench", "tgt", "cap", "run",
    "arch", "xfer", "src_comp", "trace",
):
    mod = getattr(arah, pkg_name)
    assert mod is not None, pkg_name

for sym in (
    "DatasetRef", "ExposureLedger", "item_digest", "items_digest",
    "trace_calls", "read_trace", "TraceEvent", "TraceSession",
    "stream_ridge_fit", "rlda_fit", "multinomial_irls_fit",
    "solve_residual_block", "construct_whitened_patch_filters",
    "analyze_failures", "preflight_cheating_screen",
    "diagnose_architecture_bottlenecks", "propose_architecture_mutations",
    "carve_sublayers", "TRMPBlock", "LosslessSpeculativeDecoder",
    "ssm_stability_diagnostic", "audit_loop_self_correction",
    "build_concept_manifold", "project_to_concept_manifold",
    "spectral_initialize_student", "fit_shared_canonical_probe",
    "compile_lqr_circuit", "LQRCircuit",
    "LyapunovStabilityContract", "lyapunov_stability_analysis",
    "fit_temperature_oof", "stress_test_regimes",
    "fit_bradley_terry", "compare_payoff_matrix",
    "LadderGate", "self_normalized_eprocess", "check_artifact_claim",
    "preflight_budget", "speculative_decoding_plan",
    "diagnose_stochastic_sampling", "compute_multiplier_report",
    "UCB1EditPrior", "gptq_compensate_block", "water_filling_bit_allocation",
    "reweight_subset_mass", "optimal_correlated_fusion",
    "fit_bezier_simplex", "moe_routing_capacity_audit", "LowRankUpdateOp",
):
    assert getattr(arah, sym) is not None, sym

store_loaded = [m for m in sys.modules if m == "arah.store" or m.startswith("arah.store.")]
assert not store_loaded, store_loaded
assert sys.modules.get("fcntl") is None
print("V11_OFF_POSIX_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", off_posix_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip() == "V11_OFF_POSIX_OK"
