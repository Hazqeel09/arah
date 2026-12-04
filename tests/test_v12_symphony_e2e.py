"""End-to-end integration suite for arah 1.2.0 workflows via top-level ``import arah``."""

from __future__ import annotations

import importlib.metadata
import json
import math
import pickle
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import arah


class _TinyCausalMultimodalModel(nn.Module):
    """Compact causal text + vision/projector model for surgery and metamorphosis E2E checks."""

    def __init__(self, vocab_size: int = 32, dim: int = 16, n_heads: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.mha = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ln = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        # Foreign-modality submodules targeted for excision
        self.vision_tower = nn.Sequential(nn.Linear(12, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mm_projector = nn.Linear(dim, dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        is_causal: bool = True,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        seq_len = h.shape[1]
        attn_mask = (
            torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=h.device), diagonal=1)
            if is_causal
            else None
        )
        key_padding_mask = None if attention_mask is None else (attention_mask == 0)
        out, _ = self.mha(
            h,
            h,
            h,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal and key_padding_mask is None,
        )
        return self.ln(h + out)


def _write_raw_safetensors(
    path: Path,
    tensors: list[tuple[str, str, list[int], bytes]],
) -> Path:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, dtype_str, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return path


def test_workflow1_multimodal_mxfp_surgery_taped_pebbling_and_kernel_readiness(
    tmp_path: Path,
) -> None:
    """Workflow 1: MXFP multi-shard checkpoint -> modality excision -> bidirectional metamorphosis
    -> taped pebbling & cut/glue -> formal kernel readiness -> argmax margin certificate."""
    torch.manual_seed(0)

    # 1. Multi-shard MXFP8 (F8_E4M3 + F8_E8M0) & MXFP4 (F4 + F8_E8M0) checkpoint with on_access
    w_fp8 = torch.tensor(
        [[1.0, -2.0, 0.5, 4.0] * 8, [0.25, 1.5, -3.0, 0.0] * 8],
        dtype=torch.float8_e4m3fn,
    )
    s_fp8 = torch.tensor([[128], [126]], dtype=torch.uint8)  # 2^1 = 2.0, 2^-1 = 0.5
    row0_packed = bytes([0x21] * 16)  # +0.5, +1.0 alternating
    row1_packed = bytes([0xFE] * 16)  # -4.0, -6.0 alternating
    s_fp4 = torch.tensor([[129], [127]], dtype=torch.uint8)  # 2^2 = 4.0, 2^0 = 1.0

    shard0 = _write_raw_safetensors(
        tmp_path / "model-00001-of-00002.safetensors",
        [
            (
                "model.layers.0.weight",
                "F8_E4M3",
                list(w_fp8.shape),
                w_fp8.view(torch.uint8).numpy().tobytes(),
            ),
            ("model.layers.0.weight_scale", "F8_E8M0", list(s_fp8.shape), s_fp8.numpy().tobytes()),
        ],
    )
    shard1 = _write_raw_safetensors(
        tmp_path / "model-00002-of-00002.safetensors",
        [
            ("model.layers.1.weight", "F4", [2, 32], row0_packed + row1_packed),
            ("model.layers.1.weight_scale", "F8_E8M0", [2, 1], s_fp4.numpy().tobytes()),
        ],
    )
    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.weight": shard0.name,
                    "model.layers.0.weight_scale": shard0.name,
                    "model.layers.1.weight": shard1.name,
                    "model.layers.1.weight_scale": shard1.name,
                }
            }
        ),
        encoding="utf-8",
    )

    with arah.donor.open(idx_path, budget_bytes=16 * 1024 * 1024, digest_mode="on_access") as donor:
        assert donor.info("model.layers.0.weight_scale").raw_dtype == "F8_E8M0"
        assert donor.info("model.layers.1.weight").raw_dtype == "F4"
        deq8 = arah.dequantize_mxfp_block(
            donor.view("model.layers.0.weight"),
            donor.view("model.layers.0.weight_scale"),
            block_size=32,
            format="mxfp8_e4m3",
            out_dtype=torch.float64,
        )
        deq4 = arah.dequantize_mxfp_block(
            donor.view("model.layers.1.weight"),
            donor.view("model.layers.1.weight_scale"),
            block_size=32,
            format="mxfp4_e2m1",
            out_dtype=torch.float64,
        )
        assert deq8.shape == (2, 32)
        assert torch.allclose(deq8[0, :4], torch.tensor([2.0, -4.0, 1.0, 8.0], dtype=torch.float64))
        assert deq4.shape == (2, 32)
        assert torch.allclose(deq4[0, :2], torch.tensor([2.0, 4.0], dtype=torch.float64))
        assert torch.allclose(deq4[1, :2], torch.tensor([-4.0, -6.0], dtype=torch.float64))

    # 2. Modality identification -> excision -> causal-to-bidirectional metamorphosis + pickling
    vlm = _TinyCausalMultimodalModel(vocab_size=32, dim=16, n_heads=2)
    vlm.eval()
    cal_ids = torch.randint(0, 32, (8, 6), dtype=torch.long)

    inv = arah.identify_modality_components(vlm, target_modality="text")
    assert isinstance(inv, arah.ModalityInventory)
    assert any("vision_tower" in n for n in inv.recommended_drop_names)
    assert any("mm_projector" in n for n in inv.recommended_drop_names)

    exc = arah.excise_modality(vlm, inv, keep_modalities=("text",), calibration_inputs=cal_ids)
    assert isinstance(exc, arah.ModalityExcisionResult)
    assert exc.params_after < exc.params_before
    assert exc.measured_text_drift is not None
    assert exc.measured_text_drift <= 1e-6
    assert exc.text_preservation_ok is True

    meta = arah.metamorphose_causal_to_bidirectional(
        exc.pruned_model,
        calibration_inputs=cal_ids,
        pooling="mean",
        add_whitening_head=True,
        verify_symmetry=True,
    )
    assert isinstance(meta, arah.BidirectionalMetamorphosisResult)
    assert isinstance(meta.encoder_module, arah.BidirectionalEncoderModule)
    assert meta.bidirectional_sensitivity_before == 0.0
    assert meta.bidirectional_sensitivity_after is not None
    assert meta.bidirectional_sensitivity_after > 1e-4
    assert meta.whitening_applied is True
    assert meta.effective_rank_after is not None
    assert meta.effective_rank_before is not None
    assert meta.effective_rank_after > meta.effective_rank_before

    enc_out = meta.encoder_module(cal_ids)
    enc_roundtrip = pickle.loads(pickle.dumps(meta.encoder_module))
    assert torch.allclose(enc_out, enc_roundtrip(cal_ids), atol=1e-7)

    # 3. Taped category graph -> cut-and-glue congruence -> pebbling memory schedule
    bert = arah.arch.make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=2, d_ff=32)
    taped = arah.arch_spec_to_taped_graph(bert, bytes_per_element=2)
    assert isinstance(taped, arah.TapedArchGraph)
    cut_cert = arah.cut_and_glue_taped_graph(taped, ["l0_ffn"])
    assert isinstance(cut_cert, arah.CutGlueCertificate)
    assert cut_cert.congruence_valid is True
    assert cut_cert.slot_conservation_exact is True
    assert cut_cert.arch_spec is not None

    peb = arah.pebble_memory_schedule(taped, bytes_per_element=2, seq_len=64, batch_size=2)
    assert isinstance(peb, arah.PebbleScheduleReport)
    assert peb.peak_memory_floor_holds is True
    assert peb.peak_live_bytes >= peb.min_cut_live_bytes

    # 4. Formal kernel readiness: certify safe int64+bf16 & disprove unsafe int32 512K / e8m0->fp16
    bert_kr = arah.arch.make_bert_encoder_spec(d_model=128, n_layers=2, n_heads=4, d_ff=256)
    safe_kr = arah.audit_arch_kernel_readiness(
        bert_kr,
        target="rtx_5060_8gb_16gb_ram",
        batch=arah.IndexRange(1, 8),
        seqlen_q=arah.IndexRange(128, 2048),
        input_format="bf16",
        accum_format="fp32",
        output_format="bf16",
        tile_shape=(128, 64, 64),
        index_bits=64,
        predicated_tail=True,
    )
    assert isinstance(safe_kr, arah.ArchKernelReadinessReport)
    assert safe_kr.ready_for_deployment is True
    assert safe_kr.total_violations == 0

    unsafe_kr = arah.audit_arch_kernel_readiness(
        bert_kr,
        batch=32,
        seqlen_q=524_288,
        input_format="fp4_e2m1",
        accum_format="fp32",
        output_format="fp16",
        scale_format="e8m0",
        index_bits=32,
        predicated_tail=False,
    )
    assert unsafe_kr.ready_for_deployment is False
    assert unsafe_kr.critical_violations >= 2
    assert unsafe_kr.index_cert.all_safe is False
    assert unsafe_kr.numerics_cert.all_safe is False
    assert len(unsafe_kr.counterexamples) >= 2

    # 5. Argmax margin preservation certificate on encoder logits
    logits = enc_out[:, :4].detach().to(torch.float64).numpy()
    logits[0] = np.array([5.0, 1.0, 0.0, -1.0])
    logits[1] = np.array([1.05, 1.00, 0.0, -1.0])
    ref_logits = logits.copy()
    ref_logits[0] += np.array([-0.1, 0.1, 0.0, 0.0])
    ref_logits[1] += np.array([-0.1, 0.1, 0.0, 0.0])
    margin_rep = arah.quantization_argmax_margin_certificate(
        logits, max_logit_error_inf=0.25, reference_logits=ref_logits
    )
    assert isinstance(margin_rep, arah.ArgmaxMarginReport)
    assert 0 not in margin_rep.at_risk_indices
    assert 1 in margin_rep.at_risk_indices
    assert margin_rep.bound_respected is True


def test_workflow2_zero_training_robotics_perception_and_control() -> None:
    """Workflow 2: Zero-training robotics perception + control certified training-free."""
    rng = np.random.default_rng(7)
    q_true, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    pool_sensor = rng.normal(size=(64, 8))
    pool_semantic = pool_sensor @ q_true + 0.01 * rng.normal(size=(64, 8))

    # 1. Anchor alignment ceiling + active 10-pair selection + Platonic bridge + view search
    ceiling = arah.audit_anchor_alignment_ceiling(pool_sensor, pool_semantic)
    assert isinstance(ceiling, arah.AnchorCeilingReport)
    assert ceiling.predictable_signal_fraction > 0.98

    active = arah.select_anchor_labeling_samples(pool_sensor, 10, strategy="farthest_first", seed=0)
    assert isinstance(active, arah.AnchorActiveSelectionResult)
    assert len(active.selected_indices) == 10

    idx = list(active.selected_indices)
    bridge = arah.fit_platonic_bridge(pool_sensor[idx], pool_semantic[idx], mode="auto", n_folds=5)
    assert isinstance(bridge, arah.PlatonicBridge)
    assert bridge.fit_r2 > 0.95

    view_res = arah.platonic_view_search(
        pool_sensor[:24],
        {
            "aligned_cam": pool_semantic[:24],
            "noisy_cam": rng.normal(size=(24, 8)),
        },
        n_folds=4,
    )
    assert isinstance(view_res, arah.PlatonicViewSearchResult)
    assert view_res.best_view_name == "aligned_cam"
    assert isinstance(view_res.view_scores["aligned_cam"], arah.ViewSearchScore)

    # 2. LQR circuit + POCS trajectory projection + POCS convergence certificate
    a_mat = np.array([[1.0, 0.1], [0.0, 1.0]])
    b_mat = np.array([[0.005], [0.1]])
    lqr = arah.compile_lqr_circuit(a_mat, b_mat, np.eye(2), np.array([[0.1]]))
    assert lqr.spectral_radius < 1.0

    pocs = arah.src_comp.POCSProjectionLayer(
        distance_constraints=((0, 1, 1.0),),
        min_clearance=0.5,
        n_iters=12,
    )
    coords0 = torch.tensor([[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]], dtype=torch.float64)

    # 3. Real-time lockstep anytime schedule + certify_training_free wrapper
    box: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = []

    def _perception_control_step() -> None:
        _ = bridge.align_anchor(pool_sensor[:4])
        _ = lqr.circuit(torch.tensor([[1.0, -0.5]], dtype=torch.float64))
        box.append(pocs.forward_with_trajectory(coords0))

    tf_verdict = arah.certify_training_free(_perception_control_step, model=lqr.circuit)
    assert tf_verdict.verdict == "no-training-observed"
    assert tf_verdict.optimizer_steps == 0
    assert tf_verdict.backward_calls == 0
    final_coords, traj = box[0]
    assert final_coords.shape == coords0.shape

    traj_arr = np.stack([t.detach().numpy().reshape(-1) for t in traj], axis=0)
    pocs_cert = arah.pocs_convergence_certificate(traj_arr, reference_point=traj_arr[-1])
    assert isinstance(pocs_cert, arah.POCSConvergenceReport)
    assert pocs_cert.fejer_monotone is True
    assert pocs_cert.variational_contraction_holds is True

    sched = arah.realtime_anytime_schedule(
        tick_period_ms=10.0,
        sensor_latency_ms=1.0,
        actuator_latency_ms=0.5,
        stage_compute_ms={"perception": 3.0, "bridge": 0.4, "lqr": 0.2, "pocs": 0.4},
        episode_budget_ms=15.0,
        score_lipschitz_L=0.4,
        score_clamp_min=-1.0,
        score_clamp_max=1.0,
    )
    assert isinstance(sched, arah.AnytimeLockstepReport)
    assert sched.lag_sandwich_holds is True
    assert sched.deadline_met is True
    assert sched.zilberstein_optimality_holds is True
    assert sched.lipschitz_stability_holds is True


def test_workflow3_cross_model_key_interoperability_and_subspace_geometry() -> None:
    """Workflow 3: Plato's Key chaining, dark memory unlocking, subspace imprint interference,
    contrastive alignment/uniformity, and compressed-sensing NSP."""
    rng = np.random.default_rng(19)
    q_ab, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    q_bc, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    a_keys = rng.normal(size=(40, 8))
    b_keys = 1.5 * (a_keys @ q_ab) + 0.25
    c_keys = 0.8 * (b_keys @ q_bc) - 0.5

    key_ab = arah.fit_platos_key(a_keys[:24], b_keys[:24])
    key_bc = arah.fit_platos_key(b_keys[:24], c_keys[:24])
    key_ac = arah.fit_platos_key(a_keys[:24], c_keys[:24])
    assert isinstance(key_ab, arah.PlatosKeyMap)
    assert key_ab.fit_r2 > 0.999

    chained = arah.chain_platos_keys(
        key_ab,
        key_bc,
        eval_donor_keys=a_keys[24:],
        eval_target_keys=c_keys[24:],
        direct_key_ac=key_ac,
    )
    assert isinstance(chained, arah.ChainedKeyReport)
    assert chained.chain_r2 is not None
    assert chained.chain_r2 > 0.999
    assert chained.chain_retention_ratio is not None
    assert chained.chain_retention_ratio > 0.999

    # Dark memory unlock: recipient fails on raw unrotated dark queries, succeeds via translated key
    mem_bank = b_keys[24:]
    truth = list(range(len(mem_bank)))

    def _recipient_retrieve(queries: np.ndarray) -> list[int]:
        dists = np.linalg.norm(queries[:, None, :] - mem_bank[None, :, :], axis=2)
        return [int(np.argmin(row)) for row in dists]

    # Raw recipient queries are corrupted on dark memories while donor keys hold exact concepts
    corrupted_recipient = rng.normal(size=mem_bank.shape) * 5.0
    unlock = arah.unlock_dark_memories(
        key_ab,
        a_keys[24:],
        corrupted_recipient,
        _recipient_retrieve,
        truth,
        n_random_controls=12,
        seed=0,
    )
    assert isinstance(unlock, arah.DarkMemoryUnlockReport)
    assert unlock.swapped_accuracy == pytest.approx(1.0)
    assert unlock.beats_controls is True
    assert unlock.lift_over_control > 0.5

    # Subspace imprint interference: orthogonal vs overlapping
    q_sub, _ = np.linalg.qr(rng.normal(size=(12, 6)))
    u_donor, v_donor = q_sub[:, :2], q_sub[:, 2:4]
    u_orth = q_sub[:, 4:6]
    imp_orth = arah.audit_subspace_imprint_interference(u_donor, v_donor)
    imp_hit = arah.audit_subspace_imprint_interference(u_donor, u_donor)
    assert isinstance(imp_orth, arah.SubspaceImprintReport)
    assert imp_orth.max_principal_cosine < 1e-10
    assert imp_hit.max_principal_cosine > 0.99
    assert u_orth.shape == (12, 2)

    # Contrastive alignment & uniformity
    anchors = rng.normal(size=(32, 8))
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    positives = anchors + 0.05 * rng.normal(size=(32, 8))
    positives /= np.linalg.norm(positives, axis=1, keepdims=True)
    cau = arah.audit_contrastive_alignment_uniformity(anchors, positives)
    assert isinstance(cau, arah.ContrastiveAlignmentReport)
    assert cau.alignment_loss < 0.05
    assert cau.uniformity_loss < 0.0

    # Compressed-sensing NSP on 2x3 Equiangular Tight Frame
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    etf = np.vstack([np.cos(angles), np.sin(angles)])
    nsp = arah.audit_compressed_sensing_nsp(etf, sparsity_k=1, signal=[1.0, 0.0, 0.0])
    assert isinstance(nsp, arah.NSPCertificate)
    assert nsp.nsp_certified is True
    assert nsp.mutual_coherence == pytest.approx(nsp.welch_bound, abs=1e-12)


def test_workflow4_cached_experiment_portfolio_and_zero_sgd_solvers(tmp_path: Path) -> None:
    """Workflow 4: Disk+memory PredictionCache -> cross-tier experiment planner -> zero-SGD
    solvers -> information-theoretic & statistical evaluation audits."""
    rng = np.random.default_rng(31)

    # 1. PredictionCache disk + memory with zero reruns
    cache_dir = tmp_path / "pred_cache"
    cache = arah.PredictionCache(cache_dir)
    calls = {"s0": 0, "s1": 0}
    e0_raw = rng.normal(size=64)
    e1_raw = rng.normal(size=64)

    def _compute_s0() -> np.ndarray:
        calls["s0"] += 1
        return e0_raw

    def _compute_s1() -> np.ndarray:
        calls["s1"] += 1
        return e1_raw

    arr0, ent0, hit0 = cache.get_or_compute(
        _compute_s0,
        stream_name="baseline_s0",
        model_digest="m0",
        dataset_digest="sha256:ds4",
        hardware_tier="cpu",
    )
    _, _, hit0_again = cache.get_or_compute(
        _compute_s0,
        stream_name="baseline_s0",
        model_digest="m0",
        dataset_digest="sha256:ds4",
        hardware_tier="cpu",
    )
    arr1, _ent1, _ = cache.get_or_compute(
        _compute_s1,
        stream_name="baseline_s1",
        model_digest="m1",
        dataset_digest="sha256:ds4",
        hardware_tier="local_gpu",
    )
    assert isinstance(ent0, arah.CachedPredictionEntry)
    assert hit0 is False
    assert hit0_again is True
    assert calls["s0"] == 1

    # Fresh cache instance reloads from disk with zero reruns!
    cache_reloaded = arah.PredictionCache(cache_dir)
    arr0_disk, _, hit_disk = cache_reloaded.get_or_compute(
        _compute_s0,
        stream_name="baseline_s0",
        model_digest="m0",
        dataset_digest="sha256:ds4",
        hardware_tier="cpu",
    )
    assert hit_disk is True
    assert calls["s0"] == 1
    assert np.allclose(arr0, arr0_disk)

    # 2. Cross-tier experiment planner rejects linear redundancy & approves orthogonal stream
    e_redundant = 0.7 * arr0 + 0.3 * arr1
    e_orth = rng.normal(size=64)
    plan = arah.plan_next_experiment(
        {"s0": arr0, "s1": arr1},
        [
            arah.CandidateStreamSpec(
                name="redundant_remote",
                hardware_tier="remote_pod",
                estimated_cost_usd=40.0,
                estimated_wall_seconds=1800.0,
                pilot_errors=e_redundant,
            ),
            arah.CandidateStreamSpec(
                name="orthogonal_cpu",
                hardware_tier="cpu",
                estimated_cost_usd=0.2,
                estimated_wall_seconds=4.0,
                pilot_errors=e_orth,
            ),
        ],
        dataset_digest="sha256:ds4",
        value_per_unit_gain=200.0,
        min_independence_ratio=0.15,
        min_voi_roi=1.0,
        max_budget_usd=10.0,
    )
    assert isinstance(plan, arah.ExperimentPlanReport)
    assert plan.selected_candidate == "orthogonal_cpu"
    assert isinstance(plan.preregistration, arah.ExperimentPreRegistration)
    audit_map = {a.candidate_name: a for a in plan.audits}
    assert isinstance(audit_map["redundant_remote"], arah.StreamOrthogonalityAudit)
    assert audit_map["redundant_remote"].independence_ratio < 1e-6
    assert audit_map["orthogonal_cpu"].independence_ratio > 0.5

    # 3. Zero-SGD solvers: Ledoit-Wolf + RLDA + James-Stein + Prior-Anchored MAP + CondLogit + NSC
    x_hi = rng.normal(size=(10, 16))
    lw = arah.ledoit_wolf_covariance(x_hi)
    assert isinstance(lw, arah.LedoitWolfResult)
    assert lw.rank_wall_hit is True
    assert 0.0 <= lw.shrinkage <= 1.0

    x_clf = np.vstack([rng.normal(loc=1.6, size=(20, 6)), rng.normal(loc=-1.6, size=(20, 6))])
    y_clf = np.array([0] * 20 + [1] * 20)
    rlda = arah.rlda_fit(x_clf, y_clf, shrink_gamma="ledoit_wolf", auto_loo=True)
    assert rlda.loo_accuracy is not None
    assert rlda.loo_accuracy > 0.9

    js = arah.james_stein_shrink(np.array([0.4, -0.3, 0.2, 0.1, -0.5]), variance=0.25)
    assert isinstance(js, arah.JamesSteinResult)
    assert js.dominance_applicable is True

    pam = arah.prior_anchored_map_fit(
        x_clf,
        y_clf,
        prior_logits=np.concatenate([np.ones(20), -np.ones(20)]),
        nuisance_cov=np.eye(6),
        lam=0.5,
        gamma_nuisance=0.1,
    )
    assert isinstance(pam, arah.PriorAnchoredMAPResult)
    assert pam.converged is True
    assert pam.monotone_objective_verified is True

    x_pos = rng.normal(loc=1.2, size=(24, 4))
    x_neg = rng.normal(loc=-1.2, size=(24, 4))
    cl = arah.matched_pair_conditional_logit_fit(x_pos, x_neg, lam=0.5)
    assert isinstance(cl, arah.ConditionalLogitResult)
    assert cl.converged is True
    assert cl.pair_concordance > 0.85

    conf = rng.normal(size=(40, 2))
    x_conf = x_clf + conf @ rng.normal(size=(2, 6))
    nsc = arah.null_space_confounder_center(x_conf, y_clf, conf)
    assert isinstance(nsc, arah.ConfounderCenteringResult)
    assert nsc.class_signal_preservation_error < 1e-10

    # 4. Statistical, game-theoretic, information-theoretic, DP, noisy bisect, Mallows, Markov
    shared = rng.normal(size=40)
    crn = arah.audit_crn_variance_reduction(
        shared + 0.1 * rng.normal(size=40), shared + 0.2 + 0.1 * rng.normal(size=40)
    )
    assert isinstance(crn, arah.CRNVarianceAudit)
    assert crn.crn_beneficial is True
    assert crn.effective_sample_multiplier > 2.0

    nash = arah.solve_zero_sum_nash_equilibrium(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
    )
    assert isinstance(nash, arah.ZeroSumNashResult)
    assert abs(nash.game_value) < 1e-4

    cs_floor = arah.chernoff_stein_sample_floor(kl_divergence=0.25, alpha=0.05, beta=0.05)
    assert isinstance(cs_floor, arah.SampleFloorReport)
    assert cs_floor.stein_min_samples is not None
    assert cs_floor.stein_min_samples >= 1

    fl_floor = arah.fano_lecam_minimax_floor(
        num_hypotheses=8, kl_diameter_per_sample=0.2, target_error=0.1, n_samples=20
    )
    assert isinstance(fl_floor, arah.MinimaxFloorReport)
    assert fl_floor.fano_min_samples is not None
    assert fl_floor.fano_min_samples >= 1

    rdp = arah.renyi_dp_composition_audit(
        noise_multiplier=1.2, num_steps=100, target_delta=1e-5, sampling_rate=0.05
    )
    assert isinstance(rdp, arah.RenyiDPAuditResult)
    assert rdp.epsilon_tight_bbg > 0.0

    nb = arah.noisy_bisect_budget(num_candidates=64, effect_size=0.5, noise_std=0.25)
    assert isinstance(nb, arah.NoisyBisectBudgetReport)
    assert nb.total_samples_budget >= nb.bisect_depth

    mal = arah.three_axis_mallows_audit(
        singular_values=np.array([5.0, 2.0, 0.5]), rss=12.0, noise_variance=0.5, n_samples=40
    )
    assert isinstance(mal, arah.ThreeAxisMallowsReport)
    assert math.isfinite(mal.mallows_cp)

    mk = arah.markov_mixing_diagnostic(
        [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]], lazy=True
    )
    assert isinstance(mk, arah.MarkovMixingReport)
    assert mk.cheeger_sandwich_holds is True
    assert mk.spectral_gap > 0.0


def test_workflow5_mcp_36_tools_procedures_off_posix_and_lazy_surface() -> None:
    """Workflow 5: All 36 MCP tools + 24 default procedures + version/lockfile sync +
    off-POSIX (fcntl=None) & lazy-export hygiene check."""
    assert importlib.metadata.version("arah") == arah.__version__ == "1.2.0"
    lock_file = Path(__file__).resolve().parents[1] / "uv.lock"
    if lock_file.exists():
        assert 'name = "arah"\nversion = "1.2.0"' in lock_file.read_text(encoding="utf-8")

    # 24 default procedures (19 positive + 5 negative guardrails)
    lib = arah.ProcedureLibrary.default_library()
    assert len(lib) == 24
    assert sum(not p.is_negative_guardrail for p in lib.procedures) == 19
    assert sum(p.is_negative_guardrail for p in lib.procedures) == 5

    # 36 sandboxed MCP tools
    mcp = arah.ArahMCPServer(procedure_library=lib)
    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["version"] == "1.2.0"
    list_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = list_resp["result"]["tools"]
    assert len(tools) == 36
    assert all(t["inputSchema"].get("additionalProperties") is False for t in tools)

    kr_env = mcp.call_tool("arah_audit_arch_kernel_readiness", {"preset": "bert", "index_bits": 64})
    assert kr_env["ok"] is True
    assert kr_env["result"]["ready_for_deployment"] is True

    # Isolated subprocess: off-POSIX (fcntl=None) + lazy import + resolve all 100 v1.2 symbols
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    v12_symbols = (
        "BidirectionalEncoderModule",
        "BidirectionalMetamorphosisResult",
        "ModalityComponent",
        "ModalityExcisionResult",
        "ModalityInventory",
        "dequantize_mxfp_block",
        "excise_modality",
        "identify_modality_components",
        "metamorphose_causal_to_bidirectional",
        "AxisSpec",
        "CutGlueCertificate",
        "GrabDropMorphism",
        "MarkovMixingReport",
        "PebbleScheduleReport",
        "TapeSlot",
        "TapedArchGraph",
        "arch_spec_to_taped_graph",
        "cut_and_glue_taped_graph",
        "markov_mixing_diagnostic",
        "pebble_memory_schedule",
        "AnchorActiveSelectionResult",
        "AnchorCeilingReport",
        "ChainedKeyReport",
        "ContrastiveAlignmentReport",
        "DarkMemoryUnlockReport",
        "NSPCertificate",
        "PlatonicBridge",
        "PlatonicViewSearchResult",
        "PlatosKeyMap",
        "SubspaceImprintReport",
        "ViewSearchScore",
        "audit_anchor_alignment_ceiling",
        "audit_compressed_sensing_nsp",
        "audit_contrastive_alignment_uniformity",
        "audit_subspace_imprint_interference",
        "chain_platos_keys",
        "fit_platonic_bridge",
        "fit_platos_key",
        "platonic_view_search",
        "select_anchor_labeling_samples",
        "unlock_dark_memories",
        "ConditionalLogitResult",
        "ConfounderCenteringResult",
        "JamesSteinResult",
        "LedoitWolfResult",
        "PriorAnchoredMAPResult",
        "james_stein_shrink",
        "ledoit_wolf_covariance",
        "matched_pair_conditional_logit_fit",
        "null_space_confounder_center",
        "prior_anchored_map_fit",
        "CRNVarianceAudit",
        "CachedPredictionEntry",
        "CandidateStreamSpec",
        "ExperimentPlanReport",
        "ExperimentPreRegistration",
        "MinimaxFloorReport",
        "PredictionCache",
        "RenyiDPAuditResult",
        "SampleFloorReport",
        "StreamOrthogonalityAudit",
        "ZeroSumNashResult",
        "audit_crn_variance_reduction",
        "chernoff_stein_sample_floor",
        "fano_lecam_minimax_floor",
        "plan_next_experiment",
        "renyi_dp_composition_audit",
        "solve_zero_sum_nash_equilibrium",
        "NoisyBisectBudgetReport",
        "noisy_bisect_budget",
        "ThreeAxisMallowsReport",
        "three_axis_mallows_audit",
        "AnytimeLockstepReport",
        "ArchKernelReadinessReport",
        "ConcurrencyViolation",
        "FORMAT_SPECS",
        "FloatFormatSpec",
        "FootprintViolation",
        "IndexArithmeticCertificate",
        "IndexRange",
        "IndexViolation",
        "KernelGeometrySpec",
        "KernelNumericsCertificate",
        "NumericsViolation",
        "PipelineDRFDLFCertificate",
        "ScaleUpcastAudit",
        "TileAction",
        "TileFootprintCertificate",
        "TileMemorySpec",
        "audit_arch_kernel_readiness",
        "certify_index_arithmetic",
        "certify_kernel_numerics",
        "certify_tile_memory_footprint",
        "realtime_anytime_schedule",
        "resolve_float_format",
        "verify_pipeline_drf_dlf",
        "ArgmaxMarginReport",
        "quantization_argmax_margin_certificate",
        "POCSConvergenceReport",
        "pocs_convergence_certificate",
    )
    assert len(v12_symbols) == 100

    code = f"""
import sys
sys.path.insert(0, {src_path!r})
sys.modules["fcntl"] = None

import arah

assert arah.__version__ == "1.2.0"
for forbidden in ("arah.store", "arah.store.repo", "scipy"):
    assert forbidden not in sys.modules, f"eagerly imported {{forbidden}}"
assert sys.modules.get("fcntl") is None

for sym in {v12_symbols!r}:
    assert sym in arah.__all__, sym
    assert getattr(arah, sym) is not None, sym

for forbidden in ("arah.store", "arah.store.repo", "scipy"):
    assert forbidden not in sys.modules, f"loaded {{forbidden}} during v1.2 symbol resolution"
assert sys.modules.get("fcntl") is None
print("V12_OFF_POSIX_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip() == "V12_OFF_POSIX_OK"
