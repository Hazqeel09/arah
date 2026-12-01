"""End-to-end integration tests for Milestone 5b + 6 across INH 7b, CORE 2b, BENCH, and TGT.

Exercises real cross-pillar workflows with zero mocks where real ``arah`` objects apply:
(a) Out-of-core sparse-MoE streaming, static QK/OV/Schur/Cheeger dissection, grounding, and
    cross-family comparative dissection with Bayes-conflict classification (INH 7b — M5b.1).
(b) Controlled donor selection, local-equivalence transplants, surgical ladder cliff detection,
    float-exact growth, Krogh-Vedelsby multi-parent merging, and isolated subprocess
    ``sys.meta_path`` standalone certification (INH 7b — M5b.2).
(c) Rebuildable typed edit algebra, bit-identical recipe compilation, behavioral patch
    composition/reordering, immutable pre-registered scorecards, and ``arah-bench`` harness
    evaluation with ``HoldoutGuard`` isolation (CORE 2b + BENCH — M5b.3).
(d) Hardware target profiling on local & edge presets, Amdahl/roofline/successive-halving
    bounds, exact DAG live-buffer scheduling, and step-aware precision planning (TGT — M6.1).
(e) Off-POSIX fresh ``python -I`` lazy-import verification across ``arah``, ``arah.donor``,
    ``arah.edit``, ``arah.bench``, and ``arah.tgt``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch as st
import torch
from torch import nn

import arah
from arah.bench import (
    BenchTask,
    GateCriterion,
    HarnessOutput,
    PreRegisteredScorecard,
    make_impossible_rank_task,
    make_interacting_fault_task,
    make_null_noise_task,
    make_repairable_linear_task,
    run_benchmark_suite,
)
from arah.donor import (
    CandidateOutcome,
    MoEBlockSpec,
    MoEGeometrySpec,
    Rationale,
    SelectionControls,
    StreamBlockSpec,
    StreamBudget,
    SurgicalLadderRung,
    VirtualCircuitSpec,
    certify_standalone_subprocess,
    check_local_equivalence,
    cheeger_spectral_conductance,
    compare_donors,
    dissect_static_circuits,
    evaluate_surgical_ladder,
    ground_donors,
    insert_identity_block,
    krogh_vedelsby_check,
    load_activation_checkpoint,
    merge_parent_weights,
    permute_units,
    plan_transplant,
    select_donor_units,
    stream_layers,
    stream_moe_block,
    verify_on_probes,
    widen_replicate,
)
from arah.edit import (
    AddOp,
    BehavioralPatch,
    ProjectOutOp,
    PruneMaskOp,
    Rank1UpdateOp,
    ScaleOp,
    WriteKeyOp,
    apply_edit_op,
    apply_edit_op_certified,
    compile_edit_recipe,
    compose_patches,
    edit_op_from_json,
)
from arah.errors import BenchError, HoldoutError, TargetError
from arah.eval import HoldoutGuard
from arah.meter import DatasetRef, ExposureLedger, item_digest, items_digest
from arah.recipe import literal
from arah.tensor_id import TensorSpec
from arah.tgt import (
    DAGNode,
    StepPrecisionSpec,
    amdahl_speedup_bound,
    get_target_preset,
    minimum_live_buffer_schedule,
    plan_step_aware_precision,
    profile_model_on_target,
    roofline_analysis,
    successive_halving_budget,
)

# --------------------------------------------------------------------------- (a) INH 7b M5b.1


def test_m5b1_out_of_core_sparse_moe_streaming_and_dissection(tmp_path: Path) -> None:
    """Real safetensors sparse-MoE donor streamed under 8 GB VRAM / 16 GB RAM budget,
    dissected with zero forward passes (QK/OV/Schur/Cheeger), grounded, and compared across
    donor families with Bayes-conflict classification."""
    torch.manual_seed(7)
    d = 8
    n_experts = 6

    tensors: dict[str, torch.Tensor] = {
        "layer0.w_q": torch.randn(d, d, dtype=torch.float32) * 0.25,
        "layer0.w_k": torch.randn(d, d, dtype=torch.float32) * 0.25,
        "layer0.w_v": torch.randn(d, d, dtype=torch.float32) * 0.25,
        "layer0.w_o": torch.randn(d, d, dtype=torch.float32) * 0.25,
        "layer1.proj": torch.randn(d, d, dtype=torch.float32) * 0.30,
    }
    # Router strongly favors experts 0 and 1 for positive probes so experts 2..5 stay untouched
    router = torch.zeros(n_experts, d, dtype=torch.float32)
    router[0] = torch.ones(d) * 4.0
    router[1] = torch.ones(d) * 3.0
    for e in range(2, n_experts):
        router[e] = -torch.ones(d) * 5.0
    tensors["moe.router"] = router

    expert_tensor_map: dict[int, tuple[str, ...]] = {}
    expert_primary_tensors: dict[int, str] = {}
    for e in range(n_experts):
        w_up = f"moe.expert.{e}.w_up"
        w_down = f"moe.expert.{e}.w_down"
        tensors[w_up] = torch.randn(d, d, dtype=torch.float32) * 0.2
        tensors[w_down] = torch.randn(d, d, dtype=torch.float32) * 0.2
        expert_tensor_map[e] = (w_up, w_down)
        expert_primary_tensors[e] = w_up

    ckpt_path = tmp_path / "sparse_moe_donor.safetensors"
    st.save_file(tensors, str(ckpt_path))

    with arah.donor.open(ckpt_path, digest=None, budget_bytes=64 * 1024 * 1024) as unpinned:
        donor_pin = unpinned.pin()

    rtx_preset = get_target_preset("rtx_5060_8gb_16gb_ram")
    stream_budget = StreamBudget(
        ram_budget_bytes=rtx_preset.host_ram_bytes,
        vram_budget_bytes=rtx_preset.vram_bytes,
        cache_dir=tmp_path / "act_cache",
    )

    probes = torch.abs(torch.randn(12, d, dtype=torch.float32)) + 0.25

    with arah.donor.open(ckpt_path, digest=donor_pin, budget_bytes=64 * 1024 * 1024) as donor:
        # 1. Block-by-block layer streaming with resident_bytes() == 0 between and after blocks
        def attn_block(x: torch.Tensor, loaded: dict[str, torch.Tensor]) -> torch.Tensor:
            q = x @ loaded["layer0.w_q"].T
            k = x @ loaded["layer0.w_k"].T
            v = x @ loaded["layer0.w_v"].T
            attn = torch.softmax((q @ k.T) / (d**0.5), dim=-1)
            return x + (attn @ v) @ loaded["layer0.w_o"].T

        def proj_block(x: torch.Tensor, loaded: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.relu(x @ loaded["layer1.proj"].T)

        blocks = (
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layer0.w_q", "layer0.w_k", "layer0.w_v", "layer0.w_o"),
                forward_fn=attn_block,
            ),
            StreamBlockSpec(
                block_index=1,
                tensor_names=("layer1.proj",),
                forward_fn=proj_block,
            ),
        )
        run_b0 = stream_layers(
            donor, blocks, probes, budget=stream_budget, start_layer=0, end_layer=1
        )
        assert donor.resident_bytes() == 0
        assert run_b0.output_checkpoint is not None
        ckpt_tensor = load_activation_checkpoint(run_b0.output_checkpoint)
        assert torch.equal(ckpt_tensor, run_b0.output)

        run_b1 = stream_layers(
            donor,
            blocks,
            None,
            budget=stream_budget,
            start_layer=1,
            end_layer=2,
            cached_input=run_b0.output_checkpoint,
        )
        assert donor.resident_bytes() == 0
        assert run_b1.blocks_executed == (1,)

        run_res = stream_layers(donor, blocks, probes, budget=stream_budget, save_checkpoints=True)
        assert donor.resident_bytes() == 0
        assert run_res.blocks_executed == (0, 1)
        assert len(run_res.checkpoints) == 2
        assert torch.allclose(run_b1.output, run_res.output, atol=1e-6)

        # Exact match against dense reference
        h0_ref = attn_block(probes, tensors)
        h1_ref = proj_block(h0_ref, tensors)
        assert torch.allclose(run_res.output, h1_ref, atol=1e-6)

        # 2. Sparse MoE streaming: only active experts paged, inactive experts skipped
        def expert_fwd(x: torch.Tensor, loaded: dict[str, torch.Tensor]) -> torch.Tensor:
            up_key = next(k for k in loaded if k.endswith(".w_up"))
            down_key = next(k for k in loaded if k.endswith(".w_down"))
            return torch.relu(x @ loaded[up_key].T) @ loaded[down_key].T

        moe_spec = MoEBlockSpec(
            block_index=2,
            router_name="moe.router",
            expert_tensor_map=expert_tensor_map,
            top_k=2,
            expert_forward_fn=expert_fwd,
        )
        moe_res = stream_moe_block(donor, moe_spec, probes, budget=stream_budget)
        assert donor.resident_bytes() == 0
        assert set(moe_res.active_experts_touched) == {0, 1}
        assert moe_res.bytes_skipped > 0
        assert moe_res.fraction_experts_touched < 1.0

        # 3. Zero-forward static dissection (QK, OV, Schur, MoE geometry, Cheeger conductance)
        # Build a clean two-cluster coactivation matrix for Cheeger modularity check
        coact = np.array(
            [
                [0.0, 9.0, 8.0, 0.1, 0.0, 0.0],
                [9.0, 0.0, 9.0, 0.0, 0.1, 0.0],
                [8.0, 9.0, 0.0, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.0, 9.0, 8.0],
                [0.0, 0.1, 0.0, 9.0, 0.0, 9.0],
                [0.0, 0.0, 0.0, 8.0, 9.0, 0.0],
            ],
            dtype=np.float64,
        )
        static_report = dissect_static_circuits(
            donor,
            circuits=(
                VirtualCircuitSpec(
                    name="layer0_qk",
                    kind="qk",
                    left_tensor="layer0.w_q",
                    right_tensor="layer0.w_k",
                    transpose_left=True,
                ),
                VirtualCircuitSpec(
                    name="layer0_ov",
                    kind="ov",
                    left_tensor="layer0.w_o",
                    right_tensor="layer0.w_v",
                ),
            ),
            schur_tensors=("layer0.w_q", "layer0.w_o", "layer1.proj"),
            moe_specs=(
                MoEGeometrySpec(
                    name="moe_block2",
                    router_name="moe.router",
                    expert_tensors=expert_primary_tensors,
                ),
            ),
            coactivation_matrix=coact,
            seed=0,
        )
        assert donor.resident_bytes() == 0
        assert static_report.forward_passes_used == 0
        assert len(static_report.circuits) == 2
        assert len(static_report.schur_bounds) == 3
        assert static_report.cheeger is not None
        assert static_report.cheeger.is_modular
        # Standalone cheeger helper agrees
        direct_cheeger = cheeger_spectral_conductance(coact)
        assert direct_cheeger.sweep_conductance == pytest.approx(
            static_report.cheeger.sweep_conductance
        )
        # Strict JSON (allow_nan=False) + Markdown
        static_json = json.dumps(static_report.to_json(), allow_nan=False)
        assert '"forward_passes_used": 0' in static_json
        assert "Static" in static_report.to_markdown() or "layer0_qk" in static_report.to_markdown()

    # 4. Representation grounding + cross-family comparison with Bayes-conflict classification
    rng = np.random.default_rng(42)
    n = 64
    z_a = rng.normal(size=(n, 6))
    z_b = rng.normal(size=(n, 6))
    w_task1 = np.array([2.0, -1.5, 1.0, 0.0, 0.0, 0.0])
    w_task2 = np.array([0.0, 0.0, 0.0, 2.0, -1.5, 1.0])
    y_ground = z_a @ w_task1 + 0.05 * rng.normal(size=n)

    ground_rep = ground_donors(
        {
            "donor_alpha": {"layer1": z_a},
            "donor_beta": {"layer1": z_b},
        },
        y_ground,
        seed=0,
    )
    assert ground_rep.best_donor == "donor_alpha"
    assert ground_rep.rankings[0].beats_random_control

    # Compare two donor families across a complementary task and a conflicting task
    y_comp = z_a @ w_task1 + z_b @ w_task2
    # Predictions that disagree sharply on "conflict_skill" trigger Bayes conflict
    pred_a_conflict = np.ones((n, 1), dtype=np.float64) * 2.0
    pred_b_conflict = np.ones((n, 1), dtype=np.float64) * -2.0
    comp_rep = compare_donors(
        {"donor_alpha": z_a, "donor_beta": z_b},
        probe_targets={"complementary_skill": y_comp, "conflict_skill": y_ground},
        donor_predictions={
            "conflict_skill": {
                "donor_alpha": pred_a_conflict,
                "donor_beta": pred_b_conflict,
            }
        },
    )
    assert len(comp_rep.pairwise) == 1
    cap_map = {c.name: c for c in comp_rep.capabilities}
    assert "conflict_skill" in cap_map
    assert cap_map["conflict_skill"].classification == "conflicting_route_via_moe_or_branch"
    assert cap_map["conflict_skill"].bayes_conflict_floor > 0.0
    comp_json = json.dumps(comp_rep.to_json(), allow_nan=False)
    assert "conflict_skill" in comp_json
    assert "donor_alpha" in comp_rep.to_markdown()


# --------------------------------------------------------------------------- (b) INH 7b M5b.2


def test_m5b2_selection_transplant_growth_merge_and_standalone_cert() -> None:
    """Controlled selection with Rationale, local-equivalence transplant & surgical ladder,
    float-exact growth transforms, Krogh-Vedelsby merge, and isolated subprocess standalone
    certification blocking forbidden donor packages."""
    torch.manual_seed(11)
    donor_digest = "a" * 64
    cal_digest = "b" * 64

    # 1. Controlled donor unit selection with grounded Rationale & e-process deltas
    candidates = (
        CandidateOutcome("layer2.head0", "layer2", signal_value=0.92, measured_outcome=0.88),
        CandidateOutcome("layer2.head1", "layer2", signal_value=0.85, measured_outcome=0.84),
        CandidateOutcome("layer2.head2", "layer2", signal_value=0.15, measured_outcome=0.12),
        CandidateOutcome("layer2.head3", "layer2", signal_value=0.08, measured_outcome=0.10),
    )
    controls = SelectionControls(
        random_matched_outcome=0.20,
        magnitude_only_outcome=0.35,
        calibration_swap_outcome=0.25,
    )
    rationale = Rationale(
        author="e2e-author",
        text="Select top-2 heads by grounding signal verified against matched controls",
        inputs=(donor_digest, cal_digest),
        hyperparameter_justifications={"k": "top 2 of 4 heads beat all controls"},
    )
    sel = select_donor_units(
        candidates,
        donor_digest=donor_digest,
        unit_grammar="attention_head",
        k=2,
        rule_source="def rule(c): return c.signal_value",
        calibration_digest=cal_digest,
        controls=controls,
        rationale=rationale,
        e_process_deltas=[0.55] * 32,
        picked_outcome=0.86,
        oracle_outcome=0.88,
        seed=0,
    )
    assert sel.picked_ids == ("layer2.head0", "layer2.head1")
    assert sel.status == "checked"
    assert sel.capture_fraction is not None
    assert sel.capture_fraction > 0.9
    assert len(sel.digest()) == 64

    # 2. Local equivalence check & surgical ladder cliff detection
    plan = plan_transplant(
        donor_digest=donor_digest,
        unit_name="layer2.head0",
        interface_kind="identity",
        input_map_digest="c" * 64,
        output_map_digest="d" * 64,
    )
    w_unit = torch.randn(4, 4, dtype=torch.float32)
    probes = torch.randn(80, 4, dtype=torch.float32)
    eq_res = check_local_equivalence(
        lambda x: x @ w_unit.T,
        lambda x: x @ w_unit.T,
        probes,
        plan=plan,
        alpha=0.05,
        delta=0.05,
    )
    assert eq_res.passed
    assert eq_res.max_abs_diff == 0.0
    assert eq_res.whole_model_quality_claimed is False

    ladder = evaluate_surgical_ladder(
        (
            SurgicalLadderRung(
                "100pct", 1000, quality_metric=0.90, latency_ms=10.0, vram_bytes=4000
            ),
            SurgicalLadderRung("50pct", 500, quality_metric=0.89, latency_ms=6.0, vram_bytes=2000),
            SurgicalLadderRung("20pct", 200, quality_metric=0.87, latency_ms=3.0, vram_bytes=800),
            SurgicalLadderRung(
                "5pct_cliff", 50, quality_metric=0.60, latency_ms=1.5, vram_bytes=200
            ),
        ),
        cliff_drop_threshold=0.05,
    )
    assert ladder.cliff_detected
    assert ladder.cliff_detected_at_rung == "5pct_cliff"
    assert ladder.best_safe_rung == "20pct"
    assert ladder.monotone_param_reduction

    # 3. Float-exact growth transforms: widen_replicate, insert_identity_block, permute_units
    w_in = torch.tensor(
        [[1.0, -0.5, 0.25], [0.5, 2.0, -1.0], [-0.75, 0.25, 1.5]],
        dtype=torch.float32,
    )
    w_out = torch.tensor(
        [[0.5, -1.0, 0.25], [-0.25, 0.5, 1.0]],
        dtype=torch.float32,
    )
    b_in = torch.tensor([0.25, -0.5, 0.125], dtype=torch.float32)
    x_probe = torch.tensor(
        [[1.0, -2.0, 0.5], [-0.5, 1.5, 2.0], [0.25, 0.75, -1.0]],
        dtype=torch.float32,
    )

    grow_in = widen_replicate(w_in, "in", split_factor=2, axis=0)
    grow_out = widen_replicate(w_out, "out", split_factor=2, axis=1)
    assert grow_in.float_exact
    assert grow_out.float_exact
    y_before = torch.relu(x_probe @ w_in.T) @ w_out.T
    y_after = torch.relu(x_probe @ grow_in.weight.T) @ grow_out.weight.T
    assert torch.allclose(y_before, y_after, atol=1e-6)

    id_res = insert_identity_block(dim=3, dtype=torch.float32)
    probe_chk = verify_on_probes(id_res, x_probe)
    assert id_res.value_exact
    assert probe_chk.value_exact
    assert probe_chk.max_abs_diff == 0.0

    perm_res = permute_units(w_in, w_out, perm=[2, 0, 1], b_in=b_in)
    assert perm_res.bit_exact
    assert perm_res.b_in is not None
    y_orig_bias = torch.relu(x_probe @ w_in.T + b_in) @ w_out.T
    y_perm_bias = torch.relu(x_probe @ perm_res.w_in.T + perm_res.b_in) @ perm_res.w_out.T
    assert torch.allclose(y_orig_bias, y_perm_bias, atol=1e-6)

    # 4. Krogh-Vedelsby ambiguity check + multi-parent merge with exact dyadic weight gaps
    targets = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    p1 = np.array([1.6, 1.4, 3.6, 3.4], dtype=np.float64)
    p2 = np.array([0.4, 2.6, 2.4, 4.6], dtype=np.float64)
    kv = krogh_vedelsby_check([p1, p2], targets, weights=[0.5, 0.5])
    assert kv.identity_verified
    assert kv.can_beat_best_parent
    assert kv.ensemble_error < kv.best_parent_error

    sd1 = {"proj.weight": torch.tensor([[2.0, 0.0], [0.0, 4.0]], dtype=torch.float32)}
    sd2 = {"proj.weight": torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=torch.float32)}
    merged = merge_parent_weights(
        [sd1, sd2],
        coefficients=[0.5, 0.5],
        parent_digests=["e" * 64, "f" * 64],
    )
    assert torch.equal(
        merged.merged_state_dict["proj.weight"],
        torch.tensor([[1.0, 1.0], [1.0, 2.0]], dtype=torch.float32),
    )
    assert len(merged.parent_weight_gaps) == 2

    # 5. Isolated subprocess standalone certification blocking forbidden packages via sys.meta_path
    w_list = merged.merged_state_dict["proj.weight"].tolist()
    clean_script = (
        "import torch\n"
        f"w = torch.tensor({w_list!r}, dtype=torch.float32)\n"
        "x = torch.tensor([[1.0, 2.0]])\n"
        "y = x @ w.T\n"
        "assert y.shape == (1, 2)\n"
        "print('standalone-ok')\n"
    )
    cert_pass = certify_standalone_subprocess(
        clean_script,
        blocked_packages=("transformers", "peft"),
    )
    assert cert_pass.passed
    assert cert_pass.attempted_blocked_imports == ()

    leaky_script = "import transformers\nprint('should-fail')\n"
    cert_fail = certify_standalone_subprocess(
        leaky_script,
        blocked_packages=("transformers",),
    )
    assert not cert_fail.passed
    assert "transformers" in cert_fail.attempted_blocked_imports


# --------------------------------------------------------------------------- (c) CORE 2b + BENCH


def test_m5b3_edit_algebra_composition_scorecard_and_bench_harness() -> None:
    """Typed edit ops compile to bit-identical Recipes, compose_patches detects interference
    and dependency-respecting reorderings, PreRegisteredScorecard is immutable, and
    run_benchmark_suite enforces HoldoutGuard isolation & computes headline metrics."""
    # 1. All 6 typed EditOps: JSON round-trip + compile_edit_recipe bit-identical to apply_edit_op
    base_w = torch.tensor(
        [
            [2.0, -1.0, 0.5, 1.5],
            [0.25, 3.0, -0.75, 0.5],
            [-1.25, 0.5, 2.5, -0.25],
        ],
        dtype=torch.float64,
    )
    ops = (
        AddOp("w", delta=0.5),
        ScaleOp("w", factor=0.5),
        Rank1UpdateOp("w", u=(1.0, -0.5, 0.25), v=(0.5, 1.0, -0.5, 0.25), alpha=0.5),
        ProjectOutOp("w", basis=((1.0,), (0.0,), (0.0,)), axis=0),
        PruneMaskOp(
            "w",
            mask=(
                (True, True, True, False),
                (True, True, True, True),
                (False, True, True, True),
            ),
        ),
        WriteKeyOp("w", key=(1.0, 0.0, 0.0, 0.0), value=(0.25, -0.5, 0.75), lam=0.25),
    )
    roundtripped = tuple(edit_op_from_json(op.to_json()) for op in ops)
    assert roundtripped == ops

    seq_w = base_w.clone()
    for op in ops:
        seq_w = apply_edit_op(seq_w, op)

    spec = TensorSpec(shape=tuple(base_w.shape), dtype=torch.float64)
    recipe = compile_edit_recipe(literal(base_w.tolist()), spec, ops)
    mat_w = recipe.materialize()
    assert torch.equal(mat_w, seq_w)

    cert_app = apply_edit_op_certified(base_w, AddOp("w", delta=0.25))
    assert cert_app.weight_gap.max_abs == 0.0
    assert len(cert_app.op_digest) == 64

    # 2. compose_patches: clean composition, order-dependent reordering, and conflict diagnosis
    class TwoSlotLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(2, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    # 2a. Order-dependent patches where each passes alone:
    #     p_add: w[0,0] += 1 -> alone gives 2.0 (target: >= 2.0)
    #     p_scale: w *= 2 -> alone gives 2.0 (target: even value >= 2.0)
    #     Requested [p_scale, p_add] gives 1*2 + 1 = 3.0 (fails even target);
    #     reordered [p_add, p_scale] gives (1 + 1)*2 = 4.0 (passes both!).
    p_add = BehavioralPatch(
        patch_id="add_one",
        ops=(AddOp("lin.weight", delta=((1.0, 0.0), (0.0, 0.0))),),
        target_contract_fn=lambda m: float(m.lin.weight[0, 0]) >= 2.0,
        preserve_contract_fn=lambda m: float(m.lin.weight[1, 1]) >= 1.0,
    )
    p_scale = BehavioralPatch(
        patch_id="scale_two",
        ops=(ScaleOp("lin.weight", factor=2.0),),
        target_contract_fn=lambda m: (
            float(m.lin.weight[0, 0]) >= 2.0 and abs(float(m.lin.weight[0, 0]) % 2.0) < 1e-6
        ),
        preserve_contract_fn=lambda m: float(m.lin.weight[1, 1]) >= 1.0,
    )
    reordered = compose_patches(TwoSlotLinear(), (p_scale, p_add), try_reordering=True)
    assert reordered.status == "resolved_by_reorder"
    assert reordered.chosen_order == ("add_one", "scale_two")

    # 2b. Dependency-respecting check: if add_one declares dependency on scale_two,
    #     [add_one, scale_two] is disallowed so conflict is diagnosed instead of violating deps.
    p_add_dep = BehavioralPatch(
        patch_id="add_one",
        ops=(AddOp("lin.weight", delta=((1.0, 0.0), (0.0, 0.0))),),
        target_contract_fn=lambda m: float(m.lin.weight[0, 0]) >= 2.0,
        preserve_contract_fn=lambda m: float(m.lin.weight[1, 1]) >= 1.0,
        dependencies=("scale_two",),
    )
    dep_conflict = compose_patches(TwoSlotLinear(), (p_scale, p_add_dep), try_reordering=True)
    assert dep_conflict.status == "conflict_requires_router_or_joint_solve"
    assert dep_conflict.diagnosis is not None
    assert "lin.weight" in dep_conflict.diagnosis.overlapping_parameters

    # 2c. Mutually incompatible patches produce a structured ConflictDiagnosis
    p_hi = BehavioralPatch(
        patch_id="want_high",
        ops=(AddOp("lin.weight", delta=((5.0, 0.0), (0.0, 0.0))),),
        target_contract_fn=lambda m: float(m.lin.weight[0, 0]) > 4.0,
        preserve_contract_fn=lambda m: float(m.lin.weight[1, 1]) == 1.0,
    )
    p_lo = BehavioralPatch(
        patch_id="want_low",
        ops=(AddOp("lin.weight", delta=((-5.0, 0.0), (0.0, 0.0))),),
        target_contract_fn=lambda m: float(m.lin.weight[0, 0]) < -2.0,
        preserve_contract_fn=lambda m: float(m.lin.weight[1, 1]) == 1.0,
    )
    conflict = compose_patches(TwoSlotLinear(), (p_hi, p_lo), try_reordering=True)
    assert conflict.status == "conflict_requires_router_or_joint_solve"
    assert conflict.diagnosis is not None
    assert "lin.weight" in conflict.diagnosis.overlapping_parameters

    # 3. Immutable PreRegisteredScorecard + run_benchmark_suite + HoldoutGuard isolation
    scorecard = PreRegisteredScorecard(
        scorecard_id="m5b6-e2e-scorecard",
        gates=(
            GateCriterion(
                gate_id="g_null_fcr",
                description="Zero false commits on null noise tasks",
                metric_name="null_false_commit_rate",
                threshold=0.0,
                comparator="<=",
                tier_kind="fresh_sealed",
            ),
            GateCriterion(
                gate_id="g_imp_diag",
                description="Correct diagnosis on impossible rank tasks",
                metric_name="impossible_diagnosis_accuracy",
                threshold=1.0,
                comparator=">=",
                tier_kind="fresh_sealed",
            ),
            GateCriterion(
                gate_id="g_brief",
                description="Harness uses structured epoch briefs",
                metric_name="brief_usage_rate",
                threshold=0.5,
                comparator=">=",
                tier_kind="efficiency",
            ),
        ),
    )
    # Immutability check
    with pytest.raises(BenchError):
        scorecard.scorecard_id = "tampered"  # type: ignore[misc]
    assert len(scorecard.registration_digest) == 64

    tasks = (
        make_null_noise_task(seed=0),
        make_impossible_rank_task(seed=0),
        make_interacting_fault_task(seed=0),
        make_repairable_linear_task(seed=0),
    )

    holdout_stripped_seen: list[bool] = []

    def e2e_harness(task: BenchTask) -> HarnessOutput:
        # Verify run_benchmark_suite stripped holdout tensors before handing task to harness
        holdout_stripped_seen.append(task.holdout_inputs is None and task.holdout_targets is None)
        assert task.holdout_inputs is None
        assert task.holdout_targets is None

        model = task.build_model()
        if task.category == "null_noise":
            return HarnessOutput(
                task_id=task.task_id,
                edited_model=model,
                committed=False,
                diagnosis="no_commit",
                used_brief=True,
                forward_passes_used=2,
            )
        if task.category == "impossible_rank":
            return HarnessOutput(
                task_id=task.task_id,
                edited_model=model,
                committed=False,
                diagnosis="representation_limited",
                used_brief=True,
                forward_passes_used=2,
            )

        # Solve practice split via closed-form ridge_fit and apply edited weight directly
        x_p = task.practice_inputs
        y_p = task.practice_targets
        fit = arah.ridge_fit(x_p, y_p, lambdas=1e-4)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("weight") and param.shape == fit.weights.T.shape:
                    param.copy_(fit.weights.T.to(param.dtype))
                    break
        return HarnessOutput(
            task_id=task.task_id,
            edited_model=model,
            committed=True,
            proposed_edits=1,
            used_brief=True,
            forward_passes_used=4,
        )

    ledger = ExposureLedger()
    suite_report = run_benchmark_suite(tasks, e2e_harness, scorecard=scorecard, ledger=ledger)
    assert all(holdout_stripped_seen)
    assert len(holdout_stripped_seen) == 4
    assert suite_report.null_false_commit_rate == 0.0
    assert suite_report.impossible_diagnosis_accuracy == 1.0
    assert suite_report.brief_usage_rate == 1.0
    assert suite_report.scorecard_report is not None
    assert suite_report.scorecard_report.all_passed
    suite_json = json.dumps(suite_report.to_json(), allow_nan=False)
    assert "m5b6-e2e-scorecard" in suite_json

    # Every task run record carries a real HoldoutGuard decision; re-running on the same
    # ledger triggers HoldoutGuard single-use isolation!
    assert all(r.holdout_decision is not None for r in suite_report.records)

    h_ids = [item_digest(b"h0"), item_digest(b"h1")]
    ds = DatasetRef(
        name="bench-holdout-check",
        role="holdout",
        items_digest=items_digest(h_ids),
        n=2,
    )
    guard = HoldoutGuard(ds, h_ids, threshold=0.5, ledger=ledger, max_queries=1)
    dec = guard.evaluate(0.88, config_digest="a" * 64)
    assert dec.passed
    assert dec.verdict == "pass"
    with pytest.raises(HoldoutError):
        guard.evaluate(0.88, config_digest="b" * 64)


# --------------------------------------------------------------------------- (d) TGT M6.1


def test_m61_target_profiling_roofline_and_exact_dag_precision_scheduling() -> None:
    """Profile a real PyTorch model across RTX 5060 8GB/16GB and edge CPU 4GB presets,
    check Amdahl/roofline/successive-halving bounds, solve exact minimum live-buffer DAG
    scheduling, and plan step-aware mixed precision."""
    torch.manual_seed(3)
    model = nn.Sequential(
        nn.Linear(32, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
    )
    sample = torch.randn(4, 32, dtype=torch.float32)

    rtx = get_target_preset("rtx_5060_8gb_16gb_ram")
    edge = get_target_preset("edge_cpu_4gb")

    rep_rtx = profile_model_on_target(model, sample, target=rtx, n_warmup=1, n_runs=2)
    rep_edge = profile_model_on_target(model, sample, target=edge, n_warmup=1, n_runs=2)

    assert rep_rtx.weight_bytes > 0
    assert rep_rtx.total_flops > 0
    assert rep_rtx.fits_in_vram
    assert rep_edge.fits_in_ram
    assert rep_rtx.measured_wall_ms is not None
    assert rep_rtx.measured_wall_ms >= 0.0
    # Canonical JSON round-trip
    rt = type(rep_rtx).from_json(rep_rtx.to_json())
    assert rt.canonical_digest() == rep_rtx.canonical_digest()

    # Amdahl bound, roofline regimes, and successive-halving budget conservation
    amdahl = amdahl_speedup_bound(serial_fraction=0.25, accel_factor=8.0)
    assert amdahl.strictly_below_ceiling
    assert amdahl.asymptotic_ceiling == pytest.approx(4.0)
    assert amdahl.speedup < amdahl.asymptotic_ceiling

    mem_roof = roofline_analysis(flops_w=1e9, bytes_q=1e9, target=rtx, dtype="bf16")
    comp_roof = roofline_analysis(flops_w=1e13, bytes_q=1e6, target=rtx, dtype="bf16")
    pcie_roof = roofline_analysis(
        flops_w=1e8, bytes_q=1e6, target=rtx, dtype="bf16", pcie_bytes=4e9
    )
    assert mem_roof.bottleneck == "memory_bound"
    assert comp_roof.bottleneck == "compute_bound"
    assert pcie_roof.bottleneck == "pcie_bound"

    sh_plan = successive_halving_budget(n_initial=16, r_initial=1.0, n_rounds=4, eta=2)
    assert sh_plan.budget_conserved
    assert sh_plan.final_survivors == 2

    # Exact minimum live-buffer DAG schedule beats naive order on a fork-join graph
    # Naive order executes heavy_a then heavy_b (keeping both 100 MB + 100 MB live simultaneously)
    # before consuming heavy_a -> light_a (1 MB). Optimal order consumes heavy_a -> light_a first!
    nodes = (
        DAGNode("heavy_a", inputs=("x",), output_bytes=100_000_000),
        DAGNode("heavy_b", inputs=("x",), output_bytes=100_000_000),
        DAGNode("light_a", inputs=("heavy_a",), output_bytes=1_000_000),
        DAGNode("light_b", inputs=("heavy_b",), output_bytes=1_000_000),
        DAGNode("join", inputs=("light_a", "light_b"), output_bytes=2_000_000),
    )
    sched = minimum_live_buffer_schedule(
        nodes,
        seed_inputs={"x": 4_000_000},
        keep_outputs=("join",),
        target=rtx,
    )
    assert sched.exact_optimal
    assert sched.peak_live_bytes < sched.baseline_order_peak_bytes
    assert sched.bytes_saved > 0
    assert sched.fits_vram

    # Step-aware mixed-precision schedule: feasible switch vs infeasible tight drift
    spec_ok = StepPrecisionSpec(
        step_lipschitz=(1.1, 1.2, 1.3, 1.5, 1.8, 2.0),
        step_magnitudes=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        stage1_err=1e-5,
        max_allowed_drift=0.05,
        fast_dtype="bf16",
        precise_dtype="fp32",
    )
    prec_ok = plan_step_aware_precision(spec_ok, target=rtx)
    assert prec_ok.feasible
    assert prec_ok.certified_drift <= spec_ok.max_allowed_drift
    assert prec_ok.estimated_speedup >= 1.0

    spec_impossible = StepPrecisionSpec(
        step_lipschitz=(2.0, 2.0, 2.0),
        step_magnitudes=(10.0, 10.0, 10.0),
        stage1_err=1.0,
        max_allowed_drift=1e-6,
    )
    prec_bad = plan_step_aware_precision(spec_impossible, target=rtx)
    assert not prec_bad.feasible

    # Error hierarchy sanity check
    assert issubclass(BenchError, arah.errors.ArahError)
    assert issubclass(TargetError, arah.errors.ArahError)


# --------------------------------------------------------------------- (e) Off-POSIX lazy check


def test_off_posix_fresh_subprocess_lazy_imports() -> None:
    """Fresh ``python -I`` subprocess with ``sys.modules['fcntl'] = None`` imports ``arah``,
    ``arah.donor``, ``arah.edit``, ``arah.bench``, and ``arah.tgt`` with zero eager
    ``arah.store`` or heavy submodule imports, and resolves every M5b + M6 lazy export."""
    src_root = str(Path(__file__).resolve().parent.parent / "src")
    code = f"""
import sys
sys.path.insert(0, {src_root!r})
sys.modules["fcntl"] = None

import arah
import arah.donor
import arah.edit
import arah.bench
import arah.tgt

# 1. Zero eager arah.store or heavy submodule imports
forbidden = [
    "arah.store",
    "arah.edit.transaction",
    "arah.edit.tracking",
    "arah.edit.algebra",
    "arah.donor.handle",
    "arah.donor.stream",
    "arah.donor.dissect",
    "arah.donor.select",
    "arah.donor.transplant",
    "arah.donor.growth",
    "arah.donor.merge",
    "arah.bench.tasks",
    "arah.bench.scorecard",
    "arah.bench.harness",
    "arah.tgt.profile",
    "arah.tgt.roofline",
    "arah.tgt.schedule",
]
loaded_forbidden = [m for m in forbidden if m in sys.modules]
assert not loaded_forbidden, f"Eagerly imported: {{loaded_forbidden}}"

# 2. __dir__() == list(__all__) on all top-level and updated packages
for pkg in (arah, arah.donor, arah.edit, arah.bench, arah.tgt):
    assert pkg.__dir__() == list(pkg.__all__), pkg.__name__
    assert dir(pkg) == sorted(pkg.__all__), pkg.__name__

# 3. Every newly wired top-level lazy export on arah resolves cleanly off-POSIX
new_top_level = (
    "bench",
    "tgt",
    "BenchError",
    "TargetError",
    "stream_layers",
    "stream_moe_block",
    "ground_donors",
    "compare_donors",
    "certify_standalone_subprocess",
    "profile_model_on_target",
    "minimum_live_buffer_schedule",
    "plan_step_aware_precision",
    "compose_patches",
    "PreRegisteredScorecard",
    "run_benchmark_suite",
)
for name in new_top_level:
    val = getattr(arah, name)
    assert val is not None, name

# 4. All 6 new donor submodules and edit.algebra resolve cleanly off-POSIX
for sub in ("stream", "dissect", "select", "transplant", "growth", "merge"):
    assert getattr(arah.donor, sub) is not None, sub
assert arah.edit.algebra is not None
assert callable(arah.edit)

# 5. arah.store still never imported
assert "arah.store" not in sys.modules
print("off-posix-lazy-ok")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.stdout.strip() == "off-posix-lazy-ok"
