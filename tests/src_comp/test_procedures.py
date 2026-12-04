"""Tests for arah.src_comp.procedures (model-agnostic repair procedure library)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from arah.errors import SourceError
from arah.run.loop import AuthoringRun, RunLimits
from arah.src_comp.procedures import (
    DiagnosticPrecondition,
    ProcedureLibrary,
    RepairProcedure,
    compute_procedure_digest,
)


def _winning_gate_scores() -> tuple[list[float], list[float], dict[str, list[float]]]:
    n = 40
    base = [0.2] * n
    edit = [0.95] * n
    controls = {"random_edit": [0.22] * n}
    return base, edit, controls


def _losing_gate_scores() -> tuple[list[float], list[float], dict[str, list[float]]]:
    n = 40
    base = [0.5] * n
    edit = [0.45] * n
    controls = {"random_edit": [0.5] * n}
    return base, edit, controls


def test_procedure_library_mine_deduplicate_match_and_cross_family_transfer() -> None:
    limits = RunLimits(max_epochs=10, max_forward_passes=500)
    run1 = AuthoringRun(limits)
    base, win, ctrl = _winning_gate_scores()
    _, lose, lose_ctrl = _losing_gate_scores()

    # 1. Single committed edit win
    rec_win = run1.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.92,
        baseline_gate_scores=base,
        edit_gate_scores=win,
        matched_control_scores=ctrl,
        forward_passes=20,
    )
    assert rec_win.committed is True

    # 2. Rejected edit (must NOT be mined as a winning repair procedure)
    rec_lose = run1.record_epoch(
        edit_family="scale_region",
        practice_metric=0.40,
        baseline_gate_scores=base,
        edit_gate_scores=lose,
        matched_control_scores=lose_ctrl,
        forward_passes=20,
    )
    assert rec_lose.committed is False

    # 3. Promoted multi-step exploratory branch win
    run1.begin_exploratory_branch("joint_fix")
    run1.record_exploratory_step(edit_family="ridge_fit", practice_metric=0.70, forward_passes=15)
    run1.record_exploratory_step(
        edit_family="null_space_fit", practice_metric=0.95, forward_passes=15
    )
    rec_prom = run1.promote_exploratory_branch(
        practice_metric=0.96,
        baseline_gate_scores=base,
        edit_gate_scores=win,
        matched_control_scores=ctrl,
        forward_passes=10,
    )
    assert rec_prom.committed is True

    lib = ProcedureLibrary()
    sig = {
        "capacity_verdict": "underfitting_head",
        "fault_pattern": "head_residual_bias",
        "causal_share": 0.65,
        "epistasis_ratio": 0.2,
    }
    mined = lib.mine_from_run(
        run1,
        model_family="mlp_v1",
        diagnostic_signature=sig,
        preservation_checks=("matched_controls", "null_drift_bound"),
    )
    assert len(mined) == 2
    pipelines = {p.edit_pipeline for p in mined}
    assert pipelines == {("null_space_fit",), ("ridge_fit", "null_space_fit")}
    assert all(p.source_families == ("mlp_v1",) for p in mined)

    # Deduplicating/merging from a second model family run increments successes & source_families
    run2 = AuthoringRun(limits)
    run2.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.93,
        baseline_gate_scores=base,
        edit_gate_scores=win,
        matched_control_scores=ctrl,
        forward_passes=18,
    )
    mined2 = lib.mine_from_run(
        run2,
        model_family="transformer_small",
        diagnostic_signature=sig,
        preservation_checks=("matched_controls",),
    )
    assert len(mined2) == 1
    assert len(lib) == 2  # deduplicated!
    merged = mined2[0]
    assert merged.successes == 2
    assert merged.source_families == ("mlp_v1", "transformer_small")

    # Match on an unseen model family
    unseen_sig = {
        "capacity_verdict": "underfitting_head",
        "fault_pattern": "head_residual_bias",
        "causal_share": 0.80,
        "epistasis_ratio": 0.15,
    }
    matched = lib.match(unseen_sig)
    assert len(matched) == 2
    assert matched[0].procedure_id == merged.procedure_id  # higher verified_families count!

    # Record successful cross-family transfer
    updated = lib.record_transfer_outcome(
        merged.procedure_id,
        target_family="convnext_tiny",
        succeeded=True,
        eval_cost_ratio=0.6,
    )
    assert "convnext_tiny" in updated.verified_families
    assert updated.cross_family_verified is True
    assert updated.successes == 3

    # Record failures/false repairs on the other procedure -> demoted below thresholds!
    other_id = next(p.procedure_id for p in mined if p.procedure_id != merged.procedure_id)
    lib.record_transfer_outcome(
        other_id, target_family="ssm_v1", succeeded=False, false_repair=True
    )
    lib.record_transfer_outcome(
        other_id, target_family="ssm_v2", succeeded=False, false_repair=False
    )
    post_match = lib.match(unseen_sig, min_success_rate=0.5, max_false_repair_rate=0.1)
    assert [p.procedure_id for p in post_match] == [merged.procedure_id]

    # Canonical JSON round-trip
    raw_json = lib.to_json()
    assert json.dumps(raw_json, allow_nan=False)
    reloaded = ProcedureLibrary.from_json(raw_json)
    assert reloaded.to_json() == raw_json


def test_procedure_library_freeze_blocks_mutation() -> None:
    pre = DiagnosticPrecondition(
        capacity_verdicts=("underfitting_head",),
        fault_pattern="local_mlp_outlier",
        min_causal_share=0.5,
    )
    pipe = ("null_space_fit",)
    proc = RepairProcedure(
        procedure_id="proc-001",
        name="null_space_local_fix",
        precondition=pre,
        edit_pipeline=pipe,
        preservation_checks=("matched_controls",),
        source_families=("fam_a",),
        verified_families=("fam_a",),
        successes=2,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.8,
        procedure_digest=compute_procedure_digest(pre, pipe, ("matched_controls",)),
    )
    lib = ProcedureLibrary([proc])
    frozen = lib.freeze()
    assert frozen is lib
    assert lib.is_frozen is True

    # Reading/matching still works while frozen
    matched = lib.match(
        {
            "capacity_verdict": "underfitting_head",
            "fault_pattern": "local_mlp_outlier",
            "causal_share": 0.9,
        }
    )
    assert len(matched) == 1

    # All mutations are refused with code="src.frozen"
    with pytest.raises(SourceError) as exc1:
        lib.add(proc)
    assert exc1.value.code == "src.frozen"

    with pytest.raises(SourceError) as exc2:
        lib.record_transfer_outcome("proc-001", target_family="fam_b", succeeded=True)
    assert exc2.value.code == "src.frozen"

    run = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=100))
    with pytest.raises(SourceError) as exc3:
        lib.mine_from_run(
            run,
            model_family="fam_b",
            diagnostic_signature={"fault_pattern": "local_mlp_outlier"},
        )
    assert exc3.value.code == "src.frozen"


def test_procedure_library_forbids_raw_weight_deltas_and_invalid_inputs() -> None:
    lib = ProcedureLibrary()
    run = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=100))

    # Forbidden raw weight keys / torch.Tensor / np.ndarray payloads
    for bad_sig in (
        {"fault_pattern": "bias", "delta_w": [[1.0, 2.0]]},
        {"fault_pattern": "bias", "weights": [0.1, 0.2]},
        {"fault_pattern": "bias", "state_dict": {}},
        {"fault_pattern": "bias", "payload": torch.zeros(3)},
        {"fault_pattern": "bias", "payload": np.zeros(3)},
        {"fault_pattern": "bias", "payload": b"rawbytes"},
    ):
        with pytest.raises(SourceError) as exc_info:
            lib.mine_from_run(run, model_family="m1", diagnostic_signature=bad_sig)
        assert exc_info.value.code == "src.raw_weights_forbidden"

        with pytest.raises(SourceError) as exc_info2:
            lib.match(bad_sig)
        assert exc_info2.value.code == "src.raw_weights_forbidden"

    # Strict validation: bool, NaN/Inf, 10**400, lone UTF-16 surrogates
    with pytest.raises(SourceError):
        DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="ok", min_causal_share=True)  # type: ignore[arg-type]
    with pytest.raises(SourceError):
        DiagnosticPrecondition(
            capacity_verdicts=(), fault_pattern="ok", min_causal_share=float("nan")
        )
    with pytest.raises(SourceError):
        DiagnosticPrecondition(
            capacity_verdicts=(), fault_pattern="ok", max_epistasis_ratio=10**400
        )
    with pytest.raises(SourceError):
        DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="bad\ud800pattern")


def test_procedure_library_rejects_matrices_large_vectors_substrings_and_embedded_steps() -> None:
    lib = ProcedureLibrary()
    run = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=100))

    # 1. 2D numeric matrix under benign key
    # 2. Large numeric vector (len > 8) under benign key
    # 3. Forbidden weight/lora/delta/tensor/grad/param_values key substrings
    for bad_sig in (
        {"fault_pattern": "bias", "matrix": [[0.1, 0.2], [0.3, 0.4]]},
        {"fault_pattern": "bias", "vec": [0.1] * 1000},
        {"fault_pattern": "bias", "lora_a": 1},
        {"fault_pattern": "bias", "my_weights": 1},
        {"fault_pattern": "bias", "layer_grad": 0.5},
        {"fault_pattern": "bias", "param_values": [0.1, 0.2]},
        {"fault_pattern": "bias", "delta_w_layer0": 0.1},
    ):
        with pytest.raises(SourceError) as exc1:
            lib.mine_from_run(run, model_family="m1", diagnostic_signature=bad_sig)
        assert exc1.value.code == "src.raw_weights_forbidden"

        with pytest.raises(SourceError) as exc2:
            lib.match(bad_sig)
        assert exc2.value.code == "src.raw_weights_forbidden"

    # 4. Embedded numeric arrays/brackets or forbidden weight keywords in edit_pipeline
    pre = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="bias")
    for bad_step in (
        "apply_raw_weights:[0.1,0.2,0.3]",
        "inject_array:[0.1,0.2,0.3]",
        "load_state_dict",
        "apply_lora_delta",
        "step_0.1,0.2,0.3,0.4",
    ):
        with pytest.raises(SourceError) as exc_step:
            compute_procedure_digest(pre, (bad_step,))
        assert exc_step.value.code == "src.raw_weights_forbidden"

        with pytest.raises(SourceError) as exc_proc:
            RepairProcedure(
                procedure_id="proc-bad",
                name="bad",
                precondition=pre,
                edit_pipeline=(bad_step,),
                preservation_checks=(),
                source_families=(),
                verified_families=(),
                successes=1,
                failures=0,
                false_repairs=0,
                mean_eval_cost_ratio=1.0,
                procedure_digest="a" * 64,
            )
        assert exc_proc.value.code == "src.raw_weights_forbidden"


def test_procedures_from_json_rejects_strings_non_iterables_and_forged_digest() -> None:
    # DiagnosticPrecondition.from_json rejects str/int for capacity_verdicts
    for bad_cv in ("abc", 123, {"a": 1}):
        with pytest.raises(SourceError) as exc:
            DiagnosticPrecondition.from_json(
                {
                    "capacity_verdicts": bad_cv,
                    "fault_pattern": "bias",
                    "min_causal_share": 0.0,
                    "max_epistasis_ratio": None,
                }
            )
        assert exc.value.code == "src.invalid"

    # RepairProcedure.from_json rejects str/int for list fields
    pre = DiagnosticPrecondition(capacity_verdicts=("underfitting_head",), fault_pattern="bias")
    pipe = ("ridge_fit",)
    valid_proc = RepairProcedure(
        procedure_id="proc-valid",
        name="valid_proc",
        precondition=pre,
        edit_pipeline=pipe,
        preservation_checks=("matched_controls",),
        source_families=("mlp_v1",),
        verified_families=("mlp_v1",),
        successes=1,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=1.0,
        procedure_digest=compute_procedure_digest(pre, pipe, ("matched_controls",)),
    )
    base_json = valid_proc.to_json()

    for field, bad_val in (
        ("edit_pipeline", "ridge_fit"),
        ("edit_pipeline", 123),
        ("preservation_checks", "abc"),
        ("source_families", "mlp_v1"),
        ("verified_families", 456),
    ):
        bad_json = dict(base_json)
        bad_json[field] = bad_val
        with pytest.raises(SourceError) as exc:
            RepairProcedure.from_json(bad_json)
        assert exc.value.code == "src.invalid"

    # Forged / tampered procedure_digest rejected with src.digest_mismatch
    with pytest.raises(SourceError) as exc_dig:
        RepairProcedure(
            procedure_id="proc-forged",
            name="forged",
            precondition=pre,
            edit_pipeline=pipe,
            preservation_checks=("matched_controls",),
            source_families=("mlp_v1",),
            verified_families=("mlp_v1",),
            successes=1,
            failures=0,
            false_repairs=0,
            mean_eval_cost_ratio=1.0,
            procedure_digest="0" * 64,
        )
    assert exc_dig.value.code == "src.digest_mismatch"

    tampered = dict(base_json)
    tampered["edit_pipeline"] = ["null_space_fit"]
    with pytest.raises(SourceError) as exc_tamp:
        RepairProcedure.from_json(tampered)
    assert exc_tamp.value.code == "src.digest_mismatch"


def test_procedures_token_boundary_allows_benign_identifiers_and_rejects_raw_tokens() -> None:
    lib = ProcedureLibrary()
    run = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=100))
    pre = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="bias")

    # Benign ARAH identifiers containing 'lora' or 'grad' as substrings MUST pass cleanly
    allowed_names = (
        "exploratory_ridge_fit",
        "degradation_guard",
        "degradation_rate",
        "gradual_prune",
    )
    benign_sig: dict[str, object] = {
        "fault_pattern": "bias",
        "exploratory_ridge_fit": True,
        "degradation_guard": 0.99,
        "degradation_rate": 0.02,
        "gradual_prune": "enabled",
    }
    assert lib.match(benign_sig) == ()
    assert lib.mine_from_run(run, model_family="mlp_v1", diagnostic_signature=benign_sig) == ()

    digest = compute_procedure_digest(pre, allowed_names, ("degradation_guard",))
    proc = RepairProcedure(
        procedure_id="proc-benign-tokens",
        name="exploratory_degradation_guard",
        precondition=pre,
        edit_pipeline=allowed_names,
        preservation_checks=("degradation_guard",),
        source_families=("mlp_v1",),
        verified_families=("mlp_v1",),
        successes=1,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.9,
        procedure_digest=digest,
    )
    assert proc.edit_pipeline == allowed_names

    # Token-bounded raw-weight identifiers and compound substrings MUST still fail
    rejected_tokens = (
        "lora",
        "lora_a",
        "apply_lora_delta",
        "grad",
        "grads",
        "layer_grad",
        "layer_grads",
        "apply_gradient",
        "gradient_step",
        "weight_norm",
        "delta_w_proj",
        "raw_delta_patch",
        "param_delta_buf",
        "param_value_map",
        "tensor_dump",
        "state_dict_v1",
        "ndarray_copy",
        "checkpoint_blob",
        "safetensor_path",
    )
    for bad in rejected_tokens:
        with pytest.raises(SourceError) as exc_key:
            lib.match({"fault_pattern": "bias", bad: 1})
        assert exc_key.value.code == "src.raw_weights_forbidden", bad

        with pytest.raises(SourceError) as exc_step:
            compute_procedure_digest(pre, (bad,))
        assert exc_step.value.code == "src.raw_weights_forbidden", bad

    # 'reweight_subset_mass' and allowlisted reweight variants remain valid operation names
    for ok_reweight in ("reweight_subset_mass", "reweight", "adaptive_reweighting", "reweighted_x"):
        reweight_dig = compute_procedure_digest(pre, (ok_reweight,))
        assert len(reweight_dig) == 64

    # LOW-3: Concatenated / camelCase weight keys and steps MUST still be rejected!
    for bad_concat in (
        "rawweights",
        "weightMatrix",
        "weightDelta",
        "fc1weight",
        "preweight",
        "reweightMatrix",
        "reweight_weight_delta",
    ):
        with pytest.raises(SourceError) as exc_ck:
            lib.match({"fault_pattern": "bias", bad_concat: 1})
        assert exc_ck.value.code == "src.raw_weights_forbidden", bad_concat

        with pytest.raises(SourceError) as exc_cs:
            compute_procedure_digest(pre, (bad_concat,))
        assert exc_cs.value.code == "src.raw_weights_forbidden", bad_concat


def test_default_library_and_negative_guardrails_backwards_compat() -> None:
    # 1. Backwards compatibility: standard RepairProcedure omits guardrail keys in to_json()
    pre = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="data_starved_classification")
    pos = RepairProcedure(
        procedure_id="proc-pos-compat",
        name="compat_pos",
        precondition=pre,
        edit_pipeline=("rlda_fit",),
        preservation_checks=("matched_controls",),
        source_families=("mlp",),
        verified_families=("mlp",),
        successes=3,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.5,
        procedure_digest=compute_procedure_digest(pre, ("rlda_fit",), ("matched_controls",)),
    )
    pos_json = pos.to_json()
    assert "is_negative_guardrail" not in pos_json
    assert "guardrail_reason" not in pos_json
    assert RepairProcedure.from_json(pos_json) == pos

    # Invalid: guardrail_reason without is_negative_guardrail=True
    with pytest.raises(SourceError) as exc_gr:
        RepairProcedure(
            procedure_id="proc-bad-gr",
            name="bad_gr",
            precondition=pre,
            edit_pipeline=("rlda_fit",),
            preservation_checks=(),
            source_families=(),
            verified_families=(),
            successes=1,
            failures=0,
            false_repairs=0,
            mean_eval_cost_ratio=1.0,
            procedure_digest=compute_procedure_digest(pre, ("rlda_fit",)),
            is_negative_guardrail=False,
            guardrail_reason="not allowed on positive proc",
        )
    assert exc_gr.value.code == "src.invalid"

    # 2. ProcedureLibrary.default_library() contains >= 10 positive + 4 negative guardrails
    lib = ProcedureLibrary.default_library()
    lib2 = ProcedureLibrary.default_library()
    assert lib is not lib2

    positives = [p for p in lib.procedures if not p.is_negative_guardrail]
    guardrails = [p for p in lib.procedures if p.is_negative_guardrail]
    assert len(positives) == 19
    assert len(guardrails) == 5
    assert len(lib) == 24

    expected_positive_pipelines = {
        "data_starved_classification": ("rlda_fit",),
        "high_ece_miscalibration": ("fit_temperature_oof",),
        "representation_sink_collapse": ("auto_whitened_procrustes",),
        "localized_class_confusion": ("reweight_subset_mass",),
        "multiclass_nll_optimization": ("multinomial_irls_fit",),
        "capacity_rank_starved": ("solve_residual_block", "stream_ridge_fit"),
        "redundant_sublayer_depth": ("carve_sublayers",),
        "correlated_model_ensemble": ("optimal_correlated_fusion",),
        "high_sign_epistasis": ("joint_edit",),
        "robotics_linear_stabilization": ("compile_lqr_circuit",),
    }
    for pattern, expected_pipe in expected_positive_pipelines.items():
        matched = lib.match({"fault_pattern": pattern})
        assert len(matched) >= 1, f"missing default positive procedure for {pattern}"
        assert all(not p.is_negative_guardrail for p in matched)
        assert any(p.edit_pipeline == expected_pipe for p in matched), (
            f"expected pipeline {expected_pipe} for {pattern}, "
            f"got {[p.edit_pipeline for p in matched]}"
        )

    expected_guardrail_names = {
        "block_uncentered_project_out_dense",
        "block_unprotected_multi_donor_imprint",
        "block_raw_mse_ridge_data_starved_clf",
        "block_transductive_batch_norm_under_shift",
        "block_redundant_correlated_compute",
    }
    assert {g.name for g in guardrails} == expected_guardrail_names
    assert all(g.guardrail_reason for g in guardrails)

    # match(sig) omits guardrails by default; include_guardrails=True includes them;
    # matched_guardrails(sig) returns active guardrails directly.
    sig = {"fault_pattern": "data_starved_classification"}
    pos_only = lib.match(sig)
    assert all(not p.is_negative_guardrail for p in pos_only)
    with_guards = lib.match(sig, include_guardrails=True)
    assert any(p.is_negative_guardrail for p in with_guards)
    guards = lib.matched_guardrails(sig)
    assert len(guards) == 1
    assert guards[0].name == "block_raw_mse_ridge_data_starved_clf"
    assert "ridge_fit" in guards[0].edit_pipeline

    # Canonical JSON round-trip preserves both positive procedures and negative guardrails
    raw = lib.to_json()
    assert json.dumps(raw, allow_nan=False)
    reloaded = ProcedureLibrary.from_json(raw)
    assert reloaded.to_json() == raw
    assert len(reloaded.matched_guardrails(sig)) == 1
