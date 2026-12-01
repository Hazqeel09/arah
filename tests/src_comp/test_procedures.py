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
