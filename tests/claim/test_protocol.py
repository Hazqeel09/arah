"""Tests for the Experimental Protocol Compiler & information-flow verifier."""

from __future__ import annotations

import dataclasses

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.claim.protocol import (
    ActorRole,
    GuaranteeType,
    InfoChannel,
    ProtocolComplianceCertificate,
    ProtocolKind,
    ProtocolSpec,
    ProtocolStep,
    ProtocolViolation,
    compile_and_verify_protocol,
)
from arah.errors import ClaimError


def _valid_fresh_batches_spec() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_kind=ProtocolKind.fresh_batches,
        guarantee_type=GuaranteeType.online_fdr,
        null_hypothesis="candidate_delta <= 0",
        error_budget_alpha=0.05,
        dependence_assumption="sequential_supermartingale",
        max_holdout_queries=1,
    )


def test_valid_fresh_batches_and_honest_online_fdr_summary() -> None:
    spec = _valid_fresh_batches_spec()
    transcript = [
        ProtocolStep(
            step_id="s1_propose",
            actor=ActorRole.author,
            action="propose_edit_1",
            reads=(InfoChannel.practice,),
            panel_id="practice_0",
            item_digests=("p1", "p2"),
            influences_future_proposal=True,
        ),
        ProtocolStep(
            step_id="s2_gate_1",
            actor=ActorRole.evaluator,
            action="evaluate_batch_1",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
            panel_id="batch_1",
            item_digests=("b1_1", "b1_2"),
        ),
        ProtocolStep(
            step_id="s3_consume_1",
            actor=ActorRole.author,
            action="consume_decision_1",
            reads=(InfoChannel.gate_decision,),
            panel_id="batch_1",
            item_digests=("b1_1", "b1_2"),
            influences_future_proposal=True,
        ),
        ProtocolStep(
            step_id="s4_gate_2",
            actor=ActorRole.evaluator,
            action="evaluate_batch_2",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
            panel_id="batch_2",
            item_digests=("b2_1", "b2_2"),
        ),
        ProtocolStep(
            step_id="s5_final_holdout",
            actor=ActorRole.evaluator,
            action="evaluate_sealed_holdout",
            reads=(InfoChannel.holdout,),
            panel_id="holdout_final",
            item_digests=("h1", "h2"),
            artifact_frozen=True,
            influences_future_proposal=False,
        ),
    ]
    cert = compile_and_verify_protocol(spec, transcript)
    assert cert.is_sealed is True
    assert cert.passed is True
    assert cert.violations == ()
    assert "does NOT guarantee every accepted edit improves the model" in cert.guarantee_summary


def test_valid_decision_only_reuse_and_final_holdout_only() -> None:
    reuse_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.bounded_risk,
        null_hypothesis="risk_delta <= margin",
        error_budget_alpha=0.05,
        dependence_assumption="decision_only_martingale",
        degradation_margin=0.01,
        max_holdout_queries=1,
        max_gate_decisions=2,
    )
    reuse_transcript = [
        ProtocolStep(
            step_id="r1",
            actor=ActorRole.evaluator,
            action="gate_1",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
            panel_id="gate_panel",
            item_digests=("g1", "g2"),
        ),
        ProtocolStep(
            step_id="r2",
            actor=ActorRole.author,
            action="read_decision_1",
            reads=(InfoChannel.gate_decision,),
            influences_future_proposal=True,
        ),
        ProtocolStep(
            step_id="r3",
            actor=ActorRole.evaluator,
            action="gate_2",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
            panel_id="gate_panel",
            item_digests=("g1", "g2"),
        ),
        ProtocolStep(
            step_id="r4",
            actor=ActorRole.author,
            action="read_decision_2",
            reads=(InfoChannel.gate_decision,),
            influences_future_proposal=True,
        ),
        ProtocolStep(
            step_id="r5",
            actor=ActorRole.evaluator,
            action="final_holdout",
            reads=(InfoChannel.holdout,),
            panel_id="holdout",
            item_digests=("h1", "h2"),
            artifact_frozen=True,
        ),
    ]
    cert = compile_and_verify_protocol(reuse_spec, reuse_transcript)
    assert cert.passed is True
    assert cert.violations == ()

    holdout_spec = ProtocolSpec(
        protocol_kind=ProtocolKind.final_holdout_only,
        guarantee_type=GuaranteeType.fresh_holdout,
        null_hypothesis="no_improvement",
        error_budget_alpha=0.01,
        dependence_assumption="iid_sealed_holdout",
        max_holdout_queries=1,
    )
    holdout_cert = compile_and_verify_protocol(
        holdout_spec,
        [
            ProtocolStep(
                step_id="h1_dev",
                actor=ActorRole.author,
                action="develop_on_practice",
                reads=(InfoChannel.practice,),
                item_digests=("p1",),
                influences_future_proposal=True,
            ),
            ProtocolStep(
                step_id="h2_eval",
                actor=ActorRole.evaluator,
                action="final_sealed_eval",
                reads=(InfoChannel.holdout,),
                item_digests=("h_item_1",),
                artifact_frozen=True,
            ),
        ],
    )
    assert holdout_cert.passed is True
    assert holdout_cert.violations == ()


def test_violation_1_raw_gate_leak_direct_and_transitive() -> None:
    spec = _valid_fresh_batches_spec()
    # Direct pre-freeze raw gate read by author
    cert = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="leak_direct",
                actor=ActorRole.author,
                action="inspect_raw_gate_scores",
                reads=(InfoChannel.gate_raw,),
                artifact_frozen=False,
                influences_future_proposal=True,
            )
        ],
    )
    assert cert.passed is False
    assert "PROTOCOL VIOLATED" in cert.guarantee_summary
    assert any(v.code == "protocol.raw_gate_leak" for v in cert.violations)

    # Transitive leak via practice channel
    cert_trans = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="copy_raw",
                actor=ActorRole.evaluator,
                action="dump_raw_to_practice",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.practice,),
            ),
            ProtocolStep(
                step_id="author_reads_tainted",
                actor=ActorRole.author,
                action="propose_from_practice",
                reads=(InfoChannel.practice,),
                artifact_frozen=False,
                influences_future_proposal=True,
            ),
        ],
    )
    assert cert_trans.passed is False
    assert any(v.code == "protocol.raw_gate_leak" for v in cert_trans.violations)


def test_violation_2_item_reuse_and_panel_rebundling() -> None:
    spec = _valid_fresh_batches_spec()

    # Renamed/rebundled panel sharing items between practice and holdout
    cert_rebundle = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="s1",
                actor=ActorRole.author,
                action="practice_eval",
                reads=(InfoChannel.practice,),
                panel_id="practice_v1",
                item_digests=("item_shared", "item_p2"),
                influences_future_proposal=True,
            ),
            ProtocolStep(
                step_id="s2",
                actor=ActorRole.evaluator,
                action="holdout_eval",
                reads=(InfoChannel.holdout,),
                panel_id="renamed_holdout_v99",
                item_digests=("item_shared", "item_h2"),
                artifact_frozen=True,
            ),
        ],
    )
    assert cert_rebundle.passed is False
    assert any(v.code == "protocol.item_reuse_or_rebundle" for v in cert_rebundle.violations)

    # Querying same fresh-batch item_digests twice under fresh_batches (even with renamed panel)
    cert_fresh_reuse = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="b1",
                actor=ActorRole.evaluator,
                action="eval_batch_1",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.gate_decision,),
                panel_id="batch_1",
                item_digests=("d1", "d2"),
            ),
            ProtocolStep(
                step_id="b2_renamed",
                actor=ActorRole.evaluator,
                action="eval_batch_2",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.gate_decision,),
                panel_id="batch_2_totally_new",
                item_digests=("d2", "d3"),
            ),
        ],
    )
    assert cert_fresh_reuse.passed is False
    assert any(v.code == "protocol.item_reuse_or_rebundle" for v in cert_fresh_reuse.violations)


def test_violation_3_pre_freeze_human_and_dashboard_feedback_leak() -> None:
    spec = _valid_fresh_batches_spec()

    # Direct dashboard feedback leak
    cert_dash = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="dash_view",
                actor=ActorRole.dashboard,
                action="plot_gate_diagnostics",
                reads=(InfoChannel.gate_raw,),
                artifact_frozen=False,
                influences_future_proposal=True,
            )
        ],
    )
    assert cert_dash.passed is False
    assert any(v.code == "protocol.human_feedback_leak" for v in cert_dash.violations)

    # Indirect operator feedback leak via practice channel
    cert_op = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="op_inspect",
                actor=ActorRole.operator,
                action="inspect_gate_errors",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.practice,),
                artifact_frozen=False,
                influences_future_proposal=False,
            ),
            ProtocolStep(
                step_id="author_uses_notes",
                actor=ActorRole.author,
                action="edit_from_operator_notes",
                reads=(InfoChannel.practice,),
                artifact_frozen=False,
                influences_future_proposal=True,
            ),
        ],
    )
    assert cert_op.passed is False
    assert any(v.code == "protocol.human_feedback_leak" for v in cert_op.violations)


def test_violation_4_holdout_contamination_all_modes() -> None:
    spec = ProtocolSpec(
        protocol_kind=ProtocolKind.final_holdout_only,
        guarantee_type=GuaranteeType.fresh_holdout,
        null_hypothesis="no_gain",
        error_budget_alpha=0.05,
        dependence_assumption="iid",
        max_holdout_queries=1,
    )

    # 4a. Holdout queried before artifact_frozen=True
    cert_pre = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="early_holdout",
                actor=ActorRole.evaluator,
                action="peek_holdout",
                reads=(InfoChannel.holdout,),
                artifact_frozen=False,
            )
        ],
    )
    assert cert_pre.passed is False
    assert any(v.code == "protocol.holdout_contamination" for v in cert_pre.violations)

    # 4b. Holdout queried more than max_holdout_queries times
    cert_over = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="h1",
                actor=ActorRole.evaluator,
                action="eval_holdout_1",
                reads=(InfoChannel.holdout,),
                artifact_frozen=True,
            ),
            ProtocolStep(
                step_id="h2",
                actor=ActorRole.evaluator,
                action="eval_holdout_2",
                reads=(InfoChannel.holdout,),
                artifact_frozen=True,
            ),
        ],
    )
    assert cert_over.passed is False
    assert any(v.code == "protocol.holdout_contamination" for v in cert_over.violations)

    # 4c. Proposal step occurring AFTER a valid frozen holdout query
    cert_post = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="h1",
                actor=ActorRole.evaluator,
                action="eval_holdout",
                reads=(InfoChannel.holdout,),
                artifact_frozen=True,
            ),
            ProtocolStep(
                step_id="post_edit",
                actor=ActorRole.author,
                action="tweak_after_holdout",
                reads=(InfoChannel.practice,),
                artifact_frozen=False,
                influences_future_proposal=True,
            ),
        ],
    )
    assert cert_post.passed is False
    assert any(v.code == "protocol.holdout_contamination" for v in cert_post.violations)


def test_violation_5_calibration_reuse() -> None:
    spec = _valid_fresh_batches_spec()

    # Calibration feeds authoring proposal, then same calibration is reused
    cert_reuse = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="c1",
                actor=ActorRole.author,
                action="tune_using_calib",
                reads=(InfoChannel.calibration,),
                panel_id="calib_a",
                item_digests=("cal_1", "cal_2"),
                influences_future_proposal=True,
            ),
            ProtocolStep(
                step_id="c2",
                actor=ActorRole.evaluator,
                action="compute_conformal_quantile",
                reads=(InfoChannel.calibration,),
                panel_id="calib_a",
                item_digests=("cal_1", "cal_2"),
            ),
        ],
    )
    assert cert_reuse.passed is False
    assert any(v.code == "protocol.calibration_reuse" for v in cert_reuse.violations)

    # Provably fresh disjoint calibration panel with new panel_id & disjoint items is allowed
    cert_fresh = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="c1",
                actor=ActorRole.author,
                action="tune_using_calib_old",
                reads=(InfoChannel.calibration,),
                panel_id="calib_old",
                item_digests=("cal_1", "cal_2"),
                influences_future_proposal=True,
            ),
            ProtocolStep(
                step_id="c2",
                actor=ActorRole.evaluator,
                action="recalibrate_on_fresh",
                reads=(InfoChannel.calibration,),
                panel_id="calib_fresh",
                item_digests=("cal_3", "cal_4"),
            ),
        ],
    )
    assert cert_fresh.passed is True


def test_violation_6_decision_budget_and_channel_discipline() -> None:
    spec = ProtocolSpec(
        protocol_kind=ProtocolKind.decision_only_reuse,
        guarantee_type=GuaranteeType.bounded_risk,
        null_hypothesis="no_regret",
        error_budget_alpha=0.05,
        dependence_assumption="decision_martingale",
        max_gate_decisions=1,
    )

    # Exceeding max_gate_decisions
    cert_budget = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="d1",
                actor=ActorRole.evaluator,
                action="gate_1",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.gate_decision,),
            ),
            ProtocolStep(
                step_id="d2",
                actor=ActorRole.evaluator,
                action="gate_2",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.gate_decision,),
            ),
        ],
    )
    assert cert_budget.passed is False
    assert any(
        v.code == "protocol.decision_budget_or_channel_violation" for v in cert_budget.violations
    )

    # Leaking continuous gate_raw score to author instead of gate_decision
    cert_channel = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="leak_continuous",
                actor=ActorRole.author,
                action="read_continuous_gate",
                reads=(InfoChannel.gate_raw,),
                artifact_frozen=False,
                influences_future_proposal=False,
            )
        ],
    )
    assert cert_channel.passed is False
    assert any(
        v.code == "protocol.decision_budget_or_channel_violation" for v in cert_channel.violations
    )


def test_violation_7_guarantee_mismatch_and_invalid_inputs() -> None:
    # final_holdout_only claiming online_fdr -> ClaimError("claim.protocol_invalid")
    with pytest.raises(ClaimError) as exc_mm:
        ProtocolSpec(
            protocol_kind=ProtocolKind.final_holdout_only,
            guarantee_type=GuaranteeType.online_fdr,
            null_hypothesis="h0",
            error_budget_alpha=0.05,
            dependence_assumption="iid",
        )
    assert exc_mm.value.code == "claim.protocol_invalid"

    # decision_only_reuse claiming fresh_holdout -> ClaimError("claim.protocol_invalid")
    with pytest.raises(ClaimError) as exc_mm2:
        ProtocolSpec(
            protocol_kind=ProtocolKind.decision_only_reuse,
            guarantee_type=GuaranteeType.fresh_holdout,
            null_hypothesis="h0",
            error_budget_alpha=0.05,
            dependence_assumption="iid",
        )
    assert exc_mm2.value.code == "claim.protocol_invalid"

    # Invalid alpha values (bool, 0, 1, NaN, Inf, overflow)
    for bad_alpha in (0.0, 1.0, -0.05, float("nan"), float("inf"), True, 10**400):
        with pytest.raises(ClaimError) as exc_alpha:
            ProtocolSpec(
                protocol_kind=ProtocolKind.fresh_batches,
                guarantee_type=GuaranteeType.online_fdr,
                null_hypothesis="h0",
                error_budget_alpha=bad_alpha,  # type: ignore[arg-type]
                dependence_assumption="iid",
            )
        assert exc_alpha.value.code == "claim.protocol_invalid"

    # Duplicate step_id rejected
    spec = _valid_fresh_batches_spec()
    with pytest.raises(ClaimError) as exc_dup:
        compile_and_verify_protocol(
            spec,
            [
                ProtocolStep("dup", ActorRole.author, "a"),
                ProtocolStep("dup", ActorRole.author, "b"),
            ],
        )
    assert exc_dup.value.code == "claim.protocol_invalid"

    # Lone UTF-16 surrogate rejected
    with pytest.raises(ClaimError) as exc_surr:
        ProtocolStep("s1", ActorRole.author, "bad\ud800action")
    assert exc_surr.value.code == "claim.protocol_invalid"


def test_certificate_sealing_and_json_roundtrip() -> None:
    spec = _valid_fresh_batches_spec()
    step = ProtocolStep("s1", ActorRole.author, "work", reads=(InfoChannel.practice,))
    cert = compile_and_verify_protocol(spec, [step])
    assert cert.is_sealed is True
    assert cert.passed is True

    # 1. Direct construction refused
    with pytest.raises(ClaimError) as exc_direct:
        ProtocolComplianceCertificate(
            spec=spec,
            passed=True,
            violations=(),
            transcript_digest="a" * 64,
            certificate_digest="b" * 64,
            guarantee_summary="forged",
        )
    assert exc_direct.value.code == "claim.protocol_unsealed"

    # 2. dataclasses.replace refused
    with pytest.raises(ClaimError) as exc_replace:
        dataclasses.replace(cert, guarantee_summary="forged")
    assert exc_replace.value.code == "claim.protocol_unsealed"

    # 3. from_json demotes passed -> False and unseals certificate
    raw = cert.to_json()
    loaded = ProtocolComplianceCertificate.from_json(canonical_loads(canonical_dumps(raw)))
    assert loaded.is_sealed is False
    assert loaded.passed is False
    assert loaded.certificate_digest == cert.certificate_digest

    # 4. Tampered JSON digest refused
    tampered = dict(raw)
    tampered["guarantee_summary"] = "tampered summary"
    with pytest.raises(ClaimError) as exc_tamper:
        ProtocolComplianceCertificate.from_json(tampered)
    assert exc_tamper.value.code == "claim.protocol_tampered"

    # 5. Step / Spec / Violation JSON round-trips
    assert ProtocolStep.from_json(step.to_json()) == step
    assert ProtocolSpec.from_json(spec.to_json()) == spec
    viol = ProtocolViolation("s1", "protocol.raw_gate_leak", "msg", InfoChannel.gate_raw)
    assert ProtocolViolation.from_json(viol.to_json()) == viol


def test_thresholdout_budgeted_valid_and_practice_leak_violation() -> None:
    spec = ProtocolSpec(
        protocol_kind=ProtocolKind.thresholdout_budgeted,
        guarantee_type=GuaranteeType.fwer,
        null_hypothesis="no_overfit",
        error_budget_alpha=0.05,
        dependence_assumption="differential_privacy_thresholdout",
        max_holdout_queries=1,
        max_gate_decisions=2,
    )
    ok_cert = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="t1",
                actor=ActorRole.evaluator,
                action="thresholdout_query_1",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.gate_decision,),
            ),
            ProtocolStep(
                step_id="t2",
                actor=ActorRole.author,
                action="consume_thresholdout_1",
                reads=(InfoChannel.gate_decision,),
                influences_future_proposal=True,
            ),
        ],
    )
    assert ok_cert.passed is True
    assert "FWER" in ok_cert.guarantee_summary

    bad_cert = compile_and_verify_protocol(
        spec,
        [
            ProtocolStep(
                step_id="t_leak",
                actor=ActorRole.evaluator,
                action="write_raw_to_practice",
                reads=(InfoChannel.gate_raw,),
                writes=(InfoChannel.practice,),
            )
        ],
    )
    assert bad_cert.passed is False
    assert any(
        v.code == "protocol.decision_budget_or_channel_violation" for v in bad_cert.violations
    )
