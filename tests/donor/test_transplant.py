"""Tests for INH.4 & INH.12 local-equivalence transplants, Surgical Compilation Ladder,
pre-flight teacher signal audit, and mandatory 3-arm teacher ablation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah.donor.transplant import (
    LocalEquivalenceResult,
    SurgicalLadderResult,
    SurgicalLadderRung,
    TeacherSignalAudit,
    ThreeArmTeacherAblationResult,
    TransplantPlan,
    audit_teacher_signal,
    check_local_equivalence,
    evaluate_surgical_ladder,
    evaluate_three_arm_teacher_ablation,
    plan_transplant,
)
from arah.errors import DonorError, EvalError

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64
_HEX_D = "d" * 64


class TestTransplantPlanAndLocalEquivalence:
    def test_exact_interface_identity_permutation_rotation(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(4, 4, dtype=torch.float64)
        probes = [torch.randn(4, dtype=torch.float64) for _ in range(5)]

        plan_id = plan_transplant(
            donor_digest=_HEX_A,
            unit_name="blocks.0.mlp",
            interface_kind="identity",
            input_map_digest=_HEX_B,
            output_map_digest=_HEX_C,
        )
        assert isinstance(plan_id, TransplantPlan)
        assert plan_id.scope_note == "local-unit-only-not-whole-model"

        res = check_local_equivalence(
            lambda x: w @ x,
            lambda x: w @ x,
            probes,
            plan=plan_id,
            atol=0.0,
            rtol=0.0,
        )
        assert isinstance(res, LocalEquivalenceResult)
        assert res.passed is True
        assert res.claim_kind == "exact"
        assert res.max_abs_diff == 0.0
        assert res.whole_model_quality_claimed is False
        assert res.n_probes == 5
        assert res.min_required_probes == 1
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

        # Certified orthogonal rotation interface
        q, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
        plan_rot = TransplantPlan(
            donor_digest=_HEX_A,
            unit_name="blocks.0.mlp",
            interface_kind="certified_rotation",
            input_map_digest=_HEX_B,
            output_map_digest=_HEX_C,
        )
        res_rot = check_local_equivalence(
            lambda x: w @ x,
            lambda x: q.T @ ((q @ w @ q.T) @ (q @ x)),
            probes,
            plan=plan_rot,
            atol=1e-12,
            rtol=1e-12,
        )
        assert res_rot.passed is True
        assert res_rot.claim_kind == "exact"
        assert res_rot.whole_model_quality_claimed is False

    def test_fitted_interface_enforces_certification_sample_size_59(self) -> None:
        plan_fit = TransplantPlan(
            donor_digest=_HEX_A,
            unit_name="blocks.2.attn",
            interface_kind="fitted",
            input_map_digest=_HEX_B,
            output_map_digest=_HEX_C,
        )
        # 58 probes at alpha=0.05, delta=0.05 MUST be refused (n_min == 59!)
        probes_58 = [torch.tensor([float(i)], dtype=torch.float32) for i in range(58)]
        with pytest.raises(DonorError) as exc:
            check_local_equivalence(
                lambda x: x * 2.0,
                lambda x: x * 2.0,
                probes_58,
                plan=plan_fit,
                alpha=0.05,
                delta=0.05,
            )
        assert exc.value.code == "donor.transplant_underpowered"

        # 59 probes succeeds and labels claim_kind == "empirical"
        probes_59 = [torch.tensor([float(i)], dtype=torch.float32) for i in range(59)]
        res = check_local_equivalence(
            lambda x: x * 2.0,
            lambda x: x * 2.0 + 1e-6,
            probes_59,
            plan=plan_fit,
            alpha=0.05,
            delta=0.05,
            atol=1e-5,
            rtol=1e-5,
        )
        assert res.passed is True
        assert res.claim_kind == "empirical"
        assert res.min_required_probes == 59
        assert res.whole_model_quality_claimed is False

    def test_detects_mismatch_and_rejects_nonfinite_or_bad_inputs(self) -> None:
        plan = TransplantPlan(_HEX_A, "u", "permutation", _HEX_B, _HEX_C)
        probes = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        res = check_local_equivalence(
            lambda x: x,
            lambda x: x + 0.1,
            probes,
            plan=plan,
            atol=1e-5,
            rtol=1e-5,
        )
        assert res.passed is False
        assert res.failed_probe_indices == (0, 1)
        assert res.whole_model_quality_claimed is False

        # Non-finite output rejected cleanly
        with pytest.raises(DonorError) as exc:
            check_local_equivalence(
                lambda x: x,
                lambda x: torch.tensor([float("nan"), 0.0]),
                probes,
                plan=plan,
            )
        assert exc.value.code == "donor.transplant_nonfinite"

        # Empty probes rejected
        with pytest.raises(DonorError):
            check_local_equivalence(lambda x: x, lambda x: x, [], plan=plan)

        # Invalid interface kind rejected
        with pytest.raises(DonorError):
            TransplantPlan(_HEX_A, "u", "arbitrary", _HEX_B, _HEX_C)  # type: ignore[arg-type]

        # Cannot forge whole_model_quality_claimed=True
        with pytest.raises(DonorError):
            LocalEquivalenceResult(
                plan=plan,
                passed=True,
                claim_kind="exact",
                n_probes=1,
                min_required_probes=1,
                max_abs_diff=0.0,
                max_rel_diff=0.0,
                atol=1e-5,
                rtol=1e-5,
                alpha=0.05,
                delta=0.05,
                n_failed_probes=0,
                failed_probe_indices=(),
                whole_model_quality_claimed=True,  # type: ignore[arg-type]
            )


class TestSurgicalCompilationLadder:
    def test_detects_cliff_and_reports_best_safe_rung(self) -> None:
        rungs = [
            SurgicalLadderRung("100%_donor", 1_000_000, 0.90, 25.0, 4_000_000),
            SurgicalLadderRung("50%_pruned", 500_000, 0.89, 14.0, 2_000_000),
            SurgicalLadderRung("20%_core", 200_000, 0.87, 7.0, 800_000),
            SurgicalLadderRung("standalone_5%", 50_000, 0.62, 2.5, 200_000),
        ]
        res = evaluate_surgical_ladder(rungs, cliff_drop_threshold=0.05)
        assert isinstance(res, SurgicalLadderResult)
        assert res.cliff_detected is True
        assert res.cliff_detected_at_rung == "standalone_5%"
        assert res.best_safe_rung == "20%_core"
        assert res.monotone_param_reduction is True
        assert res.rungs[0].quality_retention_ratio == pytest.approx(1.0)
        assert res.rungs[2].quality_retention_ratio == pytest.approx(0.87 / 0.90)
        assert res.rungs[3].is_cliff is True
        assert res.rungs[2].speedup_vs_baseline == pytest.approx(25.0 / 7.0)
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_no_cliff_reaches_final_standalone_rung(self) -> None:
        rungs = [
            SurgicalLadderRung("100%_donor", 1000, 0.80, 10.0, 4096),
            SurgicalLadderRung("50%_pruned", 500, 0.79, 5.0, 2048),
            SurgicalLadderRung("standalone", 200, 0.78, 2.0, 1024),
        ]
        res = evaluate_surgical_ladder(rungs, cliff_drop_threshold=0.05)
        assert res.cliff_detected is False
        assert res.cliff_detected_at_rung is None
        assert res.best_safe_rung == "standalone"

    def test_lower_is_better_metric_cliff_detection(self) -> None:
        rungs = [
            SurgicalLadderRung("full", 1000, 10.0, 20.0, 4096),
            SurgicalLadderRung("pruned", 500, 10.2, 10.0, 2048),
            SurgicalLadderRung("over_pruned", 100, 18.0, 3.0, 512),
        ]
        res = evaluate_surgical_ladder(rungs, cliff_drop_threshold=0.10, higher_is_better=False)
        assert res.cliff_detected is True
        assert res.cliff_detected_at_rung == "over_pruned"
        assert res.best_safe_rung == "pruned"

    def test_rejects_empty_duplicate_or_invalid_rungs(self) -> None:
        with pytest.raises(DonorError):
            evaluate_surgical_ladder([])
        with pytest.raises(DonorError):
            evaluate_surgical_ladder(
                [
                    SurgicalLadderRung("r0", 100, 0.9, 1.0, 100),
                    SurgicalLadderRung("r0", 50, 0.8, 0.5, 50),
                ]
            )
        with pytest.raises(DonorError):
            SurgicalLadderRung("bad", True, 0.9, 1.0, 100)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            SurgicalLadderRung("bad", 100, float("nan"), 1.0, 100)
        with pytest.raises(DonorError):
            SurgicalLadderRung("bad", 100, 0.9, -1.0, 100)
        with pytest.raises(DonorError):
            SurgicalLadderRung("bad", 100, 0.9, 1.0, -10)


class TestTeacherSignalAuditAndThreeArmAblation:
    def test_audit_teacher_signal_passes_above_surrogate_paradox_cone(self) -> None:
        # 0.8^2 + 0.8^2 = 1.28 > 1 -> sign guaranteed!
        audit = audit_teacher_signal(0.8, 0.8)
        assert isinstance(audit, TeacherSignalAudit)
        assert audit.sign_guaranteed is True
        assert audit.passed is True
        assert audit.pathway == "trained"
        assert audit.rho_teacher_truth_lower > 0.0
        assert canonical_loads(canonical_dumps(audit.to_json())) == audit.to_json()

    def test_audit_teacher_signal_refuses_surrogate_paradox_regime(self) -> None:
        # 0.7^2 + 0.7^2 = 0.98 < 1 -> sign NOT guaranteed!
        audit = audit_teacher_signal(0.7, 0.7)
        assert audit.sign_guaranteed is False
        assert audit.passed is False
        assert audit.rho_teacher_truth_lower < 0.0

    def test_audit_teacher_signal_optional_hat_matrix_and_goodhart(self) -> None:
        h = np.eye(4) * 0.5
        audit = audit_teacher_signal(
            0.85,
            0.85,
            hat_matrix=h,
            q_weights=[0.25, 0.25, 0.25, 0.25],
            p0_weights=[0.25, 0.25, 0.25, 0.25],
            error_std=0.1,
        )
        assert audit.passed is True
        assert audit.linear_null_r2 == pytest.approx(0.25)
        assert audit.goodhart_bound is not None
        assert audit.goodhart_bound.chi2 == pytest.approx(0.0)

    @pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1.5, -1.5, 1j, 10**400])
    def test_audit_teacher_signal_rejects_bad_inputs(self, bad: object) -> None:
        with pytest.raises((DonorError, EvalError)):
            audit_teacher_signal(bad, 0.8)  # type: ignore[arg-type]

    def test_three_arm_teacher_ablation_trained_pathway_and_filtering_verdict(self) -> None:
        gt = [0.60] * 40
        unfiltered = [0.55] * 40  # noisy teacher hurts vs GT
        soft = [0.80] * 40  # soft-confidence weighting beats both!

        res = evaluate_three_arm_teacher_ablation(
            gt,
            unfiltered,
            soft,
            teacher_digest=_HEX_A,
            student_init_digest=_HEX_B,
            data_digest=_HEX_C,
            teacher_cache_digest=_HEX_D,
            trainable_regions=("blocks.0.mlp",),
            seed=7,
        )
        assert isinstance(res, ThreeArmTeacherAblationResult)
        assert res.pathway == "trained"
        assert res.n_items == 40
        assert res.unfiltered_beats_ground_truth is False
        assert res.soft_weighted_beats_ground_truth is True
        assert res.soft_weighted_beats_unfiltered is True
        assert res.teacher_beats_ground_truth is True
        assert res.filtering_verdict == "helped"
        assert res.winner == "soft_weighted_teacher"
        assert res.soft_vs_gt_significant is True
        assert res.soft_vs_unfiltered_significant is True
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_three_arm_ablation_detects_when_filtering_hurt(self) -> None:
        res = evaluate_three_arm_teacher_ablation(
            0.70,
            0.80,
            0.74,
            teacher_digest=_HEX_A,
            student_init_digest=_HEX_B,
            data_digest=_HEX_C,
            teacher_cache_digest=_HEX_D,
        )
        assert res.pathway == "trained"
        assert res.filtering_verdict == "hurt"
        assert res.winner == "unfiltered_teacher"
        assert res.teacher_beats_ground_truth is True

    def test_three_arm_ablation_refuses_written_pathway(self) -> None:
        with pytest.raises(DonorError) as exc:
            evaluate_three_arm_teacher_ablation(
                0.70,
                0.80,
                0.85,
                teacher_digest=_HEX_A,
                student_init_digest=_HEX_B,
                data_digest=_HEX_C,
                teacher_cache_digest=_HEX_D,
                pathway="written",  # type: ignore[arg-type]
            )
        assert exc.value.code == "donor.distill_not_written"

    def test_three_arm_ablation_rejects_mismatched_or_invalid_inputs(self) -> None:
        # Mixed scalar and sequence
        with pytest.raises(DonorError):
            evaluate_three_arm_teacher_ablation(
                0.7,
                [0.8, 0.9],
                [0.85, 0.9],
                teacher_digest=_HEX_A,
                student_init_digest=_HEX_B,
                data_digest=_HEX_C,
                teacher_cache_digest=_HEX_D,
            )
        # Mismatched sequence lengths
        with pytest.raises(DonorError):
            evaluate_three_arm_teacher_ablation(
                [0.7, 0.7],
                [0.8],
                [0.85, 0.85],
                teacher_digest=_HEX_A,
                student_init_digest=_HEX_B,
                data_digest=_HEX_C,
                teacher_cache_digest=_HEX_D,
            )
        # Negative zero canonicalized
        res = evaluate_three_arm_teacher_ablation(
            -0.0,
            -0.0,
            -0.0,
            teacher_digest=_HEX_A,
            student_init_digest=_HEX_B,
            data_digest=_HEX_C,
            teacher_cache_digest=_HEX_D,
        )
        assert math.copysign(1.0, res.ground_truth_only_mean) == 1.0
        assert res.filtering_verdict == "neutral"
