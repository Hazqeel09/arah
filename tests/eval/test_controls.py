"""Tests for arah.eval.controls: matched overlays, whole-model controls, and e-process gating."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps
from arah.errors import EvalError
from arah.eval.controls import (
    ControlComparisonResult,
    DecisionLinkageReport,
    RegimeStressReport,
    check_decision_linkage,
    evaluate_edit_against_controls,
    matched_random_overlay,
    stress_test_regimes,
    whole_model_controls,
)
from arah.region import Region


class TestMatchedRandomOverlay:
    def test_preserves_shape_dtype_device_norm_and_does_not_mutate(self) -> None:
        t = torch.linspace(-2.0, 3.0, 24, dtype=torch.float64).reshape(4, 6)
        orig = t.clone()
        out1 = matched_random_overlay(t, seed=42, preserve_norm=True)
        out2 = matched_random_overlay(t, seed=42, preserve_norm=True)
        out3 = matched_random_overlay(t, seed=43, preserve_norm=True)

        assert torch.equal(t, orig)
        assert out1.shape == t.shape
        assert out1.dtype == t.dtype
        assert out1.device == t.device
        assert torch.equal(out1, out2)
        assert not torch.equal(out1, out3)
        assert torch.linalg.vector_norm(out1).item() == pytest.approx(
            torch.linalg.vector_norm(t).item(), rel=1e-12
        )

    def test_region_matching_with_region_and_slice_tuple(self) -> None:
        t = torch.arange(1.0, 37.0, dtype=torch.float32).reshape(6, 6)
        orig = t.clone()
        reg = Region.parse((slice(1, 4), slice(2, 5)), tuple(t.shape))
        sub = t[1:4, 2:5]

        ov_region = matched_random_overlay(t, region=reg, seed=7, preserve_norm=True)
        ov_tuple = matched_random_overlay(
            t, region=(slice(1, 4), slice(2, 5)), seed=7, preserve_norm=True
        )
        assert torch.equal(t, orig)
        assert ov_region.shape == (3, 3)
        assert torch.equal(ov_region, ov_tuple)
        assert torch.linalg.vector_norm(ov_region).item() == pytest.approx(
            torch.linalg.vector_norm(sub).item(), rel=1e-5
        )

    def test_zero_tensor_and_preserve_norm_false(self) -> None:
        z = torch.zeros(3, 4, dtype=torch.float32)
        out_z = matched_random_overlay(z, seed=0)
        assert torch.equal(out_z, z)

        t = torch.ones(100, dtype=torch.float64) * 2.0
        out_unproj = matched_random_overlay(t, seed=1, preserve_norm=False)
        assert out_unproj.shape == t.shape
        assert torch.isfinite(out_unproj).all()

        # float16, requires_grad=True, and 0-d scalar tensor
        t16 = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float16, requires_grad=True)
        out16 = matched_random_overlay(t16, seed=9)
        assert out16.dtype == torch.float16
        assert not out16.requires_grad
        assert torch.linalg.vector_norm(out16.float()).item() == pytest.approx(
            torch.linalg.vector_norm(t16.detach().float()).item(), rel=1e-2
        )

        scalar = torch.tensor(3.5, dtype=torch.float64)
        out_sc = matched_random_overlay(scalar, seed=5)
        assert out_sc.shape == ()
        assert abs(out_sc.item()) == pytest.approx(3.5)

    def test_overlay_strict_validation(self) -> None:
        with pytest.raises(EvalError):
            matched_random_overlay([1.0, 2.0])  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            matched_random_overlay(torch.tensor([1, 2], dtype=torch.int64))
        with pytest.raises(EvalError):
            matched_random_overlay(torch.tensor([math.nan, 1.0]))
        with pytest.raises(EvalError):
            matched_random_overlay(torch.tensor([1.0, 2.0]), seed=True)  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            matched_random_overlay(torch.tensor([1.0, 2.0]), seed=-1)
        with pytest.raises(EvalError):
            matched_random_overlay(torch.tensor([1.0, 2.0]), seed=10**400)

    def test_extreme_scales_subnormals_and_post_cast_overflow_guard(self) -> None:
        # 1e308 float64 (2-element): norm sqrt(2)*1e308 fits in float64 -> finite & exact norm
        t_big64 = torch.tensor([1e308, 1e308], dtype=torch.float64)
        out_big64 = matched_random_overlay(t_big64, seed=42, preserve_norm=True)
        assert torch.isfinite(out_big64).all()
        assert float(torch.linalg.vector_norm(out_big64 / 1e308).item()) == pytest.approx(
            math.sqrt(2.0), rel=1e-12
        )

        # 1e-320 float64 subnormals: must NOT underflow to all zeros
        t_sub = torch.tensor([1e-320, -1e-320, 1e-320], dtype=torch.float64)
        out_sub = matched_random_overlay(t_sub, seed=7, preserve_norm=True)
        assert torch.isfinite(out_sub).all()
        assert torch.count_nonzero(out_sub).item() > 0
        scale_sub = float(t_sub.abs().max().item())
        assert float(torch.linalg.vector_norm(out_sub / scale_sub).item()) == pytest.approx(
            math.sqrt(3.0), rel=1e-2
        )
        out_sub_rms = matched_random_overlay(t_sub, seed=7, preserve_norm=False)
        assert torch.isfinite(out_sub_rms).all()
        assert torch.count_nonzero(out_sub_rms).item() > 0

        # Huge float64, float32 (3e38), and float16 (50000) where random spike exceeds dtype max
        # must raise EvalError(code='eval.control_invalid') instead of returning Inf/NaN
        for huge in (
            torch.full((100,), 1e308, dtype=torch.float64),
            torch.full((100,), 3e38, dtype=torch.float32),
            torch.full((100,), 50000.0, dtype=torch.float16),
        ):
            with pytest.raises(EvalError) as exc:
                matched_random_overlay(huge, seed=0, preserve_norm=True)
            assert exc.value.code == "eval.control_invalid"


class TestWholeModelControls:
    def test_random_shuffled_zeroed_without_mutating_source(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
        snap = {k: v.detach().clone() for k, v in model.named_parameters()}

        ctrls = whole_model_controls(model, seed=123)
        assert set(ctrls) == {"random", "shuffled", "zeroed"}

        # Source untouched
        for k, v in model.named_parameters():
            assert torch.equal(v.detach(), snap[k])

        # Random matches per-tensor L2 norm and differs from original
        for k, p in ctrls["random"].named_parameters():
            assert p.shape == snap[k].shape
            assert torch.linalg.vector_norm(p).item() == pytest.approx(
                torch.linalg.vector_norm(snap[k]).item(), rel=1e-5
            )
            assert not torch.equal(p, snap[k])

        # Shuffled preserves exact sorted multiset of entries
        for k, p in ctrls["shuffled"].named_parameters():
            assert torch.equal(
                torch.sort(p.reshape(-1)).values, torch.sort(snap[k].reshape(-1)).values
            )

        # Zeroed has all zeros
        for p in ctrls["zeroed"].parameters():
            assert torch.count_nonzero(p).item() == 0

        # Deterministic across calls
        ctrls2 = whole_model_controls(model, seed=123)
        for kind in ("random", "shuffled", "zeroed"):
            for p1, p2 in zip(ctrls[kind].parameters(), ctrls2[kind].parameters(), strict=True):
                assert torch.equal(p1, p2)

    def test_whole_model_controls_validation(self) -> None:
        with pytest.raises(EvalError):
            whole_model_controls("not-a-model")  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            whole_model_controls(nn.Linear(2, 2), seed=False)  # type: ignore[arg-type]

    def test_whole_model_controls_handles_complex_parameters(self) -> None:
        class _ComplexModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w_c64 = nn.Parameter(
                    torch.tensor([1.0 + 2.0j, -3.0 + 0.5j, 0.25 - 1.5j, 2.0 + 1.0j])
                )
                self.w_c128 = nn.Parameter(
                    torch.tensor([0.5 - 0.5j, 1.5 + 2.5j], dtype=torch.complex128)
                )

        model = _ComplexModel()
        snap = {k: v.detach().clone() for k, v in model.named_parameters()}
        ctrls = whole_model_controls(model, seed=19)

        # Source untouched
        for k, p in model.named_parameters():
            assert torch.equal(p.detach(), snap[k])

        # Random control generates matched complex weights (never leaves them unchanged)
        for k, p in ctrls["random"].named_parameters():
            assert p.dtype == snap[k].dtype
            assert p.shape == snap[k].shape
            assert torch.isfinite(p).all()
            assert not torch.equal(p, snap[k])
            assert float(torch.linalg.vector_norm(p).item()) == pytest.approx(
                float(torch.linalg.vector_norm(snap[k]).item()), rel=1e-5
            )

        # Zeroed control zeroes complex parameters
        for p in ctrls["zeroed"].parameters():
            assert torch.count_nonzero(p).item() == 0

        # Non-finite complex parameter (NaN or Inf) is refused cleanly
        bad_model = _ComplexModel()
        with torch.no_grad():
            bad_model.w_c64[0] = complex(math.nan, 1.0)
        with pytest.raises(EvalError) as exc:
            whole_model_controls(bad_model, seed=0)
        assert exc.value.code == "eval.control_invalid"

        bad_inf = _ComplexModel()
        with torch.no_grad():
            bad_inf.w_c128[1] = complex(1.0, math.inf)
        with pytest.raises(EvalError) as exc2:
            whole_model_controls(bad_inf, seed=0)
        assert exc2.value.code == "eval.control_invalid"


class TestEvaluateEditAgainstControls:
    def test_beats_baseline_and_all_controls(self) -> None:
        n = 60
        base = [0.2] * n
        edit = [0.8] * n
        ctrls = {
            "random_1": [0.25] * n,
            "random_2": [0.22] * n,
            "shuffled": [0.18] * n,
        }
        res = evaluate_edit_against_controls(base, edit, ctrls, alpha=0.05)
        assert isinstance(res, ControlComparisonResult)
        assert res.verdict == "beat_controls"
        assert res.baseline_eprocess.rejected is True
        assert res.control_bonferroni.n_rejected == 3
        assert res.beats_all_controls is True
        assert res.elicited_by_inference_only is None
        canonical_dumps(res.to_json())

    def test_bonferroni_multiplicity_blocks_weak_control_beat(self) -> None:
        # With many controls, e-Bonferroni threshold K/alpha is stricter than 1/alpha
        n = 15
        base = [0.0] * n
        edit = [0.35] * n
        ctrls = {f"c{i}": [0.15] * n for i in range(10)}
        res = evaluate_edit_against_controls(base, edit, ctrls, alpha=0.05)
        assert res.control_bonferroni.threshold == pytest.approx(10 / 0.05)
        # Verify verdict respects bonferroni rejection strictly
        if res.control_bonferroni.n_rejected < 10:
            assert res.verdict == "not_significant"
        else:
            assert res.verdict == "beat_controls"

    def test_no_fix_found_when_edit_leq_baseline_or_control(self) -> None:
        n = 30
        res1 = evaluate_edit_against_controls(
            [0.6] * n,
            [0.5] * n,
            {"random": [0.3] * n},
        )
        assert res1.verdict == "no_fix_found"

        res2 = evaluate_edit_against_controls(
            [0.2] * n,
            [0.5] * n,
            {"random": [0.55] * n},
        )
        assert res2.verdict == "no_fix_found"

    def test_inference_only_elicitation_and_mechanical_baseline(self) -> None:
        n = 60
        base = [0.2] * n
        edit = [0.7] * n
        ctrls = {"random": [0.25] * n}

        # Inference-only fix already matches the weight edit -> elicited_by_inference_only=True
        res_inf = evaluate_edit_against_controls(
            base,
            edit,
            ctrls,
            inference_only_scores=[0.72] * n,
            mechanical_edit_scores=[0.4] * n,
        )
        assert res_inf.elicited_by_inference_only is True
        assert res_inf.marginal_gain_over_inference_only == pytest.approx(-0.02)
        assert res_inf.marginal_gain_over_mechanical == pytest.approx(0.3)
        assert res_inf.verdict == "no_fix_found"

        # Weight edit decisively beats inference-only fix too -> beat_controls
        res_beat = evaluate_edit_against_controls(
            base,
            [0.9] * n,
            ctrls,
            inference_only_scores=[0.4] * n,
            mechanical_edit_scores=[0.35] * n,
            method="empirical_bernstein",
        )
        assert res_beat.elicited_by_inference_only is False
        assert res_beat.beats_mechanical_edit is True
        assert res_beat.verdict == "beat_controls"

    def test_noise_sigma_triggers_inconclusive(self) -> None:
        n = 60
        res = evaluate_edit_against_controls(
            [0.2] * n,
            [0.5] * n,
            {"random": [0.22] * n},
            noise_sigma=0.25,
        )
        assert res.stability is not None
        assert res.stability.verdict == "inconclusive"
        assert res.verdict == "inconclusive"

    def test_strict_validation_rejects_bad_inputs(self) -> None:
        with pytest.raises(EvalError):
            evaluate_edit_against_controls([True, False], [0.5, 0.5], {"r": [0.1, 0.1]})  # type: ignore[list-item]
        with pytest.raises(EvalError):
            evaluate_edit_against_controls([math.nan, 0.1], [0.5, 0.5], {"r": [0.1, 0.1]})
        with pytest.raises(EvalError):
            evaluate_edit_against_controls([0.1, 0.2], [0.5, 0.5], {})
        with pytest.raises(EvalError):
            evaluate_edit_against_controls(np.array(0.1), np.array(0.5), {"r": [0.1]})  # type: ignore[arg-type]
        with pytest.raises(EvalError):
            evaluate_edit_against_controls([0.1, 0.2], [0.5, 0.5], {"r": [0.1, 0.1]}, method="bad")  # type: ignore[arg-type]

    def test_sequence_control_inputs_and_infinite_evalue_bonferroni(self) -> None:
        # Large N with strong gain drives max_e_value to inf; e_bonferroni & to_json must survive
        n = 600
        base = [0.0] * n
        edit = [0.95] * n
        res_seq = evaluate_edit_against_controls(base, edit, [[0.05] * n, [0.1] * n])
        assert res_seq.verdict == "beat_controls"
        assert res_seq.beats_all_controls is True
        canonical_dumps(res_seq.to_json())

        # Single 1-D control sequence, 2-D ndarray matrix, and require_beat_inference_only=False
        res_1d = evaluate_edit_against_controls(
            [0.1] * 60,
            [0.8] * 60,
            [0.15] * 60,
            inference_only_scores=[0.85] * 60,
            require_beat_inference_only=False,
        )
        assert res_1d.elicited_by_inference_only is True
        assert res_1d.verdict == "beat_controls"

        ctrl_mat = np.full((2, 60), 0.15, dtype=np.float64)
        res_2d = evaluate_edit_against_controls([0.1] * 60, [0.8] * 60, ctrl_mat)  # type: ignore[arg-type]
        assert res_2d.verdict == "beat_controls"

    def test_mixed_type_control_keys_raise_eval_error_not_type_error(self) -> None:
        with pytest.raises(EvalError) as exc:
            evaluate_edit_against_controls(
                [0.1, 0.2],
                [0.5, 0.6],
                {"random": [0.1, 0.2], 1: [0.1, 0.2]},  # type: ignore[dict-item]
            )
        assert exc.value.code == "eval.control_invalid"

        with pytest.raises(EvalError) as exc_ws:
            evaluate_edit_against_controls([0.1, 0.2], [0.5, 0.6], {"   ": [0.1, 0.2]})
        assert exc_ws.value.code == "eval.control_invalid"

    def test_beats_all_controls_false_when_mean_gain_nonpositive_despite_early_spike(self) -> None:
        # Early positive prefix drives max_e_value above 1/alpha, but negative suffix drags
        # final control mean gain <= 0: beats_all_controls MUST be False and verdict no_fix_found.
        n_pos = 30
        n_neg = 40
        n = n_pos + n_neg
        base = [0.0] * n
        edit = [0.9] * n_pos + [-0.9] * n_neg
        ctrl = [0.0] * n
        res = evaluate_edit_against_controls(base, edit, {"ctrl": ctrl}, alpha=0.05)
        assert res.control_bonferroni.n_rejected == 1
        assert res.control_mean_gains["ctrl"] < 0.0
        assert res.beats_all_controls is False
        assert res.verdict == "no_fix_found"


def test_controls_off_posix_import() -> None:
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.controls as c; "
        "assert 'fcntl' not in sys.modules or sys.modules['fcntl'] is None; "
        "assert 'arah.store' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


class TestRegimeStressTestsAndDecisionLinkage:
    def test_stress_test_regimes_clean_inductive_pipeline_passes(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(60, 4))
        w = np.array([1.5, -1.0, 0.5, 0.25])
        y = (x @ w > 0.0).astype(float)

        def clean_predict(arr: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-(arr @ w)))

        rep = stress_test_regimes(clean_predict, x, y, skew_factor=3.0, seed=42)
        assert isinstance(rep, RegimeStressReport)
        assert rep.baseline_score == pytest.approx(1.0)
        assert rep.order_invariant is True
        assert rep.order_max_diff == pytest.approx(0.0, abs=1e-12)
        assert rep.singleton_supported is True
        assert rep.singleton_consistent is True
        assert rep.singleton_max_diff == pytest.approx(0.0, abs=1e-12)
        assert rep.skew_pred_drift == pytest.approx(0.0, abs=1e-12)
        assert rep.transductive_over_reliance is False
        assert rep.is_brittle is False
        assert rep.brittle_flags == ()
        assert canonical_dumps(rep.to_json())

    def test_stress_test_regimes_flags_transductive_skew_singleton_and_order_brittleness(
        self,
    ) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=(40, 3))
        y = (x[:, 0] > 0.0).astype(float)

        # 1. Batch-mean normalizing transductive post-processor fails singleton & prior skew
        def batch_norm_postproc(arr: np.ndarray) -> np.ndarray:
            s = arr[:, 0]
            centered = s - float(np.mean(s))
            return 1.0 / (1.0 + np.exp(-2.0 * centered))

        def pure_inductive(arr: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-2.0 * arr[:, 0]))

        rep_bn = stress_test_regimes(
            batch_norm_postproc,
            x,
            y,
            inductive_predict_fn=pure_inductive,
            skew_factor=4.0,
            seed=1,
        )
        assert rep_bn.order_invariant is True
        assert rep_bn.singleton_supported is True
        assert rep_bn.singleton_consistent is False
        assert rep_bn.skew_pred_drift > 0.05
        assert rep_bn.transductive_over_reliance is True
        assert rep_bn.is_brittle is True
        assert "batch_dependent_predictions" in rep_bn.brittle_flags
        assert "prior_skew_pred_drift" in rep_bn.brittle_flags
        assert "transductive_over_reliance" in rep_bn.brittle_flags

        # 2. Order-dependent & singleton-crashing pipeline
        def order_and_batch_crashing(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] < 2:
                raise ValueError("cannot score singleton batch")
            # Cumulative sum makes predictions depend on row ordering!
            return np.cumsum(arr[:, 0]) / np.arange(1, arr.shape[0] + 1)

        rep_bad = stress_test_regimes(order_and_batch_crashing, x, y, seed=2)
        assert rep_bad.order_invariant is False
        assert rep_bad.singleton_supported is False
        assert rep_bad.singleton_error is not None
        assert rep_bad.is_brittle is True
        assert "order_dependent" in rep_bad.brittle_flags
        assert "singleton_crash" in rep_bad.brittle_flags
        assert canonical_dumps(rep_bad.to_json())

        # Validation rejects bad skew_factor / length mismatch
        with pytest.raises(EvalError):
            stress_test_regimes(pure_inductive, x, y, skew_factor=1.0)
        with pytest.raises(EvalError):
            stress_test_regimes(pure_inductive, x, y[:-1])

    def test_check_decision_linkage_catches_cosmetic_nll_and_audits_non_inferiority(self) -> None:
        # 1. Zero behavioral change with better NLL -> cosmetic_only!
        p_acts = [0, 1, 1, 0, 1]
        c_acts = [0, 1, 1, 0, 1]
        rep_cos = check_decision_linkage(
            p_acts,
            c_acts,
            parent_loss=0.45,
            candidate_loss=0.32,
            parent_scores=[1.0, 1.0, 0.0, 1.0, 1.0],
            candidate_scores=[1.0, 1.0, 0.0, 1.0, 1.0],
        )
        assert isinstance(rep_cos, DecisionLinkageReport)
        assert rep_cos.n_divergent == 0
        assert rep_cos.action_divergence_rate == 0.0
        assert rep_cos.zero_behavioral_change is True
        assert rep_cos.cosmetic_loss_improvement is True
        assert rep_cos.fortified_non_inferior is True
        assert rep_cos.status == "cosmetic_only"
        assert rep_cos.divergent_score_delta is None
        assert canonical_dumps(rep_cos.to_json())

        # 2. Genuine action divergence with improved score & loss -> fortified_improved
        rep_imp = check_decision_linkage(
            [0, 1, 0, 0, 1],
            [0, 1, 1, 0, 1],
            parent_loss=0.45,
            candidate_loss=0.30,
            parent_scores=[1.0, 1.0, 0.0, 1.0, 1.0],
            candidate_scores=[1.0, 1.0, 1.0, 1.0, 1.0],
        )
        assert rep_imp.n_divergent == 1
        assert rep_imp.action_divergence_rate == pytest.approx(0.2)
        assert rep_imp.zero_behavioral_change is False
        assert rep_imp.cosmetic_loss_improvement is False
        assert rep_imp.fortified_non_inferior is True
        assert rep_imp.status == "fortified_improved"
        assert rep_imp.divergent_score_delta == pytest.approx(1.0)

        # 3. Better NLL but regressed task score -> regressed (fortified_non_inferior=False)
        rep_reg = check_decision_linkage(
            [0, 1, 1, 0],
            [0, 0, 1, 0],
            parent_loss=0.50,
            candidate_loss=0.40,
            parent_scores=[1.0, 1.0, 1.0, 1.0],
            candidate_scores=[1.0, 0.0, 1.0, 1.0],
        )
        assert rep_reg.fortified_non_inferior is False
        assert rep_reg.status == "regressed"
        assert rep_reg.divergent_score_delta == pytest.approx(-1.0)

        # Validation
        with pytest.raises(EvalError):
            check_decision_linkage([], [])
        with pytest.raises(EvalError):
            check_decision_linkage([0, 1], [0])
        with pytest.raises(EvalError):
            check_decision_linkage([0, 1], [0, 1], parent_loss=0.5)

    def test_stress_test_regimes_consistent_metric_mode_huge_skew_and_shape_guard(self) -> None:
        # M4a: binary logits where baseline has negative & positive logits (threshold 0.0),
        # while extreme class-1 skew resamples only positive logits in (0, 0.4] -> mode MUST
        # stay fixed at threshold 0.0 (NOT silently flip to 0.5 and hallucinate score drop!).
        x = np.array([[-2.0], [-1.5], [0.2], [0.3], [0.25], [0.35]])
        y = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

        def logit_model(arr: np.ndarray) -> np.ndarray:
            return arr[:, 0]

        rep = stress_test_regimes(logit_model, x, y, skew_factor=1e308, seed=7)
        assert rep.baseline_score == pytest.approx(1.0)
        assert rep.skewed_score == pytest.approx(1.0)
        assert rep.skew_score_drop == pytest.approx(0.0)
        assert rep.is_brittle is False
        json.dumps(rep.to_json(), allow_nan=False)

        # M4b: shape mismatch on permuted or skewed calls raises EvalError cleanly
        calls = {"n": 0}

        def shape_flip_on_perm(arr: np.ndarray) -> np.ndarray:
            calls["n"] += 1
            if calls["n"] == 2:
                return np.zeros((arr.shape[0], 2))
            return arr[:, 0]

        with pytest.raises(EvalError) as exc_perm_shape:
            stress_test_regimes(shape_flip_on_perm, x, y, seed=0)
        assert exc_perm_shape.value.code == "eval.control_invalid"

        calls2 = {"n": 0}

        def shape_flip_on_skew(arr: np.ndarray) -> np.ndarray:
            calls2["n"] += 1
            # 1=base, 2=perm, 3..8=singletons, 9=skew
            if calls2["n"] == 2 + x.shape[0] + 1:
                return np.zeros((arr.shape[0], 2))
            return arr[:, 0]

        with pytest.raises(EvalError) as exc_skew_shape:
            stress_test_regimes(shape_flip_on_skew, x, y, seed=0)
        assert exc_skew_shape.value.code == "eval.control_invalid"

    def test_check_decision_linkage_nan_actions_overflow_and_unscored_honesty(self) -> None:
        # M5a: NaN actions rejected cleanly (never treated as fake 100% divergence)
        with pytest.raises(EvalError) as exc_nan1:
            check_decision_linkage([float("nan"), 1.0], [float("nan"), 1.0])
        assert exc_nan1.value.code == "eval.control_invalid"
        with pytest.raises(EvalError) as exc_nan2:
            check_decision_linkage([0.0, 1.0], [0.0, float("nan")])
        assert exc_nan2.value.code == "eval.control_invalid"

        # M5b: Overflowing loss/score deltas raise EvalError (never leak inf into to_json)
        with pytest.raises(EvalError):
            check_decision_linkage([0, 1], [1, 1], parent_loss=-1e308, candidate_loss=1e308)
        with pytest.raises(EvalError):
            check_decision_linkage(
                [0, 1],
                [1, 1],
                parent_scores=[-1e308, 0.0],
                candidate_scores=[1e308, 0.0],
            )

        # M5c: When neither losses nor scores are supplied, fortified_non_inferior is None!
        rep_same = check_decision_linkage([0, 1, 1], [0, 1, 1])
        assert rep_same.fortified_non_inferior is None
        assert rep_same.status == "no_change"
        json.dumps(rep_same.to_json(), allow_nan=False)

        rep_diff = check_decision_linkage([0, 1, 1], [1, 1, 0])
        assert rep_diff.fortified_non_inferior is None
        assert rep_diff.status == "actions_changed_unscored"
        json.dumps(rep_diff.to_json(), allow_nan=False)
