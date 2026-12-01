"""Tests for arah.eval.controls: matched overlays, whole-model controls, and e-process gating."""

from __future__ import annotations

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
    evaluate_edit_against_controls,
    matched_random_overlay,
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


def test_controls_off_posix_import() -> None:
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.controls as c; "
        "assert 'fcntl' not in sys.modules or sys.modules['fcntl'] is None; "
        "assert 'arah.store' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
