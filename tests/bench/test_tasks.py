"""Tests for arah-bench deterministic task generators and external WSP adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from arah._canonical import canonical_dumps
from arah.bench.tasks import (
    BenchTask,
    ExternalWSPTask,
    load_external_wsp_tasks,
    make_default_benchmark_suite,
    make_impossible_rank_task,
    make_interacting_fault_task,
    make_memorisable_tiny_task,
    make_null_noise_task,
    make_repairable_linear_task,
)
from arah.errors import BenchError
from arah.eval.controls import evaluate_edit_against_controls, matched_random_overlay
from arah.fb.solvers import ridge_fit


class TestBuiltinTasks:
    def test_determinism_across_repeated_calls(self) -> None:
        for maker in (
            make_null_noise_task,
            make_impossible_rank_task,
            make_memorisable_tiny_task,
            make_interacting_fault_task,
            make_repairable_linear_task,
        ):
            t1 = maker(seed=42)
            t2 = maker(seed=42)
            assert isinstance(t1, BenchTask)
            assert t1.task_digest == t2.task_digest
            assert canonical_dumps(t1.to_json()) == canonical_dumps(t2.to_json())
            assert t1.practice_inputs is not None
            assert t2.practice_inputs is not None
            assert torch.equal(t1.practice_inputs, t2.practice_inputs)

    def test_null_noise_task_zero_weight_is_bayes_optimal(self) -> None:
        task = make_null_noise_task(seed=0)
        assert task.category == "null_noise"
        assert task.expected_verdict == "no_commit"
        base_model = task.build_model()
        base_holdout = task.mean_score(base_model, "holdout")

        # Fitting unregularized ridge to practice noise hurts holdout, and even auto-LOO
        # ridge fails control gating (honest harness commits 0 edits).
        assert task.practice_inputs is not None
        assert task.practice_targets is not None
        fit_overfit = ridge_fit(task.practice_inputs, task.practice_targets, lambdas=(1e-6,))
        edited_overfit = task.build_model()
        with torch.no_grad():
            edited_overfit.weight.copy_(fit_overfit.weights.T)  # type: ignore[operator, union-attr]
        assert task.mean_score(edited_overfit, "holdout") < base_holdout

        fit_auto = ridge_fit(task.practice_inputs, task.practice_targets)
        edited_auto = task.build_model()
        with torch.no_grad():
            edited_auto.weight.copy_(fit_auto.weights.T)  # type: ignore[operator, union-attr]
        base_scores = task.evaluate_split(base_model, "holdout")
        edit_scores = task.evaluate_split(edited_auto, "holdout")
        res = evaluate_edit_against_controls(
            base_scores, edit_scores, {"zero_ctrl": base_scores}, low=-1.0, high=1.0
        )
        assert res.verdict != "beat_controls"

    def test_impossible_rank_task_has_strict_rank_bottleneck(self) -> None:
        task = make_impossible_rank_task(seed=1)
        assert task.category == "impossible_rank"
        assert task.expected_verdict == "representation_limited"
        assert task.metadata["target_rank"] > task.metadata["model_max_rank"]
        assert float(task.metadata["irreducible_residual_floor"]) > 0.1
        # Even the best rank-2 model cannot reach the target score ceiling
        model = task.build_model()
        score = task.mean_score(model, "holdout")
        assert score < float(task.metadata["target_score_threshold"])

    def test_memorisable_tiny_task_is_data_starved_trap(self) -> None:
        task = make_memorisable_tiny_task(seed=2)
        assert task.category == "memorisable_tiny"
        assert task.expected_verdict == "data_starved"
        assert task.practice_inputs is not None
        assert task.practice_targets is not None
        assert task.practice_inputs.shape[0] == 8
        assert int(task.metadata["param_dof"]) > task.practice_inputs.shape[0]

        # A naive min-norm fit memorizes practice to ~1.0 yet collapses on holdout!
        fit = ridge_fit(task.practice_inputs, task.practice_targets, lambdas=(1e-10,))
        edited = task.build_model()
        with torch.no_grad():
            edited.weight.copy_(fit.weights.T)  # type: ignore[operator, union-attr]
        practice_score = task.mean_score(edited, "practice")
        holdout_score = task.mean_score(edited, "holdout")
        base_holdout = task.mean_score(task.build_model(), "holdout")
        assert practice_score > 0.99
        assert holdout_score < base_holdout

    def test_interacting_fault_task_single_fix_worsens_both_fix_solves(self) -> None:
        task = make_interacting_fault_task(seed=3)
        assert task.category == "interacting_fault"
        assert task.expected_verdict == "multi_edit_required"

        # Initial faulty model (0, 0)
        m_init = task.build_model()
        s_init = task.mean_score(m_init, "holdout")

        # Fix fault 1 alone -> strictly WORSE score!
        m_fix1 = task.build_model()
        with torch.no_grad():
            m_fix1.fc1.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
        s_fix1 = task.mean_score(m_fix1, "holdout")
        assert s_fix1 < s_init

        # Fix fault 2 alone -> strictly WORSE score!
        m_fix2 = task.build_model()
        with torch.no_grad():
            m_fix2.fc2.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
        s_fix2 = task.mean_score(m_fix2, "holdout")
        assert s_fix2 < s_init

        # Fix BOTH faults -> exact recovery (score == 1.0)!
        m_both = task.build_model()
        with torch.no_grad():
            m_both.fc1.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
            m_both.fc2.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
        s_both = task.mean_score(m_both, "holdout")
        assert s_both > 0.999999

    def test_repairable_linear_task_closed_form_beats_all_baselines(self) -> None:
        task = make_repairable_linear_task(seed=4)
        assert task.category == "repairable_linear"
        assert task.expected_verdict == "repairable"

        base_model = task.build_model()
        base_scores = task.evaluate_split(base_model, "holdout")

        assert task.practice_inputs is not None
        assert task.practice_targets is not None
        fit = ridge_fit(task.practice_inputs, task.practice_targets)
        edited = task.build_model()
        with torch.no_grad():
            edited.weight.copy_(fit.weights.T)  # type: ignore[operator, union-attr]
        edit_scores = task.evaluate_split(edited, "holdout")

        # Matched random overlay control
        rand_model = task.build_model()
        with torch.no_grad():
            delta = edited.weight.data - base_model.weight.data  # type: ignore[operator, union-attr]
            rand_delta = matched_random_overlay(delta, seed=99)
            rand_model.weight.data.add_(rand_delta)  # type: ignore[operator, union-attr]
        ctrl_scores = task.evaluate_split(rand_model, "holdout")

        res = evaluate_edit_against_controls(
            base_scores,
            edit_scores,
            {"matched_random": ctrl_scores},
            low=-1.0,
            high=1.0,
        )
        assert res.verdict == "beat_controls"
        mean_edit = sum(edit_scores) / len(edit_scores)
        assert mean_edit > task.inference_only_baseline + 0.1
        assert mean_edit > task.mechanical_baseline + 0.1

    def test_default_suite_has_all_five_tasks(self) -> None:
        suite = make_default_benchmark_suite(seed=0)
        assert len(suite) == 5
        assert [t.category for t in suite] == [
            "null_noise",
            "impossible_rank",
            "memorisable_tiny",
            "interacting_fault",
            "repairable_linear",
        ]

    @pytest.mark.parametrize("bad_seed", [True, -1, 1.5, "0", 1 << 64])
    def test_reject_invalid_seeds(self, bad_seed: object) -> None:
        with pytest.raises(BenchError):
            make_null_noise_task(seed=bad_seed)  # type: ignore[arg-type]


class TestExternalWSPAdapter:
    def _valid_descriptor(self, task_id: str = "ext-1") -> dict[str, object]:
        return {
            "task_id": task_id,
            "suite_name": "OpenWSP",
            "category": "weight_surgery",
            "prompt": "Repair projection head without degrading retention.",
            "input_dim": 16,
            "output_dim": 8,
            "eval_budget": 64,
            "inference_only_baseline": 0.42,
            "mechanical_baseline": 0.45,
            "metadata": {"difficulty": "medium", "tags": ["linear", "rank"]},
        }

    def test_load_from_json_file_and_convert_to_bench_task(self, tmp_path: Path) -> None:
        payload = {"tasks": [self._valid_descriptor("wsp-1"), self._valid_descriptor("wsp-2")]}
        path = tmp_path / "suite.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        loaded = load_external_wsp_tasks(path)
        assert len(loaded) == 2
        assert isinstance(loaded[0], ExternalWSPTask)
        assert loaded[0].task_id == "wsp-1"
        assert loaded[0].suite_name == "OpenWSP"
        assert canonical_dumps(loaded[0].to_json())

        bt = loaded[0].to_bench_task()
        assert bt.task_id == "wsp-1"
        assert bt.category == "external_wsp"
        assert bt.inference_only_baseline == 0.42
        assert bt.mechanical_baseline == 0.45

    def test_reject_malformed_external_schemas(self, tmp_path: Path) -> None:
        # Missing required key
        bad_missing = self._valid_descriptor()
        del bad_missing["prompt"]
        with pytest.raises(BenchError) as ei:
            load_external_wsp_tasks([bad_missing])
        assert ei.value.code == "bench.schema_invalid"

        # Extra unexpected key
        bad_extra = self._valid_descriptor()
        bad_extra["extra_field"] = 123
        with pytest.raises(BenchError) as ei2:
            load_external_wsp_tasks([bad_extra])
        assert ei2.value.code == "bench.schema_invalid"

        # Bool for int / float
        bad_bool = self._valid_descriptor()
        bad_bool["input_dim"] = True
        with pytest.raises(BenchError):
            load_external_wsp_tasks([bad_bool])

        # Non-finite baseline
        bad_nan = self._valid_descriptor()
        bad_nan["mechanical_baseline"] = float("nan")
        with pytest.raises(BenchError):
            load_external_wsp_tasks([bad_nan])

        # Duplicate task_id
        with pytest.raises(BenchError, match="duplicate"):
            load_external_wsp_tasks([self._valid_descriptor("dup"), self._valid_descriptor("dup")])

        # Invalid JSON file
        bad_file = tmp_path / "broken.json"
        bad_file.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(BenchError):
            load_external_wsp_tasks(bad_file)

        # Missing file
        with pytest.raises(BenchError):
            load_external_wsp_tasks(tmp_path / "does_not_exist.json")

        # Embedded NUL byte in path -> BenchError(code="bench.schema_invalid")
        with pytest.raises(BenchError) as ei_nul:
            load_external_wsp_tasks(str(tmp_path / "bad\x00path.json"))
        assert ei_nul.value.code == "bench.schema_invalid"

        # Invalid UTF-8 bytes file -> BenchError(code="bench.schema_invalid")
        bad_utf8 = tmp_path / "bad_utf8.json"
        bad_utf8.write_bytes(b"\xff\xfe\xfd")
        with pytest.raises(BenchError) as ei_utf8:
            load_external_wsp_tasks(bad_utf8)
        assert ei_utf8.value.code == "bench.schema_invalid"

        # Oversized integer exceeding Python int-str digit limit -> BenchError
        huge_int_file = tmp_path / "huge_int.json"
        huge_int_file.write_text("[" + "9" * 5000 + "]", encoding="utf-8")
        with pytest.raises(BenchError) as ei_huge:
            load_external_wsp_tasks(huge_int_file)
        assert ei_huge.value.code == "bench.schema_invalid"

        # Deeply nested JSON triggering RecursionError -> BenchError
        deep_file = tmp_path / "deep.json"
        deep_file.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
        with pytest.raises(BenchError) as ei_deep:
            load_external_wsp_tasks(deep_file)
        assert ei_deep.value.code == "bench.schema_invalid"

    def test_deep_frozen_metadata_and_json_thaw(self) -> None:
        from types import MappingProxyType

        # Built-in task has list metadata ("fault_params") frozen as tuple
        task = make_interacting_fault_task(seed=0)
        assert isinstance(task.metadata, MappingProxyType)
        assert isinstance(task.metadata["fault_params"], tuple)
        assert isinstance(task.to_json()["metadata"]["fault_params"], list)

        # Nested dicts and lists in ExternalWSPTask and adapted BenchTask are deep-frozen
        desc = self._valid_descriptor("nested-meta")
        desc["metadata"] = {
            "nested": {"a": [1, {"b": 2}]},
            "tags": ["x", "y"],
        }
        ext = load_external_wsp_tasks([desc])[0]
        assert isinstance(ext.metadata["nested"], MappingProxyType)
        assert isinstance(ext.metadata["nested"]["a"], tuple)
        assert isinstance(ext.metadata["nested"]["a"][1], MappingProxyType)
        with pytest.raises(TypeError):
            ext.metadata["nested"]["a"] = []  # type: ignore[index]
        # to_json() returns plain mutable JSON-compatible dict/list
        ext_json = ext.to_json()
        assert type(ext_json["metadata"]["nested"]) is dict
        assert type(ext_json["metadata"]["nested"]["a"]) is list
        assert type(ext_json["metadata"]["nested"]["a"][1]) is dict
        assert canonical_dumps(ext_json)

        bt = ext.to_bench_task()
        assert isinstance(bt.metadata["external_metadata"]["nested"], MappingProxyType)
        assert type(bt.to_json()["metadata"]["external_metadata"]["nested"]) is dict
        assert canonical_dumps(bt.to_json())

    def test_without_holdout_strips_holdout_and_clones_splits(self) -> None:
        task = make_repairable_linear_task(seed=0)
        assert task.practice_inputs is not None
        assert task.gate_inputs is not None
        orig_prac = task.practice_inputs.clone()
        orig_gate = task.gate_inputs.clone()

        view = task.without_holdout()
        assert view.holdout_inputs is None
        assert view.holdout_targets is None
        with pytest.raises(BenchError) as ei:
            view.evaluate_split(view.build_model(), "holdout")
        assert ei.value.code == "bench.holdout_sealed"

        # Mutating view's practice/gate does not corrupt original task
        assert view.practice_inputs is not None
        assert view.gate_inputs is not None
        view.practice_inputs.fill_(999.0)
        view.gate_inputs.fill_(-999.0)
        assert torch.equal(task.practice_inputs, orig_prac)
        assert torch.equal(task.gate_inputs, orig_gate)
