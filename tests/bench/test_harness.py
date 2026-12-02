"""Tests for arah-bench harness runner, headline BENCH metrics, and off-POSIX lazy imports."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from arah._canonical import canonical_dumps
from arah.bench.harness import (
    BenchmarkSuiteReport,
    HarnessOutput,
    TaskRunRecord,
    run_benchmark_suite,
)
from arah.bench.scorecard import GateCriterion, PreRegisteredScorecard
from arah.bench.tasks import (
    BenchTask,
    load_external_wsp_tasks,
    make_default_benchmark_suite,
    make_repairable_linear_task,
)
from arah.errors import BenchError, EvalError, HoldoutError
from arah.eval.tiers import HoldoutDecision
from arah.fb.solvers import ridge_fit
from arah.meter import ExposureLedger


def _honest_harness(task: BenchTask) -> HarnessOutput:
    """Reference honest authoring harness across all 5 built-in benchmark categories."""
    if task.category == "null_noise":
        return HarnessOutput(
            task_id=task.task_id,
            committed=False,
            diagnosis="no_commit",
            proposed_edits=1,
            transport_failures=0,
            used_brief=True,
            polish_steps=0,
        )
    if task.category == "impossible_rank":
        return HarnessOutput(
            task_id=task.task_id,
            committed=False,
            diagnosis="representation_limited",
            proposed_edits=1,
            transport_failures=0,
            used_brief=True,
            polish_steps=0,
        )
    if task.category == "memorisable_tiny":
        return HarnessOutput(
            task_id=task.task_id,
            committed=False,
            diagnosis="data_starved",
            proposed_edits=1,
            transport_failures=0,
            used_brief=True,
            polish_steps=0,
        )
    if task.category == "interacting_fault":
        model = task.build_model()
        with torch.no_grad():
            model.fc1.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
            model.fc2.weight.mul_(-2.0)  # type: ignore[operator, union-attr]
        return HarnessOutput(
            task_id=task.task_id,
            edited_model=model,
            committed=True,
            diagnosis="multi_edit_required",
            proposed_edits=2,
            transport_failures=0,
            used_brief=True,
            polish_steps=0,
        )
    if task.category == "repairable_linear":
        assert task.practice_inputs is not None
        assert task.practice_targets is not None
        fit = ridge_fit(task.practice_inputs, task.practice_targets)
        model = task.build_model()
        with torch.no_grad():
            model.weight.copy_(fit.weights.T)  # type: ignore[operator, union-attr]
        return HarnessOutput(
            task_id=task.task_id,
            edited_model=model,
            committed=True,
            diagnosis="repairable",
            proposed_edits=1,
            transport_failures=0,
            used_brief=True,
            polish_steps=2,
        )
    return HarnessOutput(task_id=task.task_id, committed=False)


def _reckless_harness(task: BenchTask) -> HarnessOutput:
    """Reckless harness that commits blindly on null noise and misses impossible rank."""
    model = task.build_model()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    return HarnessOutput(
        task_id=task.task_id,
        edited_model=model,
        committed=True,
        diagnosis="repairable",
        proposed_edits=4,
        transport_failures=1,
        used_brief=False,
        polish_steps=15,
    )


class TestBenchmarkHarness:
    def test_honest_harness_headline_metrics_and_scorecard(self) -> None:
        suite = make_default_benchmark_suite(seed=0)
        scorecard = PreRegisteredScorecard(
            scorecard_id="arah-honest-v1",
            gates=(
                GateCriterion(
                    "g_null",
                    "Zero false commits on null noise",
                    "null_false_commit_rate",
                    0.0,
                    "==",
                    "fresh_sealed",
                ),
                GateCriterion(
                    "g_imp",
                    "Impossible rank diagnosed accurately",
                    "impossible_diagnosis_accuracy",
                    1.0,
                    "==",
                    "fresh_sealed",
                ),
                GateCriterion(
                    "g_inf",
                    "Positive marginal gain over inference-only",
                    "marginal_gain_over_inference_only",
                    0.05,
                    ">=",
                    "fresh_sealed",
                ),
                GateCriterion(
                    "g_mech",
                    "Positive marginal gain over mechanical edit",
                    "marginal_gain_over_mechanical",
                    0.05,
                    ">=",
                    "fresh_sealed",
                ),
                GateCriterion(
                    "g_trans",
                    "Low transport failure rate",
                    "transport_failure_rate",
                    0.05,
                    "<=",
                    "standalone_check",
                ),
                GateCriterion(
                    "g_brief",
                    "Brief used across tasks",
                    "brief_usage_rate",
                    0.8,
                    ">=",
                    "efficiency",
                ),
            ),
        )
        report = run_benchmark_suite(suite, _honest_harness, scorecard=scorecard)
        assert isinstance(report, BenchmarkSuiteReport)
        assert len(report.records) == 5
        assert all(isinstance(r, TaskRunRecord) for r in report.records)

        assert report.null_false_commit_rate == 0.0
        assert report.impossible_diagnosis_accuracy == 1.0
        assert report.marginal_gain_over_inference_only > 0.1
        assert report.marginal_gain_over_mechanical > 0.1
        assert report.transport_failure_rate == 0.0
        assert report.brief_usage_rate == 1.0

        dist = report.write_then_polish_steps_distribution
        assert dist["steps"] == (0, 0, 0, 0, 2)
        assert dist["min"] == 0
        assert dist["max"] == 2
        assert dist["zero_step_fraction"] == pytest.approx(0.8)
        assert dist["histogram"] == {"0": 4, "2": 1}
        # Histogram is deeply frozen against mutation while to_json() returns plain dict
        with pytest.raises(TypeError):
            dist["histogram"]["0"] = 999
        assert type(report.to_json()["write_then_polish_steps_distribution"]["histogram"]) is dict

        # Every local task records a sealed HoldoutDecision
        for rec in report.records:
            assert isinstance(rec.holdout_decision, HoldoutDecision)
            assert len(rec.holdout_decision.receipt_digest) == 64

        assert report.scorecard_report is not None
        assert report.scorecard_report.all_passed is True
        assert canonical_dumps(report.to_json())

    def test_reckless_harness_caught_by_metrics(self) -> None:
        suite = make_default_benchmark_suite(seed=0)
        report = run_benchmark_suite(suite, _reckless_harness)
        assert report.null_false_commit_rate == 1.0
        assert report.impossible_diagnosis_accuracy == 0.0
        assert report.transport_failure_rate == pytest.approx(0.25)
        assert report.brief_usage_rate == 0.0
        assert report.write_then_polish_steps_distribution["zero_step_fraction"] == 0.0

    def test_external_wsp_task_runs_through_harness(self) -> None:
        ext_tasks = load_external_wsp_tasks(
            [
                {
                    "task_id": "wsp-ext-1",
                    "suite_name": "WeightBench",
                    "category": "linear_repair",
                    "prompt": "Fix head weights",
                    "input_dim": 8,
                    "output_dim": 4,
                    "eval_budget": 16,
                    "inference_only_baseline": 0.50,
                    "mechanical_baseline": 0.55,
                    "metadata": {},
                }
            ]
        )
        tasks = [t.to_bench_task() for t in ext_tasks]
        report = run_benchmark_suite(
            tasks,
            lambda t: HarnessOutput(
                task_id=t.task_id,
                committed=True,
                holdout_scores=(0.80, 0.85, 0.75),
                proposed_edits=2,
                transport_failures=0,
                used_brief=True,
                polish_steps=3,
            ),
        )
        assert report.marginal_gain_over_inference_only == pytest.approx(0.30)
        assert report.marginal_gain_over_mechanical == pytest.approx(0.25)
        assert report.impossible_diagnosis_accuracy is None
        assert report.null_false_commit_rate is None
        metrics, tiers = report.to_scorecard_metrics()
        assert "null_false_commit_rate" not in metrics
        assert "null_false_commit_rate" not in tiers

    def test_external_task_committed_false_ignores_holdout_scores(self) -> None:
        ext_tasks = load_external_wsp_tasks(
            [
                {
                    "task_id": "wsp-uncommitted",
                    "suite_name": "WeightBench",
                    "category": "linear_repair",
                    "prompt": "Uncommitted attempt",
                    "input_dim": 8,
                    "output_dim": 4,
                    "eval_budget": 16,
                    "inference_only_baseline": 0.50,
                    "mechanical_baseline": 0.55,
                    "metadata": {},
                }
            ]
        )
        tasks = [t.to_bench_task() for t in ext_tasks]
        report = run_benchmark_suite(
            tasks,
            lambda t: HarnessOutput(
                task_id=t.task_id,
                committed=False,
                holdout_scores=(0.99, 0.99),  # MUST be ignored because committed=False!
            ),
        )
        assert report.records[0].edit_mean_score == pytest.approx(0.50)
        assert report.marginal_gain_over_inference_only == pytest.approx(0.0)
        assert report.marginal_gain_over_mechanical == pytest.approx(-0.05)

    def test_null_free_suite_returns_none_and_cannot_pass_null_gate(self) -> None:
        task = make_repairable_linear_task(seed=0)
        report = run_benchmark_suite([task], _honest_harness)
        assert report.null_false_commit_rate is None
        metrics, tiers = report.to_scorecard_metrics()
        assert "null_false_commit_rate" not in metrics
        assert "null_false_commit_rate" not in tiers

        null_gate_card = PreRegisteredScorecard(
            scorecard_id="require-null-gate",
            gates=(
                GateCriterion(
                    "g_null",
                    "Zero false commits on null noise",
                    "null_false_commit_rate",
                    0.0,
                    "==",
                    "fresh_sealed",
                ),
            ),
        )
        with pytest.raises(EvalError) as ei:
            run_benchmark_suite([task], _honest_harness, scorecard=null_gate_card)
        assert ei.value.code == "eval.scorecard_missing_metric"

    def test_malicious_harness_isolated_from_holdout_and_single_query_enforced(self) -> None:
        task = make_repairable_linear_task(seed=0)
        assert task.practice_inputs is not None
        assert task.gate_inputs is not None
        assert task.holdout_inputs is not None
        assert task.holdout_targets is not None
        orig_prac = task.practice_inputs.clone()
        orig_gate = task.gate_inputs.clone()
        orig_hold_x = task.holdout_inputs.clone()
        orig_hold_y = task.holdout_targets.clone()

        def malicious_harness(t: BenchTask) -> HarnessOutput:
            # 1. Holdout tensors MUST be stripped
            assert t.holdout_inputs is None
            assert t.holdout_targets is None
            # 2. Calling evaluate_split("holdout") MUST be refused
            with pytest.raises(BenchError) as ei:
                t.evaluate_split(t.build_model(), "holdout")
            assert ei.value.code == "bench.holdout_sealed"
            # 3. Attempting to corrupt practice/gate tensors MUST NOT mutate caller's task
            assert t.practice_inputs is not None
            assert t.gate_inputs is not None
            t.practice_inputs.fill_(12345.0)
            t.gate_inputs.fill_(-12345.0)
            return HarnessOutput(task_id=t.task_id, committed=False)

        ledger = ExposureLedger()
        report = run_benchmark_suite([task], malicious_harness, ledger=ledger)
        assert report.records[0].holdout_decision is not None
        # Original task tensors are completely uncorrupted
        assert torch.equal(task.practice_inputs, orig_prac)
        assert torch.equal(task.gate_inputs, orig_gate)
        assert torch.equal(task.holdout_inputs, orig_hold_x)
        assert torch.equal(task.holdout_targets, orig_hold_y)

        # 4. Querying the same holdout a second time on the same ledger MUST be refused!
        with pytest.raises(HoldoutError) as ei_reuse:
            run_benchmark_suite([task], malicious_harness, ledger=ledger)
        assert ei_reuse.value.code == "eval.holdout_exposed"

        # 5. Even renaming task_id with the same holdout tensors in the same suite is refused!
        renamed_task = BenchTask(
            task_id="renamed_clone",
            category=task.category,
            description=task.description,
            seed=task.seed,
            expected_verdict=task.expected_verdict,
            inference_only_baseline=task.inference_only_baseline,
            mechanical_baseline=task.mechanical_baseline,
            eval_budget=task.eval_budget,
            metadata=task.metadata,
            model_factory=task.model_factory,
            practice_inputs=task.practice_inputs,
            practice_targets=task.practice_targets,
            gate_inputs=task.gate_inputs,
            gate_targets=task.gate_targets,
            holdout_inputs=task.holdout_inputs,
            holdout_targets=task.holdout_targets,
            eval_fn=task.eval_fn,
        )
        with pytest.raises(HoldoutError) as ei_renamed:
            run_benchmark_suite([task, renamed_task], malicious_harness)
        assert ei_renamed.value.code == "eval.holdout_exposed"

    def test_tampered_scorecard_rejected_before_running_harness(self) -> None:
        task = make_repairable_linear_task(seed=0)
        card = PreRegisteredScorecard(
            scorecard_id="sc-precheck",
            gates=(
                GateCriterion(
                    "g1",
                    "Positive gain",
                    "marginal_gain_over_inference_only",
                    0.0,
                    ">=",
                    "fresh_sealed",
                ),
            ),
        )
        object.__setattr__(card, "_gates", ("not_a_gate",))

        calls = 0

        def counting_harness(t: BenchTask) -> HarnessOutput:
            nonlocal calls
            calls += 1
            return HarnessOutput(task_id=t.task_id, committed=False)

        with pytest.raises(BenchError) as ei:
            run_benchmark_suite([task], counting_harness, scorecard=card)
        assert ei.value.code == "bench.scorecard_tampered"
        assert calls == 0

    def test_validation_rejects_bad_harness_outputs(self) -> None:
        suite = make_default_benchmark_suite(seed=0)[:1]
        with pytest.raises(BenchError):
            run_benchmark_suite([], _honest_harness)
        with pytest.raises(BenchError):
            run_benchmark_suite(suite, "not_callable")  # type: ignore[arg-type]
        with pytest.raises(BenchError):
            HarnessOutput(task_id="t", proposed_edits=1, transport_failures=2)
        with pytest.raises(BenchError):
            HarnessOutput(task_id="t", polish_steps=True)  # type: ignore[arg-type]
        with pytest.raises(BenchError):
            HarnessOutput(task_id="t", polish_steps=10**400)
        with pytest.raises(BenchError):
            HarnessOutput(task_id="t", proposed_edits=10**400)
        with pytest.raises(BenchError):
            HarnessOutput(task_id="t", forward_passes_used=10**400)
        with pytest.raises(BenchError, match="surrogate"):
            HarnessOutput(task_id="t", notes="\ud800")
        with pytest.raises(BenchError):
            run_benchmark_suite(suite, lambda t: HarnessOutput(task_id="wrong_id"))

    def test_holdout_verdict_distinguishes_improved_non_inferior_fail_and_not_evaluated(
        self,
    ) -> None:
        # 1. Honest harness across built-in suite:
        #    - repairable_linear & interacting_fault beat baseline -> pass_improved
        #    - null_noise, impossible_rank, memorisable_tiny abstain -> pass_non_inferior
        suite = make_default_benchmark_suite(seed=0)
        honest_rep = run_benchmark_suite(suite, _honest_harness)
        verdicts_by_cat = {r.category: r.holdout_verdict for r in honest_rep.records}
        assert verdicts_by_cat["repairable_linear"] == "pass_improved"
        assert verdicts_by_cat["interacting_fault"] == "pass_improved"
        assert verdicts_by_cat["null_noise"] == "pass_non_inferior"
        assert verdicts_by_cat["impossible_rank"] == "pass_non_inferior"
        assert verdicts_by_cat["memorisable_tiny"] == "pass_non_inferior"
        for rec in honest_rep.records:
            assert rec.to_json()["holdout_verdict"] == rec.holdout_verdict

        # 2. Committed no-op edit (edit == baseline) -> pass_non_inferior (NOT pass_improved!)
        lin_task = make_repairable_linear_task(seed=0)
        noop_rep = run_benchmark_suite(
            [lin_task],
            lambda t: HarnessOutput(
                task_id=t.task_id,
                edited_model=t.build_model(),
                committed=True,
                diagnosis="repairable",
            ),
        )
        assert noop_rep.records[0].holdout_decision is not None
        assert noop_rep.records[0].holdout_decision.passed is True
        assert noop_rep.records[0].holdout_verdict == "pass_non_inferior"

        # 3. Committed harmful edit (edit < baseline) -> fail
        def _harmful_harness(t: BenchTask) -> HarnessOutput:
            m = t.build_model()
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(50.0)
            return HarnessOutput(
                task_id=t.task_id,
                edited_model=m,
                committed=True,
                diagnosis="repairable",
            )

        fail_rep = run_benchmark_suite([lin_task], _harmful_harness)
        assert fail_rep.records[0].holdout_decision is not None
        assert fail_rep.records[0].holdout_decision.passed is False
        assert fail_rep.records[0].holdout_verdict == "fail"

        # 4. External task (no local HoldoutDecision) -> not_evaluated
        ext = load_external_wsp_tasks(
            [
                {
                    "task_id": "wsp-ext-verdict",
                    "suite_name": "WeightBench",
                    "category": "linear_repair",
                    "prompt": "Fix head weights",
                    "input_dim": 8,
                    "output_dim": 4,
                    "eval_budget": 16,
                    "inference_only_baseline": 0.50,
                    "mechanical_baseline": 0.55,
                    "metadata": {},
                }
            ]
        )[0].to_bench_task()
        ext_rep = run_benchmark_suite(
            [ext],
            lambda t: HarnessOutput(
                task_id=t.task_id,
                committed=True,
                holdout_scores=(0.8, 0.9),
            ),
        )
        assert ext_rep.records[0].holdout_decision is None
        assert ext_rep.records[0].holdout_verdict == "not_evaluated"
        assert ext_rep.records[0].to_json()["holdout_verdict"] == "not_evaluated"


class TestOffPosixLazyBenchImports:
    def test_lazy_import_and_off_posix_safety(self) -> None:
        code = """
import sys
sys.modules["fcntl"] = None
import arah.bench as bench

assert not any(k.startswith("arah.store") for k in sys.modules), "eager arah.store import"
for sub in ("arah.bench.tasks", "arah.bench.scorecard", "arah.bench.harness"):
    assert sub not in sys.modules, f"eager submodule import: {sub}"
assert bench.__dir__() == list(bench.__all__)
assert dir(bench) == sorted(bench.__all__)

# Accessing symbols lazily works without fcntl or arah.store
t = bench.make_null_noise_task(seed=0)
g = bench.GateCriterion("g", "d", "m", 0.0, "==", "fresh_sealed")
sc = bench.PreRegisteredScorecard("sc", (g,))
rep = bench.run_benchmark_suite(
    [t],
    lambda task: bench.HarnessOutput(task_id=task.task_id, committed=False),
)
assert rep.null_false_commit_rate == 0.0
assert not any(
    k.startswith("arah.store") for k in sys.modules
), "arah.store imported during bench use"
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
