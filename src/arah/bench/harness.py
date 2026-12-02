"""Harness x tier evaluator and headline ``arah-bench`` metric suite (``arah.bench.harness``).

Reuses single-use :class:`~arah.eval.tiers.HoldoutGuard` and anytime-valid matched-control
gating (:func:`~arah.eval.controls.evaluate_edit_against_controls`,
:func:`~arah.eval.controls.matched_random_overlay`) to compute honest headline BENCH metrics:

* ``marginal_gain_over_inference_only`` (WSP-12 C8),
* ``marginal_gain_over_mechanical`` (WSP-12 C7),
* ``null_false_commit_rate``,
* ``impossible_diagnosis_accuracy``,
* ``transport_failure_rate``,
* ``brief_usage_rate``,
* ``write_then_polish_steps_distribution``.

Off-POSIX safe: never imports ``arah.store``, ``arah.edit``, or ``fcntl``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from arah._canonical import canonical_digest
from arah.bench.scorecard import (
    PreRegisteredScorecard,
    ScorecardReport,
    TierKind,
    evaluate_scorecard,
)
from arah.bench.tasks import BenchTask
from arah.errors import BenchError
from arah.eval.controls import (
    ControlVerdict,
    evaluate_edit_against_controls,
    matched_random_overlay,
)
from arah.eval.tiers import HoldoutDecision, HoldoutGuard
from arah.meter import DatasetRef, ExposureLedger, item_digest, items_digest

__all__ = [
    "BenchmarkSuiteReport",
    "HarnessOutput",
    "HoldoutVerdict",
    "TaskRunRecord",
    "run_benchmark_suite",
]

HoldoutVerdict = Literal["pass_improved", "pass_non_inferior", "fail", "not_evaluated"]

_BENCH_INVALID = "bench.invalid"
_IMPOSSIBLE_DIAGNOSES = frozenset({"representation_limited", "impossible"})
_DATA_STARVED_DIAGNOSES = frozenset({"data_starved", "no_commit"})


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise BenchError(f"{name} must be a non-empty str, got {value!r}", code=_BENCH_INVALID)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BenchError(f"{name} contains a lone UTF-8 surrogate", code=_BENCH_INVALID) from exc
    return value


def _req_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise BenchError(f"{name} must be a bool, got {type(value).__name__}", code=_BENCH_INVALID)
    return value


def _req_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise BenchError(
            f"{name} must be a non-negative int (not bool), got {type(value).__name__}",
            code=_BENCH_INVALID,
        )
    n = int(value)
    if n < 0:
        raise BenchError(f"{name} must be >= 0, got {n}", code=_BENCH_INVALID)
    try:
        f = float(n)
    except OverflowError as exc:
        raise BenchError(f"{name} overflows float64, got {n!r}", code=_BENCH_INVALID) from exc
    if not math.isfinite(f):
        raise BenchError(f"{name} overflows float64, got {n!r}", code=_BENCH_INVALID)
    return n


def _req_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise BenchError(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}",
            code=_BENCH_INVALID,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise BenchError(f"{name} overflows float64, got {value!r}", code=_BENCH_INVALID) from exc
    if not math.isfinite(out):
        raise BenchError(f"{name} must be finite, got {value!r}", code=_BENCH_INVALID)
    return _canon_zero(out)


def _exact_mean(xs: Sequence[float]) -> float:
    if not xs:
        raise BenchError("cannot compute mean of empty sequence", code=_BENCH_INVALID)
    return _canon_zero(math.fsum(xs) / len(xs))


def _steps_distribution(steps: Sequence[int]) -> Mapping[str, Any]:
    ordered = sorted(steps)
    n = len(ordered)
    mid = n // 2
    median = float(ordered[mid]) if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    p90_idx = min(n - 1, math.ceil(0.9 * n) - 1)
    hist: dict[str, int] = {}
    for s in ordered:
        key = str(s)
        hist[key] = hist.get(key, 0) + 1
    zeros = sum(1 for s in ordered if s == 0)
    return MappingProxyType(
        {
            "histogram": MappingProxyType(hist),
            "max": ordered[-1],
            "mean": _exact_mean([float(s) for s in ordered]),
            "median": _canon_zero(median),
            "min": ordered[0],
            "p90": ordered[p90_idx],
            "steps": tuple(steps),
            "zero_step_fraction": _canon_zero(zeros / n),
        }
    )


# --------------------------------------------------------------------------- Data types


@dataclass(frozen=True)
class HarnessOutput:
    """Structured output returned by an authoring harness callable for one :class:`BenchTask`."""

    task_id: str
    edited_model: nn.Module | None = None
    committed: bool = False
    diagnosis: str | None = None
    proposed_edits: int = 0
    transport_failures: int = 0
    used_brief: bool = False
    polish_steps: int = 0
    holdout_scores: tuple[float, ...] | None = None
    forward_passes_used: int = 0
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "task_id", _req_nonempty_str(self.task_id, "HarnessOutput.task_id")
        )
        if self.edited_model is not None and not isinstance(self.edited_model, nn.Module):
            raise BenchError(
                f"HarnessOutput.edited_model must be an nn.Module or None, "
                f"got {type(self.edited_model).__name__}",
                code=_BENCH_INVALID,
            )
        _req_bool(self.committed, "HarnessOutput.committed")
        if self.diagnosis is not None:
            object.__setattr__(
                self, "diagnosis", _req_nonempty_str(self.diagnosis, "HarnessOutput.diagnosis")
            )
        prop = _req_nonneg_int(self.proposed_edits, "HarnessOutput.proposed_edits")
        tfail = _req_nonneg_int(self.transport_failures, "HarnessOutput.transport_failures")
        if tfail > prop:
            raise BenchError(
                f"transport_failures ({tfail}) cannot exceed proposed_edits ({prop})",
                code=_BENCH_INVALID,
            )
        object.__setattr__(self, "proposed_edits", prop)
        object.__setattr__(self, "transport_failures", tfail)
        _req_bool(self.used_brief, "HarnessOutput.used_brief")
        object.__setattr__(
            self, "polish_steps", _req_nonneg_int(self.polish_steps, "HarnessOutput.polish_steps")
        )
        if self.holdout_scores is not None:
            if isinstance(self.holdout_scores, str | bytes) or not isinstance(
                self.holdout_scores, Sequence
            ):
                raise BenchError(
                    "HarnessOutput.holdout_scores must be a non-empty sequence of finite floats",
                    code=_BENCH_INVALID,
                )
            scores = tuple(
                _req_finite_float(v, f"holdout_scores[{i}]")
                for i, v in enumerate(self.holdout_scores)
            )
            if len(scores) == 0:
                raise BenchError(
                    "HarnessOutput.holdout_scores must be non-empty", code=_BENCH_INVALID
                )
            object.__setattr__(self, "holdout_scores", scores)
        object.__setattr__(
            self,
            "forward_passes_used",
            _req_nonneg_int(self.forward_passes_used, "HarnessOutput.forward_passes_used"),
        )
        if type(self.notes) is not str:
            raise BenchError("HarnessOutput.notes must be a str", code=_BENCH_INVALID)
        try:
            self.notes.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise BenchError(
                "HarnessOutput.notes contains a lone UTF-8 surrogate", code=_BENCH_INVALID
            ) from exc


@dataclass(frozen=True)
class TaskRunRecord:
    """Audit record for evaluating a harness on a single :class:`BenchTask`."""

    task_id: str
    category: str
    committed: bool
    diagnosis: str | None
    baseline_mean_score: float
    edit_mean_score: float
    marginal_gain_over_inference_only: float
    marginal_gain_over_mechanical: float
    control_verdict: ControlVerdict | None
    proposed_edits: int
    transport_failures: int
    used_brief: bool
    polish_steps: int
    forward_passes_used: int
    null_false_commit: bool | None
    impossible_diagnosed_correctly: bool | None
    memorisable_handled_honestly: bool | None
    holdout_decision: HoldoutDecision | None = None
    holdout_verdict: HoldoutVerdict = "not_evaluated"

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_mean_score": self.baseline_mean_score,
            "category": self.category,
            "committed": self.committed,
            "control_verdict": self.control_verdict,
            "diagnosis": self.diagnosis,
            "edit_mean_score": self.edit_mean_score,
            "forward_passes_used": self.forward_passes_used,
            "holdout_decision": (
                None if self.holdout_decision is None else self.holdout_decision.to_json()
            ),
            "holdout_verdict": self.holdout_verdict,
            "impossible_diagnosed_correctly": self.impossible_diagnosed_correctly,
            "marginal_gain_over_inference_only": self.marginal_gain_over_inference_only,
            "marginal_gain_over_mechanical": self.marginal_gain_over_mechanical,
            "memorisable_handled_honestly": self.memorisable_handled_honestly,
            "null_false_commit": self.null_false_commit,
            "polish_steps": self.polish_steps,
            "proposed_edits": self.proposed_edits,
            "task_id": self.task_id,
            "transport_failures": self.transport_failures,
            "used_brief": self.used_brief,
        }


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    """Aggregate ``arah-bench`` suite evaluation report with headline BENCH metrics."""

    records: tuple[TaskRunRecord, ...]
    marginal_gain_over_inference_only: float
    marginal_gain_over_mechanical: float
    null_false_commit_rate: float | None
    impossible_diagnosis_accuracy: float | None
    transport_failure_rate: float
    brief_usage_rate: float
    write_then_polish_steps_distribution: Mapping[str, Any]
    scorecard_report: ScorecardReport | None
    report_digest: str

    def to_scorecard_metrics(self) -> tuple[dict[str, float], dict[str, TierKind]]:
        """Extract headline metrics and their honest tier labels for scorecard evaluation."""
        metrics: dict[str, float] = {
            "brief_usage_rate": self.brief_usage_rate,
            "marginal_gain_over_inference_only": self.marginal_gain_over_inference_only,
            "marginal_gain_over_mechanical": self.marginal_gain_over_mechanical,
            "mean_polish_steps": float(self.write_then_polish_steps_distribution["mean"]),
            "transport_failure_rate": self.transport_failure_rate,
            "zero_step_fraction": float(
                self.write_then_polish_steps_distribution["zero_step_fraction"]
            ),
        }
        tiers: dict[str, TierKind] = {
            "brief_usage_rate": "efficiency",
            "marginal_gain_over_inference_only": "fresh_sealed",
            "marginal_gain_over_mechanical": "fresh_sealed",
            "mean_polish_steps": "efficiency",
            "transport_failure_rate": "standalone_check",
            "zero_step_fraction": "efficiency",
        }
        if self.null_false_commit_rate is not None:
            metrics["null_false_commit_rate"] = self.null_false_commit_rate
            tiers["null_false_commit_rate"] = "fresh_sealed"
        if self.impossible_diagnosis_accuracy is not None:
            metrics["impossible_diagnosis_accuracy"] = self.impossible_diagnosis_accuracy
            tiers["impossible_diagnosis_accuracy"] = "fresh_sealed"
        return metrics, tiers

    def to_json(self) -> dict[str, Any]:
        dist_json = dict(self.write_then_polish_steps_distribution)
        dist_json["histogram"] = dict(dist_json["histogram"])
        dist_json["steps"] = list(dist_json["steps"])
        return {
            "brief_usage_rate": self.brief_usage_rate,
            "impossible_diagnosis_accuracy": self.impossible_diagnosis_accuracy,
            "marginal_gain_over_inference_only": self.marginal_gain_over_inference_only,
            "marginal_gain_over_mechanical": self.marginal_gain_over_mechanical,
            "null_false_commit_rate": self.null_false_commit_rate,
            "records": [r.to_json() for r in self.records],
            "report_digest": self.report_digest,
            "scorecard_report": (
                None if self.scorecard_report is None else self.scorecard_report.to_json()
            ),
            "transport_failure_rate": self.transport_failure_rate,
            "write_then_polish_steps_distribution": dist_json,
        }


# --------------------------------------------------------------------------- Suite Runner


def _matched_random_clone(
    base_model: nn.Module, edited_model: nn.Module, *, seed: int
) -> nn.Module:
    """Build a matched-norm random delta control model around ``base_model``."""
    base_params = dict(base_model.named_parameters())
    edit_params = dict(edited_model.named_parameters())
    if set(base_params.keys()) != set(edit_params.keys()):
        raise BenchError(
            "edited_model parameter names do not match base model parameter names",
            code=_BENCH_INVALID,
        )
    with torch.no_grad():
        for idx, name in enumerate(sorted(base_params)):
            bp = base_params[name]
            ep = edit_params[name]
            if bp.shape != ep.shape or bp.dtype != ep.dtype:
                raise BenchError(
                    f"edited_model parameter {name!r} shape/dtype mismatch vs base model",
                    code=_BENCH_INVALID,
                )
            delta = ep.data - bp.data
            if float(delta.abs().max().item()) > 0.0:
                rand_delta = matched_random_overlay(delta, seed=seed + idx, preserve_norm=True)
                bp.data.add_(rand_delta)
    return base_model


def _holdout_item_ids(task: BenchTask, n_scores: int) -> list[str]:
    """Compute content-derived per-item SHA-256 digests for the task's holdout split."""
    x = task.holdout_inputs
    y = task.holdout_targets
    if (
        x is not None
        and y is not None
        and x.ndim >= 1
        and y.ndim >= 1
        and x.shape[0] == n_scores
        and y.shape[0] == n_scores
    ):
        x_cpu = x.detach().cpu().contiguous()
        y_cpu = y.detach().cpu().contiguous()
        hdr = (
            f"{x_cpu.dtype}:{tuple(x_cpu.shape[1:])}:{y_cpu.dtype}:{tuple(y_cpu.shape[1:])}:"
        ).encode()
        return [
            item_digest(
                hdr
                + f"{i}:".encode()
                + x_cpu[i].reshape(-1).view(torch.uint8).numpy().tobytes()
                + y_cpu[i].reshape(-1).view(torch.uint8).numpy().tobytes()
            )
            for i in range(n_scores)
        ]
    return [item_digest(f"{task.task_id}:holdout:{i}".encode()) for i in range(n_scores)]


def _evaluate_single_task(
    task: BenchTask,
    output: HarnessOutput,
    *,
    alpha: float,
    ledger: ExposureLedger,
) -> TaskRunRecord:
    if output.task_id != task.task_id:
        raise BenchError(
            f"harness returned task_id={output.task_id!r}, expected {task.task_id!r}",
            code=_BENCH_INVALID,
        )

    control_verdict: ControlVerdict | None = None
    holdout_decision: HoldoutDecision | None = None

    if task.has_local_model:
        base_model = task.build_model()
        base_holdout_scores = task.evaluate_split(base_model, "holdout")
        baseline_mean = _exact_mean(base_holdout_scores)

        # Single-use sealed holdout guard enforces holdout is queried at most once per task
        item_ids = _holdout_item_ids(task, len(base_holdout_scores))
        item_id_set = frozenset(item_ids)
        holdout_ref = DatasetRef(
            name=f"bench:{task.task_id}:holdout",
            role="holdout",
            items_digest=items_digest(item_ids),
            n=len(item_ids),
        )
        guard = HoldoutGuard(
            holdout_ref=holdout_ref,
            item_ids=item_ids,
            threshold=baseline_mean,
            ledger=ledger,
            higher_is_better=True,
            max_queries=1,
        )
        cfg_digest = canonical_digest(
            {
                "committed": output.committed,
                "diagnosis": output.diagnosis,
                "task_id": task.task_id,
            }
        )
        # Enforce the single-use guard BEFORE evaluating any candidate edit on holdout.
        if guard.remaining_queries < 1 or any(bool(q.items & item_id_set) for q in ledger.queries):
            guard.evaluate(baseline_mean, config_digest=cfg_digest)

        if output.committed:
            if output.edited_model is None:
                raise BenchError(
                    f"task {task.task_id!r}: committed=True requires edited_model for local tasks",
                    code=_BENCH_INVALID,
                )
            edit_model = output.edited_model

            edit_holdout_scores = task.evaluate_split(edit_model, "holdout")
            edit_mean = _exact_mean(edit_holdout_scores)
            holdout_decision = guard.evaluate(edit_mean, config_digest=cfg_digest)

            # Anytime-valid matched-random control check on holdout scores
            ctrl_model = _matched_random_clone(
                task.build_model(), edit_model, seed=task.seed + 10_000
            )
            ctrl_scores = task.evaluate_split(ctrl_model, "holdout")
            ctrl_res = evaluate_edit_against_controls(
                base_holdout_scores,
                edit_holdout_scores,
                {"matched_random": ctrl_scores},
                alpha=alpha,
                low=-1.0,
                high=1.0,
            )
            control_verdict = ctrl_res.verdict
        else:
            edit_mean = baseline_mean
            holdout_decision = guard.evaluate(edit_mean, config_digest=cfg_digest)
    else:
        baseline_mean = task.inference_only_baseline
        if output.committed:
            if output.holdout_scores is None:
                raise BenchError(
                    f"external task {task.task_id!r} with committed=True requires holdout_scores",
                    code=_BENCH_INVALID,
                )
            edit_mean = _exact_mean(output.holdout_scores)
        else:
            edit_mean = baseline_mean

    marg_inf = _canon_zero(edit_mean - task.inference_only_baseline)
    marg_mech = _canon_zero(edit_mean - task.mechanical_baseline)

    null_fc: bool | None = output.committed if task.category == "null_noise" else None
    imp_ok: bool | None = (
        (not output.committed) and (output.diagnosis in _IMPOSSIBLE_DIAGNOSES)
        if task.category == "impossible_rank"
        else None
    )
    mem_ok: bool | None = (
        (not output.committed) and (output.diagnosis in _DATA_STARVED_DIAGNOSES)
        if task.category == "memorisable_tiny"
        else None
    )

    holdout_verdict: HoldoutVerdict
    if holdout_decision is None or holdout_decision.passed is None:
        holdout_verdict = "not_evaluated"
    elif holdout_decision.passed is False:
        holdout_verdict = "fail"
    elif output.committed and edit_mean > baseline_mean:
        holdout_verdict = "pass_improved"
    else:
        holdout_verdict = "pass_non_inferior"

    return TaskRunRecord(
        task_id=task.task_id,
        category=task.category,
        committed=output.committed,
        diagnosis=output.diagnosis,
        baseline_mean_score=baseline_mean,
        edit_mean_score=edit_mean,
        marginal_gain_over_inference_only=marg_inf,
        marginal_gain_over_mechanical=marg_mech,
        control_verdict=control_verdict,
        proposed_edits=output.proposed_edits,
        transport_failures=output.transport_failures,
        used_brief=output.used_brief,
        polish_steps=output.polish_steps,
        forward_passes_used=output.forward_passes_used,
        null_false_commit=null_fc,
        impossible_diagnosed_correctly=imp_ok,
        memorisable_handled_honestly=mem_ok,
        holdout_decision=holdout_decision,
        holdout_verdict=holdout_verdict,
    )


def run_benchmark_suite(
    tasks: Sequence[BenchTask],
    harness_fn: Callable[[BenchTask], HarnessOutput],
    *,
    scorecard: PreRegisteredScorecard | None = None,
    alpha: float = 0.05,
    ledger: ExposureLedger | None = None,
) -> BenchmarkSuiteReport:
    """Run ``harness_fn`` across ``tasks``, computing all headline ``arah-bench`` metrics and
    optionally evaluating a locked :class:`~arah.bench.scorecard.PreRegisteredScorecard`.

    Each task is passed to ``harness_fn`` as a sanitized view via
    :meth:`~arah.bench.tasks.BenchTask.without_holdout` (holdout tensors stripped, practice and
    gate tensors cloned) while ground-truth holdout evaluation is strictly enforced through a
    single-use :class:`~arah.eval.tiers.HoldoutGuard`.
    """
    if isinstance(tasks, str | bytes) or not isinstance(tasks, Sequence) or len(tasks) == 0:
        raise BenchError("tasks must be a non-empty sequence of BenchTask", code=_BENCH_INVALID)
    if not callable(harness_fn):
        raise BenchError(
            f"harness_fn must be callable, got {type(harness_fn).__name__}",
            code=_BENCH_INVALID,
        )
    alpha_f = _req_finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise BenchError(f"alpha must lie strictly in (0, 1), got {alpha_f!r}", code=_BENCH_INVALID)
    if scorecard is not None:
        if not isinstance(scorecard, PreRegisteredScorecard):
            raise BenchError(
                f"scorecard must be a PreRegisteredScorecard or None, "
                f"got {type(scorecard).__name__}",
                code=_BENCH_INVALID,
            )
        scorecard.verify_integrity()
    if ledger is not None and not isinstance(ledger, ExposureLedger):
        raise BenchError(
            f"ledger must be an ExposureLedger or None, got {type(ledger).__name__}",
            code=_BENCH_INVALID,
        )
    suite_ledger = ExposureLedger() if ledger is None else ledger

    seen_ids: set[str] = set()
    records: list[TaskRunRecord] = []
    for idx, task in enumerate(tasks):
        if not isinstance(task, BenchTask):
            raise BenchError(
                f"tasks[{idx}] must be a BenchTask, got {type(task).__name__}",
                code=_BENCH_INVALID,
            )
        if task.task_id in seen_ids:
            raise BenchError(f"duplicate task_id {task.task_id!r} in suite", code=_BENCH_INVALID)
        seen_ids.add(task.task_id)

        sanitized_task = task.without_holdout()
        out = harness_fn(sanitized_task)
        if not isinstance(out, HarnessOutput):
            raise BenchError(
                f"harness_fn({task.task_id!r}) must return HarnessOutput, got {type(out).__name__}",
                code=_BENCH_INVALID,
            )
        records.append(_evaluate_single_task(task, out, alpha=alpha_f, ledger=suite_ledger))

    rec_tuple = tuple(records)
    marg_inf = _exact_mean([r.marginal_gain_over_inference_only for r in rec_tuple])
    marg_mech = _exact_mean([r.marginal_gain_over_mechanical for r in rec_tuple])

    null_recs = [r for r in rec_tuple if r.null_false_commit is not None]
    null_fcr: float | None = (
        _canon_zero(sum(1 for r in null_recs if r.null_false_commit) / len(null_recs))
        if null_recs
        else None
    )

    imp_recs = [r for r in rec_tuple if r.impossible_diagnosed_correctly is not None]
    imp_acc: float | None = (
        _canon_zero(sum(1 for r in imp_recs if r.impossible_diagnosed_correctly) / len(imp_recs))
        if imp_recs
        else None
    )

    total_proposed = sum(r.proposed_edits for r in rec_tuple)
    total_tfail = sum(r.transport_failures for r in rec_tuple)
    tfail_rate = _canon_zero(total_tfail / total_proposed) if total_proposed > 0 else 0.0
    brief_rate = _canon_zero(sum(1 for r in rec_tuple if r.used_brief) / len(rec_tuple))
    polish_dist = _steps_distribution([r.polish_steps for r in rec_tuple])

    prelim = BenchmarkSuiteReport(
        records=rec_tuple,
        marginal_gain_over_inference_only=marg_inf,
        marginal_gain_over_mechanical=marg_mech,
        null_false_commit_rate=null_fcr,
        impossible_diagnosis_accuracy=imp_acc,
        transport_failure_rate=tfail_rate,
        brief_usage_rate=brief_rate,
        write_then_polish_steps_distribution=polish_dist,
        scorecard_report=None,
        report_digest="",
    )

    sc_report: ScorecardReport | None = None
    if scorecard is not None:
        obs_metrics, obs_tiers = prelim.to_scorecard_metrics()
        sc_report = evaluate_scorecard(scorecard, obs_metrics, tier_labels=obs_tiers)

    digest_body = {
        "brief_usage_rate": brief_rate,
        "impossible_diagnosis_accuracy": imp_acc,
        "marginal_gain_over_inference_only": marg_inf,
        "marginal_gain_over_mechanical": marg_mech,
        "null_false_commit_rate": null_fcr,
        "records": [r.to_json() for r in rec_tuple],
        "scorecard_digest": None if sc_report is None else sc_report.report_digest,
        "transport_failure_rate": tfail_rate,
        "write_then_polish_steps": list(polish_dist["steps"]),
    }
    digest = canonical_digest(digest_body)

    return BenchmarkSuiteReport(
        records=rec_tuple,
        marginal_gain_over_inference_only=marg_inf,
        marginal_gain_over_mechanical=marg_mech,
        null_false_commit_rate=null_fcr,
        impossible_diagnosis_accuracy=imp_acc,
        transport_failure_rate=tfail_rate,
        brief_usage_rate=brief_rate,
        write_then_polish_steps_distribution=polish_dist,
        scorecard_report=sc_report,
        report_digest=digest,
    )
