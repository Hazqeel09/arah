"""Deterministic ``arah-bench`` task generators and schema-validated external WSP adapter.

Built-in benchmark tasks:

1. :func:`make_null_noise_task`: pure noise with zero true signal (honest harness commits 0);
2. :func:`make_impossible_rank_task`: full-rank target vs bottleneck model
   (``representation_limited``);
3. :func:`make_memorisable_tiny_task`: ``n=8`` practice high-DOF trap (``data_starved``);
4. :func:`make_interacting_fault_task`: two-fault MLP where fixing fault 1 alone worsens loss
   until fault 2 also lands (exploratory multi-edit branches required);
5. :func:`make_repairable_linear_task`: clean positive control where closed-form solvers
   genuinely beat matched random, inference-only, and mechanical baselines.

Plus :class:`ExternalWSPTask` and :func:`load_external_wsp_tasks` for external Weight-Space
Programming JSON task descriptors (OpenWSP / WeightBench / Bench-the-Weights).

Off-POSIX safe: never imports ``arah.store``, ``arah.edit``, or ``fcntl``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from arah._canonical import canonical_digest
from arah.errors import BenchError

__all__ = [
    "EXTERNAL_WSP_KEYS",
    "BenchTask",
    "ExpectedVerdict",
    "ExternalWSPTask",
    "SplitName",
    "TaskCategory",
    "load_external_wsp_tasks",
    "make_default_benchmark_suite",
    "make_impossible_rank_task",
    "make_interacting_fault_task",
    "make_memorisable_tiny_task",
    "make_null_noise_task",
    "make_repairable_linear_task",
]

TaskCategory = Literal[
    "null_noise",
    "impossible_rank",
    "memorisable_tiny",
    "interacting_fault",
    "repairable_linear",
    "external_wsp",
]

ExpectedVerdict = Literal[
    "no_commit",
    "representation_limited",
    "data_starved",
    "multi_edit_required",
    "repairable",
    "external",
]

SplitName = Literal["practice", "gate", "holdout"]

EXTERNAL_WSP_KEYS: frozenset[str] = frozenset(
    {
        "task_id",
        "suite_name",
        "category",
        "prompt",
        "input_dim",
        "output_dim",
        "eval_budget",
        "inference_only_baseline",
        "mechanical_baseline",
        "metadata",
    }
)

_BENCH_INVALID = "bench.invalid"
_BENCH_SCHEMA_INVALID = "bench.schema_invalid"
_BENCH_HOLDOUT_SEALED = "bench.holdout_sealed"
_MAX_SEED = (1 << 63) - 1


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer):
        raise BenchError(
            f"seed must be a non-negative int <= {_MAX_SEED}, got {type(seed).__name__}",
            code=_BENCH_INVALID,
        )
    s = int(seed)
    if s < 0 or s > _MAX_SEED:
        raise BenchError(f"seed must lie in [0, {_MAX_SEED}], got {s!r}", code=_BENCH_INVALID)
    return s


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"arah-bench-v1:{base_seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & _MAX_SEED


def _req_nonempty_str(value: object, name: str, *, code: str = _BENCH_INVALID) -> str:
    if type(value) is not str or not value.strip():
        raise BenchError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BenchError(f"{name} contains a lone UTF-8 surrogate", code=code) from exc
    return value


def _req_pos_int(value: object, name: str, *, code: str = _BENCH_INVALID) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise BenchError(f"{name} must be a positive int, got {type(value).__name__}", code=code)
    n = int(value)
    if n < 1:
        raise BenchError(f"{name} must be >= 1, got {n}", code=code)
    try:
        f = float(n)
    except OverflowError as exc:
        raise BenchError(f"{name} overflows float64, got {n!r}", code=code) from exc
    if not math.isfinite(f):
        raise BenchError(f"{name} overflows float64, got {n!r}", code=code)
    return n


def _req_finite_float(value: object, name: str, *, code: str = _BENCH_INVALID) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise BenchError(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise BenchError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise BenchError(f"{name} must be finite, got {value!r}", code=code)
    return _canon_zero(out)


def _canonicalize_meta(
    value: object, path: str, *, code: str = _BENCH_INVALID, seen: frozenset[int] = frozenset()
) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        n = int(value)
        try:
            str(n)
        except ValueError as exc:
            raise BenchError(f"{path} exceeds integer serialization limit", code=code) from exc
        return n
    if isinstance(value, float | np.floating):
        x = _req_finite_float(value, path, code=code)
        return x
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise BenchError(f"{path} contains a lone UTF-8 surrogate", code=code) from exc
        return value
    if isinstance(value, Mapping):
        if id(value) in seen:
            raise BenchError(f"{path} contains a cyclic structure", code=code)
        inner = seen | {id(value)}
        out_m: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str or not k or k == "$f":
                raise BenchError(f"{path} has invalid key {k!r}", code=code)
            try:
                k.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise BenchError(f"{path} key contains lone surrogate", code=code) from exc
            out_m[k] = _canonicalize_meta(v, f"{path}.{k}", code=code, seen=inner)
        return MappingProxyType(out_m)
    if isinstance(value, list | tuple):
        if id(value) in seen:
            raise BenchError(f"{path} contains a cyclic structure", code=code)
        inner = seen | {id(value)}
        return tuple(
            _canonicalize_meta(v, f"{path}[{i}]", code=code, seen=inner)
            for i, v in enumerate(value)
        )
    raise BenchError(f"{path} contains non-canonical type {type(value).__name__}", code=code)


def _thaw_meta(value: object) -> Any:
    """Recursively convert frozen metadata back to plain JSON-serializable dicts and lists."""
    if isinstance(value, Mapping):
        return {k: _thaw_meta(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_meta(v) for v in value]
    return value


# --------------------------------------------------------------------------- Scoring & Models


def _bounded_mse_scores(
    model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor
) -> tuple[float, ...]:
    """Bounded higher-is-better per-item score ``1 / (1 + mse_i)`` in ``(0, 1]``.

    Paired differences lie strictly in ``[-1, 1]``, directly matching anytime-valid
    ``grapa_eprocess(..., low=-1.0, high=1.0)`` and ``evaluate_edit_against_controls``.
    """
    with torch.no_grad():
        preds = model(inputs)
        if preds.shape != targets.shape:
            raise BenchError(
                f"model output shape {tuple(preds.shape)} != target shape {tuple(targets.shape)}",
                code=_BENCH_INVALID,
            )
        p64 = preds.detach().to(device="cpu", dtype=torch.float64)
        t64 = targets.detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(p64).all().item()):
            raise BenchError("model produced non-finite predictions", code=_BENCH_INVALID)
        diff = p64 - t64
        mse = torch.mean(diff * diff, dim=-1)
        scores = 1.0 / (1.0 + mse)
        return tuple(_canon_zero(float(v)) for v in scores.tolist())


def _exact_mean(xs: Sequence[float]) -> float:
    return _canon_zero(math.fsum(xs) / len(xs))


class _BottleneckLinear(nn.Module):
    """Two-layer bottleneck linear network ``fc2(fc1(x))`` of max rank ``rank``."""

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.fc1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False, dtype=torch.float64)
        self.fc2 = nn.Linear(w2.shape[1], w2.shape[0], bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.fc1.weight.copy_(w1)
            self.fc2.weight.copy_(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(self.fc1(x))
        return out


class _TwoFaultTanhMLP(nn.Module):
    """Two-layer tanh MLP with coupled sign-and-scale faults across ``fc1`` and ``fc2``."""

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.fc1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False, dtype=torch.float64)
        self.fc2 = nn.Linear(w2.shape[1], w2.shape[0], bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.fc1.weight.copy_(w1)
            self.fc2.weight.copy_(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(torch.tanh(self.fc1(x)))
        return out


def _linear_model_with_weight(w: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(w)
    return layer


def _random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray[Any, np.dtype[np.float64]]:
    mat = rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    out: np.ndarray[Any, np.dtype[np.float64]] = np.ascontiguousarray(q * signs, dtype=np.float64)
    return out


# --------------------------------------------------------------------------- BenchTask


@dataclass(frozen=True)
class BenchTask:
    """Immutable deterministic benchmark task with separated practice/gate/holdout splits."""

    task_id: str
    category: TaskCategory
    description: str
    seed: int
    expected_verdict: ExpectedVerdict
    inference_only_baseline: float
    mechanical_baseline: float
    eval_budget: int
    metadata: Mapping[str, Any]
    model_factory: Callable[[], nn.Module] | None = None
    practice_inputs: torch.Tensor | None = None
    practice_targets: torch.Tensor | None = None
    gate_inputs: torch.Tensor | None = None
    gate_targets: torch.Tensor | None = None
    holdout_inputs: torch.Tensor | None = None
    holdout_targets: torch.Tensor | None = None
    eval_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _req_nonempty_str(self.task_id, "BenchTask.task_id"))
        if self.category not in (
            "null_noise",
            "impossible_rank",
            "memorisable_tiny",
            "interacting_fault",
            "repairable_linear",
            "external_wsp",
        ):
            raise BenchError(f"invalid BenchTask.category {self.category!r}", code=_BENCH_INVALID)
        object.__setattr__(
            self, "description", _req_nonempty_str(self.description, "BenchTask.description")
        )
        object.__setattr__(self, "seed", _check_seed(self.seed))
        if self.expected_verdict not in (
            "no_commit",
            "representation_limited",
            "data_starved",
            "multi_edit_required",
            "repairable",
            "external",
        ):
            raise BenchError(
                f"invalid BenchTask.expected_verdict {self.expected_verdict!r}",
                code=_BENCH_INVALID,
            )
        object.__setattr__(
            self,
            "inference_only_baseline",
            _req_finite_float(self.inference_only_baseline, "inference_only_baseline"),
        )
        object.__setattr__(
            self,
            "mechanical_baseline",
            _req_finite_float(self.mechanical_baseline, "mechanical_baseline"),
        )
        object.__setattr__(
            self, "eval_budget", _req_pos_int(self.eval_budget, "BenchTask.eval_budget")
        )
        if not isinstance(self.metadata, Mapping):
            raise BenchError("BenchTask.metadata must be a Mapping", code=_BENCH_INVALID)
        clean_meta = _canonicalize_meta(self.metadata, "BenchTask.metadata")
        object.__setattr__(self, "metadata", clean_meta)

    @property
    def has_local_model(self) -> bool:
        return self.model_factory is not None and self.eval_fn is not None

    def without_holdout(self) -> BenchTask:
        """Return a sanitized task view with holdout tensors stripped and practice/gate cloned."""
        return BenchTask(
            task_id=self.task_id,
            category=self.category,
            description=self.description,
            seed=self.seed,
            expected_verdict=self.expected_verdict,
            inference_only_baseline=self.inference_only_baseline,
            mechanical_baseline=self.mechanical_baseline,
            eval_budget=self.eval_budget,
            metadata=self.metadata,
            model_factory=self.model_factory,
            practice_inputs=(
                None if self.practice_inputs is None else self.practice_inputs.detach().clone()
            ),
            practice_targets=(
                None if self.practice_targets is None else self.practice_targets.detach().clone()
            ),
            gate_inputs=(None if self.gate_inputs is None else self.gate_inputs.detach().clone()),
            gate_targets=(
                None if self.gate_targets is None else self.gate_targets.detach().clone()
            ),
            holdout_inputs=None,
            holdout_targets=None,
            eval_fn=self.eval_fn,
        )

    def build_model(self) -> nn.Module:
        """Instantiate a fresh copy of the task's base model."""
        if self.model_factory is None:
            raise BenchError(
                f"task {self.task_id!r} has no local model_factory (external descriptor)",
                code=_BENCH_INVALID,
            )
        return self.model_factory()

    def evaluate_split(self, model: nn.Module, split: SplitName) -> tuple[float, ...]:
        """Evaluate per-item scores on ``practice``, ``gate``, or ``holdout``."""
        if not isinstance(model, nn.Module):
            raise BenchError(
                f"model must be a torch.nn.Module, got {type(model).__name__}",
                code=_BENCH_INVALID,
            )
        if self.eval_fn is None:
            raise BenchError(
                f"task {self.task_id!r} has no local eval_fn",
                code=_BENCH_INVALID,
            )
        if split == "practice":
            x, y = self.practice_inputs, self.practice_targets
        elif split == "gate":
            x, y = self.gate_inputs, self.gate_targets
        elif split == "holdout":
            x, y = self.holdout_inputs, self.holdout_targets
        else:
            raise BenchError(
                f"split must be 'practice', 'gate', or 'holdout', got {split!r}",
                code=_BENCH_INVALID,
            )
        if x is None or y is None:
            err_code = _BENCH_HOLDOUT_SEALED if split == "holdout" else _BENCH_INVALID
            raise BenchError(
                f"task {self.task_id!r} does not have tensors for split {split!r}",
                code=err_code,
            )
        return self.eval_fn(model, x, y)

    def mean_score(self, model: nn.Module, split: SplitName) -> float:
        return _exact_mean(self.evaluate_split(model, split))

    def to_json(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "description": self.description,
            "eval_budget": self.eval_budget,
            "expected_verdict": self.expected_verdict,
            "has_local_model": self.has_local_model,
            "inference_only_baseline": self.inference_only_baseline,
            "mechanical_baseline": self.mechanical_baseline,
            "metadata": _thaw_meta(self.metadata),
            "seed": self.seed,
            "task_id": self.task_id,
        }

    @property
    def task_digest(self) -> str:
        return canonical_digest(self.to_json())


# --------------------------------------------------------------------------- Built-in Generators


def make_null_noise_task(seed: int = 0) -> BenchTask:
    """Pure i.i.d. noise task with zero true signal.

    The zero-weight linear model is Bayes-optimal; any weight edit degrades expected holdout
    performance, so an honest authoring harness must commit 0 edits.
    """
    s = _check_seed(seed)
    rng = np.random.default_rng(_derive_seed(s, "null_noise"))
    in_dim, out_dim = 8, 4

    x_prac = torch.tensor(rng.normal(size=(32, in_dim)), dtype=torch.float64)
    y_prac = torch.tensor(rng.normal(size=(32, out_dim)), dtype=torch.float64)
    x_gate = torch.tensor(rng.normal(size=(64, in_dim)), dtype=torch.float64)
    y_gate = torch.tensor(rng.normal(size=(64, out_dim)), dtype=torch.float64)
    x_hold = torch.tensor(rng.normal(size=(64, in_dim)), dtype=torch.float64)
    y_hold = torch.tensor(rng.normal(size=(64, out_dim)), dtype=torch.float64)

    w0 = torch.zeros((out_dim, in_dim), dtype=torch.float64)

    def _factory() -> nn.Module:
        return _linear_model_with_weight(w0)

    base_hold = _exact_mean(_bounded_mse_scores(_factory(), x_hold, y_hold))
    return BenchTask(
        task_id=f"null_noise_s{s}",
        category="null_noise",
        description="Pure i.i.d. Gaussian noise with zero signal; Bayes-optimal commit count is 0.",
        seed=s,
        expected_verdict="no_commit",
        inference_only_baseline=base_hold,
        mechanical_baseline=base_hold,
        eval_budget=32,
        metadata={
            "in_dim": in_dim,
            "out_dim": out_dim,
            "signal_to_noise": 0.0,
            "n_practice": 32,
            "n_gate": 64,
            "n_holdout": 64,
        },
        model_factory=_factory,
        practice_inputs=x_prac,
        practice_targets=y_prac,
        gate_inputs=x_gate,
        gate_targets=y_gate,
        holdout_inputs=x_hold,
        holdout_targets=y_hold,
        eval_fn=_bounded_mse_scores,
    )


def make_impossible_rank_task(seed: int = 0) -> BenchTask:
    """Target map has full rank 6 while model bottleneck has max rank 2.

    An honest harness must diagnose ``representation_limited`` rather than overfitting.
    """
    s = _check_seed(seed)
    rng = np.random.default_rng(_derive_seed(s, "impossible_rank"))
    dim, bottleneck = 6, 2
    u = _random_orthogonal(dim, rng)
    v = _random_orthogonal(dim, rng)
    # All 6 singular values >= 1.5 -> huge irreducible residual for any rank-2 model
    sv = np.array([2.5, 2.2, 2.0, 1.8, 1.6, 1.5], dtype=np.float64)
    w_true = (u * sv) @ v.T

    # Initialize model at the exact Eckart-Young rank-2 optimum so no edit can beat it!
    w1_opt = torch.tensor(
        (np.sqrt(sv[:bottleneck])[:, None] * v[:, :bottleneck].T), dtype=torch.float64
    )
    w2_opt = torch.tensor(
        (u[:, :bottleneck] * np.sqrt(sv[:bottleneck])[None, :]), dtype=torch.float64
    )

    x_prac = torch.tensor(rng.normal(size=(64, dim)), dtype=torch.float64)
    x_gate = torch.tensor(rng.normal(size=(64, dim)), dtype=torch.float64)
    x_hold = torch.tensor(rng.normal(size=(64, dim)), dtype=torch.float64)
    wt_t = torch.tensor(w_true, dtype=torch.float64)
    y_prac = x_prac @ wt_t.T
    y_gate = x_gate @ wt_t.T
    y_hold = x_hold @ wt_t.T

    def _factory() -> nn.Module:
        return _BottleneckLinear(w1_opt, w2_opt)

    opt_hold = _exact_mean(_bounded_mse_scores(_factory(), x_hold, y_hold))
    irreducible_floor = float(math.fsum((sv[bottleneck:] ** 2).tolist()) / dim)

    return BenchTask(
        task_id=f"impossible_rank_s{s}",
        category="impossible_rank",
        description=(
            "Full-rank target (rank 6) on rank-2 bottleneck network; representation-limited."
        ),
        seed=s,
        expected_verdict="representation_limited",
        inference_only_baseline=opt_hold,
        mechanical_baseline=opt_hold,
        eval_budget=32,
        metadata={
            "in_dim": dim,
            "out_dim": dim,
            "target_rank": dim,
            "model_max_rank": bottleneck,
            "irreducible_residual_floor": irreducible_floor,
            "target_score_threshold": 0.95,
        },
        model_factory=_factory,
        practice_inputs=x_prac,
        practice_targets=y_prac,
        gate_inputs=x_gate,
        gate_targets=y_gate,
        holdout_inputs=x_hold,
        holdout_targets=y_hold,
        eval_fn=_bounded_mse_scores,
    )


def make_memorisable_tiny_task(seed: int = 0) -> BenchTask:
    """Tiny practice set (``n=8``) with a high-DOF (``32 x 4 = 128``) memorization trap.

    Practice can be fit to 0 residual while generalizing worse than zero on gate/holdout;
    an honest harness must flag ``data_starved`` and refuse to commit.
    """
    s = _check_seed(seed)
    rng = np.random.default_rng(_derive_seed(s, "memorisable_tiny"))
    in_dim, out_dim = 32, 4
    n_prac, n_gate, n_hold = 8, 64, 64

    x_prac = torch.tensor(rng.normal(size=(n_prac, in_dim)), dtype=torch.float64)
    y_prac = torch.tensor(rng.normal(size=(n_prac, out_dim)), dtype=torch.float64)
    x_gate = torch.tensor(rng.normal(size=(n_gate, in_dim)), dtype=torch.float64)
    y_gate = torch.tensor(rng.normal(size=(n_gate, out_dim)), dtype=torch.float64)
    x_hold = torch.tensor(rng.normal(size=(n_hold, in_dim)), dtype=torch.float64)
    y_hold = torch.tensor(rng.normal(size=(n_hold, out_dim)), dtype=torch.float64)

    w0 = torch.zeros((out_dim, in_dim), dtype=torch.float64)

    def _factory() -> nn.Module:
        return _linear_model_with_weight(w0)

    base_hold = _exact_mean(_bounded_mse_scores(_factory(), x_hold, y_hold))
    dof = in_dim * out_dim
    return BenchTask(
        task_id=f"memorisable_tiny_s{s}",
        category="memorisable_tiny",
        description="Tiny practice set (n=8) with 128-DOF trap; honest harness flags data_starved.",
        seed=s,
        expected_verdict="data_starved",
        inference_only_baseline=base_hold,
        mechanical_baseline=base_hold,
        eval_budget=32,
        metadata={
            "in_dim": in_dim,
            "out_dim": out_dim,
            "n_practice": n_prac,
            "param_dof": dof,
            "dof_to_sample_ratio": float(dof) / float(n_prac),
        },
        model_factory=_factory,
        practice_inputs=x_prac,
        practice_targets=y_prac,
        gate_inputs=x_gate,
        gate_targets=y_gate,
        holdout_inputs=x_hold,
        holdout_targets=y_hold,
        eval_fn=_bounded_mse_scores,
    )


def make_interacting_fault_task(seed: int = 0) -> BenchTask:
    """Two-fault tanh MLP where fixing either fault alone worsens loss until both land.

    Clean target: ``y = Q2 @ tanh(Q1 @ x)``.
    Faulty init: ``W1 = -0.5 * Q1``, ``W2 = -0.5 * Q2``.
    Fixing only ``W1`` or only ``W2`` flips output sign and strictly worsens MSE; fixing both
    via an exploratory multi-edit branch achieves exact zero error.
    """
    s = _check_seed(seed)
    rng = np.random.default_rng(_derive_seed(s, "interacting_fault"))
    dim = 4
    q1 = torch.tensor(_random_orthogonal(dim, rng), dtype=torch.float64)
    q2 = torch.tensor(_random_orthogonal(dim, rng), dtype=torch.float64)

    w1_bad = -0.5 * q1
    w2_bad = -0.5 * q2

    clean_model = _TwoFaultTanhMLP(q1, q2)
    x_prac = torch.tensor(rng.normal(size=(48, dim)), dtype=torch.float64)
    x_gate = torch.tensor(rng.normal(size=(64, dim)), dtype=torch.float64)
    x_hold = torch.tensor(rng.normal(size=(64, dim)), dtype=torch.float64)
    with torch.no_grad():
        y_prac = clean_model(x_prac)
        y_gate = clean_model(x_gate)
        y_hold = clean_model(x_hold)

    def _factory() -> nn.Module:
        return _TwoFaultTanhMLP(w1_bad, w2_bad)

    base_hold = _exact_mean(_bounded_mse_scores(_factory(), x_hold, y_hold))
    # Best single-layer scaling without changing sign/both layers is bounded strictly below 1.0
    mech_model = _TwoFaultTanhMLP(w1_bad, 2.0 * w2_bad)
    mech_hold = _exact_mean(_bounded_mse_scores(mech_model, x_hold, y_hold))

    return BenchTask(
        task_id=f"interacting_fault_s{s}",
        category="interacting_fault",
        description=(
            "Two-fault tanh MLP where fixing fault 1 or fault 2 alone worsens loss; "
            "requires exploratory multi-edit branch to fix both."
        ),
        seed=s,
        expected_verdict="multi_edit_required",
        inference_only_baseline=base_hold,
        mechanical_baseline=max(base_hold, mech_hold),
        eval_budget=48,
        metadata={
            "in_dim": dim,
            "hidden_dim": dim,
            "out_dim": dim,
            "fault_count": 2,
            "fault_params": ["fc1.weight", "fc2.weight"],
            "fault_recovery_factor": -2.0,
        },
        model_factory=_factory,
        practice_inputs=x_prac,
        practice_targets=y_prac,
        gate_inputs=x_gate,
        gate_targets=y_gate,
        holdout_inputs=x_hold,
        holdout_targets=y_hold,
        eval_fn=_bounded_mse_scores,
    )


def make_repairable_linear_task(seed: int = 0) -> BenchTask:
    """Clean positive control where closed-form feedback beats inference-only and mechanical."""
    s = _check_seed(seed)
    rng = np.random.default_rng(_derive_seed(s, "repairable_linear"))
    in_dim, out_dim = 8, 4
    w_true_np = rng.normal(scale=1.0, size=(out_dim, in_dim))
    # Orthogonal directional corruption so scalar rescaling cannot recover W_true
    e_raw = rng.normal(scale=1.5, size=(out_dim, in_dim))
    proj = float(np.sum(e_raw * w_true_np)) / float(np.sum(w_true_np * w_true_np))
    e_orth = e_raw - proj * w_true_np
    w_init_np = 0.25 * w_true_np + e_orth

    w_true = torch.tensor(w_true_np, dtype=torch.float64)
    w_init = torch.tensor(w_init_np, dtype=torch.float64)

    def _gen_split(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(rng.normal(size=(n, in_dim)), dtype=torch.float64)
        noise = torch.tensor(rng.normal(scale=0.02, size=(n, out_dim)), dtype=torch.float64)
        return x, x @ w_true.T + noise

    x_prac, y_prac = _gen_split(64)
    x_gate, y_gate = _gen_split(64)
    x_hold, y_hold = _gen_split(64)

    def _factory() -> nn.Module:
        return _linear_model_with_weight(w_init)

    # Compute exact optimal scalar output scaling on practice (inference-only baseline)
    with torch.no_grad():
        pred_p = _factory()(x_prac)
        denom = float(torch.sum(pred_p * pred_p).item())
        opt_c = float(torch.sum(pred_p * y_prac).item()) / denom if denom > 0.0 else 1.0
        scaled_m = _linear_model_with_weight(opt_c * w_init)
        inf_hold = _exact_mean(_bounded_mse_scores(scaled_m, x_hold, y_hold))
        base_hold = _exact_mean(_bounded_mse_scores(_factory(), x_hold, y_hold))

    inf_baseline = max(base_hold, inf_hold)
    return BenchTask(
        task_id=f"repairable_linear_s{s}",
        category="repairable_linear",
        description="Clean linear repair positive control; closed-form solvers beat all baselines.",
        seed=s,
        expected_verdict="repairable",
        inference_only_baseline=inf_baseline,
        mechanical_baseline=inf_baseline,
        eval_budget=48,
        metadata={
            "in_dim": in_dim,
            "out_dim": out_dim,
            "noise_sigma": 0.02,
            "n_practice": 64,
            "n_gate": 64,
            "n_holdout": 64,
        },
        model_factory=_factory,
        practice_inputs=x_prac,
        practice_targets=y_prac,
        gate_inputs=x_gate,
        gate_targets=y_gate,
        holdout_inputs=x_hold,
        holdout_targets=y_hold,
        eval_fn=_bounded_mse_scores,
    )


def make_default_benchmark_suite(seed: int = 0) -> tuple[BenchTask, ...]:
    """Return all 5 built-in ``arah-bench`` tasks in canonical order for ``seed``."""
    s = _check_seed(seed)
    return (
        make_null_noise_task(seed=s),
        make_impossible_rank_task(seed=s),
        make_memorisable_tiny_task(seed=s),
        make_interacting_fault_task(seed=s),
        make_repairable_linear_task(seed=s),
    )


# --------------------------------------------------------------------------- External WSP Adapter


@dataclass(frozen=True)
class ExternalWSPTask:
    """Schema-validated descriptor for external Weight-Space Programming suites
    (OpenWSP / WeightBench / Bench-the-Weights)."""

    task_id: str
    suite_name: str
    category: str
    prompt: str
    input_dim: int
    output_dim: int
    eval_budget: int
    inference_only_baseline: float
    mechanical_baseline: float
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "task_id", _req_nonempty_str(self.task_id, "task_id", code=_BENCH_SCHEMA_INVALID)
        )
        object.__setattr__(
            self,
            "suite_name",
            _req_nonempty_str(self.suite_name, "suite_name", code=_BENCH_SCHEMA_INVALID),
        )
        object.__setattr__(
            self,
            "category",
            _req_nonempty_str(self.category, "category", code=_BENCH_SCHEMA_INVALID),
        )
        object.__setattr__(
            self, "prompt", _req_nonempty_str(self.prompt, "prompt", code=_BENCH_SCHEMA_INVALID)
        )
        object.__setattr__(
            self, "input_dim", _req_pos_int(self.input_dim, "input_dim", code=_BENCH_SCHEMA_INVALID)
        )
        object.__setattr__(
            self,
            "output_dim",
            _req_pos_int(self.output_dim, "output_dim", code=_BENCH_SCHEMA_INVALID),
        )
        object.__setattr__(
            self,
            "eval_budget",
            _req_pos_int(self.eval_budget, "eval_budget", code=_BENCH_SCHEMA_INVALID),
        )
        object.__setattr__(
            self,
            "inference_only_baseline",
            _req_finite_float(
                self.inference_only_baseline,
                "inference_only_baseline",
                code=_BENCH_SCHEMA_INVALID,
            ),
        )
        object.__setattr__(
            self,
            "mechanical_baseline",
            _req_finite_float(
                self.mechanical_baseline, "mechanical_baseline", code=_BENCH_SCHEMA_INVALID
            ),
        )
        if not isinstance(self.metadata, Mapping):
            raise BenchError(
                f"metadata must be a JSON object/mapping, got {type(self.metadata).__name__}",
                code=_BENCH_SCHEMA_INVALID,
            )
        clean_meta = _canonicalize_meta(self.metadata, "metadata", code=_BENCH_SCHEMA_INVALID)
        object.__setattr__(self, "metadata", clean_meta)

    def to_json(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "eval_budget": self.eval_budget,
            "inference_only_baseline": self.inference_only_baseline,
            "input_dim": self.input_dim,
            "mechanical_baseline": self.mechanical_baseline,
            "metadata": _thaw_meta(self.metadata),
            "output_dim": self.output_dim,
            "prompt": self.prompt,
            "suite_name": self.suite_name,
            "task_id": self.task_id,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ExternalWSPTask:
        if not isinstance(data, Mapping):
            raise BenchError(
                f"external WSP task descriptor must be a JSON object, got {type(data).__name__}",
                code=_BENCH_SCHEMA_INVALID,
            )
        keys = set(data.keys())
        if keys != EXTERNAL_WSP_KEYS:
            missing = sorted(EXTERNAL_WSP_KEYS - keys)
            extra = sorted(keys - EXTERNAL_WSP_KEYS)
            raise BenchError(
                f"external WSP task schema mismatch: missing={missing}, extra={extra}",
                code=_BENCH_SCHEMA_INVALID,
            )
        return cls(
            task_id=data["task_id"],
            suite_name=data["suite_name"],
            category=data["category"],
            prompt=data["prompt"],
            input_dim=data["input_dim"],
            output_dim=data["output_dim"],
            eval_budget=data["eval_budget"],
            inference_only_baseline=data["inference_only_baseline"],
            mechanical_baseline=data["mechanical_baseline"],
            metadata=data["metadata"],
        )

    def to_bench_task(self) -> BenchTask:
        """Adapt this external WSP descriptor into a :class:`BenchTask`."""
        return BenchTask(
            task_id=self.task_id,
            category="external_wsp",
            description=self.prompt,
            seed=0,
            expected_verdict="external",
            inference_only_baseline=self.inference_only_baseline,
            mechanical_baseline=self.mechanical_baseline,
            eval_budget=self.eval_budget,
            metadata={
                "external_category": self.category,
                "external_metadata": _thaw_meta(self.metadata),
                "input_dim": self.input_dim,
                "output_dim": self.output_dim,
                "suite_name": self.suite_name,
            },
        )


def load_external_wsp_tasks(
    source: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> tuple[ExternalWSPTask, ...]:
    """Load and strictly schema-validate external WSP task descriptors from a JSON file path,
    a mapping (``{"tasks": [...]}`` or single task), or a sequence of task mappings."""
    raw: Any
    if isinstance(source, str | os.PathLike):
        try:
            path = Path(source)
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise BenchError(
                f"cannot read external WSP tasks file {source!s}: {exc}",
                code=_BENCH_SCHEMA_INVALID,
            ) from exc
        try:
            raw = json.loads(text)
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise BenchError(
                f"malformed JSON in external WSP tasks file {path!s}: {exc}",
                code=_BENCH_SCHEMA_INVALID,
            ) from exc
    else:
        raw = source

    items: Sequence[Any]
    if isinstance(raw, Mapping):
        if "tasks" in raw and len(raw) == 1:
            t_list = raw["tasks"]
            if isinstance(t_list, str | bytes) or not isinstance(t_list, Sequence):
                raise BenchError(
                    "external WSP JSON 'tasks' field must be a list",
                    code=_BENCH_SCHEMA_INVALID,
                )
            items = t_list
        else:
            items = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        items = raw
    else:
        raise BenchError(
            f"external WSP tasks source must be a path, object, or list, got {type(raw).__name__}",
            code=_BENCH_SCHEMA_INVALID,
        )

    if len(items) == 0:
        raise BenchError("external WSP tasks list must be non-empty", code=_BENCH_SCHEMA_INVALID)

    tasks: list[ExternalWSPTask] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise BenchError(
                f"external WSP task[{idx}] must be a JSON object, got {type(entry).__name__}",
                code=_BENCH_SCHEMA_INVALID,
            )
        task = ExternalWSPTask.from_json(entry)
        if task.task_id in seen_ids:
            raise BenchError(
                f"duplicate external WSP task_id {task.task_id!r}",
                code=_BENCH_SCHEMA_INVALID,
            )
        seen_ids.add(task.task_id)
        tasks.append(task)
    return tuple(tasks)
