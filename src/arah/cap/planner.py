"""Competing-hypothesis diagnostic experiment planner using Shannon mutual information,
Lean-verified Value-of-Information stopping, and Lean-verified Smith cascade ordering.

Off-POSIX safe: pure Python stdlib + NumPy + :mod:`arah.eval.sequential` (zero eager
imports of ``arah.store``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CapacityError, EvalError
from arah.eval.sequential import CascadeStage, smith_cascade_order, voi_stopping_bound

__all__ = [
    "DiagnosticExperiment",
    "ExperimentRecommendation",
    "Hypothesis",
    "PlannerAction",
    "plan_diagnostic_experiment",
]

PlannerAction = Literal["run_experiment", "acquire_data", "stop"]

_INVALID = "cap.invalid"


# --- strict validation helpers -----------------------------------------------------------


def _invalid(message: str, *, hint: str | None = None) -> CapacityError:
    return CapacityError(message, code=_INVALID, hint=hint)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _invalid(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        x = float(value)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {value!r}") from exc
    if not math.isfinite(x):
        raise _invalid(f"{name} must be finite, got {x!r}")
    return x + 0.0


def _positive_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if x <= 0.0:
        raise _invalid(f"{name} must be > 0, got {x!r}")
    return x


def _nonneg_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if x < 0.0:
        raise _invalid(f"{name} must be >= 0, got {x!r}")
    return x


def _unit_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if not (0.0 <= x <= 1.0):
        raise _invalid(f"{name} must lie in [0, 1], got {x!r}")
    return x


def _open_unit_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if not (0.0 < x < 1.0):
        raise _invalid(f"{name} must lie strictly in (0, 1), got {x!r}")
    return x


def _utf8_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise _invalid(f"{name} must be a str, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains a lone surrogate and is not valid UTF-8") from exc
    return value


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty string, got {value!r}")
    s = value.strip()
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains a lone surrogate and is not valid UTF-8") from exc
    return s


def _prob_mapping(mapping: object, name: str) -> MappingProxyType[str, float]:
    if not isinstance(mapping, Mapping):
        raise _invalid(f"{name} must be a mapping, got {type(mapping).__name__}")
    if not mapping:
        raise _invalid(f"{name} must be non-empty")
    clean: dict[str, float] = {}
    for k, v in mapping.items():
        key = _nonempty_str(k, f"{name} key")
        if key in clean:
            raise _invalid(f"{name} contains duplicate key {key!r} after stripping whitespace")
        clean[key] = _unit_float(v, f"{name}[{key!r}]")
    return MappingProxyType(clean)


# --- public dataclasses ------------------------------------------------------------------


@dataclass(frozen=True)
class Hypothesis:
    """One competing causal hypothesis with nonnegative prior weight."""

    name: str
    prior_prob: float
    description: str = ""

    def __post_init__(self) -> None:
        n = _nonempty_str(self.name, "Hypothesis.name")
        p = _nonneg_float(self.prior_prob, "Hypothesis.prior_prob")
        desc = _utf8_str(self.description, "Hypothesis.description")
        object.__setattr__(self, "name", n)
        object.__setattr__(self, "prior_prob", p)
        object.__setattr__(self, "description", desc)

    def to_json(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "name": self.name,
            "prior_prob": self.prior_prob,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class DiagnosticExperiment:
    """One candidate diagnostic experiment with cost, cascade pass rate, and likelihoods."""

    name: str
    cost: float
    pass_rate: float
    likelihoods: Mapping[str, float]
    description: str = ""

    def __post_init__(self) -> None:
        n = _nonempty_str(self.name, "DiagnosticExperiment.name")
        c = _positive_float(self.cost, "DiagnosticExperiment.cost")
        r = _open_unit_float(self.pass_rate, "DiagnosticExperiment.pass_rate")
        lik = _prob_mapping(self.likelihoods, "DiagnosticExperiment.likelihoods")
        desc = _utf8_str(self.description, "DiagnosticExperiment.description")
        object.__setattr__(self, "name", n)
        object.__setattr__(self, "cost", c)
        object.__setattr__(self, "pass_rate", r)
        object.__setattr__(self, "likelihoods", lik)
        object.__setattr__(self, "description", desc)

    def to_json(self) -> dict[str, Any]:
        return {
            "cost": self.cost,
            "description": self.description,
            "likelihoods": dict(self.likelihoods),
            "name": self.name,
            "pass_rate": self.pass_rate,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class ExperimentRecommendation:
    """Optimal diagnostic experiment recommendation with exact Bayesian posteriors."""

    action: PlannerAction
    recommended_experiment: str | None
    expected_info_gain_bits: float
    voi_upper: float
    smith_ordered_cascade: tuple[str, ...]
    posterior_if_positive: Mapping[str, float]
    posterior_if_negative: Mapping[str, float]
    rationale: str

    def __post_init__(self) -> None:
        if self.action not in ("run_experiment", "acquire_data", "stop"):
            raise _invalid(f"invalid PlannerAction {self.action!r}")
        rec = (
            None
            if self.recommended_experiment is None
            else _nonempty_str(self.recommended_experiment, "recommended_experiment")
        )
        if self.action == "run_experiment" and rec is None:
            raise _invalid("recommended_experiment must be set when action == 'run_experiment'")
        if self.action != "run_experiment" and rec is not None:
            raise _invalid(
                f"recommended_experiment must be None when action == {self.action!r}, got {rec!r}"
            )
        ig = _nonneg_float(self.expected_info_gain_bits, "expected_info_gain_bits")
        voi = _nonneg_float(self.voi_upper, "voi_upper")
        if isinstance(self.smith_ordered_cascade, str | bytes) or not isinstance(
            self.smith_ordered_cascade, Sequence
        ):
            raise _invalid("smith_ordered_cascade must be a sequence of experiment names")
        cascade = tuple(
            _nonempty_str(s, f"smith_ordered_cascade[{i}]")
            for i, s in enumerate(self.smith_ordered_cascade)
        )
        post_pos = _prob_mapping(self.posterior_if_positive, "posterior_if_positive")
        post_neg = _prob_mapping(self.posterior_if_negative, "posterior_if_negative")
        rat = _nonempty_str(self.rationale, "rationale")

        object.__setattr__(self, "recommended_experiment", rec)
        object.__setattr__(self, "expected_info_gain_bits", ig)
        object.__setattr__(self, "voi_upper", voi)
        object.__setattr__(self, "smith_ordered_cascade", cascade)
        object.__setattr__(self, "posterior_if_positive", post_pos)
        object.__setattr__(self, "posterior_if_negative", post_neg)
        object.__setattr__(self, "rationale", rat)

    def to_json(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "expected_info_gain_bits": self.expected_info_gain_bits,
            "posterior_if_negative": dict(self.posterior_if_negative),
            "posterior_if_positive": dict(self.posterior_if_positive),
            "rationale": self.rationale,
            "recommended_experiment": self.recommended_experiment,
            "smith_ordered_cascade": list(self.smith_ordered_cascade),
            "voi_upper": self.voi_upper,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


# --- exact information-theoretic & Bayesian helpers --------------------------------------


def _entropy_bits(probs: Sequence[float]) -> float:
    return max(0.0, math.fsum(-p * math.log2(p) for p in probs if p > 0.0)) + 0.0


def _binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    q = 1.0 - p
    return max(0.0, -(p * math.log2(p) + q * math.log2(q))) + 0.0


def _evaluate_experiment(
    priors: dict[str, float],
    likelihoods: Mapping[str, float],
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Compute exact ``I(H; O)`` in bits and Bayesian posteriors for positive/negative outcomes."""
    names = list(priors.keys())
    pos_unnorm = [priors[h] * likelihoods[h] for h in names]
    neg_unnorm = [priors[h] * (1.0 - likelihoods[h]) for h in names]
    p_pos = min(1.0, max(0.0, math.fsum(pos_unnorm)))
    p_neg = min(1.0, max(0.0, math.fsum(neg_unnorm)))

    if p_pos > 0.0:
        post_pos = {
            h: min(1.0, max(0.0, u / p_pos)) + 0.0 for h, u in zip(names, pos_unnorm, strict=True)
        }
    else:
        post_pos = dict(priors)

    if p_neg > 0.0:
        post_neg = {
            h: min(1.0, max(0.0, u / p_neg)) + 0.0 for h, u in zip(names, neg_unnorm, strict=True)
        }
    else:
        post_neg = dict(priors)

    # Exact identity: I(H; O) = H(O) - H(O | H) >= 0
    h_o = 0.0
    if p_pos > 0.0:
        h_o -= p_pos * math.log2(p_pos)
    if p_neg > 0.0:
        h_o -= p_neg * math.log2(p_neg)
    h_o_given_h = math.fsum(priors[h] * _binary_entropy_bits(likelihoods[h]) for h in names)
    ig_bits = max(0.0, h_o - h_o_given_h) + 0.0
    return ig_bits, post_pos, post_neg


def _smith_order_for_experiments(exps: Sequence[DiagnosticExperiment]) -> tuple[str, ...]:
    """Compute exact Smith cascade order via uniform power-of-2 cost rescaling."""
    max_cost = max(e.cost for e in exps)
    min_cost = min(e.cost for e in exps)
    _, exp_max = math.frexp(max_cost)
    _, exp_min = math.frexp(min_cost)
    min_elim = min(1.0 - e.pass_rate for e in exps)
    _, exp_elim = math.frexp(min_elim)

    # Shift costs by a common power of 2 so max_cost lands in [1, 2) while keeping all
    # rescaled costs >= 2**-1022 (strictly normal float64, zero subnormal mantissa rounding).
    k_target = exp_max - 1
    k_min = exp_max - exp_elim + len(exps).bit_length() - 1022
    k_max = exp_min + 1021

    if k_min <= k_max:
        k = min(k_target, k_max)
        try:
            cascade_plan = smith_cascade_order(
                [
                    CascadeStage(
                        name=e.name,
                        cost=math.ldexp(e.cost, -k),
                        pass_rate=e.pass_rate,
                    )
                    for e in exps
                ]
            )
        except EvalError as exc:
            raise _invalid(f"failed to compute Smith cascade order: {exc}") from exc
        return tuple(stage.name for stage in cascade_plan.stages)

    # Fallback only if cost span + (1 - pass_rate) span exceeds normal float64 exponent range.
    ordered = sorted(
        exps,
        key=lambda e: Fraction(e.cost) / (Fraction(1) - Fraction(e.pass_rate)),
    )
    return tuple(e.name for e in ordered)


# --- planner entry point -----------------------------------------------------------------


def plan_diagnostic_experiment(
    hypotheses: Sequence[Hypothesis],
    experiments: Sequence[DiagnosticExperiment],
    *,
    current_gap_delta: float = 0.0,
    prior_sigma: float = 0.1,
    obs_noise_tau: float = 0.05,
    min_info_gain_bits: float = 0.02,
) -> ExperimentRecommendation:
    """Plan the highest information-gain-per-cost diagnostic experiment with VoI stopping.

    - Computes exact expected Shannon information gain ``I(H; Outcome)`` in bits per unit cost.
    - Applies Lean-verified :func:`arah.eval.sequential.voi_stopping_bound` so tests whose
      cost exceeds the VoI ceiling trigger ``action="stop"``.
    - Orders multi-stage filters via Lean-verified :func:`arah.eval.sequential.smith_cascade_order`.
    - Returns exact Bayesian posteriors under both positive and negative outcomes.
    """
    if isinstance(hypotheses, str | bytes | bytearray) or not isinstance(hypotheses, Sequence):
        raise _invalid("hypotheses must be a non-empty sequence of Hypothesis")
    hyps = list(hypotheses)
    if not hyps:
        raise _invalid("hypotheses must be non-empty")
    seen_hyps: set[str] = set()
    for idx, h in enumerate(hyps):
        if not isinstance(h, Hypothesis):
            raise _invalid(f"hypotheses[{idx}] must be a Hypothesis, got {type(h).__name__}")
        if h.name in seen_hyps:
            raise _invalid(f"duplicate hypothesis name {h.name!r}")
        seen_hyps.add(h.name)

    max_prior = max(h.prior_prob for h in hyps)
    if max_prior <= 0.0:
        raise _invalid("hypotheses must have strictly positive total prior probability")
    scaled_priors = [h.prior_prob / max_prior for h in hyps]
    total_scaled = math.fsum(scaled_priors)
    priors: dict[str, float] = {
        h.name: (s / total_scaled) + 0.0 for h, s in zip(hyps, scaled_priors, strict=True)
    }

    if isinstance(experiments, str | bytes | bytearray) or not isinstance(experiments, Sequence):
        raise _invalid("experiments must be a non-empty sequence of DiagnosticExperiment")
    exps = list(experiments)
    if not exps:
        raise _invalid("experiments must be non-empty")
    seen_exps: set[str] = set()
    for idx, e in enumerate(exps):
        if not isinstance(e, DiagnosticExperiment):
            raise _invalid(
                f"experiments[{idx}] must be a DiagnosticExperiment, got {type(e).__name__}"
            )
        if e.name in seen_exps:
            raise _invalid(f"duplicate experiment name {e.name!r}")
        seen_exps.add(e.name)
        missing = [h.name for h in hyps if h.name not in e.likelihoods]
        if missing:
            raise _invalid(
                f"experiment {e.name!r} is missing likelihood(s) for hypotheses: {missing}"
            )

    gap_delta = _nonneg_float(current_gap_delta, "current_gap_delta")
    sigma = _positive_float(prior_sigma, "prior_sigma")
    tau = _positive_float(obs_noise_tau, "obs_noise_tau")
    min_ig = _nonneg_float(min_info_gain_bits, "min_info_gain_bits")

    # Lean-verified Smith cascade ordering over all candidate filters
    smith_order = _smith_order_for_experiments(exps)

    # Evaluate every candidate experiment's exact mutual information and Lean-verified VoI gate
    evaluated: list[
        tuple[
            DiagnosticExperiment,
            float,
            float,
            float,
            bool,
            float,
            dict[str, float],
            dict[str, float],
        ]
    ] = []
    voi_upper_ref = 0.0
    for e in exps:
        ig_bits, post_pos, post_neg = _evaluate_experiment(priors, e.likelihoods)
        try:
            voi_res = voi_stopping_bound(sigma, tau, gap_delta, e.cost)
        except EvalError as exc:
            raise _invalid(f"failed to compute VoI stopping bound: {exc}") from exc
        voi_upper_ref = voi_res.voi_upper + 0.0
        log_eff = (math.log(ig_bits) - math.log(e.cost)) if ig_bits > 0.0 else -math.inf
        ig_per_cost = ig_bits / e.cost
        if not math.isfinite(ig_per_cost):
            ig_per_cost = math.inf
        evaluated.append(
            (
                e,
                ig_bits,
                log_eff,
                ig_per_cost,
                voi_res.should_stop,
                voi_res.voi_upper,
                post_pos,
                post_neg,
            )
        )

    prior_entropy = _entropy_bits(list(priors.values()))
    if prior_entropy == 0.0 or prior_entropy < min_ig:
        stop_rationale = (
            "Prior is already certain (H(H)=0.0000 bits); stop."
            if prior_entropy == 0.0
            else (
                f"Prior uncertainty is already below threshold "
                f"(H(H)={prior_entropy:.4f} bits < min_info_gain_bits={min_ig:g}); stop."
            )
        )
        return ExperimentRecommendation(
            action="stop",
            recommended_experiment=None,
            expected_info_gain_bits=0.0,
            voi_upper=voi_upper_ref,
            smith_ordered_cascade=smith_order,
            posterior_if_positive=priors,
            posterior_if_negative=priors,
            rationale=stop_rationale,
        )

    affordable = [row for row in evaluated if not row[4]]
    if not affordable:
        min_cost = min(e.cost for e in exps)
        return ExperimentRecommendation(
            action="stop",
            recommended_experiment=None,
            expected_info_gain_bits=0.0,
            voi_upper=voi_upper_ref,
            smith_ordered_cascade=smith_order,
            posterior_if_positive=priors,
            posterior_if_negative=priors,
            rationale=(
                f"VoI stopping bound triggered for all candidate experiments "
                f"(voi_upper={voi_upper_ref:.6g} <= min_cost={min_cost:.6g}); stop instead of "
                "spending compute on low-value diagnostics."
            ),
        )

    viable = [row for row in affordable if row[1] >= min_ig]
    if not viable:
        best_ig = max(row[1] for row in affordable)
        return ExperimentRecommendation(
            action="acquire_data",
            recommended_experiment=None,
            expected_info_gain_bits=best_ig + 0.0,
            voi_upper=voi_upper_ref,
            smith_ordered_cascade=smith_order,
            posterior_if_positive=priors,
            posterior_if_negative=priors,
            rationale=(
                f"VoI remains positive (voi_upper={voi_upper_ref:.6g}) with unresolved prior "
                f"entropy H(H)={prior_entropy:.4f} bits, but no affordable diagnostic reaches "
                f"min_info_gain_bits={min_ig:g} (best={best_ig:.4f} bits); acquire new "
                "distinguishing data."
            ),
        )

    # Select highest info gain per unit cost via log-efficiency; deterministic tie-breakers
    best_exp, best_ig, best_log_eff, best_ig_per_cost, _, best_voi, best_pos, best_neg = min(
        viable,
        key=lambda row: (-row[2], -row[1], row[0].cost, row[0].name),
    )

    eff_display = (
        f"{best_ig_per_cost:.4g}" if math.isfinite(best_ig_per_cost) else f"exp({best_log_eff:.4g})"
    )

    return ExperimentRecommendation(
        action="run_experiment",
        recommended_experiment=best_exp.name,
        expected_info_gain_bits=best_ig,
        voi_upper=best_voi + 0.0,
        smith_ordered_cascade=smith_order,
        posterior_if_positive=best_pos,
        posterior_if_negative=best_neg,
        rationale=(
            f"Run {best_exp.name!r}: maximizes expected Shannon info gain per unit cost "
            f"({best_ig:.4f} bits / cost {best_exp.cost:g} = {eff_display} bits/cost) "
            f"within VoI ceiling ({best_voi:.6g} > {best_exp.cost:g})."
        ),
    )
