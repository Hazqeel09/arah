"""Epoch-like authoring runner, Hedge / KL mirror-descent edit-family prior, exploratory
multi-edit branches, and VoI-priced stopping (``arah.run.loop``).

Enforces the unified adaptive-reuse information-flow protocol:

* ``practice`` tier: rich per-item feedback and progress curves;
* ``gate`` tier: strictly coarse decision + bucket (:func:`~arah.eval.tiers.gate_feedback`),
  anytime-valid online e-FDR control (:class:`~arah.eval.sequential.OnlineEController` with
  ``method="e-gai"``, ``dependence="arbitrary_sequential"``), and matched-control gating
  (:func:`~arah.eval.controls.evaluate_edit_against_controls`); raw gate scores remain sealed
  until :meth:`AuthoringRun.close_search`;
* ``holdout`` tier: delegated strictly to single-use :class:`~arah.eval.tiers.HoldoutGuard`
  only after :meth:`AuthoringRun.close_search`.

Off-POSIX safe: never eagerly imports ``arah.store`` or ``fcntl``.
"""

from __future__ import annotations

import copy
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah.errors import ArahError, BudgetError, EvalError, HoldoutError, RoleError, RunnerError
from arah.eval.controls import ControlVerdict, evaluate_edit_against_controls
from arah.eval.sequential import (
    OnlineEController,
    VoIStoppingResult,
    grapa_eprocess,
    paired_eb_eprocess,
    voi_stopping_bound,
)
from arah.eval.tiers import GateFeedback, HoldoutDecision, HoldoutGuard, gate_feedback
from arah.meter import DoFLedger, ForwardMeter, with_budget

if TYPE_CHECKING:
    from torch import nn

    from arah.store.repo import Store
    from arah.training_free import TrainingFreeVerdict

__all__ = [
    "DEFAULT_EDIT_FAMILIES",
    "ActionRecommendation",
    "AuthoringRun",
    "EditFamilyPrior",
    "EpochAction",
    "EpochRecord",
    "NextAction",
    "ParetoCommitMode",
    "Pathway",
    "RunLimits",
    "RunSummary",
    "UCB1EditPrior",
    "UCB1RegretReport",
    "submodular_greedy_bound",
]

Pathway = Literal["no-training-observed", "write-then-polish"]
ParetoCommitMode = Literal["primary", "constraint_pareto", "both"]
EpochAction = Literal[
    "edit",
    "explore_branch",
    "promote_branch",
    "rollback_branch",
    "acquire",
    "stop",
]
NextAction = Literal["continue", "acquire", "stop"]

DEFAULT_EDIT_FAMILIES: tuple[str, ...] = (
    "ridge_fit",
    "null_space_fit",
    "scale_region",
    "exact_branch",
    "polish",
)

_RUN_INVALID = "run.invalid"
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _invalid(message: str, *, code: str = _RUN_INVALID, hint: str | None = None) -> RunnerError:
    return RunnerError(message, code=code, hint=hint)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _invalid(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {value!r}") from exc
    if not math.isfinite(out):
        raise _invalid(f"{name} must be finite, got {value!r}")
    return _canon_zero(out)


def _positive_float(value: object, name: str) -> float:
    out = _finite_float(value, name)
    if out <= 0.0:
        raise _invalid(f"{name} must be > 0, got {out!r}")
    return out


def _nonneg_float(value: object, name: str) -> float:
    out = _finite_float(value, name)
    if out < 0.0:
        raise _invalid(f"{name} must be >= 0, got {out!r}")
    return out


def _open_unit_float(value: object, name: str) -> float:
    out = _finite_float(value, name)
    if not (0.0 < out < 1.0):
        raise _invalid(f"{name} must lie strictly in (0, 1), got {out!r}")
    return out


def _closed_unit_float(value: object, name: str) -> float:
    out = _finite_float(value, name)
    if not (0.0 <= out <= 1.0):
        raise _invalid(f"{name} must lie in [0, 1], got {out!r}")
    return out


def _int_value(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be an int, got {type(value).__name__}")
    n = int(value)
    if min_value is not None and n < min_value:
        raise _invalid(f"{name} must be >= {min_value}, got {n}")
    return n


def _bool_value(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise _invalid(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty str, got {value!r}")
    return value


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canon_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canon_zero(math.fsum(xs) / len(xs))


def _float_sequence(values: object, name: str) -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise _invalid(f"{name} must be a 1-D sequence of finite numbers")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise _invalid(f"{name} must be 1-D, got {values.ndim}-D ndarray")
    out = [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not out:
        raise _invalid(f"{name} must be non-empty")
    return out


def _negate_scores(
    scores: Sequence[float] | Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> Any:
    if isinstance(scores, Mapping):
        return {
            k: [_canon_zero(-v) for v in _float_sequence(seq, f"scores[{k!r}]")]
            for k, seq in scores.items()
        }
    if isinstance(scores, np.ndarray):
        if scores.ndim == 2:
            return [
                [_canon_zero(-v) for v in _float_sequence(row, f"arm[{r}]")]
                for r, row in enumerate(scores)
            ]
        return [_canon_zero(-v) for v in _float_sequence(scores, "scores")]
    if isinstance(scores, Sequence) and not isinstance(scores, str | bytes) and scores:
        first = scores[0]
        if isinstance(first, Sequence | np.ndarray) and not isinstance(first, str | bytes):
            return [
                [_canon_zero(-v) for v in _float_sequence(arm, f"arm[{idx}]")]
                for idx, arm in enumerate(scores)
            ]
    return [_canon_zero(-v) for v in _float_sequence(scores, "scores")]


def _normalize_matched_controls(
    matched_control_scores: (
        Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | Sequence[float]
    ),
) -> dict[str, list[float]]:
    if isinstance(matched_control_scores, Mapping):
        return {
            k: _float_sequence(matched_control_scores[k], f"matched_control_scores[{k!r}]")
            for k in sorted(matched_control_scores)
        }
    if isinstance(matched_control_scores, np.ndarray):
        if matched_control_scores.ndim == 2:
            return {
                f"control_{i}": _float_sequence(
                    matched_control_scores[i], f"matched_control_scores[{i}]"
                )
                for i in range(matched_control_scores.shape[0])
            }
        return {"control_0": _float_sequence(matched_control_scores, "matched_control_scores")}
    if (
        isinstance(matched_control_scores, Sequence)
        and not isinstance(matched_control_scores, str | bytes)
        and matched_control_scores
    ):
        first = matched_control_scores[0]
        if isinstance(first, Sequence | np.ndarray) and not isinstance(first, str | bytes):
            return {
                f"control_{i}": _float_sequence(arm, f"matched_control_scores[{i}]")
                for i, arm in enumerate(matched_control_scores)
            }
    return {"control_0": _float_sequence(matched_control_scores, "matched_control_scores")}


def _finite_e_cap(e_val: float) -> float:
    if math.isfinite(e_val):
        return _canon_zero(max(0.0, e_val))
    return sys.float_info.max


def _validate_store(store: object) -> Any:
    if store is None:
        return None
    required = ("create_branch", "delete_branch", "update_ref", "resolve", "head", "set_head")
    if not all(callable(getattr(store, attr, None)) for attr in required):
        raise _invalid(
            f"store must be an arah Store (or compatible object), got {type(store).__name__}",
            code="run.store",
        )
    return store


# --------------------------------------------------------------------------- RunLimits


@dataclass(frozen=True)
class RunLimits:
    """Explicit budget, significance, target, and pathway limits for an authoring run."""

    max_epochs: int
    max_forward_passes: int
    max_wall_seconds: float | None = None
    max_edits: int | None = None
    alpha: float = 0.05
    min_snr: float = 2.0
    target_metric: float | None = None
    higher_is_better: bool = True
    pathway: Pathway = "no-training-observed"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_epochs", _int_value(self.max_epochs, "max_epochs", min_value=1)
        )
        object.__setattr__(
            self,
            "max_forward_passes",
            _int_value(self.max_forward_passes, "max_forward_passes", min_value=1),
        )
        if self.max_wall_seconds is not None:
            object.__setattr__(
                self,
                "max_wall_seconds",
                _positive_float(self.max_wall_seconds, "max_wall_seconds"),
            )
        if self.max_edits is not None:
            object.__setattr__(
                self, "max_edits", _int_value(self.max_edits, "max_edits", min_value=1)
            )
        object.__setattr__(self, "alpha", _open_unit_float(self.alpha, "alpha"))
        object.__setattr__(self, "min_snr", _positive_float(self.min_snr, "min_snr"))
        if self.target_metric is not None:
            object.__setattr__(
                self,
                "target_metric",
                _finite_float(self.target_metric, "target_metric"),
            )
        object.__setattr__(
            self,
            "higher_is_better",
            _bool_value(self.higher_is_better, "higher_is_better"),
        )
        if self.pathway not in ("no-training-observed", "write-then-polish"):
            raise _invalid(
                "pathway must be 'no-training-observed' or 'write-then-polish', "
                f"got {self.pathway!r}"
            )

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "alpha": self.alpha,
            "higher_is_better": self.higher_is_better,
            "max_edits": self.max_edits,
            "max_epochs": self.max_epochs,
            "max_forward_passes": self.max_forward_passes,
            "max_wall_seconds": self.max_wall_seconds,
            "min_snr": self.min_snr,
            "pathway": self.pathway,
            "target_metric": self.target_metric,
        }


# -------------------------------------------------------- Submodular greedy & Hedge mirror-descent


def submodular_greedy_bound(
    k: int,
    curvature_c: float,
    opt_value: float = 1.0,
    *,
    asymptotic: bool = False,
) -> float:
    """Exact Conforti-Cornuéjols (1984) curvature-sharpened submodular greedy guarantee.

    For budget ``k >= 1``, total curvature ``c in [0, 1]``, and optimal value ``opt_value >= 0``:

    * Finite-``k`` bound (default, ``asymptotic=False``):
      ``((1 - (1 - c / k)^k) / c) * opt_value`` (equals ``opt_value`` at ``c = 0`` or ``k = 1``).
    * Asymptotic lower bound (``asymptotic=True``):
      ``((1 - exp(-c)) / c) * opt_value`` (equals ``opt_value`` at ``c = 0``).

    Satisfies ``finite_k_bound >= asymptotic_bound`` for all ``k >= 1`` and ``c in [0, 1]``.
    """
    k_val = _int_value(k, "k", min_value=1)
    c = _closed_unit_float(curvature_c, "curvature_c")
    opt = _nonneg_float(opt_value, "opt_value")
    asymp = _bool_value(asymptotic, "asymptotic")

    if c == 0.0:
        ratio = 1.0
    else:
        asymp_ratio = min(1.0, -math.expm1(-c) / c)
        if asymp or k_val >= (1 << 54):
            ratio = asymp_ratio
        elif k_val == 1:
            ratio = 1.0
        else:
            step = c / k_val
            if step == 0.0:
                ratio = asymp_ratio
            else:
                ratio = min(1.0, max(-math.expm1(k_val * math.log1p(-step)) / c, asymp_ratio))

    result = ratio * opt
    if not math.isfinite(result):
        raise _invalid("submodular_greedy_bound overflowed float64")
    return _canon_zero(result)


class EditFamilyPrior:
    """Hedge / KL mirror-descent simplex prior over edit families.

    Maintains a strictly positive simplex distribution ``p_t`` updated via the exact KL
    mirror-descent Gibbs step ``p*_i = q_i * exp(-eta * loss_i) / Z`` (achieving exact
    optimality ``<loss, p> + (1/eta) D_KL(p || q) = -(1/eta) ln Z + (1/eta) D_KL(p || p*)``
    with ``D_KL(p || p*) >= 0``), and reports the Freund-Schapire Hedge regret ceiling
    ``ln(K) / eta + eta * T / 8`` (or ``max_i(-ln q_{0,i}) / eta + eta * T / 8`` for a
    non-uniform initial prior).

    Explicitly tagged ``origin = "fitted"`` for provenance transparency.
    """

    def __init__(
        self,
        families: Sequence[str] = DEFAULT_EDIT_FAMILIES,
        *,
        eta: float | None = None,
        initial_weights: Mapping[str, float] | Sequence[float] | None = None,
        horizon: int | None = None,
    ) -> None:
        if isinstance(families, str | bytes) or not isinstance(families, Sequence):
            raise _invalid(
                "families must be a sequence of unique non-empty str, "
                f"got {type(families).__name__}"
            )
        fam_list = [_nonempty_str(f, f"families[{i}]") for i, f in enumerate(families)]
        if not fam_list:
            raise _invalid("families must be non-empty")
        if len(set(fam_list)) != len(fam_list):
            raise _invalid("families must not contain duplicates")
        self._families: tuple[str, ...] = tuple(fam_list)
        k = len(self._families)

        if eta is not None:
            self._eta = _positive_float(eta, "eta")
        elif horizon is not None:
            t_hor = _int_value(horizon, "horizon", min_value=1)
            try:
                t_float = float(t_hor)
            except OverflowError as exc:
                raise _invalid(f"horizon overflows float64, got {t_hor!r}") from exc
            if not math.isfinite(t_float):
                raise _invalid(f"horizon overflows float64, got {t_hor!r}")
            if k > 1:
                eta_val = math.sqrt(8.0 * math.log(k) / t_float)
                if not (math.isfinite(eta_val) and eta_val > 0.0):
                    raise _invalid(f"horizon {t_hor!r} caused learning rate eta underflow")
                self._eta = eta_val
            else:
                self._eta = 1.0
        else:
            self._eta = 0.5

        if initial_weights is None:
            uniform = 1.0 / k
            if not (math.isfinite(uniform) and uniform > 0.0):
                raise _invalid("uniform initial_weights underflowed to 0.0")
            self._initial_weights: tuple[float, ...] = tuple(uniform for _ in range(k))
            self._uniform_initial = True
        else:
            raw_w: list[float]
            if isinstance(initial_weights, Mapping):
                if set(initial_weights.keys()) != set(self._families):
                    raise _invalid("initial_weights mapping keys must match families exactly")
                raw_w = [
                    _positive_float(initial_weights[f], f"initial_weights[{f!r}]")
                    for f in self._families
                ]
            elif isinstance(initial_weights, Sequence | np.ndarray) and not isinstance(
                initial_weights, str | bytes
            ):
                if isinstance(initial_weights, np.ndarray) and initial_weights.ndim != 1:
                    raise _invalid("initial_weights must be 1-D")
                raw_w = [
                    _positive_float(w, f"initial_weights[{i}]")
                    for i, w in enumerate(initial_weights)
                ]
                if len(raw_w) != k:
                    raise _invalid(
                        f"initial_weights length ({len(raw_w)}) must match families length ({k})"
                    )
            else:
                raise _invalid("initial_weights must be a mapping, sequence, or None")
            total_w = math.fsum(raw_w)
            if not (math.isfinite(total_w) and total_w > 0.0):
                raise _invalid("initial_weights sum must be finite and positive")
            norm_w = tuple(_canon_zero(w / total_w) for w in raw_w)
            if any(not (math.isfinite(w) and w > 0.0) for w in norm_w):
                raise _invalid(
                    "normalized initial_weights underflowed to 0.0; "
                    "all weights must remain strictly positive"
                )
            self._initial_weights = norm_w
            self._uniform_initial = False

        self._initial_log_weights: tuple[float, ...] = tuple(
            math.log(w) for w in self._initial_weights
        )
        self._weights: tuple[float, ...] = self._initial_weights
        self._log_weights: tuple[float, ...] = self._initial_log_weights
        self._rounds = 0
        self._cumulative_losses: dict[str, float] = dict.fromkeys(self._families, 0.0)
        self._cumulative_expected_loss = 0.0
        self._last_log_partition = 0.0

    @property
    def origin(self) -> Literal["fitted"]:
        return "fitted"

    @property
    def families(self) -> tuple[str, ...]:
        return self._families

    @property
    def eta(self) -> float:
        return self._eta

    @property
    def rounds(self) -> int:
        return self._rounds

    @property
    def weights(self) -> Mapping[str, float]:
        return MappingProxyType(dict(zip(self._families, self._weights, strict=True)))

    @property
    def last_log_partition(self) -> float:
        return self._last_log_partition

    def ranked(self) -> tuple[tuple[str, float], ...]:
        """Return ``(family, weight)`` pairs sorted descending by weight, then by name."""
        pairs = list(zip(self._families, self._weights, strict=True))
        pairs.sort(key=lambda item: (-item[1], item[0]))
        return tuple(pairs)

    def update(self, losses: Mapping[str, float] | Sequence[float]) -> Mapping[str, float]:
        """Apply one exact KL mirror-descent Gibbs step for losses in ``[0, 1]``."""
        k = len(self._families)
        loss_vec: list[float]
        if isinstance(losses, Mapping):
            if set(losses.keys()) != set(self._families):
                raise _invalid(
                    "losses mapping keys must match families exactly: "
                    f"expected {sorted(self._families)}"
                )
            loss_vec = [_closed_unit_float(losses[f], f"losses[{f!r}]") for f in self._families]
        elif isinstance(losses, Sequence | np.ndarray) and not isinstance(losses, str | bytes):
            if isinstance(losses, np.ndarray) and losses.ndim != 1:
                raise _invalid("losses must be 1-D")
            loss_vec = [_closed_unit_float(v, f"losses[{i}]") for i, v in enumerate(losses)]
            if len(loss_vec) != k:
                raise _invalid(f"losses length ({len(loss_vec)}) must match families length ({k})")
        else:
            raise _invalid(
                "losses must be a mapping or sequence of floats in [0, 1], "
                f"got {type(losses).__name__}"
            )

        # Expected loss under p_t before update
        expected_loss = _canon_zero(
            math.fsum(w * g for w, g in zip(self._weights, loss_vec, strict=True))
        )

        # Single-step log partition function ln Z_t = logsumexp(log q_i - eta * g_i)
        step_unnorm = [
            lw - self._eta * g for lw, g in zip(self._log_weights, loss_vec, strict=True)
        ]
        step_m = max(step_unnorm)
        if math.isfinite(step_m):
            step_log_z = step_m + math.log(math.fsum(math.exp(u - step_m) for u in step_unnorm))
        else:
            step_log_z = -sys.float_info.max

        # Compute log-weights from log(initial_weights) and centered cumulative losses
        # L_i - min(L) so huge eta never permanently poisons log-weights to -inf on reversal.
        new_cum = [
            _canon_zero(self._cumulative_losses[fam] + g)
            for fam, g in zip(self._families, loss_vec, strict=True)
        ]
        min_cum = min(new_cum)
        unnorm = [
            lw0 - self._eta * (cum_l - min_cum)
            for lw0, cum_l in zip(self._initial_log_weights, new_cum, strict=True)
        ]
        m = max(unnorm)
        sum_exp = math.fsum(math.exp(u - m) for u in unnorm)
        log_z_cum = m + math.log(sum_exp)
        new_log_w = tuple(u - log_z_cum for u in unnorm)
        raw_new_w = [math.exp(lw) for lw in new_log_w]
        norm = math.fsum(raw_new_w)
        new_w = tuple(_canon_zero(w / norm) for w in raw_new_w)

        self._log_weights = new_log_w
        self._weights = new_w
        self._last_log_partition = _canon_zero(step_log_z)
        self._rounds += 1
        self._cumulative_expected_loss = _canon_zero(self._cumulative_expected_loss + expected_loss)
        for fam, cum_l in zip(self._families, new_cum, strict=True):
            self._cumulative_losses[fam] = cum_l
        return self.weights

    def update_family(
        self,
        family: str,
        loss: float,
        *,
        unobserved_loss: float = 0.5,
    ) -> Mapping[str, float]:
        """Update the prior from a single observed edit family's loss in ``[0, 1]``."""
        fam = _nonempty_str(family, "family")
        if fam not in self._cumulative_losses:
            raise _invalid(f"unknown edit family {fam!r}; expected one of {self._families!r}")
        obs = _closed_unit_float(loss, "loss")
        unobs = _closed_unit_float(unobserved_loss, "unobserved_loss")
        vec = {f: (obs if f == fam else unobs) for f in self._families}
        return self.update(vec)

    def regret_ceiling(self, rounds: int | None = None) -> float:
        """Exact Freund-Schapire Hedge regret ceiling ``ln(K)/eta + eta*T/8``."""
        t_val = self._rounds if rounds is None else _int_value(rounds, "rounds", min_value=0)
        try:
            t_float = float(t_val)
        except OverflowError as exc:
            raise _invalid(f"rounds overflows float64, got {t_val!r}") from exc
        if not math.isfinite(t_float):
            raise _invalid(f"rounds overflows float64, got {t_val!r}")
        if self._uniform_initial:
            prior_term = math.log(len(self._families))
        else:
            prior_term = max(-lw for lw in self._initial_log_weights)
        bound = prior_term / self._eta + (self._eta / 8.0) * t_float
        if not math.isfinite(bound):
            raise _invalid("regret_ceiling overflowed float64")
        return _canon_zero(bound)

    def empirical_regret(self) -> float:
        """Observed cumulative regret against the best single family in hindsight."""
        if self._rounds == 0:
            return 0.0
        best_loss = min(self._cumulative_losses.values())
        return _canon_zero(self._cumulative_expected_loss - best_loss)

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation explicitly tagged ``origin='fitted'``."""
        return {
            "cumulative_losses": dict(self._cumulative_losses),
            "empirical_regret": self.empirical_regret(),
            "eta": self._eta,
            "families": list(self._families),
            "origin": self.origin,
            "ranked": [[f, w] for f, w in self.ranked()],
            "regret_ceiling": self.regret_ceiling(),
            "rounds": self._rounds,
            "weights": dict(zip(self._families, self._weights, strict=True)),
        }


# -------------------------------------------------------- Stochastic UCB1 / UCT edit-family prior


@dataclass(frozen=True)
class UCB1RegretReport:
    """Exact UCB1 pseudo-regret decomposition and suboptimal-arm pull ceilings."""

    rounds: int
    exploration_c: float
    optimal_mean: float
    optimal_families: tuple[str, ...]
    gaps: Mapping[str, float]
    counts: Mapping[str, int]
    per_arm_regret: Mapping[str, float]
    total_pseudo_regret: float
    suboptimal_pull_ceilings: Mapping[str, float]
    regret_upper_bound: float
    asymptotic_bound_valid: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "asymptotic_bound_valid": self.asymptotic_bound_valid,
            "counts": dict(self.counts),
            "exploration_c": self.exploration_c,
            "gaps": dict(self.gaps),
            "optimal_families": list(self.optimal_families),
            "optimal_mean": self.optimal_mean,
            "per_arm_regret": dict(self.per_arm_regret),
            "regret_upper_bound": self.regret_upper_bound,
            "rounds": self.rounds,
            "suboptimal_pull_ceilings": dict(self.suboptimal_pull_ceilings),
            "total_pseudo_regret": self.total_pseudo_regret,
        }


class UCB1EditPrior:
    """Stochastic UCB1 / UCT edit-family selector complementing :class:`EditFamilyPrior`.

    Implements exact upper-confidence-bound arm selection

    .. math::

        \\mathrm{UCB}_i(t) = \\hat{\\mu}_i + c \\sqrt{\\frac{\\ln t}{n_i}}

    (with ``+inf`` for unpulled arms ``n_i = 0``), exact pseudo-regret decomposition
    ``sum_i n_i (mu* - mu_i)``, and the suboptimal-arm pull ceiling
    ``4 c^2 ln(t) / Delta^2``. Explicitly tagged ``origin = "fitted"``.
    """

    def __init__(
        self,
        families: Sequence[str] = DEFAULT_EDIT_FAMILIES,
        *,
        c: float = math.sqrt(2.0),
    ) -> None:
        if isinstance(families, str | bytes) or not isinstance(families, Sequence):
            raise _invalid(
                "families must be a sequence of unique non-empty str, "
                f"got {type(families).__name__}"
            )
        fam_list = [_nonempty_str(f, f"families[{i}]") for i, f in enumerate(families)]
        if not fam_list:
            raise _invalid("families must be non-empty")
        if len(set(fam_list)) != len(fam_list):
            raise _invalid("families must not contain duplicates")

        self._families: tuple[str, ...] = tuple(fam_list)
        self._c = _positive_float(c, "c")
        self._rounds = 0
        self._counts: dict[str, int] = dict.fromkeys(self._families, 0)
        self._rewards: dict[str, list[float]] = {f: [] for f in self._families}

    @property
    def origin(self) -> Literal["fitted"]:
        return "fitted"

    @property
    def families(self) -> tuple[str, ...]:
        return self._families

    @property
    def c(self) -> float:
        return self._c

    @property
    def rounds(self) -> int:
        return self._rounds

    @property
    def counts(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._counts))

    @property
    def mean_rewards(self) -> Mapping[str, float | None]:
        out: dict[str, float | None] = {}
        for f in self._families:
            n = self._counts[f]
            out[f] = None if n == 0 else _canon_zero(math.fsum(self._rewards[f]) / float(n))
        return MappingProxyType(out)

    def ucb_scores(self) -> Mapping[str, float]:
        """Exact ``UCB_i(t) = mu_hat_i + c * sqrt(ln(t) / n_i)`` (``inf`` if ``n_i == 0``)."""
        t = self._rounds
        log_t = math.log(float(t)) if t > 1 else 0.0
        scores: dict[str, float] = {}
        for f in self._families:
            n = self._counts[f]
            if n == 0:
                scores[f] = math.inf
            else:
                mu_hat = math.fsum(self._rewards[f]) / float(n)
                bonus = self._c * math.sqrt(log_t / float(n)) if log_t > 0.0 else 0.0
                val = mu_hat + bonus
                if not math.isfinite(val):
                    raise _invalid(f"UCB score overflowed float64 for family {f!r}")
                scores[f] = _canon_zero(val)
        return MappingProxyType(scores)

    @property
    def weights(self) -> Mapping[str, float]:
        """Finite simplex priority weights aligned with :meth:`ucb_scores` (safe for briefs)."""
        unpulled = [f for f in self._families if self._counts[f] == 0]
        if unpulled:
            w_u = 1.0 / float(len(unpulled))
            return MappingProxyType(
                {f: (w_u if self._counts[f] == 0 else 0.0) for f in self._families}
            )
        scores = self.ucb_scores()
        total = math.fsum(scores[f] for f in self._families)
        if total > 0.0 and math.isfinite(total):
            return MappingProxyType({f: _canon_zero(scores[f] / total) for f in self._families})
        uniform = 1.0 / float(len(self._families))
        return MappingProxyType(dict.fromkeys(self._families, uniform))

    def select(self) -> str:
        """Select the edit family maximizing ``UCB_i(t)`` (deterministic family-order tie-break)."""
        scores = self.ucb_scores()
        best_fam = self._families[0]
        best_score = scores[best_fam]
        for f in self._families[1:]:
            sc = scores[f]
            if sc > best_score:
                best_fam = f
                best_score = sc
        return best_fam

    def ranked(self) -> tuple[tuple[str, float], ...]:
        """Return ``(family, finite_weight)`` pairs ordered by descending UCB priority."""
        scores = self.ucb_scores()
        w = self.weights
        indexed = list(enumerate(self._families))
        indexed.sort(key=lambda item: (-scores[item[1]], item[0]))
        return tuple((fam, w[fam]) for _, fam in indexed)

    def update(self, family: str, reward: float) -> float:
        """Record one observed reward in ``[0, 1]`` for ``family`` and return its empirical mean."""
        fam = _nonempty_str(family, "family")
        if fam not in self._counts:
            raise _invalid(f"unknown edit family {fam!r}; expected one of {self._families!r}")
        rew = _closed_unit_float(reward, "reward")
        self._rewards[fam].append(rew)
        self._counts[fam] += 1
        self._rounds += 1
        return _canon_zero(math.fsum(self._rewards[fam]) / float(self._counts[fam]))

    def update_family(
        self,
        family: str,
        loss: float,
        *,
        unobserved_loss: float = 0.5,
    ) -> Mapping[str, float]:
        """Update ``family`` from bounded ``loss in [0, 1]`` via ``reward = 1 - loss``."""
        obs_loss = _closed_unit_float(loss, "loss")
        _closed_unit_float(unobserved_loss, "unobserved_loss")
        self.update(family, _canon_zero(1.0 - obs_loss))
        return self.weights

    def suboptimal_pull_ceiling(self, gap_delta: float, *, rounds: int | None = None) -> float:
        """Exact UCB1 suboptimal-arm pull ceiling ``4 * c^2 * ln(t) / Delta^2``."""
        delta = _positive_float(gap_delta, "gap_delta")
        t_val = self._rounds if rounds is None else _int_value(rounds, "rounds", min_value=0)
        if t_val <= 1:
            return 0.0
        try:
            log_t = math.log(float(t_val))
        except OverflowError as exc:
            raise _invalid(f"rounds overflows float64, got {t_val!r}") from exc
        denom = delta * delta
        if denom == 0.0:
            raise _invalid("suboptimal_pull_ceiling overflowed float64 (gap_delta too small)")
        ceiling = (4.0 * self._c * self._c * log_t) / denom
        if not math.isfinite(ceiling):
            raise _invalid("suboptimal_pull_ceiling overflowed float64")
        return _canon_zero(ceiling)

    def _hoeffding_tail(self, rounds: int, t_float: float) -> float:
        """Exact Hoeffding union-bound tail for UCB1 over horizon ``rounds`` (capped at ``T``).

        Uses Auer et al.'s exact analytical ``1 + pi^2 / 3`` bound whenever ``c >= sqrt(2)``;
        for ``0 < c < sqrt(2)`` computes the exact finite-horizon Hoeffding union-bound sum
        ``1 + 2 * sum_{t=1}^T (t - 1)^2 * t^(-2 c^2)`` (with an exact integral tail upper
        bound for very large ``T``), stopping once the tail reaches ``T``.
        """
        if rounds <= 0:
            return 0.0
        if self._c >= math.sqrt(2.0):
            return 1.0 + (math.pi * math.pi) / 3.0

        exp_neg = 2.0 * self._c * self._c
        direct_cap = min(rounds, 10_000)
        acc = 1.0
        for t in range(2, direct_cap + 1):
            term = 2.0 * float((t - 1) * (t - 1)) * (float(t) ** (-exp_neg))
            if not math.isfinite(term):
                return t_float
            acc += term
            if acc >= t_float:
                return t_float

        if rounds > direct_cap:
            # Exact integral upper bound on 2 * sum_{t=M+1}^T (t-1)^2 * t^(-2c^2)
            # <= 2 * sum_{t=M+1}^T t^(2 - 2c^2)
            q = 2.0 - exp_neg
            p = q + 1.0
            m_f = float(direct_cap)
            if q >= 0.0:
                if p * math.log(t_float + 1.0) > 700.0:
                    return t_float
                try:
                    rem = 2.0 * (((t_float + 1.0) ** p) - ((m_f + 1.0) ** p)) / p
                except OverflowError:
                    return t_float
            elif p == 0.0:
                rem = 2.0 * math.log(t_float / m_f)
            else:
                log_ratio = math.log(t_float / m_f)
                if p * log_ratio > 700.0 or p * math.log(m_f) > 700.0:
                    return t_float
                try:
                    rem = 2.0 * (m_f**p) * (math.expm1(p * log_ratio) / p)
                except OverflowError:
                    return t_float
            if not math.isfinite(rem):
                return t_float
            acc = min(t_float, acc + max(0.0, rem))
        return acc

    def _parse_true_means(
        self, true_means: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float]:
        k = len(self._families)
        if isinstance(true_means, Mapping):
            if set(true_means.keys()) != set(self._families):
                raise _invalid(
                    "true_means mapping keys must match families exactly: "
                    f"expected {sorted(self._families)}"
                )
            return {
                f: _closed_unit_float(true_means[f], f"true_means[{f!r}]") for f in self._families
            }
        if isinstance(true_means, Sequence | np.ndarray) and not isinstance(
            true_means, str | bytes
        ):
            if isinstance(true_means, np.ndarray) and true_means.ndim != 1:
                raise _invalid("true_means must be 1-D")
            vals = [_closed_unit_float(v, f"true_means[{i}]") for i, v in enumerate(true_means)]
            if len(vals) != k:
                raise _invalid(f"true_means length ({len(vals)}) must match families length ({k})")
            return dict(zip(self._families, vals, strict=True))
        raise _invalid(
            "true_means must be a mapping or sequence of floats in [0, 1], "
            f"got {type(true_means).__name__}"
        )

    def pseudo_regret(self, true_means: Mapping[str, float] | Sequence[float]) -> float:
        """Exact pseudo-regret decomposition ``sum_i n_i * (mu* - mu_i)``."""
        means = self._parse_true_means(true_means)
        mu_star = max(means.values())
        return _canon_zero(
            math.fsum(float(self._counts[f]) * (mu_star - means[f]) for f in self._families)
        )

    def regret_decomposition(
        self,
        true_means: Mapping[str, float] | Sequence[float],
        *,
        rounds: int | None = None,
    ) -> UCB1RegretReport:
        """Compute full Theorem 1--2 pseudo-regret decomposition and pull ceilings."""
        means = self._parse_true_means(true_means)
        t_val = self._rounds if rounds is None else _int_value(rounds, "rounds", min_value=0)
        mu_star = max(means.values())
        optimal_fams = tuple(f for f in self._families if means[f] == mu_star)
        gaps = {f: _canon_zero(mu_star - means[f]) for f in self._families}
        per_arm = {f: _canon_zero(float(self._counts[f]) * gaps[f]) for f in self._families}
        total_regret = _canon_zero(math.fsum(per_arm.values()))
        asymptotic_valid = self._c >= math.sqrt(2.0)

        pull_ceilings: dict[str, float] = {}
        bound_terms: list[float] = []
        if t_val == 0:
            for f in self._families:
                if gaps[f] > 0.0:
                    pull_ceilings[f] = 0.0
            regret_ub = 0.0
        else:
            try:
                t_float = float(t_val)
            except OverflowError as exc:
                raise _invalid(f"rounds overflows float64, got {t_val!r}") from exc
            if not math.isfinite(t_float):
                raise _invalid(f"rounds overflows float64, got {t_val!r}")
            tail = self._hoeffding_tail(t_val, t_float)
            for f in self._families:
                delta = gaps[f]
                if delta > 0.0:
                    ceil_i = self.suboptimal_pull_ceiling(delta, rounds=t_val)
                    pull_ceilings[f] = ceil_i
                    pull_bound = min(t_float, ceil_i + tail)
                    term = delta * pull_bound
                    if not math.isfinite(term):
                        raise _invalid("regret_upper_bound overflowed float64")
                    bound_terms.append(term)
            regret_ub = _canon_zero(math.fsum(bound_terms))
            if not math.isfinite(regret_ub):
                raise _invalid("regret_upper_bound overflowed float64")

        return UCB1RegretReport(
            rounds=t_val,
            exploration_c=self._c,
            optimal_mean=mu_star,
            optimal_families=optimal_fams,
            gaps=MappingProxyType(gaps),
            counts=MappingProxyType(dict(self._counts)),
            per_arm_regret=MappingProxyType(per_arm),
            total_pseudo_regret=total_regret,
            suboptimal_pull_ceilings=MappingProxyType(pull_ceilings),
            regret_upper_bound=regret_ub,
            asymptotic_bound_valid=asymptotic_valid,
        )

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation explicitly tagged ``origin='fitted'``.

        Unpulled arm entries (``n_i == 0``, whose Python :meth:`ucb_scores` value is ``+inf``)
        are serialized as ``None`` under ``"ucb_scores"`` (matching ``"mean_rewards"``) so
        strict RFC-8259 JSON serialization (``allow_nan=False``) always succeeds.
        """
        raw_scores = self.ucb_scores()
        json_scores: dict[str, float | None] = {
            f: (None if not math.isfinite(raw_scores[f]) else raw_scores[f]) for f in self._families
        }
        return {
            "c": self._c,
            "counts": dict(self._counts),
            "families": list(self._families),
            "mean_rewards": dict(self.mean_rewards),
            "origin": self.origin,
            "ranked": [[f, w] for f, w in self.ranked()],
            "rounds": self._rounds,
            "ucb_scores": json_scores,
            "weights": dict(self.weights),
        }


# --------------------------------------------------------------------------- Records & Summary


def _gate_feedback_to_json(fb: GateFeedback | None) -> dict[str, Any] | None:
    if fb is None:
        return None
    return {
        "bucket": fb.bucket,
        "decision": fb.decision,
        "threshold": fb.threshold,
    }


@dataclass(frozen=True)
class EpochRecord:
    """Immutable audit record of one authoring epoch (never holds raw gate scores)."""

    epoch: int
    action: EpochAction
    edit_family: str | None
    practice_metric: float | None
    gate_decision: GateFeedback | None
    e_value: float | None
    online_rejected: bool | None
    control_verdict: ControlVerdict | None
    committed: bool
    branch_name: str | None
    forward_passes_used: int
    dof_count: int | float
    pathway: Pathway
    notes: str = ""
    constraint_e_value: float | None = None
    pareto_commit_mode: ParetoCommitMode | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "epoch", _int_value(self.epoch, "epoch", min_value=0))
        if self.action not in (
            "edit",
            "explore_branch",
            "promote_branch",
            "rollback_branch",
            "acquire",
            "stop",
        ):
            raise _invalid(f"invalid EpochRecord.action {self.action!r}")
        if self.edit_family is not None:
            _nonempty_str(self.edit_family, "edit_family")
        if self.practice_metric is not None:
            object.__setattr__(
                self, "practice_metric", _finite_float(self.practice_metric, "practice_metric")
            )
        if self.gate_decision is not None and not isinstance(self.gate_decision, GateFeedback):
            raise _invalid(
                "gate_decision must be a GateFeedback or None, "
                f"got {type(self.gate_decision).__name__}"
            )
        if self.e_value is not None:
            object.__setattr__(self, "e_value", _nonneg_float(self.e_value, "e_value"))
        if self.online_rejected is not None:
            _bool_value(self.online_rejected, "online_rejected")
        if self.control_verdict is not None and self.control_verdict not in (
            "beat_controls",
            "no_fix_found",
            "not_significant",
            "inconclusive",
        ):
            raise _invalid(f"invalid control_verdict {self.control_verdict!r}")
        _bool_value(self.committed, "committed")
        if self.branch_name is not None:
            _nonempty_str(self.branch_name, "branch_name")
        object.__setattr__(
            self,
            "forward_passes_used",
            _int_value(self.forward_passes_used, "forward_passes_used", min_value=0),
        )
        if isinstance(self.dof_count, bool) or not isinstance(self.dof_count, int | float):
            raise _invalid(f"dof_count must be int or float, got {type(self.dof_count).__name__}")
        if isinstance(self.dof_count, float):
            object.__setattr__(self, "dof_count", _nonneg_float(self.dof_count, "dof_count"))
        elif self.dof_count < 0:
            raise _invalid(f"dof_count must be >= 0, got {self.dof_count}")
        if self.pathway not in ("no-training-observed", "write-then-polish"):
            raise _invalid(f"invalid pathway {self.pathway!r}")
        if not isinstance(self.notes, str):
            raise _invalid(f"notes must be a str, got {type(self.notes).__name__}")
        if self.constraint_e_value is not None:
            object.__setattr__(
                self,
                "constraint_e_value",
                _nonneg_float(self.constraint_e_value, "constraint_e_value"),
            )
        if self.pareto_commit_mode is not None and self.pareto_commit_mode not in (
            "primary",
            "constraint_pareto",
            "both",
        ):
            raise _invalid(f"invalid pareto_commit_mode {self.pareto_commit_mode!r}")

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict (strictly coarse gate feedback; zero raw gate scores)."""
        out: dict[str, Any] = {
            "action": self.action,
            "branch_name": self.branch_name,
            "committed": self.committed,
            "control_verdict": self.control_verdict,
            "dof_count": self.dof_count,
            "e_value": self.e_value,
            "edit_family": self.edit_family,
            "epoch": self.epoch,
            "forward_passes_used": self.forward_passes_used,
            "gate_decision": _gate_feedback_to_json(self.gate_decision),
            "notes": self.notes,
            "online_rejected": self.online_rejected,
            "pathway": self.pathway,
            "practice_metric": self.practice_metric,
        }
        if self.constraint_e_value is not None:
            out["constraint_e_value"] = self.constraint_e_value
        if self.pareto_commit_mode is not None:
            out["pareto_commit_mode"] = self.pareto_commit_mode
        return out


@dataclass(frozen=True)
class ActionRecommendation:
    """VoI-priced next-action recommendation for an authoring loop."""

    action: NextAction
    reason: str
    voi: VoIStoppingResult | None
    remaining_epochs: int
    remaining_forward_passes: int
    remaining_edits: int | None
    remaining_wall_seconds: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "remaining_edits": self.remaining_edits,
            "remaining_epochs": self.remaining_epochs,
            "remaining_forward_passes": self.remaining_forward_passes,
            "remaining_wall_seconds": self.remaining_wall_seconds,
            "voi": None if self.voi is None else self.voi.to_json(),
        }


@dataclass(frozen=True)
class RunSummary:
    """Honest, canonical-JSON summary of an authoring run (zero raw gate leakage)."""

    epochs: tuple[EpochRecord, ...]
    practice_curve: tuple[float, ...]
    gate_decisions: tuple[GateFeedback, ...]
    e_value_curve: tuple[float, ...]
    dof_curve: tuple[int | float, ...]
    n_committed: int
    n_rejected: int
    n_exploratory_promoted: int
    pathway: Pathway
    search_closed: bool
    total_forward_passes: int
    stop_reason: str | None
    holdout_decision: HoldoutDecision | None = None

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "dof_curve": list(self.dof_curve),
            "e_value_curve": list(self.e_value_curve),
            "epochs": [e.to_json() for e in self.epochs],
            "gate_decisions": [_gate_feedback_to_json(g) for g in self.gate_decisions],
            "holdout_decision": (
                None if self.holdout_decision is None else self.holdout_decision.to_json()
            ),
            "n_committed": self.n_committed,
            "n_exploratory_promoted": self.n_exploratory_promoted,
            "n_rejected": self.n_rejected,
            "pathway": self.pathway,
            "practice_curve": list(self.practice_curve),
            "search_closed": self.search_closed,
            "stop_reason": self.stop_reason,
            "total_forward_passes": self.total_forward_passes,
        }


@dataclass
class _ExploratoryBranchState:
    name: str
    base_oid: str | None
    prev_branch: str | None
    families: list[str] = field(default_factory=list)
    staged_dof: list[tuple[str, float]] = field(default_factory=list)
    n_steps: int = 0


# --------------------------------------------------------------------------- AuthoringRun


class AuthoringRun:
    """Epoch-like authoring runner enforcing isolated tiers, online e-FDR, matched controls,
    exploratory multi-edit branches, DoF accounting, and VoI-priced stopping."""

    def __init__(
        self,
        limits: RunLimits,
        *,
        gate_threshold: float | None = None,
        gate_inconclusive_band: float = 0.0,
        gate_bucket_edges: Sequence[float] | None = None,
        edit_families: Sequence[str] = DEFAULT_EDIT_FAMILIES,
        prior: EditFamilyPrior | UCB1EditPrior | None = None,
        dof_ledger: DoFLedger | None = None,
        holdout_guard: HoldoutGuard | None = None,
        store: Store | None = None,
        store_author: str = "arah-run",
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(limits, RunLimits):
            raise _invalid(f"limits must be a RunLimits, got {type(limits).__name__}")
        self._limits = limits
        self._gate_threshold: float | None = (
            None if gate_threshold is None else _finite_float(gate_threshold, "gate_threshold")
        )
        self._gate_inconclusive_band = _nonneg_float(
            gate_inconclusive_band, "gate_inconclusive_band"
        )
        self._gate_bucket_edges: tuple[float, ...] | None = None
        if gate_bucket_edges is not None:
            edges = _float_sequence(gate_bucket_edges, "gate_bucket_edges")
            if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
                raise _invalid("gate_bucket_edges must be strictly increasing finite floats")
            self._gate_bucket_edges = tuple(edges)

        self._prior: EditFamilyPrior | UCB1EditPrior
        if prior is not None:
            if not isinstance(prior, EditFamilyPrior | UCB1EditPrior):
                raise _invalid(
                    f"prior must be an EditFamilyPrior or UCB1EditPrior, got {type(prior).__name__}"
                )
            self._prior = prior
        else:
            self._prior = EditFamilyPrior(edit_families, horizon=limits.max_epochs)

        if dof_ledger is not None:
            if not isinstance(dof_ledger, DoFLedger):
                raise _invalid(f"dof_ledger must be a DoFLedger, got {type(dof_ledger).__name__}")
            self._dof_ledger = dof_ledger
        else:
            self._dof_ledger = DoFLedger()

        if holdout_guard is not None and not isinstance(holdout_guard, HoldoutGuard):
            raise _invalid(
                f"holdout_guard must be a HoldoutGuard or None, got {type(holdout_guard).__name__}"
            )
        self._holdout_guard = holdout_guard
        self._store = _validate_store(store)
        self._store_author = _nonempty_str(store_author, "store_author")

        if clock is not None and not callable(clock):
            raise _invalid("clock must be callable or None")
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._start_time = _finite_float(self._clock(), "clock()")

        self._controller = OnlineEController(alpha=limits.alpha, method="e-gai")
        self._epochs: list[EpochRecord] = []
        self._sealed_gate_diagnostics: list[dict[str, Any]] = []
        self._search_closed = False
        self._stop_reason: str | None = None
        self._total_forward_passes = 0
        self._n_edits = 0
        self._n_committed = 0
        self._n_rejected = 0
        self._n_exploratory_promoted = 0
        self._active_branch: _ExploratoryBranchState | None = None
        self._holdout_decision: HoldoutDecision | None = None
        self._consecutive_inconclusive = 0
        self._latest_practice_metric: float | None = None
        self._best_practice_metric: float | None = None

    # ------------------------------------------------------------------ Properties

    @property
    def limits(self) -> RunLimits:
        return self._limits

    @property
    def prior(self) -> EditFamilyPrior | UCB1EditPrior:
        return self._prior

    @property
    def controller(self) -> OnlineEController:
        return self._controller

    @property
    def dof_ledger(self) -> DoFLedger:
        return self._dof_ledger

    @property
    def search_closed(self) -> bool:
        return self._search_closed

    @property
    def active_branch(self) -> str | None:
        return None if self._active_branch is None else self._active_branch.name

    @property
    def epochs(self) -> tuple[EpochRecord, ...]:
        return tuple(self._epochs)

    @property
    def remaining_epochs(self) -> int:
        return max(0, self._limits.max_epochs - len(self._epochs))

    @property
    def remaining_forward_passes(self) -> int:
        return max(0, self._limits.max_forward_passes - self._total_forward_passes)

    @property
    def remaining_edits(self) -> int | None:
        if self._limits.max_edits is None:
            return None
        return max(0, self._limits.max_edits - self._n_edits)

    @property
    def remaining_wall_seconds(self) -> float | None:
        if self._limits.max_wall_seconds is None:
            return None
        elapsed = max(0.0, _finite_float(self._clock(), "clock()") - self._start_time)
        return _canon_zero(max(0.0, self._limits.max_wall_seconds - elapsed))

    @property
    def remaining_alpha_wealth(self) -> float:
        return self._controller.wealth

    # ------------------------------------------------------------------ Internal guards

    def _require_open(self) -> None:
        if self._search_closed:
            raise _invalid(
                "authoring search is already closed; no further epochs or edits are allowed",
                code="run.closed",
            )

    def _check_budgets(self, *, forward_passes: int = 0, consumes_edit: bool = False) -> None:
        fp = _int_value(forward_passes, "forward_passes", min_value=0)
        if len(self._epochs) >= self._limits.max_epochs:
            raise _invalid(
                f"max_epochs ({self._limits.max_epochs}) exhausted",
                code="run.budget",
            )
        if self._total_forward_passes + fp > self._limits.max_forward_passes:
            raise _invalid(
                f"forward_passes ({self._total_forward_passes} + {fp}) exceeds "
                f"max_forward_passes ({self._limits.max_forward_passes})",
                code="run.budget",
            )
        if (
            consumes_edit
            and self._limits.max_edits is not None
            and self._n_edits >= self._limits.max_edits
        ):
            raise _invalid(
                f"max_edits ({self._limits.max_edits}) exhausted",
                code="run.budget",
            )
        rem_wall = self.remaining_wall_seconds
        if rem_wall is not None and rem_wall <= 0.0:
            raise _invalid(
                f"max_wall_seconds ({self._limits.max_wall_seconds}) exhausted",
                code="run.budget",
            )

    def _update_practice_tracker(self, metric: float) -> None:
        self._latest_practice_metric = metric
        if self._best_practice_metric is None:
            self._best_practice_metric = metric
        elif self._limits.higher_is_better:
            self._best_practice_metric = max(self._best_practice_metric, metric)
        else:
            self._best_practice_metric = min(self._best_practice_metric, metric)

    def _target_reached(self) -> bool:
        target = self._limits.target_metric
        best = self._best_practice_metric
        if target is None or best is None:
            return False
        return best >= target if self._limits.higher_is_better else best <= target

    def _evaluate_gate(
        self,
        *,
        epoch_index: int,
        baseline_gate_scores: Sequence[float],
        edit_gate_scores: Sequence[float],
        matched_control_scores: (
            Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | Sequence[float]
        ),
        inference_only_scores: Sequence[float] | None,
        mechanical_edit_scores: Sequence[float] | None,
        noise_sigma: float | None,
        low: float,
        high: float,
        method: Literal["grapa", "empirical_bernstein"],
        require_beat_inference_only: bool,
        constraint_baseline_scores: Sequence[float] | None = None,
        constraint_edit_scores: Sequence[float] | None = None,
        primary_non_inferiority_tol: float = 0.0,
        constraint_higher_is_better: bool = True,
        constraint_low: float | None = None,
        constraint_high: float | None = None,
        constraint_non_inferiority_tol: float = 0.0,
    ) -> tuple[
        GateFeedback,
        float,
        bool,
        ControlVerdict,
        bool,
        float | None,
        ParetoCommitMode | None,
    ]:
        p_tol = _nonneg_float(primary_non_inferiority_tol, "primary_non_inferiority_tol")
        c_tol = _nonneg_float(constraint_non_inferiority_tol, "constraint_non_inferiority_tol")
        c_hib = _bool_value(constraint_higher_is_better, "constraint_higher_is_better")
        if (constraint_baseline_scores is None) != (constraint_edit_scores is None):
            raise _invalid(
                "constraint_baseline_scores and constraint_edit_scores must either both be "
                "provided or both be None",
                code="run.gate",
            )
        has_constraints = (
            constraint_baseline_scores is not None and constraint_edit_scores is not None
        )
        c_deltas: list[float] | None = None
        c_lo_val = (
            low if constraint_low is None else _finite_float(constraint_low, "constraint_low")
        )
        c_hi_val = (
            high if constraint_high is None else _finite_float(constraint_high, "constraint_high")
        )
        if has_constraints:
            c_base_seq = _float_sequence(constraint_baseline_scores, "constraint_baseline_scores")
            c_edit_seq = _float_sequence(constraint_edit_scores, "constraint_edit_scores")
            if len(c_base_seq) != len(c_edit_seq):
                raise _invalid(
                    f"constraint_baseline_scores length ({len(c_base_seq)}) must equal "
                    f"constraint_edit_scores length ({len(c_edit_seq)})",
                    code="run.gate",
                )
            if c_hib:
                c_deltas = [_canon_zero(e - b) for b, e in zip(c_base_seq, c_edit_seq, strict=True)]
            else:
                c_deltas = [_canon_zero(b - e) for b, e in zip(c_base_seq, c_edit_seq, strict=True)]

        edit_seq = _float_sequence(edit_gate_scores, "edit_gate_scores")
        raw_gate_mean = _exact_mean(edit_seq)

        if self._limits.higher_is_better:
            ctrl_base = baseline_gate_scores
            ctrl_edit: Sequence[float] = edit_seq
            ctrl_matched: Any = matched_control_scores
            ctrl_inf = inference_only_scores
            ctrl_mech = mechanical_edit_scores
        else:
            ctrl_base = _negate_scores(baseline_gate_scores)
            ctrl_edit = [_canon_zero(-x) for x in edit_seq]
            ctrl_matched = _negate_scores(matched_control_scores)
            ctrl_inf = (
                None if inference_only_scores is None else _negate_scores(inference_only_scores)
            )
            ctrl_mech = (
                None if mechanical_edit_scores is None else _negate_scores(mechanical_edit_scores)
            )

        try:
            ctrl_res = evaluate_edit_against_controls(
                ctrl_base,
                ctrl_edit,
                ctrl_matched,
                inference_only_scores=ctrl_inf,
                mechanical_edit_scores=ctrl_mech,
                alpha=self._limits.alpha,
                low=low,
                high=high,
                noise_sigma=noise_sigma,
                method=method,
                require_beat_inference_only=require_beat_inference_only,
            )
        except EvalError as exc:
            raise _invalid(f"gate control evaluation failed: {exc}", code="run.gate") from exc

        try:
            if self._gate_threshold is None:
                gate_fb = gate_feedback(
                    ctrl_res.mean_gain_over_baseline,
                    0.0,
                    higher_is_better=True,
                    inconclusive_band=self._gate_inconclusive_band,
                    bucket_edges=self._gate_bucket_edges,
                )
            else:
                gate_fb = gate_feedback(
                    raw_gate_mean,
                    self._gate_threshold,
                    higher_is_better=self._limits.higher_is_better,
                    inconclusive_band=self._gate_inconclusive_band,
                    bucket_edges=self._gate_bucket_edges,
                )
        except HoldoutError as exc:
            raise _invalid(f"coarse gate feedback failed: {exc}", code="run.gate") from exc

        # Conservative composite e-value across baseline + all matched controls (+ inference-only)
        # Under composite null H_0 = H_{0,base} U union_c H_{0,c}, min(E_j) is a valid e-value.
        e_candidates = [
            _finite_e_cap(ctrl_res.baseline_eprocess.max_e_value),
            *(_finite_e_cap(ep.max_e_value) for ep in ctrl_res.control_eprocesses.values()),
        ]
        if ctrl_res.inference_only_eprocess is not None and require_beat_inference_only:
            e_candidates.append(_finite_e_cap(ctrl_res.inference_only_eprocess.max_e_value))
        primary_e = min(e_candidates)

        constraint_e_val: float | None = None
        pareto_mode: ParetoCommitMode | None = None
        constraint_diag: dict[str, Any] | None = None

        if not has_constraints:
            composite_e = primary_e
            try:
                online_step = self._controller.step(composite_e)
            except EvalError as exc:
                raise _invalid(f"online e-controller step failed: {exc}", code="run.gate") from exc
            passed = (
                ctrl_res.verdict == "beat_controls"
                and online_step.rejected
                and gate_fb.decision == "pass"
            )
        else:
            assert c_deltas is not None
            runner = grapa_eprocess if method == "grapa" else paired_eb_eprocess

            def _run_regress_ep(
                deltas: Sequence[float],
                tol: float,
                lo_b: float,
                hi_b: float,
            ) -> tuple[float, bool]:
                span = hi_b - lo_b
                if tol < -lo_b and span > 0.0 and ((tol + hi_b) / span) < 1.0:
                    ep = runner(
                        [_canon_zero(-d) for d in deltas],
                        alpha=self._limits.alpha,
                        mu0=tol,
                        low=-hi_b,
                        high=-lo_b,
                    )
                    return _finite_e_cap(ep.max_e_value), ep.rejected
                return 1.0, False

            def _run_ni_ep(
                deltas: Sequence[float],
                tol: float,
                lo_b: float,
                hi_b: float,
            ) -> tuple[float, bool]:
                span = hi_b - lo_b
                if tol > -lo_b:
                    return sys.float_info.max, True
                if tol == -lo_b:
                    if any(d > lo_b for d in deltas):
                        return sys.float_info.max, True
                    return 1.0, False
                m0 = (-tol - lo_b) / span
                if m0 <= 0.0 or not (m0 < 1.0):
                    return 1.0, False
                if method == "grapa" and not math.isfinite(0.75 / m0):
                    return 1.0, False
                ep = runner(
                    deltas,
                    alpha=self._limits.alpha,
                    mu0=-tol,
                    low=lo_b,
                    high=hi_b,
                )
                return _finite_e_cap(ep.max_e_value), ep.rejected

            ctrl_base_seq = _float_sequence(ctrl_base, "baseline_gate_scores")
            p_deltas = [_canon_zero(e - b) for b, e in zip(ctrl_base_seq, ctrl_edit, strict=True)]
            norm_matched = _normalize_matched_controls(ctrl_matched)
            matched_deltas_map = {
                name: [_canon_zero(e - c) for e, c in zip(ctrl_edit, seq, strict=True)]
                for name, seq in norm_matched.items()
            }
            inf_deltas: list[float] | None = None
            if ctrl_inf is not None:
                ctrl_inf_seq = _float_sequence(ctrl_inf, "inference_only_scores")
                inf_deltas = [
                    _canon_zero(e - inf) for e, inf in zip(ctrl_edit, ctrl_inf_seq, strict=True)
                ]

            try:
                constraint_improve_ep = runner(
                    c_deltas,
                    alpha=self._limits.alpha,
                    mu0=0.0,
                    low=c_lo_val,
                    high=c_hi_val,
                )
                constraint_regress_e_val, constraint_regress_rejected = _run_regress_ep(
                    c_deltas, c_tol, c_lo_val, c_hi_val
                )
                primary_regress_e_val, primary_regress_rejected = _run_regress_ep(
                    p_deltas, p_tol, low, high
                )

                constraint_ni_e: float | None = None
                constraint_ni_rejected: bool | None = None
                if c_tol > 0.0:
                    constraint_ni_e, constraint_ni_rejected = _run_ni_ep(
                        c_deltas, c_tol, c_lo_val, c_hi_val
                    )

                primary_ni_e: float | None = None
                primary_ni_rejected: bool | None = None
                if p_tol > 0.0:
                    ni_base_e, ni_base_rej = _run_ni_ep(p_deltas, p_tol, low, high)
                    p_ni_es = [ni_base_e]
                    p_ni_all_rej = ni_base_rej
                    for m_deltas in matched_deltas_map.values():
                        ni_m_e, ni_m_rej = _run_ni_ep(m_deltas, p_tol, low, high)
                        p_ni_es.append(ni_m_e)
                        p_ni_all_rej = p_ni_all_rej and ni_m_rej
                    if inf_deltas is not None:
                        ni_inf_e, ni_inf_rej = _run_ni_ep(inf_deltas, p_tol, low, high)
                        p_ni_es.append(ni_inf_e)
                        p_ni_all_rej = p_ni_all_rej and ni_inf_rej
                    primary_ni_e = min(p_ni_es)
                    primary_ni_rejected = p_ni_all_rej
            except EvalError as exc:
                raise _invalid(
                    f"constraint {method} e-process evaluation failed: {exc}",
                    code="run.gate",
                ) from exc

            mean_c_delta = _exact_mean(c_deltas)
            constraint_e_val = _finite_e_cap(constraint_improve_ep.max_e_value)
            c_eps = 1e-12 if c_tol > 0.0 else 1e-15 * max(1.0, abs(c_hi_val - c_lo_val))
            p_eps = 1e-12 if p_tol > 0.0 else 1e-15 * max(1.0, abs(high - low))

            constraint_not_worsened = (
                (not constraint_regress_rejected)
                and (mean_c_delta >= -c_tol - c_eps)
                and (True if constraint_ni_rejected is None else constraint_ni_rejected)
            )
            primary_beats = ctrl_res.verdict == "beat_controls" and gate_fb.decision == "pass"

            primary_threshold_ok = True
            if self._gate_threshold is not None:
                if self._limits.higher_is_better:
                    primary_threshold_ok = raw_gate_mean >= (self._gate_threshold - p_tol - p_eps)
                else:
                    primary_threshold_ok = raw_gate_mean <= (self._gate_threshold + p_tol + p_eps)

            matched_non_inferior = all(
                g >= (-p_tol - p_eps) for g in ctrl_res.control_mean_gains.values()
            )
            inference_non_inferior = (
                ctrl_res.marginal_gain_over_inference_only is None
                or ctrl_res.marginal_gain_over_inference_only >= (-p_tol - p_eps)
            )
            primary_non_inferior = (
                (not primary_regress_rejected)
                and (ctrl_res.mean_gain_over_baseline >= (-p_tol - p_eps))
                and matched_non_inferior
                and inference_non_inferior
                and primary_threshold_ok
                and (True if primary_ni_rejected is None else primary_ni_rejected)
            )

            route_a = primary_beats and constraint_not_worsened
            route_b = primary_non_inferior and constraint_improve_ep.rejected

            # Exact convex-mixture e-value 0.5 * e_route_a + 0.5 * e_route_b under arbitrary
            # primary/constraint dependence. When c_tol > 0 and p_tol > 0, min(primary_e,
            # constraint_ni_e) and min(constraint_e, primary_ni_e) certify E[composite_e] <= 1
            # across the ENTIRE Pareto null region (both intersection and tradeoff nulls).
            raw_e_route_a = (
                primary_e if constraint_ni_e is None else min(primary_e, constraint_ni_e)
            )
            raw_e_route_b = (
                constraint_e_val if primary_ni_e is None else min(constraint_e_val, primary_ni_e)
            )
            e_route_a = raw_e_route_a if route_a else 0.0
            e_route_b = raw_e_route_b if route_b else 0.0
            composite_e = _finite_e_cap(0.5 * e_route_a + 0.5 * e_route_b)

            try:
                online_step = self._controller.step(composite_e)
            except EvalError as exc:
                raise _invalid(f"online e-controller step failed: {exc}", code="run.gate") from exc

            passed = (route_a or route_b) and online_step.rejected
            if passed:
                if route_a and route_b:
                    pareto_mode = "both"
                elif route_a:
                    pareto_mode = "primary"
                else:
                    pareto_mode = "constraint_pareto"

            pareto_ni_certified = c_tol > 0.0 and p_tol > 0.0
            constraint_diag = {
                "constraint_improve_e_value": constraint_e_val,
                "constraint_improve_rejected": constraint_improve_ep.rejected,
                "constraint_ni_e_value": constraint_ni_e,
                "constraint_ni_rejected": constraint_ni_rejected,
                "constraint_non_inferiority_tol": c_tol,
                "constraint_not_worsened": constraint_not_worsened,
                "constraint_regress_e_value": constraint_regress_e_val,
                "constraint_regress_rejected": constraint_regress_rejected,
                "mean_constraint_delta": mean_c_delta,
                "method": method,
                "pareto_commit_mode": pareto_mode,
                "pareto_ni_certified": pareto_ni_certified,
                "primary_ni_e_value": primary_ni_e,
                "primary_ni_rejected": primary_ni_rejected,
                "primary_non_inferior": primary_non_inferior,
                "primary_non_inferiority_tol": p_tol,
                "primary_regress_e_value": primary_regress_e_val,
                "primary_regress_rejected": primary_regress_rejected,
            }

        # Seal raw gate diagnostics until close_search()
        sealed_entry: dict[str, Any] = {
            "composite_e_value": composite_e,
            "control_comparison": ctrl_res.to_json(),
            "epoch": epoch_index,
            "gate_decision": _gate_feedback_to_json(gate_fb),
            "online_step": online_step.to_json(),
            "passed": passed,
            "raw_gate_mean": raw_gate_mean,
        }
        if constraint_diag is not None:
            sealed_entry["constraint_gate"] = constraint_diag
        self._sealed_gate_diagnostics.append(sealed_entry)

        if not passed and (
            ctrl_res.verdict == "inconclusive" or gate_fb.decision == "inconclusive"
        ):
            self._consecutive_inconclusive += 1
        else:
            self._consecutive_inconclusive = 0

        return (
            gate_fb,
            composite_e,
            online_step.rejected,
            ctrl_res.verdict,
            passed,
            constraint_e_val,
            pareto_mode,
        )

    def _existing_dof_names(self) -> set[str]:
        doc = self._dof_ledger.to_json()
        names: set[str] = {entry["name"] for entry in doc["fitted"]}
        names.update(entry["name"] for entry in doc["author_choices"])
        return names

    def _cleanup_store_branch(self, branch: _ExploratoryBranchState) -> None:
        if self._store is None:
            return
        try:
            head = self._store.head()
            if head.branch == branch.name:
                restore_target = (
                    branch.prev_branch if branch.prev_branch is not None else branch.base_oid
                )
                if restore_target is not None:
                    self._store.set_head(restore_target)
            tip = self._store.resolve(branch.name)
            self._store.delete_branch(branch.name, expected=tip, author=self._store_author)
        except ArahError as exc:
            raise _invalid(f"store branch cleanup failed: {exc}", code="run.store") from exc

    # ------------------------------------------------------------------ Public authoring API

    @contextmanager
    def meter_forward(
        self,
        model: nn.Module,
        *,
        max_passes: int | None = None,
    ) -> Iterator[ForwardMeter]:
        """Run ``model`` under :func:`arah.meter.with_budget` capped by remaining forward passes."""
        self._require_open()
        remaining = self.remaining_forward_passes
        if remaining <= 0:
            raise BudgetError(
                f"forward pass budget ({self._limits.max_forward_passes}) is exhausted",
                code="budget.forward",
            )
        if max_passes is not None:
            cap = min(remaining, _int_value(max_passes, "max_passes", min_value=1))
        else:
            cap = remaining
        with with_budget(model, forward=cap) as meter:
            try:
                yield meter
            finally:
                self._total_forward_passes += meter.count

    def certify_step_training_free(
        self,
        run_fn: Callable[[], object],
        *,
        model: nn.Module,
        fast_hash: bool = False,
    ) -> TrainingFreeVerdict:
        """Run ``run_fn`` under :func:`arah.training_free.certify_training_free` and enforce
        ``limits.pathway`` honesty."""
        fast_hash_flag = _bool_value(fast_hash, "fast_hash")
        from arah.training_free import certify_training_free

        verdict = certify_training_free(run_fn, model=model, fast_hash=fast_hash_flag)
        if self._limits.pathway == "no-training-observed" and verdict.verdict in (
            "trained",
            "fitted-at-inference",
        ):
            raise _invalid(
                f"gradient/optimizer activity detected ({verdict.verdict}) during a "
                "'no-training-observed' authoring run",
                code="run.pathway_violation",
                hint="switch RunLimits.pathway to 'write-then-polish' or remove gradient updates",
            )
        return verdict

    def record_epoch(
        self,
        *,
        edit_family: str,
        practice_metric: float,
        baseline_gate_scores: Sequence[float],
        edit_gate_scores: Sequence[float],
        matched_control_scores: (
            Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | Sequence[float]
        ),
        inference_only_scores: Sequence[float] | None = None,
        mechanical_edit_scores: Sequence[float] | None = None,
        forward_passes: int = 0,
        dof_delta: float = 0.0,
        dof_name: str | None = None,
        noise_sigma: float | None = None,
        low: float = -1.0,
        high: float = 1.0,
        method: Literal["grapa", "empirical_bernstein"] = "grapa",
        require_beat_inference_only: bool = True,
        constraint_baseline_scores: Sequence[float] | None = None,
        constraint_edit_scores: Sequence[float] | None = None,
        primary_non_inferiority_tol: float = 0.0,
        constraint_higher_is_better: bool = True,
        constraint_low: float | None = None,
        constraint_high: float | None = None,
        constraint_non_inferiority_tol: float = 0.0,
        notes: str = "",
    ) -> EpochRecord:
        """Evaluate and record one single-edit epoch through matched controls and online e-GAI.

        When optional ``constraint_baseline_scores`` and ``constraint_edit_scores`` are supplied,
        enforces Pareto-dominating multi-objective gating using the selected ``method``
        (``grapa`` or ``empirical_bernstein``): an edit commits iff it either
        (a) strictly improves the primary metric (beating baseline and matched controls) without
        worsening constraints beyond ``constraint_non_inferiority_tol``, or
        (b) maintains primary non-inferiority within ``primary_non_inferiority_tol`` against
        baseline, matched controls, and inference-only controls (when provided) while
        significantly improving constraints.

        Statistical scope: when both ``constraint_non_inferiority_tol > 0`` and
        ``primary_non_inferiority_tol > 0``, formal non-inferiority e-processes certify exact
        anytime Type-I / online e-FDR control across the entire Pareto null region (both
        intersection and tradeoff nulls) under arbitrary dependence (``pareto_ni_certified=True``
        in sealed diagnostics). When either tolerance is ``0.0``, finite-sample point-null
        non-inferiority (``mu >= 0``) cannot be certified without requiring strict superiority,
        so that route relies on mean non-negativity and regression-test guards
        (``pareto_ni_certified=False``).
        """
        self._require_open()
        if self._active_branch is not None:
            raise _invalid(
                f"exploratory branch {self._active_branch.name!r} is active; use "
                "record_exploratory_step, promote_exploratory_branch, or abort_exploratory_branch",
                code="run.branch",
            )
        self._check_budgets(forward_passes=forward_passes, consumes_edit=True)

        fam = _nonempty_str(edit_family, "edit_family")
        p_metric = _finite_float(practice_metric, "practice_metric")
        fp = _int_value(forward_passes, "forward_passes", min_value=0)
        dof_inc = _nonneg_float(dof_delta, "dof_delta")
        if dof_name is not None:
            _nonempty_str(dof_name, "dof_name")
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        epoch_idx = len(self._epochs)
        entry_name = dof_name or f"epoch_{epoch_idx}_{fam}"
        if dof_inc > 0.0 and entry_name in self._existing_dof_names():
            raise _invalid(
                f"DoF ledger already contains {entry_name!r}",
                code="run.dof",
            )

        (
            gate_fb,
            composite_e,
            online_rej,
            ctrl_verdict,
            committed,
            constraint_e,
            pareto_mode,
        ) = self._evaluate_gate(
            epoch_index=epoch_idx,
            baseline_gate_scores=baseline_gate_scores,
            edit_gate_scores=edit_gate_scores,
            matched_control_scores=matched_control_scores,
            inference_only_scores=inference_only_scores,
            mechanical_edit_scores=mechanical_edit_scores,
            noise_sigma=noise_sigma,
            low=low,
            high=high,
            method=method,
            require_beat_inference_only=require_beat_inference_only,
            constraint_baseline_scores=constraint_baseline_scores,
            constraint_edit_scores=constraint_edit_scores,
            primary_non_inferiority_tol=primary_non_inferiority_tol,
            constraint_higher_is_better=constraint_higher_is_better,
            constraint_low=constraint_low,
            constraint_high=constraint_high,
            constraint_non_inferiority_tol=constraint_non_inferiority_tol,
        )

        self._total_forward_passes += fp
        self._n_edits += 1
        self._update_practice_tracker(p_metric)

        if committed:
            self._n_committed += 1
            if dof_inc > 0.0:
                try:
                    self._dof_ledger.fitted(entry_name, dof_inc)
                except RoleError as exc:
                    raise _invalid(
                        f"DoF ledger rejected {entry_name!r}: {exc}", code="run.dof"
                    ) from exc
        else:
            self._n_rejected += 1

        if fam in self._prior.families:
            loss = (
                0.0
                if committed
                else (0.5 if ctrl_verdict in ("inconclusive", "not_significant") else 1.0)
            )
            self._prior.update_family(fam, loss)

        rec = EpochRecord(
            epoch=epoch_idx,
            action="edit",
            edit_family=fam,
            practice_metric=p_metric,
            gate_decision=gate_fb,
            e_value=composite_e,
            online_rejected=online_rej,
            control_verdict=ctrl_verdict,
            committed=committed,
            branch_name=None,
            forward_passes_used=fp,
            dof_count=self._dof_ledger.dof,
            pathway=self._limits.pathway,
            notes=notes,
            constraint_e_value=constraint_e,
            pareto_commit_mode=pareto_mode,
        )
        self._epochs.append(rec)
        return rec

    def begin_exploratory_branch(
        self,
        branch_name: str,
        *,
        base_rev: str | None = None,
        notes: str = "",
    ) -> EpochRecord:
        """Open a multi-edit exploratory branch so interacting edits can dip temporarily before
        joint promotion."""
        self._require_open()
        if self._active_branch is not None:
            raise _invalid(
                f"exploratory branch {self._active_branch.name!r} is already active",
                code="run.branch",
            )
        self._check_budgets(forward_passes=0, consumes_edit=False)
        name = _nonempty_str(branch_name, "branch_name")
        if base_rev is not None:
            _nonempty_str(base_rev, "base_rev")
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        base_oid: str | None = None
        prev_branch: str | None = None
        if self._store is not None:
            try:
                head = self._store.head()
                prev_branch = head.branch
                base_oid = self._store.create_branch(
                    name, start=base_rev, author=self._store_author
                )
            except ArahError as exc:
                raise _invalid(
                    f"failed to create exploratory store branch {name!r}: {exc}",
                    code="run.store",
                ) from exc

        self._active_branch = _ExploratoryBranchState(
            name=name,
            base_oid=base_oid,
            prev_branch=prev_branch,
        )
        epoch_idx = len(self._epochs)
        rec = EpochRecord(
            epoch=epoch_idx,
            action="explore_branch",
            edit_family=None,
            practice_metric=self._latest_practice_metric,
            gate_decision=None,
            e_value=None,
            online_rejected=None,
            control_verdict=None,
            committed=False,
            branch_name=name,
            forward_passes_used=0,
            dof_count=self._dof_ledger.dof,
            pathway=self._limits.pathway,
            notes=notes,
        )
        self._epochs.append(rec)
        return rec

    def record_exploratory_step(
        self,
        *,
        edit_family: str,
        practice_metric: float,
        forward_passes: int = 0,
        dof_delta: float = 0.0,
        dof_name: str | None = None,
        notes: str = "",
    ) -> EpochRecord:
        """Stage one edit step on the active exploratory branch without premature gate killing."""
        self._require_open()
        branch = self._active_branch
        if branch is None:
            raise _invalid(
                "no exploratory branch is active; call begin_exploratory_branch first",
                code="run.branch",
            )
        self._check_budgets(forward_passes=forward_passes, consumes_edit=True)

        fam = _nonempty_str(edit_family, "edit_family")
        p_metric = _finite_float(practice_metric, "practice_metric")
        fp = _int_value(forward_passes, "forward_passes", min_value=0)
        dof_inc = _nonneg_float(dof_delta, "dof_delta")
        if dof_name is not None:
            _nonempty_str(dof_name, "dof_name")
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        epoch_idx = len(self._epochs)
        entry_name = dof_name or f"branch_{branch.name}_epoch_{epoch_idx}_{fam}"
        if dof_inc > 0.0:
            staged_names = {n for n, _ in branch.staged_dof}
            if entry_name in staged_names or entry_name in self._existing_dof_names():
                raise _invalid(
                    f"DoF ledger or active exploratory branch already contains {entry_name!r}",
                    code="run.dof",
                )

        self._total_forward_passes += fp
        self._n_edits += 1
        self._update_practice_tracker(p_metric)

        branch.n_steps += 1
        branch.families.append(fam)
        if dof_inc > 0.0:
            branch.staged_dof.append((entry_name, dof_inc))

        staged_total = float(self._dof_ledger.dof) + math.fsum(d for _, d in branch.staged_dof)
        dof_display: int | float = (
            int(staged_total)
            if staged_total.is_integer() and isinstance(self._dof_ledger.dof, int)
            else _canon_zero(staged_total)
        )

        rec = EpochRecord(
            epoch=epoch_idx,
            action="explore_branch",
            edit_family=fam,
            practice_metric=p_metric,
            gate_decision=None,
            e_value=None,
            online_rejected=None,
            control_verdict=None,
            committed=False,
            branch_name=branch.name,
            forward_passes_used=fp,
            dof_count=dof_display,
            pathway=self._limits.pathway,
            notes=notes,
        )
        self._epochs.append(rec)
        return rec

    def promote_exploratory_branch(
        self,
        *,
        practice_metric: float,
        baseline_gate_scores: Sequence[float],
        edit_gate_scores: Sequence[float],
        matched_control_scores: (
            Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | Sequence[float]
        ),
        inference_only_scores: Sequence[float] | None = None,
        mechanical_edit_scores: Sequence[float] | None = None,
        forward_passes: int = 0,
        noise_sigma: float | None = None,
        low: float = -1.0,
        high: float = 1.0,
        method: Literal["grapa", "empirical_bernstein"] = "grapa",
        require_beat_inference_only: bool = True,
        constraint_baseline_scores: Sequence[float] | None = None,
        constraint_edit_scores: Sequence[float] | None = None,
        primary_non_inferiority_tol: float = 0.0,
        constraint_higher_is_better: bool = True,
        constraint_low: float | None = None,
        constraint_high: float | None = None,
        constraint_non_inferiority_tol: float = 0.0,
        notes: str = "",
    ) -> EpochRecord:
        """Apply the full matched-control + online e-GAI promotion gate to the joint exploratory
        branch transaction.

        Supports the same multi-objective Pareto gating and statistical certification scope as
        :meth:`record_epoch` when ``constraint_baseline_scores`` and ``constraint_edit_scores``
        are provided.
        """
        self._require_open()
        branch = self._active_branch
        if branch is None:
            raise _invalid(
                "no exploratory branch is active; call begin_exploratory_branch first",
                code="run.branch",
            )
        if branch.n_steps < 1:
            raise _invalid(
                f"exploratory branch {branch.name!r} has no recorded steps to promote",
                code="run.branch",
            )
        self._check_budgets(forward_passes=forward_passes, consumes_edit=False)

        p_metric = _finite_float(practice_metric, "practice_metric")
        fp = _int_value(forward_passes, "forward_passes", min_value=0)
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        if branch.staged_dof:
            existing = self._existing_dof_names()
            seen_staged: set[str] = set()
            for entry_name, _ in branch.staged_dof:
                if entry_name in existing or entry_name in seen_staged:
                    raise _invalid(
                        f"DoF ledger already contains {entry_name!r}",
                        code="run.dof",
                    )
                seen_staged.add(entry_name)

        epoch_idx = len(self._epochs)
        (
            gate_fb,
            composite_e,
            online_rej,
            ctrl_verdict,
            promoted,
            constraint_e,
            pareto_mode,
        ) = self._evaluate_gate(
            epoch_index=epoch_idx,
            baseline_gate_scores=baseline_gate_scores,
            edit_gate_scores=edit_gate_scores,
            matched_control_scores=matched_control_scores,
            inference_only_scores=inference_only_scores,
            mechanical_edit_scores=mechanical_edit_scores,
            noise_sigma=noise_sigma,
            low=low,
            high=high,
            method=method,
            require_beat_inference_only=require_beat_inference_only,
            constraint_baseline_scores=constraint_baseline_scores,
            constraint_edit_scores=constraint_edit_scores,
            primary_non_inferiority_tol=primary_non_inferiority_tol,
            constraint_higher_is_better=constraint_higher_is_better,
            constraint_low=constraint_low,
            constraint_high=constraint_high,
            constraint_non_inferiority_tol=constraint_non_inferiority_tol,
        )

        self._total_forward_passes += fp
        self._update_practice_tracker(p_metric)

        distinct_families = list(dict.fromkeys(branch.families))
        if promoted:
            for entry_name, dof_inc in branch.staged_dof:
                try:
                    self._dof_ledger.fitted(entry_name, dof_inc)
                except RoleError as exc:
                    raise _invalid(
                        f"DoF ledger rejected {entry_name!r}: {exc}", code="run.dof"
                    ) from exc

            if self._store is not None:
                try:
                    tip = self._store.resolve(branch.name)
                    if (
                        branch.prev_branch is not None
                        and branch.prev_branch != branch.name
                        and branch.base_oid is not None
                        and tip != branch.base_oid
                    ):
                        self._store.update_ref(
                            branch.prev_branch,
                            tip,
                            expected=branch.base_oid,
                            author=self._store_author,
                            message=f"promote exploratory branch {branch.name}",
                        )
                    if self._store.head().branch == branch.name:
                        restore_target = (
                            branch.prev_branch if branch.prev_branch is not None else tip
                        )
                        self._store.set_head(restore_target)
                except ArahError as exc:
                    raise _invalid(
                        f"failed to promote exploratory store branch {branch.name!r}: {exc}",
                        code="run.store",
                    ) from exc

            self._n_committed += 1
            self._n_exploratory_promoted += 1
            for fam in distinct_families:
                if fam in self._prior.families:
                    self._prior.update_family(fam, 0.0)
            action: EpochAction = "promote_branch"
        else:
            self._cleanup_store_branch(branch)
            self._n_rejected += 1
            loss = 0.5 if ctrl_verdict in ("inconclusive", "not_significant") else 1.0
            for fam in distinct_families:
                if fam in self._prior.families:
                    self._prior.update_family(fam, loss)
            action = "rollback_branch"

        self._active_branch = None
        last_fam = branch.families[-1] if branch.families else None
        rec = EpochRecord(
            epoch=epoch_idx,
            action=action,
            edit_family=last_fam,
            practice_metric=p_metric,
            gate_decision=gate_fb,
            e_value=composite_e,
            online_rejected=online_rej,
            control_verdict=ctrl_verdict,
            committed=promoted,
            branch_name=branch.name,
            forward_passes_used=fp,
            dof_count=self._dof_ledger.dof,
            pathway=self._limits.pathway,
            notes=notes,
            constraint_e_value=constraint_e,
            pareto_commit_mode=pareto_mode,
        )
        self._epochs.append(rec)
        return rec

    def abort_exploratory_branch(self, *, notes: str = "") -> EpochRecord:
        """Abort the active exploratory branch, discarding staged DoF and cleaning up the store
        branch if attached."""
        self._require_open()
        branch = self._active_branch
        if branch is None:
            raise _invalid(
                "no exploratory branch is active to abort",
                code="run.branch",
            )
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        self._cleanup_store_branch(branch)
        self._active_branch = None
        epoch_idx = len(self._epochs)
        rec = EpochRecord(
            epoch=epoch_idx,
            action="rollback_branch",
            edit_family=branch.families[-1] if branch.families else None,
            practice_metric=self._latest_practice_metric,
            gate_decision=None,
            e_value=None,
            online_rejected=None,
            control_verdict=None,
            committed=False,
            branch_name=branch.name,
            forward_passes_used=0,
            dof_count=self._dof_ledger.dof,
            pathway=self._limits.pathway,
            notes=notes,
        )
        self._epochs.append(rec)
        return rec

    def record_acquire(
        self,
        *,
        forward_passes: int = 0,
        notes: str = "",
    ) -> EpochRecord:
        """Record an evidence-acquisition epoch (expanding underpowered or corpus-limited
        panels)."""
        self._require_open()
        self._check_budgets(forward_passes=forward_passes, consumes_edit=False)
        fp = _int_value(forward_passes, "forward_passes", min_value=0)
        if not isinstance(notes, str):
            raise _invalid(f"notes must be a str, got {type(notes).__name__}")

        self._total_forward_passes += fp
        self._consecutive_inconclusive = 0
        epoch_idx = len(self._epochs)
        rec = EpochRecord(
            epoch=epoch_idx,
            action="acquire",
            edit_family=None,
            practice_metric=self._latest_practice_metric,
            gate_decision=None,
            e_value=None,
            online_rejected=None,
            control_verdict=None,
            committed=False,
            branch_name=self.active_branch,
            forward_passes_used=fp,
            dof_count=self._dof_ledger.dof,
            pathway=self._limits.pathway,
            notes=notes,
        )
        self._epochs.append(rec)
        return rec

    def recommend_next_action(
        self,
        *,
        prior_sigma: float = 0.1,
        obs_noise_tau: float = 0.05,
        gap_delta: float = 0.0,
        step_cost: float = 0.01,
        panel_underpowered: bool = False,
        corpus_limited: bool = False,
        inconclusive_patience: int = 2,
    ) -> ActionRecommendation:
        """Recommend ``"continue"``, ``"acquire"``, or ``"stop"`` using
        :func:`~arah.eval.sequential.voi_stopping_bound`, remaining :class:`RunLimits`, and recent
        inconclusive/underpowered verdicts."""
        p_sig = _positive_float(prior_sigma, "prior_sigma")
        tau = _positive_float(obs_noise_tau, "obs_noise_tau")
        gap = _nonneg_float(gap_delta, "gap_delta")
        cost = _nonneg_float(step_cost, "step_cost")
        underpowered = _bool_value(panel_underpowered, "panel_underpowered")
        corpus_lim = _bool_value(corpus_limited, "corpus_limited")
        patience = _int_value(inconclusive_patience, "inconclusive_patience", min_value=1)

        rem_epochs = self.remaining_epochs
        rem_fp = self.remaining_forward_passes
        rem_edits = self.remaining_edits
        rem_wall = self.remaining_wall_seconds

        def _rec(
            action: NextAction, reason: str, voi: VoIStoppingResult | None
        ) -> ActionRecommendation:
            return ActionRecommendation(
                action=action,
                reason=reason,
                voi=voi,
                remaining_epochs=rem_epochs,
                remaining_forward_passes=rem_fp,
                remaining_edits=rem_edits,
                remaining_wall_seconds=rem_wall,
            )

        if self._search_closed:
            return _rec("stop", "search_closed", None)
        if rem_epochs <= 0:
            return _rec("stop", "max_epochs_reached", None)
        if rem_fp <= 0:
            return _rec("stop", "max_forward_passes_reached", None)
        if rem_edits is not None and rem_edits <= 0:
            return _rec("stop", "max_edits_reached", None)
        if rem_wall is not None and rem_wall <= 0.0:
            return _rec("stop", "max_wall_seconds_reached", None)
        if self._target_reached():
            return _rec("stop", "target_metric_reached", None)

        try:
            voi = voi_stopping_bound(p_sig, tau, gap, cost)
        except EvalError as exc:
            raise _invalid(f"voi_stopping_bound failed: {exc}", code="run.voi") from exc

        if voi.should_stop:
            return _rec("stop", "voi_below_step_cost", voi)
        if underpowered:
            return _rec("acquire", "panel_underpowered", voi)
        if corpus_lim:
            return _rec("acquire", "corpus_limited", voi)
        if self._consecutive_inconclusive >= patience:
            return _rec("acquire", "repeated_inconclusive_verdicts", voi)
        return _rec("continue", "positive_net_voi", voi)

    def close_search(self, *, reason: str = "closed") -> RunSummary:
        """Permanently close the authoring search, unlocking post-hoc sealed gate diagnostics and
        single-use holdout evaluation."""
        why = _nonempty_str(reason, "reason")
        if self._active_branch is not None:
            raise _invalid(
                f"cannot close search while exploratory branch {self._active_branch.name!r} is "
                "open; promote or abort it first",
                code="run.branch",
            )
        if not self._search_closed:
            self._search_closed = True
            self._stop_reason = why
        return self.summary()

    def sealed_gate_diagnostics(self) -> tuple[dict[str, Any], ...]:
        """Return raw gate diagnostics ONLY after :meth:`close_search` has sealed the search."""
        if not self._search_closed:
            raise _invalid(
                "raw gate diagnostics remain sealed until close_search() is called",
                code="run.sealed",
                hint="close the authoring search before inspecting raw gate diagnostics",
            )
        return tuple(copy.deepcopy(entry) for entry in self._sealed_gate_diagnostics)

    def evaluate_holdout(
        self,
        score: float,
        *,
        config_digest: str,
        audit: bool = False,
    ) -> HoldoutDecision:
        """Delegate final decision-only holdout evaluation strictly to :class:`HoldoutGuard`
        after :meth:`close_search`."""
        if not self._search_closed:
            raise _invalid(
                "holdout evaluation is forbidden until close_search() is called",
                code="run.holdout_locked",
                hint="call close_search() before touching the holdout tier",
            )
        if self._holdout_guard is None:
            raise _invalid(
                "no HoldoutGuard is attached to this AuthoringRun",
                code="run.holdout",
            )
        decision = self._holdout_guard.evaluate(score, config_digest=config_digest, audit=audit)
        self._holdout_decision = decision
        return decision

    def summary(self) -> RunSummary:
        """Return an honest, canonical-JSON-serializable :class:`RunSummary`."""
        practice_curve = tuple(
            rec.practice_metric for rec in self._epochs if rec.practice_metric is not None
        )
        gate_decisions = tuple(
            rec.gate_decision for rec in self._epochs if rec.gate_decision is not None
        )
        e_value_curve = tuple(rec.e_value for rec in self._epochs if rec.e_value is not None)
        dof_curve = tuple(rec.dof_count for rec in self._epochs)
        return RunSummary(
            epochs=tuple(self._epochs),
            practice_curve=practice_curve,
            gate_decisions=gate_decisions,
            e_value_curve=e_value_curve,
            dof_curve=dof_curve,
            n_committed=self._n_committed,
            n_rejected=self._n_rejected,
            n_exploratory_promoted=self._n_exploratory_promoted,
            pathway=self._limits.pathway,
            search_closed=self._search_closed,
            total_forward_passes=self._total_forward_passes,
            stop_reason=self._stop_reason,
            holdout_decision=self._holdout_decision,
        )
