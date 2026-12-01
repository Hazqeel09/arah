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
    "Pathway",
    "RunLimits",
    "RunSummary",
    "submodular_greedy_bound",
]

Pathway = Literal["no-training-observed", "write-then-polish"]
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

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready dict (strictly coarse gate feedback; zero raw gate scores)."""
        return {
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
        prior: EditFamilyPrior | None = None,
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

        if prior is not None:
            if not isinstance(prior, EditFamilyPrior):
                raise _invalid(f"prior must be an EditFamilyPrior, got {type(prior).__name__}")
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
    def prior(self) -> EditFamilyPrior:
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
    ) -> tuple[GateFeedback, float, bool, ControlVerdict, bool]:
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
        composite_e = min(e_candidates)

        try:
            online_step = self._controller.step(composite_e)
        except EvalError as exc:
            raise _invalid(f"online e-controller step failed: {exc}", code="run.gate") from exc

        passed = (
            ctrl_res.verdict == "beat_controls"
            and online_step.rejected
            and gate_fb.decision == "pass"
        )

        # Seal raw gate diagnostics until close_search()
        self._sealed_gate_diagnostics.append(
            {
                "composite_e_value": composite_e,
                "control_comparison": ctrl_res.to_json(),
                "epoch": epoch_index,
                "gate_decision": _gate_feedback_to_json(gate_fb),
                "online_step": online_step.to_json(),
                "passed": passed,
                "raw_gate_mean": raw_gate_mean,
            }
        )

        if ctrl_res.verdict == "inconclusive" or gate_fb.decision == "inconclusive":
            self._consecutive_inconclusive += 1
        else:
            self._consecutive_inconclusive = 0

        return gate_fb, composite_e, online_step.rejected, ctrl_res.verdict, passed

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
    ) -> TrainingFreeVerdict:
        """Run ``run_fn`` under :func:`arah.training_free.certify_training_free` and enforce
        ``limits.pathway`` honesty."""
        from arah.training_free import certify_training_free

        verdict = certify_training_free(run_fn, model=model)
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
        notes: str = "",
    ) -> EpochRecord:
        """Evaluate and record one single-edit epoch through matched controls and online e-GAI."""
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

        gate_fb, composite_e, online_rej, ctrl_verdict, committed = self._evaluate_gate(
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
        notes: str = "",
    ) -> EpochRecord:
        """Apply the full matched-control + online e-GAI promotion gate to the joint exploratory
        branch transaction."""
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
        gate_fb, composite_e, online_rej, ctrl_verdict, promoted = self._evaluate_gate(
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
