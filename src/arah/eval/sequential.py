"""Anytime-valid sequential gating, batch/online e-FDR, multi-fidelity cascades, VoI stopping,
certification power, and noise-unit stability gates.

Every formula in this module is pure Python + NumPy (off-POSIX safe, deterministic, zero eager
imports of ``arah.store``, ``fcntl``, or ``torch``) and corresponds directly to formally verified
theorems on anytime e-values, multi-fidelity cascades, and zero-violation certification power,
together with primary sequential-inference results
(Waudby-Smith & Ramdas 2024; Wang & Ramdas 2022; Zhang et al. ICML 2025; Xu, Fischer et al. 2025).
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import EvalError
from arah.eval.cache import HARDWARE_TIERS, CachedPredictionEntry, HardwareTier, PredictionCache

__all__ = [
    "BootstrapCIResult",
    "CandidateStreamSpec",
    "CascadePlan",
    "CascadeStage",
    "CensoringDiagnostic",
    "CertificationPower",
    "EBHResult",
    "EBonferroniResult",
    "EClosureResult",
    "EProcess",
    "EProcessResult",
    "EProcessState",
    "ExperimentPlanReport",
    "ExperimentPreRegistration",
    "MinimaxFloorReport",
    "MultiFidelityPlan",
    "OnlineEController",
    "OnlineStepResult",
    "SampleFloorReport",
    "StabilityVerdict",
    "StreamOrthogonalityAudit",
    "VoIStoppingResult",
    "YieldBounds",
    "certification_sample_size",
    "chernoff_stein_sample_floor",
    "combine_evalues_mixture",
    "combine_evalues_product",
    "e_bh",
    "e_bonferroni",
    "e_closure",
    "fano_lecam_minimax_floor",
    "fixed_horizon_bootstrap_ci",
    "grapa_eprocess",
    "multifidelity_cv_gate",
    "paired_eb_eprocess",
    "plan_next_experiment",
    "right_censoring_diagnostic",
    "self_normalized_eprocess",
    "smith_cascade_order",
    "stability_gate",
    "voi_stopping_bound",
]

_INVALID = "eval.invalid"
_POWER_REQUIRED = "eval.power_required"
_LOG_OVERFLOW = 709.0


# --------------------------------------------------------------------------- Validation helpers


def _invalid(message: str, *, hint: str | None = None) -> EvalError:
    return EvalError(message, code=_INVALID, hint=hint)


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


def _open_unit_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if not (0.0 < x < 1.0):
        raise _invalid(f"{name} must be strictly in (0, 1), got {x!r}")
    return x


def _int_value(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be an int, got {type(value).__name__}")
    n = int(value)
    if min_value is not None and n < min_value:
        raise _invalid(f"{name} must be >= {min_value}, got {n}")
    return n


def _float_sequence(
    values: object,
    name: str,
    *,
    non_empty: bool = True,
    non_negative: bool = False,
) -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise _invalid(f"{name} must be a sequence of finite numbers, got {type(values).__name__}")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise _invalid(f"{name} must be a 1-D sequence, got {values.ndim}-D ndarray")
    out: list[float] = []
    for idx, item in enumerate(values):
        x = (
            _nonneg_float(item, f"{name}[{idx}]")
            if non_negative
            else _finite_float(item, f"{name}[{idx}]")
        )
        out.append(x)
    if non_empty and not out:
        raise _invalid(f"{name} must be non-empty")
    return out


def _pow2_scale(max_abs: float) -> float:
    """Return a normal power-of-2 scale for bit-exact mantissa rescaling without overflow."""
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return math.ldexp(1.0, clamped)


def _safe_exp(log_val: float) -> float:
    if log_val > _LOG_OVERFLOW:
        return math.inf
    return math.exp(log_val) + 0.0


def _psi_e(lam: float) -> float:
    """Sub-exponential cumulant function ``-log(1 - lam) - lam`` for ``lam in [0, 1)``."""
    if lam < 1e-4:
        return (lam * lam * (0.5 + lam * (1.0 / 3.0 + lam * (0.25 + lam * 0.2)))) + 0.0
    return (-math.log1p(-lam) - lam) + 0.0


def _psi_catoni(y: float) -> float:
    """Exact Wang-Ramdas (2023) Catoni influence function.

    Defined as ``log(1 + y + y^2 / 2)`` for ``y >= 0`` and ``-log(1 - y + y^2 / 2)`` for
    ``y < 0``. Satisfies the exact global inequality ``exp(psi_C(y)) <= 1 + y + y^2 / 2``
    for all real ``y`` via ``(1 + y + y^2/2)(1 - y + y^2/2) = 1 + y^4/4 >= 1``.
    """
    if y == 0.0:
        return 0.0
    a = abs(y)
    # 2 * log(a) - log(2) <= log(1 + a + a^2/2) (conservative for positive y)
    mag = 2.0 * math.log(a) - math.log(2.0) if a > 1e100 else math.log1p(a + 0.5 * a * a)
    return math.copysign(mag, y) + 0.0


def _psi_catoni_scaled(lv: float, x: float, sqrt_v: float) -> float:
    """Overflow-safe ``psi_C(lam * x)`` for ``lam = lv / sqrt_v`` (``lv >= 0``, ``sqrt_v > 0``)."""
    if lv == 0.0 or x == 0.0:
        return 0.0
    z = x / sqrt_v
    if math.isfinite(z) and abs(z) >= sys.float_info.min:
        y = lv * z
        if math.isfinite(y) and y != 0.0:
            return _psi_catoni(y)
    # Overflow or underflow in x / sqrt_v or lv * z:
    # log(|y|) = log(lv) + log(|x|) - log(sqrt_v)
    log_abs_y = math.log(lv) + math.log(abs(x)) - math.log(sqrt_v)
    if log_abs_y < -745.0:
        return 0.0
    if log_abs_y <= 230.0:
        return _psi_catoni(math.copysign(math.exp(log_abs_y), x))
    return math.copysign(2.0 * log_abs_y - math.log(2.0), x) + 0.0


# --------------------------------------------------------------------------- Section 1: e-Processes


@dataclass(frozen=True)
class EProcessState:
    """Instantaneous state of an anytime-valid paired e-process."""

    e_value: float
    max_e_value: float
    n_obs: int
    alpha: float
    rejected: bool
    method: str
    horizon: Literal["anytime-valid"] = "anytime-valid"
    log_e_value: float = 0.0
    max_log_e_value: float = 0.0
    bound_touch_warning: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "bound_touch_warning": self.bound_touch_warning,
            "e_value": self.e_value if math.isfinite(self.e_value) else None,
            "horizon": self.horizon,
            "log_e_value": self.log_e_value,
            "max_e_value": self.max_e_value if math.isfinite(self.max_e_value) else None,
            "max_log_e_value": self.max_log_e_value,
            "method": self.method,
            "n_obs": self.n_obs,
            "rejected": self.rejected,
        }


@dataclass(frozen=True)
class EProcessResult:
    """Final result of an anytime-valid paired e-process evaluation."""

    e_value: float
    max_e_value: float
    n_obs: int
    alpha: float
    rejected: bool
    method: str
    horizon: Literal["anytime-valid"] = "anytime-valid"
    history: tuple[float, ...] = ()
    stopping_time: int | None = None
    log_e_value: float = 0.0
    max_log_e_value: float = 0.0
    bound_touch_warning: bool = False
    null_assumption: str | None = None
    variance_bound: float | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "alpha": self.alpha,
            "bound_touch_warning": self.bound_touch_warning,
            "e_value": self.e_value if math.isfinite(self.e_value) else None,
            "history": [v if math.isfinite(v) else None for v in self.history],
            "horizon": self.horizon,
            "log_e_value": self.log_e_value,
            "max_e_value": self.max_e_value if math.isfinite(self.max_e_value) else None,
            "max_log_e_value": self.max_log_e_value,
            "method": self.method,
            "n_obs": self.n_obs,
            "rejected": self.rejected,
            "stopping_time": self.stopping_time,
        }
        if self.null_assumption is not None:
            out["null_assumption"] = self.null_assumption
        if self.variance_bound is not None:
            out["variance_bound"] = self.variance_bound
        return out


class EProcess:
    """Anytime-valid bounded paired e-process (GRAPA betting or Empirical-Bernstein).

    Tests the one-sided null ``H_0: E[d_t | F_{t-1}] <= mu0`` for bounded paired differences
    ``d_t in [low, high]`` mapped to ``x_t = (d_t - low) / (high - low) in [0, 1]`` with null mean
    ``m_0 = (mu0 - low) / (high - low) in (0, 1)``.

    Every step uses a strictly predictable betting parameter ``lam_t`` computed solely from
    ``x_1, ..., x_{t-1}``, yielding an exact nonnegative supermartingale under ``H_0``. By Ville's
    inequality, ``P_{H_0}(sup_t M_t >= 1 / alpha) <= alpha`` under arbitrary optional stopping.
    """

    def __init__(
        self,
        *,
        method: Literal["grapa", "empirical_bernstein"] = "grapa",
        alpha: float = 0.05,
        mu0: float = 0.0,
        low: float = -1.0,
        high: float = 1.0,
        c: float = 0.75,
        record_history: bool = True,
    ) -> None:
        if method not in ("grapa", "empirical_bernstein"):
            raise _invalid(
                f"method must be 'grapa' or 'empirical_bernstein', got {method!r}",
            )
        self._method: Literal["grapa", "empirical_bernstein"] = method
        self._alpha = _open_unit_float(alpha, "alpha")
        self._low = _finite_float(low, "low")
        self._high = _finite_float(high, "high")
        if self._low >= self._high:
            raise _invalid(f"low must be strictly < high, got low={self._low}, high={self._high}")
        self._mu0 = _finite_float(mu0, "mu0")
        if not (self._low < self._mu0 < self._high):
            raise _invalid(
                f"mu0 must lie strictly in (low, high)=({self._low}, {self._high}), "
                f"got {self._mu0}",
            )
        self._c = _open_unit_float(c, "c")
        if not isinstance(record_history, bool):
            raise _invalid(f"record_history must be a bool, got {type(record_history).__name__}")
        self._record_history = record_history

        self._span = self._high - self._low
        if not (math.isfinite(self._span) and self._span > 0.0):
            raise _invalid(
                f"high - low must be finite and positive, got span={self._span!r} "
                f"for low={self._low!r}, high={self._high!r}",
            )
        self._m0 = (self._mu0 - self._low) / self._span
        if not (0.0 < self._m0 < 1.0):
            raise _invalid(
                f"normalized null mean m0=(mu0 - low)/(high - low) must lie strictly in (0, 1) "
                f"in float64 precision, got {self._m0!r}",
            )
        self._lam_cap = 0.0
        if self._method == "grapa":
            lam_cap = self._c / self._m0
            if not (math.isfinite(lam_cap) and lam_cap > 0.0):
                raise _invalid(
                    f"c / m0 must be finite and positive for grapa, got {lam_cap!r}",
                )
            while lam_cap * self._m0 >= 1.0:
                lam_cap = math.nextafter(lam_cap, 0.0)
            if not (lam_cap > 0.0):
                raise _invalid(
                    f"grapa betting cap underflowed for c={self._c!r}, m0={self._m0!r}",
                )
            self._lam_cap = lam_cap

        self._threshold = 1.0 / self._alpha
        self._log_threshold = -math.log(self._alpha)

        # Online sufficient statistics (Welford + Neumaier log-wealth)
        self._n = 0
        self._mean_x = 0.0
        self._m2_x = 0.0
        self._log_e = 0.0
        self._log_e_comp = 0.0  # Neumaier compensation term
        self._max_log_e = 0.0
        self._e_value = 1.0
        self._max_e_value = 1.0
        self._stopping_time: int | None = None
        self._history: list[float] = []
        self._min_d: float | None = None
        self._max_d: float | None = None

    def _bound_touch_warning(self) -> bool:
        """True when sample extrema match ``low`` or ``high`` within ``1e-12 * span`` on ``n >= 4``
        non-constant samples — flagging potential data-dependent bound leakage."""
        if self._n < 4 or self._min_d is None or self._max_d is None:
            return False
        if self._max_d <= self._min_d:
            return False
        tol = 1e-12 * self._span
        return abs(self._min_d - self._low) <= tol or abs(self._max_d - self._high) <= tol

    def _predictable_stats(self) -> tuple[float, float]:
        """Prior-anchored predictable mean and variance from ``x_1 .. x_{t-1}``."""
        prior_var = 0.25  # Popoviciu upper bound on [0, 1]
        if self._n == 0:
            return self._m0, prior_var
        mu_hat = (self._m0 + self._n * self._mean_x) / (self._n + 1)
        # Parallel variance identity: sum_i (x_i - mu_hat)^2 = M2 + n * (mean_x - mu_hat)^2 >= 0
        diff = self._mean_x - mu_hat
        ss = self._m2_x + self._n * diff * diff
        v_hat = (prior_var + ss) / (self._n + 1)
        return mu_hat, v_hat

    def _add_log_wealth(self, inc: float) -> None:
        # Neumaier compensated summation for log-wealth
        t = self._log_e + inc
        if abs(self._log_e) >= abs(inc):
            self._log_e_comp += (self._log_e - t) + inc
        else:
            self._log_e_comp += (inc - t) + self._log_e
        self._log_e = t

    def _is_rejected(self) -> bool:
        if math.isfinite(self._threshold):
            return self._max_e_value >= self._threshold
        return self._max_log_e >= self._log_threshold

    def update(self, delta: float) -> EProcessState:
        """Ingest one paired difference ``delta in [low, high]`` and return updated state."""
        d = _finite_float(delta, "delta")
        if not (self._low <= d <= self._high):
            raise _invalid(
                f"delta={d} lies outside declared bounds [{self._low}, {self._high}]",
                hint="rescale or declare wider [low, high] bounds before running the e-process",
            )
        x = (d - self._low) / self._span
        # Clamp tiny float rounding noise to [0, 1]
        x = min(1.0, max(0.0, x))

        mu_hat, v_hat = self._predictable_stats()
        gap = mu_hat - self._m0

        if self._method == "grapa":
            if gap <= 0.0:
                lam = 0.0
            else:
                denom = v_hat + gap * gap
                lam = min(self._lam_cap, gap / denom) if denom > 0.0 else self._lam_cap
            # lam <= self._lam_cap guarantees lam * (x - m0) >= -(lam_cap * m0) > -1 in IEEE-754
            log_inc = math.log1p(lam * (x - self._m0))
        else:
            # Empirical-Bernstein psi_E supermartingale (Waudby-Smith & Ramdas Prop. 2):
            # Exact log-growth maximizer of lam*gap - psi_E(lam)*v_hat is gap / (v_hat + gap)
            lam = 0.0 if gap <= 0.0 else min(self._c, gap / (v_hat + gap))
            resid = x - mu_hat
            log_inc = lam * (x - self._m0) - _psi_e(lam) * (resid * resid)

        self._add_log_wealth(log_inc)
        cur_log_e = (self._log_e + self._log_e_comp) + 0.0
        self._e_value = _safe_exp(cur_log_e)

        # Welford update AFTER computing predictable factor
        self._n += 1
        if self._min_d is None or d < self._min_d:
            self._min_d = d
        if self._max_d is None or d > self._max_d:
            self._max_d = d
        delta_w = x - self._mean_x
        self._mean_x += delta_w / self._n
        delta_w2 = x - self._mean_x
        self._m2_x += delta_w * delta_w2

        if cur_log_e > self._max_log_e:
            self._max_log_e = cur_log_e
        if self._e_value > self._max_e_value:
            self._max_e_value = self._e_value
        crossed = (
            self._e_value >= self._threshold
            if math.isfinite(self._threshold)
            else cur_log_e >= self._log_threshold
        )
        if self._stopping_time is None and crossed:
            self._stopping_time = self._n
        if self._record_history:
            self._history.append(self._e_value)

        return self.state

    def update_many(self, deltas: Sequence[float]) -> EProcessState:
        """Ingest a sequence of paired differences in order."""
        vals = _float_sequence(deltas, "deltas", non_empty=False)
        for d in vals:
            self.update(d)
        return self.state

    @property
    def state(self) -> EProcessState:
        return EProcessState(
            e_value=self._e_value,
            max_e_value=self._max_e_value,
            n_obs=self._n,
            alpha=self._alpha,
            rejected=self._is_rejected(),
            method=self._method,
            horizon="anytime-valid",
            log_e_value=(self._log_e + self._log_e_comp) + 0.0,
            max_log_e_value=self._max_log_e + 0.0,
            bound_touch_warning=self._bound_touch_warning(),
        )

    def result(self, *, record_history: bool | None = None) -> EProcessResult:
        keep_hist = self._record_history if record_history is None else record_history
        return EProcessResult(
            e_value=self._e_value,
            max_e_value=self._max_e_value,
            n_obs=self._n,
            alpha=self._alpha,
            rejected=self._is_rejected(),
            method=self._method,
            horizon="anytime-valid",
            history=tuple(self._history) if keep_hist else (),
            stopping_time=self._stopping_time,
            log_e_value=(self._log_e + self._log_e_comp) + 0.0,
            max_log_e_value=self._max_log_e + 0.0,
            bound_touch_warning=self._bound_touch_warning(),
        )


def grapa_eprocess(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    mu0: float = 0.0,
    low: float = -1.0,
    high: float = 1.0,
    c: float = 0.75,
    record_history: bool = True,
) -> EProcessResult:
    """Run an anytime-valid GRAPA betting e-process on bounded paired differences ``deltas``."""
    proc = EProcess(
        method="grapa",
        alpha=alpha,
        mu0=mu0,
        low=low,
        high=high,
        c=c,
        record_history=record_history,
    )
    proc.update_many(deltas)
    return proc.result(record_history=record_history)


def paired_eb_eprocess(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    mu0: float = 0.0,
    low: float = -1.0,
    high: float = 1.0,
    c: float = 0.75,
    record_history: bool = True,
) -> EProcessResult:
    """Run an anytime-valid paired Empirical-Bernstein ``psi_E`` e-process on ``deltas``."""
    proc = EProcess(
        method="empirical_bernstein",
        alpha=alpha,
        mu0=mu0,
        low=low,
        high=high,
        c=c,
        record_history=record_history,
    )
    proc.update_many(deltas)
    return proc.result(record_history=record_history)


def self_normalized_eprocess(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    scale_prior: float = 1.0,
    variance_bound: float | None = None,
    mu0: float = 0.0,
    c: float = 0.75,
    record_history: bool = True,
) -> EProcessResult:
    """Unbounded / heavy-tailed sequential e-process with explicit Bahadur-Savage null separation.

    Requires NO caller-supplied ``[low, high]`` bounds, with two statistically exact regimes:

    1. **Asymmetric heavy-tailed mean null** (``variance_bound is not None`` —
       ``method="catoni_variance_bounded"``):
       Implements the exact Wang-Ramdas (2023) Catoni heavy-tailed e-process with
       ``psi_C(y) = log(1 + y + y^2/2)`` for ``y >= 0`` and ``-log(1 - y + y^2/2)`` for
       ``y < 0``, and log-increment ``psi_C(lam_t * (X_t - mu0)) - 0.5 * lam_t^2 * v`` for
       strictly ``F_{t-1}``-predictable ``lam_t >= 0``. Because ``exp(psi_C(y)) <= 1 + y + y^2/2``
       for all ``y in R``, ``E[E_t | F_{t-1}] <= E_{t-1}`` holds for **all** asymmetric
       heavy-tailed distributions satisfying ``E[X_t - mu0 | F_{t-1}] <= 0`` and
       ``E[(X_t - mu0)^2 | F_{t-1}] <= variance_bound``.

    2. **Conditional symmetry null** (``variance_bound is None`` —
       ``method="self_normalized_symmetric"``):
       By Bahadur-Savage (1956), no nontrivial valid test exists for arbitrary asymmetric
       unbounded distributions with unknown variance/support. Without ``variance_bound``, this
       branch tests the **conditional symmetry null**
       ``H_0^{sym}: (Delta_t - mu0) | F_{t-1} =^d -(Delta_t - mu0)`` (e.g., exchangeable paired
       swaps, symmetric heavy-tailed ``t(2)``, or Cauchy differences with infinite variance) via
       the odd self-normalized influence function ``phi(y) = y / sqrt(1 + y^2) in (-1, 1)`` and
       strictly predictable GRAPA betting. For asymmetric unbounded nulls, pass
       ``variance_bound=...``.
    """
    a = _open_unit_float(alpha, "alpha")
    s_prior = _positive_float(scale_prior, "scale_prior")
    v_bound = None if variance_bound is None else _positive_float(variance_bound, "variance_bound")
    m0 = _finite_float(mu0, "mu0")
    c_cap = _open_unit_float(c, "c")
    if not isinstance(record_history, bool):
        raise _invalid(f"record_history must be a bool, got {type(record_history).__name__}")
    vals = _float_sequence(deltas, "deltas", non_empty=False)

    threshold = 1.0 / a
    log_threshold = -math.log(a)

    log_e = 0.0
    log_e_comp = 0.0
    max_log_e = 0.0
    e_val = 1.0
    max_e_val = 1.0
    stopping_time: int | None = None
    history: list[float] = []

    if v_bound is not None:
        # Exact Wang-Ramdas (2023) Catoni heavy-tailed mean e-process:
        # lam_t = lv_t / sqrt(v), with strictly F_{t-1}-measurable lv_t in [0, c_cap].
        sqrt_v = math.sqrt(v_bound)
        mean_x = 0.0
        for t, raw_d in enumerate(vals):
            x = (raw_d - m0) + 0.0
            if not math.isfinite(x):
                raise _invalid(f"deltas[{t}] - mu0 overflowed float64")

            # Prior-shrunk predictable empirical mean from x_0 .. x_{t-1}
            if t == 0:
                lv = 0.0
            else:
                mu_hat = mean_x * (t / (t + 1))
                if mu_hat <= 0.0:
                    lv = 0.0
                elif mu_hat >= c_cap * sqrt_v:
                    lv = c_cap
                else:
                    lv = mu_hat / sqrt_v

            inc = _psi_catoni_scaled(lv, x, sqrt_v) - 0.5 * lv * lv

            # Neumaier compensated summation
            new_log = log_e + inc
            if abs(log_e) >= abs(inc):
                log_e_comp += (log_e - new_log) + inc
            else:
                log_e_comp += (inc - new_log) + log_e
            log_e = new_log

            cur_log_e = (log_e + log_e_comp) + 0.0
            e_val = _safe_exp(cur_log_e)
            if cur_log_e > max_log_e:
                max_log_e = cur_log_e
            if e_val > max_e_val:
                max_e_val = e_val
            crossed = e_val >= threshold if math.isfinite(threshold) else cur_log_e >= log_threshold
            if stopping_time is None and crossed:
                stopping_time = t + 1
            if record_history:
                history.append(e_val)

            # Update predictable running mean AFTER computing step t factor
            # Overflow-free convex combination avoids (x - mean_x) -> ±inf / NaN on ±1e308 swings
            mean_x = mean_x * (t / (t + 1)) + x / (t + 1)
            if not math.isfinite(mean_x):
                mean_x = math.copysign(sys.float_info.max, x)

        rejected = (
            max_e_val >= threshold if math.isfinite(threshold) else max_log_e >= log_threshold
        )
        return EProcessResult(
            e_value=e_val,
            max_e_value=max_e_val,
            n_obs=len(vals),
            alpha=a,
            rejected=rejected,
            method="catoni_variance_bounded",
            horizon="anytime-valid",
            history=tuple(history) if record_history else (),
            stopping_time=stopping_time,
            log_e_value=(log_e + log_e_comp) + 0.0,
            max_log_e_value=max_log_e + 0.0,
            bound_touch_warning=False,
            null_assumption="mean_le_mu0_variance_bounded",
            variance_bound=v_bound,
        )

    # Conditional symmetry branch (variance_bound is None):
    # Two-heap online median of |x_1..x_{t-1}| in O(n log n)
    lo_heap: list[float] = []  # max-heap via negated values
    hi_heap: list[float] = []  # min-heap
    sum_phi = 0.0
    sum_phi2 = 0.25  # prior variance anchor on [-1, 1]

    for t, raw_d in enumerate(vals):
        x = (raw_d - m0) + 0.0
        if not math.isfinite(x):
            raise _invalid(f"deltas[{t}] - mu0 overflowed float64")

        if t == 0:
            s_t = s_prior
        else:
            if len(lo_heap) > len(hi_heap):
                med = -lo_heap[0]
            else:
                a_m = -lo_heap[0]
                b_m = hi_heap[0]
                med = a_m + 0.5 * (b_m - a_m)
            # Gaussian consistency factor ~1.4826, overflow-safe
            rob = sys.float_info.max if med > sys.float_info.max / 1.4826 else 1.4826 * med
            w_prior = 1.0 / (t + 1)
            w_obs = t / (t + 1)
            s_t = w_prior * s_prior + w_obs * rob
            if not (math.isfinite(s_t) and s_t > 0.0):
                s_t = s_prior

        # Overflow-safe y = x / s_t and phi(y) = y / sqrt(1 + y^2) in (-1, 1)
        ax = abs(x)
        if ax == 0.0:
            phi = 0.0
        elif ax > 1e150 * s_t:
            phi = math.copysign(1.0, x)
        else:
            y = x / s_t
            phi = y / math.hypot(1.0, y)

        mu_p = sum_phi / (t + 1)
        v_p = sum_phi2 / (t + 1)
        gamma = 0.0 if mu_p <= 0.0 else min(c_cap, mu_p / (v_p + mu_p * mu_p))
        inc = math.log1p(gamma * phi)

        # Neumaier compensated summation
        new_log = log_e + inc
        if abs(log_e) >= abs(inc):
            log_e_comp += (log_e - new_log) + inc
        else:
            log_e_comp += (inc - new_log) + log_e
        log_e = new_log

        cur_log_e = (log_e + log_e_comp) + 0.0
        e_val = _safe_exp(cur_log_e)
        if cur_log_e > max_log_e:
            max_log_e = cur_log_e
        if e_val > max_e_val:
            max_e_val = e_val
        crossed = e_val >= threshold if math.isfinite(threshold) else cur_log_e >= log_threshold
        if stopping_time is None and crossed:
            stopping_time = t + 1
        if record_history:
            history.append(e_val)

        # Update predictable statistics AFTER computing step t factor
        if not lo_heap or ax <= -lo_heap[0]:
            heapq.heappush(lo_heap, -ax)
        else:
            heapq.heappush(hi_heap, ax)
        if len(lo_heap) > len(hi_heap) + 1:
            heapq.heappush(hi_heap, -heapq.heappop(lo_heap))
        elif len(hi_heap) > len(lo_heap):
            heapq.heappush(lo_heap, -heapq.heappop(hi_heap))
        sum_phi += phi
        sum_phi2 += phi * phi

    rejected = max_e_val >= threshold if math.isfinite(threshold) else max_log_e >= log_threshold
    return EProcessResult(
        e_value=e_val,
        max_e_value=max_e_val,
        n_obs=len(vals),
        alpha=a,
        rejected=rejected,
        method="self_normalized_symmetric",
        horizon="anytime-valid",
        history=tuple(history) if record_history else (),
        stopping_time=stopping_time,
        log_e_value=(log_e + log_e_comp) + 0.0,
        max_log_e_value=max_log_e + 0.0,
        bound_touch_warning=False,
        null_assumption="conditional_symmetry",
        variance_bound=None,
    )


def combine_evalues_mixture(
    e_values: Sequence[float],
    weights: Sequence[float] | None = None,
) -> float:
    """Combine arbitrarily dependent e-values via convex mixture.

    Matches Lean ``Formal.Stats.AnytimeEValue.evalue_markov_and_mixture``.
    If ``weights`` is omitted, uses uniform weights ``1 / K``. When supplied, weights must be
    nonnegative finite floats summing to ``1`` (within ``1e-9``).
    """
    es = _float_sequence(e_values, "e_values", non_empty=True, non_negative=True)
    k = len(es)
    if weights is None:
        max_e = max(es)
        if max_e == 0.0:
            return 0.0
        scale = _pow2_scale(max_e)
        return min(sys.float_info.max, (math.fsum(e / scale for e in es) / k) * scale) + 0.0
    ws = _float_sequence(weights, "weights", non_empty=True, non_negative=True)
    if len(ws) != k:
        raise _invalid(f"weights length ({len(ws)}) must match e_values length ({k})")
    w_sum = math.fsum(ws)
    if abs(w_sum - 1.0) > 1e-9:
        raise _invalid(
            f"convex mixture weights must sum to 1.0 (got {w_sum!r})",
            hint="normalize weights so sum(weights) == 1 before combining e-values",
        )
    active = [(w, e) for w, e in zip(ws, es, strict=True) if w > 0.0]
    if not active:
        return 0.0
    max_e = max(e for _, e in active)
    if max_e == 0.0:
        return 0.0
    scale = _pow2_scale(max_e)
    return (
        min(
            sys.float_info.max,
            math.fsum(w * (e / scale) for w, e in active) * scale,
        )
        + 0.0
    )


def combine_evalues_product(e_values: Sequence[float]) -> float:
    """Combine independent or sequentially conditional e-values by product.

    Valid ONLY under independence or sequential conditional validity (``E[E_t | F_{t-1}] <= 1``);
    multiplying positively correlated e-values can violate ``E[prod E_k] <= 1``
    (Lean ``ebonf_fwer_and_ebh_power`` part c).
    """
    es = _float_sequence(e_values, "e_values", non_empty=True, non_negative=True)
    log_terms: list[float] = []
    for e in es:
        if e == 0.0:
            return 0.0
        log_terms.append(math.log(e))
    return _safe_exp(math.fsum(log_terms))


@dataclass(frozen=True)
class BootstrapCIResult:
    """Fixed-horizon percentile bootstrap confidence interval.

    Explicitly tagged ``horizon="fixed-horizon"`` and ``anytime_valid=False``: MUST NOT be used
    to trigger anytime-valid commit acceptance under optional stopping.
    """

    estimate: float
    lower: float
    upper: float
    alpha: float
    n_obs: int
    n_resamples: int
    seed: int
    horizon: Literal["fixed-horizon"] = "fixed-horizon"
    anytime_valid: Literal[False] = False

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "anytime_valid": self.anytime_valid,
            "estimate": self.estimate,
            "horizon": self.horizon,
            "lower": self.lower,
            "n_obs": self.n_obs,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
            "upper": self.upper,
        }


def fixed_horizon_bootstrap_ci(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> BootstrapCIResult:
    """Compute a deterministic fixed-horizon percentile bootstrap CI for the mean of ``deltas``.

    WARNING: This interval is ``horizon="fixed-horizon"`` only and is NOT valid under optional
    stopping. Never use it to gate sequential commits; use :func:`grapa_eprocess` or
    :func:`paired_eb_eprocess` instead.
    """
    vals = _float_sequence(deltas, "deltas", non_empty=True)
    a = _open_unit_float(alpha, "alpha")
    b = _int_value(n_resamples, "n_resamples", min_value=1)
    s = _int_value(seed, "seed")

    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    estimate = (math.fsum(vals) / n) + 0.0

    rng = np.random.default_rng(s)
    # Chunk resamples so memory remains bounded even for large n or n_resamples
    chunk = max(1, min(b, max(1, 2_000_000 // max(1, n))))
    means = np.empty(b, dtype=np.float64)
    pos = 0
    while pos < b:
        m = min(chunk, b - pos)
        idx = rng.integers(0, n, size=(m, n))
        means[pos : pos + m] = arr[idx].mean(axis=1)
        pos += m

    lower = float(np.quantile(means, a / 2.0)) + 0.0
    upper = float(np.quantile(means, 1.0 - a / 2.0)) + 0.0
    return BootstrapCIResult(
        estimate=estimate,
        lower=lower,
        upper=upper,
        alpha=a,
        n_obs=n,
        n_resamples=b,
        seed=s,
        horizon="fixed-horizon",
        anytime_valid=False,
    )


# ------------------------------------------------------------------ Section 2: Batch & Online FDR


@dataclass(frozen=True)
class EBHResult:
    """Result of Wang-Ramdas (2022) e-BH under arbitrary dependence."""

    rejected_indices: tuple[int, ...]
    k_star: int
    n_hypotheses: int
    alpha: float
    threshold: float
    fdr_bound: float
    dependence: Literal["arbitrary"] = "arbitrary"

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "dependence": self.dependence,
            "fdr_bound": self.fdr_bound,
            "k_star": self.k_star,
            "n_hypotheses": self.n_hypotheses,
            "rejected_indices": list(self.rejected_indices),
            "threshold": self.threshold,
        }


def e_bh(e_values: Sequence[float], alpha: float = 0.05) -> EBHResult:
    """Wang-Ramdas (2022) e-BH procedure controlling ``FDR <= alpha`` under arbitrary dependence.

    Corresponds to Lean ``Formal.Stats.AnytimeEValue.ebh_fdr_arbitrary_dep``.
    """
    es = _float_sequence(e_values, "e_values", non_empty=True, non_negative=True)
    a = _open_unit_float(alpha, "alpha")
    k_total = len(es)

    order = sorted(range(k_total), key=lambda idx: (-es[idx], idx))
    k_star = 0
    for rank in range(k_total, 0, -1):
        thresh = k_total / (a * rank)
        if es[order[rank - 1]] >= thresh:
            k_star = rank
            break

    if k_star == 0:
        return EBHResult(
            rejected_indices=(),
            k_star=0,
            n_hypotheses=k_total,
            alpha=a,
            threshold=(k_total / a) + 0.0,
            fdr_bound=a,
            dependence="arbitrary",
        )

    rejected = tuple(sorted(order[:k_star]))
    return EBHResult(
        rejected_indices=rejected,
        k_star=k_star,
        n_hypotheses=k_total,
        alpha=a,
        threshold=(k_total / (a * k_star)) + 0.0,
        fdr_bound=a,
        dependence="arbitrary",
    )


@dataclass(frozen=True)
class EBonferroniResult:
    """Result of e-Bonferroni controlling ``FWER <= alpha`` under arbitrary dependence."""

    rejected_indices: tuple[int, ...]
    n_rejected: int
    n_hypotheses: int
    alpha: float
    threshold: float
    fwer_bound: float
    dependence: Literal["arbitrary"] = "arbitrary"

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "dependence": self.dependence,
            "fwer_bound": self.fwer_bound,
            "n_hypotheses": self.n_hypotheses,
            "n_rejected": self.n_rejected,
            "rejected_indices": list(self.rejected_indices),
            "threshold": self.threshold,
        }


def e_bonferroni(e_values: Sequence[float], alpha: float = 0.05) -> EBonferroniResult:
    """e-Bonferroni procedure rejecting ``e_k >= K / alpha`` (Lean ``ebonf_fwer_and_ebh_power``)."""
    es = _float_sequence(e_values, "e_values", non_empty=True, non_negative=True)
    a = _open_unit_float(alpha, "alpha")
    k_total = len(es)
    thresh = (k_total / a) + 0.0
    rejected = tuple(i for i, e in enumerate(es) if e >= thresh)
    return EBonferroniResult(
        rejected_indices=rejected,
        n_rejected=len(rejected),
        n_hypotheses=k_total,
        alpha=a,
        threshold=thresh,
        fwer_bound=a,
        dependence="arbitrary",
    )


@dataclass(frozen=True)
class EClosureResult:
    """Exact ``O(K log K)`` closed-testing result with arithmetic-mean e-value merger."""

    closed_e_values: tuple[float, ...]
    rejected_indices: tuple[int, ...]
    n_hypotheses: int
    alpha: float
    threshold: float
    fwer_bound: float
    dependence: Literal["arbitrary"] = "arbitrary"

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "closed_e_values": list(self.closed_e_values),
            "dependence": self.dependence,
            "fwer_bound": self.fwer_bound,
            "n_hypotheses": self.n_hypotheses,
            "rejected_indices": list(self.rejected_indices),
            "threshold": self.threshold,
        }


def e_closure(e_values: Sequence[float], alpha: float = 0.05) -> EClosureResult:
    """Exact ``O(K log K)`` e-closure (closed testing with arithmetic-mean intersection e-values).

    For every hypothesis ``i``, computes the exact closed e-value
    ``e_i^{closed} = min_{I ni i} (1 / |I|) sum_{j in I} e_j`` over all ``2^{K-1}`` subsets
    containing ``i`` via sorted prefix sums and unimodal binary search, and rejects all ``i`` with
    ``e_i^{closed} >= 1 / alpha``. Strictly dominates :func:`e_bonferroni` while guaranteeing
    ``FWER <= alpha`` under arbitrary dependence.
    """
    es = _float_sequence(e_values, "e_values", non_empty=True, non_negative=True)
    a = _open_unit_float(alpha, "alpha")
    k_total = len(es)
    max_e = max(es)
    if max_e == 0.0:
        inv_a = 1.0 / a
        thresh = ((k_total + 1) * inv_a) + 0.0 if math.isfinite(inv_a) else math.inf
        return EClosureResult(
            closed_e_values=tuple(0.0 for _ in range(k_total)),
            rejected_indices=(),
            n_hypotheses=k_total,
            alpha=a,
            threshold=thresh,
            fwer_bound=a,
            dependence="arbitrary",
        )

    # Downscale only when max_e > 2**512 (keeping 1 <= scale <= 2**512) so 1/scale >= 2**-512
    # stays normal with full 53-bit precision and max_e/scale <= 2**512 never overflows prefix sums.
    _, exp = math.frexp(max_e)
    scale = math.ldexp(1.0, max(0, exp - 512))
    order = sorted(range(k_total), key=lambda idx: (es[idx], idx))
    sorted_scaled = [es[idx] / scale for idx in order]
    prefix_scaled = [0.0] * (k_total + 1)
    running = 0.0
    comp = 0.0
    for i, val in enumerate(sorted_scaled):
        t = running + val
        if abs(running) >= abs(val):
            comp += (running - t) + val
        else:
            comp += (val - t) + running
        running = t
        prefix_scaled[i + 1] = running + comp

    closed_scaled = [0.0] * k_total
    for pos, orig_idx in enumerate(order):
        e_i = sorted_scaled[pos]
        # Minimize g(m) = (e_i + prefix[m]) / (m + 1) over m in [0, pos].
        # Predicate sorted_scaled[m] <= g(m) is monotone True..True False..False.
        lo = 0
        hi = pos
        while lo < hi:
            mid = (lo + hi) // 2
            g_mid = (e_i + prefix_scaled[mid]) / (mid + 1)
            if sorted_scaled[mid] <= g_mid:
                lo = mid + 1
            else:
                hi = mid
        closed_scaled[orig_idx] = (e_i + prefix_scaled[lo]) / (lo + 1)

    # Exact scaled threshold: 1 / (a * scale) without intermediate 1/a overflow
    prod_a_scale = a * scale
    scaled_inv_alpha = (1.0 / prod_a_scale) if prod_a_scale > 0.0 else math.inf

    # Exact rejection threshold from below-1/alpha pool U
    u_count = bisect.bisect_left(sorted_scaled, scaled_inv_alpha)
    u_sum_scaled = prefix_scaled[u_count]
    if math.isfinite(scaled_inv_alpha):
        raw_thresh_scaled = max(
            scaled_inv_alpha,
            (u_count + 1) * scaled_inv_alpha - u_sum_scaled,
        )
        thresh = (raw_thresh_scaled * scale) + 0.0
    else:
        thresh = math.inf

    closed = [min(sys.float_info.max, val * scale) + 0.0 for val in closed_scaled]
    rejected = tuple(i for i in range(k_total) if closed_scaled[i] >= scaled_inv_alpha)

    return EClosureResult(
        closed_e_values=tuple(closed),
        rejected_indices=rejected,
        n_hypotheses=k_total,
        alpha=a,
        threshold=thresh,
        fwer_bound=a,
        dependence="arbitrary",
    )


def _default_discount(j: int) -> float:
    # sum_{j=1}^inf 1 / j^1.5 = zeta(1.5) ~= 2.61237535 -> 0.382793 * zeta(1.5) < 1 strictly
    return 0.382793 / (j * math.sqrt(j))


@dataclass(frozen=True)
class OnlineStepResult:
    """Single step outcome from :class:`OnlineEController`."""

    step: int
    e_value: float
    alpha_t: float
    threshold: float
    rejected: bool
    payout: float
    wealth: float
    n_rejections: int

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha_t": self.alpha_t,
            "e_value": self.e_value,
            "n_rejections": self.n_rejections,
            "payout": self.payout,
            "rejected": self.rejected,
            "step": self.step,
            "threshold": self.threshold,
            "wealth": self.wealth,
        }


class OnlineEController:
    """Online e-value FDR controller implementing ``e-GAI``, ``e-LOND``, and ``e-LORD`` with
    amortized ``O(log t)`` incremental ``e-closure``.

    - ``method="e-gai"`` (default) and ``method="e-lond"`` enforce the exact harmonic wealth
      invariant ``sum_{i <= t} alpha_i / (R_{i-1} + 1) <= w0 <= alpha``, guaranteeing
      ``FDR(T) <= alpha`` for all stopping times under **arbitrary sequential dependence**
      (``dependence="arbitrary_sequential"``).
    - ``method="e-lord"`` implements classical LORD++ wealth dynamics maintaining
      ``sum_{i <= t} alpha_i + W_t <= alpha * max(1, R_t)``, guaranteeing ``FDR(T) <= alpha``
      under independence / PRDS (``dependence="independent_or_prds_mfdr"``).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        w0: float | None = None,
        method: Literal["e-gai", "e-lond", "e-lord"] = "e-gai",
        discount: Callable[[int], float] | None = None,
    ) -> None:
        if method not in ("e-gai", "e-lond", "e-lord"):
            raise _invalid(f"method must be 'e-gai', 'e-lond', or 'e-lord', got {method!r}")
        self._alpha = _open_unit_float(alpha, "alpha")
        default_w0 = (self._alpha / 2.0) if method == "e-lord" else self._alpha
        self._w0 = default_w0 if w0 is None else _positive_float(w0, "w0")
        if self._w0 > self._alpha:
            raise _invalid(f"w0 ({self._w0}) must satisfy 0 < w0 <= alpha ({self._alpha})")
        self._method: Literal["e-gai", "e-lond", "e-lord"] = method
        self._discount: Callable[[int], float] = _default_discount if discount is None else discount

        self._wealth = self._w0
        self._step = 0
        self._n_rejections = 0
        self._total_alpha_spent = 0.0
        self._spent_comp = 0.0
        self._harmonic_spent = 0.0
        self._harmonic_comp = 0.0
        self._rejected_indices: list[int] = []
        self._history: list[OnlineStepResult] = []

        # e-LORD tranches: list of (start_step, amount)
        self._tranches: list[tuple[int, float]] = [(0, self._w0)]
        # e-GAI step offset and cumulative discount mass since last rejection
        self._gai_offset = 0
        self._gai_gamma_used = 0.0

        # Online amortized O(log t) e-closure maintenance (min-heap + overflow-safe deficit)
        self._inv_alpha = 1.0 / self._alpha
        self._u_count = 0
        self._u_deficit = 0.0
        self._u_deficit_comp = 0.0
        self._above: list[tuple[float, int]] = []  # min-heap of (e_val, 0-based index)

    def _gamma(self, j: int) -> float:
        g = _nonneg_float(self._discount(j), f"discount({j})")
        if g > 1.0:
            raise _invalid(f"discount({j}) must be <= 1.0, got {g!r}")
        return g

    def _add_spent(self, amount: float) -> None:
        t = self._total_alpha_spent + amount
        if abs(self._total_alpha_spent) >= abs(amount):
            self._spent_comp += (self._total_alpha_spent - t) + amount
        else:
            self._spent_comp += (amount - t) + self._total_alpha_spent
        self._total_alpha_spent = t

    def _add_harmonic_spent(self, amount: float) -> None:
        t = self._harmonic_spent + amount
        if abs(self._harmonic_spent) >= abs(amount):
            self._harmonic_comp += (self._harmonic_spent - t) + amount
        else:
            self._harmonic_comp += (amount - t) + self._harmonic_spent
        self._harmonic_spent = t

    def _add_u_deficit(self, deficit_inc: float) -> None:
        t = self._u_deficit + deficit_inc
        if abs(self._u_deficit) >= abs(deficit_inc):
            self._u_deficit_comp += (self._u_deficit - t) + deficit_inc
        else:
            self._u_deficit_comp += (deficit_inc - t) + self._u_deficit
        self._u_deficit = t

    def _current_deficit(self) -> float:
        return self._u_deficit + self._u_deficit_comp

    def _prune_above(self) -> None:
        if self._u_count == 0 or not self._above:
            return
        deficit = self._current_deficit()
        alpha = self._alpha
        while self._above and (alpha * self._above[0][0] - 1.0) < deficit:
            heapq.heappop(self._above)

    def next_alpha(self) -> float:
        """Return the exact ``F_{t-1}``-measurable rejection level ``alpha_t`` for the next step
        without mutating controller state."""
        next_step = self._step + 1
        if self._method == "e-lord":
            proposed = math.fsum(
                amount * self._gamma(next_step - start) for start, amount in self._tranches
            )
            return min(1.0, self._wealth, max(0.0, proposed)) + 0.0
        r_mult = self._n_rejections + 1
        if self._method == "e-lond":
            phi = min(self._wealth, max(0.0, self._w0 * self._gamma(next_step)))
            spend = min(1.0, r_mult * phi)
        else:
            # e-GAI: adaptive proportional spend from remaining harmonic budget H_{t-1},
            # multiplied by (R_{t-1} + 1) to buy alpha_t while preserving harmonic invariant.
            k = next_step - self._gai_offset
            g_k = self._gamma(k)
            rem_tail = max(1e-15, 1.0 - self._gai_gamma_used)
            frac = min(0.08, 0.5 * g_k / rem_tail)
            phi = min(self._wealth, max(0.0, self._wealth * frac))
            spend = min(1.0, r_mult * phi)
        while spend > 0.0 and (spend / r_mult) > self._wealth:
            spend = math.nextafter(spend, 0.0)
        return spend + 0.0

    def step(self, e_value: float, *, alpha_t: float | None = None) -> OnlineStepResult:
        """Process one incoming e-value and update wealth, rejections, and online e-closure."""
        e_val = _nonneg_float(e_value, "e_value")
        r_prev = self._n_rejections
        r_mult = r_prev + 1

        if self._method == "e-lord":
            if alpha_t is None:
                spend = self.next_alpha()
            else:
                spend = _nonneg_float(alpha_t, "alpha_t")
                if spend > 1.0:
                    raise _invalid(f"alpha_t ({spend}) must be <= 1.0")
                if spend > self._wealth + 1e-15:
                    raise _invalid(
                        f"alpha_t ({spend}) exceeds current available wealth ({self._wealth})",
                    )
                spend = min(spend, self._wealth)
            harmonic_cost = spend / r_mult
            wealth_deduct = spend
        else:
            if alpha_t is None:
                spend = self.next_alpha()
                if self._method == "e-gai":
                    g_k = self._gamma((self._step + 1) - self._gai_offset)
                    self._gai_gamma_used = min(1.0, self._gai_gamma_used + g_k)
            else:
                spend = _nonneg_float(alpha_t, "alpha_t")
                if spend > 1.0:
                    raise _invalid(f"alpha_t ({spend}) must be <= 1.0")
                if spend / r_mult > self._wealth + 1e-15:
                    raise _invalid(
                        f"alpha_t ({spend}) exceeds current harmonic capacity "
                        f"({r_mult * self._wealth})",
                    )
                spend = min(spend, r_mult * self._wealth)
                while spend > 0.0 and (spend / r_mult) > self._wealth:
                    spend = math.nextafter(spend, 0.0)
            harmonic_cost = spend / r_mult
            wealth_deduct = harmonic_cost

        self._step += 1
        idx = self._step - 1
        threshold = (1.0 / spend) if spend > 0.0 else math.inf
        rejected = spend > 0.0 and e_val >= threshold

        self._add_spent(spend)
        self._add_harmonic_spent(harmonic_cost)
        if self._method == "e-lord":
            self._wealth = max(0.0, self._wealth - wealth_deduct)
        else:
            self._wealth = max(0.0, self._w0 - self.harmonic_alpha_spent)

        payout = 0.0
        if rejected:
            if self._method == "e-lord":
                new_r = self._n_rejections + 1
                target_cap = self._alpha * max(1, new_r)
                raw_payout = (self._alpha - self._w0) if self._n_rejections == 0 else self._alpha
                headroom = max(0.0, target_cap - (self.total_alpha_spent + self._wealth))
                payout = max(0.0, min(raw_payout, headroom))
                if payout > 0.0:
                    self._tranches.append((self._step, payout))
                self._wealth += payout
            elif self._method == "e-gai":
                self._gai_offset = self._step
                self._gai_gamma_used = 0.0
            self._n_rejections += 1
            self._rejected_indices.append(idx)

        # Incremental amortized O(log t) e-closure maintenance (overflow-safe)
        is_below = (e_val < self._inv_alpha) if math.isfinite(self._inv_alpha) else True
        if is_below:
            self._u_count += 1
            self._add_u_deficit(1.0 - self._alpha * e_val)
            self._prune_above()
        elif self._u_count == 0 or (self._alpha * e_val - 1.0) >= self._current_deficit():
            heapq.heappush(self._above, (e_val, idx))

        res = OnlineStepResult(
            step=self._step,
            e_value=e_val,
            alpha_t=spend + 0.0,
            threshold=threshold + 0.0,
            rejected=rejected,
            payout=payout + 0.0,
            wealth=self._wealth + 0.0,
            n_rejections=self._n_rejections,
        )
        self._history.append(res)
        return res

    def update_many(self, e_values: Sequence[float]) -> tuple[OnlineStepResult, ...]:
        es = _float_sequence(e_values, "e_values", non_empty=False, non_negative=True)
        return tuple(self.step(e) for e in es)

    def closure_rejected_indices(self) -> tuple[int, ...]:
        """Return exact closed-testing rejected 0-based indices across observed e-values in
        amortized ``O(log t)`` per step using the maintained deficit and min-heap."""
        self._prune_above()
        if not self._above:
            return ()
        return tuple(sorted(idx for _, idx in self._above))

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def w0(self) -> float:
        return self._w0

    @property
    def method(self) -> Literal["e-gai", "e-lond", "e-lord"]:
        return self._method

    @property
    def dependence(self) -> Literal["arbitrary_sequential", "independent_or_prds_mfdr"]:
        if self._method == "e-lord":
            return "independent_or_prds_mfdr"
        return "arbitrary_sequential"

    @property
    def wealth(self) -> float:
        return self._wealth + 0.0

    @property
    def n_steps(self) -> int:
        return self._step

    @property
    def n_rejections(self) -> int:
        return self._n_rejections

    @property
    def total_alpha_spent(self) -> float:
        return (self._total_alpha_spent + self._spent_comp) + 0.0

    @property
    def harmonic_alpha_spent(self) -> float:
        return (self._harmonic_spent + self._harmonic_comp) + 0.0

    @property
    def rejected_indices(self) -> tuple[int, ...]:
        return tuple(self._rejected_indices)

    @property
    def history(self) -> tuple[OnlineStepResult, ...]:
        return tuple(self._history)

    @property
    def invariant_holds(self) -> bool:
        if self._wealth < -1e-15:
            return False
        if self._method == "e-lord":
            return (
                self.total_alpha_spent + self._wealth
                <= self._alpha * max(1, self._n_rejections) + 1e-12
            )
        return (
            self.harmonic_alpha_spent + self._wealth <= self._w0 + 1e-12
            and self.harmonic_alpha_spent <= self._alpha + 1e-12
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self._alpha,
            "dependence": self.dependence,
            "harmonic_alpha_spent": self.harmonic_alpha_spent,
            "invariant_holds": self.invariant_holds,
            "method": self._method,
            "n_rejections": self._n_rejections,
            "n_steps": self._step,
            "rejected_indices": list(self._rejected_indices),
            "total_alpha_spent": self.total_alpha_spent,
            "w0": self._w0,
            "wealth": self.wealth,
        }


# --------------------------------------------------------------- Section 3: Multi-Fidelity & VoI


@dataclass(frozen=True)
class CascadeStage:
    """One independent screening filter in a sequential cascade."""

    name: str
    cost: float
    pass_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise _invalid("CascadeStage.name must be a non-empty string")
        c = _positive_float(self.cost, "CascadeStage.cost")
        r = _open_unit_float(self.pass_rate, "CascadeStage.pass_rate")
        object.__setattr__(self, "cost", c)
        object.__setattr__(self, "pass_rate", r)

    @property
    def ratio(self) -> float:
        """Smith's cost-per-elimination ratio ``cost / (1 - pass_rate)``."""
        return (self.cost / (1.0 - self.pass_rate)) + 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "cost": self.cost,
            "name": self.name,
            "pass_rate": self.pass_rate,
            "ratio": self.ratio,
        }


@dataclass(frozen=True)
class YieldBounds:
    """Exact multi-stage cascade yield bounds (Lean ``cascade_yield_compounding``)."""

    exact_yield: float
    bottleneck_upper: float
    bernoulli_lower: float
    exponential_upper: float

    def to_json(self) -> dict[str, Any]:
        return {
            "bernoulli_lower": self.bernoulli_lower,
            "bottleneck_upper": self.bottleneck_upper,
            "exact_yield": self.exact_yield,
            "exponential_upper": self.exponential_upper,
        }


@dataclass(frozen=True)
class CascadePlan:
    """Globally optimal sequential screening cascade plan (Smith's Rule / Mitten 1960)."""

    stages: tuple[CascadeStage, ...]
    expected_cost: float
    input_order_cost: float
    cost_vs_input_order: float
    cost_savings: float
    cumulative_pass: tuple[float, ...]
    yield_bounds: YieldBounds

    def to_json(self) -> dict[str, Any]:
        return {
            "cost_savings": self.cost_savings,
            "cost_vs_input_order": self.cost_vs_input_order,
            "cumulative_pass": list(self.cumulative_pass),
            "expected_cost": self.expected_cost,
            "input_order_cost": self.input_order_cost,
            "stages": [s.to_json() for s in self.stages],
            "yield_bounds": self.yield_bounds.to_json(),
        }


def _cascade_expected_cost(stages: Sequence[CascadeStage]) -> float:
    acc = 0.0
    for s in reversed(stages):
        acc = s.cost + s.pass_rate * acc
    return acc + 0.0


def smith_cascade_order(stages: Sequence[CascadeStage]) -> CascadePlan:
    """Compute the globally optimal screening cascade order by ascending ``cost / (1 - pass_rate)``.

    Corresponds to Lean ``Formal.Stats.MultiFidelity.smith_cascade_optimality`` and
    ``cascade_yield_compounding``.
    """
    if isinstance(stages, str | bytes) or not isinstance(stages, Sequence):
        raise _invalid(f"stages must be a sequence of CascadeStage, got {type(stages).__name__}")
    stage_list = list(stages)
    if not stage_list:
        raise _invalid("stages must be non-empty")
    for idx, st in enumerate(stage_list):
        if not isinstance(st, CascadeStage):
            raise _invalid(f"stages[{idx}] must be a CascadeStage, got {type(st).__name__}")

    input_cost = _cascade_expected_cost(stage_list)
    ordered = tuple(sorted(stage_list, key=lambda s: s.ratio))
    opt_cost = _cascade_expected_cost(ordered)

    cum_pass: list[float] = []
    prod = 1.0
    for st in ordered:
        prod *= st.pass_rate
        cum_pass.append(prod + 0.0)

    loss_sum = math.fsum(1.0 - st.pass_rate for st in ordered)
    y_bounds = YieldBounds(
        exact_yield=prod + 0.0,
        bottleneck_upper=min(st.pass_rate for st in ordered) + 0.0,
        bernoulli_lower=max(0.0, 1.0 - loss_sum) + 0.0,
        exponential_upper=math.exp(-loss_sum) + 0.0,
    )

    savings = max(0.0, input_cost - opt_cost) + 0.0
    ratio_vs_input = (opt_cost / input_cost) + 0.0

    return CascadePlan(
        stages=ordered,
        expected_cost=opt_cost,
        input_order_cost=input_cost,
        cost_vs_input_order=ratio_vs_input,
        cost_savings=savings,
        cumulative_pass=tuple(cum_pass),
        yield_bounds=y_bounds,
    )


@dataclass(frozen=True)
class MultiFidelityPlan:
    """Peherstorfer-Willcox-Gunzburger (2016) multi-fidelity control-variate plan."""

    cost_high: float
    cost_low: float
    cost_ratio: float
    rho: float
    r_crit: float
    beats_pure_high_fidelity: bool
    n2_over_n1: float
    variance_reduction_factor: float
    budget: float | None = None
    n1_high: float | None = None
    n2_low: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "beats_pure_high_fidelity": self.beats_pure_high_fidelity,
            "budget": self.budget,
            "cost_high": self.cost_high,
            "cost_low": self.cost_low,
            "cost_ratio": self.cost_ratio,
            "n1_high": self.n1_high,
            "n2_low": self.n2_low,
            "n2_over_n1": self.n2_over_n1,
            "r_crit": self.r_crit,
            "rho": self.rho,
            "variance_reduction_factor": self.variance_reduction_factor,
        }


def multifidelity_cv_gate(
    cost_high: float,
    cost_low: float,
    rho: float,
    budget: float | None = None,
) -> MultiFidelityPlan:
    """Evaluate the exact multi-fidelity control-variate phase-transition gate.

    Corresponds to Lean ``Formal.Stats.MultiFidelity.multifidelity_cv_threshold``:
    MFMC strictly beats pure high-fidelity Monte Carlo iff
    ``cost_low / cost_high < (1 - sqrt(1 - rho^2)) / (1 + sqrt(1 - rho^2))``.
    """
    c_hi = _positive_float(cost_high, "cost_high")
    c_lo = _positive_float(cost_low, "cost_low")
    r = _finite_float(rho, "rho")
    if not (-1.0 <= r <= 1.0):
        raise _invalid(f"rho must be in [-1, 1], got {r!r}")
    bud = None if budget is None else _positive_float(budget, "budget")

    rho_sq = r * r
    one_minus_rho_sq = max(0.0, 1.0 - rho_sq)
    s = math.sqrt(one_minus_rho_sq)
    cost_ratio = (c_lo / c_hi) + 0.0
    # Rationalized identity: (1 - s)/(1 + s) = rho^2 / (1 + s)^2 avoids cancellation as rho -> 0
    r_crit = (rho_sq / ((1.0 + s) * (1.0 + s))) + 0.0
    beats = cost_ratio < r_crit

    root_vrf = s + math.sqrt(cost_ratio * rho_sq)
    vrf = (root_vrf * root_vrf) + 0.0
    if r == 0.0:
        n2_over_n1 = 0.0
    elif one_minus_rho_sq == 0.0:
        n2_over_n1 = math.inf
    else:
        n2_over_n1 = math.sqrt((c_hi / c_lo) * rho_sq / one_minus_rho_sq) + 0.0

    n1_high: float | None = None
    n2_low: float | None = None
    if bud is not None:
        if not beats:
            n1_high = (bud / c_hi) + 0.0
            n2_low = 0.0
        elif one_minus_rho_sq == 0.0:
            n1_high = 0.0
            n2_low = (bud / c_lo) + 0.0
        else:
            denom = math.sqrt(c_hi * one_minus_rho_sq) + math.sqrt(c_lo * rho_sq)
            n1_high = (bud * math.sqrt(one_minus_rho_sq / c_hi) / denom) + 0.0
            n2_low = (bud * math.sqrt(rho_sq / c_lo) / denom) + 0.0

    return MultiFidelityPlan(
        cost_high=c_hi,
        cost_low=c_lo,
        cost_ratio=cost_ratio,
        rho=r,
        r_crit=r_crit,
        beats_pure_high_fidelity=beats,
        n2_over_n1=n2_over_n1,
        variance_reduction_factor=vrf,
        budget=bud,
        n1_high=n1_high,
        n2_low=n2_low,
    )


@dataclass(frozen=True)
class CensoringDiagnostic:
    """Exact right-censoring bias and 1-Lipschitz variance contraction diagnostic."""

    n_obs: int
    cap: float
    uncensored_mean: float
    censored_mean: float
    bias: float
    uncensored_variance: float
    censored_variance: float
    variance_contraction: float
    censored_count: int
    censored_fraction: float

    def to_json(self) -> dict[str, Any]:
        return {
            "bias": self.bias,
            "cap": self.cap,
            "censored_count": self.censored_count,
            "censored_fraction": self.censored_fraction,
            "censored_mean": self.censored_mean,
            "censored_variance": self.censored_variance,
            "n_obs": self.n_obs,
            "uncensored_mean": self.uncensored_mean,
            "uncensored_variance": self.uncensored_variance,
            "variance_contraction": self.variance_contraction,
        }


def _scaled_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    scale = _pow2_scale(max_abs)
    return (math.fsum(x / scale for x in xs) / len(xs)) * scale


def _scaled_variance(xs: Sequence[float], mean_x: float) -> float:
    max_abs = max(max(abs(x) for x in xs), abs(mean_x))
    if max_abs == 0.0:
        return 0.0
    s = _pow2_scale(max_abs)
    mean_s = mean_x / s
    devs = [x / s - mean_s for x in xs]
    max_dev = max(abs(d) for d in devs)
    if max_dev == 0.0:
        return 0.0
    unit_var = math.fsum((d / max_dev) ** 2 for d in devs) / len(xs)
    dev_scale = max_dev * s
    return (unit_var * dev_scale) * dev_scale


def right_censoring_diagnostic(values: Sequence[float], cap: float) -> CensoringDiagnostic:
    """Compute exact right-censoring bias ``E[(Y - cap)_+]`` and variance contraction.

    Corresponds to Lean ``Formal.Stats.MultiFidelity.right_censoring_distortion``.
    """
    vals = _float_sequence(values, "values", non_empty=True)
    c = _finite_float(cap, "cap")
    n = len(vals)

    censored = [min(y, c) for y in vals]
    mu = _scaled_mean(vals)
    mu_c = _scaled_mean(censored)

    max_b = max(max(abs(y) for y in vals), abs(c))
    if max_b == 0.0:
        bias = 0.0
    else:
        sb = _pow2_scale(max_b)
        cs = c / sb
        bias = (math.fsum(max(y / sb - cs, 0.0) for y in vals) / n) * sb

    var_y = _scaled_variance(vals, mu)
    var_yc = _scaled_variance(censored, mu_c)
    if math.isfinite(var_y) and math.isfinite(var_yc):
        contraction = max(0.0, var_y - var_yc)
    elif max_b == 0.0:
        contraction = 0.0
    else:
        s = _pow2_scale(max_b)
        mu_s = mu / s
        mu_cs = mu_c / s
        vy_s = math.fsum((y / s - mu_s) ** 2 for y in vals) / n
        vyc_s = math.fsum((yc / s - mu_cs) ** 2 for yc in censored) / n
        diff_s = max(0.0, vy_s - vyc_s)
        contraction = 0.0 if diff_s == 0.0 else (diff_s * s) * s
    censored_count = sum(1 for y in vals if y > c)

    return CensoringDiagnostic(
        n_obs=n,
        cap=c,
        uncensored_mean=mu + 0.0,
        censored_mean=mu_c + 0.0,
        bias=bias + 0.0,
        uncensored_variance=var_y + 0.0,
        censored_variance=var_yc + 0.0,
        variance_contraction=contraction + 0.0,
        censored_count=censored_count,
        censored_fraction=(censored_count / n) + 0.0,
    )


@dataclass(frozen=True)
class VoIStoppingResult:
    """Distribution-free sharp Value-of-Information stopping ceiling."""

    prior_sigma: float
    obs_noise_tau: float
    gap_delta: float
    eval_cost: float
    posterior_sigma_sq: float
    sigma_tilde_sq: float
    voi_upper: float
    universal_ceiling: float
    should_stop: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "eval_cost": self.eval_cost,
            "gap_delta": self.gap_delta,
            "obs_noise_tau": self.obs_noise_tau,
            "posterior_sigma_sq": self.posterior_sigma_sq,
            "prior_sigma": self.prior_sigma,
            "should_stop": self.should_stop,
            "sigma_tilde_sq": self.sigma_tilde_sq,
            "universal_ceiling": self.universal_ceiling,
            "voi_upper": self.voi_upper,
        }


def voi_stopping_bound(
    prior_sigma: float,
    obs_noise_tau: float,
    gap_delta: float,
    eval_cost: float,
) -> VoIStoppingResult:
    """Compute the exact Gaussian variance reduction and distribution-free VoI stopping ceiling.

    Corresponds to Lean ``Formal.Stats.MultiFidelity.bayesian_voi_stopping``.
    """
    sig = _positive_float(prior_sigma, "prior_sigma")
    tau = _positive_float(obs_noise_tau, "obs_noise_tau")
    delta = _nonneg_float(gap_delta, "gap_delta")
    cost = _nonneg_float(eval_cost, "eval_cost")

    r = math.hypot(sig, tau)
    if math.isfinite(r):
        s_r = sig / r
        t_r = tau / r
    else:
        m_st = max(sig, tau)
        sig_s = sig / m_st
        tau_s = tau / m_st
        r_s = math.hypot(sig_s, tau_s)
        s_r = sig_s / r_s
        t_r = tau_s / r_s

    tilde = sig * s_r
    tilde_sq = tilde * tilde
    post_sigma = sig * t_r
    post_sq = post_sigma * post_sigma

    # Rationalized form avoids catastrophic cancellation when gap_delta >> tilde
    # and avoids overflow/underflow of tilde_sq across extreme scales
    hyp = math.hypot(delta, tilde)
    denom_voi = hyp + delta
    if tilde == 0.0 or denom_voi == 0.0:
        voi_upper = 0.0
    elif math.isfinite(denom_voi):
        voi_upper = ((tilde / 2.0) * (tilde / denom_voi)) + 0.0
    else:
        m_dt = max(delta, tilde)
        d_s = delta / m_dt
        t_s = tilde / m_dt
        ratio = t_s / (math.hypot(d_s, t_s) + d_s)
        voi_upper = ((tilde / 2.0) * ratio) + 0.0
    univ = (tilde / 2.0) + 0.0

    return VoIStoppingResult(
        prior_sigma=sig,
        obs_noise_tau=tau,
        gap_delta=delta,
        eval_cost=cost,
        posterior_sigma_sq=post_sq + 0.0,
        sigma_tilde_sq=tilde_sq + 0.0,
        voi_upper=voi_upper,
        universal_ceiling=univ,
        should_stop=voi_upper <= cost,
    )


# ----------------------------------------------------------- Section 4: Certification & Stability


def _binary_kl(p1: float, p2: float) -> float:
    return p1 * math.log(p1 / p2) + (1.0 - p1) * math.log1p((p2 - p1) / (1.0 - p2))


@dataclass(frozen=True)
class CertificationPower:
    """Exact zero-violation certification sample size and detection lower bounds.

    Provides exact ``n_min = ceil(ln(delta) / ln(1 - alpha))``, Pinsker and
    Bretagnolle-Huber KL detection lower bounds, and doubled/halved violation-rate
    tail separation envelopes.
    """

    alpha: float
    delta: float
    n_min: int
    achieved_tail: float
    pinsker_kl_floor: float
    bretagnolle_huber_kl_floor: float
    doubled_rate_tail: float | None
    rate_separation_holds: bool | None
    halved_rate_tail: float | None
    pinsker_doubled_detect_n: int | None
    bh_doubled_detect_n: int | None
    statement: str

    def to_json(self) -> dict[str, Any]:
        return {
            "achieved_tail": self.achieved_tail,
            "alpha": self.alpha,
            "bh_doubled_detect_n": self.bh_doubled_detect_n,
            "bretagnolle_huber_kl_floor": self.bretagnolle_huber_kl_floor,
            "delta": self.delta,
            "doubled_rate_tail": self.doubled_rate_tail,
            "halved_rate_tail": self.halved_rate_tail,
            "n_min": self.n_min,
            "pinsker_doubled_detect_n": self.pinsker_doubled_detect_n,
            "pinsker_kl_floor": self.pinsker_kl_floor,
            "rate_separation_holds": self.rate_separation_holds,
            "statement": self.statement,
        }


def certification_sample_size(alpha: float, delta: float) -> CertificationPower:
    """Compute exact minimum trials ``n_min = ceil(ln(delta) / ln(1 - alpha))`` and power bounds."""
    a = _open_unit_float(alpha, "alpha")
    d = _open_unit_float(delta, "delta")

    log_d = math.log(d)
    log_1ma = math.log1p(-a)
    raw = log_d / log_1ma
    if not math.isfinite(raw):
        raise _invalid(
            f"certification sample size overflows float precision for alpha={a!r}, delta={d!r}",
        )
    n_min = max(1, math.ceil(raw))
    # Guard against 1-ULP rounding in log space; only run integer ±1 loop below 2^52
    if n_min < (1 << 52):
        while n_min > 1 and (n_min - 1) * log_1ma <= log_d:
            n_min -= 1
        while n_min * log_1ma > log_d:
            n_min += 1
    else:
        n_f = float(n_min)
        while math.isfinite(n_f) and n_f * log_1ma > log_d:
            n_f = math.nextafter(n_f, math.inf)
        if not math.isfinite(n_f):
            raise _invalid(
                f"certification sample size overflows float precision for alpha={a!r}, delta={d!r}",
            )
        n_min = int(n_f)

    achieved = math.exp(n_min * log_1ma) + 0.0
    pinsker_kl = (2.0 * (1.0 - 2.0 * d) ** 2) + 0.0 if d <= 0.5 else 0.0
    bh_kl = (-math.log(4.0) - log_d - math.log1p(-d)) + 0.0 if d < 0.5 else 0.0

    doubled_tail: float | None = None
    rate_sep: bool | None = None
    pinsker_n: int | None = None
    bh_n: int | None = None
    if 2.0 * a < 1.0:
        log_1m2a = math.log1p(-2.0 * a)
        doubled_tail = math.exp(n_min * log_1m2a) + 0.0
        # Exact log-space rate separation: n_min * log(1 - 2a) < 2 * log(d), using the exact
        # algebraic excess log((1 - 2a)/(1 - a)^2) = log1p(-(a/(1-a))^2) without squaring r
        # before scaling by n_min when a <= 1e-162.
        r = a / (1.0 - a)
        r_sq = r * r
        n_log_excess = n_min * math.log1p(-r_sq) if r_sq > 0.0 else -(n_min * r) * r
        rate_sep = (n_min * log_1m2a) < (2.0 * log_d) or (
            n_min * log_1ma <= log_d and (2.0 * (n_min * log_1ma - log_d) + n_log_excess) < 0.0
        )
        kl_double = _binary_kl(a, 2.0 * a)
        if d < 0.5 and kl_double > 0.0:
            p_ratio = pinsker_kl / kl_double
            b_ratio = bh_kl / kl_double
            if math.isfinite(p_ratio):
                pinsker_n = math.ceil(p_ratio)
            if math.isfinite(b_ratio):
                bh_n = math.ceil(b_ratio)

    halved_tail: float | None = math.exp(n_min * math.log1p(-a / 2.0)) + 0.0 if a <= 0.5 else None

    statement = (
        f"Zero-violation certification of rate <= {a:g} at confidence >= {1.0 - d:g} "
        f"requires n >= {n_min} (tail {achieved:.6g} <= {d:g})"
    )

    return CertificationPower(
        alpha=a,
        delta=d,
        n_min=n_min,
        achieved_tail=achieved,
        pinsker_kl_floor=pinsker_kl,
        bretagnolle_huber_kl_floor=bh_kl,
        doubled_rate_tail=doubled_tail,
        rate_separation_holds=rate_sep,
        halved_rate_tail=halved_tail,
        pinsker_doubled_detect_n=pinsker_n,
        bh_doubled_detect_n=bh_n,
        statement=statement,
    )


@dataclass(frozen=True)
class StabilityVerdict:
    """Noise-unit stability gate verdict refusing sub-noise pass/fail claims."""

    verdict: Literal["pass", "fail", "inconclusive"]
    margin: float
    threshold: float
    noise_sigma: float
    margin_in_noise_units: float
    min_snr: float
    threshold_below_noise_floor: bool
    n_samples: int | None
    power_statement: str | None
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {
            "margin": self.margin,
            "margin_in_noise_units": self.margin_in_noise_units,
            "min_snr": self.min_snr,
            "n_samples": self.n_samples,
            "noise_sigma": self.noise_sigma,
            "power_statement": self.power_statement,
            "reason": self.reason,
            "threshold": self.threshold,
            "threshold_below_noise_floor": self.threshold_below_noise_floor,
            "verdict": self.verdict,
        }


def stability_gate(
    margin: float,
    noise_sigma: float,
    *,
    threshold: float = 0.0,
    min_snr: float = 2.0,
    n_samples: int | None = None,
    power_statement: str | CertificationPower | None = None,
) -> StabilityVerdict:
    """Evaluate a metric margin in noise units, refusing sub-noise or unpowered thresholds.

    - Reports ``margin_in_noise_units = (margin - threshold) / noise_sigma`` (handling
      ``noise_sigma == 0`` cleanly).
    - Requires a non-empty ``power_statement`` (or :class:`CertificationPower`) whenever
      ``threshold != 0.0``, raising :class:`EvalError` with code ``"eval.power_required"``.
    - Refuses pass/fail thresholds finer than the noise floor (``0 < |threshold| < noise_sigma``)
      or margins below ``min_snr * noise_sigma`` by returning ``verdict="inconclusive"``
      (never ``"pass"``).
    """
    m = _finite_float(margin, "margin")
    sigma = _nonneg_float(noise_sigma, "noise_sigma")
    thresh = _finite_float(threshold, "threshold")
    snr = _positive_float(min_snr, "min_snr")
    n_obs = None if n_samples is None else _int_value(n_samples, "n_samples", min_value=1)

    cert_power: CertificationPower | None = None
    resolved_statement: str | None = None
    if power_statement is not None:
        if isinstance(power_statement, CertificationPower):
            cert_power = power_statement
            resolved_statement = power_statement.statement
        elif isinstance(power_statement, str):
            stripped = power_statement.strip()
            if not stripped:
                if thresh != 0.0:
                    raise EvalError(
                        "non-zero threshold requires a non-empty power_statement",
                        code=_POWER_REQUIRED,
                        hint="provide a non-empty power statement or CertificationPower",
                    )
                raise _invalid("power_statement must be non-empty when provided")
            resolved_statement = stripped
        else:
            raise _invalid(
                "power_statement must be a str, CertificationPower, or None, "
                f"got {type(power_statement).__name__}",
            )
    elif thresh != 0.0:
        raise EvalError(
            f"non-zero threshold ({thresh:g}) requires an explicit power_statement",
            code=_POWER_REQUIRED,
            hint="pre-register a power statement or pass certification_sample_size(...)",
        )

    diff = m - thresh
    if sigma == 0.0:
        if diff > 0.0:
            margin_nu = math.inf
            verdict: Literal["pass", "fail", "inconclusive"] = "pass"
            reason = "exact_zero_noise_pass"
        elif diff < 0.0:
            margin_nu = -math.inf
            verdict = "fail"
            reason = "exact_zero_noise_fail"
        else:
            margin_nu = 0.0
            verdict = "inconclusive"
            reason = "zero_margin_at_threshold"
        if cert_power is not None and n_obs is not None and n_obs < cert_power.n_min:
            verdict = "inconclusive"
            reason = "underpowered_sample_size"
        return StabilityVerdict(
            verdict=verdict,
            margin=m,
            threshold=thresh,
            noise_sigma=sigma,
            margin_in_noise_units=margin_nu,
            min_snr=snr,
            threshold_below_noise_floor=False,
            n_samples=n_obs,
            power_statement=resolved_statement,
            reason=reason,
        )

    margin_nu = (diff / sigma) + 0.0
    threshold_too_fine = abs(thresh) > 0.0 and abs(thresh) < sigma

    if threshold_too_fine:
        verdict = "inconclusive"
        reason = "threshold_finer_than_noise_floor"
    elif cert_power is not None and n_obs is not None and n_obs < cert_power.n_min:
        verdict = "inconclusive"
        reason = "underpowered_sample_size"
    elif abs(diff) < snr * sigma:
        verdict = "inconclusive"
        reason = "margin_below_min_snr"
    elif diff > 0.0:
        verdict = "pass"
        reason = "margin_exceeds_min_snr"
    else:
        verdict = "fail"
        reason = "margin_below_negative_min_snr"

    return StabilityVerdict(
        verdict=verdict,
        margin=m,
        threshold=thresh,
        noise_sigma=sigma,
        margin_in_noise_units=margin_nu,
        min_snr=snr,
        threshold_below_noise_floor=threshold_too_fine,
        n_samples=n_obs,
        power_statement=resolved_statement,
        reason=reason,
    )


# -------------------------------------------- Section 5: Information-Theoretic Sample Floors


_SAMPLE_FLOOR_VERSION = "arah-sample-floor-v1"
_MINIMAX_FLOOR_VERSION = "arah-minimax-floor-v1"
_PREREG_VERSION = "arah-experiment-preregistration-v1"
_PLAN_VERSION = "arah-experiment-plan-v1"

ExperimentVerdict = Literal[
    "skip_correlated",
    "stop_voi_saturated",
    "underpowered_panel",
    "exceeds_budget",
    "run_local_cpu",
    "escalate_local_gpu",
    "launch_remote_pod",
    "acquire_active_labels",
    "metamorphose_or_carve_architecture",
]

_TIER_TO_VERDICT: Mapping[HardwareTier, ExperimentVerdict] = MappingProxyType(
    {
        "cpu": "run_local_cpu",
        "local_gpu": "escalate_local_gpu",
        "remote_pod": "launch_remote_pod",
        "active_labeling": "acquire_active_labels",
        "architecture_surgery": "metamorphose_or_carve_architecture",
    }
)


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty str, got {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains invalid UTF-8 surrogate code points") from exc
    return value


def _int_mul_float(n: int, x: float) -> float:
    """Compute ``n * x`` for ``n >= 1``, ``x >= 0`` without int-to-float ``OverflowError``."""
    if x == 0.0:
        return 0.0
    try:
        n_f = float(n)
    except OverflowError:
        log_p = math.log(n) + math.log(x)
        if log_p > _LOG_OVERFLOW:
            return math.inf
        return math.exp(log_p) if log_p >= -745.0 else 0.0
    prod = n_f * x
    if math.isfinite(prod):
        return prod
    log_p = math.log(n) + math.log(x)
    return math.inf if log_p > _LOG_OVERFLOW else math.exp(log_p)


def _safe_ceil_ratio(num: float, den: float, *, min_result: int = 1) -> int:
    """Compute ``max(min_result, ceil(num / den))`` without float64 overflow."""
    if num <= 0.0:
        return min_result
    ratio = num / den
    if math.isfinite(ratio):
        return max(min_result, math.ceil(ratio))
    # Fallback to exact rational division when ratio overflows float64 (e.g. den ~ 1e-320)
    exact = Fraction(num) / Fraction(den)
    return max(min_result, math.ceil(exact))


@dataclass(frozen=True)
class SampleFloorReport:
    """Chernoff-Stein asymmetric and symmetric information-theoretic sample-size floors."""

    kl_divergence: float
    chernoff_information: float | None
    alpha: float
    beta: float
    reachable: bool
    stein_min_samples: int | None
    beta_stein_min_samples: int | None
    chernoff_min_samples: int | None
    asymmetric_exponent_nats: float
    symmetric_exponent_nats: float | None
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "asymmetric_exponent_nats": self.asymmetric_exponent_nats,
            "beta": self.beta,
            "beta_stein_min_samples": self.beta_stein_min_samples,
            "chernoff_information": self.chernoff_information,
            "chernoff_min_samples": self.chernoff_min_samples,
            "digest": self.digest,
            "kl_divergence": self.kl_divergence,
            "reachable": self.reachable,
            "stein_min_samples": self.stein_min_samples,
            "symmetric_exponent_nats": self.symmetric_exponent_nats,
        }


def chernoff_stein_sample_floor(
    kl_divergence: float,
    *,
    alpha: float = 0.05,
    beta: float = 0.05,
    chernoff_information: float | None = None,
) -> SampleFloorReport:
    """Compute Chernoff-Stein asymmetric and Chernoff symmetric minimum sample floors.

    * Asymmetric Stein lemma floor: ``n_Stein = ceil(ln(1 / alpha) / D_KL(P || Q))``
      (plus ``beta_stein_min_samples = ceil(ln(1 / beta) / D_KL(P || Q))``).
    * Symmetric Chernoff bound (when ``chernoff_information`` is provided):
      ``n_Chernoff = ceil(max(0, ln(1 / (2 * min(alpha, beta)))) / C(P, Q))``.
    * When ``kl_divergence == 0.0``, returns ``reachable=False`` and ``None`` sample floors
      so serialization under ``json.dumps(..., allow_nan=False)`` always succeeds.
    """
    kl = _nonneg_float(kl_divergence, "kl_divergence")
    a = _open_unit_float(alpha, "alpha")
    b = _open_unit_float(beta, "beta")
    ci = (
        None
        if chernoff_information is None
        else _nonneg_float(chernoff_information, "chernoff_information")
    )
    if ci is not None and ((kl == 0.0 and ci > 0.0) or (ci > kl and (ci - kl) > 1e-12 * kl)):
        raise _invalid(
            f"chernoff_information ({ci!r}) cannot exceed kl_divergence ({kl!r}) "
            "(by convexity C(P, Q) <= D_KL(P || Q))"
        )

    stein_n: int | None
    beta_stein_n: int | None
    chernoff_n: int | None
    reachable: bool

    if kl == 0.0:
        reachable = False
        stein_n = None
        beta_stein_n = None
        chernoff_n = None
    else:
        reachable = True
        log_inv_a = -math.log(a)
        log_inv_b = -math.log(b)
        stein_n = _safe_ceil_ratio(log_inv_a, kl, min_result=1)
        beta_stein_n = _safe_ceil_ratio(log_inv_b, kl, min_result=1)
        if ci is None or ci == 0.0:
            chernoff_n = None
        else:
            min_err = min(a, b)
            log_sym = max(0.0, -math.log(2.0 * min_err))
            chernoff_n = 1 if log_sym == 0.0 else _safe_ceil_ratio(log_sym, ci, min_result=1)

    payload: dict[str, Any] = {
        "alpha": _canon_zero(a),
        "asymmetric_exponent_nats": _canon_zero(kl),
        "beta": _canon_zero(b),
        "beta_stein_min_samples": beta_stein_n,
        "chernoff_information": None if ci is None else _canon_zero(ci),
        "chernoff_min_samples": chernoff_n,
        "kl_divergence": _canon_zero(kl),
        "reachable": reachable,
        "stein_min_samples": stein_n,
        "symmetric_exponent_nats": None if ci is None else _canon_zero(ci),
        "version": _SAMPLE_FLOOR_VERSION,
    }
    try:
        digest = canonical_digest(payload)
    except ValueError as exc:
        raise _invalid(f"sample floor integer exceeds JSON digit limit: {exc}") from exc

    return SampleFloorReport(
        kl_divergence=_canon_zero(kl),
        chernoff_information=None if ci is None else _canon_zero(ci),
        alpha=_canon_zero(a),
        beta=_canon_zero(b),
        reachable=reachable,
        stein_min_samples=stein_n,
        beta_stein_min_samples=beta_stein_n,
        chernoff_min_samples=chernoff_n,
        asymmetric_exponent_nats=_canon_zero(kl),
        symmetric_exponent_nats=None if ci is None else _canon_zero(ci),
        digest=digest,
    )


@dataclass(frozen=True)
class MinimaxFloorReport:
    """Fano multi-hypothesis and Le Cam two-point minimax sample & error lower bounds."""

    num_hypotheses: int
    target_error: float
    n_samples: int | None
    effective_mi_per_sample: float | None
    kl_diameter_per_sample: float | None
    tv_per_sample: float | None
    hellinger_sq_per_sample: float | None
    reachable: bool
    fano_min_samples: int | None
    lecam_min_samples: int | None
    minimax_min_samples: int | None
    fano_error_lower_bound: float | None
    lecam_error_lower_bound: float | None
    minimax_error_lower_bound: float | None
    panel_powered: bool | None
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "effective_mi_per_sample": self.effective_mi_per_sample,
            "fano_error_lower_bound": self.fano_error_lower_bound,
            "fano_min_samples": self.fano_min_samples,
            "hellinger_sq_per_sample": self.hellinger_sq_per_sample,
            "kl_diameter_per_sample": self.kl_diameter_per_sample,
            "lecam_error_lower_bound": self.lecam_error_lower_bound,
            "lecam_min_samples": self.lecam_min_samples,
            "minimax_error_lower_bound": self.minimax_error_lower_bound,
            "minimax_min_samples": self.minimax_min_samples,
            "n_samples": self.n_samples,
            "num_hypotheses": self.num_hypotheses,
            "panel_powered": self.panel_powered,
            "reachable": self.reachable,
            "target_error": self.target_error,
            "tv_per_sample": self.tv_per_sample,
        }


def fano_lecam_minimax_floor(
    *,
    num_hypotheses: int,
    mutual_information_per_sample: float | None = None,
    kl_diameter_per_sample: float | None = None,
    tv_per_sample: float | None = None,
    hellinger_sq_per_sample: float | None = None,
    target_error: float = 0.1,
    n_samples: int | None = None,
) -> MinimaxFloorReport:
    """Compute Fano and Le Cam information-theoretic minimax sample and error lower bounds.

    * **Fano's inequality** across ``M = num_hypotheses >= 2`` hypotheses:
      ``n_Fano = ceil(max(0, (1 - delta) * ln(M) - ln(2)) / I_eff)``,
      where ``I_eff`` is ``mutual_information_per_sample`` (or ``kl_diameter_per_sample`` via
      ``I <= D_KL`` when MI is omitted).
    * **Le Cam two-point minimax lower bound** combining exact Hellinger tensorization
      ``1 - TV(P^n, Q^n) >= 1 - sqrt(1 - (1 - H^2(P, Q))^{2n})``, Pinsker
      ``TV(P^n, Q^n) <= sqrt(min(1, n * D_KL / 2))``, Bretagnolle-Huber
      ``1 - TV(P^n, Q^n) >= 1 - sqrt(1 - exp(-n * D_KL))``, and TV subadditivity
      ``TV(P^n, Q^n) <= min(1, n * TV(P, Q))``.
    """
    m = _int_value(num_hypotheses, "num_hypotheses", min_value=2)
    delta = _open_unit_float(target_error, "target_error")
    n_obs = None if n_samples is None else _int_value(n_samples, "n_samples", min_value=1)

    mi = (
        None
        if mutual_information_per_sample is None
        else _nonneg_float(mutual_information_per_sample, "mutual_information_per_sample")
    )
    kl = (
        None
        if kl_diameter_per_sample is None
        else _nonneg_float(kl_diameter_per_sample, "kl_diameter_per_sample")
    )
    tv = None if tv_per_sample is None else _nonneg_float(tv_per_sample, "tv_per_sample")
    if tv is not None and tv > 1.0:
        raise _invalid(f"tv_per_sample must lie in [0, 1], got {tv!r}")
    h2 = (
        None
        if hellinger_sq_per_sample is None
        else _nonneg_float(hellinger_sq_per_sample, "hellinger_sq_per_sample")
    )
    if h2 is not None and h2 > 1.0:
        raise _invalid(f"hellinger_sq_per_sample must lie in [0, 1], got {h2!r}")

    if mi is None and kl is None and tv is None and h2 is None:
        raise _invalid(
            "at least one of mutual_information_per_sample, kl_diameter_per_sample, "
            "tv_per_sample, or hellinger_sq_per_sample must be provided"
        )

    # Reject mathematically inconsistent divergence combinations
    if (
        mi is not None
        and kl is not None
        and ((kl == 0.0 and mi > 0.0) or mi > kl + 1e-12 * max(1.0, kl))
    ):
        raise _invalid(
            f"mutual_information_per_sample ({mi!r}) cannot exceed kl_diameter_per_sample ({kl!r})"
        )
    if kl == 0.0 and tv is not None and tv > 0.0:
        raise _invalid(f"kl_diameter_per_sample=0.0 is inconsistent with tv_per_sample={tv!r} > 0")
    if kl == 0.0 and h2 is not None and h2 > 0.0:
        raise _invalid(
            f"kl_diameter_per_sample=0.0 is inconsistent with hellinger_sq_per_sample={h2!r} > 0"
        )
    if (tv == 0.0 and h2 is not None and h2 > 0.0) or (h2 == 0.0 and tv is not None and tv > 0.0):
        raise _invalid(
            f"inconsistent zero/nonzero total variation ({tv!r}) and squared Hellinger ({h2!r})"
        )

    i_eff: float | None = mi if mi is not None else kl
    log_m = math.log(m)
    log_2 = math.log(2.0)

    # Fano floor
    fano_num = max(0.0, (1.0 - delta) * log_m - log_2)
    fano_reachable = True
    fano_n: int | None = None
    if i_eff is not None:
        if fano_num <= 0.0:
            fano_n = 0
        elif i_eff == 0.0:
            fano_reachable = False
            fano_n = None
        else:
            fano_n = _safe_ceil_ratio(fano_num, i_eff, min_result=1)

    fano_err: float | None = None
    if n_obs is not None and i_eff is not None:
        # From Fano: P_err >= 1 - (n * I_eff + ln 2) / ln M
        prod_ni = _int_mul_float(n_obs, i_eff)
        raw_fano_err = 1.0 - (prod_ni + log_2) / log_m if math.isfinite(prod_ni) else 0.0
        fano_err = _canon_zero(max(0.0, min(1.0, raw_fano_err)))

    # Le Cam two-point floors & error bounds
    lecam_reachable = True
    lecam_candidates: list[int] = []
    lecam_errs: list[float] = []

    need_lecam_separation = delta < 0.5
    one_minus_2d = max(0.0, 1.0 - 2.0 * delta)
    # Exact cancellation-free threshold -ln(4 * delta * (1 - delta)) > 0 for delta < 0.5:
    # near 0.5 use -ln(1 - (1 - 2*delta)^2); near 0 use -ln(4) - ln(delta) - ln(1 - delta)
    if not need_lecam_separation:
        neg_log_4d1md = 0.0
    elif delta >= 0.25:
        neg_log_4d1md = -math.log1p(-(one_minus_2d * one_minus_2d))
    else:
        neg_log_4d1md = -math.log(4.0) - math.log(delta) - math.log1p(-delta)

    if kl is not None:
        if not need_lecam_separation:
            lecam_candidates.append(0)
        elif kl == 0.0:
            lecam_reachable = False
        else:
            # Pinsker: n >= 2 * (1 - 2 * delta)^2 / kl
            n_pinsker = _safe_ceil_ratio(2.0 * one_minus_2d * one_minus_2d, kl, min_result=1)
            # Symmetric Bretagnolle-Huber: n >= -ln(4 * delta * (1 - delta)) / kl
            n_bh = _safe_ceil_ratio(neg_log_4d1md, kl, min_result=1)
            lecam_candidates.append(max(n_pinsker, n_bh))

        if n_obs is not None:
            n_kl = _int_mul_float(n_obs, kl)
            if not math.isfinite(n_kl):
                err_pinsker = 0.0
                err_bh = 0.0
            else:
                tv_pinsker = math.sqrt(min(1.0, 0.5 * n_kl))
                err_pinsker = 0.5 * max(0.0, 1.0 - tv_pinsker)
                # Rationalized 0.5 * (1 - sqrt(1 - exp(-n_kl))) = 0.5 * exp(-n_kl) / (1 + sqrt(...))
                if n_kl > _LOG_OVERFLOW:
                    err_bh = 0.0
                else:
                    exp_neg = math.exp(-n_kl)
                    root = math.sqrt(max(0.0, -math.expm1(-n_kl)))
                    err_bh = 0.5 * exp_neg / (1.0 + root)
            lecam_errs.append(max(err_pinsker, err_bh))

    if tv is not None:
        if not need_lecam_separation:
            lecam_candidates.append(0)
        elif tv == 0.0:
            lecam_reachable = False
        else:
            lecam_candidates.append(_safe_ceil_ratio(one_minus_2d, tv, min_result=1))

        if n_obs is not None:
            tv_n = min(1.0, _int_mul_float(n_obs, tv))
            lecam_errs.append(0.5 * max(0.0, 1.0 - tv_n))

    if h2 is not None:
        if not need_lecam_separation:
            lecam_candidates.append(0)
        elif h2 == 0.0:
            lecam_reachable = False
        elif h2 == 1.0:
            lecam_candidates.append(1)
        else:
            # Exact Hellinger tensorization: 2 * n * (-ln(1 - H^2)) >= -ln(4 * delta * (1 - delta))
            denom_h = -2.0 * math.log1p(-h2)
            lecam_candidates.append(_safe_ceil_ratio(neg_log_4d1md, denom_h, min_result=1))

        if n_obs is not None:
            if h2 == 0.0:
                lecam_errs.append(0.5)
            elif h2 == 1.0:
                lecam_errs.append(0.0)
            else:
                log_b2n = -_int_mul_float(2 * n_obs, -math.log1p(-h2))
                if log_b2n < -745.0:
                    err_h = 0.0
                else:
                    b2n = math.exp(log_b2n)
                    root_h = math.sqrt(max(0.0, -math.expm1(log_b2n)))
                    err_h = 0.5 * b2n / (1.0 + root_h)
                lecam_errs.append(err_h)

    reachable = fano_reachable and lecam_reachable
    lecam_n: int | None = (
        None if not lecam_reachable or not lecam_candidates else max(lecam_candidates)
    )

    lecam_err: float | None = (
        _canon_zero(max(0.0, min(0.5, max(lecam_errs)))) if lecam_errs else None
    )

    minimax_n: int | None
    if not reachable:
        minimax_n = None
    else:
        avail_ns = [val for val in (fano_n, lecam_n) if val is not None]
        minimax_n = max(avail_ns) if avail_ns else None

    avail_errs = [val for val in (fano_err, lecam_err) if val is not None]
    minimax_err: float | None = _canon_zero(max(avail_errs)) if avail_errs else None

    panel_powered: bool | None = None
    if n_obs is not None:
        panel_powered = (
            reachable
            and minimax_n is not None
            and n_obs >= minimax_n
            and (minimax_err is None or minimax_err <= delta + 1e-12)
        )

    payload: dict[str, Any] = {
        "effective_mi_per_sample": None if i_eff is None else _canon_zero(i_eff),
        "fano_error_lower_bound": fano_err,
        "fano_min_samples": fano_n,
        "hellinger_sq_per_sample": None if h2 is None else _canon_zero(h2),
        "kl_diameter_per_sample": None if kl is None else _canon_zero(kl),
        "lecam_error_lower_bound": lecam_err,
        "lecam_min_samples": lecam_n,
        "minimax_error_lower_bound": minimax_err,
        "minimax_min_samples": minimax_n,
        "n_samples": n_obs,
        "num_hypotheses": m,
        "panel_powered": panel_powered,
        "reachable": reachable,
        "target_error": _canon_zero(delta),
        "tv_per_sample": None if tv is None else _canon_zero(tv),
        "version": _MINIMAX_FLOOR_VERSION,
    }
    try:
        digest = canonical_digest(payload)
    except ValueError as exc:
        raise _invalid(f"minimax floor integer exceeds JSON digit limit: {exc}") from exc

    return MinimaxFloorReport(
        num_hypotheses=m,
        target_error=_canon_zero(delta),
        n_samples=n_obs,
        effective_mi_per_sample=None if i_eff is None else _canon_zero(i_eff),
        kl_diameter_per_sample=None if kl is None else _canon_zero(kl),
        tv_per_sample=None if tv is None else _canon_zero(tv),
        hellinger_sq_per_sample=None if h2 is None else _canon_zero(h2),
        reachable=reachable,
        fano_min_samples=fano_n,
        lecam_min_samples=lecam_n,
        minimax_min_samples=minimax_n,
        fano_error_lower_bound=fano_err,
        lecam_error_lower_bound=lecam_err,
        minimax_error_lower_bound=minimax_err,
        panel_powered=panel_powered,
        digest=digest,
    )


# ------------------------------------ Section 6: Hardware-Agnostic Experiment & Portfolio Planner


def _coerce_1d_f64(values: object, name: str, *, min_len: int = 2) -> NDArray[np.float64]:
    if isinstance(values, str | bytes | bytearray):
        raise _invalid(f"{name} must be a 1-D numeric sequence/array, got {type(values).__name__}")
    if isinstance(values, bool | np.bool_):
        raise _invalid(f"{name} must not be bool")
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or (
            values.dtype == object
            and any(isinstance(x, bool | np.bool_) for x in values.ravel().tolist())
        ):
            raise _invalid(f"{name} must not contain bool values")
        if values.ndim != 1:
            raise _invalid(f"{name} must be 1-D, got shape {values.shape}")
        if values.dtype.kind not in {"i", "u", "f"}:
            raise _invalid(f"{name} must contain finite real numeric values, got {values.dtype}")
        try:
            arr = np.array(values, dtype=np.float64, copy=True, order="C")
        except (ValueError, TypeError, OverflowError) as exc:
            raise _invalid(f"{name} cannot convert to float64: {exc}") from exc
    elif isinstance(values, Sequence):
        items = [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]
        arr = np.array(items, dtype=np.float64, order="C")
    else:
        raise _invalid(f"{name} must be a 1-D numeric sequence/array, got {type(values).__name__}")

    if arr.size < min_len:
        raise _invalid(f"{name} must have length >= {min_len}, got {arr.size}")
    if not bool(np.all(np.isfinite(arr))):
        raise _invalid(f"{name} contains non-finite values (NaN or Inf)")
    with np.errstate(all="ignore"):
        arr = np.ascontiguousarray(arr + 0.0, dtype=np.float64)
    return arr


def _array_content_digest(arr: NDArray[np.float64]) -> str:
    le = np.ascontiguousarray(arr, dtype="<f8")
    h = hashlib.sha256()
    h.update(f"arah-vec-f64:{le.size}:".encode())
    h.update(le.tobytes(order="C"))
    return h.hexdigest()


def _center_and_norm_scale_safe(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Return ``(centered, unit_vec, l2_norm, sample_std)`` immune to constant-value ULP dust
    and extreme scales (``1e-200 .. 1e200``)."""
    n = int(arr.size)
    a_min = float(np.min(arr))
    a_max = float(np.max(arr))
    if a_min == a_max:
        zeros = np.zeros(n, dtype=np.float64)
        return zeros, zeros, 0.0, 0.0

    # Shift by arr[0] in scaled space to prevent cancellation on near-constant inputs (e.g. 0.1)
    max_abs = max(abs(a_min), abs(a_max))
    p_shift = _pow2_scale(max_abs)
    with np.errstate(all="ignore"):
        scaled = arr / p_shift
        shifted = scaled - scaled[0]
        mean_shifted = math.fsum(shifted.tolist()) / float(n)
        c_scaled = shifted - mean_shifted

    max_c_s = float(np.max(np.abs(c_scaled)))
    if max_c_s <= 64.0 * float(np.finfo(np.float64).eps):
        zeros = np.zeros(n, dtype=np.float64)
        return zeros, zeros, 0.0, 0.0

    p_c = _pow2_scale(max_c_s)
    with np.errstate(all="ignore"):
        c_unit_s = c_scaled / p_c
        ss_u = math.fsum((c_unit_s * c_unit_s).tolist())
    norm_u = math.sqrt(max(0.0, ss_u))
    if norm_u == 0.0:
        zeros = np.zeros(n, dtype=np.float64)
        return zeros, zeros, 0.0, 0.0

    unit_vec = np.ascontiguousarray(c_unit_s / norm_u, dtype=np.float64)
    total_scale = p_shift * p_c
    l2_norm = norm_u * total_scale
    sample_std = (norm_u / math.sqrt(float(n - 1))) * total_scale
    if not (math.isfinite(l2_norm) and math.isfinite(sample_std)):
        raise _invalid("centered error norm overflowed float64")
    with np.errstate(all="ignore"):
        centered = np.ascontiguousarray(c_scaled * p_shift, dtype=np.float64)
    return centered, unit_vec, _canon_zero(l2_norm), _canon_zero(sample_std)


def _gls_portfolio_variance_and_weights(
    unit_vecs: Sequence[NDArray[np.float64]],
    stds: Sequence[float],
    n_samples: int,
    *,
    exact_zero_mask: Sequence[bool] | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Compute exact minimum-variance affine GLS ``min_{1^T w = 1} w^T Sigma w`` and weights
    in equilibrated correlation coordinates, preserving precision across mixed scales while
    preventing nonzero constant-bias streams from collapsing portfolio variance to zero."""
    k = len(unit_vecs)
    if k == 0:
        raise _invalid("GLS portfolio requires at least one stream")
    if exact_zero_mask is not None and len(exact_zero_mask) != k:
        raise _invalid("exact_zero_mask length must match stream count")

    # An identically zero-error stream genuinely achieves zero error variance
    if exact_zero_mask is not None:
        for idx, (s, is_zero) in enumerate(zip(stds, exact_zero_mask, strict=True)):
            if s == 0.0 and is_zero:
                w_zero = np.zeros(k, dtype=np.float64)
                w_zero[idx] = 1.0
                return 0.0, w_zero

    # Exclude nonzero constant-bias streams (std == 0, nonzero bias) when active streams exist
    pos_idx = [i for i, s in enumerate(stds) if s > 0.0]
    if not pos_idx:
        w_const = np.zeros(k, dtype=np.float64)
        w_const[0] = 1.0
        return 0.0, w_const

    if len(pos_idx) == 1:
        i0 = pos_idx[0]
        s0 = stds[i0]
        var0 = s0 * s0
        if not math.isfinite(var0):
            raise _invalid("stream variance overflowed float64")
        w_single = np.zeros(k, dtype=np.float64)
        w_single[i0] = 1.0
        return _canon_zero(var0), w_single

    m = len(pos_idx)
    sub_units = [unit_vecs[i] for i in pos_idx]
    sub_stds = np.array([stds[i] for i in pos_idx], dtype=np.float64)
    u_mat = np.column_stack(sub_units)  # (N, m), each column has L2 norm 1
    with np.errstate(all="ignore"):
        corr = u_mat.T @ u_mat
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1.0, 1.0)

    try:
        evals, evecs = np.linalg.eigh(corr)
    except np.linalg.LinAlgError as exc:
        raise _invalid(f"GLS correlation eigendecomposition failed: {exc}") from exc

    ev_max = float(evals[-1])
    if ev_max <= 0.0:
        w_eq = np.zeros(k, dtype=np.float64)
        w_eq[pos_idx] = 1.0 / float(m)
        return 0.0, w_eq

    min_std = float(np.min(sub_stds))
    with np.errstate(all="ignore"):
        c_tilde = min_std / sub_stds  # entries in [0, 1], at least one entry == 1.0
    c_norm = math.sqrt(max(0.0, math.fsum((c_tilde * c_tilde).tolist())))

    tol = max(m, n_samples) * 1e-12 * ev_max
    pos = evals > tol
    null = ~pos

    # Genuine collinearity null-space check in equilibrated coordinates:
    # 1^T w = c_tilde^T z = 1 admits zero variance iff c_tilde projects onto ker(R)
    if bool(np.any(null)):
        v_null = evecs[:, null]
        null_proj = v_null.T @ c_tilde
        null_norm = math.sqrt(max(0.0, math.fsum((null_proj * null_proj).tolist())))
        if null_norm > 1e-9 * c_norm:
            z_null = v_null @ null_proj
            w_null_raw = z_null * c_tilde
            w_null_sum = math.fsum(w_null_raw.tolist())
            if abs(w_null_sum) > 0.0 and math.isfinite(w_null_sum):
                w_out = np.zeros(k, dtype=np.float64)
                w_out[pos_idx] = w_null_raw / w_null_sum
                return 0.0, np.ascontiguousarray(w_out, dtype=np.float64)

        # Per-null-vector support check catches collinear pairs obscured by a tiny-scale stream
        for j in range(v_null.shape[1]):
            v_j = v_null[:, j]
            v_clean = np.where(np.abs(v_j) > 1e-12, v_j, 0.0)
            v_clean_norm_sq = math.fsum((v_clean * v_clean).tolist())
            use_clean = False
            if v_clean_norm_sq > 0.0:
                with np.errstate(all="ignore"):
                    rq_clean = float(v_clean @ (corr @ v_clean))
                if math.isfinite(rq_clean) and abs(rq_clean) <= tol * v_clean_norm_sq:
                    use_clean = True
            v_use = v_clean if use_clean else v_j
            proj_j = math.fsum((v_use * c_tilde).tolist())
            support_j = math.fsum((np.abs(v_use) * np.abs(c_tilde)).tolist())
            if support_j > 0.0 and abs(proj_j) > 1e-10 * support_j:
                if not use_clean and abs(proj_j) <= 1e-12 * c_norm:
                    continue
                w_raw_j = v_use * c_tilde
                w_sum_j = math.fsum(w_raw_j.tolist())
                if abs(w_sum_j) > 0.0 and math.isfinite(w_sum_j):
                    w_cand = w_raw_j / w_sum_j
                    if bool(np.all(np.isfinite(w_cand))):
                        w_out = np.zeros(k, dtype=np.float64)
                        w_out[pos_idx] = w_cand + 0.0
                        return 0.0, np.ascontiguousarray(w_out + 0.0, dtype=np.float64)

    v_pos = evecs[:, pos]
    evals_pos = evals[pos]
    proj_pos = v_pos.T @ c_tilde
    denom = math.fsum(((proj_pos * proj_pos) / evals_pos).tolist())
    if not (math.isfinite(denom) and denom > 0.0):
        best_sub = int(np.argmin(sub_stds))
        best_i = pos_idx[best_sub]
        w_best = np.zeros(k, dtype=np.float64)
        w_best[best_i] = 1.0
        s_b = stds[best_i]
        var_b = s_b * s_b
        if not math.isfinite(var_b):
            raise _invalid("GLS variance overflowed float64")
        return _canon_zero(var_b), w_best

    z_pos = v_pos @ (proj_pos / evals_pos)
    w_raw = z_pos * c_tilde
    w_sum = math.fsum(w_raw.tolist())
    if not (math.isfinite(w_sum) and abs(w_sum) > 0.0):
        best_sub = int(np.argmin(sub_stds))
        best_i = pos_idx[best_sub]
        w_best = np.zeros(k, dtype=np.float64)
        w_best[best_i] = 1.0
        s_b = stds[best_i]
        var_b = s_b * s_b
        if not math.isfinite(var_b):
            raise _invalid("GLS variance overflowed float64")
        return _canon_zero(var_b), w_best

    w_out = np.zeros(k, dtype=np.float64)
    w_out[pos_idx] = w_raw / w_sum

    gls_std = min_std / math.sqrt(denom)
    if 1e-150 <= gls_std <= 1e150:
        gls_var = gls_std * gls_std
    else:
        log_gls_var = 2.0 * math.log(min_std) - math.log(denom)
        if log_gls_var > _LOG_OVERFLOW:
            raise _invalid("GLS portfolio variance overflowed float64")
        gls_var = math.exp(log_gls_var) if log_gls_var >= -745.0 else 0.0
    if not math.isfinite(gls_var):
        raise _invalid("GLS portfolio variance overflowed float64")
    return _canon_zero(gls_var), np.ascontiguousarray(w_out, dtype=np.float64)


def _two_stream_correlated_fusion_var(var_a: float, var_b: float, rho: float) -> float:
    """Exact 2-stream minimum-variance fusion matching ``optimal_correlated_fusion``."""
    scale = max(var_a, var_b)
    if scale == 0.0:
        return 0.0
    u0 = var_a / scale
    ur = var_b / scale
    su0 = math.sqrt(u0)
    sur = math.sqrt(ur)
    geom = math.sqrt(u0 * ur)
    denom = (su0 - sur) ** 2 + 2.0 * (1.0 - rho) * geom
    if denom <= 0.0:
        return _canon_zero(min(var_a, var_b))
    one_minus_rho_sq = max(0.0, (1.0 - rho) * (1.0 + rho))
    v_star = scale * ((u0 * ur * one_minus_rho_sq) / denom)
    if not math.isfinite(v_star):
        raise _invalid("correlated fusion variance overflowed float64")
    return _canon_zero(max(0.0, v_star))


def _freeze_meta_map(raw: object, name: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise _invalid(f"{name} must be a mapping, got {type(raw).__name__}")
    out: dict[str, Any] = {}
    for k in sorted(_check_nonempty_text(key, f"{name} key") for key in raw):
        v = raw[k]
        if v is None or isinstance(v, bool | str):
            out[k] = v
        elif isinstance(v, int | np.integer):
            out[k] = int(v)
        elif isinstance(v, float | np.floating):
            out[k] = _finite_float(v, f"{name}[{k!r}]")
        else:
            raise _invalid(
                f"{name}[{k!r}] must be a scalar JSON value (None/bool/int/float/str), "
                f"got {type(v).__name__}"
            )
    return MappingProxyType(out)


@dataclass(frozen=True)
class CandidateStreamSpec:
    """Hardware-agnostic specification of one candidate experiment or information stream."""

    name: str
    hardware_tier: HardwareTier
    estimated_cost_usd: float
    estimated_wall_seconds: float
    pilot_errors: NDArray[np.float64] | None = field(default=None, compare=False)
    prior_correlation_with_baseline: float | None = None
    expected_error_std: float | None = None
    stream_family: str = "general"
    recommended_lever: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        cname = _check_nonempty_text(self.name, "CandidateStreamSpec.name")
        if not isinstance(self.hardware_tier, str) or self.hardware_tier not in HARDWARE_TIERS:
            raise _invalid(
                f"CandidateStreamSpec.hardware_tier must be one of {', '.join(HARDWARE_TIERS)}, "
                f"got {self.hardware_tier!r}"
            )
        cost = _nonneg_float(self.estimated_cost_usd, "CandidateStreamSpec.estimated_cost_usd")
        wall = _nonneg_float(
            self.estimated_wall_seconds, "CandidateStreamSpec.estimated_wall_seconds"
        )
        pilot_arr: NDArray[np.float64] | None = None
        if self.pilot_errors is not None:
            pilot_arr = _coerce_1d_f64(
                self.pilot_errors, f"CandidateStreamSpec({cname!r}).pilot_errors", min_len=2
            )
            pilot_arr.setflags(write=False)

        prior_rho: float | None = None
        if self.prior_correlation_with_baseline is not None:
            prior_rho = _finite_float(
                self.prior_correlation_with_baseline,
                f"CandidateStreamSpec({cname!r}).prior_correlation_with_baseline",
            )
            if not (-1.0 <= prior_rho <= 1.0):
                raise _invalid(
                    f"prior_correlation_with_baseline must lie in [-1, 1], got {prior_rho!r}"
                )

        exp_std: float | None = None
        if self.expected_error_std is not None:
            exp_std = _nonneg_float(
                self.expected_error_std,
                f"CandidateStreamSpec({cname!r}).expected_error_std",
            )

        family = _check_nonempty_text(self.stream_family, "CandidateStreamSpec.stream_family")
        lever = (
            None
            if self.recommended_lever is None
            else _check_nonempty_text(
                self.recommended_lever, "CandidateStreamSpec.recommended_lever"
            )
        )
        frozen_meta = _freeze_meta_map(self.metadata, "CandidateStreamSpec.metadata")

        object.__setattr__(self, "name", cname)
        object.__setattr__(self, "estimated_cost_usd", cost)
        object.__setattr__(self, "estimated_wall_seconds", wall)
        object.__setattr__(self, "pilot_errors", pilot_arr)
        object.__setattr__(self, "prior_correlation_with_baseline", prior_rho)
        object.__setattr__(self, "expected_error_std", exp_std)
        object.__setattr__(self, "stream_family", family)
        object.__setattr__(self, "recommended_lever", lever)
        object.__setattr__(self, "metadata", frozen_meta)

    def to_json(self) -> dict[str, Any]:
        return {
            "estimated_cost_usd": self.estimated_cost_usd,
            "estimated_wall_seconds": self.estimated_wall_seconds,
            "expected_error_std": self.expected_error_std,
            "hardware_tier": self.hardware_tier,
            "has_pilot_errors": self.pilot_errors is not None,
            "metadata": dict(self.metadata),
            "name": self.name,
            "pilot_errors_digest": (
                None if self.pilot_errors is None else _array_content_digest(self.pilot_errors)
            ),
            "prior_correlation_with_baseline": self.prior_correlation_with_baseline,
            "recommended_lever": self.recommended_lever,
            "stream_family": self.stream_family,
        }


@dataclass(frozen=True)
class StreamOrthogonalityAudit:
    """Multi-stream orthogonality, GLS gain, VoI gate, and power audit for one candidate."""

    candidate_name: str
    hardware_tier: HardwareTier
    stream_family: str
    has_pilot_errors: bool
    candidate_error_std: float
    r2_multi_baseline: float
    independence_ratio: float
    max_pairwise_abs_corr: float
    most_correlated_baseline: str | None
    baseline_gls_variance: float
    projected_gls_variance: float
    gls_variance_reduction: float
    relative_variance_reduction: float
    projected_k_eff: float
    expected_metric_gain: float
    expected_voi_value: float
    voi_result: VoIStoppingResult
    cost_roi: float
    time_roi: float
    estimated_cost_usd: float
    estimated_wall_seconds: float
    panel_min_samples_required: int | None
    stein_min_samples_required: int | None
    panel_powered: bool
    verdict: ExperimentVerdict
    viable: bool
    next_lever: str
    rationale: str

    def to_json(self) -> dict[str, Any]:
        voi_json = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in self.voi_result.to_json().items()
        }
        return {
            "baseline_gls_variance": self.baseline_gls_variance,
            "candidate_error_std": self.candidate_error_std,
            "candidate_name": self.candidate_name,
            "cost_roi": self.cost_roi,
            "estimated_cost_usd": self.estimated_cost_usd,
            "estimated_wall_seconds": self.estimated_wall_seconds,
            "expected_metric_gain": self.expected_metric_gain,
            "expected_voi_value": self.expected_voi_value,
            "gls_variance_reduction": self.gls_variance_reduction,
            "hardware_tier": self.hardware_tier,
            "has_pilot_errors": self.has_pilot_errors,
            "independence_ratio": self.independence_ratio,
            "max_pairwise_abs_corr": self.max_pairwise_abs_corr,
            "most_correlated_baseline": self.most_correlated_baseline,
            "next_lever": self.next_lever,
            "panel_min_samples_required": self.panel_min_samples_required,
            "panel_powered": self.panel_powered,
            "projected_gls_variance": self.projected_gls_variance,
            "projected_k_eff": self.projected_k_eff,
            "r2_multi_baseline": self.r2_multi_baseline,
            "rationale": self.rationale,
            "relative_variance_reduction": self.relative_variance_reduction,
            "stein_min_samples_required": self.stein_min_samples_required,
            "stream_family": self.stream_family,
            "time_roi": self.time_roi,
            "verdict": self.verdict,
            "viable": self.viable,
            "voi_result": voi_json,
        }


@dataclass(frozen=True)
class ExperimentPreRegistration:
    """Cryptographically locked experiment pre-registration created before compute spend."""

    preregistration_digest: str
    dataset_digest: str
    baseline_stream_names: tuple[str, ...]
    baseline_digests: Mapping[str, str]
    candidate_names: tuple[str, ...]
    primary_metric: str
    alpha: float
    min_independence_ratio: float
    min_voi_roi: float
    hardware_gate_rule: str
    stopping_rule: str
    notes: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "baseline_digests": dict(self.baseline_digests),
            "baseline_stream_names": list(self.baseline_stream_names),
            "candidate_names": list(self.candidate_names),
            "dataset_digest": self.dataset_digest,
            "hardware_gate_rule": self.hardware_gate_rule,
            "min_independence_ratio": self.min_independence_ratio,
            "min_voi_roi": self.min_voi_roi,
            "notes": self.notes,
            "preregistration_digest": self.preregistration_digest,
            "primary_metric": self.primary_metric,
            "stopping_rule": self.stopping_rule,
        }


@dataclass(frozen=True)
class ExperimentPlanReport:
    """Cross-tier experiment & information-portfolio decision report."""

    selected_candidate: str | None
    selected_verdict: str
    should_escalate_compute: bool
    cached_streams_preserved: tuple[str, ...]
    baseline_k_eff: float
    baseline_gls_variance: float
    panel_size: int
    audits: tuple[StreamOrthogonalityAudit, ...]
    ranked_execution_order: tuple[str, ...]
    cascade_plan: CascadePlan | None
    preregistration: ExperimentPreRegistration
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "audits": [a.to_json() for a in self.audits],
            "baseline_gls_variance": self.baseline_gls_variance,
            "baseline_k_eff": self.baseline_k_eff,
            "cached_streams_preserved": list(self.cached_streams_preserved),
            "cascade_plan": None if self.cascade_plan is None else self.cascade_plan.to_json(),
            "digest": self.digest,
            "panel_size": self.panel_size,
            "preregistration": self.preregistration.to_json(),
            "ranked_execution_order": list(self.ranked_execution_order),
            "selected_candidate": self.selected_candidate,
            "selected_verdict": self.selected_verdict,
            "should_escalate_compute": self.should_escalate_compute,
        }


def _recommend_next_lever(
    *,
    spec: CandidateStreamSpec,
    verdict: ExperimentVerdict,
) -> str:
    if spec.recommended_lever is not None:
        return spec.recommended_lever
    if verdict == "skip_correlated":
        return "reuse_cached_baseline_and_seek_orthogonal_stream"
    if verdict == "underpowered_panel":
        if spec.hardware_tier == "active_labeling":
            return "select_anchor_labeling_samples"
        return "select_active_probes_d_optimal"
    if verdict == "stop_voi_saturated":
        return "prior_anchored_map_fit"
    if verdict == "exceeds_budget":
        return "multifidelity_cv_gate"
    if spec.hardware_tier == "architecture_surgery":
        if spec.stream_family == "modality_excision":
            return "excise_modality"
        return "propose_architecture_mutations"
    if spec.hardware_tier == "active_labeling":
        return "select_anchor_labeling_samples"
    if spec.stream_family == "sensor_modality":
        return "fit_platonic_bridge"
    if spec.stream_family == "latent_transfer":
        return "unlock_dark_memories"
    if spec.stream_family == "calibration":
        return "ledoit_wolf_covariance"
    if spec.stream_family in ("retrieval", "physics_prior"):
        return "optimal_correlated_fusion"
    if spec.hardware_tier == "cpu":
        return "prior_anchored_map_fit"
    if spec.hardware_tier == "local_gpu":
        return "fit_platonic_bridge"
    return "unlock_dark_memories"


def plan_next_experiment(
    baseline_errors: Mapping[str, Any] | Sequence[tuple[str, CachedPredictionEntry, Any]] | None,
    candidates: Sequence[CandidateStreamSpec],
    *,
    dataset_digest: str,
    prediction_cache: PredictionCache | None = None,
    baseline_cache_keys: Sequence[str] | None = None,
    ground_truth: Any = None,
    primary_metric: str = "mse",
    value_per_unit_gain: float = 1.0,
    min_independence_ratio: float = 0.15,
    min_voi_roi: float = 1.0,
    max_budget_usd: float | None = None,
    alpha: float = 0.05,
    min_detectable_effect: float | None = None,
    preregistration_notes: str = "",
) -> ExperimentPlanReport:
    """Plan the highest-ROI cross-tier experiment while preserving cached baseline streams.

    Projects each candidate error vector orthogonal to the entire cached baseline error span
    via column-equilibrated SVD + Classical Gram-Schmidt twice (CGS2), computes exact
    multi-stream GLS variance reduction, composes
    :func:`arah.fb.epistasis.correlated_portfolio_bounds`, :func:`voi_stopping_bound`,
    :func:`smith_cascade_order`, :func:`chernoff_stein_sample_floor`, and
    :func:`fano_lecam_minimax_floor`, and emits a cryptographically fingerprinted
    :class:`ExperimentPreRegistration` prior to spending compute.
    """
    ddig = _check_nonempty_text(dataset_digest, "dataset_digest")
    metric_name = _check_nonempty_text(primary_metric, "primary_metric")
    val_per_gain = _positive_float(value_per_unit_gain, "value_per_unit_gain")
    min_indep = _finite_float(min_independence_ratio, "min_independence_ratio")
    if not (0.0 <= min_indep <= 1.0):
        raise _invalid(f"min_independence_ratio must lie in [0, 1], got {min_indep!r}")
    min_roi = _nonneg_float(min_voi_roi, "min_voi_roi")
    budget_cap = None if max_budget_usd is None else _nonneg_float(max_budget_usd, "max_budget_usd")
    a = _open_unit_float(alpha, "alpha")
    mde = (
        None
        if min_detectable_effect is None
        else _positive_float(min_detectable_effect, "min_detectable_effect")
    )
    if not isinstance(preregistration_notes, str):
        raise _invalid(
            f"preregistration_notes must be a str, got {type(preregistration_notes).__name__}"
        )
    try:
        preregistration_notes.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid("preregistration_notes contains invalid UTF-8 surrogates") from exc

    if isinstance(candidates, str | bytes) or not isinstance(candidates, Sequence):
        raise _invalid(
            f"candidates must be a non-empty sequence of CandidateStreamSpec, "
            f"got {type(candidates).__name__}"
        )
    cand_list = list(candidates)
    if not cand_list:
        raise _invalid("candidates must be non-empty")
    seen_cands: set[str] = set()
    for idx, c in enumerate(cand_list):
        if not isinstance(c, CandidateStreamSpec):
            raise _invalid(
                f"candidates[{idx}] must be a CandidateStreamSpec, got {type(c).__name__}"
            )
        if c.name in seen_cands:
            raise _invalid(f"duplicate candidate name {c.name!r}")
        seen_cands.add(c.name)

    # Resolve baseline error streams from mapping, cached-entry tuples, and/or PredictionCache
    gt_arr: NDArray[np.float64] | None = (
        None if ground_truth is None else _coerce_1d_f64(ground_truth, "ground_truth", min_len=2)
    )
    base_names: list[str] = []
    base_arrays: list[NDArray[np.float64]] = []
    base_digests: dict[str, str] = {}
    seen_base: set[str] = set()

    def _add_baseline(name: str, arr: NDArray[np.float64], digest_str: str) -> None:
        clean_name = _check_nonempty_text(name, "baseline stream name")
        if clean_name in seen_base:
            raise _invalid(f"duplicate baseline stream name {clean_name!r}")
        seen_base.add(clean_name)
        base_names.append(clean_name)
        base_arrays.append(arr)
        base_digests[clean_name] = digest_str

    if baseline_errors is not None:
        if isinstance(baseline_errors, Mapping):
            for raw_k in sorted(
                _check_nonempty_text(k, "baseline_errors key") for k in baseline_errors
            ):
                arr_k = _coerce_1d_f64(
                    baseline_errors[raw_k], f"baseline_errors[{raw_k!r}]", min_len=2
                )
                _add_baseline(raw_k, arr_k, _array_content_digest(arr_k))
        elif not isinstance(baseline_errors, str | bytes) and isinstance(baseline_errors, Sequence):
            seq_resolved: list[tuple[str, CachedPredictionEntry, NDArray[np.float64]]] = []
            for idx, item in enumerate(baseline_errors):
                if not isinstance(item, tuple) or len(item) != 3:
                    raise _invalid(
                        f"baseline_errors[{idx}] must be (name, CachedPredictionEntry, errors)"
                    )
                raw_name, raw_entry, raw_err = item
                clean_name = _check_nonempty_text(raw_name, f"baseline_errors[{idx}][0]")
                if not isinstance(raw_entry, CachedPredictionEntry):
                    raise _invalid(
                        f"baseline_errors[{idx}][1] must be a CachedPredictionEntry, "
                        f"got {type(raw_entry).__name__}"
                    )
                arr_i = _coerce_1d_f64(raw_err, f"baseline_errors[{idx}][2]", min_len=2)
                seq_resolved.append((clean_name, raw_entry, arr_i))
            seq_resolved.sort(key=lambda triple: (triple[0], triple[1].cache_key))
            for clean_name, raw_entry, arr_i in seq_resolved:
                _add_baseline(clean_name, arr_i, raw_entry.cache_key)
        else:
            raise _invalid(
                "baseline_errors must be a mapping, sequence of "
                "(name, CachedPredictionEntry, errors), or None"
            )

    if baseline_cache_keys is not None:
        if prediction_cache is None or not isinstance(prediction_cache, PredictionCache):
            raise _invalid(
                "prediction_cache must be a PredictionCache when baseline_cache_keys is provided"
            )
        if isinstance(baseline_cache_keys, str | bytes) or not isinstance(
            baseline_cache_keys, Sequence
        ):
            raise _invalid("baseline_cache_keys must be a sequence of cache key strings")
        cached_resolved: list[tuple[CachedPredictionEntry, NDArray[np.float64]]] = []
        for key in baseline_cache_keys:
            vals, entry = prediction_cache.get(key, verify_digest=True)
            flat = np.ascontiguousarray(vals.reshape(-1), dtype=np.float64)
            if gt_arr is not None:
                if flat.size != gt_arr.size:
                    raise _invalid(
                        f"cached stream {entry.stream_name!r} length ({flat.size}) does not match "
                        f"ground_truth length ({gt_arr.size})"
                    )
                with np.errstate(all="ignore"):
                    err_vec = np.ascontiguousarray(flat - gt_arr, dtype=np.float64)
                if not bool(np.all(np.isfinite(err_vec))):
                    raise _invalid(
                        f"residuals for cached stream {entry.stream_name!r} overflowed float64"
                    )
            else:
                err_vec = flat
            err_checked = _coerce_1d_f64(err_vec, f"cached stream {entry.stream_name!r}", min_len=2)
            cached_resolved.append((entry, err_checked))
        cached_resolved.sort(key=lambda pair: (pair[0].stream_name, pair[0].cache_key))
        for entry, err_checked in cached_resolved:
            _add_baseline(entry.stream_name, err_checked, entry.cache_key)

    if not base_names:
        raise _invalid(
            "at least one baseline error stream must be supplied via baseline_errors or "
            "prediction_cache + baseline_cache_keys"
        )

    panel_n = int(base_arrays[0].size)
    for b_name, b_arr in zip(base_names, base_arrays, strict=True):
        if int(b_arr.size) != panel_n:
            raise _invalid(
                f"baseline stream {b_name!r} length ({b_arr.size}) != panel_size ({panel_n})"
            )

    # Center baseline streams and build column-equilibrated orthonormal basis Q0 via thin SVD
    base_centered: list[NDArray[np.float64]] = []
    base_units: list[NDArray[np.float64]] = []
    base_stds: list[float] = []
    base_exact_zero: list[bool] = []
    nonzero_units: list[NDArray[np.float64]] = []
    for b_arr in base_arrays:
        c_vec, u_vec, _norm_v, std_v = _center_and_norm_scale_safe(b_arr)
        base_centered.append(c_vec)
        base_units.append(u_vec)
        base_stds.append(std_v)
        base_exact_zero.append(bool(np.all(b_arr == 0.0)))
        if std_v > 0.0:
            nonzero_units.append(u_vec)

    if nonzero_units:
        u_stack = np.column_stack(nonzero_units)
        u_svd, sv, _ = np.linalg.svd(u_stack, full_matrices=False)
        sv_max = float(sv[0]) if sv.size > 0 else 0.0
        rank_tol = max(panel_n, len(nonzero_units)) * np.finfo(np.float64).eps * sv_max
        q0 = np.ascontiguousarray(u_svd[:, sv > rank_tol], dtype=np.float64)
    else:
        q0 = np.zeros((panel_n, 0), dtype=np.float64)

    # Baseline GLS variance, composite error vector, and k_eff via correlated_portfolio_bounds
    k0 = len(base_names)
    base_gls_var, base_gls_w = _gls_portfolio_variance_and_weights(
        base_units, base_stds, panel_n, exact_zero_mask=base_exact_zero
    )
    base_mat = np.column_stack(base_centered)
    with np.errstate(all="ignore"):
        base_comp_err = np.ascontiguousarray(base_mat @ base_gls_w, dtype=np.float64)

    # Lazy import from arah.fb.epistasis (pure NumPy + stdlib, zero torch/fcntl/arah.store)
    from arah.fb.epistasis import correlated_portfolio_bounds

    def _compute_portfolio_k_eff(
        units: Sequence[NDArray[np.float64]], stds_seq: Sequence[float]
    ) -> float:
        m_s = len(units)
        if m_s <= 1:
            return 1.0
        off_corrs: list[float] = []
        for i in range(m_s):
            for j in range(i + 1, m_s):
                if stds_seq[i] == 0.0 or stds_seq[j] == 0.0:
                    rho_ij = 1.0
                else:
                    rho_ij = max(-1.0, min(1.0, float(np.dot(units[i], units[j]))))
                off_corrs.append(max(0.0, rho_ij))
        rho_bar = math.fsum(off_corrs) / float(len(off_corrs)) if off_corrs else 0.0
        pb = correlated_portfolio_bounds(
            [0.5] * m_s, min(1.0, max(0.0, rho_bar)), total_budget_k=m_s
        )
        return _canon_zero(pb.k_eff)

    baseline_k_eff = _compute_portfolio_k_eff(base_units, base_stds)

    # Evaluate every candidate stream
    metric_is_linear = metric_name.strip().lower() in {"rmse", "mae", "std"}
    audits: list[StreamOrthogonalityAudit] = []

    for spec in cand_list:
        has_pilot = spec.pilot_errors is not None
        if spec.pilot_errors is not None:
            if int(spec.pilot_errors.size) != panel_n:
                raise _invalid(
                    f"candidate {spec.name!r} pilot_errors length ({spec.pilot_errors.size}) "
                    f"must equal panel_size ({panel_n})"
                )
            c_cand, u_cand, _norm_c, cand_std = _center_and_norm_scale_safe(spec.pilot_errors)

            if cand_std == 0.0:
                r2_multi = 1.0
                indep_ratio = 0.0
                max_abs_corr = 0.0
                most_corr_name: str | None = base_names[0]
                proj_gls_var = base_gls_var
                gls_red = 0.0
                proj_k_eff = baseline_k_eff
                new_comp_err: NDArray[np.float64] | None = base_comp_err
            else:
                # Classical Gram-Schmidt twice (CGS2) against entire baseline span Q0
                if q0.shape[1] > 0:
                    resid = u_cand - q0 @ (q0.T @ u_cand)
                    resid = resid - q0 @ (q0.T @ resid)
                    orth_sq = float(np.dot(resid, resid))
                    indep_ratio = _canon_zero(max(0.0, min(1.0, orth_sq)))
                    r2_multi = _canon_zero(max(0.0, min(1.0, 1.0 - indep_ratio)))
                else:
                    indep_ratio = 1.0
                    r2_multi = 0.0

                pair_abs: list[tuple[float, str]] = []
                for b_name, b_u, b_s in zip(base_names, base_units, base_stds, strict=True):
                    rho_k = 0.0 if b_s == 0.0 else max(-1.0, min(1.0, float(np.dot(u_cand, b_u))))
                    pair_abs.append((abs(rho_k), b_name))
                max_abs_corr, most_corr_name = max(pair_abs, key=lambda pair: (pair[0], pair[1]))
                max_abs_corr = _canon_zero(max_abs_corr)

                aug_units = [*base_units, u_cand]
                aug_stds = [*base_stds, cand_std]
                aug_exact_zero = [*base_exact_zero, bool(np.all(spec.pilot_errors == 0.0))]
                if indep_ratio <= 1e-12:
                    # Collinear candidate in baseline span: prevent affine extrapolation artifact
                    proj_gls_var = base_gls_var
                    gls_red = 0.0
                    new_comp_err = base_comp_err
                else:
                    raw_proj_var, aug_w = _gls_portfolio_variance_and_weights(
                        aug_units, aug_stds, panel_n, exact_zero_mask=aug_exact_zero
                    )
                    proj_gls_var = min(base_gls_var, raw_proj_var)
                    gls_red = _canon_zero(max(0.0, base_gls_var - proj_gls_var))
                    aug_mat = np.column_stack([*base_centered, c_cand])
                    with np.errstate(all="ignore"):
                        new_comp_err = np.ascontiguousarray(aug_mat @ aug_w, dtype=np.float64)
                proj_k_eff = _compute_portfolio_k_eff(aug_units, aug_stds)
        else:
            rho_prior = (
                0.0
                if spec.prior_correlation_with_baseline is None
                else spec.prior_correlation_with_baseline
            )
            cand_std = (
                math.sqrt(base_gls_var)
                if spec.expected_error_std is None
                else spec.expected_error_std
            )
            r2_multi = _canon_zero(min(1.0, max(0.0, rho_prior * rho_prior)))
            indep_ratio = _canon_zero(max(0.0, 1.0 - r2_multi))
            max_abs_corr = _canon_zero(abs(rho_prior))
            most_corr_name = None
            cand_var = cand_std * cand_std
            if not math.isfinite(cand_var):
                raise _invalid(f"candidate {spec.name!r} expected_error_std^2 overflowed float64")
            if cand_std == 0.0:
                proj_gls_var = base_gls_var
                gls_red = 0.0
            else:
                raw_proj_var = _two_stream_correlated_fusion_var(base_gls_var, cand_var, rho_prior)
                proj_gls_var = min(base_gls_var, raw_proj_var)
                gls_red = _canon_zero(max(0.0, base_gls_var - proj_gls_var))
            # Portfolio k_eff with 1 additional stream correlated at max(0, rho_prior)
            pb_new = correlated_portfolio_bounds(
                [0.5] * (k0 + 1),
                min(1.0, max(0.0, rho_prior)),
                total_budget_k=k0 + 1,
            )
            proj_k_eff = _canon_zero(pb_new.k_eff)
            new_comp_err = None

        rel_var_red = (
            _canon_zero(min(1.0, max(0.0, gls_red / base_gls_var))) if base_gls_var > 0.0 else 0.0
        )
        if metric_is_linear:
            expected_gain = _canon_zero(max(0.0, math.sqrt(base_gls_var) - math.sqrt(proj_gls_var)))
        else:
            expected_gain = gls_red

        # Marginal Value of Information via existing voi_stopping_bound
        value_gain = val_per_gain * expected_gain
        if not math.isfinite(value_gain):
            raise _invalid(f"candidate {spec.name!r} value_gain overflowed float64")
        if value_gain > 0.0:
            prior_sigma = 2.0 * value_gain
            obs_tau = prior_sigma / math.sqrt(float(panel_n))
            if not (math.isfinite(prior_sigma) and math.isfinite(obs_tau)):
                raise _invalid(f"candidate {spec.name!r} VoI scale overflowed float64")
            voi_res = voi_stopping_bound(
                prior_sigma=prior_sigma,
                obs_noise_tau=obs_tau,
                gap_delta=0.0,
                eval_cost=spec.estimated_cost_usd,
            )
            exp_voi = _canon_zero(voi_res.voi_upper)
        else:
            voi_res = voi_stopping_bound(
                prior_sigma=1e-15,
                obs_noise_tau=1.0,
                gap_delta=1.0,
                eval_cost=max(spec.estimated_cost_usd, 1e-12),
            )
            exp_voi = 0.0

        cost_denom = max(spec.estimated_cost_usd, 1e-9)
        wall_denom = max(spec.estimated_wall_seconds, 1e-9)
        cost_roi = _canon_zero(exp_voi / cost_denom)
        time_roi = _canon_zero(exp_voi / wall_denom)
        if not (math.isfinite(cost_roi) and math.isfinite(time_roi)):
            raise _invalid(f"candidate {spec.name!r} ROI overflowed float64")

        # Panel statistical power check via fano_lecam_minimax_floor & chernoff_stein_sample_floor
        target_eff = expected_gain if mde is None else mde
        kl_per_sample = 0.0
        if (
            math.isfinite(target_eff)
            and math.isfinite(base_gls_var)
            and math.isfinite(gls_red)
            and target_eff > 0.0
            and base_gls_var > 0.0
            and gls_red > 0.0
        ):
            if (
                new_comp_err is not None
                and has_pilot
                and bool(np.all(np.isfinite(base_comp_err)))
                and bool(np.all(np.isfinite(new_comp_err)))
            ):
                log_diff_std: float | None = None
                with np.errstate(all="ignore"):
                    if metric_is_linear:
                        pair_diff = np.abs(base_comp_err) - np.abs(new_comp_err)
                        if bool(np.all(np.isfinite(pair_diff))):
                            _, _, _, diff_std = _center_and_norm_scale_safe(pair_diff)
                            if math.isfinite(diff_std) and diff_std > 0.0:
                                log_diff_std = math.log(diff_std)
                    else:
                        # Scale-safe squared error difference in log-space
                        s_comp = _pow2_scale(
                            max(
                                float(np.max(np.abs(base_comp_err))),
                                float(np.max(np.abs(new_comp_err))),
                                1e-300,
                            )
                        )
                        base_s = base_comp_err / s_comp
                        new_s = new_comp_err / s_comp
                        pair_diff_s = (base_s * base_s) - (new_s * new_s)
                        if bool(np.all(np.isfinite(pair_diff_s))):
                            _, _, _, diff_std_s = _center_and_norm_scale_safe(pair_diff_s)
                            if math.isfinite(diff_std_s) and diff_std_s > 0.0:
                                log_diff_std = math.log(diff_std_s) + 2.0 * math.log(s_comp)
                if log_diff_std is not None and math.isfinite(log_diff_std):
                    log_kl = math.log(0.5) + 2.0 * (math.log(target_eff) - log_diff_std)
                    kl_per_sample = 0.0 if log_kl < -745.0 else _safe_exp(log_kl)
                else:
                    kl_per_sample = 0.25 * rel_var_red
            else:
                if metric_is_linear:
                    # 0.5 * (target_eff / sqrt(base_gls_var))^2 in log-space
                    log_kl = math.log(0.5) + 2.0 * math.log(target_eff) - math.log(base_gls_var)
                else:
                    # Gaussian squared-error paired difference SNR in log-space:
                    # Var(e_0^2 - e_1^2) ~= 2 * v0 * delta_v
                    # => D_KL = 0.25 * target_eff^2 / (v0 * delta_v)
                    log_kl = (
                        math.log(0.25)
                        + 2.0 * math.log(target_eff)
                        - math.log(base_gls_var)
                        - math.log(gls_red)
                    )
                kl_per_sample = 0.0 if log_kl < -745.0 else _safe_exp(log_kl)

        if not math.isfinite(kl_per_sample):
            kl_per_sample = 1e6
        stein_rep = chernoff_stein_sample_floor(kl_per_sample, alpha=a, beta=a)
        minimax_rep = fano_lecam_minimax_floor(
            num_hypotheses=2,
            kl_diameter_per_sample=kl_per_sample,
            target_error=a,
            n_samples=panel_n,
        )
        panel_min_n = minimax_rep.minimax_min_samples
        stein_min_n = stein_rep.stein_min_samples
        is_powered = bool(minimax_rep.panel_powered) if kl_per_sample > 0.0 else False

        # Verdict routing
        verdict: ExperimentVerdict
        if indep_ratio < min_indep or gls_red <= 0.0:
            verdict = "skip_correlated"
            rationale = (
                f"Rejected: multi-stream independence ratio {indep_ratio:.4f} "
                f"(R^2_multi={r2_multi:.4f}, max |rho|={max_abs_corr:.4f}) is below "
                f"threshold {min_indep:.4f} or yields zero GLS variance reduction."
            )
        elif budget_cap is not None and spec.estimated_cost_usd > budget_cap:
            verdict = "exceeds_budget"
            rationale = (
                f"Deferred: estimated cost ${spec.estimated_cost_usd:.4g} exceeds "
                f"max_budget_usd=${budget_cap:.4g}."
            )
        elif not is_powered:
            verdict = "underpowered_panel"
            rationale = (
                f"Blocked: panel_size={panel_n} is below Le Cam minimax power floor "
                f"n_min={panel_min_n} (Stein floor={stein_min_n}) at alpha={a:g}."
            )
        elif voi_res.should_stop or cost_roi < min_roi:
            verdict = "stop_voi_saturated"
            rationale = (
                f"Stopped: VoI upper bound {exp_voi:.4g} vs cost {spec.estimated_cost_usd:.4g} "
                f"(ROI={cost_roi:.4g} < min_voi_roi={min_roi:.4g}); marginal value is saturated."
            )
        else:
            verdict = _TIER_TO_VERDICT[spec.hardware_tier]
            rationale = (
                f"Approved ({verdict}): independence={indep_ratio:.4f}, "
                f"GLS variance reduction={rel_var_red:.2%}, VoI={exp_voi:.4g}, "
                f"cost ROI={cost_roi:.4g}, powered on N={panel_n} >= {panel_min_n}."
            )

        viable = verdict in (
            "run_local_cpu",
            "escalate_local_gpu",
            "launch_remote_pod",
            "acquire_active_labels",
            "metamorphose_or_carve_architecture",
        )
        lever = _recommend_next_lever(spec=spec, verdict=verdict)

        audits.append(
            StreamOrthogonalityAudit(
                candidate_name=spec.name,
                hardware_tier=spec.hardware_tier,
                stream_family=spec.stream_family,
                has_pilot_errors=has_pilot,
                candidate_error_std=_canon_zero(cand_std),
                r2_multi_baseline=r2_multi,
                independence_ratio=indep_ratio,
                max_pairwise_abs_corr=max_abs_corr,
                most_correlated_baseline=most_corr_name,
                baseline_gls_variance=base_gls_var,
                projected_gls_variance=_canon_zero(proj_gls_var),
                gls_variance_reduction=gls_red,
                relative_variance_reduction=rel_var_red,
                projected_k_eff=proj_k_eff,
                expected_metric_gain=expected_gain,
                expected_voi_value=exp_voi,
                voi_result=voi_res,
                cost_roi=cost_roi,
                time_roi=time_roi,
                estimated_cost_usd=spec.estimated_cost_usd,
                estimated_wall_seconds=spec.estimated_wall_seconds,
                panel_min_samples_required=panel_min_n,
                stein_min_samples_required=stein_min_n,
                panel_powered=is_powered,
                verdict=verdict,
                viable=viable,
                next_lever=lever,
                rationale=rationale,
            )
        )

    # Optimal cross-tier execution order via existing smith_cascade_order
    viable_audits = [au for au in audits if au.viable]
    cascade_plan: CascadePlan | None = None
    if viable_audits:
        # Map each viable candidate to a screening stage whose elimination probability is
        # proportional to expected VoI value (so Smith's ratio cost / (1 - pass_rate) ranks by
        # descending cross-tier ROI).
        max_voi = max(au.expected_voi_value for au in viable_audits)
        stage_lookup = {au.candidate_name: au for au in viable_audits}
        stages: list[CascadeStage] = []
        for au in viable_audits:
            eff_cost = max(au.estimated_cost_usd, 1e-9)
            elim_prob = 0.5 * (au.expected_voi_value / max_voi) if max_voi > 0.0 else 0.5
            elim_prob = min(1.0 - 1e-6, max(1e-6, elim_prob))
            stages.append(
                CascadeStage(name=au.candidate_name, cost=eff_cost, pass_rate=1.0 - elim_prob)
            )
        cascade_plan = smith_cascade_order(stages)
        ranked_viable = sorted(
            viable_audits,
            key=lambda au: (
                -au.cost_roi,
                -au.time_roi,
                [st.name for st in cascade_plan.stages].index(au.candidate_name),
                au.candidate_name,
            ),
        )
        ranked_order = tuple(au.candidate_name for au in ranked_viable)
        selected_audit = ranked_viable[0]
        selected_candidate: str | None = selected_audit.candidate_name
        selected_verdict = selected_audit.verdict
        should_escalate = selected_audit.hardware_tier != "cpu"
        # Ensure cascade_plan reflects same candidate ordering when ROI ratios match
        _ = stage_lookup
    else:
        ranked_order = ()
        selected_candidate = None
        top_rejected = max(
            audits,
            key=lambda au: (au.expected_voi_value, au.independence_ratio, au.candidate_name),
        )
        selected_verdict = top_rejected.verdict
        should_escalate = False

    hardware_gate_rule = (
        f"Require independence_ratio >= {min_indep:g}, panel_powered at alpha={a:g}, "
        f"VoI > cost with cost_roi >= {min_roi:g}"
        + (f", estimated_cost_usd <= {budget_cap:g}" if budget_cap is not None else "")
        + "."
    )
    stopping_rule = (
        f"Stop compute escalation when VoI upper bound <= cost, ROI < {min_roi:g}, "
        f"or independence_ratio < {min_indep:g}."
    )
    prereg_payload = {
        "alpha": _canon_zero(a),
        "baseline_digests": {k: base_digests[k] for k in base_names},
        "baseline_stream_names": list(base_names),
        "candidate_names": [c.name for c in cand_list],
        "dataset_digest": ddig,
        "hardware_gate_rule": hardware_gate_rule,
        "min_independence_ratio": _canon_zero(min_indep),
        "min_voi_roi": _canon_zero(min_roi),
        "notes": preregistration_notes,
        "primary_metric": metric_name,
        "stopping_rule": stopping_rule,
        "version": _PREREG_VERSION,
    }
    prereg_digest = canonical_digest(prereg_payload)
    prereg = ExperimentPreRegistration(
        preregistration_digest=prereg_digest,
        dataset_digest=ddig,
        baseline_stream_names=tuple(base_names),
        baseline_digests=MappingProxyType({k: base_digests[k] for k in base_names}),
        candidate_names=tuple(c.name for c in cand_list),
        primary_metric=metric_name,
        alpha=_canon_zero(a),
        min_independence_ratio=_canon_zero(min_indep),
        min_voi_roi=_canon_zero(min_roi),
        hardware_gate_rule=hardware_gate_rule,
        stopping_rule=stopping_rule,
        notes=preregistration_notes,
    )

    report_payload = {
        "audits": [au.to_json() for au in audits],
        "baseline_gls_variance": base_gls_var,
        "baseline_k_eff": baseline_k_eff,
        "cached_streams_preserved": list(base_names),
        "cascade_plan": None if cascade_plan is None else cascade_plan.to_json(),
        "panel_size": panel_n,
        "preregistration": prereg.to_json(),
        "ranked_execution_order": list(ranked_order),
        "selected_candidate": selected_candidate,
        "selected_verdict": selected_verdict,
        "should_escalate_compute": should_escalate,
        "version": _PLAN_VERSION,
    }
    report_digest = canonical_digest(report_payload)

    return ExperimentPlanReport(
        selected_candidate=selected_candidate,
        selected_verdict=selected_verdict,
        should_escalate_compute=should_escalate,
        cached_streams_preserved=tuple(base_names),
        baseline_k_eff=baseline_k_eff,
        baseline_gls_variance=base_gls_var,
        panel_size=panel_n,
        audits=tuple(audits),
        ranked_execution_order=ranked_order,
        cascade_plan=cascade_plan,
        preregistration=prereg,
        digest=report_digest,
    )
