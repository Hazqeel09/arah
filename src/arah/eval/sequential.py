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
import heapq
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from arah.errors import EvalError

__all__ = [
    "BootstrapCIResult",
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
    "MultiFidelityPlan",
    "OnlineEController",
    "OnlineStepResult",
    "StabilityVerdict",
    "VoIStoppingResult",
    "YieldBounds",
    "certification_sample_size",
    "combine_evalues_mixture",
    "combine_evalues_product",
    "e_bh",
    "e_bonferroni",
    "e_closure",
    "fixed_horizon_bootstrap_ci",
    "grapa_eprocess",
    "multifidelity_cv_gate",
    "paired_eb_eprocess",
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
    x = float(value)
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
