"""Measurement-noise scaling law (3rd axis of scaling: Measurement SNR).

Fits the saturating logarithmic channel law

.. math::

    \\mathcal{I}(\\eta) = \\mathcal{I}_{\\max} \\cdot
        \\frac{\\ln(1 + (e - 1)\\,\\eta / \\bar{\\eta})}
             {\\ln(1 + (e - 1)\\,\\eta / \\bar{\\eta}) + 1}

where :math:`\\mathcal{I}_{\\max} > 0` is the asymptotic clean-measurement information ceiling
(in nats) and :math:`\\bar{\\eta} > 0` is the exact half-saturation noise-sensitivity threshold
satisfying :math:`\\mathcal{I}(\\bar{\\eta}) = \\mathcal{I}_{\\max} / 2`.

Provides:
- :func:`fit_noise_scaling_law`: globally optimal, deterministic 1-D log-grid + golden-section
  fit with closed-form :math:`\\mathcal{I}_{\\max}^*(\\bar{\\eta})` and leave-one-SNR-out CV.
- :func:`probe_noise_scaling`: domain-agnostic calibrated noise-injection probe reusing
  :func:`arah.fb.solvers.ridge_fit` (Woodbury/PRESS exact LOO) to obtain the Gaussian-channel
  mutual-information lower bound :math:`\\hat{I} = -\\tfrac{1}{2}\\ln(1 - R^2_{\\text{LOO}})`.
- :func:`compare_architecture_noise_robustness`: compares two architectures on the
  :math:`(\\mathcal{I}_{\\max}, \\bar{\\eta})` robustness frontier and solves for the exact
  crossover SNR when a ceiling-vs-robustness trade-off exists.
- :func:`diagnose_three_axis_bottleneck`: unifies Capacity x Data x Measurement-SNR into a
  single actionable diagnosis.

Off-POSIX safe: pure Python stdlib + NumPy at import time (zero eager imports of
``arah.store``, ``arah.meter``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest, canonical_dumps
from arah.cap.scaling import BottleneckKind, ScalingReport
from arah.errors import CapacityError, FeedbackError

__all__ = [
    "ComputeMultiplierReport",
    "NoiseKind",
    "NoiseRegime",
    "NoiseRobustnessComparison",
    "NoiseScalingFit",
    "NoiseScalingPoint",
    "PowerLawLossFit",
    "SamplingVerdict",
    "StochasticSamplingDiagnosis",
    "ThreeAxisAction",
    "ThreeAxisBottleneck",
    "ThreeAxisDiagnosis",
    "ThreeAxisMallowsReport",
    "compare_architecture_noise_robustness",
    "compute_multiplier_report",
    "diagnose_stochastic_sampling",
    "diagnose_three_axis_bottleneck",
    "fit_noise_scaling_law",
    "probe_noise_scaling",
    "three_axis_mallows_audit",
]

NoiseKind = Literal["gaussian", "multiplicative", "feature_dropout"]
SamplingVerdict = Literal["worth_sampling", "noise_saturated"]

ThreeAxisBottleneck = Literal[
    "noise_limited",
    "capacity_limited",
    "data_limited",
    "balanced_or_saturated",
]

ThreeAxisAction = Literal[
    "denoise_or_increase_snr",
    "switch_to_noise_robust_architecture",
    "scale_capacity",
    "acquire_more_data",
    "refine_representation",
]

_INVALID = "cap.invalid"
_INSUFFICIENT_POINTS = "cap.noise_insufficient_points"
_DEGENERATE_SIGNAL = "cap.noise_degenerate_signal"
_DEGENERATE_TARGETS = "cap.noise_degenerate_targets"
_OVERFLOW = "cap.noise_overflow"

_E_MINUS_1 = math.expm1(1.0)
_LOG_E_MINUS_1 = math.log(_E_MINUS_1)
_LOG_TWO = math.log(2.0)
_LOG_MAX_F64 = math.log(sys.float_info.max)
_PHI_INV = 0.5 * (math.sqrt(5.0) - 1.0)  # ~0.6180339887498949
_R2_CLIP_MAX = 1.0 - 1e-12
_GRID_SIZE = 257
_GRID_PAD_NATS = 16.0
_LOG_ETA_MIN = -740.0
_LOG_ETA_MAX = _LOG_MAX_F64 - 0.5
_GOLDEN_ITERS = 80
_SEVERE_NOISE_RATIO = 0.25
_PROBE_RNG_DOMAIN_TAG = 0x415241484E4F4953  # domain-separate probe RNG from caller seed


# --- strict validation helpers -----------------------------------------------------------


def _invalid(message: str, *, code: str = _INVALID, hint: str | None = None) -> CapacityError:
    return CapacityError(message, code=code, hint=hint)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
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


def _half_open_unit_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if not (0.0 <= x < 1.0):
        raise _invalid(f"{name} must lie in [0, 1), got {x!r}")
    return x


def _pos_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be a positive int, got {type(value).__name__}")
    n = int(value)
    if n < 1:
        raise _invalid(f"{name} must be >= 1, got {n}")
    try:
        f = float(n)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {n!r}") from exc
    if not math.isfinite(f):
        raise _invalid(f"{name} overflows float64, got {n!r}")
    return n


def _nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be a non-negative int, got {type(value).__name__}")
    n = int(value)
    if n < 0:
        raise _invalid(f"{name} must be >= 0, got {n}")
    return n


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty string, got {value!r}")
    s = value.strip()
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains a lone surrogate and is not valid UTF-8") from exc
    return s


def _is_torch_tensor(obj: object) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if _is_torch_tensor(obj):
        torch_mod = sys.modules["torch"]
        return bool(getattr(obj, "dtype", None) == torch_mod.bool)
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, str | bytes | bytearray):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_f64_array(values: object, name: str) -> tuple[NDArray[np.float64], bool]:
    """Convert array/sequence/tensor to contiguous float64 ndarray without importing torch."""
    if isinstance(values, str | bytes | bytearray):
        raise _invalid(
            f"{name} must be a numeric array/tensor/sequence, got {type(values).__name__}"
        )
    if _contains_bool(values):
        raise _invalid(f"{name} must not contain bool values")
    if _is_torch_tensor(values):
        torch_mod = sys.modules["torch"]
        t: Any = values
        t_cpu = t.detach().cpu()
        if t_cpu.dtype == torch_mod.bool or t_cpu.is_complex():
            raise _invalid(f"{name} must be real numeric (not bool/complex), got {t_cpu.dtype}")
        if t_cpu.ndim == 0:
            raise _invalid(f"{name} must not be a 0-D scalar tensor")
        arr = np.ascontiguousarray(t_cpu.to(torch_mod.float64).numpy(), dtype=np.float64)
        if arr.size == 0:
            raise _invalid(f"{name} must be non-empty")
        if not bool(np.all(np.isfinite(arr))):
            raise _invalid(f"{name} contains non-finite values (NaN or Inf)")
        return arr, True

    try:
        raw = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise _invalid(f"{name} could not be converted to a numeric array: {exc}") from exc
    if raw.ndim == 0:
        raise _invalid(f"{name} must not be a 0-D scalar array")
    if raw.dtype.kind not in {"i", "u", "f"}:
        raise _invalid(f"{name} must contain finite real numeric values, got dtype {raw.dtype}")
    try:
        arr = np.ascontiguousarray(raw.astype(np.float64, copy=False), dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _invalid(f"{name} overflows or cannot convert to float64: {exc}") from exc
    if arr.size == 0:
        raise _invalid(f"{name} must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise _invalid(f"{name} contains non-finite values (NaN or Inf)")
    return arr, False


def _power_of_two_scale(max_abs: float) -> float:
    _, exp = math.frexp(max_abs)
    return math.ldexp(1.0, max(-1022, min(1023, exp - 1)))


def _safe_rms_f64(arr: NDArray[np.float64]) -> float:
    """Compute root-mean-square without intermediate squaring overflow or underflow."""
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    scale = _power_of_two_scale(max_abs)
    scaled = arr / scale
    mean_sq_scaled = math.fsum((scaled * scaled).ravel().tolist()) / float(arr.size)
    return (scale * math.sqrt(mean_sq_scaled)) + 0.0


# --- exact saturating logarithmic channel math -------------------------------------------


def _log_channel_u_from_logs(log_snr: float, log_eta_bar: float) -> float:
    """Compute ``u = ln(1 + (e - 1) * snr / eta_bar)`` stably from logs without overflow."""
    if log_snr == log_eta_bar:
        return 1.0
    log_r = log_snr - log_eta_bar + _LOG_E_MINUS_1
    if log_r > 40.0:
        return log_r + (0.0 if log_r > 709.0 else math.log1p(math.exp(-log_r)))
    if log_r < -745.0:
        return 0.0
    return math.log1p(math.exp(log_r))


def _log_channel_basis_from_logs(log_snr: float, log_eta_bar: float) -> float:
    """Evaluate ``g(snr; eta_bar) = u / (u + 1)`` with exact ``g(eta_bar; eta_bar) = 0.5``."""
    if log_snr == log_eta_bar:
        return 0.5
    u = _log_channel_u_from_logs(log_snr, log_eta_bar)
    if u == 0.0:
        return 0.0
    return (u / (u + 1.0)) + 0.0


def _log_channel_log_basis(log_snr: float, log_eta_bar: float) -> float:
    """Evaluate ``ln(g(snr; eta_bar))`` stably in log space without underflow."""
    if log_snr == log_eta_bar:
        return -_LOG_TWO
    log_r = log_snr - log_eta_bar + _LOG_E_MINUS_1
    if log_r < -40.0:
        return log_r
    u = _log_channel_u_from_logs(log_snr, log_eta_bar)
    return math.log(u) - math.log1p(u)


def _log_channel_delta_2x(log_snr: float, log_eta_bar: float) -> float:
    """Compute ``g(2 * snr; eta_bar) - g(snr; eta_bar)`` cancellation-free."""
    u1 = _log_channel_u_from_logs(log_snr, log_eta_bar)
    u2 = _log_channel_u_from_logs(log_snr + _LOG_TWO, log_eta_bar)
    du = max(0.0, u2 - u1)
    return (du / ((u2 + 1.0) * (u1 + 1.0))) + 0.0


def _predict_marginal_gain_2x(i_max: float, snr: float, eta_bar: float) -> float:
    """Compute ``I(2 * snr) - I(snr)`` stably across the entire float64 range."""
    log_snr = math.log(snr)
    log_eta = math.log(eta_bar)
    log_r = log_snr - log_eta + _LOG_E_MINUS_1
    if log_r < -40.0:
        log_mg = math.log(i_max) + log_r
        if log_mg < -745.0:
            return 0.0
        if log_mg > _LOG_MAX_F64:
            return sys.float_info.max
        return math.exp(log_mg) + 0.0
    dg = _log_channel_delta_2x(log_snr, log_eta)
    return (i_max * dg) + 0.0


def _classify_noise_regime(snr: float, eta_bar: float) -> NoiseRegime:
    if snr < eta_bar:
        return NoiseRegime.NOISE_LIMITED
    if eta_bar <= sys.float_info.max / 4.0 and snr >= 4.0 * eta_bar:
        return NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR
    return NoiseRegime.KNEE_TRANSITION


# --- public enums and dataclasses --------------------------------------------------------


class NoiseRegime(StrEnum):
    """Operating measurement-SNR regime relative to the characteristic knee ``eta_bar``."""

    NOISE_LIMITED = "noise_limited"
    KNEE_TRANSITION = "knee_transition"
    SATURATED_ABOVE_NOISE_FLOOR = "saturated_above_noise_floor"


@dataclass(frozen=True)
class NoiseScalingPoint:
    """One observed ``(snr, mutual_info_nats)`` point along a measurement-noise sweep."""

    snr: float
    mutual_info_nats: float
    label: str | None = None
    loo_r2: float | None = None

    def __post_init__(self) -> None:
        snr = _positive_float(self.snr, "NoiseScalingPoint.snr")
        mi = _nonneg_float(self.mutual_info_nats, "NoiseScalingPoint.mutual_info_nats")
        lbl = None if self.label is None else _nonempty_str(self.label, "NoiseScalingPoint.label")
        r2 = (
            None
            if self.loo_r2 is None
            else _half_open_unit_float(self.loo_r2, "NoiseScalingPoint.loo_r2")
        )
        object.__setattr__(self, "snr", snr)
        object.__setattr__(self, "mutual_info_nats", mi)
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "loo_r2", r2)

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "loo_r2": self.loo_r2,
            "mutual_info_nats": self.mutual_info_nats,
            "snr": self.snr,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def _fit_payload_without_digest(
    *,
    i_max: float,
    eta_bar: float,
    fit_r2: float,
    loo_cv_r2: float | None,
    operating_snr: float | None,
    operating_regime: NoiseRegime | None,
    marginal_gain_per_2x_snr: float | None,
    n_points: int,
    points: tuple[NoiseScalingPoint, ...],
) -> dict[str, Any]:
    return {
        "eta_bar": eta_bar,
        "fit_r2": fit_r2,
        "i_max": i_max,
        "loo_cv_r2": loo_cv_r2,
        "marginal_gain_per_2x_snr": marginal_gain_per_2x_snr,
        "n_points": n_points,
        "operating_regime": None if operating_regime is None else operating_regime.value,
        "operating_snr": operating_snr,
        "points": [p.to_json() for p in points],
    }


@dataclass(frozen=True)
class NoiseScalingFit:
    """Fitted saturating logarithmic measurement-noise scaling law."""

    i_max: float
    eta_bar: float
    fit_r2: float
    loo_cv_r2: float | None
    operating_snr: float | None
    operating_regime: NoiseRegime | None
    marginal_gain_per_2x_snr: float | None
    n_points: int
    points: tuple[NoiseScalingPoint, ...]
    fit_digest: str = ""

    def __post_init__(self) -> None:
        i_max = _positive_float(self.i_max, "NoiseScalingFit.i_max")
        eta_bar = _positive_float(self.eta_bar, "NoiseScalingFit.eta_bar")
        fit_r2 = _unit_float(self.fit_r2, "NoiseScalingFit.fit_r2")
        loo_cv_r2: float | None
        if self.loo_cv_r2 is None:
            loo_cv_r2 = None
        else:
            loo_cv_r2 = _finite_float(self.loo_cv_r2, "NoiseScalingFit.loo_cv_r2")
            if loo_cv_r2 > 1.0:
                raise _invalid(f"NoiseScalingFit.loo_cv_r2 must be <= 1, got {loo_cv_r2!r}")

        op_snr = (
            None
            if self.operating_snr is None
            else _positive_float(self.operating_snr, "NoiseScalingFit.operating_snr")
        )
        op_regime: NoiseRegime | None
        if self.operating_regime is None:
            op_regime = None
        elif isinstance(self.operating_regime, NoiseRegime):
            op_regime = self.operating_regime
        elif isinstance(self.operating_regime, str):
            try:
                op_regime = NoiseRegime(self.operating_regime)
            except ValueError as exc:
                raise _invalid(f"unknown NoiseRegime {self.operating_regime!r}") from exc
        else:
            raise _invalid(
                "NoiseScalingFit.operating_regime must be a NoiseRegime or None, "
                f"got {type(self.operating_regime).__name__}"
            )
        mg2x = (
            None
            if self.marginal_gain_per_2x_snr is None
            else _nonneg_float(
                self.marginal_gain_per_2x_snr,
                "NoiseScalingFit.marginal_gain_per_2x_snr",
            )
        )
        if op_snr is None and (op_regime is not None or mg2x is not None):
            raise _invalid(
                "operating_regime and marginal_gain_per_2x_snr must be None when "
                "operating_snr is None"
            )
        if op_snr is not None and (op_regime is None or mg2x is None):
            raise _invalid(
                "operating_regime and marginal_gain_per_2x_snr must be set when "
                "operating_snr is provided"
            )

        if isinstance(self.points, str | bytes | bytearray) or not isinstance(
            self.points, Sequence
        ):
            raise _invalid("NoiseScalingFit.points must be a sequence of NoiseScalingPoint")
        pts = tuple(self.points)
        if not all(isinstance(p, NoiseScalingPoint) for p in pts):
            raise _invalid("NoiseScalingFit.points must contain only NoiseScalingPoint instances")
        n = _pos_int(self.n_points, "NoiseScalingFit.n_points")
        if n < 3 or n != len(pts):
            raise _invalid(
                f"NoiseScalingFit.n_points ({n}) must be >= 3 and match len(points) ({len(pts)})"
            )

        if self.fit_digest == "":
            digest = canonical_digest(
                _fit_payload_without_digest(
                    i_max=i_max,
                    eta_bar=eta_bar,
                    fit_r2=fit_r2,
                    loo_cv_r2=loo_cv_r2,
                    operating_snr=op_snr,
                    operating_regime=op_regime,
                    marginal_gain_per_2x_snr=mg2x,
                    n_points=n,
                    points=pts,
                )
            )
        else:
            digest = _nonempty_str(self.fit_digest, "NoiseScalingFit.fit_digest")

        object.__setattr__(self, "i_max", i_max)
        object.__setattr__(self, "eta_bar", eta_bar)
        object.__setattr__(self, "fit_r2", fit_r2)
        object.__setattr__(self, "loo_cv_r2", loo_cv_r2)
        object.__setattr__(self, "operating_snr", op_snr)
        object.__setattr__(self, "operating_regime", op_regime)
        object.__setattr__(self, "marginal_gain_per_2x_snr", mg2x)
        object.__setattr__(self, "n_points", n)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "fit_digest", digest)

    def predict(self, snr: float) -> float:
        """Predict mutual information (nats) at ``snr > 0``."""
        x = _positive_float(snr, "snr")
        if x == self.eta_bar:
            return (0.5 * self.i_max) + 0.0
        log_snr = math.log(x)
        log_eta = math.log(self.eta_bar)
        log_r = log_snr - log_eta + _LOG_E_MINUS_1
        if log_r < -40.0:
            log_pred = math.log(self.i_max) + _log_channel_log_basis(log_snr, log_eta)
            if log_pred < -745.0:
                return 0.0
            if log_pred > _LOG_MAX_F64:
                return sys.float_info.max
            return math.exp(log_pred) + 0.0
        g = _log_channel_basis_from_logs(log_snr, log_eta)
        return (self.i_max * g) + 0.0

    def classify_regime(self, snr: float) -> NoiseRegime:
        """Classify ``snr`` into ``noise_limited``, ``knee_transition``, or saturated."""
        x = _positive_float(snr, "snr")
        return _classify_noise_regime(x, self.eta_bar)

    def marginal_gain_2x(self, snr: float) -> float:
        """Exact predicted marginal MI gain ``I(2 * snr) - I(snr)`` in nats."""
        x = _positive_float(snr, "snr")
        return _predict_marginal_gain_2x(self.i_max, x, self.eta_bar)

    def to_json(self) -> dict[str, Any]:
        payload = _fit_payload_without_digest(
            i_max=self.i_max,
            eta_bar=self.eta_bar,
            fit_r2=self.fit_r2,
            loo_cv_r2=self.loo_cv_r2,
            operating_snr=self.operating_snr,
            operating_regime=self.operating_regime,
            marginal_gain_per_2x_snr=self.marginal_gain_per_2x_snr,
            n_points=self.n_points,
            points=self.points,
        )
        payload["fit_digest"] = self.fit_digest
        return payload

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class NoiseRobustnessComparison:
    """Comparison of two architectures on the ``(i_max, eta_bar)`` noise-robustness frontier."""

    name_a: str
    name_b: str
    operating_snr: float
    predicted_a: float
    predicted_b: float
    winner_at_operating_snr: str
    higher_ceiling_arch: str
    more_noise_robust_arch: str
    has_tradeoff_crossover: bool
    crossover_snr: float | None
    recommendation: str

    def __post_init__(self) -> None:
        na = _nonempty_str(self.name_a, "NoiseRobustnessComparison.name_a")
        nb = _nonempty_str(self.name_b, "NoiseRobustnessComparison.name_b")
        if na == nb:
            raise _invalid(f"architecture names must be distinct, both resolved to {na!r}")
        op_snr = _positive_float(self.operating_snr, "NoiseRobustnessComparison.operating_snr")
        pa = _nonneg_float(self.predicted_a, "NoiseRobustnessComparison.predicted_a")
        pb = _nonneg_float(self.predicted_b, "NoiseRobustnessComparison.predicted_b")
        winner = _nonempty_str(
            self.winner_at_operating_snr, "NoiseRobustnessComparison.winner_at_operating_snr"
        )
        hi_ceil = _nonempty_str(
            self.higher_ceiling_arch, "NoiseRobustnessComparison.higher_ceiling_arch"
        )
        robust = _nonempty_str(
            self.more_noise_robust_arch, "NoiseRobustnessComparison.more_noise_robust_arch"
        )
        valid_labels = {na, nb, "tie"}
        for field_name, val in (
            ("winner_at_operating_snr", winner),
            ("higher_ceiling_arch", hi_ceil),
            ("more_noise_robust_arch", robust),
        ):
            if val not in valid_labels:
                raise _invalid(f"{field_name} must be {na!r}, {nb!r}, or 'tie', got {val!r}")
        if not isinstance(self.has_tradeoff_crossover, bool):
            raise _invalid("has_tradeoff_crossover must be a bool")
        cross = (
            None
            if self.crossover_snr is None
            else _positive_float(self.crossover_snr, "NoiseRobustnessComparison.crossover_snr")
        )
        if self.has_tradeoff_crossover != (cross is not None):
            raise _invalid("has_tradeoff_crossover must match (crossover_snr is not None)")
        rec = _nonempty_str(self.recommendation, "NoiseRobustnessComparison.recommendation")

        object.__setattr__(self, "name_a", na)
        object.__setattr__(self, "name_b", nb)
        object.__setattr__(self, "operating_snr", op_snr)
        object.__setattr__(self, "predicted_a", pa)
        object.__setattr__(self, "predicted_b", pb)
        object.__setattr__(self, "winner_at_operating_snr", winner)
        object.__setattr__(self, "higher_ceiling_arch", hi_ceil)
        object.__setattr__(self, "more_noise_robust_arch", robust)
        object.__setattr__(self, "crossover_snr", cross)
        object.__setattr__(self, "recommendation", rec)

    def to_json(self) -> dict[str, Any]:
        return {
            "crossover_snr": self.crossover_snr,
            "has_tradeoff_crossover": self.has_tradeoff_crossover,
            "higher_ceiling_arch": self.higher_ceiling_arch,
            "more_noise_robust_arch": self.more_noise_robust_arch,
            "name_a": self.name_a,
            "name_b": self.name_b,
            "operating_snr": self.operating_snr,
            "predicted_a": self.predicted_a,
            "predicted_b": self.predicted_b,
            "recommendation": self.recommendation,
            "winner_at_operating_snr": self.winner_at_operating_snr,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class ThreeAxisDiagnosis:
    """Unified Capacity x Data x Measurement-SNR bottleneck diagnosis."""

    bottleneck: ThreeAxisBottleneck
    recommended_action: ThreeAxisAction
    operating_snr: float
    noise_regime: NoiseRegime
    noise_gain_per_2x: float
    capacity_gain_per_2x: float | None
    data_gain_per_2x: float | None
    fraction_of_ceiling: float
    scaling_bottleneck: BottleneckKind | None
    rationale: str

    def __post_init__(self) -> None:
        if self.bottleneck not in (
            "noise_limited",
            "capacity_limited",
            "data_limited",
            "balanced_or_saturated",
        ):
            raise _invalid(f"invalid ThreeAxisBottleneck {self.bottleneck!r}")
        if self.recommended_action not in (
            "denoise_or_increase_snr",
            "switch_to_noise_robust_architecture",
            "scale_capacity",
            "acquire_more_data",
            "refine_representation",
        ):
            raise _invalid(f"invalid ThreeAxisAction {self.recommended_action!r}")
        op_snr = _positive_float(self.operating_snr, "ThreeAxisDiagnosis.operating_snr")
        if isinstance(self.noise_regime, NoiseRegime):
            regime = self.noise_regime
        elif isinstance(self.noise_regime, str):
            try:
                regime = NoiseRegime(self.noise_regime)
            except ValueError as exc:
                raise _invalid(f"unknown NoiseRegime {self.noise_regime!r}") from exc
        else:
            raise _invalid(
                "ThreeAxisDiagnosis.noise_regime must be a NoiseRegime, "
                f"got {type(self.noise_regime).__name__}"
            )
        ng = _nonneg_float(self.noise_gain_per_2x, "ThreeAxisDiagnosis.noise_gain_per_2x")
        cg = (
            None
            if self.capacity_gain_per_2x is None
            else _finite_float(self.capacity_gain_per_2x, "ThreeAxisDiagnosis.capacity_gain_per_2x")
        )
        dg = (
            None
            if self.data_gain_per_2x is None
            else _finite_float(self.data_gain_per_2x, "ThreeAxisDiagnosis.data_gain_per_2x")
        )
        frac = _unit_float(self.fraction_of_ceiling, "ThreeAxisDiagnosis.fraction_of_ceiling")
        if self.scaling_bottleneck is not None and self.scaling_bottleneck not in (
            "capacity",
            "data_or_memory",
            "both",
            "saturated",
            "insufficient_points",
        ):
            raise _invalid(f"invalid scaling_bottleneck {self.scaling_bottleneck!r}")
        rat = _nonempty_str(self.rationale, "ThreeAxisDiagnosis.rationale")

        object.__setattr__(self, "operating_snr", op_snr)
        object.__setattr__(self, "noise_regime", regime)
        object.__setattr__(self, "noise_gain_per_2x", ng)
        object.__setattr__(self, "capacity_gain_per_2x", cg)
        object.__setattr__(self, "data_gain_per_2x", dg)
        object.__setattr__(self, "fraction_of_ceiling", frac)
        object.__setattr__(self, "rationale", rat)

    def to_json(self) -> dict[str, Any]:
        return {
            "bottleneck": self.bottleneck,
            "capacity_gain_per_2x": self.capacity_gain_per_2x,
            "data_gain_per_2x": self.data_gain_per_2x,
            "fraction_of_ceiling": self.fraction_of_ceiling,
            "noise_gain_per_2x": self.noise_gain_per_2x,
            "noise_regime": self.noise_regime.value,
            "operating_snr": self.operating_snr,
            "rationale": self.rationale,
            "recommended_action": self.recommended_action,
            "scaling_bottleneck": self.scaling_bottleneck,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


# --- core optimizer (deterministic 1-D log-grid + golden-section) ------------------------


def _closed_form_profile(
    log_eta_bar: float,
    log_snrs: list[float],
    ys_scaled: list[float],
) -> tuple[float, float]:
    """Return ``(sse_scaled, i_max_scaled)`` for candidate ``log(eta_bar)``."""
    gs = [_log_channel_basis_from_logs(ls, log_eta_bar) for ls in log_snrs]
    num = math.fsum(g * y for g, y in zip(gs, ys_scaled, strict=True))
    den = math.fsum(g * g for g in gs)
    if den <= 0.0 or num <= 0.0:
        return math.inf, 0.0
    i_max_s = num / den
    sse_s = math.fsum((y - i_max_s * g) ** 2 for g, y in zip(gs, ys_scaled, strict=True))
    return sse_s, i_max_s


def _golden_section_minimize(
    fn: Callable[[float], float],
    a: float,
    b: float,
) -> tuple[float, float]:
    """Deterministic golden-section minimization on ``[a, b]``."""
    left = a
    right = b
    c = right - _PHI_INV * (right - left)
    d = left + _PHI_INV * (right - left)
    fc = fn(c)
    fd = fn(d)
    for _ in range(_GOLDEN_ITERS):
        if right - left <= 1e-15 * max(1.0, abs(left), abs(right)):
            break
        if fc <= fd:
            right = d
            d = c
            fd = fc
            c = right - _PHI_INV * (right - left)
            fc = fn(c)
        else:
            left = c
            c = d
            fc = fd
            d = left + _PHI_INV * (right - left)
            fd = fn(d)
    best_x = 0.5 * (left + right)
    best_val = fn(best_x)
    if fc < best_val:
        best_x, best_val = c, fc
    if fd < best_val:
        best_x, best_val = d, fd
    return best_x, best_val


def _fit_params_scaled(
    log_snrs: list[float],
    ys: list[float],
) -> tuple[float, float, float]:
    """Globally optimize ``(i_max, eta_bar, fit_r2)`` over ``log(eta_bar)``."""
    max_y = max(ys)
    if max_y <= 0.0:
        raise _invalid(
            "all mutual_info_nats observations are zero; cannot fit a positive noise ceiling",
            code=_DEGENERATE_SIGNAL,
            hint="verify that the representation carries predictive signal at high SNR",
        )
    y_scale = _power_of_two_scale(max_y)
    ys_scaled = [y / y_scale for y in ys]

    min_ls = min(log_snrs)
    max_ls = max(log_snrs)
    lo = min(max(min_ls - _GRID_PAD_NATS, _LOG_ETA_MIN), _LOG_ETA_MAX - 1.0)
    hi = max(min(max_ls + _GRID_PAD_NATS, _LOG_ETA_MAX), _LOG_ETA_MIN + 1.0)
    if lo >= hi:
        center = min(max(0.5 * (min_ls + max_ls), _LOG_ETA_MIN + 1.0), _LOG_ETA_MAX - 1.0)
        lo = max(_LOG_ETA_MIN, center - 1.0)
        hi = min(_LOG_ETA_MAX, center + 1.0)

    step = (hi - lo) / float(_GRID_SIZE - 1)
    grid = [lo + step * i for i in range(_GRID_SIZE)]
    grid[-1] = hi
    grid_vals = [_closed_form_profile(z, log_snrs, ys_scaled)[0] for z in grid]

    # Refine every local minimum on the grid so multimodal noisy profiles still find the global min
    local_min_indices: list[int] = []
    for k in range(_GRID_SIZE):
        val = grid_vals[k]
        if not math.isfinite(val):
            continue
        left_ok = k == 0 or val <= grid_vals[k - 1]
        right_ok = k == _GRID_SIZE - 1 or val <= grid_vals[k + 1]
        if left_ok and right_ok:
            local_min_indices.append(k)
    if not local_min_indices:
        raise _invalid(
            "failed to find a finite noise-scaling fit",
            code=_OVERFLOW,
        )

    def _objective(z: float) -> float:
        return _closed_form_profile(z, log_snrs, ys_scaled)[0]

    best_log_eta = grid[local_min_indices[0]]
    best_sse = grid_vals[local_min_indices[0]]
    for k in local_min_indices:
        bracket_lo = grid[max(0, k - 1)]
        bracket_hi = grid[min(_GRID_SIZE - 1, k + 1)]
        cand_z, cand_sse = _golden_section_minimize(_objective, bracket_lo, bracket_hi)
        if cand_sse < best_sse:
            best_log_eta = cand_z
            best_sse = cand_sse

    sse_scaled, i_max_scaled = _closed_form_profile(best_log_eta, log_snrs, ys_scaled)
    if not (math.isfinite(i_max_scaled) and i_max_scaled > 0.0):
        raise _invalid(
            "fitted asymptotic ceiling i_max is not finite and positive",
            code=_OVERFLOW,
        )

    log_i_max = math.log(i_max_scaled) + math.log(y_scale)
    if not math.isfinite(log_i_max) or log_i_max > _LOG_MAX_F64:
        raise _invalid("fitted asymptotic ceiling i_max overflows float64", code=_OVERFLOW)
    i_max = math.exp(log_i_max) + 0.0
    eta_bar = math.exp(best_log_eta) + 0.0
    if not (math.isfinite(i_max) and i_max > 0.0 and math.isfinite(eta_bar) and eta_bar > 0.0):
        raise _invalid("fitted noise-scaling parameters overflowed float64", code=_OVERFLOW)

    mean_ys = math.fsum(ys_scaled) / float(len(ys_scaled))
    sst_scaled = math.fsum((y - mean_ys) ** 2 for y in ys_scaled)
    if sst_scaled == 0.0:
        fit_r2 = 1.0 if sse_scaled <= 1e-12 else 0.0
    else:
        fit_r2 = max(0.0, min(1.0, 1.0 - sse_scaled / sst_scaled)) + 0.0
    return i_max, eta_bar, fit_r2


# --- public analysis functions -----------------------------------------------------------


def fit_noise_scaling_law(
    points: Sequence[NoiseScalingPoint],
    *,
    operating_snr: float | None = None,
) -> NoiseScalingFit:
    """Fit the saturating logarithmic measurement-noise scaling law to observed SNR points.

    Requires at least 3 points with at least 3 distinct positive SNR values. When at least
    4 distinct SNR values are present, computes exact leave-one-SNR-out cross-validation
    ``loo_cv_r2``.
    """
    if isinstance(points, str | bytes | bytearray) or not isinstance(points, Sequence):
        raise _invalid("points must be a sequence of NoiseScalingPoint")
    pts = tuple(points)
    for idx, pt in enumerate(pts):
        if not isinstance(pt, NoiseScalingPoint):
            raise _invalid(f"points[{idx}] must be a NoiseScalingPoint, got {type(pt).__name__}")

    distinct_snrs = sorted({pt.snr for pt in pts})
    if len(pts) < 3 or len(distinct_snrs) < 3:
        raise _invalid(
            f"fit_noise_scaling_law requires >= 3 points with >= 3 distinct SNRs, "
            f"got {len(pts)} point(s) and {len(distinct_snrs)} distinct SNR(s)",
            code=_INSUFFICIENT_POINTS,
            hint="sweep at least 3 distinct positive SNR levels spanning below and above the knee",
        )

    op_snr = None if operating_snr is None else _positive_float(operating_snr, "operating_snr")
    log_snrs = [math.log(pt.snr) for pt in pts]
    ys = [pt.mutual_info_nats for pt in pts]

    i_max, eta_bar, fit_r2 = _fit_params_scaled(log_snrs, ys)

    # Leave-one-SNR-out cross-validation when >= 4 distinct SNRs
    loo_cv_r2: float | None = None
    if len(distinct_snrs) >= 4:
        max_y = max(ys)
        y_scale = _power_of_two_scale(max_y)
        log_y_scale = math.log(y_scale)
        ys_scaled = [y / y_scale for y in ys]
        mean_ys = math.fsum(ys_scaled) / float(len(ys_scaled))
        sst_scaled = math.fsum((y - mean_ys) ** 2 for y in ys_scaled)
        if sst_scaled > 0.0:
            sq_err_scaled: list[float] = []
            loo_failed = False
            for held_snr in distinct_snrs:
                train_log_snrs: list[float] = []
                train_ys: list[float] = []
                held_indices: list[int] = []
                for idx, pt in enumerate(pts):
                    if pt.snr == held_snr:
                        held_indices.append(idx)
                    else:
                        train_log_snrs.append(log_snrs[idx])
                        train_ys.append(ys[idx])
                if max(train_ys) <= 0.0:
                    pred_scaled = 0.0
                else:
                    try:
                        sub_i_max, sub_eta_bar, _ = _fit_params_scaled(train_log_snrs, train_ys)
                    except CapacityError as exc:
                        if exc.code == _OVERFLOW:
                            loo_failed = True
                            break
                        raise
                    log_held = math.log(held_snr)
                    log_sub_eta = math.log(sub_eta_bar)
                    log_pred_s = (
                        math.log(sub_i_max)
                        - log_y_scale
                        + _log_channel_log_basis(log_held, log_sub_eta)
                    )
                    if not math.isfinite(log_pred_s) or log_pred_s > _LOG_MAX_F64:
                        loo_failed = True
                        break
                    pred_scaled = 0.0 if log_pred_s < -745.0 else math.exp(log_pred_s)
                for idx in held_indices:
                    diff = ys_scaled[idx] - pred_scaled
                    sq = diff * diff
                    if not math.isfinite(sq):
                        loo_failed = True
                        break
                    sq_err_scaled.append(sq)
                if loo_failed:
                    break
            if not loo_failed:
                sse_loo_scaled = math.fsum(sq_err_scaled)
                raw_loo = 1.0 - sse_loo_scaled / sst_scaled
                if math.isfinite(raw_loo):
                    loo_cv_r2 = min(1.0, raw_loo) + 0.0

    op_regime: NoiseRegime | None = None
    mg2x: float | None = None
    if op_snr is not None:
        op_regime = _classify_noise_regime(op_snr, eta_bar)
        mg2x = _predict_marginal_gain_2x(i_max, op_snr, eta_bar)

    digest = canonical_digest(
        _fit_payload_without_digest(
            i_max=i_max,
            eta_bar=eta_bar,
            fit_r2=fit_r2,
            loo_cv_r2=loo_cv_r2,
            operating_snr=op_snr,
            operating_regime=op_regime,
            marginal_gain_per_2x_snr=mg2x,
            n_points=len(pts),
            points=pts,
        )
    )
    return NoiseScalingFit(
        i_max=i_max,
        eta_bar=eta_bar,
        fit_r2=fit_r2,
        loo_cv_r2=loo_cv_r2,
        operating_snr=op_snr,
        operating_regime=op_regime,
        marginal_gain_per_2x_snr=mg2x,
        n_points=len(pts),
        points=pts,
        fit_digest=digest,
    )


def _inject_calibrated_noise(
    x_clean: NDArray[np.float64],
    *,
    rms_signal: float,
    snr: float,
    noise_kind: NoiseKind,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Inject calibrated noise achieving ``E[S^2] / E[noise^2] == snr``."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if noise_kind == "gaussian":
            log_sigma = math.log(rms_signal) - 0.5 * math.log(snr)
            if log_sigma > _LOG_MAX_F64:
                raise _invalid(
                    f"Gaussian noise std overflows float64 at snr={snr!r}",
                    code=_OVERFLOW,
                )
            try:
                sigma = 0.0 if log_sigma < -745.0 else math.exp(log_sigma)
            except OverflowError as exc:
                raise _invalid(
                    f"Gaussian noise std overflows float64 at snr={snr!r}",
                    code=_OVERFLOW,
                ) from exc
            noisy = x_clean + rng.normal(0.0, sigma, size=x_clean.shape)
        elif noise_kind == "multiplicative":
            log_eps_std = -0.5 * math.log(snr)
            if log_eps_std > _LOG_MAX_F64:
                raise _invalid(
                    f"multiplicative noise std overflows float64 at snr={snr!r}",
                    code=_OVERFLOW,
                )
            try:
                eps_std = 0.0 if log_eps_std < -745.0 else math.exp(log_eps_std)
            except OverflowError as exc:
                raise _invalid(
                    f"multiplicative noise std overflows float64 at snr={snr!r}",
                    code=_OVERFLOW,
                ) from exc
            jitter = rng.normal(0.0, eps_std, size=x_clean.shape)
            noisy = x_clean * (1.0 + jitter)
        else:
            # feature_dropout: drop prob p = 1 / (1 + snr), keep prob q = snr / (1 + snr).
            # Unbiased inverted dropout (M / q) * S satisfies E[X_noisy|S] = S and
            # E[(X_noisy - S)^2] = ((1 - q) / q) * E[S^2] = E[S^2] / snr.
            keep_prob = (snr / (1.0 + snr)) if snr < 1.0 else (1.0 - 1.0 / (1.0 + snr))
            if keep_prob <= 0.0:
                raise _invalid(
                    f"feature_dropout keep probability underflowed at snr={snr!r}",
                    code=_OVERFLOW,
                )
            inv_q = 1.0 / keep_prob
            if not math.isfinite(inv_q):
                raise _invalid(
                    f"feature_dropout inverse keep probability overflows float64 at snr={snr!r}",
                    code=_OVERFLOW,
                )
            mask = rng.random(size=x_clean.shape) < keep_prob
            noisy = np.zeros_like(x_clean)
            if bool(np.any(mask)):
                noisy[mask] = x_clean[mask] * inv_q

    if not bool(np.all(np.isfinite(noisy))):
        raise _invalid(
            f"noise injection overflowed float64 at snr={snr!r}",
            code=_OVERFLOW,
        )
    return np.ascontiguousarray(noisy, dtype=np.float64)


def _normalize_rep_output(raw_z: object, n_samples: int) -> NDArray[np.float64]:
    arr, _ = _to_f64_array(raw_z, "represent_fn output")
    if arr.shape[0] != n_samples:
        raise _invalid(
            f"represent_fn output leading dimension ({arr.shape[0]}) must match "
            f"clean_inputs samples ({n_samples})"
        )
    if arr.ndim == 1:
        return np.ascontiguousarray(arr[:, None], dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return np.ascontiguousarray(arr.reshape(n_samples, -1), dtype=np.float64)


def probe_noise_scaling(
    represent_fn: Callable[[Any], Any],
    clean_inputs: Any,
    targets: Any,
    *,
    snr_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0),
    noise_kind: NoiseKind = "gaussian",
    operating_snr: float | None = None,
    n_repeats: int = 1,
    seed: int = 0,
) -> NoiseScalingFit:
    """Domain-agnostic calibrated measurement-noise probe for any representation function.

    Injects calibrated noise across ``snr_grid``, extracts representations via ``represent_fn``,
    fits exact Woodbury/PRESS LOO ridge regression via :func:`arah.fb.solvers.ridge_fit`,
    converts ``R^2_LOO`` to the Gaussian-channel mutual-information lower bound
    :math:`\\hat{I} = -\\tfrac{1}{2}\\ln(1 - \\mathrm{clip}(R^2_{\\text{LOO}}, 0, 1 - 10^{-12}))`,
    and fits the saturating logarithmic scaling law.
    """
    if not callable(represent_fn):
        raise _invalid(f"represent_fn must be callable, got {type(represent_fn).__name__}")
    if noise_kind not in ("gaussian", "multiplicative", "feature_dropout"):
        raise _invalid(
            f"noise_kind must be 'gaussian', 'multiplicative', or 'feature_dropout', "
            f"got {noise_kind!r}"
        )
    op_snr = None if operating_snr is None else _positive_float(operating_snr, "operating_snr")
    repeats = _pos_int(n_repeats, "n_repeats")
    seed_int = _nonneg_int(seed, "seed")

    if isinstance(snr_grid, str | bytes | bytearray) or not isinstance(
        snr_grid, Sequence | np.ndarray
    ):
        raise _invalid("snr_grid must be a 1-D sequence of positive finite numbers")
    if isinstance(snr_grid, np.ndarray):
        if snr_grid.ndim != 1:
            raise _invalid(f"snr_grid must be 1-D, got {snr_grid.ndim}-D ndarray")
        if snr_grid.dtype == np.bool_:
            raise _invalid("snr_grid must not contain bool values")
        if snr_grid.dtype.kind == "c":
            raise _invalid("snr_grid must not contain complex values")
    snrs = [_positive_float(v, f"snr_grid[{idx}]") for idx, v in enumerate(snr_grid)]
    if len(set(snrs)) < 3:
        raise _invalid(
            f"snr_grid must contain at least 3 distinct positive SNR values, got {len(set(snrs))}",
            code=_INSUFFICIENT_POINTS,
        )

    x_clean, inputs_were_torch = _to_f64_array(clean_inputs, "clean_inputs")
    n_samples = int(x_clean.shape[0])
    if n_samples < 3:
        raise _invalid(
            f"probe_noise_scaling requires at least 3 samples, got {n_samples}",
            code=_INSUFFICIENT_POINTS,
        )
    rms_signal = _safe_rms_f64(x_clean)
    if not math.isfinite(rms_signal) or rms_signal <= 0.0:
        raise _invalid(
            "clean_inputs has zero signal power; cannot calibrate measurement SNR",
            code=_DEGENERATE_SIGNAL,
        )

    y_raw, _ = _to_f64_array(targets, "targets")
    if y_raw.ndim == 1:
        if y_raw.shape[0] != n_samples:
            raise _invalid(
                f"targets length ({y_raw.shape[0]}) must match clean_inputs samples ({n_samples})"
            )
        y_2d = y_raw[:, None]
    elif y_raw.ndim == 2:
        if y_raw.shape[0] != n_samples or y_raw.shape[1] < 1:
            raise _invalid(
                f"targets shape {y_raw.shape} must have {n_samples} rows and >= 1 column"
            )
        y_2d = y_raw
    else:
        raise _invalid(f"targets must be 1-D or 2-D, got {y_raw.ndim}-D")

    y_raw_max = float(np.max(np.abs(y_2d)))
    if y_raw_max == 0.0:
        raise _invalid(
            "targets have zero variance; cannot estimate predictive mutual information",
            code=_DEGENERATE_TARGETS,
        )
    y_pre_scale = _power_of_two_scale(y_raw_max)
    y_prescaled = y_2d / y_pre_scale
    y_mean = np.mean(y_prescaled, axis=0, keepdims=True)
    y_centered = y_prescaled - y_mean
    y_max_abs = float(np.max(np.abs(y_centered)))
    if y_max_abs == 0.0:
        raise _invalid(
            "targets have zero variance; cannot estimate predictive mutual information",
            code=_DEGENERATE_TARGETS,
        )
    y_scale = _power_of_two_scale(y_max_abs)
    y_unit = np.ascontiguousarray(y_centered / y_scale, dtype=np.float64)
    y_unit_rms = _safe_rms_f64(y_unit)
    y_unit_var = y_unit_rms * y_unit_rms
    if y_unit_var <= 0.0:
        raise _invalid(
            "targets have zero variance; cannot estimate predictive mutual information",
            code=_DEGENERATE_TARGETS,
        )

    # Lazy import so module import stays strictly torch-free and off-POSIX safe
    from arah.fb.solvers import ridge_fit

    orig_torch_dtype: Any = None
    orig_torch_device: Any = None
    torch_mod: Any = None
    if inputs_were_torch:
        torch_mod = sys.modules["torch"]
        orig_torch_dtype = (
            clean_inputs.dtype if clean_inputs.is_floating_point() else torch_mod.float64
        )
        orig_torch_device = clean_inputs.device

    rng = np.random.default_rng(np.random.SeedSequence([_PROBE_RNG_DOMAIN_TAG, seed_int]))
    points: list[NoiseScalingPoint] = []
    for eta in snrs:
        rep_mis: list[float] = []
        rep_r2s: list[float] = []
        for _ in range(repeats):
            x_noisy = _inject_calibrated_noise(
                x_clean,
                rms_signal=rms_signal,
                snr=eta,
                noise_kind=noise_kind,
                rng=rng,
            )
            if inputs_were_torch:
                with torch_mod.no_grad():
                    x_in = torch_mod.from_numpy(x_noisy).to(
                        device=orig_torch_device, dtype=orig_torch_dtype
                    )
                    raw_z = represent_fn(x_in)
            else:
                raw_z = represent_fn(x_noisy)

            z_arr = _normalize_rep_output(raw_z, n_samples)
            z_max_abs = float(np.max(np.abs(z_arr)))
            if z_max_abs > 0.0:
                z_scale = _power_of_two_scale(z_max_abs)
                z_fit = np.ascontiguousarray(z_arr / z_scale, dtype=np.float64)
            else:
                z_fit = z_arr
            try:
                fit_res = ridge_fit(z_fit, y_unit, auto_loo=True, fit_intercept=True)
            except FeedbackError as exc:
                raise _invalid(
                    f"ridge probe failed at snr={eta!r}: {exc}",
                    code=_OVERFLOW if exc.code == "fb.overflow" else _INVALID,
                ) from exc
            if fit_res.loo_mse is None or not math.isfinite(fit_res.loo_mse):
                clipped_r2 = 0.0
            else:
                raw_r2 = 1.0 - (fit_res.loo_mse / y_unit_var)
                clipped_r2 = max(0.0, min(_R2_CLIP_MAX, raw_r2)) + 0.0
            mi_nats = (-0.5 * math.log1p(-clipped_r2)) + 0.0
            rep_r2s.append(clipped_r2)
            rep_mis.append(mi_nats)

        avg_mi = (math.fsum(rep_mis) / float(repeats)) + 0.0
        avg_r2 = min(_R2_CLIP_MAX, max(0.0, math.fsum(rep_r2s) / float(repeats))) + 0.0
        points.append(
            NoiseScalingPoint(
                snr=eta,
                mutual_info_nats=avg_mi,
                label=f"{noise_kind}@snr={eta:g}",
                loo_r2=avg_r2,
            )
        )

    return fit_noise_scaling_law(points, operating_snr=op_snr)


def _solve_crossover_snr(fit_a: NoiseScalingFit, fit_b: NoiseScalingFit) -> float | None:
    """Solve for the unique ``eta* > 0`` where ``I_a(eta*) == I_b(eta*)`` if one exists.

    For the saturating logarithmic channel law, ``f(eta) = g(eta; eta_hi) / g(eta; eta_lo)``
    is strictly increasing on ``(0, inf)`` from ``eta_lo / eta_hi`` to ``1`` whenever
    ``eta_hi > eta_lo``. Therefore a unique crossover exists iff one architecture has a
    strictly higher clean ceiling ``i_max`` while the other has a strictly higher low-SNR
    slope ``i_max / eta_bar`` (which requires strictly lower ``eta_bar``).
    """
    log_ia = math.log(fit_a.i_max)
    log_ib = math.log(fit_b.i_max)
    log_ea = math.log(fit_a.eta_bar)
    log_eb = math.log(fit_b.eta_bar)

    # Identify the higher-ceiling architecture (hi) and lower-ceiling architecture (lo)
    rel_tol = 1e-12
    if abs(log_ia - log_ib) <= rel_tol or abs(log_ea - log_eb) <= rel_tol:
        return None
    if log_ia > log_ib:
        log_i_hi, log_e_hi = log_ia, log_ea
        log_i_lo, log_e_lo = log_ib, log_eb
    else:
        log_i_hi, log_e_hi = log_ib, log_eb
        log_i_lo, log_e_lo = log_ia, log_ea

    # Crossover requires hi to have larger eta_bar AND strictly lower low-SNR slope I/eta_bar
    if log_e_hi <= log_e_lo:
        return None
    if (log_i_hi - log_e_hi) >= (log_i_lo - log_e_lo) - rel_tol:
        return None

    # D(t) = log(I_hi(exp(t))) - log(I_lo(exp(t))) is strictly increasing in t = log(eta)
    # with lim_{t -> -inf} D(t) < 0 and lim_{t -> +inf} D(t) > 0.
    def _log_diff(t: float) -> float:
        return (log_i_hi - log_i_lo) + (
            _log_channel_log_basis(t, log_e_hi) - _log_channel_log_basis(t, log_e_lo)
        )

    t_mid = 0.5 * (log_e_hi + log_e_lo)
    t_lo = t_mid
    step = 1.0
    while _log_diff(t_lo) >= 0.0 and t_lo > _LOG_ETA_MIN:
        t_lo = max(_LOG_ETA_MIN, t_lo - step)
        step *= 2.0

    t_hi = t_mid
    step = 1.0
    while _log_diff(t_hi) <= 0.0 and t_hi < _LOG_ETA_MAX:
        t_hi = min(_LOG_ETA_MAX, t_hi + step)
        step *= 2.0

    if _log_diff(t_lo) >= 0.0 or _log_diff(t_hi) <= 0.0:
        return None

    for _ in range(100):
        mid = 0.5 * (t_lo + t_hi)
        if mid in (t_lo, t_hi):
            break
        if _log_diff(mid) < 0.0:
            t_lo = mid
        else:
            t_hi = mid

    cross = math.exp(0.5 * (t_lo + t_hi)) + 0.0
    return cross if (math.isfinite(cross) and cross > 0.0) else None


def compare_architecture_noise_robustness(
    name_a: str,
    fit_a: NoiseScalingFit,
    name_b: str,
    fit_b: NoiseScalingFit,
    *,
    operating_snr: float,
) -> NoiseRobustnessComparison:
    """Compare two architectures on the ``(i_max, eta_bar)`` measurement-noise frontier."""
    na = _nonempty_str(name_a, "name_a")
    nb = _nonempty_str(name_b, "name_b")
    if na == nb:
        raise _invalid(f"name_a and name_b must be distinct, both resolved to {na!r}")
    if not isinstance(fit_a, NoiseScalingFit):
        raise _invalid(f"fit_a must be a NoiseScalingFit, got {type(fit_a).__name__}")
    if not isinstance(fit_b, NoiseScalingFit):
        raise _invalid(f"fit_b must be a NoiseScalingFit, got {type(fit_b).__name__}")
    op_snr = _positive_float(operating_snr, "operating_snr")

    pred_a = fit_a.predict(op_snr)
    pred_b = fit_b.predict(op_snr)

    rel_tol = 1e-12
    pred_tol = rel_tol * max(pred_a, pred_b)
    if pred_a - pred_b > pred_tol:
        winner = na
    elif pred_b - pred_a > pred_tol:
        winner = nb
    else:
        winner = "tie"

    log_ia = math.log(fit_a.i_max)
    log_ib = math.log(fit_b.i_max)
    if log_ia - log_ib > rel_tol:
        higher_ceiling = na
    elif log_ib - log_ia > rel_tol:
        higher_ceiling = nb
    else:
        higher_ceiling = "tie"

    log_ea = math.log(fit_a.eta_bar)
    log_eb = math.log(fit_b.eta_bar)
    if log_eb - log_ea > rel_tol:
        more_robust = na
    elif log_ea - log_eb > rel_tol:
        more_robust = nb
    else:
        more_robust = "tie"

    crossover = _solve_crossover_snr(fit_a, fit_b)
    has_crossover = crossover is not None

    if has_crossover and crossover is not None:
        low_snr_winner = more_robust
        high_snr_winner = higher_ceiling
        if winner == "tie":
            rec = (
                f"Operating SNR {op_snr:g} lies at the frontier crossover (SNR*={crossover:.4g}): "
                f"use {low_snr_winner} below SNR {crossover:.4g} and {high_snr_winner} above it."
            )
        else:
            rec = (
                f"Choose {winner} at operating SNR {op_snr:g} "
                f"(predicted MI {max(pred_a, pred_b):.4g} vs {min(pred_a, pred_b):.4g} nats); "
                f"frontier crossover occurs at SNR*={crossover:.4g} "
                f"({low_snr_winner} wins below, {high_snr_winner} wins above)."
            )
    elif winner == "tie":
        rec = (
            f"{na} and {nb} tie at operating SNR {op_snr:g} "
            f"(predicted MI {pred_a:.4g} nats) with no robustness crossover."
        )
    else:
        loser = nb if winner == na else na
        rec = (
            f"Choose {winner} over {loser} at operating SNR {op_snr:g} "
            f"(predicted MI {max(pred_a, pred_b):.4g} vs {min(pred_a, pred_b):.4g} nats; "
            f"{winner} dominates across the SNR range with no trade-off crossover)."
        )

    return NoiseRobustnessComparison(
        name_a=na,
        name_b=nb,
        operating_snr=op_snr,
        predicted_a=pred_a,
        predicted_b=pred_b,
        winner_at_operating_snr=winner,
        higher_ceiling_arch=higher_ceiling,
        more_noise_robust_arch=more_robust,
        has_tradeoff_crossover=has_crossover,
        crossover_snr=crossover,
        recommendation=rec,
    )


def diagnose_three_axis_bottleneck(
    noise_fit: NoiseScalingFit,
    *,
    operating_snr: float,
    scaling_report: ScalingReport | None = None,
    capacity_gain_per_2x: float | None = None,
    data_gain_per_2x: float | None = None,
) -> ThreeAxisDiagnosis:
    """Unify Capacity x Data x Measurement-SNR into a single actionable bottleneck verdict."""
    if not isinstance(noise_fit, NoiseScalingFit):
        raise _invalid(f"noise_fit must be a NoiseScalingFit, got {type(noise_fit).__name__}")
    op_snr = _positive_float(operating_snr, "operating_snr")
    if scaling_report is not None and not isinstance(scaling_report, ScalingReport):
        raise _invalid(
            f"scaling_report must be a ScalingReport or None, got {type(scaling_report).__name__}"
        )

    raw_cap_gain: float | None
    if capacity_gain_per_2x is not None:
        raw_cap_gain = _finite_float(capacity_gain_per_2x, "capacity_gain_per_2x")
    elif scaling_report is not None:
        raw_cap_gain = scaling_report.width_elasticity
    else:
        raw_cap_gain = None

    raw_data_gain: float | None
    if data_gain_per_2x is not None:
        raw_data_gain = _finite_float(data_gain_per_2x, "data_gain_per_2x")
    elif scaling_report is not None:
        raw_data_gain = scaling_report.data_elasticity
    else:
        raw_data_gain = None

    scaling_bn: BottleneckKind | None = (
        None if scaling_report is None else scaling_report.bottleneck
    )

    noise_regime = noise_fit.classify_regime(op_snr)
    noise_gain = noise_fit.marginal_gain_2x(op_snr)
    frac_ceiling = _log_channel_basis_from_logs(math.log(op_snr), math.log(noise_fit.eta_bar))

    g_cap = None if raw_cap_gain is None else max(0.0, raw_cap_gain)
    g_data = None if raw_data_gain is None else max(0.0, raw_data_gain)

    gain_scale = max(
        noise_fit.i_max,
        noise_gain,
        0.0 if g_cap is None else g_cap,
        0.0 if g_data is None else g_data,
    )
    tol = 1e-12 * gain_scale

    severe_noise_wall = (
        op_snr <= sys.float_info.max * _SEVERE_NOISE_RATIO
        and (op_snr / _SEVERE_NOISE_RATIO) < noise_fit.eta_bar
    )

    bottleneck: ThreeAxisBottleneck
    action: ThreeAxisAction
    rationale: str

    if noise_regime is NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR:
        cap_pos = g_cap is not None and g_cap > tol
        data_pos = g_data is not None and g_data > tol
        if cap_pos and (
            not data_pos or (g_cap is not None and g_data is not None and g_cap - g_data > tol)
        ):
            bottleneck = "capacity_limited"
            action = "scale_capacity"
            rationale = (
                f"Operating SNR {op_snr:g} >= 4*eta_bar ({noise_fit.eta_bar:.4g}) is saturated "
                f"above the noise floor ({frac_ceiling:.1%} of i_max); 2x capacity gain "
                f"({g_cap:.4g}) dominates."
            )
        elif data_pos and (
            not cap_pos or (g_data is not None and g_cap is not None and g_data - g_cap > tol)
        ):
            bottleneck = "data_limited"
            action = "acquire_more_data"
            rationale = (
                f"Operating SNR {op_snr:g} >= 4*eta_bar ({noise_fit.eta_bar:.4g}) is saturated "
                f"above the noise floor ({frac_ceiling:.1%} of i_max); 2x data gain "
                f"({g_data:.4g}) dominates."
            )
        else:
            bottleneck = "balanced_or_saturated"
            action = "refine_representation"
            rationale = (
                f"Operating SNR {op_snr:g} >= 4*eta_bar ({noise_fit.eta_bar:.4g}) is saturated "
                f"above the noise floor ({frac_ceiling:.1%} of i_max) and neither capacity nor "
                f"data strictly dominates; refine representation or objective."
            )
    elif noise_regime is NoiseRegime.NOISE_LIMITED:
        other_max = max(0.0 if g_cap is None else g_cap, 0.0 if g_data is None else g_data)
        if (
            g_cap is not None
            and g_cap - noise_gain > tol
            and (g_data is None or g_cap - g_data > tol)
        ):
            bottleneck = "capacity_limited"
            action = "scale_capacity"
            rationale = (
                f"Although operating SNR {op_snr:g} < eta_bar ({noise_fit.eta_bar:.4g}), "
                f"2x capacity gain ({g_cap:.4g}) exceeds 2x SNR gain ({noise_gain:.4g}); "
                f"scale capacity first, then address measurement noise."
            )
        elif (
            g_data is not None
            and g_data - noise_gain > tol
            and (g_cap is None or g_data - g_cap > tol)
        ):
            bottleneck = "data_limited"
            action = "acquire_more_data"
            rationale = (
                f"Although operating SNR {op_snr:g} < eta_bar ({noise_fit.eta_bar:.4g}), "
                f"2x data gain ({g_data:.4g}) exceeds 2x SNR gain ({noise_gain:.4g}); "
                f"acquire more data first, then address measurement noise."
            )
        elif (
            g_cap is not None
            and g_data is not None
            and g_cap - noise_gain > tol
            and g_data - noise_gain > tol
        ):
            bottleneck = "balanced_or_saturated"
            action = "refine_representation"
            rationale = (
                f"Although operating SNR {op_snr:g} < eta_bar ({noise_fit.eta_bar:.4g}), "
                f"both 2x capacity gain ({g_cap:.4g}) and 2x data gain ({g_data:.4g}) "
                f"exceed 2x SNR gain ({noise_gain:.4g}) and tie; refine representation "
                f"or co-scale capacity and data."
            )
        else:
            bottleneck = "noise_limited"
            if severe_noise_wall:
                action = "switch_to_noise_robust_architecture"
                rationale = (
                    f"Operating SNR {op_snr:g} is deep below the noise knee "
                    f"(< 0.25*eta_bar, eta_bar={noise_fit.eta_bar:.4g}, "
                    f"{frac_ceiling:.1%} of i_max); switch to a lower-eta_bar architecture "
                    f"(2x SNR gain {noise_gain:.4g} vs other-axis max {other_max:.4g})."
                )
            else:
                action = "denoise_or_increase_snr"
                rationale = (
                    f"Operating SNR {op_snr:g} < eta_bar ({noise_fit.eta_bar:.4g}, "
                    f"{frac_ceiling:.1%} of i_max) is noise-limited; denoise or increase "
                    f"measurement SNR (2x SNR gain {noise_gain:.4g} vs other-axis max "
                    f"{other_max:.4g})."
                )
    else:
        # KNEE_TRANSITION: eta_bar <= operating_snr < 4 * eta_bar
        if g_cap is None and g_data is None:
            bottleneck = "noise_limited"
            action = "denoise_or_increase_snr"
            rationale = (
                f"Operating SNR {op_snr:g} is in the knee transition zone "
                f"[eta_bar={noise_fit.eta_bar:.4g}, 4*eta_bar) ({frac_ceiling:.1%} of i_max) "
                f"with 2x SNR gain {noise_gain:.4g} nats."
            )
        else:
            c_val = 0.0 if g_cap is None else g_cap
            d_val = 0.0 if g_data is None else g_data
            if noise_gain - max(c_val, d_val) > tol:
                bottleneck = "noise_limited"
                action = "denoise_or_increase_snr"
                rationale = (
                    f"In the knee transition zone ({frac_ceiling:.1%} of i_max), 2x SNR gain "
                    f"({noise_gain:.4g}) exceeds 2x capacity ({c_val:.4g}) and 2x data "
                    f"({d_val:.4g})."
                )
            elif c_val - max(noise_gain, d_val) > tol:
                bottleneck = "capacity_limited"
                action = "scale_capacity"
                rationale = (
                    f"In the knee transition zone ({frac_ceiling:.1%} of i_max), 2x capacity "
                    f"gain ({c_val:.4g}) exceeds 2x SNR ({noise_gain:.4g}) and 2x data "
                    f"({d_val:.4g})."
                )
            elif d_val - max(noise_gain, c_val) > tol:
                bottleneck = "data_limited"
                action = "acquire_more_data"
                rationale = (
                    f"In the knee transition zone ({frac_ceiling:.1%} of i_max), 2x data gain "
                    f"({d_val:.4g}) exceeds 2x SNR ({noise_gain:.4g}) and 2x capacity "
                    f"({c_val:.4g})."
                )
            else:
                bottleneck = "balanced_or_saturated"
                action = "refine_representation"
                rationale = (
                    f"In the knee transition zone ({frac_ceiling:.1%} of i_max), marginal 2x "
                    f"gains are balanced across SNR ({noise_gain:.4g}), capacity ({c_val:.4g}), "
                    f"and data ({d_val:.4g}); refine representation."
                )

    return ThreeAxisDiagnosis(
        bottleneck=bottleneck,
        recommended_action=action,
        operating_snr=op_snr,
        noise_regime=noise_regime,
        noise_gain_per_2x=noise_gain,
        capacity_gain_per_2x=raw_cap_gain,
        data_gain_per_2x=raw_data_gain,
        fraction_of_ceiling=frac_ceiling,
        scaling_bottleneck=scaling_bn,
        rationale=rationale,
    )


# --- stochastic multi-seed sampling diagnosis --------------------------------------------


_MAX_SAMPLING_K = 4096


@dataclass(frozen=True)
class StochasticSamplingDiagnosis:
    """ANOVA variance decomposition and exact empirical Best-of-k sampling diagnosis.

    ``sampling_snr`` is ``None`` when ``within_case_variance == 0.0`` (deterministic /
    undefined or infinite SNR) or when the variance ratio overflows float64, ensuring
    strict RFC-8259 JSON serialization (``allow_nan=False``) always succeeds.
    """

    n_cases: int
    total_samples: int
    min_replicates: int
    max_replicates: int
    higher_is_better: bool
    max_k: int
    between_case_variance: float
    within_case_variance: float
    sampling_snr: float | None
    icc: float
    best_of_k_scores: tuple[float, ...]
    best_of_k_gains: tuple[float, ...]
    marginal_gain_2x: float
    recommended_k: int
    worth_sampling: bool
    verdict: SamplingVerdict
    recommendation: str

    def __post_init__(self) -> None:
        nc = _pos_int(self.n_cases, "StochasticSamplingDiagnosis.n_cases")
        if nc < 2:
            raise _invalid(f"StochasticSamplingDiagnosis.n_cases must be >= 2, got {nc}")
        tot = _pos_int(self.total_samples, "StochasticSamplingDiagnosis.total_samples")
        min_r = _pos_int(self.min_replicates, "StochasticSamplingDiagnosis.min_replicates")
        max_r = _pos_int(self.max_replicates, "StochasticSamplingDiagnosis.max_replicates")
        if min_r < 2 or max_r < min_r:
            raise _invalid(
                f"replicate counts must satisfy 2 <= min_replicates ({min_r}) "
                f"<= max_replicates ({max_r})"
            )
        if not isinstance(self.higher_is_better, bool):
            raise _invalid("StochasticSamplingDiagnosis.higher_is_better must be a bool")
        mk = _pos_int(self.max_k, "StochasticSamplingDiagnosis.max_k")
        b_var = _nonneg_float(
            self.between_case_variance, "StochasticSamplingDiagnosis.between_case_variance"
        )
        w_var = _nonneg_float(
            self.within_case_variance, "StochasticSamplingDiagnosis.within_case_variance"
        )
        snr = (
            None
            if self.sampling_snr is None
            else _nonneg_float(self.sampling_snr, "StochasticSamplingDiagnosis.sampling_snr")
        )
        icc = _unit_float(self.icc, "StochasticSamplingDiagnosis.icc")
        if not isinstance(self.best_of_k_scores, tuple) or len(self.best_of_k_scores) != mk:
            raise _invalid(
                "StochasticSamplingDiagnosis.best_of_k_scores must be a tuple of length max_k"
            )
        scores = tuple(
            _finite_float(v, f"StochasticSamplingDiagnosis.best_of_k_scores[{i}]")
            for i, v in enumerate(self.best_of_k_scores)
        )
        if not isinstance(self.best_of_k_gains, tuple) or len(self.best_of_k_gains) != mk:
            raise _invalid(
                "StochasticSamplingDiagnosis.best_of_k_gains must be a tuple of length max_k"
            )
        gains = tuple(
            _nonneg_float(v, f"StochasticSamplingDiagnosis.best_of_k_gains[{i}]")
            for i, v in enumerate(self.best_of_k_gains)
        )
        mg2 = _nonneg_float(self.marginal_gain_2x, "StochasticSamplingDiagnosis.marginal_gain_2x")
        rec_k = _pos_int(self.recommended_k, "StochasticSamplingDiagnosis.recommended_k")
        if rec_k > mk:
            raise _invalid(
                f"StochasticSamplingDiagnosis.recommended_k ({rec_k}) must be <= max_k ({mk})"
            )
        if not isinstance(self.worth_sampling, bool):
            raise _invalid("StochasticSamplingDiagnosis.worth_sampling must be a bool")
        if self.verdict not in ("worth_sampling", "noise_saturated"):
            raise _invalid(f"invalid SamplingVerdict {self.verdict!r}")
        rec = _nonempty_str(self.recommendation, "StochasticSamplingDiagnosis.recommendation")

        object.__setattr__(self, "n_cases", nc)
        object.__setattr__(self, "total_samples", tot)
        object.__setattr__(self, "min_replicates", min_r)
        object.__setattr__(self, "max_replicates", max_r)
        object.__setattr__(self, "max_k", mk)
        object.__setattr__(self, "between_case_variance", b_var)
        object.__setattr__(self, "within_case_variance", w_var)
        object.__setattr__(self, "sampling_snr", snr)
        object.__setattr__(self, "icc", icc)
        object.__setattr__(self, "best_of_k_scores", scores)
        object.__setattr__(self, "best_of_k_gains", gains)
        object.__setattr__(self, "marginal_gain_2x", mg2)
        object.__setattr__(self, "recommended_k", rec_k)
        object.__setattr__(self, "recommendation", rec)

    def to_json(self) -> dict[str, Any]:
        return {
            "best_of_k_gains": list(self.best_of_k_gains),
            "best_of_k_scores": list(self.best_of_k_scores),
            "between_case_variance": self.between_case_variance,
            "higher_is_better": self.higher_is_better,
            "icc": self.icc,
            "marginal_gain_2x": self.marginal_gain_2x,
            "max_k": self.max_k,
            "max_replicates": self.max_replicates,
            "min_replicates": self.min_replicates,
            "n_cases": self.n_cases,
            "recommendation": self.recommendation,
            "recommended_k": self.recommended_k,
            "sampling_snr": self.sampling_snr,
            "total_samples": self.total_samples,
            "verdict": self.verdict,
            "within_case_variance": self.within_case_variance,
            "worth_sampling": self.worth_sampling,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def diagnose_stochastic_sampling(
    per_case_samples: Mapping[str, Sequence[float]],
    *,
    higher_is_better: bool = True,
    max_k: int = 16,
) -> StochasticSamplingDiagnosis:
    """Diagnose multi-seed stochastic inference noise via one-way random-effects ANOVA and
    exact empirical Best-of-``k`` diminishing-returns analysis.

    Accepts ``{case_id: [score_seed_1, ..., score_seed_m]}`` directly without synthetic
    feature-noise proxies, computes exact between-case signal variance vs within-case seed
    noise variance, effective sampling SNR ``eta_sample = sigma_between^2 / sigma_within^2``
    (``None`` when within-case variance is zero or the ratio overflows float64),
    intraclass correlation ``ICC = sigma_between^2 / (sigma_between^2 + sigma_within^2)``,
    and the deterministic exact expected Best-of-``k`` curve for ``k = 1 .. max_k``.
    All variance ratios, flatness checks, and ``recommended_k`` decisions are computed in
    centered, power-of-two scale-normalized coordinates so verdicts are strictly invariant
    to positive rescaling and additive score shifts.
    """
    if not isinstance(per_case_samples, Mapping):
        raise _invalid(
            f"per_case_samples must be a mapping of case_id -> score sequence, "
            f"got {type(per_case_samples).__name__}"
        )
    if not isinstance(higher_is_better, bool):
        raise _invalid(f"higher_is_better must be a bool, got {type(higher_is_better).__name__}")
    mk = _pos_int(max_k, "max_k")
    if mk > _MAX_SAMPLING_K:
        raise _invalid(
            f"max_k ({mk}) exceeds maximum supported Best-of-k horizon ({_MAX_SAMPLING_K})",
            code=_OVERFLOW,
        )

    if len(per_case_samples) < 2:
        raise _invalid(
            f"diagnose_stochastic_sampling requires at least 2 cases, got {len(per_case_samples)}",
            code=_INSUFFICIENT_POINTS,
        )

    normalized_cases: dict[str, list[float]] = {}
    for raw_key, raw_seq in per_case_samples.items():
        case_id = _nonempty_str(raw_key, "per_case_samples key")
        if case_id in normalized_cases:
            raise _invalid(f"duplicate normalized case_id {case_id!r} in per_case_samples")
        arr, _ = _to_f64_array(raw_seq, f"per_case_samples[{case_id!r}]")
        if arr.ndim != 1:
            raise _invalid(f"per_case_samples[{case_id!r}] must be 1-D, got {arr.ndim}-D")
        if arr.shape[0] < 2:
            raise _invalid(
                f"per_case_samples[{case_id!r}] requires at least 2 seed replicates, "
                f"got {arr.shape[0]}",
                code=_INSUFFICIENT_POINTS,
            )
        normalized_cases[case_id] = [float(x) + 0.0 for x in arr.tolist()]

    ordered_keys = sorted(normalized_cases)
    case_lists = [normalized_cases[k] for k in ordered_keys]
    n_cases = len(case_lists)
    rep_counts = [len(s) for s in case_lists]
    total_samples = sum(rep_counts)
    min_rep = min(rep_counts)
    max_rep = max(rep_counts)

    # Overflow-safe centered & power-of-two scaled one-way random-effects ANOVA
    max_abs = max(abs(x) for s in case_lists for x in s)
    if max_abs == 0.0:
        mean_scale = 1.0
        grand_mean_s = 0.0
        shifted_s = [[0.0 for _ in s] for s in case_lists]
    else:
        mean_scale = _power_of_two_scale(max_abs)
        scaled_cases = [[x / mean_scale for x in s] for s in case_lists]
        grand_mean_s = math.fsum(x for s in scaled_cases for x in s) / float(total_samples)
        shifted_s = [[x - grand_mean_s for x in s] for s in scaled_cases]

    max_shift_s = max(abs(x) for s in shifted_s for x in s)
    if not math.isfinite(max_shift_s):
        raise _invalid("centered sample spread overflows float64", code=_OVERFLOW)

    sampling_snr: float | None
    if max_shift_s == 0.0:
        sub_scale = 1.0
        u_max_shift = 0.0
        u_cases = [[0.0 for _ in s] for s in case_lists]
        u_means = [0.0 for _ in case_lists]
        between_var = 0.0
        within_var = 0.0
        between_s = 0.0
        within_s = 0.0
        sampling_snr = None
        icc = 0.0
    else:
        sub_scale = _power_of_two_scale(max_shift_s)
        u_max_shift = max_shift_s / sub_scale
        u_cases = [[x / sub_scale for x in s] for s in shifted_s]
        u_means = [math.fsum(s) / float(len(s)) for s in u_cases]
        u_grand = math.fsum(len(s) * m for s, m in zip(u_cases, u_means, strict=True)) / float(
            total_samples
        )

        ss_b_s = math.fsum(
            float(len(s)) * ((m - u_grand) ** 2) for s, m in zip(u_cases, u_means, strict=True)
        )
        ss_w_s = math.fsum((x - m) ** 2 for s, m in zip(u_cases, u_means, strict=True) for x in s)
        ms_b_s = ss_b_s / float(n_cases - 1)
        ms_w_s = ss_w_s / float(total_samples - n_cases)

        # Exact Satterthwaite/Snedecor effective replicate count (equals m when balanced)
        sum_m_sq = math.fsum(float(m * m) for m in rep_counts)
        m0 = (float(total_samples) - sum_m_sq / float(total_samples)) / float(n_cases - 1)

        between_s = max(0.0, (ms_b_s - ms_w_s) / m0)
        within_s = max(0.0, ms_w_s)

        if within_s == 0.0:
            sampling_snr = None
            icc = 1.0 if between_s > 0.0 else 0.0
        else:
            raw_snr = between_s / within_s
            sampling_snr = (raw_snr + 0.0) if math.isfinite(raw_snr) else None
            icc = max(0.0, min(1.0, between_s / (between_s + within_s))) + 0.0

        log_s2 = 2.0 * (math.log(mean_scale) + math.log(sub_scale))
        if between_s == 0.0:
            between_var = 0.0
        else:
            log_bv = math.log(between_s) + log_s2
            if log_bv > _LOG_MAX_F64:
                raise _invalid("between_case_variance overflows float64", code=_OVERFLOW)
            between_var = (0.0 if log_bv < -745.0 else math.exp(log_bv)) + 0.0

        if within_s == 0.0:
            within_var = 0.0
        else:
            log_wv = math.log(within_s) + log_s2
            if log_wv > _LOG_MAX_F64:
                raise _invalid("within_case_variance overflows float64", code=_OVERFLOW)
            within_var = (0.0 if log_wv < -745.0 else math.exp(log_wv)) + 0.0

    # Exact deterministic Best-of-k curve in centered, scale-normalized coordinates via Abel
    # summation on each case's empirical CDF:
    # E[max(U_1, ..., U_k)] - E[U_1] = sum_{r=1}^{m-1} (u_(r+1) - u_(r)) * (p_r - p_r^k)
    u_step_terms: list[list[tuple[float, float]]] = []
    for u_scores in u_cases:
        m = len(u_scores)
        u_oriented = sorted(u_scores) if higher_is_better else sorted(-u for u in u_scores)
        terms: list[tuple[float, float]] = []
        for r in range(m - 1):
            gap = u_oriented[r + 1] - u_oriented[r]
            if gap > 0.0:
                terms.append((gap, float(r + 1) / float(m)))
        u_step_terms.append(terms)

    mean_base = (
        (grand_mean_s + (math.fsum(u_means) / float(n_cases)) * sub_scale) * mean_scale
    ) + 0.0
    if not math.isfinite(mean_base):
        raise _invalid("mean baseline score overflows float64", code=_OVERFLOW)

    u_best_gains: list[float] = []
    best_gains: list[float] = []
    best_scores: list[float] = []
    for k in range(1, mk + 1):
        if k == 1:
            u_avg_gain = 0.0
        else:
            per_case_u_gains = [
                math.fsum(gap * (p * (1.0 - (p ** (k - 1)))) for gap, p in terms)
                for terms in u_step_terms
            ]
            u_avg_gain = max(0.0, math.fsum(per_case_u_gains) / float(n_cases)) + 0.0
        u_best_gains.append(u_avg_gain)
        avg_gain = ((u_avg_gain * sub_scale) * mean_scale) + 0.0
        if not math.isfinite(avg_gain):
            raise _invalid(f"best_of_k_gains[{k - 1}] overflows float64", code=_OVERFLOW)
        best_gains.append(avg_gain)
        raw_score = (mean_base + avg_gain) if higher_is_better else (mean_base - avg_gain)
        if not math.isfinite(raw_score):
            raise _invalid(f"best_of_k_scores[{k - 1}] overflows float64", code=_OVERFLOW)
        best_scores.append(raw_score + 0.0)

    mg2 = best_gains[1] if mk >= 2 else 0.0
    total_gain = best_gains[-1]
    u_total_gain = u_best_gains[-1]
    is_flat = (max_shift_s == 0.0) or ((u_total_gain / u_max_shift) <= 1e-12)

    snr_desc = (
        "undefined"
        if (within_s == 0.0 and between_s == 0.0)
        else ("inf" if sampling_snr is None else f"{sampling_snr:.4g}")
    )

    verdict: SamplingVerdict
    if within_s == 0.0 or icc >= 0.95 or mk == 1 or is_flat:
        worth_sampling = False
        recommended_k = 1
        verdict = "noise_saturated"
        recommendation = (
            f"Sampling is noise-saturated (ICC={icc:.3f}, sampling_snr={snr_desc}, "
            f"Best-of-{mk} gain={total_gain:.4g}); keep k=1 instead of spending k-fold "
            "test-time sampling compute."
        )
    else:
        worth_sampling = True
        verdict = "worth_sampling"
        recommended_k = 2
        u_first_marginal = u_best_gains[1]
        for k in range(3, mk + 1):
            u_delta_k = max(0.0, u_best_gains[k - 1] - u_best_gains[k - 2])
            if u_delta_k >= 0.10 * u_first_marginal and u_delta_k >= 0.02 * u_best_gains[k - 1]:
                recommended_k = k
            else:
                break
        rec_gain = best_gains[recommended_k - 1]
        recommendation = (
            f"Test-time Best-of-k sampling is worthwhile up to recommended_k={recommended_k} "
            f"(ICC={icc:.3f}, sampling_snr={snr_desc}, gain at k={recommended_k} is "
            f"{rec_gain:.4g} vs max gain {total_gain:.4g} at k={mk}); diminishing returns "
            "dominate beyond this knee."
        )

    return StochasticSamplingDiagnosis(
        n_cases=n_cases,
        total_samples=total_samples,
        min_replicates=min_rep,
        max_replicates=max_rep,
        higher_is_better=higher_is_better,
        max_k=mk,
        between_case_variance=between_var,
        within_case_variance=within_var,
        sampling_snr=sampling_snr,
        icc=icc,
        best_of_k_scores=tuple(best_scores),
        best_of_k_gains=tuple(best_gains),
        marginal_gain_2x=mg2,
        recommended_k=recommended_k,
        worth_sampling=worth_sampling,
        verdict=verdict,
        recommendation=recommendation,
    )


# --- iso-loss compute multiplier ---------------------------------------------------------


_POWER_LAW_R2_WARN = 0.7


def _logaddexp(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return math.nan
    if a < b:
        a, b = b, a
    if math.isinf(a):
        return a
    diff = b - a
    if diff < -745.0:
        return a
    return a + math.log1p(math.exp(diff))


@dataclass(frozen=True)
class PowerLawLossFit:
    """Fitted compute-loss scaling law ``L(C) = E + exp(log_scale_a) * C^(-gamma)``.

    Fits, predicts, and inverts in centered log-compute coordinates
    ``ln(L(C) - E) = log_excess_at_ref - gamma * (ln(C) - log_compute_ref)`` so LLM-scale
    compute regimes (e.g. ``C ~ 1e20`` FLOPs) remain exact and compute-scale invariant even
    when ``scale_a = exp(log_scale_a)`` exceeds float64 range (in which case ``scale_a`` is
    ``None`` while ``log_scale_a`` remains exact and finite).
    """

    irreducible_loss_e: float
    scale_a: float | None
    exponent_gamma: float
    r2: float
    n_points: int
    log_scale_a: float
    log_compute_ref: float = 0.0
    log_excess_at_ref: float | None = None

    def __post_init__(self) -> None:
        e_val = _nonneg_float(self.irreducible_loss_e, "PowerLawLossFit.irreducible_loss_e")
        a_val = (
            None
            if self.scale_a is None
            else _positive_float(self.scale_a, "PowerLawLossFit.scale_a")
        )
        g_val = _positive_float(self.exponent_gamma, "PowerLawLossFit.exponent_gamma")
        r2_val = _unit_float(self.r2, "PowerLawLossFit.r2")
        n_pts = _pos_int(self.n_points, "PowerLawLossFit.n_points")
        if n_pts < 2:
            raise _invalid(f"PowerLawLossFit.n_points must be >= 2, got {n_pts}")
        log_a = _finite_float(self.log_scale_a, "PowerLawLossFit.log_scale_a")
        x_ref = _finite_float(self.log_compute_ref, "PowerLawLossFit.log_compute_ref")
        if self.log_excess_at_ref is None:
            beta0 = _finite_float(log_a - g_val * x_ref, "PowerLawLossFit.log_excess_at_ref")
        else:
            beta0 = _finite_float(self.log_excess_at_ref, "PowerLawLossFit.log_excess_at_ref")

        object.__setattr__(self, "irreducible_loss_e", e_val)
        object.__setattr__(self, "scale_a", a_val)
        object.__setattr__(self, "exponent_gamma", g_val)
        object.__setattr__(self, "r2", r2_val)
        object.__setattr__(self, "n_points", n_pts)
        object.__setattr__(self, "log_scale_a", log_a)
        object.__setattr__(self, "log_compute_ref", x_ref)
        object.__setattr__(self, "log_excess_at_ref", beta0)

    def predict_loss(self, compute: float) -> float:
        """Predict loss ``E + exp(log_scale_a) * C^(-gamma)`` in centered log-compute coords."""
        c = _positive_float(compute, "compute")
        beta0 = (
            self.log_scale_a - self.exponent_gamma * self.log_compute_ref
            if self.log_excess_at_ref is None
            else self.log_excess_at_ref
        )
        log_term = beta0 - self.exponent_gamma * (math.log(c) - self.log_compute_ref)
        if not math.isfinite(log_term) or log_term > _LOG_MAX_F64:
            raise _invalid(f"predicted loss overflows float64 at compute={c!r}", code=_OVERFLOW)
        term = 0.0 if log_term < -745.0 else math.exp(log_term)
        out = (self.irreducible_loss_e + term) + 0.0
        if not math.isfinite(out):
            raise _invalid(f"predicted loss overflows float64 at compute={c!r}", code=_OVERFLOW)
        return out

    def invert_compute(self, target_loss: float) -> float:
        """Invert ``L(C) = E + exp(log_scale_a) * C^(-gamma)`` in centered log-compute coords."""
        loss = _positive_float(target_loss, "target_loss")
        excess = loss - self.irreducible_loss_e
        if excess <= 0.0:
            raise _invalid(
                f"target_loss ({loss!r}) must exceed fitted irreducible loss floor E "
                f"({self.irreducible_loss_e!r})",
                hint="choose a target_loss strictly above both curves' irreducible loss floors",
            )
        beta0 = (
            self.log_scale_a - self.exponent_gamma * self.log_compute_ref
            if self.log_excess_at_ref is None
            else self.log_excess_at_ref
        )
        log_c = self.log_compute_ref + (beta0 - math.log(excess)) / self.exponent_gamma
        if not math.isfinite(log_c) or log_c > _LOG_MAX_F64 or log_c < -740.0:
            raise _invalid(
                f"inverted compute C(target_loss={loss!r}) overflows or underflows float64",
                code=_OVERFLOW,
            )
        c_val = math.exp(log_c) + 0.0
        if not (math.isfinite(c_val) and c_val > 0.0):
            raise _invalid(
                f"inverted compute C(target_loss={loss!r}) is not finite and positive",
                code=_OVERFLOW,
            )
        return c_val

    def to_json(self) -> dict[str, Any]:
        return {
            "exponent_gamma": self.exponent_gamma,
            "irreducible_loss_e": self.irreducible_loss_e,
            "log_compute_ref": self.log_compute_ref,
            "log_excess_at_ref": self.log_excess_at_ref,
            "log_scale_a": self.log_scale_a,
            "n_points": self.n_points,
            "r2": self.r2,
            "scale_a": self.scale_a,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class ComputeMultiplierReport:
    """Iso-loss compute multiplier ``m(L*) = C_base(L*) / (C_cand(L*) + C_amortized)``."""

    target_loss: float
    baseline_fit: PowerLawLossFit
    candidate_fit: PowerLawLossFit
    baseline_compute_at_target: float
    candidate_compute_at_target: float
    amortization_overhead: float
    effective_candidate_compute: float
    raw_compute_multiplier: float
    compute_multiplier: float
    net_compute_saved: float
    is_extrapolated: bool
    warning: str | None

    def __post_init__(self) -> None:
        t_loss = _positive_float(self.target_loss, "ComputeMultiplierReport.target_loss")
        if not isinstance(self.baseline_fit, PowerLawLossFit):
            raise _invalid("ComputeMultiplierReport.baseline_fit must be a PowerLawLossFit")
        if not isinstance(self.candidate_fit, PowerLawLossFit):
            raise _invalid("ComputeMultiplierReport.candidate_fit must be a PowerLawLossFit")
        c_base = _positive_float(
            self.baseline_compute_at_target,
            "ComputeMultiplierReport.baseline_compute_at_target",
        )
        c_cand = _positive_float(
            self.candidate_compute_at_target,
            "ComputeMultiplierReport.candidate_compute_at_target",
        )
        amort = _nonneg_float(
            self.amortization_overhead, "ComputeMultiplierReport.amortization_overhead"
        )
        eff_cand = _positive_float(
            self.effective_candidate_compute,
            "ComputeMultiplierReport.effective_candidate_compute",
        )
        raw_m = _positive_float(
            self.raw_compute_multiplier, "ComputeMultiplierReport.raw_compute_multiplier"
        )
        m_val = _positive_float(
            self.compute_multiplier, "ComputeMultiplierReport.compute_multiplier"
        )
        net_s = _finite_float(self.net_compute_saved, "ComputeMultiplierReport.net_compute_saved")
        if not isinstance(self.is_extrapolated, bool):
            raise _invalid("ComputeMultiplierReport.is_extrapolated must be a bool")
        warn = (
            None
            if self.warning is None
            else _nonempty_str(self.warning, "ComputeMultiplierReport.warning")
        )

        object.__setattr__(self, "target_loss", t_loss)
        object.__setattr__(self, "baseline_compute_at_target", c_base)
        object.__setattr__(self, "candidate_compute_at_target", c_cand)
        object.__setattr__(self, "amortization_overhead", amort)
        object.__setattr__(self, "effective_candidate_compute", eff_cand)
        object.__setattr__(self, "raw_compute_multiplier", raw_m)
        object.__setattr__(self, "compute_multiplier", m_val)
        object.__setattr__(self, "net_compute_saved", net_s)
        object.__setattr__(self, "warning", warn)

    def to_json(self) -> dict[str, Any]:
        return {
            "amortization_overhead": self.amortization_overhead,
            "baseline_compute_at_target": self.baseline_compute_at_target,
            "baseline_fit": self.baseline_fit.to_json(),
            "candidate_compute_at_target": self.candidate_compute_at_target,
            "candidate_fit": self.candidate_fit.to_json(),
            "compute_multiplier": self.compute_multiplier,
            "effective_candidate_compute": self.effective_candidate_compute,
            "is_extrapolated": self.is_extrapolated,
            "net_compute_saved": self.net_compute_saved,
            "raw_compute_multiplier": self.raw_compute_multiplier,
            "target_loss": self.target_loss,
            "warning": self.warning,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def _parse_compute_loss_curve(
    curve: Sequence[tuple[float, float]],
    name: str,
) -> list[tuple[float, float]]:
    if isinstance(curve, str | bytes | bytearray) or not isinstance(curve, Sequence):
        raise _invalid(f"{name} must be a sequence of (compute, loss) pairs")
    if len(curve) < 2:
        raise _invalid(
            f"{name} requires at least 2 (compute, loss) points, got {len(curve)}",
            code=_INSUFFICIENT_POINTS,
        )
    pts: list[tuple[float, float]] = []
    for idx, item in enumerate(curve):
        if (
            isinstance(item, str | bytes | bytearray)
            or not isinstance(item, Sequence)
            or len(item) != 2
        ):
            raise _invalid(f"{name}[{idx}] must be a (compute, loss) 2-tuple")
        c_val = _positive_float(item[0], f"{name}[{idx}][0] (compute)")
        l_val = _positive_float(item[1], f"{name}[{idx}][1] (loss)")
        pts.append((c_val, l_val))
    distinct_c = {c for c, _ in pts}
    if len(distinct_c) < 2:
        raise _invalid(
            f"{name} must contain at least 2 distinct compute values, got {len(distinct_c)}",
            code=_INSUFFICIENT_POINTS,
        )
    pts.sort(key=lambda pair: (pair[0], pair[1]))
    return pts


def _fit_power_law_loss(
    pts: Sequence[tuple[float, float]],
    name: str,
) -> PowerLawLossFit:
    """Fit ``L(C) = E + exp(log_scale_a) * C^(-gamma)`` in centered log-compute coordinates."""
    n = len(pts)
    xs = [math.log(c) for c, _ in pts]
    ls = [loss for _, loss in pts]
    log_ls = [math.log(loss) for loss in ls]
    l_min = min(ls)
    l_max = max(ls)
    if l_max <= l_min or (l_max - l_min) <= 1e-12 * l_max:
        raise _invalid(
            f"{name} has constant or flat loss ({l_min!r}..{l_max!r}); "
            "cannot fit decreasing power law",
            code=_DEGENERATE_SIGNAL,
        )

    x_ref = math.fsum(xs) / float(n)
    zs = [x - x_ref for x in xs]
    sxx = math.fsum(z * z for z in zs)
    if sxx <= 0.0:
        raise _invalid(
            f"{name} must have at least 2 distinct compute values",
            code=_INSUFFICIENT_POINTS,
        )

    log_l_mean = math.fsum(log_ls) / float(n)
    sst_log = math.fsum((v - log_l_mean) ** 2 for v in log_ls)

    def _eval_u(u: float) -> tuple[float, float, float]:
        if u < 0.0 or u >= 1.0:
            return math.inf, 0.0, 0.0
        e_val = 0.0 if u == 0.0 else (u * l_min)
        ys: list[float] = []
        for loss in ls:
            diff = loss - e_val
            if diff <= 0.0:
                return math.inf, 0.0, 0.0
            ys.append(math.log(diff))
        y_mean = math.fsum(ys) / float(n)
        dy = [y - y_mean for y in ys]
        syy = math.fsum(v * v for v in dy)
        sxy = math.fsum(z * v for z, v in zip(zs, dy, strict=True))
        if not (sxy < 0.0 and syy > 0.0 and (sxy * sxy) > 1e-24 * sxx * syy):
            return math.inf, 0.0, 0.0
        gamma = -sxy / sxx
        if not (math.isfinite(gamma) and gamma > 1e-12):
            return math.inf, 0.0, 0.0
        beta0 = y_mean
        log_a = beta0 + gamma * x_ref
        if not (math.isfinite(beta0) and math.isfinite(log_a)):
            return math.inf, 0.0, 0.0
        log_e = -math.inf if e_val == 0.0 else math.log(e_val)
        sse_terms: list[float] = []
        for z_i, ll_i in zip(zs, log_ls, strict=True):
            log_term = beta0 - gamma * z_i
            log_pred = log_term if e_val == 0.0 else _logaddexp(log_e, log_term)
            resid = ll_i - log_pred
            sse_terms.append(resid * resid)
        sse = math.fsum(sse_terms)
        if not math.isfinite(sse):
            return math.inf, 0.0, 0.0
        return sse, beta0, gamma

    distinct_c = {c for c, _ in pts}
    if len(distinct_c) == 2:
        sse0, beta0_0, gamma0 = _eval_u(0.0)
        if not math.isfinite(sse0):
            raise _invalid(
                f"{name} does not decrease with compute; cannot fit decreasing power law",
                code=_DEGENERATE_SIGNAL,
            )
        best_u, best_sse, best_beta0, best_gamma = 0.0, sse0, beta0_0, gamma0
    else:
        # Dense grid over u = E / L_min in [0, 1 - 1e-9]: linear body + log tail near 1
        grid: list[float] = [0.99 * i / 199.0 for i in range(200)]
        for j in range(1, 61):
            t = 2.0 + 7.0 * (j / 60.0)
            grid.append(1.0 - (10.0 ** (-t)))
        grid_vals = [_eval_u(u)[0] for u in grid]

        local_mins: list[int] = []
        g_len = len(grid)
        for k in range(g_len):
            val = grid_vals[k]
            if not math.isfinite(val):
                continue
            left_ok = k == 0 or val <= grid_vals[k - 1]
            right_ok = k == g_len - 1 or val <= grid_vals[k + 1]
            if left_ok and right_ok:
                local_mins.append(k)
        if not local_mins:
            raise _invalid(
                f"{name} does not exhibit a decreasing compute-loss scaling law",
                code=_DEGENERATE_SIGNAL,
            )

        def _obj(u: float) -> float:
            return _eval_u(u)[0]

        best_u = grid[local_mins[0]]
        best_sse = grid_vals[local_mins[0]]
        for k in local_mins:
            b_lo = grid[max(0, k - 1)]
            b_hi = grid[min(g_len - 1, k + 1)]
            cand_u, cand_sse = _golden_section_minimize(_obj, b_lo, b_hi)
            if cand_sse < best_sse:
                best_u = cand_u
                best_sse = cand_sse

        # Prefer exact E = 0 when pure power law ties the best profiled SSE
        sse0, _, _ = _eval_u(0.0)
        if math.isfinite(sse0) and sse0 <= best_sse * (1.0 + 1e-12) + 1e-24:
            best_u = 0.0

        best_sse, best_beta0, best_gamma = _eval_u(best_u)
        if not math.isfinite(best_sse):
            raise _invalid(
                f"failed to fit finite power-law parameters for {name}",
                code=_OVERFLOW,
            )

    e_fit = (0.0 if best_u == 0.0 else (best_u * l_min)) + 0.0
    log_scale_a = (best_beta0 + best_gamma * x_ref) + 0.0
    if not (math.isfinite(log_scale_a) and math.isfinite(best_gamma) and best_gamma > 0.0):
        raise _invalid(f"fitted power-law parameters overflowed float64 for {name}", code=_OVERFLOW)

    scale_a: float | None = None
    if -740.0 <= log_scale_a <= 709.78:
        try:
            a_cand = math.exp(log_scale_a) + 0.0
            if math.isfinite(a_cand) and a_cand > 0.0:
                scale_a = a_cand
        except OverflowError:
            scale_a = None

    if sst_log == 0.0:
        r2 = 1.0 if best_sse <= 1e-12 else 0.0
    else:
        r2 = max(0.0, min(1.0, 1.0 - best_sse / sst_log)) + 0.0

    return PowerLawLossFit(
        irreducible_loss_e=e_fit,
        scale_a=scale_a,
        exponent_gamma=best_gamma + 0.0,
        r2=r2,
        n_points=n,
        log_scale_a=log_scale_a,
        log_compute_ref=x_ref + 0.0,
        log_excess_at_ref=best_beta0 + 0.0,
    )


def compute_multiplier_report(
    baseline_curve: Sequence[tuple[float, float]],
    candidate_curve: Sequence[tuple[float, float]],
    *,
    target_loss: float | None = None,
    amortization_overhead: float = 0.0,
) -> ComputeMultiplierReport:
    """Compute the iso-loss compute multiplier ``m(L*) = C_base(L*) / (C_cand(L*) + C_amort)``.

    Fits ``L(C) = E + a * C^(-gamma)`` independently to ``baseline_curve`` and
    ``candidate_curve``, solves for the compute required by each curve to attain ``L*``,
    and charges ``amortization_overhead`` honestly to the candidate compute denominator.
    """
    base_pts = _parse_compute_loss_curve(baseline_curve, "baseline_curve")
    cand_pts = _parse_compute_loss_curve(candidate_curve, "candidate_curve")
    amort = _nonneg_float(amortization_overhead, "amortization_overhead")

    base_fit = _fit_power_law_loss(base_pts, "baseline_curve")
    cand_fit = _fit_power_law_loss(cand_pts, "candidate_curve")

    base_lo = min(loss for _, loss in base_pts)
    base_hi = max(loss for _, loss in base_pts)
    cand_lo = min(loss for _, loss in cand_pts)
    cand_hi = max(loss for _, loss in cand_pts)

    if target_loss is None:
        # Best (lowest) overlapping loss when curves overlap; else lowest loss of higher-loss curve
        resolved_target = max(base_lo, cand_lo)
    else:
        resolved_target = _positive_float(target_loss, "target_loss")

    c_base = base_fit.invert_compute(resolved_target)
    c_cand = cand_fit.invert_compute(resolved_target)
    eff_cand = (c_cand + amort) + 0.0
    if not (math.isfinite(eff_cand) and eff_cand > 0.0):
        raise _invalid("effective_candidate_compute overflows float64", code=_OVERFLOW)

    raw_mult = (c_base / c_cand) + 0.0
    mult = (c_base / eff_cand) + 0.0
    net_saved = (c_base - eff_cand) + 0.0
    if not (math.isfinite(raw_mult) and math.isfinite(mult) and math.isfinite(net_saved)):
        raise _invalid("compute multiplier overflows float64", code=_OVERFLOW)

    tol_b = 1e-12 * base_hi
    tol_c = 1e-12 * cand_hi
    in_base = (base_lo - tol_b) <= resolved_target <= (base_hi + tol_b)
    in_cand = (cand_lo - tol_c) <= resolved_target <= (cand_hi + tol_c)
    is_extrap = not (in_base and in_cand)

    warn_parts: list[str] = []
    if is_extrap:
        warn_parts.append(
            f"target_loss={resolved_target:.4g} lies outside observed loss overlap "
            f"(baseline [{base_lo:.4g}, {base_hi:.4g}], candidate [{cand_lo:.4g}, {cand_hi:.4g}]); "
            "compute multiplier relies on power-law extrapolation."
        )
    if base_fit.r2 < _POWER_LAW_R2_WARN or cand_fit.r2 < _POWER_LAW_R2_WARN:
        warn_parts.append(
            f"low power-law fit quality (baseline R^2={base_fit.r2:.3f}, "
            f"candidate R^2={cand_fit.r2:.3f} < {_POWER_LAW_R2_WARN})."
        )
    warning = "; ".join(warn_parts) if warn_parts else None

    return ComputeMultiplierReport(
        target_loss=resolved_target,
        baseline_fit=base_fit,
        candidate_fit=cand_fit,
        baseline_compute_at_target=c_base,
        candidate_compute_at_target=c_cand,
        amortization_overhead=amort,
        effective_candidate_compute=eff_cand,
        raw_compute_multiplier=raw_mult,
        compute_multiplier=mult,
        net_compute_saved=net_saved,
        is_extrapolated=is_extrap,
        warning=warning,
    )


# --- Three-Axis Mallows Cp & Chinchilla AM-GM compute-optimal audit ----------------------


_MALLOWS_VERSION = "arah-three-axis-mallows-v1"


@dataclass(frozen=True)
class ThreeAxisMallowsReport:
    """Ridge effective-df rank cap, Mallows Cp, noise-overfitting variance risk, and
    generalized Chinchilla AM-GM compute-optimal frontier audit."""

    n_samples: int
    n_features: int
    ridge_lam: float
    rss: float
    noise_variance: float
    effective_df: float
    effective_df_sq: float
    rank_cap: int
    rank_cap_satisfied: bool
    mallows_cp: float
    mallows_cp_standardized: float
    noise_overfitting_variance_risk: float
    overfitting_ratio: float
    overfitting_alarm: bool
    compute_flops: float | None
    optimal_params: float | None
    optimal_tokens: float | None
    optimal_tokens_per_param: float | None
    optimal_min_loss: float | None
    actual_params: float | None
    actual_tokens: float | None
    actual_predicted_loss: float | None
    excess_loss_over_frontier: float | None
    compute_inefficiency_multiplier: float | None
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "actual_params": self.actual_params,
            "actual_predicted_loss": self.actual_predicted_loss,
            "actual_tokens": self.actual_tokens,
            "compute_flops": self.compute_flops,
            "compute_inefficiency_multiplier": self.compute_inefficiency_multiplier,
            "digest": self.digest,
            "effective_df": self.effective_df,
            "effective_df_sq": self.effective_df_sq,
            "excess_loss_over_frontier": self.excess_loss_over_frontier,
            "mallows_cp": self.mallows_cp,
            "mallows_cp_standardized": self.mallows_cp_standardized,
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "noise_overfitting_variance_risk": self.noise_overfitting_variance_risk,
            "noise_variance": self.noise_variance,
            "optimal_min_loss": self.optimal_min_loss,
            "optimal_params": self.optimal_params,
            "optimal_tokens": self.optimal_tokens,
            "optimal_tokens_per_param": self.optimal_tokens_per_param,
            "overfitting_alarm": self.overfitting_alarm,
            "overfitting_ratio": self.overfitting_ratio,
            "rank_cap": self.rank_cap,
            "rank_cap_satisfied": self.rank_cap_satisfied,
            "ridge_lam": self.ridge_lam,
            "rss": self.rss,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())


def _chinchilla_am_gm_optimum(
    log_c: float,
    *,
    log_a: float,
    log_b: float,
    alpha: float,
    beta: float,
) -> tuple[float, float, float, float]:
    """Return ``(log_n_star, log_d_star, log_u_star, log_v_star)`` minimizing
    ``A N^{-alpha} + B D^{-beta}`` subject to ``6 N D = exp(log_c)`` via weighted AM-GM."""
    log_c_div_6 = log_c - math.log(6.0)
    log_alpha_a = math.log(alpha) + log_a
    log_beta_b = math.log(beta) + log_b
    # Scale by max(alpha, beta) so alpha + beta never overflows or underflows
    m_ab = max(alpha, beta)
    a_s = alpha / m_ab
    b_s = beta / m_ab
    ab_s = a_s + b_s
    diff_ab = (log_alpha_a - log_beta_b) / m_ab
    log_n_star = (diff_ab + b_s * log_c_div_6) / ab_s
    log_d_star = (-diff_ab + a_s * log_c_div_6) / ab_s
    log_u_star = log_a - alpha * log_n_star
    log_v_star = log_b - beta * log_d_star
    return log_n_star, log_d_star, log_u_star, log_v_star


def three_axis_mallows_audit(
    singular_values: Any,
    rss: float,
    noise_variance: float,
    n_samples: int,
    *,
    ridge_lam: float = 0.0,
    compute_flops: float | None = None,
    actual_params: float | None = None,
    actual_tokens: float | None = None,
    chinchilla_a: float = 406.4,
    chinchilla_b: float = 410.7,
    chinchilla_alpha: float = 0.34,
    chinchilla_beta: float = 0.28,
    irreducible_loss: float = 1.69,
) -> ThreeAxisMallowsReport:
    """Audit ridge degrees-of-freedom rank cap, Mallows Cp, noise-overfitting variance risk,
    and generalized Chinchilla AM-GM compute-optimal allocation.

    Composes cleanly alongside :func:`diagnose_three_axis_bottleneck` with overflow-safe
    log-space leverage ``h_i = s_i^2 / (s_i^2 + lam)`` across extreme scales ``1e-200 .. 1e200``.
    """
    sv_arr, _ = _to_f64_array(singular_values, "singular_values")
    if sv_arr.ndim != 1:
        raise _invalid(f"singular_values must be 1-D, got shape {sv_arr.shape}")
    if bool(np.any(sv_arr < 0.0)):
        raise _invalid("singular_values must be non-negative")

    rss_v = _nonneg_float(rss, "rss")
    sigma2 = _positive_float(noise_variance, "noise_variance")
    n = _pos_int(n_samples, "n_samples")
    lam = _nonneg_float(ridge_lam, "ridge_lam")

    p = int(sv_arr.size)
    n_pos_sv = int(np.sum(sv_arr > 0.0))
    if n_pos_sv > n:
        raise _invalid(
            f"number of positive singular values ({n_pos_sv}) cannot exceed n_samples ({n})"
        )

    # Overflow/underflow-safe ridge hat eigenvalues h_i = s_i^2 / (s_i^2 + lam) in [0, 1]
    log_lam = math.log(lam) if lam > 0.0 else -math.inf
    hs: list[float] = []
    for s_raw in sv_arr.tolist():
        s_val = float(s_raw)
        if s_val == 0.0:
            hs.append(0.0)
        elif lam == 0.0:
            hs.append(1.0)
        else:
            log_ratio = log_lam - 2.0 * math.log(s_val)
            if log_ratio > 709.0:
                hs.append(0.0)
            elif log_ratio < -745.0:
                hs.append(1.0)
            else:
                hs.append(1.0 / (1.0 + math.exp(log_ratio)))

    rank_cap = min(n, p)
    eff_df = min(float(rank_cap), max(0.0, math.fsum(hs))) + 0.0
    eff_df_sq = min(eff_df, max(0.0, math.fsum(h * h for h in hs))) + 0.0
    rank_cap_ok = eff_df <= float(rank_cap) + 1e-12

    mallows_cp = (rss_v + 2.0 * sigma2 * eff_df) + 0.0
    mallows_cp_std = ((rss_v / sigma2) + 2.0 * eff_df - float(n)) + 0.0
    overfit_risk = (sigma2 * (eff_df_sq / float(n))) + 0.0
    overfit_ratio = (eff_df / float(n)) + 0.0
    overfit_alarm = overfit_ratio >= 0.5
    if not all(math.isfinite(x) for x in (mallows_cp, mallows_cp_std, overfit_risk, overfit_ratio)):
        raise _invalid("Mallows Cp or noise-overfitting risk overflowed float64", code=_OVERFLOW)

    # Validate optional Chinchilla AM-GM parameters
    if (actual_params is None) != (actual_tokens is None):
        raise _invalid("actual_params and actual_tokens must either both be provided or both None")

    act_n = None if actual_params is None else _positive_float(actual_params, "actual_params")
    act_d = None if actual_tokens is None else _positive_float(actual_tokens, "actual_tokens")

    c_flops: float | None
    if compute_flops is not None:
        c_flops = _positive_float(compute_flops, "compute_flops")
    elif act_n is not None and act_d is not None:
        log_c_inferred = math.log(6.0) + math.log(act_n) + math.log(act_d)
        if log_c_inferred > _LOG_MAX_F64:
            raise _invalid(
                "inferred compute 6 * actual_params * actual_tokens overflows float64",
                code=_OVERFLOW,
            )
        if log_c_inferred < -745.0:
            raise _invalid(
                "inferred compute 6 * actual_params * actual_tokens underflows float64",
                code=_OVERFLOW,
            )
        try:
            c_flops = math.exp(log_c_inferred) + 0.0
        except OverflowError as exc:
            raise _invalid(
                "inferred compute 6 * actual_params * actual_tokens overflows float64",
                code=_OVERFLOW,
            ) from exc
        if not (math.isfinite(c_flops) and c_flops > 0.0):
            raise _invalid(
                "inferred compute 6 * actual_params * actual_tokens exceeds float64 range",
                code=_OVERFLOW,
            )
    else:
        c_flops = None

    opt_n: float | None = None
    opt_d: float | None = None
    opt_ratio: float | None = None
    opt_loss: float | None = None
    act_loss: float | None = None
    excess_loss: float | None = None
    ineff_mult: float | None = None

    if c_flops is not None:
        a_c = _positive_float(chinchilla_a, "chinchilla_a")
        b_c = _positive_float(chinchilla_b, "chinchilla_b")
        al_c = _positive_float(chinchilla_alpha, "chinchilla_alpha")
        be_c = _positive_float(chinchilla_beta, "chinchilla_beta")
        e_c = _nonneg_float(irreducible_loss, "irreducible_loss")

        log_a = math.log(a_c)
        log_b = math.log(b_c)
        log_c = math.log(c_flops)

        log_n_star, log_d_star, log_u_star, log_v_star = _chinchilla_am_gm_optimum(
            log_c, log_a=log_a, log_b=log_b, alpha=al_c, beta=be_c
        )
        log_ratio_dn = log_d_star - log_n_star
        log_excess_opt = _logaddexp(log_u_star, log_v_star)

        if any(
            math.isnan(v) or v > _LOG_MAX_F64
            for v in (log_n_star, log_d_star, log_ratio_dn, log_excess_opt)
        ):
            raise _invalid("Chinchilla AM-GM optimal allocation overflows float64", code=_OVERFLOW)

        try:
            opt_n = (0.0 if log_n_star < -745.0 else math.exp(log_n_star)) + 0.0
            opt_d = (0.0 if log_d_star < -745.0 else math.exp(log_d_star)) + 0.0
            opt_ratio = (0.0 if log_ratio_dn < -745.0 else math.exp(log_ratio_dn)) + 0.0
            opt_excess = 0.0 if log_excess_opt < -745.0 else math.exp(log_excess_opt)
        except OverflowError as exc:
            raise _invalid(
                "Chinchilla AM-GM optimal allocation overflows float64", code=_OVERFLOW
            ) from exc
        opt_loss = (e_c + opt_excess) + 0.0
        if not all(math.isfinite(x) for x in (opt_n, opt_d, opt_ratio, opt_loss)):
            raise _invalid("Chinchilla AM-GM optimal loss overflows float64", code=_OVERFLOW)

        if act_n is not None and act_d is not None:
            log_u_act = log_a - al_c * math.log(act_n)
            log_v_act = log_b - be_c * math.log(act_d)
            log_excess_act = _logaddexp(log_u_act, log_v_act)
            if math.isnan(log_excess_act) or log_excess_act > _LOG_MAX_F64:
                raise _invalid("actual_predicted_loss overflows float64", code=_OVERFLOW)
            try:
                act_excess = 0.0 if log_excess_act < -745.0 else math.exp(log_excess_act)
            except OverflowError as exc:
                raise _invalid("actual_predicted_loss overflows float64", code=_OVERFLOW) from exc
            act_loss = (e_c + act_excess) + 0.0
            if not math.isfinite(act_loss):
                raise _invalid("actual_predicted_loss overflows float64", code=_OVERFLOW)

            log_c_act = math.log(6.0) + math.log(act_n) + math.log(act_d)
            if abs(log_c_act - log_c) <= 1e-9:
                excess_loss = max(0.0, act_loss - opt_loss) + 0.0
            else:
                excess_loss = (act_loss - opt_loss) + 0.0

            # Exact allocation inefficiency multiplier at the actual compute C_act = 6 * N_a * D_a:
            # C_act / C_opt(L_act) = (Delta_L_act / Delta_L*(C_act))^(1 / gamma) >= 1.0
            log_n_fa, _, log_u_fa, log_v_fa = _chinchilla_am_gm_optimum(
                log_c_act, log_a=log_a, log_b=log_b, alpha=al_c, beta=be_c
            )
            log_excess_fa = _logaddexp(log_u_fa, log_v_fa)
            if math.isnan(log_excess_fa):
                raise _invalid(
                    "Chinchilla AM-GM frontier excess loss overflowed float64", code=_OVERFLOW
                )
            lo_ab, hi_ab = (al_c, be_c) if al_c <= be_c else (be_c, al_c)
            gamma = lo_ab / (1.0 + lo_ab / hi_ab)
            if not (math.isfinite(gamma) and gamma > 0.0):
                raise _invalid(
                    "Chinchilla effective scaling exponent underflowed or overflowed float64",
                    code=_OVERFLOW,
                )
            if math.isfinite(log_excess_act) and math.isfinite(log_excess_fa):
                log_mult = max(0.0, (log_excess_act - log_excess_fa) / gamma)
                if math.isfinite(log_mult) and log_mult <= _LOG_MAX_F64:
                    try:
                        ineff_mult = max(1.0, math.exp(log_mult)) + 0.0
                    except OverflowError:
                        ineff_mult = None
                else:
                    ineff_mult = None
            elif (
                log_excess_act == -math.inf
                and log_excess_fa == -math.inf
                and math.isfinite(log_n_fa)
                and abs(math.log(act_n) - log_n_fa) <= 1e-12
            ):
                ineff_mult = 1.0
            else:
                ineff_mult = None

    payload: dict[str, Any] = {
        "actual_params": act_n,
        "actual_predicted_loss": act_loss,
        "actual_tokens": act_d,
        "compute_flops": c_flops,
        "compute_inefficiency_multiplier": ineff_mult,
        "effective_df": eff_df,
        "effective_df_sq": eff_df_sq,
        "excess_loss_over_frontier": excess_loss,
        "mallows_cp": mallows_cp,
        "mallows_cp_standardized": mallows_cp_std,
        "n_features": p,
        "n_samples": n,
        "noise_overfitting_variance_risk": overfit_risk,
        "noise_variance": sigma2,
        "optimal_min_loss": opt_loss,
        "optimal_params": opt_n,
        "optimal_tokens": opt_d,
        "optimal_tokens_per_param": opt_ratio,
        "overfitting_alarm": overfit_alarm,
        "overfitting_ratio": overfit_ratio,
        "rank_cap": rank_cap,
        "rank_cap_satisfied": rank_cap_ok,
        "ridge_lam": lam,
        "rss": rss_v,
        "version": _MALLOWS_VERSION,
    }
    digest = canonical_digest(payload)

    return ThreeAxisMallowsReport(
        n_samples=n,
        n_features=p,
        ridge_lam=lam,
        rss=rss_v,
        noise_variance=sigma2,
        effective_df=eff_df,
        effective_df_sq=eff_df_sq,
        rank_cap=rank_cap,
        rank_cap_satisfied=rank_cap_ok,
        mallows_cp=mallows_cp,
        mallows_cp_standardized=mallows_cp_std,
        noise_overfitting_variance_risk=overfit_risk,
        overfitting_ratio=overfit_ratio,
        overfitting_alarm=overfit_alarm,
        compute_flops=c_flops,
        optimal_params=opt_n,
        optimal_tokens=opt_d,
        optimal_tokens_per_param=opt_ratio,
        optimal_min_loss=opt_loss,
        actual_params=act_n,
        actual_tokens=act_d,
        actual_predicted_loss=act_loss,
        excess_loss_over_frontier=excess_loss,
        compute_inefficiency_multiplier=ineff_mult,
        digest=digest,
    )
