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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest, canonical_dumps
from arah.cap.scaling import BottleneckKind, ScalingReport
from arah.errors import CapacityError, FeedbackError

__all__ = [
    "NoiseKind",
    "NoiseRegime",
    "NoiseRobustnessComparison",
    "NoiseScalingFit",
    "NoiseScalingPoint",
    "ThreeAxisAction",
    "ThreeAxisBottleneck",
    "ThreeAxisDiagnosis",
    "compare_architecture_noise_robustness",
    "diagnose_three_axis_bottleneck",
    "fit_noise_scaling_law",
    "probe_noise_scaling",
]

NoiseKind = Literal["gaussian", "multiplicative", "feature_dropout"]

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
