"""Controlled capacity-vs-data scaling, saturation-discounted DoF freezing, and power-law fits.

Separates width scaling (fixed ``n_samples``, varying ``param_count``) from data scaling
(fixed ``param_count``, varying ``n_samples``), integrates saturation-discounted effective
sample size with :class:`arah.meter.DoFLedger`, and fits log-log power laws with explicit
unreliability warnings when ``R^2 < 0.7``.

Off-POSIX safe: pure Python stdlib + NumPy at import time (zero eager imports of
``arah.store``, ``arah.meter``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CapacityError

if TYPE_CHECKING:
    from arah.meter import DoFLedger

__all__ = [
    "BottleneckKind",
    "PowerLawFit",
    "ScalingPoint",
    "ScalingReport",
    "analyze_scaling",
    "power_law_extrapolation",
]

BottleneckKind = Literal[
    "capacity",
    "data_or_memory",
    "both",
    "saturated",
    "insufficient_points",
]

_INVALID = "cap.invalid"
_POWER_LAW_R2_RELIABLE = 0.7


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


def _nonneg_dof(value: object, name: str) -> int | float:
    if isinstance(value, bool | np.bool_):
        raise _invalid(f"{name} must be a nonnegative int or finite float, got bool")
    if isinstance(value, int | np.integer):
        n = int(value)
        if n < 0:
            raise _invalid(f"{name} must be >= 0, got {n}")
        try:
            f = float(n)
        except OverflowError as exc:
            raise _invalid(f"{name} overflows float64, got {n!r}") from exc
        if not math.isfinite(f):
            raise _invalid(f"{name} overflows float64, got {n!r}")
        return n
    if isinstance(value, float | np.floating):
        x = float(value)
        if not math.isfinite(x) or x < 0.0:
            raise _invalid(f"{name} must be a finite float >= 0, got {x!r}")
        return x + 0.0
    raise _invalid(f"{name} must be a nonnegative int or finite float, got {type(value).__name__}")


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


def _positive_float_sequence(values: object, name: str) -> list[float]:
    if isinstance(values, str | bytes | bytearray) or not isinstance(values, Sequence | np.ndarray):
        raise _invalid(f"{name} must be a 1-D sequence of positive finite numbers")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise _invalid(f"{name} must be a 1-D sequence, got {values.ndim}-D ndarray")
        if values.dtype == np.bool_:
            raise _invalid(f"{name} must not contain bool values")
        if values.dtype.kind == "c":
            raise _invalid(f"{name} must not contain complex values")
    out: list[float] = []
    for idx, item in enumerate(values):
        out.append(_positive_float(item, f"{name}[{idx}]"))
    if not out:
        raise _invalid(f"{name} must be non-empty")
    return out


# --- public dataclasses ------------------------------------------------------------------


@dataclass(frozen=True)
class ScalingPoint:
    """One controlled observation in a capacity-vs-data scaling study."""

    label: str
    param_count: int
    n_samples: int
    n_eff: float
    train_metric: float
    val_metric: float
    loo_metric: float | None = None
    dof_count: int | float = 0

    def __post_init__(self) -> None:
        lbl = _nonempty_str(self.label, "ScalingPoint.label")
        params = _pos_int(self.param_count, "ScalingPoint.param_count")
        nsamp = _pos_int(self.n_samples, "ScalingPoint.n_samples")
        neff = _positive_float(self.n_eff, "ScalingPoint.n_eff")
        tr = _finite_float(self.train_metric, "ScalingPoint.train_metric")
        vl = _finite_float(self.val_metric, "ScalingPoint.val_metric")
        loo = (
            None
            if self.loo_metric is None
            else _finite_float(self.loo_metric, "ScalingPoint.loo_metric")
        )
        dof = _nonneg_dof(self.dof_count, "ScalingPoint.dof_count")

        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "param_count", params)
        object.__setattr__(self, "n_samples", nsamp)
        object.__setattr__(self, "n_eff", neff)
        object.__setattr__(self, "train_metric", tr)
        object.__setattr__(self, "val_metric", vl)
        object.__setattr__(self, "loo_metric", loo)
        object.__setattr__(self, "dof_count", dof)

    def to_json(self) -> dict[str, Any]:
        return {
            "dof_count": self.dof_count,
            "label": self.label,
            "loo_metric": self.loo_metric,
            "n_eff": self.n_eff,
            "n_samples": self.n_samples,
            "param_count": self.param_count,
            "train_metric": self.train_metric,
            "val_metric": self.val_metric,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class ScalingReport:
    """Controlled capacity-vs-data scaling report with DoF-freezing decision."""

    points: tuple[ScalingPoint, ...]
    width_elasticity: float | None
    data_elasticity: float | None
    widening_helps: bool | None
    more_data_helps: bool | None
    bottleneck: BottleneckKind
    freeze_undetermined_constants: bool
    dof_vs_neff_ratio: float

    def __post_init__(self) -> None:
        if isinstance(self.points, str | bytes) or not isinstance(self.points, Sequence):
            raise _invalid("ScalingReport.points must be a non-empty sequence of ScalingPoint")
        pts = tuple(self.points)
        if not pts or not all(isinstance(p, ScalingPoint) for p in pts):
            raise _invalid("ScalingReport.points must be a non-empty sequence of ScalingPoint")
        seen_labels: set[str] = set()
        for pt in pts:
            if pt.label in seen_labels:
                raise _invalid(f"duplicate ScalingPoint.label {pt.label!r}")
            seen_labels.add(pt.label)
        w_el = (
            None
            if self.width_elasticity is None
            else _finite_float(self.width_elasticity, "width_elasticity")
        )
        d_el = (
            None
            if self.data_elasticity is None
            else _finite_float(self.data_elasticity, "data_elasticity")
        )
        if self.widening_helps is not None and not isinstance(self.widening_helps, bool):
            raise _invalid("widening_helps must be a bool or None")
        if self.more_data_helps is not None and not isinstance(self.more_data_helps, bool):
            raise _invalid("more_data_helps must be a bool or None")
        if self.bottleneck not in (
            "capacity",
            "data_or_memory",
            "both",
            "saturated",
            "insufficient_points",
        ):
            raise _invalid(f"invalid bottleneck {self.bottleneck!r}")
        if not isinstance(self.freeze_undetermined_constants, bool):
            raise _invalid("freeze_undetermined_constants must be a bool")
        if isinstance(self.dof_vs_neff_ratio, bool | np.bool_) or not isinstance(
            self.dof_vs_neff_ratio, int | float | np.integer | np.floating
        ):
            raise _invalid("dof_vs_neff_ratio must be a nonnegative real number or +inf")
        try:
            ratio = float(self.dof_vs_neff_ratio)
        except OverflowError as exc:
            raise _invalid(
                f"dof_vs_neff_ratio overflows float64, got {self.dof_vs_neff_ratio!r}"
            ) from exc
        if math.isnan(ratio) or ratio < 0.0:
            raise _invalid(f"dof_vs_neff_ratio must be >= 0 (no NaN), got {ratio!r}")
        ratio = ratio + 0.0

        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "width_elasticity", w_el)
        object.__setattr__(self, "data_elasticity", d_el)
        object.__setattr__(self, "dof_vs_neff_ratio", ratio)

    def to_json(self) -> dict[str, Any]:
        return {
            "bottleneck": self.bottleneck,
            "data_elasticity": self.data_elasticity,
            "dof_vs_neff_ratio": self.dof_vs_neff_ratio,
            "freeze_undetermined_constants": self.freeze_undetermined_constants,
            "more_data_helps": self.more_data_helps,
            "points": [p.to_json() for p in self.points],
            "widening_helps": self.widening_helps,
            "width_elasticity": self.width_elasticity,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class PowerLawFit:
    """Log-log power-law fit ``L(x) ~ scale_c * x ** (-alpha)``."""

    scale_c: float
    alpha: float
    r2: float
    n_points: int
    reliable: bool
    warning: str | None

    def __post_init__(self) -> None:
        c = _positive_float(self.scale_c, "PowerLawFit.scale_c")
        a = _finite_float(self.alpha, "PowerLawFit.alpha")
        r2 = _unit_float(self.r2, "PowerLawFit.r2")
        n = _pos_int(self.n_points, "PowerLawFit.n_points")
        if n < 3:
            raise _invalid(f"PowerLawFit.n_points must be >= 3, got {n}")
        if not isinstance(self.reliable, bool):
            raise _invalid("PowerLawFit.reliable must be a bool")
        if self.warning is not None:
            _utf8_str(self.warning, "PowerLawFit.warning")

        object.__setattr__(self, "scale_c", c)
        object.__setattr__(self, "alpha", a)
        object.__setattr__(self, "r2", r2)
        object.__setattr__(self, "n_points", n)

    def predict(self, size: float) -> float:
        """Evaluate ``scale_c * size ** (-alpha)`` in log-space with overflow protection."""
        x = _positive_float(size, "size")
        log_pred = math.log(self.scale_c) - self.alpha * math.log(x)
        if not math.isfinite(log_pred) or log_pred > 709.0:
            raise _invalid(
                f"power-law prediction overflows float64 at size={x!r}",
            )
        return math.exp(log_pred) + 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "n_points": self.n_points,
            "r2": self.r2,
            "reliable": self.reliable,
            "scale_c": self.scale_c,
            "warning": self.warning,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


# --- analysis functions ------------------------------------------------------------------


def _within_group_log2_slope(
    groups: dict[int, list[tuple[int, float]]],
) -> float | None:
    """Pooled within-group OLS slope of oriented validation score against ``log2(x)``."""
    valid_groups: list[tuple[list[float], list[float]]] = []
    max_abs_y = 0.0
    for pairs in groups.values():
        xs = [math.log2(x) for x, _ in pairs]
        if len(set(xs)) < 2:
            continue
        ys = [y for _, y in pairs]
        valid_groups.append((xs, ys))
        for y in ys:
            ay = abs(y)
            if ay > max_abs_y:
                max_abs_y = ay

    if not valid_groups:
        return None
    if max_abs_y == 0.0:
        return 0.0

    _, exp = math.frexp(max_abs_y)
    y_scale = math.ldexp(1.0, max(-1022, min(1023, exp - 1)))

    num_scaled: list[float] = []
    den_terms: list[float] = []
    for xs, ys in valid_groups:
        ys_scaled = [y / y_scale for y in ys]
        k = float(len(xs))
        mx = math.fsum(xs) / k
        my = math.fsum(ys_scaled) / k
        for x, y_s in zip(xs, ys_scaled, strict=True):
            dx = x - mx
            dy = y_s - my
            num_scaled.append(dx * dy)
            den_terms.append(dx * dx)

    den = math.fsum(den_terms)
    if den <= 0.0:
        return None
    slope = (math.fsum(num_scaled) / den) * y_scale
    if not math.isfinite(slope):
        raise _invalid("computed scaling elasticity overflowed float64")
    return slope + 0.0


def analyze_scaling(
    points: Sequence[ScalingPoint],
    *,
    higher_is_better: bool = True,
    dof_ledger: DoFLedger | None = None,
    saturated_fraction: float = 0.0,
) -> ScalingReport:
    """Analyze controlled capacity-vs-data scaling and saturation-discounted DoF balance.

    Width elasticity is estimated strictly within fixed-``n_samples`` slices; data elasticity
    is estimated strictly within fixed-``param_count`` slices. Confounded diagonal sweeps
    produce ``bottleneck="insufficient_points"`` rather than attributing gain ambiguously.
    """
    if isinstance(points, str | bytes | bytearray) or not isinstance(points, Sequence):
        raise _invalid("points must be a non-empty sequence of ScalingPoint")
    pts = list(points)
    if not pts:
        raise _invalid("points must be non-empty")
    seen_labels: set[str] = set()
    for idx, pt in enumerate(pts):
        if not isinstance(pt, ScalingPoint):
            raise _invalid(
                f"points[{idx}] must be a ScalingPoint, got {type(pt).__name__}",
            )
        if pt.label in seen_labels:
            raise _invalid(f"duplicate ScalingPoint.label {pt.label!r}")
        seen_labels.add(pt.label)
    if not isinstance(higher_is_better, bool):
        raise _invalid(
            f"higher_is_better must be a bool, got {type(higher_is_better).__name__}",
        )
    sat = _unit_float(saturated_fraction, "saturated_fraction")

    ledger_dof_exact = Fraction(0)
    if dof_ledger is not None:
        from arah.meter import DoFLedger as _DoFLedger

        if not isinstance(dof_ledger, _DoFLedger):
            raise _invalid(
                f"dof_ledger must be a DoFLedger or None, got {type(dof_ledger).__name__}",
            )
        doc = dof_ledger.to_json()
        ledger_dof_exact = Fraction(len(doc["author_choices"])) + sum(
            (Fraction(f["df"]) for f in doc["fitted"]),
            Fraction(0),
        )

    sign = 1.0 if higher_is_better else -1.0
    by_n: dict[int, list[tuple[int, float]]] = defaultdict(list)
    by_p: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for pt in pts:
        score = (sign * pt.val_metric) + 0.0
        by_n[pt.n_samples].append((pt.param_count, score))
        by_p[pt.param_count].append((pt.n_samples, score))

    width_el = _within_group_log2_slope(by_n)
    data_el = _within_group_log2_slope(by_p)

    metric_scale = max(1.0, max(abs(pt.val_metric) for pt in pts))
    tol = 1e-12 * metric_scale

    widening_helps = None if width_el is None else (width_el > tol)
    more_data_helps = None if data_el is None else (data_el > tol)

    bottleneck: BottleneckKind
    if widening_helps is True and more_data_helps is True:
        bottleneck = "both"
    elif widening_helps is True and more_data_helps in (False, None):
        bottleneck = "capacity"
    elif more_data_helps is True and widening_helps in (False, None):
        bottleneck = "data_or_memory"
    elif widening_helps is False and more_data_helps is False:
        bottleneck = "saturated"
    else:
        bottleneck = "insufficient_points"

    # Saturation-discounted effective sample size at the best-evidenced operating point
    max_n_eff = max(pt.n_eff for pt in pts)
    n_eff_adj = (max_n_eff * (1.0 - sat)) + 0.0
    n_eff_adj_exact = Fraction(n_eff_adj)

    max_point_dof_exact = max(Fraction(pt.dof_count) for pt in pts)
    effective_dof_exact = max(max_point_dof_exact, ledger_dof_exact)

    ledger_underdetermined = (
        dof_ledger is not None and dof_ledger.verdict(n_eff_adj) == "underdetermined"
    )
    point_underdetermined = max_point_dof_exact > 0 and max_point_dof_exact >= n_eff_adj_exact
    freeze = bool(ledger_underdetermined or point_underdetermined)

    if n_eff_adj == 0.0:
        dof_ratio = math.inf if effective_dof_exact > 0 else 0.0
    else:
        try:
            ratio = float(effective_dof_exact / n_eff_adj_exact)
        except OverflowError:
            ratio = math.inf
        dof_ratio = (ratio + 0.0) if math.isfinite(ratio) else math.inf

    return ScalingReport(
        points=tuple(pts),
        width_elasticity=width_el,
        data_elasticity=data_el,
        widening_helps=widening_helps,
        more_data_helps=more_data_helps,
        bottleneck=bottleneck,
        freeze_undetermined_constants=freeze,
        dof_vs_neff_ratio=dof_ratio,
    )


def power_law_extrapolation(
    sizes: Sequence[float],
    losses: Sequence[float],
) -> PowerLawFit:
    """Fit log-log power law ``L(x) ~ c * x^{-alpha}`` in float64 with strict validation.

    Requires ``len(sizes) == len(losses) >= 3``, strictly positive finite values, and at
    least two distinct ``sizes``. Emits an explicit warning whenever ``R^2 < 0.7``.
    """
    xs = _positive_float_sequence(sizes, "sizes")
    ys = _positive_float_sequence(losses, "losses")
    if len(xs) != len(ys):
        raise _invalid(f"sizes length ({len(xs)}) must equal losses length ({len(ys)})")
    n = len(xs)
    if n < 3:
        raise _invalid(f"power_law_extrapolation requires at least 3 points, got {n}")

    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = math.fsum(lx) / float(n)
    my = math.fsum(ly) / float(n)
    dx = [u - mx for u in lx]
    dy = [v - my for v in ly]

    sxx = math.fsum(u * u for u in dx)
    if sxx <= 0.0:
        raise _invalid("sizes must contain at least two distinct positive values")
    sxy = math.fsum(u * v for u, v in zip(dx, dy, strict=True))
    slope = sxy / sxx
    alpha = (-slope) + 0.0
    intercept = my - slope * mx
    if not math.isfinite(intercept) or intercept > 709.0:
        raise _invalid("fitted power-law scale constant overflows float64")
    scale_c = math.exp(intercept) + 0.0
    if not (math.isfinite(scale_c) and scale_c > 0.0):
        raise _invalid("fitted power-law scale constant underflowed or overflowed float64")

    ss_tot = math.fsum(v * v for v in dy)
    ss_res = math.fsum((v - slope * u) ** 2 for u, v in zip(dx, dy, strict=True))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) + 0.0

    reliable = r2 >= _POWER_LAW_R2_RELIABLE
    warning = (
        None
        if reliable
        else f"unreliable power-law extrapolation: log-log R^2={r2:.4f} < {_POWER_LAW_R2_RELIABLE}"
    )

    return PowerLawFit(
        scale_c=scale_c,
        alpha=alpha,
        r2=r2,
        n_points=n,
        reliable=reliable,
        warning=warning,
    )
