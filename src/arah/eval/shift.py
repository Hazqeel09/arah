"""Distribution-shift diagnostics, conformal ESS barriers, split leakage, ranking envelopes,
and Goodhart / surrogate-paradox guards.

Every bound in this module implements exact finite-sample inequalities covering:
- Weighted conformal prediction and Kish-ESS triviality barriers
- Total-variation, Wasserstein-1, and Ben-David risk-shift envelopes
- Random-split cluster-collision leakage and intra-cluster effective sample size
- Ranking metric (ROC-AUC / top-k) shift envelopes
- Pearson chi-squared / KL Goodhart gap bounds
- 3x3 correlation-cone surrogate-paradox and Manski partial-identification bounds

Off-POSIX safe: uses only Python stdlib + NumPy (no ``arah.store`` or ``fcntl`` imports).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from arah.errors import EvalError, ShiftError

__all__ = [
    "ApplicabilityEnvelope",
    "ClusterLeakageResult",
    "CovariateShift",
    "GoodhartBound",
    "KishESSResult",
    "LOOLeverageResult",
    "ManskiBounds",
    "RankingEnvelope",
    "ShiftReport",
    "SimpsonCheckResult",
    "SurrogateParadoxResult",
    "WCPMisspecFloor",
    "WCPResult",
    "active_anchoring_chi2_cap",
    "ben_david_bound",
    "check_shift",
    "clipped_iw_tradeoff",
    "cluster_leakage_diagnostic",
    "consensus_echo_chamber_floor",
    "goodhart_chi2_bound",
    "kish_cluster_neff",
    "kish_ess",
    "linear_smoother_null_r2",
    "loo_leverage_residuals",
    "manski_ate_bounds",
    "mcshane_whitney_envelope",
    "multi_target_bayes_conflict",
    "ranking_envelopes",
    "simpson_reversal_check",
    "surrogate_paradox_check",
    "tv_risk_shift_envelope",
    "wasserstein1_plan_bound",
    "wcp_weight_misspec_floor",
    "weighted_conformal_quantile",
    "y_randomization_null_r2",
]


# --- strict validation helpers -----------------------------------------------------------


def _check_finite_float(
    value: object,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise exc_cls(f"{what} must be a finite real number, got {value!r}", code=code)
    try:
        out = float(value)
    except OverflowError as exc:
        raise exc_cls(f"{what} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise exc_cls(f"{what} must be finite, got {value!r}", code=code)
    return out


_MAX_SHIFT_BINS = 1_000_000


def _check_pos_int(
    value: object,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise exc_cls(f"{what} must be a positive int, got {value!r}", code=code)
    out = int(value)
    if out < 1:
        raise exc_cls(f"{what} must be >= 1, got {value!r}", code=code)
    return out


def _int_to_finite_float(
    value: int,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise exc_cls(f"{what} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise exc_cls(f"{what} overflows float64, got {value!r}", code=code)
    return out


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_numeric_array(
    values: object,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> NDArray[np.float64]:
    if isinstance(values, str | bytes):
        raise exc_cls(
            f"{what} must be a numeric array/sequence, got {type(values).__name__}", code=code
        )
    if _contains_bool(values):
        raise exc_cls(f"{what} must not contain bool values", code=code)
    try:
        arr = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise exc_cls(
            f"{what} could not be converted to a numeric array: {exc}", code=code
        ) from exc
    if arr.dtype.kind not in {"i", "u", "f"}:
        raise exc_cls(
            f"{what} must contain finite real numeric values, got dtype {arr.dtype}", code=code
        )
    try:
        out = arr.astype(np.float64, copy=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise exc_cls(f"{what} could not be converted to float64: {exc}", code=code) from exc
    if not np.all(np.isfinite(out)):
        raise exc_cls(f"{what} must contain only finite values (no NaN/Inf)", code=code)
    return out


def _check_1d_float_array(
    values: ArrayLike,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> NDArray[np.float64]:
    out = _to_numeric_array(values, what, exc_cls=exc_cls, code=code)
    if out.ndim != 1 or out.size == 0:
        raise exc_cls(f"{what} must be a non-empty 1D array, got shape {out.shape}", code=code)
    return out


def _check_normalized_weights(
    weights: ArrayLike,
    what: str,
    *,
    exc_cls: type[EvalError] = ShiftError,
    code: str = "eval.shift_invalid",
) -> NDArray[np.float64]:
    arr = _check_1d_float_array(weights, what, exc_cls=exc_cls, code=code)
    if np.any(arr < 0.0):
        raise exc_cls(f"{what} must be nonnegative", code=code)
    max_val = float(np.max(arr))
    if max_val <= 0.0:
        raise exc_cls(f"{what} must have strictly positive sum", code=code)
    scaled = arr / max_val
    total_scaled = math.fsum(scaled.tolist())
    return scaled / total_scaled


def _tv_and_overlap_from_pmfs(
    p: NDArray[np.float64], q: NDArray[np.float64]
) -> tuple[float, float]:
    tv = 0.5 * math.fsum(np.abs(p - q).tolist())
    overlap = math.fsum(np.minimum(p, q).tolist())
    return float(min(1.0, max(0.0, tv))), float(min(1.0, max(0.0, overlap)))


def _wasserstein1_1d_exact(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Exact 1D empirical Wasserstein-1 distance ``integral |F_P(t) - F_Q(t)| dt``."""
    xs = np.sort(x)
    ys = np.sort(y)
    all_vals = np.sort(np.concatenate([xs, ys]))
    with np.errstate(over="ignore"):
        deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    left = all_vals[:-1]
    cdf_x = np.searchsorted(xs, left, side="right") / float(xs.size)
    cdf_y = np.searchsorted(ys, left, side="right") / float(ys.size)
    diff_cdf = np.abs(cdf_x - cdf_y)
    return float(
        math.fsum(
            0.0 if d_cdf == 0.0 else d_cdf * delta
            for d_cdf, delta in zip(diff_cdf.tolist(), deltas.tolist(), strict=True)
        )
    )


# --- 1. Multi-Covariate Shift & Disjoint-Support Diagnosis -------------------------------


@dataclass(frozen=True)
class CovariateShift:
    """Per-covariate shift diagnostics (TV, support overlap, disjointness, and W1)."""

    name: str
    kind: Literal["numeric", "categorical"]
    tv: float
    support_overlap: float
    disjoint_support: bool
    wasserstein1: float | None = None
    lipschitz_constant: float | None = None
    lipschitz_risk_shift: float | None = None


@dataclass(frozen=True)
class ShiftReport:
    """Multi-covariate distribution-shift report with first-class vacuity findings."""

    covariates: Mapping[str, CovariateShift]
    max_tv: float
    tv_envelope_vacuous: bool
    disjoint_covariates: tuple[str, ...]
    findings: tuple[str, ...]


def _classify_covariate(
    values: Sequence[float | str], name: str
) -> tuple[Literal["numeric", "categorical"], NDArray[np.float64] | tuple[str, ...]]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise ShiftError(
            f"covariate {name!r} must be a non-empty sequence", code="eval.shift_covariates"
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ShiftError(
            f"covariate {name!r} must be a 1D array, got shape {values.shape}",
            code="eval.shift_invalid",
        )
    seq = list(values)
    if not seq:
        raise ShiftError(f"covariate {name!r} must be non-empty", code="eval.shift_covariates")
    if all(isinstance(v, str) for v in seq):
        return "categorical", tuple(str(v) for v in seq)
    if any(isinstance(v, str) for v in seq):
        raise ShiftError(
            f"covariate {name!r} mixes string and numeric values", code="eval.shift_type"
        )
    arr = _check_1d_float_array(seq, f"covariate {name!r}", code="eval.shift_invalid")
    return "numeric", arr


def check_shift(
    source_covariates: Mapping[str, Sequence[float | str]],
    target_covariates: Mapping[str, Sequence[float | str]],
    *,
    lipschitz_bounds: Mapping[str, float] | None = None,
    n_bins: int = 10,
) -> ShiftReport:
    """Audit multi-covariate distribution shift, disjoint supports, and W1 risk bounds."""
    if not isinstance(source_covariates, Mapping) or not isinstance(target_covariates, Mapping):
        raise ShiftError(
            "source_covariates and target_covariates must be mappings",
            code="eval.shift_covariates",
        )
    if not source_covariates:
        raise ShiftError(
            "source_covariates and target_covariates must be non-empty",
            code="eval.shift_covariates",
        )
    for k in source_covariates:
        if not isinstance(k, str) or not k:
            raise ShiftError(
                f"source_covariates keys must be non-empty str, got {k!r}",
                code="eval.shift_covariates",
            )
    for k in target_covariates:
        if not isinstance(k, str) or not k:
            raise ShiftError(
                f"target_covariates keys must be non-empty str, got {k!r}",
                code="eval.shift_covariates",
            )
    if set(source_covariates) != set(target_covariates):
        raise ShiftError(
            "source_covariates and target_covariates must have identical keys",
            code="eval.shift_covariates",
        )
    bins = _check_pos_int(n_bins, "n_bins")
    if bins > _MAX_SHIFT_BINS:
        raise ShiftError(
            f"n_bins must be <= {_MAX_SHIFT_BINS}, got {bins!r}",
            code="eval.shift_invalid",
        )

    checked_lip: dict[str, float] = {}
    if lipschitz_bounds is not None:
        if not isinstance(lipschitz_bounds, Mapping):
            raise ShiftError("lipschitz_bounds must be a mapping", code="eval.shift_invalid")
        for k, v in lipschitz_bounds.items():
            if k not in source_covariates:
                raise ShiftError(
                    f"lipschitz_bounds key {k!r} is not a declared covariate",
                    code="eval.shift_invalid",
                )
            lv = _check_finite_float(v, f"lipschitz_bounds[{k!r}]")
            if lv < 0.0:
                raise ShiftError(
                    f"lipschitz_bounds[{k!r}] must be >= 0, got {lv!r}", code="eval.shift_invalid"
                )
            checked_lip[k] = lv

    results: dict[str, CovariateShift] = {}
    disjoint_names: list[str] = []
    findings: list[str] = []

    for name in sorted(source_covariates):
        src_kind, src_val = _classify_covariate(source_covariates[name], f"source[{name!r}]")
        tgt_kind, tgt_val = _classify_covariate(target_covariates[name], f"target[{name!r}]")
        if src_kind != tgt_kind:
            raise ShiftError(
                f"covariate {name!r} has kind {src_kind!r} in source and {tgt_kind!r} in target",
                code="eval.shift_type",
            )

        if src_kind == "categorical":
            if name in checked_lip:
                raise ShiftError(
                    f"lipschitz_bounds supplied for categorical covariate {name!r}; "
                    "supply an explicit cost matrix via wasserstein1_plan_bound instead",
                    code="eval.shift_invalid",
                )
            assert isinstance(src_val, tuple)
            assert isinstance(tgt_val, tuple)
            vocab = sorted(set(src_val) | set(tgt_val))
            idx_map = {cat: i for i, cat in enumerate(vocab)}
            p = np.zeros(len(vocab), dtype=np.float64)
            q = np.zeros(len(vocab), dtype=np.float64)
            for cat in src_val:
                p[idx_map[cat]] += 1.0
            for cat in tgt_val:
                q[idx_map[cat]] += 1.0
            p /= float(len(src_val))
            q /= float(len(tgt_val))
            tv, overlap = _tv_and_overlap_from_pmfs(p, q)
            disjoint = overlap == 0.0
            cov_res = CovariateShift(
                name=name,
                kind="categorical",
                tv=tv,
                support_overlap=overlap,
                disjoint_support=disjoint,
            )
        else:
            assert isinstance(src_val, np.ndarray)
            assert isinstance(tgt_val, np.ndarray)
            w1 = _wasserstein1_1d_exact(src_val, tgt_val)
            if float(np.max(src_val)) < float(np.min(tgt_val)) or float(np.max(tgt_val)) < float(
                np.min(src_val)
            ):
                tv, overlap, disjoint = 1.0, 0.0, True
            else:
                pooled = np.concatenate([src_val, tgt_val])
                with np.errstate(over="ignore"):
                    edges = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, bins + 1)))
                if edges.size < 2:
                    tv, overlap, disjoint = 0.0, 1.0, False
                else:
                    h_src, _ = np.histogram(src_val, bins=edges)
                    h_tgt, _ = np.histogram(tgt_val, bins=edges)
                    p = h_src.astype(np.float64) / float(src_val.size)
                    q = h_tgt.astype(np.float64) / float(tgt_val.size)
                    tv, overlap = _tv_and_overlap_from_pmfs(p, q)
                    disjoint = overlap == 0.0

            lip_c = checked_lip.get(name)
            lip_shift = None if lip_c is None else (0.0 if lip_c == 0.0 else float(lip_c * w1))
            cov_res = CovariateShift(
                name=name,
                kind="numeric",
                tv=tv,
                support_overlap=overlap,
                disjoint_support=disjoint,
                wasserstein1=w1,
                lipschitz_constant=lip_c,
                lipschitz_risk_shift=lip_shift,
            )

        results[name] = cov_res
        if cov_res.disjoint_support:
            disjoint_names.append(name)
            if cov_res.lipschitz_risk_shift is not None:
                findings.append(
                    f"covariate {name!r} has disjoint support (TV=1.0, TV envelope vacuous); "
                    f"Wasserstein-1 Lipschitz risk-shift bound = {cov_res.lipschitz_risk_shift:.6g}"
                )
            else:
                findings.append(
                    f"covariate {name!r} has disjoint support (TV=1.0, TV envelope vacuous); "
                    "use Wasserstein-1 Lipschitz bounds or active target anchoring"
                )

    max_tv = max(c.tv for c in results.values())
    tv_vacuous = bool(disjoint_names)
    return ShiftReport(
        covariates=MappingProxyType(results),
        max_tv=max_tv,
        tv_envelope_vacuous=tv_vacuous,
        disjoint_covariates=tuple(disjoint_names),
        findings=tuple(findings),
    )


def wasserstein1_plan_bound(
    plan: ArrayLike,
    cost_matrix: ArrayLike,
    lipschitz: float,
    *,
    source_marginal: ArrayLike | None = None,
    target_marginal: ArrayLike | None = None,
    tol: float = 1e-9,
) -> float:
    """Verify a transport coupling ``pi`` and return exact ``L * sum_{i,j} pi_{i,j} d_{i,j}``.

    Computes the Lipschitz Wasserstein-1 risk-shift upper bound from an explicit coupling.
    """
    lip = _check_finite_float(lipschitz, "lipschitz")
    if lip < 0.0:
        raise ShiftError(f"lipschitz must be >= 0, got {lip!r}", code="eval.shift_invalid")
    t = _check_finite_float(tol, "tol")
    if t < 0.0:
        raise ShiftError(f"tol must be >= 0, got {t!r}", code="eval.shift_invalid")

    pi_f = _to_numeric_array(plan, "plan", code="eval.shift_plan")
    d_f = _to_numeric_array(cost_matrix, "cost_matrix", code="eval.shift_plan")
    if pi_f.ndim != 2 or d_f.ndim != 2 or pi_f.shape != d_f.shape or pi_f.size == 0:
        raise ShiftError(
            f"plan {pi_f.shape} and cost_matrix {d_f.shape} must be matching non-empty 2D arrays",
            code="eval.shift_plan",
        )
    if np.any(pi_f < 0.0):
        raise ShiftError("transport plan entries must be nonnegative", code="eval.shift_plan")
    if np.any(d_f < 0.0):
        raise ShiftError("cost_matrix entries must be nonnegative", code="eval.shift_plan")

    total = math.fsum(pi_f.ravel().tolist())
    if abs(total - 1.0) > t:
        raise ShiftError(
            f"transport plan mass must sum to 1.0 within {t:g}, got {total:.12g}",
            code="eval.shift_plan",
        )
    if source_marginal is not None:
        src = _check_1d_float_array(source_marginal, "source_marginal", code="eval.shift_plan")
        if src.shape != (pi_f.shape[0],):
            raise ShiftError("source_marginal length must match plan rows", code="eval.shift_plan")
        if float(np.max(np.abs(pi_f.sum(axis=1) - src))) > t:
            raise ShiftError(
                "transport plan row marginals do not match source_marginal",
                code="eval.shift_plan",
            )
    if target_marginal is not None:
        tgt = _check_1d_float_array(target_marginal, "target_marginal", code="eval.shift_plan")
        if tgt.shape != (pi_f.shape[1],):
            raise ShiftError("target_marginal length must match plan cols", code="eval.shift_plan")
        if float(np.max(np.abs(pi_f.sum(axis=0) - tgt))) > t:
            raise ShiftError(
                "transport plan column marginals do not match target_marginal",
                code="eval.shift_plan",
            )

    transport_cost = math.fsum((pi_f * d_f).ravel().tolist())
    return float(lip * transport_cost)


# --- 2. Weighted Conformal Prediction & Kish-ESS Triviality Barrier ----------------------


@dataclass(frozen=True)
class KishESSResult:
    """Exact Kish effective sample size and Pearson chi2 identity."""

    n: int
    n_eff: float
    chi2_from_unif: float
    max_weight: float
    peak_weight_lower: float
    peak_weight_upper: float


def kish_ess(weights: ArrayLike) -> KishESSResult:
    """Normalize nonnegative ``weights`` and compute exact Kish ESS and peak-weight sandwich."""
    p = _check_normalized_weights(weights, "weights")
    n = int(p.size)
    unif = 1.0 / float(n)
    diff = p - unif
    chi2 = max(0.0, float(n) * math.fsum((diff * diff).tolist()))
    # Exact Lean Theorem 20.5 identity: n_eff = n / (1 + chi2(p || u)).
    n_eff = min(float(n), max(1.0, float(n) / (1.0 + chi2)))
    max_w = float(np.max(p))
    peak_lo = min(max_w, 1.0 / n_eff)
    peak_hi = max(max_w, 1.0 / math.sqrt(n_eff))
    return KishESSResult(
        n=n,
        n_eff=n_eff,
        chi2_from_unif=chi2,
        max_weight=max_w,
        peak_weight_lower=peak_lo,
        peak_weight_upper=peak_hi,
    )


@dataclass(frozen=True)
class WCPResult:
    """Weighted conformal prediction quantile and Kish-ESS triviality diagnostics."""

    quantile: float
    alpha: float
    ess: KishESSResult
    coverage_lower: float
    coverage_upper: float
    trivial_barrier_violated: bool
    trivial_mass_lower_bound: float
    empirical_trivial_mass: float
    nontrivial_guaranteed: bool


def weighted_conformal_quantile(
    scores: ArrayLike,
    weights: ArrayLike,
    alpha: float,
    *,
    allow_trivial: bool = False,
) -> WCPResult:
    """Compute exact weighted conformal quantile with Kish-ESS triviality barrier.

    Refuses with :class:`~arah.errors.ShiftError` (code ``eval.wcp_ess_trivial``) whenever
    ``n_eff < 1 / alpha`` unless ``allow_trivial=True`` diagnostic mode is requested.
    """
    s = _check_1d_float_array(scores, "scores")
    w_raw = _check_1d_float_array(weights, "weights")
    if np.any(w_raw < 0.0):
        raise ShiftError("weights must be nonnegative", code="eval.shift_invalid")
    max_raw_w = float(np.max(w_raw))
    if max_raw_w <= 0.0:
        raise ShiftError("weights must have strictly positive sum", code="eval.shift_invalid")
    scaled_w = w_raw / max_raw_w
    p = scaled_w / math.fsum(scaled_w.tolist())
    if s.size != p.size:
        raise ShiftError(
            f"scores length ({s.size}) must equal weights length ({p.size})",
            code="eval.shift_invalid",
        )
    a = _check_finite_float(alpha, "alpha")
    if not (0.0 < a < 1.0):
        raise ShiftError(f"alpha must lie in (0, 1), got {a!r}", code="eval.shift_invalid")
    if not isinstance(allow_trivial, bool):
        raise ShiftError("allow_trivial must be a bool", code="eval.shift_invalid")

    ess = kish_ess(p)
    trivial_violated = (ess.n_eff * a) < 1.0
    trivial_floor = (1.0 - a * ess.n_eff) / ((1.0 - a) * ess.n_eff) if trivial_violated else 0.0
    empirical_trivial = math.fsum(p[p > a].tolist())

    if trivial_violated and not allow_trivial:
        raise ShiftError(
            f"Kish-ESS triviality barrier violated: n_eff={ess.n_eff:.6g} < 1/alpha={1.0 / a:.6g}; "
            f"unavoidable trivial-set target mass >= {trivial_floor:.6g}",
            code="eval.wcp_ess_trivial",
            hint="collect more target-supported calibration samples, apply active anchoring, "
            "or pass allow_trivial=True for diagnostics only",
        )

    # Exact weighted conformal quantile with zero cumulative float drift:
    # approach target quickly with float running sum, then verify the crossing boundary using exact
    # rational Fraction arithmetic on unnormalized weights vs total_w_exact * (1 - Fraction(a)).
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted_list = w_raw[order].tolist()
    p_sorted_list = p[order].tolist()
    target_approx = 1.0 - a
    n = int(s_sorted.size)
    margin = max(1e-12, 8.0 * float(n) * 2.220446049250313e-16)
    quantile = float(s_sorted[-1])

    cum_approx = 0.0
    exact_mode = False
    prefix_exact = Fraction(0)
    target_exact = Fraction(0)
    i = 0
    while i < n:
        val = float(s_sorted[i])
        j = i + 1
        while j < n and float(s_sorted[j]) == val:
            j += 1
        if not exact_mode:
            group_p = math.fsum(p_sorted_list[i:j])
            if cum_approx + group_p >= target_approx - margin:
                exact_mode = True
                total_exact = sum((Fraction(x) for x in w_sorted_list), Fraction(0))
                target_exact = total_exact * (1 - Fraction(a))
                prefix_exact = sum((Fraction(x) for x in w_sorted_list[:i]), Fraction(0))
                if prefix_exact >= target_exact:
                    k = i
                    while k > 0:
                        prev_val = float(s_sorted[k - 1])
                        k_start = k - 1
                        while k_start > 0 and float(s_sorted[k_start - 1]) == prev_val:
                            k_start -= 1
                        prev_prefix = prefix_exact - sum(
                            (Fraction(x) for x in w_sorted_list[k_start:k]), Fraction(0)
                        )
                        if prev_prefix < target_exact:
                            quantile = prev_val
                            break
                        prefix_exact = prev_prefix
                        k = k_start
                    break
                prefix_exact += sum((Fraction(x) for x in w_sorted_list[i:j]), Fraction(0))
                if prefix_exact >= target_exact:
                    quantile = val
                    break
            else:
                cum_approx += group_p
        else:
            prefix_exact += sum((Fraction(x) for x in w_sorted_list[i:j]), Fraction(0))
            if prefix_exact >= target_exact:
                quantile = val
                break
        i = j

    return WCPResult(
        quantile=quantile,
        alpha=a,
        ess=ess,
        coverage_lower=1.0 - a,
        coverage_upper=min(1.0, 1.0 - a + ess.max_weight),
        trivial_barrier_violated=trivial_violated,
        trivial_mass_lower_bound=trivial_floor,
        empirical_trivial_mass=empirical_trivial,
        nontrivial_guaranteed=((ess.n_eff * a) * a) >= 1.0,
    )


@dataclass(frozen=True)
class WCPMisspecFloor:
    """TV, Pinsker, and Bretagnolle-Huber coverage floors under weight misspecification."""

    alpha: float
    tv: float
    kl: float
    tv_floor: float
    pinsker_floor: float
    bretagnolle_huber_floor: float


def wcp_weight_misspec_floor(
    p_true: ArrayLike,
    p_est: ArrayLike,
    alpha: float,
) -> WCPMisspecFloor:
    """Compute exact finite-sample WCP weight-misspecification coverage floors."""
    p = _check_normalized_weights(p_true, "p_true")
    phat = _check_normalized_weights(p_est, "p_est")
    if p.size != phat.size:
        raise ShiftError(
            f"p_true length ({p.size}) must equal p_est length ({phat.size})",
            code="eval.shift_invalid",
        )
    a = _check_finite_float(alpha, "alpha")
    if not (0.0 <= a < 1.0):
        raise ShiftError(f"alpha must lie in [0, 1), got {a!r}", code="eval.shift_invalid")

    tv, _ = _tv_and_overlap_from_pmfs(p, phat)

    kl_terms: list[float] = []
    kl_inf = False
    for pi, qi in zip(p.tolist(), phat.tolist(), strict=True):
        if pi > 0.0:
            if qi == 0.0:
                kl_inf = True
                break
            kl_terms.append(pi * (math.log(pi) - math.log(qi)))
    kl = math.inf if kl_inf else max(0.0, math.fsum(kl_terms))

    tv_floor = 1.0 - a - tv
    if math.isinf(kl):
        pinsker_floor = -math.inf
        bh_floor = 1.0 - a - 1.0
    else:
        pinsker_floor = 1.0 - a - math.sqrt(kl / 2.0)
        bh_rad = 0.0 if kl == 0.0 else math.sqrt(max(0.0, -math.expm1(-kl)))
        bh_floor = 1.0 - a - bh_rad

    return WCPMisspecFloor(
        alpha=a,
        tv=tv,
        kl=kl,
        tv_floor=tv_floor,
        pinsker_floor=pinsker_floor,
        bretagnolle_huber_floor=bh_floor,
    )


# --- 3. Distribution-Shift Envelopes, Active Anchoring & Multi-Target Conflict -----------


def tv_risk_shift_envelope(tv: float, loss_min: float, loss_max: float) -> float:
    """Sharp TV oscillation risk-shift envelope ``(loss_max - loss_min) * tv``."""
    t = _check_finite_float(tv, "tv")
    if not (0.0 <= t <= 1.0):
        raise ShiftError(f"tv must lie in [0, 1], got {t!r}", code="eval.shift_invalid")
    lo = _check_finite_float(loss_min, "loss_min")
    hi = _check_finite_float(loss_max, "loss_max")
    if lo > hi:
        raise ShiftError(
            f"loss_min ({lo!r}) must be <= loss_max ({hi!r})", code="eval.shift_invalid"
        )
    return 0.0 if t == 0.0 else float((hi - lo) * t)


def ben_david_bound(source_risk: float, tv: float, joint_ideal_risk: float) -> float:
    """Sharp Ben-David domain-adaptation risk bound ``source_risk + tv + joint_ideal_risk``."""
    r_s = _check_finite_float(source_risk, "source_risk")
    t = _check_finite_float(tv, "tv")
    lam = _check_finite_float(joint_ideal_risk, "joint_ideal_risk")
    if r_s < 0.0:
        raise ShiftError(f"source_risk must be >= 0, got {r_s!r}", code="eval.shift_invalid")
    if not (0.0 <= t <= 1.0):
        raise ShiftError(f"tv must lie in [0, 1], got {t!r}", code="eval.shift_invalid")
    if lam < 0.0:
        raise ShiftError(f"joint_ideal_risk must be >= 0, got {lam!r}", code="eval.shift_invalid")
    return float(r_s + t + lam)


def active_anchoring_chi2_cap(target_fraction: float) -> float:
    """Universal support-independent variance cap ``(1 - lam) / lam`` for ``lam in (0, 1]``."""
    lam = _check_finite_float(target_fraction, "target_fraction")
    if not (0.0 < lam <= 1.0):
        raise ShiftError(
            f"target_fraction must lie in (0, 1], got {lam!r}", code="eval.shift_invalid"
        )
    return float((1.0 - lam) / lam)


def clipped_iw_tradeoff(chi2: float, loss_bound: float, clip_m: float) -> tuple[float, float]:
    """Exact clipped importance-weighting bias ceiling ``(B / (4*M)) * (1 + chi2)`` and
    second-moment ceiling ``B^2 * M``."""
    c2 = _check_finite_float(chi2, "chi2")
    b = _check_finite_float(loss_bound, "loss_bound")
    m = _check_finite_float(clip_m, "clip_m")
    if c2 < 0.0:
        raise ShiftError(f"chi2 must be >= 0, got {c2!r}", code="eval.shift_invalid")
    if b < 0.0:
        raise ShiftError(f"loss_bound must be >= 0, got {b!r}", code="eval.shift_invalid")
    if m <= 0.0:
        raise ShiftError(f"clip_m must be > 0, got {m!r}", code="eval.shift_invalid")
    return (float((b / (4.0 * m)) * (1.0 + c2)), float((b * b) * m))


def multi_target_bayes_conflict(
    weights: ArrayLike,
    target_values: ArrayLike,
    *,
    sample_weights: ArrayLike | None = None,
) -> float:
    """Exact closed-form pairwise Bayes-conflict floor
    ``C(pi, y) = 0.5 * sum_{s,t} pi_s * pi_t * E[(y_s - y_t)^2]``."""
    pi = _check_normalized_weights(weights, "weights")
    y = _to_numeric_array(target_values, "target_values")
    if y.ndim != 2 or y.shape[0] != pi.size or y.shape[1] == 0:
        raise ShiftError(
            f"target_values must have shape ({pi.size}, N) with N >= 1, got {y.shape}",
            code="eval.shift_invalid",
        )

    if sample_weights is None:
        p0 = np.full(y.shape[1], 1.0 / float(y.shape[1]), dtype=np.float64)
    else:
        p0 = _check_normalized_weights(sample_weights, "sample_weights")
        if p0.size != y.shape[1]:
            raise ShiftError(
                f"sample_weights length ({p0.size}) must match N ({y.shape[1]})",
                code="eval.shift_invalid",
            )

    s_count = int(pi.size)
    terms: list[float] = []
    for s in range(s_count):
        for t in range(s + 1, s_count):
            diff = y[s] - y[t]
            e_sq = math.fsum((p0 * diff * diff).tolist())
            # Count both (s, t) and (t, s): 0.5 * 2 = 1.0 * pi_s * pi_t * E[(y_s - y_t)^2]
            terms.append(float(pi[s] * pi[t]) * e_sq)
    return float(math.fsum(terms))


# --- 4. Split Leakage, Intra-Cluster Neff, Y-Randomization, LOO Leverage, McShane-Whitney -


@dataclass(frozen=True)
class ClusterLeakageResult:
    """Exact random-split cluster-collision leakage diagnostics."""

    n_clusters: int
    n_items: int
    mean_cluster_size: float
    test_fraction: float
    p_coll: float
    p_unif: float
    jensen_ceiling: float
    redundancy_floor: float


def cluster_leakage_diagnostic(
    cluster_sizes: Sequence[int],
    test_fraction: float,
) -> ClusterLeakageResult:
    """Compute exact random-split cluster leakage ``p_coll``, ``p_unif``, Jensen ceiling, and
    universal redundancy lower floor ``f * (1 - 1 / mbar)``."""
    if isinstance(cluster_sizes, str | bytes) or not isinstance(
        cluster_sizes, Sequence | np.ndarray
    ):
        raise ShiftError(
            "cluster_sizes must be a non-empty sequence of positive ints",
            code="eval.shift_invalid",
        )
    if isinstance(cluster_sizes, np.ndarray) and cluster_sizes.ndim != 1:
        raise ShiftError(
            f"cluster_sizes must be a 1D array of positive ints, got shape {cluster_sizes.shape}",
            code="eval.shift_invalid",
        )
    sizes = [_check_pos_int(m, "cluster size") for m in cluster_sizes]
    if not sizes:
        raise ShiftError("cluster_sizes must be non-empty", code="eval.shift_invalid")
    f = _check_finite_float(test_fraction, "test_fraction")
    if not (0.0 < f < 1.0):
        raise ShiftError(f"test_fraction must lie in (0, 1), got {f!r}", code="eval.shift_invalid")

    g_count = len(sizes)
    sizes_f = [_int_to_finite_float(m, "cluster size") for m in sizes]
    n_total = sum(sizes)
    n_total_f = _int_to_finite_float(n_total, "sum(cluster_sizes)")
    mbar = n_total_f / float(g_count)
    log_1mf = math.log1p(-f)

    colls = [
        0.0 if m == 1 else -math.expm1((mf - 1.0) * log_1mf)
        for m, mf in zip(sizes, sizes_f, strict=True)
    ]
    p_coll = math.fsum(mf * c for mf, c in zip(sizes_f, colls, strict=True)) / n_total_f
    p_unif = math.fsum(colls) / float(g_count)
    jensen_ceiling = 0.0 if mbar == 1.0 else -math.expm1((mbar - 1.0) * log_1mf)
    redundancy_floor = f * (1.0 - 1.0 / mbar)

    return ClusterLeakageResult(
        n_clusters=g_count,
        n_items=n_total,
        mean_cluster_size=mbar,
        test_fraction=f,
        p_coll=p_coll,
        p_unif=p_unif,
        jensen_ceiling=jensen_ceiling,
        redundancy_floor=redundancy_floor,
    )


def kish_cluster_neff(n_clusters: int, cluster_size: int | float, icc_rho: float) -> float:
    """Exact intra-cluster Kish effective sample size ``G * m / (1 + (m - 1) * rho)``."""
    g = _check_pos_int(n_clusters, "n_clusters")
    g_f = _int_to_finite_float(g, "n_clusters")
    m = _check_finite_float(cluster_size, "cluster_size")
    if m < 1.0:
        raise ShiftError(f"cluster_size must be >= 1, got {m!r}", code="eval.shift_invalid")
    rho = _check_finite_float(icc_rho, "icc_rho")
    if not (0.0 <= rho <= 1.0):
        raise ShiftError(f"icc_rho must lie in [0, 1], got {rho!r}", code="eval.shift_invalid")
    return float(g_f * (m / (1.0 + (m - 1.0) * rho)))


def y_randomization_null_r2(projection_trace: float, n_samples: int) -> float:
    """Exact Rucker-Rucker-Meringer Y-randomization null ``R^2 = tr(P) / n``.

    Matches ``Formal.Stats.SplitLeakage`` Theorem 3. This identity is exact strictly for
    **symmetric idempotent projections** (``P^T = P``, ``P^2 = P``, e.g., OLS or orthogonal
    subspace projections), where ``tr(P^T P) = tr(P) = rank(P)``.

    For a general (non-idempotent) linear or ridge smoother ``H``, use
    :func:`linear_smoother_null_r2`, which computes ``tr(H^T H) / n = ||H||_F^2 / n``.
    """
    tr = _check_finite_float(projection_trace, "projection_trace")
    n = _check_pos_int(n_samples, "n_samples")
    n_f = _int_to_finite_float(n, "n_samples")
    if tr < 0.0 or tr > n_f:
        raise ShiftError(
            f"projection_trace must lie in [0, n_samples], got {tr!r} for n={n}",
            code="eval.shift_invalid",
        )
    return float(tr / n_f)


def linear_smoother_null_r2(hat_matrix: ArrayLike) -> float:
    """Exact null ``E[||H y||^2] / E[||y||^2] = tr(H^T H) / n = ||H||_F^2 / n`` for any linear
    or ridge smoother ``H`` under isotropic zero-mean noise ``y``.

    Unlike :func:`y_randomization_null_r2` (which equals ``tr(P) / n`` strictly for symmetric
    idempotent projections ``P^T = P = P^2``), this holds for arbitrary square matrices ``H``
    (for instance, ``H = 0.5 * I`` yields ``0.25``, distinct from ``tr(H) / n = 0.5``).
    """
    h = _to_numeric_array(hat_matrix, "hat_matrix")
    if h.ndim != 2 or h.shape[0] == 0 or h.shape[0] != h.shape[1]:
        raise ShiftError(
            f"hat_matrix must be a non-empty square 2D array, got shape {h.shape}",
            code="eval.shift_invalid",
        )
    n = float(h.shape[0])
    max_abs = float(np.max(np.abs(h)))
    if max_abs == 0.0:
        return 0.0
    scaled = h / max_abs
    frob_sq_scaled = math.fsum((scaled * scaled).ravel().tolist())
    return float((max_abs * (frob_sq_scaled / n)) * max_abs)


@dataclass(frozen=True)
class LOOLeverageResult:
    """Exact Leave-One-Out leverage residuals and training-vs-LOO MSE comparison."""

    residuals: NDArray[np.float64]
    loo_mse: float
    train_mse: float
    optimism_gap: float


def loo_leverage_residuals(
    y: ArrayLike,
    y_hat: ArrayLike,
    hat_diag: ArrayLike,
) -> LOOLeverageResult:
    """Exact LOO residual inflation ``(y_i - y_hat_i) / (1 - H_ii)`` plus MSE comparison.

    Raises :class:`~arah.errors.EvalError` (code ``eval.leverage_singular``) if any ``H_ii >= 1``.
    """
    y_arr = _check_1d_float_array(y, "y", exc_cls=EvalError, code="eval.invalid")
    yh_arr = _check_1d_float_array(y_hat, "y_hat", exc_cls=EvalError, code="eval.invalid")
    h_arr = _check_1d_float_array(hat_diag, "hat_diag", exc_cls=EvalError, code="eval.invalid")
    if not (y_arr.size == yh_arr.size == h_arr.size):
        raise EvalError(
            f"y ({y_arr.size}), y_hat ({yh_arr.size}), and hat_diag ({h_arr.size}) "
            "must have equal length",
            code="eval.invalid",
        )
    if np.any(h_arr >= 1.0):
        idx = int(np.argmax(h_arr >= 1.0))
        raise EvalError(
            f"hat matrix diagonal H[{idx},{idx}]={h_arr[idx]!r} >= 1.0; LOO residual is singular",
            code="eval.leverage_singular",
        )

    raw_res = y_arr - yh_arr
    loo_res = raw_res / (1.0 - h_arr)
    loo_res.setflags(write=False)
    train_mse = float(math.fsum((raw_res * raw_res).tolist()) / float(y_arr.size))
    loo_mse = float(math.fsum((loo_res * loo_res).tolist()) / float(y_arr.size))
    return LOOLeverageResult(
        residuals=loo_res,
        loo_mse=loo_mse,
        train_mse=train_mse,
        optimism_gap=loo_mse - train_mse,
    )


@dataclass(frozen=True)
class ApplicabilityEnvelope:
    """Exact McShane-Whitney minimax Lipschitz applicability-domain envelope."""

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    midpoint: NDArray[np.float64]
    half_width: NDArray[np.float64]
    nearest_train_dist: NDArray[np.float64]
    nearest_train_bound: NDArray[np.float64]
    lipschitz: float


def _as_2d_points(points: ArrayLike, what: str) -> NDArray[np.float64]:
    out = _to_numeric_array(points, what)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ShiftError(f"{what} must be a non-empty 1D or 2D array", code="eval.shift_invalid")
    return out


def mcshane_whitney_envelope(
    x_train: Sequence[Any] | ArrayLike,
    y_train: ArrayLike,
    x_query: Sequence[Any] | ArrayLike,
    lipschitz: float,
    dist_fn: Callable[[Any, Any], float] | None = None,
) -> ApplicabilityEnvelope:
    """Compute exact McShane-Whitney minimax Lipschitz envelope ``[f_-(z), f_+(z)]``.

    Verifies ``L``-Lipschitz consistency on ``(x_train, y_train)`` and raises
    :class:`~arah.errors.ShiftError` (code ``eval.lipschitz_inconsistent``) on violation.
    """
    lip = _check_finite_float(lipschitz, "lipschitz")
    if lip < 0.0:
        raise ShiftError(f"lipschitz must be >= 0, got {lip!r}", code="eval.shift_invalid")
    y = _check_1d_float_array(y_train, "y_train")
    n = int(y.size)

    if dist_fn is None:
        xt = _as_2d_points(x_train, "x_train")
        xq = _as_2d_points(x_query, "x_query")
        if xt.shape[0] != n:
            raise ShiftError(
                f"x_train count ({xt.shape[0]}) must match y_train length ({n})",
                code="eval.shift_invalid",
            )
        if xt.shape[1] != xq.shape[1]:
            raise ShiftError(
                f"x_query feature dim ({xq.shape[1]}) must match x_train ({xt.shape[1]})",
                code="eval.shift_invalid",
            )
        with np.errstate(over="ignore"):
            d_train = np.linalg.norm(xt[:, None, :] - xt[None, :, :], axis=-1)
            d_query = np.linalg.norm(xq[:, None, :] - xt[None, :, :], axis=-1)
    else:
        if not callable(dist_fn):
            raise ShiftError("dist_fn must be callable", code="eval.shift_invalid")
        if isinstance(x_train, str | bytes) or isinstance(x_query, str | bytes):
            raise ShiftError(
                "x_train and x_query must be sequences of points, not bare str/bytes",
                code="eval.shift_invalid",
            )
        try:
            xt_list = list(x_train)  # type: ignore[arg-type]
            xq_list = list(x_query)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ShiftError(
                f"x_train and x_query must be iterable when dist_fn is provided: {exc}",
                code="eval.shift_invalid",
            ) from exc
        if len(xt_list) != n or not xq_list:
            raise ShiftError(
                "x_train must match y_train length and x_query must be non-empty",
                code="eval.shift_invalid",
            )
        d_train = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dij = _check_finite_float(dist_fn(xt_list[i], xt_list[j]), "dist_fn")
                if dij < 0.0:
                    raise ShiftError(
                        f"dist_fn returned negative distance {dij!r}", code="eval.shift_invalid"
                    )
                d_train[i, j] = dij
                d_train[j, i] = dij
        m = len(xq_list)
        d_query = np.zeros((m, n), dtype=np.float64)
        for q_idx in range(m):
            for i in range(n):
                dqi = _check_finite_float(dist_fn(xq_list[q_idx], xt_list[i]), "dist_fn")
                if dqi < 0.0:
                    raise ShiftError(
                        f"dist_fn returned negative distance {dqi!r}", code="eval.shift_invalid"
                    )
                d_query[q_idx, i] = dqi

    # Verify L-Lipschitz consistency: |y_i - y_j| <= L * d(x_i, x_j)
    y_diff = np.abs(y[:, None] - y[None, :])
    allowed = np.zeros_like(d_train) if lip == 0.0 else lip * d_train
    scale = max(1.0, float(np.max(np.abs(y))), float(np.max(allowed)))
    violation = float(np.max(y_diff - allowed))
    if violation > 1e-12 * scale:
        raise ShiftError(
            f"training data violates L={lip:g}-Lipschitz consistency by {violation:.6g}",
            code="eval.lipschitz_inconsistent",
            hint="increase lipschitz constant L or check for noisy/conflicting training labels",
        )

    if lip == 0.0:
        m_queries = d_query.shape[0]
        lower = np.full(m_queries, float(np.max(y)), dtype=np.float64)
        upper = np.full(m_queries, float(np.min(y)), dtype=np.float64)
    else:
        lower = np.max(y[None, :] - lip * d_query, axis=1)
        upper = np.min(y[None, :] + lip * d_query, axis=1)
    query_inversion = float(np.max(lower - upper))
    if query_inversion > 1e-12 * scale:
        raise ShiftError(
            f"envelope inverted at query point(s) by {query_inversion:.6g} "
            "(dist_fn violates triangle inequality / pseudometric axioms)",
            code="eval.lipschitz_inconsistent",
            hint="ensure dist_fn satisfies the triangle inequality d(x, y) <= d(x, z) + d(z, y)",
        )
    # Guard against tiny numerical inversion (~1e-16) at exact training points
    upper = np.maximum(upper, lower)
    midpoint = 0.5 * (lower + upper)
    half_width = np.maximum(0.0, 0.5 * (upper - lower))
    nearest_dist = np.min(d_query, axis=1)
    nearest_bound = (
        np.zeros(d_query.shape[0], dtype=np.float64) if lip == 0.0 else lip * nearest_dist
    )

    for arr in (lower, upper, midpoint, half_width, nearest_dist, nearest_bound):
        arr.setflags(write=False)

    return ApplicabilityEnvelope(
        lower=lower,
        upper=upper,
        midpoint=midpoint,
        half_width=half_width,
        nearest_train_dist=nearest_dist,
        nearest_train_bound=nearest_bound,
        lipschitz=lip,
    )


# --- 5. Sharp TV-Overlap Ranking Envelopes -----------------------------------------------


@dataclass(frozen=True)
class RankingEnvelope:
    """Sharp two-sided ROC-AUC, PR-AUC, and Top-chi enrichment envelopes."""

    tv_delta: float
    prevalence: float
    roc_auc_lower: float
    roc_auc_upper: float
    pr_auc_lower: float
    pr_auc_upper: float
    top_chi: float | None = None
    ef_upper: float | None = None


def ranking_envelopes(
    tv_delta: float,
    prevalence: float,
    top_chi: float | None = None,
) -> RankingEnvelope:
    """Compute exact sharp two-sided ROC-AUC, PR-AUC, and Top-``chi`` EF envelopes."""
    delta = _check_finite_float(tv_delta, "tv_delta")
    pi = _check_finite_float(prevalence, "prevalence")
    if not (0.0 <= delta <= 1.0):
        raise ShiftError(f"tv_delta must lie in [0, 1], got {delta!r}", code="eval.shift_invalid")
    if not (0.0 < pi < 1.0):
        raise ShiftError(f"prevalence must lie in (0, 1), got {pi!r}", code="eval.shift_invalid")

    roc_lo = 0.5 * (1.0 + delta)
    roc_hi = 0.5 + delta - 0.5 * delta * delta
    denom = (1.0 - delta) + pi * delta
    pr_lo = 1.0 if delta == 1.0 else pi / denom
    if delta == 0.0:
        pr_hi = pi
    elif delta == 1.0:
        pr_hi = 1.0
    else:
        log_term = math.log(denom) - math.log(pi) - math.log(delta)
        pr_hi = delta + pi * (1.0 - delta) + pi * (1.0 - pi) * delta * log_term
        pr_hi = min(1.0, max(pr_lo, pr_hi))

    checked_chi: float | None = None
    ef_hi: float | None = None
    if top_chi is not None:
        checked_chi = _check_finite_float(top_chi, "top_chi")
        if not (0.0 < checked_chi <= 1.0):
            raise ShiftError(
                f"top_chi must lie in (0, 1], got {checked_chi!r}", code="eval.shift_invalid"
            )
        ef_hi = min(1.0 / checked_chi, 1.0 / pi, 1.0 + (1.0 - pi) * delta / checked_chi)

    return RankingEnvelope(
        tv_delta=delta,
        prevalence=pi,
        roc_auc_lower=roc_lo,
        roc_auc_upper=roc_hi,
        pr_auc_lower=pr_lo,
        pr_auc_upper=pr_hi,
        top_chi=checked_chi,
        ef_upper=ef_hi,
    )


# --- 6. Goodhart Collapse & Surrogate-Paradox Guards -------------------------------------


@dataclass(frozen=True)
class GoodhartBound:
    """Exact chi2, KL, relative Kish ESS, and Goodhart gap bounds."""

    chi2: float
    kl: float
    relative_ess: float
    kish_ess: float
    chi2_gap_bound: float
    subgaussian_kl_bound: float
    catastrophic_kl_risk: bool


def goodhart_chi2_bound(
    q_weights: ArrayLike,
    p0_weights: ArrayLike,
    error_std: float,
    *,
    catastrophic_ratio: float = 10.0,
) -> GoodhartBound:
    """Compute exact Pearson ``chi2(Q || P_0)``, ``KL(Q || P_0)``, Kish ESS, heavy-tail-safe
    Goodhart bound ``error_std * sqrt(chi2)``, sub-Gaussian KL bound ``error_std * sqrt(2*KL)``,
    and ``catastrophic_kl_risk`` when ``chi2 >> KL``."""
    q = _check_normalized_weights(q_weights, "q_weights")
    p0 = _check_normalized_weights(p0_weights, "p0_weights")
    if q.size != p0.size:
        raise ShiftError(
            f"q_weights length ({q.size}) must equal p0_weights length ({p0.size})",
            code="eval.shift_invalid",
        )
    sigma = _check_finite_float(error_std, "error_std")
    if sigma < 0.0:
        raise ShiftError(f"error_std must be >= 0, got {sigma!r}", code="eval.shift_invalid")
    ratio = _check_finite_float(catastrophic_ratio, "catastrophic_ratio")
    if ratio <= 1.0:
        raise ShiftError(
            f"catastrophic_ratio must be > 1, got {ratio!r}", code="eval.shift_invalid"
        )

    chi2_terms: list[float] = []
    kl_terms: list[float] = []
    for qi, pi in zip(q.tolist(), p0.tolist(), strict=True):
        if pi == 0.0:
            if qi > 0.0:
                raise ShiftError(
                    "tilted distribution Q puts positive mass where baseline P_0 has zero support",
                    code="eval.shift_support",
                )
            continue
        chi2_terms.append((qi - pi) * (qi / pi - 1.0))
        if qi > 0.0:
            kl_terms.append(qi * (math.log(qi) - math.log(pi)))

    chi2 = max(0.0, math.fsum(chi2_terms))
    kl = max(0.0, math.fsum(kl_terms))
    rel_ess = 1.0 / (1.0 + chi2)
    n_eff = float(q.size) * rel_ess
    chi2_bound = 0.0 if sigma == 0.0 else sigma * math.sqrt(chi2)
    kl_bound = 0.0 if sigma == 0.0 else sigma * math.sqrt(2.0 * kl)
    catastrophic = kl > 0.0 and chi2 > ratio * kl

    return GoodhartBound(
        chi2=chi2,
        kl=kl,
        relative_ess=rel_ess,
        kish_ess=n_eff,
        chi2_gap_bound=chi2_bound,
        subgaussian_kl_bound=kl_bound,
        catastrophic_kl_risk=catastrophic,
    )


def consensus_echo_chamber_floor(
    rho: float,
    sigma: float,
    n_models: int | None = None,
) -> float:
    """Equicorrelated ensemble/multi-proxy variance floor.

    When ``n_models`` is ``None`` (the ``M -> infinity`` limit), returns the irreducible
    consensus echo-chamber variance floor ``rho * sigma^2``. When ``n_models`` (``M >= 1``)
    is provided, returns the exact finite-``M`` equicorrelated average variance
    ``sigma^2 * (rho + (1 - rho) / M)``.
    """
    r = _check_finite_float(rho, "rho")
    s = _check_finite_float(sigma, "sigma")
    if not (0.0 <= r <= 1.0):
        raise ShiftError(f"rho must lie in [0, 1], got {r!r}", code="eval.shift_invalid")
    if s < 0.0:
        raise ShiftError(f"sigma must be >= 0, got {s!r}", code="eval.shift_invalid")
    if n_models is None:
        factor = r
    else:
        m = _check_pos_int(n_models, "n_models")
        m_f = _int_to_finite_float(m, "n_models")
        factor = r + (1.0 - r) / m_f
    out = 0.0 if (s == 0.0 or factor == 0.0) else float((s * factor) * s)
    if not math.isfinite(out):
        raise ShiftError(
            f"consensus_echo_chamber_floor overflowed float64 for rho={r!r}, sigma={s!r}",
            code="eval.shift_invalid",
        )
    return out


@dataclass(frozen=True)
class SurrogateParadoxResult:
    """Exact 3x3 correlation-cone surrogate-paradox check."""

    rho_ts: float
    rho_sy: float
    rho_ty_lower: float
    rho_ty_upper: float
    sign_guaranteed: bool


def surrogate_paradox_check(rho_ts: float, rho_sy: float) -> SurrogateParadoxResult:
    """Compute exact 3x3 correlation cone for ``rho_TY`` and sign-preservation barrier."""
    r_ts = _check_finite_float(rho_ts, "rho_ts")
    r_sy = _check_finite_float(rho_sy, "rho_sy")
    if not (-1.0 <= r_ts <= 1.0):
        raise ShiftError(f"rho_ts must lie in [-1, 1], got {r_ts!r}", code="eval.shift_invalid")
    if not (-1.0 <= r_sy <= 1.0):
        raise ShiftError(f"rho_sy must lie in [-1, 1], got {r_sy!r}", code="eval.shift_invalid")

    prod = r_ts * r_sy
    rad = math.sqrt(max(0.0, (1.0 - r_ts * r_ts) * (1.0 - r_sy * r_sy)))
    sign_guaranteed = (prod > 0.0) and ((r_ts * r_ts + r_sy * r_sy) > 1.0)
    return SurrogateParadoxResult(
        rho_ts=r_ts,
        rho_sy=r_sy,
        rho_ty_lower=prod - rad,
        rho_ty_upper=prod + rad,
        sign_guaranteed=sign_guaranteed,
    )


@dataclass(frozen=True)
class SimpsonCheckResult:
    """Exact two-stratum Simpson aggregation and reversal threshold check."""

    aggregated_effect: float
    reversed: bool
    imbalance: float
    baseline_gap: float
    imbalance_threshold: float


def simpson_reversal_check(
    delta_1: float,
    delta_2: float,
    base_1: float,
    base_2: float,
    p_treat_s1: float,
    p_ctrl_s1: float,
) -> SimpsonCheckResult:
    """Compute exact two-stratum aggregated effect, reversal flag, and sharp imbalance threshold."""
    d1 = _check_finite_float(delta_1, "delta_1")
    d2 = _check_finite_float(delta_2, "delta_2")
    b1 = _check_finite_float(base_1, "base_1")
    b2 = _check_finite_float(base_2, "base_2")
    p = _check_finite_float(p_treat_s1, "p_treat_s1")
    q = _check_finite_float(p_ctrl_s1, "p_ctrl_s1")
    if not (0.0 <= p <= 1.0):
        raise ShiftError(f"p_treat_s1 must lie in [0, 1], got {p!r}", code="eval.shift_invalid")
    if not (0.0 <= q <= 1.0):
        raise ShiftError(f"p_ctrl_s1 must lie in [0, 1], got {q!r}", code="eval.shift_invalid")

    confounding = 0.0 if p == q else (p - q) * (b1 - b2)
    agg = p * d1 + (1.0 - p) * d2 + confounding
    imbalance = abs(p - q)
    base_gap = abs(b1 - b2)
    threshold = (min(abs(d1), abs(d2)) / base_gap) if base_gap > 0.0 else math.inf
    reversed_flag = (d1 > 0.0 and d2 > 0.0 and agg < 0.0) or (d1 < 0.0 and d2 < 0.0 and agg > 0.0)

    return SimpsonCheckResult(
        aggregated_effect=agg,
        reversed=reversed_flag,
        imbalance=imbalance,
        baseline_gap=base_gap,
        imbalance_threshold=threshold,
    )


@dataclass(frozen=True)
class ManskiBounds:
    """Exact Manski (1990) nonparametric ATE partial-identification bounds."""

    ate_lower: float
    ate_upper: float
    width: float
    sign_identifiable: bool
    impossibility_wall_hit: bool


def manski_ate_bounds(
    mu_1_obs: float,
    q_1_missing: float,
    mu_0_obs: float,
    q_0_missing: float,
    low: float,
    high: float,
) -> ManskiBounds:
    """Compute exact Manski worst-case nonparametric ATE bounds and missingness wall check."""
    m1 = _check_finite_float(mu_1_obs, "mu_1_obs")
    q1 = _check_finite_float(q_1_missing, "q_1_missing")
    m0 = _check_finite_float(mu_0_obs, "mu_0_obs")
    q0 = _check_finite_float(q_0_missing, "q_0_missing")
    a = _check_finite_float(low, "low")
    b = _check_finite_float(high, "high")

    if a >= b:
        raise ShiftError(
            f"low ({a!r}) must be strictly less than high ({b!r})", code="eval.shift_invalid"
        )
    if not (0.0 <= q1 <= 1.0):
        raise ShiftError(f"q_1_missing must lie in [0, 1], got {q1!r}", code="eval.shift_invalid")
    if not (0.0 <= q0 <= 1.0):
        raise ShiftError(f"q_0_missing must lie in [0, 1], got {q0!r}", code="eval.shift_invalid")
    if not (a <= m1 <= b):
        raise ShiftError(f"mu_1_obs ({m1!r}) must lie in [{a!r}, {b!r}]", code="eval.shift_invalid")
    if not (a <= m0 <= b):
        raise ShiftError(f"mu_0_obs ({m0!r}) must lie in [{a!r}, {b!r}]", code="eval.shift_invalid")

    lo1 = (1.0 - q1) * m1 + q1 * a
    hi1 = (1.0 - q1) * m1 + q1 * b
    lo0 = (1.0 - q0) * m0 + q0 * a
    hi0 = (1.0 - q0) * m0 + q0 * b

    ate_lo = lo1 - hi0
    ate_hi = hi1 - lo0
    width = 0.0 if (q1 + q0) == 0.0 else (b - a) * (q1 + q0)
    wall = (q1 + q0) >= 1.0
    sign_id = (not wall) and (ate_lo > 0.0 or ate_hi < 0.0)

    return ManskiBounds(
        ate_lower=ate_lo,
        ate_upper=ate_hi,
        width=width,
        sign_identifiable=sign_id,
        impossibility_wall_hit=wall,
    )
