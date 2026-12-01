"""Honest panel statistics, generator-vs-selector solvability/capture diagnostics,
Lean-verified Best-of-K sample/diminishing-returns bounds, and multi-panel calibration audits.

Reuses :mod:`arah.eval.sequential` (:func:`~arah.eval.sequential.certification_sample_size`,
:func:`~arah.eval.sequential.stability_gate`) and :mod:`arah.meter`
(:class:`~arah.meter.ExposureLedger`, :class:`~arah.meter.DatasetRef`,
:func:`~arah.meter.items_digest`) with zero duplication and no eager ``arah.store`` or
``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah.errors import EvalError, RoleError
from arah.eval.sequential import certification_sample_size, stability_gate
from arah.meter import DatasetRef, ExposureLedger, items_digest

__all__ = [
    "BestOfKSampleSandwich",
    "CalibrationClaimSummary",
    "CalibrationPanelResult",
    "PanelSummary",
    "PanelVerdict",
    "SolvabilityCaptureSummary",
    "SolvabilityDiagnosis",
    "best_of_k_diminishing_returns_ceiling",
    "best_of_k_sample_sandwich",
    "summarize_calibration",
    "summarize_panel",
    "summarize_solvability_and_capture",
]

PanelVerdict = Literal[
    "improved",
    "regressed",
    "underpowered",
    "floor_violated",
    "inconclusive",
    "no_effect",
]
SolvabilityDiagnosis = Literal[
    "generator_bottlenecked",
    "selector_bottlenecked",
    "selector_saturated",
    "no_solvable_cases",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_CALIBRATION_BINS = 1_000_000
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _pow2_scale(max_abs: float) -> float:
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return math.ldexp(1.0, clamped)


def _downscale_factor(max_abs: float) -> float:
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        return math.ldexp(1.0, max(0, exp - 512))
    return 1.0


def _finite_float(value: object, name: str, *, code: str = "eval.invalid") -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise EvalError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise EvalError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise EvalError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _open_unit_float(value: object, name: str, *, code: str = "eval.invalid") -> float:
    x = _finite_float(value, name, code=code)
    if not (0.0 < x < 1.0):
        raise EvalError(f"{name} must lie strictly in (0, 1), got {x!r}", code=code)
    return x


def _nonneg_float(value: object, name: str, *, code: str = "eval.invalid") -> float:
    x = _finite_float(value, name, code=code)
    if x < 0.0:
        raise EvalError(f"{name} must be >= 0, got {x!r}", code=code)
    return x


def _int_value(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    float_safe: bool = False,
    code: str = "eval.invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise EvalError(f"{name} must be an int, got {type(value).__name__}", code=code)
    n = int(value)
    if min_value is not None and n < min_value:
        raise EvalError(f"{name} must be >= {min_value}, got {n}", code=code)
    if max_value is not None and n > max_value:
        raise EvalError(f"{name} must be <= {max_value}, got {n}", code=code)
    if float_safe:
        try:
            as_f = float(n)
        except OverflowError as exc:
            raise EvalError(f"{name} overflows float64, got {n!r}", code=code) from exc
        if not math.isfinite(as_f):
            raise EvalError(f"{name} overflows float64, got {n!r}", code=code)
    return n


def _float_sequence(
    values: object,
    name: str,
    *,
    non_empty: bool = True,
    code: str = "eval.invalid",
) -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise EvalError(
            f"{name} must be a 1-D sequence of finite numbers, got {type(values).__name__}",
            code=code,
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise EvalError(
            f"{name} must be a 1-D array, got {values.ndim}-D array with shape {values.shape}",
            code=code,
        )
    out = [_finite_float(v, f"{name}[{i}]", code=code) for i, v in enumerate(values)]
    if non_empty and not out:
        raise EvalError(f"{name} must be non-empty", code=code)
    return out


def _check_item_ids(
    item_ids: Sequence[str] | None,
    n: int,
    *,
    require_hex64: bool = False,
    code: str = "eval.invalid",
) -> tuple[str, ...]:
    if item_ids is None:
        return tuple(f"item_{i}" for i in range(n))
    if isinstance(item_ids, str | bytes) or not isinstance(item_ids, Sequence):
        raise EvalError(
            f"item_ids must be a sequence of strings, got {type(item_ids).__name__}",
            code=code,
        )
    if len(item_ids) != n:
        raise EvalError(
            f"item_ids length ({len(item_ids)}) must equal score length ({n})",
            code=code,
        )
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(item_ids):
        if not isinstance(item, str) or not item:
            raise EvalError(
                f"item_ids[{idx}] must be a non-empty str, got {item!r}",
                code=code,
            )
        if require_hex64 and not _HEX64.fullmatch(item):
            raise EvalError(
                f"item_ids[{idx}]={item!r} is not a sha256 hex digest",
                code=code,
                hint="pass content digests from arah.meter.item_digest(...) when auditing "
                "against an ExposureLedger",
            )
        if item in seen:
            raise EvalError(f"item_ids contains duplicate entry {item!r}", code=code)
        seen.add(item)
        out.append(item)
    return tuple(out)


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canonical_zero(math.fsum(xs) / len(xs))


def _exact_median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return _canonical_zero(s[mid])
    a, b = s[mid - 1], s[mid]
    if (a < 0.0) != (b < 0.0):
        return _canonical_zero((a + b) / 2.0)
    return _canonical_zero(a + (b - a) / 2.0)


def _sample_se(xs: Sequence[float], mean_x: float) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    max_abs = max(max(abs(x) for x in xs), abs(mean_x))
    if max_abs == 0.0:
        return 0.0
    scale = _pow2_scale(max_abs)
    mean_s = mean_x / scale
    devs = [x / scale - mean_s for x in xs]
    max_dev = max(abs(d) for d in devs)
    if max_dev == 0.0:
        return 0.0
    ss_unit = math.fsum((d / max_dev) ** 2 for d in devs)
    se = (math.sqrt(ss_unit / (n * (n - 1))) * max_dev) * scale
    return _canonical_zero(se)


# ----------------------------------------------------------------- Section 1: Honest Panel Summary


@dataclass(frozen=True)
class PanelSummary:
    """Honest per-item panel summary with concentration, LOO stability, floor, deflation,
    and exposure diagnostics."""

    n_items: int
    mean_baseline: float
    mean_candidate: float
    mean_delta: float
    median_delta: float
    deltas: tuple[float, ...]
    item_ids: tuple[str, ...]
    n_positive: int
    n_negative: int
    n_zero: int
    mean_driven_by: str | None
    top_contributor_share: float
    loo_sign_stable: bool
    loo_min_mean: float
    loo_max_mean: float
    floor: float | None
    floor_violations: tuple[str, ...]
    deflated_mean_delta_dist_free: float | None
    deflated_mean_delta_subgaussian: float | None
    exposure_label: str
    can_claim_generalization: bool
    verdict: PanelVerdict
    min_power_n: int
    exposed_items: int = 0
    effective_selection_k: int = 1

    def to_json(self) -> dict[str, Any]:
        return {
            "can_claim_generalization": self.can_claim_generalization,
            "deflated_mean_delta_dist_free": self.deflated_mean_delta_dist_free,
            "deflated_mean_delta_subgaussian": self.deflated_mean_delta_subgaussian,
            "deltas": list(self.deltas),
            "effective_selection_k": self.effective_selection_k,
            "exposed_items": self.exposed_items,
            "exposure_label": self.exposure_label,
            "floor": self.floor,
            "floor_violations": list(self.floor_violations),
            "item_ids": list(self.item_ids),
            "loo_max_mean": self.loo_max_mean,
            "loo_min_mean": self.loo_min_mean,
            "loo_sign_stable": self.loo_sign_stable,
            "mean_baseline": self.mean_baseline,
            "mean_candidate": self.mean_candidate,
            "mean_delta": self.mean_delta,
            "mean_driven_by": self.mean_driven_by,
            "median_delta": self.median_delta,
            "min_power_n": self.min_power_n,
            "n_items": self.n_items,
            "n_negative": self.n_negative,
            "n_positive": self.n_positive,
            "n_zero": self.n_zero,
            "top_contributor_share": self.top_contributor_share,
            "verdict": self.verdict,
        }


def _inspect_ledger_exposure(
    ledger: ExposureLedger,
    ids: tuple[str, ...],
    dataset_ref: DatasetRef | None,
) -> tuple[int, int, str, bool]:
    """Return ``(exposed_items, ledger_selection_k, exposure_label, role_allows_gen)``."""
    if dataset_ref is not None:
        if not isinstance(dataset_ref, DatasetRef):
            raise EvalError(
                f"dataset_ref must be a DatasetRef, got {type(dataset_ref).__name__}",
                code="eval.invalid",
            )
        try:
            with ledger._lock:
                exp = ledger.exposure(dataset_ref)
                id_set = ledger._panel(dataset_ref)
                has_non_eval_overlap = any(
                    ref.role not in ("evaluation", "holdout") and not panel_items.isdisjoint(id_set)
                    for ref, panel_items in ledger._panels.values()
                )
        except RoleError as exc:
            raise EvalError(str(exc), code="eval.invalid", hint=exc.hint) from exc
        role_allows_gen = dataset_ref.role in ("evaluation", "holdout") and not has_non_eval_overlap
        if exp.exposed_items > 0:
            return exp.exposed_items, exp.selection_k, "reused-tainted", False
        active_labels = [lab for lab in ledger.labels(dataset_ref) if not lab.retracted]
        if active_labels:
            return 0, exp.selection_k, active_labels[-1].label, role_allows_gen
        default_label = "fresh-to-author" if ledger.provenance == "loaded" else "session-unverified"
        return 0, exp.selection_k, default_label, role_allows_gen

    id_set = frozenset(ids)
    exposed_set: set[str] = set()
    k = 0
    for q in ledger.queries:
        overlap = q.items & id_set
        if overlap:
            exposed_set.update(overlap)
            k += 1 if q.candidates is None else q.candidates
    if exposed_set:
        return len(exposed_set), k, "reused-tainted", False

    # Check whether any item overlaps a registered non-eval/non-holdout panel,
    # and whether a registered panel with matching item digest holds an unretracted label
    panel_digest = items_digest(ids)
    with ledger._lock:
        has_non_eval_overlap = any(
            ref.role not in ("evaluation", "holdout") and not panel_items.isdisjoint(id_set)
            for ref, panel_items in ledger._panels.values()
        )
        matching_panel_names = {
            name for name, (ref, _) in ledger._panels.items() if ref.items_digest == panel_digest
        }
    role_allows_gen = not has_non_eval_overlap
    if matching_panel_names:
        active = [
            lab
            for lab in ledger.labels()
            if lab.panel in matching_panel_names and not lab.retracted
        ]
        if active:
            return 0, 0, active[-1].label, role_allows_gen
    default_label = "fresh-to-author" if ledger.provenance == "loaded" else "session-unverified"
    return 0, 0, default_label, role_allows_gen


def summarize_panel(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    item_ids: Sequence[str] | None = None,
    floor: float | None = None,
    alpha: float = 0.05,
    delta: float = 0.05,
    min_power_n: int | None = None,
    exposure_ledger: ExposureLedger | None = None,
    selection_k: int | None = None,
    noise_sigma: float | None = None,
    dataset_ref: DatasetRef | None = None,
) -> PanelSummary:
    """Compute an honest paired panel summary with concentration, leave-one-out stability,
    hard-floor, selection-deflation, and exposure-ledger guards."""
    base = _float_sequence(baseline_scores, "baseline_scores", non_empty=True)
    cand = _float_sequence(candidate_scores, "candidate_scores", non_empty=True)
    n = len(base)
    if len(cand) != n:
        raise EvalError(
            f"baseline_scores length ({n}) must equal candidate_scores length ({len(cand)})",
            code="eval.invalid",
        )

    if exposure_ledger is not None and not isinstance(exposure_ledger, ExposureLedger):
        raise EvalError(
            f"exposure_ledger must be an ExposureLedger, got {type(exposure_ledger).__name__}",
            code="eval.invalid",
        )
    if dataset_ref is not None:
        if not isinstance(dataset_ref, DatasetRef):
            raise EvalError(
                f"dataset_ref must be a DatasetRef, got {type(dataset_ref).__name__}",
                code="eval.invalid",
            )
        if exposure_ledger is None:
            raise EvalError(
                "exposure_ledger is required when dataset_ref is provided",
                code="eval.invalid",
                hint="pass the ExposureLedger tracking this DatasetRef so exposure is audited",
            )
        if n != dataset_ref.n:
            raise EvalError(
                f"score length ({n}) must equal dataset_ref {dataset_ref.name!r} item count "
                f"({dataset_ref.n})",
                code="eval.invalid",
            )
    if exposure_ledger is not None and item_ids is None and dataset_ref is None:
        raise EvalError(
            "item_ids (or dataset_ref) is required when exposure_ledger is provided",
            code="eval.invalid",
            hint="pass content digests from arah.meter.item_digest(...) so exposure cannot "
            "be silently missed",
        )

    require_hex = exposure_ledger is not None and dataset_ref is None
    ids = _check_item_ids(item_ids, n, require_hex64=require_hex)
    if dataset_ref is not None and item_ids is not None:
        _check_item_ids(item_ids, n, require_hex64=True)
        if items_digest(ids) != dataset_ref.items_digest:
            raise EvalError(
                f"item_ids digest does not match dataset_ref {dataset_ref.name!r}",
                code="eval.invalid",
            )

    checked_floor = None if floor is None else _finite_float(floor, "floor")
    a = _open_unit_float(alpha, "alpha")
    d_tol = _open_unit_float(delta, "delta")
    req_n = (
        certification_sample_size(a, d_tol).n_min
        if min_power_n is None
        else _int_value(min_power_n, "min_power_n", min_value=1)
    )
    checked_k = (
        None
        if selection_k is None
        else _int_value(selection_k, "selection_k", min_value=1, float_safe=True)
    )
    checked_sigma = None if noise_sigma is None else _nonneg_float(noise_sigma, "noise_sigma")

    deltas_list = [_canonical_zero(c - b) for b, c in zip(base, cand, strict=True)]
    for idx, dv in enumerate(deltas_list):
        if not math.isfinite(dv):
            raise EvalError(
                f"candidate_scores[{idx}] - baseline_scores[{idx}] overflowed float64",
                code="eval.invalid",
            )
    deltas = tuple(deltas_list)

    mean_base = _exact_mean(base)
    mean_cand = _exact_mean(cand)
    mean_delta = _exact_mean(deltas_list)
    median_delta = _exact_median(deltas_list)

    n_pos = sum(1 for x in deltas_list if x > 0.0)
    n_neg = sum(1 for x in deltas_list if x < 0.0)
    n_zero = n - n_pos - n_neg

    max_abs_delta = max(abs(x) for x in deltas_list)
    if max_abs_delta == 0.0:
        scaled_sum = 0.0
        delta_scale = 1.0
    else:
        delta_scale = _downscale_factor(max_abs_delta)
        scaled_sum = (
            math.fsum(x / delta_scale for x in deltas_list)
            if delta_scale != 1.0
            else math.fsum(deltas_list)
        )

    if scaled_sum > 0.0:
        best_idx = 0
        best_val = deltas_list[0]
        for i in range(1, n):
            if deltas_list[i] > best_val:
                best_val = deltas_list[i]
                best_idx = i
        top_share = (
            _canonical_zero((best_val / delta_scale) / scaled_sum) if best_val > 0.0 else 0.0
        )
        if not math.isfinite(top_share):
            raise EvalError(
                "top_contributor_share overflowed float64 due to near-cancelling deltas",
                code="eval.invalid",
            )
        mean_driven_by: str | None = ids[best_idx] if top_share > 0.5 else None
    else:
        top_share = 0.0
        mean_driven_by = None

    # Leave-one-out sign stability of mean delta (overflow-safe & cancellation-safe)
    if n == 1:
        loo_min = mean_delta
        loo_max = mean_delta
        loo_stable = False
    else:
        loo_means: list[float] = []
        denom = float(n - 1)
        for i, dv in enumerate(deltas_list):
            if max_abs_delta == 0.0:
                loo_means.append(0.0)
            elif n <= 64 or abs(dv / delta_scale) >= 0.5 * abs(scaled_sum):
                s_excl = math.fsum(x / delta_scale for j, x in enumerate(deltas_list) if j != i)
                loo_means.append(_canonical_zero((s_excl / denom) * delta_scale))
            else:
                loo_means.append(
                    _canonical_zero(((scaled_sum - dv / delta_scale) / denom) * delta_scale)
                )
        loo_min = min(loo_means)
        loo_max = max(loo_means)
        if mean_delta > 0.0:
            loo_stable = loo_min > 0.0
        elif mean_delta < 0.0:
            loo_stable = loo_max < 0.0
        else:
            loo_stable = loo_min == 0.0 and loo_max == 0.0

    # Hard floor violations
    floor_violations = (
        ()
        if checked_floor is None
        else tuple(ids[i] for i, c in enumerate(cand) if c < checked_floor)
    )

    # Exposure ledger & selection deflation
    exposed_items = 0
    ledger_k = 0
    role_allows_gen = dataset_ref is None or dataset_ref.role in ("evaluation", "holdout")
    if exposure_ledger is not None:
        exposed_items, ledger_k, exposure_label, ledger_role_ok = _inspect_ledger_exposure(
            exposure_ledger, ids, dataset_ref
        )
        role_allows_gen = role_allows_gen and ledger_role_ok
    elif checked_k is not None and checked_k > 1:
        exposure_label = "reused-tainted"
    else:
        exposure_label = "untracked"

    effective_k = max(1, checked_k or 1, ledger_k)
    needs_deflation = (checked_k is not None and checked_k > 1) or (exposed_items > 0)
    if needs_deflation:
        scale_sigma = (
            checked_sigma if checked_sigma is not None else _sample_se(deltas_list, mean_delta)
        )
        pen_df = scale_sigma * math.sqrt(float(effective_k - 1))
        pen_sg = scale_sigma * math.sqrt(2.0 * math.log(float(effective_k)))
        if not (math.isfinite(pen_df) and math.isfinite(pen_sg)):
            raise EvalError(
                "selection deflation penalty overflowed float64",
                code="eval.invalid",
            )
        df_val = _canonical_zero(mean_delta - pen_df)
        sg_val = _canonical_zero(mean_delta - pen_sg)
        if not (math.isfinite(df_val) and math.isfinite(sg_val)):
            raise EvalError(
                "deflated mean delta overflowed float64",
                code="eval.invalid",
            )
        deflated_df: float | None = df_val
        deflated_sg: float | None = sg_val
    else:
        deflated_df = None
        deflated_sg = None

    can_claim_gen = (exposed_items == 0) and (effective_k <= 1) and role_allows_gen

    # Honest verdict resolution
    if floor_violations:
        verdict: PanelVerdict = "floor_violated"
    elif n < req_n:
        verdict = "underpowered"
    else:
        gate_verdict: Literal["pass", "fail", "inconclusive"] | None = None
        if checked_sigma is not None:
            gate = stability_gate(mean_delta, checked_sigma, threshold=0.0, n_samples=n)
            gate_verdict = gate.verdict

        if mean_delta == 0.0 and (checked_sigma is None or checked_sigma == 0.0):
            verdict = "no_effect"
        elif gate_verdict == "inconclusive":
            verdict = "inconclusive"
        elif mean_delta > 0.0:
            if not loo_stable or (deflated_sg is not None and deflated_sg <= 0.0):
                verdict = "inconclusive"
            else:
                verdict = "improved"
        elif mean_delta < 0.0:
            verdict = "regressed" if loo_stable else "inconclusive"
        else:
            verdict = "no_effect"

    return PanelSummary(
        n_items=n,
        mean_baseline=mean_base,
        mean_candidate=mean_cand,
        mean_delta=mean_delta,
        median_delta=median_delta,
        deltas=deltas,
        item_ids=ids,
        n_positive=n_pos,
        n_negative=n_neg,
        n_zero=n_zero,
        mean_driven_by=mean_driven_by,
        top_contributor_share=top_share,
        loo_sign_stable=loo_stable,
        loo_min_mean=loo_min,
        loo_max_mean=loo_max,
        floor=checked_floor,
        floor_violations=floor_violations,
        deflated_mean_delta_dist_free=deflated_df,
        deflated_mean_delta_subgaussian=deflated_sg,
        exposure_label=exposure_label,
        can_claim_generalization=can_claim_gen,
        verdict=verdict,
        min_power_n=req_n,
        exposed_items=exposed_items,
        effective_selection_k=effective_k,
    )


# -------------------------------------------- Section 2: Generator-vs-Selector & Best-of-K Bounds


@dataclass(frozen=True)
class BestOfKSampleSandwich:
    """Exact two-sided Best-of-K hit-rate sample-complexity sandwich:
    ``((1 - p) / p) ln(1 / delta) <= K* <= (1 / p) ln(1 / delta)``."""

    hit_prob: float
    delta: float
    lower: float
    k_star: float
    upper: float
    k_min: int

    def to_json(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "hit_prob": self.hit_prob,
            "k_min": self.k_min,
            "k_star": self.k_star,
            "lower": self.lower,
            "upper": self.upper,
        }


def best_of_k_sample_sandwich(hit_prob: float, delta: float) -> BestOfKSampleSandwich:
    """Compute exact Best-of-K hit-rate sample complexity ``K* = ln(1/delta) / (-ln(1-p))``,
    its two-sided sandwich ``((1-p)/p) ln(1/delta) <= K* <= (1/p) ln(1/delta)``, and
    ``ceil(K*)``."""
    p = _open_unit_float(hit_prob, "hit_prob")
    d = _open_unit_float(delta, "delta")

    log_inv_d = -math.log(d)
    neg_log_1mp = -math.log1p(-p)
    k_star = log_inv_d / neg_log_1mp
    upper = log_inv_d / p
    lower = upper * (1.0 - p)
    if not (math.isfinite(k_star) and math.isfinite(lower) and math.isfinite(upper)):
        raise EvalError(
            f"Best-of-K sample complexity overflows float64 for hit_prob={p!r}, delta={d!r}",
            code="eval.invalid",
        )
    # Guard 1-ULP boundary ordering
    lower = min(lower, k_star)
    upper = max(upper, k_star)

    log_d = math.log(d)
    log_1mp = math.log1p(-p)
    k_min = max(1, math.ceil(k_star))
    if k_min < (1 << 52):
        while k_min > 1 and (k_min - 1) * log_1mp <= log_d:
            k_min -= 1
        while k_min * log_1mp > log_d:
            k_min += 1
    else:
        kf = float(k_min)
        while math.isfinite(kf) and kf * log_1mp > log_d:
            kf = math.nextafter(kf, math.inf)
        if not math.isfinite(kf):
            raise EvalError(
                f"Best-of-K integer threshold overflows float64 for hit_prob={p!r}, delta={d!r}",
                code="eval.invalid",
            )
        k_min = int(kf)

    return BestOfKSampleSandwich(
        hit_prob=p,
        delta=d,
        lower=_canonical_zero(lower),
        k_star=_canonical_zero(k_star),
        upper=_canonical_zero(upper),
        k_min=k_min,
    )


def best_of_k_diminishing_returns_ceiling(k: int, mu_k_plus_1: float = 1.0) -> float:
    """Exact Best-of-K marginal gain ceiling ``g(K) <= mu(K + 1) / (K + 1)`` for ``K >= 0``."""
    kk = _int_value(k, "k", min_value=0, float_safe=True)
    mu = _nonneg_float(mu_k_plus_1, "mu_k_plus_1")
    denom = float(kk) + 1.0
    if not math.isfinite(denom):
        raise EvalError(f"k + 1 overflows float64 for k={kk!r}", code="eval.invalid")
    return _canonical_zero(mu / denom)


@dataclass(frozen=True)
class SolvabilityCaptureSummary:
    """Generator-ceiling vs. selector-regret decomposition and conditional selector capture."""

    n_items: int
    threshold: float
    max_score: float
    n_solvable: int
    n_solvable_with_spread: int
    solvability_rate: float
    solvable_item_ids: tuple[str, ...]
    mean_oracle: float
    mean_selected: float
    mean_random: float
    total_shortfall: float
    generator_ceiling_gap: float
    selector_regret: float
    generator_spread: float
    selector_lift: float
    conditional_capture_mean: float | None
    conditional_capture_pooled: float | None
    scorer_eps: float | None
    noisy_scorer_regret_ceiling: float | None
    strict_identification_margin: float | None
    diagnosis: SolvabilityDiagnosis

    def to_json(self) -> dict[str, Any]:
        return {
            "conditional_capture_mean": self.conditional_capture_mean,
            "conditional_capture_pooled": self.conditional_capture_pooled,
            "diagnosis": self.diagnosis,
            "generator_ceiling_gap": self.generator_ceiling_gap,
            "generator_spread": self.generator_spread,
            "max_score": self.max_score,
            "mean_oracle": self.mean_oracle,
            "mean_random": self.mean_random,
            "mean_selected": self.mean_selected,
            "n_items": self.n_items,
            "n_solvable": self.n_solvable,
            "n_solvable_with_spread": self.n_solvable_with_spread,
            "noisy_scorer_regret_ceiling": self.noisy_scorer_regret_ceiling,
            "scorer_eps": self.scorer_eps,
            "selector_lift": self.selector_lift,
            "selector_regret": self.selector_regret,
            "solvability_rate": self.solvability_rate,
            "solvable_item_ids": list(self.solvable_item_ids),
            "strict_identification_margin": self.strict_identification_margin,
            "threshold": self.threshold,
            "total_shortfall": self.total_shortfall,
        }


def summarize_solvability_and_capture(
    oracle_scores: Sequence[float],
    selected_scores: Sequence[float],
    random_scores: Sequence[float],
    *,
    threshold: float,
    item_ids: Sequence[str] | None = None,
    max_score: float = 1.0,
    scorer_eps: float | None = None,
) -> SolvabilityCaptureSummary:
    """Decompose Best-of-K performance into generator ceiling gap, selector regret,
    generator spread, conditional selector capture, and noisy-scorer 2*eps bounds."""
    oracle = _float_sequence(oracle_scores, "oracle_scores", non_empty=True)
    selected = _float_sequence(selected_scores, "selected_scores", non_empty=True)
    random = _float_sequence(random_scores, "random_scores", non_empty=True)
    n = len(oracle)
    if len(selected) != n or len(random) != n:
        raise EvalError(
            f"oracle_scores ({n}), selected_scores ({len(selected)}), and random_scores "
            f"({len(random)}) must have equal length",
            code="eval.invalid",
        )
    thresh = _finite_float(threshold, "threshold")
    m_score = _finite_float(max_score, "max_score")
    eps = None if scorer_eps is None else _nonneg_float(scorer_eps, "scorer_eps")
    ids = _check_item_ids(item_ids, n)

    # Enforce exact barrier hypotheses: selected_i <= oracle_i <= max_score and random_i <= oracle_i
    for i, (o, s, r) in enumerate(zip(oracle, selected, random, strict=True)):
        if o > m_score:
            raise EvalError(
                f"oracle_scores[{i}]={o!r} exceeds max_score={m_score!r}",
                code="eval.invalid",
            )
        if s > o:
            raise EvalError(
                f"selected_scores[{i}]={s!r} exceeds oracle_scores[{i}]={o!r}",
                code="eval.invalid",
            )
        if r > o:
            raise EvalError(
                f"random_scores[{i}]={r!r} exceeds oracle_scores[{i}]={o!r}",
                code="eval.invalid",
            )

    mean_o = _exact_mean(oracle)
    mean_s = _exact_mean(selected)
    mean_r = _exact_mean(random)

    raw_gen_gap = m_score - mean_o
    raw_sel_regret = mean_o - mean_s
    raw_total_shortfall = m_score - mean_s
    raw_gen_spread = mean_o - mean_r
    raw_sel_lift = mean_s - mean_r
    if not all(
        math.isfinite(v)
        for v in (raw_gen_gap, raw_sel_regret, raw_total_shortfall, raw_gen_spread, raw_sel_lift)
    ):
        raise EvalError(
            "solvability/capture decomposition overflowed float64",
            code="eval.invalid",
        )

    gen_gap = _canonical_zero(max(0.0, raw_gen_gap))
    sel_regret = _canonical_zero(max(0.0, raw_sel_regret))
    total_shortfall = _canonical_zero(max(0.0, raw_total_shortfall))
    gen_spread = _canonical_zero(max(0.0, raw_gen_spread))
    sel_lift = _canonical_zero(min(gen_spread, raw_sel_lift))

    solvable_indices = [i for i, o in enumerate(oracle) if o >= thresh]
    n_solvable = len(solvable_indices)
    solv_ids = tuple(ids[i] for i in solvable_indices)
    solv_rate = _canonical_zero(n_solvable / n)

    per_item_captures: list[float] = []
    for i in solvable_indices:
        spread_i = oracle[i] - random[i]
        if not math.isfinite(spread_i):
            raise EvalError(
                f"oracle_scores[{i}] - random_scores[{i}] overflowed float64",
                code="eval.invalid",
            )
        if spread_i > 0.0:
            lift_i = selected[i] - random[i]
            if not math.isfinite(lift_i):
                raise EvalError(
                    f"selected_scores[{i}] - random_scores[{i}] overflowed float64",
                    code="eval.invalid",
                )
            cap_i = lift_i / spread_i
            if not math.isfinite(cap_i):
                raise EvalError(
                    f"conditional capture for item {i} overflowed float64",
                    code="eval.invalid",
                )
            per_item_captures.append(_canonical_zero(cap_i))

    n_solv_spread = len(per_item_captures)
    cap_mean = _exact_mean(per_item_captures) if per_item_captures else None

    cap_pooled: float | None = None
    if n_solvable > 0:
        solv_o = _exact_mean([oracle[i] for i in solvable_indices])
        solv_s = _exact_mean([selected[i] for i in solvable_indices])
        solv_r = _exact_mean([random[i] for i in solvable_indices])
        solv_spread = solv_o - solv_r
        if not math.isfinite(solv_spread):
            raise EvalError(
                "pooled solvable generator spread overflowed float64",
                code="eval.invalid",
            )
        if solv_spread > 0.0:
            solv_lift = solv_s - solv_r
            if not math.isfinite(solv_lift):
                raise EvalError(
                    "pooled solvable selector lift overflowed float64",
                    code="eval.invalid",
                )
            raw_cap_pooled = solv_lift / solv_spread
            if not math.isfinite(raw_cap_pooled):
                raise EvalError(
                    "conditional_capture_pooled overflowed float64",
                    code="eval.invalid",
                )
            cap_pooled = _canonical_zero(raw_cap_pooled)

    if eps is not None:
        two_eps = 2.0 * eps
        if not math.isfinite(two_eps):
            raise EvalError(
                f"2 * scorer_eps overflowed float64 for scorer_eps={eps!r}",
                code="eval.invalid",
            )
        noisy_bound: float | None = _canonical_zero(two_eps)
        ident_margin: float | None = _canonical_zero(two_eps)
    else:
        noisy_bound = None
        ident_margin = None

    # Actionable diagnosis
    if n_solvable == 0:
        diagnosis: SolvabilityDiagnosis = "no_solvable_cases"
    elif cap_pooled is not None and cap_pooled >= 0.9 and gen_gap <= 0.1 * max(1.0, abs(m_score)):
        diagnosis = "selector_saturated"
    elif gen_gap > sel_regret:
        diagnosis = "generator_bottlenecked"
    elif sel_regret > 0.0 and (cap_pooled is None or cap_pooled < 0.9):
        diagnosis = "selector_bottlenecked"
    else:
        diagnosis = "selector_saturated"

    return SolvabilityCaptureSummary(
        n_items=n,
        threshold=thresh,
        max_score=m_score,
        n_solvable=n_solvable,
        n_solvable_with_spread=n_solv_spread,
        solvability_rate=solv_rate,
        solvable_item_ids=solv_ids,
        mean_oracle=mean_o,
        mean_selected=mean_s,
        mean_random=mean_r,
        total_shortfall=total_shortfall,
        generator_ceiling_gap=gen_gap,
        selector_regret=sel_regret,
        generator_spread=gen_spread,
        selector_lift=sel_lift,
        conditional_capture_mean=cap_mean,
        conditional_capture_pooled=cap_pooled,
        scorer_eps=eps,
        noisy_scorer_regret_ceiling=noisy_bound,
        strict_identification_margin=ident_margin,
        diagnosis=diagnosis,
    )


# --------------------------------------------------------------- Section 3: Calibration Audit


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return exact 1-based mid-ranks for ``values`` in ``O(n log n)``."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = values[order[i]]
        while j < n and values[order[j]] == vi:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _exact_auroc(confidences: Sequence[float], outcomes: Sequence[float]) -> float | None:
    """Exact Mann-Whitney AUROC with 0.5 ties for binary {0, 1} outcomes, else None."""
    if any(y not in (0.0, 1.0) for y in outcomes):
        return None
    n_pos = sum(1 for y in outcomes if y == 1.0)
    n_neg = len(outcomes) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(confidences)
    rank_sum_pos = math.fsum(r for r, y in zip(ranks, outcomes, strict=True) if y == 1.0)
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / (n_pos * n_neg)
    return _canonical_zero(min(1.0, max(0.0, auroc)))


def _exact_spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Exact Spearman rank correlation using mid-ranks; returns None if degenerate."""
    n = len(xs)
    if n < 2:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = _exact_mean(rx)
    my = _exact_mean(ry)
    dx = [r - mx for r in rx]
    dy = [r - my for r in ry]
    ss_x = math.fsum(d * d for d in dx)
    ss_y = math.fsum(d * d for d in dy)
    if ss_x == 0.0 or ss_y == 0.0:
        return None
    num = math.fsum(a * b for a, b in zip(dx, dy, strict=True))
    denom = math.sqrt(ss_x) * math.sqrt(ss_y)
    if denom == 0.0:
        return None
    rho = num / denom
    return _canonical_zero(min(1.0, max(-1.0, rho)))


def _exact_ece(confidences: Sequence[float], outcomes: Sequence[float], n_bins: int) -> float:
    """Exact equal-width Expected Calibration Error on [0, 1] with ``n_bins`` bins."""
    n = len(confidences)
    bins: dict[int, tuple[list[float], list[float]]] = {}
    for c, y in zip(confidences, outcomes, strict=True):
        idx = min(n_bins - 1, int(c * n_bins))
        bucket = bins.get(idx)
        if bucket is None:
            bins[idx] = ([c], [y])
        else:
            bucket[0].append(c)
            bucket[1].append(y)
    terms = [
        (len(cs) / n) * abs(_exact_mean(cs) - _exact_mean(ys))
        for cs, ys in (bins[idx] for idx in sorted(bins))
    ]
    return _canonical_zero(math.fsum(terms))


@dataclass(frozen=True)
class CalibrationPanelResult:
    """Per-panel calibration, discrimination, and nuisance-correlation summary."""

    panel_name: str
    n_items: int
    auroc: float | None
    spearman: float | None
    mae: float
    ece: float
    nuisance_spearman: Mapping[str, float | None]

    def to_json(self) -> dict[str, Any]:
        return {
            "auroc": self.auroc,
            "ece": self.ece,
            "mae": self.mae,
            "n_items": self.n_items,
            "nuisance_spearman": dict(self.nuisance_spearman),
            "panel_name": self.panel_name,
            "spearman": self.spearman,
        }


@dataclass(frozen=True)
class CalibrationClaimSummary:
    """Multi-panel calibration report covering every evaluated panel without cherry-picking."""

    method: Literal["empirical", "conformal"]
    n_bins: int
    panels: Mapping[str, CalibrationPanelResult]
    panel_names: tuple[str, ...]
    n_panels: int
    worst_ece: float
    worst_mae: float
    min_auroc: float | None
    max_abs_nuisance_spearman: float | None
    nuisance_confounded: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "max_abs_nuisance_spearman": self.max_abs_nuisance_spearman,
            "method": self.method,
            "min_auroc": self.min_auroc,
            "n_bins": self.n_bins,
            "n_panels": self.n_panels,
            "nuisance_confounded": self.nuisance_confounded,
            "panel_names": list(self.panel_names),
            "panels": {k: v.to_json() for k, v in self.panels.items()},
            "worst_ece": self.worst_ece,
            "worst_mae": self.worst_mae,
        }


def summarize_calibration(
    panels: Mapping[str, Mapping[str, Any]],
    *,
    n_bins: int = 10,
    method: Literal["empirical", "conformal"] = "empirical",
    calibration_n: int | None = None,
    conformal_verified: bool = False,
) -> CalibrationClaimSummary:
    """Audit calibration across ALL evaluated panels, computing AUROC, Spearman, MAE, ECE,
    and per-nuisance Spearman correlations while refusing unverified or small-N conformal claims."""
    code = "eval.calibration_invalid"
    if not isinstance(panels, Mapping) or not panels:
        raise EvalError("panels must be a non-empty mapping of panel data", code=code)
    bins = _int_value(n_bins, "n_bins", min_value=1, max_value=_MAX_CALIBRATION_BINS, code=code)
    if method not in ("empirical", "conformal"):
        raise EvalError(
            f"method must be 'empirical' or 'conformal', got {method!r}",
            code=code,
        )
    if not isinstance(conformal_verified, bool):
        raise EvalError(
            f"conformal_verified must be a bool, got {type(conformal_verified).__name__}",
            code=code,
        )
    cal_n = (
        None
        if calibration_n is None
        else _int_value(calibration_n, "calibration_n", min_value=1, code=code)
    )

    if method == "conformal":
        if not conformal_verified:
            raise EvalError(
                "method='conformal' requires verified conformal calibration "
                "(pass conformal_verified=True only after verifying exchangeability/coverage)",
                code=code,
                hint="use method='empirical' for unverified or ad-hoc calibration adjustments",
            )
        if cal_n is not None and cal_n < 10:
            raise EvalError(
                f"method='conformal' requires calibration sample size >= 10, got {cal_n}",
                code=code,
                hint="use method='empirical' when calibration sample size < 10",
            )

    for raw_name in panels:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise EvalError(
                f"panel names must be non-empty str, got {raw_name!r}",
                code=code,
            )

    panel_results: dict[str, CalibrationPanelResult] = {}
    all_nuisance_abs: list[float] = []

    for name in sorted(panels):
        spec = panels[name]
        if not isinstance(spec, Mapping):
            raise EvalError(
                f"panels[{name!r}] must be a mapping with 'confidences' and 'outcomes'",
                code=code,
            )
        if "confidences" not in spec or "outcomes" not in spec:
            raise EvalError(
                f"panels[{name!r}] must contain 'confidences' and 'outcomes' keys",
                code=code,
            )
        confs = _float_sequence(
            spec["confidences"], f"panels[{name!r}]['confidences']", non_empty=True, code=code
        )
        outs = _float_sequence(
            spec["outcomes"], f"panels[{name!r}]['outcomes']", non_empty=True, code=code
        )
        n = len(confs)
        if len(outs) != n:
            raise EvalError(
                f"panels[{name!r}] confidences ({n}) and outcomes ({len(outs)}) length mismatch",
                code=code,
            )
        if method == "conformal" and cal_n is None and n < 10:
            raise EvalError(
                f"method='conformal' requires sample size >= 10 on every panel; "
                f"panel {name!r} has n={n}",
                code=code,
                hint="use method='empirical' for small-sample offsets",
            )
        for i, c in enumerate(confs):
            if not (0.0 <= c <= 1.0):
                raise EvalError(
                    f"panels[{name!r}]['confidences'][{i}]={c!r} must lie in [0, 1]",
                    code=code,
                )
        for i, y in enumerate(outs):
            if not (0.0 <= y <= 1.0):
                raise EvalError(
                    f"panels[{name!r}]['outcomes'][{i}]={y!r} must lie in [0, 1]",
                    code=code,
                )

        raw_nuisances = spec.get("nuisances")
        nuis_map: dict[str, float | None] = {}
        if raw_nuisances is not None:
            if not isinstance(raw_nuisances, Mapping):
                raise EvalError(
                    f"panels[{name!r}]['nuisances'] must be a mapping when provided",
                    code=code,
                )
            for raw_n_name in raw_nuisances:
                if not isinstance(raw_n_name, str) or not raw_n_name.strip():
                    raise EvalError(
                        f"panels[{name!r}] nuisance key must be non-empty str, got {raw_n_name!r}",
                        code=code,
                    )
            for n_name in sorted(raw_nuisances):
                n_vals = _float_sequence(
                    raw_nuisances[n_name],
                    f"panels[{name!r}]['nuisances'][{n_name!r}]",
                    non_empty=True,
                    code=code,
                )
                if len(n_vals) != n:
                    raise EvalError(
                        f"panels[{name!r}] nuisance {n_name!r} length ({len(n_vals)}) "
                        f"must equal panel size ({n})",
                        code=code,
                    )
                rho_n = _exact_spearman(confs, n_vals)
                nuis_map[n_name] = rho_n
                if rho_n is not None:
                    all_nuisance_abs.append(abs(rho_n))

        auroc = _exact_auroc(confs, outs)
        spearman = _exact_spearman(confs, outs)
        mae = _canonical_zero(math.fsum(abs(c - y) for c, y in zip(confs, outs, strict=True)) / n)
        ece = _exact_ece(confs, outs, bins)
        panel_results[name] = CalibrationPanelResult(
            panel_name=name,
            n_items=n,
            auroc=auroc,
            spearman=spearman,
            mae=mae,
            ece=ece,
            nuisance_spearman=MappingProxyType(nuis_map),
        )

    names = tuple(panel_results)
    worst_ece = max(r.ece for r in panel_results.values())
    worst_mae = max(r.mae for r in panel_results.values())
    defined_aurocs = [r.auroc for r in panel_results.values() if r.auroc is not None]
    min_auroc = min(defined_aurocs) if defined_aurocs else None
    max_abs_nuis = max(all_nuisance_abs) if all_nuisance_abs else None
    nuis_confounded = max_abs_nuis is not None and max_abs_nuis >= 0.5

    return CalibrationClaimSummary(
        method=method,
        n_bins=bins,
        panels=MappingProxyType(panel_results),
        panel_names=names,
        n_panels=len(names),
        worst_ece=worst_ece,
        worst_mae=worst_mae,
        min_auroc=min_auroc,
        max_abs_nuisance_spearman=max_abs_nuis,
        nuisance_confounded=nuis_confounded,
    )
