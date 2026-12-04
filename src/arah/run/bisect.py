"""Behavioral ``git-bisect`` over linear commit chains and the ``HIST`` commit DAG
(``arah.run.bisect``).

Pinpoints the exact first culprit commit where model behavior regressed in ``O(log N)`` commit
evaluations using paired anytime-valid e-processes (:func:`~arah.eval.sequential.grapa_eprocess` /
:func:`~arah.eval.sequential.paired_eb_eprocess`) with Bonferroni multiplicity control
``alpha / ceil(log2(len(chain)))`` so overall ``FWER <= alpha``, and emits a replayable
``regression_contract_spec``.

Off-POSIX safe: never eagerly imports ``arah.store`` or ``fcntl``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah._canonical import canonical_digest
from arah.errors import ArahError, EvalError, RunnerError
from arah.eval.sequential import grapa_eprocess, paired_eb_eprocess

if TYPE_CHECKING:
    from arah.store.repo import Store

__all__ = [
    "BisectResult",
    "BisectStep",
    "NoisyBisectBudgetReport",
    "bisect_regression",
    "bisect_store_commits",
    "noisy_bisect_budget",
]

_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _invalid(
    message: str, *, code: str = "run.bisect_invalid", hint: str | None = None
) -> RunnerError:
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


def _open_unit_float(value: object, name: str) -> float:
    out = _finite_float(value, name)
    if not (0.0 < out < 1.0):
        raise _invalid(f"{name} must lie strictly in (0, 1), got {out!r}")
    return out


def _int_value(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be an int, got {type(value).__name__}")
    n = int(value)
    if min_value is not None and n < min_value:
        raise _invalid(f"{name} must be >= {min_value}, got {n}")
    return n


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty str, got {value!r}")
    return value


def _validate_scores(values: object, name: str, *, expected_len: int | None = None) -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise _invalid(
            f"{name} must return a 1-D sequence of finite numbers, got {type(values).__name__}"
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise _invalid(f"{name} must be 1-D, got {values.ndim}-D ndarray")
    out = [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not out:
        raise _invalid(f"{name} must be non-empty")
    if expected_len is not None and len(out) != expected_len:
        raise _invalid(
            f"{name} length ({len(out)}) must match good_commit scores length ({expected_len})"
        )
    return out


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canon_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canon_zero(math.fsum(xs) / len(xs))


def _finite_e_cap(e_val: float) -> float:
    if math.isfinite(e_val):
        return _canon_zero(max(0.0, e_val))
    return sys.float_info.max


# --------------------------------------------------------------------------- Dataclasses


@dataclass(frozen=True)
class BisectStep:
    """One paired anytime-valid e-process evaluation during behavioral bisect."""

    commit_id: str
    n_obs: int
    e_value: float
    degraded: bool
    mean_delta: float

    def to_json(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "degraded": self.degraded,
            "e_value": self.e_value,
            "mean_delta": self.mean_delta,
            "n_obs": self.n_obs,
        }


@dataclass(frozen=True)
class BisectResult:
    """Result of behavioral ``git-bisect`` with replayable regression contract specification."""

    good_commit: str
    bad_commit: str
    culprit_commit: str
    parent_of_culprit: str
    steps: tuple[BisectStep, ...]
    n_commits_in_range: int
    alpha: float
    regression_contract_spec: Mapping[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "bad_commit": self.bad_commit,
            "culprit_commit": self.culprit_commit,
            "good_commit": self.good_commit,
            "n_commits_in_range": self.n_commits_in_range,
            "parent_of_culprit": self.parent_of_culprit,
            "regression_contract_spec": dict(self.regression_contract_spec),
            "steps": [s.to_json() for s in self.steps],
        }


# --------------------------------------------------------------------------- Bisect engine


def bisect_regression(
    commit_chain: Sequence[str],
    eval_commit_fn: Callable[[str], Sequence[float]],
    *,
    alpha: float = 0.05,
    low: float = -1.0,
    high: float = 1.0,
    min_degradation: float = 0.0,
    method: Literal["grapa", "empirical_bernstein"] = "grapa",
    higher_is_better: bool = True,
) -> BisectResult:
    """Binary-search an ancestor-to-descendant ``commit_chain`` in ``O(log N)`` evaluations to
    pinpoint the exact first culprit commit where behavior regressed.

    Uses paired anytime-valid :func:`~arah.eval.sequential.grapa_eprocess` or
    :func:`~arah.eval.sequential.paired_eb_eprocess` at Bonferroni-adjusted level
    ``alpha / max(1, ceil(log2(len(commit_chain))))`` so overall ``FWER <= alpha``.
    """
    if isinstance(commit_chain, str | bytes) or not isinstance(commit_chain, Sequence):
        raise _invalid(
            "commit_chain must be a sequence of commit id strings, "
            f"got {type(commit_chain).__name__}"
        )
    chain = [_nonempty_str(c, f"commit_chain[{i}]") for i, c in enumerate(commit_chain)]
    n_commits = len(chain)
    if n_commits < 2:
        raise _invalid(
            f"commit_chain must contain at least 2 commits (good and bad), got {n_commits}"
        )
    if len(set(chain)) != n_commits:
        raise _invalid("commit_chain must not contain duplicate commit ids")
    if not callable(eval_commit_fn):
        raise _invalid(f"eval_commit_fn must be callable, got {type(eval_commit_fn).__name__}")

    a = _open_unit_float(alpha, "alpha")
    lo_b = _finite_float(low, "low")
    hi_b = _finite_float(high, "high")
    min_deg = _finite_float(min_degradation, "min_degradation")
    if not (lo_b < min_deg < hi_b):
        raise _invalid(
            f"bounds must satisfy low < min_degradation < high, got "
            f"low={lo_b!r}, min_degradation={min_deg!r}, high={hi_b!r}"
        )
    if not math.isfinite(hi_b - lo_b):
        raise _invalid(f"high - low overflows float64 for [{lo_b!r}, {hi_b!r}]")
    if method not in ("grapa", "empirical_bernstein"):
        raise _invalid(f"method must be 'grapa' or 'empirical_bernstein', got {method!r}")
    if not isinstance(higher_is_better, bool):
        raise _invalid(f"higher_is_better must be a bool, got {type(higher_is_better).__name__}")

    n_bonf = max(1, math.ceil(math.log2(n_commits)))
    step_alpha = a / n_bonf
    if not (0.0 < step_alpha < 1.0) or not math.isfinite(1.0 / step_alpha):
        raise _invalid(
            f"Bonferroni step_alpha underflowed or threshold overflowed for alpha={a!r}, "
            f"len={n_commits}"
        )

    runner = grapa_eprocess if method == "grapa" else paired_eb_eprocess

    good_commit = chain[0]
    bad_commit = chain[-1]
    good_scores = _validate_scores(eval_commit_fn(good_commit), f"eval_commit_fn({good_commit!r})")
    n_obs = len(good_scores)

    steps: list[BisectStep] = []
    step_by_idx: dict[int, BisectStep] = {}

    def _probe(idx: int) -> BisectStep:
        if idx in step_by_idx:
            return step_by_idx[idx]
        cid = chain[idx]
        cand_scores = _validate_scores(
            eval_commit_fn(cid), f"eval_commit_fn({cid!r})", expected_len=n_obs
        )
        deltas: list[float] = []
        for i, (g_s, c_s) in enumerate(zip(good_scores, cand_scores, strict=True)):
            d = _canon_zero((g_s - c_s) if higher_is_better else (c_s - g_s))
            if not math.isfinite(d):
                raise _invalid(
                    f"paired degradation overflowed float64 at item {i} for commit {cid!r}"
                )
            if not (lo_b <= d <= hi_b):
                raise _invalid(
                    f"paired degradation {d!r} at item {i} for commit {cid!r} lies outside "
                    f"declared bounds [{lo_b!r}, {hi_b!r}]",
                    code="run.bisect_bounds",
                )
            deltas.append(d)

        try:
            eproc = runner(deltas, alpha=step_alpha, mu0=min_deg, low=lo_b, high=hi_b)
        except EvalError as exc:
            raise _invalid(f"e-process evaluation failed on commit {cid!r}: {exc}") from exc

        mean_delta = _exact_mean(deltas)
        e_val = _finite_e_cap(eproc.max_e_value)
        degraded = eproc.rejected and (mean_delta > min_deg)
        step = BisectStep(
            commit_id=cid,
            n_obs=n_obs,
            e_value=e_val,
            degraded=degraded,
            mean_delta=mean_delta,
        )
        steps.append(step)
        step_by_idx[idx] = step
        return step

    # Endpoint verification: bad_commit must actually exhibit a statistically significant regression
    bad_step = _probe(n_commits - 1)
    if not bad_step.degraded:
        raise _invalid(
            f"bad_commit {bad_commit!r} does not exhibit a statistically significant degradation "
            f"relative to good_commit {good_commit!r} at step_alpha={step_alpha:.6g} "
            f"(e_value={bad_step.e_value:.6g}, mean_delta={bad_step.mean_delta:.6g})",
            code="run.bisect_no_regression",
            hint="confirm the regression panel and [low, high] bounds before bisecting",
        )

    # Binary search invariant: chain[lo] is good (not degraded), chain[hi] is bad (degraded)
    lo = 0
    hi = n_commits - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        mid_step = _probe(mid)
        if mid_step.degraded:
            hi = mid
        else:
            lo = mid

    culprit_commit = chain[hi]
    parent_of_culprit = chain[lo]
    culprit_step = step_by_idx[hi]

    threshold = _canon_zero(1.0 / step_alpha)
    contract_spec = MappingProxyType(
        {
            "alpha": a,
            "bad_commit": bad_commit,
            "culprit_commit": culprit_commit,
            "e_value": culprit_step.e_value,
            "good_commit": good_commit,
            "higher_is_better": higher_is_better,
            "high": hi_b,
            "low": lo_b,
            "mean_delta": culprit_step.mean_delta,
            "method": method,
            "min_degradation": min_deg,
            "n_commits_in_range": n_commits,
            "n_obs": culprit_step.n_obs,
            "parent_of_culprit": parent_of_culprit,
            "step_alpha": _canon_zero(step_alpha),
            "threshold": threshold,
            "version": "arah-regression-contract-v1",
        }
    )

    return BisectResult(
        good_commit=good_commit,
        bad_commit=bad_commit,
        culprit_commit=culprit_commit,
        parent_of_culprit=parent_of_culprit,
        steps=tuple(steps),
        n_commits_in_range=n_commits,
        alpha=a,
        regression_contract_spec=contract_spec,
    )


def bisect_store_commits(
    store: Store,
    good_commit: str,
    bad_commit: str,
    eval_commit_fn: Callable[[str], Sequence[float]],
    *,
    alpha: float = 0.05,
    low: float = -1.0,
    high: float = 1.0,
    min_degradation: float = 0.0,
    method: Literal["grapa", "empirical_bernstein"] = "grapa",
    higher_is_better: bool = True,
    max_depth: int = 100_000,
) -> BisectResult:
    """Extract the first-parent commit path from ``good_commit`` to ``bad_commit`` in ``store``
    (``HIST``) and run :func:`bisect_regression` on it.

    Interacts lazily with ``store`` without importing ``arah.store`` at module load time.
    """
    if not (callable(getattr(store, "resolve", None)) and callable(getattr(store, "commit", None))):
        raise _invalid(
            "store must be an arah Store (with resolve and commit methods), "
            f"got {type(store).__name__}",
            code="run.store",
        )
    good_rev = _nonempty_str(good_commit, "good_commit")
    bad_rev = _nonempty_str(bad_commit, "bad_commit")
    depth_cap = _int_value(max_depth, "max_depth", min_value=1)

    try:
        good_oid = store.resolve(good_rev)
        bad_oid = store.resolve(bad_rev)
    except ArahError as exc:
        raise _invalid(
            f"failed to resolve commit revision in store: {exc}", code="run.bisect_store"
        ) from exc

    if good_oid == bad_oid:
        raise _invalid(
            f"good_commit ({good_rev!r}) and bad_commit ({bad_rev!r}) resolve to "
            f"the same commit {good_oid}",
            code="run.bisect_invalid",
        )

    reverse_chain: list[str] = []
    visited: set[str] = set()
    cur: str | None = bad_oid
    found_good = False

    while cur is not None:
        if cur in visited:
            raise _invalid(
                f"cycle detected in commit parent graph at {cur!r}",
                code="run.bisect_store",
            )
        if len(reverse_chain) >= depth_cap:
            raise _invalid(
                f"commit path exceeded max_depth={depth_cap} without reaching {good_oid!r}",
                code="run.bisect_store",
            )
        visited.add(cur)
        reverse_chain.append(cur)
        if cur == good_oid:
            found_good = True
            break
        try:
            commit_obj = store.commit(cur)
        except ArahError as exc:
            raise _invalid(
                f"failed to read commit {cur!r} from store: {exc}", code="run.bisect_store"
            ) from exc
        parents = getattr(commit_obj, "parents", ())
        cur = parents[0] if parents else None

    if not found_good:
        raise _invalid(
            f"good_commit {good_oid!r} is not a first-parent ancestor of bad_commit {bad_oid!r}",
            code="run.bisect_not_ancestor",
        )

    chain = list(reversed(reverse_chain))
    return bisect_regression(
        chain,
        eval_commit_fn,
        alpha=alpha,
        low=low,
        high=high,
        min_degradation=min_degradation,
        method=method,
        higher_is_better=higher_is_better,
    )


# --------------------------------------------------------------------------- Noisy bisect budget


_NOISY_BISECT_VERSION = "arah-noisy-bisect-budget-v1"


def _safe_ceil_samples(inv_snr: float, log_factor: float) -> int:
    """Compute ``max(1, ceil(2 * inv_snr^2 * log_factor))`` without float64 overflow."""
    if log_factor <= 0.0:
        return 1
    log_m = math.log(2.0) + 2.0 * math.log(inv_snr) + math.log(log_factor)
    if log_m < 700.0:
        val = 2.0 * (inv_snr * inv_snr) * log_factor
        if math.isfinite(val):
            return max(1, math.ceil(val))
    exact = Fraction(2) * (Fraction(inv_snr) ** 2) * Fraction(log_factor)
    return max(1, math.ceil(exact))


@dataclass(frozen=True)
class NoisyBisectBudgetReport:
    """Exact query and sample budget for noisy binary search over ``N`` ordered candidates."""

    num_candidates: int
    bisect_depth: int
    alpha: float
    per_step_alpha: float
    effect_size: float
    noise_std: float
    two_sided: bool
    eprocess_anytime: bool
    samples_per_step: int
    total_samples_budget: int
    snr_per_sample: float
    quadratic_log_u: float
    quadratic_log_lower_bound: float
    naive_linear_scan_samples: int
    speedup_vs_linear_scan: float
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "bisect_depth": self.bisect_depth,
            "digest": self.digest,
            "effect_size": self.effect_size,
            "eprocess_anytime": self.eprocess_anytime,
            "naive_linear_scan_samples": self.naive_linear_scan_samples,
            "noise_std": self.noise_std,
            "num_candidates": self.num_candidates,
            "per_step_alpha": self.per_step_alpha,
            "quadratic_log_lower_bound": self.quadratic_log_lower_bound,
            "quadratic_log_u": self.quadratic_log_u,
            "samples_per_step": self.samples_per_step,
            "snr_per_sample": self.snr_per_sample,
            "speedup_vs_linear_scan": self.speedup_vs_linear_scan,
            "total_samples_budget": self.total_samples_budget,
            "two_sided": self.two_sided,
        }


def noisy_bisect_budget(
    num_candidates: int,
    effect_size: float,
    noise_std: float,
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
    eprocess_anytime: bool = False,
) -> NoisyBisectBudgetReport:
    """Compute exact sample complexity for noisy binary search over ``N >= 2`` ordered commits.

    * Exact depth ``k = ceil(log2(N))`` via integer bit length ``(N - 1).bit_length()``.
    * Union-bound per-step error ``delta_step = alpha / k``.
    * Verifies the sub-Gaussian / e-process quadratic log lower bound ``ln(1 + u) >= u - u^2``
      at normalized fraction ``u = min(0.5, 0.5 * min(1, effect_size / noise_std)) in (0, 0.5]``.
    * Sizes per-step samples via ``ceil(2 * (noise_std / effect_size)^2 * log_factor)`` with
      optional anytime-valid e-process iterated-log surcharge when ``eprocess_anytime=True``,
      and compares against a union-bounded naive linear scan over all ``N - 1`` candidates.
    """
    n = _int_value(num_candidates, "num_candidates", min_value=2)
    delta_eff = _finite_float(effect_size, "effect_size")
    if delta_eff <= 0.0:
        raise _invalid(f"effect_size must be > 0, got {delta_eff!r}")
    sigma = _finite_float(noise_std, "noise_std")
    if sigma <= 0.0:
        raise _invalid(f"noise_std must be > 0, got {sigma!r}")
    a = _open_unit_float(alpha, "alpha")
    if not isinstance(two_sided, bool):
        raise _invalid(f"two_sided must be a bool, got {type(two_sided).__name__}")
    if not isinstance(eprocess_anytime, bool):
        raise _invalid(f"eprocess_anytime must be a bool, got {type(eprocess_anytime).__name__}")

    depth = (n - 1).bit_length()
    try:
        depth_f = float(depth)
    except OverflowError as exc:
        raise _invalid(f"bisect_depth overflows float64 for num_candidates={n}") from exc
    per_step_alpha = _canon_zero(a / depth_f)
    if not (0.0 < per_step_alpha < 1.0):
        raise _invalid(f"per_step_alpha underflowed for alpha={a!r}, bisect_depth={depth}")

    snr = _canon_zero(delta_eff / sigma)
    inv_snr = sigma / delta_eff
    if not (math.isfinite(snr) and snr > 0.0 and math.isfinite(inv_snr) and inv_snr > 0.0):
        raise _invalid(
            f"effect_size / noise_std exceeds float64 dynamic range "
            f"(effect_size={delta_eff!r}, noise_std={sigma!r})"
        )

    # Exact quadratic log lower bound on u in (0, 0.5]: ln(1 + u) >= u - u^2
    u = _canon_zero(min(0.5, 0.5 * min(1.0, snr)))
    quad_lb = _canon_zero(u - u * u)

    log_two_side = math.log(2.0) if two_sided else 0.0
    log_k_over_a = math.log(depth) - math.log(a)
    log_factor = log_two_side + log_k_over_a
    if eprocess_anytime:
        log_factor += 2.0 * math.log1p(max(0.0, log_k_over_a))

    samples_per_step = _safe_ceil_samples(inv_snr, log_factor)
    total_budget = depth * samples_per_step

    n_linear = n - 1
    log_lin_over_a = math.log(n_linear) - math.log(a)
    lin_log_factor = log_two_side + log_lin_over_a
    if eprocess_anytime:
        lin_log_factor += 2.0 * math.log1p(max(0.0, log_lin_over_a))
    linear_per_step = _safe_ceil_samples(inv_snr, lin_log_factor)
    naive_linear_samples = n_linear * linear_per_step

    log_speedup = math.log(naive_linear_samples) - math.log(total_budget)
    if log_speedup > 709.0:
        speedup = sys.float_info.max
    else:
        try:
            speedup_raw = float(Fraction(naive_linear_samples, total_budget))
            speedup = _canon_zero(speedup_raw) if math.isfinite(speedup_raw) else sys.float_info.max
        except OverflowError:
            speedup = sys.float_info.max

    payload: dict[str, Any] = {
        "alpha": a,
        "bisect_depth": depth,
        "effect_size": delta_eff,
        "eprocess_anytime": eprocess_anytime,
        "naive_linear_scan_samples": naive_linear_samples,
        "noise_std": sigma,
        "num_candidates": n,
        "per_step_alpha": per_step_alpha,
        "quadratic_log_lower_bound": quad_lb,
        "quadratic_log_u": u,
        "samples_per_step": samples_per_step,
        "snr_per_sample": snr,
        "speedup_vs_linear_scan": speedup,
        "total_samples_budget": total_budget,
        "two_sided": two_sided,
        "version": _NOISY_BISECT_VERSION,
    }
    try:
        digest = canonical_digest(payload)
    except ValueError as exc:
        raise _invalid(f"noisy bisect budget integer exceeds JSON digit limit: {exc}") from exc

    return NoisyBisectBudgetReport(
        num_candidates=n,
        bisect_depth=depth,
        alpha=a,
        per_step_alpha=per_step_alpha,
        effect_size=delta_eff,
        noise_std=sigma,
        two_sided=two_sided,
        eprocess_anytime=eprocess_anytime,
        samples_per_step=samples_per_step,
        total_samples_budget=total_budget,
        snr_per_sample=snr,
        quadratic_log_u=u,
        quadratic_log_lower_bound=quad_lb,
        naive_linear_scan_samples=naive_linear_samples,
        speedup_vs_linear_scan=speedup,
        digest=digest,
    )
