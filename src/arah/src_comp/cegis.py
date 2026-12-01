"""Statistical Counterexample-Guided Inductive Synthesis (CEGIS) loop (``arah.src_comp.cegis``).

Combines contract verification (:func:`arah.eval.contracts.check_contract`), McShane-Whitney
Lipschitz counterexample-ball generalization (:func:`arah.eval.shift.mcshane_whitney_envelope`),
anytime-valid sequential certification (:func:`arah.eval.sequential.grapa_eprocess`), and
verifier-sealed claim promotion (:func:`arah.eval.oracles.verify_contract_claim`).

Off-POSIX safe: zero eager ``arah.store`` or ``fcntl`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from arah.claims import Claim, Exactness
from arah.errors import EvalError, ShiftError, SourceError
from arah.eval.contracts import (
    ContractVerdict,
    EquivarianceContract,
    FiniteDomain,
    IdentityContract,
    InvarianceContract,
    ShapeDtypeContract,
    StabilityContract,
    SupportedContract,
    check_contract,
)
from arah.eval.oracles import (
    ExhaustiveEvidence,
    SampledEvidence,
    verify_contract_claim,
)
from arah.eval.sequential import EProcessResult, grapa_eprocess
from arah.eval.shift import mcshane_whitney_envelope

_SUPPORTED_CONTRACT_TYPES = (
    ShapeDtypeContract,
    InvarianceContract,
    EquivarianceContract,
    IdentityContract,
    StabilityContract,
)

__all__ = [
    "CEGISResult",
    "CounterexampleRegion",
    "run_cegis",
]


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_utf8_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise SourceError(f"{name} must be a non-empty str, got {value!r}", code="src.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SourceError(
            f"{name} contains a lone UTF-16 surrogate and cannot be UTF-8 encoded",
            code="src.invalid",
        ) from exc
    return value


def _check_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise SourceError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code="src.invalid",
        )
    out = int(value)
    if min_value is not None and out < min_value:
        raise SourceError(f"{name} must be >= {min_value}, got {out}", code="src.invalid")
    return out


def _check_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise SourceError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code="src.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise SourceError(f"{name} overflows float64, got {value!r}", code="src.overflow") from exc
    if not math.isfinite(out):
        raise SourceError(f"{name} must be finite (no NaN/Inf), got {value!r}", code="src.invalid")
    if min_value is not None:
        if strict_min and out <= min_value:
            raise SourceError(f"{name} must be > {min_value}, got {out!r}", code="src.invalid")
        if not strict_min and out < min_value:
            raise SourceError(f"{name} must be >= {min_value}, got {out!r}", code="src.invalid")
    if max_value is not None:
        if strict_max and out >= max_value:
            raise SourceError(f"{name} must be < {max_value}, got {out!r}", code="src.invalid")
        if not strict_max and out > max_value:
            raise SourceError(f"{name} must be <= {max_value}, got {out!r}", code="src.invalid")
    return _canon_zero(out)


def _flatten_point(item: Any, fallback_index: int) -> tuple[float, ...]:
    """Extract finite 1D numeric coordinates for a counterexample input."""
    if isinstance(item, torch.Tensor):
        t = item.detach().cpu()
        if t.numel() > 0 and not t.is_complex() and t.dtype != torch.bool:
            arr = t.to(torch.float64).reshape(-1).numpy()
            if bool(np.all(np.isfinite(arr))):
                return tuple(_canon_zero(float(v)) for v in arr.tolist())
    elif isinstance(item, np.ndarray):
        if item.size > 0 and not np.iscomplexobj(item) and item.dtype != np.bool_:
            arr = np.asarray(item, dtype=np.float64).reshape(-1)
            if bool(np.all(np.isfinite(arr))):
                return tuple(_canon_zero(float(v)) for v in arr.tolist())
    elif isinstance(item, int | float | np.integer | np.floating) and not isinstance(
        item, bool | np.bool_
    ):
        fv = float(item)
        if math.isfinite(fv):
            return (_canon_zero(fv),)
    elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
        vals: list[float] = []
        ok = True
        for v in item:
            if isinstance(v, bool | np.bool_) or not isinstance(
                v, int | float | np.integer | np.floating
            ):
                ok = False
                break
            fv = float(v)
            if not math.isfinite(fv):
                ok = False
                break
            vals.append(_canon_zero(fv))
        if ok and vals:
            return tuple(vals)
    return (_canon_zero(float(fallback_index)),)


def _flatten_anchor_strict(item: Any, name: str) -> tuple[float, ...]:
    """Strictly extract finite 1D numeric coordinates for a training anchor."""
    if isinstance(item, torch.Tensor):
        t = item.detach().cpu()
        if t.numel() == 0 or t.is_complex() or t.dtype == torch.bool:
            raise SourceError(
                f"{name} must be a non-empty real numeric tensor",
                code="src.invalid",
            )
        arr = t.to(torch.float64).reshape(-1).numpy()
        if not bool(np.all(np.isfinite(arr))):
            raise SourceError(
                f"{name} contains non-finite values (NaN or Inf)",
                code="src.nonfinite",
            )
        return tuple(_canon_zero(float(v)) for v in arr.tolist())
    if isinstance(item, np.ndarray):
        if (
            item.size == 0
            or np.iscomplexobj(item)
            or item.dtype == np.bool_
            or item.dtype.kind not in "iuf"
        ):
            raise SourceError(
                f"{name} must be a non-empty real numeric ndarray",
                code="src.invalid",
            )
        arr = np.asarray(item, dtype=np.float64).reshape(-1)
        if not bool(np.all(np.isfinite(arr))):
            raise SourceError(
                f"{name} contains non-finite values (NaN or Inf)",
                code="src.nonfinite",
            )
        return tuple(_canon_zero(float(v)) for v in arr.tolist())
    if isinstance(item, int | float | np.integer | np.floating) and not isinstance(
        item, bool | np.bool_
    ):
        try:
            fv = float(item)
        except OverflowError as exc:
            raise SourceError(f"{name} overflows float64", code="src.nonfinite") from exc
        if not math.isfinite(fv):
            raise SourceError(f"{name} must be finite (no NaN/Inf)", code="src.nonfinite")
        return (_canon_zero(fv),)
    if isinstance(item, Sequence) and not isinstance(item, str | bytes):
        if len(item) == 0:
            raise SourceError(f"{name} must be non-empty", code="src.invalid")
        vals: list[float] = []
        for j, v in enumerate(item):
            if isinstance(v, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
                v, int | float | np.integer | np.floating
            ):
                raise SourceError(
                    f"{name}[{j}] must be a real numeric value, got {type(v).__name__}",
                    code="src.invalid",
                )
            try:
                fv = float(v)
            except OverflowError as exc:
                raise SourceError(f"{name}[{j}] overflows float64", code="src.nonfinite") from exc
            if not math.isfinite(fv):
                raise SourceError(
                    f"{name}[{j}] contains non-finite value {v!r}",
                    code="src.nonfinite",
                )
            vals.append(_canon_zero(fv))
        return tuple(vals)
    raise SourceError(
        f"{name} must be a finite numeric point, got {type(item).__name__}",
        code="src.invalid",
    )


# --------------------------------------------------------------------------- Data classes


@dataclass(frozen=True)
class CounterexampleRegion:
    """Certified failing ball generalized around a counterexample via McShane-Whitney bounds."""

    center: tuple[float, ...]
    radius: float
    lipschitz: float
    lower_bound: float
    upper_bound: float
    n_train_anchors: int

    def __post_init__(self) -> None:
        if not isinstance(self.center, tuple) or not self.center:
            raise SourceError(
                "CounterexampleRegion.center must be a non-empty tuple of finite floats",
                code="src.invalid",
            )
        clean_center = tuple(
            _check_finite_float(v, f"CounterexampleRegion.center[{i}]")
            for i, v in enumerate(self.center)
        )
        rad = _check_finite_float(self.radius, "CounterexampleRegion.radius", min_value=0.0)
        lip = _check_finite_float(self.lipschitz, "CounterexampleRegion.lipschitz", min_value=0.0)
        lo = _check_finite_float(self.lower_bound, "CounterexampleRegion.lower_bound")
        hi = _check_finite_float(self.upper_bound, "CounterexampleRegion.upper_bound")
        if lo > hi + 1e-12:
            raise SourceError(
                f"CounterexampleRegion.lower_bound ({lo}) must be <= upper_bound ({hi})",
                code="src.invalid",
            )
        n_anc = _check_int(
            self.n_train_anchors, "CounterexampleRegion.n_train_anchors", min_value=1
        )
        object.__setattr__(self, "center", clean_center)
        object.__setattr__(self, "radius", rad)
        object.__setattr__(self, "lipschitz", lip)
        object.__setattr__(self, "lower_bound", lo)
        object.__setattr__(self, "upper_bound", max(lo, hi))
        object.__setattr__(self, "n_train_anchors", n_anc)

    def to_json(self) -> dict[str, Any]:
        return {
            "center": list(self.center),
            "lipschitz": self.lipschitz,
            "lower_bound": self.lower_bound,
            "n_train_anchors": self.n_train_anchors,
            "radius": self.radius,
            "upper_bound": self.upper_bound,
        }


@dataclass(frozen=True)
class CEGISResult:
    """Outcome of a statistical or exhaustive CEGIS repair loop."""

    converged: bool
    n_rounds: int
    evidence_kind: Literal["exhaustive", "sampled"]
    final_verdict: ContractVerdict
    failing_regions: tuple[CounterexampleRegion, ...]
    claim: Claim | None
    eprocess_result: EProcessResult | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "claim": None if self.claim is None else self.claim.to_json(),
            "converged": self.converged,
            "eprocess_result": (
                None if self.eprocess_result is None else self.eprocess_result.to_json()
            ),
            "evidence_kind": self.evidence_kind,
            "failing_regions": [r.to_json() for r in self.failing_regions],
            "final_verdict": self.final_verdict.to_json(),
            "n_rounds": self.n_rounds,
        }


# --------------------------------------------------------------------------- Helper: region builder


def _generalize_counterexample(
    x_fail: Any,
    verdict: ContractVerdict,
    *,
    lipschitz: float | None,
    anchor_xs: list[tuple[float, ...]],
    anchor_ys: list[float],
) -> CounterexampleRegion:
    assert verdict.counterexample is not None
    ce = verdict.counterexample
    center = _flatten_point(x_fail, ce.index)
    raw_err = ce.max_abs_err
    err_val = (
        _canon_zero(float(raw_err)) if (raw_err is not None and math.isfinite(raw_err)) else 1.0
    )
    tol_thresh = (
        float(verdict.tolerance[0])
        if (verdict.tolerance is not None and math.isfinite(verdict.tolerance[0]))
        else 0.0
    )

    if lipschitz is None:
        return CounterexampleRegion(
            center=center,
            radius=0.0,
            lipschitz=0.0,
            lower_bound=err_val,
            upper_bound=err_val,
            n_train_anchors=1,
        )

    dim = len(center)
    # Always anchor the current round's McShane-Whitney region at the freshly observed
    # counterexample (center, err_val), then include any dimension-matched external anchors
    # that are L-Lipschitz consistent with the fresh observation and each other.
    xs: list[list[float]] = [list(center)]
    ys: list[float] = [err_val]
    for ax, ay in zip(anchor_xs, anchor_ys, strict=True):
        if len(ax) != dim:
            continue
        ax_l = list(ax)
        ax_arr = np.asarray(ax_l, dtype=np.float64)
        consistent = True
        duplicate = False
        for ex_l, ey_l in zip(xs, ys, strict=True):
            dist = float(np.linalg.norm(ax_arr - np.asarray(ex_l, dtype=np.float64)))
            if abs(ay - ey_l) > lipschitz * dist + 1e-12 * max(1.0, abs(ay), abs(ey_l)):
                consistent = False
                break
            if dist == 0.0 and ay == ey_l:
                duplicate = True
        if consistent and not duplicate:
            xs.append(ax_l)
            ys.append(ay)

    x_train_arr = np.asarray(xs, dtype=np.float64)
    y_train_arr = np.asarray(ys, dtype=np.float64)
    x_query_arr = np.asarray([list(center)], dtype=np.float64)

    try:
        env = mcshane_whitney_envelope(x_train_arr, y_train_arr, x_query_arr, lipschitz)
        lo = _canon_zero(float(env.lower[0]))
        hi = _canon_zero(float(env.upper[0]))
        n_anc = int(x_train_arr.shape[0])
    except ShiftError:
        # Fall back to single-point anchor at the observed counterexample when external
        # training anchors violate the declared Lipschitz constant
        env = mcshane_whitney_envelope(
            x_query_arr,
            np.asarray([err_val], dtype=np.float64),
            x_query_arr,
            lipschitz,
        )
        lo = _canon_zero(float(env.lower[0]))
        hi = _canon_zero(float(env.upper[0]))
        n_anc = 1

    margin = max(0.0, lo - tol_thresh)
    if margin == 0.0:
        radius = 0.0
    else:
        try:
            raw_radius = margin / lipschitz
        except OverflowError as exc:
            raise SourceError(
                f"counterexample radius overflowed for margin={margin!r}, lipschitz={lipschitz!r}",
                code="src.overflow",
            ) from exc
        if not math.isfinite(raw_radius):
            raise SourceError(
                f"counterexample radius overflowed float64 for margin={margin!r}, "
                f"lipschitz={lipschitz!r}",
                code="src.overflow",
            )
        radius = _canon_zero(raw_radius)

    return CounterexampleRegion(
        center=center,
        radius=radius,
        lipschitz=lipschitz,
        lower_bound=lo,
        upper_bound=hi,
        n_train_anchors=n_anc,
    )


# --------------------------------------------------------------------------- Main CEGIS loop


def run_cegis(
    model: Callable[[Any], Any],
    contract: SupportedContract,
    proposer_fn: Callable[[ContractVerdict, CounterexampleRegion], Any],
    domain_inputs: Sequence[Any],
    *,
    max_rounds: int = 8,
    exact_domain: FiniteDomain | None = None,
    lipschitz: float | None = None,
    alpha: float = 0.05,
    train_anchors: Sequence[Any] | None = None,
    train_errors: Sequence[float] | None = None,
    claim_statement: str | None = None,
    exactness: Exactness | str = "exact",
    error_bound: float | None = None,
) -> CEGISResult:
    """Run a Counterexample-Guided Inductive Synthesis (CEGIS) repair loop.

    On each round:
    1. Verifies ``model`` against ``contract`` over ``domain_inputs`` via
       :func:`~arah.eval.contracts.check_contract` (using ``exhaustive=True`` when
       ``exact_domain`` is provided).
    2. If the contract passes:
       * On a finite ``exact_domain``, seals a verified :class:`~arah.claims.Claim` with
         :attr:`~arah.eval.contracts.EvidenceKind.exhaustive`.
       * On a sampled domain, certifies pass rate with anytime-valid
         :func:`~arah.eval.sequential.grapa_eprocess` and seals a verified ``sampled``
         :class:`~arah.claims.Claim`.
    3. If the contract fails:
       * Generalizes the failing counterexample into a :class:`CounterexampleRegion` using
         :func:`~arah.eval.shift.mcshane_whitney_envelope` when ``lipschitz`` is supplied.
       * Calls ``proposer_fn(verdict, failing_region)`` to repair or replace ``model``,
         repeating up to ``max_rounds``.
    """
    if not callable(model):
        raise SourceError(f"model must be callable, got {type(model).__name__}", code="src.invalid")
    if not isinstance(contract, _SUPPORTED_CONTRACT_TYPES):
        raise SourceError(
            f"contract must be a supported arah.eval.contracts contract, "
            f"got {type(contract).__name__}",
            code="src.invalid",
        )
    if not callable(proposer_fn):
        raise SourceError(
            f"proposer_fn must be callable, got {type(proposer_fn).__name__}",
            code="src.invalid",
        )
    if isinstance(domain_inputs, str | bytes | torch.Tensor) or not isinstance(
        domain_inputs, Sequence
    ):
        raise SourceError(
            "domain_inputs must be a non-empty sequence of inputs",
            code="src.invalid",
        )
    if len(domain_inputs) == 0:
        raise SourceError("domain_inputs must be non-empty", code="src.invalid")

    rounds_max = _check_int(max_rounds, "max_rounds", min_value=1)
    alpha_f = _check_finite_float(
        alpha, "alpha", min_value=0.0, strict_min=True, max_value=1.0, strict_max=True
    )
    lip_f = (
        None
        if lipschitz is None
        else _check_finite_float(lipschitz, "lipschitz", min_value=0.0, strict_min=True)
    )
    if exact_domain is not None and not isinstance(exact_domain, FiniteDomain):
        raise SourceError(
            f"exact_domain must be a FiniteDomain or None, got {type(exact_domain).__name__}",
            code="src.invalid",
        )
    stmt = (
        _check_utf8_str(claim_statement, "claim_statement")
        if claim_statement is not None
        else f"CEGIS-verified contract {contract.name!r}"
    )

    if isinstance(exactness, Exactness):
        ex_kind = exactness
    elif type(exactness) is str:
        try:
            ex_kind = Exactness(exactness)
        except ValueError as exc:
            raise SourceError(
                f"exactness must be one of {[m.value for m in Exactness]}, got {exactness!r}",
                code="src.invalid",
            ) from exc
    else:
        raise SourceError(
            f"exactness must be Exactness or str, got {type(exactness).__name__}",
            code="src.invalid",
        )

    err_bound_f = (
        None
        if error_bound is None
        else _check_finite_float(error_bound, "error_bound", min_value=0.0, strict_min=True)
    )

    anchor_xs: list[tuple[float, ...]] = []
    anchor_ys: list[float] = []
    if (train_anchors is None) != (train_errors is None):
        raise SourceError(
            "train_anchors and train_errors must both be provided or both omitted",
            code="src.invalid",
        )
    if train_anchors is not None and train_errors is not None:
        if isinstance(train_anchors, str | bytes) or not isinstance(train_anchors, Sequence):
            raise SourceError("train_anchors must be a sequence", code="src.invalid")
        if isinstance(train_errors, str | bytes) or not isinstance(train_errors, Sequence):
            raise SourceError(
                "train_errors must be a sequence of finite floats", code="src.invalid"
            )
        if len(train_anchors) != len(train_errors) or len(train_anchors) == 0:
            raise SourceError(
                "train_anchors and train_errors must be non-empty sequences of equal length",
                code="src.invalid",
            )
        for idx, (ax, ay) in enumerate(zip(train_anchors, train_errors, strict=True)):
            anchor_xs.append(_flatten_anchor_strict(ax, f"train_anchors[{idx}]"))
            anchor_ys.append(_check_finite_float(ay, f"train_errors[{idx}]", min_value=0.0))

    current_model: Callable[[Any], Any] = model
    regions: list[CounterexampleRegion] = []
    last_verdict: ContractVerdict | None = None
    is_exhaustive = exact_domain is not None
    ev_literal: Literal["exhaustive", "sampled"] = "exhaustive" if is_exhaustive else "sampled"

    for round_idx in range(1, rounds_max + 1):
        try:
            verdict = check_contract(
                current_model,
                contract,
                domain_inputs,
                exact_domain=exact_domain,
                exhaustive=is_exhaustive,
            )
        except EvalError as exc:
            raise SourceError(
                f"CEGIS contract check failed on round {round_idx}: {exc}",
                code="src.cegis_eval",
            ) from exc

        last_verdict = verdict

        if verdict.passed:
            # Resolve claim exactness & error bound cleanly
            claim_ex = ex_kind
            claim_bound = err_bound_f
            if claim_ex is Exactness.exact and verdict.max_abs_err != 0.0:
                claim_ex = Exactness.approximate
                tol_default = (
                    verdict.tolerance[0]
                    if (verdict.tolerance is not None and verdict.tolerance[0] > 0.0)
                    else 1e-12
                )
                claim_bound = max(
                    verdict.max_abs_err,
                    tol_default,
                    claim_bound if claim_bound is not None else 0.0,
                )
            elif claim_ex is Exactness.approximate and claim_bound is None:
                tol_default = (
                    verdict.tolerance[0]
                    if (verdict.tolerance is not None and verdict.tolerance[0] > 0.0)
                    else 1e-12
                )
                claim_bound = max(verdict.max_abs_err, tol_default, 1e-12)
            elif claim_ex is not Exactness.approximate:
                claim_bound = None

            if is_exhaustive:
                assert exact_domain is not None
                dom_digest = (
                    exact_domain.domain_digest
                    if exact_domain.domain_digest is not None
                    else FiniteDomain.digest_of(domain_inputs)
                )
                exh_ev = ExhaustiveEvidence(
                    domain_name=exact_domain.name,
                    domain_size=exact_domain.size,
                    domain_digest=dom_digest,
                    hardware_env=verdict.hardware_env,
                )
                claim = verify_contract_claim(
                    stmt,
                    claim_ex,
                    verdict,
                    error_bound=claim_bound,
                    evidence=exh_ev,
                )
                return CEGISResult(
                    converged=True,
                    n_rounds=round_idx,
                    evidence_kind="exhaustive",
                    final_verdict=verdict,
                    failing_regions=tuple(regions),
                    claim=claim,
                    eprocess_result=None,
                )

            # Sampled domain: run anytime-valid GRAPA e-process over pass indicators
            # Testing H0: E[pass] <= 1 - alpha vs observed passes [1.0, ..., 1.0] in [0, 1]
            mu0 = max(1e-6, min(1.0 - 1e-6, 1.0 - alpha_f))
            pass_obs = [1.0] * len(domain_inputs)
            ep_res = grapa_eprocess(
                pass_obs,
                alpha=alpha_f,
                mu0=mu0,
                low=0.0,
                high=1.0,
            )
            if not ep_res.rejected:
                return CEGISResult(
                    converged=False,
                    n_rounds=round_idx,
                    evidence_kind="sampled",
                    final_verdict=verdict,
                    failing_regions=tuple(regions),
                    claim=None,
                    eprocess_result=ep_res,
                )
            samp_ev = SampledEvidence(
                n_samples=verdict.n_checked,
                seed=0,
                inputs_digest=verdict.inputs_digest,
                hardware_env=verdict.hardware_env,
            )
            claim = verify_contract_claim(
                stmt,
                claim_ex,
                verdict,
                error_bound=claim_bound,
                evidence=samp_ev,
            )
            return CEGISResult(
                converged=True,
                n_rounds=round_idx,
                evidence_kind="sampled",
                final_verdict=verdict,
                failing_regions=tuple(regions),
                claim=claim,
                eprocess_result=ep_res,
            )

        # Contract failed: generalize counterexample into a certified failing ball
        assert verdict.counterexample is not None
        x_fail = domain_inputs[verdict.counterexample.index]
        region = _generalize_counterexample(
            x_fail,
            verdict,
            lipschitz=lip_f,
            anchor_xs=anchor_xs,
            anchor_ys=anchor_ys,
        )
        regions.append(region)

        if round_idx < rounds_max:
            updated = proposer_fn(verdict, region)
            if updated is not None:
                if not callable(updated):
                    raise SourceError(
                        "proposer_fn must return a callable model or None (for in-place repair), "
                        f"got {type(updated).__name__}",
                        code="src.invalid",
                    )
                current_model = updated
            # Prior-model anchors are stale once proposer_fn mutates or replaces current_model.
            anchor_xs.clear()
            anchor_ys.clear()

    assert last_verdict is not None
    return CEGISResult(
        converged=False,
        n_rounds=rounds_max,
        evidence_kind=ev_literal,
        final_verdict=last_verdict,
        failing_regions=tuple(regions),
        claim=None,
        eprocess_result=None,
    )
