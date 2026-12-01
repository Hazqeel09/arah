"""Lean-verified Amdahl, Roofline, and Successive Halving performance bounds (TGT.2).

Every inequality is evaluated in exact :class:`fractions.Fraction` arithmetic before
converting to IEEE-754 float64 with direction-aware rounding so the verified mathematical
bounds hold both over ``Q`` and on the returned float64 fields:

* **Theorem 3 (Amdahl's Law Speedup Ceiling):**
  ``S(s, p) = 1 / (s + (1 - s) / p)``, verifying ``1 <= S(s, p) <= p`` and strictly
  ``S(s, p) < 1 / s`` for every finite ``p >= 1`` whenever ``0 < s < 1``.
* **Theorem 4 (Roofline Latency Floor & Ridge Point):**
  ``I* = P / B``, ``I = W / Q``, ``T_floor = max(W / P, Q / B, Q_pcie / B_pcie)``,
  attained throughput ``W / T_floor <= min(P, I * B)``, with exact rational ridge-point
  classification.
* **Theorem 5 (Successive Halving Budget Conservation):**
  ``n_k = floor(n_0 / eta^k)``, ``r_k = r_0 * eta^k``, verifying ``n_k * r_k <= n_0 * r_0``
  in every round and total resource ``<= n_rounds * n_0 * r_0`` with final promoted horizon
  ``r_0 * eta^(n_rounds - 1)``.

Off-POSIX safe: pure Python standard library only (zero eager ``torch``, ``arah.store``,
or ``fcntl`` imports).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from arah._canonical import canonical_digest
from arah.errors import TargetError
from arah.tgt.profile import (
    TargetProfile,
    _req_bool,
    _req_int,
    _req_nonempty_str,
    _req_nonneg_float,
    _req_pos_float,
)

__all__ = [
    "AmdahlBound",
    "RooflineBottleneck",
    "RooflineResult",
    "SuccessiveHalvingPlan",
    "SuccessiveHalvingRound",
    "amdahl_speedup_bound",
    "roofline_analysis",
    "successive_halving_budget",
]

RooflineBottleneck = Literal["compute_bound", "memory_bound", "pcie_bound", "ridge_point"]

_INVALID = "tgt.invalid"
_OVERFLOW = "tgt.overflow"
_ROOFLINE_BOTTLENECKS = frozenset({"compute_bound", "memory_bound", "pcie_bound", "ridge_point"})
_F64_MAX_FRAC = Fraction(sys.float_info.max)

_AMDAHL_KEYS = frozenset(
    {
        "serial_fraction",
        "parallel_fraction",
        "accel_factor",
        "speedup",
        "asymptotic_ceiling",
        "efficiency",
        "headroom_to_ceiling",
        "strictly_below_ceiling",
    }
)

_ROOFLINE_KEYS = frozenset(
    {
        "target_name",
        "dtype",
        "flops_w",
        "bytes_q",
        "pcie_bytes",
        "peak_flops_s",
        "memory_bandwidth_bytes_s",
        "pcie_bandwidth_bytes_s",
        "ridge_point",
        "arithmetic_intensity",
        "compute_time_s",
        "memory_time_s",
        "pcie_time_s",
        "latency_floor_s",
        "attained_flops_s",
        "utilization",
        "bottleneck",
    }
)

_SH_ROUND_KEYS = frozenset(
    {
        "round_index",
        "survivors",
        "resource_per_candidate",
        "round_resource",
        "obeys_round_cap",
    }
)

_SH_PLAN_KEYS = frozenset(
    {
        "n_initial",
        "r_initial",
        "n_rounds",
        "eta",
        "rounds",
        "per_round_budget_cap",
        "total_resource",
        "budget_ceiling",
        "final_horizon",
        "final_survivors",
        "budget_conserved",
    }
)


# ------------------------------------------------------------------ Exact Fraction rounding


def _fraction_to_float(frac: Fraction, what: str) -> float:
    if frac == 0:
        return 0.0
    if frac > _F64_MAX_FRAC or frac < -_F64_MAX_FRAC:
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW)
    try:
        approx = float(frac)
    except OverflowError:
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW) from None
    if not math.isfinite(approx):
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW)
    if approx == 0.0:
        raise TargetError(f"{what} underflows float64 to 0.0", code=_OVERFLOW)
    return approx + 0.0


def _fraction_round_up(frac: Fraction, what: str) -> float:
    if frac == 0:
        return 0.0
    if frac > _F64_MAX_FRAC or frac < -_F64_MAX_FRAC:
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW)
    try:
        approx = float(frac)
    except OverflowError:
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW) from None
    if not math.isfinite(approx):
        raise TargetError(f"{what} overflows float64", code=_OVERFLOW)
    if Fraction(approx) < frac:
        nxt = math.nextafter(approx, math.inf)
        if not math.isfinite(nxt):
            raise TargetError(f"{what} overflows float64 when rounded up", code=_OVERFLOW)
        return nxt + 0.0
    return approx + 0.0


def _fraction_round_down(frac: Fraction, what: str) -> float:
    approx = _fraction_to_float(frac, what)
    if Fraction(approx) > frac:
        prv = math.nextafter(approx, -math.inf)
        if not math.isfinite(prv):
            raise TargetError(f"{what} overflows float64 when rounded down", code=_OVERFLOW)
        if frac > 0 and prv <= 0.0:
            raise TargetError(
                f"{what} underflows float64 to 0.0 when rounded down",
                code=_OVERFLOW,
            )
        return prv + 0.0
    return approx + 0.0


# --------------------------------------------------------------------------- Theorem 3: Amdahl


@dataclass(frozen=True)
class AmdahlBound:
    """Exact Amdahl's Law speedup certificate (Theorem 3)."""

    serial_fraction: float
    parallel_fraction: float
    accel_factor: float
    speedup: float
    asymptotic_ceiling: float
    efficiency: float
    headroom_to_ceiling: float
    strictly_below_ceiling: bool

    def __post_init__(self) -> None:
        s = _req_pos_float(self.serial_fraction, "AmdahlBound.serial_fraction")
        if s > 1.0:
            raise TargetError(
                f"AmdahlBound.serial_fraction must lie in (0, 1], got {s!r}",
                code=_INVALID,
            )
        pf = _req_nonneg_float(self.parallel_fraction, "AmdahlBound.parallel_fraction")
        p = _req_pos_float(self.accel_factor, "AmdahlBound.accel_factor")
        if p < 1.0:
            raise TargetError(f"AmdahlBound.accel_factor must be >= 1, got {p!r}", code=_INVALID)
        sp = _req_pos_float(self.speedup, "AmdahlBound.speedup")
        ceil = _req_pos_float(self.asymptotic_ceiling, "AmdahlBound.asymptotic_ceiling")
        eff = _req_pos_float(self.efficiency, "AmdahlBound.efficiency")
        hr = _req_nonneg_float(self.headroom_to_ceiling, "AmdahlBound.headroom_to_ceiling")
        sbc = _req_bool(self.strictly_below_ceiling, "AmdahlBound.strictly_below_ceiling")

        object.__setattr__(self, "serial_fraction", s)
        object.__setattr__(self, "parallel_fraction", pf)
        object.__setattr__(self, "accel_factor", p)
        object.__setattr__(self, "speedup", sp)
        object.__setattr__(self, "asymptotic_ceiling", ceil)
        object.__setattr__(self, "efficiency", eff)
        object.__setattr__(self, "headroom_to_ceiling", hr)
        object.__setattr__(self, "strictly_below_ceiling", sbc)

    def to_json(self) -> dict[str, Any]:
        return {
            "serial_fraction": self.serial_fraction,
            "parallel_fraction": self.parallel_fraction,
            "accel_factor": self.accel_factor,
            "speedup": self.speedup,
            "asymptotic_ceiling": self.asymptotic_ceiling,
            "efficiency": self.efficiency,
            "headroom_to_ceiling": self.headroom_to_ceiling,
            "strictly_below_ceiling": self.strictly_below_ceiling,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AmdahlBound:
        if not isinstance(data, Mapping) or set(data) != _AMDAHL_KEYS:
            raise TargetError(
                f"AmdahlBound JSON must have exact keys {sorted(_AMDAHL_KEYS)}",
                code=_INVALID,
            )
        return cls(
            serial_fraction=data["serial_fraction"],
            parallel_fraction=data["parallel_fraction"],
            accel_factor=data["accel_factor"],
            speedup=data["speedup"],
            asymptotic_ceiling=data["asymptotic_ceiling"],
            efficiency=data["efficiency"],
            headroom_to_ceiling=data["headroom_to_ceiling"],
            strictly_below_ceiling=data["strictly_below_ceiling"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


def amdahl_speedup_bound(serial_fraction: float, accel_factor: float) -> AmdahlBound:
    """Compute exact Amdahl's Law speedup ``1 / (s + (1 - s) / p)`` and strict ceiling ``1 / s``.

    Requires ``0 < serial_fraction <= 1`` and finite ``accel_factor >= 1``.
    """
    s = _req_pos_float(serial_fraction, "serial_fraction")
    if s > 1.0:
        raise TargetError(
            f"serial_fraction must lie in (0, 1], got {serial_fraction!r}",
            code=_INVALID,
        )
    p = _req_pos_float(accel_factor, "accel_factor")
    if p < 1.0:
        raise TargetError(
            f"accel_factor must be >= 1, got {accel_factor!r}",
            code=_INVALID,
        )

    s_frac = Fraction(s)
    p_frac = Fraction(p)
    parallel_frac = Fraction(1) - s_frac
    denom_frac = s_frac + parallel_frac / p_frac
    speedup_frac = Fraction(1) / denom_frac
    ceiling_frac = Fraction(1) / s_frac
    eff_frac = speedup_frac / p_frac

    ceiling_f = _fraction_round_up(ceiling_frac, "asymptotic_ceiling")
    speedup_f = _fraction_round_down(speedup_frac, "speedup")

    strictly_below = s_frac < 1
    if strictly_below and speedup_f >= ceiling_f:
        speedup_f = math.nextafter(ceiling_f, 0.0)
    if speedup_f < 1.0:
        speedup_f = 1.0
    if speedup_f > p:
        speedup_f = p

    headroom_f = max(0.0, ceiling_f - speedup_f) + 0.0
    eff_f = min(1.0, _fraction_to_float(eff_frac, "efficiency"))
    parallel_f = _fraction_to_float(parallel_frac, "parallel_fraction")

    return AmdahlBound(
        serial_fraction=s,
        parallel_fraction=parallel_f,
        accel_factor=p,
        speedup=speedup_f,
        asymptotic_ceiling=ceiling_f,
        efficiency=eff_f,
        headroom_to_ceiling=headroom_f,
        strictly_below_ceiling=strictly_below,
    )


# --------------------------------------------------------------------------- Theorem 4: Roofline


@dataclass(frozen=True)
class RooflineResult:
    """Exact Roofline latency floor, ridge point, and bottleneck classification (Theorem 4)."""

    target_name: str
    dtype: str
    flops_w: float
    bytes_q: float
    pcie_bytes: float
    peak_flops_s: float
    memory_bandwidth_bytes_s: float
    pcie_bandwidth_bytes_s: float
    ridge_point: float
    arithmetic_intensity: float
    compute_time_s: float
    memory_time_s: float
    pcie_time_s: float
    latency_floor_s: float
    attained_flops_s: float
    utilization: float
    bottleneck: RooflineBottleneck

    def __post_init__(self) -> None:
        tname = _req_nonempty_str(self.target_name, "RooflineResult.target_name")
        dt = _req_nonempty_str(self.dtype, "RooflineResult.dtype")
        w = _req_pos_float(self.flops_w, "RooflineResult.flops_w")
        q = _req_pos_float(self.bytes_q, "RooflineResult.bytes_q")
        q_pcie = _req_nonneg_float(self.pcie_bytes, "RooflineResult.pcie_bytes")
        peak_p = _req_pos_float(self.peak_flops_s, "RooflineResult.peak_flops_s")
        mem_b = _req_pos_float(
            self.memory_bandwidth_bytes_s, "RooflineResult.memory_bandwidth_bytes_s"
        )
        pcie_b = _req_pos_float(
            self.pcie_bandwidth_bytes_s, "RooflineResult.pcie_bandwidth_bytes_s"
        )
        ridge = _req_pos_float(self.ridge_point, "RooflineResult.ridge_point")
        ai = _req_pos_float(self.arithmetic_intensity, "RooflineResult.arithmetic_intensity")
        t_c = _req_nonneg_float(self.compute_time_s, "RooflineResult.compute_time_s")
        t_m = _req_nonneg_float(self.memory_time_s, "RooflineResult.memory_time_s")
        t_p = _req_nonneg_float(self.pcie_time_s, "RooflineResult.pcie_time_s")
        t_fl = _req_nonneg_float(self.latency_floor_s, "RooflineResult.latency_floor_s")
        att = _req_pos_float(self.attained_flops_s, "RooflineResult.attained_flops_s")
        util = _req_nonneg_float(self.utilization, "RooflineResult.utilization")
        if type(self.bottleneck) is not str or self.bottleneck not in _ROOFLINE_BOTTLENECKS:
            raise TargetError(
                f"RooflineResult.bottleneck must be one of {sorted(_ROOFLINE_BOTTLENECKS)}, "
                f"got {self.bottleneck!r}",
                code=_INVALID,
            )

        object.__setattr__(self, "target_name", tname)
        object.__setattr__(self, "dtype", dt)
        object.__setattr__(self, "flops_w", w)
        object.__setattr__(self, "bytes_q", q)
        object.__setattr__(self, "pcie_bytes", q_pcie)
        object.__setattr__(self, "peak_flops_s", peak_p)
        object.__setattr__(self, "memory_bandwidth_bytes_s", mem_b)
        object.__setattr__(self, "pcie_bandwidth_bytes_s", pcie_b)
        object.__setattr__(self, "ridge_point", ridge)
        object.__setattr__(self, "arithmetic_intensity", ai)
        object.__setattr__(self, "compute_time_s", t_c)
        object.__setattr__(self, "memory_time_s", t_m)
        object.__setattr__(self, "pcie_time_s", t_p)
        object.__setattr__(self, "latency_floor_s", t_fl)
        object.__setattr__(self, "attained_flops_s", att)
        object.__setattr__(self, "utilization", util)

    def to_json(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "dtype": self.dtype,
            "flops_w": self.flops_w,
            "bytes_q": self.bytes_q,
            "pcie_bytes": self.pcie_bytes,
            "peak_flops_s": self.peak_flops_s,
            "memory_bandwidth_bytes_s": self.memory_bandwidth_bytes_s,
            "pcie_bandwidth_bytes_s": self.pcie_bandwidth_bytes_s,
            "ridge_point": self.ridge_point,
            "arithmetic_intensity": self.arithmetic_intensity,
            "compute_time_s": self.compute_time_s,
            "memory_time_s": self.memory_time_s,
            "pcie_time_s": self.pcie_time_s,
            "latency_floor_s": self.latency_floor_s,
            "attained_flops_s": self.attained_flops_s,
            "utilization": self.utilization,
            "bottleneck": self.bottleneck,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RooflineResult:
        if not isinstance(data, Mapping) or set(data) != _ROOFLINE_KEYS:
            raise TargetError(
                f"RooflineResult JSON must have exact keys {sorted(_ROOFLINE_KEYS)}",
                code=_INVALID,
            )
        return cls(
            target_name=data["target_name"],
            dtype=data["dtype"],
            flops_w=data["flops_w"],
            bytes_q=data["bytes_q"],
            pcie_bytes=data["pcie_bytes"],
            peak_flops_s=data["peak_flops_s"],
            memory_bandwidth_bytes_s=data["memory_bandwidth_bytes_s"],
            pcie_bandwidth_bytes_s=data["pcie_bandwidth_bytes_s"],
            ridge_point=data["ridge_point"],
            arithmetic_intensity=data["arithmetic_intensity"],
            compute_time_s=data["compute_time_s"],
            memory_time_s=data["memory_time_s"],
            pcie_time_s=data["pcie_time_s"],
            latency_floor_s=data["latency_floor_s"],
            attained_flops_s=data["attained_flops_s"],
            utilization=data["utilization"],
            bottleneck=data["bottleneck"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


def roofline_analysis(
    flops_w: float,
    bytes_q: float,
    target: TargetProfile,
    *,
    dtype: str = "bf16",
    pcie_bytes: float = 0.0,
) -> RooflineResult:
    """Evaluate exact Roofline latency floor, ridge point, and bottleneck regime (Theorem 4)."""
    if not isinstance(target, TargetProfile):
        raise TargetError(
            f"target must be a TargetProfile, got {type(target).__name__}",
            code=_INVALID,
        )
    w = _req_pos_float(flops_w, "flops_w")
    q = _req_pos_float(bytes_q, "bytes_q")
    q_pcie = _req_nonneg_float(pcie_bytes, "pcie_bytes")
    peak_p = target.peak_flops_for(dtype)
    dt_clean = _req_nonempty_str(dtype, "dtype").lower()

    w_frac = Fraction(w)
    q_frac = Fraction(q)
    p_frac = Fraction(peak_p)
    b_frac = Fraction(target.memory_bandwidth_bytes_s)
    b_pcie_frac = Fraction(target.pcie_bandwidth_bytes_s)
    q_pcie_frac = Fraction(q_pcie)

    ridge_frac = p_frac / b_frac
    ai_frac = w_frac / q_frac
    t_compute_frac = w_frac / p_frac
    t_memory_frac = q_frac / b_frac
    t_pcie_frac = q_pcie_frac / b_pcie_frac
    t_floor_frac = max(t_compute_frac, t_memory_frac, t_pcie_frac)
    attained_frac = w_frac / t_floor_frac

    bottleneck: RooflineBottleneck
    if t_pcie_frac > t_compute_frac and t_pcie_frac > t_memory_frac:
        bottleneck = "pcie_bound"
    elif t_compute_frac == t_memory_frac:
        bottleneck = "ridge_point"
    elif t_compute_frac > t_memory_frac:
        bottleneck = "compute_bound"
    else:
        bottleneck = "memory_bound"

    ridge_f = _fraction_to_float(ridge_frac, "ridge_point")
    ai_f = _fraction_to_float(ai_frac, "arithmetic_intensity")
    t_compute_f = _fraction_round_down(t_compute_frac, "compute_time_s")
    t_memory_f = _fraction_round_down(t_memory_frac, "memory_time_s")
    t_pcie_f = _fraction_round_down(t_pcie_frac, "pcie_time_s")
    t_floor_f = _fraction_round_down(t_floor_frac, "latency_floor_s")

    attained_f = _fraction_round_down(attained_frac, "attained_flops_s")
    bw_ceiling_f = ai_f * target.memory_bandwidth_bytes_s
    attained_f = min(attained_f, peak_p, bw_ceiling_f)
    if attained_f <= 0.0:
        raise TargetError("attained_flops_s underflows float64 to 0.0", code=_OVERFLOW)
    util_f = min(1.0, _fraction_round_down(Fraction(attained_f) / p_frac, "utilization"))

    return RooflineResult(
        target_name=target.name,
        dtype=dt_clean,
        flops_w=w,
        bytes_q=q,
        pcie_bytes=q_pcie,
        peak_flops_s=peak_p,
        memory_bandwidth_bytes_s=target.memory_bandwidth_bytes_s,
        pcie_bandwidth_bytes_s=target.pcie_bandwidth_bytes_s,
        ridge_point=ridge_f,
        arithmetic_intensity=ai_f,
        compute_time_s=t_compute_f,
        memory_time_s=t_memory_f,
        pcie_time_s=t_pcie_f,
        latency_floor_s=t_floor_f,
        attained_flops_s=attained_f,
        utilization=util_f,
        bottleneck=bottleneck,
    )


# ------------------------------------------------------------------ Theorem 5: Successive Halving


@dataclass(frozen=True)
class SuccessiveHalvingRound:
    """Single round of Successive Halving / Hyperband (Theorem 5)."""

    round_index: int
    survivors: int
    resource_per_candidate: float
    round_resource: float
    obeys_round_cap: bool

    def __post_init__(self) -> None:
        ridx = _req_int(self.round_index, "SuccessiveHalvingRound.round_index", min_value=0)
        surv = _req_int(self.survivors, "SuccessiveHalvingRound.survivors", min_value=0)
        rpc = _req_pos_float(
            self.resource_per_candidate, "SuccessiveHalvingRound.resource_per_candidate"
        )
        rres = _req_nonneg_float(self.round_resource, "SuccessiveHalvingRound.round_resource")
        obeys = _req_bool(self.obeys_round_cap, "SuccessiveHalvingRound.obeys_round_cap")

        object.__setattr__(self, "round_index", ridx)
        object.__setattr__(self, "survivors", surv)
        object.__setattr__(self, "resource_per_candidate", rpc)
        object.__setattr__(self, "round_resource", rres)
        object.__setattr__(self, "obeys_round_cap", obeys)

    def to_json(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "survivors": self.survivors,
            "resource_per_candidate": self.resource_per_candidate,
            "round_resource": self.round_resource,
            "obeys_round_cap": self.obeys_round_cap,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SuccessiveHalvingRound:
        if not isinstance(data, Mapping) or set(data) != _SH_ROUND_KEYS:
            raise TargetError(
                f"SuccessiveHalvingRound JSON must have exact keys {sorted(_SH_ROUND_KEYS)}",
                code=_INVALID,
            )
        return cls(
            round_index=data["round_index"],
            survivors=data["survivors"],
            resource_per_candidate=data["resource_per_candidate"],
            round_resource=data["round_resource"],
            obeys_round_cap=data["obeys_round_cap"],
        )


@dataclass(frozen=True)
class SuccessiveHalvingPlan:
    """Certified Successive Halving / Hyperband resource conservation schedule (Theorem 5)."""

    n_initial: int
    r_initial: float
    n_rounds: int
    eta: int
    rounds: tuple[SuccessiveHalvingRound, ...]
    per_round_budget_cap: float
    total_resource: float
    budget_ceiling: float
    final_horizon: float
    final_survivors: int
    budget_conserved: bool

    def __post_init__(self) -> None:
        n0 = _req_int(self.n_initial, "SuccessiveHalvingPlan.n_initial", min_value=1)
        r0 = _req_pos_float(self.r_initial, "SuccessiveHalvingPlan.r_initial")
        nr = _req_int(self.n_rounds, "SuccessiveHalvingPlan.n_rounds", min_value=1)
        eta = _req_int(self.eta, "SuccessiveHalvingPlan.eta", min_value=2)
        if not isinstance(self.rounds, tuple) or len(self.rounds) != nr:
            raise TargetError(
                "SuccessiveHalvingPlan.rounds must be a tuple of length n_rounds",
                code=_INVALID,
            )
        if any(not isinstance(r, SuccessiveHalvingRound) for r in self.rounds):
            raise TargetError(
                "SuccessiveHalvingPlan.rounds must contain SuccessiveHalvingRound items",
                code=_INVALID,
            )
        cap = _req_pos_float(
            self.per_round_budget_cap, "SuccessiveHalvingPlan.per_round_budget_cap"
        )
        tot = _req_nonneg_float(self.total_resource, "SuccessiveHalvingPlan.total_resource")
        ceil = _req_pos_float(self.budget_ceiling, "SuccessiveHalvingPlan.budget_ceiling")
        horiz = _req_pos_float(self.final_horizon, "SuccessiveHalvingPlan.final_horizon")
        fsurv = _req_int(self.final_survivors, "SuccessiveHalvingPlan.final_survivors", min_value=0)
        cons = _req_bool(self.budget_conserved, "SuccessiveHalvingPlan.budget_conserved")

        object.__setattr__(self, "n_initial", n0)
        object.__setattr__(self, "r_initial", r0)
        object.__setattr__(self, "n_rounds", nr)
        object.__setattr__(self, "eta", eta)
        object.__setattr__(self, "per_round_budget_cap", cap)
        object.__setattr__(self, "total_resource", tot)
        object.__setattr__(self, "budget_ceiling", ceil)
        object.__setattr__(self, "final_horizon", horiz)
        object.__setattr__(self, "final_survivors", fsurv)
        object.__setattr__(self, "budget_conserved", cons)

    def to_json(self) -> dict[str, Any]:
        return {
            "n_initial": self.n_initial,
            "r_initial": self.r_initial,
            "n_rounds": self.n_rounds,
            "eta": self.eta,
            "rounds": [r.to_json() for r in self.rounds],
            "per_round_budget_cap": self.per_round_budget_cap,
            "total_resource": self.total_resource,
            "budget_ceiling": self.budget_ceiling,
            "final_horizon": self.final_horizon,
            "final_survivors": self.final_survivors,
            "budget_conserved": self.budget_conserved,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SuccessiveHalvingPlan:
        if not isinstance(data, Mapping) or set(data) != _SH_PLAN_KEYS:
            raise TargetError(
                f"SuccessiveHalvingPlan JSON must have exact keys {sorted(_SH_PLAN_KEYS)}",
                code=_INVALID,
            )
        raw_rounds = data["rounds"]
        if not isinstance(raw_rounds, list):
            raise TargetError("SuccessiveHalvingPlan.rounds must be a list", code=_INVALID)
        return cls(
            n_initial=data["n_initial"],
            r_initial=data["r_initial"],
            n_rounds=data["n_rounds"],
            eta=data["eta"],
            rounds=tuple(SuccessiveHalvingRound.from_json(r) for r in raw_rounds),
            per_round_budget_cap=data["per_round_budget_cap"],
            total_resource=data["total_resource"],
            budget_ceiling=data["budget_ceiling"],
            final_horizon=data["final_horizon"],
            final_survivors=data["final_survivors"],
            budget_conserved=data["budget_conserved"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


def successive_halving_budget(
    n_initial: int,
    r_initial: float,
    n_rounds: int,
    *,
    eta: int = 2,
) -> SuccessiveHalvingPlan:
    """Compute exact Successive Halving / Hyperband schedule & budget conservation (Theorem 5).

    Per round ``k = 0 .. n_rounds - 1``:
    ``n_k = floor(n_0 / eta^k)``, ``r_k = r_0 * eta^k``, verifying ``n_k * r_k <= n_0 * r_0``
    and total resource ``<= n_rounds * n_0 * r_0`` in exact rational arithmetic.
    """
    n0 = _req_int(n_initial, "n_initial", min_value=1)
    r0 = _req_pos_float(r_initial, "r_initial")
    nr = _req_int(n_rounds, "n_rounds", min_value=1)
    eta_int = _req_int(eta, "eta", min_value=2)

    # Guard against astronomical exponentiation before computing eta ** (nr - 1)
    max_exp = (nr - 1) * math.log2(eta_int) + math.log2(r0)
    if max_exp > 1024.5:
        raise TargetError(
            f"final_horizon r_0 * eta^(n_rounds - 1) overflows float64 "
            f"(r_initial={r0!r}, eta={eta_int}, n_rounds={nr})",
            code=_OVERFLOW,
        )

    r0_frac = Fraction(r0)
    per_round_cap_frac = Fraction(n0) * r0_frac
    ceiling_frac = Fraction(nr) * per_round_cap_frac
    per_round_cap_f = _fraction_round_up(per_round_cap_frac, "per_round_budget_cap")
    ceiling_f = _fraction_round_up(ceiling_frac, "budget_ceiling")

    rounds: list[SuccessiveHalvingRound] = []
    total_frac = Fraction(0)
    eta_pow = 1
    all_ok = True

    for k in range(nr):
        n_k = n0 // eta_pow
        r_k_frac = r0_frac * eta_pow
        cost_k_frac = Fraction(n_k) * r_k_frac
        obeys_exact = cost_k_frac <= per_round_cap_frac
        r_k_f = _fraction_to_float(r_k_frac, f"rounds[{k}].resource_per_candidate")
        cost_k_f = _fraction_round_up(cost_k_frac, f"rounds[{k}].round_resource")
        obeys = obeys_exact and (cost_k_f <= per_round_cap_f)
        all_ok = all_ok and obeys
        rounds.append(
            SuccessiveHalvingRound(
                round_index=k,
                survivors=n_k,
                resource_per_candidate=r_k_f,
                round_resource=cost_k_f,
                obeys_round_cap=obeys,
            )
        )
        total_frac += cost_k_frac
        if k + 1 < nr:
            eta_pow *= eta_int

    final_horizon_frac = r0_frac * eta_pow
    final_horizon_f = _fraction_to_float(final_horizon_frac, "final_horizon")
    total_f = _fraction_round_up(total_frac, "total_resource")
    conserved = all_ok and (total_frac <= ceiling_frac) and (total_f <= ceiling_f)

    return SuccessiveHalvingPlan(
        n_initial=n0,
        r_initial=r0,
        n_rounds=nr,
        eta=eta_int,
        rounds=tuple(rounds),
        per_round_budget_cap=per_round_cap_f,
        total_resource=total_f,
        budget_ceiling=ceiling_f,
        final_horizon=final_horizon_f,
        final_survivors=rounds[-1].survivors,
        budget_conserved=conserved,
    )
