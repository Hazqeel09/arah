"""Strictly-better acceptance gate for INH 7a benchmarks.

Evaluates a benchmark run against a locally supplied comparator record
(``benchmarks/inh7a/baseline.local.json``, git-ignored) with strict checks:

(a) Reductions measured against the ``donor_fp32`` arm in the same run (disk, weight VRAM,
    peak VRAM, cold load speedup) are >= the comparator's recorded values.
(b) Where the comparator is re-measured under the matched workload, arah's absolute values
    are <= the comparator's.
(c) Fidelity is no worse than ``arah_replica``, within the noise band.
(d) All mandatory arah additions are present: exact partition with empty unaccounted set,
    exact errors, selection record with oracle and random arms, reach report,
    ``no-training-observed`` verdict, valid exposure label (``fresh-to-author`` or
    ``held-out``), and Pareto config or replica fallback recorded.
(e) Noise is quantified via exact median and MAD over repeated runs (default >= 5 repeats).
    For (a) and (b), a negative margin is ``fail``; a non-negative margin under
    ``min_mad_margin`` MAD (default 2.0) when noise > 0 is ``inconclusive``; when noise == 0
    a non-negative margin is an exact ``pass``. For (c), a non-negative margin is ``pass``,
    a negative margin strictly inside ``(-min_mad_margin * MAD, 0)`` is ``inconclusive``,
    and a negative margin at or beyond ``-min_mad_margin * MAD`` (or with zero noise) is
    ``fail``.
(f) Every arm in the run MUST share the exact same ``workload_digest``; otherwise
    :class:`CompositeComparisonError` is raised.

The overall verdict is ``"strictly-better"`` iff every check is ``"pass"``, ``"fail"`` if
any check is ``"fail"``, and ``"inconclusive"`` otherwise.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np

from arah._canonical import canonical_dumps, canonical_loads
from arah._util import HEX64_RE
from arah.errors import ArahError, CanonicalFormError, CanonicalTypeError

__all__ = [
    "ACCEPTABLE_EXPOSURE_LABELS",
    "DEFAULT_MIN_MAD_MARGIN",
    "DEFAULT_MIN_REPEATS",
    "REQUIRED_TRAINING_FREE_VERDICT",
    "ArmMeasurement",
    "BaselineRecord",
    "BenchmarkResults",
    "CheckResult",
    "CheckStatus",
    "ComparatorStatus",
    "CompositeComparisonError",
    "GateError",
    "GateReport",
    "OverallVerdict",
    "RemeasuredAbsolutes",
    "RequiredAdditions",
    "evaluate",
    "main",
    "median_and_mad",
]

CheckStatus = Literal["pass", "fail", "inconclusive"]
OverallVerdict = Literal["strictly-better", "fail", "inconclusive"]
ComparatorStatus = Literal["remeasured", "not-remeasured"]

DEFAULT_MIN_MAD_MARGIN: float = 2.0
DEFAULT_MIN_REPEATS: int = 5
REQUIRED_TRAINING_FREE_VERDICT: str = "no-training-observed"
ACCEPTABLE_EXPOSURE_LABELS: frozenset[str] = frozenset({"fresh-to-author", "held-out"})

_CHECK_STATUSES = frozenset({"pass", "fail", "inconclusive"})
_OVERALL_VERDICTS = frozenset({"strictly-better", "fail", "inconclusive"})
_COMPARATOR_STATUSES = frozenset({"remeasured", "not-remeasured"})

_REMEASURED_KEYS = frozenset(
    {"workload_digest", "disk_mb", "weight_vram_mb", "peak_vram_mb", "load_s"}
)
_BASELINE_KEYS = frozenset(
    {
        "disk_reduction_pct",
        "weight_vram_reduction_pct",
        "peak_vram_reduction_pct",
        "cold_load_speedup",
        "raw_param_count",
        "int8_param_count",
        "int8_tensor_count",
        "total_tensor_count",
        "alias_count",
        "remeasured_absolutes",
    }
)
_ARM_KEYS = frozenset(
    {
        "arm_name",
        "workload_digest",
        "config_digest",
        "disk_mb",
        "weight_vram_mb",
        "peak_vram_mb",
        "load_s",
        "fidelity",
    }
)
_ADDITIONS_KEYS = frozenset(
    {
        "partition_exact",
        "unaccounted_count",
        "has_exact_errors",
        "has_selection_record",
        "has_oracle_arm",
        "has_random_arm",
        "has_reach_report",
        "training_free_verdict",
        "exposure_label",
        "exposure_evidence",
        "pareto_or_replica_recorded",
    }
)
_RESULTS_KEYS = frozenset(
    {
        "donor_fp32",
        "arah_replica",
        "arah_candidate",
        "additions",
        "comparator_remeasured",
        "arah_random",
        "fidelity_higher_is_better",
    }
)
_CHECK_KEYS = frozenset({"name", "status", "margin", "noise_mad", "margin_in_mad", "detail"})
_REPORT_KEYS = frozenset(
    {
        "overall",
        "checks",
        "workload_digest",
        "comparator_status",
        "min_mad_margin",
        "min_repeats",
    }
)


class GateError(ArahError):
    """Benchmark gate input validation or evaluation error (code ``bench.gate.*``)."""

    default_code = "bench.gate.invalid"


class CompositeComparisonError(GateError):
    """Refusal to compare arms measured on different workloads (code ``bench.composite``)."""

    default_code = "bench.composite"


# --------------------------------------------------------------------------- validation helpers


def _exact_keys(d: object, keys: frozenset[str], where: str) -> dict[str, Any]:
    if type(d) is not dict:
        raise GateError(f"{where}: must be a JSON object, got {type(d).__name__}", path=where)
    if set(d) != keys:
        missing = sorted(keys - set(d))
        extra = sorted(map(str, set(d) - keys))
        raise GateError(
            f"{where}: needs exactly keys {sorted(keys)}; missing {missing}, unexpected {extra}",
            path=where,
        )
    return d


def _coerce_float(val: object, where: str, *, strict_json: bool = False) -> float:
    if not strict_json and isinstance(val, np.floating):
        val = float(val)
    if type(val) is not float or not math.isfinite(val):
        raise GateError(f"{where}: must be a finite float, got {val!r}", path=where)
    return val


def _coerce_pos_float(val: object, where: str, *, strict_json: bool = False) -> float:
    f = _coerce_float(val, where, strict_json=strict_json)
    if f <= 0.0:
        raise GateError(f"{where}: must be > 0.0, got {f!r}", path=where)
    return f


def _coerce_nonneg_float(val: object, where: str, *, strict_json: bool = False) -> float:
    f = _coerce_float(val, where, strict_json=strict_json)
    if f < 0.0:
        raise GateError(f"{where}: must be >= 0.0, got {f!r}", path=where)
    return f


def _coerce_nonneg_int(val: object, where: str, *, strict_json: bool = False) -> int:
    if not strict_json and isinstance(val, np.integer) and not isinstance(val, np.bool_):
        val = int(val)
    if type(val) is not int or val < 0:
        raise GateError(f"{where}: must be a non-negative int, got {val!r}", path=where)
    return val


def _check_bool(val: object, where: str) -> bool:
    if type(val) is not bool:
        raise GateError(f"{where}: must be bool, got {val!r}", path=where)
    return val


def _check_nonempty_str(val: object, where: str) -> str:
    if type(val) is not str or not val or val.strip() != val:
        raise GateError(f"{where}: must be a non-empty trimmed string, got {val!r}", path=where)
    return val


def _check_hex64(val: object, where: str) -> str:
    if type(val) is not str or not HEX64_RE.fullmatch(val):
        raise GateError(
            f"{where}: must be a 64-character lowercase hex digest, got {val!r}",
            path=where,
        )
    return val


def _coerce_float_tuple(
    vals: object,
    where: str,
    *,
    positive: bool = False,
    nonneg: bool = False,
    strict_json: bool = False,
) -> tuple[float, ...]:
    seq: Sequence[object]
    if strict_json:
        if type(vals) is not list:
            raise GateError(
                f"{where}: must be a list of floats, got {type(vals).__name__}",
                path=where,
            )
        seq = vals
    else:
        if type(vals) is not tuple:
            raise GateError(
                f"{where}: must be a tuple of floats, got {type(vals).__name__}",
                path=where,
            )
        seq = vals
    if len(seq) == 0:
        raise GateError(f"{where}: must contain at least one measurement", path=where)
    out: list[float] = []
    for i, item in enumerate(seq):
        loc = f"{where}[{i}]"
        if positive:
            out.append(_coerce_pos_float(item, loc, strict_json=strict_json))
        elif nonneg:
            out.append(_coerce_nonneg_float(item, loc, strict_json=strict_json))
        else:
            out.append(_coerce_float(item, loc, strict_json=strict_json))
    return tuple(out)


# --------------------------------------------------------------------------- data models


@dataclass(frozen=True)
class RemeasuredAbsolutes:
    """Optional single-point comparator absolutes stored inside ``BaselineRecord``."""

    workload_digest: str
    disk_mb: float
    weight_vram_mb: float
    peak_vram_mb: float
    load_s: float

    def __post_init__(self) -> None:
        _check_hex64(self.workload_digest, "remeasured.workload_digest")
        object.__setattr__(self, "disk_mb", _coerce_pos_float(self.disk_mb, "remeasured.disk_mb"))
        object.__setattr__(
            self,
            "weight_vram_mb",
            _coerce_nonneg_float(self.weight_vram_mb, "remeasured.weight_vram_mb"),
        )
        object.__setattr__(
            self,
            "peak_vram_mb",
            _coerce_nonneg_float(self.peak_vram_mb, "remeasured.peak_vram_mb"),
        )
        object.__setattr__(self, "load_s", _coerce_pos_float(self.load_s, "remeasured.load_s"))

    def to_json(self) -> dict[str, Any]:
        return {
            "workload_digest": self.workload_digest,
            "disk_mb": self.disk_mb,
            "weight_vram_mb": self.weight_vram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "load_s": self.load_s,
        }

    @classmethod
    def from_json(cls, d: object) -> RemeasuredAbsolutes:
        m = _exact_keys(d, _REMEASURED_KEYS, "remeasured_absolutes")
        return cls(
            workload_digest=_check_hex64(m["workload_digest"], "remeasured.workload_digest"),
            disk_mb=_coerce_pos_float(m["disk_mb"], "remeasured.disk_mb", strict_json=True),
            weight_vram_mb=_coerce_nonneg_float(
                m["weight_vram_mb"], "remeasured.weight_vram_mb", strict_json=True
            ),
            peak_vram_mb=_coerce_nonneg_float(
                m["peak_vram_mb"], "remeasured.peak_vram_mb", strict_json=True
            ),
            load_s=_coerce_pos_float(m["load_s"], "remeasured.load_s", strict_json=True),
        )


@dataclass(frozen=True)
class BaselineRecord:
    """Comparator metrics loaded from git-ignored ``benchmarks/inh7a/baseline.local.json``."""

    disk_reduction_pct: float
    weight_vram_reduction_pct: float
    peak_vram_reduction_pct: float
    cold_load_speedup: float
    raw_param_count: int
    int8_param_count: int
    int8_tensor_count: int
    total_tensor_count: int
    alias_count: int
    remeasured_absolutes: RemeasuredAbsolutes | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "disk_reduction_pct",
            "weight_vram_reduction_pct",
            "peak_vram_reduction_pct",
        ):
            v = _coerce_nonneg_float(getattr(self, field_name), f"baseline.{field_name}")
            if v >= 100.0:
                raise GateError(
                    f"baseline.{field_name}: must be in [0.0, 100.0), got {v!r}",
                    path=f"baseline.{field_name}",
                )
            object.__setattr__(self, field_name, v)

        object.__setattr__(
            self,
            "cold_load_speedup",
            _coerce_pos_float(self.cold_load_speedup, "baseline.cold_load_speedup"),
        )
        for int_field in (
            "raw_param_count",
            "int8_param_count",
            "int8_tensor_count",
            "total_tensor_count",
            "alias_count",
        ):
            object.__setattr__(
                self,
                int_field,
                _coerce_nonneg_int(getattr(self, int_field), f"baseline.{int_field}"),
            )
        if self.int8_param_count > self.raw_param_count:
            raise GateError(
                f"baseline.int8_param_count ({self.int8_param_count}) exceeds "
                f"raw_param_count ({self.raw_param_count})",
                path="baseline.int8_param_count",
            )
        if self.int8_tensor_count > self.total_tensor_count:
            raise GateError(
                f"baseline.int8_tensor_count ({self.int8_tensor_count}) exceeds "
                f"total_tensor_count ({self.total_tensor_count})",
                path="baseline.int8_tensor_count",
            )
        if self.remeasured_absolutes is not None and not isinstance(
            self.remeasured_absolutes, RemeasuredAbsolutes
        ):
            raise GateError(
                "baseline.remeasured_absolutes must be RemeasuredAbsolutes or None",
                path="baseline.remeasured_absolutes",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "disk_reduction_pct": self.disk_reduction_pct,
            "weight_vram_reduction_pct": self.weight_vram_reduction_pct,
            "peak_vram_reduction_pct": self.peak_vram_reduction_pct,
            "cold_load_speedup": self.cold_load_speedup,
            "raw_param_count": self.raw_param_count,
            "int8_param_count": self.int8_param_count,
            "int8_tensor_count": self.int8_tensor_count,
            "total_tensor_count": self.total_tensor_count,
            "alias_count": self.alias_count,
            "remeasured_absolutes": (
                None if self.remeasured_absolutes is None else self.remeasured_absolutes.to_json()
            ),
        }

    @classmethod
    def from_json(cls, d: object) -> BaselineRecord:
        m = _exact_keys(d, _BASELINE_KEYS, "baseline")
        raw_rem = m["remeasured_absolutes"]
        rem = None if raw_rem is None else RemeasuredAbsolutes.from_json(raw_rem)
        return cls(
            disk_reduction_pct=_coerce_nonneg_float(
                m["disk_reduction_pct"], "baseline.disk_reduction_pct", strict_json=True
            ),
            weight_vram_reduction_pct=_coerce_nonneg_float(
                m["weight_vram_reduction_pct"],
                "baseline.weight_vram_reduction_pct",
                strict_json=True,
            ),
            peak_vram_reduction_pct=_coerce_nonneg_float(
                m["peak_vram_reduction_pct"],
                "baseline.peak_vram_reduction_pct",
                strict_json=True,
            ),
            cold_load_speedup=_coerce_pos_float(
                m["cold_load_speedup"], "baseline.cold_load_speedup", strict_json=True
            ),
            raw_param_count=_coerce_nonneg_int(
                m["raw_param_count"], "baseline.raw_param_count", strict_json=True
            ),
            int8_param_count=_coerce_nonneg_int(
                m["int8_param_count"], "baseline.int8_param_count", strict_json=True
            ),
            int8_tensor_count=_coerce_nonneg_int(
                m["int8_tensor_count"], "baseline.int8_tensor_count", strict_json=True
            ),
            total_tensor_count=_coerce_nonneg_int(
                m["total_tensor_count"], "baseline.total_tensor_count", strict_json=True
            ),
            alias_count=_coerce_nonneg_int(
                m["alias_count"], "baseline.alias_count", strict_json=True
            ),
            remeasured_absolutes=rem,
        )

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_canonical_json(cls, text: str) -> BaselineRecord:
        try:
            obj = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise GateError(f"invalid canonical JSON for baseline: {exc}") from None
        return cls.from_json(obj)


@dataclass(frozen=True)
class ArmMeasurement:
    """Repeated measurements for one benchmark arm under a pinned workload and config."""

    arm_name: str
    workload_digest: str
    config_digest: str
    disk_mb: tuple[float, ...]
    weight_vram_mb: tuple[float, ...]
    peak_vram_mb: tuple[float, ...]
    load_s: tuple[float, ...]
    fidelity: tuple[float, ...]

    def __post_init__(self) -> None:
        _check_nonempty_str(self.arm_name, "arm.arm_name")
        _check_hex64(self.workload_digest, "arm.workload_digest")
        _check_hex64(self.config_digest, "arm.config_digest")
        object.__setattr__(
            self, "disk_mb", _coerce_float_tuple(self.disk_mb, "arm.disk_mb", positive=True)
        )
        object.__setattr__(
            self,
            "weight_vram_mb",
            _coerce_float_tuple(self.weight_vram_mb, "arm.weight_vram_mb", nonneg=True),
        )
        object.__setattr__(
            self,
            "peak_vram_mb",
            _coerce_float_tuple(self.peak_vram_mb, "arm.peak_vram_mb", nonneg=True),
        )
        object.__setattr__(
            self, "load_s", _coerce_float_tuple(self.load_s, "arm.load_s", positive=True)
        )
        object.__setattr__(self, "fidelity", _coerce_float_tuple(self.fidelity, "arm.fidelity"))

    def to_json(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "workload_digest": self.workload_digest,
            "config_digest": self.config_digest,
            "disk_mb": list(self.disk_mb),
            "weight_vram_mb": list(self.weight_vram_mb),
            "peak_vram_mb": list(self.peak_vram_mb),
            "load_s": list(self.load_s),
            "fidelity": list(self.fidelity),
        }

    @classmethod
    def from_json(cls, d: object) -> ArmMeasurement:
        m = _exact_keys(d, _ARM_KEYS, "arm")
        return cls(
            arm_name=_check_nonempty_str(m["arm_name"], "arm.arm_name"),
            workload_digest=_check_hex64(m["workload_digest"], "arm.workload_digest"),
            config_digest=_check_hex64(m["config_digest"], "arm.config_digest"),
            disk_mb=_coerce_float_tuple(
                m["disk_mb"], "arm.disk_mb", positive=True, strict_json=True
            ),
            weight_vram_mb=_coerce_float_tuple(
                m["weight_vram_mb"], "arm.weight_vram_mb", nonneg=True, strict_json=True
            ),
            peak_vram_mb=_coerce_float_tuple(
                m["peak_vram_mb"], "arm.peak_vram_mb", nonneg=True, strict_json=True
            ),
            load_s=_coerce_float_tuple(m["load_s"], "arm.load_s", positive=True, strict_json=True),
            fidelity=_coerce_float_tuple(m["fidelity"], "arm.fidelity", strict_json=True),
        )


@dataclass(frozen=True)
class RequiredAdditions:
    """Audit record of the mandatory arah provenance and certification additions."""

    partition_exact: bool
    unaccounted_count: int
    has_exact_errors: bool
    has_selection_record: bool
    has_oracle_arm: bool
    has_random_arm: bool
    has_reach_report: bool
    training_free_verdict: str
    exposure_label: str
    pareto_or_replica_recorded: bool
    exposure_evidence: str | None = None

    def __post_init__(self) -> None:
        for b_field in (
            "partition_exact",
            "has_exact_errors",
            "has_selection_record",
            "has_oracle_arm",
            "has_random_arm",
            "has_reach_report",
            "pareto_or_replica_recorded",
        ):
            _check_bool(getattr(self, b_field), f"additions.{b_field}")
        object.__setattr__(
            self,
            "unaccounted_count",
            _coerce_nonneg_int(self.unaccounted_count, "additions.unaccounted_count"),
        )
        _check_nonempty_str(self.training_free_verdict, "additions.training_free_verdict")
        _check_nonempty_str(self.exposure_label, "additions.exposure_label")
        if self.exposure_evidence is not None and type(self.exposure_evidence) is not str:
            raise GateError(
                f"additions.exposure_evidence: must be str or None, got {self.exposure_evidence!r}",
                path="additions.exposure_evidence",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "partition_exact": self.partition_exact,
            "unaccounted_count": self.unaccounted_count,
            "has_exact_errors": self.has_exact_errors,
            "has_selection_record": self.has_selection_record,
            "has_oracle_arm": self.has_oracle_arm,
            "has_random_arm": self.has_random_arm,
            "has_reach_report": self.has_reach_report,
            "training_free_verdict": self.training_free_verdict,
            "exposure_label": self.exposure_label,
            "exposure_evidence": self.exposure_evidence,
            "pareto_or_replica_recorded": self.pareto_or_replica_recorded,
        }

    @classmethod
    def from_json(cls, d: object) -> RequiredAdditions:
        m = _exact_keys(d, _ADDITIONS_KEYS, "additions")
        raw_ev = m["exposure_evidence"]
        if raw_ev is not None and type(raw_ev) is not str:
            raise GateError(
                f"additions.exposure_evidence: must be str or None, got {raw_ev!r}",
                path="additions.exposure_evidence",
            )
        return cls(
            partition_exact=_check_bool(m["partition_exact"], "additions.partition_exact"),
            unaccounted_count=_coerce_nonneg_int(
                m["unaccounted_count"], "additions.unaccounted_count", strict_json=True
            ),
            has_exact_errors=_check_bool(m["has_exact_errors"], "additions.has_exact_errors"),
            has_selection_record=_check_bool(
                m["has_selection_record"], "additions.has_selection_record"
            ),
            has_oracle_arm=_check_bool(m["has_oracle_arm"], "additions.has_oracle_arm"),
            has_random_arm=_check_bool(m["has_random_arm"], "additions.has_random_arm"),
            has_reach_report=_check_bool(m["has_reach_report"], "additions.has_reach_report"),
            training_free_verdict=_check_nonempty_str(
                m["training_free_verdict"], "additions.training_free_verdict"
            ),
            exposure_label=_check_nonempty_str(m["exposure_label"], "additions.exposure_label"),
            pareto_or_replica_recorded=_check_bool(
                m["pareto_or_replica_recorded"], "additions.pareto_or_replica_recorded"
            ),
            exposure_evidence=raw_ev,
        )


@dataclass(frozen=True)
class BenchmarkResults:
    """Complete arm measurements and required additions from one benchmark run."""

    donor_fp32: ArmMeasurement
    arah_replica: ArmMeasurement
    arah_candidate: ArmMeasurement
    additions: RequiredAdditions
    comparator_remeasured: ArmMeasurement | None = None
    arah_random: ArmMeasurement | None = None
    fidelity_higher_is_better: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.donor_fp32, ArmMeasurement):
            raise GateError("results.donor_fp32 must be ArmMeasurement", path="results.donor_fp32")
        if not isinstance(self.arah_replica, ArmMeasurement):
            raise GateError(
                "results.arah_replica must be ArmMeasurement", path="results.arah_replica"
            )
        if not isinstance(self.arah_candidate, ArmMeasurement):
            raise GateError(
                "results.arah_candidate must be ArmMeasurement", path="results.arah_candidate"
            )
        if not isinstance(self.additions, RequiredAdditions):
            raise GateError("results.additions must be RequiredAdditions", path="results.additions")
        if self.comparator_remeasured is not None and not isinstance(
            self.comparator_remeasured, ArmMeasurement
        ):
            raise GateError(
                "results.comparator_remeasured must be ArmMeasurement or None",
                path="results.comparator_remeasured",
            )
        if self.arah_random is not None and not isinstance(self.arah_random, ArmMeasurement):
            raise GateError(
                "results.arah_random must be ArmMeasurement or None",
                path="results.arah_random",
            )
        _check_bool(self.fidelity_higher_is_better, "results.fidelity_higher_is_better")

    def to_json(self) -> dict[str, Any]:
        return {
            "donor_fp32": self.donor_fp32.to_json(),
            "arah_replica": self.arah_replica.to_json(),
            "arah_candidate": self.arah_candidate.to_json(),
            "additions": self.additions.to_json(),
            "comparator_remeasured": (
                None if self.comparator_remeasured is None else self.comparator_remeasured.to_json()
            ),
            "arah_random": None if self.arah_random is None else self.arah_random.to_json(),
            "fidelity_higher_is_better": self.fidelity_higher_is_better,
        }

    @classmethod
    def from_json(cls, d: object) -> BenchmarkResults:
        m = _exact_keys(d, _RESULTS_KEYS, "results")
        raw_comp = m["comparator_remeasured"]
        raw_rand = m["arah_random"]
        return cls(
            donor_fp32=ArmMeasurement.from_json(m["donor_fp32"]),
            arah_replica=ArmMeasurement.from_json(m["arah_replica"]),
            arah_candidate=ArmMeasurement.from_json(m["arah_candidate"]),
            additions=RequiredAdditions.from_json(m["additions"]),
            comparator_remeasured=None if raw_comp is None else ArmMeasurement.from_json(raw_comp),
            arah_random=None if raw_rand is None else ArmMeasurement.from_json(raw_rand),
            fidelity_higher_is_better=_check_bool(
                m["fidelity_higher_is_better"], "results.fidelity_higher_is_better"
            ),
        )

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_canonical_json(cls, text: str) -> BenchmarkResults:
        try:
            obj = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise GateError(f"invalid canonical JSON for results: {exc}") from None
        return cls.from_json(obj)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one gate check."""

    name: str
    status: CheckStatus
    margin: float | None
    noise_mad: float | None
    margin_in_mad: float | None
    detail: str

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "check.name")
        if type(self.status) is not str or self.status not in _CHECK_STATUSES:
            raise GateError(
                f"check.status must be one of {sorted(_CHECK_STATUSES)}, got {self.status!r}",
                path="check.status",
            )
        if self.margin is not None:
            object.__setattr__(self, "margin", _coerce_float(self.margin, "check.margin"))
        if self.noise_mad is not None:
            object.__setattr__(
                self, "noise_mad", _coerce_nonneg_float(self.noise_mad, "check.noise_mad")
            )
        if self.margin_in_mad is not None:
            object.__setattr__(
                self, "margin_in_mad", _coerce_float(self.margin_in_mad, "check.margin_in_mad")
            )
        _check_nonempty_str(self.detail, "check.detail")

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "margin": self.margin,
            "noise_mad": self.noise_mad,
            "margin_in_mad": self.margin_in_mad,
            "detail": self.detail,
        }

    @classmethod
    def from_json(cls, d: object) -> CheckResult:
        m = _exact_keys(d, _CHECK_KEYS, "check")
        return cls(
            name=_check_nonempty_str(m["name"], "check.name"),
            status=m["status"],
            margin=(
                None
                if m["margin"] is None
                else _coerce_float(m["margin"], "check.margin", strict_json=True)
            ),
            noise_mad=(
                None
                if m["noise_mad"] is None
                else _coerce_nonneg_float(m["noise_mad"], "check.noise_mad", strict_json=True)
            ),
            margin_in_mad=(
                None
                if m["margin_in_mad"] is None
                else _coerce_float(m["margin_in_mad"], "check.margin_in_mad", strict_json=True)
            ),
            detail=_check_nonempty_str(m["detail"], "check.detail"),
        )


@dataclass(frozen=True)
class GateReport:
    """Final gate verdict and per-check breakdown."""

    overall: OverallVerdict
    checks: tuple[CheckResult, ...]
    workload_digest: str
    comparator_status: ComparatorStatus
    min_mad_margin: float
    min_repeats: int

    def __post_init__(self) -> None:
        if type(self.overall) is not str or self.overall not in _OVERALL_VERDICTS:
            raise GateError(
                f"report.overall must be one of {sorted(_OVERALL_VERDICTS)}, got {self.overall!r}",
                path="report.overall",
            )
        if type(self.checks) is not tuple or len(self.checks) == 0:
            raise GateError(
                "report.checks must be a non-empty tuple of CheckResult",
                path="report.checks",
            )
        for i, c in enumerate(self.checks):
            if not isinstance(c, CheckResult):
                raise GateError(
                    f"report.checks[{i}] must be CheckResult, got {type(c).__name__}",
                    path=f"report.checks[{i}]",
                )
        _check_hex64(self.workload_digest, "report.workload_digest")
        if (
            type(self.comparator_status) is not str
            or self.comparator_status not in _COMPARATOR_STATUSES
        ):
            raise GateError(
                f"report.comparator_status must be one of {sorted(_COMPARATOR_STATUSES)}, "
                f"got {self.comparator_status!r}",
                path="report.comparator_status",
            )
        object.__setattr__(
            self,
            "min_mad_margin",
            _coerce_pos_float(self.min_mad_margin, "report.min_mad_margin"),
        )
        mr = _coerce_nonneg_int(self.min_repeats, "report.min_repeats")
        if mr < 3:
            raise GateError(f"report.min_repeats must be >= 3, got {mr}", path="report.min_repeats")
        object.__setattr__(self, "min_repeats", mr)

    def to_json(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "checks": [c.to_json() for c in self.checks],
            "workload_digest": self.workload_digest,
            "comparator_status": self.comparator_status,
            "min_mad_margin": self.min_mad_margin,
            "min_repeats": self.min_repeats,
        }

    @classmethod
    def from_json(cls, d: object) -> GateReport:
        m = _exact_keys(d, _REPORT_KEYS, "report")
        raw_checks = m["checks"]
        if type(raw_checks) is not list:
            raise GateError(
                f"report.checks must be a list, got {type(raw_checks).__name__}",
                path="report.checks",
            )
        return cls(
            overall=m["overall"],
            checks=tuple(CheckResult.from_json(c) for c in raw_checks),
            workload_digest=_check_hex64(m["workload_digest"], "report.workload_digest"),
            comparator_status=m["comparator_status"],
            min_mad_margin=_coerce_pos_float(
                m["min_mad_margin"], "report.min_mad_margin", strict_json=True
            ),
            min_repeats=_coerce_nonneg_int(
                m["min_repeats"], "report.min_repeats", strict_json=True
            ),
        )

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_canonical_json(cls, text: str) -> GateReport:
        try:
            obj = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise GateError(f"invalid canonical JSON for report: {exc}") from None
        return cls.from_json(obj)


# --------------------------------------------------------------------------- statistics & gate


def _exact_median_fraction(sorted_vals: Sequence[Fraction]) -> Fraction:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2


def _fraction_to_finite_float(val: Fraction) -> float | None:
    try:
        out = float(val)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _fmt_fraction(val: Fraction, fmt: str = ".4f") -> str:
    f = _fraction_to_finite_float(val)
    if f is not None:
        return format(f, fmt)
    sign = "-" if val < 0 else ""
    return f"{sign}>1e308"


def _quadrature_display(
    margin_f: Fraction,
    noise_t1: Fraction,
    noise_t2: Fraction,
) -> tuple[Fraction, float | None, float | None, float | None]:
    """Return ``(noise_sq, margin_disp, noise_disp, ratio_disp)`` without float overflow."""
    noise_sq = noise_t1 * noise_t1 + noise_t2 * noise_t2
    margin_disp = _fraction_to_finite_float(margin_f)
    if noise_sq == 0:
        return noise_sq, margin_disp, 0.0, None
    scale = noise_t1 if noise_t1 >= noise_t2 else noise_t2
    h = math.hypot(float(noise_t1 / scale), float(noise_t2 / scale))
    scale_flt = _fraction_to_finite_float(scale)
    if scale_flt is None:
        noise_disp: float | None = None
    else:
        n_val = scale_flt * h
        noise_disp = n_val if math.isfinite(n_val) else None
    q = _fraction_to_finite_float(margin_f / scale)
    if q is None:
        ratio_disp: float | None = None
    else:
        r_val = q / h
        ratio_disp = r_val if math.isfinite(r_val) else None
    return noise_sq, margin_disp, noise_disp, ratio_disp


def _median_and_mad_exact(values: Sequence[float]) -> tuple[Fraction, Fraction]:
    if not isinstance(values, Sequence) or isinstance(values, str | bytes | bytearray):
        raise GateError(
            f"median_and_mad requires a sequence of finite floats, got {type(values).__name__}",
            code="bench.gate.invalid",
            path="values",
        )
    if len(values) == 0:
        raise GateError(
            "median_and_mad requires at least one value",
            code="bench.gate.empty",
        )
    fracs: list[Fraction] = []
    for i, x in enumerate(values):
        f = _coerce_float(x, f"values[{i}]")
        fracs.append(Fraction(f))
    fracs.sort()
    med_f = _exact_median_fraction(fracs)
    devs = sorted(abs(x - med_f) for x in fracs)
    mad_f = _exact_median_fraction(devs)
    return med_f, mad_f


def median_and_mad(values: Sequence[float]) -> tuple[float, float]:
    """Compute exact median and median absolute deviation ``median(|x_i - median(x)|)``.

    Uses exact rational arithmetic (:class:`fractions.Fraction`) so deviations and medians
    suffer no cancellation or overflow. Requires at least one finite float.
    """
    med_f, mad_f = _median_and_mad_exact(values)
    return float(med_f), float(mad_f)


def _check_positive_margin(
    *,
    name: str,
    margin_f: Fraction,
    noise_t1: Fraction,
    noise_t2: Fraction,
    min_mad_margin: float,
    detail_prefix: str,
) -> CheckResult:
    """Decision rule for checks (a) and (b) in exact rational arithmetic:

    - ``margin < 0`` -> ``"fail"``
    - ``margin >= 0`` and ``noise_mad == 0`` -> ``"pass"`` (exact zero-noise match/improvement)
    - ``margin >= 0`` and ``noise_mad > 0`` -> ``"pass"`` iff
      ``margin^2 >= (min_mad_margin)^2 * noise_mad^2``, else ``"inconclusive"``.
    """
    noise_sq, margin_disp, noise_disp, ratio_disp = _quadrature_display(
        margin_f, noise_t1, noise_t2
    )
    min_mad_f = Fraction(min_mad_margin)
    margin_str = _fmt_fraction(margin_f, "+.6g")

    if margin_f < 0:
        return CheckResult(
            name=name,
            status="fail",
            margin=margin_disp,
            noise_mad=noise_disp,
            margin_in_mad=ratio_disp,
            detail=f"{detail_prefix}; regression of {_fmt_fraction(margin_f, '.6g')}",
        )
    if noise_sq == 0:
        return CheckResult(
            name=name,
            status="pass",
            margin=margin_disp,
            noise_mad=0.0,
            margin_in_mad=None,
            detail=f"{detail_prefix}; exact zero-noise margin {margin_str}",
        )
    if margin_f * margin_f >= min_mad_f * min_mad_f * noise_sq:
        ratio_txt = f"{ratio_disp:.3f} MAD" if ratio_disp is not None else ">finite MAD"
        return CheckResult(
            name=name,
            status="pass",
            margin=margin_disp,
            noise_mad=noise_disp,
            margin_in_mad=ratio_disp,
            detail=(f"{detail_prefix}; margin {margin_str} ({ratio_txt} >= {min_mad_margin:.3f})"),
        )
    ratio_txt = f"{ratio_disp:.3f} MAD" if ratio_disp is not None else "n/a MAD"
    return CheckResult(
        name=name,
        status="inconclusive",
        margin=margin_disp,
        noise_mad=noise_disp,
        margin_in_mad=ratio_disp,
        detail=f"{detail_prefix}; margin {margin_str} ({ratio_txt} < {min_mad_margin:.3f})",
    )


def _check_non_inferiority(
    *,
    name: str,
    margin_f: Fraction,
    noise_t1: Fraction,
    noise_t2: Fraction,
    min_mad_margin: float,
    detail_prefix: str,
) -> CheckResult:
    """Decision rule for check (c) (fidelity vs replica) in exact rational arithmetic:

    - ``margin >= 0`` -> ``"pass"`` (candidate median is at least as good as replica)
    - ``margin < 0`` and ``noise_mad == 0`` -> ``"fail"`` (deterministic degradation)
    - ``margin < 0`` and ``noise_mad > 0``:
      - ``margin^2 >= (min_mad_margin)^2 * noise_mad^2`` -> ``"fail"``
      - otherwise -> ``"inconclusive"``
    """
    noise_sq, margin_disp, noise_disp, ratio_disp = _quadrature_display(
        margin_f, noise_t1, noise_t2
    )
    min_mad_f = Fraction(min_mad_margin)

    if margin_f >= 0:
        return CheckResult(
            name=name,
            status="pass",
            margin=margin_disp,
            noise_mad=noise_disp,
            margin_in_mad=ratio_disp,
            detail=f"{detail_prefix}; non-inferior margin {_fmt_fraction(margin_f, '+.6g')}",
        )
    if noise_sq == 0:
        return CheckResult(
            name=name,
            status="fail",
            margin=margin_disp,
            noise_mad=0.0,
            margin_in_mad=None,
            detail=f"{detail_prefix}; deterministic fidelity drop {_fmt_fraction(margin_f, '.6g')}",
        )
    if margin_f * margin_f >= min_mad_f * min_mad_f * noise_sq:
        ratio_txt = f"{ratio_disp:.3f} MAD" if ratio_disp is not None else "<-finite MAD"
        return CheckResult(
            name=name,
            status="fail",
            margin=margin_disp,
            noise_mad=noise_disp,
            margin_in_mad=ratio_disp,
            detail=f"{detail_prefix}; fidelity drop {_fmt_fraction(margin_f, '.6g')} ({ratio_txt})",
        )
    ratio_txt = f"{ratio_disp:.3f} MAD" if ratio_disp is not None else "n/a MAD"
    return CheckResult(
        name=name,
        status="inconclusive",
        margin=margin_disp,
        noise_mad=noise_disp,
        margin_in_mad=ratio_disp,
        detail=(
            f"{detail_prefix}; fidelity dip {_fmt_fraction(margin_f, '.6g')} within noise band "
            f"({ratio_txt}, threshold -{min_mad_margin:.3f})"
        ),
    )


def _eval_reduction_pct(
    *,
    name: str,
    donor_vals: tuple[float, ...],
    arah_vals: tuple[float, ...],
    recorded_pct: float,
    min_mad_margin: float,
) -> CheckResult:
    med_d, mad_d = _median_and_mad_exact(donor_vals)
    med_a, mad_a = _median_and_mad_exact(arah_vals)
    if med_d <= 0:
        raise GateError(
            f"{name}: donor_fp32 median must be > 0 to compute percentage reduction, "
            f"got {float(med_d)!r}",
            code="bench.gate.zero_denominator",
            path=name,
        )
    observed_pct_f = Fraction(100) * (med_d - med_a) / med_d
    noise_t1 = Fraction(100) * mad_a / med_d
    noise_t2 = Fraction(100) * med_a * mad_d / (med_d * med_d)
    margin_f = observed_pct_f - Fraction(recorded_pct)
    return _check_positive_margin(
        name=name,
        margin_f=margin_f,
        noise_t1=noise_t1,
        noise_t2=noise_t2,
        min_mad_margin=min_mad_margin,
        detail_prefix=(
            f"observed={_fmt_fraction(observed_pct_f, '.4f')}% vs recorded={recorded_pct:.4f}%"
        ),
    )


def _eval_speedup(
    *,
    name: str,
    donor_vals: tuple[float, ...],
    arah_vals: tuple[float, ...],
    recorded_speedup: float,
    min_mad_margin: float,
) -> CheckResult:
    med_d, mad_d = _median_and_mad_exact(donor_vals)
    med_a, mad_a = _median_and_mad_exact(arah_vals)
    if med_a <= 0 or med_d <= 0:
        raise GateError(
            f"{name}: load times must be > 0 to compute speedup",
            code="bench.gate.zero_denominator",
            path=name,
        )
    observed_f = med_d / med_a
    noise_t1 = mad_d / med_a
    noise_t2 = med_d * mad_a / (med_a * med_a)
    margin_f = observed_f - Fraction(recorded_speedup)
    return _check_positive_margin(
        name=name,
        margin_f=margin_f,
        noise_t1=noise_t1,
        noise_t2=noise_t2,
        min_mad_margin=min_mad_margin,
        detail_prefix=(
            f"observed={_fmt_fraction(observed_f, '.4f')}x vs recorded={recorded_speedup:.4f}x"
        ),
    )


def _eval_additions(additions: RequiredAdditions) -> list[CheckResult]:
    def _bool_chk(name: str, ok: bool, pass_msg: str, fail_msg: str) -> CheckResult:
        return CheckResult(
            name=name,
            status="pass" if ok else "fail",
            margin=None,
            noise_mad=None,
            margin_in_mad=None,
            detail=pass_msg if ok else fail_msg,
        )

    exposure_valid_label = additions.exposure_label in ACCEPTABLE_EXPOSURE_LABELS
    exposure_has_evidence = additions.exposure_evidence is not None and bool(
        additions.exposure_evidence.strip()
    )
    exposure_ok = exposure_valid_label and (
        additions.exposure_label != "held-out" or exposure_has_evidence
    )
    if not exposure_valid_label:
        exposure_fail_msg = (
            f"exposure label {additions.exposure_label!r} is not acceptable; "
            f"expected one of {sorted(ACCEPTABLE_EXPOSURE_LABELS)}"
        )
    else:
        exposure_fail_msg = (
            "exposure label 'held-out' requires non-empty non-whitespace exposure_evidence"
        )
    exposure_pass_msg = (
        "exposure label is 'held-out' with evidence"
        if additions.exposure_label == "held-out"
        else f"exposure label is {additions.exposure_label!r}"
    )

    return [
        _bool_chk(
            "addition.partition_exact",
            additions.partition_exact,
            "partition matches donor exactly",
            "partition is not exact",
        ),
        _bool_chk(
            "addition.unaccounted",
            additions.unaccounted_count == 0,
            "unaccounted parameter set is empty",
            f"certificate has {additions.unaccounted_count} unaccounted parameters",
        ),
        _bool_chk(
            "addition.exact_errors",
            additions.has_exact_errors,
            "exact compression errors recorded",
            "exact compression errors missing",
        ),
        _bool_chk(
            "addition.selection_record",
            additions.has_selection_record,
            "selection record present",
            "selection record missing",
        ),
        _bool_chk(
            "addition.oracle_arm",
            additions.has_oracle_arm,
            "oracle arm present in selection record",
            "oracle arm missing from selection record",
        ),
        _bool_chk(
            "addition.random_arm",
            additions.has_random_arm,
            "matched random arm present in selection record",
            "matched random arm missing from selection record",
        ),
        _bool_chk(
            "addition.reach_report",
            additions.has_reach_report,
            "reach report present",
            "reach report missing",
        ),
        _bool_chk(
            "addition.training_free_verdict",
            additions.training_free_verdict == REQUIRED_TRAINING_FREE_VERDICT,
            f"training-free verdict is {REQUIRED_TRAINING_FREE_VERDICT!r}",
            (
                f"training-free verdict is {additions.training_free_verdict!r}, "
                f"expected {REQUIRED_TRAINING_FREE_VERDICT!r}"
            ),
        ),
        _bool_chk(
            "addition.exposure_label",
            exposure_ok,
            exposure_pass_msg,
            exposure_fail_msg,
        ),
        _bool_chk(
            "addition.pareto_or_replica_recorded",
            additions.pareto_or_replica_recorded,
            "Pareto config or replica fallback recorded",
            "neither Pareto config nor replica fallback was recorded",
        ),
    ]


def evaluate(
    results: BenchmarkResults,
    baseline: BaselineRecord,
    *,
    min_mad_margin: float = DEFAULT_MIN_MAD_MARGIN,
    min_repeats: int = DEFAULT_MIN_REPEATS,
) -> GateReport:
    """Evaluate ``results`` against ``baseline`` and return a :class:`GateReport`."""
    if not isinstance(results, BenchmarkResults):
        raise GateError(
            f"results must be BenchmarkResults, got {type(results).__name__}",
            path="results",
        )
    if not isinstance(baseline, BaselineRecord):
        raise GateError(
            f"baseline must be BaselineRecord, got {type(baseline).__name__}",
            path="baseline",
        )
    min_mad_margin = _coerce_pos_float(min_mad_margin, "min_mad_margin")
    min_repeats = _coerce_nonneg_int(min_repeats, "min_repeats")
    if min_repeats < 3:
        raise GateError(
            f"min_repeats must be >= 3 so MAD is meaningful, got {min_repeats}",
            path="min_repeats",
        )

    # (f) Composite-comparison refusal: all arms MUST share the exact same workload digest.
    arms: list[ArmMeasurement] = [
        results.donor_fp32,
        results.arah_replica,
        results.arah_candidate,
    ]
    if results.comparator_remeasured is not None:
        arms.append(results.comparator_remeasured)
    if results.arah_random is not None:
        arms.append(results.arah_random)

    expected_digest = results.donor_fp32.workload_digest
    mismatched = [
        f"{arm.arm_name}={arm.workload_digest!r}"
        for arm in arms
        if arm.workload_digest != expected_digest
    ]
    if (
        baseline.remeasured_absolutes is not None
        and baseline.remeasured_absolutes.workload_digest != expected_digest
    ):
        mismatched.append(
            f"baseline.remeasured_absolutes={baseline.remeasured_absolutes.workload_digest!r}"
        )
    if mismatched:
        raise CompositeComparisonError(
            f"refusing composite comparison: arms do not share workload_digest "
            f"{expected_digest!r} ({', '.join(mismatched)})",
            hint="re-measure all arms on the exact same workload digest",
        )

    # Require sufficient repeats on every arm metric for median/MAD noise estimates.
    for arm in arms:
        for metric_name in ("disk_mb", "weight_vram_mb", "peak_vram_mb", "load_s", "fidelity"):
            vals = getattr(arm, metric_name)
            if len(vals) < min_repeats:
                raise GateError(
                    f"arm {arm.arm_name!r}.{metric_name} has {len(vals)} repeats; "
                    f"need at least {min_repeats}",
                    code="bench.insufficient_repeats",
                    path=f"{arm.arm_name}.{metric_name}",
                )

    if results.comparator_remeasured is not None and baseline.remeasured_absolutes is not None:
        raise GateError(
            "both results.comparator_remeasured and baseline.remeasured_absolutes were supplied; "
            "provide only one source of re-measured comparator absolutes",
            code="bench.gate.ambiguous_comparator",
        )

    checks: list[CheckResult] = []
    donor = results.donor_fp32
    cand = results.arah_candidate
    replica = results.arah_replica

    # (a) Reductions vs donor_fp32 >= baseline recorded values.
    checks.append(
        _eval_reduction_pct(
            name="reduction.disk_pct",
            donor_vals=donor.disk_mb,
            arah_vals=cand.disk_mb,
            recorded_pct=baseline.disk_reduction_pct,
            min_mad_margin=min_mad_margin,
        )
    )
    checks.append(
        _eval_reduction_pct(
            name="reduction.weight_vram_pct",
            donor_vals=donor.weight_vram_mb,
            arah_vals=cand.weight_vram_mb,
            recorded_pct=baseline.weight_vram_reduction_pct,
            min_mad_margin=min_mad_margin,
        )
    )
    checks.append(
        _eval_reduction_pct(
            name="reduction.peak_vram_pct",
            donor_vals=donor.peak_vram_mb,
            arah_vals=cand.peak_vram_mb,
            recorded_pct=baseline.peak_vram_reduction_pct,
            min_mad_margin=min_mad_margin,
        )
    )
    checks.append(
        _eval_speedup(
            name="reduction.cold_load_speedup",
            donor_vals=donor.load_s,
            arah_vals=cand.load_s,
            recorded_speedup=baseline.cold_load_speedup,
            min_mad_margin=min_mad_margin,
        )
    )

    # (b) Optional re-measured comparator absolutes: arah <= comparator.
    comparator_status: ComparatorStatus = "not-remeasured"
    if results.comparator_remeasured is not None:
        comparator_status = "remeasured"
        comp = results.comparator_remeasured
        for metric_name in ("disk_mb", "weight_vram_mb", "peak_vram_mb", "load_s"):
            med_c, mad_c = _median_and_mad_exact(getattr(comp, metric_name))
            med_a, mad_a = _median_and_mad_exact(getattr(cand, metric_name))
            margin_f = med_c - med_a
            checks.append(
                _check_positive_margin(
                    name=f"remeasured.{metric_name}",
                    margin_f=margin_f,
                    noise_t1=mad_a,
                    noise_t2=mad_c,
                    min_mad_margin=min_mad_margin,
                    detail_prefix=(
                        f"arah={_fmt_fraction(med_a, '.4f')} "
                        f"vs comparator={_fmt_fraction(med_c, '.4f')}"
                    ),
                )
            )
    elif baseline.remeasured_absolutes is not None:
        comparator_status = "remeasured"
        abs_comp = baseline.remeasured_absolutes
        for metric_name in ("disk_mb", "weight_vram_mb", "peak_vram_mb", "load_s"):
            med_c = Fraction(getattr(abs_comp, metric_name))
            med_a, mad_a = _median_and_mad_exact(getattr(cand, metric_name))
            margin_f = med_c - med_a
            checks.append(
                _check_positive_margin(
                    name=f"remeasured.{metric_name}",
                    margin_f=margin_f,
                    noise_t1=mad_a,
                    noise_t2=Fraction(0),
                    min_mad_margin=min_mad_margin,
                    detail_prefix=(
                        f"arah={_fmt_fraction(med_a, '.4f')} "
                        f"vs comparator={_fmt_fraction(med_c, '.4f')}"
                    ),
                )
            )

    # (c) Fidelity is no worse than replica arm, within the noise band.
    med_af, mad_af = _median_and_mad_exact(cand.fidelity)
    med_rf, mad_rf = _median_and_mad_exact(replica.fidelity)
    fid_margin_f = (med_af - med_rf) if results.fidelity_higher_is_better else (med_rf - med_af)
    checks.append(
        _check_non_inferiority(
            name="fidelity.vs_replica",
            margin_f=fid_margin_f,
            noise_t1=mad_af,
            noise_t2=mad_rf,
            min_mad_margin=min_mad_margin,
            detail_prefix=(
                f"arah={_fmt_fraction(med_af, '.6g')} vs replica={_fmt_fraction(med_rf, '.6g')} "
                f"({'higher' if results.fidelity_higher_is_better else 'lower'}-is-better)"
            ),
        )
    )

    # (d) Mandatory arah additions.
    checks.extend(_eval_additions(results.additions))

    # Overall verdict: fail > inconclusive > strictly-better.
    statuses = {c.status for c in checks}
    if "fail" in statuses:
        overall: OverallVerdict = "fail"
    elif "inconclusive" in statuses:
        overall = "inconclusive"
    else:
        overall = "strictly-better"

    return GateReport(
        overall=overall,
        checks=tuple(checks),
        workload_digest=expected_digest,
        comparator_status=comparator_status,
        min_mad_margin=min_mad_margin,
        min_repeats=min_repeats,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """CLI entry point: evaluate canonical JSON results against a local baseline record."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    parser = argparse.ArgumentParser(
        prog="gate.py",
        description="Evaluate INH 7a benchmark results against baseline.local.json.",
    )
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help="Path to canonical JSON BenchmarkResults file.",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
        help="Path to canonical JSON BaselineRecord file (e.g. baseline.local.json).",
    )
    parser.add_argument(
        "--min-mad-margin",
        type=float,
        default=DEFAULT_MIN_MAD_MARGIN,
        help="Minimum margin in MAD units to pass noisy checks (default: 2.0).",
    )
    parser.add_argument(
        "--min-repeats",
        type=int,
        default=DEFAULT_MIN_REPEATS,
        help="Minimum repeats required per arm metric (default: 5).",
    )
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 3

    try:
        results = BenchmarkResults.from_canonical_json(
            args.results.read_text(encoding="utf-8").strip()
        )
        baseline = BaselineRecord.from_canonical_json(
            args.baseline.read_text(encoding="utf-8").strip()
        )
        report = evaluate(
            results,
            baseline,
            min_mad_margin=args.min_mad_margin,
            min_repeats=args.min_repeats,
        )
    except (OSError, UnicodeDecodeError, GateError) as exc:
        stderr.write(f"error: {exc}\n")
        return 3

    stdout.write(report.to_canonical_json() + "\n")
    if report.overall == "strictly-better":
        return 0
    if report.overall == "fail":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
