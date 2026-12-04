"""Benchmark freezes, protected metric registries, pipeline role isolation, stochastic
seed records, and multi-factor arm comparison guards.

Reuses :mod:`arah._canonical` (:func:`~arah._canonical.canonical_dumps`,
:func:`~arah._canonical.canonical_digest`) and :mod:`arah.errors`
(:class:`~arah.errors.ComparisonError`) with zero eager ``arah.store`` or ``fcntl`` imports
(off-POSIX safe).
"""

from __future__ import annotations

import inspect
import itertools
import math
import re
import statistics
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CanonicalFormError, CanonicalTypeError, ComparisonError

__all__ = [
    "PROTECTED_METRIC_NAMES",
    "ArmRecord",
    "BenchmarkFreeze",
    "BradleyTerryResult",
    "CRNVarianceAudit",
    "CalibrationPostProcessor",
    "ComparisonResult",
    "PayoffMatrixComparison",
    "PipelineRoles",
    "ProtectedMetricRegistry",
    "SeedRecord",
    "ZeroSumNashResult",
    "audit_crn_variance_reduction",
    "compare_arms",
    "compare_payoff_matrix",
    "fit_bradley_terry",
    "solve_zero_sum_nash_equilibrium",
]

PROTECTED_METRIC_NAMES: tuple[str, ...] = (
    "accuracy",
    "auprc",
    "auroc",
    "brier",
    "ece",
    "exact_match",
    "f1",
    "mae",
    "mse",
    "perplexity",
    "r2",
)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FREEZE_VERSION = "arah-benchmark-freeze-v1"
_BUILTIN_METRIC_VERSION = "arah-protected-metric-v1"
_CUSTOM_METRIC_VERSION = "arah-metric-impl-v1"
_MAX_FACTORIAL_SUGGESTIONS = 64
_ABSENT = object()


# --------------------------------------------------------------------------- Validation helpers


_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canonical_zero(math.fsum(xs) / len(xs))


def _check_nonempty_str(
    value: object,
    name: str,
    *,
    code: str = "eval.compare_invalid",
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ComparisonError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ComparisonError(
            f"{name} contains invalid UTF-8 surrogate code points",
            code=code,
        ) from exc
    return value


def _normalize_metric_key(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        stripped.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return stripped.casefold()


def _normalize_metric_name(
    value: object,
    name: str = "metric name",
    *,
    code: str = "eval.compare_metric",
) -> str:
    return _check_nonempty_str(value, name, code=code).strip().casefold()


def _check_hex64(
    value: object,
    name: str,
    *,
    code: str = "eval.compare_invalid",
) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ComparisonError(
            f"{name} must be a 64-character lowercase sha256 hex digest, got {value!r}",
            code=code,
        )
    return value


def _check_iso_date(
    value: object,
    name: str,
    *,
    code: str = "eval.compare_invalid",
) -> str:
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return value
    raise ComparisonError(
        f"{name} must be a valid ISO date string YYYY-MM-DD, got {value!r}",
        code=code,
    )


def _check_finite_float(
    value: object,
    name: str,
    *,
    code: str = "eval.compare_invalid",
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ComparisonError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise ComparisonError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise ComparisonError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _check_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    code: str = "eval.compare_invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ComparisonError(f"{name} must be an int, got {type(value).__name__}", code=code)
    n = int(value)
    if min_value is not None and n < min_value:
        raise ComparisonError(f"{name} must be >= {min_value}, got {n}", code=code)
    try:
        str(n)
    except ValueError as exc:
        raise ComparisonError(f"{name} exceeds integer digit limit", code=code) from exc
    return n


def _check_hex_tuple(
    values: object,
    name: str,
    *,
    unique: bool = False,
    code: str = "eval.compare_invalid",
) -> tuple[str, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ComparisonError(
            f"{name} must be a non-empty sequence of sha256 hex digests, "
            f"got {type(values).__name__}",
            code=code,
        )
    if not values:
        raise ComparisonError(f"{name} must be non-empty", code=code)
    out = tuple(_check_hex64(v, f"{name}[{i}]", code=code) for i, v in enumerate(values))
    if unique and len(set(out)) != len(out):
        raise ComparisonError(f"{name} must not contain duplicate digests", code=code)
    return out


def _freeze_json_value(
    value: object,
    name: str,
    *,
    code: str = "eval.compare_invalid",
    _seen: frozenset[int] = frozenset(),
) -> Any:
    """Validate and deep-freeze a canonical-JSON-compatible value
    (rejecting NaN/Inf/complex/cycles)."""
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        n = int(value)
        try:
            str(n)
        except ValueError as exc:
            raise ComparisonError(f"{name} exceeds integer digit limit", code=code) from exc
        return n
    if isinstance(value, float | np.floating):
        f = float(value)
        if not math.isfinite(f):
            raise ComparisonError(f"{name} must be finite, got {value!r}", code=code)
        return _canonical_zero(f)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ComparisonError(
                f"{name} contains invalid UTF-8 surrogate code points", code=code
            ) from exc
        return value
    if isinstance(value, tuple | list):
        if id(value) in _seen:
            raise ComparisonError(f"{name} contains a cyclic reference", code=code)
        nxt = _seen | {id(value)}
        try:
            return tuple(
                _freeze_json_value(v, f"{name}[{i}]", code=code, _seen=nxt)
                for i, v in enumerate(value)
            )
        except RecursionError as exc:
            raise ComparisonError(f"{name} nesting is too deep", code=code) from exc
    if isinstance(value, Mapping):
        if id(value) in _seen:
            raise ComparisonError(f"{name} contains a cyclic reference", code=code)
        nxt = _seen | {id(value)}
        frozen: dict[str, Any] = {}
        try:
            validated_keys = [_check_nonempty_str(k, f"{name} key", code=code) for k in value]
            for key in sorted(validated_keys):
                if key == "$f":
                    raise ComparisonError(
                        f"{name} key '$f' is reserved for canonical float encoding",
                        code=code,
                    )
                frozen[key] = _freeze_json_value(
                    value[key], f"{name}[{key!r}]", code=code, _seen=nxt
                )
        except RecursionError as exc:
            raise ComparisonError(f"{name} nesting is too deep", code=code) from exc
        return MappingProxyType(frozen)
    raise ComparisonError(
        f"{name} has non-canonical type {type(value).__name__}",
        code=code,
    )


def _unfreeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unfreeze_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json(v) for v in value]
    return value


def _canonical_json_str(value: Any, name: str, *, code: str = "eval.compare_invalid") -> str:
    try:
        return canonical_dumps(_unfreeze_json(value))
    except (CanonicalFormError, CanonicalTypeError) as exc:
        raise ComparisonError(f"{name} cannot be canonically encoded: {exc}", code=code) from exc


# ------------------------------------------------------------------ Section 1: Freeze & Metadata


@dataclass(frozen=True)
class BenchmarkFreeze:
    """Content-addressed, immutable benchmark freeze specification."""

    name: str
    case_digests: tuple[str, ...]
    input_digests: tuple[str, ...]
    allowed_budgets: Mapping[str, Any]
    freeze_date: str
    n_eff: float
    reuse_label: str
    digest: str = ""

    def __post_init__(self) -> None:
        name = _check_nonempty_str(self.name, "BenchmarkFreeze.name")
        cases = _check_hex_tuple(self.case_digests, "BenchmarkFreeze.case_digests", unique=True)
        inputs = _check_hex_tuple(self.input_digests, "BenchmarkFreeze.input_digests")
        if not isinstance(self.allowed_budgets, Mapping):
            raise ComparisonError(
                f"BenchmarkFreeze.allowed_budgets must be a mapping, got "
                f"{type(self.allowed_budgets).__name__}",
                code="eval.compare_invalid",
            )
        frozen_budgets = _freeze_json_value(self.allowed_budgets, "BenchmarkFreeze.allowed_budgets")
        fdate = _check_iso_date(self.freeze_date, "BenchmarkFreeze.freeze_date")
        neff = _check_finite_float(self.n_eff, "BenchmarkFreeze.n_eff")
        if neff <= 0.0:
            raise ComparisonError(
                f"BenchmarkFreeze.n_eff must be > 0, got {neff!r}",
                code="eval.compare_invalid",
            )
        rlabel = _check_nonempty_str(self.reuse_label, "BenchmarkFreeze.reuse_label")

        payload = {
            "allowed_budgets": _unfreeze_json(frozen_budgets),
            "case_digests": list(cases),
            "freeze_date": fdate,
            "input_digests": list(inputs),
            "n_eff": neff,
            "name": name,
            "reuse_label": rlabel,
            "version": _FREEZE_VERSION,
        }
        computed = canonical_digest(payload)

        if self.digest == "":
            final_digest = computed
        else:
            supplied = _check_hex64(self.digest, "BenchmarkFreeze.digest")
            if supplied != computed:
                raise ComparisonError(
                    f"BenchmarkFreeze.digest {supplied} does not match canonical content digest "
                    f"{computed}",
                    code="eval.compare_invalid",
                )
            final_digest = supplied

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "case_digests", cases)
        object.__setattr__(self, "input_digests", inputs)
        object.__setattr__(self, "allowed_budgets", frozen_budgets)
        object.__setattr__(self, "freeze_date", fdate)
        object.__setattr__(self, "n_eff", neff)
        object.__setattr__(self, "reuse_label", rlabel)
        object.__setattr__(self, "digest", final_digest)

    def to_json(self) -> dict[str, Any]:
        return {
            "allowed_budgets": _unfreeze_json(self.allowed_budgets),
            "case_digests": list(self.case_digests),
            "digest": self.digest,
            "freeze_date": self.freeze_date,
            "input_digests": list(self.input_digests),
            "n_eff": self.n_eff,
            "name": self.name,
            "reuse_label": self.reuse_label,
        }


@dataclass(frozen=True)
class CalibrationPostProcessor:
    """Explicitly labeled empirical post-processing calibration transform."""

    name: str
    method: str
    dataset_digest: str
    parameters_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "name", _check_nonempty_str(self.name, "CalibrationPostProcessor.name")
        )
        object.__setattr__(
            self, "method", _check_nonempty_str(self.method, "CalibrationPostProcessor.method")
        )
        object.__setattr__(
            self,
            "dataset_digest",
            _check_hex64(self.dataset_digest, "CalibrationPostProcessor.dataset_digest"),
        )
        object.__setattr__(
            self,
            "parameters_digest",
            _check_hex64(self.parameters_digest, "CalibrationPostProcessor.parameters_digest"),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "dataset_digest": self.dataset_digest,
            "method": self.method,
            "name": self.name,
            "parameters_digest": self.parameters_digest,
        }


# ----------------------------------------------------------- Section 2: Protected Metric Registry


def _fingerprint_callable(fn: Callable[..., Any]) -> str:
    module = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", None)
    code = getattr(fn, "__code__", None)
    try:
        source: str | None = inspect.getsource(fn)
    except (OSError, TypeError):
        source = None
    bytecode_hex: str | None = None
    co_names: list[str] = []
    if isinstance(code, types.CodeType):
        bytecode_hex = code.co_code.hex()
        co_names = list(code.co_names)
    return canonical_digest(
        [
            _CUSTOM_METRIC_VERSION,
            str(module),
            str(qual),
            source,
            bytecode_hex,
            co_names,
        ]
    )


class ProtectedMetricRegistry:
    """Registry that binds established metric names to canonical implementation digests
    and refuses overwriting protected names or comparing mismatched implementations."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, bool]] = {
            name: (canonical_digest([_BUILTIN_METRIC_VERSION, name]), True)
            for name in PROTECTED_METRIC_NAMES
        }

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._entries)

    def is_registered(self, name: str) -> bool:
        key = _normalize_metric_key(name)
        return key is not None and key in self._entries

    def is_protected(self, name: str) -> bool:
        key = _normalize_metric_key(name)
        return key is not None and key in self._entries and self._entries[key][1]

    def digest_for(self, name: str) -> str:
        """Return the registered canonical implementation digest for ``name``."""
        key = _normalize_metric_name(name, "metric name", code="eval.compare_metric")
        entry = self._entries.get(key)
        if entry is None:
            raise ComparisonError(
                f"metric {key!r} is not registered in ProtectedMetricRegistry",
                code="eval.compare_metric",
            )
        return entry[0]

    def register(
        self,
        name: str,
        fn: Callable[..., Any] | str,
        *,
        protected: bool = False,
    ) -> str:
        """Register ``name`` with ``fn`` (callable or sha256 hex digest). Refuses overwriting
        any protected metric name with ``ComparisonError(code='eval.protected_metric')``."""
        key = _normalize_metric_name(name, "metric name", code="eval.compare_invalid")
        if not isinstance(protected, bool):
            raise ComparisonError(
                f"protected must be a bool, got {type(protected).__name__}",
                code="eval.compare_invalid",
            )
        existing = self._entries.get(key)
        if existing is not None and existing[1]:
            raise ComparisonError(
                f"cannot overwrite protected metric {key!r}",
                code="eval.protected_metric",
                hint="register under a distinct custom metric name instead of shadowing an "
                "established metric",
            )
        if isinstance(fn, str):
            impl_digest = _check_hex64(fn, f"metric {key!r} implementation digest")
        elif callable(fn):
            impl_digest = _fingerprint_callable(fn)
        else:
            raise ComparisonError(
                f"metric implementation for {key!r} must be callable or a sha256 hex digest, "
                f"got {type(fn).__name__}",
                code="eval.compare_invalid",
            )
        self._entries[key] = (impl_digest, protected)
        return impl_digest

    def resolve_digest(self, name: str, impl_digest: str) -> str:
        """Verify that an arm claiming ``name`` used the registered implementation digest."""
        key = _normalize_metric_name(name, "metric name", code="eval.compare_metric")
        digest = _check_hex64(impl_digest, "metric_impl_digest", code="eval.compare_metric")
        entry = self._entries.get(key)
        if entry is None:
            return digest
        expected, is_prot = entry
        if digest != expected:
            code = "eval.protected_metric" if is_prot else "eval.compare_metric"
            kind = "protected metric" if is_prot else "registered metric"
            raise ComparisonError(
                f"{kind} {key!r} requires implementation digest {expected}, got {digest}",
                code=code,
                hint="use the canonical registered implementation or rename your custom metric",
            )
        return digest


# ----------------------------------------------------------- Section 3: Roles, Seeds & Arms


@dataclass(frozen=True)
class PipelineRoles:
    """Component/model digests per pipeline role, flagging self-judging configurations."""

    generator: str
    reranker: str | None = None
    judge: str | None = None
    reporter: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "generator",
            _check_nonempty_str(self.generator, "PipelineRoles.generator").strip(),
        )
        for field_name in ("reranker", "judge", "reporter"):
            val = getattr(self, field_name)
            if val is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _check_nonempty_str(val, f"PipelineRoles.{field_name}").strip(),
                )

    @property
    def self_judging(self) -> bool:
        """True whenever ``generator`` also acts as ``reranker`` or ``judge``."""
        return self.generator in {self.reranker, self.judge}

    def check_isolation(self, *, allow_self_judging: bool = False) -> None:
        """Refuse self-judging pipelines unless explicitly overridden."""
        if not isinstance(allow_self_judging, bool):
            raise ComparisonError(
                f"allow_self_judging must be a bool, got {type(allow_self_judging).__name__}",
                code="eval.compare_invalid",
            )
        if self.self_judging and not allow_self_judging:
            shared = [
                role
                for role, val in (("reranker", self.reranker), ("judge", self.judge))
                if val == self.generator
            ]
            raise ComparisonError(
                f"self-judging pipeline detected: generator shares digest {self.generator!r} "
                f"with {', '.join(shared)}",
                code="eval.self_judging",
                hint="use an independent reranker/judge with a distinct model digest",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "generator": self.generator,
            "judge": self.judge,
            "reporter": self.reporter,
            "reranker": self.reranker,
            "self_judging": self.self_judging,
        }


@dataclass(frozen=True)
class SeedRecord:
    """Stochastic discipline record binding seed provenance, per-stage seeds, and environment."""

    seed_source: str
    stage_seeds: Mapping[str, int]
    env_digest: str
    ensemble_ess: float | None = None

    def __post_init__(self) -> None:
        source = _check_nonempty_str(self.seed_source, "SeedRecord.seed_source")
        if not isinstance(self.stage_seeds, Mapping) or not self.stage_seeds:
            raise ComparisonError(
                "SeedRecord.stage_seeds must be a non-empty mapping of stage -> int",
                code="eval.compare_invalid",
            )
        validated_stages = [
            _check_nonempty_str(k, "SeedRecord.stage_seeds key") for k in self.stage_seeds
        ]
        clean_seeds: dict[str, int] = {}
        for stage in sorted(validated_stages):
            clean_seeds[stage] = _check_int(
                self.stage_seeds[stage], f"SeedRecord.stage_seeds[{stage!r}]"
            )
        env = _check_hex64(self.env_digest, "SeedRecord.env_digest")
        ess: float | None = None
        if self.ensemble_ess is not None:
            ess = _check_finite_float(self.ensemble_ess, "SeedRecord.ensemble_ess")
            if ess <= 0.0:
                raise ComparisonError(
                    f"SeedRecord.ensemble_ess must be > 0, got {ess!r}",
                    code="eval.compare_invalid",
                )
        object.__setattr__(self, "seed_source", source)
        object.__setattr__(self, "stage_seeds", MappingProxyType(clean_seeds))
        object.__setattr__(self, "env_digest", env)
        object.__setattr__(self, "ensemble_ess", ess)

    def to_json(self) -> dict[str, Any]:
        return {
            "ensemble_ess": self.ensemble_ess,
            "env_digest": self.env_digest,
            "seed_source": self.seed_source,
            "stage_seeds": dict(self.stage_seeds),
        }


@dataclass(frozen=True)
class ArmRecord:
    """Auditable record of one evaluated comparison arm."""

    arm_id: str
    case_digests: tuple[str, ...]
    input_digest: str
    source_digest: str
    info_budget: Any
    compute_budget: Any
    metric_name: str
    metric_impl_digest: str
    provenance: Literal["measured", "cached"]
    cache_key: str | None
    scores: tuple[float, ...]
    factors: Mapping[str, Any] = MappingProxyType({})
    pipeline_roles: PipelineRoles | None = None
    seed_record: SeedRecord | None = None
    calibration: CalibrationPostProcessor | None = None

    def __post_init__(self) -> None:
        aid = _check_nonempty_str(self.arm_id, "ArmRecord.arm_id")
        cases = _check_hex_tuple(
            self.case_digests, "ArmRecord.case_digests", unique=True, code="eval.compare_cases"
        )
        inp = _check_hex64(self.input_digest, "ArmRecord.input_digest")
        src = _check_hex64(self.source_digest, "ArmRecord.source_digest")
        info_b = _freeze_json_value(
            self.info_budget, "ArmRecord.info_budget", code="eval.compare_budget"
        )
        comp_b = _freeze_json_value(
            self.compute_budget, "ArmRecord.compute_budget", code="eval.compare_budget"
        )
        mname = _check_nonempty_str(
            self.metric_name, "ArmRecord.metric_name", code="eval.compare_metric"
        )
        mdigest = _check_hex64(
            self.metric_impl_digest, "ArmRecord.metric_impl_digest", code="eval.compare_metric"
        )

        if self.provenance not in ("measured", "cached"):
            raise ComparisonError(
                f"ArmRecord.provenance must be 'measured' or 'cached', got {self.provenance!r}",
                code="eval.compare_cached",
            )
        if self.provenance == "cached":
            if not isinstance(self.cache_key, str) or not self.cache_key.strip():
                raise ComparisonError(
                    f"ArmRecord {aid!r} with provenance='cached' requires a non-empty cache_key",
                    code="eval.compare_cached",
                )
            ckey: str | None = _check_nonempty_str(
                self.cache_key, "ArmRecord.cache_key", code="eval.compare_cached"
            )
        else:
            if self.cache_key is not None:
                raise ComparisonError(
                    f"ArmRecord {aid!r} with provenance='measured' must have cache_key=None",
                    code="eval.compare_cached",
                )
            ckey = None

        if isinstance(self.scores, str | bytes) or not isinstance(
            self.scores, Sequence | np.ndarray
        ):
            raise ComparisonError(
                f"ArmRecord.scores must be a 1-D sequence of finite floats, got "
                f"{type(self.scores).__name__}",
                code="eval.compare_invalid",
            )
        if isinstance(self.scores, np.ndarray) and self.scores.ndim != 1:
            raise ComparisonError(
                f"ArmRecord.scores must be 1-D, got shape {self.scores.shape}",
                code="eval.compare_invalid",
            )
        checked_scores = tuple(
            _check_finite_float(s, f"ArmRecord.scores[{i}]") for i, s in enumerate(self.scores)
        )
        if len(checked_scores) != len(cases):
            raise ComparisonError(
                f"ArmRecord {aid!r} scores length ({len(checked_scores)}) must equal "
                f"case_digests length ({len(cases)})",
                code="eval.compare_cases",
            )

        if not isinstance(self.factors, Mapping):
            raise ComparisonError(
                f"ArmRecord.factors must be a mapping, got {type(self.factors).__name__}",
                code="eval.compare_invalid",
            )
        frozen_factors = _freeze_json_value(self.factors, "ArmRecord.factors")

        if self.pipeline_roles is not None and not isinstance(self.pipeline_roles, PipelineRoles):
            raise ComparisonError(
                f"ArmRecord.pipeline_roles must be a PipelineRoles or None, got "
                f"{type(self.pipeline_roles).__name__}",
                code="eval.compare_invalid",
            )
        if self.seed_record is not None and not isinstance(self.seed_record, SeedRecord):
            raise ComparisonError(
                f"ArmRecord.seed_record must be a SeedRecord or None, got "
                f"{type(self.seed_record).__name__}",
                code="eval.compare_invalid",
            )
        if self.calibration is not None and not isinstance(
            self.calibration, CalibrationPostProcessor
        ):
            raise ComparisonError(
                f"ArmRecord.calibration must be a CalibrationPostProcessor or None, got "
                f"{type(self.calibration).__name__}",
                code="eval.compare_invalid",
            )

        object.__setattr__(self, "arm_id", aid)
        object.__setattr__(self, "case_digests", cases)
        object.__setattr__(self, "input_digest", inp)
        object.__setattr__(self, "source_digest", src)
        object.__setattr__(self, "info_budget", info_b)
        object.__setattr__(self, "compute_budget", comp_b)
        object.__setattr__(self, "metric_name", mname)
        object.__setattr__(self, "metric_impl_digest", mdigest)
        object.__setattr__(self, "cache_key", ckey)
        object.__setattr__(self, "scores", checked_scores)
        object.__setattr__(self, "factors", frozen_factors)

    def to_json(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "cache_key": self.cache_key,
            "calibration": None if self.calibration is None else self.calibration.to_json(),
            "case_digests": list(self.case_digests),
            "compute_budget": _unfreeze_json(self.compute_budget),
            "factors": _unfreeze_json(self.factors),
            "info_budget": _unfreeze_json(self.info_budget),
            "input_digest": self.input_digest,
            "metric_impl_digest": self.metric_impl_digest,
            "metric_name": self.metric_name,
            "pipeline_roles": None
            if self.pipeline_roles is None
            else self.pipeline_roles.to_json(),
            "provenance": self.provenance,
            "scores": list(self.scores),
            "seed_record": None if self.seed_record is None else self.seed_record.to_json(),
            "source_digest": self.source_digest,
        }


# ----------------------------------------------------------- Section 4: Multi-Factor Comparison


@dataclass(frozen=True)
class ComparisonResult:
    """Audited multi-arm comparison result with multi-factor confounding diagnostics and
    concrete ablation arm designs."""

    arm_ids: tuple[str, ...]
    metric_name: str
    metric_impl_digest: str
    n_cases: int
    arm_means: Mapping[str, float]
    deltas_vs_first: Mapping[str, float]
    best_arm_id: str
    provenances: Mapping[str, Literal["measured", "cached"]]
    varying_factors: tuple[str, ...]
    constant_factors: tuple[str, ...]
    single_factor_attributable: bool
    credit_factor: str | None
    suggested_ablation_arms: tuple[Mapping[str, Any], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "arm_ids": list(self.arm_ids),
            "arm_means": dict(self.arm_means),
            "best_arm_id": self.best_arm_id,
            "constant_factors": list(self.constant_factors),
            "credit_factor": self.credit_factor,
            "deltas_vs_first": dict(self.deltas_vs_first),
            "metric_impl_digest": self.metric_impl_digest,
            "metric_name": self.metric_name,
            "n_cases": self.n_cases,
            "provenances": dict(self.provenances),
            "single_factor_attributable": self.single_factor_attributable,
            "suggested_ablation_arms": [_unfreeze_json(s) for s in self.suggested_ablation_arms],
            "varying_factors": list(self.varying_factors),
        }


def _factor_key_signature(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    rep: dict[str, Any] = {}
    for k in keys:
        if k in mapping:
            rep[k] = ["present", _unfreeze_json(mapping[k])]
        else:
            rep[k] = ["absent"]
    return canonical_dumps(rep)


def _build_suggested_ablations(
    arms: Sequence[ArmRecord],
    all_keys: tuple[str, ...],
    varying: tuple[str, ...],
) -> tuple[Mapping[str, Any], ...]:
    """Generate concrete one-factor-at-a-time (OFAT) and factorial-grid ablation arms
    needed to isolate every confounded varying factor."""
    existing_sigs = {_factor_key_signature(arm.factors, all_keys) for arm in arms}
    base_factors = dict(arms[0].factors)

    # Distinct observed values per varying factor in deterministic order of first appearance
    levels: dict[str, list[Any]] = {}
    for f in varying:
        seen_enc: set[str] = set()
        vals: list[Any] = []
        for arm in arms:
            val = arm.factors.get(f, _ABSENT)
            enc = "ABSENT" if val is _ABSENT else _canonical_json_str(val, f"factors[{f!r}]")
            if enc not in seen_enc:
                seen_enc.add(enc)
                vals.append(val)
        levels[f] = vals

    suggestions: list[Mapping[str, Any]] = []
    seen_suggestions: set[str] = set(existing_sigs)

    def _make_factors_dict(overrides: Mapping[str, Any]) -> dict[str, Any]:
        cand = {k: base_factors[k] for k in all_keys if k in base_factors}
        for k, v in overrides.items():
            if v is _ABSENT:
                cand.pop(k, None)
            else:
                cand[k] = v
        return cand

    # 1. One-factor-at-a-time (OFAT) arms relative to arms[0]
    for f in varying:
        base_val = base_factors.get(f, _ABSENT)
        for v in levels[f]:
            if v is base_val or (
                v is not _ABSENT
                and base_val is not _ABSENT
                and _canonical_json_str(v, f) == _canonical_json_str(base_val, f)
            ):
                continue
            cand = _make_factors_dict({f: v})
            sig = _factor_key_signature(cand, all_keys)
            if sig not in seen_suggestions:
                seen_suggestions.add(sig)
                suggestions.append(
                    MappingProxyType(
                        {
                            "design": "ofat",
                            "factors": MappingProxyType(cand),
                            "isolates": (f,),
                        }
                    )
                )

    # 2. Remaining factorial grid cells (capped to keep output bounded)
    if len(suggestions) < _MAX_FACTORIAL_SUGGESTIONS:
        for combo in itertools.product(*(levels[f] for f in varying)):
            if len(suggestions) >= _MAX_FACTORIAL_SUGGESTIONS:
                break
            overrides = dict(zip(varying, combo, strict=True))
            cand = _make_factors_dict(overrides)
            sig = _factor_key_signature(cand, all_keys)
            if sig not in seen_suggestions:
                seen_suggestions.add(sig)
                changed = tuple(
                    f
                    for f, v in overrides.items()
                    if not (
                        (v is _ABSENT and f not in base_factors)
                        or (
                            v is not _ABSENT
                            and f in base_factors
                            and _canonical_json_str(v, f) == _canonical_json_str(base_factors[f], f)
                        )
                    )
                )
                suggestions.append(
                    MappingProxyType(
                        {
                            "design": "factorial",
                            "factors": MappingProxyType(cand),
                            "isolates": changed,
                        }
                    )
                )

    return tuple(suggestions)


def compare_arms(
    arms: Sequence[ArmRecord],
    *,
    factors: Sequence[str] | None = None,
    credit_factor: str | None = None,
    require_matched_info_budget: bool = True,
    allow_mixed_cached: bool = False,
    allow_self_judging: bool = False,
    registry: ProtectedMetricRegistry | None = None,
    freeze: BenchmarkFreeze | None = None,
) -> ComparisonResult:
    """Validate and compare two or more :class:`ArmRecord` instances with strict guards
    against case, metric, budget, cache-provenance, self-judging, and multi-factor confounding."""
    if isinstance(arms, str | bytes) or not isinstance(arms, Sequence):
        raise ComparisonError(
            f"arms must be a sequence of ArmRecord instances, got {type(arms).__name__}",
            code="eval.compare_invalid",
        )
    if len(arms) < 2:
        raise ComparisonError(
            f"compare_arms requires at least 2 arms, got {len(arms)}",
            code="eval.compare_invalid",
        )
    for idx, arm in enumerate(arms):
        if not isinstance(arm, ArmRecord):
            raise ComparisonError(
                f"arms[{idx}] must be an ArmRecord, got {type(arm).__name__}",
                code="eval.compare_invalid",
            )
    for flag_name, flag_val in (
        ("require_matched_info_budget", require_matched_info_budget),
        ("allow_mixed_cached", allow_mixed_cached),
        ("allow_self_judging", allow_self_judging),
    ):
        if not isinstance(flag_val, bool):
            raise ComparisonError(
                f"{flag_name} must be a bool, got {type(flag_val).__name__}",
                code="eval.compare_invalid",
            )
    if registry is not None and not isinstance(registry, ProtectedMetricRegistry):
        raise ComparisonError(
            f"registry must be a ProtectedMetricRegistry or None, got {type(registry).__name__}",
            code="eval.compare_invalid",
        )
    if freeze is not None and not isinstance(freeze, BenchmarkFreeze):
        raise ComparisonError(
            f"freeze must be a BenchmarkFreeze or None, got {type(freeze).__name__}",
            code="eval.compare_invalid",
        )
    if credit_factor is not None:
        credit_factor = _check_nonempty_str(credit_factor, "credit_factor")

    # Unique arm_ids
    seen_ids: set[str] = set()
    for arm in arms:
        if arm.arm_id in seen_ids:
            raise ComparisonError(
                f"duplicate arm_id {arm.arm_id!r} in compare_arms",
                code="eval.compare_invalid",
            )
        seen_ids.add(arm.arm_id)

    ref = arms[0]

    # Case digest alignment (and optional BenchmarkFreeze binding)
    if freeze is not None and ref.case_digests != freeze.case_digests:
        raise ComparisonError(
            f"arm {ref.arm_id!r} case_digests do not match BenchmarkFreeze {freeze.name!r}",
            code="eval.compare_cases",
        )
    for arm in arms[1:]:
        if arm.case_digests != ref.case_digests:
            raise ComparisonError(
                f"arm {arm.arm_id!r} case_digests do not match baseline arm {ref.arm_id!r}",
                code="eval.compare_cases",
            )

    # Metric name and implementation digest alignment (canonicalized for protected-metric safety)
    ref_metric = _normalize_metric_name(
        ref.metric_name, f"arm {ref.arm_id!r} metric_name", code="eval.compare_metric"
    )
    for arm in arms[1:]:
        arm_metric = _normalize_metric_name(
            arm.metric_name, f"arm {arm.arm_id!r} metric_name", code="eval.compare_metric"
        )
        if arm_metric != ref_metric:
            raise ComparisonError(
                f"arm {arm.arm_id!r} uses metric {arm.metric_name!r}, expected {ref.metric_name!r}",
                code="eval.compare_metric",
            )
        if arm.metric_impl_digest != ref.metric_impl_digest:
            raise ComparisonError(
                f"arm {arm.arm_id!r} uses metric implementation digest "
                f"{arm.metric_impl_digest}, expected {ref.metric_impl_digest}",
                code="eval.compare_metric",
            )

    # Protected metric registry check
    if registry is not None:
        registry.resolve_digest(ref_metric, ref.metric_impl_digest)

    # Information budget and source digest alignment
    if require_matched_info_budget:
        ref_info_canon = _canonical_json_str(
            ref.info_budget, f"arm {ref.arm_id!r} info_budget", code="eval.compare_budget"
        )
        for arm in arms[1:]:
            if arm.source_digest != ref.source_digest:
                raise ComparisonError(
                    f"arm {arm.arm_id!r} source_digest ({arm.source_digest}) differs from "
                    f"{ref.arm_id!r} ({ref.source_digest})",
                    code="eval.compare_budget",
                )
            arm_info_canon = _canonical_json_str(
                arm.info_budget, f"arm {arm.arm_id!r} info_budget", code="eval.compare_budget"
            )
            if arm_info_canon != ref_info_canon:
                raise ComparisonError(
                    f"arm {arm.arm_id!r} info_budget differs from {ref.arm_id!r}",
                    code="eval.compare_budget",
                )

    # Cache provenance alignment
    provenances: dict[str, Literal["measured", "cached"]] = {
        arm.arm_id: arm.provenance for arm in arms
    }
    if not allow_mixed_cached and len(set(provenances.values())) > 1:
        raise ComparisonError(
            "cannot mix 'measured' and 'cached' arms without allow_mixed_cached=True",
            code="eval.compare_cached",
            hint="re-measure all arms on the same runtime or explicitly pass "
            "allow_mixed_cached=True for diagnostic inspection",
        )

    # Pipeline role isolation
    for arm in arms:
        if arm.pipeline_roles is not None:
            arm.pipeline_roles.check_isolation(allow_self_judging=allow_self_judging)

    # Multi-factor attribution guard: always inspect the union of recorded arm.factors keys
    # and caller-supplied factors so recorded confounders can never be silently hidden.
    key_union: set[str] = set()
    for arm in arms:
        key_union.update(arm.factors.keys())
    if factors is not None:
        if isinstance(factors, str | bytes) or not isinstance(factors, Sequence):
            raise ComparisonError(
                f"factors must be a sequence of non-empty strings, got {type(factors).__name__}",
                code="eval.compare_invalid",
            )
        for i, f in enumerate(factors):
            key_union.add(_check_nonempty_str(f, f"factors[{i}]"))
    all_factor_keys = tuple(sorted(key_union))

    varying_list: list[str] = []
    constant_list: list[str] = []
    for k in all_factor_keys:
        distinct_vals: set[str] = set()
        for arm in arms:
            if k in arm.factors:
                distinct_vals.add(
                    "P:" + _canonical_json_str(arm.factors[k], f"{arm.arm_id}.factors[{k!r}]")
                )
            else:
                distinct_vals.add("A")
        if len(distinct_vals) >= 2:
            varying_list.append(k)
        else:
            constant_list.append(k)

    varying_factors = tuple(varying_list)
    constant_factors = tuple(constant_list)
    single_attributable = len(varying_factors) == 1

    suggested_ablations: tuple[Mapping[str, Any], ...] = (
        _build_suggested_ablations(arms, all_factor_keys, varying_factors)
        if len(varying_factors) >= 2
        else ()
    )

    if credit_factor is not None:
        if len(varying_factors) >= 2:
            ablation_preview = [dict(s["factors"]) for s in suggested_ablations[:4]]
            raise ComparisonError(
                f"cannot attribute outcome to single factor {credit_factor!r}: "
                f"{len(varying_factors)} factors vary simultaneously "
                f"({', '.join(varying_factors)}); suggested ablation arms: {ablation_preview!r}",
                code="eval.compare_multifactor",
                hint="run the suggested one-factor-at-a-time or factorial ablation arms before "
                "attributing gains to a single factor",
            )
        if credit_factor not in varying_factors:
            raise ComparisonError(
                f"cannot attribute outcome to {credit_factor!r}: it does not vary across arms "
                f"(varying_factors={varying_factors!r})",
                code="eval.compare_multifactor",
            )

    arm_means: dict[str, float] = {}
    deltas_vs_first: dict[str, float] = {}
    for arm in arms:
        arm_means[arm.arm_id] = _exact_mean(arm.scores)
        paired: list[float] = []
        for idx, (a, b) in enumerate(zip(ref.scores, arm.scores, strict=True)):
            diff = _canonical_zero(b - a)
            if not math.isfinite(diff):
                raise ComparisonError(
                    f"paired score difference for arm {arm.arm_id!r}[{idx}] overflowed float64",
                    code="eval.compare_invalid",
                )
            paired.append(diff)
        deltas_vs_first[arm.arm_id] = _exact_mean(paired)

    best_arm_id = max(arms, key=lambda a: arm_means[a.arm_id]).arm_id

    return ComparisonResult(
        arm_ids=tuple(arm.arm_id for arm in arms),
        metric_name=ref_metric,
        metric_impl_digest=ref.metric_impl_digest,
        n_cases=len(ref.case_digests),
        arm_means=MappingProxyType(arm_means),
        deltas_vs_first=MappingProxyType(deltas_vs_first),
        best_arm_id=best_arm_id,
        provenances=MappingProxyType(provenances),
        varying_factors=varying_factors,
        constant_factors=constant_factors,
        single_factor_attributable=single_attributable,
        credit_factor=credit_factor,
        suggested_ablation_arms=suggested_ablations,
    )


# ----------------------------------------- Section 5: Pairwise Bradley-Terry & Payoff Matrices


_ELO_SCALE = 400.0 / math.log(10.0)


@dataclass(frozen=True)
class BradleyTerryResult:
    """Convex L2-regularized Bradley-Terry MLE ratings with 1/4-smooth NLL, intransitive
    3-cycle detection, Le Cam / Bretagnolle-Huber matchup power floor, and Elo variance
    envelopes."""

    players: tuple[str, ...]
    ranking: tuple[str, ...]
    ratings: Mapping[str, float]
    rating_se: Mapping[str, float]
    elo_ratings: Mapping[str, float]
    elo_se: Mapping[str, float]
    elo_ci: Mapping[str, tuple[float, float]]
    max_elo_variance: float
    total_matches: float
    mean_nll: float
    smoothness_constant: float
    alpha: float
    l2: float
    converged: bool
    n_iterations: int
    grad_norm: float
    intransitive_cycles: tuple[tuple[str, str, str], ...]
    has_intransitivity: bool
    max_cycle_margin: float
    top_gap_logit: float
    top_pair_games: float
    min_matchup_power_n: float | None
    top_pair_powered: bool

    def matchup_power_floor(self, delta_logit: float) -> float:
        """Exact Le Cam / Bretagnolle-Huber minimum matchup count
        ``N_min = 8 * ln(1 / (2 * alpha)) / Delta^2`` for BT logit gap ``Delta > 0``."""
        d = _check_finite_float(delta_logit, "delta_logit")
        if d <= 0.0:
            raise ComparisonError(
                f"delta_logit must be > 0, got {d!r}",
                code="eval.compare_invalid",
            )
        d_sq = d * d
        if d_sq == 0.0:
            raise ComparisonError(
                f"delta_logit={d!r} is too small (delta_logit^2 underflowed to 0.0)",
                code="eval.compare_invalid",
            )
        n_min = (8.0 * math.log(1.0 / (2.0 * self.alpha))) / d_sq
        if not math.isfinite(n_min):
            raise ComparisonError(
                f"matchup_power_floor overflowed float64 for delta_logit={d!r}",
                code="eval.compare_invalid",
            )
        return _canonical_zero(n_min)

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "converged": self.converged,
            "elo_ci": {k: [v[0], v[1]] for k, v in self.elo_ci.items()},
            "elo_ratings": dict(self.elo_ratings),
            "elo_se": dict(self.elo_se),
            "grad_norm": self.grad_norm,
            "has_intransitivity": self.has_intransitivity,
            "intransitive_cycles": [list(c) for c in self.intransitive_cycles],
            "l2": self.l2,
            "max_cycle_margin": self.max_cycle_margin,
            "max_elo_variance": self.max_elo_variance,
            "mean_nll": self.mean_nll,
            "min_matchup_power_n": self.min_matchup_power_n,
            "n_iterations": self.n_iterations,
            "players": list(self.players),
            "ranking": list(self.ranking),
            "rating_se": dict(self.rating_se),
            "ratings": dict(self.ratings),
            "smoothness_constant": self.smoothness_constant,
            "top_gap_logit": self.top_gap_logit,
            "top_pair_games": self.top_pair_games,
            "top_pair_powered": self.top_pair_powered,
            "total_matches": self.total_matches,
        }


def _parse_pair_wins(
    pair_wins: (
        Mapping[tuple[str, str], int | float]
        | Mapping[str, Mapping[str, int | float]]
        | Sequence[tuple[str, str] | tuple[str, str, int | float]]
    ),
) -> tuple[tuple[str, ...], np.ndarray[Any, np.dtype[np.float64]]]:
    entries: list[tuple[str, str, float]] = []
    if isinstance(pair_wins, Mapping):
        if not pair_wins:
            raise ComparisonError("pair_wins must be non-empty", code="eval.compare_invalid")
        for key, val in pair_wins.items():
            if isinstance(key, tuple) and len(key) == 2:
                a = _check_nonempty_str(key[0], "pair_wins winner")
                b = _check_nonempty_str(key[1], "pair_wins loser")
                w = _check_finite_float(val, f"pair_wins[{key!r}]")
                if w < 0.0:
                    raise ComparisonError(
                        f"pair_wins[{key!r}] must be >= 0, got {w!r}",
                        code="eval.compare_invalid",
                    )
                if a == b and w > 0.0:
                    raise ComparisonError(
                        f"self-matchup ({a!r}, {b!r}) cannot have positive wins",
                        code="eval.compare_invalid",
                    )
                if a != b:
                    entries.append((a, b, w))
            elif isinstance(key, str) and isinstance(val, Mapping):
                a = _check_nonempty_str(key, "pair_wins player")
                for b_raw, w_raw in val.items():
                    b = _check_nonempty_str(b_raw, f"pair_wins[{a!r}] opponent")
                    w = _check_finite_float(w_raw, f"pair_wins[{a!r}][{b!r}]")
                    if w < 0.0:
                        raise ComparisonError(
                            f"pair_wins[{a!r}][{b!r}] must be >= 0, got {w!r}",
                            code="eval.compare_invalid",
                        )
                    if a == b and w > 0.0:
                        raise ComparisonError(
                            f"self-matchup ({a!r}, {b!r}) cannot have positive wins",
                            code="eval.compare_invalid",
                        )
                    if a != b:
                        entries.append((a, b, w))
            else:
                raise ComparisonError(
                    "pair_wins mapping must map (winner, loser) -> count or "
                    "winner -> {loser: count}",
                    code="eval.compare_invalid",
                )
    elif isinstance(pair_wins, Sequence) and not isinstance(pair_wins, str | bytes):
        if not pair_wins:
            raise ComparisonError("pair_wins must be non-empty", code="eval.compare_invalid")
        for idx, item in enumerate(pair_wins):
            if not isinstance(item, tuple) or len(item) not in (2, 3):
                raise ComparisonError(
                    f"pair_wins[{idx}] must be (winner, loser) or (winner, loser, count)",
                    code="eval.compare_invalid",
                )
            a = _check_nonempty_str(item[0], f"pair_wins[{idx}][0]")
            b = _check_nonempty_str(item[1], f"pair_wins[{idx}][1]")
            w = 1.0 if len(item) == 2 else _check_finite_float(item[2], f"pair_wins[{idx}][2]")
            if w < 0.0:
                raise ComparisonError(
                    f"pair_wins[{idx}] count must be >= 0, got {w!r}",
                    code="eval.compare_invalid",
                )
            if a == b:
                raise ComparisonError(
                    f"self-matchup ({a!r}, {b!r}) is not allowed",
                    code="eval.compare_invalid",
                )
            entries.append((a, b, w))
    else:
        raise ComparisonError(
            f"pair_wins must be a mapping or sequence of pairs, got {type(pair_wins).__name__}",
            code="eval.compare_invalid",
        )

    player_set: set[str] = set()
    for a, b, _w in entries:
        player_set.add(a)
        player_set.add(b)
    players = tuple(sorted(player_set))
    k = len(players)
    if k < 2:
        raise ComparisonError(
            f"fit_bradley_terry requires at least 2 distinct players, got {k}",
            code="eval.compare_invalid",
        )
    idx_of = {name: i for i, name in enumerate(players)}
    win_mat = np.zeros((k, k), dtype=np.float64)
    for a, b, w in entries:
        win_mat[idx_of[a], idx_of[b]] += w
    if float(np.sum(win_mat)) <= 0.0:
        raise ComparisonError(
            "pair_wins must contain strictly positive total match count",
            code="eval.compare_invalid",
        )
    return players, win_mat


def _helmert_basis(k: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return deterministic orthonormal ``k x (k - 1)`` Helmert basis for the sum-zero
    subspace ``1^perp = {v in R^k : sum(v) == 0}``."""
    q = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(k - 1):
        m = j + 1
        scale = 1.0 / math.sqrt(float(m * (m + 1)))
        q[:m, j] = scale
        q[m, j] = -float(m) * scale
    return q


def fit_bradley_terry(
    pair_wins: (
        Mapping[tuple[str, str], int | float]
        | Mapping[str, Mapping[str, int | float]]
        | Sequence[tuple[str, str] | tuple[str, str, int | float]]
    ),
    *,
    alpha: float = 0.05,
    l2: float = 1e-4,
) -> BradleyTerryResult:
    """Fit convex L2-regularized Bradley-Terry MLE ratings with 1/4-smooth NLL,
    intransitive 3-cycle detection, Le Cam matchup power floor
    ``N_min = 8 * ln(1 / (2 * alpha)) / Delta^2``, and Fisher Elo variance envelopes."""
    a = _check_finite_float(alpha, "alpha")
    if not (0.0 < a < 0.5):
        raise ComparisonError(
            f"alpha must lie strictly in (0, 0.5), got {a!r}",
            code="eval.compare_invalid",
        )
    reg = _check_finite_float(l2, "l2")
    if reg <= 0.0:
        raise ComparisonError(
            f"l2 regularization must be strictly > 0, got {reg!r}",
            code="eval.compare_invalid",
        )

    players, win_mat = _parse_pair_wins(pair_wins)
    k = len(players)
    n_mat = win_mat + win_mat.T
    total_matches = _canonical_zero(float(np.sum(win_mat)))
    wins_row = np.sum(win_mat, axis=1)

    def _obj_grad_hess(
        theta: np.ndarray[Any, np.dtype[np.float64]],
    ) -> tuple[
        float,
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ]:
        # diff[i, j] = theta[i] - theta[j]
        diff = theta[:, None] - theta[None, :]
        # log(1 + exp(-diff)) = log(1 + exp(theta[j] - theta[i])) overflow-safe
        neg_diff = -diff
        abs_nd = np.abs(neg_diff)
        softplus = np.maximum(neg_diff, 0.0) + np.log1p(np.exp(-abs_nd))
        nll = float(np.sum(win_mat * softplus))
        obj = nll + 0.5 * reg * float(np.dot(theta, theta))

        pos = diff >= 0.0
        p = np.empty_like(diff)
        p[pos] = 1.0 / (1.0 + np.exp(-diff[pos]))
        ed = np.exp(diff[~pos])
        p[~pos] = ed / (1.0 + ed)
        np.fill_diagonal(p, 0.0)

        grad = np.sum(n_mat * p, axis=1) - wins_row + reg * theta
        pq = n_mat * p * (1.0 - p)
        hess = -pq
        np.fill_diagonal(hess, np.sum(pq, axis=1) + reg)
        return obj, grad, hess

    q_basis = _helmert_basis(k)
    theta = np.zeros(k, dtype=np.float64)
    converged = False
    n_iter = 0
    grad_norm = 0.0
    max_iter = 100

    for it in range(1, max_iter + 1):
        n_iter = it
        obj, grad, hess = _obj_grad_hess(theta)
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= 1e-11:
            converged = True
            break
        # Solve damped Newton step directly in the sum-zero gauge subspace 1^perp so tiny l2
        # never triggers nullspace singularity or injects shift-gauge noise.
        h_sub = q_basis.T @ hess @ q_basis
        h_sub = 0.5 * (h_sub + h_sub.T)
        g_sub = q_basis.T @ grad
        try:
            delta_sub = np.linalg.solve(h_sub, -g_sub)
        except np.linalg.LinAlgError:
            delta_sub = np.linalg.pinv(h_sub) @ (-g_sub)
        step = q_basis @ delta_sub
        slope = float(np.dot(grad, step))
        if not math.isfinite(slope) or slope >= 0.0:
            raw_step = -grad / (np.diag(hess) + 1e-12)
            step = q_basis @ (q_basis.T @ raw_step)
            slope = float(np.dot(grad, step))
        # Backtracking Armijo line search (guaranteed descent since H_sub is SPD).
        # Near the optimum where |obj| >> 1, the quadratic decrease can fall below the
        # float64 ULP floor of obj; also accept a Newton step when obj stays within ULP
        # tolerance and the gradient norm strictly decreases.
        obj_ulp_tol = 1e-12 * max(1.0, abs(obj))
        t_step = 1.0
        while t_step > 1e-12:
            cand = theta + t_step * step
            cand_obj, cand_grad, _ = _obj_grad_hess(cand)
            if cand_obj <= obj + 1e-4 * t_step * slope or (
                cand_obj <= obj + obj_ulp_tol and float(np.max(np.abs(cand_grad))) < grad_norm
            ):
                theta = cand
                break
            t_step *= 0.5
        else:
            theta = theta + t_step * step

    # Gauge-center theta (mean 0; already ~0 due to sum(grad)=reg*sum(theta)=0)
    theta = theta - float(np.mean(theta))
    obj_final, grad_final, hess_final = _obj_grad_hess(theta)
    grad_norm = _canonical_zero(float(np.max(np.abs(grad_final))))
    if grad_norm <= 1e-8:
        converged = True

    unreg_nll = max(0.0, obj_final - 0.5 * reg * float(np.dot(theta, theta)))
    mean_nll = _canonical_zero(unreg_nll / total_matches)

    # Fisher covariance projected onto sum-zero gauge subspace 1^perp:
    # H_perp = Q^T H Q, Sigma_perp = Q H_perp^{-1} Q^T (removes 1/(k*l2) gauge-mode inflation).
    # Because H = L_graph + reg * I with L_graph >= 0, every eigenvalue of H_perp is >= reg > 0,
    # and a graph with c connected components has exactly c - 1 exact null modes (eigenvalue reg).
    # Exact SPD eigendecomposition preserves true 1/reg variance on disconnected modes without
    # pinv's rcond cliff collapse or float64 rounding floor when reg << ||L_graph||.
    seen = [False] * k
    n_components = 0
    for start in range(k):
        if seen[start]:
            continue
        n_components += 1
        stack = [start]
        seen[start] = True
        while stack:
            u = stack.pop()
            for v in range(k):
                if not seen[v] and u != v and hess_final[u, v] < 0.0:
                    seen[v] = True
                    stack.append(v)

    h_perp = q_basis.T @ hess_final @ q_basis
    h_perp = 0.5 * (h_perp + h_perp.T)
    try:
        evals, evecs = np.linalg.eigh(h_perp)
    except np.linalg.LinAlgError as exc:
        raise ComparisonError(
            "Bradley-Terry Fisher Hessian eigendecomposition failed",
            code="eval.compare_invalid",
        ) from exc
    evals_clean = np.maximum(evals, reg)
    if n_components > 1:
        evals_clean[: n_components - 1] = reg
    with np.errstate(over="ignore", invalid="ignore"):
        cov_perp = (evecs / evals_clean) @ evecs.T
        cov = q_basis @ cov_perp @ q_basis.T
    if not bool(np.all(np.isfinite(cov))):
        raise ComparisonError(
            "Bradley-Terry Fisher covariance overflowed float64",
            code="eval.compare_invalid",
        )
    variances = np.maximum(0.0, np.diag(cov))
    z_crit = statistics.NormalDist().inv_cdf(1.0 - a / 2.0)

    ratings_map: dict[str, float] = {}
    rating_se_map: dict[str, float] = {}
    elo_map: dict[str, float] = {}
    elo_se_map: dict[str, float] = {}
    elo_ci_map: dict[str, tuple[float, float]] = {}
    elo_vars: list[float] = []
    for i, name in enumerate(players):
        r_i = _canonical_zero(float(theta[i]))
        se_i = _canonical_zero(math.sqrt(float(variances[i])))
        elo_i = _canonical_zero(1500.0 + _ELO_SCALE * r_i)
        elo_se_i = _canonical_zero(_ELO_SCALE * se_i)
        half_w = z_crit * elo_se_i
        elo_var_i = elo_se_i * elo_se_i
        if not all(math.isfinite(v) for v in (r_i, se_i, elo_i, elo_se_i, half_w, elo_var_i)):
            raise ComparisonError(
                f"Bradley-Terry Fisher variance overflowed float64 for player {name!r}",
                code="eval.compare_invalid",
            )
        ratings_map[name] = r_i
        rating_se_map[name] = se_i
        elo_map[name] = elo_i
        elo_se_map[name] = elo_se_i
        elo_ci_map[name] = (_canonical_zero(elo_i - half_w), _canonical_zero(elo_i + half_w))
        elo_vars.append(elo_var_i)

    max_elo_var = _canonical_zero(max(elo_vars))
    ranking = tuple(sorted(players, key=lambda name: (-ratings_map[name], name)))

    # Intransitive 3-cycle impossibility detector: canonical (a, b, c) with a < b, a < c,
    # a > b > c > a empirically (p_hat > 0.5 on every directed edge).
    cycles: list[tuple[str, str, str]] = []
    max_cycle_margin = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            if n_mat[i, j] <= 0.0:
                continue
            p_ij = win_mat[i, j] / n_mat[i, j]
            if p_ij <= 0.5:
                continue
            for m in range(i + 1, k):
                if m == j or n_mat[j, m] <= 0.0 or n_mat[m, i] <= 0.0:
                    continue
                p_jm = win_mat[j, m] / n_mat[j, m]
                if p_jm <= 0.5:
                    continue
                p_mi = win_mat[m, i] / n_mat[m, i]
                if p_mi > 0.5:
                    cycles.append((players[i], players[j], players[m]))
                    margin = min(p_ij - 0.5, p_jm - 0.5, p_mi - 0.5)
                    if margin > max_cycle_margin:
                        max_cycle_margin = margin

    # Minimum matchup power floor N_min = 8 * ln(1 / (2 * alpha)) / Delta^2 for top-2 gap
    top1, top2 = ranking[0], ranking[1]
    idx1, idx2 = players.index(top1), players.index(top2)
    top_gap = _canonical_zero(max(0.0, ratings_map[top1] - ratings_map[top2]))
    top_games = _canonical_zero(float(n_mat[idx1, idx2]))
    if top_gap > 1e-12:
        n_min_val = (8.0 * math.log(1.0 / (2.0 * a))) / (top_gap * top_gap)
        min_power_n: float | None = _canonical_zero(n_min_val) if math.isfinite(n_min_val) else None
        top_powered = min_power_n is not None and top_games >= min_power_n
    else:
        min_power_n = None
        top_powered = False

    return BradleyTerryResult(
        players=players,
        ranking=ranking,
        ratings=MappingProxyType(ratings_map),
        rating_se=MappingProxyType(rating_se_map),
        elo_ratings=MappingProxyType(elo_map),
        elo_se=MappingProxyType(elo_se_map),
        elo_ci=MappingProxyType(elo_ci_map),
        max_elo_variance=max_elo_var,
        total_matches=total_matches,
        mean_nll=mean_nll,
        smoothness_constant=0.25,
        alpha=a,
        l2=reg,
        converged=converged,
        n_iterations=n_iter,
        grad_norm=grad_norm,
        intransitive_cycles=tuple(cycles),
        has_intransitivity=bool(cycles),
        max_cycle_margin=_canonical_zero(max_cycle_margin),
        top_gap_logit=top_gap,
        top_pair_games=top_games,
        min_matchup_power_n=min_power_n,
        top_pair_powered=top_powered,
    )


@dataclass(frozen=True)
class PayoffMatrixComparison:
    """Rectangular candidate x opponent/game/seed payoff comparison with mean, maximin
    worst-case, minimax-regret row, single-opponent regression flags, and Pareto frontier
    coverage."""

    candidates: tuple[str, ...]
    opponent_names: tuple[str, ...]
    baseline_candidate: str
    candidate_means: Mapping[str, float]
    candidate_worst_case: Mapping[str, float]
    candidate_worst_opponent: Mapping[str, str]
    candidate_max_regret: Mapping[str, float]
    best_mean_candidate: str
    maximin_candidate: str
    minimax_regret_candidate: str
    minimax_regret_value: float
    single_opponent_regressions: Mapping[str, tuple[str, ...]]
    has_single_opponent_regression: Mapping[str, bool]
    pareto_frontier: tuple[str, ...]
    dominated_candidates: tuple[str, ...]
    dominated_by: Mapping[str, tuple[str, ...]]
    nondominated_coverage: float
    column_best_coverage: Mapping[str, float]
    best_mean_is_nondominated: bool
    higher_is_better: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_candidate": self.baseline_candidate,
            "best_mean_candidate": self.best_mean_candidate,
            "best_mean_is_nondominated": self.best_mean_is_nondominated,
            "candidate_max_regret": dict(self.candidate_max_regret),
            "candidate_means": dict(self.candidate_means),
            "candidate_worst_case": dict(self.candidate_worst_case),
            "candidate_worst_opponent": dict(self.candidate_worst_opponent),
            "candidates": list(self.candidates),
            "column_best_coverage": dict(self.column_best_coverage),
            "dominated_by": {k: list(v) for k, v in self.dominated_by.items()},
            "dominated_candidates": list(self.dominated_candidates),
            "has_single_opponent_regression": dict(self.has_single_opponent_regression),
            "higher_is_better": self.higher_is_better,
            "maximin_candidate": self.maximin_candidate,
            "minimax_regret_candidate": self.minimax_regret_candidate,
            "minimax_regret_value": self.minimax_regret_value,
            "nondominated_coverage": self.nondominated_coverage,
            "opponent_names": list(self.opponent_names),
            "pareto_frontier": list(self.pareto_frontier),
            "single_opponent_regressions": {
                k: list(v) for k, v in self.single_opponent_regressions.items()
            },
        }


def compare_payoff_matrix(
    payoffs_by_candidate: Mapping[str, Sequence[float] | np.ndarray[Any, Any]],
    *,
    opponent_names: Sequence[str] | None = None,
    baseline_candidate: str | None = None,
    higher_is_better: bool = True,
) -> PayoffMatrixComparison:
    """Compare candidates over a rectangular ``candidate x opponent/game/seed`` payoff matrix
    (higher or lower is better per ``higher_is_better``), reporting mean, worst-case / maximin
    row, minimax-regret row, single-opponent regressions vs baseline, and Pareto non-dominated
    coverage."""
    if not isinstance(higher_is_better, bool):
        raise ComparisonError(
            f"higher_is_better must be a bool, got {type(higher_is_better).__name__}",
            code="eval.compare_invalid",
        )
    if not isinstance(payoffs_by_candidate, Mapping) or len(payoffs_by_candidate) < 2:
        raise ComparisonError(
            "payoffs_by_candidate must be a mapping with at least 2 candidates",
            code="eval.compare_invalid",
        )

    candidates: list[str] = []
    rows: dict[str, list[float]] = {}
    m_cols: int | None = None
    for raw_c, raw_vals in payoffs_by_candidate.items():
        c = _check_nonempty_str(raw_c, "candidate name")
        if isinstance(raw_vals, str | bytes) or not isinstance(raw_vals, Sequence | np.ndarray):
            raise ComparisonError(
                f"payoffs_by_candidate[{c!r}] must be a 1-D numeric sequence, "
                f"got {type(raw_vals).__name__}",
                code="eval.compare_invalid",
            )
        if isinstance(raw_vals, np.ndarray) and raw_vals.ndim != 1:
            raise ComparisonError(
                f"payoffs_by_candidate[{c!r}] must be 1-D, got shape {raw_vals.shape}",
                code="eval.compare_invalid",
            )
        vals = [_check_finite_float(v, f"payoffs[{c!r}][{j}]") for j, v in enumerate(raw_vals)]
        if not vals:
            raise ComparisonError(
                f"payoffs_by_candidate[{c!r}] must be non-empty",
                code="eval.compare_invalid",
            )
        if m_cols is None:
            m_cols = len(vals)
        elif len(vals) != m_cols:
            raise ComparisonError(
                f"payoffs_by_candidate[{c!r}] length ({len(vals)}) must equal {m_cols}",
                code="eval.compare_invalid",
            )
        candidates.append(c)
        rows[c] = vals

    assert m_cols is not None
    if opponent_names is None:
        opp_tuple = tuple(f"opp_{j}" for j in range(m_cols))
    else:
        if isinstance(opponent_names, str | bytes) or not isinstance(opponent_names, Sequence):
            raise ComparisonError(
                "opponent_names must be a sequence of strings, "
                f"got {type(opponent_names).__name__}",
                code="eval.compare_invalid",
            )
        if len(opponent_names) != m_cols:
            raise ComparisonError(
                f"opponent_names length ({len(opponent_names)}) must equal column count ({m_cols})",
                code="eval.compare_invalid",
            )
        opp_list = [
            _check_nonempty_str(o, f"opponent_names[{j}]") for j, o in enumerate(opponent_names)
        ]
        if len(set(opp_list)) != m_cols:
            raise ComparisonError(
                "opponent_names must contain unique names",
                code="eval.compare_invalid",
            )
        opp_tuple = tuple(opp_list)

    if baseline_candidate is None:
        base_c = candidates[0]
    else:
        base_c = _check_nonempty_str(baseline_candidate, "baseline_candidate")
        if base_c not in rows:
            raise ComparisonError(
                f"baseline_candidate {base_c!r} is not in payoffs_by_candidate",
                code="eval.compare_invalid",
            )

    cand_tuple = tuple(candidates)
    if higher_is_better:
        col_best = [max(rows[c][j] for c in cand_tuple) for j in range(m_cols)]
    else:
        col_best = [min(rows[c][j] for c in cand_tuple) for j in range(m_cols)]

    means: dict[str, float] = {}
    worst_case: dict[str, float] = {}
    worst_opp: dict[str, str] = {}
    max_regret: dict[str, float] = {}
    col_cov: dict[str, float] = {}
    regs: dict[str, tuple[str, ...]] = {}
    has_reg: dict[str, bool] = {}

    base_row = rows[base_c]
    for c in cand_tuple:
        r = rows[c]
        means[c] = _exact_mean(r)
        if higher_is_better:
            worst_idx = min(range(m_cols), key=lambda j: r[j])
            regrets_c: list[float] = []
            for j in range(m_cols):
                diff_j = col_best[j] - r[j]
                if not math.isfinite(diff_j):
                    raise ComparisonError(
                        f"regret overflowed float64 for candidate {c!r} "
                        f"at opponent {opp_tuple[j]!r}",
                        code="eval.compare_invalid",
                    )
                regrets_c.append(_canonical_zero(max(0.0, diff_j)))
            n_best = sum(1 for j in range(m_cols) if r[j] >= col_best[j])
            reg_opps = tuple(opp_tuple[j] for j in range(m_cols) if r[j] < base_row[j])
        else:
            worst_idx = max(range(m_cols), key=lambda j: r[j])
            regrets_c = []
            for j in range(m_cols):
                diff_j = r[j] - col_best[j]
                if not math.isfinite(diff_j):
                    raise ComparisonError(
                        f"regret overflowed float64 for candidate {c!r} "
                        f"at opponent {opp_tuple[j]!r}",
                        code="eval.compare_invalid",
                    )
                regrets_c.append(_canonical_zero(max(0.0, diff_j)))
            n_best = sum(1 for j in range(m_cols) if r[j] <= col_best[j])
            reg_opps = tuple(opp_tuple[j] for j in range(m_cols) if r[j] > base_row[j])

        worst_case[c] = r[worst_idx]
        worst_opp[c] = opp_tuple[worst_idx]
        max_regret[c] = max(regrets_c)
        col_cov[c] = _canonical_zero(n_best / m_cols)
        regs[c] = reg_opps
        has_reg[c] = bool(reg_opps)

    if higher_is_better:
        best_mean_c = max(cand_tuple, key=lambda c: (means[c], -candidates.index(c)))
        maximin_c = max(cand_tuple, key=lambda c: (worst_case[c], means[c], -candidates.index(c)))
        minimax_c = min(cand_tuple, key=lambda c: (max_regret[c], -means[c], candidates.index(c)))
    else:
        best_mean_c = min(cand_tuple, key=lambda c: (means[c], candidates.index(c)))
        maximin_c = min(cand_tuple, key=lambda c: (worst_case[c], means[c], candidates.index(c)))
        minimax_c = min(cand_tuple, key=lambda c: (max_regret[c], means[c], candidates.index(c)))
    minimax_val = max_regret[minimax_c]

    # Pareto dominance: a dominates b iff a is at least as good on every column and strictly
    # better on at least one column.
    dom_by: dict[str, tuple[str, ...]] = {}
    frontier: list[str] = []
    dominated: list[str] = []
    for c in cand_tuple:
        rc = rows[c]
        if higher_is_better:
            dominators = [
                other
                for other in cand_tuple
                if other != c
                and all(rows[other][j] >= rc[j] for j in range(m_cols))
                and any(rows[other][j] > rc[j] for j in range(m_cols))
            ]
        else:
            dominators = [
                other
                for other in cand_tuple
                if other != c
                and all(rows[other][j] <= rc[j] for j in range(m_cols))
                and any(rows[other][j] < rc[j] for j in range(m_cols))
            ]
        if dominators:
            dominated.append(c)
            dom_by[c] = tuple(dominators)
        else:
            frontier.append(c)
            dom_by[c] = ()

    frontier_tuple = tuple(frontier)
    nondom_cov = _canonical_zero(len(frontier_tuple) / len(cand_tuple))

    return PayoffMatrixComparison(
        candidates=cand_tuple,
        opponent_names=opp_tuple,
        baseline_candidate=base_c,
        candidate_means=MappingProxyType(means),
        candidate_worst_case=MappingProxyType(worst_case),
        candidate_worst_opponent=MappingProxyType(worst_opp),
        candidate_max_regret=MappingProxyType(max_regret),
        best_mean_candidate=best_mean_c,
        maximin_candidate=maximin_c,
        minimax_regret_candidate=minimax_c,
        minimax_regret_value=minimax_val,
        single_opponent_regressions=MappingProxyType(regs),
        has_single_opponent_regression=MappingProxyType(has_reg),
        pareto_frontier=frontier_tuple,
        dominated_candidates=tuple(dominated),
        dominated_by=MappingProxyType(dom_by),
        nondominated_coverage=nondom_cov,
        column_best_coverage=MappingProxyType(col_cov),
        best_mean_is_nondominated=(best_mean_c in frontier_tuple),
        higher_is_better=higher_is_better,
    )


# ------------------------------------------- Section 5: CRN Variance Audit & Zero-Sum Nash


_CRN_VERSION = "arah-crn-variance-audit-v1"
_NASH_VERSION = "arah-zero-sum-nash-v1"
_SIMPLEX_MAX_DIM = 64


def _pow2_scale(max_abs: float) -> float:
    _, exp = math.frexp(max_abs)
    return math.ldexp(1.0, max(-1022, min(1023, exp - 1)))


def _coerce_real_1d(values: object, name: str) -> NDArray[np.float64]:
    if isinstance(values, str | bytes | bytearray):
        raise ComparisonError(
            f"{name} must be a 1-D sequence of finite real numbers, got {type(values).__name__}",
            code="eval.compare_invalid",
        )
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or (
            values.dtype == object
            and any(isinstance(x, bool | np.bool_) for x in values.ravel().tolist())
        ):
            raise ComparisonError(
                f"{name} must not contain bool values", code="eval.compare_invalid"
            )
        if values.ndim != 1:
            raise ComparisonError(
                f"{name} must be 1-D, got shape {values.shape}", code="eval.compare_invalid"
            )
        if values.dtype.kind not in {"i", "u", "f"}:
            raise ComparisonError(
                f"{name} must contain finite real numeric values, got dtype {values.dtype}",
                code="eval.compare_invalid",
            )
        try:
            arr = np.array(values, dtype=np.float64, copy=True, order="C")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ComparisonError(
                f"{name} cannot convert to float64: {exc}", code="eval.compare_invalid"
            ) from exc
    elif isinstance(values, Sequence):
        arr = np.array(
            [_check_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)],
            dtype=np.float64,
            order="C",
        )
    else:
        raise ComparisonError(
            f"{name} must be a 1-D numeric sequence/array, got {type(values).__name__}",
            code="eval.compare_invalid",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ComparisonError(f"{name} contains non-finite values", code="eval.compare_invalid")
    with np.errstate(all="ignore"):
        arr = np.ascontiguousarray(arr + 0.0, dtype=np.float64)
    return arr


def _center_unit_and_std(arr: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Return ``(unit_centered_vec, sample_std)`` immune to constant-value ULP dust & scaling."""
    n = int(arr.size)
    a_min = float(np.min(arr))
    a_max = float(np.max(arr))
    if a_min == a_max:
        return np.zeros(n, dtype=np.float64), 0.0
    max_abs = max(abs(a_min), abs(a_max))
    p_shift = _pow2_scale(max_abs)
    with np.errstate(all="ignore"):
        scaled = arr / p_shift
        shifted = scaled - scaled[0]
        c_s = shifted - (math.fsum(shifted.tolist()) / float(n))
    max_cs = float(np.max(np.abs(c_s)))
    if max_cs <= 64.0 * float(np.finfo(np.float64).eps):
        return np.zeros(n, dtype=np.float64), 0.0
    p_c = _pow2_scale(max_cs)
    with np.errstate(all="ignore"):
        cu = c_s / p_c
        ss = math.fsum((cu * cu).tolist())
    norm_u = math.sqrt(max(0.0, ss))
    if norm_u == 0.0:
        return np.zeros(n, dtype=np.float64), 0.0
    unit = np.ascontiguousarray(cu / norm_u, dtype=np.float64)
    std = (norm_u / math.sqrt(float(n - 1))) * (p_shift * p_c)
    if not math.isfinite(std):
        raise ComparisonError(
            "sample standard deviation overflowed float64", code="eval.compare_invalid"
        )
    return unit, _canonical_zero(std)


@dataclass(frozen=True)
class CRNVarianceAudit:
    """Exact paired Common Random Numbers (CRN) variance-reduction audit."""

    n_pairs: int
    seed_ids: tuple[str, ...] | None
    mean_a: float
    mean_b: float
    mean_diff: float
    var_a: float
    var_b: float
    cov_ab: float
    unpaired_diff_variance: float
    paired_diff_variance: float
    identity_residual: float
    pearson_corr: float
    variance_reduction_ratio: float
    effective_sample_multiplier: float | None
    exact_cancellation: bool
    crn_beneficial: bool
    crn_harmful_anticorrelation: bool
    paired_se: float
    unpaired_se: float
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "cov_ab": self.cov_ab,
            "crn_beneficial": self.crn_beneficial,
            "crn_harmful_anticorrelation": self.crn_harmful_anticorrelation,
            "digest": self.digest,
            "effective_sample_multiplier": self.effective_sample_multiplier,
            "exact_cancellation": self.exact_cancellation,
            "identity_residual": self.identity_residual,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "mean_diff": self.mean_diff,
            "n_pairs": self.n_pairs,
            "paired_diff_variance": self.paired_diff_variance,
            "paired_se": self.paired_se,
            "pearson_corr": self.pearson_corr,
            "seed_ids": None if self.seed_ids is None else list(self.seed_ids),
            "unpaired_diff_variance": self.unpaired_diff_variance,
            "unpaired_se": self.unpaired_se,
            "var_a": self.var_a,
            "var_b": self.var_b,
            "variance_reduction_ratio": self.variance_reduction_ratio,
        }


def audit_crn_variance_reduction(
    scores_a: Sequence[float] | NDArray[np.floating[Any]],
    scores_b: Sequence[float] | NDArray[np.floating[Any]],
    *,
    seed_ids: Sequence[str | int] | None = None,
) -> CRNVarianceAudit:
    """Audit paired Common Random Numbers (CRN) variance reduction between ``scores_a`` and
    ``scores_b`` across matched stochastic seeds.

    Verifies the exact identity ``Var(A - B) = Var(A) + Var(B) - 2 Cov(A, B)``, flags
    beneficial positive correlation (``rho > 0``) versus harmful anti-correlation
    (``rho < 0``), and reports the variance-reduction ratio and effective sample multiplier.
    """
    arr_a = _coerce_real_1d(scores_a, "scores_a")
    arr_b = _coerce_real_1d(scores_b, "scores_b")
    n = int(arr_a.size)
    if n < 2:
        raise ComparisonError(
            f"audit_crn_variance_reduction requires at least 2 paired scores, got {n}",
            code="eval.compare_invalid",
        )
    if int(arr_b.size) != n:
        raise ComparisonError(
            f"scores_a length ({n}) must equal scores_b length ({arr_b.size})",
            code="eval.compare_invalid",
        )

    clean_seeds: tuple[str, ...] | None = None
    if seed_ids is not None:
        if isinstance(seed_ids, str | bytes | bytearray) or not isinstance(seed_ids, Sequence):
            raise ComparisonError(
                f"seed_ids must be a sequence of length {n}, got {type(seed_ids).__name__}",
                code="eval.compare_invalid",
            )
        if len(seed_ids) != n:
            raise ComparisonError(
                f"seed_ids length ({len(seed_ids)}) must equal scores length ({n})",
                code="eval.compare_invalid",
            )
        parsed_seeds: list[str] = []
        seen_seeds: set[str] = set()
        for idx, sid in enumerate(seed_ids):
            if isinstance(sid, bool | np.bool_):
                raise ComparisonError(
                    f"seed_ids[{idx}] must be a str or int, not bool",
                    code="eval.compare_invalid",
                )
            if isinstance(sid, int | np.integer):
                s_str = str(int(sid))
            else:
                s_str = _check_nonempty_str(sid, f"seed_ids[{idx}]")
            if s_str in seen_seeds:
                raise ComparisonError(
                    f"duplicate seed_id {s_str!r} in seed_ids",
                    code="eval.compare_invalid",
                )
            seen_seeds.add(s_str)
            parsed_seeds.append(s_str)
        clean_seeds = tuple(parsed_seeds)

    with np.errstate(all="ignore"):
        diff = np.ascontiguousarray(arr_a - arr_b, dtype=np.float64)
    if not bool(np.all(np.isfinite(diff))):
        raise ComparisonError(
            "paired difference scores_a - scores_b overflowed float64",
            code="eval.compare_invalid",
        )

    mean_a = _exact_mean(arr_a.tolist())
    mean_b = _exact_mean(arr_b.tolist())
    mean_diff = _exact_mean(diff.tolist())

    unit_a, std_a = _center_unit_and_std(arr_a)
    unit_b, std_b = _center_unit_and_std(arr_b)
    _, std_diff = _center_unit_and_std(diff)

    if std_a == 0.0 or std_b == 0.0:
        rho = 0.0
    else:
        rho = _canonical_zero(max(-1.0, min(1.0, float(np.dot(unit_a, unit_b)))))

    # Compute variances and covariance in scaled space to avoid overflow
    var_a = _canonical_zero(std_a * std_a)
    var_b = _canonical_zero(std_b * std_b)
    cov_ab = _canonical_zero(rho * std_a * std_b)
    var_paired = _canonical_zero(std_diff * std_diff)
    var_unpaired = _canonical_zero(var_a + var_b)

    if not all(math.isfinite(v) for v in (var_a, var_b, cov_ab, var_paired, var_unpaired)):
        raise ComparisonError(
            "CRN variance or covariance overflowed float64",
            code="eval.compare_invalid",
        )

    alg_paired = max(0.0, var_unpaired - 2.0 * cov_ab)
    identity_residual = _canonical_zero(abs(var_paired - alg_paired))

    # Scale-invariant variance reduction ratio and effective sample multiplier
    unpaired_std = math.hypot(std_a, std_b)
    sqrt_n = math.sqrt(float(n))
    paired_se = _canonical_zero(std_diff / sqrt_n)
    unpaired_se = _canonical_zero(unpaired_std / sqrt_n)

    exact_cancellation = False
    eff_mult: float | None
    if unpaired_std == 0.0:
        var_red_ratio = 0.0
        eff_mult = None
    elif std_diff == 0.0:
        var_red_ratio = 1.0
        eff_mult = None
        exact_cancellation = True
    else:
        ratio_std = std_diff / unpaired_std
        ratio_var = ratio_std * ratio_std
        var_red_ratio = _canonical_zero(1.0 - ratio_var)
        inv_ratio_std = unpaired_std / std_diff
        mult_cand = inv_ratio_std * inv_ratio_std
        eff_mult = _canonical_zero(mult_cand) if math.isfinite(mult_cand) else None

    crn_beneficial = rho > 0.0
    crn_harmful = rho < 0.0

    payload: dict[str, Any] = {
        "cov_ab": cov_ab,
        "crn_beneficial": crn_beneficial,
        "crn_harmful_anticorrelation": crn_harmful,
        "effective_sample_multiplier": eff_mult,
        "exact_cancellation": exact_cancellation,
        "identity_residual": identity_residual,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "n_pairs": n,
        "paired_diff_variance": var_paired,
        "paired_se": paired_se,
        "pearson_corr": rho,
        "seed_ids": None if clean_seeds is None else list(clean_seeds),
        "unpaired_diff_variance": var_unpaired,
        "unpaired_se": unpaired_se,
        "var_a": var_a,
        "var_b": var_b,
        "variance_reduction_ratio": var_red_ratio,
        "version": _CRN_VERSION,
    }
    digest = canonical_digest(payload)

    return CRNVarianceAudit(
        n_pairs=n,
        seed_ids=clean_seeds,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=mean_diff,
        var_a=var_a,
        var_b=var_b,
        cov_ab=cov_ab,
        unpaired_diff_variance=var_unpaired,
        paired_diff_variance=var_paired,
        identity_residual=identity_residual,
        pearson_corr=rho,
        variance_reduction_ratio=var_red_ratio,
        effective_sample_multiplier=eff_mult,
        exact_cancellation=exact_cancellation,
        crn_beneficial=crn_beneficial,
        crn_harmful_anticorrelation=crn_harmful,
        paired_se=paired_se,
        unpaired_se=unpaired_se,
        digest=digest,
    )


def _coerce_payoff_matrix(payoff_matrix: object) -> NDArray[np.float64]:
    if isinstance(payoff_matrix, str | bytes | bytearray):
        raise ComparisonError(
            f"payoff_matrix must be a 2-D numeric array/sequence, "
            f"got {type(payoff_matrix).__name__}",
            code="eval.compare_invalid",
        )
    if isinstance(payoff_matrix, np.ndarray):
        if payoff_matrix.dtype == np.bool_ or (
            payoff_matrix.dtype == object
            and any(isinstance(x, bool | np.bool_) for x in payoff_matrix.ravel().tolist())
        ):
            raise ComparisonError(
                "payoff_matrix must not contain bool values", code="eval.compare_invalid"
            )
        if payoff_matrix.ndim != 2:
            raise ComparisonError(
                f"payoff_matrix must be 2-D, got shape {payoff_matrix.shape}",
                code="eval.compare_invalid",
            )
        if payoff_matrix.dtype.kind not in {"i", "u", "f"}:
            raise ComparisonError(
                f"payoff_matrix must contain finite real numbers, got dtype {payoff_matrix.dtype}",
                code="eval.compare_invalid",
            )
        try:
            mat = np.array(payoff_matrix, dtype=np.float64, copy=True, order="C")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ComparisonError(
                f"payoff_matrix cannot convert to float64: {exc}", code="eval.compare_invalid"
            ) from exc
    elif isinstance(payoff_matrix, Sequence):
        if not payoff_matrix:
            raise ComparisonError("payoff_matrix must be non-empty", code="eval.compare_invalid")
        parsed_rows: list[list[float]] = []
        n_cols: int | None = None
        for r_idx, row in enumerate(payoff_matrix):
            if isinstance(row, str | bytes | bytearray) or not isinstance(
                row, Sequence | np.ndarray
            ):
                raise ComparisonError(
                    f"payoff_matrix[{r_idx}] must be a 1-D sequence of finite numbers",
                    code="eval.compare_invalid",
                )
            if isinstance(row, np.ndarray) and row.ndim != 1:
                raise ComparisonError(
                    f"payoff_matrix[{r_idx}] must be 1-D, got shape {row.shape}",
                    code="eval.compare_invalid",
                )
            vals = [
                _check_finite_float(v, f"payoff_matrix[{r_idx}][{j}]") for j, v in enumerate(row)
            ]
            if not vals:
                raise ComparisonError(
                    f"payoff_matrix[{r_idx}] must be non-empty", code="eval.compare_invalid"
                )
            if n_cols is None:
                n_cols = len(vals)
            elif len(vals) != n_cols:
                raise ComparisonError(
                    f"payoff_matrix[{r_idx}] has length {len(vals)}, expected {n_cols}",
                    code="eval.compare_invalid",
                )
            parsed_rows.append(vals)
        mat = np.array(parsed_rows, dtype=np.float64, order="C")
    else:
        raise ComparisonError(
            f"payoff_matrix must be a 2-D numeric array/sequence, "
            f"got {type(payoff_matrix).__name__}",
            code="eval.compare_invalid",
        )

    if mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ComparisonError(
            f"payoff_matrix must have shape (m >= 1, n >= 1), got {mat.shape}",
            code="eval.compare_invalid",
        )
    if not bool(np.all(np.isfinite(mat))):
        raise ComparisonError(
            "payoff_matrix contains non-finite values (NaN or Inf)",
            code="eval.compare_invalid",
        )
    with np.errstate(all="ignore"):
        mat = np.ascontiguousarray(mat + 0.0, dtype=np.float64)
    return mat


def _normalize_prob_vec(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    cleaned = np.where(vec > 0.0, vec, 0.0)
    total = float(math.fsum(cleaned.tolist()))
    if not (math.isfinite(total) and total > 0.0):
        out = np.full(vec.size, 1.0 / float(vec.size), dtype=np.float64)
    else:
        out = np.ascontiguousarray(cleaned / total, dtype=np.float64)
    out = np.where(out == 0.0, 0.0, out)
    return out


def _kkt_refine_active_support(
    a_norm: NDArray[np.float64],
    a_scaled: NDArray[np.float64],
    p_star: NDArray[np.float64],
    q_star: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Refine simplex active-support strategies via exact linear KKT solve when it improves
    or preserves normalized duality gap (breaking ties on scaled payoff gap)."""
    m, n = int(a_norm.shape[0]), int(a_norm.shape[1])
    rows_act = np.flatnonzero(p_star > 1e-12)
    cols_act = np.flatnonzero(q_star > 1e-12)
    k = int(rows_act.size)
    if k < 2 or k != int(cols_act.size):
        return p_star, q_star

    def _gaps(pv: NDArray[np.float64], qv: NDArray[np.float64]) -> tuple[float, float]:
        with np.errstate(all="ignore"):
            gn = max(0.0, float(np.max(a_norm @ qv)) - float(np.min(pv @ a_norm)))
            gs = max(0.0, float(np.max(a_scaled @ qv)) - float(np.min(pv @ a_scaled)))
        return gn, gs

    best_p, best_q = p_star, q_star
    best_gn, best_gs = _gaps(best_p, best_q)
    rhs = np.zeros(k + 1, dtype=np.float64)
    rhs[k] = 1.0

    for ref_mat in (a_norm, a_scaled):
        sub = ref_mat[np.ix_(rows_act, cols_act)]
        kkt_q = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt_q[:k, :k] = sub
        kkt_q[:k, k] = -1.0
        kkt_q[k, :k] = 1.0

        kkt_p = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt_p[:k, :k] = sub.T
        kkt_p[:k, k] = -1.0
        kkt_p[k, :k] = 1.0

        try:
            sol_q = np.linalg.solve(kkt_q, rhs)
            sol_p = np.linalg.solve(kkt_p, rhs)
        except np.linalg.LinAlgError:
            continue
        q_sub = sol_q[:k]
        p_sub = sol_p[:k]
        if not (
            bool(np.all(np.isfinite(q_sub)))
            and bool(np.all(np.isfinite(p_sub)))
            and bool(np.all(q_sub >= -1e-14))
            and bool(np.all(p_sub >= -1e-14))
        ):
            continue
        p_cand = np.zeros(m, dtype=np.float64)
        q_cand = np.zeros(n, dtype=np.float64)
        p_cand[rows_act] = np.maximum(0.0, p_sub)
        q_cand[cols_act] = np.maximum(0.0, q_sub)
        if float(np.sum(p_cand)) <= 0.0 or float(np.sum(q_cand)) <= 0.0:
            continue
        p_cand = _normalize_prob_vec(p_cand)
        q_cand = _normalize_prob_vec(q_cand)
        cand_gn, cand_gs = _gaps(p_cand, q_cand)
        if (cand_gn < best_gn) or (cand_gn == best_gn and cand_gs < best_gs):
            best_p, best_q = p_cand, q_cand
            best_gn, best_gs = cand_gn, cand_gs

    return best_p, best_q


def _simplex_solve_zero_sum(
    a_norm: NDArray[np.float64],
    a_scaled: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Exact one-phase primal-dual simplex LP solver on shifted ``M = a_norm + 1 > 0`` with
    Dantzig -> Bland anti-cycling pivot selection."""
    m, n = int(a_norm.shape[0]), int(a_norm.shape[1])
    mat = a_norm + 1.0  # Strictly in [1, 2], so v_M >= 1 > 0 and y=0, s=1 is basic feasible

    # Tableau T: rows 0..m-1 are [M | I_m | 1_m], row m is [-1_n | 0_m | 0]
    n_vars = n + m
    tab = np.zeros((m + 1, n_vars + 1), dtype=np.float64)
    tab[:m, :n] = mat
    tab[:m, n:n_vars] = np.eye(m, dtype=np.float64)
    tab[:m, n_vars] = 1.0
    tab[m, :n] = -1.0

    basis = list(range(n, n_vars))
    piv_tol = 1e-14
    ratio_tol = 1e-15
    max_pivots = max(5000, 40 * (m + n))
    use_bland = False
    bland_switch = 2 * (m + n)

    optimal = False
    for step in range(max_pivots):
        if step >= bland_switch:
            use_bland = True
        obj_row = tab[m, :n_vars]
        if use_bland:
            enter = -1
            for col in range(n_vars):
                if float(obj_row[col]) < -piv_tol:
                    enter = col
                    break
        else:
            min_col = int(np.argmin(obj_row))
            enter = min_col if float(obj_row[min_col]) < -piv_tol else -1

        if enter == -1:
            optimal = True
            break

        col_vals = tab[:m, enter]
        rhs = tab[:m, n_vars]
        leave = -1
        best_ratio = math.inf
        best_bvar = n_vars + 1
        for row in range(m):
            a_ij = float(col_vals[row])
            if a_ij > piv_tol:
                ratio = max(0.0, float(rhs[row])) / a_ij
                if ratio < best_ratio - ratio_tol or (
                    abs(ratio - best_ratio) <= ratio_tol and basis[row] < best_bvar
                ):
                    best_ratio = ratio
                    leave = row
                    best_bvar = basis[row]

        if leave == -1:
            break
        if best_ratio <= 1e-14:
            use_bland = True

        piv = float(tab[leave, enter])
        tab[leave, :] /= piv
        factors = tab[:, enter].copy()
        factors[leave] = 0.0
        tab -= np.outer(factors, tab[leave, :])
        tab[leave, enter] = 1.0
        basis[leave] = enter

    if not optimal:
        return (
            np.full(m, 1.0 / float(m), dtype=np.float64),
            np.full(n, 1.0 / float(n), dtype=np.float64),
            False,
        )

    y = np.zeros(n, dtype=np.float64)
    for row, var_idx in enumerate(basis):
        if var_idx < n:
            val = float(tab[row, n_vars])
            if val > 0.0:
                y[var_idx] = val

    x = np.maximum(0.0, tab[m, n:n_vars].copy())
    if float(np.sum(y)) <= 0.0 or float(np.sum(x)) <= 0.0:
        return (
            np.full(m, 1.0 / float(m), dtype=np.float64),
            np.full(n, 1.0 / float(n), dtype=np.float64),
            False,
        )
    p_star = _normalize_prob_vec(x)
    q_star = _normalize_prob_vec(y)
    if a_scaled is not None:
        p_star, q_star = _kkt_refine_active_support(a_norm, a_scaled, p_star, q_star)
    return p_star, q_star, True


def _softmax_log_update(log_w: NDArray[np.float64]) -> NDArray[np.float64]:
    m_val = float(np.max(log_w))
    shifted = np.maximum(log_w - m_val, -745.0)
    probs = np.exp(shifted)
    return _normalize_prob_vec(probs)


def _kl_divergence_simplex(p_star: NDArray[np.float64], p_cur: NDArray[np.float64]) -> float:
    terms: list[float] = []
    for ps, pc in zip(p_star.tolist(), p_cur.tolist(), strict=True):
        if ps > 1e-15:
            pc_safe = max(pc, 1e-300)
            terms.append(ps * math.log(ps / pc_safe))
    return _canonical_zero(max(0.0, math.fsum(terms)))


def _omwu_solve_zero_sum(
    a_norm: NDArray[np.float64],
    *,
    max_iter: int,
    tol: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, bool]:
    """Entropic Mirror-Prox / Optimistic Multiplicative Weights Update on centered payoffs."""
    m, n = int(a_norm.shape[0]), int(a_norm.shape[1])
    b_mat = a_norm - 0.5  # ||B||_{1 -> inf} <= 0.5, so eta = 1.0 satisfies eta <= 1 / (2 L)
    eta = 1.0

    p = np.full(m, 1.0 / float(m), dtype=np.float64)
    q = np.full(n, 1.0 / float(n), dtype=np.float64)
    p_sum = np.zeros(m, dtype=np.float64)
    q_sum = np.zeros(n, dtype=np.float64)

    best_gap = math.inf
    best_p = p.copy()
    best_q = q.copy()
    converged = False

    def _norm_gap(pv: NDArray[np.float64], qv: NDArray[np.float64]) -> float:
        return max(0.0, float(np.max(a_norm @ qv)) - float(np.min(pv @ a_norm)))

    for it in range(1, max_iter + 1):
        with np.errstate(all="ignore"):
            log_p = np.log(np.maximum(p, 1e-300))
            log_q = np.log(np.maximum(q, 1e-300))

            # Optimistic / extragradient predictor step
            g_p0 = b_mat @ q
            g_q0 = b_mat.T @ p
            p_mid = _softmax_log_update(log_p + eta * g_p0)
            q_mid = _softmax_log_update(log_q - eta * g_q0)

            # Corrector step
            g_p1 = b_mat @ q_mid
            g_q1 = b_mat.T @ p_mid
            p = _softmax_log_update(log_p + eta * g_p1)
            q = _softmax_log_update(log_q - eta * g_q1)

            p_sum += p_mid
            q_sum += q_mid

        if it == 1 or (it % 25 == 0) or it == max_iter:
            p_avg = _normalize_prob_vec(p_sum)
            q_avg = _normalize_prob_vec(q_sum)
            gap_avg = _norm_gap(p_avg, q_avg)
            gap_last = _norm_gap(p, q)
            if gap_last < gap_avg:
                cand_gap, cand_p, cand_q = gap_last, p, q
            else:
                cand_gap, cand_p, cand_q = gap_avg, p_avg, q_avg
            if cand_gap < best_gap:
                best_gap = cand_gap
                best_p = cand_p.copy()
                best_q = cand_q.copy()
            if best_gap <= tol:
                converged = True
                break

    kl_lyap = _canonical_zero(_kl_divergence_simplex(best_p, p) + _kl_divergence_simplex(best_q, q))
    return best_p, best_q, kl_lyap, converged


@dataclass(frozen=True)
class ZeroSumNashResult:
    """Exact or convergent mixed-strategy Nash equilibrium for a 2-player zero-sum game."""

    row_strategy: NDArray[np.float64] = field(compare=False)
    col_strategy: NDArray[np.float64] = field(compare=False)
    game_value: float
    row_best_response_value: float
    col_best_response_value: float
    exploitability: float
    duality_gap: float
    is_pure_saddle: bool
    solver_used: Literal["pure_saddle", "closed_form_2x2", "simplex_lp", "omwu"]
    support_sizes: tuple[int, int]
    kl_lyapunov_final: float | None
    converged: bool
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "col_best_response_value": self.col_best_response_value,
            "col_strategy": [_canonical_zero(float(v)) for v in self.col_strategy.tolist()],
            "converged": self.converged,
            "digest": self.digest,
            "duality_gap": self.duality_gap,
            "exploitability": self.exploitability,
            "game_value": self.game_value,
            "is_pure_saddle": self.is_pure_saddle,
            "kl_lyapunov_final": self.kl_lyapunov_final,
            "row_best_response_value": self.row_best_response_value,
            "row_strategy": [_canonical_zero(float(v)) for v in self.row_strategy.tolist()],
            "solver_used": self.solver_used,
            "support_sizes": list(self.support_sizes),
        }


def solve_zero_sum_nash_equilibrium(
    payoff_matrix: Sequence[Sequence[float]] | NDArray[np.floating[Any]],
    *,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> ZeroSumNashResult:
    """Solve any finite 2-player zero-sum matrix game ``A in R^{m x n}`` in pure NumPy.

    1. Checks for an exact pure-strategy saddle point in ``O(m n)``.
    2. Solves non-saddle ``2 x 2`` games in exact closed form.
    3. Solves general games with ``m, n <= 64`` via exact one-phase primal-dual simplex LP with
       Bland anti-cycling (``duality_gap < 1e-12`` in normalized coordinates).
    4. Solves larger games (``m > 64`` or ``n > 64``) via Entropic Mirror-Prox / Optimistic
       Multiplicative Weights Update (OMWU) tracking the final KL-Lyapunov energy.
    """
    a_mat = _coerce_payoff_matrix(payoff_matrix)
    n_iter = _check_int(max_iter, "max_iter", min_value=1)
    t_val = _check_finite_float(tol, "tol")
    if t_val <= 0.0:
        raise ComparisonError(f"tol must be > 0, got {t_val!r}", code="eval.compare_invalid")

    m, n = int(a_mat.shape[0]), int(a_mat.shape[1])

    # Power-of-2 pre-scaling ensures a_max - a_min never overflows on +-1e308 matrices
    max_abs = float(np.max(np.abs(a_mat)))
    if max_abs == 0.0:
        p_star = np.zeros(m, dtype=np.float64)
        q_star = np.zeros(n, dtype=np.float64)
        p_star[0] = 1.0
        q_star[0] = 1.0
        p_star.setflags(write=False)
        q_star.setflags(write=False)
        payload = {
            "col_best_response_value": 0.0,
            "col_strategy": q_star.tolist(),
            "converged": True,
            "duality_gap": 0.0,
            "exploitability": 0.0,
            "game_value": 0.0,
            "is_pure_saddle": True,
            "kl_lyapunov_final": None,
            "row_best_response_value": 0.0,
            "row_strategy": p_star.tolist(),
            "solver_used": "pure_saddle",
            "support_sizes": [1, 1],
            "version": _NASH_VERSION,
        }
        return ZeroSumNashResult(
            row_strategy=p_star,
            col_strategy=q_star,
            game_value=0.0,
            row_best_response_value=0.0,
            col_best_response_value=0.0,
            exploitability=0.0,
            duality_gap=0.0,
            is_pure_saddle=True,
            solver_used="pure_saddle",
            support_sizes=(1, 1),
            kl_lyapunov_final=None,
            converged=True,
            digest=canonical_digest(payload),
        )

    p2_scale = _pow2_scale(max_abs)
    with np.errstate(all="ignore"):
        a_scaled = a_mat / p2_scale
    s_min = float(np.min(a_scaled))
    s_max = float(np.max(a_scaled))
    s_span = s_max - s_min

    solver_used: Literal["pure_saddle", "closed_form_2x2", "simplex_lp", "omwu"]
    kl_lyap: float | None = None
    is_pure = False
    converged = True

    a_norm: NDArray[np.float64] | None = None
    if s_span == 0.0:
        p_star = np.zeros(m, dtype=np.float64)
        q_star = np.zeros(n, dtype=np.float64)
        p_star[0] = 1.0
        q_star[0] = 1.0
        solver_used = "pure_saddle"
        is_pure = True
    else:
        a_norm = np.ascontiguousarray((a_scaled - s_min) / s_span, dtype=np.float64)
        # Exact zero-tolerance saddle check on power-of-2 scaled entries (zero mantissa rounding)
        row_mins = np.min(a_scaled, axis=1)
        col_maxs = np.max(a_scaled, axis=0)
        i_star = int(np.argmax(row_mins))
        j_star = int(np.argmin(col_maxs))
        maximin = float(row_mins[i_star])
        minimax = float(col_maxs[j_star])

        if minimax <= maximin:
            p_star = np.zeros(m, dtype=np.float64)
            q_star = np.zeros(n, dtype=np.float64)
            p_star[i_star] = 1.0
            q_star[j_star] = 1.0
            solver_used = "pure_saddle"
            is_pure = True
        elif m == 2 and n == 2:
            a00, a01 = float(a_norm[0, 0]), float(a_norm[0, 1])
            a10, a11 = float(a_norm[1, 0]), float(a_norm[1, 1])
            denom = (a00 - a01) - (a10 - a11)
            if denom == 0.0:
                a00, a01 = float(a_scaled[0, 0]), float(a_scaled[0, 1])
                a10, a11 = float(a_scaled[1, 0]), float(a_scaled[1, 1])
                denom = (a00 - a01) - (a10 - a11)
            if denom == 0.0:
                p_star = np.zeros(m, dtype=np.float64)
                q_star = np.zeros(n, dtype=np.float64)
                p_star[i_star] = 1.0
                q_star[j_star] = 1.0
                solver_used = "pure_saddle"
                is_pure = True
            else:
                p_star = _normalize_prob_vec(np.array([(a11 - a10) / denom, (a00 - a01) / denom]))
                q_star = _normalize_prob_vec(np.array([(a11 - a01) / denom, (a00 - a10) / denom]))
                solver_used = "closed_form_2x2"
        elif m <= _SIMPLEX_MAX_DIM and n <= _SIMPLEX_MAX_DIM:
            p_cand, q_cand, ok = _simplex_solve_zero_sum(a_norm, a_scaled)
            gap_cand = (
                max(0.0, float(np.max(a_norm @ q_cand)) - float(np.min(p_cand @ a_norm)))
                if ok
                else math.inf
            )
            if ok and gap_cand <= max(t_val, 1e-10):
                p_star, q_star = p_cand, q_cand
                solver_used = "simplex_lp"
                converged = gap_cand <= max(t_val, 1e-12)
            else:
                p_star, q_star, kl_lyap, converged = _omwu_solve_zero_sum(
                    a_norm, max_iter=n_iter, tol=t_val
                )
                solver_used = "omwu"
        else:
            p_star, q_star, kl_lyap, converged = _omwu_solve_zero_sum(
                a_norm, max_iter=n_iter, tol=t_val
            )
            solver_used = "omwu"

    # Evaluate post-solve payoffs and duality gap in shifted normalized coordinates to prevent
    # catastrophic cancellation on large-offset payoff matrices (e.g. 1e16 + 2*A)
    if s_span == 0.0 or a_norm is None:
        const_val = _canonical_zero(s_min * p2_scale)
        game_val = const_val
        row_br = const_val
        col_br = const_val
        gap = 0.0
    else:
        with np.errstate(all="ignore"):
            row_n = a_norm @ q_star
            col_n = p_star @ a_norm
            v_n = float(np.dot(p_star, row_n))
            row_br_n = float(np.max(row_n))
            col_br_n = float(np.min(col_n))
            gap_n = max(0.0, row_br_n - col_br_n)

        game_val = _canonical_zero((s_min + v_n * s_span) * p2_scale)
        row_br = _canonical_zero((s_min + row_br_n * s_span) * p2_scale)
        col_br = _canonical_zero((s_min + col_br_n * s_span) * p2_scale)
        gap = _canonical_zero((gap_n * s_span) * p2_scale)
    if not all(math.isfinite(x) for x in (game_val, row_br, col_br, gap)):
        raise ComparisonError(
            "zero-sum Nash payoff evaluation overflowed float64",
            code="eval.compare_invalid",
        )

    supp_row = int(np.sum(p_star > 1e-9))
    supp_col = int(np.sum(q_star > 1e-9))
    p_star = np.ascontiguousarray(p_star, dtype=np.float64)
    q_star = np.ascontiguousarray(q_star, dtype=np.float64)
    p_star.setflags(write=False)
    q_star.setflags(write=False)

    payload_final: dict[str, Any] = {
        "col_best_response_value": col_br,
        "col_strategy": [_canonical_zero(float(v)) for v in q_star.tolist()],
        "converged": converged,
        "duality_gap": gap,
        "exploitability": gap,
        "game_value": game_val,
        "is_pure_saddle": is_pure,
        "kl_lyapunov_final": kl_lyap,
        "row_best_response_value": row_br,
        "row_strategy": [_canonical_zero(float(v)) for v in p_star.tolist()],
        "solver_used": solver_used,
        "support_sizes": [supp_row, supp_col],
        "version": _NASH_VERSION,
    }
    digest = canonical_digest(payload_final)

    return ZeroSumNashResult(
        row_strategy=p_star,
        col_strategy=q_star,
        game_value=game_val,
        row_best_response_value=row_br,
        col_best_response_value=col_br,
        exploitability=gap,
        duality_gap=gap,
        is_pure_saddle=is_pure,
        solver_used=solver_used,
        support_sizes=(supp_row, supp_col),
        kl_lyapunov_final=kl_lyap,
        converged=converged,
        digest=digest,
    )
