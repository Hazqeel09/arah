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
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CanonicalFormError, CanonicalTypeError, ComparisonError

__all__ = [
    "PROTECTED_METRIC_NAMES",
    "ArmRecord",
    "BenchmarkFreeze",
    "CalibrationPostProcessor",
    "ComparisonResult",
    "PipelineRoles",
    "ProtectedMetricRegistry",
    "SeedRecord",
    "compare_arms",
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
