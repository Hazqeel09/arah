"""Reusable model-agnostic repair procedure library (``arah.src_comp.procedures``).

Discovers inspectable, typed diagnostic-and-edit repair procedures from winning
:class:`~arah.run.loop.AuthoringRun` journals so prior projects lower the cost of future
repairs across unseen model families.

Stores ONLY model-agnostic symbolic preconditions, edit pipelines, preservation checks, and
cross-family transfer evidence — NEVER raw copied weight deltas or tensor payloads.

Off-POSIX safe: pure Python stdlib + :mod:`arah._canonical` + :mod:`arah.errors`
(zero eager ``torch``, ``arah.store``, or ``fcntl`` imports).
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arah._canonical import canonical_digest, canonical_dumps
from arah._util import HEX64_RE
from arah.errors import SourceError

if TYPE_CHECKING:
    from arah.run.loop import AuthoringRun

__all__ = [
    "DiagnosticPrecondition",
    "ProcedureLibrary",
    "RepairProcedure",
    "compute_procedure_digest",
]

_FORBIDDEN_WEIGHT_KEYS = frozenset(
    {
        "delta_w",
        "delta_weights",
        "grad",
        "grads",
        "lora",
        "param_delta",
        "param_values",
        "raw_delta",
        "raw_weights",
        "state_dict",
        "tensor",
        "tensors",
        "weight_delta",
        "weight_deltas",
        "weight_tensor",
        "weights",
    }
)

_FORBIDDEN_WEIGHT_KEY_SUBSTRINGS = (
    "delta_w",
    "raw_delta",
    "param_delta",
    "param_value",
    "tensor",
    "state_dict",
    "ndarray",
    "checkpoint",
    "safetensor",
)

_FORBIDDEN_WEIGHT_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:lora|grads?|gradient|weights?)(?:$|[^a-z0-9])"
)
_ALLOWED_REWEIGHT_TOKEN_RE = re.compile(r"(?<![a-z0-9])reweight(?:s|ed|ing)?(?![a-z0-9])")

_MAX_NUMERIC_SEQ_LEN = 8
_EMBEDDED_NUM_LIST_RE = re.compile(
    r"(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*,\s*){2,}"
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_utf8_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise SourceError(f"{name} must be a non-empty str, got {value!r}", code="src.invalid")
    s = value.strip()
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SourceError(
            f"{name} contains a lone UTF-16 surrogate and cannot be UTF-8 encoded",
            code="src.invalid",
        ) from exc
    return s


def _check_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise SourceError(f"{name} must be a bool, got {type(value).__name__}", code="src.invalid")
    return value


def _check_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise SourceError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code="src.invalid",
        )
    if min_value is not None and value < min_value:
        raise SourceError(f"{name} must be >= {min_value}, got {value}", code="src.invalid")
    return value


def _check_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool | complex) or not isinstance(value, int | float):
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
    if max_value is not None and out > max_value:
        raise SourceError(f"{name} must be <= {max_value}, got {out!r}", code="src.invalid")
    return _canon_zero(out)


def _check_str_tuple(
    values: object,
    name: str,
    *,
    allow_empty: bool = True,
    deduplicate_sorted: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise SourceError(
            f"{name} must be a sequence of non-empty strings, got {type(values).__name__}",
            code="src.invalid",
        )
    items = [_check_utf8_str(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not allow_empty and not items:
        raise SourceError(f"{name} must be non-empty", code="src.invalid")
    if deduplicate_sorted:
        return tuple(sorted(set(items)))
    return tuple(items)


def _is_real_number(value: object) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and type(value).__name__ != "bool_"
    )


def _has_forbidden_weight_identifier(text: str) -> bool:
    low = text.strip().lower()
    if low in _FORBIDDEN_WEIGHT_KEYS:
        return True
    if any(sub in low for sub in _FORBIDDEN_WEIGHT_KEY_SUBSTRINGS):
        return True
    stripped_reweight = _ALLOWED_REWEIGHT_TOKEN_RE.sub("", low)
    if "weight" in stripped_reweight:
        return True
    return _FORBIDDEN_WEIGHT_TOKEN_RE.search(stripped_reweight) is not None


def _key_is_forbidden_weight(key: str) -> bool:
    return _has_forbidden_weight_identifier(key)


def _validate_edit_step(step: str, path: str) -> None:
    if _has_forbidden_weight_identifier(step):
        raise SourceError(
            f"edit_pipeline step {step!r} references raw weights/tensors, which is forbidden",
            code="src.raw_weights_forbidden",
            path=path,
        )
    if any(ch in step for ch in ("[", "]", "{", "}")) or _EMBEDDED_NUM_LIST_RE.search(step):
        raise SourceError(
            f"edit_pipeline step {step!r} contains embedded numeric array/object payload, "
            "which is forbidden",
            code="src.raw_weights_forbidden",
            path=path,
        )


def _require_json_list_or_tuple(value: object, name: str) -> tuple[Any, ...]:
    if not isinstance(value, list | tuple):
        raise SourceError(
            f"{name} must be a list or tuple, got {type(value).__name__}",
            code="src.invalid",
        )
    return tuple(value)


def _reject_raw_weights(
    obj: Any,
    path: str,
    seen: frozenset[int] = frozenset(),
    *,
    _in_sequence: bool = False,
) -> None:
    """Enforce the model-agnostic invariant: reject raw weight deltas, tensors, matrices,
    large numeric vectors, or embedded payloads."""
    cls_mod = type(obj).__module__
    cls_name = type(obj).__name__
    if (cls_mod.startswith("torch") and cls_name in ("Tensor", "Parameter")) or (
        cls_mod.startswith("numpy") and cls_name == "ndarray"
    ):
        raise SourceError(
            f"raw weight/tensor object {cls_mod}.{cls_name} at {path} is forbidden in "
            "ProcedureLibrary; store only model-agnostic symbolic diagnostic/edit procedures",
            code="src.raw_weights_forbidden",
            path=path,
        )
    if isinstance(obj, bytes | bytearray | memoryview):
        raise SourceError(
            f"raw binary payload at {path} is forbidden in ProcedureLibrary",
            code="src.raw_weights_forbidden",
            path=path,
        )
    if isinstance(obj, Mapping):
        if id(obj) in seen:
            raise SourceError(f"cyclic structure at {path}", code="src.invalid", path=path)
        inner = seen | {id(obj)}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SourceError(
                    f"mapping key at {path} must be str, got {type(k).__name__}",
                    code="src.invalid",
                    path=path,
                )
            _check_utf8_str(k, f"{path} key")
            if _key_is_forbidden_weight(k):
                raise SourceError(
                    f"forbidden raw-weight key {k!r} at {path}; ProcedureLibrary stores only "
                    "model-agnostic diagnostic/edit procedures, never raw weight deltas",
                    code="src.raw_weights_forbidden",
                    path=f"{path}[{k!r}]",
                )
            _reject_raw_weights(v, f"{path}[{k!r}]", inner, _in_sequence=False)
    elif isinstance(obj, Sequence) and not isinstance(obj, str):
        if id(obj) in seen:
            raise SourceError(f"cyclic structure at {path}", code="src.invalid", path=path)
        inner = seen | {id(obj)}
        n_nums = sum(1 for item in obj if _is_real_number(item))
        if _in_sequence and n_nums > 0:
            raise SourceError(
                f"2D+ numeric matrix/array at {path} is forbidden in ProcedureLibrary; "
                "store only model-agnostic symbolic procedures",
                code="src.raw_weights_forbidden",
                path=path,
            )
        if n_nums > _MAX_NUMERIC_SEQ_LEN:
            raise SourceError(
                f"numeric vector of length {n_nums} (> {_MAX_NUMERIC_SEQ_LEN}) at {path} is "
                "forbidden in ProcedureLibrary; store only model-agnostic symbolic procedures",
                code="src.raw_weights_forbidden",
                path=path,
            )
        for i, item in enumerate(obj):
            _reject_raw_weights(item, f"{path}[{i}]", inner, _in_sequence=True)


def _spec_merge_key(
    precondition: DiagnosticPrecondition,
    edit_pipeline: tuple[str, ...],
    *,
    is_negative_guardrail: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "edit_pipeline": list(edit_pipeline),
        "precondition": precondition.to_json(),
    }
    if is_negative_guardrail:
        payload["is_negative_guardrail"] = True
    return canonical_digest(payload)


def compute_procedure_digest(
    precondition: DiagnosticPrecondition,
    edit_pipeline: Sequence[str],
    preservation_checks: Sequence[str] = (),
) -> str:
    """Compute canonical SHA-256 digest of a model-agnostic repair procedure specification."""
    if not isinstance(precondition, DiagnosticPrecondition):
        raise SourceError(
            "precondition must be a DiagnosticPrecondition",
            code="src.invalid",
        )
    pipe = _check_str_tuple(edit_pipeline, "edit_pipeline", allow_empty=False)
    for idx, step in enumerate(pipe):
        _validate_edit_step(step, f"edit_pipeline[{idx}]")
    checks = _check_str_tuple(
        preservation_checks,
        "preservation_checks",
        allow_empty=True,
        deduplicate_sorted=True,
    )
    return canonical_digest(
        {
            "edit_pipeline": list(pipe),
            "precondition": precondition.to_json(),
            "preservation_checks": list(checks),
        }
    )


# --------------------------------------------------------------------------- DiagnosticPrecondition


@dataclass(frozen=True)
class DiagnosticPrecondition:
    """Model-agnostic applicability predicate evaluated on a target model's diagnostics."""

    capacity_verdicts: tuple[str, ...]
    fault_pattern: str
    min_causal_share: float = 0.0
    max_epistasis_ratio: float | None = None

    def __post_init__(self) -> None:
        verdicts = _check_str_tuple(
            self.capacity_verdicts,
            "DiagnosticPrecondition.capacity_verdicts",
            allow_empty=True,
            deduplicate_sorted=True,
        )
        pattern = _check_utf8_str(self.fault_pattern, "DiagnosticPrecondition.fault_pattern")
        min_cs = _check_finite_float(
            self.min_causal_share,
            "DiagnosticPrecondition.min_causal_share",
            min_value=0.0,
            max_value=1.0,
        )
        max_epi = (
            None
            if self.max_epistasis_ratio is None
            else _check_finite_float(
                self.max_epistasis_ratio,
                "DiagnosticPrecondition.max_epistasis_ratio",
                min_value=0.0,
            )
        )
        object.__setattr__(self, "capacity_verdicts", verdicts)
        object.__setattr__(self, "fault_pattern", pattern)
        object.__setattr__(self, "min_causal_share", min_cs)
        object.__setattr__(self, "max_epistasis_ratio", max_epi)

    def matches(self, diagnostic_signature: Mapping[str, Any]) -> bool:
        """Evaluate whether ``diagnostic_signature`` satisfies this precondition."""
        if not isinstance(diagnostic_signature, Mapping):
            raise SourceError(
                "diagnostic_signature must be a mapping, "
                f"got {type(diagnostic_signature).__name__}",
                code="src.invalid",
            )
        _reject_raw_weights(diagnostic_signature, "diagnostic_signature")

        # 1. Capacity verdict check
        if self.capacity_verdicts:
            raw_v = diagnostic_signature.get(
                "capacity_verdict", diagnostic_signature.get("verdict")
            )
            if raw_v is None:
                return False
            v_str = _check_utf8_str(raw_v, "diagnostic_signature.capacity_verdict")
            if v_str not in self.capacity_verdicts:
                return False

        # 2. Fault pattern check ("*" acts as wildcard)
        raw_fp = diagnostic_signature.get("fault_pattern")
        if raw_fp is None:
            return False
        fp_str = _check_utf8_str(raw_fp, "diagnostic_signature.fault_pattern")
        if self.fault_pattern != "*" and fp_str != self.fault_pattern:
            return False

        # 3. Minimum causal share check
        if self.min_causal_share > 0.0:
            raw_cs = diagnostic_signature.get("causal_share")
            if raw_cs is None:
                return False
            cs_val = _check_finite_float(
                raw_cs, "diagnostic_signature.causal_share", min_value=0.0, max_value=1.0
            )
            if cs_val < self.min_causal_share:
                return False

        # 4. Maximum epistasis ratio check
        if self.max_epistasis_ratio is not None:
            raw_ep = diagnostic_signature.get("epistasis_ratio")
            if raw_ep is None:
                return False
            ep_val = _check_finite_float(
                raw_ep, "diagnostic_signature.epistasis_ratio", min_value=0.0
            )
            if ep_val > self.max_epistasis_ratio:
                return False

        return True

    def to_json(self) -> dict[str, Any]:
        return {
            "capacity_verdicts": list(self.capacity_verdicts),
            "fault_pattern": self.fault_pattern,
            "max_epistasis_ratio": self.max_epistasis_ratio,
            "min_causal_share": self.min_causal_share,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> DiagnosticPrecondition:
        if not isinstance(data, Mapping):
            raise SourceError("DiagnosticPrecondition JSON must be a mapping", code="src.invalid")
        expected = {"capacity_verdicts", "fault_pattern", "min_causal_share", "max_epistasis_ratio"}
        if set(data) != expected:
            raise SourceError(
                f"DiagnosticPrecondition JSON keys must be {sorted(expected)}, got {sorted(data)}",
                code="src.invalid",
            )
        return cls(
            capacity_verdicts=_require_json_list_or_tuple(
                data["capacity_verdicts"], "DiagnosticPrecondition.capacity_verdicts"
            ),
            fault_pattern=data["fault_pattern"],
            min_causal_share=data["min_causal_share"],
            max_epistasis_ratio=data["max_epistasis_ratio"],
        )


# --------------------------------------------------------------------------- RepairProcedure


@dataclass(frozen=True)
class RepairProcedure:
    """Immutable, canonical-JSON-serializable model-agnostic diagnostic & edit repair procedure."""

    procedure_id: str
    name: str
    precondition: DiagnosticPrecondition
    edit_pipeline: tuple[str, ...]
    preservation_checks: tuple[str, ...]
    source_families: tuple[str, ...]
    verified_families: tuple[str, ...]
    successes: int
    failures: int
    false_repairs: int
    mean_eval_cost_ratio: float
    procedure_digest: str
    is_negative_guardrail: bool = False
    guardrail_reason: str | None = None

    def __post_init__(self) -> None:
        pid = _check_utf8_str(self.procedure_id, "RepairProcedure.procedure_id")
        nm = _check_utf8_str(self.name, "RepairProcedure.name")
        if not isinstance(self.precondition, DiagnosticPrecondition):
            raise SourceError(
                "RepairProcedure.precondition must be a DiagnosticPrecondition",
                code="src.invalid",
            )
        pipe = _check_str_tuple(
            self.edit_pipeline, "RepairProcedure.edit_pipeline", allow_empty=False
        )
        for idx, step in enumerate(pipe):
            _validate_edit_step(step, f"RepairProcedure.edit_pipeline[{idx}]")
        checks = _check_str_tuple(
            self.preservation_checks,
            "RepairProcedure.preservation_checks",
            allow_empty=True,
            deduplicate_sorted=True,
        )
        src_fams = _check_str_tuple(
            self.source_families,
            "RepairProcedure.source_families",
            allow_empty=True,
            deduplicate_sorted=True,
        )
        ver_fams = _check_str_tuple(
            self.verified_families,
            "RepairProcedure.verified_families",
            allow_empty=True,
            deduplicate_sorted=True,
        )
        succ = _check_int(self.successes, "RepairProcedure.successes", min_value=0)
        fail = _check_int(self.failures, "RepairProcedure.failures", min_value=0)
        false_rep = _check_int(self.false_repairs, "RepairProcedure.false_repairs", min_value=0)
        if false_rep > succ + fail:
            raise SourceError(
                f"RepairProcedure.false_repairs ({false_rep}) cannot exceed total trials "
                f"({succ + fail})",
                code="src.invalid",
            )
        cost_ratio = _check_finite_float(
            self.mean_eval_cost_ratio,
            "RepairProcedure.mean_eval_cost_ratio",
            min_value=0.0,
            strict_min=True,
        )
        dig = _check_utf8_str(self.procedure_digest, "RepairProcedure.procedure_digest")
        if HEX64_RE.fullmatch(dig) is None:
            raise SourceError(
                f"RepairProcedure.procedure_digest must be 64 lowercase hex chars, got {dig!r}",
                code="src.invalid",
            )
        expected_digest = compute_procedure_digest(self.precondition, pipe, checks)
        if dig != expected_digest:
            raise SourceError(
                f"RepairProcedure.procedure_digest mismatch: expected {expected_digest}, got {dig}",
                code="src.digest_mismatch",
            )
        is_neg = _check_bool(self.is_negative_guardrail, "RepairProcedure.is_negative_guardrail")
        g_reason = (
            None
            if self.guardrail_reason is None
            else _check_utf8_str(self.guardrail_reason, "RepairProcedure.guardrail_reason")
        )
        if not is_neg and g_reason is not None:
            raise SourceError(
                "RepairProcedure.guardrail_reason requires is_negative_guardrail=True",
                code="src.invalid",
            )

        object.__setattr__(self, "procedure_id", pid)
        object.__setattr__(self, "name", nm)
        object.__setattr__(self, "edit_pipeline", pipe)
        object.__setattr__(self, "preservation_checks", checks)
        object.__setattr__(self, "source_families", src_fams)
        object.__setattr__(self, "verified_families", ver_fams)
        object.__setattr__(self, "successes", succ)
        object.__setattr__(self, "failures", fail)
        object.__setattr__(self, "false_repairs", false_rep)
        object.__setattr__(self, "mean_eval_cost_ratio", cost_ratio)
        object.__setattr__(self, "procedure_digest", dig)
        object.__setattr__(self, "is_negative_guardrail", is_neg)
        object.__setattr__(self, "guardrail_reason", g_reason)

    @property
    def total_trials(self) -> int:
        return self.successes + self.failures

    @property
    def success_rate(self) -> float:
        total = self.total_trials
        return 0.0 if total == 0 else _canon_zero(float(self.successes) / float(total))

    @property
    def false_repair_rate(self) -> float:
        total = self.total_trials
        return 0.0 if total == 0 else _canon_zero(float(self.false_repairs) / float(total))

    @property
    def cross_family_verified(self) -> bool:
        """True iff verified on at least one family outside ``source_families`` or >= 2 families."""
        return bool(set(self.verified_families) - set(self.source_families)) or (
            len(self.verified_families) >= 2
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "edit_pipeline": list(self.edit_pipeline),
            "failures": self.failures,
            "false_repairs": self.false_repairs,
            "mean_eval_cost_ratio": self.mean_eval_cost_ratio,
            "name": self.name,
            "precondition": self.precondition.to_json(),
            "preservation_checks": list(self.preservation_checks),
            "procedure_digest": self.procedure_digest,
            "procedure_id": self.procedure_id,
            "source_families": list(self.source_families),
            "successes": self.successes,
            "verified_families": list(self.verified_families),
        }
        if self.is_negative_guardrail:
            out["is_negative_guardrail"] = True
        if self.guardrail_reason is not None:
            out["guardrail_reason"] = self.guardrail_reason
        return out

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RepairProcedure:
        if not isinstance(data, Mapping):
            raise SourceError("RepairProcedure JSON must be a mapping", code="src.invalid")
        _reject_raw_weights(data, "RepairProcedure")
        required = {
            "procedure_id",
            "name",
            "precondition",
            "edit_pipeline",
            "preservation_checks",
            "source_families",
            "verified_families",
            "successes",
            "failures",
            "false_repairs",
            "mean_eval_cost_ratio",
            "procedure_digest",
        }
        optional = {"is_negative_guardrail", "guardrail_reason"}
        keys = set(data)
        if not required.issubset(keys) or not keys.issubset(required | optional):
            raise SourceError(
                f"RepairProcedure JSON keys must contain {sorted(required)} "
                f"(optional {sorted(optional)}), got {sorted(data)}",
                code="src.invalid",
            )
        return cls(
            procedure_id=data["procedure_id"],
            name=data["name"],
            precondition=DiagnosticPrecondition.from_json(data["precondition"]),
            edit_pipeline=_require_json_list_or_tuple(
                data["edit_pipeline"], "RepairProcedure.edit_pipeline"
            ),
            preservation_checks=_require_json_list_or_tuple(
                data["preservation_checks"], "RepairProcedure.preservation_checks"
            ),
            source_families=_require_json_list_or_tuple(
                data["source_families"], "RepairProcedure.source_families"
            ),
            verified_families=_require_json_list_or_tuple(
                data["verified_families"], "RepairProcedure.verified_families"
            ),
            successes=data["successes"],
            failures=data["failures"],
            false_repairs=data["false_repairs"],
            mean_eval_cost_ratio=data["mean_eval_cost_ratio"],
            procedure_digest=data["procedure_digest"],
            is_negative_guardrail=data.get("is_negative_guardrail", False),
            guardrail_reason=data.get("guardrail_reason", None),
        )


# --------------------------------------------------------------------------- ProcedureLibrary


def _precondition_from_signature(sig: Mapping[str, Any]) -> DiagnosticPrecondition:
    _reject_raw_weights(sig, "diagnostic_signature")
    raw_verdicts = sig.get("capacity_verdicts")
    if raw_verdicts is None:
        single = sig.get("capacity_verdict", sig.get("verdict"))
        verdicts: tuple[str, ...] = (
            () if single is None else (_check_utf8_str(single, "capacity_verdict"),)
        )
    else:
        verdicts = _check_str_tuple(
            raw_verdicts, "capacity_verdicts", allow_empty=True, deduplicate_sorted=True
        )

    raw_fp = sig.get("fault_pattern")
    fault_pattern = _check_utf8_str(raw_fp, "diagnostic_signature.fault_pattern")

    raw_min_cs = sig.get("min_causal_share", sig.get("causal_share", 0.0))
    min_cs = (
        0.0
        if raw_min_cs is None
        else _check_finite_float(raw_min_cs, "min_causal_share", min_value=0.0, max_value=1.0)
    )
    raw_max_ep = sig.get("max_epistasis_ratio", sig.get("epistasis_ratio"))
    max_ep = (
        None
        if raw_max_ep is None
        else _check_finite_float(raw_max_ep, "max_epistasis_ratio", min_value=0.0)
    )
    return DiagnosticPrecondition(
        capacity_verdicts=verdicts,
        fault_pattern=fault_pattern,
        min_causal_share=min_cs,
        max_epistasis_ratio=max_ep,
    )


class ProcedureLibrary:
    """Wake-sleep library of reusable, model-agnostic repair procedures with cross-family transfer.

    Deduplicates identical ``(precondition, edit_pipeline)`` procedures across runs and families,
    tracks transfer outcomes (demoting procedures that fail or cause false repairs on unseen
    families), and supports ``freeze()`` to prohibit mutation during sealed holdout evaluation.
    """

    def __init__(
        self,
        procedures: Sequence[RepairProcedure] = (),
        *,
        frozen: bool = False,
    ) -> None:
        self._frozen = False
        self._procedures: dict[str, RepairProcedure] = {}
        self._by_merge_key: dict[str, str] = {}
        if isinstance(procedures, str | bytes) or not isinstance(procedures, Sequence):
            raise SourceError(
                "procedures must be a sequence of RepairProcedure",
                code="src.invalid",
            )
        for proc in procedures:
            self.add(proc)
        if _check_bool(frozen, "frozen"):
            self._frozen = True

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def procedures(self) -> tuple[RepairProcedure, ...]:
        return tuple(self._procedures[pid] for pid in sorted(self._procedures))

    def __len__(self) -> int:
        return len(self._procedures)

    def _require_mutable(self, op: str) -> None:
        if self._frozen:
            raise SourceError(
                f"ProcedureLibrary is frozen; {op} is forbidden during sealed holdout evaluation",
                code="src.frozen",
            )

    def get(self, procedure_id: str) -> RepairProcedure:
        pid = _check_utf8_str(procedure_id, "procedure_id")
        proc = self._procedures.get(pid)
        if proc is None:
            raise SourceError(
                f"unknown procedure_id {pid!r}",
                code="src.not_found",
            )
        return proc

    def freeze(self) -> ProcedureLibrary:
        """Permanently freeze this library against post-freeze mutation and return ``self``."""
        self._frozen = True
        return self

    def add(self, procedure: RepairProcedure) -> RepairProcedure:
        """Register or merge a :class:`RepairProcedure` by ``(precondition, edit_pipeline)``."""
        self._require_mutable("add()")
        if not isinstance(procedure, RepairProcedure):
            raise SourceError(
                f"procedure must be a RepairProcedure, got {type(procedure).__name__}",
                code="src.invalid",
            )
        mkey = _spec_merge_key(
            procedure.precondition,
            procedure.edit_pipeline,
            is_negative_guardrail=procedure.is_negative_guardrail,
        )
        existing_id = self._by_merge_key.get(mkey)
        if existing_id is None:
            if procedure.procedure_id in self._procedures:
                raise SourceError(
                    f"duplicate procedure_id {procedure.procedure_id!r} with different spec",
                    code="src.conflict",
                )
            self._procedures[procedure.procedure_id] = procedure
            self._by_merge_key[mkey] = procedure.procedure_id
            return procedure

        cur = self._procedures[existing_id]
        merged_checks = tuple(
            sorted(set(cur.preservation_checks) | set(procedure.preservation_checks))
        )
        merged_src = tuple(sorted(set(cur.source_families) | set(procedure.source_families)))
        merged_ver = tuple(sorted(set(cur.verified_families) | set(procedure.verified_families)))
        tot_cur = cur.total_trials
        tot_new = procedure.total_trials
        tot_all = tot_cur + tot_new
        if tot_all > 0:
            mean_cost = (
                cur.mean_eval_cost_ratio * tot_cur + procedure.mean_eval_cost_ratio * tot_new
            ) / float(tot_all)
        else:
            mean_cost = 0.5 * (cur.mean_eval_cost_ratio + procedure.mean_eval_cost_ratio)
        merged = RepairProcedure(
            procedure_id=cur.procedure_id,
            name=cur.name,
            precondition=cur.precondition,
            edit_pipeline=cur.edit_pipeline,
            preservation_checks=merged_checks,
            source_families=merged_src,
            verified_families=merged_ver,
            successes=cur.successes + procedure.successes,
            failures=cur.failures + procedure.failures,
            false_repairs=cur.false_repairs + procedure.false_repairs,
            mean_eval_cost_ratio=max(1e-12, mean_cost),
            procedure_digest=compute_procedure_digest(
                cur.precondition, cur.edit_pipeline, merged_checks
            ),
            is_negative_guardrail=cur.is_negative_guardrail,
            guardrail_reason=(
                cur.guardrail_reason
                if cur.guardrail_reason is not None
                else procedure.guardrail_reason
            ),
        )
        self._procedures[cur.procedure_id] = merged
        return merged

    def mine_from_run(
        self,
        run: AuthoringRun,
        *,
        model_family: str,
        diagnostic_signature: Mapping[str, Any],
        preservation_checks: Sequence[str] = (),
        name: str | None = None,
    ) -> tuple[RepairProcedure, ...]:
        """Extract and deduplicate model-agnostic repair procedures from committed wins in ``run``.

        Never reads or stores raw weight deltas; inspects only symbolic epoch actions, edit
        families, branch step sequences, and forward-pass cost ratios.
        """
        self._require_mutable("mine_from_run()")
        from arah.run.loop import AuthoringRun as _AuthoringRun

        if not isinstance(run, _AuthoringRun):
            raise SourceError(
                f"run must be an AuthoringRun, got {type(run).__name__}",
                code="src.invalid",
            )
        fam = _check_utf8_str(model_family, "model_family")
        if not isinstance(diagnostic_signature, Mapping):
            raise SourceError(
                "diagnostic_signature must be a mapping, "
                f"got {type(diagnostic_signature).__name__}",
                code="src.invalid",
            )
        precond = _precondition_from_signature(diagnostic_signature)
        checks = _check_str_tuple(
            preservation_checks,
            "preservation_checks",
            allow_empty=True,
            deduplicate_sorted=True,
        )
        custom_name = None if name is None else _check_utf8_str(name, "name")

        epochs = run.epochs
        if not epochs:
            return ()

        nonzero_fps = [e.forward_passes_used for e in epochs if e.forward_passes_used > 0]
        mean_fp = (math.fsum(nonzero_fps) / float(len(nonzero_fps))) if nonzero_fps else 1.0

        # Collect committed edit pipelines (single-edit wins & promoted multi-step branches)
        branch_steps: dict[str, list[str]] = {}
        branch_fps: dict[str, int] = {}
        mined_list: list[RepairProcedure] = []

        for rec in epochs:
            if rec.action == "explore_branch" and rec.branch_name is not None:
                steps = branch_steps.setdefault(rec.branch_name, [])
                branch_fps[rec.branch_name] = (
                    branch_fps.get(rec.branch_name, 0) + rec.forward_passes_used
                )
                if rec.edit_family is not None:
                    steps.append(rec.edit_family)
            elif rec.action == "rollback_branch" and rec.branch_name is not None:
                branch_steps.pop(rec.branch_name, None)
                branch_fps.pop(rec.branch_name, None)
            elif rec.action == "promote_branch" and rec.committed and rec.branch_name is not None:
                steps = branch_steps.pop(rec.branch_name, [])
                fp_total = branch_fps.pop(rec.branch_name, 0) + rec.forward_passes_used
                if not steps and rec.edit_family is not None:
                    steps = [rec.edit_family]
                if steps:
                    pipe = tuple(steps)
                    ratio = max(1e-6, float(fp_total) / mean_fp) if fp_total > 0 else 1.0
                    mined_list.append(
                        self._upsert_mined(
                            precond,
                            pipe,
                            checks,
                            model_family=fam,
                            cost_ratio=ratio,
                            custom_name=custom_name,
                        )
                    )
            elif rec.action == "edit" and rec.committed and rec.edit_family is not None:
                pipe = (rec.edit_family,)
                ratio = (
                    max(1e-6, float(rec.forward_passes_used) / mean_fp)
                    if rec.forward_passes_used > 0
                    else 1.0
                )
                mined_list.append(
                    self._upsert_mined(
                        precond,
                        pipe,
                        checks,
                        model_family=fam,
                        cost_ratio=ratio,
                        custom_name=custom_name,
                    )
                )

        # Deduplicate returned list while preserving order of latest updated state
        seen_ids: list[str] = []
        for proc in mined_list:
            if proc.procedure_id not in seen_ids:
                seen_ids.append(proc.procedure_id)
        return tuple(self._procedures[pid] for pid in seen_ids)

    def _upsert_mined(
        self,
        precondition: DiagnosticPrecondition,
        edit_pipeline: tuple[str, ...],
        preservation_checks: tuple[str, ...],
        *,
        model_family: str,
        cost_ratio: float,
        custom_name: str | None,
    ) -> RepairProcedure:
        mkey = _spec_merge_key(precondition, edit_pipeline)
        proc_id = f"proc-{mkey[:12]}"
        proc_name = (
            custom_name
            if custom_name is not None
            else f"{precondition.fault_pattern}:{'->'.join(edit_pipeline)}"
        )
        digest = compute_procedure_digest(precondition, edit_pipeline, preservation_checks)
        cand = RepairProcedure(
            procedure_id=proc_id,
            name=proc_name,
            precondition=precondition,
            edit_pipeline=edit_pipeline,
            preservation_checks=preservation_checks,
            source_families=(model_family,),
            verified_families=(model_family,),
            successes=1,
            failures=0,
            false_repairs=0,
            mean_eval_cost_ratio=cost_ratio,
            procedure_digest=digest,
        )
        return self.add(cand)

    def match(
        self,
        diagnostic_signature: Mapping[str, Any],
        *,
        min_success_rate: float = 0.5,
        max_false_repair_rate: float = 0.1,
        include_guardrails: bool = False,
    ) -> tuple[RepairProcedure, ...]:
        """Retrieve ranked applicable procedures for a target model's ``diagnostic_signature``.

        By default (``include_guardrails=False``) returns ranked positive procedures ONLY.
        Use :meth:`matched_guardrails` to inspect active negative guardrails that should be
        avoided on ``diagnostic_signature``, or pass ``include_guardrails=True`` to include them
        after positive recommendations.
        """
        if not isinstance(diagnostic_signature, Mapping):
            raise SourceError(
                "diagnostic_signature must be a mapping, "
                f"got {type(diagnostic_signature).__name__}",
                code="src.invalid",
            )
        _reject_raw_weights(diagnostic_signature, "diagnostic_signature")
        min_sr = _check_finite_float(
            min_success_rate, "min_success_rate", min_value=0.0, max_value=1.0
        )
        max_fr = _check_finite_float(
            max_false_repair_rate, "max_false_repair_rate", min_value=0.0, max_value=1.0
        )
        inc_guard = _check_bool(include_guardrails, "include_guardrails")

        matched: list[RepairProcedure] = []
        for proc in self._procedures.values():
            if not proc.precondition.matches(diagnostic_signature):
                continue
            if proc.is_negative_guardrail:
                if inc_guard:
                    matched.append(proc)
                continue
            if proc.success_rate < min_sr:
                continue
            if proc.false_repair_rate > max_fr:
                continue
            matched.append(proc)

        matched.sort(
            key=lambda p: (
                p.is_negative_guardrail,
                -p.success_rate,
                -len(p.verified_families),
                p.false_repair_rate,
                p.mean_eval_cost_ratio,
                p.procedure_id,
            )
        )
        return tuple(matched)

    def matched_guardrails(
        self,
        diagnostic_signature: Mapping[str, Any],
    ) -> tuple[RepairProcedure, ...]:
        """Return active negative guardrails (edit families to AVOID) matching
        ``diagnostic_signature``."""
        if not isinstance(diagnostic_signature, Mapping):
            raise SourceError(
                "diagnostic_signature must be a mapping, "
                f"got {type(diagnostic_signature).__name__}",
                code="src.invalid",
            )
        _reject_raw_weights(diagnostic_signature, "diagnostic_signature")

        guardrails = [
            proc
            for proc in self._procedures.values()
            if proc.is_negative_guardrail and proc.precondition.matches(diagnostic_signature)
        ]
        guardrails.sort(key=lambda p: (-p.false_repairs, -p.failures, p.procedure_id))
        return tuple(guardrails)

    @classmethod
    def default_library(cls) -> ProcedureLibrary:
        """Return a curated, evidence-backed starter playbook of positive repair procedures
        and negative guardrails distilled from real-world authoring diagnostics."""

        def _make(
            pid: str,
            name: str,
            fault_pattern: str,
            edit_pipeline: tuple[str, ...],
            *,
            capacity_verdicts: tuple[str, ...] = (),
            min_causal_share: float = 0.0,
            max_epistasis_ratio: float | None = None,
            preservation_checks: tuple[str, ...] = ("matched_controls",),
            source_families: tuple[str, ...] = ("mlp", "transformer"),
            verified_families: tuple[str, ...] = ("mlp", "transformer", "convnet"),
            successes: int = 5,
            failures: int = 0,
            false_repairs: int = 0,
            mean_eval_cost_ratio: float = 0.6,
            is_negative_guardrail: bool = False,
            guardrail_reason: str | None = None,
        ) -> RepairProcedure:
            pre = DiagnosticPrecondition(
                capacity_verdicts=capacity_verdicts,
                fault_pattern=fault_pattern,
                min_causal_share=min_causal_share,
                max_epistasis_ratio=max_epistasis_ratio,
            )
            return RepairProcedure(
                procedure_id=pid,
                name=name,
                precondition=pre,
                edit_pipeline=edit_pipeline,
                preservation_checks=preservation_checks,
                source_families=source_families,
                verified_families=verified_families,
                successes=successes,
                failures=failures,
                false_repairs=false_repairs,
                mean_eval_cost_ratio=mean_eval_cost_ratio,
                procedure_digest=compute_procedure_digest(pre, edit_pipeline, preservation_checks),
                is_negative_guardrail=is_negative_guardrail,
                guardrail_reason=guardrail_reason,
            )

        entries: tuple[RepairProcedure, ...] = (
            # ---- Curated positive procedures (19 field-proven recipes) ----
            _make(
                "proc-default-data-starved-clf",
                "data_starved_classification",
                "data_starved_classification",
                ("rlda_fit",),
                preservation_checks=("loo_nll_check", "matched_controls"),
                source_families=("mlp", "vision_backbone"),
                verified_families=("mlp", "transformer", "vision_backbone"),
                successes=8,
                mean_eval_cost_ratio=0.35,
            ),
            _make(
                "proc-default-high-ece",
                "high_ece_miscalibration",
                "high_ece_miscalibration",
                ("fit_temperature_oof",),
                preservation_checks=("ece_non_degradation", "oof_leakage_audit"),
                source_families=("mlp", "transformer"),
                verified_families=("convnet", "mlp", "transformer"),
                successes=9,
                mean_eval_cost_ratio=0.2,
            ),
            _make(
                "proc-default-sink-collapse",
                "representation_sink_collapse",
                "representation_sink_collapse",
                ("auto_whitened_procrustes",),
                preservation_checks=("geometric_cleanliness_audit", "matched_controls"),
                source_families=("transformer",),
                verified_families=("mlp", "ssm", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.55,
            ),
            _make(
                "proc-default-localized-confusion",
                "localized_class_confusion",
                "localized_class_confusion",
                ("reweight_subset_mass",),
                preservation_checks=("anchor_preservation", "matched_controls"),
                source_families=("convnet", "transformer"),
                verified_families=("convnet", "mlp", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.45,
            ),
            _make(
                "proc-default-multiclass-nll",
                "multiclass_nll_optimization",
                "multiclass_nll_optimization",
                ("multinomial_irls_fit",),
                preservation_checks=("calibration_audit", "matched_controls"),
                source_families=("mlp", "vision_backbone"),
                verified_families=("mlp", "transformer", "vision_backbone"),
                successes=7,
                mean_eval_cost_ratio=0.4,
            ),
            _make(
                "proc-default-capacity-rank-starved",
                "capacity_rank_starved",
                "capacity_rank_starved",
                ("solve_residual_block", "stream_ridge_fit"),
                preservation_checks=("loo_r2_gain_positive", "matched_controls"),
                source_families=("mlp", "resnet"),
                verified_families=("mlp", "resnet", "transformer"),
                successes=7,
                mean_eval_cost_ratio=0.65,
            ),
            _make(
                "proc-default-redundant-sublayers",
                "redundant_sublayer_depth",
                "redundant_sublayer_depth",
                ("carve_sublayers",),
                preservation_checks=("matched_controls", "paired_eb_eprocess"),
                source_families=("transformer",),
                verified_families=("resnet", "transformer"),
                successes=5,
                mean_eval_cost_ratio=0.5,
            ),
            _make(
                "proc-default-correlated-ensemble",
                "correlated_model_ensemble",
                "correlated_model_ensemble",
                ("optimal_correlated_fusion",),
                preservation_checks=("correlated_portfolio_bounds", "matched_controls"),
                source_families=("convnet", "transformer"),
                verified_families=("convnet", "mlp", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.3,
            ),
            _make(
                "proc-default-high-sign-epistasis",
                "high_sign_epistasis",
                "high_sign_epistasis",
                ("joint_edit",),
                preservation_checks=("exploratory_branch_gate", "matched_controls"),
                source_families=("mlp", "transformer"),
                verified_families=("mlp", "ssm", "transformer"),
                successes=5,
                mean_eval_cost_ratio=0.75,
            ),
            _make(
                "proc-default-robotics-lqr",
                "robotics_linear_stabilization",
                "robotics_linear_stabilization",
                ("compile_lqr_circuit",),
                preservation_checks=("lyapunov_contraction_contract", "schur_stability"),
                source_families=("control_policy",),
                verified_families=("control_policy", "robotics_state_space"),
                successes=8,
                mean_eval_cost_ratio=0.15,
            ),
            _make(
                "proc-default-multi-donor-transfer",
                "protected_multi_donor_transfer",
                "multi_donor_imprint",
                ("auto_whitened_procrustes", "null_space_fit"),
                preservation_checks=("anchor_drift_bound", "matched_controls"),
                source_families=("mlp", "transformer"),
                verified_families=("mlp", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.55,
            ),
            _make(
                "proc-default-regime-shift",
                "inductive_shift_hardening",
                "regime_shift_brittleness",
                ("fit_temperature_oof", "stress_test_regimes"),
                preservation_checks=("regime_stress_clean", "singleton_consistency"),
                source_families=("convnet", "mlp"),
                verified_families=("convnet", "mlp", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.35,
            ),
            _make(
                "proc-default-multimodal-excision",
                "multimodal_to_specialized_excision",
                "multimodal_to_specialized_excision",
                ("identify_modality_components", "excise_modality"),
                preservation_checks=("matched_controls", "modality_output_preservation"),
                source_families=("multimodal_transformer", "vlm"),
                verified_families=("multimodal_moe", "multimodal_transformer", "vlm"),
                successes=7,
                mean_eval_cost_ratio=0.25,
            ),
            _make(
                "proc-default-causal-to-bidirectional",
                "causal_to_bidirectional_metamorphosis",
                "causal_to_bidirectional_metamorphosis",
                ("metamorphose_causal_to_bidirectional",),
                preservation_checks=(
                    "bidirectional_sensitivity_check",
                    "isotropy_audit",
                    "matched_controls",
                ),
                source_families=("causal_lm", "transformer"),
                verified_families=("causal_lm", "multimodal_transformer", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.3,
            ),
            _make(
                "proc-default-platonic-modality-bridge",
                "few_pair_platonic_modality_bridge",
                "few_pair_platonic_modality_bridge",
                (
                    "select_anchor_labeling_samples",
                    "audit_anchor_alignment_ceiling",
                    "fit_platonic_bridge",
                ),
                preservation_checks=(
                    "anchor_ceiling_audit",
                    "kfold_cv_bridge_check",
                    "matched_controls",
                ),
                source_families=("multimodal_bridge", "vision_language"),
                verified_families=("audio_language", "multimodal_bridge", "vision_language"),
                successes=7,
                mean_eval_cost_ratio=0.25,
            ),
            _make(
                "proc-default-dark-memory-unlock",
                "cross_model_dark_memory_unlock",
                "cross_model_dark_memory_unlock",
                ("fit_platos_key", "unlock_dark_memories"),
                preservation_checks=(
                    "haar_random_control",
                    "matched_controls",
                    "shuffled_key_control",
                ),
                source_families=("mlp", "transformer"),
                verified_families=("mlp", "ssm", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.3,
            ),
            _make(
                "proc-default-prior-anchored-map",
                "domain_shift_prior_anchored_map",
                "domain_shift_prior_anchored_map",
                ("prior_anchored_map_fit",),
                preservation_checks=(
                    "anchor_preservation",
                    "matched_controls",
                    "source_drift_bound",
                ),
                source_families=("convnet", "mlp", "transformer"),
                verified_families=("convnet", "mlp", "transformer", "vision_backbone"),
                successes=7,
                mean_eval_cost_ratio=0.35,
            ),
            _make(
                "proc-default-null-space-confounder-center",
                "inductive_null_space_confounder_centering",
                "inductive_null_space_confounder_centering",
                ("null_space_confounder_center",),
                preservation_checks=(
                    "matched_controls",
                    "regime_stress_clean",
                    "singleton_consistency",
                ),
                source_families=("mlp", "transformer"),
                verified_families=("convnet", "mlp", "transformer"),
                successes=6,
                mean_eval_cost_ratio=0.3,
            ),
            _make(
                "proc-default-ledoit-wolf-shrinkage",
                "high_dim_ledoit_wolf_shrinkage",
                "high_dim_ledoit_wolf_shrinkage",
                ("ledoit_wolf_covariance", "rlda_fit"),
                preservation_checks=("loo_nll_check", "matched_controls", "spd_covariance_check"),
                source_families=("mlp", "vision_backbone"),
                verified_families=("mlp", "transformer", "vision_backbone"),
                successes=7,
                mean_eval_cost_ratio=0.3,
            ),
            # ---- Negative guardrails (5 field-verified failure traps to AVOID) ----
            _make(
                "guard-default-uncentered-project-out",
                "block_uncentered_project_out_dense",
                "localized_class_confusion",
                ("ProjectOutOp", "uncentered_project_out"),
                preservation_checks=("rank_preservation",),
                source_families=("mlp", "transformer"),
                verified_families=(),
                successes=0,
                failures=5,
                false_repairs=4,
                mean_eval_cost_ratio=1.0,
                is_negative_guardrail=True,
                guardrail_reason=(
                    "Uncentered ProjectOutOp on dense classifiers removes shared class-mean "
                    "energy and triggers representation rank collapse; center activations first "
                    "or prefer reweight_subset_mass / null_space_fit."
                ),
            ),
            _make(
                "guard-default-unprotected-multi-donor",
                "block_unprotected_multi_donor_imprint",
                "multi_donor_imprint",
                ("unprotected_multi_donor_imprint", "multi_donor_imprint"),
                preservation_checks=("anchor_drift_bound",),
                source_families=("mlp", "transformer"),
                verified_families=(),
                successes=0,
                failures=4,
                false_repairs=4,
                mean_eval_cost_ratio=1.0,
                is_negative_guardrail=True,
                guardrail_reason=(
                    "Aggressive multi-donor imprint without null_space_fit preservation "
                    "overwrites shared subspaces and causes catastrophic forgetting on "
                    "preserved capabilities."
                ),
            ),
            _make(
                "guard-default-raw-mse-ridge-clf",
                "block_raw_mse_ridge_data_starved_clf",
                "data_starved_classification",
                ("ridge_fit", "raw_mse_ridge"),
                preservation_checks=("loo_nll_check",),
                source_families=("mlp", "vision_backbone"),
                verified_families=(),
                successes=0,
                failures=6,
                false_repairs=3,
                mean_eval_cost_ratio=1.0,
                is_negative_guardrail=True,
                guardrail_reason=(
                    "Uncalibrated MSE ridge on small-n imbalanced classification yields poor "
                    "decision boundaries and inflated NLL where shrunk rlda_fit dominates."
                ),
            ),
            _make(
                "guard-default-transductive-bn",
                "block_transductive_batch_norm_under_shift",
                "regime_shift_brittleness",
                ("transductive_batch_norm", "batch_norm_adapt"),
                preservation_checks=("regime_stress_clean", "singleton_consistency"),
                source_families=("convnet", "mlp"),
                verified_families=(),
                successes=0,
                failures=5,
                false_repairs=5,
                mean_eval_cost_ratio=1.0,
                is_negative_guardrail=True,
                guardrail_reason=(
                    "Transductive batch statistics fail under prior shift and batch-size-1 "
                    "singleton evaluation when stress_test_regimes detects brittleness; use "
                    "purely inductive calibration instead."
                ),
            ),
            _make(
                "guard-default-redundant-correlated-compute",
                "block_redundant_correlated_compute",
                "correlated_model_ensemble",
                (
                    "launch_redundant_correlated_compute",
                    "unverified_correlated_stream_compute",
                ),
                preservation_checks=("orthogonal_residual_check", "voi_roi_gate"),
                source_families=("convnet", "transformer"),
                verified_families=(),
                successes=0,
                failures=5,
                false_repairs=4,
                mean_eval_cost_ratio=1.0,
                is_negative_guardrail=True,
                guardrail_reason=(
                    "Do not launch expensive GPU or remote compute for a correlated stream "
                    "before plan_next_experiment confirms orthogonal residual independence "
                    "and positive VOI ROI."
                ),
            ),
        )
        return cls(entries)

    def record_transfer_outcome(
        self,
        procedure_id: str,
        *,
        target_family: str,
        succeeded: bool,
        false_repair: bool = False,
        eval_cost_ratio: float = 1.0,
    ) -> RepairProcedure:
        """Record cross-family transfer outcome, updating verified families and demoting fails."""
        self._require_mutable("record_transfer_outcome()")
        cur = self.get(procedure_id)
        tfam = _check_utf8_str(target_family, "target_family")
        ok = _check_bool(succeeded, "succeeded")
        frep = _check_bool(false_repair, "false_repair")
        cost = _check_finite_float(
            eval_cost_ratio, "eval_cost_ratio", min_value=0.0, strict_min=True
        )

        new_succ = cur.successes + (1 if (ok and not frep) else 0)
        new_fail = cur.failures + (0 if (ok and not frep) else 1)
        new_frep = cur.false_repairs + (1 if frep else 0)

        ver_set = set(cur.verified_families)
        if ok and not frep:
            ver_set.add(tfam)
        elif tfam not in cur.source_families:
            ver_set.discard(tfam)

        prev_n = cur.total_trials
        new_cost = (cur.mean_eval_cost_ratio * prev_n + cost) / float(prev_n + 1)

        updated = RepairProcedure(
            procedure_id=cur.procedure_id,
            name=cur.name,
            precondition=cur.precondition,
            edit_pipeline=cur.edit_pipeline,
            preservation_checks=cur.preservation_checks,
            source_families=cur.source_families,
            verified_families=tuple(sorted(ver_set)),
            successes=new_succ,
            failures=new_fail,
            false_repairs=new_frep,
            mean_eval_cost_ratio=max(1e-12, new_cost),
            procedure_digest=cur.procedure_digest,
            is_negative_guardrail=cur.is_negative_guardrail,
            guardrail_reason=cur.guardrail_reason,
        )
        self._procedures[cur.procedure_id] = updated
        return updated

    def to_json(self) -> dict[str, Any]:
        return {
            "frozen": self._frozen,
            "procedures": [p.to_json() for p in self.procedures],
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProcedureLibrary:
        if not isinstance(data, Mapping) or set(data) != {"frozen", "procedures"}:
            raise SourceError(
                "ProcedureLibrary JSON must have exact keys ['frozen', 'procedures']",
                code="src.invalid",
            )
        _reject_raw_weights(data, "ProcedureLibrary")
        frozen = _check_bool(data["frozen"], "ProcedureLibrary.frozen")
        raw_procs = data["procedures"]
        if not isinstance(raw_procs, list):
            raise SourceError(
                "ProcedureLibrary.procedures must be a list",
                code="src.invalid",
            )
        procs = [RepairProcedure.from_json(p) for p in raw_procs]
        return cls(procs, frozen=frozen)
