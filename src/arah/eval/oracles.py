"""Split checked evidence descriptors, oracle independence/falsifiability gates, and claim sealing.

This module implements:

1. **Split ``checked`` evidence descriptors** (:class:`SampledEvidence`,
   :class:`ExhaustiveEvidence`, :class:`BoundVerifiedEvidence`, :class:`ModelCheckedEvidence`)
   tagged by :class:`~arah.eval.contracts.EvidenceKind`.
2. **Oracle independence gate** (:func:`check_oracle_independence`): scoped
   ``TorchDispatchMode`` + ``TorchFunctionMode`` byte-overlap tracing (reusing
   :mod:`arah.reach`'s storage-byte layout primitives) plus bounded closure/object-graph
   inspection to detect an oracle reading any byte, view, or pointer of the subject model's
   parameters or buffers. Never installs global hooks.
3. **Oracle falsifiability gate** (:func:`check_oracle_falsifiability`): primary gate that
   snapshots model parameters, applies deterministic seeded mutations (restoring bit-identical
   parameters in ``finally`` even on exceptions), checks baseline pass + determinism, and
   refuses always-pass, always-fail, or weight-insensitive oracles.
4. **Verifier-sealed claim promotion** (:func:`verify_contract_claim`): the sanctioned bridge
   from :mod:`arah.eval` into :meth:`arah.claims.Claim._from_verified`.
"""

from __future__ import annotations

import collections
import contextvars
import ctypes
import functools
import inspect
import math
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from arah.claims import _VERIFIER_TOKEN, Claim, Exactness, Status
from arah.errors import EvalError, OracleError
from arah.eval.contracts import (
    _VERDICT_TOKEN,
    ContractVerdict,
    Counterexample,
    EvidenceKind,
    HardwareEnv,
    _require_bool,
    _require_hex64,
    _require_int,
    _require_keys,
    _require_non_empty_str,
    _require_real,
)
from arah.module import _groups, _loose_tensor_items, _unwrap
from arah.reach import _Layout, _layout, _overlaps
from arah.tensor_id import digest as tensor_digest

__all__ = [
    "DEFAULT_MUTATIONS",
    "BoundVerifiedEvidence",
    "CheckedEvidence",
    "EvidenceKind",
    "ExhaustiveEvidence",
    "FalsifiabilityResult",
    "IndependenceResult",
    "ModelCheckedEvidence",
    "OracleGateReceipt",
    "SampledEvidence",
    "check_oracle_falsifiability",
    "check_oracle_independence",
    "evidence_from_json",
    "run_oracle_gate",
    "verify_contract_claim",
]

DEFAULT_MUTATIONS: tuple[str, ...] = ("zero", "negate", "permute", "scale_10x", "noise")
_SUPPORTED_MUTATIONS = frozenset(DEFAULT_MUTATIONS)

_INDEPENDENCE_LIMITATIONS: tuple[str, ...] = (
    "Python TorchDispatchMode/TorchFunctionMode cannot intercept raw C-extension memory reads "
    "bypassing ATen/Python tensor methods or reads executed on background threads; always pair "
    "with check_oracle_falsifiability as the primary gate.",
)

_STATELESS_INDEPENDENCE_LIMITATIONS: tuple[str, ...] = (
    "stateless_oracle=True fast path skipped runtime TorchDispatchMode/TorchFunctionMode hook "
    "tracing; only static closure/object-graph inspection and check_oracle_falsifiability ran.",
)
_MAX_CLOSURE_DEPTH = 6
_MAX_CLOSURE_NODES = 10_000


# --------------------------------------------------------------------------- Split Evidence Kinds


_SAMPLED_KEYS = frozenset(
    {"kind", "n_samples", "seed", "inputs_digest", "hardware_env", "counterexample"}
)
_EXHAUSTIVE_KEYS = frozenset(
    {"kind", "domain_name", "domain_size", "domain_digest", "hardware_env", "counterexample"}
)
_BOUND_KEYS = frozenset(
    {
        "kind",
        "tool",
        "tool_version",
        "hardware_env",
        "norm",
        "input_domain",
        "sound_bound",
        "receipt_digest",
        "counterexample",
    }
)
_MODEL_CHECKED_KEYS = frozenset(
    {
        "kind",
        "tool",
        "tool_version",
        "property_spec",
        "hardware_env",
        "receipt_digest",
        "counterexample",
    }
)


def _validate_hw_and_ce(hw: object, ce: object, cls_name: str) -> None:
    if not isinstance(hw, HardwareEnv):
        raise EvalError(f"{cls_name}.hardware_env must be a HardwareEnv", code="eval.invalid")
    if ce is not None and not isinstance(ce, Counterexample):
        raise EvalError(
            f"{cls_name}.counterexample must be a Counterexample or None",
            code="eval.invalid",
        )


@dataclass(frozen=True)
class SampledEvidence:
    """Checked evidence from finite sampled test inputs."""

    n_samples: int
    seed: int
    inputs_digest: str
    hardware_env: HardwareEnv
    counterexample: Counterexample | None = None

    def __post_init__(self) -> None:
        _require_int(self.n_samples, "SampledEvidence.n_samples", min_value=1)
        _require_int(self.seed, "SampledEvidence.seed")
        _require_hex64(self.inputs_digest, "SampledEvidence.inputs_digest")
        _validate_hw_and_ce(self.hardware_env, self.counterexample, "SampledEvidence")

    @property
    def kind(self) -> EvidenceKind:
        return EvidenceKind.sampled

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "n_samples": self.n_samples,
            "seed": self.seed,
            "inputs_digest": self.inputs_digest,
            "hardware_env": self.hardware_env.to_json(),
            "counterexample": None
            if self.counterexample is None
            else self.counterexample.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SampledEvidence:
        d = _require_keys(data, _SAMPLED_KEYS, "SampledEvidence")
        if d["kind"] != EvidenceKind.sampled.value:
            raise EvalError(
                f"SampledEvidence kind must be {EvidenceKind.sampled.value!r}, got {d['kind']!r}",
                code="eval.invalid",
            )
        ce = None if d["counterexample"] is None else Counterexample.from_json(d["counterexample"])
        return cls(
            n_samples=d["n_samples"],
            seed=d["seed"],
            inputs_digest=d["inputs_digest"],
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            counterexample=ce,
        )


@dataclass(frozen=True)
class ExhaustiveEvidence:
    """Checked evidence from exhaustive evaluation over an explicitly finite domain."""

    domain_name: str
    domain_size: int
    domain_digest: str
    hardware_env: HardwareEnv
    counterexample: Counterexample | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.domain_name, "ExhaustiveEvidence.domain_name")
        _require_int(self.domain_size, "ExhaustiveEvidence.domain_size", min_value=1)
        _require_hex64(self.domain_digest, "ExhaustiveEvidence.domain_digest")
        _validate_hw_and_ce(self.hardware_env, self.counterexample, "ExhaustiveEvidence")

    @property
    def kind(self) -> EvidenceKind:
        return EvidenceKind.exhaustive

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "domain_name": self.domain_name,
            "domain_size": self.domain_size,
            "domain_digest": self.domain_digest,
            "hardware_env": self.hardware_env.to_json(),
            "counterexample": None
            if self.counterexample is None
            else self.counterexample.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ExhaustiveEvidence:
        d = _require_keys(data, _EXHAUSTIVE_KEYS, "ExhaustiveEvidence")
        if d["kind"] != EvidenceKind.exhaustive.value:
            raise EvalError(
                f"ExhaustiveEvidence kind must be {EvidenceKind.exhaustive.value!r}, "
                f"got {d['kind']!r}",
                code="eval.invalid",
            )
        ce = None if d["counterexample"] is None else Counterexample.from_json(d["counterexample"])
        return cls(
            domain_name=d["domain_name"],
            domain_size=d["domain_size"],
            domain_digest=d["domain_digest"],
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            counterexample=ce,
        )


@dataclass(frozen=True)
class BoundVerifiedEvidence:
    """Checked evidence produced by a sound bound-propagation / formal verifier tool."""

    tool: str
    tool_version: str
    hardware_env: HardwareEnv
    norm: str
    input_domain: str
    sound_bound: float
    receipt_digest: str
    counterexample: Counterexample | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.tool, "BoundVerifiedEvidence.tool")
        _require_non_empty_str(self.tool_version, "BoundVerifiedEvidence.tool_version")
        _require_non_empty_str(self.norm, "BoundVerifiedEvidence.norm")
        _require_non_empty_str(self.input_domain, "BoundVerifiedEvidence.input_domain")
        sb = _require_real(self.sound_bound, "BoundVerifiedEvidence.sound_bound", min_value=0.0)
        object.__setattr__(self, "sound_bound", sb)
        _require_hex64(self.receipt_digest, "BoundVerifiedEvidence.receipt_digest")
        _validate_hw_and_ce(self.hardware_env, self.counterexample, "BoundVerifiedEvidence")

    @property
    def kind(self) -> EvidenceKind:
        return EvidenceKind.bound_verified

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "hardware_env": self.hardware_env.to_json(),
            "norm": self.norm,
            "input_domain": self.input_domain,
            "sound_bound": self.sound_bound,
            "receipt_digest": self.receipt_digest,
            "counterexample": None
            if self.counterexample is None
            else self.counterexample.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> BoundVerifiedEvidence:
        d = _require_keys(data, _BOUND_KEYS, "BoundVerifiedEvidence")
        if d["kind"] != EvidenceKind.bound_verified.value:
            raise EvalError(
                f"BoundVerifiedEvidence kind must be {EvidenceKind.bound_verified.value!r}, "
                f"got {d['kind']!r}",
                code="eval.invalid",
            )
        ce = None if d["counterexample"] is None else Counterexample.from_json(d["counterexample"])
        return cls(
            tool=d["tool"],
            tool_version=d["tool_version"],
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            norm=d["norm"],
            input_domain=d["input_domain"],
            sound_bound=d["sound_bound"],
            receipt_digest=d["receipt_digest"],
            counterexample=ce,
        )


@dataclass(frozen=True)
class ModelCheckedEvidence:
    """Checked evidence from a model checker or proof assistant receipt."""

    tool: str
    tool_version: str
    property_spec: str
    hardware_env: HardwareEnv
    receipt_digest: str
    counterexample: Counterexample | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.tool, "ModelCheckedEvidence.tool")
        _require_non_empty_str(self.tool_version, "ModelCheckedEvidence.tool_version")
        _require_non_empty_str(self.property_spec, "ModelCheckedEvidence.property_spec")
        _require_hex64(self.receipt_digest, "ModelCheckedEvidence.receipt_digest")
        _validate_hw_and_ce(self.hardware_env, self.counterexample, "ModelCheckedEvidence")

    @property
    def kind(self) -> EvidenceKind:
        return EvidenceKind.model_checked

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "property_spec": self.property_spec,
            "hardware_env": self.hardware_env.to_json(),
            "receipt_digest": self.receipt_digest,
            "counterexample": None
            if self.counterexample is None
            else self.counterexample.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModelCheckedEvidence:
        d = _require_keys(data, _MODEL_CHECKED_KEYS, "ModelCheckedEvidence")
        if d["kind"] != EvidenceKind.model_checked.value:
            raise EvalError(
                f"ModelCheckedEvidence kind must be {EvidenceKind.model_checked.value!r}, "
                f"got {d['kind']!r}",
                code="eval.invalid",
            )
        ce = None if d["counterexample"] is None else Counterexample.from_json(d["counterexample"])
        return cls(
            tool=d["tool"],
            tool_version=d["tool_version"],
            property_spec=d["property_spec"],
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            receipt_digest=d["receipt_digest"],
            counterexample=ce,
        )


CheckedEvidence = (
    SampledEvidence | ExhaustiveEvidence | BoundVerifiedEvidence | ModelCheckedEvidence
)


def evidence_from_json(data: Mapping[str, Any]) -> CheckedEvidence:
    """Deserialize any split checked evidence descriptor by its ``kind`` tag."""
    if not isinstance(data, Mapping) or "kind" not in data:
        raise EvalError("evidence JSON must be an object with a 'kind' key", code="eval.invalid")
    kind = data["kind"]
    if kind == EvidenceKind.sampled.value:
        return SampledEvidence.from_json(data)
    if kind == EvidenceKind.exhaustive.value:
        return ExhaustiveEvidence.from_json(data)
    if kind == EvidenceKind.bound_verified.value:
        return BoundVerifiedEvidence.from_json(data)
    if kind == EvidenceKind.model_checked.value:
        return ModelCheckedEvidence.from_json(data)
    raise EvalError(f"unknown evidence kind {kind!r}", code="eval.invalid")


# --------------------------------------------------------------------------- Oracle Gate Results


_ORACLE_GATE_TOKEN = object()
_ALLOW_SEALED_ORACLE_GATE: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_eval_allow_sealed_oracle_gate", default=None
)

_IND_KEYS = frozenset(
    {"independent", "leaked_params", "runtime_leaks", "closure_leaks", "limitations"}
)
_FALS_KEYS = frozenset(
    {
        "falsifiable",
        "baseline_passed",
        "deterministic",
        "detection_rate",
        "min_detection_rate",
        "n_mutations_tested",
        "n_detected",
        "mutation_outcomes",
        "seed",
    }
)
_RECEIPT_KEYS = frozenset({"independence", "falsifiability"})


@dataclass(frozen=True)
class IndependenceResult:
    """Result of :func:`check_oracle_independence`."""

    independent: bool
    leaked_params: tuple[str, ...]
    runtime_leaks: tuple[str, ...]
    closure_leaks: tuple[str, ...]
    limitations: tuple[str, ...] = _INDEPENDENCE_LIMITATIONS
    runtime_traced: bool = True
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_bool(self.independent, "IndependenceResult.independent")
        _require_bool(self.runtime_traced, "IndependenceResult.runtime_traced")
        for attr in ("leaked_params", "runtime_leaks", "closure_leaks", "limitations"):
            val = getattr(self, attr)
            if not isinstance(val, tuple) or any(type(s) is not str for s in val):
                raise EvalError(
                    f"IndependenceResult.{attr} must be a tuple of str",
                    code="eval.invalid",
                )
        if self.independent and (self.leaked_params or self.runtime_leaks or self.closure_leaks):
            raise EvalError(
                "IndependenceResult cannot be independent=True while reporting leaks",
                code="eval.invalid",
            )
        if _ALLOW_SEALED_ORACLE_GATE.get() is _ORACLE_GATE_TOKEN and self.runtime_traced:
            object.__setattr__(self, "_verified_token", _ORACLE_GATE_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_verified_token"] = None
        return state

    @classmethod
    def _from_verified(
        cls,
        *,
        independent: bool,
        leaked_params: tuple[str, ...],
        runtime_leaks: tuple[str, ...],
        closure_leaks: tuple[str, ...],
        limitations: tuple[str, ...] = _INDEPENDENCE_LIMITATIONS,
        runtime_traced: bool = True,
        token: object,
    ) -> IndependenceResult:
        """Build a verifier-sealed independence result (reserved for oracle gate verifiers)."""
        if token is not _ORACLE_GATE_TOKEN:
            raise EvalError(
                "_from_verified requires the oracle gate verifier token; "
                "results are not self-sealable",
                code="eval.invalid",
            )
        reset = _ALLOW_SEALED_ORACLE_GATE.set(_ORACLE_GATE_TOKEN)
        try:
            return cls(
                independent=independent,
                leaked_params=leaked_params,
                runtime_leaks=runtime_leaks,
                closure_leaks=closure_leaks,
                limitations=limitations,
                runtime_traced=runtime_traced,
            )
        finally:
            _ALLOW_SEALED_ORACLE_GATE.reset(reset)

    def to_json(self) -> dict[str, Any]:
        return {
            "independent": self.independent,
            "leaked_params": list(self.leaked_params),
            "runtime_leaks": list(self.runtime_leaks),
            "closure_leaks": list(self.closure_leaks),
            "limitations": list(self.limitations),
            "runtime_traced": self.runtime_traced,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> IndependenceResult:
        if not isinstance(data, Mapping):
            raise EvalError(
                f"IndependenceResult JSON must be an object, got {type(data).__name__}",
                code="eval.invalid",
            )
        keys = set(data)
        allowed = _IND_KEYS | {"runtime_traced"}
        if keys != _IND_KEYS and keys != allowed:
            raise EvalError(
                f"IndependenceResult JSON keys must be {sorted(_IND_KEYS)} "
                "(plus optional 'runtime_traced')",
                code="eval.invalid",
            )
        for k in ("leaked_params", "runtime_leaks", "closure_leaks", "limitations"):
            if not isinstance(data[k], list):
                raise EvalError(f"IndependenceResult.{k} must be a list", code="eval.invalid")
        rt = data.get("runtime_traced", True)
        _require_bool(rt, "IndependenceResult.runtime_traced")
        return cls(
            independent=data["independent"],
            leaked_params=tuple(data["leaked_params"]),
            runtime_leaks=tuple(data["runtime_leaks"]),
            closure_leaks=tuple(data["closure_leaks"]),
            limitations=tuple(data["limitations"]),
            runtime_traced=rt,
        )


@dataclass(frozen=True)
class FalsifiabilityResult:
    """Result of :func:`check_oracle_falsifiability`."""

    falsifiable: bool
    baseline_passed: bool
    deterministic: bool
    detection_rate: float
    min_detection_rate: float
    n_mutations_tested: int
    n_detected: int
    mutation_outcomes: tuple[tuple[str, str], ...]
    seed: int
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_bool(self.falsifiable, "FalsifiabilityResult.falsifiable")
        _require_bool(self.baseline_passed, "FalsifiabilityResult.baseline_passed")
        _require_bool(self.deterministic, "FalsifiabilityResult.deterministic")
        dr = _require_real(
            self.detection_rate, "FalsifiabilityResult.detection_rate", min_value=0.0
        )
        mdr = _require_real(
            self.min_detection_rate,
            "FalsifiabilityResult.min_detection_rate",
            min_value=0.0,
            strict_min=True,
        )
        if dr > 1.0 or mdr > 1.0:
            raise EvalError(
                "FalsifiabilityResult detection rates must be in [0.0, 1.0] "
                "(min_detection_rate in (0.0, 1.0])",
                code="eval.invalid",
            )
        object.__setattr__(self, "detection_rate", dr)
        object.__setattr__(self, "min_detection_rate", mdr)
        _require_int(
            self.n_mutations_tested, "FalsifiabilityResult.n_mutations_tested", min_value=0
        )
        _require_int(self.n_detected, "FalsifiabilityResult.n_detected", min_value=0)
        if self.n_detected > self.n_mutations_tested:
            raise EvalError(
                "FalsifiabilityResult.n_detected cannot exceed n_mutations_tested",
                code="eval.invalid",
            )
        _require_int(self.seed, "FalsifiabilityResult.seed")
        if not isinstance(self.mutation_outcomes, tuple):
            raise EvalError(
                "FalsifiabilityResult.mutation_outcomes must be a tuple of (str, str)",
                code="eval.invalid",
            )
        for pair in self.mutation_outcomes:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or type(pair[0]) is not str
                or not pair[0].strip()
                or pair[1] not in ("detected", "missed", "no_op")
            ):
                raise EvalError(
                    f"invalid mutation outcome entry {pair!r}",
                    code="eval.invalid",
                )
        expected_tested = sum(1 for _m, s in self.mutation_outcomes if s != "no_op")
        expected_detected = sum(1 for _m, s in self.mutation_outcomes if s == "detected")
        if self.n_mutations_tested != expected_tested:
            raise EvalError(
                f"FalsifiabilityResult.n_mutations_tested ({self.n_mutations_tested}) "
                f"does not match non-no_op mutation_outcomes count ({expected_tested})",
                code="eval.invalid",
            )
        if self.n_detected != expected_detected:
            raise EvalError(
                f"FalsifiabilityResult.n_detected ({self.n_detected}) "
                f"does not match detected mutation_outcomes count ({expected_detected})",
                code="eval.invalid",
            )
        if self.n_mutations_tested == 0:
            if dr != 0.0:
                raise EvalError(
                    "FalsifiabilityResult detection_rate must be 0.0 when "
                    f"n_mutations_tested == 0, got {dr}",
                    code="eval.invalid",
                )
        else:
            expected_dr = self.n_detected / self.n_mutations_tested
            if abs(dr - expected_dr) > 1e-15:
                raise EvalError(
                    f"FalsifiabilityResult detection_rate ({dr}) does not match "
                    f"n_detected / n_mutations_tested ({expected_dr})",
                    code="eval.invalid",
                )
        if self.falsifiable:
            if not self.baseline_passed:
                raise EvalError(
                    "FalsifiabilityResult cannot be falsifiable=True when baseline_passed=False",
                    code="eval.invalid",
                )
            if not self.deterministic:
                raise EvalError(
                    "FalsifiabilityResult cannot be falsifiable=True when deterministic=False",
                    code="eval.invalid",
                )
            if self.n_mutations_tested < 1:
                raise EvalError(
                    "FalsifiabilityResult cannot be falsifiable=True with n_mutations_tested < 1",
                    code="eval.invalid",
                )
            expected_dr = self.n_detected / self.n_mutations_tested
            if (
                expected_dr < mdr
                or dr < mdr
                or (mdr == 1.0 and self.n_detected != self.n_mutations_tested)
            ):
                raise EvalError(
                    f"FalsifiabilityResult cannot be falsifiable=True when detection_rate "
                    f"({expected_dr}) < min_detection_rate ({mdr})",
                    code="eval.invalid",
                )
        if _ALLOW_SEALED_ORACLE_GATE.get() is _ORACLE_GATE_TOKEN:
            object.__setattr__(self, "_verified_token", _ORACLE_GATE_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_verified_token"] = None
        return state

    @classmethod
    def _from_verified(
        cls,
        *,
        falsifiable: bool,
        baseline_passed: bool,
        deterministic: bool,
        detection_rate: float,
        min_detection_rate: float,
        n_mutations_tested: int,
        n_detected: int,
        mutation_outcomes: tuple[tuple[str, str], ...],
        seed: int,
        token: object,
    ) -> FalsifiabilityResult:
        """Build a verifier-sealed falsifiability result (reserved for oracle gate verifiers)."""
        if token is not _ORACLE_GATE_TOKEN:
            raise EvalError(
                "_from_verified requires the oracle gate verifier token; "
                "results are not self-sealable",
                code="eval.invalid",
            )
        reset = _ALLOW_SEALED_ORACLE_GATE.set(_ORACLE_GATE_TOKEN)
        try:
            return cls(
                falsifiable=falsifiable,
                baseline_passed=baseline_passed,
                deterministic=deterministic,
                detection_rate=detection_rate,
                min_detection_rate=min_detection_rate,
                n_mutations_tested=n_mutations_tested,
                n_detected=n_detected,
                mutation_outcomes=mutation_outcomes,
                seed=seed,
            )
        finally:
            _ALLOW_SEALED_ORACLE_GATE.reset(reset)

    def to_json(self) -> dict[str, Any]:
        return {
            "falsifiable": self.falsifiable,
            "baseline_passed": self.baseline_passed,
            "deterministic": self.deterministic,
            "detection_rate": self.detection_rate,
            "min_detection_rate": self.min_detection_rate,
            "n_mutations_tested": self.n_mutations_tested,
            "n_detected": self.n_detected,
            "mutation_outcomes": [[m, s] for m, s in self.mutation_outcomes],
            "seed": self.seed,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FalsifiabilityResult:
        d = _require_keys(data, _FALS_KEYS, "FalsifiabilityResult")
        raw_out = d["mutation_outcomes"]
        if not isinstance(raw_out, list) or any(
            not isinstance(p, list) or len(p) != 2 for p in raw_out
        ):
            raise EvalError(
                "FalsifiabilityResult.mutation_outcomes must be a list of [name, status]",
                code="eval.invalid",
            )
        return cls(
            falsifiable=d["falsifiable"],
            baseline_passed=d["baseline_passed"],
            deterministic=d["deterministic"],
            detection_rate=d["detection_rate"],
            min_detection_rate=d["min_detection_rate"],
            n_mutations_tested=d["n_mutations_tested"],
            n_detected=d["n_detected"],
            mutation_outcomes=tuple((p[0], p[1]) for p in raw_out),
            seed=d["seed"],
        )


@dataclass(frozen=True)
class OracleGateReceipt:
    """Combined receipt from running both independence and falsifiability oracle gates."""

    independence: IndependenceResult
    falsifiability: FalsifiabilityResult
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.independence, IndependenceResult):
            raise EvalError(
                "OracleGateReceipt.independence must be an IndependenceResult",
                code="eval.invalid",
            )
        if not isinstance(self.falsifiability, FalsifiabilityResult):
            raise EvalError(
                "OracleGateReceipt.falsifiability must be a FalsifiabilityResult",
                code="eval.invalid",
            )
        if (
            _ALLOW_SEALED_ORACLE_GATE.get() is _ORACLE_GATE_TOKEN
            and self.independence.runtime_traced
            and self.independence._verified_token is _ORACLE_GATE_TOKEN
            and self.falsifiability._verified_token is _ORACLE_GATE_TOKEN
        ):
            object.__setattr__(self, "_verified_token", _ORACLE_GATE_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_verified_token"] = None
        return state

    @classmethod
    def _from_verified(
        cls,
        *,
        independence: IndependenceResult,
        falsifiability: FalsifiabilityResult,
        token: object,
    ) -> OracleGateReceipt:
        """Build a verifier-sealed gate receipt (reserved for oracle gate verifiers)."""
        if token is not _ORACLE_GATE_TOKEN:
            raise EvalError(
                "_from_verified requires the oracle gate verifier token; "
                "receipts are not self-sealable",
                code="eval.invalid",
            )
        if (
            not isinstance(independence, IndependenceResult)
            or not independence.runtime_traced
            or independence._verified_token is not _ORACLE_GATE_TOKEN
        ):
            raise EvalError(
                "OracleGateReceipt._from_verified requires a runtime-traced sealed "
                "IndependenceResult",
                code="eval.unverified",
            )
        if (
            not isinstance(falsifiability, FalsifiabilityResult)
            or falsifiability._verified_token is not _ORACLE_GATE_TOKEN
        ):
            raise EvalError(
                "OracleGateReceipt._from_verified requires a sealed FalsifiabilityResult",
                code="eval.unverified",
            )
        reset = _ALLOW_SEALED_ORACLE_GATE.set(_ORACLE_GATE_TOKEN)
        try:
            return cls(independence=independence, falsifiability=falsifiability)
        finally:
            _ALLOW_SEALED_ORACLE_GATE.reset(reset)

    @property
    def passed(self) -> bool:
        return self.independence.independent and self.falsifiability.falsifiable

    def to_json(self) -> dict[str, Any]:
        return {
            "independence": self.independence.to_json(),
            "falsifiability": self.falsifiability.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> OracleGateReceipt:
        d = _require_keys(data, _RECEIPT_KEYS, "OracleGateReceipt")
        return cls(
            independence=IndependenceResult.from_json(d["independence"]),
            falsifiability=FalsifiabilityResult.from_json(d["falsifiability"]),
        )


# --------------------------------------------------------------------------- input/output helpers


def _normalize_probe_items(inputs: Any) -> list[Any]:
    """Accept a single Tensor/Mapping or a non-empty Sequence of probe items."""
    if isinstance(inputs, torch.Tensor | Mapping):
        return [inputs]
    if isinstance(inputs, str | bytes) or not isinstance(inputs, Sequence):
        raise OracleError(
            "inputs must be a torch.Tensor, Mapping, or non-empty Sequence, "
            f"got {type(inputs).__name__}",
            code="eval.invalid",
        )
    items = list(inputs)
    if not items:
        raise OracleError("inputs must be non-empty", code="eval.invalid")
    return items


def _clone_detached(obj: Any) -> Any:
    """Clone every tensor into fresh detached storage so reading output never aliases weights."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        cloned = tuple(_clone_detached(x) for x in obj)
        if type(obj) is not tuple and hasattr(type(obj), "_fields"):
            make = getattr(type(obj), "_make", None)
            if callable(make):
                return make(cloned)
        return cloned
    if isinstance(obj, list):
        return [_clone_detached(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_detached(v) for k, v in obj.items()}
    return obj


def _coerce_oracle_verdict(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, np.bool_):
        return bool(raw)
    if isinstance(raw, ContractVerdict):
        return raw.passed
    raise OracleError(
        f"oracle must return bool or ContractVerdict, got {type(raw).__name__}",
        code="eval.invalid",
    )


# ------------------------------------------------------------------------ Oracle Independence Gate


@dataclass
class _OracleWatch:
    """Byte-layout index over every parameter, buffer, and loose tensor of the subject model."""

    by_id: dict[int, str] = field(default_factory=dict)
    index: dict[tuple[str, int], list[tuple[str, _Layout]]] = field(default_factory=dict)
    cpu_ranges: list[tuple[int, int, str]] = field(default_factory=list)
    cache: dict[tuple[_Layout, int], bool] = field(default_factory=dict)
    busy: bool = False
    leaked_params: set[str] = field(default_factory=set)
    runtime_leaks: list[str] = field(default_factory=list)
    _seen_runtime: set[str] = field(default_factory=set)

    def add(self, name: str, t: torch.Tensor) -> None:
        self.by_id[id(t)] = name
        lay = _layout(t)
        if lay is None:
            return
        self.index.setdefault(lay.key, []).append((name, lay))
        if t.device.type == "cpu":
            ptr = t.untyped_storage().data_ptr()
            self.cpu_ranges.append((ptr + lay.lo, ptr + lay.hi, name))

    def hits(self, t: torch.Tensor) -> list[str]:
        found: list[str] = []
        direct = self.by_id.get(id(t))
        if direct is not None:
            found.append(direct)
        lay = _layout(t)
        if lay is not None:
            cands = self.index.get(lay.key)
            if cands:
                for i, (name, cand_lay) in enumerate(cands):
                    k = (lay, i)
                    hit = self.cache.get(k)
                    if hit is None:
                        hit = self.cache[k] = _overlaps(lay, cand_lay)
                    if hit and name not in found:
                        found.append(name)
        return found

    def cpu_addr_hits(self, addr: int, end: int) -> list[str]:
        if end <= addr:
            return []
        out: list[str] = []
        for lo, hi, name in self.cpu_ranges:
            if max(addr, lo) < min(end, hi) and name not in out:
                out.append(name)
        return out

    def numpy_hits(self, arr: np.ndarray[Any, Any]) -> list[str]:
        if arr.size == 0 or arr.nbytes == 0:
            return []
        addr, end = np.lib.array_utils.byte_bounds(arr)
        return self.cpu_addr_hits(int(addr), int(end))

    def storage_hits(self, storage: torch.UntypedStorage) -> list[str]:
        if storage.nbytes() == 0:
            return []
        key = (str(storage.device), int(storage.data_ptr()))
        cands = self.index.get(key)
        if not cands:
            return []
        out: list[str] = []
        for name, _lay in cands:
            if name not in out:
                out.append(name)
        return out

    def record_runtime(self, param_name: str, op_label: str) -> None:
        self.leaked_params.add(param_name)
        entry = f"{param_name} ({op_label})"
        if entry not in self._seen_runtime:
            self._seen_runtime.add(entry)
            self.runtime_leaks.append(entry)


def _build_oracle_watch(model: nn.Module) -> _OracleWatch:
    watch = _OracleWatch()
    for g in _groups(model):
        watch.add(g.names[0], g.first.tensor)
    for prefix, mod in model.named_modules():
        for name, t in _loose_tensor_items(prefix, mod):
            watch.add(name, t)
    return watch


class _OracleDispatchMode(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Scoped ATen dispatch mode catching any op touching a watched model tensor's bytes."""

    def __init__(self, watch: _OracleWatch) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.watch = watch

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if self.watch.busy:
            return func(*args, **kwargs)
        self.watch.busy = True
        try:
            op_name = str(func)
            for leaf in tree_leaves((args, kwargs)):
                if isinstance(leaf, torch.Tensor):
                    for hit_name in self.watch.hits(leaf):
                        self.watch.record_runtime(hit_name, op_name)
        finally:
            self.watch.busy = False
        return func(*args, **kwargs)


class _OracleFunctionMode(TorchFunctionMode):
    """Scoped TorchFunctionMode catching raw tensor methods (data_ptr, numpy, tolist, etc.)."""

    def __init__(self, watch: _OracleWatch) -> None:
        super().__init__()
        self.watch = watch

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if self.watch.busy:
            return func(*args, **kwargs)
        self.watch.busy = True
        try:
            fn_name = getattr(func, "__name__", str(func))
            for leaf in tree_leaves((args, kwargs)):
                if isinstance(leaf, torch.Tensor):
                    for hit_name in self.watch.hits(leaf):
                        self.watch.record_runtime(hit_name, fn_name)
        finally:
            self.watch.busy = False
        return func(*args, **kwargs)


_CLASS_META_KEYS = frozenset(
    {
        "__dict__",
        "__weakref__",
        "__doc__",
        "__module__",
        "__qualname__",
        "__slots__",
    }
)


def _is_internal_module(mod: object) -> bool:
    if not isinstance(mod, str) or not mod:
        return False
    return (
        mod == "builtins"
        or mod == "torch"
        or mod.startswith("torch.")
        or mod == "numpy"
        or mod.startswith("numpy.")
    )


def _is_internal_class(cls: type[Any]) -> bool:
    if cls is object or cls is type or cls is nn.Module:
        return True
    return _is_internal_module(getattr(cls, "__module__", None))


def _snapshot_model_tensors(
    raw_model: nn.Module,
    *,
    allow_meta: bool,
) -> tuple[
    list[tuple[str, torch.Tensor, torch.Tensor, str]],
    list[tuple[str, torch.Tensor, torch.Tensor, str]],
]:
    """Snapshot every unique registered parameter and buffer tensor of ``raw_model`` once via
    lightweight ``detach().clone()`` (avoiding ``copy.deepcopy(model)`` overhead)."""
    all_snapshots: list[tuple[str, torch.Tensor, torch.Tensor, str]] = []
    param_snapshots: list[tuple[str, torch.Tensor, torch.Tensor, str]] = []
    for g in _groups(raw_model):
        t = g.first.tensor
        if t.device.type == "meta":
            if allow_meta:
                continue
            kind_lbl = "parameter" if isinstance(t, nn.Parameter) else "buffer"
            raise OracleError(
                f"{kind_lbl} {g.names[0]!r} is on the meta device and cannot be snapshotted",
                code="eval.invalid",
                path=g.names[0],
            )
        snap = t.detach().clone()
        entry = (g.names[0], t, snap, tensor_digest(snap))
        all_snapshots.append(entry)
        if isinstance(t, nn.Parameter):
            param_snapshots.append(entry)
    return all_snapshots, param_snapshots


def _restore_snapshots(
    all_snapshots: Sequence[tuple[str, torch.Tensor, torch.Tensor, str]],
) -> None:
    with torch.no_grad():
        for _name, tensor, snap, orig_d in reversed(all_snapshots):
            # Skip unmodified tensors (avoids RuntimeError on unmodified 0-stride expanded buffers)
            if tensor_digest(tensor.detach()) == orig_d:
                continue
            if tensor.dim() > 0 and any(s == 0 for s in tensor.stride()):
                idx = tuple(slice(0, 1) if s == 0 else slice(None) for s in tensor.stride())
                tensor[idx].copy_(snap[idx])
            else:
                tensor.copy_(snap)


def _dedupe_overlapping_params(
    param_snapshots: Sequence[tuple[str, torch.Tensor, torch.Tensor, str]],
) -> list[tuple[str, torch.Tensor, torch.Tensor, str]]:
    """Deduplicate storage-overlapping parameters via :func:`arah.reach._overlaps` so each
    shared byte range is mutated at most once per mutation pass (selecting larger spans first)."""
    indexed: list[tuple[int, int, _Layout | None, tuple[str, torch.Tensor, torch.Tensor, str]]] = []
    for orig_idx, entry in enumerate(param_snapshots):
        lay = _layout(entry[1])
        span = (lay.hi - lay.lo) if lay is not None else 0
        indexed.append((span, orig_idx, lay, entry))
    indexed.sort(key=lambda item: (-item[0], item[1]))

    selected: list[tuple[int, tuple[str, torch.Tensor, torch.Tensor, str]]] = []
    seen_layouts: list[_Layout] = []
    for _span, orig_idx, lay, entry in indexed:
        if lay is not None and any(_overlaps(lay, prev) for prev in seen_layouts):
            continue
        if lay is not None:
            seen_layouts.append(lay)
        selected.append((orig_idx, entry))
    selected.sort(key=lambda item: item[0])
    return [entry for _idx, entry in selected]


def _verify_snapshots_restored(
    all_snapshots: Sequence[tuple[str, torch.Tensor, torch.Tensor, str]],
    gate_label: str,
) -> None:
    for name, tensor, _copy, orig_d in all_snapshots:
        if tensor_digest(tensor.detach()) != orig_d:
            raise OracleError(
                f"failed to restore model tensor {name!r} bit-identically after {gate_label}",
                code="eval.oracle",
                path=name,
            )


def _inspect_callable_closure(
    oracle: Callable[..., Any],
    model: nn.Module,
    watch: _OracleWatch,
) -> tuple[set[str], list[str]]:
    """Bounded object-graph inspection of ``oracle``'s closure and callable state."""
    module_labels: dict[int, str] = {}
    module_param_names: dict[int, list[str]] = {}
    for prefix, mod in model.named_modules():
        lbl = f"model.{prefix}" if prefix else "model"
        module_labels[id(mod)] = lbl
        pnames = [
            f"{prefix}.{n}" if prefix else n
            for n, p in mod.named_parameters(recurse=True)
            if p is not None
        ]
        bnames = [
            f"{prefix}.{n}" if prefix else n
            for n, b in mod.named_buffers(recurse=True)
            if b is not None
        ]
        module_param_names[id(mod)] = pnames + bnames

    leaked_params: set[str] = set()
    closure_leaks: list[str] = []
    seen_entries: set[str] = set()

    def record(param: str, detail: str) -> None:
        leaked_params.add(param)
        if detail not in seen_entries:
            seen_entries.add(detail)
            closure_leaks.append(detail)

    visited: set[int] = set()
    queue: collections.deque[tuple[Any, int]] = collections.deque([(oracle, 0)])
    nodes = 0

    while queue and nodes < _MAX_CLOSURE_NODES:
        obj, depth = queue.popleft()
        if obj is None or isinstance(obj, bool | int | float | complex | str | bytes | bytearray):
            continue
        oid = id(obj)
        if oid in visited:
            continue
        visited.add(oid)
        nodes += 1

        if oid in module_labels:
            lbl = module_labels[oid]
            pnames = module_param_names[oid]
            if pnames:
                for pn in pnames:
                    record(pn, f"closure:{lbl}")
            else:
                record(lbl, f"closure:{lbl}")
            continue

        if isinstance(obj, torch.Tensor):
            for hit in watch.hits(obj):
                record(hit, f"closure:{hit}")
            continue

        if isinstance(obj, np.ndarray):
            for hit in watch.numpy_hits(obj):
                record(hit, f"closure:{hit} (numpy_view)")
            continue

        if isinstance(obj, torch.UntypedStorage):
            for hit in watch.storage_hits(obj):
                record(hit, f"closure:{hit} (storage)")
            continue

        if isinstance(obj, torch.storage.TypedStorage):
            us = getattr(obj, "_untyped_storage", None)
            if isinstance(us, torch.UntypedStorage):
                for hit in watch.storage_hits(us):
                    record(hit, f"closure:{hit} (storage)")
            continue

        if isinstance(obj, memoryview):
            try:
                mv_nbytes = obj.nbytes
            except ValueError:
                continue
            if mv_nbytes > 0:
                checked_mv = False
                try:
                    view = np.asarray(obj)
                    for hit in watch.numpy_hits(view):
                        record(hit, f"closure:{hit} (memoryview)")
                    checked_mv = True
                except (ValueError, TypeError, BufferError):
                    pass
                if not checked_mv:
                    try:
                        addr = ctypes.addressof(ctypes.c_char.from_buffer(obj))
                        for hit in watch.cpu_addr_hits(addr, addr + mv_nbytes):
                            record(hit, f"closure:{hit} (memoryview)")
                    except (ValueError, TypeError, BufferError):
                        pass
            if depth < _MAX_CLOSURE_DEPTH:
                backing = obj.obj
                if backing is not None:
                    queue.append((backing, depth + 1))
            continue

        if depth >= _MAX_CLOSURE_DEPTH:
            continue

        next_depth = depth + 1

        if isinstance(
            obj,
            types.ModuleType | types.CodeType | types.FrameType | types.TracebackType,
        ):
            continue

        if isinstance(obj, type):
            if not _is_internal_class(obj):
                for cls in obj.__mro__:
                    if _is_internal_class(cls):
                        continue
                    for attr_name, attr_val in cls.__dict__.items():
                        if attr_name in _CLASS_META_KEYS:
                            continue
                        queue.append((attr_val, next_depth))
            continue

        if isinstance(obj, staticmethod | classmethod):
            queue.append((obj.__func__, next_depth))
            continue

        if isinstance(obj, property):
            for prop_fn in (obj.fget, obj.fset, obj.fdel):
                if prop_fn is not None:
                    queue.append((prop_fn, next_depth))
            continue

        if isinstance(obj, functools.partial):
            queue.append((obj.func, next_depth))
            queue.append((obj.args, next_depth))
            queue.append((obj.keywords, next_depth))
            continue

        if isinstance(obj, list | tuple | set | frozenset | collections.deque):
            for item in obj:
                queue.append((item, next_depth))
            if type(obj).__module__ == "builtins":
                continue

        if isinstance(obj, Mapping):
            try:
                map_items = list(obj.items())
            except Exception:
                map_items = []
            for k, v in map_items:
                queue.append((k, next_depth))
                queue.append((v, next_depth))
            if type(obj).__module__ == "builtins":
                continue

        if callable(obj):
            for attr in ("__self__", "__func__", "__wrapped__", "__defaults__", "__kwdefaults__"):
                val = getattr(obj, attr, None)
                if val is not None:
                    queue.append((val, next_depth))
            try:
                cv = inspect.getclosurevars(obj)
            except (TypeError, ValueError):
                cv = None
            if cv is not None:
                for val in cv.nonlocals.values():
                    queue.append((val, next_depth))
                for val in cv.globals.values():
                    queue.append((val, next_depth))

        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            for k, v in obj_dict.items():
                queue.append((k, next_depth))
                queue.append((v, next_depth))

        if not inspect.isroutine(obj) and type(obj).__module__ != "builtins":
            obj_type = type(obj)
            if callable(obj) and not _is_internal_class(obj_type):
                call_attr = getattr(obj_type, "__call__", None)  # noqa: B004
                if (
                    call_attr is not None
                    and callable(call_attr)
                    and not _is_internal_module(getattr(call_attr, "__module__", None))
                ):
                    queue.append((call_attr, next_depth))
            for cls in obj_type.__mro__:
                raw_slots = cls.__dict__.get("__slots__")
                if raw_slots is not None:
                    slot_names = (raw_slots,) if isinstance(raw_slots, str) else raw_slots
                    for sname in slot_names:
                        if not isinstance(sname, str) or sname in ("__dict__", "__weakref__"):
                            continue
                        if sname.startswith("__") and not sname.endswith("__"):
                            mangled = f"_{cls.__name__.lstrip('_')}{sname}"
                        else:
                            mangled = sname
                        try:
                            sval = object.__getattribute__(obj, mangled)
                        except AttributeError:
                            continue
                        queue.append((sval, next_depth))
                if _is_internal_class(cls):
                    continue
                for attr_name, attr_val in cls.__dict__.items():
                    if attr_name in _CLASS_META_KEYS:
                        continue
                    queue.append((attr_val, next_depth))

    return leaked_params, closure_leaks


def check_oracle_independence(
    model: nn.Module,
    oracle: Callable[[Any, Any], Any],
    inputs: Any,
    *,
    strict: bool = False,
) -> IndependenceResult:
    """Detect whether ``oracle(inputs, output)`` reads any byte/pointer/reference of ``model``.

    Uses a scoped ``TorchDispatchMode`` + ``TorchFunctionMode`` (never leaving global hooks
    behind) plus bounded closure/object-graph inspection. Snapshots every registered parameter
    and buffer before running and restores all of them bit-identically in ``finally`` (even if
    ``model`` mutates buffers such as ``BatchNorm`` running stats or raises). Raises
    :class:`~arah.errors.OracleError` (code ``"eval.oracle_leak"``) when ``strict=True`` and
    any leak is detected; otherwise returns :class:`IndependenceResult`.
    """
    if not isinstance(model, nn.Module):
        raise OracleError(
            f"model must be an nn.Module, got {type(model).__name__}",
            code="eval.invalid",
        )
    if not callable(oracle):
        raise OracleError(
            f"oracle must be callable, got {type(oracle).__name__}",
            code="eval.invalid",
        )
    _require_bool(strict, "strict")
    items = _normalize_probe_items(inputs)

    raw_model = _unwrap(model)
    watch = _build_oracle_watch(raw_model)
    all_snapshots, _ = _snapshot_model_tensors(raw_model, allow_meta=True)

    # 1. Static closure & callable-state inspection
    closure_params, closure_leaks = _inspect_callable_closure(oracle, raw_model, watch)

    try:
        # 2. Compute outputs outside the tracer and clone them into fresh storage so legitimate
        # reading of output never aliases model parameters or buffers
        pairs: list[tuple[Any, Any]] = []
        with torch.no_grad():
            for x in items:
                y = raw_model(x)
                pairs.append((x, _clone_detached(y)))

        # 3. Run oracle under strictly scoped dispatch + function modes
        with torch.no_grad(), _OracleFunctionMode(watch), _OracleDispatchMode(watch):
            for x, y_clean in pairs:
                oracle(x, y_clean)
    finally:
        _restore_snapshots(all_snapshots)
        _verify_snapshots_restored(all_snapshots, "independence check")

    all_leaked = tuple(sorted(watch.leaked_params | closure_params))
    runtime_leaks = tuple(watch.runtime_leaks)
    closure_tuple = tuple(closure_leaks)
    independent = len(all_leaked) == 0 and len(runtime_leaks) == 0 and len(closure_tuple) == 0

    result = IndependenceResult._from_verified(
        independent=independent,
        leaked_params=all_leaked,
        runtime_leaks=runtime_leaks,
        closure_leaks=closure_tuple,
        token=_ORACLE_GATE_TOKEN,
    )
    if not independent and strict:
        raise OracleError(
            f"oracle is not independent of subject model; detected leaks on {list(all_leaked)} "
            f"(runtime={list(runtime_leaks)}, closure={list(closure_tuple)})",
            code="eval.oracle_leak",
            path=all_leaked[0] if all_leaked else None,
            hint="remove references to the subject model or its weights from the oracle",
        )
    return result


# ---------------------------------------------------------------------- Oracle Falsifiability Gate


def _apply_mutation(p: torch.Tensor, mutation: str, seed: int) -> None:
    """Mutate parameter ``p`` in place deterministically (caller restores from snapshot)."""
    if p.numel() == 0:
        return
    if p.dim() > 0 and any(s == 0 for s in p.stride()):
        idx = tuple(slice(0, 1) if s == 0 else slice(None) for s in p.stride())
        p = p[idx]
    with torch.no_grad():
        if mutation == "zero":
            p.zero_()
        elif mutation == "negate":
            if p.dtype == torch.bool:
                p.logical_not_()
            elif p.dtype.is_floating_point or p.dtype.is_complex or p.dtype.is_signed:
                p.neg_()
            else:
                p.bitwise_not_()
        elif mutation == "permute":
            n = p.numel()
            if n <= 1:
                return
            gen = torch.Generator(device="cpu").manual_seed(seed & ((1 << 63) - 1))
            perm = torch.randperm(n, generator=gen)
            if int(perm[0].item()) == 0 and bool((perm[1:] - perm[:-1] == 1).all().item()):
                perm = torch.roll(perm, shifts=1)
            flat = p.detach().reshape(-1).clone()
            p.copy_(flat[perm.to(device=p.device)].reshape(p.shape))
        elif mutation == "scale_10x":
            if p.dtype == torch.bool:
                p.logical_not_()
            elif p.is_floating_point() or p.is_complex():
                p.mul_(10.0)
            else:
                p.mul_(10)
        elif mutation == "noise":
            gen = torch.Generator(device="cpu").manual_seed(seed & ((1 << 63) - 1))
            if p.dtype == torch.bool:
                mask = torch.randint(0, 2, p.shape, generator=gen, dtype=torch.bool)
                if not bool(mask.any().item()):
                    mask.view(-1)[0] = True
                p.logical_xor_(mask.to(device=p.device))
            elif p.is_complex():
                real_dt = torch.float32 if p.dtype == torch.complex64 else torch.float64
                scale = max(float(p.detach().abs().to(torch.float64).mean().item()), 1.0)
                nr = torch.randn(p.shape, generator=gen, dtype=real_dt) * scale
                ni = torch.randn(p.shape, generator=gen, dtype=real_dt) * scale
                p.add_(torch.complex(nr, ni).to(device=p.device))
            elif p.is_floating_point():
                work_dt = (
                    torch.float64
                    if (p.dtype == torch.float64 or p.numel() <= 65_536)
                    else torch.float32
                )
                p_work = p.detach().to(work_dt)
                std = float(p_work.std().item()) if p.numel() > 1 else float(p_work.abs().item())
                scale = max(std, 1.0)
                noise = (torch.randn(p.shape, generator=gen, dtype=work_dt) * scale).to(
                    dtype=p.dtype, device=p.device
                )
                p.add_(noise)
            else:
                noise = torch.randint(-7, 8, p.shape, generator=gen, dtype=torch.int64)
                if not bool((noise != 0).any().item()):
                    noise.view(-1)[0] = 1
                p.add_(noise.to(dtype=p.dtype, device=p.device))
        else:
            raise OracleError(f"unknown mutation {mutation!r}", code="eval.invalid")


def _eval_oracle(model: nn.Module, oracle: Callable[[Any, Any], Any], items: Sequence[Any]) -> bool:
    passed = True
    with torch.no_grad():
        for x in items:
            y = model(x)
            y_clean = _clone_detached(y)
            verdict = _coerce_oracle_verdict(oracle(x, y_clean))
            if not verdict:
                passed = False
    return passed


def _is_effective_param_change(
    param: torch.Tensor, orig_snap: torch.Tensor, orig_digest: str
) -> bool:
    """Return True iff ``param`` changed numerically (ignoring sign-only +0.0 <-> -0.0 flips)."""
    cur = param.detach()
    if torch.equal(cur, orig_snap):
        return False
    if (cur.is_floating_point() or cur.is_complex()) and (
        bool(torch.isnan(cur).any().item()) or bool(torch.isnan(orig_snap).any().item())
    ):
        return tensor_digest(cur) != orig_digest
    return True


def check_oracle_falsifiability(
    model: nn.Module,
    oracle: Callable[[Any, Any], Any],
    inputs: Any,
    *,
    seed: int = 0,
    mutations: Sequence[str] = DEFAULT_MUTATIONS,
    min_detection_rate: float = 1.0,
    strict: bool = True,
) -> FalsifiabilityResult:
    """Primary oracle gate: mutate ``model`` deterministically and verify ``oracle`` fails.

    Snapshots every parameter and registered buffer of ``model`` before testing and restores
    all of them bit-identically in ``finally`` (even if ``oracle`` or ``model`` raises or
    mutates state during baseline or mutation evaluation). Also verifies baseline passage and
    oracle determinism on a repeated baseline call.
    """
    if not isinstance(model, nn.Module):
        raise OracleError(
            f"model must be an nn.Module, got {type(model).__name__}",
            code="eval.invalid",
        )
    if not callable(oracle):
        raise OracleError(
            f"oracle must be callable, got {type(oracle).__name__}",
            code="eval.invalid",
        )
    _require_int(seed, "seed")
    _require_bool(strict, "strict")
    mdr = _require_real(min_detection_rate, "min_detection_rate", min_value=0.0)
    if mdr <= 0.0 or mdr > 1.0:
        raise OracleError(
            f"min_detection_rate must be in (0.0, 1.0], got {min_detection_rate!r}",
            code="eval.invalid",
        )
    if isinstance(mutations, str | bytes) or not isinstance(mutations, Sequence) or not mutations:
        raise OracleError(
            "mutations must be a non-empty sequence of mutation names", code="eval.invalid"
        )
    mut_list = list(mutations)
    for m in mut_list:
        if type(m) is not str or m not in _SUPPORTED_MUTATIONS:
            raise OracleError(
                f"unsupported mutation {m!r}; expected one of {sorted(_SUPPORTED_MUTATIONS)}",
                code="eval.invalid",
            )

    items = _normalize_probe_items(inputs)
    raw_model = _unwrap(model)

    # Snapshot every unique registered parameter and buffer tensor, deduplicating
    # storage-overlapping parameters so overlapping views are never double-mutated.
    all_snapshots, param_snapshots = _snapshot_model_tensors(raw_model, allow_meta=False)
    mut_params = _dedupe_overlapping_params(param_snapshots)

    outcomes: list[tuple[str, str]] = []
    n_effective = 0
    n_detected = 0

    try:
        # Baseline + determinism check (also guarded by finally restoration)
        base1 = _eval_oracle(raw_model, oracle, items)
        base2 = _eval_oracle(raw_model, oracle, items)
        if base1 != base2:
            res_nd = FalsifiabilityResult._from_verified(
                falsifiable=False,
                baseline_passed=base1,
                deterministic=False,
                detection_rate=0.0,
                min_detection_rate=mdr,
                n_mutations_tested=0,
                n_detected=0,
                mutation_outcomes=(),
                seed=seed,
                token=_ORACLE_GATE_TOKEN,
            )
            if strict:
                raise OracleError(
                    "oracle is nondeterministic: repeated baseline calls disagreed",
                    code="eval.oracle_nondeterministic",
                    hint="make the oracle deterministic on identical (inputs, output)",
                )
            return res_nd

        if not base1:
            res_bf = FalsifiabilityResult._from_verified(
                falsifiable=False,
                baseline_passed=False,
                deterministic=True,
                detection_rate=0.0,
                min_detection_rate=mdr,
                n_mutations_tested=0,
                n_detected=0,
                mutation_outcomes=(),
                seed=seed,
                token=_ORACLE_GATE_TOKEN,
            )
            if strict:
                raise OracleError(
                    "oracle failed on the unmutated baseline model "
                    "(always-False or mismatched oracle)",
                    code="eval.oracle_unfalsifiable",
                    hint=(
                        "ensure the oracle passes on the unmodified subject model "
                        "before falsifiability testing"
                    ),
                )
            return res_bf

        # Restore any buffers/weights touched during baseline before applying mutations
        _restore_snapshots(all_snapshots)

        for mut_idx, mut_name in enumerate(mut_list):
            try:
                for p_idx, (_name, param, _copy, _orig_d) in enumerate(mut_params):
                    mut_seed = seed * 1_000_003 + mut_idx * 10_007 + p_idx * 997 + 31
                    _apply_mutation(param, mut_name, mut_seed)

                changed = any(
                    _is_effective_param_change(param, copy, orig_d)
                    for _name, param, copy, orig_d in param_snapshots
                )
                if not changed:
                    outcomes.append((mut_name, "no_op"))
                    continue

                n_effective += 1
                mut_passed = _eval_oracle(raw_model, oracle, items)
                if not mut_passed:
                    n_detected += 1
                    outcomes.append((mut_name, "detected"))
                else:
                    outcomes.append((mut_name, "missed"))
            finally:
                _restore_snapshots(all_snapshots)
    finally:
        _restore_snapshots(all_snapshots)
        _verify_snapshots_restored(all_snapshots, "falsifiability check")

    detection_rate = (n_detected / n_effective) if n_effective > 0 else 0.0
    falsifiable = (
        n_effective > 0 and detection_rate >= mdr and (mdr < 1.0 or n_detected == n_effective)
    )

    result = FalsifiabilityResult._from_verified(
        falsifiable=falsifiable,
        baseline_passed=True,
        deterministic=True,
        detection_rate=detection_rate,
        min_detection_rate=mdr,
        n_mutations_tested=n_effective,
        n_detected=n_detected,
        mutation_outcomes=tuple(outcomes),
        seed=seed,
        token=_ORACLE_GATE_TOKEN,
    )
    if not falsifiable and strict:
        raise OracleError(
            f"oracle failed falsifiability gate: detection_rate={detection_rate:.3f} "
            f"< min_detection_rate={mdr:.3f} (n_effective={n_effective}, outcomes={outcomes})",
            code="eval.oracle_unfalsifiable",
            hint=(
                "ensure the oracle genuinely depends on the model's computed outputs "
                "and rejects mutated weights"
            ),
        )
    return result


def run_oracle_gate(
    model: nn.Module,
    oracle: Callable[[Any, Any], Any],
    inputs: Any,
    *,
    seed: int = 0,
    mutations: Sequence[str] = DEFAULT_MUTATIONS,
    min_detection_rate: float = 1.0,
    strict: bool = True,
    stateless_oracle: bool = False,
) -> OracleGateReceipt:
    """Run both oracle independence and :func:`check_oracle_falsifiability`.

    When ``stateless_oracle=True``, the caller explicitly certifies a pure functional oracle:
    static closure/object-graph inspection and full mutation falsifiability still run, while
    runtime ``TorchDispatchMode``/``TorchFunctionMode`` hook setup is skipped for speed.
    Because runtime tracing did not run, ``IndependenceResult.runtime_traced`` is ``False``
    and the returned :class:`OracleGateReceipt` is intentionally left **unsealed** (refused by
    :func:`verify_contract_claim` for ``Status.checked`` promotion). Defaults to strict
    ``stateless_oracle=False``.
    """
    _require_bool(stateless_oracle, "stateless_oracle")
    if stateless_oracle:
        if not isinstance(model, nn.Module):
            raise OracleError(
                f"model must be an nn.Module, got {type(model).__name__}",
                code="eval.invalid",
            )
        if not callable(oracle):
            raise OracleError(
                f"oracle must be callable, got {type(oracle).__name__}",
                code="eval.invalid",
            )
        _require_bool(strict, "strict")
        _normalize_probe_items(inputs)
        raw_model = _unwrap(model)
        watch = _build_oracle_watch(raw_model)
        closure_params, closure_leaks = _inspect_callable_closure(oracle, raw_model, watch)
        all_leaked = tuple(sorted(closure_params))
        closure_tuple = tuple(closure_leaks)
        independent = len(all_leaked) == 0 and len(closure_tuple) == 0
        ind = IndependenceResult(
            independent=independent,
            leaked_params=all_leaked,
            runtime_leaks=(),
            closure_leaks=closure_tuple,
            limitations=_STATELESS_INDEPENDENCE_LIMITATIONS,
            runtime_traced=False,
        )
        if not independent and strict:
            raise OracleError(
                f"oracle is not independent of subject model; detected closure leaks on "
                f"{list(all_leaked)} (closure={list(closure_tuple)})",
                code="eval.oracle_leak",
                path=all_leaked[0] if all_leaked else None,
                hint="remove references to the subject model or its weights from the oracle",
            )
        fals = check_oracle_falsifiability(
            model,
            oracle,
            inputs,
            seed=seed,
            mutations=mutations,
            min_detection_rate=min_detection_rate,
            strict=strict,
        )
        return OracleGateReceipt(independence=ind, falsifiability=fals)

    ind = check_oracle_independence(model, oracle, inputs, strict=strict)
    fals = check_oracle_falsifiability(
        model,
        oracle,
        inputs,
        seed=seed,
        mutations=mutations,
        min_detection_rate=min_detection_rate,
        strict=strict,
    )
    return OracleGateReceipt._from_verified(
        independence=ind,
        falsifiability=fals,
        token=_ORACLE_GATE_TOKEN,
    )


# ------------------------------------------------------------------ Verifier-Sealed Claim Promotion


def verify_contract_claim(
    statement: str,
    exactness: Exactness | str,
    verdict: ContractVerdict,
    *,
    oracle_gate: OracleGateReceipt | IndependenceResult | FalsifiabilityResult | None = None,
    error_bound: float | None = None,
    evidence: CheckedEvidence | None = None,
    require_oracle_gate: bool = False,
) -> Claim:
    """Promote a passing :class:`ContractVerdict` into a verifier-sealed :class:`Claim`.

    This is the sanctioned bridge from :mod:`arah.eval` into
    :meth:`arah.claims.Claim._from_verified`. Refuses to promote if:

    * ``verdict.passed`` is False;
    * ``require_oracle_gate=True`` with ``oracle_gate=None``;
    * any supplied ``oracle_gate`` failed independence or falsifiability;
    * ``exactness is Exactness.approximate`` without finite positive
      ``error_bound >= verdict.max_abs_err``;
    * ``exactness is Exactness.exact`` when ``verdict.max_abs_err != 0.0``.
    """
    _require_non_empty_str(statement, "statement")
    if isinstance(exactness, Exactness):
        ex = exactness
    elif isinstance(exactness, str):
        try:
            ex = Exactness(exactness)
        except ValueError:
            raise EvalError(
                f"exactness must be one of {[m.value for m in Exactness]}, got {exactness!r}",
                code="eval.invalid",
            ) from None
    else:
        raise EvalError(
            f"exactness must be Exactness or str, got {type(exactness).__name__}",
            code="eval.invalid",
        )
    if not isinstance(verdict, ContractVerdict):
        raise EvalError(
            f"verdict must be a ContractVerdict, got {type(verdict).__name__}",
            code="eval.invalid",
        )
    _require_bool(require_oracle_gate, "require_oracle_gate")

    if verdict._verified_token is not _VERDICT_TOKEN:
        raise EvalError(
            "cannot promote unverified or deserialized ContractVerdict to checked claim; "
            "re-run check_contract or a sealed arah verifier",
            code="eval.unverified",
        )

    if not verdict.passed:
        raise EvalError(
            f"cannot promote failed contract verdict {verdict.contract_name!r} to checked claim",
            code="eval.contract_failed",
        )

    if not math.isfinite(verdict.max_abs_err):
        raise EvalError(
            f"cannot promote verdict with non-finite max_abs_err ({verdict.max_abs_err!r})",
            code="eval.invalid",
        )
    if math.isnan(verdict.max_rel_err):
        raise EvalError(
            f"cannot promote verdict with NaN max_rel_err ({verdict.max_rel_err!r})",
            code="eval.invalid",
        )

    if require_oracle_gate and oracle_gate is None:
        raise OracleError(
            "an oracle gate receipt is required to promote this claim",
            code="eval.oracle_required",
        )

    if oracle_gate is not None:
        if isinstance(oracle_gate, OracleGateReceipt):
            if (
                not oracle_gate.independence.runtime_traced
                or oracle_gate._verified_token is not _ORACLE_GATE_TOKEN
                or oracle_gate.independence._verified_token is not _ORACLE_GATE_TOKEN
                or oracle_gate.falsifiability._verified_token is not _ORACLE_GATE_TOKEN
            ):
                raise EvalError(
                    "cannot promote claim with unverified, deserialized, or stateless_oracle=True "
                    "OracleGateReceipt; re-run run_oracle_gate(..., stateless_oracle=False)",
                    code="eval.unverified",
                )
            if not oracle_gate.independence.independent:
                raise OracleError(
                    "cannot promote claim: oracle failed independence gate",
                    code="eval.oracle_leak",
                )
            if not oracle_gate.falsifiability.falsifiable:
                raise OracleError(
                    "cannot promote claim: oracle failed falsifiability gate",
                    code="eval.oracle_unfalsifiable",
                )
        elif isinstance(oracle_gate, IndependenceResult):
            if (
                not oracle_gate.runtime_traced
                or oracle_gate._verified_token is not _ORACLE_GATE_TOKEN
            ):
                raise EvalError(
                    "cannot promote claim with unverified, deserialized, or stateless_oracle=True "
                    "IndependenceResult; re-run check_oracle_independence",
                    code="eval.unverified",
                )
            if not oracle_gate.independent:
                raise OracleError(
                    "cannot promote claim: oracle failed independence gate",
                    code="eval.oracle_leak",
                )
        elif isinstance(oracle_gate, FalsifiabilityResult):
            if oracle_gate._verified_token is not _ORACLE_GATE_TOKEN:
                raise EvalError(
                    "cannot promote claim with unverified or deserialized FalsifiabilityResult; "
                    "re-run check_oracle_falsifiability",
                    code="eval.unverified",
                )
            if not oracle_gate.falsifiable:
                raise OracleError(
                    "cannot promote claim: oracle failed falsifiability gate",
                    code="eval.oracle_unfalsifiable",
                )
        else:
            raise EvalError(
                "oracle_gate must be OracleGateReceipt, IndependenceResult, "
                f"FalsifiabilityResult, or None, got {type(oracle_gate).__name__}",
                code="eval.invalid",
            )

    if verdict.evidence_kind is EvidenceKind.bound_verified and not isinstance(
        evidence, BoundVerifiedEvidence
    ):
        raise EvalError(
            "verdict with evidence_kind='bound_verified' requires a matching "
            "BoundVerifiedEvidence descriptor",
            code="eval.invalid",
        )
    if verdict.evidence_kind is EvidenceKind.model_checked and not isinstance(
        evidence, ModelCheckedEvidence
    ):
        raise EvalError(
            "verdict with evidence_kind='model_checked' requires a matching "
            "ModelCheckedEvidence descriptor",
            code="eval.invalid",
        )

    if evidence is not None:
        if not isinstance(
            evidence,
            (SampledEvidence, ExhaustiveEvidence, BoundVerifiedEvidence, ModelCheckedEvidence),
        ):
            raise EvalError(
                "evidence must be a CheckedEvidence descriptor or None, "
                f"got {type(evidence).__name__}",
                code="eval.invalid",
            )
        if evidence.kind is not verdict.evidence_kind:
            raise EvalError(
                f"evidence kind {evidence.kind.value!r} does not match verdict.evidence_kind "
                f"{verdict.evidence_kind.value!r}",
                code="eval.invalid",
            )
        if evidence.counterexample is not None:
            raise EvalError(
                "passing claim evidence descriptor cannot carry a counterexample",
                code="eval.invalid",
            )
        if evidence.hardware_env != verdict.hardware_env:
            raise EvalError(
                "evidence.hardware_env does not match verdict.hardware_env",
                code="eval.invalid",
            )
        if isinstance(evidence, SampledEvidence):
            if evidence.n_samples != verdict.n_checked:
                raise EvalError(
                    f"SampledEvidence.n_samples ({evidence.n_samples}) does not match "
                    f"verdict.n_checked ({verdict.n_checked})",
                    code="eval.invalid",
                )
            if evidence.inputs_digest != verdict.inputs_digest:
                raise EvalError(
                    "SampledEvidence.inputs_digest does not match verdict.inputs_digest",
                    code="eval.invalid",
                )
        elif isinstance(evidence, ExhaustiveEvidence) and evidence.domain_size != verdict.n_checked:
            raise EvalError(
                f"ExhaustiveEvidence.domain_size ({evidence.domain_size}) does not match "
                f"verdict.n_checked ({verdict.n_checked})",
                code="eval.invalid",
            )

    if isinstance(evidence, BoundVerifiedEvidence) and not (
        verdict.max_abs_err <= evidence.sound_bound
    ):
        raise EvalError(
            f"observed verdict.max_abs_err ({verdict.max_abs_err}) "
            f"exceeds BoundVerifiedEvidence.sound_bound ({evidence.sound_bound})",
            code="eval.bound_exceeded",
        )

    bound_out: float | None
    if ex is Exactness.approximate:
        if error_bound is None:
            raise EvalError(
                "approximate claims require a finite positive error_bound >= verdict.max_abs_err",
                code="eval.invalid",
            )
        bound_f = _require_real(error_bound, "error_bound", min_value=0.0, strict_min=True)
        if not (verdict.max_abs_err <= bound_f):
            raise EvalError(
                f"observed verdict.max_abs_err ({verdict.max_abs_err}) "
                f"exceeds error_bound ({bound_f})",
                code="eval.bound_exceeded",
            )
        if isinstance(evidence, BoundVerifiedEvidence) and not (evidence.sound_bound <= bound_f):
            raise EvalError(
                f"BoundVerifiedEvidence.sound_bound ({evidence.sound_bound}) "
                f"exceeds error_bound ({bound_f})",
                code="eval.bound_exceeded",
            )
        bound_out = bound_f
    else:
        if error_bound is not None:
            raise EvalError(
                f"error_bound is only allowed for approximate claims, got {error_bound!r} "
                f"for {ex.value}",
                code="eval.invalid",
            )
        if ex is Exactness.exact and verdict.max_abs_err != 0.0:
            raise EvalError(
                "cannot promote exact claim when verdict.max_abs_err is "
                f"{verdict.max_abs_err} != 0.0",
                code="eval.bound_exceeded",
            )
        if (
            ex is Exactness.exact
            and isinstance(evidence, BoundVerifiedEvidence)
            and evidence.sound_bound != 0.0
        ):
            raise EvalError(
                "cannot promote exact claim when BoundVerifiedEvidence.sound_bound is "
                f"{evidence.sound_bound} != 0.0",
                code="eval.bound_exceeded",
            )
        bound_out = None

    ev_entry: dict[str, Any] = {
        "verifier": "arah.eval.verify_contract_claim",
        "contract_name": verdict.contract_name,
        "evidence_kind": verdict.evidence_kind.value,
        "n_checked": verdict.n_checked,
        "max_abs_err": verdict.max_abs_err,
        "max_rel_err": verdict.max_rel_err,
        "tolerance": None if verdict.tolerance is None else list(verdict.tolerance),
        "inputs_digest": verdict.inputs_digest,
        "hardware_env": verdict.hardware_env.to_json(),
    }
    if evidence is not None:
        ev_entry["evidence_descriptor"] = evidence.to_json()
    if oracle_gate is not None:
        ev_entry["oracle_gate"] = oracle_gate.to_json()

    return Claim._from_verified(
        statement,
        ex,
        Status.checked,
        [ev_entry],
        bound_out,
        token=_VERIFIER_TOKEN,
    )
