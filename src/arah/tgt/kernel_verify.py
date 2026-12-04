"""Formal tensor-kernel verification and counterexample disproof engine.

Provides exact arbitrary-precision integer, rational, and happens-before formal verifiers
for low-level tensor kernels and full architecture DAGs:

1. **Parametric Floating-Point Format Algebra & Kernel Numeric Certification**
   (:class:`FloatFormatSpec`, :data:`FORMAT_SPECS`, :class:`KernelNumericsCertificate`,
   :func:`certify_kernel_numerics`): exact IEEE-754 / OCP format bounds, mixed-precision
   tiled GEMM rounding and overflow certification (composing with Higham Lemma 3.1),
   exact block-scale (``e8m0``) upcast underflow/overflow partition witnesses, softmax-scale
   underflow and all-masked first-tile NaN audits, and exact ``fp32(log2(e)) * ln(2)``
   rational error bounds.
2. **Exact Symbolic 32-Bit / 64-Bit Index-Arithmetic Overflow & Boundary Disprover**
   (:class:`IndexRange`, :class:`KernelGeometrySpec`, :class:`IndexArithmeticCertificate`,
   :func:`certify_index_arithmetic`): exact arbitrary-precision interval analysis over
   attention, MLP/GLU, MoE, vocabulary, split-K, and paged-KV address expressions,
   ``ceil_div`` and tile-loop wrap bounds, launch grid bounds, and zero-extent /
   divide-by-zero invariants with minimal concrete counterexample synthesis.
3. **Exact Tile Memory-Footprint, Alignment & Disjoint-Write Verifier**
   (:class:`TileMemorySpec`, :class:`TileFootprintCertificate`,
   :func:`certify_tile_memory_footprint`): exact vector alignment, unpredicated tile and
   predicated vector-tail overrun detection, stride legality, and grouped-GEMM inter-group
   write-write disjointness proofs.
4. **Formal Pipeline Synchronization, Data-Race-Freedom (DRF) & Deadlock-Freedom (DLF)
   Verifier** (:class:`TileAction`, :class:`PipelineDRFDLFCertificate`,
   :func:`verify_pipeline_drf_dlf`): happens-before DAG verification of cross-actor data
   races, async-proxy fence ordering, tensor-memory and bulk-store completion waits,
   async-copy commit discipline, elect-one mbarrier init, dangling transaction bytes,
   nested cluster barriers, wait-for cycle detection, and uninitialized scratchpad reads.
5. **Unified Architecture-to-Kernel Readiness Bridge**
   (:class:`ArchKernelReadinessReport`, :func:`audit_arch_kernel_readiness`): derives
   per-block kernel geometries, memory footprints, numeric budgets, and target-appropriate
   pipeline schedules directly from :class:`~arah.arch.spec.ArchSpec` and
   :class:`~arah.tgt.profile.TargetProfile`.

Off-POSIX safe: pure Python standard library and NumPy only at import and execution time
(zero eager ``torch``, ``scipy``, ``arah.store``, or ``fcntl`` imports).
"""

from __future__ import annotations

import math
import numbers
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest
from arah.arch.spec import ArchSpec, BlockSpec
from arah.errors import TargetError
from arah.tgt.profile import (
    TARGET_PRESETS,
    TargetProfile,
    _req_bool,
    _req_nonempty_str,
    get_target_preset,
)
from arah.tgt.roofline import _fraction_round_up

__all__ = [
    "FORMAT_SPECS",
    "ArchKernelReadinessReport",
    "ConcurrencyViolation",
    "FloatFormatSpec",
    "FootprintViolation",
    "IndexArithmeticCertificate",
    "IndexRange",
    "IndexViolation",
    "KernelGeometrySpec",
    "KernelNumericsCertificate",
    "NonFiniteEncoding",
    "NumericsViolation",
    "PipelineDRFDLFCertificate",
    "ScaleUpcastAudit",
    "SeverityLevel",
    "TileAction",
    "TileActionKind",
    "TileFootprintCertificate",
    "TileMemorySpace",
    "TileMemorySpec",
    "audit_arch_kernel_readiness",
    "certify_index_arithmetic",
    "certify_kernel_numerics",
    "certify_tile_memory_footprint",
    "resolve_float_format",
    "verify_pipeline_drf_dlf",
]

NonFiniteEncoding = Literal["ieee", "fn", "fnuz", "none", "scale_only"]
SeverityLevel = Literal["critical", "high", "medium"]
TileActionKind = Literal[
    "read",
    "write",
    "async_copy",
    "bulk_store",
    "mma_consume",
    "tensor_load",
    "tensor_store",
    "fence_async_proxy",
    "wait_async_load",
    "wait_async_store",
    "commit_async",
    "mbarrier_init",
    "mbarrier_arrive",
    "mbarrier_wait",
    "bar_sync",
    "warp_sync",
    "cluster_barrier_arrive",
    "cluster_barrier_wait",
]
TileMemorySpace = Literal["shared", "tmem", "global", "reg", "barrier"]

_INVALID = "tgt.invalid"
_OVERFLOW = "tgt.overflow"
_UNKNOWN_PRESET = "tgt.unknown_preset"

_NON_FINITE_ENCODINGS = frozenset({"ieee", "fn", "fnuz", "none", "scale_only"})
_SEVERITY_LEVELS = frozenset({"critical", "high", "medium"})
_ACTION_KINDS = frozenset(
    {
        "read",
        "write",
        "async_copy",
        "bulk_store",
        "mma_consume",
        "tensor_load",
        "tensor_store",
        "fence_async_proxy",
        "wait_async_load",
        "wait_async_store",
        "commit_async",
        "mbarrier_init",
        "mbarrier_arrive",
        "mbarrier_wait",
        "bar_sync",
        "warp_sync",
        "cluster_barrier_arrive",
        "cluster_barrier_wait",
    }
)
_MEMORY_SPACES = frozenset({"shared", "tmem", "global", "reg", "barrier"})
_WRITE_KINDS = frozenset({"write", "async_copy", "bulk_store", "tensor_store"})
_READ_KINDS = frozenset({"read", "mma_consume", "tensor_load"})
_MEM_ACCESS_KINDS = _WRITE_KINDS | _READ_KINDS

_F64_MAX_FRAC = Fraction(sys.float_info.max)
_MAX_SAFE_JSON_INT_BITS = 13000  # ~3913 decimal digits (< default 4300 int_max_str_digits)

# IEEE-754 binary32 nearest representation of log2(e): 0x3FB8AA3B
# sign=0, biased_exp=0x7F=127 (unbiased 0), frac=0x38AA3B=3713595 -> significand=12102203
_FP32_LOG2E_BITS = 0x3FB8AA3B
_FP32_LOG2E_HEX = "0x3FB8AA3B"
_FP32_LOG2E_EXACT = Fraction((1 << 23) | (_FP32_LOG2E_BITS & 0x7FFFFF), 1 << 23)

# 40-digit exact rational enclosure of ln(2):
# ln(2) = 0.69314718055994530941723212145817656807550013436...
_LN2_DEN = 10**40
_LN2_LO = Fraction(6931471805599453094172321214581765680755, _LN2_DEN)
_LN2_HI = Fraction(6931471805599453094172321214581765680756, _LN2_DEN)

_FORMAT_ALIASES: dict[str, str] = {
    "float64": "fp64",
    "double": "fp64",
    "float32": "fp32",
    "float": "fp32",
    "tfloat32": "tf32",
    "float16": "fp16",
    "half": "fp16",
    "bfloat16": "bf16",
    "fp8": "fp8_e4m3fn",
    "float8_e4m3fn": "fp8_e4m3fn",
    "e4m3fn": "fp8_e4m3fn",
    "float8_e4m3fnuz": "fp8_e4m3fnuz",
    "e4m3fnuz": "fp8_e4m3fnuz",
    "float8_e5m2": "fp8_e5m2",
    "e5m2": "fp8_e5m2",
    "fp4": "fp4_e2m1",
    "e2m1": "fp4_e2m1",
    "f8_e8m0": "e8m0",
    "ue8m0": "e8m0",
}

_TARGET_PRESET_ALIASES: dict[str, str] = {
    "rtx_3090": "rtx_3090_24gb",
    "rtx_5060": "rtx_5060_8gb_16gb_ram",
    "h100_sxm": "datacenter_h100_80gb",
    "h100": "datacenter_h100_80gb",
    "h100_80gb": "datacenter_h100_80gb",
    "cpu_generic": "edge_cpu_4gb",
    "cpu": "edge_cpu_4gb",
    "edge_cpu": "edge_cpu_4gb",
}


# --------------------------------------------------------------------------- Validation & helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else float(x)


def _req_exact_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an arbitrary-precision Python integer (rejecting ``bool`` and floats)."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TargetError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code=_INVALID,
        )
    iv = int(value)
    if min_value is not None and iv < min_value:
        raise TargetError(
            f"{name} must be >= {_int_to_str(min_value)}, got {_int_to_str(iv)}",
            code=_INVALID,
        )
    if max_value is not None and iv > max_value:
        raise TargetError(
            f"{name} must be <= {_int_to_str(max_value)}, got {_int_to_str(iv)}",
            code=_INVALID,
        )
    return iv


def _req_exact_fraction(value: object, name: str, *, allow_negative: bool = True) -> Fraction:
    """Convert a finite real number or :class:`~fractions.Fraction` to exact ``Fraction``."""
    if isinstance(value, bool | np.bool_):
        raise TargetError(f"{name} must be a finite real number (not bool)", code=_INVALID)
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, int | np.integer):
        frac = Fraction(int(value))
    elif isinstance(value, numbers.Real):
        try:
            fv = float(value)
        except (OverflowError, ValueError, TypeError) as exc:
            code = _OVERFLOW if isinstance(exc, OverflowError) else _INVALID
            raise TargetError(f"{name} cannot be converted to float: {value!r}", code=code) from exc
        if not math.isfinite(fv):
            raise TargetError(f"{name} must be finite, got {value!r}", code=_INVALID)
        frac = Fraction(fv)
    else:
        raise TargetError(
            f"{name} must be a finite real number or Fraction, got {type(value).__name__}",
            code=_INVALID,
        )
    if not allow_negative and frac < 0:
        raise TargetError(f"{name} must be >= 0, got {_fraction_str(frac)}", code=_INVALID)
    return frac


def _req_severity(value: object, name: str) -> SeverityLevel:
    if type(value) is not str or value not in _SEVERITY_LEVELS:
        raise TargetError(
            f"{name} must be one of {sorted(_SEVERITY_LEVELS)}, got {value!r}",
            code=_INVALID,
        )
    return value  # type: ignore[return-value]


def _req_valid_utf8_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TargetError(f"{name} must be a str, got {type(value).__name__}", code=_INVALID)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TargetError(
            f"{name} must be valid UTF-8 (no lone surrogates)",
            code=_INVALID,
        ) from exc
    return value


def _pow2_fraction(exp: int) -> Fraction:
    if exp >= 0:
        return Fraction(1 << exp, 1)
    return Fraction(1, 1 << (-exp))


def _fraction_str(frac: Fraction) -> str:
    if frac.denominator == 1:
        return _int_to_str(frac.numerator)
    return f"{_int_to_str(frac.numerator)}/{_int_to_str(frac.denominator)}"


def _int_to_str(n: int) -> str:
    if n.bit_length() <= _MAX_SAFE_JSON_INT_BITS:
        return str(n)
    return hex(n)


def _int_seq_to_str(vals: Sequence[int]) -> str:
    return "[" + ", ".join(_int_to_str(v) for v in vals) + "]"


def _json_safe_int(n: int) -> int | str:
    """Return ``int`` when safely serializable in canonical JSON, else canonical hex string."""
    if n.bit_length() <= _MAX_SAFE_JSON_INT_BITS:
        return int(n)
    return hex(n)


def _fraction_to_float_or_none(frac: Fraction, *, round_up: bool = False) -> float | None:
    """Convert ``Fraction`` to finite float64 (optionally rounding up), or ``None`` on overflow."""
    if frac == 0:
        return 0.0
    if frac > _F64_MAX_FRAC or frac < -_F64_MAX_FRAC:
        return None
    if round_up:
        try:
            return _canonical_zero(_fraction_round_up(frac, "bound"))
        except TargetError:
            return None
    try:
        fv = float(frac)
    except OverflowError:
        return None
    if not math.isfinite(fv):
        return None
    return _canonical_zero(fv)


def _freeze_witness(value: object, name: str) -> Any:
    """Validate and freeze JSON-safe witness payloads (no NaN/inf, canonical -0.0 -> 0.0)."""
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return _json_safe_int(int(value))
    if isinstance(value, Fraction):
        return _fraction_str(value)
    if isinstance(value, float | np.floating):
        fv = float(value)
        if not math.isfinite(fv):
            raise TargetError(f"{name} contains non-finite float {value!r}", code=_INVALID)
        return _canonical_zero(fv)
    if isinstance(value, str):
        return _req_valid_utf8_str(value, name)
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            ks = _req_valid_utf8_str(k, f"{name} key")
            if ks == "$f":
                raise TargetError(f"{name} uses reserved canonical key '$f'", code=_INVALID)
            frozen[ks] = _freeze_witness(v, f"{name}[{ks!r}]")
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return tuple(_freeze_witness(v, f"{name}[{i}]") for i, v in enumerate(value))
    raise TargetError(
        f"{name} contains unsupported type {type(value).__name__}",
        code=_INVALID,
    )


def _thaw_witness(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_witness(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw_witness(v) for v in value]
    return value


def _higham_gamma_exact_and_float(
    k_ops: int,
    unit_roundoff: Fraction,
) -> tuple[Fraction | None, float | None, bool]:
    """Evaluate exact Higham Lemma 3.1 ``gamma_K = K * u / (1 - K * u)`` in rational arithmetic.

    Composes directly with :func:`arah.claim.two_layer.higham_gamma` when ``arah.claim.two_layer``
    is already loaded (without triggering an eager ``torch`` import otherwise) and guarantees an
    identical rounded-up IEEE-754 float64 ceiling.
    """
    k = _req_exact_int(k_ops, "k_ops", min_value=0)
    if k == 0 or unit_roundoff == 0:
        return Fraction(0), 0.0, False
    ku = Fraction(k) * unit_roundoff
    if ku >= 1:
        return None, None, True
    exact = ku / (Fraction(1) - ku)

    two_layer_mod = sys.modules.get("arah.claim.two_layer")
    if two_layer_mod is not None:
        u_f = _fraction_to_float_or_none(unit_roundoff, round_up=False)
        if u_f is not None and Fraction(u_f) == unit_roundoff and k.bit_length() <= 53:
            fn = getattr(two_layer_mod, "higham_gamma", None)
            if callable(fn):
                try:
                    return exact, _canonical_zero(float(fn(k, u_f))), False
                except Exception:
                    pass
    return exact, _fraction_to_float_or_none(exact, round_up=True), False


# --------------------------------------------------------------------------- Engine 1: Numerics


@dataclass(frozen=True)
class FloatFormatSpec:
    """Exact parametric specification of an IEEE-754 or OCP floating-point format."""

    name: str
    ebits: int
    mbits: int
    bias: int
    non_finite: NonFiniteEncoding
    has_sign: bool = True

    def __post_init__(self) -> None:
        fname = _req_nonempty_str(self.name, "FloatFormatSpec.name")
        eb = _req_exact_int(self.ebits, "FloatFormatSpec.ebits", min_value=1, max_value=20)
        mb = _req_exact_int(self.mbits, "FloatFormatSpec.mbits", min_value=0, max_value=1024)
        bs = _req_exact_int(
            self.bias,
            "FloatFormatSpec.bias",
            min_value=-(1 << 20),
            max_value=(1 << 20),
        )
        if type(self.non_finite) is not str or self.non_finite not in _NON_FINITE_ENCODINGS:
            raise TargetError(
                f"FloatFormatSpec.non_finite must be one of {sorted(_NON_FINITE_ENCODINGS)}, "
                f"got {self.non_finite!r}",
                code=_INVALID,
            )
        hs = _req_bool(self.has_sign, "FloatFormatSpec.has_sign")
        if self.non_finite == "scale_only":
            if mb != 0:
                raise TargetError(
                    f"scale_only format {fname!r} requires mbits == 0, got {mb}",
                    code=_INVALID,
                )
            if hs:
                raise TargetError(
                    f"scale_only format {fname!r} requires has_sign == False",
                    code=_INVALID,
                )
        else:
            if mb < 1:
                raise TargetError(
                    f"floating-point format {fname!r} requires mbits >= 1, got {mb}",
                    code=_INVALID,
                )
            if self.non_finite == "ieee" and eb < 2:
                raise TargetError(
                    f"IEEE format {fname!r} requires ebits >= 2, got {eb}",
                    code=_INVALID,
                )
            if self.non_finite == "fnuz" and not hs:
                raise TargetError(
                    f"FNUZ format {fname!r} requires has_sign == True",
                    code=_INVALID,
                )

        object.__setattr__(self, "name", fname)
        object.__setattr__(self, "ebits", eb)
        object.__setattr__(self, "mbits", mb)
        object.__setattr__(self, "bias", bs)
        object.__setattr__(self, "has_sign", hs)

    @property
    def total_bits(self) -> int:
        """Total encoded bit width (sign + exponent + mantissa)."""
        return int(self.has_sign) + self.ebits + self.mbits

    @property
    def storage_bytes(self) -> int:
        """Conventional byte-addressed storage width per element."""
        tb = self.total_bits
        if tb <= 8:
            return 1
        if tb <= 16:
            return 2
        if tb <= 32:
            return 4
        return (tb + 7) // 8

    @property
    def precision_bits(self) -> int:
        """Significand precision bits (implicit leading bit + explicit mantissa bits)."""
        return self.mbits + 1

    @property
    def unit_roundoff(self) -> Fraction:
        """Exact round-to-nearest-even unit roundoff ``2^-(mbits + 1)``."""
        return Fraction(1, 1 << (self.mbits + 1))

    @property
    def min_normal_exp(self) -> int:
        """Unbiased exponent of the smallest positive normal value."""
        if self.non_finite == "scale_only":
            return -self.bias
        return 1 - self.bias

    @property
    def max_finite_exp(self) -> int:
        """Unbiased exponent of the largest finite value."""
        all_ones = (1 << self.ebits) - 1
        if self.non_finite in ("ieee", "scale_only"):
            return (all_ones - 1) - self.bias
        return all_ones - self.bias

    @property
    def max_finite_exact(self) -> Fraction:
        """Exact rational value of the largest finite representable magnitude."""
        if self.non_finite == "scale_only":
            return _pow2_fraction(self.max_finite_exp)
        # For "fn", all-ones exponent+mantissa is NaN; largest finite significand is 2^(M+1) - 2.
        sig = (1 << (self.mbits + 1)) - (2 if self.non_finite == "fn" else 1)
        return Fraction(sig, 1) * _pow2_fraction(self.max_finite_exp - self.mbits)

    @property
    def min_normal_exact(self) -> Fraction:
        """Exact rational value of the smallest positive normal value."""
        return _pow2_fraction(self.min_normal_exp)

    @property
    def min_subnormal_exact(self) -> Fraction:
        """Exact rational value of the smallest positive subnormal (or normal if scale-only)."""
        if self.non_finite == "scale_only":
            return self.min_normal_exact
        return _pow2_fraction(self.min_normal_exp - self.mbits)

    @property
    def max_finite_float(self) -> float | None:
        """Float64 approximation of ``max_finite_exact``, or ``None`` if it exceeds float64."""
        return _fraction_to_float_or_none(self.max_finite_exact, round_up=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ebits": self.ebits,
            "mbits": self.mbits,
            "bias": self.bias,
            "non_finite": self.non_finite,
            "has_sign": self.has_sign,
            "total_bits": self.total_bits,
            "precision_bits": self.precision_bits,
            "unit_roundoff_exact": _fraction_str(self.unit_roundoff),
            "min_normal_exp": self.min_normal_exp,
            "max_finite_exp": self.max_finite_exp,
            "max_finite_exact": _fraction_str(self.max_finite_exact),
            "min_normal_exact": _fraction_str(self.min_normal_exact),
            "min_subnormal_exact": _fraction_str(self.min_subnormal_exact),
            "max_finite_float": self.max_finite_float,
        }


_BUILTIN_FORMAT_SPECS: dict[str, FloatFormatSpec] = {
    "fp64": FloatFormatSpec("fp64", 11, 52, 1023, "ieee", True),
    "fp32": FloatFormatSpec("fp32", 8, 23, 127, "ieee", True),
    "tf32": FloatFormatSpec("tf32", 8, 10, 127, "ieee", True),
    "fp16": FloatFormatSpec("fp16", 5, 10, 15, "ieee", True),
    "bf16": FloatFormatSpec("bf16", 8, 7, 127, "ieee", True),
    "fp8_e4m3fn": FloatFormatSpec("fp8_e4m3fn", 4, 3, 7, "fn", True),
    "fp8_e4m3fnuz": FloatFormatSpec("fp8_e4m3fnuz", 4, 3, 8, "fnuz", True),
    "fp8_e5m2": FloatFormatSpec("fp8_e5m2", 5, 2, 15, "ieee", True),
    "fp4_e2m1": FloatFormatSpec("fp4_e2m1", 2, 1, 1, "none", True),
    "e8m0": FloatFormatSpec("e8m0", 8, 0, 127, "scale_only", False),
}

FORMAT_SPECS: Mapping[str, FloatFormatSpec] = MappingProxyType(_BUILTIN_FORMAT_SPECS)


def resolve_float_format(spec: str | FloatFormatSpec, *, name: str = "format") -> FloatFormatSpec:
    """Resolve a format name/alias or :class:`FloatFormatSpec` into a validated spec."""
    if isinstance(spec, FloatFormatSpec):
        return spec
    key = _req_nonempty_str(spec, name).strip().lower()
    canonical_key = _FORMAT_ALIASES.get(key, key)
    found = FORMAT_SPECS.get(canonical_key)
    if found is None:
        raise TargetError(
            f"unknown {name} {spec!r}; supported formats: {sorted(FORMAT_SPECS)}",
            code=_INVALID,
        )
    return found


@dataclass(frozen=True)
class ScaleUpcastAudit:
    """Exact code-range partition when upcasting block scales into a target float format."""

    scale_format: str
    target_format: str
    code_range: tuple[int, int]
    nan_code: int | None
    nan_code_in_range: bool
    safe_normal_code_range: tuple[int, int] | None
    subnormal_code_range: tuple[int, int] | None
    underflow_code_range: tuple[int, int] | None
    overflow_code_range: tuple[int, int] | None
    e_underflow_witness: int | None
    e_overflow_witness: int | None
    has_subnormal_ftz_risk: bool
    all_safe: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "scale_format": self.scale_format,
            "target_format": self.target_format,
            "code_range": list(self.code_range),
            "nan_code": self.nan_code,
            "nan_code_in_range": self.nan_code_in_range,
            "safe_normal_code_range": (
                None if self.safe_normal_code_range is None else list(self.safe_normal_code_range)
            ),
            "subnormal_code_range": (
                None if self.subnormal_code_range is None else list(self.subnormal_code_range)
            ),
            "underflow_code_range": (
                None if self.underflow_code_range is None else list(self.underflow_code_range)
            ),
            "overflow_code_range": (
                None if self.overflow_code_range is None else list(self.overflow_code_range)
            ),
            "e_underflow_witness": self.e_underflow_witness,
            "e_overflow_witness": self.e_overflow_witness,
            "has_subnormal_ftz_risk": self.has_subnormal_ftz_risk,
            "all_safe": self.all_safe,
        }


@dataclass(frozen=True)
class NumericsViolation:
    """Concrete floating-point numeric safety violation with witness and repair hint."""

    rule_id: str
    severity: SeverityLevel
    message: str
    witness: Mapping[str, Any]
    repair_hint: str

    def __post_init__(self) -> None:
        rid = _req_nonempty_str(self.rule_id, "NumericsViolation.rule_id")
        sev = _req_severity(self.severity, "NumericsViolation.severity")
        msg = _req_nonempty_str(self.message, "NumericsViolation.message")
        if not isinstance(self.witness, Mapping):
            raise TargetError("NumericsViolation.witness must be a mapping", code=_INVALID)
        wit = _freeze_witness(self.witness, "NumericsViolation.witness")
        hint = _req_nonempty_str(self.repair_hint, "NumericsViolation.repair_hint")
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "severity", sev)
        object.__setattr__(self, "message", msg)
        object.__setattr__(self, "witness", wit)
        object.__setattr__(self, "repair_hint", hint)

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "witness": _thaw_witness(self.witness),
            "repair_hint": self.repair_hint,
        }


@dataclass(frozen=True)
class KernelNumericsCertificate:
    """Formal floating-point accuracy, overflow, block-scale, and softmax certificate."""

    input_format: str
    accum_format: str
    output_format: str
    inner_dim_k: int
    tile_k: int
    num_tiles: int
    operand_max_abs: float
    intra_tile_gamma: float | None
    inter_tile_gamma: float | None
    input_round_error: float
    output_cast_error: float
    accum_relative_error_bound: float | None
    total_relative_error_bound: float | None
    worst_case_abs_error_bound: float | None
    worst_case_accum_magnitude_exact: str
    gamma_diverged: bool
    overflow_safe: bool
    scale_upcast_audit: ScaleUpcastAudit | None
    softmax_scale: float | None
    softmax_scale_safe_floor: float | None
    softmax_scale_safe: bool
    all_masked_first_tile_nan_risk: bool
    uses_fast_exp2_log2e: bool
    fast_exp2_log2e_hex: str | None
    fast_exp2_log2e_exact: str | None
    fast_exp2_log2e_rel_error_bound: float | None
    all_safe: bool
    violations: tuple[NumericsViolation, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operand_max_abs", _canonical_zero(self.operand_max_abs))
        object.__setattr__(self, "input_round_error", _canonical_zero(self.input_round_error))
        object.__setattr__(self, "output_cast_error", _canonical_zero(self.output_cast_error))
        if self.intra_tile_gamma is not None:
            object.__setattr__(self, "intra_tile_gamma", _canonical_zero(self.intra_tile_gamma))
        if self.inter_tile_gamma is not None:
            object.__setattr__(self, "inter_tile_gamma", _canonical_zero(self.inter_tile_gamma))
        if self.accum_relative_error_bound is not None:
            object.__setattr__(
                self,
                "accum_relative_error_bound",
                _canonical_zero(self.accum_relative_error_bound),
            )
        if self.total_relative_error_bound is not None:
            object.__setattr__(
                self,
                "total_relative_error_bound",
                _canonical_zero(self.total_relative_error_bound),
            )
        if self.worst_case_abs_error_bound is not None:
            object.__setattr__(
                self,
                "worst_case_abs_error_bound",
                _canonical_zero(self.worst_case_abs_error_bound),
            )
        if self.softmax_scale is not None:
            object.__setattr__(self, "softmax_scale", _canonical_zero(self.softmax_scale))
        if self.softmax_scale_safe_floor is not None:
            object.__setattr__(
                self,
                "softmax_scale_safe_floor",
                _canonical_zero(self.softmax_scale_safe_floor),
            )
        if self.fast_exp2_log2e_rel_error_bound is not None:
            object.__setattr__(
                self,
                "fast_exp2_log2e_rel_error_bound",
                _canonical_zero(self.fast_exp2_log2e_rel_error_bound),
            )
        object.__setattr__(self, "digest", canonical_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "input_format": self.input_format,
            "accum_format": self.accum_format,
            "output_format": self.output_format,
            "inner_dim_k": _json_safe_int(self.inner_dim_k),
            "tile_k": _json_safe_int(self.tile_k),
            "num_tiles": _json_safe_int(self.num_tiles),
            "operand_max_abs": self.operand_max_abs,
            "intra_tile_gamma": self.intra_tile_gamma,
            "inter_tile_gamma": self.inter_tile_gamma,
            "input_round_error": self.input_round_error,
            "output_cast_error": self.output_cast_error,
            "accum_relative_error_bound": self.accum_relative_error_bound,
            "total_relative_error_bound": self.total_relative_error_bound,
            "worst_case_abs_error_bound": self.worst_case_abs_error_bound,
            "worst_case_accum_magnitude_exact": self.worst_case_accum_magnitude_exact,
            "gamma_diverged": self.gamma_diverged,
            "overflow_safe": self.overflow_safe,
            "scale_upcast_audit": (
                None if self.scale_upcast_audit is None else self.scale_upcast_audit.to_json()
            ),
            "softmax_scale": self.softmax_scale,
            "softmax_scale_safe_floor": self.softmax_scale_safe_floor,
            "softmax_scale_safe": self.softmax_scale_safe,
            "all_masked_first_tile_nan_risk": self.all_masked_first_tile_nan_risk,
            "uses_fast_exp2_log2e": self.uses_fast_exp2_log2e,
            "fast_exp2_log2e_hex": self.fast_exp2_log2e_hex,
            "fast_exp2_log2e_exact": self.fast_exp2_log2e_exact,
            "fast_exp2_log2e_rel_error_bound": self.fast_exp2_log2e_rel_error_bound,
            "all_safe": self.all_safe,
            "violations": [v.to_json() for v in self.violations],
        }

    def to_json(self) -> dict[str, Any]:
        out = self._payload()
        out["digest"] = self.digest
        return out


def _audit_scale_upcast(
    scale_fmt: FloatFormatSpec,
    target_fmt: FloatFormatSpec,
    code_range: tuple[int, int],
) -> tuple[ScaleUpcastAudit, list[NumericsViolation]]:
    """Exact integer partition of scale codes into underflow, subnormal, normal, overflow."""
    if scale_fmt.non_finite != "scale_only":
        raise TargetError(
            f"scale_format {scale_fmt.name!r} must have non_finite='scale_only' "
            f"(pure power-of-2 exponent scale encoding), got non_finite={scale_fmt.non_finite!r}",
            code=_INVALID,
        )
    if isinstance(code_range, str | bytes) or not isinstance(code_range, Sequence):
        raise TargetError("scale_code_range must be a 2-tuple (e_lo, e_hi)", code=_INVALID)
    if len(code_range) != 2:
        raise TargetError("scale_code_range must have length 2", code=_INVALID)
    max_raw_code = (1 << scale_fmt.ebits) - 1
    e_lo = _req_exact_int(code_range[0], "scale_code_range[0]", min_value=0, max_value=max_raw_code)
    e_hi = _req_exact_int(
        code_range[1],
        "scale_code_range[1]",
        min_value=e_lo,
        max_value=max_raw_code,
    )

    nan_code: int = max_raw_code
    nan_in_range = e_lo <= nan_code <= e_hi

    # Exact exponent boundaries on scale code e for value 2^(e - scale_fmt.bias):
    # - Normal safe:   target.min_normal_exact <= 2^(e - bias) <= target.max_finite_exact
    #   Since max_finite_exact < 2^(target.max_finite_exp + 1) and >= 2^(target.max_finite_exp):
    #   2^p <= max_finite_exact  <=>  p <= target.max_finite_exp (exact for all formats!)
    # - Subnormal:     target.min_subnormal_exact <= 2^(e - bias) < target.min_normal_exact
    # - Underflow->0:  2^(e - bias) < target.min_subnormal_exact
    #   (even at half min_subnormal, IEEE RNE ties-to-even rounds to 0)
    # - Overflow:      2^(e - bias) > target.max_finite_exact
    # Exclude non-finite top code from finite scale partition.
    fin_hi = e_hi
    if fin_hi >= nan_code:
        fin_hi = nan_code - 1

    # For scale_only formats (such as e8m0), code 0 represents 2^(-bias).
    fin_lo = e_lo
    min_sub_exp = (
        target_fmt.min_normal_exp
        if target_fmt.non_finite == "scale_only"
        else target_fmt.min_normal_exp - target_fmt.mbits
    )
    min_norm_exp = target_fmt.min_normal_exp
    max_fin_exp = target_fmt.max_finite_exp

    def _intersect(lo_a: int, hi_a: int, lo_b: int, hi_b: int) -> tuple[int, int] | None:
        lo = max(lo_a, lo_b)
        hi = min(hi_a, hi_b)
        return (lo, hi) if lo <= hi else None

    if fin_lo <= fin_hi:
        bias = scale_fmt.bias
        underflow_range = _intersect(fin_lo, fin_hi, 0, min_sub_exp + bias - 1)
        subnormal_range = (
            None
            if min_sub_exp == min_norm_exp
            else _intersect(fin_lo, fin_hi, min_sub_exp + bias, min_norm_exp + bias - 1)
        )
        safe_normal_range = _intersect(fin_lo, fin_hi, min_norm_exp + bias, max_fin_exp + bias)
        overflow_range = _intersect(fin_lo, fin_hi, max_fin_exp + bias + 1, fin_hi)
    else:
        underflow_range = None
        subnormal_range = None
        safe_normal_range = None
        overflow_range = None

    e_underflow_witness = None if underflow_range is None else underflow_range[1]
    e_overflow_witness = None if overflow_range is None else overflow_range[0]

    violations: list[NumericsViolation] = []
    if nan_in_range and nan_code is not None:
        violations.append(
            NumericsViolation(
                rule_id="numerics.scale_nan_code",
                severity="critical",
                message=(
                    f"Scale code range [{e_lo}, {e_hi}] for {scale_fmt.name} includes "
                    f"non-finite code {nan_code}."
                ),
                witness={
                    "scale_format": scale_fmt.name,
                    "target_format": target_fmt.name,
                    "nan_code": nan_code,
                    "code_range": [e_lo, e_hi],
                },
                repair_hint=(
                    f"Clamp {scale_fmt.name} scale codes strictly below {nan_code} or "
                    "guard NaN scale entries before upcast."
                ),
            )
        )

    if overflow_range is not None and e_overflow_witness is not None:
        witness_exp = e_overflow_witness - scale_fmt.bias
        violations.append(
            NumericsViolation(
                rule_id="numerics.scale_upcast_overflow",
                severity="critical",
                message=(
                    f"Upcasting {scale_fmt.name} codes [{overflow_range[0]}, {overflow_range[1]}] "
                    f"to {target_fmt.name} overflows max finite "
                    f"({_fraction_str(target_fmt.max_finite_exact)}); first overflow witness "
                    f"e={e_overflow_witness} (2^{witness_exp})."
                ),
                witness={
                    "scale_format": scale_fmt.name,
                    "target_format": target_fmt.name,
                    "e_overflow_witness": e_overflow_witness,
                    "witness_exponent": witness_exp,
                    "overflow_code_range": list(overflow_range),
                    "safe_normal_code_range": (
                        None if safe_normal_range is None else list(safe_normal_range)
                    ),
                },
                repair_hint=(
                    f"Upcast {scale_fmt.name} scales to fp32 or bf16 (not {target_fmt.name}), "
                    f"or restrict scale codes to <= {max_fin_exp + scale_fmt.bias}."
                ),
            )
        )

    if underflow_range is not None and e_underflow_witness is not None:
        witness_exp = e_underflow_witness - scale_fmt.bias
        violations.append(
            NumericsViolation(
                rule_id="numerics.scale_upcast_underflow_zero",
                severity="high",
                message=(
                    f"Upcasting {scale_fmt.name} codes "
                    f"[{underflow_range[0]}, {underflow_range[1]}] "
                    f"to {target_fmt.name} underflows to exact zero; boundary witness "
                    f"e={e_underflow_witness} (2^{witness_exp} < "
                    f"{_fraction_str(target_fmt.min_subnormal_exact)})."
                ),
                witness={
                    "scale_format": scale_fmt.name,
                    "target_format": target_fmt.name,
                    "e_underflow_witness": e_underflow_witness,
                    "witness_exponent": witness_exp,
                    "underflow_code_range": list(underflow_range),
                    "safe_normal_code_range": (
                        None if safe_normal_range is None else list(safe_normal_range)
                    ),
                },
                repair_hint=(
                    f"Keep {scale_fmt.name} dequantization scales in fp32/bf16 or apply exponent "
                    f"re-biasing so scale codes stay >= {min_norm_exp + scale_fmt.bias}."
                ),
            )
        )

    audit = ScaleUpcastAudit(
        scale_format=scale_fmt.name,
        target_format=target_fmt.name,
        code_range=(e_lo, e_hi),
        nan_code=nan_code,
        nan_code_in_range=nan_in_range,
        safe_normal_code_range=safe_normal_range,
        subnormal_code_range=subnormal_range,
        underflow_code_range=underflow_range,
        overflow_code_range=overflow_range,
        e_underflow_witness=e_underflow_witness,
        e_overflow_witness=e_overflow_witness,
        has_subnormal_ftz_risk=subnormal_range is not None,
        all_safe=(not nan_in_range and overflow_range is None and underflow_range is None),
    )
    return audit, violations


def certify_kernel_numerics(
    *,
    input_format: str | FloatFormatSpec,
    accum_format: str | FloatFormatSpec,
    output_format: str | FloatFormatSpec | None = None,
    inner_dim_k: int,
    tile_k: int | None = None,
    operand_max_abs: float | Fraction = 1.0,
    scale_format: str | FloatFormatSpec | None = None,
    scale_code_range: tuple[int, int] = (0, 254),
    softmax_scale: float | Fraction | None = None,
    allow_all_masked_first_tile: bool = False,
    uses_fast_exp2_log2e: bool = False,
) -> KernelNumericsCertificate:
    """Certify mixed-precision tiled GEMM accuracy, overflow, scale upcasts, and softmax safety."""
    in_fmt = resolve_float_format(input_format, name="input_format")
    acc_fmt = resolve_float_format(accum_format, name="accum_format")
    out_fmt = (
        acc_fmt
        if output_format is None
        else resolve_float_format(output_format, name="output_format")
    )
    k_dim = _req_exact_int(inner_dim_k, "inner_dim_k", min_value=1)
    tk = k_dim if tile_k is None else _req_exact_int(tile_k, "tile_k", min_value=1)
    allow_masked = _req_bool(allow_all_masked_first_tile, "allow_all_masked_first_tile")
    fast_exp2 = _req_bool(uses_fast_exp2_log2e, "uses_fast_exp2_log2e")

    op_max_exact = _req_exact_fraction(operand_max_abs, "operand_max_abs", allow_negative=False)
    op_max_float = _fraction_to_float_or_none(op_max_exact, round_up=True)
    if op_max_float is None:
        raise TargetError("operand_max_abs overflows float64", code=_OVERFLOW)

    eff_tile_k = min(tk, k_dim)
    num_tiles = (k_dim + tk - 1) // tk

    violations: list[NumericsViolation] = []

    # 1. Exact mixed-precision tiled GEMM error bound (Higham Lemma 3.1)
    intra_exact, intra_f, intra_div = _higham_gamma_exact_and_float(
        eff_tile_k, acc_fmt.unit_roundoff
    )
    inter_exact, inter_f, inter_div = _higham_gamma_exact_and_float(
        num_tiles - 1, acc_fmt.unit_roundoff
    )
    gamma_diverged = intra_div or inter_div

    # Input rounding error on product a_i * b_i: (1 + u_in)^2 - 1 = 2*u_in + u_in^2
    u_in = in_fmt.unit_roundoff
    in_round_exact = Fraction(2) * u_in + u_in * u_in
    in_round_f = _fraction_to_float_or_none(in_round_exact, round_up=True)
    assert in_round_f is not None

    # Output cast rounding error when output_format != accum_format
    out_cast_exact = Fraction(0) if out_fmt == acc_fmt else out_fmt.unit_roundoff
    out_cast_f = _fraction_to_float_or_none(out_cast_exact, round_up=True)
    assert out_cast_f is not None

    worst_prod_exact = op_max_exact * op_max_exact
    worst_accum_exact = Fraction(k_dim) * worst_prod_exact

    if gamma_diverged or intra_exact is None or inter_exact is None:
        accum_rel_f: float | None = None
        total_rel_f: float | None = None
        worst_abs_f: float | None = None
        violations.append(
            NumericsViolation(
                rule_id="numerics.gamma_divergent",
                severity="critical",
                message=(
                    f"Higham gamma bound diverges for accum_format={acc_fmt.name} "
                    f"(u={_fraction_str(acc_fmt.unit_roundoff)}, "
                    f"tile_k={_int_to_str(eff_tile_k)}, "
                    f"num_tiles={_int_to_str(num_tiles)}): K * u >= 1."
                ),
                witness={
                    "accum_format": acc_fmt.name,
                    "inner_dim_k": k_dim,
                    "tile_k": eff_tile_k,
                    "num_tiles": num_tiles,
                    "unit_roundoff_exact": _fraction_str(acc_fmt.unit_roundoff),
                },
                repair_hint=(
                    "Promote accumulation precision to fp32 (or reduce tile_k / use pairwise "
                    "compensated reduction) so K * u_accum << 1."
                ),
            )
        )
    else:
        accum_rel_exact = (Fraction(1) + intra_exact) * (Fraction(1) + inter_exact) * (
            Fraction(1) + out_cast_exact
        ) - Fraction(1)
        total_rel_exact = (Fraction(1) + in_round_exact) * (
            Fraction(1) + accum_rel_exact
        ) - Fraction(1)
        worst_abs_exact = total_rel_exact * worst_accum_exact
        accum_rel_f = _fraction_to_float_or_none(accum_rel_exact, round_up=True)
        total_rel_f = _fraction_to_float_or_none(total_rel_exact, round_up=True)
        worst_abs_f = _fraction_to_float_or_none(worst_abs_exact, round_up=True)

    # 2. Exact operand / product / accumulator / output overflow checks
    overflow_safe = True
    if op_max_exact > in_fmt.max_finite_exact:
        overflow_safe = False
        violations.append(
            NumericsViolation(
                rule_id="numerics.input_overflow",
                severity="critical",
                message=(
                    f"Operand magnitude {_fraction_str(op_max_exact)} exceeds "
                    f"{in_fmt.name}.max_finite ({_fraction_str(in_fmt.max_finite_exact)})."
                ),
                witness={
                    "format": in_fmt.name,
                    "operand_max_abs": op_max_float,
                    "max_finite_exact": _fraction_str(in_fmt.max_finite_exact),
                },
                repair_hint=(
                    f"Apply block/tensor scaling before casting inputs to {in_fmt.name} or "
                    "widen input_format."
                ),
            )
        )

    if worst_prod_exact > acc_fmt.max_finite_exact:
        overflow_safe = False
        violations.append(
            NumericsViolation(
                rule_id="numerics.product_overflow",
                severity="critical",
                message=(
                    f"Elementwise product magnitude {_fraction_str(worst_prod_exact)} exceeds "
                    f"{acc_fmt.name}.max_finite ({_fraction_str(acc_fmt.max_finite_exact)})."
                ),
                witness={
                    "accum_format": acc_fmt.name,
                    "worst_product_exact": _fraction_str(worst_prod_exact),
                    "max_finite_exact": _fraction_str(acc_fmt.max_finite_exact),
                },
                repair_hint=(
                    f"Accumulate products in fp32 rather than {acc_fmt.name} or rescale operands."
                ),
            )
        )

    if worst_accum_exact > acc_fmt.max_finite_exact:
        overflow_safe = False
        violations.append(
            NumericsViolation(
                rule_id="numerics.accum_overflow",
                severity="critical",
                message=(
                    f"Worst-case dot-product sum K * M^2 = {_fraction_str(worst_accum_exact)} "
                    f"exceeds {acc_fmt.name}.max_finite "
                    f"({_fraction_str(acc_fmt.max_finite_exact)})."
                ),
                witness={
                    "accum_format": acc_fmt.name,
                    "inner_dim_k": k_dim,
                    "operand_max_abs": op_max_float,
                    "worst_accum_exact": _fraction_str(worst_accum_exact),
                    "max_finite_exact": _fraction_str(acc_fmt.max_finite_exact),
                },
                repair_hint=(
                    f"Promote accumulator from {acc_fmt.name} to fp32 (or apply per-tile scaling "
                    f"with inner_dim_k={_int_to_str(k_dim)})."
                ),
            )
        )

    if worst_accum_exact > out_fmt.max_finite_exact:
        overflow_safe = False
        violations.append(
            NumericsViolation(
                rule_id="numerics.output_overflow",
                severity="critical",
                message=(
                    f"Worst-case output magnitude {_fraction_str(worst_accum_exact)} exceeds "
                    f"output_format {out_fmt.name}.max_finite "
                    f"({_fraction_str(out_fmt.max_finite_exact)})."
                ),
                witness={
                    "output_format": out_fmt.name,
                    "inner_dim_k": k_dim,
                    "operand_max_abs": op_max_float,
                    "worst_accum_exact": _fraction_str(worst_accum_exact),
                    "max_finite_exact": _fraction_str(out_fmt.max_finite_exact),
                },
                repair_hint=(
                    f"Apply output scaling/normalization before casting to {out_fmt.name} or "
                    "keep output in bf16/fp32."
                ),
            )
        )

    # 3. Exact E8M0 / block-scale upcast audit
    scale_audit: ScaleUpcastAudit | None = None
    if scale_format is not None:
        sc_fmt = resolve_float_format(scale_format, name="scale_format")
        scale_audit, sc_violations = _audit_scale_upcast(sc_fmt, out_fmt, scale_code_range)
        violations.extend(sc_violations)

    # 4. Exact softmax-scale underflow & all-masked first-tile NaN audit
    softmax_scale_f: float | None = None
    softmax_floor_f: float | None = None
    softmax_safe = True
    if softmax_scale is not None:
        sm_exact = _req_exact_fraction(softmax_scale, "softmax_scale", allow_negative=True)
        sm_f = _fraction_to_float_or_none(sm_exact, round_up=False)
        if sm_f is None:
            raise TargetError("softmax_scale overflows float64", code=_OVERFLOW)
        softmax_scale_f = sm_f

        # Exact floor for exp2(log2(e) * softmax_scale * s):
        # requires softmax_scale * fp32(log2(e)) >= acc_fmt.min_normal_exact
        # (for fp32: 2^-126 / (12102203 / 2^23) ~= 8.1479e-39).
        safe_floor_exact = acc_fmt.min_normal_exact / _FP32_LOG2E_EXACT
        softmax_floor_f = _fraction_to_float_or_none(safe_floor_exact, round_up=True)

        if sm_exact <= 0:
            softmax_safe = False
            violations.append(
                NumericsViolation(
                    rule_id="numerics.softmax_scale_nonpositive",
                    severity="critical",
                    message=f"softmax_scale must be strictly positive, got {sm_f!r}.",
                    witness={"softmax_scale": sm_f},
                    repair_hint="Set softmax_scale = 1 / sqrt(head_dim) > 0.",
                )
            )
        elif sm_exact < safe_floor_exact:
            softmax_safe = False
            floor_display = (
                f"{softmax_floor_f:.6e}"
                if softmax_floor_f is not None
                else _fraction_str(safe_floor_exact)
            )
            violations.append(
                NumericsViolation(
                    rule_id="numerics.softmax_scale_underflow",
                    severity="critical",
                    message=(
                        f"softmax_scale ({sm_f:.6e}) falls below {acc_fmt.name} safe exp2/log2(e) "
                        f"normal floor ({floor_display}); softmax_scale * log2(e) can "
                        "flush to 0.0 under FTZ and produce 0.0 * (-inf) = NaN on masked keys."
                    ),
                    witness={
                        "softmax_scale": sm_f,
                        "accum_format": acc_fmt.name,
                        "safe_floor": softmax_floor_f,
                        "safe_floor_exact": _fraction_str(safe_floor_exact),
                    },
                    repair_hint=(
                        "Keep softmax_scale >= min_normal(accum_format) / log2(e) or apply "
                        "causal/padding masks after scaling rather than multiplying -inf by scale."
                    ),
                )
            )
        elif sm_exact * _FP32_LOG2E_EXACT > acc_fmt.max_finite_exact:
            softmax_safe = False
            violations.append(
                NumericsViolation(
                    rule_id="numerics.softmax_scale_overflow",
                    severity="critical",
                    message=(
                        f"softmax_scale * log2(e) overflows {acc_fmt.name}.max_finite "
                        f"({_fraction_str(acc_fmt.max_finite_exact)})."
                    ),
                    witness={
                        "softmax_scale": sm_f,
                        "accum_format": acc_fmt.name,
                        "max_finite_exact": _fraction_str(acc_fmt.max_finite_exact),
                    },
                    repair_hint="Reduce softmax_scale or accumulate attention scores in fp32.",
                )
            )

    if allow_masked:
        violations.append(
            NumericsViolation(
                rule_id="numerics.all_masked_first_tile_nan",
                severity="critical",
                message=(
                    "allow_all_masked_first_tile=True without an explicit all-masked guard risks "
                    "computing exp((-inf) - (-inf)) = exp(NaN) = NaN during online softmax update."
                ),
                witness={
                    "allow_all_masked_first_tile": True,
                    "hazard": "exp((-inf) - (-inf)) == NaN",
                },
                repair_hint=(
                    "Guard online-softmax rescale step when row_max_new == -inf (set rescale=0 "
                    "or skip masked tiles) and zero-initialize output for completely masked rows."
                ),
            )
        )

    # 5. Exact IEEE-754 fp32(log2(e)) * ln(2) constant error bound
    log2e_hex: str | None = None
    log2e_exact_s: str | None = None
    log2e_rel_err: float | None = None
    if fast_exp2:
        log2e_hex = _FP32_LOG2E_HEX
        log2e_exact_s = _fraction_str(_FP32_LOG2E_EXACT)
        err_lo = abs(_FP32_LOG2E_EXACT * _LN2_LO - Fraction(1))
        err_hi = abs(_FP32_LOG2E_EXACT * _LN2_HI - Fraction(1))
        rel_err_exact = max(err_lo, err_hi)
        log2e_rel_err = _fraction_to_float_or_none(rel_err_exact, round_up=True)

    all_safe = len(violations) == 0
    return KernelNumericsCertificate(
        input_format=in_fmt.name,
        accum_format=acc_fmt.name,
        output_format=out_fmt.name,
        inner_dim_k=k_dim,
        tile_k=tk,
        num_tiles=num_tiles,
        operand_max_abs=op_max_float,
        intra_tile_gamma=intra_f,
        inter_tile_gamma=inter_f,
        input_round_error=in_round_f,
        output_cast_error=out_cast_f,
        accum_relative_error_bound=accum_rel_f,
        total_relative_error_bound=total_rel_f,
        worst_case_abs_error_bound=worst_abs_f,
        worst_case_accum_magnitude_exact=_fraction_str(worst_accum_exact),
        gamma_diverged=gamma_diverged,
        overflow_safe=overflow_safe,
        scale_upcast_audit=scale_audit,
        softmax_scale=softmax_scale_f,
        softmax_scale_safe_floor=softmax_floor_f,
        softmax_scale_safe=softmax_safe,
        all_masked_first_tile_nan_risk=allow_masked,
        uses_fast_exp2_log2e=fast_exp2,
        fast_exp2_log2e_hex=log2e_hex,
        fast_exp2_log2e_exact=log2e_exact_s,
        fast_exp2_log2e_rel_error_bound=log2e_rel_err,
        all_safe=all_safe,
        violations=tuple(violations),
    )


# --------------------------------------------------------------------------- Engine 2: Index Math


@dataclass(frozen=True)
class IndexRange:
    """Exact arbitrary-precision non-negative integer interval ``[lo, hi]``."""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        lo_i = _req_exact_int(self.lo, "IndexRange.lo", min_value=0)
        hi_i = _req_exact_int(self.hi, "IndexRange.hi", min_value=lo_i)
        object.__setattr__(self, "lo", lo_i)
        object.__setattr__(self, "hi", hi_i)

    def to_json(self) -> dict[str, Any]:
        return {"lo": _json_safe_int(self.lo), "hi": _json_safe_int(self.hi)}


def _coerce_index_range(value: int | IndexRange, name: str) -> IndexRange:
    if isinstance(value, IndexRange):
        return value
    iv = _req_exact_int(value, name, min_value=0)
    return IndexRange(iv, iv)


def _coerce_optional_index_range(
    value: int | IndexRange | None,
    name: str,
) -> IndexRange | None:
    if value is None:
        return None
    return _coerce_index_range(value, name)


@dataclass(frozen=True)
class KernelGeometrySpec:
    """Symbolic integer interval specification of kernel launch and tensor geometry."""

    batch: int | IndexRange
    heads: int | IndexRange
    seqlen_q: int | IndexRange
    seqlen_k: int | IndexRange
    head_dim: int | IndexRange
    hidden_dim: int | IndexRange | None = None
    vocab_size: int | IndexRange | None = None
    num_experts: int | IndexRange | None = None
    page_size: int | IndexRange | None = None
    page_table_cols: int | IndexRange | None = None
    num_splits: int | IndexRange = 1
    block_m: int = 128
    block_n: int = 64
    block_k: int = 64
    index_bits: Literal[32, 64] = 32
    signed_index: bool = True
    grid_max: tuple[int, int, int] = ((1 << 31) - 1, 65535, 65535)
    uses_varlen_div: bool = False
    allows_zero_context: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "batch", _coerce_index_range(self.batch, "batch"))
        object.__setattr__(self, "heads", _coerce_index_range(self.heads, "heads"))
        object.__setattr__(self, "seqlen_q", _coerce_index_range(self.seqlen_q, "seqlen_q"))
        object.__setattr__(self, "seqlen_k", _coerce_index_range(self.seqlen_k, "seqlen_k"))
        object.__setattr__(self, "head_dim", _coerce_index_range(self.head_dim, "head_dim"))
        object.__setattr__(
            self, "hidden_dim", _coerce_optional_index_range(self.hidden_dim, "hidden_dim")
        )
        object.__setattr__(
            self, "vocab_size", _coerce_optional_index_range(self.vocab_size, "vocab_size")
        )
        object.__setattr__(
            self, "num_experts", _coerce_optional_index_range(self.num_experts, "num_experts")
        )
        object.__setattr__(
            self, "page_size", _coerce_optional_index_range(self.page_size, "page_size")
        )
        object.__setattr__(
            self,
            "page_table_cols",
            _coerce_optional_index_range(self.page_table_cols, "page_table_cols"),
        )
        object.__setattr__(self, "num_splits", _coerce_index_range(self.num_splits, "num_splits"))
        object.__setattr__(self, "block_m", _req_exact_int(self.block_m, "block_m", min_value=1))
        object.__setattr__(self, "block_n", _req_exact_int(self.block_n, "block_n", min_value=1))
        object.__setattr__(self, "block_k", _req_exact_int(self.block_k, "block_k", min_value=1))
        if isinstance(self.index_bits, bool) or self.index_bits not in (32, 64):
            bad_bits = (
                _int_to_str(int(self.index_bits))
                if isinstance(self.index_bits, int | np.integer)
                and not isinstance(self.index_bits, bool | np.bool_)
                else repr(self.index_bits)
            )
            raise TargetError(
                f"index_bits must be 32 or 64, got {bad_bits}",
                code=_INVALID,
            )
        object.__setattr__(self, "signed_index", _req_bool(self.signed_index, "signed_index"))
        if isinstance(self.grid_max, str | bytes) or not isinstance(self.grid_max, Sequence):
            raise TargetError("grid_max must be a 3-tuple of positive ints", code=_INVALID)
        if len(self.grid_max) != 3:
            raise TargetError("grid_max must have length 3", code=_INVALID)
        gmax = (
            _req_exact_int(self.grid_max[0], "grid_max[0]", min_value=1),
            _req_exact_int(self.grid_max[1], "grid_max[1]", min_value=1),
            _req_exact_int(self.grid_max[2], "grid_max[2]", min_value=1),
        )
        object.__setattr__(self, "grid_max", gmax)
        object.__setattr__(
            self, "uses_varlen_div", _req_bool(self.uses_varlen_div, "uses_varlen_div")
        )
        object.__setattr__(
            self,
            "allows_zero_context",
            _req_bool(self.allows_zero_context, "allows_zero_context"),
        )


@dataclass(frozen=True)
class IndexViolation:
    """Concrete counterexample proving an index-arithmetic overflow or boundary bug."""

    rule_id: str
    severity: SeverityLevel
    expression: str
    computed_max: int
    limit: int
    counterexample: Mapping[str, int]
    repair_hint: str

    def __post_init__(self) -> None:
        rid = _req_nonempty_str(self.rule_id, "IndexViolation.rule_id")
        sev = _req_severity(self.severity, "IndexViolation.severity")
        expr = _req_nonempty_str(self.expression, "IndexViolation.expression")
        cmax = _req_exact_int(self.computed_max, "IndexViolation.computed_max")
        lim = _req_exact_int(self.limit, "IndexViolation.limit")
        if not isinstance(self.counterexample, Mapping):
            raise TargetError("IndexViolation.counterexample must be a mapping", code=_INVALID)
        ce: dict[str, int] = {}
        for k, v in self.counterexample.items():
            ks = _req_nonempty_str(k, "IndexViolation.counterexample key")
            ce[ks] = _req_exact_int(v, f"IndexViolation.counterexample[{ks!r}]")
        hint = _req_nonempty_str(self.repair_hint, "IndexViolation.repair_hint")
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "severity", sev)
        object.__setattr__(self, "expression", expr)
        object.__setattr__(self, "computed_max", cmax)
        object.__setattr__(self, "limit", lim)
        object.__setattr__(self, "counterexample", MappingProxyType(ce))
        object.__setattr__(self, "repair_hint", hint)

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "expression": self.expression,
            "computed_max": _json_safe_int(self.computed_max),
            "limit": _json_safe_int(self.limit),
            "counterexample": {k: _json_safe_int(v) for k, v in self.counterexample.items()},
            "repair_hint": self.repair_hint,
        }


@dataclass(frozen=True)
class IndexArithmeticCertificate:
    """Formal 32-bit / 64-bit index-arithmetic and launch-grid safety certificate."""

    index_bits: int
    signed_index: bool
    index_min: int
    index_max: int
    all_safe: bool
    violations: tuple[IndexViolation, ...]
    checked_rules_count: int
    recommended_index_bits: int
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", canonical_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "index_bits": self.index_bits,
            "signed_index": self.signed_index,
            "index_min": _json_safe_int(self.index_min),
            "index_max": _json_safe_int(self.index_max),
            "all_safe": self.all_safe,
            "violations": [v.to_json() for v in self.violations],
            "checked_rules_count": self.checked_rules_count,
            "recommended_index_bits": self.recommended_index_bits,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._payload()
        out["digest"] = self.digest
        return out


def _minimal_product_witness(
    factors: Sequence[tuple[str, IndexRange]],
    limit: int,
) -> dict[str, int]:
    """Find a minimal concrete integer assignment inside ``factors`` whose product > ``limit``."""
    vals = {name: rng.hi for name, rng in factors}
    for name, rng in factors:
        other_prod = 1
        for o_name, _ in factors:
            if o_name != name:
                other_prod *= vals[o_name]
        if other_prod > 0:
            needed = (limit // other_prod) + 1
            vals[name] = max(rng.lo, min(rng.hi, needed))
    return vals


def _minimal_tile_loop_witness(rng: IndexRange, block: int, limit: int) -> int:
    """Smallest ``n in [rng.lo, rng.hi]`` such that ``ceil(n / block) * block > limit``."""
    first_bad = (limit // block) * block + 1
    return max(rng.lo, min(rng.hi, first_bad))


def certify_index_arithmetic(spec: KernelGeometrySpec) -> IndexArithmeticCertificate:
    """Prove 32-bit/64-bit index safety or produce minimal concrete overflow/boundary witnesses."""
    if not isinstance(spec, KernelGeometrySpec):
        raise TargetError(
            f"spec must be a KernelGeometrySpec, got {type(spec).__name__}",
            code=_INVALID,
        )

    bits = spec.index_bits
    if spec.signed_index:
        int_min = -(1 << (bits - 1))
        int_max = (1 << (bits - 1)) - 1
    else:
        int_min = 0
        int_max = (1 << bits) - 1

    batch = _coerce_index_range(spec.batch, "batch")
    heads = _coerce_index_range(spec.heads, "heads")
    seqlen_q = _coerce_index_range(spec.seqlen_q, "seqlen_q")
    seqlen_k = _coerce_index_range(spec.seqlen_k, "seqlen_k")
    head_dim = _coerce_index_range(spec.head_dim, "head_dim")
    hidden_dim = _coerce_optional_index_range(spec.hidden_dim, "hidden_dim")
    vocab_size = _coerce_optional_index_range(spec.vocab_size, "vocab_size")
    num_experts = _coerce_optional_index_range(spec.num_experts, "num_experts")
    page_size = _coerce_optional_index_range(spec.page_size, "page_size")
    page_table_cols = _coerce_optional_index_range(spec.page_table_cols, "page_table_cols")
    num_splits = _coerce_index_range(spec.num_splits, "num_splits")

    violations: list[IndexViolation] = []
    checked = 0
    max_index_overflow_val = 0

    def _check_product(
        rule_id: str,
        expr: str,
        factors: Sequence[tuple[str, IndexRange]],
        hint: str,
    ) -> None:
        nonlocal checked, max_index_overflow_val
        checked += 1
        prod_hi = 1
        for _, rng in factors:
            prod_hi *= rng.hi
        if prod_hi > int_max:
            max_index_overflow_val = max(max_index_overflow_val, prod_hi)
            ce = _minimal_product_witness(factors, int_max)
            violations.append(
                IndexViolation(
                    rule_id=rule_id,
                    severity="critical",
                    expression=expr,
                    computed_max=prod_hi,
                    limit=int_max,
                    counterexample=ce,
                    repair_hint=hint,
                )
            )

    promote_hint = (
        "Promote pointer/offset index arithmetic to 64-bit integers (int64) before multiplying "
        "batch, head, sequence, or feature strides."
    )

    # 1. Output / LSE / Attention offset & batch stride overflow
    _check_product(
        "index.attn_lse_offset_overflow",
        "batch * heads * seqlen_q",
        [("batch", batch), ("heads", heads), ("seqlen_q", seqlen_q)],
        promote_hint,
    )
    _check_product(
        "index.attn_output_offset_overflow",
        "batch * heads * seqlen_q * head_dim",
        [("batch", batch), ("heads", heads), ("seqlen_q", seqlen_q), ("head_dim", head_dim)],
        promote_hint,
    )
    _check_product(
        "index.attn_kv_offset_overflow",
        "batch * heads * seqlen_k * head_dim",
        [("batch", batch), ("heads", heads), ("seqlen_k", seqlen_k), ("head_dim", head_dim)],
        promote_hint,
    )
    _check_product(
        "index.head_seq_q_stride_overflow",
        "heads * seqlen_q",
        [("heads", heads), ("seqlen_q", seqlen_q)],
        promote_hint,
    )
    _check_product(
        "index.head_seq_k_stride_overflow",
        "heads * seqlen_k",
        [("heads", heads), ("seqlen_k", seqlen_k)],
        promote_hint,
    )
    if hidden_dim is not None:
        _check_product(
            "index.hidden_stride_overflow",
            "batch * seqlen_q * hidden_dim",
            [("batch", batch), ("seqlen_q", seqlen_q), ("hidden_dim", hidden_dim)],
            promote_hint,
        )
    if vocab_size is not None:
        _check_product(
            "index.vocab_logit_offset_overflow",
            "batch * seqlen_q * vocab_size",
            [("batch", batch), ("seqlen_q", seqlen_q), ("vocab_size", vocab_size)],
            promote_hint,
        )
    if num_splits.hi > 1:
        _check_product(
            "index.split_lse_offset_overflow",
            "num_splits * batch * heads * seqlen_q",
            [
                ("num_splits", num_splits),
                ("batch", batch),
                ("heads", heads),
                ("seqlen_q", seqlen_q),
            ],
            promote_hint,
        )
        _check_product(
            "index.split_seq_offset_overflow",
            "num_splits * seqlen_q",
            [("num_splits", num_splits), ("seqlen_q", seqlen_q)],
            promote_hint,
        )
        _check_product(
            "index.split_output_offset_overflow",
            "num_splits * batch * heads * seqlen_q * head_dim",
            [
                ("num_splits", num_splits),
                ("batch", batch),
                ("heads", heads),
                ("seqlen_q", seqlen_q),
                ("head_dim", head_dim),
            ],
            promote_hint,
        )

    # 2. Paged-KV total key count & ceil_div wrap
    if page_table_cols is not None and page_size is not None:
        _check_product(
            "index.paged_kv_total_keys_overflow",
            "page_table_cols * page_size",
            [("page_table_cols", page_table_cols), ("page_size", page_size)],
            (
                "Compute paged-KV token offsets in int64 before multiplying "
                "page_table_cols * page_size."
            ),
        )
        _check_product(
            "index.paged_kv_batch_table_overflow",
            "batch * page_table_cols * page_size",
            [("batch", batch), ("page_table_cols", page_table_cols), ("page_size", page_size)],
            "Compute batched paged-KV table offsets in int64.",
        )

    def _check_ceil_div_wrap(rule_id: str, dim_name: str, rng: IndexRange, block: int) -> None:
        nonlocal checked, max_index_overflow_val
        checked += 1
        sum_hi = rng.hi + block - 1
        if sum_hi > int_max:
            max_index_overflow_val = max(max_index_overflow_val, sum_hi)
            w_val = max(rng.lo, min(rng.hi, int_max - block + 2))
            block_s = _int_to_str(block)
            violations.append(
                IndexViolation(
                    rule_id=rule_id,
                    severity="critical",
                    expression=f"{dim_name} + {block_s} - 1",
                    computed_max=sum_hi,
                    limit=int_max,
                    counterexample={dim_name: w_val, "block_size": block},
                    repair_hint=(
                        f"Replace ({dim_name} + {block_s} - 1) // {block_s} with overflow-safe "
                        f"int64 arithmetic or ({dim_name} - 1) // {block_s} + 1 for {dim_name} > 0."
                    ),
                )
            )

    _check_ceil_div_wrap("index.ceil_div_seqlen_k_wrap", "seqlen_k", seqlen_k, spec.block_n)
    _check_ceil_div_wrap("index.ceil_div_seqlen_q_wrap", "seqlen_q", seqlen_q, spec.block_m)
    _check_ceil_div_wrap("index.ceil_div_head_dim_wrap", "head_dim", head_dim, spec.block_k)
    if hidden_dim is not None:
        _check_ceil_div_wrap("index.ceil_div_hidden_wrap", "hidden_dim", hidden_dim, spec.block_k)
    if page_size is not None and page_size.hi >= 1:
        _check_ceil_div_wrap(
            "index.ceil_div_seqlen_k_page_wrap", "seqlen_k", seqlen_k, page_size.hi
        )

    # 3. Tile-loop counter non-termination wrap: ceil(n / block) * block > int_max
    def _check_tile_loop_wrap(rule_id: str, dim_name: str, rng: IndexRange, block: int) -> None:
        nonlocal checked, max_index_overflow_val
        checked += 1
        if rng.hi == 0:
            return
        final_counter = ((rng.hi + block - 1) // block) * block
        if final_counter > int_max:
            max_index_overflow_val = max(max_index_overflow_val, final_counter)
            w_val = _minimal_tile_loop_witness(rng, block, int_max)
            block_s = _int_to_str(block)
            violations.append(
                IndexViolation(
                    rule_id=rule_id,
                    severity="critical",
                    expression=f"ceil({dim_name} / {block_s}) * {block_s}",
                    computed_max=final_counter,
                    limit=int_max,
                    counterexample={dim_name: w_val, "block_size": block},
                    repair_hint=(
                        f"Use a 64-bit tile-loop induction variable (or iterate over tile indices "
                        f"t in [0, cdiv({dim_name}, {block_s}))) so i += {block_s} cannot wrap."
                    ),
                )
            )

    _check_tile_loop_wrap("index.tile_loop_seqlen_k_wrap", "seqlen_k", seqlen_k, spec.block_n)
    _check_tile_loop_wrap("index.tile_loop_seqlen_q_wrap", "seqlen_q", seqlen_q, spec.block_m)
    _check_tile_loop_wrap("index.tile_loop_head_dim_wrap", "head_dim", head_dim, spec.block_k)
    if hidden_dim is not None:
        _check_tile_loop_wrap("index.tile_loop_hidden_wrap", "hidden_dim", hidden_dim, spec.block_k)

    # 4. MoE token-expert stride overflow
    if num_experts is not None:
        _check_product(
            "index.moe_token_expert_overflow",
            "batch * seqlen_q * num_experts",
            [("batch", batch), ("seqlen_q", seqlen_q), ("num_experts", num_experts)],
            promote_hint,
        )
        if hidden_dim is not None:
            _check_product(
                "index.moe_expert_hidden_overflow",
                "num_experts * hidden_dim",
                [("num_experts", num_experts), ("hidden_dim", hidden_dim)],
                promote_hint,
            )
            _check_product(
                "index.moe_token_expert_hidden_overflow",
                "batch * seqlen_q * num_experts * hidden_dim",
                [
                    ("batch", batch),
                    ("seqlen_q", seqlen_q),
                    ("num_experts", num_experts),
                    ("hidden_dim", hidden_dim),
                ],
                promote_hint,
            )

    # 5. Launch grid underflow / overflow: grid = (cdiv(seqlen_q, block_m), batch, heads)
    gx_max, gy_max, gz_max = spec.grid_max
    grid_x_lo = 0 if seqlen_q.lo == 0 else (seqlen_q.lo + spec.block_m - 1) // spec.block_m
    grid_x_hi = 0 if seqlen_q.hi == 0 else (seqlen_q.hi + spec.block_m - 1) // spec.block_m

    checked += 3
    if grid_x_lo == 0 or batch.lo == 0 or heads.lo == 0:
        ce_zero: dict[str, int] = {}
        if grid_x_lo == 0:
            ce_zero["seqlen_q"] = 0
        if batch.lo == 0:
            ce_zero["batch"] = 0
        if heads.lo == 0:
            ce_zero["heads"] = 0
        violations.append(
            IndexViolation(
                rule_id="index.grid_launch_zero",
                severity="high",
                expression="min(grid_x, grid_y, grid_z)",
                computed_max=0,
                limit=1,
                counterexample=ce_zero,
                repair_hint=(
                    "Guard host-side kernel launch with an early return when seqlen_q == 0, "
                    "batch == 0, or heads == 0 to avoid an invalid zero-extent grid launch."
                ),
            )
        )

    if grid_x_hi > gx_max:
        w_sq = max(seqlen_q.lo, min(seqlen_q.hi, gx_max * spec.block_m + 1))
        violations.append(
            IndexViolation(
                rule_id="index.grid_x_overflow",
                severity="critical",
                expression=f"ceil(seqlen_q / {_int_to_str(spec.block_m)})",
                computed_max=grid_x_hi,
                limit=gx_max,
                counterexample={"seqlen_q": w_sq, "block_m": spec.block_m},
                repair_hint=(
                    f"Tile persistently across grid_x <= {_int_to_str(gx_max)} or increase "
                    "block_m so grid_x never exceeds hardware launch limit."
                ),
            )
        )
    if batch.hi > gy_max:
        w_b = max(batch.lo, min(batch.hi, gy_max + 1))
        violations.append(
            IndexViolation(
                rule_id="index.grid_y_overflow",
                severity="critical",
                expression="grid_y = batch",
                computed_max=batch.hi,
                limit=gy_max,
                counterexample={"batch": w_b},
                repair_hint=(
                    f"Move batch > {_int_to_str(gy_max)} to grid_x "
                    f"(max {_int_to_str(gx_max)}) or iterate persistently "
                    "inside the kernel to prevent silent grid_y launch failure."
                ),
            )
        )
    if heads.hi > gz_max:
        w_h = max(heads.lo, min(heads.hi, gz_max + 1))
        violations.append(
            IndexViolation(
                rule_id="index.grid_z_overflow",
                severity="critical",
                expression="grid_z = heads",
                computed_max=heads.hi,
                limit=gz_max,
                counterexample={"heads": w_h},
                repair_hint=(
                    f"Fold heads > {_int_to_str(gz_max)} into grid_x or use a persistent tile "
                    "loop to prevent silent grid_z launch failure."
                ),
            )
        )

    # 6. Zero-extent, divide-by-zero, empty-page-table, and split-combine edge cases
    checked += 6
    if seqlen_q.lo == 0:
        violations.append(
            IndexViolation(
                rule_id="index.zero_seqlen_q",
                severity="high",
                expression="seqlen_q",
                computed_max=0,
                limit=1,
                counterexample={"seqlen_q": 0},
                repair_hint="Add an explicit early-exit check for seqlen_q == 0 before launch.",
            )
        )
    if spec.uses_varlen_div and seqlen_k.lo == 0:
        violations.append(
            IndexViolation(
                rule_id="index.varlen_div_by_zero_seqlen_k",
                severity="critical",
                expression="varlen_div(seqlen_k)",
                computed_max=0,
                limit=1,
                counterexample={"seqlen_k": 0},
                repair_hint=(
                    "Guard variable-length block scheduler against seqlen_k == 0 before "
                    "dividing or computing modulo by seqlen_k / num_k_tiles."
                ),
            )
        )
    elif seqlen_k.lo == 0 and not spec.allows_zero_context:
        violations.append(
            IndexViolation(
                rule_id="index.zero_seqlen_k",
                severity="high",
                expression="seqlen_k",
                computed_max=0,
                limit=1,
                counterexample={"seqlen_k": 0},
                repair_hint=(
                    "Handle zero-context KV sequences explicitly (zero output and set LSE=-inf) "
                    "and set allows_zero_context=True once guarded."
                ),
            )
        )
    if head_dim.lo == 0:
        violations.append(
            IndexViolation(
                rule_id="index.zero_head_dim",
                severity="critical",
                expression="head_dim",
                computed_max=0,
                limit=1,
                counterexample={"head_dim": 0},
                repair_hint="Enforce head_dim >= 1 before computing 1/sqrt(head_dim) or MMA tiles.",
            )
        )
    if batch.lo == 0:
        violations.append(
            IndexViolation(
                rule_id="index.zero_batch",
                severity="high",
                expression="batch",
                computed_max=0,
                limit=1,
                counterexample={"batch": 0},
                repair_hint=(
                    "Return an empty output tensor on host before launching for batch == 0."
                ),
            )
        )
    if heads.lo == 0:
        violations.append(
            IndexViolation(
                rule_id="index.zero_heads",
                severity="critical",
                expression="heads",
                computed_max=0,
                limit=1,
                counterexample={"heads": 0},
                repair_hint="Enforce heads >= 1 before kernel dispatch.",
            )
        )
    if hidden_dim is not None:
        checked += 1
        if hidden_dim.lo == 0:
            violations.append(
                IndexViolation(
                    rule_id="index.zero_hidden_dim",
                    severity="critical",
                    expression="hidden_dim",
                    computed_max=0,
                    limit=1,
                    counterexample={"hidden_dim": 0},
                    repair_hint="Enforce hidden_dim >= 1 before launching MLP/projection kernels.",
                )
            )
    if vocab_size is not None:
        checked += 1
        if vocab_size.lo == 0:
            violations.append(
                IndexViolation(
                    rule_id="index.zero_vocab_size",
                    severity="critical",
                    expression="vocab_size",
                    computed_max=0,
                    limit=1,
                    counterexample={"vocab_size": 0},
                    repair_hint=(
                        "Enforce vocab_size >= 1 before launching logit/cross-entropy kernels."
                    ),
                )
            )
    if num_experts is not None:
        checked += 1
        if num_experts.lo == 0:
            violations.append(
                IndexViolation(
                    rule_id="index.zero_num_experts",
                    severity="critical",
                    expression="num_experts",
                    computed_max=0,
                    limit=1,
                    counterexample={"num_experts": 0},
                    repair_hint="Enforce num_experts >= 1 before routing or launching MoE kernels.",
                )
            )
    if (page_table_cols is not None and page_table_cols.lo == 0) or (
        page_size is not None and page_size.lo == 0
    ):
        checked += 1
        ce_pt: dict[str, int] = {}
        if page_table_cols is not None and page_table_cols.lo == 0:
            ce_pt["page_table_cols"] = 0
        if page_size is not None and page_size.lo == 0:
            ce_pt["page_size"] = 0
        violations.append(
            IndexViolation(
                rule_id="index.empty_page_table",
                severity="critical",
                expression="min(page_table_cols, page_size)",
                computed_max=0,
                limit=1,
                counterexample=ce_pt,
                repair_hint=(
                    "Require page_size >= 1 and page_table_cols >= 1 (or bypass paged-KV "
                    "addressing when the page table is empty)."
                ),
            )
        )
    if num_splits.lo == 0:
        checked += 1
        violations.append(
            IndexViolation(
                rule_id="index.zero_num_splits",
                severity="critical",
                expression="num_splits",
                computed_max=0,
                limit=1,
                counterexample={"num_splits": 0},
                repair_hint="Enforce num_splits >= 1 before partitioning KV length by num_splits.",
            )
        )
    elif num_splits.lo == 1 and num_splits.hi > 1:
        checked += 1
        violations.append(
            IndexViolation(
                rule_id="index.split_combine_single_split_edge",
                severity="medium",
                expression="num_splits == 1 in dynamic split-K combine path",
                computed_max=1,
                limit=2,
                counterexample={"num_splits": 1},
                repair_hint=(
                    "Dispatch non-split kernel when num_splits == 1 or ensure split-combine "
                    "buffer allocation and reduction handle num_splits == 1 safely."
                ),
            )
        )

    rec_bits: int = bits
    if max_index_overflow_val > int_max:
        int64_max = (1 << 63) - 1 if spec.signed_index else (1 << 64) - 1
        rec_bits = 64 if bits == 32 and max_index_overflow_val <= int64_max else 128

    return IndexArithmeticCertificate(
        index_bits=bits,
        signed_index=spec.signed_index,
        index_min=int_min,
        index_max=int_max,
        all_safe=len(violations) == 0,
        violations=tuple(violations),
        checked_rules_count=checked,
        recommended_index_bits=rec_bits,
    )


# --------------------------------------------------------------------------- Engine 3: Memory


@dataclass(frozen=True)
class TileMemorySpec:
    """Exact specification of tiled buffer layout, vector alignment, and write footprint."""

    buffer_shape: tuple[int, ...]
    buffer_strides: tuple[int, ...] | None = None
    elem_bytes: int = 2
    base_ptr_offset_bytes: int = 0
    vector_align_bytes: int = 16
    tile_m: int = 128
    tile_n: int = 64
    is_write: bool = True
    predicated_tail: bool = True
    group_row_counts: Sequence[int] | None = None
    padding_elements: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.buffer_shape, str | bytes) or not isinstance(
            self.buffer_shape, Sequence
        ):
            raise TargetError(
                "TileMemorySpec.buffer_shape must be a non-empty sequence of ints >= 0",
                code=_INVALID,
            )
        if len(self.buffer_shape) == 0:
            raise TargetError("TileMemorySpec.buffer_shape must not be empty", code=_INVALID)
        shape = tuple(
            _req_exact_int(d, f"buffer_shape[{i}]", min_value=0)
            for i, d in enumerate(self.buffer_shape)
        )

        strides: tuple[int, ...] | None
        if self.buffer_strides is None:
            strides = None
        else:
            if isinstance(self.buffer_strides, str | bytes) or not isinstance(
                self.buffer_strides, Sequence
            ):
                raise TargetError(
                    "TileMemorySpec.buffer_strides must be a sequence of ints or None",
                    code=_INVALID,
                )
            if len(self.buffer_strides) != len(shape):
                raise TargetError(
                    f"buffer_strides length ({len(self.buffer_strides)}) must match "
                    f"buffer_shape length ({len(shape)})",
                    code=_INVALID,
                )
            strides = tuple(
                _req_exact_int(s, f"buffer_strides[{i}]") for i, s in enumerate(self.buffer_strides)
            )

        eb = _req_exact_int(self.elem_bytes, "elem_bytes", min_value=1)
        bpo = _req_exact_int(self.base_ptr_offset_bytes, "base_ptr_offset_bytes", min_value=0)
        va = _req_exact_int(self.vector_align_bytes, "vector_align_bytes", min_value=1)
        tm = _req_exact_int(self.tile_m, "tile_m", min_value=1)
        tn = _req_exact_int(self.tile_n, "tile_n", min_value=1)
        iw = _req_bool(self.is_write, "is_write")
        pt = _req_bool(self.predicated_tail, "predicated_tail")
        pad = _req_exact_int(self.padding_elements, "padding_elements", min_value=0)

        groups: tuple[int, ...] | None
        if self.group_row_counts is None:
            groups = None
        else:
            if isinstance(self.group_row_counts, str | bytes) or not isinstance(
                self.group_row_counts, Sequence
            ):
                raise TargetError(
                    "TileMemorySpec.group_row_counts must be a non-empty sequence of ints >= 0",
                    code=_INVALID,
                )
            if len(self.group_row_counts) == 0:
                raise TargetError(
                    "TileMemorySpec.group_row_counts must not be empty", code=_INVALID
                )
            groups = tuple(
                _req_exact_int(g, f"group_row_counts[{i}]", min_value=0)
                for i, g in enumerate(self.group_row_counts)
            )

        object.__setattr__(self, "buffer_shape", shape)
        object.__setattr__(self, "buffer_strides", strides)
        object.__setattr__(self, "elem_bytes", eb)
        object.__setattr__(self, "base_ptr_offset_bytes", bpo)
        object.__setattr__(self, "vector_align_bytes", va)
        object.__setattr__(self, "tile_m", tm)
        object.__setattr__(self, "tile_n", tn)
        object.__setattr__(self, "is_write", iw)
        object.__setattr__(self, "predicated_tail", pt)
        object.__setattr__(self, "group_row_counts", groups)
        object.__setattr__(self, "padding_elements", pad)


@dataclass(frozen=True)
class FootprintViolation:
    """Concrete alignment, out-of-bounds, stride, or write-overlap violation."""

    rule_id: str
    severity: SeverityLevel
    message: str
    witness: Mapping[str, Any]
    repair_hint: str

    def __post_init__(self) -> None:
        rid = _req_nonempty_str(self.rule_id, "FootprintViolation.rule_id")
        sev = _req_severity(self.severity, "FootprintViolation.severity")
        msg = _req_nonempty_str(self.message, "FootprintViolation.message")
        if not isinstance(self.witness, Mapping):
            raise TargetError("FootprintViolation.witness must be a mapping", code=_INVALID)
        wit = _freeze_witness(self.witness, "FootprintViolation.witness")
        hint = _req_nonempty_str(self.repair_hint, "FootprintViolation.repair_hint")
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "severity", sev)
        object.__setattr__(self, "message", msg)
        object.__setattr__(self, "witness", wit)
        object.__setattr__(self, "repair_hint", hint)

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "witness": _thaw_witness(self.witness),
            "repair_hint": self.repair_hint,
        }


@dataclass(frozen=True)
class TileFootprintCertificate:
    """Exact tile memory-footprint, vector-alignment, and write-disjointness certificate."""

    all_safe: bool
    alignment_safe: bool
    bounds_safe: bool
    disjoint_writes_safe: bool
    min_byte_accessed: int
    max_byte_accessed: int
    buffer_bytes: int
    violations: tuple[FootprintViolation, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", canonical_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "all_safe": self.all_safe,
            "alignment_safe": self.alignment_safe,
            "bounds_safe": self.bounds_safe,
            "disjoint_writes_safe": self.disjoint_writes_safe,
            "min_byte_accessed": _json_safe_int(self.min_byte_accessed),
            "max_byte_accessed": _json_safe_int(self.max_byte_accessed),
            "buffer_bytes": _json_safe_int(self.buffer_bytes),
            "violations": [v.to_json() for v in self.violations],
        }

    def to_json(self) -> dict[str, Any]:
        out = self._payload()
        out["digest"] = self.digest
        return out


def _contiguous_row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = running
        running *= max(1, shape[i])
    return tuple(out)


def _enum_bounded_signed_diffs(
    axes: Sequence[tuple[int, int, int]],
    *,
    state_limit: int = 4096,
) -> tuple[dict[int, tuple[int, ...]], tuple[int, ...] | None]:
    """Enumerate bounded non-zero signed coordinate differences over ``axes``."""
    max_span_dim = max((d - 1 for _, _, d in axes), default=0)
    rad = 1
    while rad < max_span_dim:
        nxt_prod = 1
        for _, _, d in axes:
            nxt_prod *= 2 * min(d - 1, rad + 1) + 1
            if nxt_prod > state_limit:
                break
        if nxt_prod > state_limit:
            break
        rad += 1

    # Layer-by-layer build keeping at most state_limit states (including origin).
    layer: list[tuple[int, tuple[int, ...]]] = [(0, ())]
    for s_i, _, dim_i in axes:
        bound = min(dim_i - 1, rad)
        nxt_layer: list[tuple[int, tuple[int, ...]]] = []
        for acc, tup in layer:
            for dv in range(-bound, bound + 1):
                nxt_layer.append((acc + dv * s_i, (*tup, dv)))
                if len(nxt_layer) >= state_limit:
                    break
            if len(nxt_layer) >= state_limit:
                break
        layer = nxt_layer

    states: dict[int, tuple[int, ...]] = {}
    for acc, tup in layer:
        if any(v != 0 for v in tup):
            if acc == 0:
                return states, tup
            if acc not in states:
                states[acc] = tup
    return states, None


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return ``(g, x, y)`` such that ``g = gcd(a, b) >= 0`` and ``a * x + b * y == g``."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _find_multi_axis_stride_collision(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    cand: Sequence[tuple[int, int, int]],
) -> tuple[list[int], list[int]] | None:
    """Find an exact colliding coordinate pair ``(coord_a, coord_b)`` over ``cand`` axes."""
    n_axes = len(shape)

    # 1. Exact greedy single-step decomposition of s_k over smaller-stride axes.
    for k in range(len(cand) - 1, 1, -1):
        s_k, ax_k, _ = cand[k]
        rem = s_k
        ca = [0] * n_axes
        for s_j, ax_j, dim_j in reversed(cand[:k]):
            take = min(dim_j - 1, rem // s_j)
            ca[ax_j] = take
            rem -= take * s_j
        if rem == 0:
            cb = [0] * n_axes
            cb[ax_k] = 1
            return ca, cb

    # 2. Exact extended-GCD 3-axis linear Diophantine solver over triples (i, j, k).
    m_cand = len(cand)
    n_triples = (m_cand * (m_cand - 1) * (m_cand - 2)) // 6
    per_triple_c_limit = 4096 if n_triples <= 32 else max(16, (32 * 4096) // n_triples)
    exhausted_3axis = m_cand == 3
    for i in range(m_cand - 2):
        s_i, ax_i, d_i = cand[i]
        lim_a = d_i - 1
        for j in range(i + 1, m_cand - 1):
            s_j, ax_j, d_j = cand[j]
            lim_b = d_j - 1
            g_ij, x0, y0 = _extended_gcd(s_i, s_j)
            step_a = s_j // g_ij
            step_b = s_i // g_ij
            max_rhs = lim_a * s_i + lim_b * s_j
            for k in range(j + 1, m_cand):
                s_k, ax_k, d_k = cand[k]
                step_c = g_ij // math.gcd(g_ij, s_k)
                max_c = min(d_k - 1, max_rhs // s_k)
                if max_c < step_c:
                    continue
                c_cap = min(max_c, step_c * per_triple_c_limit)
                if c_cap < max_c:
                    exhausted_3axis = False
                for c in range(step_c, c_cap + 1, step_c):
                    mult = (c * s_k) // g_ij
                    a0 = x0 * mult
                    b0 = y0 * mult
                    t_lo_a = (-lim_a - a0 + step_a - 1) // step_a
                    t_hi_a = (lim_a - a0) // step_a
                    t_lo_b = (b0 - lim_b + step_b - 1) // step_b
                    t_hi_b = (b0 + lim_b) // step_b
                    t_lo = max(t_lo_a, t_lo_b)
                    t_hi = min(t_hi_a, t_hi_b)
                    if t_lo <= t_hi:
                        for t in range(t_lo, t_hi + 1):
                            a_val = a0 + t * step_a
                            b_val = b0 - t * step_b
                            if a_val == 0 and b_val == 0:
                                continue
                            ca = [0] * n_axes
                            cb = [0] * n_axes
                            if a_val > 0:
                                ca[ax_i] = a_val
                            elif a_val < 0:
                                cb[ax_i] = -a_val
                            if b_val > 0:
                                ca[ax_j] = b_val
                            elif b_val < 0:
                                cb[ax_j] = -b_val
                            cb[ax_k] = c
                            off_a = sum(cv * st for cv, st in zip(ca, strides, strict=True))
                            off_b = sum(cv * st for cv, st in zip(cb, strides, strict=True))
                            assert ca != cb
                            assert off_a == off_b
                            return ca, cb

    if exhausted_3axis:
        return None

    # 3. Exact full enumeration when product of candidate dimensions is small.
    prod_dims = 1
    for _, _, d in cand:
        prod_dims *= d
        if prod_dims > 65536:
            break

    if prod_dims <= 65536:
        seen: dict[int, tuple[int, ...]] = {0: ()}
        for s_i, _, dim_i in cand:
            nxt_seen: dict[int, tuple[int, ...]] = {}
            for off_prev, tup_prev in seen.items():
                for v in range(dim_i):
                    new_off = off_prev + v * s_i
                    new_tup = (*tup_prev, v)
                    existing = nxt_seen.get(new_off)
                    if existing is not None:
                        ca = [0] * n_axes
                        cb = [0] * n_axes
                        for c_idx, val in enumerate(existing):
                            ca[cand[c_idx][1]] = val
                        for c_idx, val in enumerate(new_tup):
                            cb[cand[c_idx][1]] = val
                        return ca, cb
                    nxt_seen[new_off] = new_tup
            seen = nxt_seen
        return None

    # 4. Bounded meet-in-the-middle over signed differences for large shapes.
    mid = len(cand) // 2
    left = cand[:mid]
    right = cand[mid:]
    left_states, left_zero = _enum_bounded_signed_diffs(left)
    diff_vec: tuple[int, ...] | None = None
    if left_zero is not None:
        diff_vec = (*left_zero, *([0] * len(right)))
    else:
        right_states, right_zero = _enum_bounded_signed_diffs(right)
        if right_zero is not None:
            diff_vec = (*([0] * len(left)), *right_zero)
        else:
            for r_sum, r_tup in right_states.items():
                l_tup = left_states.get(-r_sum)
                if l_tup is not None:
                    diff_vec = (*l_tup, *r_tup)
                    break

    if diff_vec is None:
        return None

    ca = [0] * n_axes
    cb = [0] * n_axes
    for (_, ax_i, _), dv in zip(cand, diff_vec, strict=True):
        if dv > 0:
            ca[ax_i] = dv
        elif dv < 0:
            cb[ax_i] = -dv
    off_a = sum(c * s for c, s in zip(ca, strides, strict=True))
    off_b = sum(c * s for c, s in zip(cb, strides, strict=True))
    assert ca != cb
    assert off_a == off_b
    return ca, cb


@dataclass(frozen=True)
class _StrideCollisionWitness:
    """Exact colliding coordinate pair witnessing non-injective strides for a shape."""

    kind: Literal["zero_stride", "pairwise", "multi_axis"]
    axes: tuple[int, ...]
    strides: tuple[int, ...]
    coord_a: list[int]
    coord_b: list[int]
    linear_offset: int


def _find_stride_collisions_for_shape(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    *,
    first_only: bool = False,
) -> list[_StrideCollisionWitness]:
    """Find exact stride collisions (zero-stride, pairwise GCD, or multi-axis) for ``shape``."""
    if any(s < 0 for s in strides):
        return []
    active_axes = [(strides[i], i, shape[i]) for i in range(len(shape)) if shape[i] > 1]
    active_axes.sort(key=lambda item: (item[0], item[1]))
    pos_axes: list[tuple[int, int, int]] = []
    collisions: list[_StrideCollisionWitness] = []

    for s_k, ax_k, dim_k in active_axes:
        if s_k == 0:
            coord_a = [0] * len(shape)
            coord_b = [0] * len(shape)
            coord_b[ax_k] = 1
            collisions.append(
                _StrideCollisionWitness(
                    kind="zero_stride",
                    axes=(ax_k,),
                    strides=(0,),
                    coord_a=coord_a,
                    coord_b=coord_b,
                    linear_offset=0,
                )
            )
            if first_only:
                return collisions
        else:
            pos_axes.append((s_k, ax_k, dim_k))

    found_pairwise = False
    for p_idx in range(len(pos_axes)):
        s_j, ax_j, dim_j = pos_axes[p_idx]
        for q_idx in range(p_idx + 1, len(pos_axes)):
            s_k, ax_k, dim_k = pos_axes[q_idx]
            g = math.gcd(s_j, s_k)
            step_j = s_k // g
            step_k = s_j // g
            if step_j < dim_j and step_k < dim_k:
                found_pairwise = True
                coord_a = [0] * len(shape)
                coord_b = [0] * len(shape)
                coord_a[ax_j] = step_j
                coord_b[ax_k] = step_k
                off_a = sum(ca * st for ca, st in zip(coord_a, strides, strict=True))
                off_b = sum(cb * st for cb, st in zip(coord_b, strides, strict=True))
                assert coord_a != coord_b
                assert off_a == off_b
                collisions.append(
                    _StrideCollisionWitness(
                        kind="pairwise",
                        axes=(ax_j, ax_k),
                        strides=(s_j, s_k),
                        coord_a=coord_a,
                        coord_b=coord_b,
                        linear_offset=off_a,
                    )
                )
                if first_only:
                    return collisions

    if not found_pairwise and len(pos_axes) >= 3:
        cand = list(pos_axes)
        while len(cand) >= 2:
            prefix_max = sum((d - 1) * s for s, _, d in cand[:-1])
            if cand[-1][0] > prefix_max:
                cand.pop()
            else:
                break
        if len(cand) >= 3:
            multi_pair = _find_multi_axis_stride_collision(shape, strides, cand)
            if multi_pair is not None:
                coord_a, coord_b = multi_pair
                off_a = sum(ca * st for ca, st in zip(coord_a, strides, strict=True))
                off_b = sum(cb * st for cb, st in zip(coord_b, strides, strict=True))
                assert coord_a != coord_b
                assert off_a == off_b
                collisions.append(
                    _StrideCollisionWitness(
                        kind="multi_axis",
                        axes=tuple(ax for _, ax, _ in cand),
                        strides=tuple(s for s, _, _ in cand),
                        coord_a=coord_a,
                        coord_b=coord_b,
                        linear_offset=off_a,
                    )
                )

    return collisions


def _find_stride_collision_for_shape(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
) -> _StrideCollisionWitness | None:
    """Find the first exact colliding coordinate pair for ``shape`` and ``strides``."""
    found = _find_stride_collisions_for_shape(shape, strides, first_only=True)
    return found[0] if found else None


def certify_tile_memory_footprint(spec: TileMemorySpec) -> TileFootprintCertificate:
    """Verify exact alignment, tile bounds, stride legality, and grouped write disjointness."""
    if not isinstance(spec, TileMemorySpec):
        raise TargetError(
            f"spec must be a TileMemorySpec, got {type(spec).__name__}",
            code=_INVALID,
        )

    shape = spec.buffer_shape
    strides = (
        _contiguous_row_major_strides(shape) if spec.buffer_strides is None else spec.buffer_strides
    )
    elem_bytes = spec.elem_bytes
    base_off = spec.base_ptr_offset_bytes
    align = spec.vector_align_bytes

    violations: list[FootprintViolation] = []
    alignment_safe = True
    bounds_safe = True
    disjoint_writes_safe = True
    caught_overlap_or_spill = False

    total_elems = 1
    for d in shape:
        total_elems *= d

    # 1. Base pointer alignment check (always checked even on zero-element buffers)
    if base_off % align != 0:
        alignment_safe = False
        violations.append(
            FootprintViolation(
                rule_id="footprint.base_ptr_misaligned",
                severity="critical",
                message=(
                    f"Base pointer offset {_int_to_str(base_off)} bytes is not aligned to "
                    f"{_int_to_str(align)}-byte vector width "
                    f"(remainder {_int_to_str(base_off % align)} bytes)."
                ),
                witness={
                    "base_ptr_offset_bytes": base_off,
                    "vector_align_bytes": align,
                    "remainder_bytes": base_off % align,
                },
                repair_hint=(
                    f"Align buffer base pointer offset to a multiple of {_int_to_str(align)} "
                    "bytes or fall back to narrower scalar loads/stores."
                ),
            )
        )

    # 2. Negative-stride check
    has_neg_stride = False
    for axis, s in enumerate(strides):
        if s < 0:
            has_neg_stride = True
            bounds_safe = False
            violations.append(
                FootprintViolation(
                    rule_id="footprint.negative_stride",
                    severity="critical",
                    message=(
                        f"Axis {axis} has negative stride {_int_to_str(s)}, causing underflow "
                        "below base ptr."
                    ),
                    witness={"axis": axis, "stride": s, "dim": shape[axis]},
                    repair_hint=(
                        "Materialize a contiguous positive-stride copy before kernel launch."
                    ),
                )
            )

    # 3. Zero-element buffer check
    if total_elems == 0:
        bounds_safe = False
        buf_bytes = spec.padding_elements * elem_bytes
        violations.append(
            FootprintViolation(
                rule_id="footprint.zero_element_buffer",
                severity="high",
                message=(
                    f"Buffer shape {_int_seq_to_str(shape)} has 0 elements; tiled access is "
                    "degenerate."
                ),
                witness={"buffer_shape": list(shape), "total_elements": 0},
                repair_hint="Short-circuit empty tensors on host before invoking tiled kernels.",
            )
        )
        all_safe = alignment_safe and bounds_safe and disjoint_writes_safe and len(violations) == 0
        return TileFootprintCertificate(
            all_safe=all_safe,
            alignment_safe=alignment_safe,
            bounds_safe=bounds_safe,
            disjoint_writes_safe=disjoint_writes_safe,
            min_byte_accessed=base_off,
            max_byte_accessed=base_off,
            buffer_bytes=buf_bytes,
            violations=tuple(violations),
        )

    # 4. Overlapping-stride check (exact colliding-coordinate proof on active axes)
    if not has_neg_stride:
        for col in _find_stride_collisions_for_shape(shape, strides, first_only=False):
            caught_overlap_or_spill = True
            if spec.is_write:
                disjoint_writes_safe = False
            else:
                bounds_safe = False
            if col.kind == "zero_stride":
                ax_k = col.axes[0]
                dim_k = shape[ax_k]
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.overlapping_strides",
                        severity="critical" if spec.is_write else "high",
                        message=(
                            f"Axis {ax_k} (dim={_int_to_str(dim_k)}) has zero stride, aliasing "
                            f"distinct coordinates {_int_seq_to_str(col.coord_a)} and "
                            f"{_int_seq_to_str(col.coord_b)} to the same address."
                        ),
                        witness={
                            "axis": ax_k,
                            "stride": 0,
                            "coord_a": col.coord_a,
                            "coord_b": col.coord_b,
                            "linear_offset": 0,
                        },
                        repair_hint=(
                            "Avoid writing to broadcast/zero-stride views; allocate dense storage."
                        ),
                    )
                )
            elif col.kind == "pairwise":
                ax_j, ax_k = col.axes
                s_j, s_k = col.strides
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.overlapping_strides",
                        severity="critical" if spec.is_write else "high",
                        message=(
                            f"Axes ({ax_j}, {ax_k}) with strides ({_int_to_str(s_j)}, "
                            f"{_int_to_str(s_k)}) collide: coordinates "
                            f"{_int_seq_to_str(col.coord_a)} and {_int_seq_to_str(col.coord_b)} "
                            f"both map to linear offset {_int_to_str(col.linear_offset)}."
                        ),
                        witness={
                            "axes": [ax_j, ax_k],
                            "strides": [s_j, s_k],
                            "coord_a": col.coord_a,
                            "coord_b": col.coord_b,
                            "linear_offset": col.linear_offset,
                        },
                        repair_hint=(
                            "Ensure strides yield an injective index mapping across all axes "
                            "or materialize a contiguous tensor."
                        ),
                    )
                )
            else:
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.overlapping_strides",
                        severity="critical" if spec.is_write else "high",
                        message=(
                            f"Multi-axis strides collide: distinct coordinates "
                            f"{_int_seq_to_str(col.coord_a)} and {_int_seq_to_str(col.coord_b)} "
                            f"both map to linear offset {_int_to_str(col.linear_offset)}."
                        ),
                        witness={
                            "axes": list(col.axes),
                            "strides": list(col.strides),
                            "coord_a": col.coord_a,
                            "coord_b": col.coord_b,
                            "linear_offset": col.linear_offset,
                        },
                        repair_hint=(
                            "Ensure strides yield an injective index mapping across all axes "
                            "or materialize a contiguous tensor."
                        ),
                    )
                )

    # 5. Logical 2D (or batched outer x M x N) view and exact buffer span
    if len(shape) == 1:
        outer_dims: tuple[int, ...] = ()
        outer_strides: tuple[int, ...] = ()
        m_dim = 1
        n_dim = shape[0]
        col_stride = strides[0]
        row_stride = n_dim * max(1, abs(col_stride))
    else:
        outer_dims = shape[:-2]
        outer_strides = strides[:-2]
        m_dim = shape[-2]
        n_dim = shape[-1]
        row_stride = strides[-2]
        col_stride = strides[-1]

    if has_neg_stride:
        min_elem_off = sum((d - 1) * min(0, s) for d, s in zip(shape, strides, strict=True))
        max_valid_elem = sum((d - 1) * max(0, s) for d, s in zip(shape, strides, strict=True))
        buf_bytes = (max_valid_elem - min_elem_off + 1 + spec.padding_elements) * elem_bytes
        min_byte_accessed = base_off + min_elem_off * elem_bytes
        max_byte_accessed = base_off + (max_valid_elem + 1) * elem_bytes
        all_safe = alignment_safe and bounds_safe and disjoint_writes_safe and len(violations) == 0
        return TileFootprintCertificate(
            all_safe=all_safe,
            alignment_safe=alignment_safe,
            bounds_safe=bounds_safe,
            disjoint_writes_safe=disjoint_writes_safe,
            min_byte_accessed=min_byte_accessed,
            max_byte_accessed=max_byte_accessed,
            buffer_bytes=buf_bytes,
            violations=tuple(violations),
        )

    max_valid_elem = sum((d - 1) * s for d, s in zip(shape, strides, strict=True))
    buf_bytes = (max_valid_elem + 1 + spec.padding_elements) * elem_bytes
    last_outer_base = sum((d - 1) * s for d, s in zip(outer_dims, outer_strides, strict=True))
    buf_end_addr = base_off + buf_bytes

    num_tiles_m = (m_dim + spec.tile_m - 1) // spec.tile_m
    num_tiles_n = (n_dim + spec.tile_n - 1) // spec.tile_n
    padded_m = num_tiles_m * spec.tile_m
    padded_n = num_tiles_n * spec.tile_n

    vector_elems = (
        max(1, align // elem_bytes)
        if align >= elem_bytes and align % elem_bytes == 0
        else max(1, (align + elem_bytes - 1) // elem_bytes)
    )
    padded_vec_n = ((n_dim + vector_elems - 1) // vector_elems) * vector_elems

    max_group_tile_end = 0
    if spec.group_row_counts is not None and not spec.predicated_tail:
        grp_cursor = 0
        for g_m in spec.group_row_counts:
            if g_m > 0:
                g_tiles = (g_m + spec.tile_m - 1) // spec.tile_m
                max_group_tile_end = max(max_group_tile_end, grp_cursor + g_tiles * spec.tile_m)
            grp_cursor += g_m

    if not spec.predicated_tail:
        eff_row_count = (
            padded_m if spec.group_row_counts is None else max(m_dim, max_group_tile_end)
        )
        eff_col_count = max(padded_n, vector_elems)
    else:
        eff_row_count = m_dim
        eff_col_count = max(n_dim, padded_vec_n, vector_elems)

    # 6. Per-row, per-tile, outer-axis, and vector-axis alignment checks
    row_stride_bytes = row_stride * elem_bytes
    if eff_row_count > 1 and row_stride_bytes % align != 0:
        alignment_safe = False
        bad_row = 0
        for r in range(0, min(eff_row_count, align + 1)):
            if (base_off + r * row_stride_bytes) % align != 0:
                bad_row = r
                break
        violations.append(
            FootprintViolation(
                rule_id="footprint.row_stride_misaligned",
                severity="critical",
                message=(
                    f"Row byte stride {_int_to_str(row_stride_bytes)} "
                    f"(row_stride={_int_to_str(row_stride)} * "
                    f"elem_bytes={_int_to_str(elem_bytes)}) is not a multiple of "
                    f"{_int_to_str(align)}-byte alignment (row {_int_to_str(bad_row)} misaligned)."
                ),
                witness={
                    "row": bad_row,
                    "row_stride_elems": row_stride,
                    "row_stride_bytes": row_stride_bytes,
                    "vector_align_bytes": align,
                    "byte_addr": base_off + bad_row * row_stride_bytes,
                },
                repair_hint=(
                    f"Pad inner dimension N so row_stride * {_int_to_str(elem_bytes)} is "
                    f"divisible by {_int_to_str(align)} or reduce vector load/store width."
                ),
            )
        )

    tile_col_stride_bytes = spec.tile_n * col_stride * elem_bytes
    if n_dim > spec.tile_n and tile_col_stride_bytes % align != 0:
        alignment_safe = False
        violations.append(
            FootprintViolation(
                rule_id="footprint.tile_col_misaligned",
                severity="high",
                message=(
                    f"Tile column byte stride {_int_to_str(tile_col_stride_bytes)} "
                    f"(tile_n={_int_to_str(spec.tile_n)}) is not aligned to "
                    f"{_int_to_str(align)} bytes."
                ),
                witness={
                    "tile_n_idx": 1,
                    "tile_n": spec.tile_n,
                    "tile_col_stride_bytes": tile_col_stride_bytes,
                    "vector_align_bytes": align,
                },
                repair_hint=(
                    f"Choose tile_n such that tile_n * {_int_to_str(elem_bytes)} is divisible by "
                    f"{_int_to_str(align)}."
                ),
            )
        )

    for ax, (d_ax, s_ax) in enumerate(zip(outer_dims, outer_strides, strict=True)):
        if d_ax > 1 and (s_ax * elem_bytes) % align != 0:
            alignment_safe = False
            violations.append(
                FootprintViolation(
                    rule_id="footprint.outer_stride_misaligned",
                    severity="high",
                    message=(
                        f"Outer axis {ax} byte stride {_int_to_str(s_ax * elem_bytes)} is not "
                        f"aligned to {_int_to_str(align)} bytes."
                    ),
                    witness={
                        "axis": ax,
                        "stride_bytes": s_ax * elem_bytes,
                        "vector_align_bytes": align,
                    },
                    repair_hint=(
                        f"Pad outer slice stride to a multiple of {_int_to_str(align)} bytes."
                    ),
                )
            )

    if eff_col_count > 1 and col_stride != 1 and align > elem_bytes:
        alignment_safe = False
        violations.append(
            FootprintViolation(
                rule_id="footprint.non_contiguous_vector_axis",
                severity="high",
                message=(
                    f"Innermost axis has non-unit stride {_int_to_str(col_stride)}, preventing "
                    f"contiguous {_int_to_str(align)}-byte vectorized loads/stores."
                ),
                witness={
                    "col_stride": col_stride,
                    "elem_bytes": elem_bytes,
                    "vector_align_bytes": align,
                },
                repair_hint=(
                    "Transpose or copy to a unit-stride innermost layout before vectorizing."
                ),
            )
        )

    # 7. Exact tile footprint containment & vector tail overrun
    max_elem_accessed = max_valid_elem
    buf_last_elem = max_valid_elem + spec.padding_elements

    if not spec.predicated_tail:
        if spec.group_row_counts is None:
            # Unmasked full tile writes/reads cover [0, padded_m) x [0, padded_n)
            tile_max_elem = (
                last_outer_base + (padded_m - 1) * row_stride + (padded_n - 1) * col_stride
            )
            max_elem_accessed = max(max_elem_accessed, tile_max_elem)

            if n_dim % spec.tile_n != 0:
                max_n_elem = (
                    last_outer_base + (m_dim - 1) * row_stride + (padded_n - 1) * col_stride
                )
                spills_into_next_row = (
                    m_dim > 1
                    and row_stride >= col_stride
                    and (padded_n - 1) * col_stride >= row_stride
                )
                overruns_buffer = base_off + (max_n_elem + 1) * elem_bytes > buf_end_addr
                if spills_into_next_row or overruns_buffer:
                    bounds_safe = False
                    if spills_into_next_row:
                        caught_overlap_or_spill = True
                        if spec.is_write:
                            disjoint_writes_safe = False
                    if overruns_buffer:
                        oob_row = m_dim - 1
                        oob_tile_m_idx = num_tiles_m - 1
                        last_row_base = last_outer_base + (m_dim - 1) * row_stride
                        first_oob_col = (
                            max(n_dim, ((buf_last_elem - last_row_base) // col_stride) + 1)
                            if col_stride > 0
                            else n_dim
                        )
                        oob_col = min(first_oob_col, padded_n - 1)
                        oob_elem = last_row_base + oob_col * col_stride
                    else:
                        oob_row = 0
                        oob_tile_m_idx = 0
                        spill_col = (
                            max(n_dim, (row_stride + col_stride - 1) // col_stride)
                            if col_stride > 0
                            else n_dim
                        )
                        oob_col = min(spill_col, padded_n - 1)
                        oob_elem = oob_col * col_stride
                    oob_byte = base_off + oob_elem * elem_bytes
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.unpredicated_tile_n_oob",
                            severity="critical",
                            message=(
                                f"Unpredicated last N-tile (tile_n={_int_to_str(spec.tile_n)}) "
                                f"overruns N={_int_to_str(n_dim)} up to col "
                                f"{_int_to_str(padded_n - 1)}; first OOB at "
                                f"row={_int_to_str(oob_row)}, col={_int_to_str(oob_col)} "
                                f"(byte_addr={_int_to_str(oob_byte)}, "
                                f"buffer_end={_int_to_str(buf_end_addr)})."
                            ),
                            witness={
                                "tile_m_idx": oob_tile_m_idx,
                                "tile_n_idx": num_tiles_n - 1,
                                "row": oob_row,
                                "col": oob_col,
                                "max_col": padded_n - 1,
                                "elem_idx": oob_elem,
                                "max_elem_idx": max_n_elem,
                                "byte_addr": oob_byte,
                                "buffer_bytes": buf_bytes,
                                "overrun_cols": padded_n - n_dim,
                            },
                            repair_hint=(
                                "Enable predicated_tail=True (mask cols >= N) or pad N to a "
                                f"multiple of tile_n={_int_to_str(spec.tile_n)}."
                            ),
                        )
                    )

            if (
                m_dim % spec.tile_m != 0
                and base_off + (tile_max_elem + 1) * elem_bytes > buf_end_addr
            ):
                bounds_safe = False
                if row_stride > 0:
                    rem_for_row = (
                        (buf_last_elem + 1) - last_outer_base - (padded_n - 1) * col_stride
                    )
                    first_row = max(
                        m_dim,
                        min(padded_m - 1, (rem_for_row + row_stride - 1) // row_stride),
                    )
                else:
                    first_row = m_dim
                first_row_base = last_outer_base + first_row * row_stride
                if first_row_base > buf_last_elem:
                    first_col = 0
                else:
                    first_col = (
                        min(padded_n - 1, ((buf_last_elem - first_row_base) // col_stride) + 1)
                        if col_stride > 0
                        else 0
                    )
                oob_elem_m = first_row_base + first_col * col_stride
                oob_byte_m = base_off + oob_elem_m * elem_bytes
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.unpredicated_tile_m_oob",
                        severity="critical",
                        message=(
                            f"Unpredicated last M-tile (tile_m={_int_to_str(spec.tile_m)}) "
                            f"overruns M={_int_to_str(m_dim)} up to row "
                            f"{_int_to_str(padded_m - 1)}; first OOB at "
                            f"row={_int_to_str(first_row)}, col={_int_to_str(first_col)} "
                            f"(byte_addr={_int_to_str(oob_byte_m)}, "
                            f"buffer_end={_int_to_str(buf_end_addr)})."
                        ),
                        witness={
                            "tile_m_idx": num_tiles_m - 1,
                            "tile_n_idx": first_col // spec.tile_n,
                            "row": first_row,
                            "col": first_col,
                            "elem_idx": oob_elem_m,
                            "byte_addr": oob_byte_m,
                            "buffer_bytes": buf_bytes,
                            "overrun_rows": padded_m - m_dim,
                        },
                        repair_hint=(
                            "Enable predicated_tail=True (mask rows >= M) or allocate at "
                            f"least {_int_to_str(tile_max_elem - max_valid_elem)} padding "
                            "elements."
                        ),
                    )
                )
        else:
            # Grouped GEMM owns M-tile expansion/bounds in section 8; still check N-tile overrun.
            if max_group_tile_end > 0 and n_dim % spec.tile_n != 0:
                last_active_row = max_group_tile_end - 1
                max_n_elem = (
                    last_outer_base + last_active_row * row_stride + (padded_n - 1) * col_stride
                )
                max_elem_accessed = max(max_elem_accessed, max_n_elem)
                spills_into_next_row = (
                    m_dim > 1
                    and row_stride >= col_stride
                    and (padded_n - 1) * col_stride >= row_stride
                )
                overruns_buffer = base_off + (max_n_elem + 1) * elem_bytes > buf_end_addr
                if spills_into_next_row or overruns_buffer:
                    bounds_safe = False
                    if spills_into_next_row:
                        caught_overlap_or_spill = True
                        if spec.is_write:
                            disjoint_writes_safe = False
                    if overruns_buffer:
                        oob_row = last_active_row
                        last_row_base = last_outer_base + last_active_row * row_stride
                        first_oob_col = (
                            max(n_dim, ((buf_last_elem - last_row_base) // col_stride) + 1)
                            if col_stride > 0
                            else n_dim
                        )
                        oob_col = min(first_oob_col, padded_n - 1)
                        oob_elem = last_row_base + oob_col * col_stride
                    else:
                        oob_row = 0
                        spill_col = (
                            max(n_dim, (row_stride + col_stride - 1) // col_stride)
                            if col_stride > 0
                            else n_dim
                        )
                        oob_col = min(spill_col, padded_n - 1)
                        oob_elem = oob_col * col_stride
                    oob_byte = base_off + oob_elem * elem_bytes
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.unpredicated_tile_n_oob",
                            severity="critical",
                            message=(
                                f"Unpredicated last N-tile (tile_n={_int_to_str(spec.tile_n)}) "
                                f"overruns N={_int_to_str(n_dim)} up to col "
                                f"{_int_to_str(padded_n - 1)}; first OOB at "
                                f"row={_int_to_str(oob_row)}, col={_int_to_str(oob_col)} "
                                f"(byte_addr={_int_to_str(oob_byte)}, "
                                f"buffer_end={_int_to_str(buf_end_addr)})."
                            ),
                            witness={
                                "tile_m_idx": oob_row // spec.tile_m,
                                "tile_n_idx": num_tiles_n - 1,
                                "row": oob_row,
                                "col": oob_col,
                                "max_col": padded_n - 1,
                                "elem_idx": oob_elem,
                                "max_elem_idx": max_n_elem,
                                "byte_addr": oob_byte,
                                "buffer_bytes": buf_bytes,
                                "overrun_cols": padded_n - n_dim,
                            },
                            repair_hint=(
                                "Enable predicated_tail=True (mask cols >= N) or pad N to a "
                                f"multiple of tile_n={_int_to_str(spec.tile_n)}."
                            ),
                        )
                    )
    else:
        # Predicated tiles still issue vector_elems-wide accesses along N
        if vector_elems > 1 and n_dim % vector_elems != 0:
            overrun_elems = padded_vec_n - n_dim
            overrun_bytes = overrun_elems * elem_bytes
            vec_max_elem = (
                last_outer_base + (m_dim - 1) * row_stride + (padded_vec_n - 1) * col_stride
            )
            max_elem_accessed = max(max_elem_accessed, vec_max_elem)
            spills_row = (
                m_dim > 1
                and row_stride >= col_stride
                and (padded_vec_n - 1) * col_stride >= row_stride
            )
            overruns_end = base_off + (vec_max_elem + 1) * elem_bytes > buf_end_addr
            if spills_row or overruns_end:
                bounds_safe = False
                if spills_row:
                    caught_overlap_or_spill = True
                    if spec.is_write:
                        disjoint_writes_safe = False
                if overruns_end:
                    v_row = m_dim - 1
                    v_tile_m_idx = num_tiles_m - 1
                    last_row_base = last_outer_base + (m_dim - 1) * row_stride
                    first_oob_col = (
                        max(n_dim, ((buf_last_elem - last_row_base) // col_stride) + 1)
                        if col_stride > 0
                        else n_dim
                    )
                    v_col = min(first_oob_col, padded_vec_n - 1)
                    oob_elem = last_row_base + v_col * col_stride
                else:
                    v_row = 0
                    v_tile_m_idx = 0
                    spill_col = (
                        max(n_dim, (row_stride + col_stride - 1) // col_stride)
                        if col_stride > 0
                        else n_dim
                    )
                    v_col = min(spill_col, padded_vec_n - 1)
                    oob_elem = v_col * col_stride
                oob_byte = base_off + oob_elem * elem_bytes
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.vector_tail_overrun",
                        severity="critical" if spec.is_write else "high",
                        message=(
                            f"{_int_to_str(align)}-byte vector access "
                            f"({_int_to_str(vector_elems)} elems) on N={_int_to_str(n_dim)} "
                            f"overruns tail by {_int_to_str(overrun_elems)} elements "
                            f"({_int_to_str(overrun_bytes)} bytes) at row={_int_to_str(v_row)}, "
                            f"col={_int_to_str(v_col)}, elem_idx={_int_to_str(oob_elem)} "
                            f"(byte_addr={_int_to_str(oob_byte)})."
                        ),
                        witness={
                            "tile_m_idx": v_tile_m_idx,
                            "tile_n_idx": num_tiles_n - 1,
                            "row": v_row,
                            "col": v_col,
                            "vector_elems": vector_elems,
                            "overrun_elems": overrun_elems,
                            "overrun_bytes": overrun_bytes,
                            "elem_idx": oob_elem,
                            "byte_addr": oob_byte,
                            "buffer_bytes": buf_bytes,
                        },
                        repair_hint=(
                            f"Use scalar predicated tail for the final "
                            f"{_int_to_str(n_dim % vector_elems)} columns or pad N to a multiple "
                            f"of {_int_to_str(vector_elems)}."
                        ),
                    )
                )

    # 8. Grouped-GEMM inter-group write-write disjointness & group bounds
    if spec.group_row_counts is not None:
        groups = spec.group_row_counts
        total_group_rows = sum(groups)
        if total_group_rows > m_dim:
            bounds_safe = False
            violations.append(
                FootprintViolation(
                    rule_id="footprint.group_rows_exceed_buffer",
                    severity="critical",
                    message=(
                        f"Sum of group_row_counts ({_int_to_str(total_group_rows)}) exceeds "
                        f"buffer rows M={_int_to_str(m_dim)}."
                    ),
                    witness={"total_group_rows": total_group_rows, "buffer_rows_m": m_dim},
                    repair_hint="Allocate buffer with at least sum(group_row_counts) rows.",
                )
            )

        starts: list[int] = []
        cursor = 0
        for g_m in groups:
            starts.append(cursor)
            cursor += g_m

        for g_idx, g_m in enumerate(groups):
            if g_m == 0:
                continue
            g_start = starts[g_idx]
            if (base_off + g_start * row_stride_bytes) % align != 0:
                alignment_safe = False
                violations.append(
                    FootprintViolation(
                        rule_id="footprint.group_start_misaligned",
                        severity="high",
                        message=(
                            f"Group {g_idx} starts at row {_int_to_str(g_start)} "
                            f"(byte offset {_int_to_str(base_off + g_start * row_stride_bytes)}), "
                            f"misaligned for {_int_to_str(align)}-byte vector access."
                        ),
                        witness={
                            "group_idx": g_idx,
                            "group_row_start": g_start,
                            "byte_addr": base_off + g_start * row_stride_bytes,
                            "vector_align_bytes": align,
                        },
                        repair_hint=(
                            f"Pad group row offsets or row stride for {_int_to_str(align)}-byte "
                            "alignment."
                        ),
                    )
                )

            if not spec.predicated_tail:
                g_tiles = (g_m + spec.tile_m - 1) // spec.tile_m
                g_tile_end = g_start + g_tiles * spec.tile_m
                g_max_elem = (
                    last_outer_base + (g_tile_end - 1) * row_stride + (padded_n - 1) * col_stride
                )
                max_elem_accessed = max(max_elem_accessed, g_max_elem)

                for h_idx in range(g_idx + 1, len(groups)):
                    h_m = groups[h_idx]
                    if h_m == 0:
                        continue
                    h_start = starts[h_idx]
                    h_end = h_start + h_m
                    if g_tile_end > h_start:
                        caught_overlap_or_spill = True
                        ov_lo = h_start
                        ov_hi = min(g_tile_end, h_end)
                        if spec.is_write:
                            disjoint_writes_safe = False
                            violations.append(
                                FootprintViolation(
                                    rule_id="footprint.grouped_write_overlap",
                                    severity="critical",
                                    message=(
                                        f"Unpredicated grouped write for group {g_idx} "
                                        f"(tile span [{_int_to_str(g_start)}, "
                                        f"{_int_to_str(g_tile_end)})) overwrites "
                                        f"group {h_idx} rows [{_int_to_str(ov_lo)}, "
                                        f"{_int_to_str(ov_hi)})."
                                    ),
                                    witness={
                                        "group_a": g_idx,
                                        "group_b": h_idx,
                                        "overlap_row_start": ov_lo,
                                        "overlap_row_end": ov_hi,
                                        "group_a_tile_end": g_tile_end,
                                    },
                                    repair_hint=(
                                        "Enable predicated_tail=True for grouped GEMM epilogue "
                                        f"stores or pad each group's rows to a multiple of "
                                        f"tile_m={_int_to_str(spec.tile_m)}."
                                    ),
                                )
                            )
                        else:
                            bounds_safe = False
                            violations.append(
                                FootprintViolation(
                                    rule_id="footprint.grouped_read_spill",
                                    severity="high",
                                    message=(
                                        f"Unpredicated grouped read for group {g_idx} spills into "
                                        f"group {h_idx} rows [{_int_to_str(ov_lo)}, "
                                        f"{_int_to_str(ov_hi)})."
                                    ),
                                    witness={
                                        "group_a": g_idx,
                                        "group_b": h_idx,
                                        "overlap_row_start": ov_lo,
                                        "overlap_row_end": ov_hi,
                                    },
                                    repair_hint=(
                                        "Mask out-of-group rows to zero in grouped GEMM loads or "
                                        f"pad each group to tile_m={_int_to_str(spec.tile_m)}."
                                    ),
                                )
                            )
                    else:
                        break

                if g_tile_end > m_dim and base_off + (g_max_elem + 1) * elem_bytes > buf_end_addr:
                    bounds_safe = False
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.grouped_last_tile_oob",
                            severity="critical",
                            message=(
                                f"Unpredicated grouped tile for group {g_idx} reaches row "
                                f"{_int_to_str(g_tile_end - 1)} beyond buffer "
                                f"M={_int_to_str(m_dim)}."
                            ),
                            witness={
                                "group_idx": g_idx,
                                "group_tile_end": g_tile_end,
                                "buffer_rows_m": m_dim,
                                "buffer_bytes": buf_bytes,
                            },
                            repair_hint="Enable predicated_tail=True or pad the trailing group.",
                        )
                    )

    # 9. Unified ascending-stride spill checks across outer, row, and column axes
    if not spec.predicated_tail:
        eff_slice_n = padded_n
        eff_slice_m = padded_m if spec.group_row_counts is None else max_group_tile_end
    else:
        eff_slice_m = m_dim
        eff_slice_n = padded_vec_n if (vector_elems > 1 and n_dim % vector_elems != 0) else n_dim

    if ((eff_slice_m > m_dim) or (eff_slice_n > n_dim)) and eff_slice_m > 0:
        ndim = len(shape)
        # (stride, exp_rank, kind_order, ax_idx, kind, orig_dim, eff_dim, is_expanded)
        sweep_axes: list[tuple[int, int, int, int, str, int, int, bool]] = []
        for ax, (d_ax, s_ax) in enumerate(zip(outer_dims, outer_strides, strict=True)):
            if d_ax > 1 and s_ax > 0:
                sweep_axes.append((s_ax, 1, 2, ax, "outer", d_ax, d_ax, False))
        if (eff_slice_n > 1 or n_dim > 1) and col_stride > 0:
            col_exp = eff_slice_n > n_dim
            sweep_axes.append(
                (col_stride, 0 if col_exp else 1, 0, ndim - 1, "col", n_dim, eff_slice_n, col_exp)
            )
        if ndim >= 2 and (eff_slice_m > 1 or m_dim > 1) and row_stride > 0:
            row_exp = eff_slice_m > m_dim
            sweep_axes.append(
                (row_stride, 0 if row_exp else 1, 1, ndim - 2, "row", m_dim, eff_slice_m, row_exp)
            )
        sweep_axes.sort()

        running_max = 0
        running_outer_max = 0
        running_slice_max = 0
        has_expanded_inner = False
        seen_outer_inner = False
        inner_outer_coords = [0] * len(outer_dims)

        for (
            s_k,
            _exp_rank,
            _kind_order,
            ax_idx_k,
            kind_k,
            orig_dim_k,
            eff_dim_k,
            is_expanded_k,
        ) in sweep_axes:
            if has_expanded_inner and (orig_dim_k > 1 or eff_dim_k > 1) and running_max >= s_k:
                if kind_k == "outer":
                    caught_overlap_or_spill = True
                    if spec.is_write:
                        disjoint_writes_safe = False
                    else:
                        bounds_safe = False
                    src_outer = list(inner_outer_coords)
                    dst_outer = [0] * len(outer_dims)
                    dst_outer[ax_idx_k] = 1
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.outer_slice_spill",
                            severity="critical" if spec.is_write else "high",
                            message=(
                                f"Outer slice {_int_seq_to_str(src_outer)} tile/vector span "
                                f"reaches element offset {_int_to_str(running_max)} "
                                f"(inner_outer_offset={_int_to_str(running_outer_max)} + "
                                f"inner_slice_offset={_int_to_str(running_slice_max)}), spilling "
                                f"across outer axis {ax_idx_k} stride {_int_to_str(s_k)} into "
                                f"slice {_int_seq_to_str(dst_outer)}."
                            ),
                            witness={
                                "outer_axis": ax_idx_k,
                                "outer_dim": orig_dim_k,
                                "outer_stride": s_k,
                                "slice_max_elem": running_slice_max,
                                "inner_outer_max_elem": running_outer_max,
                                "cumulative_max_elem": running_max,
                                "source_outer_coords": src_outer,
                                "target_outer_coords": dst_outer,
                                "eff_slice_m": eff_slice_m,
                                "eff_slice_n": eff_slice_n,
                                "spill_elems": running_max - s_k + 1,
                            },
                            repair_hint=(
                                "Enable predicated_tail=True (with scalar tail) or pad outer "
                                f"axis {ax_idx_k} stride above {_int_to_str(running_max)} elements."
                            ),
                        )
                    )
                elif kind_k == "row" and (seen_outer_inner or m_dim == 1):
                    caught_overlap_or_spill = True
                    if spec.is_write:
                        disjoint_writes_safe = False
                    else:
                        bounds_safe = False
                    src_outer = list(inner_outer_coords)
                    dst_outer = [0] * len(outer_dims)
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.outer_slice_spill",
                            severity="critical" if spec.is_write else "high",
                            message=(
                                f"Interleaved outer slice {_int_seq_to_str(src_outer)} row 0 "
                                f"tile/vector span reaches element offset "
                                f"{_int_to_str(running_max)} "
                                f"(inner_outer_offset={_int_to_str(running_outer_max)} + "
                                f"inner_slice_offset={_int_to_str(running_slice_max)}), spilling "
                                f"across row axis {ax_idx_k} stride {_int_to_str(s_k)} into "
                                f"row 1 of slice {_int_seq_to_str(dst_outer)}."
                            ),
                            witness={
                                "axis": ax_idx_k,
                                "row_dim": orig_dim_k,
                                "row_stride": s_k,
                                "slice_max_elem": running_slice_max,
                                "inner_outer_max_elem": running_outer_max,
                                "cumulative_max_elem": running_max,
                                "source_outer_coords": src_outer,
                                "target_outer_coords": dst_outer,
                                "source_row": 0,
                                "target_row": 1,
                                "eff_slice_m": eff_slice_m,
                                "eff_slice_n": eff_slice_n,
                                "spill_elems": running_max - s_k + 1,
                            },
                            repair_hint=(
                                "Enable predicated_tail=True (with scalar tail) or pad row "
                                f"stride above {_int_to_str(running_max)} elements."
                            ),
                        )
                    )
                elif kind_k == "col":
                    caught_overlap_or_spill = True
                    if spec.is_write:
                        disjoint_writes_safe = False
                    else:
                        bounds_safe = False
                    violations.append(
                        FootprintViolation(
                            rule_id="footprint.col_major_tile_m_spill",
                            severity="critical" if spec.is_write else "high",
                            message=(
                                f"Unpredicated M-tile span reaches element offset "
                                f"{_int_to_str(running_max)}, spilling across column-major "
                                f"col_stride={_int_to_str(col_stride)} into adjacent column 1."
                            ),
                            witness={
                                "eff_slice_m": eff_slice_m,
                                "buffer_rows_m": m_dim,
                                "row_stride": row_stride,
                                "col_stride": col_stride,
                                "col_span_elems": running_max,
                                "cumulative_max_elem": running_max,
                                "spill_elems": running_max - col_stride + 1,
                            },
                            repair_hint=(
                                "Enable predicated_tail=True (mask rows >= M) or pad column "
                                f"stride above {_int_to_str(running_max)} elements."
                            ),
                        )
                    )

            axis_span = (eff_dim_k - 1) * s_k
            running_max += axis_span
            if kind_k == "outer":
                running_outer_max += axis_span
                inner_outer_coords[ax_idx_k] = eff_dim_k - 1
                seen_outer_inner = True
            else:
                running_slice_max += axis_span
            has_expanded_inner = has_expanded_inner or is_expanded_k

    # 9b. Exact effective-shape stride injectivity check when tile/vector extents expand
    if (
        ((eff_slice_m > m_dim) or (eff_slice_n > n_dim))
        and eff_slice_m > 0
        and eff_slice_n > 0
        and not caught_overlap_or_spill
    ):
        eff_shape = (eff_slice_n,) if len(shape) == 1 else (*outer_dims, eff_slice_m, eff_slice_n)
        eff_collision = _find_stride_collision_for_shape(eff_shape, strides)
        if eff_collision is not None:
            if spec.is_write:
                disjoint_writes_safe = False
            else:
                bounds_safe = False
            if eff_collision.kind == "zero_stride":
                ax_k = eff_collision.axes[0]
                alias_msg = (
                    f"Expanded tile/vector footprint {_int_seq_to_str(eff_shape)} activates "
                    f"zero-stride axis {ax_k}, aliasing distinct coordinates "
                    f"{_int_seq_to_str(eff_collision.coord_a)} and "
                    f"{_int_seq_to_str(eff_collision.coord_b)} to linear offset 0."
                )
                alias_hint = (
                    "Enable predicated_tail=True (masking out-of-bounds rows/columns) or "
                    "materialize non-zero injective strides across the expanded tile footprint."
                )
            else:
                alias_msg = (
                    f"Expanded tile/vector footprint {_int_seq_to_str(eff_shape)} aliases "
                    f"distinct coordinates {_int_seq_to_str(eff_collision.coord_a)} and "
                    f"{_int_seq_to_str(eff_collision.coord_b)} to the same linear offset "
                    f"{_int_to_str(eff_collision.linear_offset)}."
                )
                alias_hint = (
                    "Enable predicated_tail=True (with scalar tail) or pad strides so the "
                    "expanded tile/vector footprint is injective across all axes."
                )
            violations.append(
                FootprintViolation(
                    rule_id="footprint.expanded_tile_alias",
                    severity="critical" if spec.is_write else "high",
                    message=alias_msg,
                    witness={
                        "effective_shape": list(eff_shape),
                        "axes": list(eff_collision.axes),
                        "strides": list(eff_collision.strides),
                        "coord_a": eff_collision.coord_a,
                        "coord_b": eff_collision.coord_b,
                        "linear_offset": eff_collision.linear_offset,
                        "eff_slice_m": eff_slice_m,
                        "eff_slice_n": eff_slice_n,
                    },
                    repair_hint=alias_hint,
                )
            )

    min_byte_accessed = base_off
    max_byte_accessed = base_off + (max_elem_accessed + 1) * elem_bytes
    all_safe = alignment_safe and bounds_safe and disjoint_writes_safe and len(violations) == 0

    return TileFootprintCertificate(
        all_safe=all_safe,
        alignment_safe=alignment_safe,
        bounds_safe=bounds_safe,
        disjoint_writes_safe=disjoint_writes_safe,
        min_byte_accessed=min_byte_accessed,
        max_byte_accessed=max_byte_accessed,
        buffer_bytes=buf_bytes,
        violations=tuple(violations),
    )


# --------------------------------------------------------------------------- Engine 4: Concurrency


@dataclass(frozen=True)
class TileAction:
    """Single memory or synchronization action in a multi-actor kernel pipeline trace."""

    step_id: str
    actor: str
    kind: TileActionKind
    buffer: str = ""
    memory_space: TileMemorySpace = "shared"
    offset_range: tuple[int, int] = (0, 1)
    barrier_id: str = ""
    phase: int = 0
    stage: int = 0
    elect_one: bool = True
    expect_tx_bytes: int = 0
    in_early_exit: bool = False
    participants: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        sid = _req_nonempty_str(self.step_id, "TileAction.step_id")
        act = _req_nonempty_str(self.actor, "TileAction.actor")
        if type(self.kind) is not str or self.kind not in _ACTION_KINDS:
            raise TargetError(
                f"TileAction.kind must be one of {sorted(_ACTION_KINDS)}, got {self.kind!r}",
                code=_INVALID,
            )
        buf = _req_valid_utf8_str(self.buffer, "TileAction.buffer")
        if type(self.memory_space) is not str or self.memory_space not in _MEMORY_SPACES:
            raise TargetError(
                f"TileAction.memory_space must be one of {sorted(_MEMORY_SPACES)}, "
                f"got {self.memory_space!r}",
                code=_INVALID,
            )
        if isinstance(self.offset_range, str | bytes) or not isinstance(
            self.offset_range, Sequence
        ):
            raise TargetError("TileAction.offset_range must be a 2-tuple (lo, hi)", code=_INVALID)
        if len(self.offset_range) != 2:
            raise TargetError("TileAction.offset_range must have length 2", code=_INVALID)
        lo = _req_exact_int(self.offset_range[0], "TileAction.offset_range[0]", min_value=0)
        hi = _req_exact_int(self.offset_range[1], "TileAction.offset_range[1]", min_value=lo + 1)
        bid = _req_valid_utf8_str(self.barrier_id, "TileAction.barrier_id")
        ph = _req_exact_int(self.phase, "TileAction.phase", min_value=0)
        st = _req_exact_int(self.stage, "TileAction.stage", min_value=0)
        e1 = _req_bool(self.elect_one, "TileAction.elect_one")
        tx = _req_exact_int(self.expect_tx_bytes, "TileAction.expect_tx_bytes", min_value=0)
        ee = _req_bool(self.in_early_exit, "TileAction.in_early_exit")
        if isinstance(self.participants, str | bytes) or not isinstance(
            self.participants, Sequence
        ):
            raise TargetError(
                "TileAction.participants must be a sequence of actor names",
                code=_INVALID,
            )
        parts = tuple(
            _req_nonempty_str(p, f"TileAction.participants[{i}]")
            for i, p in enumerate(self.participants)
        )

        object.__setattr__(self, "step_id", sid)
        object.__setattr__(self, "actor", act)
        object.__setattr__(self, "buffer", buf)
        object.__setattr__(self, "offset_range", (lo, hi))
        object.__setattr__(self, "barrier_id", bid)
        object.__setattr__(self, "phase", ph)
        object.__setattr__(self, "stage", st)
        object.__setattr__(self, "elect_one", e1)
        object.__setattr__(self, "expect_tx_bytes", tx)
        object.__setattr__(self, "in_early_exit", ee)
        object.__setattr__(self, "participants", parts)


@dataclass(frozen=True)
class ConcurrencyViolation:
    """Concrete pipeline data-race, ordering, init, or deadlock violation."""

    rule_id: str
    severity: SeverityLevel
    category: Literal["drf", "dlf", "init"]
    message: str
    witness: Mapping[str, Any]
    repair_hint: str

    def __post_init__(self) -> None:
        rid = _req_nonempty_str(self.rule_id, "ConcurrencyViolation.rule_id")
        sev = _req_severity(self.severity, "ConcurrencyViolation.severity")
        if self.category not in ("drf", "dlf", "init"):
            raise TargetError(
                f"ConcurrencyViolation.category must be 'drf', 'dlf', or 'init', "
                f"got {self.category!r}",
                code=_INVALID,
            )
        msg = _req_nonempty_str(self.message, "ConcurrencyViolation.message")
        if not isinstance(self.witness, Mapping):
            raise TargetError("ConcurrencyViolation.witness must be a mapping", code=_INVALID)
        wit = _freeze_witness(self.witness, "ConcurrencyViolation.witness")
        hint = _req_nonempty_str(self.repair_hint, "ConcurrencyViolation.repair_hint")
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "severity", sev)
        object.__setattr__(self, "message", msg)
        object.__setattr__(self, "witness", wit)
        object.__setattr__(self, "repair_hint", hint)

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "witness": _thaw_witness(self.witness),
            "repair_hint": self.repair_hint,
        }


@dataclass(frozen=True)
class PipelineDRFDLFCertificate:
    """Formal pipeline data-race-freedom, deadlock-freedom, and initialization certificate."""

    drf_certified: bool
    dlf_certified: bool
    init_safe: bool
    all_safe: bool
    violations: tuple[ConcurrencyViolation, ...]
    n_actions: int
    n_actors: int
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", canonical_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "drf_certified": self.drf_certified,
            "dlf_certified": self.dlf_certified,
            "init_safe": self.init_safe,
            "all_safe": self.all_safe,
            "violations": [v.to_json() for v in self.violations],
            "n_actions": self.n_actions,
            "n_actors": self.n_actors,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._payload()
        out["digest"] = self.digest
        return out


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _first_uncovered_subrange(
    target: tuple[int, int],
    covering: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """Return the first sub-interval of ``target`` not covered by ``covering``, or ``None``."""
    t_lo, t_hi = target
    relevant = sorted(
        (max(t_lo, lo), min(t_hi, hi)) for lo, hi in covering if lo < t_hi and hi > t_lo
    )
    cursor = t_lo
    for lo, hi in relevant:
        if lo > cursor:
            return (cursor, lo)
        if hi > cursor:
            cursor = hi
        if cursor >= t_hi:
            return None
    if cursor < t_hi:
        return (cursor, t_hi)
    return None


def verify_pipeline_drf_dlf(actions: Sequence[TileAction]) -> PipelineDRFDLFCertificate:
    """Verify DRF, DLF, async-proxy fencing, TMEM/bulk waits, and scratchpad initialization."""
    if isinstance(actions, str | bytes) or not isinstance(actions, Sequence):
        raise TargetError("actions must be a sequence of TileAction", code=_INVALID)

    acts = tuple(actions)
    seen_ids: set[str] = set()
    actors_order: list[str] = []
    actor_traces: dict[str, list[int]] = {}
    for idx, act in enumerate(acts):
        if not isinstance(act, TileAction):
            raise TargetError(
                f"actions[{idx}] must be a TileAction, got {type(act).__name__}",
                code=_INVALID,
            )
        if act.step_id in seen_ids:
            raise TargetError(f"duplicate TileAction.step_id {act.step_id!r}", code=_INVALID)
        seen_ids.add(act.step_id)
        if act.actor not in actor_traces:
            actors_order.append(act.actor)
            actor_traces[act.actor] = []
        actor_traces[act.actor].append(idx)

    n = len(acts)
    n_actors = len(actors_order)
    if n == 0:
        return PipelineDRFDLFCertificate(
            drf_certified=True,
            dlf_certified=True,
            init_safe=True,
            all_safe=True,
            violations=(),
            n_actions=0,
            n_actors=0,
        )

    violations: list[ConcurrencyViolation] = []
    drf_ok = True
    dlf_ok = True
    init_ok = True

    def _add_violation(v: ConcurrencyViolation) -> None:
        nonlocal drf_ok, dlf_ok, init_ok
        violations.append(v)
        if v.category == "drf":
            drf_ok = False
        elif v.category == "dlf":
            dlf_ok = False
        else:
            init_ok = False

    # Build synchronization wait-for & happens-before directed graph.
    # Node keys:
    #   ("in", idx)  : start of action idx
    #   ("out", idx) : completion of action idx
    #   ("bar", (barrier_id, stage, phase, occ)) : collective bar_sync rendezvous
    #   ("mb", (barrier_id, stage, phase))       : mbarrier completion gate
    #   ("cb", (barrier_id, stage, phase))       : cluster barrier completion gate
    NodeKey = tuple[Any, ...]
    adj: dict[NodeKey, list[NodeKey]] = {}
    node_order: list[NodeKey] = []

    def _ensure_node(nk: NodeKey) -> None:
        if nk not in adj:
            adj[nk] = []
            node_order.append(nk)

    def _add_edge(u: NodeKey, v: NodeKey) -> None:
        _ensure_node(u)
        _ensure_node(v)
        if v not in adj[u]:
            adj[u].append(v)

    for idx in range(n):
        _ensure_node(("in", idx))
        _ensure_node(("out", idx))

    # Actor program-order edges
    actor_pos: dict[int, int] = {}
    for actor in actors_order:
        trace = actor_traces[actor]
        for pos, idx in enumerate(trace):
            actor_pos[idx] = pos
            if pos > 0:
                _add_edge(("out", trace[pos - 1]), ("in", idx))

    # Group collective bar_sync occurrences per (actor, barrier_id, stage, phase)
    bar_groups: dict[tuple[str, int, int, int], list[int]] = {}
    bar_actor_occ: dict[tuple[str, str, int, int], int] = {}
    mb_inits: dict[str, list[int]] = {}
    mb_arrives: dict[tuple[str, int, int], list[int]] = {}
    mb_waits: dict[tuple[str, int, int], list[int]] = {}
    cb_arrives: dict[tuple[str, int, int], list[int]] = {}
    cb_waits: dict[tuple[str, int, int], list[int]] = {}

    for idx, act in enumerate(acts):
        if act.kind == "bar_sync":
            occ_key = (act.actor, act.barrier_id, act.stage, act.phase)
            occ = bar_actor_occ.get(occ_key, 0)
            bar_actor_occ[occ_key] = occ + 1
            bkey = (act.barrier_id, act.stage, act.phase, occ)
            bar_groups.setdefault(bkey, []).append(idx)
            bnode: NodeKey = ("bar", bkey)
            _add_edge(("in", idx), bnode)
            _add_edge(bnode, ("out", idx))
        else:
            _add_edge(("in", idx), ("out", idx))
            if act.kind == "mbarrier_init":
                mb_inits.setdefault(act.barrier_id, []).append(idx)
            elif act.kind == "mbarrier_arrive":
                mkey = (act.barrier_id, act.stage, act.phase)
                mb_arrives.setdefault(mkey, []).append(idx)
                _add_edge(("out", idx), ("mb", mkey))
            elif act.kind == "mbarrier_wait":
                mkey = (act.barrier_id, act.stage, act.phase)
                mb_waits.setdefault(mkey, []).append(idx)
                _add_edge(("mb", mkey), ("out", idx))
            elif act.kind == "cluster_barrier_arrive":
                ckey = (act.barrier_id, act.stage, act.phase)
                cb_arrives.setdefault(ckey, []).append(idx)
                _add_edge(("out", idx), ("cb", ckey))
            elif act.kind == "cluster_barrier_wait":
                ckey = (act.barrier_id, act.stage, act.phase)
                cb_waits.setdefault(ckey, []).append(idx)
                _add_edge(("cb", ckey), ("out", idx))

    # --- Law 4 & 5: Barrier balance, elect_one, expect_tx, cluster nesting, cycle detection ---

    # 4a. mbarrier_init elect_one=True check
    for act in acts:
        if act.kind == "mbarrier_init" and not act.elect_one:
            drf_ok = False
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.mbarrier_init_not_elect_one",
                    severity="critical",
                    category="init",
                    message=(
                        f"mbarrier_init step {act.step_id!r} on barrier {act.barrier_id!r} has "
                        "elect_one=False; multi-lane mbarrier initialization is undefined behavior."
                    ),
                    witness={
                        "step_id": act.step_id,
                        "actor": act.actor,
                        "barrier_id": act.barrier_id,
                        "elect_one": False,
                    },
                    repair_hint="Guard mbarrier_init with elect_one=True (single elected lane).",
                )
            )

    # 4b. Dangling expect_tx_bytes on mbarrier_arrive (including early-exit paths)
    for mkey, arr_indices in mb_arrives.items():
        wait_indices = mb_waits.get(mkey, [])
        for a_idx in arr_indices:
            act = acts[a_idx]
            if act.expect_tx_bytes > 0:
                if act.in_early_exit:
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.dangling_expect_tx_early_exit",
                            severity="critical",
                            category="dlf",
                            message=(
                                f"mbarrier_arrive step {act.step_id!r} posts "
                                f"expect_tx_bytes={_int_to_str(act.expect_tx_bytes)} on an "
                                f"early-exit path (barrier={act.barrier_id!r}, "
                                f"phase={_int_to_str(act.phase)})."
                            ),
                            witness={
                                "step_id": act.step_id,
                                "actor": act.actor,
                                "barrier_id": act.barrier_id,
                                "stage": act.stage,
                                "phase": act.phase,
                                "expect_tx_bytes": act.expect_tx_bytes,
                                "in_early_exit": True,
                            },
                            repair_hint=(
                                "Skip expect_tx arrival on early-exit branches or arrive with "
                                "expect_tx_bytes=0 when no async transaction is issued."
                            ),
                        )
                    )
                elif not wait_indices:
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.dangling_expect_tx",
                            severity="critical",
                            category="dlf",
                            message=(
                                f"mbarrier_arrive step {act.step_id!r} sets "
                                f"expect_tx_bytes={_int_to_str(act.expect_tx_bytes)} on barrier "
                                f"{act.barrier_id!r} (stage={_int_to_str(act.stage)}, "
                                f"phase={_int_to_str(act.phase)}) with no matching mbarrier_wait."
                            ),
                            witness={
                                "step_id": act.step_id,
                                "actor": act.actor,
                                "barrier_id": act.barrier_id,
                                "stage": act.stage,
                                "phase": act.phase,
                                "expect_tx_bytes": act.expect_tx_bytes,
                            },
                            repair_hint=(
                                "Ensure every mbarrier_arrive with expect_tx_bytes > 0 has a "
                                "matching mbarrier_wait on the same (barrier_id, stage, phase)."
                            ),
                        )
                    )

    # 5a. Missing mbarrier_arrive for mbarrier_wait & participant balance
    all_mkeys = sorted(set(mb_arrives) | set(mb_waits))
    for mkey in all_mkeys:
        bid, stg, ph = mkey
        arr_indices = mb_arrives.get(mkey, [])
        wait_indices = mb_waits.get(mkey, [])
        if wait_indices and not arr_indices:
            w_act = acts[wait_indices[0]]
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.mbarrier_missing_arrive",
                    severity="critical",
                    category="dlf",
                    message=(
                        f"mbarrier_wait step {w_act.step_id!r} waits on "
                        f"({bid!r}, stage={_int_to_str(stg)}, phase={_int_to_str(ph)}) with zero "
                        "matching mbarrier_arrive."
                    ),
                    witness={
                        "step_id": w_act.step_id,
                        "actor": w_act.actor,
                        "barrier_id": bid,
                        "stage": stg,
                        "phase": ph,
                    },
                    repair_hint=(
                        "Add a matching mbarrier_arrive on the producer actor for the same "
                        "(barrier_id, stage, phase)."
                    ),
                )
            )
        declared_parts: set[str] = set()
        for idx in arr_indices + wait_indices:
            declared_parts.update(acts[idx].participants)
        for init_idx in mb_inits.get(bid, ()):
            declared_parts.update(acts[init_idx].participants)
        if declared_parts:
            present = {acts[idx].actor for idx in arr_indices + wait_indices}
            missing = sorted(declared_parts - present)
            if missing:
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.mbarrier_missing_participant",
                        severity="critical",
                        category="dlf",
                        message=(
                            f"mbarrier ({bid!r}, stage={_int_to_str(stg)}, "
                            f"phase={_int_to_str(ph)}) is missing declared participants {missing}."
                        ),
                        witness={
                            "barrier_id": bid,
                            "stage": stg,
                            "phase": ph,
                            "missing_participants": missing,
                            "present_participants": sorted(present),
                        },
                        repair_hint=(
                            "Ensure every declared barrier participant executes arrive/wait."
                        ),
                    )
                )

    # 5b. bar_sync participant balance
    for bkey, b_indices in sorted(bar_groups.items()):
        bid, stg, ph, occ = bkey
        present = {acts[idx].actor for idx in b_indices}
        declared: set[str] = set()
        for idx in b_indices:
            declared.update(acts[idx].participants)
        expected = (declared | present) if declared else set(actors_order)
        missing = sorted(expected - present)
        if missing:
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.bar_sync_missing_participant",
                    severity="critical",
                    category="dlf",
                    message=(
                        f"bar_sync ({bid!r}, stage={_int_to_str(stg)}, phase={_int_to_str(ph)}, "
                        f"occ={occ}) is missing participating actors {missing}; CTA barrier will "
                        "deadlock."
                    ),
                    witness={
                        "barrier_id": bid,
                        "stage": stg,
                        "phase": ph,
                        "occurrence": occ,
                        "missing_participants": missing,
                        "present_participants": sorted(present),
                    },
                    repair_hint=(
                        "Ensure all CTA actors reach bar_sync uniformly (or restrict to an "
                        "explicit named barrier participant subset)."
                    ),
                )
            )

    # 5c. Cluster barrier nesting, key matching, & participant balance
    for actor in actors_order:
        pending_cb: TileAction | None = None
        for idx in actor_traces[actor]:
            act = acts[idx]
            if act.kind == "cluster_barrier_arrive":
                if pending_cb is not None:
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.nested_cluster_barrier",
                            severity="critical",
                            category="dlf",
                            message=(
                                f"Actor {actor!r} issues nested cluster_barrier_arrive "
                                f"{act.step_id!r} before waiting on prior arrive "
                                f"{pending_cb.step_id!r}."
                            ),
                            witness={
                                "actor": actor,
                                "first_step_id": pending_cb.step_id,
                                "nested_step_id": act.step_id,
                                "barrier_id": act.barrier_id,
                            },
                            repair_hint=(
                                "Complete cluster_barrier_wait before issuing another "
                                "cluster_barrier_arrive on the same CTA/actor."
                            ),
                        )
                    )
                else:
                    pending_cb = act
            elif act.kind == "cluster_barrier_wait":
                ckey = (act.barrier_id, act.stage, act.phase)
                if not cb_arrives.get(ckey):
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.cluster_barrier_missing_arrive",
                            severity="critical",
                            category="dlf",
                            message=(
                                f"cluster_barrier_wait step {act.step_id!r} on actor "
                                f"{actor!r} waits on ({act.barrier_id!r}, "
                                f"stage={_int_to_str(act.stage)}, "
                                f"phase={_int_to_str(act.phase)}) with zero matching "
                                "cluster_barrier_arrive."
                            ),
                            witness={
                                "step_id": act.step_id,
                                "actor": actor,
                                "barrier_id": act.barrier_id,
                                "stage": act.stage,
                                "phase": act.phase,
                            },
                            repair_hint=(
                                "Pair every cluster_barrier_wait with a matching "
                                "cluster_barrier_arrive on the same (barrier_id, stage, phase)."
                            ),
                        )
                    )
                if pending_cb is None:
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.cluster_barrier_wait_without_arrive",
                            severity="critical",
                            category="dlf",
                            message=(
                                f"Actor {actor!r} executes cluster_barrier_wait {act.step_id!r} "
                                f"on ({act.barrier_id!r}, stage={_int_to_str(act.stage)}, "
                                f"phase={_int_to_str(act.phase)}) without a prior pending "
                                "cluster_barrier_arrive on the same actor."
                            ),
                            witness={
                                "step_id": act.step_id,
                                "actor": actor,
                                "barrier_id": act.barrier_id,
                                "stage": act.stage,
                                "phase": act.phase,
                            },
                            repair_hint=(
                                f"Issue a matching cluster_barrier_arrive on actor {actor!r} "
                                f"before cluster_barrier_wait {act.step_id!r}."
                            ),
                        )
                    )
                else:
                    p_key = (pending_cb.barrier_id, pending_cb.stage, pending_cb.phase)
                    if p_key == ckey:
                        pending_cb = None
                    else:
                        _add_violation(
                            ConcurrencyViolation(
                                rule_id="pipeline.cluster_barrier_key_mismatch",
                                severity="critical",
                                category="dlf",
                                message=(
                                    f"Actor {actor!r} waits on cluster barrier "
                                    f"({act.barrier_id!r}, stage={_int_to_str(act.stage)}, "
                                    f"phase={_int_to_str(act.phase)}) at {act.step_id!r} while "
                                    f"pending arrive {pending_cb.step_id!r} targets "
                                    f"({pending_cb.barrier_id!r}, "
                                    f"stage={_int_to_str(pending_cb.stage)}, "
                                    f"phase={_int_to_str(pending_cb.phase)})."
                                ),
                                witness={
                                    "actor": actor,
                                    "arrive_step_id": pending_cb.step_id,
                                    "arrive_barrier_id": pending_cb.barrier_id,
                                    "arrive_stage": pending_cb.stage,
                                    "arrive_phase": pending_cb.phase,
                                    "wait_step_id": act.step_id,
                                    "wait_barrier_id": act.barrier_id,
                                    "wait_stage": act.stage,
                                    "wait_phase": act.phase,
                                },
                                repair_hint=(
                                    "Match cluster_barrier_wait (barrier_id, stage, phase) to "
                                    "the pending cluster_barrier_arrive on the same actor."
                                ),
                            )
                        )
        if pending_cb is not None:
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.unwaited_cluster_arrive",
                    severity="high",
                    category="dlf",
                    message=(
                        f"Actor {actor!r} exits after cluster_barrier_arrive "
                        f"{pending_cb.step_id!r} without a matching cluster_barrier_wait."
                    ),
                    witness={
                        "actor": actor,
                        "step_id": pending_cb.step_id,
                        "barrier_id": pending_cb.barrier_id,
                    },
                    repair_hint="Issue cluster_barrier_wait before CTA exit.",
                )
            )

    all_ckeys = sorted(set(cb_arrives) | set(cb_waits))
    for ckey in all_ckeys:
        bid, stg, ph = ckey
        cb_arr_indices = cb_arrives.get(ckey, [])
        cb_wait_indices = cb_waits.get(ckey, [])
        declared_cb_parts: set[str] = set()
        for idx in cb_arr_indices + cb_wait_indices:
            declared_cb_parts.update(acts[idx].participants)
        if declared_cb_parts:
            arr_actors = {acts[idx].actor for idx in cb_arr_indices}
            wait_actors = {acts[idx].actor for idx in cb_wait_indices}
            missing_arr = sorted(declared_cb_parts - arr_actors)
            missing_wait = sorted(declared_cb_parts - wait_actors)
            if missing_arr or missing_wait:
                missing_cb = sorted(set(missing_arr) | set(missing_wait))
                present_cb = sorted(arr_actors & wait_actors)
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.cluster_barrier_missing_participant",
                        severity="critical",
                        category="dlf",
                        message=(
                            f"cluster barrier ({bid!r}, stage={_int_to_str(stg)}, "
                            f"phase={_int_to_str(ph)}) is missing declared participants: "
                            f"missing_arrive={missing_arr}, missing_wait={missing_wait}."
                        ),
                        witness={
                            "barrier_id": bid,
                            "stage": stg,
                            "phase": ph,
                            "missing_participants": missing_cb,
                            "missing_arrive_participants": missing_arr,
                            "missing_wait_participants": missing_wait,
                            "present_participants": present_cb,
                            "arrived_participants": sorted(arr_actors),
                            "waited_participants": sorted(wait_actors),
                        },
                        repair_hint=(
                            "Ensure every declared cluster barrier participant executes both "
                            "cluster_barrier_arrive and cluster_barrier_wait."
                        ),
                    )
                )

    # 5d. Exact cycle detection on wait-for graph (iterative 3-color DFS)
    color: dict[NodeKey, int] = {nk: 0 for nk in node_order}  # 0=white, 1=gray, 2=black
    found_cycles: list[list[str]] = []
    seen_cycle_sigs: set[tuple[str, ...]] = set()

    for start in node_order:
        if color[start] != 0:
            continue
        stack: list[tuple[NodeKey, int]] = [(start, 0)]
        path_nodes: list[NodeKey] = [start]
        path_index: dict[NodeKey, int] = {start: 0}
        color[start] = 1
        while stack:
            node, edge_i = stack[-1]
            nbrs = adj[node]
            if edge_i < len(nbrs):
                stack[-1] = (node, edge_i + 1)
                nxt = nbrs[edge_i]
                if color[nxt] == 0:
                    color[nxt] = 1
                    path_index[nxt] = len(path_nodes)
                    path_nodes.append(nxt)
                    stack.append((nxt, 0))
                elif color[nxt] == 1:
                    cyc_raw = [*path_nodes[path_index[nxt] :], nxt]
                    step_trace: list[str] = []
                    for cn in cyc_raw:
                        if cn[0] in ("in", "out"):
                            sid = acts[int(cn[1])].step_id
                            if not step_trace or step_trace[-1] != sid:
                                step_trace.append(sid)
                    if step_trace:
                        if step_trace[0] != step_trace[-1]:
                            step_trace.append(step_trace[0])
                        core = tuple(step_trace[:-1])
                        if core:
                            min_rot = min(core[i:] + core[:i] for i in range(len(core)))
                            if min_rot not in seen_cycle_sigs:
                                seen_cycle_sigs.add(min_rot)
                                found_cycles.append(step_trace)
            else:
                color[node] = 2
                stack.pop()
                popped = path_nodes.pop()
                del path_index[popped]

    for cyc in found_cycles:
        _add_violation(
            ConcurrencyViolation(
                rule_id="pipeline.deadlock_cycle",
                severity="critical",
                category="dlf",
                message=(
                    f"Cyclic synchronization deadlock detected across steps: {' -> '.join(cyc)}."
                ),
                witness={"cycle_steps": cyc},
                repair_hint=(
                    "Break the cyclic barrier dependency by reordering arrive/wait phases so "
                    "synchronization edges form a strict DAG."
                ),
            )
        )

    # --- Compute exact Happens-Before (HB) reachability ---
    # Reachability from ("out", i) to ("in", j) and ("out", j) via BFS.
    reach_from_out: list[set[NodeKey]] = []
    for i in range(n):
        visited: set[NodeKey] = set()
        q: deque[NodeKey] = deque([("out", i)])
        visited.add(("out", i))
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        reach_from_out.append(visited)

    def _strict_hb(i: int, j: int) -> bool:
        if i == j:
            return False
        return ("in", j) in reach_from_out[i] and ("in", i) not in reach_from_out[j]

    # --- Law 4c: mbarrier_init happens-before every arrive / wait on that barrier ---
    for bid, init_indices in sorted(mb_inits.items()):
        for use_idx, use_act in enumerate(acts):
            if (
                use_act.kind not in ("mbarrier_arrive", "mbarrier_wait")
                or use_act.barrier_id != bid
            ):
                continue
            stage_inits = [idx for idx in init_indices if acts[idx].stage == use_act.stage]
            cand_inits = stage_inits if stage_inits else init_indices
            if not any(_strict_hb(init_idx, use_idx) for init_idx in cand_inits):
                first_init = acts[cand_inits[0]]
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.mbarrier_init_unsynchronized",
                        severity="critical",
                        category="init",
                        message=(
                            f"{use_act.kind} step {use_act.step_id!r} on actor {use_act.actor!r} "
                            f"uses mbarrier {bid!r} without a happens-before sync after "
                            f"mbarrier_init {first_init.step_id!r} on actor {first_init.actor!r}."
                        ),
                        witness={
                            "init_step": first_init.step_id,
                            "init_actor": first_init.actor,
                            "use_step": use_act.step_id,
                            "use_actor": use_act.actor,
                            "use_kind": use_act.kind,
                            "barrier_id": bid,
                            "stage": use_act.stage,
                            "phase": use_act.phase,
                        },
                        repair_hint=(
                            "Insert a collective bar_sync (or CTA fence/barrier) after "
                            f"mbarrier_init {first_init.step_id!r} before any actor executes "
                            f"{use_act.kind} on {bid!r}."
                        ),
                    )
                )

    # --- Law 1: Data-Race Freedom (DRF) ---
    mem_indices = [i for i, a in enumerate(acts) if a.kind in _MEM_ACCESS_KINDS]
    for p_pos in range(len(mem_indices)):
        i = mem_indices[p_pos]
        a = acts[i]
        for q_pos in range(p_pos + 1, len(mem_indices)):
            j = mem_indices[q_pos]
            b = acts[j]
            if a.buffer != b.buffer or a.memory_space != b.memory_space:
                continue
            if not _ranges_overlap(a.offset_range, b.offset_range):
                continue
            if a.kind not in _WRITE_KINDS and b.kind not in _WRITE_KINDS:
                continue
            if a.actor != b.actor and not (_strict_hb(i, j) or _strict_hb(j, i)):
                ov_lo = max(a.offset_range[0], b.offset_range[0])
                ov_hi = min(a.offset_range[1], b.offset_range[1])
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.data_race",
                        severity="critical",
                        category="drf",
                        message=(
                            f"Unordered cross-actor data race between {a.step_id!r} "
                            f"({a.actor}:{a.kind}) and {b.step_id!r} ({b.actor}:{b.kind}) "
                            f"on {a.memory_space}:{a.buffer}"
                            f"[{_int_to_str(ov_lo)}, {_int_to_str(ov_hi)})."
                        ),
                        witness={
                            "step_a": a.step_id,
                            "actor_a": a.actor,
                            "kind_a": a.kind,
                            "step_b": b.step_id,
                            "actor_b": b.actor,
                            "kind_b": b.kind,
                            "buffer": a.buffer,
                            "memory_space": a.memory_space,
                            "overlap_range": [ov_lo, ov_hi],
                        },
                        repair_hint=(
                            "Synchronize the conflicting accesses with an mbarrier arrive/wait "
                            "pair or collective bar_sync, or partition offset_range disjointly."
                        ),
                    )
                )

    # --- Law 1b: Mandatory async_copy completion wait (same-actor & cross-actor) ---
    load_wait_indices = [i for i, a in enumerate(acts) if a.kind == "wait_async_load"]
    tx_arrive_wait_pairs: list[tuple[int, int]] = []
    for mkey, arr_indices in mb_arrives.items():
        w_list = mb_waits.get(mkey, [])
        if not w_list:
            continue
        for a_idx in arr_indices:
            if acts[a_idx].expect_tx_bytes > 0 and not acts[a_idx].in_early_exit:
                for w_idx in w_list:
                    if ("in", a_idx) not in reach_from_out[w_idx]:
                        tx_arrive_wait_pairs.append((a_idx, w_idx))

    for i, cp in enumerate(acts):
        if cp.kind != "async_copy":
            continue
        for j, dep in enumerate(acts):
            if j == i or dep.kind not in _MEM_ACCESS_KINDS:
                continue
            if dep.buffer != cp.buffer or dep.memory_space != cp.memory_space:
                continue
            if not _ranges_overlap(cp.offset_range, dep.offset_range):
                continue
            same_actor_after = cp.actor == dep.actor and actor_pos[i] < actor_pos[j]
            if not (_strict_hb(i, j) or same_actor_after):
                continue
            waited_by_load = any(
                acts[w].actor == cp.actor
                and acts[w].buffer in ("", cp.buffer)
                and (
                    (_strict_hb(i, w) and _strict_hb(w, j))
                    or (same_actor_after and actor_pos[i] < actor_pos[w] < actor_pos[j])
                )
                for w in load_wait_indices
            )
            waited_by_tx_mb = any(
                acts[a_idx].actor == cp.actor
                and acts[a_idx].buffer in ("", cp.buffer)
                and (_strict_hb(i, a_idx) or actor_pos[i] < actor_pos[a_idx])
                and (
                    _strict_hb(w_idx, j)
                    or (acts[w_idx].actor == dep.actor and actor_pos[w_idx] < actor_pos[j])
                )
                for a_idx, w_idx in tx_arrive_wait_pairs
            )
            if not (waited_by_load or waited_by_tx_mb):
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.async_copy_unwaited_hazard",
                        severity="critical",
                        category="drf",
                        message=(
                            f"Access {dep.step_id!r} ({dep.actor}:{dep.kind}) on {cp.buffer!r} "
                            f"depends on async_copy {cp.step_id!r} ({cp.actor}) without an "
                            "intervening wait_async_load or expect_tx mbarrier arrive/wait."
                        ),
                        witness={
                            "copy_actor": cp.actor,
                            "access_actor": dep.actor,
                            "copy_step": cp.step_id,
                            "access_step": dep.step_id,
                            "buffer": cp.buffer,
                        },
                        repair_hint=(
                            "Await async_copy completion via wait_async_load on the issuing actor "
                            "or an mbarrier_arrive(expect_tx_bytes > 0) paired with mbarrier_wait "
                            "before dependent accesses."
                        ),
                    )
                )

    # --- Law 2: Async-Proxy Fence Ordering (async_copy -> fence_async_proxy -> mma_consume) ---
    fence_indices = [i for i, a in enumerate(acts) if a.kind == "fence_async_proxy"]
    for i, w in enumerate(acts):
        if w.kind != "async_copy" or w.memory_space != "shared":
            continue
        for j, c in enumerate(acts):
            if c.kind != "mma_consume" or c.memory_space != "shared":
                continue
            if w.buffer != c.buffer or not _ranges_overlap(w.offset_range, c.offset_range):
                continue
            if not _strict_hb(i, j):
                continue
            has_fence = any(
                (acts[f].buffer == "" or acts[f].buffer == w.buffer)
                and _strict_hb(i, f)
                and _strict_hb(f, j)
                for f in fence_indices
            )
            if not has_fence:
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.missing_async_proxy_fence",
                        severity="critical",
                        category="drf",
                        message=(
                            f"async_copy {w.step_id!r} -> mma_consume {c.step_id!r} on shared "
                            f"buffer {w.buffer!r} lacks an intervening fence_async_proxy."
                        ),
                        witness={
                            "copy_step": w.step_id,
                            "consume_step": c.step_id,
                            "buffer": w.buffer,
                            "copy_actor": w.actor,
                            "consume_actor": c.actor,
                        },
                        repair_hint=(
                            "Insert fence_async_proxy after async_copy (before mbarrier_arrive "
                            "or after mbarrier_wait) before tensor-core mma_consume."
                        ),
                    )
                )

    # --- Law 3: TMEM waits, bulk_store waits, and commit_async discipline ---
    # 3a. TMEM tensor_load / tensor_store waits before release, reuse, or exit
    for actor in actors_order:
        trace = actor_traces[actor]
        pending_tmem: list[tuple[int, str]] = []  # (action_idx, required_wait_kind)
        for idx in trace:
            act = acts[idx]
            if act.memory_space == "tmem" and act.kind in _MEM_ACCESS_KINDS:
                for p_idx, req_w in list(pending_tmem):
                    p_act = acts[p_idx]
                    if p_act.buffer != act.buffer or not _ranges_overlap(
                        p_act.offset_range, act.offset_range
                    ):
                        continue
                    # Pending tensor_store conflicts with any overlapping read/write (RAW/WAW).
                    # Pending tensor_load conflicts with any overlapping write (WAR).
                    if p_act.kind == "tensor_store" or act.kind in _WRITE_KINDS:
                        _add_violation(
                            ConcurrencyViolation(
                                rule_id="pipeline.tmem_missing_wait",
                                severity="critical",
                                category="drf",
                                message=(
                                    f"TMEM {p_act.kind} step {p_act.step_id!r} is followed by "
                                    f"overlapping TMEM {act.kind} {act.step_id!r} without {req_w}."
                                ),
                                witness={
                                    "tmem_step": p_act.step_id,
                                    "tmem_kind": p_act.kind,
                                    "next_step": act.step_id,
                                    "next_kind": act.kind,
                                    "required_wait": req_w,
                                    "actor": actor,
                                    "buffer": p_act.buffer,
                                },
                                repair_hint=(
                                    f"Insert {req_w} before reusing TMEM buffer {p_act.buffer!r}."
                                ),
                            )
                        )
                if act.kind == "tensor_load":
                    pending_tmem.append((idx, "wait_async_load"))
                elif act.kind == "tensor_store":
                    pending_tmem.append((idx, "wait_async_store"))
            elif act.kind in ("wait_async_load", "wait_async_store"):
                pending_tmem = [
                    (p_idx, req_w)
                    for p_idx, req_w in pending_tmem
                    if not (
                        req_w == act.kind and (act.buffer == "" or act.buffer == acts[p_idx].buffer)
                    )
                ]
            elif act.kind in ("mbarrier_arrive", "bar_sync", "cluster_barrier_arrive"):
                for p_idx, req_w in pending_tmem:
                    p_act = acts[p_idx]
                    _add_violation(
                        ConcurrencyViolation(
                            rule_id="pipeline.tmem_missing_wait",
                            severity="critical",
                            category="drf",
                            message=(
                                f"TMEM {p_act.kind} step {p_act.step_id!r} on {p_act.buffer!r} "
                                f"is released at {act.step_id!r} without an intervening {req_w}."
                            ),
                            witness={
                                "tmem_step": p_act.step_id,
                                "tmem_kind": p_act.kind,
                                "release_step": act.step_id,
                                "required_wait": req_w,
                                "actor": actor,
                                "buffer": p_act.buffer,
                            },
                            repair_hint=(
                                f"Insert {req_w} after {p_act.step_id!r} before releasing TMEM "
                                f"buffer {p_act.buffer!r} at {act.step_id!r}."
                            ),
                        )
                    )
                pending_tmem.clear()
        for p_idx, req_w in pending_tmem:
            p_act = acts[p_idx]
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.tmem_missing_wait",
                    severity="critical",
                    category="drf",
                    message=(
                        f"TMEM {p_act.kind} step {p_act.step_id!r} on {p_act.buffer!r} never "
                        f"executes {req_w} before actor {actor!r} exits."
                    ),
                    witness={
                        "tmem_step": p_act.step_id,
                        "tmem_kind": p_act.kind,
                        "required_wait": req_w,
                        "actor": actor,
                        "buffer": p_act.buffer,
                    },
                    repair_hint=f"Add {req_w} before exiting actor {actor!r}.",
                )
            )

    # 3b. bulk_store completion wait before subsequent overlapping access or exit
    store_wait_indices = [i for i, a in enumerate(acts) if a.kind == "wait_async_store"]
    bar_group_lists = list(bar_groups.values())
    for i, bs in enumerate(acts):
        if bs.kind != "bulk_store":
            continue
        flagged_bs = False
        for j, other in enumerate(acts):
            if j == i or other.kind not in _MEM_ACCESS_KINDS:
                continue
            if other.buffer != bs.buffer or other.memory_space != bs.memory_space:
                continue
            if not _ranges_overlap(bs.offset_range, other.offset_range):
                continue
            if not _strict_hb(i, j):
                continue
            waited_by_store = any(
                acts[w].actor == bs.actor
                and acts[w].buffer in ("", bs.buffer)
                and _strict_hb(i, w)
                and _strict_hb(w, j)
                for w in store_wait_indices
            )
            waited_by_bar = any(
                any(acts[wa].actor == bs.actor and _strict_hb(i, wa) for wa in grp)
                and any(_strict_hb(wb, j) for wb in grp)
                for grp in bar_group_lists
            )
            if not (waited_by_store or waited_by_bar):
                flagged_bs = True
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.bulk_store_missing_wait",
                        severity="critical",
                        category="drf",
                        message=(
                            f"bulk_store {bs.step_id!r} on {bs.buffer!r} is followed by "
                            f"{other.step_id!r} ({other.kind}) without wait_async_store or "
                            f"bar_sync executed by {bs.actor!r}."
                        ),
                        witness={
                            "bulk_store_step": bs.step_id,
                            "bulk_store_actor": bs.actor,
                            "subsequent_step": other.step_id,
                            "buffer": bs.buffer,
                            "memory_space": bs.memory_space,
                        },
                        repair_hint=(
                            f"Insert wait_async_store or participating bar_sync on {bs.actor!r} "
                            "after bulk_store before any subsequent read or write to the "
                            "overlapping region."
                        ),
                    )
                )
        if not flagged_bs:
            has_any_wait = any(
                acts[w].actor == bs.actor and acts[w].buffer in ("", bs.buffer) and _strict_hb(i, w)
                for w in store_wait_indices
            ) or any(
                any(acts[wa].actor == bs.actor and _strict_hb(i, wa) for wa in grp)
                for grp in bar_group_lists
            )
            if not has_any_wait:
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.bulk_store_missing_wait",
                        severity="critical",
                        category="drf",
                        message=(
                            f"bulk_store {bs.step_id!r} on {bs.buffer!r} is never followed by "
                            f"wait_async_store or bar_sync on {bs.actor!r} before completion."
                        ),
                        witness={
                            "bulk_store_step": bs.step_id,
                            "actor": bs.actor,
                            "buffer": bs.buffer,
                            "memory_space": bs.memory_space,
                        },
                        repair_hint=(
                            f"Insert wait_async_store or participating bar_sync on {bs.actor!r} "
                            "after bulk_store."
                        ),
                    )
                )

    # 3c. commit_async discipline on actors using commit_async
    for actor in actors_order:
        trace = actor_traces[actor]
        uses_commit = any(acts[idx].kind == "commit_async" for idx in trace)
        if not uses_commit:
            continue
        uncommitted: list[TileAction] = []
        for idx in trace:
            act = acts[idx]
            if act.kind == "async_copy":
                uncommitted.append(act)
            elif act.kind == "commit_async":
                uncommitted.clear()
            elif act.kind == "wait_async_load" and uncommitted:
                _add_violation(
                    ConcurrencyViolation(
                        rule_id="pipeline.uncommitted_async_copy",
                        severity="critical",
                        category="drf",
                        message=(
                            f"Actor {actor!r} executes wait_async_load {act.step_id!r} with "
                            f"uncommitted async_copy {[u.step_id for u in uncommitted]}."
                        ),
                        witness={
                            "actor": actor,
                            "wait_step": act.step_id,
                            "uncommitted_steps": [u.step_id for u in uncommitted],
                        },
                        repair_hint="Issue commit_async after async_copy before wait_async_load.",
                    )
                )
        if uncommitted:
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.uncommitted_async_copy",
                    severity="critical",
                    category="drf",
                    message=(
                        f"Actor {actor!r} exits with uncommitted async_copy "
                        f"{[u.step_id for u in uncommitted]}."
                    ),
                    witness={
                        "actor": actor,
                        "uncommitted_steps": [u.step_id for u in uncommitted],
                    },
                    repair_hint=(
                        "Issue commit_async after every async_copy group before actor exit."
                    ),
                )
            )

    # --- Law 6: Uninitialized-Buffer Read Detection on internal scratchpads (shared / tmem) ---
    write_indices = [i for i, a in enumerate(acts) if a.kind in _WRITE_KINDS]
    for r_idx, r in enumerate(acts):
        if r.kind not in _READ_KINDS or r.memory_space not in ("shared", "tmem"):
            continue
        covering: list[tuple[int, int]] = []
        for w_idx in write_indices:
            w = acts[w_idx]
            if (
                w.buffer == r.buffer
                and w.memory_space == r.memory_space
                and _strict_hb(w_idx, r_idx)
            ):
                covering.append(w.offset_range)
        uncov = _first_uncovered_subrange(r.offset_range, covering)
        if uncov is not None:
            _add_violation(
                ConcurrencyViolation(
                    rule_id="pipeline.uninitialized_read",
                    severity="critical",
                    category="init",
                    message=(
                        f"Read {r.step_id!r} ({r.actor}:{r.kind}) on {r.memory_space}:{r.buffer}"
                        f"[{_int_to_str(r.offset_range[0])}, {_int_to_str(r.offset_range[1])}) "
                        f"has no happens-before initializing write covering "
                        f"[{_int_to_str(uncov[0])}, {_int_to_str(uncov[1])})."
                    ),
                    witness={
                        "step_id": r.step_id,
                        "actor": r.actor,
                        "kind": r.kind,
                        "buffer": r.buffer,
                        "memory_space": r.memory_space,
                        "read_range": list(r.offset_range),
                        "uncovered_range": list(uncov),
                    },
                    repair_hint=(
                        f"Ensure an initializing write/async_copy/tensor_store covers "
                        f"{r.memory_space}:{r.buffer}"
                        f"[{_int_to_str(uncov[0])}, {_int_to_str(uncov[1])}) and happens-before "
                        f"{r.step_id!r}."
                    ),
                )
            )

    all_safe = drf_ok and dlf_ok and init_ok and len(violations) == 0
    return PipelineDRFDLFCertificate(
        drf_certified=drf_ok,
        dlf_certified=dlf_ok,
        init_safe=init_ok,
        all_safe=all_safe,
        violations=tuple(violations),
        n_actions=n,
        n_actors=n_actors,
    )


# --------------------------------------------------------------------------- Engine 5: Arch Bridge


@dataclass(frozen=True)
class ArchKernelReadinessReport:
    """Unified formal deployment-readiness audit bridging :class:`ArchSpec` to kernel checks."""

    arch_name: str
    arch_digest: str
    target_name: str
    ready_for_deployment: bool
    numerics_cert: KernelNumericsCertificate
    index_cert: IndexArithmeticCertificate
    footprint_certs: Mapping[str, TileFootprintCertificate]
    pipeline_cert: PipelineDRFDLFCertificate
    total_violations: int
    critical_violations: int
    counterexamples: tuple[Mapping[str, Any], ...]
    repair_actions: tuple[str, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        frozen_fp = MappingProxyType(dict(self.footprint_certs))
        frozen_ce = tuple(
            _freeze_witness(ce, f"ArchKernelReadinessReport.counterexamples[{i}]")
            for i, ce in enumerate(self.counterexamples)
        )
        object.__setattr__(self, "footprint_certs", frozen_fp)
        object.__setattr__(self, "counterexamples", frozen_ce)
        object.__setattr__(self, "digest", canonical_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "arch_name": self.arch_name,
            "arch_digest": self.arch_digest,
            "target_name": self.target_name,
            "ready_for_deployment": self.ready_for_deployment,
            "numerics_cert": self.numerics_cert.to_json(),
            "index_cert": self.index_cert.to_json(),
            "footprint_certs": {k: v.to_json() for k, v in self.footprint_certs.items()},
            "pipeline_cert": self.pipeline_cert.to_json(),
            "total_violations": self.total_violations,
            "critical_violations": self.critical_violations,
            "counterexamples": [_thaw_witness(ce) for ce in self.counterexamples],
            "repair_actions": list(self.repair_actions),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._payload()
        out["digest"] = self.digest
        return out


def _resolve_target(target: TargetProfile | str | None) -> tuple[TargetProfile | None, str]:
    if target is None:
        return None, "generic"
    if isinstance(target, TargetProfile):
        return target, target.name
    if type(target) is str:
        key = _req_nonempty_str(target, "target").strip()
        if key in TARGET_PRESETS:
            prof = get_target_preset(key)
            return prof, prof.name
        aliased = _TARGET_PRESET_ALIASES.get(key.lower())
        if aliased is not None:
            prof = get_target_preset(aliased)
            return prof, prof.name
        raise TargetError(
            f"unknown target preset {target!r}; available: "
            f"{sorted(set(TARGET_PRESETS) | set(_TARGET_PRESET_ALIASES))}",
            code=_UNKNOWN_PRESET,
        )
    raise TargetError(
        f"target must be a TargetProfile, preset str, or None, got {type(target).__name__}",
        code=_INVALID,
    )


def _synthesize_canonical_pipeline(
    target: TargetProfile | None,
    *,
    tile_bytes: int,
    out_tile_bytes: int,
) -> tuple[TileAction, ...]:
    """Synthesize a clean target-appropriate tiled producer-MMA-epilogue pipeline schedule."""
    tb = max(1, tile_bytes)
    ob = max(1, out_tile_bytes)

    if target is not None and "cpu" in target.name.lower():
        return (
            TileAction(
                step_id="cpu_load_tile",
                actor="worker_0",
                kind="write",
                buffer="l1_tile",
                memory_space="shared",
                offset_range=(0, tb),
            ),
            TileAction(
                step_id="cpu_compute_tile",
                actor="worker_0",
                kind="read",
                buffer="l1_tile",
                memory_space="shared",
                offset_range=(0, tb),
            ),
            TileAction(
                step_id="cpu_store_out",
                actor="worker_0",
                kind="write",
                buffer="gmem_out",
                memory_space="global",
                offset_range=(0, ob),
            ),
        )

    is_tma_warp_specialized = target is not None and (
        "fp8" in target.native_dtypes or "h100" in target.name.lower()
    )
    if is_tma_warp_specialized:
        parts = ("producer_warp", "mma_warp", "epilogue_warp")
        return (
            TileAction(
                step_id="init_k_mb",
                actor="producer_warp",
                kind="mbarrier_init",
                memory_space="barrier",
                barrier_id="k_ready",
                elect_one=True,
            ),
            TileAction(
                step_id="init_o_mb",
                actor="producer_warp",
                kind="mbarrier_init",
                memory_space="barrier",
                barrier_id="o_ready",
                elect_one=True,
            ),
            TileAction(
                step_id="init_sync_prod",
                actor="producer_warp",
                kind="bar_sync",
                memory_space="barrier",
                barrier_id="init_cta",
                participants=parts,
            ),
            TileAction(
                step_id="init_sync_mma",
                actor="mma_warp",
                kind="bar_sync",
                memory_space="barrier",
                barrier_id="init_cta",
                participants=parts,
            ),
            TileAction(
                step_id="init_sync_epi",
                actor="epilogue_warp",
                kind="bar_sync",
                memory_space="barrier",
                barrier_id="init_cta",
                participants=parts,
            ),
            TileAction(
                step_id="prod_async_copy_kv",
                actor="producer_warp",
                kind="async_copy",
                buffer="smem_kv",
                memory_space="shared",
                offset_range=(0, tb),
            ),
            TileAction(
                step_id="prod_fence_proxy",
                actor="producer_warp",
                kind="fence_async_proxy",
                buffer="smem_kv",
                memory_space="shared",
            ),
            TileAction(
                step_id="prod_arr_k_ready",
                actor="producer_warp",
                kind="mbarrier_arrive",
                memory_space="barrier",
                barrier_id="k_ready",
                phase=0,
                expect_tx_bytes=tb,
            ),
            TileAction(
                step_id="mma_wait_k_ready",
                actor="mma_warp",
                kind="mbarrier_wait",
                memory_space="barrier",
                barrier_id="k_ready",
                phase=0,
            ),
            TileAction(
                step_id="mma_consume_kv",
                actor="mma_warp",
                kind="mma_consume",
                buffer="smem_kv",
                memory_space="shared",
                offset_range=(0, tb),
            ),
            TileAction(
                step_id="mma_tmem_store_o",
                actor="mma_warp",
                kind="tensor_store",
                buffer="tmem_o",
                memory_space="tmem",
                offset_range=(0, ob),
            ),
            TileAction(
                step_id="mma_wait_tmem_store",
                actor="mma_warp",
                kind="wait_async_store",
                buffer="tmem_o",
                memory_space="tmem",
            ),
            TileAction(
                step_id="mma_arr_o_ready",
                actor="mma_warp",
                kind="mbarrier_arrive",
                memory_space="barrier",
                barrier_id="o_ready",
                phase=0,
            ),
            TileAction(
                step_id="epi_wait_o_ready",
                actor="epilogue_warp",
                kind="mbarrier_wait",
                memory_space="barrier",
                barrier_id="o_ready",
                phase=0,
            ),
            TileAction(
                step_id="epi_tmem_load_o",
                actor="epilogue_warp",
                kind="tensor_load",
                buffer="tmem_o",
                memory_space="tmem",
                offset_range=(0, ob),
            ),
            TileAction(
                step_id="epi_wait_tmem_load",
                actor="epilogue_warp",
                kind="wait_async_load",
                buffer="tmem_o",
                memory_space="tmem",
            ),
            TileAction(
                step_id="epi_bulk_store_out",
                actor="epilogue_warp",
                kind="bulk_store",
                buffer="gmem_out",
                memory_space="global",
                offset_range=(0, ob),
            ),
            TileAction(
                step_id="epi_wait_bulk_store",
                actor="epilogue_warp",
                kind="wait_async_store",
                buffer="gmem_out",
                memory_space="global",
            ),
        )

    # Standard GPU async-copy + commit + bar_sync + MMA + epilogue pipeline
    parts2 = ("loader_warp", "compute_warp")
    return (
        TileAction(
            step_id="ld_async_copy",
            actor="loader_warp",
            kind="async_copy",
            buffer="smem_tile",
            memory_space="shared",
            offset_range=(0, tb),
        ),
        TileAction(
            step_id="ld_commit",
            actor="loader_warp",
            kind="commit_async",
            memory_space="shared",
        ),
        TileAction(
            step_id="ld_wait",
            actor="loader_warp",
            kind="wait_async_load",
            buffer="smem_tile",
            memory_space="shared",
        ),
        TileAction(
            step_id="ld_fence_proxy",
            actor="loader_warp",
            kind="fence_async_proxy",
            buffer="smem_tile",
            memory_space="shared",
        ),
        TileAction(
            step_id="ld_bar_sync",
            actor="loader_warp",
            kind="bar_sync",
            memory_space="barrier",
            barrier_id="tile_ready",
            participants=parts2,
        ),
        TileAction(
            step_id="cmp_bar_sync",
            actor="compute_warp",
            kind="bar_sync",
            memory_space="barrier",
            barrier_id="tile_ready",
            participants=parts2,
        ),
        TileAction(
            step_id="cmp_mma_consume",
            actor="compute_warp",
            kind="mma_consume",
            buffer="smem_tile",
            memory_space="shared",
            offset_range=(0, tb),
        ),
        TileAction(
            step_id="cmp_store_out",
            actor="compute_warp",
            kind="write",
            buffer="gmem_out",
            memory_space="global",
            offset_range=(0, ob),
        ),
    )


def _extract_block_optional_int(block: BlockSpec, key: str) -> int | None:
    raw = block.config.get(key)
    if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw if raw >= 1 else None


def _find_nonmultiple_row_witness(
    b_rng: IndexRange,
    s_rng: IndexRange,
    tile_m: int,
) -> int | None:
    """Find an achievable positive ``b * s`` inside ``b_rng x s_rng`` indivisible by ``tile_m``."""
    if tile_m <= 1 or b_rng.hi == 0 or s_rng.hi == 0:
        return None
    b_start = max(1, b_rng.lo)
    s_start = max(1, s_rng.lo)
    candidates: list[tuple[int, int]] = [(b_start, s_start)]
    if b_start + 1 <= b_rng.hi:
        candidates.append((b_start + 1, s_start))
    if s_start + 1 <= s_rng.hi:
        candidates.append((b_start, s_start + 1))
    if b_start + 1 <= b_rng.hi and s_start + 1 <= s_rng.hi:
        candidates.append((b_start + 1, s_start + 1))
    for b_val, s_val in candidates:
        m_val = b_val * s_val
        if m_val % tile_m != 0:
            return m_val
    return None


def audit_arch_kernel_readiness(
    arch_spec: ArchSpec,
    *,
    target: TargetProfile | str | None = None,
    batch: int | IndexRange = 1,
    seqlen_q: int | IndexRange = 512,
    seqlen_k: int | IndexRange | None = None,
    page_size: int | IndexRange | None = None,
    page_table_cols: int | IndexRange | None = None,
    num_splits: int | IndexRange = 1,
    num_experts: int | IndexRange | None = None,
    vocab_size: int | IndexRange | None = None,
    input_format: str | FloatFormatSpec = "bf16",
    accum_format: str | FloatFormatSpec = "fp32",
    output_format: str | FloatFormatSpec | None = None,
    scale_format: str | FloatFormatSpec | None = None,
    scale_code_range: tuple[int, int] = (0, 254),
    operand_max_abs: float | Fraction = 1.0,
    softmax_scale: float | Fraction | None = None,
    allow_all_masked_first_tile: bool = False,
    uses_fast_exp2_log2e: bool = True,
    tile_shape: tuple[int, int, int] = (128, 64, 64),
    index_bits: Literal[32, 64] = 32,
    signed_index: bool = True,
    vector_align_bytes: int = 16,
    predicated_tail: bool = True,
    base_ptr_offset_bytes: int = 0,
    uses_varlen_div: bool = False,
    allows_zero_context: bool = False,
    pipeline_actions: Sequence[TileAction] | None = None,
) -> ArchKernelReadinessReport:
    """Run all 4 formal kernel verifiers end-to-end across an :class:`~arah.arch.spec.ArchSpec`."""
    if not isinstance(arch_spec, ArchSpec):
        raise TargetError(
            f"arch_spec must be an ArchSpec, got {type(arch_spec).__name__}",
            code=_INVALID,
        )

    target_prof, target_name = _resolve_target(target)
    if isinstance(tile_shape, str | bytes) or not isinstance(tile_shape, Sequence):
        raise TargetError("tile_shape must be a 3-tuple (tile_m, tile_n, tile_k)", code=_INVALID)
    if len(tile_shape) != 3:
        raise TargetError("tile_shape must have length 3", code=_INVALID)
    tile_m = _req_exact_int(tile_shape[0], "tile_shape[0]", min_value=1)
    tile_n = _req_exact_int(tile_shape[1], "tile_shape[1]", min_value=1)
    tile_k = _req_exact_int(tile_shape[2], "tile_shape[2]", min_value=1)

    batch_r = _coerce_index_range(batch, "batch")
    seq_q_r = _coerce_index_range(seqlen_q, "seqlen_q")
    seq_k_r = seq_q_r if seqlen_k is None else _coerce_index_range(seqlen_k, "seqlen_k")
    ps_r = _coerce_optional_index_range(page_size, "page_size")
    ptc_r = _coerce_optional_index_range(page_table_cols, "page_table_cols")
    splits_r = _coerce_index_range(num_splits, "num_splits")
    exp_r = _coerce_optional_index_range(num_experts, "num_experts")
    vocab_r = _coerce_optional_index_range(vocab_size, "vocab_size")

    in_fmt = resolve_float_format(input_format, name="input_format")
    acc_fmt = resolve_float_format(accum_format, name="accum_format")
    out_fmt = (
        acc_fmt
        if output_format is None
        else resolve_float_format(output_format, name="output_format")
    )

    # 1. Inspect all ArchSpec blocks to derive inner_dim_k, attention scale, geometries & footprints
    max_inner_k = 1
    max_attn_head_dim: int | None = None
    block_geometries: list[tuple[str, KernelGeometrySpec]] = []
    footprint_certs: dict[str, TileFootprintCertificate] = {}

    compute_ops = frozenset(
        {
            "mha",
            "mla",
            "retrieval_memory",
            "linear",
            "mlp",
            "glu",
            "ssm",
            "ridge_skip",
            "exact_branch",
            "trmp",
        }
    )

    token_rows = batch_r.hi * seq_q_r.hi
    kv_rows = batch_r.hi * seq_k_r.hi
    witness_q_rows = (
        None if predicated_tail else _find_nonmultiple_row_witness(batch_r, seq_q_r, tile_m)
    )
    witness_k_rows = (
        None if predicated_tail else _find_nonmultiple_row_witness(batch_r, seq_k_r, tile_m)
    )
    out_elem_bytes = out_fmt.storage_bytes

    def _record_footprint(
        key: str,
        rows_hi: int,
        witness_rows: int | None,
        cols: int,
        eb: int,
    ) -> None:
        cert_hi = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(rows_hi, cols),
                elem_bytes=eb,
                base_ptr_offset_bytes=base_ptr_offset_bytes,
                vector_align_bytes=vector_align_bytes,
                tile_m=tile_m,
                tile_n=tile_n,
                is_write=True,
                predicated_tail=predicated_tail,
            )
        )
        if not predicated_tail and witness_rows is not None and witness_rows != rows_hi:
            cert_w = certify_tile_memory_footprint(
                TileMemorySpec(
                    buffer_shape=(witness_rows, cols),
                    elem_bytes=eb,
                    base_ptr_offset_bytes=base_ptr_offset_bytes,
                    vector_align_bytes=vector_align_bytes,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    is_write=True,
                    predicated_tail=predicated_tail,
                )
            )
            if cert_hi.all_safe and not cert_w.all_safe:
                footprint_certs[key] = cert_w
                return
            footprint_certs[key] = cert_hi
            if not cert_w.all_safe:
                hi_rids = {v.rule_id for v in cert_hi.violations}
                if any(v.rule_id not in hi_rids for v in cert_w.violations):
                    footprint_certs[f"{key}.range_m_tail"] = cert_w
            return
        footprint_certs[key] = cert_hi

    for blk in arch_spec.nodes:
        max_inner_k = max(max_inner_k, blk.in_dim, blk.out_dim)
        blk_experts = _extract_block_optional_int(blk, "num_experts")
        blk_vocab = _extract_block_optional_int(blk, "vocab_size")
        eff_experts = (
            exp_r
            if blk_experts is None
            else (
                IndexRange(blk_experts, blk_experts)
                if exp_r is None
                else IndexRange(min(exp_r.lo, blk_experts), max(exp_r.hi, blk_experts))
            )
        )
        eff_vocab = (
            vocab_r
            if blk_vocab is None
            else (
                IndexRange(blk_vocab, blk_vocab)
                if vocab_r is None
                else IndexRange(min(vocab_r.lo, blk_vocab), max(vocab_r.hi, blk_vocab))
            )
        )

        if blk.op_kind in ("mha", "mla", "retrieval_memory"):
            n_heads = int(blk.config["n_heads"])
            head_dim = blk.in_dim // n_heads
            max_attn_head_dim = (
                head_dim if max_attn_head_dim is None else max(max_attn_head_dim, head_dim)
            )
            eff_seq_k = seq_k_r
            if blk.op_kind == "retrieval_memory":
                mem_slots = int(blk.config["memory_slots"])
                max_inner_k = max(max_inner_k, int(blk.config["memory_dim"]))
                if seqlen_k is None:
                    eff_seq_k = IndexRange(mem_slots, mem_slots)
            elif blk.op_kind == "mla":
                d_c = int(blk.config["latent_dim_dc"])
                max_inner_k = max(max_inner_k, d_c, int(blk.config["kv_dim"]))
            else:
                max_inner_k = max(max_inner_k, int(blk.config["kv_dim"]))

            block_geometries.append(
                (
                    blk.node_id,
                    KernelGeometrySpec(
                        batch=batch_r,
                        heads=n_heads,
                        seqlen_q=seq_q_r,
                        seqlen_k=eff_seq_k,
                        head_dim=head_dim,
                        hidden_dim=blk.out_dim,
                        vocab_size=eff_vocab,
                        num_experts=eff_experts,
                        page_size=ps_r,
                        page_table_cols=ptc_r,
                        num_splits=splits_r,
                        block_m=tile_m,
                        block_n=tile_n,
                        block_k=tile_k,
                        index_bits=index_bits,
                        signed_index=signed_index,
                        uses_varlen_div=uses_varlen_div,
                        allows_zero_context=allows_zero_context,
                    ),
                )
            )
        elif blk.op_kind in compute_ops:
            h_dim = int(
                blk.config.get(
                    "hidden_dim",
                    blk.config.get("state_dim", blk.out_dim),
                )
            )
            max_inner_k = max(max_inner_k, h_dim)
            block_geometries.append(
                (
                    blk.node_id,
                    KernelGeometrySpec(
                        batch=batch_r,
                        heads=1,
                        seqlen_q=seq_q_r,
                        seqlen_k=seq_k_r,
                        head_dim=blk.in_dim,
                        hidden_dim=h_dim,
                        vocab_size=eff_vocab,
                        num_experts=eff_experts,
                        page_size=ps_r,
                        page_table_cols=ptc_r,
                        num_splits=splits_r,
                        block_m=tile_m,
                        block_n=tile_n,
                        block_k=tile_k,
                        index_bits=index_bits,
                        signed_index=signed_index,
                        uses_varlen_div=uses_varlen_div,
                        allows_zero_context=allows_zero_context,
                    ),
                )
            )

        if blk.op_kind in compute_ops:
            _record_footprint(blk.node_id, token_rows, witness_q_rows, blk.out_dim, out_elem_bytes)
            if blk.op_kind == "mla":
                d_c = int(blk.config["latent_dim_dc"])
                _record_footprint(
                    f"{blk.node_id}.kv_latent",
                    kv_rows,
                    witness_k_rows,
                    d_c,
                    in_fmt.storage_bytes,
                )
            elif blk.op_kind in ("mlp", "glu"):
                h_dim = int(blk.config["hidden_dim"])
                _record_footprint(
                    f"{blk.node_id}.hidden",
                    token_rows,
                    witness_q_rows,
                    h_dim,
                    out_elem_bytes,
                )

    if not block_geometries:
        fallback_dim = max(m.input_dim for m in arch_spec.modalities)
        max_inner_k = max(max_inner_k, fallback_dim)
        block_geometries.append(
            (
                arch_spec.output_node,
                KernelGeometrySpec(
                    batch=batch_r,
                    heads=1,
                    seqlen_q=seq_q_r,
                    seqlen_k=seq_k_r,
                    head_dim=fallback_dim,
                    hidden_dim=fallback_dim,
                    vocab_size=vocab_r,
                    num_experts=exp_r,
                    page_size=ps_r,
                    page_table_cols=ptc_r,
                    num_splits=splits_r,
                    block_m=tile_m,
                    block_n=tile_n,
                    block_k=tile_k,
                    index_bits=index_bits,
                    signed_index=signed_index,
                    uses_varlen_div=uses_varlen_div,
                    allows_zero_context=allows_zero_context,
                ),
            )
        )
        _record_footprint(
            arch_spec.output_node, token_rows, witness_q_rows, fallback_dim, out_elem_bytes
        )

    # 2. Run Engine 1: Kernel Numerics Certification
    eff_softmax_scale: float | Fraction | None = softmax_scale
    if eff_softmax_scale is None and max_attn_head_dim is not None:
        eff_softmax_scale = 1.0 / math.sqrt(max_attn_head_dim)

    numerics_cert = certify_kernel_numerics(
        input_format=in_fmt,
        accum_format=acc_fmt,
        output_format=out_fmt,
        inner_dim_k=max_inner_k,
        tile_k=tile_k,
        operand_max_abs=operand_max_abs,
        scale_format=scale_format,
        scale_code_range=scale_code_range,
        softmax_scale=eff_softmax_scale,
        allow_all_masked_first_tile=allow_all_masked_first_tile,
        uses_fast_exp2_log2e=uses_fast_exp2_log2e,
    )

    # 3. Run Engine 2: Index Arithmetic Certification across all derived block geometries
    merged_idx_violations: list[IndexViolation] = []
    seen_idx_keys: set[tuple[str, str, int, int]] = set()
    total_checked_rules = 0
    rec_index_bits = int(index_bits)
    idx_min = -(1 << (index_bits - 1)) if signed_index else 0
    idx_max = (1 << (index_bits - 1)) - 1 if signed_index else (1 << index_bits) - 1

    for blk_id, geom in block_geometries:
        sub_cert = certify_index_arithmetic(geom)
        total_checked_rules += sub_cert.checked_rules_count
        rec_index_bits = max(rec_index_bits, sub_cert.recommended_index_bits)
        for iv in sub_cert.violations:
            dedup_key = (iv.rule_id, iv.expression, iv.computed_max, iv.limit)
            if dedup_key not in seen_idx_keys:
                seen_idx_keys.add(dedup_key)
                merged_idx_violations.append(
                    IndexViolation(
                        rule_id=iv.rule_id,
                        severity=iv.severity,
                        expression=f"[{blk_id}] {iv.expression}",
                        computed_max=iv.computed_max,
                        limit=iv.limit,
                        counterexample=dict(iv.counterexample),
                        repair_hint=iv.repair_hint,
                    )
                )

    index_cert = IndexArithmeticCertificate(
        index_bits=index_bits,
        signed_index=signed_index,
        index_min=idx_min,
        index_max=idx_max,
        all_safe=len(merged_idx_violations) == 0,
        violations=tuple(merged_idx_violations),
        checked_rules_count=total_checked_rules,
        recommended_index_bits=rec_index_bits,
    )

    # 4. Run Engine 4: Pipeline DRF/DLF Certification
    if pipeline_actions is None:
        tile_bytes = tile_n * tile_k * in_fmt.storage_bytes
        out_tile_bytes = tile_m * tile_n * out_elem_bytes
        actions_to_verify: Sequence[TileAction] = _synthesize_canonical_pipeline(
            target_prof,
            tile_bytes=tile_bytes,
            out_tile_bytes=out_tile_bytes,
        )
    else:
        actions_to_verify = pipeline_actions

    pipeline_cert = verify_pipeline_drf_dlf(actions_to_verify)

    # 5. Aggregate violations, counterexamples, and repair actions
    counterexamples: list[dict[str, Any]] = []
    repairs: list[str] = []
    seen_repairs: set[str] = set()
    total_v = 0
    crit_v = 0

    def _record_repair(hint: str) -> None:
        if hint not in seen_repairs:
            seen_repairs.add(hint)
            repairs.append(hint)

    for nv in numerics_cert.violations:
        total_v += 1
        if nv.severity == "critical":
            crit_v += 1
        counterexamples.append(
            {
                "engine": "numerics",
                "rule_id": nv.rule_id,
                "severity": nv.severity,
                "witness": _thaw_witness(nv.witness),
            }
        )
        _record_repair(nv.repair_hint)

    for iv in index_cert.violations:
        total_v += 1
        if iv.severity == "critical":
            crit_v += 1
        counterexamples.append(
            {
                "engine": "index_arithmetic",
                "rule_id": iv.rule_id,
                "severity": iv.severity,
                "expression": iv.expression,
                "computed_max": _json_safe_int(iv.computed_max),
                "limit": _json_safe_int(iv.limit),
                "counterexample": {k: _json_safe_int(v) for k, v in iv.counterexample.items()},
            }
        )
        _record_repair(iv.repair_hint)

    for blk_key, fp_cert in footprint_certs.items():
        for fv in fp_cert.violations:
            total_v += 1
            if fv.severity == "critical":
                crit_v += 1
            counterexamples.append(
                {
                    "engine": "tile_footprint",
                    "block_id": blk_key,
                    "rule_id": fv.rule_id,
                    "severity": fv.severity,
                    "witness": _thaw_witness(fv.witness),
                }
            )
            _record_repair(fv.repair_hint)

    for cv in pipeline_cert.violations:
        total_v += 1
        if cv.severity == "critical":
            crit_v += 1
        counterexamples.append(
            {
                "engine": "pipeline_concurrency",
                "rule_id": cv.rule_id,
                "severity": cv.severity,
                "category": cv.category,
                "witness": _thaw_witness(cv.witness),
            }
        )
        _record_repair(cv.repair_hint)

    ready = (
        numerics_cert.all_safe
        and index_cert.all_safe
        and all(c.all_safe for c in footprint_certs.values())
        and pipeline_cert.all_safe
    )

    return ArchKernelReadinessReport(
        arch_name=arch_spec.name,
        arch_digest=arch_spec.digest,
        target_name=target_name,
        ready_for_deployment=ready,
        numerics_cert=numerics_cert,
        index_cert=index_cert,
        footprint_certs=footprint_certs,
        pipeline_cert=pipeline_cert,
        total_violations=total_v,
        critical_violations=crit_v,
        counterexamples=tuple(counterexamples),
        repair_actions=tuple(repairs),
    )
