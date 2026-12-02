"""Hardware target profiles and weight-vs-activation VRAM attribution (TGT.1).

Off-POSIX safe: pure Python standard library at import time (zero eager imports of
``torch``, ``arah.store``, or ``fcntl``). PyTorch is imported lazily inside
:func:`profile_model_on_target`.
"""

from __future__ import annotations

import math
import numbers
import re
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import TargetError

if TYPE_CHECKING:
    from torch import nn

__all__ = [
    "TARGET_PRESETS",
    "BottleneckKind",
    "ModelProfileReport",
    "ModuleProfile",
    "PreflightBudgetReport",
    "TargetProfile",
    "get_target_preset",
    "preflight_budget",
    "profile_model_on_target",
]

BottleneckKind = Literal["compute_bound", "memory_bound", "pcie_bound"]

_INVALID = "tgt.invalid"
_OVERFLOW = "tgt.overflow"
_UNKNOWN_PRESET = "tgt.unknown_preset"

_BOTTLENECK_VALUES = frozenset({"compute_bound", "memory_bound", "pcie_bound"})

_DTYPE_PEAK_FIELD: dict[str, str] = {
    "fp32": "peak_flops_fp32",
    "float32": "peak_flops_fp32",
    "fp64": "peak_flops_fp32",
    "float64": "peak_flops_fp32",
    "bf16": "peak_flops_bf16",
    "bfloat16": "peak_flops_bf16",
    "fp16": "peak_flops_bf16",
    "float16": "peak_flops_bf16",
    "int8": "peak_flops_int8",
    "uint8": "peak_flops_int8",
    "fp8": "peak_flops_int8",
    "float8_e4m3fn": "peak_flops_int8",
    "float8_e5m2": "peak_flops_int8",
    "int4": "peak_flops_int8",
}

_TARGET_PROFILE_KEYS = frozenset(
    {
        "name",
        "peak_flops_fp32",
        "peak_flops_bf16",
        "peak_flops_int8",
        "memory_bandwidth_bytes_s",
        "pcie_bandwidth_bytes_s",
        "vram_bytes",
        "host_ram_bytes",
        "native_dtypes",
    }
)

_MODULE_PROFILE_KEYS = frozenset(
    {
        "module_name",
        "param_bytes",
        "activation_bytes",
        "flops",
        "latency_ms",
        "arithmetic_intensity",
        "bottleneck",
    }
)

_MODEL_REPORT_REQUIRED_KEYS = frozenset(
    {
        "target_name",
        "dtype",
        "modules",
        "weight_bytes",
        "activation_bytes",
        "peak_activation_bytes",
        "total_vram_bytes",
        "weight_vram_fraction",
        "activation_vram_fraction",
        "total_flops",
        "measured_wall_ms",
        "roofline_floor_ms",
        "fits_in_vram",
        "fits_in_ram",
        "streaming_recommended",
        "streaming_recommendation",
        "bottleneck",
    }
)

_MODEL_REPORT_OPTIONAL_KEYS = frozenset(
    {
        "measured_device",
        "device_matches_target",
        "device_mismatch_warning",
        "measured_peak_vram_bytes",
        "measured_reserved_vram_bytes",
        "usable_device_vram_bytes",
    }
)

_MODEL_REPORT_KEYS = _MODEL_REPORT_REQUIRED_KEYS | _MODEL_REPORT_OPTIONAL_KEYS

_PREFLIGHT_REPORT_KEYS = frozenset(
    {
        "total_steps",
        "warmup_steps",
        "probe_steps",
        "time_budget_s",
        "vram_budget_bytes",
        "step_times_s",
        "median_step_s",
        "p95_step_s",
        "projected_total_s",
        "projected_p95_total_s",
        "measured_peak_vram_bytes",
        "measured_reserved_vram_bytes",
        "usable_device_vram_bytes",
        "rss_delta_bytes",
        "fits_time_budget",
        "fits_vram_budget",
        "fits_budget",
        "recommended_max_steps",
        "oom_detected",
        "oom_message",
        "warnings",
    }
)

_GPU_FAMILY_PREFIXES = frozenset({"rtx", "gtx", "rx", "arc", "quadro", "titan", "tesla"})
_GPU_VARIANT_QUALIFIERS = frozenset(
    {"ti", "super", "s", "x", "xt", "xtx", "ada", "pro", "ultra", "max", "laptop", "sff"}
)
_GPU_VARIANT_SUFFIX_PAT = r"(?:ti|super|xtx|xt|ada|pro|ultra|max|laptop|sff|s|x|g|m|e)*"
_GPU_MODEL_NUM_RE = re.compile(rf"^\d{{3,4}}{_GPU_VARIANT_SUFFIX_PAT}$")
_GPU_FUSED_SKU_RE = re.compile(
    rf"^(?:(?:rtx|gtx|rx)\d{{3,4}}{_GPU_VARIANT_SUFFIX_PAT}|"
    rf"(?:mi|gh|gb)\d{{2,4}}{_GPU_VARIANT_SUFFIX_PAT}|"
    rf"(?:a|h|b|l|v|p)\d{{2,4}}{_GPU_VARIANT_SUFFIX_PAT}|"
    rf"[tlp]4{_GPU_VARIANT_SUFFIX_PAT})$"
)


# --------------------------------------------------------------------------- Validation helpers


def _req_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise TargetError(
            f"{name} must be a non-empty str, got {value!r}",
            code=_INVALID,
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise TargetError(
            f"{name} must be valid UTF-8 (no lone surrogates), got {value!r}",
            code=_INVALID,
        ) from None
    return value


def _req_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TargetError(
            f"{name} must be a finite real number (not bool), got {value!r}",
            code=_INVALID,
        )
    try:
        x = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        code = _OVERFLOW if isinstance(exc, OverflowError) else _INVALID
        raise TargetError(
            f"{name} cannot be represented as float64: {value!r}", code=code
        ) from None
    if not math.isfinite(x):
        raise TargetError(f"{name} must be finite, got {value!r}", code=_INVALID)
    return x + 0.0


def _req_pos_float(value: object, name: str) -> float:
    x = _req_finite_float(value, name)
    if x <= 0.0:
        raise TargetError(f"{name} must be strictly > 0, got {value!r}", code=_INVALID)
    return x


def _req_nonneg_float(value: object, name: str) -> float:
    x = _req_finite_float(value, name)
    if x < 0.0:
        raise TargetError(f"{name} must be >= 0, got {value!r}", code=_INVALID)
    return x


def _req_int(value: object, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TargetError(
            f"{name} must be an int (not bool), got {value!r}",
            code=_INVALID,
        )
    if value < min_value:
        raise TargetError(f"{name} must be >= {min_value}, got {value!r}", code=_INVALID)
    try:
        f = float(value)
    except OverflowError:
        raise TargetError(f"{name} overflows float64, got {value!r}", code=_OVERFLOW) from None
    if not math.isfinite(f):
        raise TargetError(f"{name} overflows float64, got {value!r}", code=_OVERFLOW)
    return value


def _req_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TargetError(f"{name} must be a bool, got {value!r}", code=_INVALID)
    return value


def _req_bottleneck(value: object, name: str) -> BottleneckKind:
    if type(value) is not str or value not in _BOTTLENECK_VALUES:
        raise TargetError(
            f"{name} must be one of {sorted(_BOTTLENECK_VALUES)}, got {value!r}",
            code=_INVALID,
        )
    return value  # type: ignore[return-value]


# --------------------------------------------------------------------------- TargetProfile


@dataclass(frozen=True)
class TargetProfile:
    """Hardware target capability specification with strict canonical JSON serialization."""

    name: str
    peak_flops_fp32: float
    peak_flops_bf16: float
    peak_flops_int8: float
    memory_bandwidth_bytes_s: float
    pcie_bandwidth_bytes_s: float
    vram_bytes: int
    host_ram_bytes: int
    native_dtypes: tuple[str, ...]

    def __post_init__(self) -> None:
        name = _req_nonempty_str(self.name, "TargetProfile.name")
        fp32 = _req_pos_float(self.peak_flops_fp32, "TargetProfile.peak_flops_fp32")
        bf16 = _req_pos_float(self.peak_flops_bf16, "TargetProfile.peak_flops_bf16")
        int8 = _req_pos_float(self.peak_flops_int8, "TargetProfile.peak_flops_int8")
        mem_bw = _req_pos_float(
            self.memory_bandwidth_bytes_s, "TargetProfile.memory_bandwidth_bytes_s"
        )
        pcie_bw = _req_pos_float(
            self.pcie_bandwidth_bytes_s, "TargetProfile.pcie_bandwidth_bytes_s"
        )
        vram = _req_int(self.vram_bytes, "TargetProfile.vram_bytes", min_value=0)
        ram = _req_int(self.host_ram_bytes, "TargetProfile.host_ram_bytes", min_value=1)

        if isinstance(self.native_dtypes, str | bytes) or not isinstance(
            self.native_dtypes, Sequence
        ):
            raise TargetError(
                "TargetProfile.native_dtypes must be a non-empty sequence of dtype names",
                code=_INVALID,
            )
        if len(self.native_dtypes) == 0:
            raise TargetError(
                "TargetProfile.native_dtypes must not be empty",
                code=_INVALID,
            )
        dtypes = tuple(
            _req_nonempty_str(dt, f"TargetProfile.native_dtypes[{i}]")
            for i, dt in enumerate(self.native_dtypes)
        )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "peak_flops_fp32", fp32)
        object.__setattr__(self, "peak_flops_bf16", bf16)
        object.__setattr__(self, "peak_flops_int8", int8)
        object.__setattr__(self, "memory_bandwidth_bytes_s", mem_bw)
        object.__setattr__(self, "pcie_bandwidth_bytes_s", pcie_bw)
        object.__setattr__(self, "vram_bytes", vram)
        object.__setattr__(self, "host_ram_bytes", ram)
        object.__setattr__(self, "native_dtypes", dtypes)

    def peak_flops_for(self, dtype: str) -> float:
        """Return peak throughput (FLOP/s or OP/s) for a canonical dtype name."""
        dt = _req_nonempty_str(dtype, "dtype").lower()
        field_name = _DTYPE_PEAK_FIELD.get(dt)
        if field_name is None:
            raise TargetError(
                f"unsupported dtype {dtype!r}; supported: {sorted(_DTYPE_PEAK_FIELD)}",
                code=_INVALID,
            )
        return float(getattr(self, field_name))

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "peak_flops_fp32": self.peak_flops_fp32,
            "peak_flops_bf16": self.peak_flops_bf16,
            "peak_flops_int8": self.peak_flops_int8,
            "memory_bandwidth_bytes_s": self.memory_bandwidth_bytes_s,
            "pcie_bandwidth_bytes_s": self.pcie_bandwidth_bytes_s,
            "vram_bytes": self.vram_bytes,
            "host_ram_bytes": self.host_ram_bytes,
            "native_dtypes": list(self.native_dtypes),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TargetProfile:
        if not isinstance(data, Mapping) or set(data) != _TARGET_PROFILE_KEYS:
            raise TargetError(
                f"TargetProfile JSON must have exact keys {sorted(_TARGET_PROFILE_KEYS)}",
                code=_INVALID,
            )
        raw_dtypes = data["native_dtypes"]
        if not isinstance(raw_dtypes, list):
            raise TargetError("TargetProfile.native_dtypes must be a list", code=_INVALID)
        return cls(
            name=data["name"],
            peak_flops_fp32=data["peak_flops_fp32"],
            peak_flops_bf16=data["peak_flops_bf16"],
            peak_flops_int8=data["peak_flops_int8"],
            memory_bandwidth_bytes_s=data["memory_bandwidth_bytes_s"],
            pcie_bandwidth_bytes_s=data["pcie_bandwidth_bytes_s"],
            vram_bytes=data["vram_bytes"],
            host_ram_bytes=data["host_ram_bytes"],
            native_dtypes=tuple(raw_dtypes),
        )

    def canonical_json(self) -> str:
        """Return canonical JSON representation of this target profile."""
        return canonical_dumps(self.to_json())

    def canonical_digest(self) -> str:
        """Return SHA-256 hex digest of the canonical JSON of this target profile."""
        return canonical_digest(self.to_json())


_GIB = 1024**3

_BUILTIN_PRESETS: dict[str, TargetProfile] = {
    "rtx_5060_8gb_16gb_ram": TargetProfile(
        name="rtx_5060_8gb_16gb_ram",
        peak_flops_fp32=19.2e12,
        peak_flops_bf16=76.8e12,
        peak_flops_int8=153.6e12,
        memory_bandwidth_bytes_s=448.0e9,
        pcie_bandwidth_bytes_s=31.5e9,
        vram_bytes=8 * _GIB,
        host_ram_bytes=16 * _GIB,
        native_dtypes=("fp32", "fp16", "bf16", "int8"),
    ),
    "rtx_3090_24gb": TargetProfile(
        name="rtx_3090_24gb",
        peak_flops_fp32=35.58e12,
        peak_flops_bf16=71.0e12,
        peak_flops_int8=142.0e12,
        memory_bandwidth_bytes_s=936.2e9,
        pcie_bandwidth_bytes_s=31.5e9,
        vram_bytes=24 * _GIB,
        host_ram_bytes=64 * _GIB,
        native_dtypes=("fp32", "fp16", "bf16", "int8"),
    ),
    "edge_cpu_4gb": TargetProfile(
        name="edge_cpu_4gb",
        peak_flops_fp32=128.0e9,
        peak_flops_bf16=256.0e9,
        peak_flops_int8=512.0e9,
        memory_bandwidth_bytes_s=25.6e9,
        pcie_bandwidth_bytes_s=8.0e9,
        vram_bytes=4 * _GIB,
        host_ram_bytes=4 * _GIB,
        native_dtypes=("fp32", "int8"),
    ),
    "datacenter_h100_80gb": TargetProfile(
        name="datacenter_h100_80gb",
        peak_flops_fp32=67.0e12,
        peak_flops_bf16=989.0e12,
        peak_flops_int8=1979.0e12,
        memory_bandwidth_bytes_s=3350.0e9,
        pcie_bandwidth_bytes_s=63.0e9,
        vram_bytes=80 * _GIB,
        host_ram_bytes=512 * _GIB,
        native_dtypes=("fp32", "fp16", "bf16", "fp8", "int8"),
    ),
}

TARGET_PRESETS: Mapping[str, TargetProfile] = MappingProxyType(_BUILTIN_PRESETS)


def get_target_preset(name: str) -> TargetProfile:
    """Return a built-in :class:`TargetProfile` preset by canonical name."""
    key = _req_nonempty_str(name, "preset name")
    preset = TARGET_PRESETS.get(key)
    if preset is None:
        raise TargetError(
            f"unknown target preset {key!r}; available presets: {sorted(TARGET_PRESETS)}",
            code=_UNKNOWN_PRESET,
        )
    return preset


# --------------------------------------------------------------------------- ModuleProfile & Report


@dataclass(frozen=True)
class ModuleProfile:
    """Per-module parameter, activation, FLOP, latency, and roofline bottleneck attribution."""

    module_name: str
    param_bytes: int
    activation_bytes: int
    flops: int
    latency_ms: float
    arithmetic_intensity: float
    bottleneck: BottleneckKind

    def __post_init__(self) -> None:
        mname = _req_nonempty_str(self.module_name, "ModuleProfile.module_name")
        pbytes = _req_int(self.param_bytes, "ModuleProfile.param_bytes", min_value=0)
        abytes = _req_int(self.activation_bytes, "ModuleProfile.activation_bytes", min_value=0)
        flops = _req_int(self.flops, "ModuleProfile.flops", min_value=0)
        lat = _req_nonneg_float(self.latency_ms, "ModuleProfile.latency_ms")
        ai = _req_nonneg_float(self.arithmetic_intensity, "ModuleProfile.arithmetic_intensity")
        bn = _req_bottleneck(self.bottleneck, "ModuleProfile.bottleneck")

        object.__setattr__(self, "module_name", mname)
        object.__setattr__(self, "param_bytes", pbytes)
        object.__setattr__(self, "activation_bytes", abytes)
        object.__setattr__(self, "flops", flops)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "arithmetic_intensity", ai)
        object.__setattr__(self, "bottleneck", bn)

    def to_json(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "param_bytes": self.param_bytes,
            "activation_bytes": self.activation_bytes,
            "flops": self.flops,
            "latency_ms": self.latency_ms,
            "arithmetic_intensity": self.arithmetic_intensity,
            "bottleneck": self.bottleneck,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModuleProfile:
        if not isinstance(data, Mapping) or set(data) != _MODULE_PROFILE_KEYS:
            raise TargetError(
                f"ModuleProfile JSON must have exact keys {sorted(_MODULE_PROFILE_KEYS)}",
                code=_INVALID,
            )
        return cls(
            module_name=data["module_name"],
            param_bytes=data["param_bytes"],
            activation_bytes=data["activation_bytes"],
            flops=data["flops"],
            latency_ms=data["latency_ms"],
            arithmetic_intensity=data["arithmetic_intensity"],
            bottleneck=data["bottleneck"],
        )


@dataclass(frozen=True)
class ModelProfileReport:
    """Whole-model hardware attribution report: weights vs activations, FLOPs, and VRAM fit."""

    target_name: str
    dtype: str
    modules: tuple[ModuleProfile, ...]
    weight_bytes: int
    activation_bytes: int
    peak_activation_bytes: int
    total_vram_bytes: int
    weight_vram_fraction: float
    activation_vram_fraction: float
    total_flops: int
    measured_wall_ms: float | None
    roofline_floor_ms: float
    fits_in_vram: bool
    fits_in_ram: bool
    streaming_recommended: bool
    streaming_recommendation: str | None
    bottleneck: BottleneckKind
    measured_device: str = "unknown"
    device_matches_target: bool = True
    device_mismatch_warning: str | None = None
    measured_peak_vram_bytes: int | None = None
    measured_reserved_vram_bytes: int | None = None
    usable_device_vram_bytes: int | None = None

    def __post_init__(self) -> None:
        tname = _req_nonempty_str(self.target_name, "ModelProfileReport.target_name")
        dt = _req_nonempty_str(self.dtype, "ModelProfileReport.dtype")
        if not isinstance(self.modules, tuple) or any(
            not isinstance(m, ModuleProfile) for m in self.modules
        ):
            raise TargetError(
                "ModelProfileReport.modules must be a tuple of ModuleProfile",
                code=_INVALID,
            )
        w_bytes = _req_int(self.weight_bytes, "ModelProfileReport.weight_bytes", min_value=0)
        a_bytes = _req_int(
            self.activation_bytes, "ModelProfileReport.activation_bytes", min_value=0
        )
        peak_a = _req_int(
            self.peak_activation_bytes, "ModelProfileReport.peak_activation_bytes", min_value=0
        )
        tot_vram = _req_int(
            self.total_vram_bytes, "ModelProfileReport.total_vram_bytes", min_value=0
        )
        w_frac = _req_nonneg_float(
            self.weight_vram_fraction, "ModelProfileReport.weight_vram_fraction"
        )
        a_frac = _req_nonneg_float(
            self.activation_vram_fraction, "ModelProfileReport.activation_vram_fraction"
        )
        tot_flops = _req_int(self.total_flops, "ModelProfileReport.total_flops", min_value=0)
        wall_ms = (
            None
            if self.measured_wall_ms is None
            else _req_nonneg_float(self.measured_wall_ms, "ModelProfileReport.measured_wall_ms")
        )
        floor_ms = _req_nonneg_float(self.roofline_floor_ms, "ModelProfileReport.roofline_floor_ms")
        fits_vram = _req_bool(self.fits_in_vram, "ModelProfileReport.fits_in_vram")
        fits_ram = _req_bool(self.fits_in_ram, "ModelProfileReport.fits_in_ram")
        stream_rec_flag = _req_bool(
            self.streaming_recommended, "ModelProfileReport.streaming_recommended"
        )
        stream_rec_msg = (
            None
            if self.streaming_recommendation is None
            else _req_nonempty_str(
                self.streaming_recommendation, "ModelProfileReport.streaming_recommendation"
            )
        )
        bn = _req_bottleneck(self.bottleneck, "ModelProfileReport.bottleneck")
        meas_dev = _req_nonempty_str(self.measured_device, "ModelProfileReport.measured_device")
        dev_match = _req_bool(
            self.device_matches_target, "ModelProfileReport.device_matches_target"
        )
        dev_warn = (
            None
            if self.device_mismatch_warning is None
            else _req_nonempty_str(
                self.device_mismatch_warning, "ModelProfileReport.device_mismatch_warning"
            )
        )
        peak_vram = (
            None
            if self.measured_peak_vram_bytes is None
            else _req_int(
                self.measured_peak_vram_bytes,
                "ModelProfileReport.measured_peak_vram_bytes",
                min_value=0,
            )
        )
        res_vram = (
            None
            if self.measured_reserved_vram_bytes is None
            else _req_int(
                self.measured_reserved_vram_bytes,
                "ModelProfileReport.measured_reserved_vram_bytes",
                min_value=0,
            )
        )
        usable_vram = (
            None
            if self.usable_device_vram_bytes is None
            else _req_int(
                self.usable_device_vram_bytes,
                "ModelProfileReport.usable_device_vram_bytes",
                min_value=0,
            )
        )

        object.__setattr__(self, "target_name", tname)
        object.__setattr__(self, "dtype", dt)
        object.__setattr__(self, "weight_bytes", w_bytes)
        object.__setattr__(self, "activation_bytes", a_bytes)
        object.__setattr__(self, "peak_activation_bytes", peak_a)
        object.__setattr__(self, "total_vram_bytes", tot_vram)
        object.__setattr__(self, "weight_vram_fraction", w_frac)
        object.__setattr__(self, "activation_vram_fraction", a_frac)
        object.__setattr__(self, "total_flops", tot_flops)
        object.__setattr__(self, "measured_wall_ms", wall_ms)
        object.__setattr__(self, "roofline_floor_ms", floor_ms)
        object.__setattr__(self, "fits_in_vram", fits_vram)
        object.__setattr__(self, "fits_in_ram", fits_ram)
        object.__setattr__(self, "streaming_recommended", stream_rec_flag)
        object.__setattr__(self, "streaming_recommendation", stream_rec_msg)
        object.__setattr__(self, "bottleneck", bn)
        object.__setattr__(self, "measured_device", meas_dev)
        object.__setattr__(self, "device_matches_target", dev_match)
        object.__setattr__(self, "device_mismatch_warning", dev_warn)
        object.__setattr__(self, "measured_peak_vram_bytes", peak_vram)
        object.__setattr__(self, "measured_reserved_vram_bytes", res_vram)
        object.__setattr__(self, "usable_device_vram_bytes", usable_vram)

    def to_json(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "dtype": self.dtype,
            "modules": [m.to_json() for m in self.modules],
            "weight_bytes": self.weight_bytes,
            "activation_bytes": self.activation_bytes,
            "peak_activation_bytes": self.peak_activation_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "weight_vram_fraction": self.weight_vram_fraction,
            "activation_vram_fraction": self.activation_vram_fraction,
            "total_flops": self.total_flops,
            "measured_wall_ms": self.measured_wall_ms,
            "roofline_floor_ms": self.roofline_floor_ms,
            "fits_in_vram": self.fits_in_vram,
            "fits_in_ram": self.fits_in_ram,
            "streaming_recommended": self.streaming_recommended,
            "streaming_recommendation": self.streaming_recommendation,
            "bottleneck": self.bottleneck,
            "measured_device": self.measured_device,
            "device_matches_target": self.device_matches_target,
            "device_mismatch_warning": self.device_mismatch_warning,
            "measured_peak_vram_bytes": self.measured_peak_vram_bytes,
            "measured_reserved_vram_bytes": self.measured_reserved_vram_bytes,
            "usable_device_vram_bytes": self.usable_device_vram_bytes,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModelProfileReport:
        if not isinstance(data, Mapping):
            raise TargetError(
                f"ModelProfileReport JSON must be a mapping with keys {sorted(_MODEL_REPORT_KEYS)}",
                code=_INVALID,
            )
        keys = set(data)
        if not (_MODEL_REPORT_REQUIRED_KEYS <= keys <= _MODEL_REPORT_KEYS):
            raise TargetError(
                f"ModelProfileReport JSON must have keys in {sorted(_MODEL_REPORT_KEYS)}",
                code=_INVALID,
            )
        raw_mods = data["modules"]
        if not isinstance(raw_mods, list):
            raise TargetError("ModelProfileReport.modules must be a list", code=_INVALID)
        return cls(
            target_name=data["target_name"],
            dtype=data["dtype"],
            modules=tuple(ModuleProfile.from_json(m) for m in raw_mods),
            weight_bytes=data["weight_bytes"],
            activation_bytes=data["activation_bytes"],
            peak_activation_bytes=data["peak_activation_bytes"],
            total_vram_bytes=data["total_vram_bytes"],
            weight_vram_fraction=data["weight_vram_fraction"],
            activation_vram_fraction=data["activation_vram_fraction"],
            total_flops=data["total_flops"],
            measured_wall_ms=data["measured_wall_ms"],
            roofline_floor_ms=data["roofline_floor_ms"],
            fits_in_vram=data["fits_in_vram"],
            fits_in_ram=data["fits_in_ram"],
            streaming_recommended=data["streaming_recommended"],
            streaming_recommendation=data["streaming_recommendation"],
            bottleneck=data["bottleneck"],
            measured_device=data.get("measured_device", "unknown"),
            device_matches_target=data.get("device_matches_target", True),
            device_mismatch_warning=data.get("device_mismatch_warning", None),
            measured_peak_vram_bytes=data.get("measured_peak_vram_bytes", None),
            measured_reserved_vram_bytes=data.get("measured_reserved_vram_bytes", None),
            usable_device_vram_bytes=data.get("usable_device_vram_bytes", None),
        )

    def canonical_digest(self) -> str:
        """Return SHA-256 hex digest of the canonical JSON of this report."""
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class PreflightBudgetReport:
    """Empirical micro-step preflight wall-time, VRAM, and RSS budget forecast."""

    total_steps: int
    warmup_steps: int
    probe_steps: int
    time_budget_s: float
    vram_budget_bytes: int | None
    step_times_s: tuple[float, ...]
    median_step_s: float
    p95_step_s: float
    projected_total_s: float
    projected_p95_total_s: float
    measured_peak_vram_bytes: int | None
    measured_reserved_vram_bytes: int | None
    usable_device_vram_bytes: int | None
    rss_delta_bytes: int | None
    fits_time_budget: bool
    fits_vram_budget: bool
    fits_budget: bool
    recommended_max_steps: int
    oom_detected: bool
    oom_message: str | None
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        t_steps = _req_int(self.total_steps, "PreflightBudgetReport.total_steps", min_value=1)
        w_steps = _req_int(self.warmup_steps, "PreflightBudgetReport.warmup_steps", min_value=0)
        p_steps = _req_int(self.probe_steps, "PreflightBudgetReport.probe_steps", min_value=1)
        t_bud = _req_pos_float(self.time_budget_s, "PreflightBudgetReport.time_budget_s")
        v_bud = (
            None
            if self.vram_budget_bytes is None
            else _req_int(
                self.vram_budget_bytes, "PreflightBudgetReport.vram_budget_bytes", min_value=1
            )
        )
        if not isinstance(self.step_times_s, tuple):
            raise TargetError(
                "PreflightBudgetReport.step_times_s must be a tuple of floats",
                code=_INVALID,
            )
        times = tuple(
            _req_nonneg_float(dt, f"PreflightBudgetReport.step_times_s[{i}]")
            for i, dt in enumerate(self.step_times_s)
        )
        med = _req_nonneg_float(self.median_step_s, "PreflightBudgetReport.median_step_s")
        p95 = _req_nonneg_float(self.p95_step_s, "PreflightBudgetReport.p95_step_s")
        proj = _req_nonneg_float(self.projected_total_s, "PreflightBudgetReport.projected_total_s")
        proj_p95 = _req_nonneg_float(
            self.projected_p95_total_s, "PreflightBudgetReport.projected_p95_total_s"
        )
        peak_v = (
            None
            if self.measured_peak_vram_bytes is None
            else _req_int(
                self.measured_peak_vram_bytes,
                "PreflightBudgetReport.measured_peak_vram_bytes",
                min_value=0,
            )
        )
        res_v = (
            None
            if self.measured_reserved_vram_bytes is None
            else _req_int(
                self.measured_reserved_vram_bytes,
                "PreflightBudgetReport.measured_reserved_vram_bytes",
                min_value=0,
            )
        )
        usable_v = (
            None
            if self.usable_device_vram_bytes is None
            else _req_int(
                self.usable_device_vram_bytes,
                "PreflightBudgetReport.usable_device_vram_bytes",
                min_value=0,
            )
        )
        rss_d = (
            None
            if self.rss_delta_bytes is None
            else _req_int(
                self.rss_delta_bytes, "PreflightBudgetReport.rss_delta_bytes", min_value=0
            )
        )
        f_time = _req_bool(self.fits_time_budget, "PreflightBudgetReport.fits_time_budget")
        f_vram = _req_bool(self.fits_vram_budget, "PreflightBudgetReport.fits_vram_budget")
        f_all = _req_bool(self.fits_budget, "PreflightBudgetReport.fits_budget")
        rec_max = _req_int(
            self.recommended_max_steps, "PreflightBudgetReport.recommended_max_steps", min_value=0
        )
        oom = _req_bool(self.oom_detected, "PreflightBudgetReport.oom_detected")
        oom_msg = (
            None
            if self.oom_message is None
            else _req_nonempty_str(self.oom_message, "PreflightBudgetReport.oom_message")
        )
        if not isinstance(self.warnings, tuple):
            raise TargetError(
                "PreflightBudgetReport.warnings must be a tuple of non-empty strings",
                code=_INVALID,
            )
        warns = tuple(
            _req_nonempty_str(w, f"PreflightBudgetReport.warnings[{i}]")
            for i, w in enumerate(self.warnings)
        )

        object.__setattr__(self, "total_steps", t_steps)
        object.__setattr__(self, "warmup_steps", w_steps)
        object.__setattr__(self, "probe_steps", p_steps)
        object.__setattr__(self, "time_budget_s", t_bud)
        object.__setattr__(self, "vram_budget_bytes", v_bud)
        object.__setattr__(self, "step_times_s", times)
        object.__setattr__(self, "median_step_s", med)
        object.__setattr__(self, "p95_step_s", p95)
        object.__setattr__(self, "projected_total_s", proj)
        object.__setattr__(self, "projected_p95_total_s", proj_p95)
        object.__setattr__(self, "measured_peak_vram_bytes", peak_v)
        object.__setattr__(self, "measured_reserved_vram_bytes", res_v)
        object.__setattr__(self, "usable_device_vram_bytes", usable_v)
        object.__setattr__(self, "rss_delta_bytes", rss_d)
        object.__setattr__(self, "fits_time_budget", f_time)
        object.__setattr__(self, "fits_vram_budget", f_vram)
        object.__setattr__(self, "fits_budget", f_all)
        object.__setattr__(self, "recommended_max_steps", rec_max)
        object.__setattr__(self, "oom_detected", oom)
        object.__setattr__(self, "oom_message", oom_msg)
        object.__setattr__(self, "warnings", warns)

    def to_json(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "probe_steps": self.probe_steps,
            "time_budget_s": self.time_budget_s,
            "vram_budget_bytes": self.vram_budget_bytes,
            "step_times_s": list(self.step_times_s),
            "median_step_s": self.median_step_s,
            "p95_step_s": self.p95_step_s,
            "projected_total_s": self.projected_total_s,
            "projected_p95_total_s": self.projected_p95_total_s,
            "measured_peak_vram_bytes": self.measured_peak_vram_bytes,
            "measured_reserved_vram_bytes": self.measured_reserved_vram_bytes,
            "usable_device_vram_bytes": self.usable_device_vram_bytes,
            "rss_delta_bytes": self.rss_delta_bytes,
            "fits_time_budget": self.fits_time_budget,
            "fits_vram_budget": self.fits_vram_budget,
            "fits_budget": self.fits_budget,
            "recommended_max_steps": self.recommended_max_steps,
            "oom_detected": self.oom_detected,
            "oom_message": self.oom_message,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PreflightBudgetReport:
        if not isinstance(data, Mapping) or set(data) != _PREFLIGHT_REPORT_KEYS:
            raise TargetError(
                f"PreflightBudgetReport JSON must have exact keys {sorted(_PREFLIGHT_REPORT_KEYS)}",
                code=_INVALID,
            )
        raw_times = data["step_times_s"]
        raw_warns = data["warnings"]
        if not isinstance(raw_times, list):
            raise TargetError("PreflightBudgetReport.step_times_s must be a list", code=_INVALID)
        if not isinstance(raw_warns, list):
            raise TargetError("PreflightBudgetReport.warnings must be a list", code=_INVALID)
        return cls(
            total_steps=data["total_steps"],
            warmup_steps=data["warmup_steps"],
            probe_steps=data["probe_steps"],
            time_budget_s=data["time_budget_s"],
            vram_budget_bytes=data["vram_budget_bytes"],
            step_times_s=tuple(raw_times),
            median_step_s=data["median_step_s"],
            p95_step_s=data["p95_step_s"],
            projected_total_s=data["projected_total_s"],
            projected_p95_total_s=data["projected_p95_total_s"],
            measured_peak_vram_bytes=data["measured_peak_vram_bytes"],
            measured_reserved_vram_bytes=data["measured_reserved_vram_bytes"],
            usable_device_vram_bytes=data["usable_device_vram_bytes"],
            rss_delta_bytes=data["rss_delta_bytes"],
            fits_time_budget=data["fits_time_budget"],
            fits_vram_budget=data["fits_vram_budget"],
            fits_budget=data["fits_budget"],
            recommended_max_steps=data["recommended_max_steps"],
            oom_detected=data["oom_detected"],
            oom_message=data["oom_message"],
            warnings=tuple(raw_warns),
        )

    def canonical_digest(self) -> str:
        """Return SHA-256 hex digest of the canonical JSON of this preflight report."""
        return canonical_digest(self.to_json())


# --------------------------------------------------------------------------- Profiling helpers


def _tensor_tree_bytes(obj: Any, torch_mod: Any) -> int:
    if isinstance(obj, torch_mod.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, tuple | list):
        return sum(_tensor_tree_bytes(item, torch_mod) for item in obj)
    if isinstance(obj, Mapping):
        return sum(_tensor_tree_bytes(v, torch_mod) for v in obj.values())
    return 0


def _first_tensor(obj: Any, torch_mod: Any) -> Any:
    if isinstance(obj, torch_mod.Tensor):
        return obj
    if isinstance(obj, tuple | list):
        for item in obj:
            found = _first_tensor(item, torch_mod)
            if found is not None:
                return found
    if isinstance(obj, Mapping):
        for v in obj.values():
            found = _first_tensor(v, torch_mod)
            if found is not None:
                return found
    return None


def _unique_tensor_bytes(tensors: Sequence[Any]) -> int:
    seen: set[tuple[Any, ...]] = set()
    total = 0
    for t in tensors:
        if getattr(t.device, "type", None) == "meta":
            key: tuple[Any, ...] = ("meta", id(t))
        else:
            key = (int(t.data_ptr()), int(t.numel()), int(t.element_size()), str(t.device))
        if key not in seen:
            seen.add(key)
            total += int(t.numel() * t.element_size())
    return total


def _infer_model_dtype(model: nn.Module, torch_mod: Any) -> str:
    for p in model.parameters():
        dt = p.dtype
        if dt == torch_mod.bfloat16:
            return "bf16"
        if dt == torch_mod.float16:
            return "fp16"
        if dt == torch_mod.float32:
            return "fp32"
        if dt == torch_mod.int8:
            return "int8"
    return "fp32"


def _estimate_module_flops(
    module: Any,
    inputs: tuple[Any, ...],
    output: Any,
    torch_mod: Any,
    kwargs: Mapping[str, Any] | None = None,
) -> int:
    nn_mod = torch_mod.nn
    out_t = _first_tensor(output, torch_mod)
    if out_t is None:
        return 0

    if isinstance(module, nn_mod.Linear):
        out_features = int(module.out_features)
        in_features = int(module.in_features)
        if out_features <= 0:
            return 0
        n_rows = int(out_t.numel()) // out_features
        flops = 2 * n_rows * in_features * out_features
        if module.bias is not None:
            flops += n_rows * out_features
        return flops

    if isinstance(module, nn_mod.Conv1d):
        c_in_per_group = int(module.in_channels) // int(module.groups)
        k = int(module.kernel_size[0])
        out_elems = int(out_t.numel())
        ops_per_out = 2 * c_in_per_group * k + (1 if module.bias is not None else 0)
        return out_elems * ops_per_out

    if isinstance(module, nn_mod.Conv2d):
        c_in_per_group = int(module.in_channels) // int(module.groups)
        kh, kw = int(module.kernel_size[0]), int(module.kernel_size[1])
        out_elems = int(out_t.numel())
        ops_per_out = 2 * c_in_per_group * kh * kw + (1 if module.bias is not None else 0)
        return out_elems * ops_per_out

    if isinstance(module, nn_mod.Embedding):
        return 0

    if isinstance(module, nn_mod.LayerNorm):
        return 5 * int(out_t.numel())

    rms_cls = getattr(nn_mod, "RMSNorm", None)
    if rms_cls is not None and isinstance(module, rms_cls):
        return 4 * int(out_t.numel())

    if isinstance(module, nn_mod.MultiheadAttention):
        call_kw = kwargs or {}
        q = (
            inputs[0]
            if len(inputs) >= 1 and isinstance(inputs[0], torch_mod.Tensor)
            else call_kw.get("query")
        )
        if not isinstance(q, torch_mod.Tensor):
            q = None
        k_t = (
            inputs[1]
            if len(inputs) >= 2 and isinstance(inputs[1], torch_mod.Tensor)
            else call_kw.get("key")
        )
        if not isinstance(k_t, torch_mod.Tensor):
            v_t = call_kw.get("value")
            k_t = v_t if isinstance(v_t, torch_mod.Tensor) else q
        if q is None or k_t is None:
            return 0
        d = int(module.embed_dim)
        kdim = int(module.kdim)
        vdim = int(module.vdim)
        heads = int(module.num_heads)
        if q.ndim == 2:
            batch, l_q = 1, int(q.shape[0])
            l_k = int(k_t.shape[0])
        elif bool(module.batch_first):
            batch, l_q = int(q.shape[0]), int(q.shape[1])
            l_k = int(k_t.shape[1])
        else:
            l_q, batch = int(q.shape[0]), int(q.shape[1])
            l_k = int(k_t.shape[0])
        proj_qkv = 2 * batch * (l_q * d * d + l_k * d * kdim + l_k * d * vdim)
        attn_scores = 2 * batch * l_q * l_k * d
        softmax_ops = 3 * batch * heads * l_q * l_k
        attn_ctx = 2 * batch * l_q * l_k * d
        out_proj = 2 * batch * l_q * d * d
        return proj_qkv + attn_scores + softmax_ops + attn_ctx + out_proj

    if isinstance(
        module,
        nn_mod.ReLU | nn_mod.LeakyReLU | nn_mod.PReLU | nn_mod.ELU | nn_mod.Hardtanh,
    ):
        return int(out_t.numel())

    if isinstance(
        module,
        nn_mod.GELU
        | nn_mod.SiLU
        | nn_mod.Sigmoid
        | nn_mod.Tanh
        | nn_mod.Softmax
        | nn_mod.LogSoftmax,
    ):
        return 3 * int(out_t.numel())

    return 0


def _classify_bottleneck(
    flops: int,
    mem_bytes: int,
    pcie_bytes: int,
    peak_flops_s: float,
    mem_bw_bytes_s: float,
    pcie_bw_bytes_s: float,
) -> BottleneckKind:
    t_compute = flops / peak_flops_s if flops > 0 else 0.0
    t_mem = mem_bytes / mem_bw_bytes_s if mem_bytes > 0 else 0.0
    t_pcie = pcie_bytes / pcie_bw_bytes_s if pcie_bytes > 0 else 0.0
    if t_pcie > t_compute and t_pcie > t_mem:
        return "pcie_bound"
    if flops > 0 and t_compute >= t_mem:
        return "compute_bound"
    return "memory_bound"


def _collect_profiled_modules(model: nn.Module, torch_mod: Any) -> list[tuple[str, nn.Module]]:
    """Collect leaf modules plus composite MultiheadAttention blocks without double-counting."""
    nn_mod = torch_mod.nn
    selected: list[tuple[str, nn.Module]] = []
    seen_ids: set[int] = set()

    def _walk(prefix: str, mod: nn.Module) -> None:
        mod_id = id(mod)
        if mod_id in seen_ids:
            return
        seen_ids.add(mod_id)
        if isinstance(mod, nn_mod.MultiheadAttention):
            selected.append((prefix or type(mod).__name__, mod))
            return
        children = list(mod.named_children())
        if not children:
            selected.append((prefix or type(mod).__name__, mod))
            return
        for child_name, child in children:
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            _walk(full_name, child)

    _walk("", model)
    return selected


def _collect_tensor_devices(obj: Any, torch_mod: Any, out: list[Any]) -> None:
    if isinstance(obj, torch_mod.Tensor):
        out.append(obj.device)
        return
    if isinstance(obj, tuple | list):
        for item in obj:
            _collect_tensor_devices(item, torch_mod, out)
        return
    if isinstance(obj, Mapping):
        for v in obj.values():
            _collect_tensor_devices(v, torch_mod, out)


def _normalize_torch_device(dev: Any, torch_mod: Any) -> Any:
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch_mod.cuda.current_device()) if torch_mod.cuda.is_available() else 0
        return torch_mod.device(f"cuda:{idx}")
    return dev


def _detect_execution_devices(
    model: nn.Module,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    torch_mod: Any,
) -> tuple[tuple[Any, ...], str]:
    """Scan all parameters, buffers, and input tensors to detect distinct execution devices."""
    raw_devices: list[Any] = []
    for p in model.parameters():
        raw_devices.append(p.device)
    for b in model.buffers():
        raw_devices.append(b.device)
    _collect_tensor_devices(call_args, torch_mod, raw_devices)
    _collect_tensor_devices(call_kwargs, torch_mod, raw_devices)

    by_key: dict[str, Any] = {}
    for dev in raw_devices:
        norm = _normalize_torch_device(dev, torch_mod)
        by_key.setdefault(str(norm), norm)

    if not by_key:
        cpu = torch_mod.device("cpu")
        return (cpu,), "cpu"

    ordered_keys = sorted(by_key)
    ordered_devs = tuple(by_key[k] for k in ordered_keys)
    if len(ordered_devs) == 1:
        return ordered_devs, ordered_keys[0]
    return ordered_devs, f"multi({','.join(ordered_keys)})"


def _extract_gpu_skus(text: str) -> frozenset[str]:
    """Extract canonical GPU SKU tokens (including trailing variant qualifiers) from text."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    skus: set[str] = set()
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        base: str | None = None
        pre_qual: str | None = None
        if tok in _GPU_FAMILY_PREFIXES:
            if i + 1 < n and _GPU_MODEL_NUM_RE.fullmatch(tokens[i + 1]):
                base = tok + tokens[i + 1]
                i += 2
            elif (
                i + 2 < n
                and tokens[i + 1] in _GPU_VARIANT_QUALIFIERS
                and _GPU_MODEL_NUM_RE.fullmatch(tokens[i + 2])
            ):
                base = tok + tokens[i + 2]
                pre_qual = tokens[i + 1]
                i += 3
            else:
                i += 1
                continue
        elif _GPU_FUSED_SKU_RE.fullmatch(tok):
            base = tok
            i += 1
        else:
            i += 1
            continue

        quals: list[str] = []
        while i < n and tokens[i] in _GPU_VARIANT_QUALIFIERS:
            quals.append(tokens[i])
            i += 1
        if pre_qual is not None:
            quals.append(pre_qual)
        skus.add(base + "".join(quals))

    if "laptop" in tokens and skus:
        skus = {s if s.endswith("laptop") else f"{s}laptop" for s in skus}
    return frozenset(skus)


def _check_device_target_match(
    device: Any,
    measured_device: str,
    target: TargetProfile,
    torch_mod: Any,
) -> tuple[bool, str | None]:
    """Check whether ``measured_device`` matches the hardware described by ``target``."""
    target_tokens = re.findall(r"[a-z0-9]+", target.name.lower())
    target_token_set = set(target_tokens)
    target_is_cpu = ("cpu" in target_token_set) or (target.vram_bytes == 0)
    target_is_mps = ("mps" in target_token_set) or ("apple" in target_token_set)

    if device.type == "cpu":
        if target_is_cpu:
            return True, None
        return (
            False,
            f"Device mismatch: model executed on {measured_device!r}, which does not match "
            f"target profile {target.name!r}; measured_wall_ms reflects CPU latency, "
            f"not {target.name!r}.",
        )

    if device.type == "cuda":
        gpu_name = measured_device
        if torch_mod.cuda.is_available():
            try:
                gpu_name = str(torch_mod.cuda.get_device_name(device))
            except Exception:
                gpu_name = measured_device
        if target_is_cpu or target_is_mps:
            return (
                False,
                f"Device mismatch: model executed on {measured_device!r} ({gpu_name}), which does "
                f"not match target profile {target.name!r}; measured_wall_ms reflects CUDA "
                f"latency, not {target.name!r}.",
            )
        expected_skus = _extract_gpu_skus(target.name)
        if expected_skus:
            actual_skus = _extract_gpu_skus(gpu_name)
            if actual_skus != expected_skus:
                return (
                    False,
                    f"Device mismatch: model executed on {measured_device!r} ({gpu_name}), "
                    f"which does not match target profile {target.name!r}; measured_wall_ms "
                    f"reflects {gpu_name} latency, not {target.name!r}.",
                )
        return True, None

    if device.type == "mps":
        if target_is_mps:
            return True, None
        return (
            False,
            f"Device mismatch: model executed on {measured_device!r}, which does not match "
            f"target profile {target.name!r}; measured_wall_ms reflects MPS latency, "
            f"not {target.name!r}.",
        )

    if device.type in target_token_set:
        return True, None
    return (
        False,
        f"Device mismatch: model executed on {measured_device!r}, which does not match "
        f"target profile {target.name!r}.",
    )


def _capture_cuda_vram(
    torch_mod: Any,
    device: Any,
) -> tuple[int, int, int]:
    """Read peak allocated, peak reserved, and usable device VRAM bytes on CUDA."""
    peak_alloc = max(0, int(torch_mod.cuda.max_memory_allocated(device)))
    peak_res = max(0, int(torch_mod.cuda.max_memory_reserved(device)))
    free_b, total_b = torch_mod.cuda.mem_get_info(device)
    cur_res = max(0, int(torch_mod.cuda.memory_reserved(device)))
    usable = max(0, min(int(total_b), int(free_b) + cur_res))
    return peak_alloc, peak_res, usable


def _sync_cuda_devices(torch_mod: Any, cuda_devices: Sequence[Any]) -> None:
    for dev in cuda_devices:
        torch_mod.cuda.synchronize(dev)


def _reset_cuda_peak_stats(torch_mod: Any, cuda_devices: Sequence[Any]) -> None:
    for dev in cuda_devices:
        torch_mod.cuda.reset_peak_memory_stats(dev)


def _capture_cuda_vram_multi(
    torch_mod: Any,
    cuda_devices: Sequence[Any],
) -> tuple[int, int, int]:
    """Aggregate peak allocated, peak reserved, and usable VRAM across active CUDA devices."""
    total_peak = 0
    total_res = 0
    total_usable = 0
    for dev in cuda_devices:
        p_alloc, p_res, usable = _capture_cuda_vram(torch_mod, dev)
        total_peak += p_alloc
        total_res += p_res
        total_usable += usable
    return total_peak, total_res, total_usable


def _cuda_alloc_count(torch_mod: Any, device: Any) -> int | None:
    try:
        stats = torch_mod.cuda.memory_stats(device)
        if isinstance(stats, Mapping):
            val = stats.get("allocation.all.allocated")
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    except Exception:
        pass
    return None


def _current_rss_bytes() -> int | None:
    """Return current process RSS in bytes (off-POSIX safe, no ``fcntl``)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if rss >= 0:
            return rss if sys.platform == "darwin" else rss * 1024
    except Exception:
        pass
    return None


def _is_oom_exception(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        for oom_cls in (
            getattr(torch_mod, "OutOfMemoryError", None),
            getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None),
        ):
            if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
                return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(
            pat in msg
            for pat in (
                "out of memory",
                "not enough memory",
                "cublas_status_alloc_failed",
                "can't allocate memory",
                "cannot allocate memory",
            )
        )
    return False


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return ordered[0] + 0.0
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo] + 0.0
    frac = pos - lo
    return (ordered[lo] + frac * (ordered[hi] - ordered[lo])) + 0.0


def profile_model_on_target(
    model: nn.Module,
    sample_inputs: Any,
    *,
    target: TargetProfile,
    dtype: str | None = None,
    measure_wall_ms: bool = True,
    measure_vram: bool = True,
    n_warmup: int = 1,
    n_runs: int = 3,
) -> ModelProfileReport:
    """Profile a PyTorch model against a :class:`TargetProfile` using scoped forward hooks.

    Forward and pre-forward hooks are registered for a single attribution pass and removed
    unconditionally in a ``finally`` block even if ``model`` raises during forward execution.
    Records the actual execution device (``measured_device``), explicitly flags target-vs-device
    mismatches, and captures real CUDA peak/reserved/usable VRAM when executing on CUDA.
    """
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TargetError(
            f"model must be a torch.nn.Module, got {type(model).__name__}",
            code=_INVALID,
        )
    if not isinstance(target, TargetProfile):
        raise TargetError(
            f"target must be a TargetProfile, got {type(target).__name__}",
            code=_INVALID,
        )
    wall_flag = _req_bool(measure_wall_ms, "measure_wall_ms")
    vram_flag = _req_bool(measure_vram, "measure_vram")
    warmup = _req_int(n_warmup, "n_warmup", min_value=0)
    runs = _req_int(n_runs, "n_runs", min_value=1)

    resolved_dtype = (
        _infer_model_dtype(model, torch)
        if dtype is None
        else _req_nonempty_str(dtype, "dtype").lower()
    )
    peak_flops = target.peak_flops_for(resolved_dtype)

    if isinstance(sample_inputs, torch.Tensor):
        call_args: tuple[Any, ...] = (sample_inputs,)
        call_kwargs: dict[str, Any] = {}
    elif isinstance(sample_inputs, tuple | list):
        if len(sample_inputs) == 0:
            raise TargetError("sample_inputs sequence must not be empty", code=_INVALID)
        call_args = tuple(sample_inputs)
        call_kwargs = {}
    elif isinstance(sample_inputs, Mapping):
        if len(sample_inputs) == 0 or any(type(k) is not str for k in sample_inputs):
            raise TargetError(
                "sample_inputs mapping must be non-empty with str keys",
                code=_INVALID,
            )
        call_args = ()
        call_kwargs = dict(sample_inputs)
    else:
        raise TargetError(
            "sample_inputs must be a torch.Tensor, non-empty tuple/list, or non-empty mapping",
            code=_INVALID,
        )

    actual_devices, measured_device = _detect_execution_devices(
        model, call_args, call_kwargs, torch
    )
    cuda_devices = (
        tuple(d for d in actual_devices if d.type == "cuda")
        if bool(torch.cuda.is_available())
        else ()
    )
    is_cuda = len(cuda_devices) > 0
    if len(actual_devices) > 1:
        device_matches_target = False
        device_mismatch_warning: str | None = (
            f"Device mismatch: model and inputs span multiple devices ({measured_device}), "
            f"which does not match single-device target profile {target.name!r}; "
            f"measured_wall_ms reflects cross-device latency, not {target.name!r}."
        )
    else:
        device_matches_target, device_mismatch_warning = _check_device_target_match(
            actual_devices[0], measured_device, target, torch
        )

    # Deduplicated model-wide weight + buffer footprint
    all_state_tensors = [*list(model.parameters()), *list(model.buffers())]
    weight_bytes = _unique_tensor_bytes(all_state_tensors)
    streaming_recommended = weight_bytes > target.vram_bytes

    profiled_modules = _collect_profiled_modules(model, torch)
    stats_order: list[str] = []
    stats_map: dict[str, dict[str, Any]] = {}
    t_start: dict[int, list[float]] = {}
    handles: list[Any] = []

    def _make_pre_hook(mod_id: int) -> Any:
        def _pre_hook(_mod: Any, _inp: Any) -> None:
            if wall_flag and is_cuda:
                _sync_cuda_devices(torch, cuda_devices)
            t_start.setdefault(mod_id, []).append(time.perf_counter())

        return _pre_hook

    def _make_post_hook(mod_name: str, mod_id: int) -> Any:
        def _post_hook(
            mod: Any,
            inp: tuple[Any, ...],
            kwargs: dict[str, Any],
            out: Any,
        ) -> None:
            if wall_flag and is_cuda:
                _sync_cuda_devices(torch, cuda_devices)
            stack = t_start.get(mod_id)
            t0 = stack.pop() if stack else None
            dt_ms = 0.0 if t0 is None else max(0.0, (time.perf_counter() - t0) * 1000.0)
            act_bytes = _tensor_tree_bytes(out, torch)
            in_bytes = _tensor_tree_bytes(inp, torch) + _tensor_tree_bytes(kwargs, torch)
            flops = _estimate_module_flops(mod, inp, out, torch, kwargs)
            entry = stats_map.get(mod_name)
            if entry is None:
                p_bytes = _unique_tensor_bytes([*list(mod.parameters()), *list(mod.buffers())])
                stats_order.append(mod_name)
                stats_map[mod_name] = {
                    "param_bytes": p_bytes,
                    "activation_bytes": act_bytes,
                    "peak_call_activation_bytes": act_bytes,
                    "input_bytes": in_bytes,
                    "flops": flops,
                    "latency_ms": dt_ms if wall_flag else 0.0,
                }
            else:
                entry["activation_bytes"] += act_bytes
                if act_bytes > entry["peak_call_activation_bytes"]:
                    entry["peak_call_activation_bytes"] = act_bytes
                entry["input_bytes"] += in_bytes
                entry["flops"] += flops
                if wall_flag:
                    entry["latency_ms"] += dt_ms

        return _post_hook

    measured_peak_vram_bytes: int | None = None
    measured_reserved_vram_bytes: int | None = None
    usable_device_vram_bytes: int | None = None

    with torch.no_grad():
        if wall_flag:
            for _ in range(warmup):
                model(*call_args, **call_kwargs)
            if is_cuda:
                _sync_cuda_devices(torch, cuda_devices)

        if vram_flag and is_cuda and not wall_flag:
            _sync_cuda_devices(torch, cuda_devices)
            _reset_cuda_peak_stats(torch, cuda_devices)

        try:
            for mod_name, mod in profiled_modules:
                mod_id = id(mod)
                handles.append(mod.register_forward_pre_hook(_make_pre_hook(mod_id)))
                handles.append(
                    mod.register_forward_hook(_make_post_hook(mod_name, mod_id), with_kwargs=True)
                )
            model(*call_args, **call_kwargs)
        finally:
            for handle in handles:
                handle.remove()

        if vram_flag and is_cuda and not wall_flag:
            _sync_cuda_devices(torch, cuda_devices)
            (
                measured_peak_vram_bytes,
                measured_reserved_vram_bytes,
                usable_device_vram_bytes,
            ) = _capture_cuda_vram_multi(torch, cuda_devices)

        measured_wall_ms: float | None = None
        if wall_flag:
            if vram_flag and is_cuda:
                _sync_cuda_devices(torch, cuda_devices)
                _reset_cuda_peak_stats(torch, cuda_devices)
            timings: list[float] = []
            for _ in range(runs):
                if is_cuda:
                    _sync_cuda_devices(torch, cuda_devices)
                t0 = time.perf_counter()
                model(*call_args, **call_kwargs)
                if is_cuda:
                    _sync_cuda_devices(torch, cuda_devices)
                timings.append((time.perf_counter() - t0) * 1000.0)
            measured_wall_ms = float(statistics.median(timings)) + 0.0
            if vram_flag and is_cuda:
                (
                    measured_peak_vram_bytes,
                    measured_reserved_vram_bytes,
                    usable_device_vram_bytes,
                ) = _capture_cuda_vram_multi(torch, cuda_devices)

    module_profiles: list[ModuleProfile] = []
    total_activation_bytes = 0
    peak_activation_bytes = 0
    total_flops = 0
    total_traffic_bytes = 0

    for mod_name in stats_order:
        entry = stats_map[mod_name]
        p_bytes = int(entry["param_bytes"])
        a_bytes = int(entry["activation_bytes"])
        peak_call_a = int(entry["peak_call_activation_bytes"])
        in_bytes = int(entry["input_bytes"])
        flops = int(entry["flops"])
        lat_ms = float(entry["latency_ms"]) + 0.0

        q_bytes = p_bytes + in_bytes + a_bytes
        ai = (flops / q_bytes) if q_bytes > 0 and flops > 0 else 0.0
        mod_pcie_bytes = p_bytes if streaming_recommended else 0
        bn = _classify_bottleneck(
            flops=flops,
            mem_bytes=q_bytes,
            pcie_bytes=mod_pcie_bytes,
            peak_flops_s=peak_flops,
            mem_bw_bytes_s=target.memory_bandwidth_bytes_s,
            pcie_bw_bytes_s=target.pcie_bandwidth_bytes_s,
        )
        module_profiles.append(
            ModuleProfile(
                module_name=mod_name,
                param_bytes=p_bytes,
                activation_bytes=a_bytes,
                flops=flops,
                latency_ms=lat_ms,
                arithmetic_intensity=ai + 0.0,
                bottleneck=bn,
            )
        )
        total_activation_bytes += a_bytes
        if peak_call_a > peak_activation_bytes:
            peak_activation_bytes = peak_call_a
        total_flops += flops
        total_traffic_bytes += q_bytes

    total_vram_bytes = weight_bytes + total_activation_bytes
    if total_vram_bytes > 0:
        weight_vram_fraction = weight_bytes / total_vram_bytes
        activation_vram_fraction = total_activation_bytes / total_vram_bytes
    else:
        weight_vram_fraction = 0.0
        activation_vram_fraction = 0.0

    fits_in_vram = total_vram_bytes <= target.vram_bytes
    fits_in_ram = total_vram_bytes <= target.host_ram_bytes

    model_pcie_bytes = weight_bytes if streaming_recommended else 0
    t_comp_s = total_flops / peak_flops if total_flops > 0 else 0.0
    t_mem_s = (
        total_traffic_bytes / target.memory_bandwidth_bytes_s if total_traffic_bytes > 0 else 0.0
    )
    t_pcie_s = model_pcie_bytes / target.pcie_bandwidth_bytes_s if model_pcie_bytes > 0 else 0.0
    roofline_floor_ms = max(t_comp_s, t_mem_s, t_pcie_s) * 1000.0 + 0.0
    overall_bn = _classify_bottleneck(
        flops=total_flops,
        mem_bytes=total_traffic_bytes,
        pcie_bytes=model_pcie_bytes,
        peak_flops_s=peak_flops,
        mem_bw_bytes_s=target.memory_bandwidth_bytes_s,
        pcie_bw_bytes_s=target.pcie_bandwidth_bytes_s,
    )

    streaming_recommendation: str | None = None
    if streaming_recommended:
        excess = weight_bytes - target.vram_bytes
        streaming_recommendation = (
            f"Weight footprint ({weight_bytes} B) exceeds target VRAM ({target.vram_bytes} B) "
            f"by {excess} B on {target.name!r}; enable layer-wise weight streaming over PCIe "
            f"({target.pcie_bandwidth_bytes_s / 1e9:.1f} GB/s) or quantize weights to fit VRAM."
        )

    return ModelProfileReport(
        target_name=target.name,
        dtype=resolved_dtype,
        modules=tuple(module_profiles),
        weight_bytes=weight_bytes,
        activation_bytes=total_activation_bytes,
        peak_activation_bytes=peak_activation_bytes,
        total_vram_bytes=total_vram_bytes,
        weight_vram_fraction=weight_vram_fraction + 0.0,
        activation_vram_fraction=activation_vram_fraction + 0.0,
        total_flops=total_flops,
        measured_wall_ms=measured_wall_ms,
        roofline_floor_ms=roofline_floor_ms,
        fits_in_vram=fits_in_vram,
        fits_in_ram=fits_in_ram,
        streaming_recommended=streaming_recommended,
        streaming_recommendation=streaming_recommendation,
        bottleneck=overall_bn,
        measured_device=measured_device,
        device_matches_target=device_matches_target,
        device_mismatch_warning=device_mismatch_warning,
        measured_peak_vram_bytes=measured_peak_vram_bytes,
        measured_reserved_vram_bytes=measured_reserved_vram_bytes,
        usable_device_vram_bytes=usable_device_vram_bytes,
    )


def preflight_budget(
    step_fn: Callable[[], Any],
    *,
    total_steps: int,
    time_budget_s: float,
    vram_budget_bytes: int | None = None,
    warmup_steps: int = 1,
    probe_steps: int = 2,
) -> PreflightBudgetReport:
    """Execute ``warmup_steps + probe_steps`` micro-steps to forecast sweep wall-time and VRAM.

    Measures median and p95 step wall-time, host RSS delta, and (when CUDA is active) real
    peak/reserved/usable CUDA VRAM, projecting total sweep wall-time and catching OOM or
    severe host slowdown before launching multi-hour runs.
    """
    if not callable(step_fn):
        raise TargetError(
            f"step_fn must be callable, got {type(step_fn).__name__}",
            code=_INVALID,
        )
    t_steps = _req_int(total_steps, "total_steps", min_value=1)
    t_budget = _req_pos_float(time_budget_s, "time_budget_s")
    v_budget = (
        None
        if vram_budget_bytes is None
        else _req_int(vram_budget_bytes, "vram_budget_bytes", min_value=1)
    )
    w_steps = _req_int(warmup_steps, "warmup_steps", min_value=0)
    p_steps = _req_int(probe_steps, "probe_steps", min_value=1)

    def _cuda_state() -> tuple[Any, Any] | None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return None
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_available() or not cuda_mod.is_initialized():
            return None
        return torch_mod, cuda_mod.current_device()

    rss_before = _current_rss_bytes()
    peak_rss = rss_before

    # Snapshot pre-existing CUDA state before running step_fn so idle allocations from
    # unrelated prior code are never falsely attributed to a CPU-only step_fn.
    initial_cuda = _cuda_state()
    cuda_was_initialized = initial_cuda is not None
    alloc_before: int | None = None
    mem_before: int | None = None
    res_before: int | None = None
    if initial_cuda is not None:
        init_torch, init_dev = initial_cuda
        alloc_before = _cuda_alloc_count(init_torch, init_dev)
        try:
            mem_before = max(0, int(init_torch.cuda.memory_allocated(init_dev)))
            res_before = max(0, int(init_torch.cuda.memory_reserved(init_dev)))
        except Exception:
            mem_before = None
            res_before = None

    oom_detected = False
    oom_message: str | None = None
    step_times: list[float] = []
    warnings_list: list[str] = []

    for _ in range(w_steps):
        try:
            step_fn()
        except Exception as exc:
            if _is_oom_exception(exc):
                oom_detected = True
                oom_message = str(exc).strip() or type(exc).__name__
                break
            raise
        cur_rss = _current_rss_bytes()
        if cur_rss is not None:
            peak_rss = cur_rss if peak_rss is None else max(peak_rss, cur_rss)

    cuda_info = _cuda_state()
    if cuda_info is not None and not oom_detected:
        torch_mod, cuda_dev = cuda_info
        try:
            torch_mod.cuda.synchronize(cuda_dev)
            torch_mod.cuda.reset_peak_memory_stats(cuda_dev)
        except Exception as exc:
            if _is_oom_exception(exc):
                oom_detected = True
                oom_message = str(exc).strip() or type(exc).__name__
            else:
                raise

    if not oom_detected:
        for _ in range(p_steps):
            if cuda_info is not None:
                cuda_info[0].cuda.synchronize(cuda_info[1])
            t0 = time.perf_counter()
            try:
                step_fn()
                if cuda_info is None:
                    cuda_info = _cuda_state()
                if cuda_info is not None:
                    cuda_info[0].cuda.synchronize(cuda_info[1])
            except Exception as exc:
                if _is_oom_exception(exc):
                    oom_detected = True
                    oom_message = str(exc).strip() or type(exc).__name__
                    break
                raise
            dt = max(0.0, time.perf_counter() - t0) + 0.0
            step_times.append(dt)
            cur_rss = _current_rss_bytes()
            if cur_rss is not None:
                peak_rss = cur_rss if peak_rss is None else max(peak_rss, cur_rss)

    if cuda_info is None:
        cuda_info = _cuda_state()

    measured_peak_vram: int | None = None
    measured_reserved_vram: int | None = None
    usable_vram: int | None = None
    if cuda_info is not None:
        torch_mod, cuda_dev = cuda_info
        try:
            torch_mod.cuda.synchronize(cuda_dev)
            peak_a, peak_r, usable_v = _capture_cuda_vram(torch_mod, cuda_dev)
            alloc_after = _cuda_alloc_count(torch_mod, cuda_dev)
            cuda_used = (
                (not cuda_was_initialized)
                or (
                    alloc_before is not None
                    and alloc_after is not None
                    and alloc_after > alloc_before
                )
                or (mem_before is not None and peak_a > mem_before)
                or (res_before is not None and peak_r > res_before)
                or (alloc_before is None and mem_before is None)
                or (
                    oom_detected
                    and oom_message is not None
                    and ("cuda" in oom_message.lower() or "cublas" in oom_message.lower())
                )
            )
            if cuda_used:
                measured_peak_vram = peak_a
                measured_reserved_vram = peak_r
                usable_vram = usable_v
        except Exception as exc:
            if oom_detected:
                warnings_list.append(
                    f"Post-OOM CUDA VRAM telemetry unavailable ({type(exc).__name__}: {exc})."
                )
            else:
                raise

    rss_delta: int | None = None
    if rss_before is not None and peak_rss is not None:
        rss_delta = max(0, peak_rss - rss_before)

    if step_times:
        median_step_s = float(statistics.median(step_times)) + 0.0
        p95_step_s = _percentile(step_times, 0.95)
    else:
        median_step_s = 0.0
        p95_step_s = 0.0

    projected_total_s = (median_step_s * float(t_steps)) + 0.0
    projected_p95_total_s = (p95_step_s * float(t_steps)) + 0.0
    if not (math.isfinite(projected_total_s) and math.isfinite(projected_p95_total_s)):
        raise TargetError(
            "projected sweep duration overflows float64",
            code=_OVERFLOW,
        )

    if oom_detected:
        fits_time_budget = False
        fits_vram_budget = False
        recommended_max_steps = 0
        warnings_list.append(
            f"OOM detected during preflight probe ({oom_message}); abort sweep and reduce "
            "batch size, sequence length, or model footprint."
        )
    else:
        fits_time_budget = projected_total_s <= t_budget
        if v_budget is not None and measured_peak_vram is not None:
            fits_vram_budget = measured_peak_vram <= v_budget
        elif usable_vram is not None and measured_peak_vram is not None:
            fits_vram_budget = measured_peak_vram <= usable_vram
        else:
            fits_vram_budget = True
            if v_budget is not None:
                warnings_list.append(
                    "vram_budget_bytes was provided, but no CUDA activity was observed during "
                    "preflight (CPU-only run); VRAM budget could not be verified."
                )

        if not fits_vram_budget:
            recommended_max_steps = 0
            limit_b = v_budget if v_budget is not None else usable_vram
            warnings_list.append(
                f"Measured peak CUDA VRAM ({measured_peak_vram} B) exceeds budget "
                f"({limit_b} B); reduce memory footprint before launching sweep."
            )
        elif fits_time_budget:
            recommended_max_steps = t_steps
        else:
            ratio = t_budget / median_step_s
            if not math.isfinite(ratio):
                rec = t_steps - 1
            else:
                rec = min(t_steps - 1, max(0, math.floor(ratio)))
            while rec > 0 and (median_step_s * float(rec)) > t_budget:
                rec -= 1
            recommended_max_steps = rec

        if not fits_time_budget:
            warnings_list.append(
                f"Projected wall-time ({projected_total_s:.3g}s for {t_steps} steps at "
                f"{median_step_s:.4g}s/step) exceeds time_budget_s ({t_budget:.3g}s); "
                f"recommended_max_steps={recommended_max_steps}."
            )
        elif projected_p95_total_s > t_budget:
            warnings_list.append(
                f"p95 projected wall-time ({projected_p95_total_s:.3g}s) exceeds "
                f"time_budget_s ({t_budget:.3g}s); monitor for host slowdown."
            )

        if len(step_times) >= 2 and median_step_s > 0.0 and p95_step_s > 2.0 * median_step_s:
            warnings_list.append(
                f"High step-time tail jitter detected (p95={p95_step_s:.4g}s > "
                f"2x median={median_step_s:.4g}s); possible host slowdown or throttling."
            )

    fits_budget = fits_time_budget and fits_vram_budget and (not oom_detected)

    return PreflightBudgetReport(
        total_steps=t_steps,
        warmup_steps=w_steps,
        probe_steps=p_steps,
        time_budget_s=t_budget,
        vram_budget_bytes=v_budget,
        step_times_s=tuple(step_times),
        median_step_s=median_step_s,
        p95_step_s=p95_step_s,
        projected_total_s=projected_total_s,
        projected_p95_total_s=projected_p95_total_s,
        measured_peak_vram_bytes=measured_peak_vram,
        measured_reserved_vram_bytes=measured_reserved_vram,
        usable_device_vram_bytes=usable_vram,
        rss_delta_bytes=rss_delta,
        fits_time_budget=fits_time_budget,
        fits_vram_budget=fits_vram_budget,
        fits_budget=fits_budget,
        recommended_max_steps=recommended_max_steps,
        oom_detected=oom_detected,
        oom_message=oom_message,
        warnings=tuple(warnings_list),
    )
