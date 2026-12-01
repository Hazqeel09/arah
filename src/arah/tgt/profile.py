"""Hardware target profiles and weight-vs-activation VRAM attribution (TGT.1).

Off-POSIX safe: pure Python standard library at import time (zero eager imports of
``torch``, ``arah.store``, or ``fcntl``). PyTorch is imported lazily inside
:func:`profile_model_on_target`.
"""

from __future__ import annotations

import math
import numbers
import statistics
import time
from collections.abc import Mapping, Sequence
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
    "TargetProfile",
    "get_target_preset",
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

_MODEL_REPORT_KEYS = frozenset(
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
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModelProfileReport:
        if not isinstance(data, Mapping) or set(data) != _MODEL_REPORT_KEYS:
            raise TargetError(
                f"ModelProfileReport JSON must have exact keys {sorted(_MODEL_REPORT_KEYS)}",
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
        )

    def canonical_digest(self) -> str:
        """Return SHA-256 hex digest of the canonical JSON of this report."""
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
    seen: set[tuple[int, int, int, str]] = set()
    total = 0
    for t in tensors:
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


def profile_model_on_target(
    model: nn.Module,
    sample_inputs: Any,
    *,
    target: TargetProfile,
    dtype: str | None = None,
    measure_wall_ms: bool = True,
    n_warmup: int = 1,
    n_runs: int = 3,
) -> ModelProfileReport:
    """Profile a PyTorch model against a :class:`TargetProfile` using scoped forward hooks.

    Forward and pre-forward hooks are registered for a single attribution pass and removed
    unconditionally in a ``finally`` block even if ``model`` raises during forward execution.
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
            t_start.setdefault(mod_id, []).append(time.perf_counter())

        return _pre_hook

    def _make_post_hook(mod_name: str, mod_id: int) -> Any:
        def _post_hook(
            mod: Any,
            inp: tuple[Any, ...],
            kwargs: dict[str, Any],
            out: Any,
        ) -> None:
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

    with torch.no_grad():
        if wall_flag:
            for _ in range(warmup):
                model(*call_args, **call_kwargs)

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

        measured_wall_ms: float | None = None
        if wall_flag:
            timings: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(*call_args, **call_kwargs)
                timings.append((time.perf_counter() - t0) * 1000.0)
            measured_wall_ms = float(statistics.median(timings)) + 0.0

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
    )
