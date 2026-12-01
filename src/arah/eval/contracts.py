"""Exact and numeric evaluation contracts, hardware environment capture, and replayable witnesses.

All contracts run under :func:`torch.no_grad` with strict non-finite checks (``NaN`` and
``Inf`` never pass), principled dtype- and condition-number-derived tolerances, bit-exact
mode (distinguishing ``-0.0`` from ``+0.0``), and an anti-fake-exhaustive domain gate.

This module is pure Python + PyTorch/NumPy with zero eager ``arah.store`` imports, zero
POSIX-only flags, and zero global PyTorch hooks installed at import time.
"""

from __future__ import annotations

import base64
import contextvars
import enum
import hashlib
import math
import numbers
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah._util import HEX64_RE
from arah.errors import ArahError, EvalError
from arah.tensor_id import digest as tensor_digest
from arah.tensor_id import dtype_from_name, dtype_name

__all__ = [
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "Contract",
    "ContractVerdict",
    "Counterexample",
    "EquivarianceContract",
    "EvidenceKind",
    "FiniteDomain",
    "HardwareEnv",
    "IdentityContract",
    "InvarianceContract",
    "ShapeDtypeContract",
    "StabilityContract",
    "check_contract",
    "inputs_digest",
    "tol_for_dtype",
]

DEFAULT_MAX_PAYLOAD_BYTES = 8192
"""Default UTF-8 byte ceiling for serialized replay payloads inside :class:`Counterexample`."""

_INPUTS_HEADER = "arah-eval-inputs-v1"
_DOMAIN_HEADER = "arah-eval-domain-v1"
_ITEM_HEADER = "arah-eval-item-v1"
_STABILITY_NORMS = frozenset({"l2", "linf", "l1"})

NormKind = Literal["l2", "linf", "l1"]


class EvidenceKind(enum.StrEnum):
    """Split ``checked`` evidence kinds distinguishing how a claim was verified."""

    sampled = "sampled"
    exhaustive = "exhaustive"
    bound_verified = "bound_verified"
    model_checked = "model_checked"


# --------------------------------------------------------------------------- validation helpers


def _require_non_empty_str(value: object, field: str) -> str:
    if type(value) is not str or not value.strip():
        raise EvalError(f"{field} must be a non-empty str, got {value!r}", code="eval.invalid")
    return value


def _require_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise EvalError(f"{field} must be a bool, got {value!r}", code="eval.invalid")
    return value


def _require_int(value: object, field: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise EvalError(f"{field} must be an int (not bool), got {value!r}", code="eval.invalid")
    if min_value is not None and value < min_value:
        raise EvalError(
            f"{field} must be >= {min_value}, got {value!r}",
            code="eval.invalid",
        )
    return value


def _require_real(
    value: object,
    field: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    allow_non_finite: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise EvalError(
            f"{field} must be a real number (not bool), got {value!r}", code="eval.invalid"
        )
    out = float(value)
    if not allow_non_finite and not math.isfinite(out):
        raise EvalError(f"{field} must be finite, got {value!r}", code="eval.invalid")
    if min_value is not None and not math.isnan(out):
        if strict_min and out <= min_value:
            raise EvalError(f"{field} must be > {min_value}, got {value!r}", code="eval.invalid")
        if not strict_min and out < min_value:
            raise EvalError(f"{field} must be >= {min_value}, got {value!r}", code="eval.invalid")
        if min_value >= 0.0 and out == 0.0:
            out = 0.0
    return out


def _require_hex64(value: object, field: str) -> str:
    if type(value) is not str or HEX64_RE.fullmatch(value) is None:
        raise EvalError(
            f"{field} must be 64 lowercase hex characters, got {value!r}",
            code="eval.invalid",
        )
    return value


def _require_keys(data: object, expected: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise EvalError(
            f"{label} JSON must be an object, got {type(data).__name__}",
            code="eval.invalid",
        )
    keys = set(data)
    if keys != expected:
        raise EvalError(
            f"{label} JSON keys must be {sorted(expected)}; "
            f"missing {sorted(expected - keys)}, extra {sorted(keys - expected)}",
            code="eval.invalid",
        )
    return data


# --------------------------------------------------------------------------- HardwareEnv


_HW_KEYS = frozenset(
    {
        "python_version",
        "torch_version",
        "device",
        "platform",
        "machine",
        "cuda_version",
        "cudnn_version",
        "deterministic_algorithms",
        "allow_tf32_matmul",
        "allow_tf32_cudnn",
        "float32_matmul_precision",
        "fp16_reduced_precision",
        "bf16_reduced_precision",
        "dtype",
        "dtype_bits",
        "dtype_eps",
    }
)


@dataclass(frozen=True)
class HardwareEnv:
    """Hardware, runtime, and floating-point precision metadata for an evaluation run.

    Floating-point verification verdicts can flip across hardware, BLAS precision modes, and
    CUDA/cuDNN settings, so every contract verdict and evidence descriptor records this snapshot.
    """

    python_version: str
    torch_version: str
    device: str
    platform: str
    machine: str
    cuda_version: str | None = None
    cudnn_version: int | None = None
    deterministic_algorithms: bool = False
    allow_tf32_matmul: bool = False
    allow_tf32_cudnn: bool = False
    float32_matmul_precision: str = "highest"
    fp16_reduced_precision: bool = False
    bf16_reduced_precision: bool = False
    dtype: str | None = None
    dtype_bits: int | None = None
    dtype_eps: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.python_version, "HardwareEnv.python_version")
        _require_non_empty_str(self.torch_version, "HardwareEnv.torch_version")
        _require_non_empty_str(self.device, "HardwareEnv.device")
        _require_non_empty_str(self.platform, "HardwareEnv.platform")
        _require_non_empty_str(self.machine, "HardwareEnv.machine")
        if self.cuda_version is not None:
            _require_non_empty_str(self.cuda_version, "HardwareEnv.cuda_version")
        if self.cudnn_version is not None:
            _require_int(self.cudnn_version, "HardwareEnv.cudnn_version", min_value=0)
        _require_bool(self.deterministic_algorithms, "HardwareEnv.deterministic_algorithms")
        _require_bool(self.allow_tf32_matmul, "HardwareEnv.allow_tf32_matmul")
        _require_bool(self.allow_tf32_cudnn, "HardwareEnv.allow_tf32_cudnn")
        _require_non_empty_str(
            self.float32_matmul_precision, "HardwareEnv.float32_matmul_precision"
        )
        _require_bool(self.fp16_reduced_precision, "HardwareEnv.fp16_reduced_precision")
        _require_bool(self.bf16_reduced_precision, "HardwareEnv.bf16_reduced_precision")
        if self.dtype is not None:
            _require_non_empty_str(self.dtype, "HardwareEnv.dtype")
        if self.dtype_bits is not None:
            _require_int(self.dtype_bits, "HardwareEnv.dtype_bits", min_value=1)
        if self.dtype_eps is not None:
            eps = _require_real(
                self.dtype_eps, "HardwareEnv.dtype_eps", min_value=0.0, strict_min=True
            )
            object.__setattr__(self, "dtype_eps", eps)

    @classmethod
    def capture(
        cls,
        device: torch.device | str | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> HardwareEnv:
        """Capture the current Python/PyTorch hardware and precision environment."""
        if device is None:
            dev = torch.device("cpu")
        elif isinstance(device, torch.device | str):
            try:
                dev = torch.device(device)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise EvalError(f"invalid device {device!r}: {exc}", code="eval.invalid") from None
        else:
            raise EvalError(
                f"device must be a torch.device, str, or None, got {type(device).__name__}",
                code="eval.invalid",
            )
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise EvalError(
                f"dtype must be a torch.dtype or None, got {type(dtype).__name__}",
                code="eval.invalid",
            )

        cuda_active = dev.type == "cuda"
        cuda_ver = torch.version.cuda if cuda_active else None
        cudnn_ver: int | None = None
        if cuda_active and torch.backends.cudnn.is_available():  # type: ignore[no-untyped-call]
            raw_cudnn = torch.backends.cudnn.version()  # type: ignore[no-untyped-call]
            cudnn_ver = int(raw_cudnn) if raw_cudnn is not None else None

        dt_name: str | None = None
        dt_bits: int | None = None
        dt_eps: float | None = None
        if dtype is not None:
            try:
                dt_name = dtype_name(dtype)
            except ArahError as exc:
                raise EvalError(str(exc), code="eval.invalid") from None
            dt_bits = int(torch.empty((), dtype=dtype).element_size()) * 8
            if dtype.is_floating_point or dtype.is_complex:
                dt_eps = float(torch.finfo(dtype).eps)

        return cls(
            python_version=platform.python_version(),
            torch_version=str(torch.__version__),
            device=str(dev),
            platform=platform.platform(),
            machine=platform.machine() or sys.platform,
            cuda_version=cuda_ver,
            cudnn_version=cudnn_ver,
            deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
            allow_tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
            allow_tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
            float32_matmul_precision=str(torch.get_float32_matmul_precision()),
            fp16_reduced_precision=bool(
                getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False)
            ),
            bf16_reduced_precision=bool(
                getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False)
            ),
            dtype=dt_name,
            dtype_bits=dt_bits,
            dtype_eps=dt_eps,
        )

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "device": self.device,
            "platform": self.platform,
            "machine": self.machine,
            "cuda_version": self.cuda_version,
            "cudnn_version": self.cudnn_version,
            "deterministic_algorithms": self.deterministic_algorithms,
            "allow_tf32_matmul": self.allow_tf32_matmul,
            "allow_tf32_cudnn": self.allow_tf32_cudnn,
            "float32_matmul_precision": self.float32_matmul_precision,
            "fp16_reduced_precision": self.fp16_reduced_precision,
            "bf16_reduced_precision": self.bf16_reduced_precision,
            "dtype": self.dtype,
            "dtype_bits": self.dtype_bits,
            "dtype_eps": self.dtype_eps,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> HardwareEnv:
        """Strictly deserialize from a JSON object."""
        d = _require_keys(data, _HW_KEYS, "HardwareEnv")
        raw_eps = d["dtype_eps"]
        if raw_eps is not None and type(raw_eps) is not float:
            raise EvalError(
                f"HardwareEnv.dtype_eps must be a float or None in JSON, got {raw_eps!r}",
                code="eval.invalid",
            )
        return cls(
            python_version=d["python_version"],
            torch_version=d["torch_version"],
            device=d["device"],
            platform=d["platform"],
            machine=d["machine"],
            cuda_version=d["cuda_version"],
            cudnn_version=d["cudnn_version"],
            deterministic_algorithms=d["deterministic_algorithms"],
            allow_tf32_matmul=d["allow_tf32_matmul"],
            allow_tf32_cudnn=d["allow_tf32_cudnn"],
            float32_matmul_precision=d["float32_matmul_precision"],
            fp16_reduced_precision=d["fp16_reduced_precision"],
            bf16_reduced_precision=d["bf16_reduced_precision"],
            dtype=d["dtype"],
            dtype_bits=d["dtype_bits"],
            dtype_eps=raw_eps,
        )


# --------------------------------------------------------------------------- tol_for_dtype


def tol_for_dtype(
    dtype: torch.dtype,
    *,
    cond: float = 1.0,
    factor: float = 4.0,
) -> tuple[float, float]:
    """Principled ``(atol, rtol)`` derived from ``torch.finfo(dtype).eps`` and condition number.

    Computes ``tol = factor * finfo(dtype).eps * cond`` for both ``atol`` and ``rtol``.
    Refuses non-floating/non-complex dtypes, ``bool``, ``NaN``, ``Inf``, ``cond < 1.0``,
    or ``factor <= 0.0`` with :class:`~arah.errors.EvalError` (code ``"eval.invalid"``).
    """
    if not isinstance(dtype, torch.dtype):
        raise EvalError(
            f"dtype must be a torch.dtype, got {dtype!r}",
            code="eval.invalid",
        )
    if not (dtype.is_floating_point or dtype.is_complex):
        raise EvalError(
            f"tol_for_dtype requires a floating-point or complex dtype, got {dtype}",
            code="eval.invalid",
        )
    cond_f = _require_real(cond, "cond", min_value=1.0, strict_min=False)
    factor_f = _require_real(factor, "factor", min_value=0.0, strict_min=True)
    eps = float(torch.finfo(dtype).eps)
    tol = factor_f * eps * cond_f
    if not math.isfinite(tol) or tol <= 0.0:
        raise EvalError(
            f"computed tolerance overflowed or is invalid for dtype={dtype}, cond={cond_f}",
            code="eval.invalid",
        )
    return (tol, tol)


# ------------------------------------------------------------------ tensor bytes, digests, payloads


def _tensor_le_bytes(t: torch.Tensor) -> bytes:
    """Raw little-endian row-major bytes of ``t`` (resolving lazy conj/neg views)."""
    if sys.byteorder != "little":
        raise EvalError(
            f"bit-exact tensor serialization requires little-endian host, got {sys.byteorder}",
            code="eval.invalid",
        )
    x = t.detach().cpu()
    if x.is_conj():
        x = x.resolve_conj()
    if x.is_neg():
        x = x.resolve_neg()
    x = x.contiguous()
    if x.numel() == 0:
        return b""
    if x.dim() > 0 and x.stride(-1) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    if x.is_complex():
        x = torch.view_as_real(x)
    return bytes(memoryview(x.reshape(-1).view(torch.uint8).numpy()))


def _encode_payload_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        raw = _tensor_le_bytes(obj)
        return {
            "__arah_tensor__": True,
            "dtype": dtype_name(obj.dtype),
            "shape": list(obj.shape),
            "data_b64": base64.b64encode(raw).decode("ascii"),
        }
    if isinstance(obj, np.ndarray):
        return _encode_payload_obj(torch.from_numpy(np.ascontiguousarray(obj)))
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, tuple):
        return {"__arah_tuple__": [_encode_payload_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_payload_obj(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _encode_payload_obj(v) for k, v in obj.items()}
    return {"__arah_repr__": repr(obj)}


def _decode_payload_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__arah_tensor__") is True:
            if (
                not isinstance(obj.get("dtype"), str)
                or not isinstance(obj.get("shape"), list)
                or not isinstance(obj.get("data_b64"), str)
            ):
                raise EvalError(
                    "malformed tensor payload: requires str 'dtype', list 'shape', str 'data_b64'",
                    code="eval.invalid",
                )
            dt = dtype_from_name(obj["dtype"])
            raw_shape = obj["shape"]
            if any(type(d) is not int or d < 0 for d in raw_shape):
                raise EvalError(
                    f"malformed tensor payload shape: {raw_shape!r}",
                    code="eval.invalid",
                )
            shape = tuple(raw_shape)
            raw = base64.b64decode(obj["data_b64"].encode("ascii"), validate=True)
            expected_nbytes = math.prod(shape) * int(torch.empty((), dtype=dt).element_size())
            if len(raw) != expected_nbytes:
                raise EvalError(
                    f"malformed tensor payload byte length: expected {expected_nbytes}, "
                    f"got {len(raw)}",
                    code="eval.invalid",
                )
            if math.prod(shape) == 0:
                return torch.empty(shape, dtype=dt)
            u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            if dt.is_complex:
                real_dt = torch.float32 if dt == torch.complex64 else torch.float64
                return torch.view_as_complex(u8.view(real_dt).reshape(*shape, 2)).clone()
            return u8.view(dt).reshape(shape).clone()
        if "__arah_tuple__" in obj and len(obj) == 1:
            if not isinstance(obj["__arah_tuple__"], list):
                raise EvalError(
                    "malformed tuple payload: '__arah_tuple__' must be a list",
                    code="eval.invalid",
                )
            return tuple(_decode_payload_obj(x) for x in obj["__arah_tuple__"])
        if "__arah_repr__" in obj and len(obj) == 1:
            return obj["__arah_repr__"]
        return {k: _decode_payload_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_payload_obj(x) for x in obj]
    return obj


def _serialize_bounded_payload(obj: Any, max_payload_bytes: int) -> tuple[str | None, bool]:
    """Serialize ``obj`` to canonical JSON if within ``max_payload_bytes``; else truncate."""
    # Fast pre-check on raw tensor bytes to avoid base64-encoding gigabyte tensors
    raw_est = _estimate_raw_bytes(obj)
    if raw_est > max_payload_bytes:
        return None, True
    try:
        text = canonical_dumps(_encode_payload_obj(obj))
    except ArahError:
        return None, True
    if len(text.encode("utf-8")) > max_payload_bytes:
        return None, True
    return text, False


def _estimate_raw_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, tuple | list):
        return sum(_estimate_raw_bytes(x) for x in obj)
    if isinstance(obj, Mapping):
        return sum(_estimate_raw_bytes(v) for v in obj.values())
    return 0


def _item_digest(item: Any) -> str:
    """Canonical 64-char sha256 digest of a single evaluation input item."""
    if isinstance(item, torch.Tensor):
        return tensor_digest(item.detach())
    if isinstance(item, np.ndarray):
        return tensor_digest(torch.from_numpy(np.ascontiguousarray(item)))
    if item is None or isinstance(item, bool | int | float | str):
        return canonical_digest([_ITEM_HEADER, "scalar", item])
    if isinstance(item, tuple):
        return canonical_digest([_ITEM_HEADER, "tuple", [_item_digest(x) for x in item]])
    if isinstance(item, list):
        return canonical_digest([_ITEM_HEADER, "list", [_item_digest(x) for x in item]])
    if isinstance(item, Mapping):
        pairs = sorted(((str(k), _item_digest(v)) for k, v in item.items()), key=lambda p: p[0])
        return canonical_digest([_ITEM_HEADER, "mapping", pairs])
    raise EvalError(
        f"cannot canonically digest evaluation input of type {type(item).__name__}",
        code="eval.invalid",
    )


def inputs_digest(inputs: Sequence[Any]) -> str:
    """Compute the canonical 64-char sha256 digest of a sequence of evaluation inputs."""
    if isinstance(inputs, str | bytes | torch.Tensor) or not isinstance(inputs, Sequence):
        raise EvalError(
            f"inputs must be a sequence of input items, got {type(inputs).__name__}",
            code="eval.invalid",
            hint="wrap a single tensor as [x]",
        )
    if len(inputs) == 0:
        raise EvalError("inputs must be non-empty", code="eval.invalid")
    item_digests = [_item_digest(x) for x in inputs]
    h = hashlib.sha256()
    h.update(canonical_dumps([_INPUTS_HEADER, item_digests]).encode("utf-8"))
    return h.hexdigest()


def _summarize_value(val: Any) -> str:
    if val is None:
        return "None"
    if isinstance(val, torch.Tensor):
        dt = dtype_name(val.dtype) if val.dtype in _KNOWN_DTYPES else str(val.dtype)
        shape = tuple(val.shape)
        if val.numel() == 0:
            return f"Tensor(shape={shape}, dtype={dt}, empty)"
        x = val.detach()
        if x.is_complex():
            if x.is_conj():
                x = x.resolve_conj()
            if x.is_neg():
                x = x.resolve_neg()
            mag = x.to(torch.complex128).abs()
            finite = bool(torch.isfinite(mag).all().item())
            if finite:
                return (
                    f"Tensor(shape={shape}, dtype={dt}, "
                    f"min_abs={float(mag.min().item()):.6g}, max_abs={float(mag.max().item()):.6g})"
                )
            return f"Tensor(shape={shape}, dtype={dt}, non_finite=True)"
        if x.is_floating_point():
            finite = bool(torch.isfinite(x).all().item())
            if finite:
                x64 = x.to(torch.float64)
                return (
                    f"Tensor(shape={shape}, dtype={dt}, "
                    f"min={float(x64.min().item()):.6g}, max={float(x64.max().item()):.6g})"
                )
            n_nan = int(torch.isnan(x).sum().item())
            n_inf = int(torch.isinf(x).sum().item())
            return f"Tensor(shape={shape}, dtype={dt}, nan={n_nan}, inf={n_inf})"
        arr = x.cpu().numpy()
        if x.dtype == torch.bool:
            return (
                f"Tensor(shape={shape}, dtype={dt}, min={bool(arr.min())}, max={bool(arr.max())})"
            )
        return f"Tensor(shape={shape}, dtype={dt}, min={int(arr.min())}, max={int(arr.max())})"
    if isinstance(val, tuple):
        return "tuple(" + ", ".join(_summarize_value(v) for v in val[:4]) + ")"
    return f"{type(val).__name__}({val!r})"[:120]


_KNOWN_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.bool,
        torch.complex64,
        torch.complex128,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    }
)


# --------------------------------------------------------------------------- Counterexample


_CE_KEYS = frozenset(
    {
        "index",
        "reason",
        "inputs_digest",
        "expected_summary",
        "actual_summary",
        "max_abs_err",
        "max_rel_err",
        "tolerance",
        "dtype",
        "hardware_env",
        "payload",
        "payload_truncated",
        "max_payload_bytes",
    }
)


@dataclass(frozen=True)
class Counterexample:
    """Replayable failing witness for an evaluation contract."""

    index: int
    reason: str
    inputs_digest: str
    expected_summary: str
    actual_summary: str
    max_abs_err: float | None
    max_rel_err: float | None
    tolerance: tuple[float, float] | None
    dtype: str
    hardware_env: HardwareEnv
    payload: str | None = None
    payload_truncated: bool = False
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES

    def __post_init__(self) -> None:
        _require_int(self.index, "Counterexample.index", min_value=0)
        _require_non_empty_str(self.reason, "Counterexample.reason")
        _require_hex64(self.inputs_digest, "Counterexample.inputs_digest")
        _require_non_empty_str(self.expected_summary, "Counterexample.expected_summary")
        _require_non_empty_str(self.actual_summary, "Counterexample.actual_summary")
        if self.max_abs_err is not None:
            v = _require_real(
                self.max_abs_err,
                "Counterexample.max_abs_err",
                min_value=0.0,
                allow_non_finite=True,
            )
            object.__setattr__(self, "max_abs_err", v)
        if self.max_rel_err is not None:
            v = _require_real(
                self.max_rel_err,
                "Counterexample.max_rel_err",
                min_value=0.0,
                allow_non_finite=True,
            )
            object.__setattr__(self, "max_rel_err", v)
        if self.tolerance is not None:
            if not isinstance(self.tolerance, tuple) or len(self.tolerance) != 2:
                raise EvalError(
                    "Counterexample.tolerance must be a 2-tuple of floats or None",
                    code="eval.invalid",
                )
            t0 = _require_real(self.tolerance[0], "Counterexample.tolerance[0]", min_value=0.0)
            t1 = _require_real(self.tolerance[1], "Counterexample.tolerance[1]", min_value=0.0)
            object.__setattr__(self, "tolerance", (t0, t1))
        _require_non_empty_str(self.dtype, "Counterexample.dtype")
        if not isinstance(self.hardware_env, HardwareEnv):
            raise EvalError(
                "Counterexample.hardware_env must be a HardwareEnv",
                code="eval.invalid",
            )
        _require_bool(self.payload_truncated, "Counterexample.payload_truncated")
        _require_int(self.max_payload_bytes, "Counterexample.max_payload_bytes", min_value=1)
        if self.payload_truncated and self.payload is not None:
            raise EvalError(
                "Counterexample cannot have payload_truncated=True while payload is present",
                code="eval.invalid",
            )
        if self.payload is not None:
            if type(self.payload) is not str:
                raise EvalError("Counterexample.payload must be str or None", code="eval.invalid")
            if len(self.payload.encode("utf-8")) > self.max_payload_bytes:
                raise EvalError(
                    "Counterexample.payload exceeds max_payload_bytes",
                    code="eval.invalid",
                )

    def replay_input(self) -> Any:
        """Decode the bounded payload back into the exact bit-identical failing input."""
        if self.payload is None:
            raise EvalError(
                "counterexample payload is absent (truncated or omitted)",
                code="eval.invalid",
            )
        try:
            decoded = canonical_loads(self.payload)
            return _decode_payload_obj(decoded)
        except EvalError:
            raise
        except (
            ArahError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            UnicodeEncodeError,
        ) as exc:
            raise EvalError(f"invalid counterexample payload: {exc}", code="eval.invalid") from None

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "reason": self.reason,
            "inputs_digest": self.inputs_digest,
            "expected_summary": self.expected_summary,
            "actual_summary": self.actual_summary,
            "max_abs_err": self.max_abs_err,
            "max_rel_err": self.max_rel_err,
            "tolerance": None if self.tolerance is None else list(self.tolerance),
            "dtype": self.dtype,
            "hardware_env": self.hardware_env.to_json(),
            "payload": self.payload,
            "payload_truncated": self.payload_truncated,
            "max_payload_bytes": self.max_payload_bytes,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Counterexample:
        d = _require_keys(data, _CE_KEYS, "Counterexample")
        tol_raw = d["tolerance"]
        tol: tuple[float, float] | None
        if tol_raw is None:
            tol = None
        elif isinstance(tol_raw, list) and len(tol_raw) == 2:
            tol = (tol_raw[0], tol_raw[1])
        else:
            raise EvalError(
                "Counterexample.tolerance must be a 2-element list or null",
                code="eval.invalid",
            )
        return cls(
            index=d["index"],
            reason=d["reason"],
            inputs_digest=d["inputs_digest"],
            expected_summary=d["expected_summary"],
            actual_summary=d["actual_summary"],
            max_abs_err=d["max_abs_err"],
            max_rel_err=d["max_rel_err"],
            tolerance=tol,
            dtype=d["dtype"],
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            payload=d["payload"],
            payload_truncated=d["payload_truncated"],
            max_payload_bytes=d["max_payload_bytes"],
        )


# --------------------------------------------------------------------------- FiniteDomain


_DOMAIN_KEYS = frozenset({"name", "size", "description", "domain_digest"})


@dataclass(frozen=True)
class FiniteDomain:
    """Descriptor for an explicitly finite domain eligible for ``exhaustive`` evidence."""

    name: str
    size: int
    description: str = ""
    domain_digest: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "FiniteDomain.name")
        _require_int(self.size, "FiniteDomain.size", min_value=1)
        if type(self.description) is not str:
            raise EvalError("FiniteDomain.description must be a str", code="eval.invalid")
        if self.domain_digest is not None:
            _require_hex64(self.domain_digest, "FiniteDomain.domain_digest")

    @staticmethod
    def digest_of(elements: Sequence[Any]) -> str:
        """Order-independent canonical digest of a finite domain's distinct elements."""
        if isinstance(elements, str | bytes | torch.Tensor) or not isinstance(elements, Sequence):
            raise EvalError(
                "elements must be a non-empty sequence",
                code="eval.invalid",
            )
        if len(elements) == 0:
            raise EvalError("finite domain elements must be non-empty", code="eval.invalid")
        digests = [_item_digest(x) for x in elements]
        if len(set(digests)) != len(digests):
            raise EvalError(
                "finite domain elements contain duplicate items",
                code="eval.contract",
            )
        return canonical_digest([_DOMAIN_HEADER, sorted(digests)])

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "description": self.description,
            "domain_digest": self.domain_digest,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FiniteDomain:
        d = _require_keys(data, _DOMAIN_KEYS, "FiniteDomain")
        return cls(
            name=d["name"],
            size=d["size"],
            description=d["description"],
            domain_digest=d["domain_digest"],
        )


# --------------------------------------------------------------------------- Contracts


@runtime_checkable
class Contract(Protocol):
    """Protocol satisfied by every evaluation contract."""

    @property
    def name(self) -> str: ...


@dataclass(frozen=True)
class ShapeDtypeContract:
    """Checks output shape (``None`` wildcard per dim), dtype, non-None, and finiteness."""

    name: str
    expected_shape: tuple[int | None, ...] | None
    expected_dtype: torch.dtype | None
    allow_none: bool = False
    finite_only: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "ShapeDtypeContract.name")
        if self.expected_shape is not None:
            if not isinstance(self.expected_shape, tuple):
                raise EvalError(
                    "ShapeDtypeContract.expected_shape must be a tuple of int|None or None",
                    code="eval.invalid",
                )
            for dim in self.expected_shape:
                if dim is not None:
                    _require_int(dim, "ShapeDtypeContract.expected_shape entry", min_value=0)
        if self.expected_dtype is not None and not isinstance(self.expected_dtype, torch.dtype):
            raise EvalError(
                "ShapeDtypeContract.expected_dtype must be a torch.dtype or None",
                code="eval.invalid",
            )
        _require_bool(self.allow_none, "ShapeDtypeContract.allow_none")
        _require_bool(self.finite_only, "ShapeDtypeContract.finite_only")


def _validate_numeric_contract_fields(
    name: object,
    atol: object,
    rtol: object,
    cond: object,
    exact: object,
    cls_name: str,
) -> tuple[float | None, float | None, float, bool]:
    _require_non_empty_str(name, f"{cls_name}.name")
    exact_b = _require_bool(exact, f"{cls_name}.exact")
    cond_f = _require_real(cond, f"{cls_name}.cond", min_value=1.0)
    atol_f = None if atol is None else _require_real(atol, f"{cls_name}.atol", min_value=0.0)
    rtol_f = None if rtol is None else _require_real(rtol, f"{cls_name}.rtol", min_value=0.0)
    if exact_b and (atol_f is not None or rtol_f is not None):
        raise EvalError(
            f"{cls_name}: atol/rtol cannot be specified when exact=True",
            code="eval.invalid",
        )
    return atol_f, rtol_f, cond_f, exact_b


@dataclass(frozen=True)
class InvarianceContract:
    """Checks ``f(T(x)) == f(x)`` (bit-exact when ``exact=True``, else dtype/cond tolerance)."""

    name: str
    transform: Callable[[Any], Any]
    atol: float | None = None
    rtol: float | None = None
    cond: float = 1.0
    exact: bool = False

    def __post_init__(self) -> None:
        if not callable(self.transform):
            raise EvalError("InvarianceContract.transform must be callable", code="eval.invalid")
        atol_f, rtol_f, cond_f, _ = _validate_numeric_contract_fields(
            self.name, self.atol, self.rtol, self.cond, self.exact, "InvarianceContract"
        )
        object.__setattr__(self, "atol", atol_f)
        object.__setattr__(self, "rtol", rtol_f)
        object.__setattr__(self, "cond", cond_f)


@dataclass(frozen=True)
class EquivarianceContract:
    """Checks ``f(T_in(x)) == T_out(f(x))``."""

    name: str
    input_transform: Callable[[Any], Any]
    output_transform: Callable[[Any], Any]
    atol: float | None = None
    rtol: float | None = None
    cond: float = 1.0
    exact: bool = False

    def __post_init__(self) -> None:
        if not callable(self.input_transform):
            raise EvalError(
                "EquivarianceContract.input_transform must be callable", code="eval.invalid"
            )
        if not callable(self.output_transform):
            raise EvalError(
                "EquivarianceContract.output_transform must be callable", code="eval.invalid"
            )
        atol_f, rtol_f, cond_f, _ = _validate_numeric_contract_fields(
            self.name, self.atol, self.rtol, self.cond, self.exact, "EquivarianceContract"
        )
        object.__setattr__(self, "atol", atol_f)
        object.__setattr__(self, "rtol", rtol_f)
        object.__setattr__(self, "cond", cond_f)


@dataclass(frozen=True)
class IdentityContract:
    """Checks ``f(x)`` against an independent ``reference(x)``."""

    name: str
    reference: Callable[[Any], Any]
    atol: float | None = None
    rtol: float | None = None
    cond: float = 1.0
    exact: bool = False

    def __post_init__(self) -> None:
        if not callable(self.reference):
            raise EvalError("IdentityContract.reference must be callable", code="eval.invalid")
        atol_f, rtol_f, cond_f, _ = _validate_numeric_contract_fields(
            self.name, self.atol, self.rtol, self.cond, self.exact, "IdentityContract"
        )
        object.__setattr__(self, "atol", atol_f)
        object.__setattr__(self, "rtol", rtol_f)
        object.__setattr__(self, "cond", cond_f)


@dataclass(frozen=True)
class StabilityContract:
    """Checks local Lipschitz stability ``||f(x + delta) - f(x)|| <= L * ||delta||``."""

    name: str
    eps: float
    lipschitz_bound: float
    norm: NormKind = "l2"
    seed: int = 0
    n_perturb: int = 8

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "StabilityContract.name")
        eps_f = _require_real(self.eps, "StabilityContract.eps", min_value=0.0, strict_min=True)
        lip_f = _require_real(
            self.lipschitz_bound, "StabilityContract.lipschitz_bound", min_value=0.0
        )
        if self.norm not in _STABILITY_NORMS:
            raise EvalError(
                f"StabilityContract.norm must be one of {sorted(_STABILITY_NORMS)}, "
                f"got {self.norm!r}",
                code="eval.invalid",
            )
        _require_int(self.seed, "StabilityContract.seed")
        _require_int(self.n_perturb, "StabilityContract.n_perturb", min_value=1)
        object.__setattr__(self, "eps", eps_f)
        object.__setattr__(self, "lipschitz_bound", lip_f)


SupportedContract = (
    ShapeDtypeContract
    | InvarianceContract
    | EquivarianceContract
    | IdentityContract
    | StabilityContract
)


# --------------------------------------------------------------------------- ContractVerdict


_VERDICT_TOKEN = object()
_ALLOW_SEALED_VERDICT: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_eval_allow_sealed_verdict", default=None
)

_VERDICT_KEYS = frozenset(
    {
        "contract_name",
        "passed",
        "evidence_kind",
        "n_checked",
        "max_abs_err",
        "max_rel_err",
        "tolerance",
        "counterexample",
        "hardware_env",
        "inputs_digest",
    }
)


@dataclass(frozen=True)
class ContractVerdict:
    """Structured, canonical-JSON-serializable outcome of :func:`check_contract`."""

    contract_name: str
    passed: bool
    evidence_kind: EvidenceKind
    n_checked: int
    max_abs_err: float
    max_rel_err: float
    tolerance: tuple[float, float] | None
    counterexample: Counterexample | None
    hardware_env: HardwareEnv
    inputs_digest: str
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.contract_name, "ContractVerdict.contract_name")
        _require_bool(self.passed, "ContractVerdict.passed")
        if isinstance(self.evidence_kind, EvidenceKind):
            ek = self.evidence_kind
        elif isinstance(self.evidence_kind, str):
            try:
                ek = EvidenceKind(self.evidence_kind)
            except ValueError:
                raise EvalError(
                    f"ContractVerdict.evidence_kind must be one of "
                    f"{[m.value for m in EvidenceKind]}, got {self.evidence_kind!r}",
                    code="eval.invalid",
                ) from None
        else:
            raise EvalError(
                f"ContractVerdict.evidence_kind must be EvidenceKind, got {self.evidence_kind!r}",
                code="eval.invalid",
            )
        object.__setattr__(self, "evidence_kind", ek)
        _require_int(self.n_checked, "ContractVerdict.n_checked", min_value=1)
        mae = _require_real(
            self.max_abs_err, "ContractVerdict.max_abs_err", min_value=0.0, allow_non_finite=True
        )
        mre = _require_real(
            self.max_rel_err, "ContractVerdict.max_rel_err", min_value=0.0, allow_non_finite=True
        )
        if self.passed:
            if not math.isfinite(mae):
                raise EvalError(
                    f"ContractVerdict with passed=True requires finite max_abs_err, got {mae!r}",
                    code="eval.invalid",
                )
            if math.isnan(mre):
                raise EvalError(
                    f"ContractVerdict with passed=True cannot have NaN max_rel_err, got {mre!r}",
                    code="eval.invalid",
                )
        object.__setattr__(self, "max_abs_err", mae)
        object.__setattr__(self, "max_rel_err", mre)
        if self.tolerance is not None:
            if not isinstance(self.tolerance, tuple) or len(self.tolerance) != 2:
                raise EvalError(
                    "ContractVerdict.tolerance must be a 2-tuple of floats or None",
                    code="eval.invalid",
                )
            t0 = _require_real(self.tolerance[0], "ContractVerdict.tolerance[0]", min_value=0.0)
            t1 = _require_real(self.tolerance[1], "ContractVerdict.tolerance[1]", min_value=0.0)
            object.__setattr__(self, "tolerance", (t0, t1))
        if self.counterexample is not None and not isinstance(self.counterexample, Counterexample):
            raise EvalError(
                "ContractVerdict.counterexample must be Counterexample or None",
                code="eval.invalid",
            )
        if self.passed and self.counterexample is not None:
            raise EvalError(
                "ContractVerdict with passed=True cannot carry a counterexample",
                code="eval.invalid",
            )
        if not self.passed and self.counterexample is None:
            raise EvalError(
                "ContractVerdict with passed=False must carry a counterexample",
                code="eval.invalid",
            )
        if not isinstance(self.hardware_env, HardwareEnv):
            raise EvalError(
                "ContractVerdict.hardware_env must be a HardwareEnv",
                code="eval.invalid",
            )
        _require_hex64(self.inputs_digest, "ContractVerdict.inputs_digest")
        if _ALLOW_SEALED_VERDICT.get() is _VERDICT_TOKEN:
            object.__setattr__(self, "_verified_token", _VERDICT_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    @classmethod
    def _from_verified(
        cls,
        *,
        contract_name: str,
        passed: bool,
        evidence_kind: EvidenceKind,
        n_checked: int,
        max_abs_err: float,
        max_rel_err: float,
        tolerance: tuple[float, float] | None,
        counterexample: Counterexample | None,
        hardware_env: HardwareEnv,
        inputs_digest: str,
        token: object,
    ) -> ContractVerdict:
        """Build a verifier-sealed verdict (reserved for verifiers holding ``_VERDICT_TOKEN``)."""
        if token is not _VERDICT_TOKEN:
            raise EvalError(
                "_from_verified requires the verifier token; verdicts are not self-sealable",
                code="eval.invalid",
            )
        reset = _ALLOW_SEALED_VERDICT.set(_VERDICT_TOKEN)
        try:
            return cls(
                contract_name=contract_name,
                passed=passed,
                evidence_kind=evidence_kind,
                n_checked=n_checked,
                max_abs_err=max_abs_err,
                max_rel_err=max_rel_err,
                tolerance=tolerance,
                counterexample=counterexample,
                hardware_env=hardware_env,
                inputs_digest=inputs_digest,
            )
        finally:
            _ALLOW_SEALED_VERDICT.reset(reset)

    def to_json(self) -> dict[str, Any]:
        return {
            "contract_name": self.contract_name,
            "passed": self.passed,
            "evidence_kind": self.evidence_kind.value,
            "n_checked": self.n_checked,
            "max_abs_err": self.max_abs_err,
            "max_rel_err": self.max_rel_err,
            "tolerance": None if self.tolerance is None else list(self.tolerance),
            "counterexample": None
            if self.counterexample is None
            else self.counterexample.to_json(),
            "hardware_env": self.hardware_env.to_json(),
            "inputs_digest": self.inputs_digest,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ContractVerdict:
        d = _require_keys(data, _VERDICT_KEYS, "ContractVerdict")
        tol_raw = d["tolerance"]
        tol: tuple[float, float] | None
        if tol_raw is None:
            tol = None
        elif isinstance(tol_raw, list) and len(tol_raw) == 2:
            tol = (tol_raw[0], tol_raw[1])
        else:
            raise EvalError(
                "ContractVerdict.tolerance must be a 2-element list or null",
                code="eval.invalid",
            )
        ce_raw = d["counterexample"]
        ce = None if ce_raw is None else Counterexample.from_json(ce_raw)
        return cls(
            contract_name=d["contract_name"],
            passed=d["passed"],
            evidence_kind=d["evidence_kind"],
            n_checked=d["n_checked"],
            max_abs_err=d["max_abs_err"],
            max_rel_err=d["max_rel_err"],
            tolerance=tol,
            counterexample=ce,
            hardware_env=HardwareEnv.from_json(d["hardware_env"]),
            inputs_digest=d["inputs_digest"],
        )


# --------------------------------------------------------------------------- comparison engine


@dataclass(frozen=True)
class _CompareOutcome:
    passed: bool
    reason: str
    max_abs_err: float
    max_rel_err: float
    tolerance: tuple[float, float] | None
    dtype: str


def _resolve_complex_real(t: torch.Tensor) -> torch.Tensor:
    x = t.detach()
    if x.is_conj():
        x = x.resolve_conj()
    if x.is_neg():
        x = x.resolve_neg()
    return torch.view_as_real(x)


def _is_finite_tensor(t: torch.Tensor) -> bool:
    if t.is_complex():
        return bool(torch.isfinite(_resolve_complex_real(t)).all().item())
    if t.is_floating_point():
        return bool(torch.isfinite(t.detach()).all().item())
    return True


def _has_nan_tensor(t: torch.Tensor) -> bool:
    if t.is_complex():
        return bool(torch.isnan(_resolve_complex_real(t)).any().item())
    if t.is_floating_point():
        return bool(torch.isnan(t.detach()).any().item())
    return False


def _resolve_tolerance(
    actual_dtype: torch.dtype,
    expected_dtype: torch.dtype,
    atol: float | None,
    rtol: float | None,
    cond: float,
) -> tuple[float, float]:
    float_dtypes = [
        dt for dt in (actual_dtype, expected_dtype) if dt.is_floating_point or dt.is_complex
    ]
    if float_dtypes:
        coarsest = max(float_dtypes, key=lambda dt: float(torch.finfo(dt).eps))
        default_atol, default_rtol = tol_for_dtype(coarsest, cond=cond)
    else:
        default_atol, default_rtol = (0.0, 0.0)
    return (
        default_atol if atol is None else atol,
        default_rtol if rtol is None else rtol,
    )


def _is_int_or_bool_tensor(t: torch.Tensor) -> bool:
    return not (t.is_floating_point() or t.is_complex())


def _exact_int_errors_and_check(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> tuple[float, float, bool]:
    """Compute exact integer/bool errors without float64 precision loss."""
    a_np = actual.detach().cpu().numpy().reshape(-1)
    e_np = expected.detach().cpu().numpy().reshape(-1)
    if a_np.size == 0:
        return 0.0, 0.0, True

    a_is_u64 = a_np.dtype == np.uint64
    e_is_u64 = e_np.dtype == np.uint64
    a_is_signed = np.issubdtype(a_np.dtype, np.signedinteger)
    e_is_signed = np.issubdtype(e_np.dtype, np.signedinteger)

    if (a_is_u64 and e_is_signed) or (e_is_u64 and a_is_signed):
        max_diff_int = 0
        max_rel = 0.0
        ok = True
        for av, ev in zip(a_np.reshape(-1).tolist(), e_np.reshape(-1).tolist(), strict=True):
            d = abs(int(av) - int(ev))
            ea = abs(int(ev))
            if d > max_diff_int:
                max_diff_int = d
            if ea == 0:
                if d > 0:
                    max_rel = float("inf")
            else:
                rel = d / ea
                if rel > max_rel:
                    max_rel = rel
            if ok:
                if atol == 0.0 and rtol == 0.0:
                    if d != 0:
                        ok = False
                else:
                    thresh = atol + rtol * float(ea)
                    if math.isnan(thresh) or (math.isfinite(thresh) and d > math.floor(thresh)):
                        ok = False
        return float(max_diff_int), max_rel, ok

    if a_is_u64 or e_is_u64:
        au = a_np.astype(np.uint64, copy=False)
        eu = e_np.astype(np.uint64, copy=False)
        diff_u64 = np.maximum(au, eu) - np.minimum(au, eu)
        e_abs_u64 = eu
    else:
        ai = a_np.astype(np.int64, copy=False)
        ei = e_np.astype(np.int64, copy=False)
        hi = np.maximum(ai, ei)
        lo = np.minimum(ai, ei)
        with np.errstate(over="ignore"):
            diff_u64 = hi.view(np.uint64) - lo.view(np.uint64)
            e_abs_u64 = np.where(ei >= 0, ei.view(np.uint64), np.uint64(0) - ei.view(np.uint64))

    max_diff_int = int(diff_u64.max())
    max_abs = float(max_diff_int)

    zero_mask = e_abs_u64 == 0
    nonzero_mask = ~zero_mask
    max_rel = 0.0
    if bool(nonzero_mask.any()):
        rels = diff_u64[nonzero_mask].astype(np.float64) / e_abs_u64[nonzero_mask].astype(
            np.float64
        )
        max_rel = float(rels.max())
    if bool((zero_mask & (diff_u64 > 0)).any()):
        max_rel = float("inf")

    if atol == 0.0 and rtol == 0.0:
        ok = max_diff_int == 0
    elif max_diff_int < (1 << 53):
        thresh_arr = atol + rtol * e_abs_u64.astype(np.float64)
        ok = bool((diff_u64.astype(np.float64) <= thresh_arr).all())
    else:
        ok = True
        for d_val, ea_val in zip(
            diff_u64.reshape(-1).tolist(), e_abs_u64.reshape(-1).tolist(), strict=True
        ):
            thresh_f = atol + rtol * float(ea_val)
            if math.isnan(thresh_f) or (math.isfinite(thresh_f) and d_val > math.floor(thresh_f)):
                ok = False
                break

    return max_abs, max_rel, ok


def _compute_errors(
    actual: torch.Tensor, expected: torch.Tensor
) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """Return ``(max_abs_err, max_rel_err, abs_diff_f64, expected_abs_f64)``."""
    a = actual.detach().cpu()
    e = expected.detach().cpu()
    if a.numel() == 0:
        z = torch.zeros(0, dtype=torch.float64)
        return 0.0, 0.0, z, z
    if a.is_complex() or e.is_complex():
        a128 = a.to(torch.complex128)
        e128 = e.to(torch.complex128)
        abs_diff = (a128 - e128).abs()
        e_abs = e128.abs()
    else:
        a64 = a.to(torch.float64)
        e64 = e.to(torch.float64)
        abs_diff = (a64 - e64).abs()
        e_abs = e64.abs()
    max_abs = float(abs_diff.max().item())
    zero_mask = e_abs == 0
    nonzero_mask = ~zero_mask
    max_rel = 0.0
    if bool(nonzero_mask.any().item()):
        max_rel = float((abs_diff[nonzero_mask] / e_abs[nonzero_mask]).max().item())
    if bool((zero_mask & (abs_diff > 0)).any().item()):
        max_rel = float("inf")
    return max_abs, max_rel, abs_diff, e_abs


def _compare_tensors(
    actual: Any,
    expected: Any,
    *,
    atol: float | None,
    rtol: float | None,
    cond: float,
    exact: bool,
) -> _CompareOutcome:
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return _CompareOutcome(
            passed=False,
            reason="type_mismatch",
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            tolerance=(0.0, 0.0) if exact else None,
            dtype="unknown",
        )
    dt_str = dtype_name(actual.dtype) if actual.dtype in _KNOWN_DTYPES else str(actual.dtype)
    if actual.shape != expected.shape:
        return _CompareOutcome(
            passed=False,
            reason="shape_mismatch",
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            tolerance=(0.0, 0.0) if exact else None,
            dtype=dt_str,
        )
    if exact and actual.dtype != expected.dtype:
        return _CompareOutcome(
            passed=False,
            reason="dtype_mismatch",
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            tolerance=(0.0, 0.0),
            dtype=dt_str,
        )
    # Strict non-finite rejection: NaN or Inf NEVER passes, even if both sides match!
    if not _is_finite_tensor(actual) or not _is_finite_tensor(expected):
        err_val = (
            float("nan") if (_has_nan_tensor(actual) or _has_nan_tensor(expected)) else float("inf")
        )
        tol = (
            (0.0, 0.0)
            if exact
            else _resolve_tolerance(actual.dtype, expected.dtype, atol, rtol, cond)
        )
        return _CompareOutcome(
            passed=False,
            reason="non_finite_output",
            max_abs_err=err_val,
            max_rel_err=err_val,
            tolerance=tol,
            dtype=dt_str,
        )

    both_int_or_bool = _is_int_or_bool_tensor(actual) and _is_int_or_bool_tensor(expected)
    eff_atol, eff_rtol = (
        (0.0, 0.0) if exact else _resolve_tolerance(actual.dtype, expected.dtype, atol, rtol, cond)
    )

    if both_int_or_bool:
        max_abs, max_rel, ok = _exact_int_errors_and_check(
            actual, expected, atol=eff_atol, rtol=eff_rtol
        )
    else:
        max_abs, max_rel, abs_diff, e_abs = _compute_errors(actual, expected)
        if actual.numel() == 0:
            ok = True
        else:
            ok = bool((abs_diff <= (eff_atol + eff_rtol * e_abs)).all().item())

    if exact:
        same_bits = _tensor_le_bytes(actual) == _tensor_le_bytes(expected)
        if same_bits:
            return _CompareOutcome(
                passed=True,
                reason="ok",
                max_abs_err=0.0,
                max_rel_err=0.0,
                tolerance=(0.0, 0.0),
                dtype=dt_str,
            )
        is_fp_or_complex = actual.is_floating_point() or actual.is_complex()
        reason = "signed_zero_mismatch" if (is_fp_or_complex and max_abs == 0.0) else "bit_mismatch"
        return _CompareOutcome(
            passed=False,
            reason=reason,
            max_abs_err=max_abs,
            max_rel_err=max_rel,
            tolerance=(0.0, 0.0),
            dtype=dt_str,
        )

    return _CompareOutcome(
        passed=ok,
        reason="ok" if ok else "tolerance_exceeded",
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        tolerance=(eff_atol, eff_rtol),
        dtype=dt_str,
    )


def _tensor_norm_f64(t: torch.Tensor, norm: NormKind) -> float:
    x = t.detach().cpu()
    if x.numel() == 0:
        return 0.0
    if x.is_complex():
        if x.is_conj():
            x = x.resolve_conj()
        if x.is_neg():
            x = x.resolve_neg()
        c128 = x.to(torch.complex128).reshape(-1)
        if norm == "l2":
            return float(
                torch.linalg.vector_norm(torch.view_as_real(c128).reshape(-1), ord=2).item()
            )
        mag = c128.abs()
        if norm == "linf":
            return float(mag.max().item())
        return float(mag.sum().item())
    x64 = x.to(torch.float64).reshape(-1)
    if norm == "l2":
        return float(torch.linalg.vector_norm(x64, ord=2).item())
    if norm == "linf":
        return float(x64.abs().max().item())
    return float(x64.abs().sum().item())


def _tensor_diff_norm_f64(a: torch.Tensor, b: torch.Tensor, norm: NormKind) -> float:
    """Compute ``||a - b||_norm`` in float64/complex128 or exact integer difference."""
    if a.numel() == 0:
        return 0.0
    if a.is_complex() or b.is_complex():
        ac = a.detach().cpu()
        bc = b.detach().cpu()
        if ac.is_conj():
            ac = ac.resolve_conj()
        if ac.is_neg():
            ac = ac.resolve_neg()
        if bc.is_conj():
            bc = bc.resolve_conj()
        if bc.is_neg():
            bc = bc.resolve_neg()
        return _tensor_norm_f64(ac.to(torch.complex128) - bc.to(torch.complex128), norm)
    if a.is_floating_point() or b.is_floating_point():
        return _tensor_norm_f64(
            a.detach().cpu().to(torch.float64) - b.detach().cpu().to(torch.float64), norm
        )
    # Exact integer differences without float64 precision loss or uint64 underflow
    a_np = a.detach().cpu().numpy().reshape(-1)
    b_np = b.detach().cpu().numpy().reshape(-1)
    a_u64 = a_np.dtype == np.uint64
    b_u64 = b_np.dtype == np.uint64
    a_signed = np.issubdtype(a_np.dtype, np.signedinteger)
    b_signed = np.issubdtype(b_np.dtype, np.signedinteger)
    if (a_u64 and b_signed) or (b_u64 and a_signed):
        diffs = [
            float(abs(int(av) - int(bv)))
            for av, bv in zip(a_np.tolist(), b_np.tolist(), strict=True)
        ]
        return _tensor_norm_f64(torch.tensor(diffs, dtype=torch.float64), norm)
    if a_u64 or b_u64:
        au = a_np.astype(np.uint64, copy=False)
        bu = b_np.astype(np.uint64, copy=False)
        diff_u64 = np.maximum(au, bu) - np.minimum(au, bu)
    else:
        ai = a_np.astype(np.int64, copy=False)
        bi = b_np.astype(np.int64, copy=False)
        with np.errstate(over="ignore"):
            diff_u64 = np.maximum(ai, bi).view(np.uint64) - np.minimum(ai, bi).view(np.uint64)
    return _tensor_norm_f64(torch.from_numpy(np.asarray(diff_u64, dtype=np.float64)), norm)


def _combine_err(current: float, new: float) -> float:
    if math.isnan(current) or math.isnan(new):
        return float("nan")
    return max(current, new)


def _infer_env(
    model: Callable[[Any], Any],
    inputs: Sequence[Any],
) -> HardwareEnv:
    dev: torch.device | None = None
    dt: torch.dtype | None = None
    if isinstance(model, nn.Module):
        for p in model.parameters():
            dev = p.device
            dt = p.dtype
            break
    if dev is None:
        for item in inputs:
            if isinstance(item, torch.Tensor):
                dev = item.device
                dt = item.dtype
                break
    return HardwareEnv.capture(device=dev or "cpu", dtype=dt)


# --------------------------------------------------------------------------- check_contract


def check_contract(
    model: Callable[[Any], Any],
    contract: SupportedContract,
    inputs: Sequence[Any],
    *,
    exact_domain: FiniteDomain | None = None,
    exhaustive: bool = False,
    hardware_env: HardwareEnv | None = None,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> ContractVerdict:
    """Evaluate ``contract`` on ``model`` over ``inputs`` under :func:`torch.no_grad`.

    Sets ``evidence_kind=EvidenceKind.exhaustive`` ONLY when ``exhaustive=True`` AND
    ``exact_domain`` is a valid :class:`FiniteDomain` whose ``size == len(inputs)``, with
    zero duplicate inputs (and matching ``domain_digest`` if supplied). Any attempt to claim
    ``exhaustive=True`` without meeting all of those conditions raises
    :class:`~arah.errors.EvalError` (code ``"eval.contract"``).
    """
    if not callable(model):
        raise EvalError(f"model must be callable, got {type(model).__name__}", code="eval.invalid")
    if not isinstance(
        contract,
        (
            ShapeDtypeContract,
            InvarianceContract,
            EquivarianceContract,
            IdentityContract,
            StabilityContract,
        ),
    ):
        raise EvalError(
            f"unsupported contract type {type(contract).__name__}",
            code="eval.invalid",
        )
    if isinstance(inputs, str | bytes | torch.Tensor) or not isinstance(inputs, Sequence):
        raise EvalError(
            f"inputs must be a sequence of inputs, got {type(inputs).__name__}",
            code="eval.invalid",
            hint="wrap a single tensor as [x]",
        )
    if len(inputs) == 0:
        raise EvalError("inputs must be non-empty", code="eval.invalid")
    _require_bool(exhaustive, "exhaustive")
    _require_int(max_payload_bytes, "max_payload_bytes", min_value=1)
    if exact_domain is not None and not isinstance(exact_domain, FiniteDomain):
        raise EvalError(
            f"exact_domain must be a FiniteDomain or None, got {type(exact_domain).__name__}",
            code="eval.invalid",
        )
    if hardware_env is not None and not isinstance(hardware_env, HardwareEnv):
        raise EvalError(
            f"hardware_env must be a HardwareEnv or None, got {type(hardware_env).__name__}",
            code="eval.invalid",
        )

    item_digests = [_item_digest(x) for x in inputs]
    overall_inputs_digest = hashlib.sha256(
        canonical_dumps([_INPUTS_HEADER, item_digests]).encode("utf-8")
    ).hexdigest()

    # Anti-fake-exhaustive gate
    if exhaustive:
        if isinstance(contract, StabilityContract):
            raise EvalError(
                "exhaustive=True is not supported for StabilityContract "
                "(perturbation sampling is inherently finite/sampled)",
                code="eval.contract",
            )
        if exact_domain is None:
            raise EvalError(
                "exhaustive=True requires a valid FiniteDomain in exact_domain",
                code="eval.contract",
            )
        if len(inputs) != exact_domain.size:
            raise EvalError(
                f"exhaustive=True requires len(inputs) == exact_domain.size "
                f"({exact_domain.size}), got {len(inputs)}",
                code="eval.contract",
            )
        if len(set(item_digests)) != len(inputs):
            raise EvalError(
                "exhaustive=True refused: inputs contain duplicate elements",
                code="eval.contract",
            )
        if exact_domain.domain_digest is not None:
            actual_dom_digest = canonical_digest([_DOMAIN_HEADER, sorted(item_digests)])
            if actual_dom_digest != exact_domain.domain_digest:
                raise EvalError(
                    "exhaustive=True refused: inputs do not match exact_domain.domain_digest",
                    code="eval.contract",
                )
        evidence_kind = EvidenceKind.exhaustive
    else:
        if exact_domain is not None:
            raise EvalError(
                "exact_domain was supplied with exhaustive=False; "
                "set exhaustive=True or omit exact_domain",
                code="eval.contract",
            )
        evidence_kind = EvidenceKind.sampled

    env = hardware_env if hardware_env is not None else _infer_env(model, inputs)

    passed = True
    max_abs = 0.0
    max_rel = 0.0
    recorded_tol: tuple[float, float] | None = None
    first_ce: Counterexample | None = None

    with torch.no_grad():
        for idx, x in enumerate(inputs):
            if isinstance(contract, ShapeDtypeContract):
                out = model(x)
                step_ok, reason, expected_desc, dt_str, step_abs = _check_shape_dtype(out, contract)
                step_rel = step_abs
                step_tol: tuple[float, float] | None = None
                actual_desc = _summarize_value(out)
            elif isinstance(contract, InvarianceContract):
                y = model(x)
                y_t = model(contract.transform(x))
                outcome = _compare_tensors(
                    y_t,
                    y,
                    atol=contract.atol,
                    rtol=contract.rtol,
                    cond=contract.cond,
                    exact=contract.exact,
                )
                step_ok = outcome.passed
                reason = outcome.reason
                step_abs = outcome.max_abs_err
                step_rel = outcome.max_rel_err
                step_tol = outcome.tolerance
                dt_str = outcome.dtype
                expected_desc = _summarize_value(y)
                actual_desc = _summarize_value(y_t)
            elif isinstance(contract, EquivarianceContract):
                y_expected = contract.output_transform(model(x))
                y_actual = model(contract.input_transform(x))
                outcome = _compare_tensors(
                    y_actual,
                    y_expected,
                    atol=contract.atol,
                    rtol=contract.rtol,
                    cond=contract.cond,
                    exact=contract.exact,
                )
                step_ok = outcome.passed
                reason = outcome.reason
                step_abs = outcome.max_abs_err
                step_rel = outcome.max_rel_err
                step_tol = outcome.tolerance
                dt_str = outcome.dtype
                expected_desc = _summarize_value(y_expected)
                actual_desc = _summarize_value(y_actual)
            elif isinstance(contract, IdentityContract):
                y_expected = contract.reference(x)
                y_actual = model(x)
                outcome = _compare_tensors(
                    y_actual,
                    y_expected,
                    atol=contract.atol,
                    rtol=contract.rtol,
                    cond=contract.cond,
                    exact=contract.exact,
                )
                step_ok = outcome.passed
                reason = outcome.reason
                step_abs = outcome.max_abs_err
                step_rel = outcome.max_rel_err
                step_tol = outcome.tolerance
                dt_str = outcome.dtype
                expected_desc = _summarize_value(y_expected)
                actual_desc = _summarize_value(y_actual)
            else:
                step_ok, reason, step_abs, step_rel, expected_desc, actual_desc, dt_str = (
                    _check_stability(model, x, contract, idx)
                )
                step_tol = (contract.lipschitz_bound, contract.eps)

            max_abs = _combine_err(max_abs, step_abs)
            max_rel = _combine_err(max_rel, step_rel)
            if step_tol is not None:
                recorded_tol = step_tol

            if not step_ok:
                passed = False
                if first_ce is None:
                    payload, truncated = _serialize_bounded_payload(x, max_payload_bytes)
                    first_ce = Counterexample(
                        index=idx,
                        reason=reason,
                        inputs_digest=item_digests[idx],
                        expected_summary=expected_desc,
                        actual_summary=actual_desc,
                        max_abs_err=step_abs,
                        max_rel_err=step_rel,
                        tolerance=step_tol,
                        dtype=dt_str,
                        hardware_env=env,
                        payload=payload,
                        payload_truncated=truncated,
                        max_payload_bytes=max_payload_bytes,
                    )

    return ContractVerdict._from_verified(
        contract_name=contract.name,
        passed=passed,
        evidence_kind=evidence_kind,
        n_checked=len(inputs),
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        tolerance=recorded_tol,
        counterexample=first_ce,
        hardware_env=env,
        inputs_digest=overall_inputs_digest,
        token=_VERDICT_TOKEN,
    )


def _check_shape_dtype(out: Any, contract: ShapeDtypeContract) -> tuple[bool, str, str, str, float]:
    expected_desc = (
        f"shape={contract.expected_shape}, dtype={contract.expected_dtype}, "
        f"finite_only={contract.finite_only}"
    )
    if out is None:
        if contract.allow_none:
            return True, "ok", expected_desc, "none", 0.0
        return False, "none_output", expected_desc, "none", float("inf")
    if not isinstance(out, torch.Tensor):
        return False, "type_mismatch", expected_desc, type(out).__name__, float("inf")
    dt_str = dtype_name(out.dtype) if out.dtype in _KNOWN_DTYPES else str(out.dtype)
    if contract.expected_shape is not None and (
        len(out.shape) != len(contract.expected_shape)
        or any(
            exp_d is not None and act_d != exp_d
            for act_d, exp_d in zip(out.shape, contract.expected_shape, strict=True)
        )
    ):
        return False, "shape_mismatch", expected_desc, dt_str, float("inf")
    if contract.expected_dtype is not None and out.dtype != contract.expected_dtype:
        return False, "dtype_mismatch", expected_desc, dt_str, float("inf")
    if contract.finite_only and not _is_finite_tensor(out):
        err = float("nan") if _has_nan_tensor(out) else float("inf")
        return False, "non_finite_output", expected_desc, dt_str, err
    return True, "ok", expected_desc, dt_str, 0.0


def _check_stability(
    model: Callable[[Any], Any],
    x: Any,
    contract: StabilityContract,
    sample_idx: int,
) -> tuple[bool, str, float, float, str, str, str]:
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise EvalError(
            "StabilityContract requires floating-point torch.Tensor inputs",
            code="eval.contract",
        )
    if x.numel() == 0:
        raise EvalError(
            "StabilityContract requires non-empty floating-point torch.Tensor inputs",
            code="eval.contract",
        )
    if not _is_finite_tensor(x):
        raise EvalError(
            "StabilityContract requires finite torch.Tensor inputs",
            code="eval.contract",
        )
    y = model(x)
    if not isinstance(y, torch.Tensor) or y.dtype == torch.bool:
        bad_dt = (
            dtype_name(y.dtype)
            if isinstance(y, torch.Tensor) and y.dtype in _KNOWN_DTYPES
            else "unknown"
        )
        return (
            False,
            "type_mismatch",
            float("inf"),
            float("inf"),
            "numeric Tensor",
            _summarize_value(y),
            bad_dt,
        )
    dt_str = dtype_name(y.dtype) if y.dtype in _KNOWN_DTYPES else str(y.dtype)
    if not _is_finite_tensor(y):
        err = float("nan") if _has_nan_tensor(y) else float("inf")
        return (
            False,
            "non_finite_output",
            err,
            err,
            f"finite output with Lipschitz <= {contract.lipschitz_bound}",
            _summarize_value(y),
            dt_str,
        )

    max_excess = 0.0
    max_ratio = 0.0
    failed_reason = "ok"
    failed_actual_desc = _summarize_value(y)

    for k in range(contract.n_perturb):
        gen_seed = (contract.seed * 1_000_003 + sample_idx * 10_007 + k * 997 + 17) & (
            (1 << 63) - 1
        )
        gen = torch.Generator(device="cpu").manual_seed(gen_seed)
        raw_z = torch.randn(x.shape, generator=gen, dtype=torch.float64)
        z_norm = _tensor_norm_f64(raw_z, contract.norm)
        if not math.isfinite(z_norm) or z_norm <= 0.0:
            raw_z = torch.ones(x.shape, dtype=torch.float64)
            z_norm = _tensor_norm_f64(raw_z, contract.norm)
        delta = (raw_z * (contract.eps / z_norm)).to(dtype=x.dtype, device=x.device)
        if not _is_finite_tensor(delta):
            raise EvalError(
                f"StabilityContract perturbation eps={contract.eps} produced non-finite delta "
                f"in {x.dtype}",
                code="eval.contract",
            )
        x_pert = x + delta
        if not _is_finite_tensor(x_pert):
            raise EvalError(
                f"StabilityContract perturbed input x + delta is non-finite in {x.dtype}",
                code="eval.contract",
            )
        delta_actual = x_pert - x
        if not _is_finite_tensor(delta_actual):
            raise EvalError(
                f"StabilityContract actual perturbation (x + delta) - x is non-finite in {x.dtype}",
                code="eval.contract",
            )
        delta_norm = _tensor_norm_f64(delta_actual, contract.norm)
        if not math.isfinite(delta_norm) or delta_norm <= 0.0:
            raise EvalError(
                f"StabilityContract perturbation eps={contract.eps} produced invalid "
                f"delta_norm={delta_norm} in {x.dtype}",
                code="eval.contract",
            )
        y_pert = model(x_pert)
        if not isinstance(y_pert, torch.Tensor) or y_pert.dtype == torch.bool:
            return (
                False,
                "type_mismatch",
                float("inf"),
                float("inf"),
                _summarize_value(y),
                _summarize_value(y_pert),
                dt_str,
            )
        if y_pert.shape != y.shape:
            return (
                False,
                "shape_mismatch",
                float("inf"),
                float("inf"),
                _summarize_value(y),
                _summarize_value(y_pert),
                dt_str,
            )
        if not _is_finite_tensor(y_pert):
            err = float("nan") if _has_nan_tensor(y_pert) else float("inf")
            return (
                False,
                "non_finite_output",
                err,
                err,
                f"finite output with Lipschitz <= {contract.lipschitz_bound}",
                _summarize_value(y_pert),
                dt_str,
            )
        diff_norm = _tensor_diff_norm_f64(y_pert, y, contract.norm)
        allowed = contract.lipschitz_bound * delta_norm
        ratio = diff_norm / delta_norm
        if not math.isfinite(diff_norm) or not math.isfinite(allowed) or not (diff_norm <= allowed):
            if math.isnan(diff_norm) or math.isnan(allowed):
                excess = float("nan")
                ratio = float("nan") if math.isnan(diff_norm) else ratio
            elif not math.isfinite(diff_norm) or not math.isfinite(allowed):
                excess = float("inf")
            else:
                excess = max(0.0, diff_norm - allowed)
            max_ratio = _combine_err(max_ratio, ratio)
            max_excess = _combine_err(max_excess, excess)
            if failed_reason == "ok":
                failed_reason = "lipschitz_exceeded"
                failed_actual_desc = (
                    f"||f(x+d)-f(x)||_{contract.norm}={diff_norm:.6g}, "
                    f"||d||_{contract.norm}={delta_norm:.6g}, ratio={ratio:.6g}"
                )
        else:
            excess = max(0.0, diff_norm - allowed)
            max_ratio = _combine_err(max_ratio, ratio)
            max_excess = _combine_err(max_excess, excess)

    expected_desc = (
        f"||f(x+d)-f(x)||_{contract.norm} <= {contract.lipschitz_bound:.6g} * ||d||_{contract.norm}"
    )
    return (
        failed_reason == "ok",
        failed_reason,
        max_excess,
        max_ratio,
        expected_desc,
        failed_actual_desc,
        dt_str,
    )
