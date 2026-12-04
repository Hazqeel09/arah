"""Immutable content-addressed prediction cache for cross-tier experiment reuse.

Expensive model, sensor, or simulation outputs (CPU, local GPU, remote pod, active-labeling
batches, or architecture-surgery probes) are computed once, cryptographically fingerprinted,
and reused across downstream orthogonality audits, Value-of-Information plans, and
pre-registered experiments without redundant compute.

Off-POSIX safe: pure Python stdlib + NumPy with zero eager imports of ``torch``, ``fcntl``,
``arah._io``, or ``arah.store``. Live PyTorch CPU/CUDA tensors are converted lazily via module
inspection and ``.detach().cpu()`` without importing ``torch``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CanonicalFormError, CanonicalTypeError, EvalError

__all__ = [
    "HARDWARE_TIERS",
    "CachedPredictionEntry",
    "HardwareTier",
    "PredictionCache",
]

HardwareTier = Literal[
    "cpu",
    "local_gpu",
    "remote_pod",
    "active_labeling",
    "architecture_surgery",
]

HARDWARE_TIERS: tuple[HardwareTier, ...] = (
    "cpu",
    "local_gpu",
    "remote_pod",
    "active_labeling",
    "architecture_surgery",
)

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_KEY_VERSION = "arah-prediction-cache-key-v1"
_CONFIG_VERSION = "arah-prediction-cache-config-v1"
_PAYLOAD_VERSION = "arah-prediction-cache-payload-v1"
_ENTRY_VERSION = "arah-prediction-cache-entry-v1"


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _saturating_add(a: float, b: float) -> float:
    total = a + b
    if not math.isfinite(total):
        return sys.float_info.max
    return _canonical_zero(total)


def _cache_err(
    message: str,
    *,
    code: str = "eval.cache_invalid",
    hint: str | None = None,
) -> EvalError:
    return EvalError(message, code=code, hint=hint)


def _check_nonempty_str(value: object, name: str, *, code: str = "eval.cache_invalid") -> str:
    if not isinstance(value, str) or not value.strip():
        raise _cache_err(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _cache_err(
            f"{name} contains invalid UTF-8 surrogate code points",
            code=code,
        ) from exc
    return value


def _check_hex64(value: object, name: str, *, code: str = "eval.cache_invalid") -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise _cache_err(
            f"{name} must be a 64-character lowercase sha256 hex digest, got {value!r}",
            code=code,
        )
    return value


def _check_nonneg_float(value: object, name: str, *, code: str = "eval.cache_invalid") -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _cache_err(
            f"{name} must be a finite real number >= 0, got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise _cache_err(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out) or out < 0.0:
        raise _cache_err(f"{name} must be finite and >= 0, got {value!r}", code=code)
    return _canonical_zero(out)


def _check_hardware_tier(value: object, name: str = "hardware_tier") -> HardwareTier:
    if not isinstance(value, str) or value not in HARDWARE_TIERS:
        raise _cache_err(
            f"{name} must be one of {', '.join(HARDWARE_TIERS)}, got {value!r}",
        )
    return value


def _freeze_json_value(
    value: object,
    name: str,
    *,
    code: str = "eval.cache_invalid",
    _seen: frozenset[int] = frozenset(),
) -> Any:
    """Validate and deep-freeze a finite JSON-safe value (rejecting NaN/Inf/complex/cycles)."""
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        n = int(value)
        try:
            str(n)
        except ValueError as exc:
            raise _cache_err(f"{name} exceeds integer digit limit", code=code) from exc
        return n
    if isinstance(value, float | np.floating):
        f = float(value)
        if not math.isfinite(f):
            raise _cache_err(f"{name} must be finite, got {value!r}", code=code)
        return _canonical_zero(f)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _cache_err(
                f"{name} contains invalid UTF-8 surrogate code points",
                code=code,
            ) from exc
        return value
    if isinstance(value, tuple | list):
        if id(value) in _seen:
            raise _cache_err(f"{name} contains a cyclic reference", code=code)
        nxt = _seen | {id(value)}
        try:
            return tuple(
                _freeze_json_value(v, f"{name}[{i}]", code=code, _seen=nxt)
                for i, v in enumerate(value)
            )
        except RecursionError as exc:
            raise _cache_err(f"{name} nesting is too deep", code=code) from exc
    if isinstance(value, Mapping):
        if id(value) in _seen:
            raise _cache_err(f"{name} contains a cyclic reference", code=code)
        nxt = _seen | {id(value)}
        frozen: dict[str, Any] = {}
        try:
            keys = [_check_nonempty_str(k, f"{name} key", code=code) for k in value]
            for key in sorted(keys):
                if key == "$f":
                    raise _cache_err(
                        f"{name} key '$f' is reserved for canonical float encoding",
                        code=code,
                    )
                frozen[key] = _freeze_json_value(
                    value[key], f"{name}[{key!r}]", code=code, _seen=nxt
                )
        except RecursionError as exc:
            raise _cache_err(f"{name} nesting is too deep", code=code) from exc
        return MappingProxyType(frozen)
    raise _cache_err(
        f"{name} has unsupported non-JSON type {type(value).__name__}",
        code=code,
    )


def _unfreeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unfreeze_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json(v) for v in value]
    return value


def _is_torch_tensor(obj: object) -> bool:
    """Detect a live PyTorch tensor lazily without importing ``torch``."""
    mod_name = getattr(type(obj), "__module__", "")
    if not isinstance(mod_name, str) or not (mod_name == "torch" or mod_name.startswith("torch.")):
        return False
    return (
        callable(getattr(obj, "detach", None))
        and callable(getattr(obj, "cpu", None))
        and callable(getattr(obj, "numpy", None))
    )


def _contains_bool(obj: object, _seen: set[int] | None = None) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, str | bytes | bytearray):
        return False
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype != object:
            return False
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise _cache_err("payload contains a cyclic reference", code="eval.invalid")
        seen.add(oid)
        try:
            return any(_contains_bool(x, seen) for x in obj.ravel().tolist())
        except RecursionError as exc:
            raise _cache_err("payload nesting is too deep", code="eval.invalid") from exc
        finally:
            seen.discard(oid)
    if isinstance(obj, Sequence):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise _cache_err("payload contains a cyclic reference", code="eval.invalid")
        seen.add(oid)
        try:
            return any(_contains_bool(x, seen) for x in obj)
        except RecursionError as exc:
            raise _cache_err("payload nesting is too deep", code="eval.invalid") from exc
        finally:
            seen.discard(oid)
    return False


def _normalize_payload(payload: object) -> NDArray[np.float64]:
    """Convert NumPy array, Python sequence/scalar, or live PyTorch tensor to a fresh
    contiguous float64 ndarray with canonical ``+0.0`` and verified finiteness."""
    if isinstance(payload, str | bytes | bytearray):
        raise _cache_err(
            f"payload must be a numeric array, sequence, scalar, or tensor, "
            f"got {type(payload).__name__}"
        )

    if _is_torch_tensor(payload):
        t: Any = payload
        t_cpu = t.detach().cpu()
        dtype_str = str(getattr(t_cpu, "dtype", ""))
        is_complex_fn = getattr(t_cpu, "is_complex", None)
        if (
            "bool" in dtype_str
            or "complex" in dtype_str
            or (callable(is_complex_fn) and bool(is_complex_fn()))
        ):
            raise _cache_err(f"payload tensor must be real numeric, got dtype {dtype_str}")
        double_fn = getattr(t_cpu, "double", None)
        raw_np = double_fn().numpy() if callable(double_fn) else t_cpu.numpy()
        arr = np.array(raw_np, dtype=np.float64, copy=True, order="C")
    else:
        if _contains_bool(payload):
            raise _cache_err("payload must not contain bool values")
        try:
            raw = np.asarray(payload)
        except (ValueError, TypeError) as exc:
            raise _cache_err(f"payload could not be converted to numeric array: {exc}") from exc
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise _cache_err(
                f"payload must contain finite real numeric values, got dtype {raw.dtype}"
            )
        try:
            arr = np.array(raw, dtype=np.float64, copy=True, order="C")
        except (ValueError, TypeError, OverflowError) as exc:
            raise _cache_err(f"payload overflows or cannot convert to float64: {exc}") from exc

    if arr.size == 0:
        raise _cache_err("payload must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise _cache_err("payload contains non-finite values (NaN or Inf)")
    # Canonicalize -0.0 -> +0.0 without altering nonzero values or promoting 0-D scalars to 1-D
    with np.errstate(all="ignore"):
        arr = np.array(arr + 0.0, dtype=np.float64, copy=True, order="C")
    return arr


def _payload_digest(arr: NDArray[np.float64]) -> str:
    """Compute SHA-256 over canonical shape, dtype, and little-endian float64 payload bytes."""
    le = np.array(arr, dtype="<f8", copy=False, order="C")
    header = canonical_dumps(
        {
            "dtype": "float64",
            "nbytes": int(le.nbytes),
            "shape": [int(d) for d in le.shape],
            "version": _PAYLOAD_VERSION,
        }
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(len(header).to_bytes(8, "little"))
    h.update(header)
    h.update(le.tobytes(order="C"))
    return h.hexdigest()


def _compute_config_digest(config: Mapping[str, Any] | str | None) -> str:
    if config is None:
        return canonical_digest({"kind": "none", "version": _CONFIG_VERSION})
    if isinstance(config, str):
        text = _check_nonempty_str(config, "config")
        return canonical_digest({"kind": "str", "value": text, "version": _CONFIG_VERSION})
    if isinstance(config, Mapping):
        frozen = _freeze_json_value(config, "config")
        try:
            return canonical_digest(
                {"kind": "mapping", "value": _unfreeze_json(frozen), "version": _CONFIG_VERSION}
            )
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _cache_err(f"config cannot be canonically encoded: {exc}") from exc
    raise _cache_err(
        f"config must be a mapping, non-empty str, or None, got {type(config).__name__}"
    )


def _compute_cache_key(
    *,
    model_digest: str,
    dataset_digest: str,
    config_digest: str,
    hardware_tier: HardwareTier,
    stream_name: str,
) -> str:
    return canonical_digest(
        [
            _KEY_VERSION,
            model_digest,
            dataset_digest,
            config_digest,
            hardware_tier,
            stream_name,
        ]
    )


def _best_effort_fsync_dir(path: Path) -> None:
    o_dir = getattr(os, "O_DIRECTORY", None)
    if o_dir is None:
        return
    try:
        fd = os.open(path, os.O_RDONLY | o_dir)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- Entry & Cache


@dataclass(frozen=True)
class CachedPredictionEntry:
    """Immutable cryptographic manifest entry for one cached prediction payload."""

    cache_key: str
    stream_name: str
    model_digest: str
    dataset_digest: str
    config_digest: str
    hardware_tier: HardwareTier
    payload_digest: str
    shape: tuple[int, ...]
    dtype: str
    compute_seconds: float
    cost_usd: float
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        ckey = _check_hex64(self.cache_key, "CachedPredictionEntry.cache_key")
        sname = _check_nonempty_str(self.stream_name, "CachedPredictionEntry.stream_name")
        mdig = _check_nonempty_str(self.model_digest, "CachedPredictionEntry.model_digest")
        ddig = _check_nonempty_str(self.dataset_digest, "CachedPredictionEntry.dataset_digest")
        cdig = _check_hex64(self.config_digest, "CachedPredictionEntry.config_digest")
        tier = _check_hardware_tier(self.hardware_tier, "CachedPredictionEntry.hardware_tier")
        pdig = _check_hex64(self.payload_digest, "CachedPredictionEntry.payload_digest")

        if not isinstance(self.shape, tuple):
            raise _cache_err(
                f"CachedPredictionEntry.shape must be a tuple of ints, "
                f"got {type(self.shape).__name__}"
            )
        clean_shape: list[int] = []
        for idx, dim in enumerate(self.shape):
            if isinstance(dim, bool | np.bool_) or not isinstance(dim, int | np.integer):
                raise _cache_err(
                    f"CachedPredictionEntry.shape[{idx}] must be a non-negative int, got {dim!r}"
                )
            d_int = int(dim)
            if d_int < 0:
                raise _cache_err(f"CachedPredictionEntry.shape[{idx}] must be >= 0, got {d_int}")
            clean_shape.append(d_int)
        if math.prod(clean_shape) == 0:
            raise _cache_err("CachedPredictionEntry.shape must represent a non-empty payload")

        dt = _check_nonempty_str(self.dtype, "CachedPredictionEntry.dtype")
        csec = _check_nonneg_float(self.compute_seconds, "CachedPredictionEntry.compute_seconds")
        cost = _check_nonneg_float(self.cost_usd, "CachedPredictionEntry.cost_usd")
        if not isinstance(self.metadata, Mapping):
            raise _cache_err(
                f"CachedPredictionEntry.metadata must be a mapping, "
                f"got {type(self.metadata).__name__}"
            )
        frozen_meta = _freeze_json_value(self.metadata, "CachedPredictionEntry.metadata")

        expected_key = _compute_cache_key(
            model_digest=mdig,
            dataset_digest=ddig,
            config_digest=cdig,
            hardware_tier=tier,
            stream_name=sname,
        )
        if ckey != expected_key:
            raise _cache_err(
                f"CachedPredictionEntry.cache_key {ckey} does not match canonical key "
                f"{expected_key}",
                code="eval.cache_corrupt",
            )

        object.__setattr__(self, "cache_key", ckey)
        object.__setattr__(self, "stream_name", sname)
        object.__setattr__(self, "model_digest", mdig)
        object.__setattr__(self, "dataset_digest", ddig)
        object.__setattr__(self, "config_digest", cdig)
        object.__setattr__(self, "hardware_tier", tier)
        object.__setattr__(self, "payload_digest", pdig)
        object.__setattr__(self, "shape", tuple(clean_shape))
        object.__setattr__(self, "dtype", dt)
        object.__setattr__(self, "compute_seconds", csec)
        object.__setattr__(self, "cost_usd", cost)
        object.__setattr__(self, "metadata", frozen_meta)

    def to_json(self) -> dict[str, Any]:
        """Serialize to strict RFC-8259 JSON-ready dictionary (``allow_nan=False`` safe)."""
        return {
            "cache_key": self.cache_key,
            "compute_seconds": self.compute_seconds,
            "config_digest": self.config_digest,
            "cost_usd": self.cost_usd,
            "dataset_digest": self.dataset_digest,
            "dtype": self.dtype,
            "hardware_tier": self.hardware_tier,
            "metadata": _unfreeze_json(self.metadata),
            "model_digest": self.model_digest,
            "payload_digest": self.payload_digest,
            "shape": list(self.shape),
            "stream_name": self.stream_name,
            "version": _ENTRY_VERSION,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CachedPredictionEntry:
        """Validate and reconstruct a :class:`CachedPredictionEntry` from parsed JSON."""
        if not isinstance(data, Mapping):
            raise _cache_err(
                f"cache entry JSON must be a mapping, got {type(data).__name__}",
                code="eval.cache_corrupt",
            )
        if data.get("version") != _ENTRY_VERSION:
            raise _cache_err(
                f"unsupported cache entry version {data.get('version')!r}",
                code="eval.cache_corrupt",
            )
        raw_shape = data.get("shape")
        if not isinstance(raw_shape, list):
            raise _cache_err("cache entry 'shape' must be a list", code="eval.cache_corrupt")
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise _cache_err("cache entry 'metadata' must be a mapping", code="eval.cache_corrupt")
        try:
            return cls(
                cache_key=data["cache_key"],
                stream_name=data["stream_name"],
                model_digest=data["model_digest"],
                dataset_digest=data["dataset_digest"],
                config_digest=data["config_digest"],
                hardware_tier=data["hardware_tier"],
                payload_digest=data["payload_digest"],
                shape=tuple(raw_shape),
                dtype=data["dtype"],
                compute_seconds=data["compute_seconds"],
                cost_usd=data["cost_usd"],
                metadata=raw_meta,
            )
        except KeyError as exc:
            raise _cache_err(
                f"cache entry JSON missing required field {exc.args[0]!r}",
                code="eval.cache_corrupt",
            ) from exc


class PredictionCache:
    """Immutable content-addressed prediction cache with optional atomic disk persistence.

    Supports pure in-memory operation (``cache_dir=None``) and off-POSIX-safe atomic on-disk
    persistence (``<key>.npz`` + ``<key>.json`` via temp file + ``os.replace``). Overwriting an
    existing key with a different payload raises :class:`~arah.errors.EvalError`, and tampering
    with cached payloads is detected via SHA-256 verification on :meth:`get`.
    """

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None) -> None:
        self._lock = threading.RLock()
        self._cache_dir: Path | None = None
        if cache_dir is not None:
            if not isinstance(cache_dir, str | os.PathLike):
                raise _cache_err(
                    f"cache_dir must be a path or None, got {type(cache_dir).__name__}"
                )
            p = Path(cache_dir)
            if p.exists() and not p.is_dir():
                raise _cache_err(f"cache_dir {str(p)!r} exists and is not a directory")
            p.mkdir(parents=True, exist_ok=True)
            self._cache_dir = p

        self._entries: dict[str, CachedPredictionEntry] = {}
        self._arrays: dict[str, NDArray[np.float64]] = {}
        self._hits = 0
        self._misses = 0
        self._compute_seconds_saved = 0.0
        self._cost_usd_saved = 0.0

    @property
    def cache_dir(self) -> Path | None:
        return self._cache_dir

    @staticmethod
    def make_key(
        *,
        stream_name: str,
        model_digest: str,
        dataset_digest: str,
        config: Mapping[str, Any] | str | None = None,
        hardware_tier: HardwareTier = "cpu",
    ) -> str:
        """Compute the canonical SHA-256 content-addressed cache key."""
        sname = _check_nonempty_str(stream_name, "stream_name")
        mdig = _check_nonempty_str(model_digest, "model_digest")
        ddig = _check_nonempty_str(dataset_digest, "dataset_digest")
        tier = _check_hardware_tier(hardware_tier, "hardware_tier")
        cdig = _compute_config_digest(config)
        return _compute_cache_key(
            model_digest=mdig,
            dataset_digest=ddig,
            config_digest=cdig,
            hardware_tier=tier,
            stream_name=sname,
        )

    def _paths_for(self, cache_key: str) -> tuple[Path, Path]:
        assert self._cache_dir is not None
        return (
            self._cache_dir / f"{cache_key}.npz",
            self._cache_dir / f"{cache_key}.json",
        )

    def _write_entry_to_disk(
        self,
        cache_key: str,
        arr: NDArray[np.float64],
        entry: CachedPredictionEntry,
    ) -> None:
        assert self._cache_dir is not None
        npz_path, json_path = self._paths_for(cache_key)
        nonce = f"{os.getpid()}.{secrets.token_hex(8)}"
        tmp_npz = self._cache_dir / f".{cache_key}.{nonce}.tmp.npz"
        tmp_json = self._cache_dir / f".{cache_key}.{nonce}.tmp.json"
        le = np.array(arr, dtype="<f8", copy=False, order="C")
        try:
            with open(tmp_npz, "wb") as fh:
                np.savez(fh, values=le)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_npz, npz_path)

            payload_text = (
                json.dumps(
                    entry.to_json(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            with open(tmp_json, "wb") as jfh:
                jfh.write(payload_text.encode("utf-8"))
                jfh.flush()
                os.fsync(jfh.fileno())
            os.replace(tmp_json, json_path)
            _best_effort_fsync_dir(self._cache_dir)
        except OSError as exc:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
            raise _cache_err(
                f"failed to persist cache entry {cache_key}: {exc}",
                code="eval.cache_io",
            ) from exc

    def _read_entry_meta_from_disk(self, cache_key: str) -> CachedPredictionEntry | None:
        if self._cache_dir is None:
            return None
        _, json_path = self._paths_for(cache_key)
        if not json_path.is_file():
            return None
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _cache_err(
                f"failed to parse cache entry manifest {json_path.name}: {exc}",
                code="eval.cache_corrupt",
            ) from exc
        entry = CachedPredictionEntry.from_json(raw)
        if entry.cache_key != cache_key:
            raise _cache_err(
                f"cache entry manifest {json_path.name} key mismatch: expected {cache_key}, "
                f"found {entry.cache_key}",
                code="eval.cache_corrupt",
            )
        return entry

    def _read_array_from_disk(
        self,
        cache_key: str,
        entry: CachedPredictionEntry,
    ) -> NDArray[np.float64]:
        assert self._cache_dir is not None
        npz_path, _ = self._paths_for(cache_key)
        if not npz_path.is_file():
            raise _cache_err(
                f"cache payload file missing for key {cache_key}",
                code="eval.cache_corrupt",
            )
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                if "values" not in archive:
                    raise _cache_err(
                        f"cache payload archive {npz_path.name} missing 'values' array",
                        code="eval.cache_corrupt",
                    )
                raw = archive["values"]
                if raw.dtype != np.dtype("<f8"):
                    raise _cache_err(
                        f"cache payload archive {npz_path.name} has unexpected dtype {raw.dtype} "
                        "(expected little-endian float64)",
                        code="eval.cache_corrupt",
                    )
                arr = np.array(raw, dtype=np.float64, copy=True, order="C")
        except EvalError:
            raise
        except Exception as exc:
            raise _cache_err(
                f"failed to load cache payload {npz_path.name}: {exc}",
                code="eval.cache_corrupt",
            ) from exc

        if arr.shape != entry.shape:
            raise _cache_err(
                f"cache payload shape mismatch for {cache_key}: expected {entry.shape}, "
                f"got {arr.shape}",
                code="eval.cache_corrupt",
            )
        if not bool(np.all(np.isfinite(arr))):
            raise _cache_err(
                f"cache payload for {cache_key} contains non-finite values",
                code="eval.cache_corrupt",
            )
        return arr

    def has(self, cache_key: str) -> bool:
        """Return True iff ``cache_key`` is present in memory or persisted on disk."""
        if not isinstance(cache_key, str) or _HEX64_RE.fullmatch(cache_key) is None:
            return False
        with self._lock:
            if cache_key in self._entries:
                return True
            if self._cache_dir is not None:
                npz_path, json_path = self._paths_for(cache_key)
                return npz_path.is_file() and json_path.is_file()
            return False

    def put(
        self,
        payload: Any,
        *,
        stream_name: str,
        model_digest: str,
        dataset_digest: str,
        config: Mapping[str, Any] | str | None = None,
        hardware_tier: HardwareTier = "cpu",
        compute_seconds: float = 0.0,
        cost_usd: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> CachedPredictionEntry:
        """Store ``payload`` immutably under its content-addressed key.

        Idempotent when the exact same payload is re-inserted under an existing key; raises
        :class:`~arah.errors.EvalError` (``code="eval.cache_immutability_violation"``) if an
        existing key is overwritten with a different payload.
        """
        sname = _check_nonempty_str(stream_name, "stream_name")
        mdig = _check_nonempty_str(model_digest, "model_digest")
        ddig = _check_nonempty_str(dataset_digest, "dataset_digest")
        tier = _check_hardware_tier(hardware_tier, "hardware_tier")
        cdig = _compute_config_digest(config)
        csec = _check_nonneg_float(compute_seconds, "compute_seconds")
        cost = _check_nonneg_float(cost_usd, "cost_usd")
        meta: Mapping[str, Any] = {} if metadata is None else metadata
        if not isinstance(meta, Mapping):
            raise _cache_err(f"metadata must be a mapping or None, got {type(meta).__name__}")

        arr = _normalize_payload(payload)
        pdig = _payload_digest(arr)
        ckey = _compute_cache_key(
            model_digest=mdig,
            dataset_digest=ddig,
            config_digest=cdig,
            hardware_tier=tier,
            stream_name=sname,
        )

        with self._lock:
            existing: CachedPredictionEntry | None = self._entries.get(ckey)
            if existing is None and self._cache_dir is not None:
                existing = self._read_entry_meta_from_disk(ckey)
                if existing is not None:
                    disk_arr = self._read_array_from_disk(ckey, existing)
                    if _payload_digest(disk_arr) != existing.payload_digest:
                        raise _cache_err(
                            f"on-disk payload digest mismatch for existing key {ckey}",
                            code="eval.cache_corrupt",
                        )
                    self._entries[ckey] = existing
                    self._arrays[ckey] = disk_arr

            if existing is not None:
                if existing.payload_digest == pdig and existing.shape == arr.shape:
                    return existing
                raise _cache_err(
                    f"immutability violation for cache key {ckey} (stream {sname!r}): "
                    f"existing payload digest {existing.payload_digest[:12]}... differs from "
                    f"new payload digest {pdig[:12]}...",
                    code="eval.cache_immutability_violation",
                    hint="update model_digest, dataset_digest, or config when predictions change",
                )

            entry = CachedPredictionEntry(
                cache_key=ckey,
                stream_name=sname,
                model_digest=mdig,
                dataset_digest=ddig,
                config_digest=cdig,
                hardware_tier=tier,
                payload_digest=pdig,
                shape=tuple(int(d) for d in arr.shape),
                dtype="float64",
                compute_seconds=csec,
                cost_usd=cost,
                metadata=meta,
            )
            if self._cache_dir is not None:
                self._write_entry_to_disk(ckey, arr, entry)
            self._entries[ckey] = entry
            self._arrays[ckey] = arr
            return entry

    def get(
        self,
        cache_key: str,
        *,
        verify_digest: bool = True,
    ) -> tuple[NDArray[np.float64], CachedPredictionEntry]:
        """Retrieve ``(values, entry)`` for ``cache_key``, verifying SHA-256 integrity."""
        ckey = _check_hex64(cache_key, "cache_key")
        if not isinstance(verify_digest, bool):
            raise _cache_err(f"verify_digest must be a bool, got {type(verify_digest).__name__}")

        with self._lock:
            entry = self._entries.get(ckey)
            arr = self._arrays.get(ckey)
            if entry is None or arr is None:
                if self._cache_dir is None:
                    raise _cache_err(
                        f"cache key {ckey} not found in PredictionCache",
                        code="eval.cache_miss",
                    )
                disk_entry = self._read_entry_meta_from_disk(ckey)
                if disk_entry is None:
                    raise _cache_err(
                        f"cache key {ckey} not found in PredictionCache",
                        code="eval.cache_miss",
                    )
                disk_arr = self._read_array_from_disk(ckey, disk_entry)
                entry = disk_entry
                arr = disk_arr
                if not verify_digest:
                    self._entries[ckey] = entry
                    self._arrays[ckey] = arr

            if verify_digest:
                actual_digest = _payload_digest(arr)
                if actual_digest != entry.payload_digest:
                    raise _cache_err(
                        f"payload tamper/corruption detected for cache key {ckey}: "
                        f"expected {entry.payload_digest[:12]}..., got {actual_digest[:12]}...",
                        code="eval.cache_corrupt",
                    )
                self._entries[ckey] = entry
                self._arrays[ckey] = arr

            return arr.copy(), entry

    def list_entries(self) -> tuple[CachedPredictionEntry, ...]:
        """Return all cached entries (in-memory and on-disk) in deterministic sorted order."""
        with self._lock:
            merged: dict[str, CachedPredictionEntry] = dict(self._entries)
            if self._cache_dir is not None:
                for json_path in sorted(self._cache_dir.glob("*.json")):
                    stem = json_path.stem
                    if _HEX64_RE.fullmatch(stem) is None or stem in merged:
                        continue
                    disk_entry = self._read_entry_meta_from_disk(stem)
                    if disk_entry is not None:
                        merged[stem] = disk_entry
            return tuple(sorted(merged.values(), key=lambda e: (e.stream_name, e.cache_key)))

    def get_or_compute(
        self,
        compute_fn: Callable[[], Any],
        *,
        stream_name: str,
        model_digest: str,
        dataset_digest: str,
        config: Mapping[str, Any] | str | None = None,
        hardware_tier: HardwareTier = "cpu",
        estimated_cost_usd: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[NDArray[np.float64], CachedPredictionEntry, bool]:
        """Return ``(values, entry, cache_hit)``, invoking ``compute_fn`` only on cache miss."""
        if not callable(compute_fn):
            raise _cache_err(f"compute_fn must be callable, got {type(compute_fn).__name__}")
        est_cost = _check_nonneg_float(estimated_cost_usd, "estimated_cost_usd")
        ckey = self.make_key(
            stream_name=stream_name,
            model_digest=model_digest,
            dataset_digest=dataset_digest,
            config=config,
            hardware_tier=hardware_tier,
        )

        with self._lock:
            if self.has(ckey):
                values, entry = self.get(ckey, verify_digest=True)
                self._hits += 1
                self._compute_seconds_saved = _saturating_add(
                    self._compute_seconds_saved, entry.compute_seconds
                )
                self._cost_usd_saved = _saturating_add(self._cost_usd_saved, entry.cost_usd)
                return values, entry, True
            if self._cache_dir is not None:
                npz_path, json_path = self._paths_for(ckey)
                if json_path.is_file() and not npz_path.is_file():
                    raise _cache_err(
                        f"orphaned cache manifest {json_path.name} missing payload file "
                        f"{npz_path.name}",
                        code="eval.cache_corrupt",
                    )

        t0 = time.perf_counter()
        raw_payload = compute_fn()
        elapsed = max(0.0, time.perf_counter() - t0)

        entry = self.put(
            raw_payload,
            stream_name=stream_name,
            model_digest=model_digest,
            dataset_digest=dataset_digest,
            config=config,
            hardware_tier=hardware_tier,
            compute_seconds=elapsed,
            cost_usd=est_cost,
            metadata=metadata,
        )
        with self._lock:
            self._misses += 1
            values, entry = self.get(entry.cache_key, verify_digest=True)
        return values, entry, False

    def stats(self) -> dict[str, Any]:
        """Return JSON-safe hit/miss and saved-compute telemetry."""
        with self._lock:
            n_entries = len(self.list_entries())
            return {
                "compute_seconds_saved": _canonical_zero(self._compute_seconds_saved),
                "cost_usd_saved": _canonical_zero(self._cost_usd_saved),
                "entries": n_entries,
                "hits": self._hits,
                "misses": self._misses,
            }
