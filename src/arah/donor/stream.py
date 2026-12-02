"""Out-of-core streaming layer dissection and sparse-MoE active-expert paging.

Enables activating and analyzing small slices of large dense or Mixture-of-Experts
checkpoints under strict RAM/VRAM ceilings without ever loading the full donor into memory:

* :class:`StreamBudget`: strictly validated per-block RAM/VRAM byte ceilings and optional
  content-hashed boundary-activation cache directory.
* :func:`stream_layers`: streams ``start_layer .. end_layer`` one block at a time via
  zero-copy :meth:`~arah.donor.Donor.view`, computes under ``torch.no_grad()``, evicts every
  view immediately (asserting ``donor.resident_bytes() == 0`` between blocks and clearing
  unwound traceback frames on exceptions), and persists content-hashed boundary activations
  for direct windowed resumption.
* :func:`stream_moe_block`: loads only the tiny router first, computes top-``k`` active
  experts for ``probe_inputs``, releases the router view, and pages ONLY the triggered active
  experts (never calling ``donor.view()`` on inactive experts), returning bit-identical
  outputs alongside routing entropy and the ``(E, E)`` expert co-activation matrix.

Off-POSIX safe: zero eager imports of ``arah.store``, ``arah.donor.handle``, or ``fcntl``.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from arah import tensor_id
from arah._canonical import canonical_digest
from arah.errors import ArahError, DonorDigestError, DonorError, ResidentBudgetError
from arah.tensor_id import dtype_from_name, dtype_name

if TYPE_CHECKING:
    from arah.donor.handle import Donor

__all__ = [
    "ActivationCheckpoint",
    "ActivationProvenance",
    "MoEBlockSpec",
    "MoERoutingCapacityReport",
    "MoEStreamResult",
    "StreamBlockSpec",
    "StreamBudget",
    "StreamRunResult",
    "load_activation_checkpoint",
    "moe_routing_capacity_audit",
    "save_activation_checkpoint",
    "stream_layers",
    "stream_moe_block",
]

ActivationProvenance = Literal["upstream-exact-probe", "local-synthetic-probe"]

_PROVENANCES = frozenset({"upstream-exact-probe", "local-synthetic-probe"})
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MAX_INT64 = (1 << 63) - 1
_CKPT_KEYS = frozenset(
    {"layer_index", "shape", "dtype", "digest", "path", "probe_digest", "provenance"}
)


# --------------------------------------------------------------------------- validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _fmt_int_safe(value: int) -> str:
    if value.bit_length() > 256:
        return f"<int of {value.bit_length()} bits>"
    return repr(value)


def _check_strict_int(
    value: object,
    what: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    code: str = "donor.invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or type(value) is not int:
        raise DonorError(f"{what} must be an int (not bool), got {value!r}", code=code)
    if min_value is not None and value < min_value:
        raise DonorError(
            f"{what} must be >= {min_value}, got {_fmt_int_safe(value)}",
            code=code,
        )
    if max_value is not None and value > max_value:
        raise DonorError(
            f"{what} must be <= {max_value}, got {_fmt_int_safe(value)}",
            code=code,
        )
    return value


def _check_strict_bool(value: object, what: str) -> bool:
    if type(value) is not bool:
        raise DonorError(f"{what} must be a bool, got {type(value).__name__}", code="donor.invalid")
    return value


def _check_utf8_str(value: object, what: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise DonorError(f"{what} must be a str, got {type(value).__name__}", code="donor.invalid")
    if not allow_empty and not value:
        raise DonorError(f"{what} must be a non-empty string", code="donor.invalid")
    if "\x00" in value:
        raise DonorError(f"{what} must not contain NUL bytes", code="donor.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DonorError(
            f"{what} must be valid UTF-8 (no lone surrogates)", code="donor.invalid"
        ) from None
    return value


def _check_hex64(value: object, what: str) -> str:
    s = _check_utf8_str(value, what, allow_empty=False)
    if _HEX64_RE.fullmatch(s) is None:
        raise DonorError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="donor.invalid",
        )
    return s


def _check_path(value: object, what: str) -> Path:
    if isinstance(value, bool | bytes | bytearray):
        raise DonorError(
            f"{what} must be a Path or str, got {type(value).__name__}",
            code="donor.invalid",
        )
    if not isinstance(value, str | os.PathLike):
        raise DonorError(
            f"{what} must be a Path or str, got {type(value).__name__}",
            code="donor.invalid",
        )
    try:
        raw = os.fspath(value)
    except TypeError:
        raise DonorError(
            f"{what} must be a Path or str, got {type(value).__name__}",
            code="donor.invalid",
        ) from None
    s = _check_utf8_str(raw, what, allow_empty=False)
    return Path(s)


def _check_tensor_name_seq(
    names: object, what: str, *, allow_empty: bool = True
) -> tuple[str, ...]:
    if isinstance(names, str | bytes | bytearray) or not isinstance(names, Sequence):
        raise DonorError(
            f"{what} must be a sequence of tensor names, got {type(names).__name__}",
            code="donor.invalid",
        )
    seen: set[str] = set()
    out: list[str] = []
    for i, item in enumerate(names):
        s = _check_utf8_str(item, f"{what}[{i}]", allow_empty=False)
        if s in seen:
            raise DonorError(
                f"{what} contains duplicate tensor name {s!r}",
                code="donor.invalid",
                path=s,
            )
        seen.add(s)
        out.append(s)
    if not allow_empty and not out:
        raise DonorError(f"{what} must be non-empty", code="donor.invalid")
    return tuple(out)


def _check_real_finite_tensor(
    value: object,
    what: str,
    *,
    min_ndim: int = 1,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise DonorError(
            f"{what} must be a torch.Tensor, got {type(value).__name__}",
            code="donor.invalid",
        )
    if value.dtype == torch.bool or value.is_complex():
        raise DonorError(
            f"{what} must be a real numeric tensor (not bool/complex), got dtype {value.dtype}",
            code="donor.invalid",
        )
    if value.ndim < min_ndim:
        raise DonorError(
            f"{what} must have at least {min_ndim} dimension(s), got shape {tuple(value.shape)}",
            code="donor.invalid",
        )
    if value.numel() == 0:
        raise DonorError(
            f"{what} must be non-empty, got shape {tuple(value.shape)}",
            code="donor.invalid",
        )
    if value.device.type == "meta":
        raise DonorError(
            f"{what} must be a materialized tensor, got meta device",
            code="donor.invalid",
        )
    if value.is_floating_point() and not bool(torch.isfinite(value).all().item()):
        raise DonorError(
            f"{what} contains non-finite values (NaN or Inf)",
            code="donor.nonfinite",
        )
    return value


def _check_donor_handle(donor: object, what: str) -> Donor:
    """Validate an open :class:`arah.donor.handle.Donor` lazily (off-POSIX safe at import)."""
    from arah.donor.handle import Donor as _Donor

    if not isinstance(donor, _Donor):
        raise DonorError(
            f"{what} expects an open Donor handle, got {type(donor).__name__}",
            code="donor.invalid",
        )
    donor._check_open()
    return donor


def _clear_inner_traceback_frames(
    exc: BaseException,
    *,
    stop_at: BaseException | None = None,
) -> None:
    """Clear unwound inner frames on ``exc`` and its inner causes/contexts.

    Prevents donor mmap views from staying pinned inside exception tracebacks while the
    caller holds the caught exception in an ``except`` block.
    """
    seen: set[int] = set()
    if stop_at is not None:
        seen.add(id(stop_at))
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = cur.__traceback__
        while tb is not None:
            with contextlib.suppress(RuntimeError):
                tb.tb_frame.clear()
            tb = tb.tb_next
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return ``(start, end)`` byte range of ``tensor``'s underlying storage, or ``None``."""
    storage = tensor.untyped_storage()
    ptr = storage.data_ptr()
    nbytes = storage.nbytes()
    if ptr == 0 or nbytes <= 0:
        return None
    return (ptr, ptr + nbytes)


def _shares_any_storage(obj: Any, views: Mapping[str, torch.Tensor]) -> bool:
    """True when ``obj`` (tensor or nested container) shares or overlaps storage with ``views``."""
    if not views:
        return False
    if isinstance(obj, torch.Tensor):
        t_range = _storage_byte_range(obj)
        if t_range is None:
            return False
        t_dev = obj.device
        t_start, t_end = t_range
        for v in views.values():
            if v.device != t_dev:
                continue
            v_range = _storage_byte_range(v)
            if v_range is None:
                continue
            v_start, v_end = v_range
            if t_start < v_end and v_start < t_end:
                return True
        return False
    if isinstance(obj, tuple | list):
        return any(_shares_any_storage(item, views) for item in obj)
    if isinstance(obj, Mapping):
        return any(_shares_any_storage(val, views) for val in obj.values())
    return False


def _total_donor_unique_bytes(donor: Donor) -> int:
    """Total deduplicated byte size across all exposed tensors of ``donor`` (zero I/O)."""
    seen_extents: set[tuple[int, str, int, int]] = set()
    total = 0
    for name in donor.names():
        info = donor.info(name)
        key = (info.file, info.storage_key, info.offset, info.extent_bytes)
        if key not in seen_extents:
            seen_extents.add(key)
            total += info.nbytes
    return total


def _assert_evicted(donor: Donor, context: str) -> None:
    """Ensure ``donor.resident_bytes() == 0`` (running one GC pass if needed)."""
    if donor.resident_bytes() != 0:
        gc.collect()
    live = donor.resident_bytes()
    if live != 0:
        raise DonorError(
            f"donor resident bytes not fully evicted ({live} bytes still live) {context}",
            code="donor.resident_leak",
            hint="ensure forward functions do not stash references to donor weight views",
        )


def _check_block_budget(
    needed_bytes: int,
    budget: StreamBudget,
    donor: Donor,
    *,
    label: str,
) -> None:
    """Check ``needed_bytes`` against RAM, VRAM, and donor resident ceilings BEFORE loading."""
    if needed_bytes > budget.ram_budget_bytes:
        raise ResidentBudgetError(
            f"{label} requires {needed_bytes} bytes, exceeding "
            f"ram_budget_bytes={budget.ram_budget_bytes}",
            code="donor.stream_budget",
            path=label,
            hint="split the block into smaller sub-blocks or raise StreamBudget.ram_budget_bytes",
        )
    if needed_bytes > budget.vram_budget_bytes:
        raise ResidentBudgetError(
            f"{label} requires {needed_bytes} bytes, exceeding "
            f"vram_budget_bytes={budget.vram_budget_bytes}",
            code="donor.stream_budget",
            path=label,
            hint="split the block into smaller sub-blocks or raise StreamBudget.vram_budget_bytes",
        )
    if needed_bytes > donor.budget_bytes:
        raise ResidentBudgetError(
            f"{label} requires {needed_bytes} bytes, exceeding "
            f"donor.budget_bytes={donor.budget_bytes}",
            code="donor.stream_budget",
            path=label,
            hint="re-open the donor with a larger budget_bytes or split the block",
        )


# --------------------------------------------------------------------------- data classes


@dataclass(frozen=True)
class StreamBudget:
    """Strictly validated per-block RAM and VRAM byte ceilings for out-of-core streaming."""

    ram_budget_bytes: int
    vram_budget_bytes: int
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        _check_strict_int(
            self.ram_budget_bytes,
            "StreamBudget.ram_budget_bytes",
            min_value=1,
            max_value=_MAX_INT64,
        )
        _check_strict_int(
            self.vram_budget_bytes,
            "StreamBudget.vram_budget_bytes",
            min_value=1,
            max_value=_MAX_INT64,
        )
        if self.cache_dir is not None:
            object.__setattr__(
                self, "cache_dir", _check_path(self.cache_dir, "StreamBudget.cache_dir")
            )

    @property
    def effective_block_budget_bytes(self) -> int:
        """Tightest single-block ceiling ``min(ram_budget_bytes, vram_budget_bytes)``."""
        return min(self.ram_budget_bytes, self.vram_budget_bytes)

    def to_json(self) -> dict[str, Any]:
        return {
            "cache_dir": None if self.cache_dir is None else str(self.cache_dir),
            "ram_budget_bytes": self.ram_budget_bytes,
            "vram_budget_bytes": self.vram_budget_bytes,
        }


@dataclass(frozen=True)
class ActivationCheckpoint:
    """Content-hashed boundary activation ``H_l`` for direct windowed streaming resume."""

    layer_index: int
    shape: tuple[int, ...]
    dtype: str
    digest: str
    path: Path | None
    probe_digest: str
    provenance: ActivationProvenance

    def __post_init__(self) -> None:
        _check_strict_int(
            self.layer_index,
            "ActivationCheckpoint.layer_index",
            min_value=0,
            max_value=_MAX_INT64,
        )
        if type(self.shape) is not tuple or not self.shape:
            raise DonorError(
                "ActivationCheckpoint.shape must be a non-empty tuple of positive ints, "
                f"got {self.shape!r}",
                code="donor.invalid",
            )
        for i, dim in enumerate(self.shape):
            _check_strict_int(
                dim,
                f"ActivationCheckpoint.shape[{i}]",
                min_value=1,
                max_value=_MAX_INT64,
            )
        dtype_s = _check_utf8_str(self.dtype, "ActivationCheckpoint.dtype", allow_empty=False)
        try:
            dt = dtype_from_name(dtype_s)
        except Exception:
            raise DonorError(
                f"ActivationCheckpoint.dtype is not a known arah dtype: {dtype_s!r}",
                code="donor.invalid",
            ) from None
        if dt == torch.bool or dt.is_complex:
            raise DonorError(
                f"ActivationCheckpoint.dtype must be a real non-bool dtype, got {dtype_s!r}",
                code="donor.invalid",
            )
        _check_hex64(self.digest, "ActivationCheckpoint.digest")
        if self.path is not None:
            object.__setattr__(self, "path", _check_path(self.path, "ActivationCheckpoint.path"))
        _check_hex64(self.probe_digest, "ActivationCheckpoint.probe_digest")
        if type(self.provenance) is not str or self.provenance not in _PROVENANCES:
            raise DonorError(
                f"ActivationCheckpoint.provenance must be one of {sorted(_PROVENANCES)}, "
                f"got {self.provenance!r}",
                code="donor.invalid",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "dtype": self.dtype,
            "layer_index": self.layer_index,
            "path": None if self.path is None else str(self.path),
            "probe_digest": self.probe_digest,
            "provenance": self.provenance,
            "shape": list(self.shape),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> ActivationCheckpoint:
        if not isinstance(d, Mapping):
            raise DonorError(
                f"ActivationCheckpoint JSON must be an object, got {type(d).__name__}",
                code="donor.invalid",
            )
        actual = set(d)
        if actual != _CKPT_KEYS:
            missing = sorted(_CKPT_KEYS - actual)
            extra = sorted(map(str, actual - _CKPT_KEYS))
            raise DonorError(
                f"ActivationCheckpoint JSON needs exact keys {sorted(_CKPT_KEYS)}; "
                f"missing {missing}, unexpected {extra}",
                code="donor.invalid",
            )
        shape_raw = d["shape"]
        if type(shape_raw) is not list:
            raise DonorError(
                f"ActivationCheckpoint.shape must be a JSON list, got {type(shape_raw).__name__}",
                code="donor.invalid",
            )
        return cls(
            layer_index=d["layer_index"],
            shape=tuple(shape_raw),
            dtype=d["dtype"],
            digest=d["digest"],
            path=d["path"],
            probe_digest=d["probe_digest"],
            provenance=d["provenance"],
        )

    def load(self) -> torch.Tensor:
        """Load and digest-verify this checkpoint from disk."""
        return load_activation_checkpoint(self)


def save_activation_checkpoint(
    tensor: torch.Tensor,
    *,
    layer_index: int,
    probe_digest: str,
    provenance: ActivationProvenance,
    cache_dir: Path | None,
) -> ActivationCheckpoint:
    """Compute content digest of ``tensor`` and optionally atomically persist to ``cache_dir``."""
    _check_strict_int(layer_index, "layer_index", min_value=0)
    _check_hex64(probe_digest, "probe_digest")
    if type(provenance) is not str or provenance not in _PROVENANCES:
        raise DonorError(
            f"provenance must be one of {sorted(_PROVENANCES)}, got {provenance!r}",
            code="donor.invalid",
        )
    t = _check_real_finite_tensor(tensor, "activation", min_ndim=1).detach().cpu().contiguous()
    act_digest = tensor_id.digest(t)
    t_dtype = dtype_name(t.dtype)
    t_shape = tuple(int(d) for d in t.shape)

    saved_path: Path | None = None
    if cache_dir is not None:
        cdir = _check_path(cache_dir, "cache_dir")
        import safetensors.torch

        key_digest = canonical_digest([act_digest, probe_digest, provenance])
        fname = f"act_L{layer_index}_{act_digest[:16]}_{key_digest[:16]}.safetensors"
        target = cdir / fname
        meta = {
            "layer_index": str(layer_index),
            "digest": act_digest,
            "probe_digest": probe_digest,
            "provenance": provenance,
        }
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".act_tmp_", suffix=".safetensors", dir=str(cdir)
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                safetensors.torch.save_file({"activation": t}, str(tmp_path), metadata=meta)
                os.replace(tmp_path, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise
        except OSError as exc:
            raise DonorError(
                f"failed to save activation checkpoint to {cdir}: {exc}",
                code="donor.io",
                path=str(cdir),
            ) from exc
        saved_path = target

    return ActivationCheckpoint(
        layer_index=layer_index,
        shape=t_shape,
        dtype=t_dtype,
        digest=act_digest,
        path=saved_path,
        probe_digest=probe_digest,
        provenance=provenance,
    )


def load_activation_checkpoint(checkpoint: ActivationCheckpoint) -> torch.Tensor:
    """Load an :class:`ActivationCheckpoint` from disk and verify metadata, shape, dtype, digest."""
    if not isinstance(checkpoint, ActivationCheckpoint):
        raise DonorError(
            f"load_activation_checkpoint expects ActivationCheckpoint, "
            f"got {type(checkpoint).__name__}",
            code="donor.invalid",
        )
    if checkpoint.path is None:
        raise DonorError(
            f"ActivationCheckpoint(layer_index={checkpoint.layer_index}) has no on-disk path",
            code="donor.stream_resume",
            hint="set StreamBudget(cache_dir=...) and save_checkpoints=True to persist activations",
        )
    if not checkpoint.path.is_file():
        raise DonorError(
            f"activation checkpoint file not found: {checkpoint.path}",
            code="donor.not_found",
            path=str(checkpoint.path),
        )

    import safetensors

    expected_meta = {
        "layer_index": str(checkpoint.layer_index),
        "digest": checkpoint.digest,
        "probe_digest": checkpoint.probe_digest,
        "provenance": checkpoint.provenance,
    }
    try:
        with safetensors.safe_open(str(checkpoint.path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if keys != {"activation"}:
                raise DonorDigestError(
                    f"activation checkpoint {checkpoint.path.name!r} must contain only "
                    f"'activation' tensor, got {sorted(keys)}",
                    code="donor.digest",
                    path=str(checkpoint.path),
                )
            meta = f.metadata()
            if meta is None or meta != expected_meta:
                raise DonorDigestError(
                    f"activation checkpoint {checkpoint.path.name!r} metadata missing or "
                    "does not match checkpoint",
                    code="donor.digest",
                    path=str(checkpoint.path),
                )
            t = f.get_tensor("activation").clone(memory_format=torch.contiguous_format)
    except DonorDigestError:
        raise
    except Exception as exc:
        raise DonorDigestError(
            f"activation checkpoint {checkpoint.path.name!r} is corrupt or unreadable: {exc}",
            code="donor.digest",
            path=str(checkpoint.path),
        ) from None

    expected_dtype = dtype_from_name(checkpoint.dtype)
    if tuple(t.shape) != checkpoint.shape or t.dtype != expected_dtype:
        raise DonorDigestError(
            f"activation checkpoint shape/dtype mismatch: expected "
            f"({checkpoint.shape}, {checkpoint.dtype}), "
            f"got ({tuple(t.shape)}, {dtype_name(t.dtype)})",
            code="donor.digest",
            path=str(checkpoint.path),
        )
    actual_digest = tensor_id.digest(t)
    if actual_digest != checkpoint.digest:
        raise DonorDigestError(
            f"activation checkpoint digest mismatch: expected {checkpoint.digest[:16]}, "
            f"got {actual_digest[:16]}",
            code="donor.digest",
            path=str(checkpoint.path),
        )
    return _check_real_finite_tensor(
        t, f"activation checkpoint {checkpoint.path.name!r}", min_ndim=1
    )


@dataclass(frozen=True)
class StreamBlockSpec:
    """Specification of one streamable donor block (required tensor names + forward function)."""

    block_index: int
    tensor_names: tuple[str, ...]
    forward_fn: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], torch.Tensor]

    def __post_init__(self) -> None:
        _check_strict_int(self.block_index, "StreamBlockSpec.block_index", min_value=0)
        names = _check_tensor_name_seq(self.tensor_names, "StreamBlockSpec.tensor_names")
        object.__setattr__(self, "tensor_names", names)
        if not callable(self.forward_fn):
            raise DonorError(
                "StreamBlockSpec.forward_fn must be callable, "
                f"got {type(self.forward_fn).__name__}",
                code="donor.invalid",
            )


@dataclass(frozen=True)
class StreamRunResult:
    """Result of streaming a contiguous window of donor blocks under a strict memory ceiling."""

    output: torch.Tensor
    start_layer: int
    end_layer: int
    blocks_executed: tuple[int, ...]
    checkpoints: Mapping[int, ActivationCheckpoint]
    output_checkpoint: ActivationCheckpoint
    bytes_paged_from_disk: int
    peak_block_bytes: int
    total_donor_bytes: int
    fraction_of_donor_touched: float
    probe_digest: str
    epistemic_tag: Literal["local-slice-activated"] = "local-slice-activated"

    def to_json(self) -> dict[str, Any]:
        return {
            "blocks_executed": list(self.blocks_executed),
            "bytes_paged_from_disk": self.bytes_paged_from_disk,
            "checkpoints": {str(k): v.to_json() for k, v in sorted(self.checkpoints.items())},
            "end_layer": self.end_layer,
            "epistemic_tag": self.epistemic_tag,
            "fraction_of_donor_touched": _canonical_zero(self.fraction_of_donor_touched),
            "output_checkpoint": self.output_checkpoint.to_json(),
            "peak_block_bytes": self.peak_block_bytes,
            "probe_digest": self.probe_digest,
            "start_layer": self.start_layer,
            "total_donor_bytes": self.total_donor_bytes,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())


# --------------------------------------------------------------------------- stream_layers


def stream_layers(
    donor: Donor,
    blocks: Sequence[StreamBlockSpec],
    probe_inputs: torch.Tensor | None,
    *,
    budget: StreamBudget,
    start_layer: int = 0,
    end_layer: int | None = None,
    cached_input: ActivationCheckpoint | None = None,
    save_checkpoints: bool = True,
    provenance: ActivationProvenance = "local-synthetic-probe",
) -> StreamRunResult:
    """Stream blocks ``[start_layer, end_layer)`` one at a time, evicting views after each block.

    Checks every selected block's estimated byte footprint against ``budget.ram_budget_bytes``,
    ``budget.vram_budget_bytes``, and ``donor.budget_bytes`` BEFORE loading any tensor.
    Between every pair of blocks (and in ``finally`` on any exception, with traceback frames
    cleared), asserts ``donor.resident_bytes() == 0``.
    """
    d_handle = _check_donor_handle(donor, "stream_layers(donor=...)")
    if not isinstance(budget, StreamBudget):
        raise DonorError(
            f"stream_layers(budget=...) expects StreamBudget, got {type(budget).__name__}",
            code="donor.invalid",
        )
    _check_strict_int(start_layer, "stream_layers(start_layer=...)", min_value=0)
    if end_layer is not None:
        _check_strict_int(end_layer, "stream_layers(end_layer=...)", min_value=1)
        if end_layer <= start_layer:
            raise DonorError(
                f"end_layer ({end_layer}) must be > start_layer ({start_layer})",
                code="donor.invalid",
            )
    _check_strict_bool(save_checkpoints, "stream_layers(save_checkpoints=...)")
    if type(provenance) is not str or provenance not in _PROVENANCES:
        raise DonorError(
            f"provenance must be one of {sorted(_PROVENANCES)}, got {provenance!r}",
            code="donor.invalid",
        )

    if (
        isinstance(blocks, str | bytes | bytearray)
        or not isinstance(blocks, Sequence)
        or not blocks
    ):
        raise DonorError(
            "stream_layers(blocks=...) must be a non-empty sequence of StreamBlockSpec",
            code="donor.invalid",
        )

    seen_indices: set[int] = set()
    validated_blocks: list[StreamBlockSpec] = []
    for i, b in enumerate(blocks):
        if not isinstance(b, StreamBlockSpec):
            raise DonorError(
                f"blocks[{i}] must be StreamBlockSpec, got {type(b).__name__}",
                code="donor.invalid",
            )
        if b.block_index in seen_indices:
            raise DonorError(
                f"blocks contains duplicate block_index {b.block_index}",
                code="donor.invalid",
            )
        seen_indices.add(b.block_index)
        validated_blocks.append(b)

    validated_blocks.sort(key=lambda b: b.block_index)
    effective_end = validated_blocks[-1].block_index + 1 if end_layer is None else end_layer
    selected = [b for b in validated_blocks if start_layer <= b.block_index < effective_end]
    if not selected:
        raise DonorError(
            f"no blocks fall in window [{start_layer}, {effective_end})",
            code="donor.invalid",
        )

    # Resolve initial hidden state (either from cached_input or probe_inputs).
    if cached_input is not None:
        if not isinstance(cached_input, ActivationCheckpoint):
            raise DonorError(
                f"cached_input must be ActivationCheckpoint or None, "
                f"got {type(cached_input).__name__}",
                code="donor.invalid",
            )
        if cached_input.layer_index != selected[0].block_index:
            raise DonorError(
                f"cached_input.layer_index ({cached_input.layer_index}) does not match "
                f"window start block_index ({selected[0].block_index})",
                code="donor.stream_resume",
            )
        if probe_inputs is not None:
            p_tensor = _check_real_finite_tensor(probe_inputs, "probe_inputs", min_ndim=1)
            p_digest = tensor_id.digest(p_tensor.detach().cpu())
            if p_digest != cached_input.probe_digest:
                raise DonorDigestError(
                    "probe_inputs digest does not match cached_input.probe_digest",
                    code="donor.digest",
                )
        hidden = _check_real_finite_tensor(
            load_activation_checkpoint(cached_input), "cached_input activation", min_ndim=1
        )
        probe_digest = cached_input.probe_digest
        eff_provenance: ActivationProvenance = cached_input.provenance
    else:
        if probe_inputs is None:
            raise DonorError(
                "probe_inputs must be provided when cached_input is None",
                code="donor.invalid",
            )
        hidden = _check_real_finite_tensor(probe_inputs, "probe_inputs", min_ndim=1).detach()
        probe_digest = tensor_id.digest(hidden.cpu())
        eff_provenance = provenance

    if d_handle.resident_bytes() != 0:
        raise DonorError(
            f"donor must have resident_bytes() == 0 before streaming, "
            f"found {d_handle.resident_bytes()} live bytes",
            code="donor.resident_not_empty",
            hint="release all live donor views before calling stream_layers",
        )

    # Pre-flight metadata and budget verification (ZERO tensor payload I/O).
    block_byte_sizes: list[int] = []
    for blk in selected:
        blk_bytes = 0
        for tname in blk.tensor_names:
            blk_bytes += d_handle.info(tname).extent_bytes
        _check_block_budget(blk_bytes, budget, d_handle, label=f"block[{blk.block_index}]")
        block_byte_sizes.append(blk_bytes)

    total_donor_bytes = _total_donor_unique_bytes(d_handle)
    bytes_paged_from_disk = 0
    peak_block_bytes = 0
    unique_touched: dict[tuple[int, str, int, int], int] = {}
    checkpoints: dict[int, ActivationCheckpoint] = {}
    blocks_executed: list[int] = []

    cache_target = budget.cache_dir if save_checkpoints else None
    outer_exc = sys.exc_info()[1]

    with torch.no_grad():
        for blk, blk_bytes in zip(selected, block_byte_sizes, strict=True):
            _assert_evicted(d_handle, f"before block {blk.block_index}")
            weights: dict[str, torch.Tensor] = {}
            next_hidden: torch.Tensor | None = None
            raw_out: Any = None
            checked_out: torch.Tensor | None = None
            try:
                for tname in blk.tensor_names:
                    info = d_handle.info(tname)
                    key = (info.file, info.storage_key, info.offset, info.extent_bytes)
                    if key not in unique_touched:
                        unique_touched[key] = info.nbytes
                    weights[tname] = d_handle.view(tname)

                bytes_paged_from_disk += blk_bytes
                if blk_bytes > peak_block_bytes:
                    peak_block_bytes = blk_bytes

                try:
                    raw_out = blk.forward_fn(hidden, MappingProxyType(weights))
                except ArahError:
                    raise
                except BaseException as fwd_exc:
                    _clear_inner_traceback_frames(fwd_exc, stop_at=outer_exc)
                    raise DonorError(
                        f"block {blk.block_index} forward_fn raised "
                        f"{type(fwd_exc).__name__}: {fwd_exc}",
                        code="donor.stream_forward",
                        path=f"block[{blk.block_index}]",
                    ) from None

                checked_out = _check_real_finite_tensor(
                    raw_out, f"block[{blk.block_index}] output", min_ndim=1
                )
                if _shares_any_storage(checked_out, weights):
                    next_hidden = checked_out.detach().clone()
                else:
                    next_hidden = checked_out.detach()
            except BaseException as exc:
                next_hidden = None
                _clear_inner_traceback_frames(exc, stop_at=outer_exc)
                raise
            finally:
                raw_out = None
                checked_out = None
                weights.clear()
                del weights
                if d_handle.resident_bytes() != 0:
                    gc.collect()

            _assert_evicted(d_handle, f"after block {blk.block_index}")
            assert next_hidden is not None
            hidden = next_hidden
            boundary_idx = blk.block_index + 1
            ckpt = save_activation_checkpoint(
                hidden,
                layer_index=boundary_idx,
                probe_digest=probe_digest,
                provenance=eff_provenance,
                cache_dir=cache_target,
            )
            checkpoints[boundary_idx] = ckpt
            blocks_executed.append(blk.block_index)

    touched_bytes = sum(unique_touched.values())
    fraction_touched = (
        min(1.0, touched_bytes / float(total_donor_bytes)) if total_donor_bytes > 0 else 0.0
    )
    final_boundary = blocks_executed[-1] + 1
    return StreamRunResult(
        output=hidden,
        start_layer=selected[0].block_index,
        end_layer=final_boundary,
        blocks_executed=tuple(blocks_executed),
        checkpoints=MappingProxyType(checkpoints),
        output_checkpoint=checkpoints[final_boundary],
        bytes_paged_from_disk=bytes_paged_from_disk,
        peak_block_bytes=peak_block_bytes,
        total_donor_bytes=total_donor_bytes,
        fraction_of_donor_touched=_canonical_zero(fraction_touched),
        probe_digest=probe_digest,
        epistemic_tag="local-slice-activated",
    )


# --------------------------------------------------------------------------- Sparse MoE Paging


@dataclass(frozen=True)
class MoEBlockSpec:
    """Specification of a sparse MoE block for touch-only-active-experts paging."""

    block_index: int
    router_name: str
    expert_tensor_map: Mapping[int, tuple[str, ...]]
    top_k: int
    expert_forward_fn: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], torch.Tensor]
    shared_expert_names: tuple[str, ...] = ()
    shared_forward_fn: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], torch.Tensor] | None = (
        None
    )

    def __post_init__(self) -> None:
        _check_strict_int(self.block_index, "MoEBlockSpec.block_index", min_value=0)
        _check_utf8_str(self.router_name, "MoEBlockSpec.router_name", allow_empty=False)
        if not isinstance(self.expert_tensor_map, Mapping) or not self.expert_tensor_map:
            raise DonorError(
                "MoEBlockSpec.expert_tensor_map must be a non-empty mapping",
                code="donor.invalid",
            )
        normalized: dict[int, tuple[str, ...]] = {}
        for raw_k, raw_v in self.expert_tensor_map.items():
            eid = _check_strict_int(raw_k, "MoEBlockSpec.expert_tensor_map key", min_value=0)
            tnames = _check_tensor_name_seq(
                raw_v, f"MoEBlockSpec.expert_tensor_map[{eid}]", allow_empty=False
            )
            normalized[eid] = tnames
        expected_ids = set(range(len(normalized)))
        if set(normalized) != expected_ids:
            raise DonorError(
                f"MoEBlockSpec.expert_tensor_map keys must be contiguous 0..{len(normalized) - 1}, "
                f"got {sorted(normalized)}",
                code="donor.invalid",
            )
        object.__setattr__(self, "expert_tensor_map", MappingProxyType(normalized))

        k = _check_strict_int(self.top_k, "MoEBlockSpec.top_k", min_value=1)
        if k > len(normalized):
            raise DonorError(
                f"MoEBlockSpec.top_k ({k}) must be <= total experts ({len(normalized)})",
                code="donor.invalid",
            )
        if not callable(self.expert_forward_fn):
            raise DonorError(
                f"MoEBlockSpec.expert_forward_fn must be callable, "
                f"got {type(self.expert_forward_fn).__name__}",
                code="donor.invalid",
            )
        shared = _check_tensor_name_seq(
            self.shared_expert_names, "MoEBlockSpec.shared_expert_names", allow_empty=True
        )
        object.__setattr__(self, "shared_expert_names", shared)
        if self.shared_forward_fn is not None and not callable(self.shared_forward_fn):
            raise DonorError(
                f"MoEBlockSpec.shared_forward_fn must be callable or None, "
                f"got {type(self.shared_forward_fn).__name__}",
                code="donor.invalid",
            )


@dataclass(frozen=True)
class MoERoutingCapacityReport:
    """Exact MoE routing capacity, load-balancing, collapse, and top-k truncation barriers."""

    n_experts: int
    top_k: int
    capacity_factor: float
    expert_fractions: tuple[float, ...]
    load_variance: float
    switch_aux_loss: float
    switch_cross_aux_loss: float | None
    per_expert_drop_bounds: tuple[float, ...]
    max_single_expert_drop_bound: float
    global_capacity_drop_floor: float
    total_token_drop_rate: float
    renyi2_effective_experts: float
    max_expert_fraction: float
    collapse_effective_experts_upper_bound: float
    tight_collapse_upper_bound: float
    effective_utilization: float
    active_flops_speedup: float
    tail_mass_tau: float | None
    topk_l1_shift: float | None
    topk_tv_shift: float | None
    max_tail_mass_tau: float | None
    max_topk_l1_shift: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "active_flops_speedup": self.active_flops_speedup,
            "capacity_factor": self.capacity_factor,
            "collapse_effective_experts_upper_bound": self.collapse_effective_experts_upper_bound,
            "effective_utilization": self.effective_utilization,
            "expert_fractions": list(self.expert_fractions),
            "global_capacity_drop_floor": self.global_capacity_drop_floor,
            "load_variance": self.load_variance,
            "max_expert_fraction": self.max_expert_fraction,
            "max_single_expert_drop_bound": self.max_single_expert_drop_bound,
            "max_tail_mass_tau": self.max_tail_mass_tau,
            "max_topk_l1_shift": self.max_topk_l1_shift,
            "n_experts": self.n_experts,
            "per_expert_drop_bounds": list(self.per_expert_drop_bounds),
            "renyi2_effective_experts": self.renyi2_effective_experts,
            "switch_aux_loss": self.switch_aux_loss,
            "switch_cross_aux_loss": self.switch_cross_aux_loss,
            "tail_mass_tau": self.tail_mass_tau,
            "tight_collapse_upper_bound": self.tight_collapse_upper_bound,
            "top_k": self.top_k,
            "topk_l1_shift": self.topk_l1_shift,
            "topk_tv_shift": self.topk_tv_shift,
            "total_token_drop_rate": self.total_token_drop_rate,
        }


def _parse_prob_rows(
    values: object, name: str, *, expected_cols: int | None = None
) -> list[list[float]]:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex() or not values.dtype.is_floating_point:
            raise DonorError(
                f"{name} must be real floating-point, got {values.dtype}", code="donor.invalid"
            )
        t = values.detach().to("cpu", dtype=torch.float64)
        if t.ndim == 1:
            rows_raw: list[list[Any]] = [t.tolist()]
        elif t.ndim == 2:
            rows_raw = t.tolist()
        else:
            raise DonorError(f"{name} must be 1-D or 2-D, got {t.ndim}-D", code="donor.invalid")
    elif isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or np.iscomplexobj(values) or values.dtype.kind not in "fiu":
            raise DonorError(
                f"{name} must be real numeric, got {values.dtype}", code="donor.invalid"
            )
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            rows_raw = [arr.tolist()]
        elif arr.ndim == 2:
            rows_raw = arr.tolist()
        else:
            raise DonorError(f"{name} must be 1-D or 2-D, got {arr.ndim}-D", code="donor.invalid")
    elif isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise DonorError(f"{name} must be a sequence, ndarray, or tensor", code="donor.invalid")
    else:
        if len(values) == 0:
            raise DonorError(f"{name} must be non-empty", code="donor.invalid")
        if isinstance(values[0], Sequence) and not isinstance(values[0], (str, bytes, bytearray)):
            rows_raw = [list(r) for r in values]
        else:
            rows_raw = [list(values)]

    if not rows_raw or any(len(r) == 0 for r in rows_raw):
        raise DonorError(f"{name} must be non-empty", code="donor.invalid")
    ncols = len(rows_raw[0])
    if expected_cols is not None and ncols != expected_cols:
        raise DonorError(
            f"{name} last dimension ({ncols}) must equal n_experts ({expected_cols})",
            code="donor.invalid",
        )
    out: list[list[float]] = []
    for ri, r in enumerate(rows_raw):
        if len(r) != ncols:
            raise DonorError(
                f"{name}[{ri}] has ragged length {len(r)} != {ncols}", code="donor.invalid"
            )
        clean_r: list[float] = []
        for ci, x in enumerate(r):
            if isinstance(x, (bool, np.bool_)) or not isinstance(
                x, (int, float, np.integer, np.floating)
            ):
                raise DonorError(
                    f"{name}[{ri}][{ci}] must be a finite real number, got {type(x).__name__}",
                    code="donor.invalid",
                )
            try:
                fx = float(x)
            except OverflowError as exc:
                raise DonorError(
                    f"{name}[{ri}][{ci}] overflows float64",
                    code="donor.invalid",
                ) from exc
            if not math.isfinite(fx) or fx < 0.0:
                raise DonorError(
                    f"{name}[{ri}][{ci}] must be finite and >= 0, got {x!r}",
                    code="donor.invalid",
                )
            clean_r.append(_canonical_zero(fx))
        s = math.fsum(clean_r)
        if abs(s - 1.0) > 1e-5:
            raise DonorError(
                f"{name}[{ri}] probabilities must sum to 1.0 within 1e-5, got {s!r}",
                code="donor.invalid",
            )
        out.append(clean_r)
    return out


def _check_capacity_factor(capacity_factor: object) -> float:
    if isinstance(capacity_factor, (bool, np.bool_)) or not isinstance(
        capacity_factor, (int, float, np.integer, np.floating)
    ):
        raise DonorError(
            f"capacity_factor must be a finite positive float, got {capacity_factor!r}",
            code="donor.invalid",
        )
    try:
        cap_f = float(capacity_factor)
    except OverflowError as exc:
        raise DonorError(
            f"capacity_factor overflows float64, got {capacity_factor!r}",
            code="donor.invalid",
        ) from exc
    if not math.isfinite(cap_f) or cap_f <= 0.0:
        raise DonorError(
            f"capacity_factor must be finite and > 0, got {capacity_factor!r}",
            code="donor.invalid",
        )
    return _canonical_zero(cap_f)


def moe_routing_capacity_audit(
    expert_fractions: Sequence[float] | NDArray[Any] | torch.Tensor,
    *,
    capacity_factor: float = 1.0,
    top_k: int = 1,
    router_probs: Sequence[float]
    | Sequence[Sequence[float]]
    | NDArray[Any]
    | torch.Tensor
    | None = None,
) -> MoERoutingCapacityReport:
    """Compute exact MoE routing capacity, load-balancing, collapse, and top-k truncation barriers.

    Computes:
    * Switch load-balancing identity ``L_aux = 1 + E * sum((f_i - 1/E)^2) = E * sum(f_i^2)``;
    * per-expert and global capacity-factor token-drop lower bounds
      ``D >= max(0, f_j - C/E)`` and ``D >= max(0, 1 - C)``;
    * Renyi-2 effective expert count ``N_eff = (sum p_i^2)^{-1}`` and collapse upper bounds
      ``N_eff <= 1 / p_max^2`` and ``N_eff <= 1 / (p_max^2 + (1 - p_max)^2 / (E - 1))``;
    * active FLOPs speedup ``E / top_k``;
    * exact top-k truncation tail ``L^1`` shift ``2 * tau`` and TV shift ``tau`` when
      ``router_probs`` is supplied.
    """
    frac_rows = _parse_prob_rows(expert_fractions, "expert_fractions")
    if len(frac_rows) != 1:
        raise DonorError(
            "expert_fractions must be a 1-D probability vector over E experts",
            code="donor.invalid",
        )
    fracs = frac_rows[0]
    n_experts = len(fracs)
    k = _check_strict_int(top_k, "top_k", min_value=1, max_value=n_experts)
    cap_f = _check_capacity_factor(capacity_factor)

    inv_e = 1.0 / n_experts
    load_var = _canonical_zero(math.fsum((f - inv_e) ** 2 for f in fracs))
    switch_aux = _canonical_zero(1.0 + n_experts * load_var)

    cap_per_expert = cap_f / n_experts
    per_exp_drops = tuple(_canonical_zero(max(0.0, f - cap_per_expert)) for f in fracs)
    max_single_drop = _canonical_zero(max(per_exp_drops))
    global_drop_floor = _canonical_zero(max(0.0, 1.0 - cap_f))
    total_drop = _canonical_zero(math.fsum(per_exp_drops))

    switch_cross: float | None = None
    tail_tau: float | None = None
    l1_shift: float | None = None
    tv_shift: float | None = None
    max_tau: float | None = None
    max_l1: float | None = None

    if router_probs is not None:
        r_rows = _parse_prob_rows(router_probs, "router_probs", expected_cols=n_experts)
        n_tok = len(r_rows)
        mean_p = [
            _canonical_zero(math.fsum(r_rows[t][e] for t in range(n_tok)) / n_tok)
            for e in range(n_experts)
        ]
        switch_cross = _canonical_zero(
            n_experts * math.fsum(f * p for f, p in zip(fracs, mean_p, strict=True))
        )
        taus: list[float] = []
        for row in r_rows:
            sorted_desc = sorted(row, reverse=True)
            tau_t = _canonical_zero(max(0.0, math.fsum(sorted_desc[k:])))
            taus.append(tau_t)
        tail_tau = _canonical_zero(math.fsum(taus) / n_tok)
        max_tau = _canonical_zero(max(taus))
        l1_shift = _canonical_zero(2.0 * tail_tau)
        tv_shift = tail_tau
        max_l1 = _canonical_zero(2.0 * max_tau)
        p_for_renyi = mean_p
    else:
        p_for_renyi = fracs

    sum_p_sq = math.fsum(p * p for p in p_for_renyi)
    renyi2 = _canonical_zero(1.0 / sum_p_sq)
    p_max = _canonical_zero(max(p_for_renyi))
    collapse_ub = _canonical_zero(min(float(n_experts), 1.0 / (p_max * p_max)))
    if n_experts > 1:
        denom_tight = p_max * p_max + ((1.0 - p_max) ** 2) / (n_experts - 1)
        tight_ub = _canonical_zero(1.0 / denom_tight)
    else:
        tight_ub = 1.0
    utilization = _canonical_zero(renyi2 / n_experts)
    flops_speedup = _canonical_zero(float(n_experts) / float(k))

    return MoERoutingCapacityReport(
        n_experts=n_experts,
        top_k=k,
        capacity_factor=_canonical_zero(cap_f),
        expert_fractions=tuple(fracs),
        load_variance=load_var,
        switch_aux_loss=switch_aux,
        switch_cross_aux_loss=switch_cross,
        per_expert_drop_bounds=per_exp_drops,
        max_single_expert_drop_bound=max_single_drop,
        global_capacity_drop_floor=global_drop_floor,
        total_token_drop_rate=total_drop,
        renyi2_effective_experts=renyi2,
        max_expert_fraction=p_max,
        collapse_effective_experts_upper_bound=collapse_ub,
        tight_collapse_upper_bound=tight_ub,
        effective_utilization=utilization,
        active_flops_speedup=flops_speedup,
        tail_mass_tau=tail_tau,
        topk_l1_shift=l1_shift,
        topk_tv_shift=tv_shift,
        max_tail_mass_tau=max_tau,
        max_topk_l1_shift=max_l1,
    )


@dataclass(frozen=True)
class MoEStreamResult:
    """Bit-identical sparse-MoE output plus exact active-expert paging and routing telemetry."""

    output: torch.Tensor
    block_index: int
    active_experts_touched: tuple[int, ...]
    total_experts: int
    fraction_experts_touched: float
    bytes_paged: int
    bytes_skipped: int
    routing_entropy: float
    per_expert_token_counts: tuple[int, ...]
    coactivation_matrix: NDArray[np.float64]
    epistemic_tag: Literal["local-slice-activated"] = "local-slice-activated"
    capacity_report: MoERoutingCapacityReport | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "active_experts_touched": list(self.active_experts_touched),
            "block_index": self.block_index,
            "bytes_paged": self.bytes_paged,
            "bytes_skipped": self.bytes_skipped,
            "coactivation_matrix": self.coactivation_matrix.tolist(),
            "epistemic_tag": self.epistemic_tag,
            "fraction_experts_touched": _canonical_zero(self.fraction_experts_touched),
            "per_expert_token_counts": list(self.per_expert_token_counts),
            "routing_entropy": _canonical_zero(self.routing_entropy),
            "total_experts": self.total_experts,
        }
        if self.capacity_report is not None:
            out["capacity_report"] = self.capacity_report.to_json()
        return out

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())


def stream_moe_block(
    donor: Donor,
    spec: MoEBlockSpec,
    probe_inputs: torch.Tensor,
    *,
    budget: StreamBudget,
    router_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    capacity_factor: float | None = None,
) -> MoEStreamResult:
    """Execute one sparse MoE block while paging ONLY the router and triggered active experts.

    Inactive experts are NEVER passed to :meth:`~arah.donor.Donor.view`. Every view is
    evicted immediately after use with ``donor.resident_bytes() == 0`` enforced between steps.
    When ``capacity_factor`` is provided, also attaches an exact
    :class:`MoERoutingCapacityReport`.
    """
    d_handle = _check_donor_handle(donor, "stream_moe_block(donor=...)")
    if not isinstance(spec, MoEBlockSpec):
        raise DonorError(
            f"stream_moe_block(spec=...) expects MoEBlockSpec, got {type(spec).__name__}",
            code="donor.invalid",
        )
    if not isinstance(budget, StreamBudget):
        raise DonorError(
            f"stream_moe_block(budget=...) expects StreamBudget, got {type(budget).__name__}",
            code="donor.invalid",
        )
    if router_fn is not None and not callable(router_fn):
        raise DonorError(
            f"router_fn must be callable or None, got {type(router_fn).__name__}",
            code="donor.invalid",
        )
    checked_cap_f = None if capacity_factor is None else _check_capacity_factor(capacity_factor)

    x_in = _check_real_finite_tensor(probe_inputs, "probe_inputs", min_ndim=2).detach()
    leading_shape = tuple(int(d) for d in x_in.shape[:-1])
    d_model = int(x_in.shape[-1])
    x_flat = x_in.reshape(-1, d_model)
    n_tokens = int(x_flat.shape[0])
    n_experts = len(spec.expert_tensor_map)

    if d_handle.resident_bytes() != 0:
        raise DonorError(
            f"donor must have resident_bytes() == 0 before streaming MoE block, "
            f"found {d_handle.resident_bytes()} live bytes",
            code="donor.resident_not_empty",
        )

    # Validate metadata existence for router, shared experts, and expert map (zero I/O).
    router_info = d_handle.info(spec.router_name)
    _check_block_budget(
        router_info.extent_bytes, budget, d_handle, label=f"router[{spec.router_name}]"
    )
    shared_bytes = sum(d_handle.info(n).extent_bytes for n in spec.shared_expert_names)
    if spec.shared_expert_names:
        _check_block_budget(shared_bytes, budget, d_handle, label=f"moe[{spec.block_index}].shared")
    expert_bytes_map: dict[int, int] = {}
    for eid, tnames in spec.expert_tensor_map.items():
        expert_bytes_map[eid] = sum(d_handle.info(n).extent_bytes for n in tnames)

    bytes_paged = 0
    outer_exc = sys.exc_info()[1]

    with torch.no_grad():
        # Phase 1: Load ONLY the tiny router, compute top-k routing, immediately evict router view.
        router_view: torch.Tensor | None = None
        logits: Any = None
        checked_logits: torch.Tensor | None = None
        top_vals: torch.Tensor | None = None
        top_idx_raw: torch.Tensor | None = None
        try:
            router_view = d_handle.view(spec.router_name)
            bytes_paged += router_info.extent_bytes
            if router_fn is not None:
                try:
                    logits = router_fn(x_flat, router_view)
                except ArahError:
                    raise
                except BaseException as r_exc:
                    _clear_inner_traceback_frames(r_exc, stop_at=outer_exc)
                    raise DonorError(
                        f"router_fn raised {type(r_exc).__name__}: {r_exc}",
                        code="donor.stream_forward",
                        path=spec.router_name,
                    ) from None
            else:
                if not router_view.is_floating_point():
                    raise DonorError(
                        f"router tensor {spec.router_name!r} must be floating-point, "
                        f"got dtype {router_view.dtype}",
                        code="donor.invalid",
                        path=spec.router_name,
                    )
                if router_view.ndim != 2:
                    raise DonorError(
                        f"router tensor {spec.router_name!r} must be 2-D, "
                        f"got shape {tuple(router_view.shape)}",
                        code="donor.invalid",
                        path=spec.router_name,
                    )
                if router_view.shape == (n_experts, d_model):
                    logits = x_flat.to(dtype=router_view.dtype) @ router_view.T
                elif router_view.shape == (d_model, n_experts):
                    logits = x_flat.to(dtype=router_view.dtype) @ router_view
                else:
                    raise DonorError(
                        f"router tensor {spec.router_name!r} shape {tuple(router_view.shape)} "
                        f"incompatible with n_experts={n_experts}, d_model={d_model}",
                        code="donor.invalid",
                        path=spec.router_name,
                    )

            checked_logits = _check_real_finite_tensor(logits, "router logits", min_ndim=2)
            if not checked_logits.is_floating_point():
                raise DonorError(
                    f"router logits must be floating-point, got dtype {checked_logits.dtype}",
                    code="donor.invalid",
                    path=spec.router_name,
                )
            if tuple(checked_logits.shape) != (n_tokens, n_experts):
                raise DonorError(
                    f"router logits must have shape ({n_tokens}, {n_experts}), "
                    f"got {tuple(checked_logits.shape)}",
                    code="donor.invalid",
                )
            top_vals, top_idx_raw = torch.topk(checked_logits, k=spec.top_k, dim=-1)
            top_weights = torch.softmax(top_vals, dim=-1).detach().clone()
            top_idx = top_idx_raw.detach().clone()
            full_router_probs = torch.softmax(
                checked_logits.detach().to("cpu", dtype=torch.float64), dim=-1
            )
        except BaseException as exc:
            _clear_inner_traceback_frames(exc, stop_at=outer_exc)
            raise
        finally:
            router_view = None
            logits = None
            checked_logits = None
            top_vals = None
            top_idx_raw = None
            if d_handle.resident_bytes() != 0:
                gc.collect()

        _assert_evicted(d_handle, f"after router {spec.router_name!r}")

        # Tally per-expert token counts, active experts, and symmetric co-activation matrix.
        counts = [0] * n_experts
        coact = np.zeros((n_experts, n_experts), dtype=np.float64)
        top_idx_list: list[list[int]] = top_idx.cpu().tolist()
        for tok_experts in top_idx_list:
            for e in tok_experts:
                counts[e] += 1
            for a_pos in range(len(tok_experts)):
                ea = tok_experts[a_pos]
                for b_pos in range(a_pos + 1, len(tok_experts)):
                    eb = tok_experts[b_pos]
                    if ea != eb:
                        coact[ea, eb] += 1.0
                        coact[eb, ea] += 1.0
        coact.setflags(write=False)

        active_experts = tuple(e for e, c in enumerate(counts) if c > 0)
        bytes_skipped = sum(expert_bytes_map[e] for e in range(n_experts) if counts[e] == 0)

        # Pre-check budget for every ACTIVE expert before paging them (inactive experts skipped).
        for eid in active_experts:
            _check_block_budget(
                expert_bytes_map[eid],
                budget,
                d_handle,
                label=f"moe[{spec.block_index}].expert[{eid}]",
            )

        output_flat: torch.Tensor | None = None

        # Phase 2: Optional shared expert.
        if spec.shared_expert_names:
            shared_weights: dict[str, torch.Tensor] = {}
            s_out: Any = None
            checked_s: torch.Tensor | None = None
            try:
                for tname in spec.shared_expert_names:
                    shared_weights[tname] = d_handle.view(tname)
                bytes_paged += shared_bytes
                s_fn = spec.shared_forward_fn or spec.expert_forward_fn
                try:
                    s_out = s_fn(x_flat, MappingProxyType(shared_weights))
                except ArahError:
                    raise
                except BaseException as s_exc:
                    _clear_inner_traceback_frames(s_exc, stop_at=outer_exc)
                    raise DonorError(
                        f"shared expert forward raised {type(s_exc).__name__}: {s_exc}",
                        code="donor.stream_forward",
                        path=f"moe[{spec.block_index}].shared",
                    ) from None
                checked_s = _check_real_finite_tensor(s_out, "shared expert output", min_ndim=2)
                if not checked_s.is_floating_point():
                    raise DonorError(
                        f"shared expert output must be floating-point, got dtype {checked_s.dtype}",
                        code="donor.invalid",
                        path=f"moe[{spec.block_index}].shared",
                    )
                if checked_s.shape[0] != n_tokens:
                    raise DonorError(
                        f"shared expert output rows ({checked_s.shape[0]}) != "
                        f"n_tokens ({n_tokens})",
                        code="donor.shape_mismatch",
                        path=f"moe[{spec.block_index}].shared",
                    )
                output_flat = checked_s.detach().clone()
            except BaseException as exc:
                _clear_inner_traceback_frames(exc, stop_at=outer_exc)
                raise
            finally:
                s_out = None
                checked_s = None
                shared_weights.clear()
                del shared_weights
                if d_handle.resident_bytes() != 0:
                    gc.collect()
            _assert_evicted(d_handle, f"after shared expert in block {spec.block_index}")

        # Phase 3: Page ONLY triggered active experts, ONE AT A TIME, releasing immediately.
        for eid in active_experts:
            mask = top_idx == eid
            tok_pos, k_pos = torch.nonzero(mask, as_tuple=True)
            exp_in = x_flat[tok_pos]
            exp_gate = top_weights[tok_pos, k_pos].unsqueeze(-1)

            exp_weights: dict[str, torch.Tensor] = {}
            raw_y: Any = None
            checked_y: torch.Tensor | None = None
            weighted: torch.Tensor | None = None
            try:
                for tname in spec.expert_tensor_map[eid]:
                    exp_weights[tname] = d_handle.view(tname)
                bytes_paged += expert_bytes_map[eid]

                try:
                    raw_y = spec.expert_forward_fn(exp_in, MappingProxyType(exp_weights))
                except ArahError:
                    raise
                except BaseException as e_exc:
                    _clear_inner_traceback_frames(e_exc, stop_at=outer_exc)
                    raise DonorError(
                        f"expert {eid} forward_fn raised {type(e_exc).__name__}: {e_exc}",
                        code="donor.stream_forward",
                        path=f"moe[{spec.block_index}].expert[{eid}]",
                    ) from None

                if (
                    isinstance(raw_y, torch.Tensor)
                    and output_flat is not None
                    and raw_y.device != output_flat.device
                ):
                    raise DonorError(
                        f"expert {eid} output device {raw_y.device} does not match "
                        f"expected device {output_flat.device}",
                        code="donor.shape_mismatch",
                        path=f"moe[{spec.block_index}].expert[{eid}]",
                    )
                checked_y = _check_real_finite_tensor(raw_y, f"expert[{eid}] output", min_ndim=2)
                if not checked_y.is_floating_point():
                    raise DonorError(
                        f"expert {eid} output must be floating-point, got dtype {checked_y.dtype}",
                        code="donor.invalid",
                        path=f"moe[{spec.block_index}].expert[{eid}]",
                    )
                if checked_y.shape[0] != int(tok_pos.shape[0]):
                    raise DonorError(
                        f"expert {eid} output rows ({checked_y.shape[0]}) != routed tokens "
                        f"({int(tok_pos.shape[0])})",
                        code="donor.shape_mismatch",
                        path=f"moe[{spec.block_index}].expert[{eid}]",
                    )
                if output_flat is not None:
                    if checked_y.shape[1:] != output_flat.shape[1:]:
                        raise DonorError(
                            f"expert {eid} output trailing shape {tuple(checked_y.shape[1:])} "
                            f"does not match expected trailing shape "
                            f"{tuple(output_flat.shape[1:])}",
                            code="donor.shape_mismatch",
                            path=f"moe[{spec.block_index}].expert[{eid}]",
                        )
                    if checked_y.device != output_flat.device:
                        raise DonorError(
                            f"expert {eid} output device {checked_y.device} does not match "
                            f"expected device {output_flat.device}",
                            code="donor.shape_mismatch",
                            path=f"moe[{spec.block_index}].expert[{eid}]",
                        )
                gate_shape = (int(tok_pos.shape[0]),) + (1,) * (checked_y.ndim - 1)
                gate_cast = exp_gate.reshape(gate_shape).to(
                    dtype=checked_y.dtype, device=checked_y.device
                )
                weighted = (checked_y * gate_cast).detach()
                if output_flat is None:
                    output_flat = torch.zeros(
                        (n_tokens, *checked_y.shape[1:]),
                        dtype=checked_y.dtype,
                        device=checked_y.device,
                    )
                output_flat.index_add_(
                    0,
                    tok_pos.to(device=output_flat.device),
                    weighted.to(dtype=output_flat.dtype),
                )
            except BaseException as exc:
                _clear_inner_traceback_frames(exc, stop_at=outer_exc)
                raise
            finally:
                raw_y = None
                checked_y = None
                weighted = None
                exp_weights.clear()
                del exp_weights
                if d_handle.resident_bytes() != 0:
                    gc.collect()

            _assert_evicted(d_handle, f"after expert {eid} in block {spec.block_index}")

        assert output_flat is not None
        out_tensor = output_flat.reshape(*leading_shape, *output_flat.shape[1:])

    # Exact Shannon routing entropy (nats) over empirical expert selection distribution.
    total_assignments = sum(counts)
    entropy_terms = [
        -(c / total_assignments) * math.log(c / total_assignments) for c in counts if c > 0
    ]
    routing_entropy = _canonical_zero(max(0.0, math.fsum(entropy_terms)))
    cap_report: MoERoutingCapacityReport | None = None
    if checked_cap_f is not None:
        expert_fractions = [c / total_assignments for c in counts]
        cap_report = moe_routing_capacity_audit(
            expert_fractions,
            capacity_factor=checked_cap_f,
            top_k=spec.top_k,
            router_probs=full_router_probs,
        )

    return MoEStreamResult(
        output=out_tensor,
        block_index=spec.block_index,
        active_experts_touched=active_experts,
        total_experts=n_experts,
        fraction_experts_touched=_canonical_zero(len(active_experts) / float(n_experts)),
        bytes_paged=bytes_paged,
        bytes_skipped=bytes_skipped,
        routing_entropy=routing_entropy,
        per_expert_token_counts=tuple(counts),
        coactivation_matrix=coact,
        epistemic_tag="local-slice-activated",
        capacity_report=cap_report,
    )
