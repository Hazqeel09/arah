"""Tensor digests and tensor specs.

Digest byte layout (a file-format contract; changing it invalidates every stored digest)::

    sha256(
        header_utf8 + b"\\n" + raw
    )

* ``header_utf8`` is ``arah._canonical.canonical_dumps(["arah-tensor-v1", dtype_name,
  list(shape), "le"])`` encoded as UTF-8.
* ``b"\\n"`` is a single separator byte (0x0A).
* ``raw`` is the tensor's elements in C (row-major) order as little-endian bytes, with no
  padding. Complex dtypes are interleaved (real, imag). Lazy conjugate/negation views are
  resolved first, so the digest reflects values. Bool is one byte per element.

The digest is independent of strides, device, ``requires_grad`` and chunking. Hashing streams
the flattened tensor in chunks of ``CHUNK_BYTES`` bytes (at least one element per chunk).
Big-endian hosts raise :class:`~arah.errors.UnsupportedPlatformError`.
"""

import hashlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from arah._canonical import canonical_dumps
from arah.errors import RecipeError, UnsupportedPlatformError

CHUNK_BYTES = 16 * 1024 * 1024
"""Maximum bytes hashed per chunk (tests may monkeypatch this)."""

_VERSION = "arah-tensor-v1"

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}
for _n in (
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "uint16",
    "uint32",
    "uint64",
):
    if hasattr(torch, _n):
        _DTYPE_BY_NAME[_n] = getattr(torch, _n)

_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}


def dtype_name(dtype: torch.dtype) -> str:
    """Return the canonical name of a supported dtype; raise ``RecipeError`` otherwise."""
    try:
        return _NAME_BY_DTYPE[dtype]
    except KeyError:
        raise RecipeError(
            f"unsupported dtype {dtype}; supported: {sorted(_DTYPE_BY_NAME)}"
        ) from None


def dtype_from_name(name: str) -> torch.dtype:
    """Return the dtype for a canonical name; raise ``RecipeError`` if unknown."""
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError:
        raise RecipeError(
            f"unknown dtype name {name!r}; supported: {sorted(_DTYPE_BY_NAME)}"
        ) from None


@dataclass(frozen=True)
class TensorSpec:
    """Shape and dtype of a tensor."""

    shape: tuple[int, ...]
    dtype: torch.dtype

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple):
            raise RecipeError(f"shape must be a tuple of ints, got {self.shape!r}")
        for d in self.shape:
            if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                raise RecipeError(
                    f"shape entries must be non-negative ints (not bool), got {self.shape!r}"
                )
        dtype_name(self.dtype)  # validate

    def to_json(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {"shape": list(self.shape), "dtype": dtype_name(self.dtype)}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "TensorSpec":
        """Inverse of :meth:`to_json`; raises ``RecipeError`` on malformed input."""
        if "shape" not in d or "dtype" not in d:
            raise RecipeError(f"TensorSpec JSON needs 'shape' and 'dtype', got {sorted(d)}")
        shape = d["shape"]
        if not isinstance(shape, list):
            raise RecipeError(f"TensorSpec 'shape' must be a list, got {shape!r}")
        name = d["dtype"]
        if not isinstance(name, str):
            raise RecipeError(f"TensorSpec 'dtype' must be a string, got {name!r}")
        return cls(tuple(shape), dtype_from_name(name))


def _check_supported(t: torch.Tensor) -> None:
    if type(t) is not torch.Tensor and not isinstance(t, torch.nn.Parameter):
        raise RecipeError(
            f"cannot digest tensor subclass {type(t).__name__}; pass a plain torch.Tensor "
            "(e.g. materialize it first)"
        )
    if t.is_quantized:
        raise RecipeError("cannot digest quantized tensors; dequantize or store raw integers")
    if t.layout != torch.strided:
        raise RecipeError(f"cannot digest {t.layout} tensors; convert with .to_dense() first")
    if t.device.type == "meta":
        raise RecipeError("cannot digest meta tensors; they have no data")


def digest(t: torch.Tensor) -> str:
    """Return the 64-char hex sha256 digest of ``t`` (see module docstring for the layout)."""
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah tensor digests require a little-endian host; this host is {sys.byteorder}-endian"
        )
    _check_supported(t)
    name = dtype_name(t.dtype)
    shape = list(t.shape)
    x = t.detach()
    if x.is_conj():
        x = x.resolve_conj()
    if x.is_neg():
        x = x.resolve_neg()
    flat = x.reshape(-1)
    header = canonical_dumps([_VERSION, name, shape, "le"]).encode("utf-8")
    h = hashlib.sha256()
    h.update(header)
    h.update(b"\n")
    n = flat.numel()
    step = max(1, CHUNK_BYTES // flat.element_size())
    for i in range(0, n, step):
        chunk = flat[i : i + step].cpu().contiguous()
        if chunk.is_complex():
            chunk = torch.view_as_real(chunk)
        h.update(memoryview(chunk.view(torch.uint8).numpy()))
    return h.hexdigest()
