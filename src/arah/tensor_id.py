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
the tensor in row-major chunks of ``CHUNK_BYTES`` bytes (at least one element per chunk).
Big-endian hosts raise :class:`~arah.errors.UnsupportedPlatformError`.
"""

import hashlib
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from arah._canonical import canonical_dumps
from arah._util import MAX_DIM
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
_DTYPE_BY_NAME.update(
    {
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
        "float8_e4m3fnuz": torch.float8_e4m3fnuz,
        "float8_e5m2fnuz": torch.float8_e5m2fnuz,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "uint64": torch.uint64,
    }
)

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
        dims: list[int] = []
        for d in self.shape:
            if isinstance(d, bool) or not isinstance(d, int | np.integer):
                raise RecipeError(
                    f"shape entries must be non-negative ints (not bool), got {self.shape!r}"
                )
            v = int(d)
            if v < 0 or v > MAX_DIM:
                raise RecipeError(f"shape entries must be in [0, 2**63 - 1], got {self.shape!r}")
            dims.append(v)
        object.__setattr__(self, "shape", tuple(dims))
        if not isinstance(self.dtype, torch.dtype):
            raise RecipeError(f"dtype must be a torch.dtype, got {self.dtype!r}")
        dtype_name(self.dtype)  # validate

    def to_json(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {"shape": list(self.shape), "dtype": dtype_name(self.dtype)}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "TensorSpec":
        """Inverse of :meth:`to_json`; raises ``RecipeError`` on malformed input."""
        if not isinstance(d, Mapping):
            raise RecipeError(f"TensorSpec JSON must be an object, got {type(d).__name__}")
        if set(d) != {"shape", "dtype"}:
            raise RecipeError(
                f"TensorSpec JSON needs exactly keys 'shape' and 'dtype', got {sorted(map(str, d))}"
            )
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


def _pieces(x: torch.Tensor, step: int) -> Iterator[torch.Tensor]:
    """Yield 1-D pieces of ``x`` in row-major order, each about ``step`` elements.

    Never materializes the whole tensor: a non-contiguous tensor is walked over its leading
    dimensions, and rows larger than a chunk are recursed into, so peak extra memory is about
    one chunk (at least one element).
    """
    n = x.numel()
    if n == 0:
        return
    if x.dim() == 0:
        yield x.reshape(1)
        return
    if x.is_contiguous():
        flat = x.view(-1)
        for i in range(0, n, step):
            yield flat[i : i + step]
        return
    row = n // x.shape[0]
    if row <= step:
        per = max(1, step // row)
        for i in range(0, x.shape[0], per):
            yield x[i : i + per].contiguous().view(-1)
    else:
        for i in range(x.shape[0]):
            yield from _pieces(x[i], step)


def chunks(t: torch.Tensor) -> Iterator[torch.Tensor]:
    """1-D pieces of ``t`` (detached) in row-major order, each about :data:`CHUNK_BYTES`
    (at least one element), without materializing the whole tensor."""
    x = t.detach()
    yield from _pieces(x, max(1, CHUNK_BYTES // x.element_size()))


def byte_chunks(t: torch.Tensor) -> Iterator[memoryview]:
    """The raw little-endian bytes of ``t``'s values in row-major order, one chunk of about
    :data:`CHUNK_BYTES` at a time (copied to the CPU per chunk). Lazy conjugate/negation
    views are resolved per chunk (never as a whole-tensor copy) and complex values
    interleaved (real, imag), as the digest layout says; this is what :func:`digest` hashes
    and what checkpoints write."""
    for piece in chunks(t):
        chunk = piece.cpu()
        if chunk.is_conj():
            chunk = chunk.resolve_conj()
        if chunk.is_neg():
            chunk = chunk.resolve_neg()
        chunk = chunk.contiguous()
        if chunk.stride(-1) != 1:  # size-1 views can keep a stray stride and still be "contiguous"
            chunk = chunk.clone(memory_format=torch.contiguous_format)
        if chunk.is_complex():
            chunk = torch.view_as_real(chunk)
        yield memoryview(chunk.view(torch.uint8).numpy())


def digest(t: torch.Tensor) -> str:
    """Return the 64-char hex sha256 digest of ``t`` (see module docstring for the layout)."""
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah tensor digests require a little-endian host; this host is {sys.byteorder}-endian"
        )
    _check_supported(t)
    header = canonical_dumps([_VERSION, dtype_name(t.dtype), list(t.shape), "le"])
    h = hashlib.sha256()
    h.update(header.encode("utf-8"))
    h.update(b"\n")
    for chunk in byte_chunks(t):
        h.update(chunk)
    return h.hexdigest()
