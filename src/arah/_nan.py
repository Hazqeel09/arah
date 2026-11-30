"""The canonical NaN bit pattern for every floating dtype, pinned.

arah's NaN rule: every NaN it produces or stores is the canonical quiet NaN, so digests are
bit-identical across reloads, devices and architectures. For float64 that is
``0x7FF8000000000000``; for narrower dtypes it is the value a CPU cast of that NaN gives
on this torch build, pinned here as a table so it can never drift (CUDA casts, for
example, can produce ``0x7FFF`` for float16/bfloat16).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import torch

from arah.errors import RecipeError

__all__ = ["CANONICAL_NAN_BITS", "canonical_nan", "canonicalize_nan"]

_BITS: dict[torch.dtype, int] = {
    torch.float64: 0x7FF8000000000000,
    torch.float32: 0x7FC00000,
    torch.float16: 0x7E00,
    torch.bfloat16: 0x7FC0,
}
for _name, _bits in (
    ("float8_e4m3fn", 0x7F),
    ("float8_e5m2", 0x7F),
    ("float8_e4m3fnuz", 0x80),
    ("float8_e5m2fnuz", 0x80),
):
    if hasattr(torch, _name):
        _BITS[getattr(torch, _name)] = _bits

CANONICAL_NAN_BITS: Mapping[torch.dtype, int] = MappingProxyType(_BITS)
"""Canonical NaN bit pattern per floating dtype (only dtypes this torch build has)."""

_INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits_for(dtype: torch.dtype) -> int:
    try:
        return CANONICAL_NAN_BITS[dtype]
    except KeyError:
        raise RecipeError(
            f"no canonical NaN is pinned for dtype {dtype}; supported floating dtypes: "
            f"{sorted(str(d) for d in CANONICAL_NAN_BITS)}"
        ) from None


def canonical_nan(dtype: torch.dtype, device: torch.device | str = "cpu") -> torch.Tensor:
    """The canonical NaN of ``dtype`` as a 0-d tensor on ``device`` (built from its bits)."""
    bits = _bits_for(dtype)
    size = torch.empty((), dtype=dtype).element_size()
    return torch.tensor(bits, dtype=_INT_OF_SIZE[size], device=device).view(dtype)


def canonicalize_nan(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` with every NaN replaced by the canonical NaN of its dtype.

    Out of place (``t`` is never modified) and a no-op returning ``t`` itself when it has no
    NaN or is not a floating dtype. Works on any device. Raises
    :class:`~arah.errors.RecipeError` for a floating dtype with no pinned canonical NaN.
    """
    if not t.is_floating_point():
        return t
    _bits_for(t.dtype)  # unpinned floating dtypes raise even when there is no NaN
    nan = t.isnan()
    if not bool(nan.any()):
        return t
    return torch.where(nan, canonical_nan(t.dtype, t.device), t)
