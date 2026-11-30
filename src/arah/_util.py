"""Small shared helpers: limits, the hex-digest grammar, float64 buffers, safe reprs."""

from __future__ import annotations

import re

import torch

__all__ = ["HEX64_RE", "MAX_DIM", "f64_zeros", "safe_repr"]

MAX_DIM = 2**63 - 1
"""Largest dimension (and element count) a tensor may have: what int64 can count."""

HEX64_RE = re.compile(r"[0-9a-f]{64}")
"""A sha256 hex digest: 64 lowercase hex characters (use ``fullmatch``)."""

_REPR_LIMIT = 80


def f64_zeros(shape: tuple[int, ...]) -> torch.Tensor:
    """A new float64 CPU tensor of zeros."""
    return torch.zeros(shape, dtype=torch.float64, device="cpu")


def safe_repr(value: object, limit: int = _REPR_LIMIT) -> str:
    """A repr for error messages that never shows a memory address.

    Functions, classes and other named callables become ``module:qualname``; any other
    object whose repr holds an address becomes ``<TypeName object>``. Long reprs are cut to
    ``limit`` characters.
    """
    qualname = getattr(value, "__qualname__", None)
    if callable(value) and isinstance(qualname, str):
        return f"{getattr(value, '__module__', None) or '?'}:{qualname}"
    try:
        text = repr(value)
    except Exception:  # a broken __repr__ must not hide the real error
        return f"<{type(value).__name__} object>"
    if " at 0x" in text:
        return f"<{type(value).__name__} object>"
    return text if len(text) <= limit else text[: limit - 3] + "..."
