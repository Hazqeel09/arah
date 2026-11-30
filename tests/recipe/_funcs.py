"""Module-level functions used by ``from_function`` tests and strategies.

Each is registered with ``@weight_function`` (except the deliberately unpinnable and
unregistered ones at the end) and must not be edited casually:
recipes pin each function's source hash.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch

from arah.recipe import weight_function


@weight_function
def ramp(shape: tuple[int, ...], start: float = 0.0, step: float = 1.0) -> torch.Tensor:
    """``start + step * i`` in row-major order (one rounding each: exact for small ints)."""
    n = 1
    for d in shape:
        n *= d
    i = torch.arange(n, dtype=torch.float64)
    return (i * step + start).reshape(shape)


@weight_function
def constant(shape: tuple[int, ...], value: float = 1.0) -> torch.Tensor:
    """Every element ``value``."""
    return torch.full(shape, value, dtype=torch.float64)


@weight_function
def wrong_dtype(shape: tuple[int, ...]) -> torch.Tensor:
    """Breaks the contract: float32."""
    return torch.zeros(shape, dtype=torch.float32)


@weight_function
def wrong_shape(shape: tuple[int, ...]) -> torch.Tensor:
    """Breaks the contract: one extra trailing axis."""
    return torch.zeros((*shape, 1), dtype=torch.float64)


@weight_function
def not_a_tensor(shape: tuple[int, ...]) -> object:
    """Breaks the contract: returns a list."""
    return [0.0]


@weight_function
def needs_grad(shape: tuple[int, ...]) -> torch.Tensor:
    """Breaks the contract: requires grad."""
    return torch.zeros(shape, dtype=torch.float64, requires_grad=True)


@weight_function
def strided(shape: tuple[int, ...]) -> torch.Tensor:
    """A non-contiguous (transposed) result; from_function makes it contiguous."""
    rev = tuple(reversed(shape))
    n = 1
    for d in rev:
        n *= d
    return torch.arange(n, dtype=torch.float64).reshape(rev).permute(*reversed(range(len(shape))))


@weight_function
def nan_payload(shape: tuple[int, ...]) -> torch.Tensor:
    """Every element a NaN with a non-canonical payload."""
    bits = torch.full(shape, 0x7FF0000000000001, dtype=torch.int64)
    return bits.view(torch.float64)


class Holder:
    """Holds a method (qualname ``Holder.method``, importable)."""

    @staticmethod
    @weight_function
    def method(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.float64)


square = lambda shape: torch.zeros(shape, dtype=torch.float64)  # noqa: E731


def make_closure() -> object:
    """Return a closure (qualname contains ``<locals>``)."""

    def inner(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.float64)

    return inner


def unregistered(shape: tuple[int, ...]) -> torch.Tensor:
    """A real module-level function that is deliberately not registered."""
    return torch.zeros(shape, dtype=torch.float64)


def make_real_closure() -> object:
    """Return a true closure over a local variable."""
    value = 1.0

    def inner(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.full(shape, value, dtype=torch.float64)

    return inner


def passthrough(f: Callable[..., Any]) -> Callable[..., Any]:
    """An ordinary decorator (functools.wraps), to show weight_function refuses its wrapper."""

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return f(*args, **kwargs)

    return wrapper
