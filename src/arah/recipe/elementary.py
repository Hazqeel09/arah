"""Elementary constructions: zeros, full, eye, diag, one_hot, permutation, literal.

Each is a registered frozen :class:`~arah.recipe.base.Construction`; the lowercase factory
functions are the authoring surface. All evaluation is exact (fills and index writes).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from arah.recipe.base import (
    MAX_RANK,
    Construction,
    FieldError,
    ParamReader,
    Shape,
    check_float,
    check_float_tuple,
    check_int,
    check_int_tuple,
    check_shape,
    register,
)
from arah.recipe.cost import EvalCost

__all__ = [
    "LITERAL_MAX_ELEMENTS",
    "Diag",
    "Eye",
    "Full",
    "Literal",
    "OneHot",
    "Permutation",
    "Zeros",
    "diag",
    "eye",
    "full",
    "literal",
    "one_hot",
    "permutation",
    "zeros",
]

LITERAL_MAX_ELEMENTS = 4096
"""Largest :func:`literal` (in elements; zero-length axes count as length 1).

Authored literals must stay readable by the people and models reviewing a recipe. Anything
larger should be a structured construction (``eye``, ``diag``, ``block``, ``kron``...) or an
``imported`` tensor pinned by digest.
"""

LiteralValue = float | tuple["LiteralValue", ...]

_MAX_DIM = 2**63 - 1


def _f64(shape: Shape) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float64, device="cpu")


def _optional_shape(value: object) -> Shape | None:
    return None if value is None else check_shape(value, "shape")


@register
@dataclass(frozen=True, eq=False)
class Zeros(Construction):
    """All zeros; shape-free when ``fixed_shape`` is None (JSON key ``shape``)."""

    kind: ClassVar[str] = "zeros"
    fixed_shape: Shape | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixed_shape", _optional_shape(self.fixed_shape))

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.fixed_shape if self.fixed_shape is not None else expected

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return _f64(shape)

    def _cost(self, shape: Shape) -> EvalCost:
        return EvalCost.leaf(math.prod(shape))

    def params(self) -> dict[str, Any]:
        return {"shape": None if self.fixed_shape is None else list(self.fixed_shape)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        s = r.get_optional_shape("shape")
        return {"fixed_shape": None if s is None else tuple(s)}


@register
@dataclass(frozen=True, eq=False)
class Full(Construction):
    """Every element ``value`` (NaN and infinities allowed); shape-free without a shape."""

    kind: ClassVar[str] = "full"
    value: float
    fixed_shape: Shape | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", check_float(self.value, "value"))
        object.__setattr__(self, "fixed_shape", _optional_shape(self.fixed_shape))

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.fixed_shape if self.fixed_shape is not None else expected

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return torch.full(shape, self.value, dtype=torch.float64, device="cpu")

    def _cost(self, shape: Shape) -> EvalCost:
        return EvalCost.leaf(math.prod(shape))

    def params(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "shape": None if self.fixed_shape is None else list(self.fixed_shape),
        }

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        s = r.get_optional_shape("shape")
        return {"value": r.get_float("value"), "fixed_shape": None if s is None else tuple(s)}

    def _own_constants(self) -> tuple[float, ...]:
        return (self.value,)


@register
@dataclass(frozen=True, eq=False)
class Eye(Construction):
    """``(n, m)`` matrix with ones on diagonal ``k`` (like ``numpy.eye``)."""

    kind: ClassVar[str] = "eye"
    n: int
    m: int
    k: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", check_int(self.n, "n", minimum=0))
        object.__setattr__(self, "m", check_int(self.m, "m", minimum=0))
        k = check_int(self.k, "k")
        if abs(k) > _MAX_DIM:
            raise FieldError("k", f"eye diagonal offset k = {k} must satisfy |k| <= 2**63 - 1")
        object.__setattr__(self, "k", k)
        check_shape((self.n, self.m))

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (self.n, self.m)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        out = _f64(shape)
        lo, hi = max(0, -self.k), min(self.n, self.m - self.k)
        if hi > lo:
            i = torch.arange(lo, hi, device="cpu")
            out[i, i + self.k] = 1.0
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        k = max(0, min(self.n, self.m - self.k) - max(0, -self.k))
        return EvalCost.leaf(math.prod(shape), extra_bytes=24 * k, extra_ops=k)

    def params(self) -> dict[str, Any]:
        return {"n": self.n, "m": self.m, "k": self.k}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"n": r.get_int("n"), "m": r.get_int("m"), "k": r.get_int("k")}


@register
@dataclass(frozen=True, eq=False)
class Diag(Construction):
    """Square matrix with ``values`` on the main diagonal (like ``numpy.diag`` of 1-D)."""

    kind: ClassVar[str] = "diag"
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        values = check_float_tuple(self.values, "values")
        check_shape((len(values), len(values)))
        object.__setattr__(self, "values", values)

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (len(self.values), len(self.values))

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        out = _f64(shape)
        i = torch.arange(len(self.values), device="cpu")
        out[i, i] = torch.tensor(self.values, dtype=torch.float64, device="cpu")
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        k = len(self.values)
        return EvalCost.leaf(math.prod(shape), extra_bytes=24 * k, extra_ops=k)

    def params(self) -> dict[str, Any]:
        return {"values": list(self.values)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"values": tuple(r.get_float_list("values"))}

    def _own_constants(self) -> tuple[float, ...]:
        return self.values


@register
@dataclass(frozen=True, eq=False)
class OneHot(Construction):
    """Vector of shape ``(length,)`` with a single 1 at ``index``."""

    kind: ClassVar[str] = "one_hot"
    length: int
    index: int

    def __post_init__(self) -> None:
        length = check_int(self.length, "length", minimum=0)
        index = check_int(self.index, "index")
        check_shape((length,), "length")
        if not 0 <= index < length:
            raise FieldError("index", f"one_hot index {index} is out of range for length {length}")
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "index", index)

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (self.length,)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        out = _f64(shape)
        out[self.index] = 1.0
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        return EvalCost.leaf(math.prod(shape))

    def params(self) -> dict[str, Any]:
        return {"length": self.length, "index": self.index}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"length": r.get_int("length"), "index": r.get_int("index")}


@register
@dataclass(frozen=True, eq=False)
class Permutation(Construction):
    """Permutation matrix ``P`` with ``P[i, perm[i]] = 1`` (so ``P @ x == x[perm]``)."""

    kind: ClassVar[str] = "permutation"
    perm: tuple[int, ...]

    def __post_init__(self) -> None:
        perm = check_int_tuple(self.perm, "perm")
        if sorted(perm) != list(range(len(perm))):
            raise FieldError("perm", f"perm {perm} is not a permutation of range({len(perm)})")
        object.__setattr__(self, "perm", perm)

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (len(self.perm), len(self.perm))

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        out = _f64(shape)
        out[
            torch.arange(len(self.perm), device="cpu"),
            torch.tensor(self.perm, dtype=torch.int64, device="cpu"),
        ] = 1.0
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        k = len(self.perm)
        return EvalCost.leaf(math.prod(shape), extra_bytes=16 * k, extra_ops=k)

    def params(self) -> dict[str, Any]:
        return {"perm": list(self.perm)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"perm": tuple(r.get_int_list("perm"))}


def _literal_shape(value: object) -> Shape:
    """Shape implied by the first-element chain (iterative, so deep nesting is safe)."""
    dims: list[int] = []
    v = value
    while isinstance(v, list | tuple):
        dims.append(len(v))
        if len(dims) > MAX_RANK:
            raise FieldError("values", f"literal rank exceeds the maximum {MAX_RANK}")
        if not v:
            break
        v = v[0]
    bound = 1
    for d in dims:
        bound *= max(d, 1)
        if bound > LITERAL_MAX_ELEMENTS:
            raise FieldError(
                "values",
                f"literal of shape {tuple(dims)} exceeds LITERAL_MAX_ELEMENTS = "
                f"{LITERAL_MAX_ELEMENTS} (zero-length axes count as 1); use a structured "
                "construction or an imported tensor instead",
            )
    return tuple(dims)


def _literal_walk(value: object, shape: Shape, field: str, flat: list[float]) -> LiteralValue:
    if not shape:
        if isinstance(value, list | tuple):
            raise FieldError(field, f"literal is ragged: expected a number at {field}")
        f = check_float(value, field)
        flat.append(f)
        return f
    if not isinstance(value, list | tuple) or len(value) != shape[0]:
        raise FieldError(
            "values",
            f"literal is ragged: {field} should be a list of length {shape[0]} "
            f"(shape {shape} at this depth)",
        )
    return tuple(_literal_walk(v, shape[1:], f"{field}[{i}]", flat) for i, v in enumerate(value))


def _to_lists(value: LiteralValue) -> Any:
    if isinstance(value, tuple):
        return [_to_lists(v) for v in value]
    return value


@register
@dataclass(frozen=True, eq=False)
class Literal(Construction):
    """An explicit tensor written as nested lists (a bare number is 0-d).

    Values become floats; ragged input raises; at most :data:`LITERAL_MAX_ELEMENTS`.
    The shape is read from the nesting, so a zero-length axis can only be the last one
    (``[]`` is ``(0,)``, ``[[], []]`` is ``(2, 0)``); use ``zeros(shape)`` for other empties.
    """

    kind: ClassVar[str] = "literal"
    values: LiteralValue

    def __post_init__(self) -> None:
        v: object = self.values
        if isinstance(v, np.ndarray):
            v = v.tolist()
        shape = _literal_shape(v)
        flat: list[float] = []
        values = _literal_walk(v, shape, "values", flat)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_literal_shape", shape)
        object.__setattr__(self, "_flat", tuple(flat))

    def _shape(self, expected: Shape | None) -> Shape | None:
        s: Shape = self.__dict__["_literal_shape"]
        return s

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        flat: tuple[float, ...] = self.__dict__["_flat"]
        return torch.tensor(flat, dtype=torch.float64, device="cpu").reshape(shape).contiguous()

    def _cost(self, shape: Shape) -> EvalCost:
        return EvalCost.leaf(math.prod(shape))

    def params(self) -> dict[str, Any]:
        return {"values": _to_lists(self.values)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        v = r.raw("values")
        _literal_shape(v)  # bounds the size before walking
        _strict_nested(r, v, "values", 0)
        return {"values": v}

    def _own_constants(self) -> tuple[float, ...]:
        flat: tuple[float, ...] = self.__dict__["_flat"]
        return flat


def _strict_nested(r: ParamReader, v: object, field: str, depth: int) -> None:
    """JSON literals must be lists of lists of plain floats (checked before coercion)."""
    if depth > MAX_RANK:
        raise r.error("values", f"literal rank exceeds the maximum {MAX_RANK}")
    if type(v) is list:
        for i, x in enumerate(v):
            _strict_nested(r, x, f"{field}[{i}]", depth + 1)
    elif type(v) is not float:
        raise r.error(field, f"must be a float or a list, got {type(v).__name__} {v!r}")


# --------------------------------------------------------------------------- factories


def zeros(shape: Sequence[int] | None = None) -> Zeros:
    """All-zeros construction, of ``shape`` or shape-free."""
    return Zeros(_optional_shape(shape))


def full(value: float, shape: Sequence[int] | None = None) -> Full:
    """Constant ``value`` everywhere, of ``shape`` or shape-free."""
    return Full(value, _optional_shape(shape))


def eye(n: int, m: int | None = None, k: int = 0) -> Eye:
    """Identity-like ``(n, m)`` matrix with ones on diagonal ``k`` (``m`` defaults to ``n``)."""
    return Eye(n, n if m is None else m, k)


def diag(values: Sequence[float]) -> Diag:
    """Square diagonal matrix from a 1-D sequence of numbers."""
    return Diag(values)  # type: ignore[arg-type]  # coerced in __post_init__


def one_hot(length: int, index: int) -> OneHot:
    """Vector of shape ``(length,)`` that is 1 at ``index`` and 0 elsewhere."""
    return OneHot(length, index)


def permutation(perm: Sequence[int]) -> Permutation:
    """Permutation matrix with ``P[i, perm[i]] = 1``; non-permutations raise."""
    return Permutation(perm)  # type: ignore[arg-type]  # coerced in __post_init__


def literal(values: Any) -> Literal:
    """Explicit tensor from nested lists of numbers (rectangular, at most 4096 elements)."""
    return Literal(values)
