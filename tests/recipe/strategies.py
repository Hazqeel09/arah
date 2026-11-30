"""Hypothesis strategies for random construction expression trees.

``shaped_constructions()`` draws ``(construction, shape)`` pairs where the construction is
guaranteed to be consistent with ``shape`` (it may be shape-free, so always evaluate it with
the drawn shape). Later tasks extend :data:`LEAF_BUILDERS` / :data:`NODE_BUILDERS` with
their own kinds; ``covered_kinds()`` must equal ``registered_kinds()``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from hypothesis import strategies as st

from arah.recipe import (
    Add,
    Construction,
    Neg,
    Scale,
    Transpose,
    diag,
    eye,
    full,
    literal,
    one_hot,
    permutation,
    zeros,
)

Shape = tuple[int, ...]
Draw = Callable[[st.SearchStrategy[Any]], Any]

floats = st.floats(allow_nan=True, allow_infinity=True, width=64)
finite_floats = st.floats(allow_nan=False, allow_infinity=False, width=64)
# Square matrices are over-represented so that every 2-D-only kind is exercised.
shapes = st.one_of(
    st.integers(0, 4).map(lambda n: (n, n)),
    st.lists(st.integers(0, 4), min_size=0, max_size=3).map(tuple),
)


def _nested(draw: Draw, shape: Shape) -> Any:
    if not shape:
        return draw(floats)
    return [_nested(draw, shape[1:]) for _ in range(shape[0])]


# Each leaf builder returns a construction of ``shape`` or None if the kind cannot make it.
def _zeros(draw: Draw, shape: Shape) -> Construction | None:
    return zeros(shape) if draw(st.booleans()) else zeros()


def _full(draw: Draw, shape: Shape) -> Construction | None:
    v = draw(floats)
    return full(v, shape) if draw(st.booleans()) else full(v)


def _literal(draw: Draw, shape: Shape) -> Construction | None:
    # Nested lists cannot express a zero-length axis followed by more axes.
    if 0 in shape[:-1] or math.prod(shape) > 64:
        return None
    return literal(_nested(draw, shape))


def _eye(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 2:
        return None
    n, m = shape
    k = draw(st.integers(-6, 6))
    return eye(n, m, k) if (m != n or draw(st.booleans())) else eye(n, k=k)


def _diag(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 2 or shape[0] != shape[1]:
        return None
    return diag([draw(floats) for _ in range(shape[0])])


def _one_hot(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 1 or shape[0] == 0:
        return None
    return one_hot(shape[0], draw(st.integers(0, shape[0] - 1)))


def _permutation(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 2 or shape[0] != shape[1]:
        return None
    return permutation(draw(st.permutations(range(shape[0]))))


LeafBuilder = Callable[[Draw, Shape], Construction | None]
NodeBuilder = Callable[[Draw, Shape, int], Construction | None]

LEAF_BUILDERS: dict[str, LeafBuilder] = {
    "zeros": _zeros,
    "full": _full,
    "literal": _literal,
    "eye": _eye,
    "diag": _diag,
    "one_hot": _one_hot,
    "permutation": _permutation,
}


def _scale(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    return Scale(draw(floats), build(draw, shape, depth - 1))


def _child_list(
    draw: Draw, shape: Shape, depth: int, min_size: int, max_size: int
) -> list[Construction]:
    """A list of children of one shape; reuse it for list-child kinds (Task 5: block...)."""
    n = draw(st.integers(min_size, max_size))
    return [build(draw, shape, depth - 1) for _ in range(n)]


def _add(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    return Add(tuple(_child_list(draw, shape, depth, 2, 4)))


def _neg(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    return Neg(build(draw, shape, depth - 1))


def _transpose(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    dims = tuple(draw(st.permutations(range(len(shape)))))
    # result.shape[i] == child.shape[dims[i]]  =>  child.shape[dims[i]] = shape[i]
    child_shape = [0] * len(shape)
    for i, d in enumerate(dims):
        child_shape[d] = shape[i]
    return Transpose(build(draw, tuple(child_shape), depth - 1), dims)


NODE_BUILDERS: dict[str, NodeBuilder] = {
    "scale": _scale,
    "add": _add,
    "neg": _neg,
    "transpose": _transpose,
}


def covered_kinds() -> frozenset[str]:
    """Every kind some builder can produce."""
    return frozenset(LEAF_BUILDERS) | frozenset(NODE_BUILDERS)


def build(draw: Draw, shape: Shape, depth: int) -> Construction:
    """Draw a construction consistent with ``shape`` with at most ``depth`` node levels."""
    if depth > 0 and draw(st.booleans()):
        name = draw(st.sampled_from(sorted(NODE_BUILDERS)))
        node = NODE_BUILDERS[name](draw, shape, depth)
        if node is not None:
            return node
    for name in draw(st.permutations(sorted(LEAF_BUILDERS))):
        leaf = LEAF_BUILDERS[name](draw, shape)
        if leaf is not None:
            return leaf
    raise AssertionError(f"no leaf builder can make shape {shape}")  # zeros always can


@st.composite
def shaped_constructions(draw: Draw, max_depth: int = 3) -> tuple[Construction, Shape]:
    """Draw ``(construction, shape)`` with the construction consistent with ``shape``."""
    shape = draw(shapes)
    return build(draw, shape, max_depth), shape
