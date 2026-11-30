"""Hypothesis strategies for random construction expression trees.

``shaped_constructions()`` draws ``(construction, shape)`` pairs where the construction is
guaranteed to be consistent with ``shape`` (it may be shape-free, so always evaluate it with
the drawn shape). Later tasks extend :data:`LEAF_BUILDERS` / :data:`NODE_BUILDERS` with
their own kinds; ``covered_kinds()`` must equal ``registered_kinds()``.
"""

from __future__ import annotations

import atexit
import itertools
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from hypothesis import strategies as st
from safetensors.torch import save_file

from arah.donor import Donor, DonorResolver, ImportedLazy, imported_lazy
from arah.donor import open as open_donor
from arah.recipe import (
    Add,
    Construction,
    Imported,
    Neg,
    Scale,
    Transpose,
    block,
    dft,
    diag,
    eye,
    from_function,
    full,
    givens,
    imported,
    kron,
    literal,
    one_hot,
    permutation,
    zeros,
)

from . import _funcs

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


def _givens(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] < 2:
        return None
    n = shape[0]
    i, j = draw(st.lists(st.integers(0, n - 1), min_size=2, max_size=2, unique=True))
    return givens(n, i, j, draw(finite_floats))


def _dft(draw: Draw, shape: Shape) -> Construction | None:
    if len(shape) != 2 or shape[0] != shape[1]:
        return None
    part = draw(st.sampled_from(["real", "imag"]))
    norm = draw(st.sampled_from(["backward", "ortho"]))
    return dft(shape[0], part, norm)


def _from_function(draw: Draw, shape: Shape) -> Construction | None:
    if draw(st.booleans()):
        return from_function(_funcs.constant, shape, value=draw(floats))
    return from_function(
        _funcs.ramp,
        shape,
        start=draw(st.floats(-1e6, 1e6, width=64)),
        step=draw(st.floats(-1e3, 1e3, width=64)),
    )


_IMPORT_DTYPES = (
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.bool,
)


def _imported(draw: Draw, shape: Shape) -> Construction | None:
    n = math.prod(shape)
    if n > 64:
        return None
    dtype = draw(st.sampled_from(_IMPORT_DTYPES))
    if dtype == torch.bool:
        vals: list[Any] = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    elif dtype == torch.int32:
        vals = draw(st.lists(st.integers(-(2**31), 2**31 - 1), min_size=n, max_size=n))
    else:
        vals = draw(st.lists(floats, min_size=n, max_size=n))
    t = torch.tensor(vals, dtype=torch.float64 if dtype.is_floating_point else dtype)
    return imported(t.to(dtype).reshape(shape), draw(st.sampled_from(["test", "blob:x"])))


_STRATEGY_DONOR: Donor | None = None
_STRATEGY_TMPDIR: tempfile.TemporaryDirectory[str] | None = None


def _get_strategy_donor() -> Donor:
    global _STRATEGY_DONOR, _STRATEGY_TMPDIR
    if _STRATEGY_DONOR is None:
        _STRATEGY_TMPDIR = tempfile.TemporaryDirectory(prefix="arah-strat-donor-")
        path = Path(_STRATEGY_TMPDIR.name) / "bank.safetensors"
        gen = torch.Generator().manual_seed(20261130)
        tensors = {
            "s0_f32": torch.tensor(1.25, dtype=torch.float32),
            "s1_f32": torch.randn((4,), generator=gen, dtype=torch.float32),
            "s1_i32": torch.tensor([-7, 0, 19, 42], dtype=torch.int32),
            "s2_f16": torch.randn((4, 4), generator=gen, dtype=torch.float32).to(torch.float16),
            "s2_bf16": torch.randn((4, 4), generator=gen, dtype=torch.float32).to(torch.bfloat16),
            "s2_f64": torch.randn((4, 4), generator=gen, dtype=torch.float64),
            "s3_f32": torch.randn((4, 4, 4), generator=gen, dtype=torch.float32),
            "s3_bool": torch.randint(0, 2, (4, 4, 4), generator=gen, dtype=torch.uint8).bool(),
        }
        save_file(tensors, str(path))
        _STRATEGY_DONOR = open_donor(path, digest=None, budget_bytes=16 * 1024 * 1024)

        def _cleanup() -> None:
            global _STRATEGY_DONOR, _STRATEGY_TMPDIR
            if _STRATEGY_DONOR is not None:
                _STRATEGY_DONOR.close()
                _STRATEGY_DONOR = None
            if _STRATEGY_TMPDIR is not None:
                _STRATEGY_TMPDIR.cleanup()
                _STRATEGY_TMPDIR = None

        atexit.register(_cleanup)
    return _STRATEGY_DONOR


_BANK_BY_RANK: dict[int, tuple[str, ...]] = {
    0: ("s0_f32",),
    1: ("s1_f32", "s1_i32"),
    2: ("s2_f16", "s2_bf16", "s2_f64"),
    3: ("s3_f32", "s3_bool"),
}


def _imported_lazy(draw: Draw, shape: Shape) -> Construction | None:
    rank = len(shape)
    if rank not in _BANK_BY_RANK or any(d > 4 for d in shape):
        return None
    donor = _get_strategy_donor()
    name = draw(st.sampled_from(_BANK_BY_RANK[rank]))
    full_shape = donor.info(name).shape
    if shape == full_shape and draw(st.booleans()):
        return imported_lazy(donor, name)
    key = tuple(slice(0, d) for d in shape)
    return imported_lazy(donor, name, key)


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
    "givens": _givens,
    "dft": _dft,
    "from_function": _from_function,
    "imported": _imported,
    "imported_lazy": _imported_lazy,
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


def _intrinsic(draw: Draw, shape: Shape, depth: int) -> Construction:
    """A child of ``shape`` that has an intrinsic shape (shape-free ones are pinned by Add)."""
    c = build(draw, shape, depth - 1)
    if c._shape(None) is None:
        c = Add((c, zeros(shape)))
    return c


def _split(draw: Draw, total: int) -> list[int]:
    """Split ``total`` into 1 to 3 nonnegative parts."""
    k = draw(st.integers(1, 3))
    cuts = sorted(draw(st.lists(st.integers(0, total), min_size=k - 1, max_size=k - 1)))
    bounds = [0, *cuts, total]
    return [b - a for a, b in itertools.pairwise(bounds)]


def _block(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    if len(shape) != 2:
        return None
    hs, ws = _split(draw, shape[0]), _split(draw, shape[1])
    rows: list[list[Construction | int]] = []
    for r, h in enumerate(hs):
        row: list[Construction | int] = []
        for c, w in enumerate(ws):
            # Anchors give every row and column an intrinsic size; other cells may be 0.
            anchor = c == r % len(ws) or r == c % len(hs)
            if anchor:
                row.append(_intrinsic(draw, (h, w), depth))
            elif draw(st.booleans()):
                row.append(0)
            else:
                row.append(build(draw, (h, w), depth - 1))
        rows.append(row)
    return block(rows)


def _kron(draw: Draw, shape: Shape, depth: int) -> Construction | None:
    sa: list[int] = []
    sb: list[int] = []
    for d in shape:
        if d == 0:
            p, q = (
                (0, draw(st.integers(0, 2)))
                if draw(st.booleans())
                else (draw(st.integers(0, 2)), 0)
            )
        else:
            q = draw(st.sampled_from([k for k in range(1, d + 1) if d % k == 0]))
            p = d // q
        sa.append(p)
        sb.append(q)
    return kron(_intrinsic(draw, tuple(sa), depth), _intrinsic(draw, tuple(sb), depth))


NODE_BUILDERS: dict[str, NodeBuilder] = {
    "scale": _scale,
    "add": _add,
    "neg": _neg,
    "transpose": _transpose,
    "block": _block,
    "kron": _kron,
}


def import_resolver(c: Construction) -> Callable[[str], torch.Tensor]:
    """A ``resolve_import`` serving every ``imported`` and ``imported_lazy`` node in ``c``."""
    store: dict[str, torch.Tensor] = {}
    donors: dict[str, Donor] = {}
    todo = [c]
    while todo:
        node = todo.pop()
        if isinstance(node, Imported):
            store[node.tensor_digest] = node.tensor.clone()
        elif isinstance(node, ImportedLazy):
            donors[node.donor_digest] = node._donor()
        todo.extend(node.children())

    def resolve(key: str) -> torch.Tensor:
        if key not in store:
            raise AssertionError(f"resolver asked for unknown digest {key}")
        return store[key].clone()

    if donors:
        return DonorResolver(donors, resolver=resolve)
    return resolve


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
