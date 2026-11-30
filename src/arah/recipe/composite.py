"""Composite constructions: block, kron, givens, dft.

``block`` and ``kron`` are exact (index copies and one IEEE multiply per element).
``givens`` and ``dft`` need cosines and sines; they use correctly rounded values computed
in pure Python (:mod:`arah.recipe._crtrig`), never the platform math library, so they are
bit-identical on every machine and are not ``transcendental``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import torch

from arah.errors import RecipeError
from arah.recipe._crtrig import cr_cos_sin, cr_cos_sin_turns
from arah.recipe.base import (
    MAX_NODES,
    Construction,
    FieldError,
    ParamReader,
    Shape,
    check_child,
    check_float,
    check_int,
    check_shape,
    register,
    to_json,
)
from arah.recipe.cost import EvalCost

__all__ = [
    "Block",
    "Dft",
    "Givens",
    "Kron",
    "block",
    "dft",
    "givens",
    "kron",
]

BlockRows = tuple[tuple[Construction | None, ...], ...]

_DFT_PARTS = ("real", "imag")
_DFT_NORMS = ("backward", "ortho")
_DFT_ROW_CHUNK_ELEMENTS = 1 << 22  # bounds the int64 residue scratch while evaluating dft
_CR_TRIG_OPS = 10_000  # element-op weight of one correctly rounded pure-Python cos/sin


def _intrinsic(c: Construction) -> Shape | None:
    """The shape ``c`` has on its own, or None if it is shape-free."""
    return c._shape(None)


def _f64(shape: Shape) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float64, device="cpu")


# --------------------------------------------------------------------------- block


def _block_entry(value: object, field: str) -> Construction | None:
    if value is None or (type(value) is int and value == 0):
        return None
    if isinstance(value, Construction):
        return value
    raise FieldError(
        field,
        f"{field} must be a Construction or the zero block 0 (only the int 0 is accepted), "
        f"got {type(value).__name__} {value!r}",
    )


@register
@dataclass(frozen=True, eq=False)
class Block(Construction):
    """A 2-D block matrix, like ``numpy.block`` with zero blocks written as ``0``.

    ``rows[r][c]`` is a 2-D construction or ``None`` (a zero block; the factory accepts the
    int ``0``). Row ``r`` has the height shared by its non-zero blocks and column ``c`` the
    width shared by its non-zero blocks; shape-free blocks take that height and width.
    Every row and every column needs at least one block with an intrinsic shape, and all
    rows have the same length. JSON: ``{"rows": [[node | null, ...], ...]}``.
    """

    kind: ClassVar[str] = "block"
    rows: BlockRows

    def __post_init__(self) -> None:
        raw_rows = self.rows
        if not isinstance(raw_rows, list | tuple) or not raw_rows:
            raise FieldError("rows", "block needs at least one row of blocks (a list of lists)")
        rows: list[tuple[Construction | None, ...]] = []
        total = 0
        for r, row in enumerate(raw_rows):
            if not isinstance(row, list | tuple):
                raise FieldError(
                    f"rows[{r}]", f"rows[{r}] must be a list of blocks, got {type(row).__name__}"
                )
            total += len(row)
            if total > MAX_NODES:
                raise FieldError("rows", f"block has more than MAX_NODES = {MAX_NODES} entries")
            rows.append(tuple(_block_entry(v, f"rows[{r}][{c}]") for c, v in enumerate(row)))
        ncols = len(rows[0])
        if ncols == 0:
            raise FieldError("rows", "block needs at least one block per row")
        for r, row_t in enumerate(rows):
            if len(row_t) != ncols:
                raise FieldError(
                    f"rows[{r}]",
                    f"block rows are ragged: row {r} has {len(row_t)} blocks but row 0 has {ncols}",
                )
        object.__setattr__(self, "rows", tuple(rows))
        heights: list[int | None] = [None] * len(rows)
        widths: list[int | None] = [None] * ncols
        for r, row_t in enumerate(rows):
            for c, child in enumerate(row_t):
                if child is None:
                    continue
                try:
                    s = _intrinsic(child)
                except RecipeError as e:
                    raise FieldError(f"rows[{r}][{c}]", f"block ({r}, {c}): {e}") from None
                if s is None:
                    continue
                if len(s) != 2:
                    raise FieldError(
                        f"rows[{r}][{c}]", f"block ({r}, {c}) has shape {s}; every block is 2-D"
                    )
                h, w = s
                hr, wc = heights[r], widths[c]
                if hr is not None and hr != h:
                    raise FieldError(
                        f"rows[{r}][{c}]",
                        f"block ({r}, {c}) has height {h} but row {r} has height {hr}",
                    )
                if wc is not None and wc != w:
                    raise FieldError(
                        f"rows[{r}][{c}]",
                        f"block ({r}, {c}) has width {w} but column {c} has width {wc}",
                    )
                heights[r], widths[c] = h, w
        for r, hr in enumerate(heights):
            if hr is None:
                raise FieldError(
                    f"rows[{r}]",
                    f"cannot infer the height of block row {r}: it has no block with an "
                    "intrinsic shape (zero blocks and shape-free blocks take their size "
                    "from the row); give one of its blocks an explicit shape",
                )
        for c, wc in enumerate(widths):
            if wc is None:
                raise FieldError(
                    "rows",
                    f"cannot infer the width of block column {c}: it has no block with an "
                    "intrinsic shape; give one of its blocks an explicit shape",
                )
        hs = tuple(h for h in heights if h is not None)
        ws = tuple(w for w in widths if w is not None)
        check_shape((sum(hs), sum(ws)), "rows")
        for r, row_t in enumerate(rows):  # shape-free blocks must accept their slot's size
            for c, child in enumerate(row_t):
                if child is not None:
                    try:
                        child.shape((hs[r], ws[c]))
                    except RecipeError as e:
                        raise FieldError(f"rows[{r}][{c}]", f"block ({r}, {c}): {e}") from None
        object.__setattr__(self, "_block_heights", hs)
        object.__setattr__(self, "_block_widths", ws)

    def _sizes(self) -> tuple[Shape, Shape]:
        hs: Shape = self.__dict__["_block_heights"]
        ws: Shape = self.__dict__["_block_widths"]
        return hs, ws

    def _shape(self, expected: Shape | None) -> Shape | None:
        hs, ws = self._sizes()
        return (sum(hs), sum(ws))

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        hs, ws = self._sizes()
        out = _f64(shape)
        r0 = 0
        for r, row in enumerate(self.rows):
            c0 = 0
            for c, child in enumerate(row):
                if child is not None:
                    out[r0 : r0 + hs[r], c0 : c0 + ws[c]] = child.evaluate((hs[r], ws[c]))
                c0 += ws[c]
            r0 += hs[r]
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        hs, ws = self._sizes()
        n = math.prod(shape)
        child_peak, ops = 0, n
        for r, row in enumerate(self.rows):
            for c, child in enumerate(row):
                if child is not None:
                    cc = child._node_cost((hs[r], ws[c]))
                    child_peak = max(child_peak, cc.peak_bytes)
                    ops += cc.element_ops + hs[r] * ws[c]
        return EvalCost(8 * n + child_peak, ops)

    def params(self) -> dict[str, Any]:
        return {"rows": [[None if b is None else to_json(b) for b in row] for row in self.rows]}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        v = r.raw("rows")
        if type(v) is not list:
            raise r.error("rows", f"must be a list of lists, got {type(v).__name__}")
        total = 0
        for i, row in enumerate(v):
            if type(row) is not list:
                raise r.error(f"rows[{i}]", f"must be a list, got {type(row).__name__}")
            total += len(row)
            if total > MAX_NODES:
                raise r.error("rows", f"has more than MAX_NODES = {MAX_NODES} entries")
        rows: list[tuple[Construction | None, ...]] = []
        for i, row in enumerate(v):
            out: list[Construction | None] = []
            for j, x in enumerate(row):
                if x is None:
                    out.append(None)
                elif type(x) is dict:
                    out.append(r.child_at(x, f"rows[{i}][{j}]"))
                else:
                    raise r.error(
                        f"rows[{i}][{j}]",
                        f"must be a construction or null (zero block), got {type(x).__name__} "
                        f"{x!r}",
                    )
            rows.append(tuple(out))
        return {"rows": tuple(rows)}


# --------------------------------------------------------------------------- kron


def _factor_shape(c: Construction, name: str) -> Shape:
    try:
        s = _intrinsic(c)
    except RecipeError as e:
        raise FieldError(name, f"kron factor {name}: {e}") from None
    if s is None:
        raise FieldError(
            name,
            f"kron factor {name} needs an intrinsic shape; give it an explicit shape "
            "(for example full(v, (2, 2)))",
        )
    return s


@register
@dataclass(frozen=True, eq=False)
class Kron(Construction):
    """Kronecker product of two constructions of equal rank (like ``numpy.kron``).

    ``result[i0*q0 + j0, i1*q1 + j1, ...] = a[i0, i1, ...] * b[j0, j1, ...]`` where ``q`` is
    ``b``'s shape: one IEEE multiply per element (a broadcast outer product, never a matmul),
    so it is exact and bit-identical everywhere. Both factors need an intrinsic shape.
    """

    kind: ClassVar[str] = "kron"
    a: Construction
    b: Construction

    def __post_init__(self) -> None:
        check_child(self.a, "a")
        check_child(self.b, "b")
        sa, sb = _factor_shape(self.a, "a"), _factor_shape(self.b, "b")
        if len(sa) != len(sb):
            raise FieldError(
                "b",
                f"kron factors must have equal rank, got shapes {sa} (rank {len(sa)}) "
                f"and {sb} (rank {len(sb)})",
            )
        out = check_shape(tuple(x * y for x, y in zip(sa, sb, strict=True)), "b")
        object.__setattr__(self, "_kron_shapes", (sa, sb, out))

    def _shape(self, expected: Shape | None) -> Shape | None:
        out: Shape = self.__dict__["_kron_shapes"][2]
        return out

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        sa, sb, out = self.__dict__["_kron_shapes"]
        a = self.a.evaluate(sa)
        b = self.b.evaluate(sb)
        a_view = a.reshape(tuple(d for x in sa for d in (x, 1)))
        b_view = b.reshape(tuple(d for y in sb for d in (1, y)))
        return (a_view * b_view).reshape(out).contiguous()

    def _cost(self, shape: Shape) -> EvalCost:
        sa, sb, _ = self.__dict__["_kron_shapes"]
        ca, cb = self.a._node_cost(sa), self.b._node_cost(sb)
        ba, bb, n = 8 * math.prod(sa), 8 * math.prod(sb), math.prod(shape)
        peak = max(ca.peak_bytes, ba + cb.peak_bytes, ba + bb + 8 * n)
        return EvalCost(peak, ca.element_ops + cb.element_ops + n)

    def params(self) -> dict[str, Any]:
        return {"a": to_json(self.a), "b": to_json(self.b)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"a": r.child("a"), "b": r.child("b")}


# --------------------------------------------------------------------------- givens


@register
@dataclass(frozen=True, eq=False)
class Givens(Construction):
    """``(n, n)`` Givens rotation in the plane ``(i, j)``.

    The identity except ``G[i, i] = G[j, j] = c``, ``G[i, j] = -s`` and ``G[j, i] = s`` with
    ``c`` and ``s`` the correctly rounded float64 cosine and sine of ``angle`` (taken
    exactly), so they are the same bits on every machine; ``G @ x`` rotates the
    ``(x_i, x_j)`` components by ``angle`` (counter-clockwise when ``i < j``). ``i != j``;
    ``angle`` must be finite.
    """

    kind: ClassVar[str] = "givens"
    n: int
    i: int
    j: int
    angle: float

    def __post_init__(self) -> None:
        n = check_int(self.n, "n", minimum=2)
        check_shape((n, n), "n")
        i = check_int(self.i, "i")
        j = check_int(self.j, "j")
        for name, v in (("i", i), ("j", j)):
            if not 0 <= v < n:
                raise FieldError(name, f"givens {name} = {v} is out of range for n = {n}")
        if i == j:
            raise FieldError("j", f"givens needs two distinct axes, got i = j = {i}")
        angle = check_float(self.angle, "angle")
        if not math.isfinite(angle):
            raise FieldError("angle", f"givens angle must be finite, got {angle!r}")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "i", i)
        object.__setattr__(self, "j", j)
        object.__setattr__(self, "angle", angle)

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (self.n, self.n)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        c, s = cr_cos_sin(self.angle)
        out = _f64(shape)
        idx = torch.arange(self.n, device="cpu")
        out[idx, idx] = 1.0
        out[self.i, self.i] = c
        out[self.j, self.j] = c
        out[self.i, self.j] = -s
        out[self.j, self.i] = s
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        n = math.prod(shape)
        return EvalCost(8 * n + 8 * self.n, n + self.n + _CR_TRIG_OPS)

    def params(self) -> dict[str, Any]:
        return {"n": self.n, "i": self.i, "j": self.j, "angle": self.angle}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {
            "n": r.get_int("n"),
            "i": r.get_int("i"),
            "j": r.get_int("j"),
            "angle": r.get_float("angle"),
        }

    def _own_constants(self) -> tuple[float, ...]:
        return (self.angle,)


# --------------------------------------------------------------------------- dft


def _check_choice(value: object, field: str, choices: tuple[str, ...]) -> str:
    if type(value) is not str or value not in choices:
        raise FieldError(field, f"{field} must be one of {list(choices)}, got {value!r}")
    return value


@register
@dataclass(frozen=True, eq=False)
class Dft(Construction):
    """Real or imaginary part of the ``(n, n)`` DFT matrix ``F`` with ``F @ x == fft(x)``.

    ``F[j, k] = exp(-2πi·jk/n)``, so ``part="real"`` is ``cos(θ)`` and ``part="imag"`` is
    ``-sin(θ)`` with ``θ = 2*pi*r/n`` where ``r = (j*k) % n`` is reduced with exact integer
    arithmetic first (so large ``jk`` lose nothing). Each value is the correctly rounded
    float64 cos/sin of the exact angle ``2*pi*r/n`` (pure Python, see
    :mod:`arah.recipe._crtrig`), computed once per residue (folded to the first octant by
    exact symmetries) and gathered, so ``F`` is bit-identical on every machine and exactly
    symmetric. Exact values stay exact: ``r = 0`` gives ``1`` and ``0``, quarter turns give
    exact zeros and ones (``+0.0``, never ``-0.0``).

    ``norm="backward"`` (numpy's default) leaves ``F`` unscaled. ``norm="ortho"`` multiplies
    every entry by the single Python float ``1 / math.sqrt(n)`` (correctly rounded sqrt and
    divide, computed once): one more IEEE rounding per entry, identical everywhere.
    ``n = 0`` gives a ``(0, 0)`` matrix.
    """

    kind: ClassVar[str] = "dft"
    n: int
    part: Literal["real", "imag"]
    norm: Literal["backward", "ortho"] = "backward"

    def __post_init__(self) -> None:
        n = check_int(self.n, "n", minimum=0)
        check_shape((n, n), "n")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "part", _check_choice(self.part, "part", _DFT_PARTS))
        object.__setattr__(self, "norm", _check_choice(self.norm, "norm", _DFT_NORMS))

    def _shape(self, expected: Shape | None) -> Shape | None:
        return (self.n, self.n)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        n = self.n
        out = _f64(shape)
        if n == 0:
            return out
        pairs = [cr_cos_sin_turns(r, n) for r in range(n)]  # cached per reduced angle
        vals = [c for c, _ in pairs] if self.part == "real" else [0.0 - s for _, s in pairs]
        table = torch.tensor(vals, dtype=torch.float64, device="cpu")
        if self.norm == "ortho":
            table = table * (1 / math.sqrt(n))
        idx = torch.arange(n, dtype=torch.int64, device="cpu")
        step = max(1, _DFT_ROW_CHUNK_ELEMENTS // n)
        for j0 in range(0, n, step):
            rows = idx[j0 : j0 + step]
            residue = (rows[:, None] * idx[None, :]) % n  # exact: (n-1)**2 < 2**63
            out[j0 : j0 + step] = table[residue]
        return out

    def _cost(self, shape: Shape) -> EvalCost:
        n = self.n
        numel = n * n
        chunk = min(n, max(1, _DFT_ROW_CHUNK_ELEMENTS // max(n, 1))) * n
        peak = 8 * numel + 16 * n + 24 * chunk  # output, table and index, residue scratch
        return EvalCost(peak, 4 * numel + _CR_TRIG_OPS * n)

    def params(self) -> dict[str, Any]:
        return {"n": self.n, "part": self.part, "norm": self.norm}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        out: dict[str, Any] = {"n": r.get_int("n")}
        for field in ("part", "norm"):
            v = r.raw(field)
            if type(v) is not str:
                raise r.error(field, f"must be a string, got {type(v).__name__} {v!r}")
            out[field] = v
        return out


# --------------------------------------------------------------------------- factories


def block(rows: Sequence[Sequence[Construction | int]]) -> Block:
    """Block matrix from rows of 2-D constructions; the int ``0`` is a zero block.

    Each row's height and each column's width come from its blocks that have an intrinsic
    shape; inconsistent sizes, ragged rows, non-2-D blocks and rows or columns with no
    inferable size raise :class:`~arah.errors.RecipeError`.
    """
    if not isinstance(rows, list | tuple):
        raise FieldError("rows", f"rows must be a list of lists, got {type(rows).__name__}")
    return Block(tuple(tuple(row) if isinstance(row, list | tuple) else row for row in rows))


def kron(a: Construction, b: Construction) -> Kron:
    """Kronecker product of two equal-rank constructions with intrinsic shapes (exact)."""
    return Kron(a, b)


def givens(n: int, i: int, j: int, angle: float) -> Givens:
    """``(n, n)`` rotation by ``angle`` in the plane ``(i, j)``; see :class:`Givens`."""
    return Givens(n, i, j, angle)


def dft(
    n: int,
    part: Literal["real", "imag"],
    norm: Literal["backward", "ortho"] = "backward",
) -> Dft:
    """Real or imaginary part of the ``(n, n)`` DFT matrix; see :class:`Dft`."""
    return Dft(n, part, norm)
