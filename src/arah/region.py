"""Regions: which sub-block of a weight tensor an overlay writes to.

A :class:`Region` is a tuple of per-axis selectors, each either a normalized
:class:`Slice` (nonnegative, ``step >= 1``) or an :class:`Index` (sorted, unique,
nonnegative).  Integer keys become size-1 ``Index`` axes, so a region never changes
tensor rank.  Selectors are canonical: equal selections have equal representations
and serialize identically.  Nothing proportional to element count is stored.

Semantics of multiple ``Index`` axes: they select the *cartesian block* (outer
product, like ``numpy.ix_``), not numpy's zipped fancy indexing.
"""

from __future__ import annotations

import bisect
import itertools
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from arah.errors import RegionError

__all__ = ["Index", "Region", "Slice", "compress"]


def _as_int(value: object, what: str) -> int:
    if isinstance(value, bool):
        raise RegionError(f"{what} must be an integer, got bool {value!r}")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise RegionError(f"{what} must be an integer, got {type(value).__name__}") from None


def _slice_len(start: int, stop: int, step: int) -> int:
    return max(0, (stop - start + step - 1) // step)


@dataclass(frozen=True)
class Slice:
    """Canonical ``range(start, stop, step)`` selector.

    Empty selections are always ``Slice(0, 0, 1)``; otherwise ``stop`` is one past
    the last selected element, and a single-element selection has ``step == 1``.
    """

    start: int
    stop: int
    step: int

    def __post_init__(self) -> None:
        for name in ("start", "stop", "step"):
            object.__setattr__(self, name, _as_int(getattr(self, name), f"slice {name}"))
        if self.start < 0 or self.stop < 0 or self.step < 1:
            raise RegionError(
                f"slice ({self.start}, {self.stop}, {self.step}) must have start >= 0, "
                "stop >= 0 and step >= 1"
            )
        n = self.count
        canonical = (
            (self.start, self.stop, self.step) == (0, 0, 1)
            if n == 0
            else self.stop == self.start + (n - 1) * self.step + 1 and (n > 1 or self.step == 1)
        )
        if not canonical:
            raise RegionError(
                f"slice ({self.start}, {self.stop}, {self.step}) is not in canonical form "
                "(empty -> (0, 0, 1); stop = last selected element + 1; single element -> step 1)"
            )

    @property
    def count(self) -> int:
        """Number of selected elements."""
        return _slice_len(self.start, self.stop, self.step)

    @property
    def last(self) -> int:
        """Last selected element (only valid when non-empty)."""
        return self.start + (self.count - 1) * self.step

    @classmethod
    def from_python(cls, s: slice, dim: int) -> Slice:
        """Normalize a Python slice against ``dim`` (clamping like Python)."""
        for part in (s.start, s.stop, s.step):
            if part is not None:
                _as_int(part, "slice bound")
        if s.step is not None and _as_int(s.step, "slice step") == 0:
            raise RegionError("slice step must be >= 1, got 0")
        start, stop, step = s.indices(dim)
        if step < 1:
            raise RegionError(
                f"slice step must be >= 1, got {step} (negative/zero steps unsupported)"
            )
        n = _slice_len(start, stop, step)
        if n == 0:
            return cls(0, 0, 1)
        if n == 1:
            return cls(start, start + 1, 1)
        return cls(start, start + (n - 1) * step + 1, step)


@dataclass(frozen=True)
class Index:
    """Sorted, unique, nonnegative explicit index list."""

    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, (tuple, list)):
            raise RegionError(
                f"index values must be a tuple of ints, got {type(self.values).__name__}"
            )
        object.__setattr__(self, "values", tuple(_as_int(v, "index") for v in self.values))
        if any(v < 0 for v in self.values):
            raise RegionError(f"index values must be nonnegative, got {self.values}")
        if any(a >= b for a, b in zip(self.values, self.values[1:], strict=False)):
            raise RegionError(f"index values must be sorted and unique, got {self.values}")

    @property
    def count(self) -> int:
        """Number of selected elements."""
        return len(self.values)


Axis = Slice | Index


def _axis_count(ax: Axis) -> int:
    return ax.count


def _axis_contains(ax: Axis, i: int) -> bool:
    if isinstance(ax, Slice):
        return ax.start <= i < ax.stop and (i - ax.start) % ax.step == 0
    pos = bisect.bisect_left(ax.values, i)
    return pos < len(ax.values) and ax.values[pos] == i


_EMPTY = Slice(0, 0, 1)


def _slice_meet(a: Slice, b: Slice) -> Slice:
    """Exact intersection of two slices (CRT on the two progressions)."""
    if a.count == 0 or b.count == 0:
        return _EMPTY
    lo, hi = max(a.start, b.start), min(a.last, b.last)
    if lo > hi:
        return _EMPTY
    g = math.gcd(a.step, b.step)
    diff = b.start - a.start
    if diff % g:
        return _EMPTY
    m = b.step // g
    t = (diff // g) * pow(a.step // g, -1, m) % m if m > 1 else 0
    x0 = a.start + a.step * t
    lcm = a.step // g * b.step
    first = x0 + -(-(lo - x0) // lcm) * lcm  # smallest solution >= lo
    if first > hi:
        return _EMPTY
    n = (hi - first) // lcm + 1
    if n == 1:
        return Slice(first, first + 1, 1)
    return Slice(first, first + (n - 1) * lcm + 1, lcm)


def _slices_intersect(a: Slice, b: Slice) -> bool:
    return _slice_meet(a, b).count > 0


def _axis_meet(a: Axis, b: Axis) -> Axis:
    if isinstance(a, Slice) and isinstance(b, Slice):
        return _slice_meet(a, b)
    if isinstance(a, Index) and isinstance(b, Index):
        return Index(tuple(sorted(set(a.values).intersection(b.values))))
    sl, ix = (a, b) if isinstance(a, Slice) else (b, a)
    assert isinstance(ix, Index)
    return Index(tuple(v for v in ix.values if _axis_contains(sl, v)))


def _axis_subset(a: Axis, b: Axis) -> bool:
    """Is every element selected by ``a`` also selected by ``b``?"""
    if a.count == 0:
        return True
    if isinstance(a, Index):
        return all(_axis_contains(b, v) for v in a.values)  # bisect when b is an Index
    if isinstance(b, Slice):
        if not (_axis_contains(b, a.start) and _axis_contains(b, a.last)):
            return False
        return a.count == 1 or a.step % b.step == 0
    if a.count > b.count:  # a slice inside an index list is at most as long as the list
        return False
    return all(_axis_contains(b, v) for v in range(a.start, a.stop, a.step))


def _axes_intersect(a: Axis, b: Axis) -> bool:
    if isinstance(a, Slice) and isinstance(b, Slice):
        return _slices_intersect(a, b)
    if isinstance(a, Index) and isinstance(b, Index):
        return not set(a.values).isdisjoint(b.values)
    sl, ix = (a, b) if isinstance(a, Slice) else (b, a)
    assert isinstance(sl, Slice)
    assert isinstance(ix, Index)
    return any(_axis_contains(sl, i) for i in ix.values)


def _parse_axis(k: object, dim: int, pos: int) -> Axis:
    if isinstance(k, slice):
        return Slice.from_python(k, dim)
    if isinstance(k, (str, bytes)):
        raise RegionError(f"axis {pos}: unsupported key {k!r}")
    if isinstance(k, Sequence):
        vals: list[int] = []
        for v in k:
            vals.append(_norm_int(v, dim, pos))
        if len(set(vals)) != len(vals):
            raise RegionError(f"axis {pos}: duplicate indices in {list(k)!r}")
        return Index(tuple(sorted(vals)))
    return Index((_norm_int(k, dim, pos),))


def _norm_int(v: object, dim: int, pos: int) -> int:
    i = _as_int(v, f"axis {pos} index")
    if not -dim <= i < dim:
        raise RegionError(f"axis {pos}: index {i} out of range for dimension of size {dim}")
    return i % dim


@dataclass(frozen=True)
class Region:
    """A rank-preserving block selection over a tensor's axes."""

    axes: tuple[Axis, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.axes, tuple) or not all(
            isinstance(a, (Slice, Index)) for a in self.axes
        ):
            raise RegionError("Region.axes must be a tuple of Slice | Index selectors")

    @classmethod
    def parse(cls, key: object, shape: Sequence[int]) -> Region:
        """Build a region from an ``int``, ``slice``, int sequence, ``Ellipsis`` or tuple.

        Missing trailing axes select everything.  An ``int`` axis becomes a size-1
        ``Index`` axis (rank is preserved).  Negative steps and duplicate indices raise
        :class:`RegionError`.
        """
        shape = tuple(shape)
        items: tuple[object, ...] = key if isinstance(key, tuple) else (key,)
        n_ell = sum(1 for k in items if k is Ellipsis)
        if n_ell > 1:
            raise RegionError("at most one Ellipsis is allowed in a region key")
        n_real = len(items) - n_ell
        if n_real > len(shape):
            raise RegionError(f"region key has {n_real} axes but the tensor has only {len(shape)}")
        fill = (slice(None),) * (len(shape) - n_real)
        if n_ell:
            p = next(i for i, k in enumerate(items) if k is Ellipsis)
            items = items[:p] + fill + items[p + 1 :]
        else:
            items = items + fill
        return cls(
            tuple(_parse_axis(k, d, i) for i, (k, d) in enumerate(zip(items, shape, strict=True)))
        )

    def shape(self, base_shape: Sequence[int]) -> tuple[int, ...]:
        """Block shape; validates that this region is in bounds for ``base_shape``."""
        base = tuple(base_shape)
        if len(base) != len(self.axes):
            raise RegionError(
                f"region has {len(self.axes)} axes but tensor shape {base} has {len(base)}"
            )
        for i, (ax, d) in enumerate(zip(self.axes, base, strict=True)):
            hi = ax.stop if isinstance(ax, Slice) else (ax.values[-1] + 1 if ax.values else 0)
            if hi > d:
                raise RegionError(f"axis {i}: region reaches {hi} but dimension has size {d}")
        return tuple(_axis_count(ax) for ax in self.axes)

    def apply(self, t: torch.Tensor) -> tuple[Any, ...]:
        """Indexing tuple for ``t``: ``t[r.apply(t)]`` reads, ``t[...] = v`` writes the block.

        Pure-slice regions return basic slices (views).  Otherwise every axis becomes a
        broadcast index tensor (``ix_`` style), giving outer-product semantics.
        """
        self.shape(tuple(t.shape))
        if all(isinstance(ax, Slice) for ax in self.axes):
            return tuple(
                slice(ax.start, ax.stop, ax.step) for ax in self.axes if isinstance(ax, Slice)
            )
        rank = len(self.axes)
        out: list[torch.Tensor] = []
        for i, ax in enumerate(self.axes):
            if isinstance(ax, Slice):
                idx = torch.arange(ax.start, ax.stop, ax.step, dtype=torch.long, device=t.device)
            else:
                idx = torch.tensor(ax.values, dtype=torch.long, device=t.device)
            view = [1] * rank
            view[i] = idx.numel()
            out.append(idx.reshape(view))
        return tuple(out)

    def to_json(self) -> dict[str, Any]:
        """Serialize with plain ints."""
        return {
            "axes": [
                {"slice": [ax.start, ax.stop, ax.step]}
                if isinstance(ax, Slice)
                else {"index": list(ax.values)}
                for ax in self.axes
            ]
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Region:
        """Inverse of :meth:`to_json`; rejects malformed or non-canonical input."""
        if not isinstance(d, Mapping) or set(d) != {"axes"}:
            raise RegionError("region JSON must be an object with exactly the key 'axes'")
        axes_json = d.get("axes") if isinstance(d, Mapping) else None
        if not isinstance(axes_json, list):
            raise RegionError("region JSON must be an object with an 'axes' list")
        axes: list[Axis] = []
        for a in axes_json:
            if not isinstance(a, Mapping) or len(a) != 1:
                raise RegionError(f"region axis must be an object with exactly one key, got {a!r}")
            ((kind, val),) = a.items()
            if kind == "slice":
                if not isinstance(val, list) or len(val) != 3:
                    raise RegionError(f"slice axis needs [start, stop, step], got {val!r}")
                axes.append(Slice(*(_as_int(v, "slice value") for v in val)))
            elif kind == "index":
                if not isinstance(val, list):
                    raise RegionError(f"index axis needs a list, got {val!r}")
                axes.append(Index(tuple(_as_int(v, "index") for v in val)))
            else:
                raise RegionError(f"unknown region axis kind {kind!r}")
        return cls(tuple(axes))

    def overlaps(self, other: Region) -> bool:
        """Exact test: do the two regions share at least one element?"""
        if len(self.axes) != len(other.axes):
            raise RegionError(
                f"cannot compare regions of rank {len(self.axes)} and {len(other.axes)}"
            )
        return all(_axes_intersect(a, b) for a, b in zip(self.axes, other.axes, strict=True))

    def contains(self, index: tuple[int, ...]) -> bool:
        """Whether the element at ``index`` (nonnegative coordinates) is in the region."""
        if len(index) != len(self.axes):
            raise RegionError(
                f"index has {len(index)} coordinates but region has {len(self.axes)} axes"
            )
        return all(
            _axis_contains(ax, _as_int(i, "index")) for ax, i in zip(self.axes, index, strict=True)
        )

    @property
    def size(self) -> int:
        """Number of selected elements (the product of the per-axis counts)."""
        return math.prod(_axis_count(ax) for ax in self.axes)

    def _check_rank(self, other: Region) -> None:
        if not isinstance(other, Region):
            raise RegionError(f"expected a Region, got {type(other).__name__}")
        if len(self.axes) != len(other.axes):
            raise RegionError(
                f"cannot combine regions of rank {len(self.axes)} and {len(other.axes)}"
            )

    def intersection(self, other: Region) -> Region:
        """The exact elementwise intersection (a region; empty axes when they share none)."""
        self._check_rank(other)
        return Region(tuple(_axis_meet(a, b) for a, b in zip(self.axes, other.axes, strict=True)))

    def issubset(self, other: Region) -> bool:
        """Exact test: is every element of this region also in ``other``?"""
        self._check_rank(other)
        if self.size == 0:
            return True
        return all(_axis_subset(a, b) for a, b in zip(self.axes, other.axes, strict=True))


def _axis_atoms(axes: Sequence[Axis], dim: int, max_cells: int, pos: int) -> _Atoms:
    """Partition ``range(dim)`` into atoms so that every selector is a union of atoms.

    Cut points come from slice bounds and from ``v, v + 1`` for index values, giving
    elementary intervals; slices with step > 1 are separated by residue modulo the lcm of
    those steps. An interval no longer than that lcm becomes one atom per element.
    """
    cuts = {0, dim}
    period = 1
    for ax in axes:
        if isinstance(ax, Slice):
            if ax.count:
                cuts.update((ax.start, ax.stop))
                if ax.count > 1:
                    period = math.lcm(period, ax.step)
        else:
            for v in ax.values:
                cuts.update((v, v + 1))
    points = sorted(c for c in cuts if 0 <= c <= dim)
    total = sum(min(b - a, period) for a, b in itertools.pairwise(points))
    if total > max_cells:
        raise RegionError(
            f"axis {pos}: the regions split it into {total} atoms (residue period {period}), "
            f"more than the limit of {max_cells}"
        )
    lo: list[np.ndarray] = []
    hi: list[np.ndarray] = []
    res: list[np.ndarray] = []
    for a, b in itertools.pairwise(points):
        if b - a <= period:
            xs = np.arange(a, b, dtype=np.int64)
            lo.append(xs)
            hi.append(xs + 1)
            res.append(xs % period)
        else:
            rs = np.arange(period, dtype=np.int64)
            lo.append(np.full(period, a, dtype=np.int64))
            hi.append(np.full(period, b, dtype=np.int64))
            res.append(rs)
    empty = np.zeros(0, dtype=np.int64)
    return _Atoms(
        np.concatenate(lo) if lo else empty,
        np.concatenate(hi) if hi else empty,
        np.concatenate(res) if res else empty,
    )


@dataclass(frozen=True)
class _Atoms:
    lo: np.ndarray
    hi: np.ndarray
    res: np.ndarray

    def members(self, ax: Axis) -> np.ndarray:
        """Indices of the atoms that make up ``ax``."""
        if isinstance(ax, Slice):
            if ax.count == 0:
                return np.zeros(0, dtype=np.int64)
            step = ax.step if ax.count > 1 else 1
            hit = (self.lo >= ax.start) & (self.hi <= ax.stop)
            hit &= (self.res - ax.start % step) % step == 0
        else:
            values = np.asarray(ax.values, dtype=np.int64)
            hit = (self.hi - self.lo == 1) & np.isin(self.lo, values)
        return np.flatnonzero(hit)


def compress(
    regions: Sequence[Region], shape: Sequence[int], *, max_cells: int
) -> tuple[tuple[int, ...], list[tuple[np.ndarray, ...]]]:
    """Coordinate-compress ``regions`` over a tensor of ``shape``.

    Returns the atom-grid shape and, per region, the atom indices it covers on each axis:
    the region is exactly the cartesian block of those atoms, and distinct atoms are
    disjoint and nonempty. The work is polynomial in the number of selectors (never per
    element). Raises :class:`RegionError` if a region does not fit ``shape`` or if the grid
    would have more than ``max_cells`` cells.
    """
    shape = tuple(shape)
    for r in regions:
        r.shape(shape)
    atoms = [
        _axis_atoms([r.axes[k] for r in regions], d, max_cells, k) for k, d in enumerate(shape)
    ]
    grid = tuple(len(a.lo) for a in atoms)
    if math.prod(grid) > max_cells:
        raise RegionError(
            f"the regions split the tensor into an atom grid of shape {grid}, more than the "
            f"limit of {max_cells} cells"
        )
    members = [tuple(a.members(ax) for a, ax in zip(atoms, r.axes, strict=True)) for r in regions]
    return grid, members
