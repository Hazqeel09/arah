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
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from arah.errors import RegionError

__all__ = ["Index", "Region", "Slice"]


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


def _slices_intersect(a: Slice, b: Slice) -> bool:
    if a.count == 0 or b.count == 0:
        return False
    lo, hi = max(a.start, b.start), min(a.last, b.last)
    if lo > hi:
        return False
    g = math.gcd(a.step, b.step)
    diff = b.start - a.start
    if diff % g:
        return False
    m = b.step // g
    t = (diff // g) * pow(a.step // g, -1, m) % m if m > 1 else 0
    x0 = a.start + a.step * t
    lcm = a.step // g * b.step
    x = x0 + -(-(lo - x0) // lcm) * lcm  # smallest solution >= lo
    return x <= hi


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
