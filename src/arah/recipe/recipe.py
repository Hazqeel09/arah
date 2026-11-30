"""Recipes: the complete, deterministic description of one weight tensor.

A :class:`Recipe` is a target :class:`~arah.tensor_id.TensorSpec`, a base
:class:`~arah.recipe.base.Construction` and an ordered tuple of :class:`Overlay` edits.
Every overlay writes one :class:`~arah.region.Region` and carries a ``why`` and an
``author``, so :meth:`Recipe.blame` can say which edit set an element, and why.

Materialization (:meth:`Recipe.materialize`):

1. evaluate the base at ``spec.shape`` in float64 (one buffer of the full shape);
2. assign each overlay's float64 value into its region, in order (later overlays win);
3. cast once to ``spec.dtype``. That cast is the only rounding step after evaluation, and
   it is correctly rounded (round to nearest, ties to even) for every float dtype. torch's
   own float64 to float16/bfloat16/float8 cast rounds twice (through float32), so arah
   rounds to odd in float32 first, which makes the second rounding exact;
4. replace every NaN by the canonical NaN of ``spec.dtype``
   (:data:`arah._nan.CANONICAL_NAN_BITS`).

Nothing is rounded or clamped silently. A :class:`~arah.errors.RecipeError` naming the
first offending element (row-major) and its value is raised when:

* an integer or bool target meets a value it cannot hold exactly (a fraction, NaN, an
  infinity, or out of range; bool takes only 0.0 and 1.0);
* a float target meets a finite value that overflows it (for example ``1e5`` into
  float16). The value overflows when round to nearest would leave the finite range, so
  values that round down to the largest finite value are fine;
* a float target without infinities (``float8_e4m3fn``, ``float8_e4m3fnuz``,
  ``float8_e5m2fnuz``) meets an infinity. An infinity into a dtype that has infinities is
  kept, because it is the authored value and not a saturation.

The cast rules live in :func:`arah.recipe._cast.cast_exact`.

Memory: one float64 buffer of the full shape, plus, while it runs, each overlay's own
evaluation and the cast result. With overlays present the base value is cloned once before
overlays are written into it, because :meth:`Construction.evaluate` may return storage
the construction holds; so the peak briefly holds two float64 buffers. Lazy or streamed
materialization of huge recipes is a later phase.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from arah._canonical import canonical_digest, canonical_dumps
from arah._fpenv import exact_fp
from arah.errors import (
    ArahError,
    AuthoringError,
    CanonicalFormError,
    CanonicalTypeError,
    RecipeError,
    RegionError,
)
from arah.recipe._cast import CAST_SCRATCH_BYTES, cast
from arah.recipe.base import Construction, ImportResolver, check_shape
from arah.recipe.base import from_json as construction_from_json
from arah.recipe.base import to_json as construction_to_json
from arah.recipe.cost import EvalBudget, EvalCost
from arah.recipe.external import Imported
from arah.region import GridTooLargeError, Index, Region, compress
from arah.tensor_id import TensorSpec

__all__ = ["FORMAT", "SHADOW_MAX_CELLS", "Overlay", "Recipe"]

FORMAT = "arah-recipe-v1"
"""Value of the ``"format"`` key of a serialized recipe."""

SHADOW_MAX_CELLS = 2**24
"""Largest atom grid :meth:`Recipe.shadowed_fully` builds (one bool per cell)."""

_RECIPE_KEYS = frozenset({"format", "spec", "base", "why", "author", "overlays"})
_OVERLAY_KEYS = frozenset({"region", "construction", "why", "author"})


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise AuthoringError(f"{what} must be a non-empty string, got {type(value).__name__}")
    if not value.strip():
        raise AuthoringError(
            f"{what} must not be empty or whitespace: every written weight and edit records "
            "why it was made and who made it"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise AuthoringError(f"{what} contains a lone surrogate; it must be valid UTF-8") from None
    return value


class _CanonicalEq:
    """Equality and hashing through canonical JSON (the Construction convention)."""

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def _identity(self) -> str:
        cached = self.__dict__.get("_arah_identity")
        if cached is None:
            cached = canonical_dumps(self.to_json())
            object.__setattr__(self, "_arah_identity", cached)
        return str(cached)

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self is other or self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())


@dataclass(frozen=True, eq=False)
class Overlay(_CanonicalEq):
    """One authored edit: write ``construction`` into ``region``, for ``why``, by ``author``.

    ``why`` and ``author`` must be non-empty after stripping whitespace and are stored
    verbatim. The construction's shape must equal the region's block shape; that is checked
    by the :class:`Recipe` that holds the overlay (the region's shape needs the tensor's).
    Equality and hashing follow canonical JSON.
    """

    region: Region
    construction: Construction
    why: str
    author: str

    def __post_init__(self) -> None:
        if not isinstance(self.region, Region):
            raise RecipeError(f"Overlay.region must be a Region, got {type(self.region).__name__}")
        if not isinstance(self.construction, Construction):
            raise RecipeError(
                f"Overlay.construction must be a Construction, got "
                f"{type(self.construction).__name__}"
            )
        _check_text(self.why, "Overlay.why")
        _check_text(self.author, "Overlay.author")

    def to_json(self) -> dict[str, Any]:
        """``{"region", "construction", "why", "author"}`` (canonical-JSON-able)."""
        return {
            "region": self.region.to_json(),
            "construction": construction_to_json(self.construction),
            "why": self.why,
            "author": self.author,
        }

    @classmethod
    def from_json(cls, d: object, *, resolve_import: ImportResolver | None = None) -> Overlay:
        """Strict inverse of :meth:`to_json`; every failure raises ``RecipeError``."""
        return _guard("<overlay>", lambda: _overlay_from_json(d, resolve_import))


@dataclass(frozen=True, eq=False)
class Recipe(_CanonicalEq):
    """The complete, deterministic description of one weight tensor.

    ``spec`` is the target shape and dtype, ``base`` the construction evaluated at
    ``spec.shape``, ``why``/``author`` the rationale and author of the base, and
    ``overlays`` the ordered edits (later overlays win where regions overlap). Everything
    is validated on construction: every region must be in bounds for ``spec.shape`` and
    every overlay's construction must have that region's block shape. Complex dtypes are
    rejected (constructions are real). Equality and hashing follow canonical JSON.
    """

    spec: TensorSpec
    base: Construction
    why: str
    author: str
    overlays: tuple[Overlay, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.spec, TensorSpec):
            raise RecipeError(f"Recipe.spec must be a TensorSpec, got {type(self.spec).__name__}")
        if self.spec.dtype.is_complex:
            raise RecipeError(
                f"Recipe.spec has complex dtype {self.spec.dtype}; constructions are real, so "
                "author the real and imaginary parts as two real weights"
            )
        if not isinstance(self.base, Construction):
            raise RecipeError(f"Recipe.base must be a Construction, got {type(self.base).__name__}")
        _check_text(self.why, "Recipe.why")
        _check_text(self.author, "Recipe.author")
        try:
            self.base.shape(self.spec.shape)
        except RecipeError as e:
            raise RecipeError(
                f"Recipe.base does not fit spec shape {self.spec.shape}: {e}"
            ) from None
        if not isinstance(self.overlays, (tuple, list)):
            raise RecipeError(
                f"Recipe.overlays must be a tuple of Overlay, got {type(self.overlays).__name__}"
            )
        overlays = tuple(self.overlays)
        for i, o in enumerate(overlays):
            if not isinstance(o, Overlay):
                raise RecipeError(f"overlay {i}: must be an Overlay, got {type(o).__name__}")
            try:
                block = o.region.shape(self.spec.shape)
            except RegionError as e:
                raise RegionError(
                    f"overlay {i}: region does not fit spec shape {self.spec.shape}: {e}"
                ) from None
            try:
                o.construction.shape(block)
            except RecipeError as e:
                raise RecipeError(
                    f"overlay {i}: construction does not fit its region block {block}: {e}"
                ) from None
        object.__setattr__(self, "overlays", overlays)

    # ---- construction helpers

    @classmethod
    def of(
        cls,
        source: Construction,
        *,
        why: str,
        author: str,
        dtype: torch.dtype | None = None,
        shape: Sequence[int] | None = None,
    ) -> Recipe:
        """A recipe with no overlays whose spec is inferred from ``source`` where possible.

        ``shape`` defaults to the construction's intrinsic shape (shape-free constructions
        such as ``zeros()`` need it). ``dtype`` defaults to the original dtype of an
        ``imported`` base and is required for every other base.
        """
        if not isinstance(source, Construction):
            raise RecipeError(f"Recipe.of needs a Construction, got {type(source).__name__}")
        s = source.shape(None if shape is None else check_shape(shape, "Recipe.of shape"))
        if dtype is None:
            if not isinstance(source, Imported):
                raise RecipeError(
                    f"Recipe.of needs dtype= for a {source.kind!r} base; only an imported "
                    "base defaults to its original dtype"
                )
            dtype = source.spec.dtype
        return cls(TensorSpec(s, dtype), source, why, author)

    def with_overlay(self, overlay: Overlay) -> Recipe:
        """A new recipe with ``overlay`` appended (validated like any recipe)."""
        return replace(self, overlays=(*self.overlays, overlay))

    # ---- provenance

    @property
    def flags(self) -> frozenset[str]:
        """Tree flags present in the base or any overlay: ``transcendental``, ``user_code``."""
        out: set[str] = set()
        for c in (self.base, *(o.construction for o in self.overlays)):
            if c.contains_transcendental:
                out.add("transcendental")
            if c.contains_user_code:
                out.add("user_code")
        return frozenset(out)

    @property
    def portable(self) -> bool:
        """True iff the tree has no flag at all (no ``transcendental``, no ``user_code``).

        Only then is a rebuild guaranteed bit-identical on every machine.
        """
        return not self.flags

    def blame(self, index: tuple[int, ...]) -> Overlay | None:
        """The overlay that set element ``index``, or None if the base did.

        ``index`` is a tuple of ints, one per axis; negative entries count from the end like
        Python indexing. Out-of-range or malformed indices raise ``RegionError``.
        """
        idx = self._normalize_index(index)
        for o in reversed(self.overlays):
            if o.region.contains(idx):
                return o
        return None

    def shadowed(self) -> list[tuple[int, int]]:
        """Every ``(earlier, later)`` pair of overlay indices whose regions share an element."""
        regs = [o.region for o in self.overlays]
        return [
            (i, j)
            for i in range(len(regs))
            for j in range(i + 1, len(regs))
            if regs[i].overlaps(regs[j])
        ]

    def shadowed_fully(self) -> list[int]:
        """Indices of dead overlays: every element of their region is rewritten later.

        Exact and never per element. Overlays with an empty region write nothing and are
        dead; an overlay that no later overlay touches is alive. For the rest, the regions
        involved are coordinate-compressed into a grid of disjoint atoms, merged by
        membership signature (:func:`arah.region.compress`), and a painter's pass runs from
        the last overlay to the first, each claiming the atoms nobody later claimed: an
        overlay is dead iff it claims none. Work is polynomial in the number of selectors.
        A grid beyond :data:`SHADOW_MAX_CELLS` (for example many coprime slice steps over a
        huge axis) raises :class:`~arah.errors.RecipeError` naming the axis and overlays.
        """
        regions = [o.region for o in self.overlays]
        dead = [i for i, r in enumerate(regions) if r.size == 0]
        live = [i for i, r in enumerate(regions) if r.size > 0]
        if len(live) <= 1:
            return dead
        candidates, involved = _touch_sets([regions[i] for i in live])
        if not candidates:
            return dead
        chosen = [live[p] for p in sorted(involved)]
        try:
            grid, members = compress(
                [regions[i] for i in chosen], self.spec.shape, max_cells=SHADOW_MAX_CELLS
            )
        except GridTooLargeError as e:
            where = "the tensor" if e.axis is None else f"axis {e.axis}"
            drivers = [chosen[p] for p in e.drivers]
            raise RecipeError(
                f"shadowed_fully cannot analyse this recipe exactly: {where} splits into "
                f"{e.atoms} atoms (limit {SHADOW_MAX_CELLS}), driven mostly by overlays "
                f"{drivers}. Merge those edits into fewer regions with fewer distinct index "
                "values, or slice steps with a small common multiple"
            ) from None
        is_candidate = {live[p] for p in candidates}
        claimed = np.zeros(grid, dtype=np.bool_)
        for pos in reversed(range(len(chosen))):
            key = np.ix_(*members[pos]) if members[pos] else ()
            if chosen[pos] in is_candidate and bool(claimed[key].all()):
                dead.append(chosen[pos])
            else:
                claimed[key] = True
        return sorted(dead)

    # ---- values

    def cost(self) -> EvalCost:
        """Static estimate of :meth:`materialize` (nothing is evaluated).

        Covers the base, the owned copy overlays are written into, every overlay (its value,
        the region's index scratch, and the read of the region for ``add``/``mul``) and the
        final cast. See :mod:`arah.recipe.cost`.
        """
        shape = self.spec.shape
        n = math.prod(shape)
        b = 8 * n
        base = self.base._node_cost(shape)
        peak, ops = base.peak_bytes, base.element_ops
        if self.overlays:
            peak, ops = max(peak, 2 * b), ops + n  # the owned copy
        for o in self.overlays:
            block = o.region.shape(shape)
            bn = math.prod(block)
            oc = o.construction._node_cost(block)
            scratch = 8 * bn * (len(shape) + 2)  # broadcast indices, region read and result
            peak = max(peak, b + oc.peak_bytes + scratch)
            ops += oc.element_ops + 3 * bn
        if self.spec.dtype == torch.float64:
            cast_peak = (b if self.overlays else 2 * b) + CAST_SCRATCH_BYTES
        else:
            cast_peak = b + self.spec.dtype.itemsize * n + CAST_SCRATCH_BYTES
        return EvalCost(max(peak, cast_peak), ops + 16 * n)

    def materialize(self, *, budget: EvalBudget | None = None) -> torch.Tensor:
        """Evaluate the recipe: a new CPU tensor of ``spec`` with ``requires_grad=False``.

        See the module docstring for the exact rounding, refusal and NaN rules. Before
        evaluating anything, :meth:`cost` is checked against ``budget`` (the default
        :class:`~arah.recipe.cost.EvalBudget` when None) and
        :class:`~arah.errors.BudgetError` is raised if it is exceeded. Raises
        :class:`~arah.errors.UnsupportedPlatformError` if subnormals are flushed to zero
        (:mod:`arah._fpenv`).
        """
        self.check_budget(budget)
        with exact_fp():  # one FTZ probe on entry and one on exit for the whole recipe
            out = self._materialize()
        out.requires_grad_(False)
        return out

    def check_budget(self, budget: EvalBudget | None = None, *, what: str = "recipe") -> None:
        """Raise :class:`~arah.errors.BudgetError` if :meth:`cost` exceeds ``budget`` (the
        default budget when None); ``what`` names the recipe in the error."""
        if budget is None:
            budget = EvalBudget()
        elif not isinstance(budget, EvalBudget):
            raise RecipeError(
                f"budget must be an arah.recipe.EvalBudget or None, got {type(budget).__name__}"
            )
        budget.check(self.cost(), self.spec.shape, what)

    def _materialize(self) -> torch.Tensor:
        shape = self.spec.shape
        buf = self.base.evaluate(shape)
        # evaluate may return storage a construction holds (its documented contract); clone
        # once before writing overlays, and never hand that storage out (cast copies).
        owned = False
        if self.overlays:
            buf = buf.clone()
            owned = True
        for o in self.overlays:
            block = o.region.shape(shape)
            buf[o.region.apply(buf)] = o.construction.evaluate(block)
        return cast(buf, self.spec.dtype, copy=not owned)

    # ---- JSON

    def to_json(self) -> dict[str, Any]:
        """``{"format", "spec", "base", "why", "author", "overlays"}`` (canonical-JSON-able)."""
        return {
            "format": FORMAT,
            "spec": self.spec.to_json(),
            "base": construction_to_json(self.base),
            "why": self.why,
            "author": self.author,
            "overlays": [o.to_json() for o in self.overlays],
        }

    @classmethod
    def from_json(cls, d: object, *, resolve_import: ImportResolver | None = None) -> Recipe:
        """Strict inverse of :meth:`to_json`.

        Exact keys and types, a known format, canonical form; ``resolve_import`` is passed to
        every construction (``imported`` ones fetch their tensors with it). Every failure
        raises :class:`~arah.errors.RecipeError` naming the offending path.
        """
        return _guard("<recipe>", lambda: _recipe_from_json(d, resolve_import))

    def digest(self) -> str:
        """sha256 hex digest of the canonical JSON of :meth:`to_json`."""
        return canonical_digest(self.to_json())

    # ---- internals

    def _normalize_index(self, index: object) -> tuple[int, ...]:
        shape = self.spec.shape
        if not isinstance(index, tuple):
            raise RegionError(f"index must be a tuple of ints, got {type(index).__name__}")
        if len(index) != len(shape):
            raise RegionError(
                f"index {index!r} has {len(index)} coordinates but the tensor has rank {len(shape)}"
            )
        out: list[int] = []
        for axis, (v, d) in enumerate(zip(index, shape, strict=True)):
            if isinstance(v, bool):
                raise RegionError(f"index axis {axis}: must be an int, got bool")
            try:
                i = operator.index(v)
            except TypeError:
                raise RegionError(
                    f"index axis {axis}: must be an int, got {type(v).__name__}"
                ) from None
            if not -d <= i < d:
                raise RegionError(
                    f"index axis {axis}: {i} is out of range for dimension of size {d}"
                )
            out.append(i % d)
        return tuple(out)


# --------------------------------------------------------------------------- JSON


def _guard[T](where: str, f: Callable[[], T]) -> T:
    try:
        return f()
    except RecipeError:
        raise
    except ArahError as e:
        raise RecipeError(f"{where}: {e}") from None


def _at[T](path: str, f: Callable[[], T]) -> T:
    try:
        return f()
    except ArahError as e:
        raise RecipeError(f"{path}: {e}") from None


def _exact_keys(d: object, keys: frozenset[str], path: str, what: str) -> Mapping[str, Any]:
    if type(d) is not dict:
        raise RecipeError(f"{path}: {what} must be a JSON object, got {type(d).__name__}")
    if set(d) != keys:
        raise RecipeError(
            f"{path}: {what} needs exactly the keys {sorted(keys)}, got {sorted(map(str, d))}"
        )
    return d


def _text(d: Mapping[str, Any], key: str, path: str) -> str:
    v = d[key]
    if type(v) is not str:
        raise RecipeError(f"{path}.{key}: must be a string, got {type(v).__name__}")
    return v


def _overlay_at(d: object, path: str, resolve_import: ImportResolver | None) -> Overlay:
    m = _exact_keys(d, _OVERLAY_KEYS, path, "an overlay")
    region = _at(f"{path}.region", lambda: Region.from_json(m["region"]))
    construction = _at(
        f"{path}.construction",
        lambda: construction_from_json(m["construction"], resolve_import=resolve_import),
    )
    why, author = _text(m, "why", path), _text(m, "author", path)
    return _at(path, lambda: Overlay(region, construction, why, author))


def _overlay_from_json(d: object, resolve_import: ImportResolver | None) -> Overlay:
    o = _overlay_at(d, "<overlay>", resolve_import)
    _check_canonical(o, d, "<overlay>")
    return o


def _recipe_from_json(d: object, resolve_import: ImportResolver | None) -> Recipe:
    m = _exact_keys(d, _RECIPE_KEYS, "<recipe>", "a recipe")
    fmt = m["format"]
    if fmt != FORMAT or type(fmt) is not str:
        raise RecipeError(f"format: must be {FORMAT!r}, got {fmt!r}")
    spec = _at("spec", lambda: TensorSpec.from_json(m["spec"]))
    base = _at("base", lambda: construction_from_json(m["base"], resolve_import=resolve_import))
    why, author = _text(m, "why", "<recipe>"), _text(m, "author", "<recipe>")
    raw = m["overlays"]
    if type(raw) is not list:
        raise RecipeError(f"overlays: must be a list, got {type(raw).__name__}")
    overlays = tuple(_overlay_at(o, f"overlays[{i}]", resolve_import) for i, o in enumerate(raw))
    r = _at("<recipe>", lambda: Recipe(spec, base, why, author, overlays))
    _check_canonical(r, d, "<recipe>")
    return r


def _check_canonical(obj: Overlay | Recipe, d: object, where: str) -> None:
    try:
        same = canonical_dumps(obj.to_json()) == canonical_dumps(d)
    except (CanonicalFormError, CanonicalTypeError) as e:
        raise RecipeError(f"{where}: not canonical JSON-able: {e}") from None
    if not same:
        raise RecipeError(f"{where}: JSON is not in canonical form; re-serialize with to_json")


# --------------------------------------------------------------------------- shadowing


def _bounds(regions: Sequence[Region]) -> tuple[np.ndarray, np.ndarray]:
    """Per-region, per-axis first and last selected coordinate (regions are nonempty)."""
    rank = len(regions[0].axes)
    lo = np.zeros((len(regions), rank), dtype=np.int64)
    hi = np.zeros((len(regions), rank), dtype=np.int64)
    for i, r in enumerate(regions):
        for k, ax in enumerate(r.axes):
            if isinstance(ax, Index):
                lo[i, k], hi[i, k] = ax.values[0], ax.values[-1]
            else:
                lo[i, k], hi[i, k] = ax.start, ax.last
    return lo, hi


def _touch_sets(regions: Sequence[Region]) -> tuple[list[int], set[int]]:
    """Positions of nonempty regions some later region overlaps (the only ones that can be
    dead), and every position needed to decide them: those regions plus each later region
    whose bounding box meets one of them. Bounding boxes prune pairs first, so sparse
    recipes cost about one exact overlap test per region."""
    lo, hi = _bounds(regions)
    candidates: list[int] = []
    involved: set[int] = set()
    for i in range(len(regions) - 1):
        near = (lo[i + 1 :] <= hi[i]).all(axis=1) & (hi[i + 1 :] >= lo[i]).all(axis=1)
        later = (np.flatnonzero(near) + i + 1).tolist()
        if any(regions[i].overlaps(regions[j]) for j in later):
            candidates.append(i)
            involved.add(i)
            involved.update(later)
    return candidates, involved
