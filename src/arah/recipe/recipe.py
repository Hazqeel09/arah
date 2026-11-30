"""Recipes: the complete, deterministic description of one weight tensor.

A :class:`Recipe` is a target :class:`~arah.tensor_id.TensorSpec`, a base
:class:`~arah.recipe.base.Construction` and an ordered tuple of :class:`Overlay` edits.
Every overlay edits one :class:`~arah.region.Region` with one operation (``set``, ``add``
or ``mul``) and carries a ``why``, an ``author`` and its own provenance (basis, citation or
derivation, claims), so :meth:`Recipe.blame` can say which edit last touched an element,
and why.

Materialization (:meth:`Recipe.materialize`):

1. evaluate the base at ``spec.shape`` in float64 (one buffer of the full shape);
2. apply each overlay to its region, in order, in float64: ``set`` writes the overlay's
   value (``out[region] = value``), ``add`` adds it (``out[region] = out[region] + value``)
   and ``mul`` multiplies by it (``out[region] = out[region] * value``). Each ``add`` and
   ``mul`` is one IEEE 754 float64 rounding per element, applied left to right in overlay
   order, so the result is deterministic and bit-identical everywhere (NaN and infinities
   follow IEEE 754: ``inf + -inf`` and ``0 * inf`` are NaN);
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
evaluation and the cast result (cast in bounded chunks). With overlays present the base
value is cloned once before overlays are written into it, because
:meth:`Construction.evaluate` may return storage the construction holds; so the peak
briefly holds two float64 buffers. :meth:`Recipe.cost` estimates all of it statically and
:meth:`Recipe.materialize` checks the estimate against an
:class:`~arah.recipe.cost.EvalBudget` first. Lazy or streamed materialization of huge
recipes is a later phase.
"""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

if TYPE_CHECKING:
    from arah.donor.lazy import ImportedLazy

from arah._canonical import canonical_digest, canonical_dumps
from arah._fpenv import exact_fp
from arah.basis import Basis, check_basis, check_claims, check_text
from arah.claims import Claim
from arah.errors import (
    ArahError,
    CanonicalFormError,
    CanonicalTypeError,
    RecipeError,
    RegionError,
)
from arah.recipe._cast import CAST_SCRATCH_BYTES, cast
from arah.recipe.base import Construction, ImportResolver, check_shape, node_count, walk
from arah.recipe.base import from_json as construction_from_json
from arah.recipe.base import to_json as construction_to_json
from arah.recipe.cost import EvalBudget, EvalCost
from arah.recipe.external import Imported
from arah.region import GridTooLargeError, Index, Region, Slice, compress
from arah.tensor_id import TensorSpec, dtype_name

__all__ = ["FORMAT", "OVERLAY_OPS", "SHADOW_MAX_CELLS", "Overlay", "OverlayOp", "Recipe"]

FORMAT = "arah-recipe-v1"
"""Value of the ``"format"`` key of a serialized recipe."""

SHADOW_MAX_CELLS = 2**24
"""Largest atom grid :meth:`Recipe.shadowed_fully` builds (one bool per cell)."""

OverlayOp = Literal["set", "add", "mul"]
OVERLAY_OPS: tuple[OverlayOp, ...] = ("set", "add", "mul")
"""The overlay operations: write, add to, or multiply the region's current values."""

_RECIPE_KEYS = frozenset({"format", "spec", "base", "why", "author", "overlays"})
_OVERLAY_KEYS = frozenset(
    {
        "region",
        "construction",
        "why",
        "author",
        "op",
        "claims",
        "basis",
        "citation",
        "derivation",
    }
)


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
    """One authored edit of ``region`` by ``construction``, for ``why``, by ``author``.

    ``op`` says how the value is applied (see the module docstring): ``"set"`` (the
    default) writes it, ``"add"`` adds it and ``"mul"`` multiplies by it, for value-relative
    edits such as deltas and scalings. ``why`` and ``author`` must be non-empty after
    stripping whitespace and are stored verbatim.

    Each overlay has its own provenance, validated like :func:`arah.weight`'s: ``basis``
    (default ``author_choice``), with ``citation`` for ``published_constant`` or
    ``derivation`` for ``derived``, and ``claims``. An overlay never inherits the record's
    basis or citation: an edit to a published constant is the editor's choice unless it
    says otherwise.

    The construction's shape must equal the region's block shape; that is checked by the
    :class:`Recipe` that holds the overlay (the region's shape needs the tensor's).
    Equality and hashing follow canonical JSON.
    """

    region: Region
    construction: Construction
    why: str
    author: str
    op: OverlayOp = "set"
    claims: tuple[Claim, ...] = ()
    basis: Basis = Basis.author_choice
    citation: str | None = None
    derivation: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.region, Region):
            raise RecipeError(f"Overlay.region must be a Region, got {type(self.region).__name__}")
        if not isinstance(self.construction, Construction):
            raise RecipeError(
                f"Overlay.construction must be a Construction, got "
                f"{type(self.construction).__name__}"
            )
        check_text(self.why, "Overlay.why")
        check_text(self.author, "Overlay.author")
        if type(self.op) is not str or self.op not in OVERLAY_OPS:
            raise RecipeError(f"Overlay.op must be one of {list(OVERLAY_OPS)}, got {self.op!r}")
        object.__setattr__(self, "claims", check_claims(self.claims, where="Overlay."))
        b, c, d = check_basis(self.basis, self.citation, self.derivation, where="Overlay ")
        object.__setattr__(self, "basis", b)
        object.__setattr__(self, "citation", c)
        object.__setattr__(self, "derivation", d)

    def to_json(self) -> dict[str, Any]:
        """``{"region", "construction", "why", "author", "op", "claims", "basis",
        "citation", "derivation"}`` (canonical-JSON-able)."""
        return {
            "region": self.region.to_json(),
            "construction": construction_to_json(self.construction),
            "why": self.why,
            "author": self.author,
            "op": self.op,
            "claims": [c.to_json() for c in self.claims],
            "basis": self.basis.value,
            "citation": self.citation,
            "derivation": self.derivation,
        }

    @classmethod
    def from_json(cls, d: object, *, resolve_import: ImportResolver | None = None) -> Overlay:
        """Strict inverse of :meth:`to_json`; every failure raises ``RecipeError``.

        Claims load through :meth:`arah.claims.Claim.from_json`, so a stored ``checked`` or
        ``formal`` claim comes back as an unverified ``heuristic`` one.
        """
        return _guard("<overlay>", lambda: _overlay_from_json(d, resolve_import))


def _check_overlay(i: int, o: object, shape: tuple[int, ...]) -> None:
    """Validate overlay ``i`` against a tensor of ``shape``."""
    if not isinstance(o, Overlay):
        raise RecipeError(f"overlay {i}: must be an Overlay, got {type(o).__name__}")
    try:
        block = o.region.shape(shape)
    except RegionError as e:
        raise RegionError(f"overlay {i}: region does not fit spec shape {shape}: {e}") from None
    try:
        o.construction.shape(block)
    except RecipeError as e:
        raise RecipeError(
            f"overlay {i}: construction does not fit its region block {block}: {e}"
        ) from None


@dataclass(frozen=True, eq=False)
class Recipe(_CanonicalEq):
    """The complete, deterministic description of one weight tensor.

    ``spec`` is the target shape and dtype, ``base`` the construction evaluated at
    ``spec.shape``, ``why``/``author`` the rationale and author of the base, and
    ``overlays`` the ordered edits (applied in order; a later ``set`` wins where regions
    overlap). Everything is validated on construction: every region must be in bounds for
    ``spec.shape`` and every overlay's construction must have that region's block shape.
    Complex dtypes are rejected (constructions are real). Equality and hashing follow
    canonical JSON.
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
        check_text(self.why, "Recipe.why")
        check_text(self.author, "Recipe.author")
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
            _check_overlay(i, o, self.spec.shape)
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
        ``imported`` base, else ``torch.float32`` (as :func:`arah.weight` does).
        """
        if not isinstance(source, Construction):
            raise RecipeError(f"Recipe.of needs a Construction, got {type(source).__name__}")
        s = source.shape(None if shape is None else check_shape(shape, "Recipe.of shape"))
        if dtype is None:
            lazy = _as_imported_lazy(source)
            if isinstance(source, Imported):
                dtype = source.spec.dtype
            elif lazy is not None:
                dtype = lazy.spec.dtype
            else:
                dtype = torch.float32
        return cls(TensorSpec(s, dtype), source, why, author)

    def with_overlay(self, overlay: Overlay) -> Recipe:
        """A new recipe with ``overlay`` appended. Only the new overlay is validated (the
        existing ones already were), so appending one at a time stays linear."""
        return self.with_overlays((overlay,))

    def with_overlays(self, overlays: Iterable[Overlay]) -> Recipe:
        """A new recipe with ``overlays`` appended in order (only they are validated)."""
        new = tuple(overlays)
        shape = self.spec.shape
        for k, o in enumerate(new, start=len(self.overlays)):
            _check_overlay(k, o, shape)
        out = object.__new__(Recipe)
        for name in ("spec", "base", "why", "author"):
            object.__setattr__(out, name, getattr(self, name))
        object.__setattr__(out, "overlays", self.overlays + new)
        return out

    def overlay(
        self,
        key: object,
        construction: Construction,
        *,
        why: str,
        author: str,
        op: OverlayOp = "set",
        claims: Sequence[Claim] = (),
        basis: Basis = Basis.author_choice,
        citation: str | None = None,
        derivation: str | None = None,
    ) -> Recipe:
        """A new recipe with one more overlay on the region ``key`` (parsed against
        ``spec.shape`` with :meth:`arah.region.Region.parse`, so ``(0, slice(1, 3))`` and
        ``...`` work like indexing). Arguments as :class:`Overlay`."""
        region = Region.parse(key, self.spec.shape)
        return self.with_overlay(
            Overlay(
                region, construction, why, author, op, tuple(claims), basis, citation, derivation
            )
        )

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

    def nodes(self) -> Iterator[Construction]:
        """Every construction node of the base, then of each overlay, pre-order."""
        return walk(self.base, *(o.construction for o in self.overlays))

    def free_constants(self) -> tuple[float, ...]:
        """Every authored float: the base's, then each overlay's, in order."""
        out = list(self.base.free_constants())
        for o in self.overlays:
            out.extend(o.construction.free_constants())
        return tuple(out)

    def blame(self, index: tuple[int, ...]) -> tuple[int, Overlay] | str | None:
        """``(position, overlay)`` of the last overlay (of any op) that touched element
        ``index``, else a donor provenance string (``donor:<digest[:12]>/<name>[region]``)
        when the base is an :class:`~arah.donor.ImportedLazy`, else None.

        ``index`` is a tuple of ints, one per axis; negative entries count from the end like
        Python indexing. Out-of-range or malformed indices raise ``RegionError``. For every
        edit the value depends on, use :meth:`blame_chain`.
        """
        idx = self._normalize_index(index)
        for i in range(len(self.overlays) - 1, -1, -1):
            if self.overlays[i].region.contains(idx):
                return i, self.overlays[i]
        lazy = _as_imported_lazy(self.base)
        if lazy is not None:
            return _donor_blame(lazy)
        return None

    def blame_chain(self, index: tuple[int, ...]) -> list[tuple[int, Overlay]]:
        """Every overlay element ``index``'s value depends on, in order: the last ``set``
        that wrote it, then every ``add``/``mul`` after it. Empty if only the base did; if no
        ``set`` touched it, the base and every ``add``/``mul`` that touched it count."""
        idx = self._normalize_index(index)
        chain: list[tuple[int, Overlay]] = []
        for i in range(len(self.overlays) - 1, -1, -1):
            o = self.overlays[i]
            if o.region.contains(idx):
                chain.append((i, o))
                if o.op == "set":
                    break
        chain.reverse()
        return chain

    def shadowed(self) -> list[tuple[int, int]]:
        """Every ``(earlier, later)`` pair of overlay positions where the later one is a
        ``set`` whose region shares an element with the earlier one (so it overwrites some
        of its values). A later ``add`` or ``mul`` never shadows: it builds on the earlier
        value. Sorted; found by a sweep over bounding boxes, so sparse edits stay fast."""
        regions = [o.region for o in self.overlays]
        return sorted((i, j) for i, j in _overlap_pairs(regions) if self.overlays[j].op == "set")

    def shadowed_fully(self) -> list[int]:
        """Positions of dead overlays: every element their region touches is later
        overwritten by a ``set`` overlay. A later ``add`` or ``mul`` does not kill an earlier
        overlay (its value still flows into the result), and an ``add``/``mul`` overlay is
        itself dead only if later ``set`` overlays cover all of it.

        Exact and never per element. Overlays with an empty region write nothing and are
        dead; an overlay that no later ``set`` touches is alive. For the rest, the regions
        involved are coordinate-compressed into a grid of disjoint atoms, merged by
        membership signature (:func:`arah.region.compress`), and a painter's pass runs from
        the last overlay to the first, each ``set`` claiming its atoms: an overlay is dead
        iff all its atoms were already claimed. Pairs are found by a bounding-box sweep, so
        work is near-linear for sparse edits and polynomial in the number of selectors
        otherwise. A grid beyond :data:`SHADOW_MAX_CELLS` (for example many coprime slice
        steps over a huge axis) raises :class:`~arah.errors.RecipeError` naming the axis and
        overlays.
        """
        regions = [o.region for o in self.overlays]
        dead = [i for i, r in enumerate(regions) if r.size == 0]
        live = [i for i, r in enumerate(regions) if r.size > 0]
        candidates: set[int] = set()
        involved: set[int] = set()
        for p, q in _overlap_pairs([regions[i] for i in live]):
            if self.overlays[live[q]].op == "set":
                candidates.add(live[p])
                involved.update((live[p], live[q]))
        if not candidates:
            return dead
        chosen = sorted(involved)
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
        claimed = np.zeros(grid, dtype=np.bool_)
        for pos in reversed(range(len(chosen))):
            i = chosen[pos]
            key = np.ix_(*members[pos]) if members[pos] else ()
            if i in candidates and bool(claimed[key].all()):
                dead.append(i)
            elif self.overlays[i].op == "set":
                claimed[key] = True
        return sorted(dead)

    def summary(self, max_chars: int = 2000) -> str:
        """A short, deterministic, line-oriented description for people and LLM authors.

        The first line gives the spec, the base and the counts; then one line per overlay
        (position, op, region, construction kind, author, basis and why) until
        ``max_chars`` would be exceeded, then ``...(+N more overlays)``. Long texts are cut
        with ``...``. The result is at most ``max_chars`` characters (``max_chars`` must be
        at least 200).
        """
        if type(max_chars) is not int or max_chars < 200:
            raise RecipeError(f"summary max_chars must be an int >= 200, got {max_chars!r}")
        ops = {op: 0 for op in OVERLAY_OPS}
        for o in self.overlays:
            ops[o.op] += 1
        counts = " ".join(f"{k}={v}" for k, v in ops.items())
        lazy_base = _as_imported_lazy(self.base)
        base_desc = (
            f"{self.base.kind} {_donor_blame(lazy_base)}"
            if lazy_base is not None
            else f"{self.base.kind} ({node_count(self.base)} nodes)"
        )
        head = [
            f"recipe {list(self.spec.shape)} {dtype_name(self.spec.dtype)} "
            f"portable={self.portable}",
            f"base: {base_desc} by {_clip(self.author, 40)}: {_clip(self.why, 120)}",
            f"overlays: {len(self.overlays)} ({counts})",
        ]
        lines = [_clip(line, max_chars // 4) for line in head]
        used = sum(len(line) + 1 for line in lines)
        n = len(self.overlays)
        for i, o in enumerate(self.overlays):
            lazy_ov = _as_imported_lazy(o.construction)
            ov_desc = (
                f"{o.construction.kind} {_donor_blame(lazy_ov)}"
                if lazy_ov is not None
                else o.construction.kind
            )
            line = _clip(
                f"[{i}] {o.op} {_region_text(o.region)} <- {ov_desc} by "
                f"{_clip(o.author, 40)} ({o.basis.value}): {_clip(o.why, 120)}",
                max_chars // 4,
            )
            after = n - i - 1
            reserve = len(f"...(+{after} more overlays)") + 1 if after else 0
            if used + len(line) + 1 + reserve > max_chars:
                lines.append(f"...(+{n - i} more overlays)")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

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
            # region read and result, plus broadcast index tensors unless every axis is a slice
            index_axes = 0 if all(isinstance(ax, Slice) for ax in o.region.axes) else len(shape)
            scratch = 8 * bn * (index_axes + 2)
            peak = max(peak, b + oc.peak_bytes + scratch)
            ops += oc.element_ops + 3 * bn
        if self.spec.dtype == torch.float64:
            cast_peak = (b if self.overlays else 2 * b) + CAST_SCRATCH_BYTES
        else:
            cast_peak = b + self.spec.dtype.itemsize * n + CAST_SCRATCH_BYTES
        return EvalCost(max(peak, cast_peak), ops + 16 * n)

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
        with exact_fp(user_code="user_code" in self.flags):  # one probe pair per recipe
            out = self._materialize()
        out.requires_grad_(False)
        return out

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
            idx = o.region.apply(buf)
            value = o.construction.evaluate(o.region.shape(shape))
            if o.op == "set":
                buf[idx] = value
            elif o.op == "add":
                buf[idx] = buf[idx] + value
            else:
                buf[idx] = buf[idx] * value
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
        raises :class:`~arah.errors.RecipeError` naming the offending path. Overlay claims
        load as :meth:`arah.claims.Claim.from_json` loads them (``checked``/``formal`` come
        back as unverified ``heuristic``).
        """
        return _guard("<recipe>", lambda: _recipe_from_json(d, resolve_import))

    def json_digest(self) -> str:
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


def _as_imported_lazy(node: Construction) -> ImportedLazy | None:
    """Return ``node`` as :class:`~arah.donor.ImportedLazy` if it is one, without importing."""
    mod = sys.modules.get("arah.donor.lazy")
    if mod is None:
        return None
    cls = getattr(mod, "ImportedLazy", None)
    if isinstance(cls, type) and isinstance(node, cls):
        return node  # type: ignore[return-value]
    return None


def _donor_blame(lazy: ImportedLazy) -> str:
    suffix = "" if lazy.region is None else _region_text(lazy.region)
    return f"donor:{lazy.donor_digest[:12]}/{lazy.name}{suffix}"


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())  # one line
    return text if len(text) <= n else text[: max(0, n - 3)] + "..."


def _region_text(region: Region) -> str:
    parts = []
    for ax in region.axes:
        if isinstance(ax, Slice):
            step = "" if ax.step == 1 else f":{ax.step}"
            parts.append(f"{ax.start}:{ax.stop}{step}")
        else:
            vals = ",".join(str(v) for v in ax.values[:4])
            more = f",...(+{len(ax.values) - 4})" if len(ax.values) > 4 else ""
            parts.append(f"{{{vals}{more}}}")
    return "[" + ", ".join(parts) + "]"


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


def _optional_text(d: Mapping[str, Any], key: str, path: str) -> str | None:
    v = d[key]
    if v is not None and type(v) is not str:
        raise RecipeError(f"{path}.{key}: must be a string or null, got {type(v).__name__}")
    return v


def _claim_at(path: str, c: object) -> Claim:
    try:
        return Claim.from_json(c)  # type: ignore[arg-type]  # Claim.from_json checks the type
    except ArahError as e:
        raise RecipeError(f"{path}: {e}") from None


def _overlay_at(d: object, path: str, resolve_import: ImportResolver | None) -> Overlay:
    m = _exact_keys(d, _OVERLAY_KEYS, path, "an overlay")
    region = _at(f"{path}.region", lambda: Region.from_json(m["region"]))
    construction = _at(
        f"{path}.construction",
        lambda: construction_from_json(m["construction"], resolve_import=resolve_import),
    )
    why, author, op = _text(m, "why", path), _text(m, "author", path), _text(m, "op", path)
    raw_claims = m["claims"]
    if type(raw_claims) is not list:
        raise RecipeError(f"{path}.claims: must be a list, got {type(raw_claims).__name__}")
    claims = tuple(_claim_at(f"{path}.claims[{i}]", c) for i, c in enumerate(raw_claims))
    basis = _text(m, "basis", path)
    citation = _optional_text(m, "citation", path)
    derivation = _optional_text(m, "derivation", path)
    return _at(
        path,
        lambda: Overlay(
            region,
            construction,
            why,
            author,
            op,  # type: ignore[arg-type]  # validated by Overlay
            claims,
            basis,  # type: ignore[arg-type]  # validated and coerced by Overlay
            citation,
            derivation,
        ),
    )


def _overlay_from_json(d: object, resolve_import: ImportResolver | None) -> Overlay:
    o = _overlay_at(d, "<overlay>", resolve_import)
    _check_canonical(o, _loaded_claims(d), "<overlay>")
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
    _check_canonical(r, {**m, "overlays": [_loaded_claims(o) for o in raw]}, "<recipe>")
    return r


def _loaded_claims(d: object) -> object:
    """``d`` (overlay JSON) with its claims as :meth:`Claim.from_json` returns them, so the
    canonical-form check accepts a stored checked/formal claim that loads as heuristic."""
    if type(d) is not dict or type(d.get("claims")) is not list:
        return d
    try:
        claims = [Claim.from_json(c).to_json() for c in d["claims"]]
    except ArahError:
        return d  # reported by the parser
    return {**d, "claims": claims}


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


def _sweep(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort boxes along the axis that yields the fewest overlapping intervals.

    Returns ``(order, ends)``: box ``order[p]`` can only meet boxes ``order[q]`` with
    ``p < q < ends[p]`` (their intervals on that axis overlap), so the scan costs
    ``sum(ends - arange - 1)`` box tests instead of all pairs.
    """
    n = lo.shape[0]
    best: tuple[int, np.ndarray, np.ndarray] | None = None
    for k in range(lo.shape[1]):
        order = np.argsort(lo[:, k], kind="stable")
        ends = np.searchsorted(lo[order, k], hi[order, k], side="right")
        work = int((ends - np.arange(n) - 1).sum())
        if best is None or work < best[0]:
            best = (work, order, ends)
    if best is None:  # rank 0: every box is the one element
        return np.arange(n), np.full(n, n)
    return best[1], best[2]


def _overlap_pairs(regions: Sequence[Region]) -> list[tuple[int, int]]:
    """Every ``(i, j)``, ``i < j``, of nonempty regions sharing an element (exact).

    Bounding boxes are swept along their least-crowded axis (:func:`_sweep`) and filtered
    on every axis, so only box-overlapping pairs reach the exact :meth:`Region.overlaps`.
    """
    live = [i for i, r in enumerate(regions) if r.size > 0]
    if len(live) < 2:
        return []
    boxes = [regions[i] for i in live]
    lo, hi = _bounds(boxes)
    order, ends = _sweep(lo, hi)
    pairs: list[tuple[int, int]] = []
    for p in range(len(boxes)):
        if ends[p] <= p + 1:
            continue
        a = int(order[p])
        others = order[p + 1 : ends[p]]
        near = others[((lo[others] <= hi[a]) & (hi[others] >= lo[a])).all(axis=1)]
        for b in near.tolist():
            i, j = (a, b) if a < b else (b, a)
            if boxes[i].overlaps(boxes[j]):
                pairs.append((live[i], live[j]))
    return pairs
