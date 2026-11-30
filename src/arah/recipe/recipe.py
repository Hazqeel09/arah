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

Memory: materialization holds one float64 buffer of the full shape (plus, while it runs,
each overlay's own evaluation and the cast result). Lazy or streamed materialization of
huge recipes is a later phase.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from arah._canonical import canonical_digest, canonical_dumps
from arah._nan import canonicalize_nan
from arah.errors import (
    ArahError,
    AuthoringError,
    CanonicalFormError,
    CanonicalTypeError,
    RecipeError,
    RegionError,
)
from arah.recipe.base import Construction, ImportResolver
from arah.recipe.base import from_json as construction_from_json
from arah.recipe.base import to_json as construction_to_json
from arah.recipe.external import Imported
from arah.region import Index, Region, Slice
from arah.tensor_id import TensorSpec, dtype_name

__all__ = ["FORMAT", "Overlay", "Recipe"]

FORMAT = "arah-recipe-v1"
"""Value of the ``"format"`` key of a serialized recipe."""

_RECIPE_KEYS = frozenset({"format", "spec", "base", "why", "author", "overlays"})
_OVERLAY_KEYS = frozenset({"region", "construction", "why", "author"})

# Float dtypes that have no infinity: an infinite value cannot be stored in them.
_NO_INF = frozenset(
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
)
# Float dtypes whose float64 cast torch rounds twice (through float32).
_NARROW = frozenset(
    {torch.float16, torch.bfloat16}
    | {
        getattr(torch, n)
        for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
        if hasattr(torch, n)
    }
)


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
        s = source.shape(None if shape is None else tuple(shape))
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
        """True iff no ``user_code`` node is present (values then match on every machine)."""
        return "user_code" not in self.flags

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

        Computed exactly from the region selectors (never per element), so it is cheap for
        huge regions. An overlay with an empty region writes nothing and is reported too.
        The cost grows with the number of later overlays that overlap one another, not with
        the number of elements.
        """
        boxes = [o.region.axes for o in self.overlays]
        return [i for i, b in enumerate(boxes) if _uncovered(b, boxes[i + 1 :]) == 0]

    # ---- values

    def materialize(self) -> torch.Tensor:
        """Evaluate the recipe: a new CPU tensor of ``spec`` with ``requires_grad=False``.

        See the module docstring for the exact rounding, refusal and NaN rules.
        """
        shape = self.spec.shape
        buf = self.base.evaluate(shape)
        # evaluate may share storage with data a construction holds; own the buffer before
        # writing into it or handing it out.
        owned = False
        if self.overlays:
            buf = buf.clone()
            owned = True
        for o in self.overlays:
            block = o.region.shape(shape)
            buf[o.region.apply(buf)] = o.construction.evaluate(block)
        out = _cast(buf, self.spec.dtype, copy=not owned)
        out.requires_grad_(False)
        return out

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


# --------------------------------------------------------------------------- casting


def _first(mask: torch.Tensor) -> tuple[int, ...] | None:
    """Row-major index of the first True element of ``mask``, or None."""
    flat = mask.reshape(-1)
    hits = flat.nonzero()
    if hits.numel() == 0:
        return None
    pos = int(hits[0, 0])
    out: list[int] = []
    for d in reversed(mask.shape):
        out.append(pos % d)
        pos //= d
    return tuple(reversed(out))


def _refuse(buf: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype, why: str) -> None:
    idx = _first(mask)
    if idx is None:
        return
    v = float(buf[idx].item()) if buf.dim() else float(buf.item())
    raise RecipeError(
        f"element {idx} = {v.hex()} ({v!r}) {why} {dtype_name(dtype)}; arah never rounds or "
        "saturates silently: change the authored value or choose another dtype"
    )


def _overflow_mask(buf: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Finite values that round to nearest beyond the largest finite value of ``dtype``."""
    fmax = torch.finfo(dtype).max
    _m, e = math.frexp(fmax)
    ulp = math.ldexp(torch.finfo(dtype).eps, e - 1)
    limit = fmax + ulp / 2  # exact in float64 for every supported dtype
    mag = buf.abs()
    over = mag > limit
    if (fmax / ulp) % 2 == 1:  # a tie at the limit goes to the even neighbour beyond fmax
        over |= mag == limit
    return over & buf.isfinite()


def _round_to_odd_f32(x: torch.Tensor) -> torch.Tensor:
    """float64 -> float32 rounding to odd; then any rounding to a format with at least two
    fewer significand bits is correctly rounded (Boldo and Melquiond)."""
    y = x.to(torch.float32)
    inexact = x.isfinite() & (y.double() != x)
    even = (y.view(torch.int32) & 1) == 0
    fix = inexact & even
    if bool(fix.any()):
        toward = torch.where(x > y.double(), float("inf"), float("-inf")).to(torch.float32)
        y = torch.where(fix, torch.nextafter(y, toward), y)
    return y


def _cast(buf: torch.Tensor, dtype: torch.dtype, *, copy: bool) -> torch.Tensor:
    if dtype == torch.bool:
        _refuse(buf, ~((buf == 0) | (buf == 1)), dtype, "is not exactly representable in")
        return buf.to(dtype)
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        lo, hi_excl = float(info.min), float(info.max) + 1.0  # powers of two: exact
        ok = buf.isfinite() & (buf == buf.trunc()) & (buf >= lo) & (buf < hi_excl)
        _refuse(buf, ~ok, dtype, "is not exactly representable in")
        return buf.to(dtype)
    if dtype == torch.float64:
        return canonicalize_nan(buf.clone() if copy else buf)
    _refuse(buf, _overflow_mask(buf, dtype), dtype, "would overflow")
    if dtype in _NO_INF:
        _refuse(buf, buf.isinf(), dtype, "is an infinity, which cannot be stored in")
    out = _round_to_odd_f32(buf).to(dtype) if dtype in _NARROW else buf.to(dtype)
    return canonicalize_nan(out)


# --------------------------------------------------------------------------- shadowing


def _count(ax: Slice | Index) -> int:
    return ax.count


def _slice_inter(a: Slice, b: Slice) -> Slice | None:
    if a.count == 0 or b.count == 0:
        return None
    lo, hi = max(a.start, b.start), min(a.last, b.last)
    if lo > hi:
        return None
    g = math.gcd(a.step, b.step)
    diff = b.start - a.start
    if diff % g:
        return None
    m = b.step // g
    t = (diff // g) * pow(a.step // g, -1, m) % m if m > 1 else 0
    x0 = a.start + a.step * t
    lcm = a.step // g * b.step
    first = x0 + -(-(lo - x0) // lcm) * lcm
    if first > hi:
        return None
    n = (hi - first) // lcm + 1
    if n == 1:
        return Slice(first, first + 1, 1)
    return Slice(first, first + (n - 1) * lcm + 1, lcm)


def _contains(ax: Slice | Index, v: int) -> bool:
    if isinstance(ax, Slice):
        return ax.start <= v < ax.stop and (v - ax.start) % ax.step == 0
    return v in ax.values  # values are sorted; Index sizes are what is stored anyway


def _axis_inter(a: Slice | Index, b: Slice | Index) -> Slice | Index | None:
    if isinstance(a, Slice) and isinstance(b, Slice):
        return _slice_inter(a, b)
    if isinstance(a, Index):
        vals = tuple(v for v in a.values if _contains(b, v))
    else:
        assert isinstance(b, Index)
        vals = tuple(v for v in b.values if _contains(a, v))
    return Index(vals) if vals else None


Box = tuple[Slice | Index, ...]


def _box_inter(a: Box, b: Box) -> Box | None:
    out: list[Slice | Index] = []
    for x, y in zip(a, b, strict=True):
        z = _axis_inter(x, y)
        if z is None:
            return None
        out.append(z)
    return tuple(out)


def _box_size(b: Box) -> int:
    return math.prod(_count(ax) for ax in b)


def _uncovered(box: Box, others: Sequence[Box]) -> int:
    """Exact number of elements of ``box`` in none of ``others`` (inclusion-exclusion by
    recursion: |A - (B u R)| = |A - R| - |(A n B) - R|, pruning disjoint and covering
    boxes)."""
    size = _box_size(box)
    if size == 0:
        return 0
    parts: list[Box] = []
    for o in others:
        x = _box_inter(box, o)
        if x is None:
            continue
        if _box_size(x) == size:  # o covers box
            return 0
        parts.append(x)
    if not parts:
        return size
    parts.sort(key=_box_size, reverse=True)
    head, rest = parts[0], parts[1:]
    return _uncovered(box, rest) - _uncovered(head, rest)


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
