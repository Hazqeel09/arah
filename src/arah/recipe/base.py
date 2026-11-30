"""The construction algebra: base class, registry, JSON form and arithmetic combinators.

A :class:`Construction` is a small, frozen, serializable, deterministic expression that
evaluates to a float64 CPU tensor. It is the authoring surface for written weights: an
author writes ``0.5 * eye(4) + full(1.0, (4, 4))`` instead of dumping numbers.

Contracts every construction obeys:

* **Shape protocol.** :meth:`Construction.shape` returns the construction's shape.
  Constructions with an intrinsic shape check it against ``expected``; shape-free ones
  (``zeros()``/``full(v)`` without a shape) need ``expected`` and raise without it.
* **Evaluation.** :meth:`Construction.evaluate` (not overridable) checks the shape, calls
  the subclass's ``_evaluate`` and verifies the result is exactly that shape, float64, CPU,
  contiguous and not requiring grad. Only exact elementwise/indexing ops are used
  (no matmul, no reductions), so values are bit-identical on every machine. The exceptions
  are flagged per kind: ``transcendental`` kinds would use the platform math library (no
  built-in kind does: ``givens`` and ``dft`` use correctly rounded pure-Python cos/sin)
  and ``user_code`` kinds run user functions; a rebuild is guaranteed bit-exact only for
  trees with neither flag (:attr:`Construction.portable`).
* **Equality.** Two constructions are equal iff their canonical JSON is identical: equal
  structure and bit-identical floats (``0.0 != -0.0``; every NaN equals every NaN, matching
  the canonical JSON NaN policy). Constructions are hashable.
* **JSON form.** ``{"kind": str, "params": {...}}`` with children nested inside ``params``.
  :func:`from_json` is strict (exact keys, exact types, known kinds, canonical form) and
  every failure raises :class:`~arah.errors.RecipeError` naming the offending path, for
  example ``params.terms[0].params.value``.
"""

from __future__ import annotations

import functools
import math
import operator
import os
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from typing import Any, ClassVar, final

import numpy as np
import torch

from arah._canonical import canonical_dumps
from arah._fpenv import exact_fp
from arah._nan import canonicalize_nan
from arah._util import MAX_DIM, safe_repr
from arah.errors import CanonicalFormError, CanonicalTypeError, RecipeError
from arah.recipe.cost import EvalCost

__all__ = [
    "MAX_DEPTH",
    "MAX_NODES",
    "MAX_RANK",
    "Add",
    "Construction",
    "FieldError",
    "ImportResolver",
    "Neg",
    "ParamReader",
    "Scale",
    "Transpose",
    "check_child",
    "check_float",
    "check_float_tuple",
    "check_int",
    "check_int_tuple",
    "check_shape",
    "depth",
    "from_json",
    "node_count",
    "register",
    "registered_kinds",
    "to_json",
    "walk",
]

ImportResolver = Callable[[str], torch.Tensor]
"""Maps an imported tensor's key (its digest) to the tensor; threaded through from_json."""

MAX_RANK = 64
"""Largest tensor rank a construction may have."""

MAX_DEPTH = 128
"""Deepest allowed construction tree. Keeps every recursive walk (evaluate, to_json,
canonical encoding, equality) well inside Python's recursion limit. Sums do not nest:
``a + b + c + ...`` is one n-ary :class:`Add`."""

MAX_NODES = 2**16
"""Largest allowed construction tree, in nodes, with shared subtrees counted every time
they occur (so ``c = c + c`` repeated is rejected). Equality, hashing, ``to_json`` and
``evaluate`` are linear in this count; 65536 nodes keeps canonical JSON to a few MB and
small-tensor evaluation to about a second, far beyond any readable authored recipe."""

_KIND_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
_REGISTRY: dict[str, type[Construction]] = {}
_REGISTRY_LOCK = threading.Lock()


def _before_fork() -> None:
    _REGISTRY_LOCK.acquire()


def _after_fork_in_parent() -> None:
    _REGISTRY_LOCK.release()


def _after_fork_in_child() -> None:
    global _REGISTRY_LOCK
    _REGISTRY_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )

Shape = tuple[int, ...]


class FieldError(RecipeError):
    """A construction parameter is invalid; ``field`` names it (e.g. ``"values[2]"``).

    :func:`from_json` uses ``field`` to report the full path of the offending value.
    """

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


# --------------------------------------------------------------------------- validation


def _is_bool(value: object) -> bool:
    return isinstance(value, bool | np.bool_)


def check_int(value: object, field: str, *, minimum: int | None = None) -> int:
    """Coerce ``value`` to a plain ``int`` (numpy ints allowed, bool rejected)."""
    if _is_bool(value):
        raise FieldError(field, f"{field} must be an integer, got bool {value}")
    try:
        i = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise FieldError(
            field, f"{field} must be an integer, got {type(value).__name__} {safe_repr(value)}"
        ) from None
    if minimum is not None and i < minimum:
        raise FieldError(field, f"{field} must be >= {minimum}, got {i}")
    return int(i)


def check_float(value: object, field: str) -> float:
    """Coerce ``value`` to a plain ``float``.

    Floats and numpy floats are accepted if exactly representable as float64; ints are
    accepted if exactly representable (``2**53 + 1`` is not). bool is rejected. NaN and
    infinities are allowed (they are legitimate authored values, such as ``-inf`` masks);
    every NaN (any sign or payload) becomes the one canonical ``math.nan``.
    """
    f = _check_float(value, field)
    return math.nan if math.isnan(f) else f


def _check_float(value: object, field: str) -> float:
    if _is_bool(value):
        raise FieldError(field, f"{field} must be a real number, got bool {value!r}")
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.floating):
        f = float(value)
        if not (math.isnan(f) or bool(value == f)):
            raise FieldError(
                field,
                f"{field} = {value!r} ({type(value).__name__}) is not exactly "
                "representable as float64; round it explicitly",
            )
        return f
    try:
        i = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise FieldError(
            field, f"{field} must be a real number, got {type(value).__name__} {safe_repr(value)}"
        ) from None
    try:
        f = float(i)
    except OverflowError:
        raise FieldError(field, f"{field} = {i} is too large for float64") from None
    if int(f) != i:
        raise FieldError(
            field,
            f"{field} = {i} is not exactly representable as float64 (nearest is {f!r}); "
            "pass the float you mean",
        )
    return f


def _as_list(value: object, field: str) -> list[object]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise FieldError(field, f"{field} must be 1-D, got an array of shape {value.shape}")
        return list(value)
    if isinstance(value, list | tuple | range):
        return list(value)
    raise FieldError(
        field, f"{field} must be a list or tuple, got {type(value).__name__} {safe_repr(value)}"
    )


def check_int_tuple(value: object, field: str, *, minimum: int | None = None) -> tuple[int, ...]:
    """Coerce a sequence of integers to a tuple of plain ints."""
    return tuple(
        check_int(v, f"{field}[{i}]", minimum=minimum) for i, v in enumerate(_as_list(value, field))
    )


def check_float_tuple(value: object, field: str) -> tuple[float, ...]:
    """Coerce a 1-D sequence of numbers to a tuple of plain floats."""
    return tuple(check_float(v, f"{field}[{i}]") for i, v in enumerate(_as_list(value, field)))


def check_shape(value: object, field: str = "shape") -> Shape:
    """Coerce ``value`` to a shape: a tuple of nonnegative ints with an int64-sized product."""
    dims = check_int_tuple(value, field, minimum=0)
    if len(dims) > MAX_RANK:
        raise FieldError(field, f"{field} has rank {len(dims)}; the maximum is {MAX_RANK}")
    n = 1
    for d in dims:
        n *= d
        if d > MAX_DIM or n > MAX_DIM:
            raise FieldError(field, f"{field} {dims} has more elements than int64 can count")
    return dims


def check_child(value: object, field: str) -> Construction:
    """Check that a child field holds a Construction (type only).

    Depth and node-count bounds are enforced generically for every construction by the base
    class after ``__post_init__``; composites need not (and cannot forget to) check them.
    """
    if not isinstance(value, Construction):
        raise FieldError(
            field, f"{field} must be a Construction, got {type(value).__name__} {safe_repr(value)}"
        )
    return value


def _child_items(value: object, field: str) -> Iterator[tuple[str, Construction]]:
    """Constructions inside a field value, flattening (nested) tuples and lists."""
    if isinstance(value, Construction):
        yield field, value
    elif isinstance(value, tuple | list):
        for i, v in enumerate(value):
            yield from _child_items(v, f"{field}[{i}]")


def walk(*roots: Construction) -> Iterator[Construction]:
    """Every node of the trees under ``roots``, pre-order (shared subtrees once per
    occurrence). Iterative, so any depth is safe; trees are bounded by :data:`MAX_NODES`."""
    todo: list[Construction] = list(reversed(roots))
    while todo:
        node = todo.pop()
        yield node
        todo.extend(reversed(node.children()))


def _tree_stats(c: Construction) -> tuple[int, int]:
    cached = c.__dict__.get("_arah_tree")
    if cached is None:
        cached = _validate_tree(c)
    return (int(cached[0]), int(cached[1]))


def depth(c: Construction) -> int:
    """Nesting depth of ``c`` (a leaf is 1); bounded by :data:`MAX_DEPTH`."""
    return _tree_stats(c)[0]


def node_count(c: Construction) -> int:
    """Number of nodes in ``c`` with shared subtrees counted every time they occur.

    Bounded by :data:`MAX_NODES`.
    """
    return _tree_stats(c)[1]


def _check_bounds(d: int, n: int, field: str) -> None:
    if d > MAX_DEPTH:
        raise FieldError(
            field,
            f"construction nesting would exceed MAX_DEPTH = {MAX_DEPTH}; flatten the "
            "expression (long sums are fine: a + b + c ... is one n-ary add)",
        )
    if n > MAX_NODES:
        raise FieldError(
            field,
            f"construction would exceed MAX_NODES = {MAX_NODES} nodes (shared subtrees "
            "count every time they occur); use a structured construction or imported",
        )


def _validate_tree(c: Construction) -> tuple[int, int]:
    """Enforce MAX_DEPTH / MAX_NODES for ``c`` (children already validated) and cache.

    If ``__post_init__`` already derived the stats incrementally (``Add`` flattening a
    leading Add), they were bounds-checked there and are returned as is.
    """
    cached = c.__dict__.get("_arah_tree")
    if cached is not None:
        return (int(cached[0]), int(cached[1]))
    d, n = 1, 1
    for field, child in c._child_fields():
        cd, cn = _tree_stats(child)
        d = max(d, cd + 1)
        n += cn
        _check_bounds(d, n, field)
    stats = (d, n)
    object.__setattr__(c, "_arah_tree", stats)
    return stats


# --------------------------------------------------------------------------- base class


def _try_shape(c: Construction, expected: Shape | None) -> Shape | None:
    """Shape of ``c``: checked against ``expected`` if given, else inferred (None if free)."""
    if expected is not None:
        return c.shape(expected)
    return c._shape(None)


@dataclass(frozen=True, eq=False)
class Construction(ABC):
    """Abstract base of every construction (a frozen dataclass; see the module docstring).

    Subclasses are ``@register``-ed ``@dataclass(frozen=True, eq=False)`` classes that set
    ``kind`` and implement ``_shape``, ``_evaluate``, ``params`` and ``_from_params``;
    they validate and coerce their fields in ``__post_init__`` (raising
    :class:`FieldError`), so a hostile JSON dict cannot build an invalid construction.
    """

    kind: ClassVar[str]
    transcendental: ClassVar[bool] = False
    """True for kinds whose values come from the platform math library, which may differ in
    the last bit across machines. No built-in kind sets it (``givens``/``dft`` compute
    correctly rounded values in pure Python); it exists for kinds that cannot."""
    user_code: ClassVar[bool] = False
    """True for kinds whose values come from user code arah cannot vouch for."""

    # ---- generic hooks (not for subclasses to override)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("evaluate", "shape", "cost"):
            if name in cls.__dict__:
                raise RecipeError(
                    f"{cls.__name__} overrides {name}(); implement _{name}() instead "
                    "(the base wrapper enforces the shape, evaluate and cost contracts)"
                )
        own = cls.__dict__.get("__post_init__")
        if own is not None and not getattr(own, "_arah_wrapped", False):

            @functools.wraps(own)
            def post_init(self: Construction, *init_vars: Any) -> None:
                own(self, *init_vars)  # dataclass InitVars arrive positionally
                _validate_tree(self)

            post_init._arah_wrapped = True  # type: ignore[attr-defined]
            cls.__post_init__ = post_init  # type: ignore[method-assign]

    def __post_init__(self) -> None:
        """Validate tree bounds; subclass ``__post_init__`` methods are wrapped to do this."""
        _validate_tree(self)

    def _child_fields(self) -> Iterator[tuple[str, Construction]]:
        """``(field path, child)`` pairs, flattening tuple and list fields."""
        for f in fields(self):
            yield from _child_items(getattr(self, f.name), f.name)

    # ---- subclass protocol

    @abstractmethod
    def _shape(self, expected: Shape | None) -> Shape | None:
        """Return the intrinsic shape, else ``expected`` (None when free and not given).

        ``expected`` is already validated. Composites check children with
        ``child.shape(expected)``; the base class compares the result with ``expected``.
        """

    @abstractmethod
    def _evaluate(self, shape: Shape) -> torch.Tensor:
        """Return the value at the resolved ``shape`` (float64, CPU, contiguous).

        :meth:`evaluate` never mutates it (NaN canonicalization is out of place), so it may
        share storage with data the construction holds; :meth:`evaluate` may then return
        that storage, and every caller that writes must clone first.
        """

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Return the JSON-able parameters; children appear as nested :func:`to_json` dicts."""

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        """Read constructor keyword arguments from ``r`` with exact types."""
        raise RecipeError(f"construction kind {cls.kind!r} cannot be deserialized")

    def _own_constants(self) -> tuple[float, ...]:
        """Free float constants held directly by this node (not its children)."""
        return ()

    def _cost(self, shape: Shape) -> EvalCost:
        """Static upper estimate of ``_evaluate(shape)`` (see :mod:`arah.recipe.cost`).

        Children are costed with ``child._node_cost(child_shape)``; the evaluate wrapper's
        own cost (NaN canonicalization) is added by the base class. Every built-in kind
        overrides this. The default, for kinds that do not, is conservative: two float64
        buffers of the output plus every child's peak at once (children at their intrinsic
        shape, else at ``shape``).
        """
        n = math.prod(shape)
        peak, ops = 16 * n, 2 * n
        for child in self.children():
            cs = child._shape(None)
            c = child._node_cost(cs if cs is not None else shape)
            peak += c.peak_bytes
            ops += c.element_ops
        return EvalCost(peak, ops)

    @final
    def _node_cost(self, shape: Shape) -> EvalCost:
        """:meth:`_cost` plus the evaluate wrapper, cached per shape (no shape validation)."""
        cache: dict[Shape, EvalCost] | None = self.__dict__.get("_arah_cost")
        if cache is None:
            cache = {}
            object.__setattr__(self, "_arah_cost", cache)
        hit = cache.get(shape)
        if hit is None:
            inner = self._cost(shape)
            n = math.prod(shape)
            # canonicalize_nan: a bool mask, and a second float64 buffer when there is a NaN
            hit = EvalCost(max(inner.peak_bytes, 17 * n), inner.element_ops + n)
            cache[shape] = hit
        return hit

    # ---- public API

    @final
    def cost(self, shape: Shape | None = None) -> EvalCost:
        """Static estimate of evaluating at ``shape`` (the intrinsic shape when None).

        Nothing is evaluated: the estimate comes from the tree's structure (see
        :mod:`arah.recipe.cost`). Raises :class:`~arah.errors.RecipeError` like
        :meth:`shape` when the shape does not fit.
        """
        return self._node_cost(self.shape(shape))

    def children(self) -> tuple[Construction, ...]:
        """Direct sub-constructions in field order (tuple/list fields are flattened)."""
        return tuple(c for _, c in self._child_fields())

    def _tree_flags(self) -> tuple[bool, bool]:
        cached = self.__dict__.get("_arah_flags")
        if cached is None:
            nodes = list(walk(self))
            trans = any(n.transcendental for n in nodes)
            user = any(n.user_code for n in nodes)
            cached = (trans, user)
            object.__setattr__(self, "_arah_flags", cached)
        return (bool(cached[0]), bool(cached[1]))

    @property
    def contains_transcendental(self) -> bool:
        """True if any node in the tree is ``transcendental`` (platform libm may differ)."""
        return self._tree_flags()[0]

    @property
    def contains_user_code(self) -> bool:
        """True if any node in the tree is ``user_code`` (arah gives no value guarantee)."""
        return self._tree_flags()[1]

    @property
    def portable(self) -> bool:
        """True if re-evaluating this tree anywhere is guaranteed bit-identical.

        Only trees with neither flag carry the guarantee: ``transcendental`` values depend on
        the platform's math library (they may differ in the last bit across machines or torch
        builds), and ``user_code`` values depend on user functions arah cannot vouch for.
        """
        trans, user = self._tree_flags()
        return not (trans or user)

    def free_constants(self) -> tuple[float, ...]:
        """Every authored float in the tree, pre-order (structural ints are not included)."""
        out = list(self._own_constants())
        for c in self.children():
            out.extend(c.free_constants())
        return tuple(out)

    @final
    def shape(self, expected: Shape | None) -> Shape:
        """Return this construction's shape.

        Raises :class:`~arah.errors.RecipeError` if it disagrees with ``expected`` or if the
        construction is shape-free and ``expected`` is None.
        """
        exp = None if expected is None else check_shape(expected, "expected shape")
        s = self._shape(exp)
        if s is None:
            raise RecipeError(
                f"cannot infer the shape of {self.kind!r}: it has no intrinsic shape; "
                "pass an explicit shape (for example zeros((2, 3)) or full(v, (2, 3)))"
            )
        if exp is not None and s != exp:
            raise RecipeError(f"{self.kind!r} has shape {s} but shape {exp} was expected")
        return s

    @final
    def evaluate(self, shape: Shape) -> torch.Tensor:
        """Return the value as a float64, CPU, contiguous tensor of exactly ``shape``.

        ``shape`` is required (pass ``c.shape(None)`` for an intrinsically shaped
        construction) and must agree with :meth:`shape`. Every NaN in the result is the
        canonical quiet NaN (``0x7ff8000000000000``), whatever produced it, so values are
        bit-identical across platforms and JSON round trips.

        Ownership: the result may share storage with data the construction holds (see
        :meth:`_evaluate`), so treat it as read-only; clone it before writing into it.

        Raises :class:`~arah.errors.UnsupportedPlatformError` if subnormals are flushed to
        zero on the calling thread, before or after the outermost evaluation (see
        :mod:`arah._fpenv`). Allocation failures (a shape too
        large for memory) propagate as torch's own ``RuntimeError``; bounding sizes is the
        loader's size policy, not this method's.
        """
        if shape is None:
            raise RecipeError(
                "evaluate needs the resolved shape; use c.evaluate(c.shape(None)) for a "
                "construction with an intrinsic shape"
            )
        s = self.shape(shape)
        with exact_fp(user_code=self.contains_user_code):  # outermost evaluate only
            out = self._evaluate(s)
        if not (
            isinstance(out, torch.Tensor)
            and out.dtype == torch.float64
            and out.device.type == "cpu"
            and tuple(out.shape) == s
            and out.is_contiguous()
            and not out.requires_grad
        ):
            desc = (
                f"{out.dtype} {out.device} shape {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()} requires_grad={out.requires_grad}"
                if isinstance(out, torch.Tensor)
                else type(out).__name__
            )
            raise RecipeError(
                f"construction {self.kind!r} broke the evaluate contract: expected a "
                f"float64 cpu contiguous tensor of shape {s} without grad, got {desc}"
            )
        return canonicalize_nan(out)  # out of place: never mutates storage _evaluate shares

    # ---- equality

    def _identity(self) -> str:
        cached = self.__dict__.get("_arah_identity")
        if cached is None:
            cached = canonical_dumps(to_json(self))
            object.__setattr__(self, "_arah_identity", cached)
        return str(cached)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Construction):
            return NotImplemented
        return self is other or self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        """IPython/hypothesis pretty printing: the plain repr (never walks dataclass fields)."""
        p.text(repr(self))

    # ---- operators

    def __mul__(self, other: object) -> Construction:
        if isinstance(other, Construction) or _is_bool(other):
            return NotImplemented
        if isinstance(other, int | float | np.integer | np.floating):
            return Scale(check_float(other, "scalar"), self)
        return NotImplemented

    __rmul__ = __mul__

    def __add__(self, other: object) -> Construction:
        if not isinstance(other, Construction):
            return NotImplemented
        return Add((self, other))

    def __radd__(self, other: object) -> Construction:
        # Only the int 0, so that builtin sum(terms) works: sum(ts) == ts[0] + ts[1] + ...
        if type(other) is int and other == 0:
            return self
        return NotImplemented

    def __sub__(self, other: object) -> Construction:
        if not isinstance(other, Construction):
            return NotImplemented
        return Add((self, Neg(other)))

    def __neg__(self) -> Construction:
        return Neg(self)

    @property
    def T(self) -> Construction:
        """2-D transpose. Raises :class:`~arah.errors.RecipeError` if the rank is not 2."""
        s = self._shape(None)
        if s is not None and len(s) != 2:
            raise RecipeError(
                f".T needs a 2-D construction, {self.kind!r} has shape {s}; "
                "use Transpose(x, dims) for other ranks"
            )
        return Transpose(self, (1, 0))


# --------------------------------------------------------------------------- registry


def register[C: type[Construction]](cls: C) -> C:
    """Class decorator registering a construction under its ``kind``.

    The class must be a ``@dataclass(frozen=True, eq=False)`` subclass of
    :class:`Construction` (so structural equality is the base class's), and ``kind`` must be a
    lowercase snake_case string not already registered.
    """
    if not (isinstance(cls, type) and issubclass(cls, Construction)):
        raise RecipeError(f"register needs a Construction subclass, got {safe_repr(cls)}")
    params = cls.__dict__.get("__dataclass_params__")
    if params is None or not params.frozen:
        raise RecipeError(
            f"{cls.__name__} must be decorated with @dataclass(frozen=True, eq=False)"
        )
    if cls.__eq__ is not Construction.__eq__ or cls.__hash__ is not Construction.__hash__:
        raise RecipeError(
            f"{cls.__name__} overrides __eq__/__hash__; use @dataclass(frozen=True, eq=False) "
            "so equality stays canonical-JSON based"
        )
    if (
        cls.evaluate is not Construction.evaluate
        or cls.shape is not Construction.shape
        or cls.cost is not Construction.cost
    ):
        raise RecipeError(
            f"{cls.__name__} overrides evaluate(), shape() or cost(); implement _evaluate(), "
            "_shape() and _cost() instead (the base wrapper enforces the contracts)"
        )
    post_init = cls.__post_init__
    if post_init is not Construction.__post_init__ and not getattr(
        post_init, "_arah_wrapped", False
    ):
        raise RecipeError(
            f"{cls.__name__}.__post_init__ was replaced after class creation, bypassing the "
            "tree-bounds hook; define __post_init__ in the class body instead"
        )
    kind = cls.__dict__.get("kind")
    if not (isinstance(kind, str) and _KIND_RE.fullmatch(kind)):
        raise RecipeError(
            f"{cls.__name__}.kind must be a lowercase snake_case string, got {kind!r}"
        )
    with _REGISTRY_LOCK:
        if kind in _REGISTRY:
            raise RecipeError(
                f"construction kind {kind!r} is already registered by "
                f"{_REGISTRY[kind].__qualname__}; choose a different kind"
            )
        _REGISTRY[kind] = cls
    return cls


def registered_kinds() -> tuple[str, ...]:
    """All registered construction kinds, sorted."""
    with _REGISTRY_LOCK:
        return tuple(sorted(_REGISTRY))


# --------------------------------------------------------------------------- JSON


def to_json(c: Construction) -> dict[str, Any]:
    """Return ``{"kind": ..., "params": ...}`` (canonical-JSON-able; floats stay floats)."""
    return {"kind": c.kind, "params": c.params()}


class ParamReader:
    """Strict, path-aware access to a node's ``params`` during :func:`from_json`.

    Every getter requires the exact JSON type (``int`` is not ``float``; bool is neither) and
    reports failures as ``<path>: <message>``. Unread keys are rejected afterwards.
    """

    def __init__(
        self,
        params: dict[str, Any],
        prefix: str,
        resolve_import: ImportResolver | None,
        level: int = 1,
    ) -> None:
        self._params = params
        self._level = level
        self._prefix = prefix
        self._used: set[str] = set()
        self.resolve_import = resolve_import

    def path(self, field: str) -> str:
        """Full path of ``field`` (e.g. ``params.terms[0].params.value``)."""
        return f"{self._prefix}params.{field}"

    def error(self, field: str, message: str) -> RecipeError:
        """A RecipeError located at ``field``."""
        return RecipeError(f"{self.path(field)}: {message}")

    def raw(self, field: str) -> Any:
        """The raw JSON value of a required key."""
        if field not in self._params:
            raise RecipeError(f"{self._prefix}params: missing required key {field!r}")
        self._used.add(field)
        return self._params[field]

    def get_int(self, field: str) -> int:
        """A required plain-int value."""
        v = self.raw(field)
        if type(v) is not int:
            raise self.error(field, f"must be an integer, got {type(v).__name__} {v!r}")
        return v

    def get_float(self, field: str) -> float:
        """A required plain-float value (ints are not accepted: canonical JSON keeps floats)."""
        v = self.raw(field)
        if type(v) is not float:
            raise self.error(field, f"must be a float, got {type(v).__name__} {v!r}")
        return v

    def get_int_list(self, field: str) -> list[int]:
        """A required JSON list of plain ints."""
        v = self.raw(field)
        if type(v) is not list:
            raise self.error(field, f"must be a list of integers, got {type(v).__name__}")
        for i, x in enumerate(v):
            if type(x) is not int:
                raise self.error(f"{field}[{i}]", f"must be an integer, got {type(x).__name__}")
        return v

    def get_float_list(self, field: str) -> list[float]:
        """A required JSON list of plain floats."""
        v = self.raw(field)
        if type(v) is not list:
            raise self.error(field, f"must be a list of floats, got {type(v).__name__}")
        for i, x in enumerate(v):
            if type(x) is not float:
                raise self.error(f"{field}[{i}]", f"must be a float, got {type(x).__name__}")
        return v

    def get_optional_shape(self, field: str) -> list[int] | None:
        """A required key holding null or a list of plain ints."""
        if self.raw(field) is None:
            return None
        return self.get_int_list(field)

    def child(self, field: str) -> Construction:
        """Deserialize the nested construction at ``field``."""
        return _from_json(
            self.raw(field), self.path(field) + ".", self.resolve_import, self._level + 1
        )

    def child_at(self, value: object, field: str) -> Construction:
        """Deserialize a construction found inside a read key (for nested-list params).

        ``field`` is its location relative to ``params`` (e.g. ``"rows[0][1]"``); the caller
        has already read the enclosing key with :meth:`raw` and bounded its size.
        """
        return _from_json(value, self.path(field) + ".", self.resolve_import, self._level + 1)

    def child_list(self, field: str) -> list[Construction]:
        """Deserialize a required JSON list of nested constructions at ``field``."""
        v = self.raw(field)
        if type(v) is not list:
            raise self.error(field, f"must be a list of constructions, got {type(v).__name__}")
        if len(v) > MAX_NODES:
            raise self.error(
                field, f"has {len(v)} constructions; at most MAX_NODES = {MAX_NODES} are allowed"
            )
        return [
            _from_json(x, f"{self.path(field)}[{i}].", self.resolve_import, self._level + 1)
            for i, x in enumerate(v)
        ]

    def check_all_used(self) -> None:
        """Raise if ``params`` has keys the construction did not read."""
        extra = set(self._params) - self._used
        if extra:
            raise RecipeError(f"{self._prefix}params: unexpected keys {sorted(map(repr, extra))}")


def _from_json(
    d: object, prefix: str, resolve_import: ImportResolver | None, level: int
) -> Construction:
    where = prefix[:-1] if prefix else "<root>"
    if level > MAX_DEPTH:
        raise RecipeError(
            f"{where}: construction is nested too deep (MAX_DEPTH = {MAX_DEPTH}); "
            "flatten the expression"
        )
    if not isinstance(d, dict):
        raise RecipeError(
            f"{where}: a construction must be a JSON object "
            f'{{"kind": ..., "params": ...}}, got {type(d).__name__}'
        )
    if set(d) != {"kind", "params"}:
        raise RecipeError(
            f'{where}: a construction must have exactly the keys "kind" and "params", '
            f"got {sorted(map(str, d))}"
        )
    kind = d["kind"]
    if type(kind) is not str:
        raise RecipeError(f"{prefix}kind: must be a string, got {type(kind).__name__}")
    with _REGISTRY_LOCK:
        cls = _REGISTRY.get(kind)
    if cls is None:
        raise RecipeError(
            f"{prefix}kind: unknown construction kind {kind!r}; known kinds: "
            f"{', '.join(registered_kinds())}"
        )
    params = d["params"]
    if type(params) is not dict:
        raise RecipeError(f"{prefix}params: must be a JSON object, got {type(params).__name__}")
    reader = ParamReader(params, prefix, resolve_import, level)
    try:
        kwargs = cls._from_params(reader)
    except FieldError as e:  # raised by validators reused while reading; children are pathed
        raise RecipeError(f"{prefix}params.{e.field}: {e}") from None
    reader.check_all_used()
    try:
        return cls(**kwargs)
    except FieldError as e:
        raise RecipeError(f"{prefix}params.{e.field}: {e}") from None
    except RecipeError as e:
        raise RecipeError(f"{prefix}params: {e}") from None


def from_json(d: object, *, resolve_import: ImportResolver | None = None) -> Construction:
    """Strict inverse of :func:`to_json`.

    ``resolve_import`` is passed to every node (``imported`` constructions use it to fetch
    their tensors). The input must be exactly what :func:`to_json` produces for the result;
    anything else raises :class:`~arah.errors.RecipeError` with the offending path.
    """
    c = _from_json(d, "", resolve_import, 1)
    try:
        canonical = canonical_dumps(to_json(c)) == canonical_dumps(d)
    except (CanonicalFormError, CanonicalTypeError) as e:
        raise RecipeError(f"<root>: not canonical JSON-able: {e}") from None
    if not canonical:
        raise RecipeError(
            "<root>: construction JSON is not in canonical form; re-serialize it with to_json"
        )
    return c


# --------------------------------------------------------------------------- combinators


def _unary_cost(child: EvalCost, shape: Shape) -> EvalCost:
    """A node that evaluates one child and writes a new float64 result of ``shape``."""
    n = math.prod(shape)
    return EvalCost(max(child.peak_bytes, 16 * n), child.element_ops + n)


@register
@dataclass(frozen=True, eq=False)
class Scale(Construction):
    """``c * x``: multiply every element by the float ``c`` (one IEEE rounding, exact)."""

    kind: ClassVar[str] = "scale"
    c: float
    x: Construction

    def __post_init__(self) -> None:
        object.__setattr__(self, "c", check_float(self.c, "c"))
        check_child(self.x, "x")

    def _shape(self, expected: Shape | None) -> Shape | None:
        return _try_shape(self.x, expected)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return self.x.evaluate(shape) * self.c

    def _cost(self, shape: Shape) -> EvalCost:
        return _unary_cost(self.x._node_cost(shape), shape)

    def params(self) -> dict[str, Any]:
        return {"c": self.c, "x": to_json(self.x)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"c": r.get_float("c"), "x": r.child("x")}

    def _own_constants(self) -> tuple[float, ...]:
        return (self.c,)


@register
@dataclass(frozen=True, eq=False)
class Add(Construction):
    """``t0 + t1 + ... + tn`` elementwise, evaluated strictly left to right.

    The value is ``((t0 + t1) + t2) + ...``, so it rounds exactly like the left-deep chain
    ``a + b + c``. Canonical form: a leading Add term is flattened into this one (that is
    the same left-to-right order); any other Add term stays nested, because
    ``a + (b + c)`` rounds differently. All terms must have the same shape.
    Repeated ``+`` and ``sum()`` extend the leading Add incrementally (no re-walk).

    Evaluation keeps one accumulator and evaluates the term with the largest estimated
    peak first (only terms 0 and 1 may swap, which IEEE addition allows bit for bit), so
    nested sums need O(1) buffers. If a user-registered kind's ``_cost`` raises, the
    terms are evaluated in written order instead; the value is the same either way.
    """

    kind: ClassVar[str] = "add"
    terms: tuple[Construction, ...]

    def __post_init__(self) -> None:
        raw = _as_list(self.terms, "terms")
        if len(raw) < 2:
            raise FieldError("terms", f"add needs at least 2 terms, got {len(raw)}")
        head = raw[0]
        if not isinstance(head, Add):
            for i, t in enumerate(raw):
                check_child(t, f"terms[{i}]")
            object.__setattr__(self, "terms", tuple(raw))
            return  # stats computed by the generic hook
        # Flatten the leading Add incrementally: O(new terms) Python work plus a C-level
        # tuple copy, so repeated ``+`` and ``sum()`` stay fast.
        d, n = _tree_stats(head)  # head's own node becomes this node
        offset = len(head.terms) - 1
        for i, t in enumerate(raw[1:], start=1):
            field = f"terms[{offset + i}]"
            child = check_child(t, field)
            cd, cn = _tree_stats(child)
            d, n = max(d, cd + 1), n + cn
            _check_bounds(d, n, field)
        object.__setattr__(self, "terms", head.terms + tuple(raw[1:]))
        object.__setattr__(self, "_arah_tree", (d, n))

    def _shape(self, expected: Shape | None) -> Shape | None:
        shapes = [_try_shape(t, expected) for t in self.terms]
        if expected is not None:
            return expected
        known = [s for s in shapes if s is not None]
        if not known:
            return None
        first = next(i for i, k in enumerate(shapes) if k is not None)
        s = known[0]
        for i, k in enumerate(shapes):
            if k is not None and k != s:
                raise RecipeError(
                    f"add: terms[{i}] has shape {k} but terms[{first}] has shape {s}; shapes differ"
                )
        for t, ts in zip(self.terms, shapes, strict=True):
            if ts is None:
                t.shape(s)
        return s

    def _heaviest(self, shape: Shape) -> tuple[int, list[EvalCost]]:
        costs = [t._node_cost(shape) for t in self.terms]
        h = max(range(len(costs)), key=lambda i: (costs[i].peak_bytes, -i))
        return h, costs

    def _first_term(self, shape: Shape) -> int:
        """The term to evaluate first: the heaviest by estimated peak, or term 0 (written
        order) when a user-registered kind's ``_cost`` raises. The order only affects
        memory, never the value, so a broken estimate must not fail an evaluation."""
        try:
            return self._heaviest(shape)[0]
        except Exception:  # user code in a registered kind; the value does not depend on it
            return 0

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        # Memory: one owned float64 accumulator, added into in place. The term with the
        # largest estimated peak is evaluated first, while nothing else is held, so nested
        # sums (a + (b + (c + ...))) need O(1) buffers whatever their depth. The rounding is
        # still ((t0 + t1) + t2) + ...: only the first two terms can swap, and IEEE 754
        # addition is commutative bit for bit (NaN payloads are canonicalized afterwards).
        h = self._first_term(shape)
        heavy: torch.Tensor | None = None
        if h <= 1:
            acc = self.terms[h].evaluate(shape).clone()  # evaluate may share storage
            acc += self.terms[1 - h].evaluate(shape)
            start = 2
        else:
            heavy = self.terms[h].evaluate(shape)
            acc = self.terms[0].evaluate(shape).clone()
            start = 1
        for i in range(start, len(self.terms)):
            if i == h:
                assert heavy is not None
                acc += heavy
                heavy = None
            else:
                acc += self.terms[i].evaluate(shape)
        return acc

    def _cost(self, shape: Shape) -> EvalCost:
        b = 8 * math.prod(shape)
        h, costs = self._heaviest(shape)
        others = max(c.peak_bytes for i, c in enumerate(costs) if i != h)
        held = b if h <= 1 else 2 * b  # the accumulator, plus the heavy term when held
        peak = max(costs[h].peak_bytes, b + held, held + others)
        ops = sum(c.element_ops for c in costs) + len(costs) * math.prod(shape)
        return EvalCost(peak, ops)

    def params(self) -> dict[str, Any]:
        return {"terms": [to_json(t) for t in self.terms]}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"terms": r.child_list("terms")}


@register
@dataclass(frozen=True, eq=False)
class Neg(Construction):
    """``-x`` elementwise (exact)."""

    kind: ClassVar[str] = "neg"
    x: Construction

    def __post_init__(self) -> None:
        check_child(self.x, "x")

    def _shape(self, expected: Shape | None) -> Shape | None:
        return _try_shape(self.x, expected)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return -self.x.evaluate(shape)

    def _cost(self, shape: Shape) -> EvalCost:
        return _unary_cost(self.x._node_cost(shape), shape)

    def params(self) -> dict[str, Any]:
        return {"x": to_json(self.x)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"x": r.child("x")}


@register
@dataclass(frozen=True, eq=False)
class Transpose(Construction):
    """Permute axes: ``result.shape[i] == x.shape[dims[i]]`` (like ``Tensor.permute``)."""

    kind: ClassVar[str] = "transpose"
    x: Construction
    dims: tuple[int, ...]

    def __post_init__(self) -> None:
        check_child(self.x, "x")
        dims = check_int_tuple(self.dims, "dims", minimum=0)
        if sorted(dims) != list(range(len(dims))):
            raise FieldError("dims", f"dims {dims} must be a permutation of range({len(dims)})")
        if len(dims) > MAX_RANK:
            raise FieldError("dims", f"dims has rank {len(dims)}; the maximum is {MAX_RANK}")
        object.__setattr__(self, "dims", dims)

    def _child_shape(self, shape: Shape) -> Shape:
        if len(shape) != len(self.dims):
            raise RecipeError(
                f"transpose dims {self.dims} have rank {len(self.dims)} but the shape is {shape}"
            )
        child = [0] * len(shape)
        for i, d in enumerate(self.dims):
            child[d] = shape[i]
        return tuple(child)

    def _shape(self, expected: Shape | None) -> Shape | None:
        if expected is not None:
            self.x.shape(self._child_shape(expected))
            return expected
        cs = self.x._shape(None)
        if cs is None:
            return None
        if len(cs) != len(self.dims):
            raise RecipeError(
                f"transpose dims {self.dims} have rank {len(self.dims)} but the operand "
                f"has shape {cs}"
            )
        return tuple(cs[d] for d in self.dims)

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        return self.x.evaluate(self._child_shape(shape)).permute(self.dims).contiguous()

    def _cost(self, shape: Shape) -> EvalCost:
        return _unary_cost(self.x._node_cost(self._child_shape(shape)), shape)

    def params(self) -> dict[str, Any]:
        return {"x": to_json(self.x), "dims": list(self.dims)}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        return {"x": r.child("x"), "dims": tuple(r.get_int_list("dims"))}
