"""Recipe-bound modules: every parameter and persistent buffer is written by a recipe.

The user-facing pieces:

* :func:`weight` / :func:`buffer` declare a tensor from a construction (or a full
  :class:`~arah.recipe.Recipe`), with a rationale, an author, claims and a :class:`Basis`;
* :class:`Module` is an ``nn.Module`` whose ``__setattr__`` turns a declaration into a
  registered ``nn.Parameter`` or buffer and keeps its :class:`WeightRecord`;
* :func:`author` binds a recipe to an existing parameter or buffer of any ``nn.Module``
  (for example ``nn.Linear.weight``), overwriting its values in place;
* :func:`records`, :func:`aliases` and :func:`audit` read the bindings back.

Each record lives on the module that owns the tensor, in ``owner._arah_records`` (keyed by
the local name), so ``copy.deepcopy``, ``state_dict`` and ``module.to`` work unchanged.
Values are materialized on the CPU; move the module afterwards. Drift detection and dtype
casting live in :mod:`arah.drift`.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import torch
from torch import nn

from arah import tensor_id
from arah._fpenv import exact_fp
from arah._util import HEX64_RE
from arah.basis import Basis, check_basis, check_claims
from arah.claims import Claim, Status
from arah.errors import ArahError, AuthoringError, RecipeError, RollbackError
from arah.recipe import Construction, EvalBudget, Imported, ImportResolver, Recipe
from arah.tensor_id import TensorSpec, digest, dtype_name

if TYPE_CHECKING:
    from arah.edit.transaction import Transaction

__all__ = [
    "UNSPECIFIED_AUTHOR",
    "AuditReport",
    "Basis",
    "BufferDecl",
    "Kind",
    "Module",
    "Origin",
    "TensorSpec",
    "WeightDecl",
    "WeightRecord",
    "aliases",
    "audit",
    "author",
    "buffer",
    "check_record_json",
    "install_record",
    "origin_of",
    "origin_summary",
    "records",
    "weight",
]

UNSPECIFIED_AUTHOR = "unspecified"
"""Default ``author``: a quick sketch stays one call, and :func:`audit` lists it."""

Kind = Literal["parameter", "buffer"]
Origin = Literal["authored", "computed", "imported"]

_RECORDS = "_arah_records"
_KINDS = ("parameter", "buffer")
_ORIGINS = ("authored", "computed", "imported")
_SWAP_TLS = threading.local()


def _is_imported(recipe: Recipe) -> bool:
    lazy_mod = sys.modules.get("arah.donor.lazy")
    lazy_cls = getattr(lazy_mod, "ImportedLazy", None) if lazy_mod is not None else None
    for node in recipe.nodes():
        if isinstance(node, Imported):
            return True
        if isinstance(lazy_cls, type) and isinstance(node, lazy_cls):
            return True
    return False


def origin_of(recipe: Recipe) -> Origin:
    """``imported`` if any node is ``imported``, else ``computed`` if any node runs user code
    (``from_function``), else ``authored``. Imported wins over computed."""
    if _is_imported(recipe):
        return "imported"
    return "computed" if "user_code" in recipe.flags else "authored"


def origin_summary(origins: Iterable[str]) -> str:
    """``"authored"`` iff every origin is authored (or there are none), else
    ``"contains-computed"``, ``"contains-imported"`` or ``"contains-computed-and-imported"``."""
    present = set(origins)
    computed, imported = "computed" in present, "imported" in present
    if computed and imported:
        return "contains-computed-and-imported"
    if imported:
        return "contains-imported"
    if computed:
        return "contains-computed"
    return "authored"


# --------------------------------------------------------------------------- declarations


@dataclass(frozen=True)
class _Decl:
    recipe: Recipe
    claims: tuple[Claim, ...]
    basis: Basis
    citation: str | None
    derivation: str | None
    dtype: torch.dtype | None
    """The dtype as passed (None: not given; a Recipe source fixes it). :func:`author` takes
    the existing tensor's dtype only when this is None."""
    budget: EvalBudget | None
    """The evaluation budget for materializing (None: the default budget)."""


def _check_budget(budget: object) -> EvalBudget | None:
    if budget is not None and not isinstance(budget, EvalBudget):
        raise AuthoringError(
            f"budget must be an arah.recipe.EvalBudget or None, got {type(budget).__name__}"
        )
    return budget


@dataclass(frozen=True)
class WeightDecl(_Decl):
    """A declared parameter: assign it to a :class:`Module` attribute or pass it to
    :func:`author`. Build it with :func:`weight`."""

    requires_grad: bool = True


@dataclass(frozen=True)
class BufferDecl(_Decl):
    """A declared buffer: assign it to a :class:`Module` attribute or pass it to
    :func:`author`. Build it with :func:`buffer`."""

    persistent: bool = True


def _build(
    source: Construction | Recipe,
    why: str | None,
    author: str | None,
    dtype: torch.dtype | None,
    shape: Sequence[int] | None,
    claims: Sequence[Claim],
    basis: Basis,
    citation: str | None,
    derivation: str | None,
) -> dict[str, Any]:
    if dtype is not None and not isinstance(dtype, torch.dtype):
        raise AuthoringError(f"dtype must be a torch.dtype or None, got {dtype!r}")
    if isinstance(source, Recipe):
        if why is not None and why != source.why:
            raise AuthoringError(
                f"the Recipe already records why={source.why!r}; got why={why!r}. Leave why "
                "out (it is taken from the Recipe) or build a new Recipe",
                code="authoring.conflict",
                path="why",
            )
        if author is not None and author != source.author:
            raise AuthoringError(
                f"the Recipe already records author={source.author!r}; got author={author!r}. "
                "Leave author out (it is taken from the Recipe) or build a new Recipe",
                code="authoring.conflict",
                path="author",
            )
        if dtype is not None and dtype != source.spec.dtype:
            raise AuthoringError(
                f"the Recipe has dtype {source.spec.dtype}; got dtype={dtype}. Change it with "
                "dataclasses.replace(recipe, spec=TensorSpec(shape, dtype))",
                code="authoring.conflict",
                path="dtype",
            )
        if shape is not None and tuple(shape) != source.spec.shape:
            raise AuthoringError(
                f"the Recipe has shape {source.spec.shape}; got shape={tuple(shape)}",
                code="authoring.conflict",
                path="shape",
            )
        recipe = source
    elif isinstance(source, Construction):
        if why is None:
            raise AuthoringError(
                "why= is required: every written weight records why it has its values "
                "(only a Recipe source, which already records it, may leave it out)",
                code="authoring.missing_why",
                path="why",
            )
        recipe = Recipe.of(
            source,
            why=why,
            author=UNSPECIFIED_AUTHOR if author is None else author,
            dtype=dtype,
            shape=shape,
        )
    else:
        raise AuthoringError(
            f"source must be a Construction or a Recipe, got {type(source).__name__}"
        )
    b, c, d = check_basis(basis, citation, derivation)
    return {
        "recipe": recipe,
        "claims": check_claims(claims),
        "basis": b,
        "citation": c,
        "derivation": d,
        "dtype": recipe.spec.dtype if isinstance(source, Recipe) else dtype,
    }


def weight(
    source: Construction | Recipe,
    *,
    why: str | None = None,
    author: str | None = None,
    dtype: torch.dtype | None = None,
    shape: Sequence[int] | None = None,
    claims: Sequence[Claim] = (),
    basis: Basis = Basis.author_choice,
    citation: str | None = None,
    derivation: str | None = None,
    requires_grad: bool = True,
    budget: EvalBudget | None = None,
) -> WeightDecl:
    """Declare a parameter written by ``source``.

    ``dtype`` defaults to the original dtype of an ``imported`` base, else float32;
    ``shape`` is needed only for shape-free constructions such as ``zeros()``. ``why`` is
    required for a construction; ``author`` defaults to ``"unspecified"`` (which
    :func:`audit` lists). A :class:`~arah.recipe.Recipe` source keeps its own spec, ``why``
    and ``author``, so ``weight(recipe)`` needs neither; passing different values raises.
    ``basis`` says where the values come from (see
    :class:`Basis`). ``budget`` bounds materializing it (see :class:`~arah.recipe.EvalBudget`;
    None is the default budget). Raises :class:`~arah.errors.AuthoringError` on any invalid
    input, and :class:`~arah.errors.BudgetError` when the recipe exceeds its budget.
    """
    fields = _build(source, why, author, dtype, shape, claims, basis, citation, derivation)
    fields["budget"] = _check_budget(budget)
    if type(requires_grad) is not bool:
        raise AuthoringError(f"requires_grad must be a bool, got {requires_grad!r}")
    spec_dtype = fields["recipe"].spec.dtype
    if requires_grad and not spec_dtype.is_floating_point:
        raise AuthoringError(
            f"a {dtype_name(spec_dtype)} parameter cannot have requires_grad=True; pass "
            "requires_grad=False or declare it with buffer()"
        )
    return WeightDecl(**fields, requires_grad=requires_grad)


def buffer(
    source: Construction | Recipe,
    *,
    why: str | None = None,
    author: str | None = None,
    dtype: torch.dtype | None = None,
    shape: Sequence[int] | None = None,
    claims: Sequence[Claim] = (),
    basis: Basis = Basis.author_choice,
    citation: str | None = None,
    derivation: str | None = None,
    persistent: bool = True,
    budget: EvalBudget | None = None,
) -> BufferDecl:
    """Declare a buffer written by ``source``; arguments as :func:`weight`.

    ``persistent=False`` keeps it out of ``state_dict`` (it is still recorded and rebuilt
    from its recipe).
    """
    fields = _build(source, why, author, dtype, shape, claims, basis, citation, derivation)
    fields["budget"] = _check_budget(budget)
    if type(persistent) is not bool:
        raise AuthoringError(f"persistent must be a bool, got {persistent!r}")
    return BufferDecl(**fields, persistent=persistent)


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class _Baseline:
    """Private drift baseline: the tensor as last verified (never part of equality)."""

    version: int
    data_ptr: int
    device: torch.device
    shape: torch.Size
    stride: tuple[int, ...]
    ref: weakref.ref[torch.Tensor] | None
    """The verified tensor object itself (weakly). The fast drift path trusts ``version``,
    ``data_ptr``, ``device``, ``shape`` and ``stride`` only for this very object; ``None``
    (after ``copy.deepcopy``, pickling or any ``__setstate__``) forces a digest check."""

    @classmethod
    def of(cls, t: torch.Tensor) -> _Baseline:
        return cls(t._version, t.data_ptr(), t.device, t.shape, t.stride(), weakref.ref(t))

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["ref"] = None  # weakrefs cannot be pickled, and a copy is another tensor
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            object.__setattr__(self, k, v)
        object.__setattr__(self, "ref", None)  # a restored baseline is never trusted fast


_RECORD_KEYS = frozenset(
    {"recipe", "claims", "kind", "basis", "citation", "derivation", "origin", "value_digest"}
)


@dataclass(frozen=True)
class WeightRecord:
    """The provenance of one parameter or buffer: what wrote it, why, and its value digest.

    * ``recipe``, ``claims``, ``kind`` (``parameter`` or ``buffer``), ``basis`` with its
      ``citation`` or ``derivation`` (see :class:`Basis`);
    * ``origin``: :func:`origin_of` the recipe (``authored``, ``computed`` or
      ``imported``), checked on construction;
    * ``value_digest``: :func:`arah.digest` of the value the recipe wrote.

    Equality covers exactly these fields, so a record survives ``copy.deepcopy`` and
    checkpoints unchanged. :meth:`to_json` / :meth:`from_json` are its strict JSON form (the
    checkpoint manifest stores records this way). Each live record also carries a private
    drift baseline (the tensor's ``_version``, ``data_ptr``, device and a weak reference),
    used by :func:`arah.drift` and excluded from equality and JSON.
    """

    recipe: Recipe
    claims: tuple[Claim, ...]
    kind: Kind
    basis: Basis
    citation: str | None
    derivation: str | None
    origin: Origin
    value_digest: str
    _baseline: _Baseline | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.recipe, Recipe):
            raise AuthoringError(
                f"WeightRecord.recipe must be a Recipe, got {type(self.recipe).__name__}"
            )
        object.__setattr__(self, "claims", check_claims(self.claims, where="WeightRecord."))
        if self.kind not in _KINDS:
            raise AuthoringError(f"WeightRecord.kind must be one of {_KINDS}, got {self.kind!r}")
        if self.origin not in _ORIGINS:
            raise AuthoringError(
                f"WeightRecord.origin must be one of {_ORIGINS}, got {self.origin!r}"
            )
        want = origin_of(self.recipe)
        if self.origin != want:
            raise AuthoringError(
                f"WeightRecord.origin is {self.origin!r} but the recipe makes it {want!r} "
                "(imported if any node is imported, else computed if any node runs user code)"
            )
        b, c, d = check_basis(self.basis, self.citation, self.derivation)
        object.__setattr__(self, "basis", b)
        object.__setattr__(self, "citation", c)
        object.__setattr__(self, "derivation", d)
        if type(self.value_digest) is not str or not HEX64_RE.fullmatch(self.value_digest):
            raise AuthoringError(
                f"WeightRecord.value_digest must be 64 lowercase hex characters, got "
                f"{self.value_digest!r}"
            )
        if self._baseline is not None and not isinstance(self._baseline, _Baseline):
            raise AuthoringError("WeightRecord._baseline is private; leave it out")

    def rebaselined(self, t: torch.Tensor, value_digest: str) -> WeightRecord:
        """This record with ``value_digest`` and the drift baseline taken from ``t``."""
        return replace(self, value_digest=value_digest, _baseline=_Baseline.of(t))

    def to_json(self) -> dict[str, Any]:
        """``{"recipe", "claims", "kind", "basis", "citation", "derivation", "origin",
        "value_digest"}`` (canonical-JSON-able; the baseline is not included)."""
        return {
            "recipe": self.recipe.to_json(),
            "claims": [c.to_json() for c in self.claims],
            "kind": self.kind,
            "basis": self.basis.value,
            "citation": self.citation,
            "derivation": self.derivation,
            "origin": self.origin,
            "value_digest": self.value_digest,
        }

    @classmethod
    def from_json(cls, d: object, *, resolve_import: ImportResolver | None = None) -> WeightRecord:
        """Strict inverse of :meth:`to_json` (exact keys and types).

        ``resolve_import`` is passed to the recipe. Claims load through
        :meth:`arah.claims.Claim.from_json` (``checked``/``formal`` come back as unverified
        ``heuristic``). Every failure raises :class:`~arah.errors.AuthoringError` whose
        ``path`` names the offending key; the loaded record has no drift baseline.
        """
        m = check_record_json(d)
        try:
            recipe = Recipe.from_json(m["recipe"], resolve_import=resolve_import)
        except ArahError as e:
            raise AuthoringError(f"recipe: {e}", code="record.invalid", path="recipe") from None
        claims = tuple(Claim.from_json(c) for c in m["claims"])  # checked by check_record_json
        try:
            return cls(
                recipe,
                claims,
                m["kind"],
                m["basis"],
                m["citation"],
                m["derivation"],
                m["origin"],
                m["value_digest"],
            )
        except AuthoringError as e:
            raise AuthoringError(str(e), code="record.invalid", path="origin") from None


def check_record_json(d: object) -> dict[str, Any]:
    """Check everything of a :meth:`WeightRecord.to_json` dict except parsing its recipe:
    exact keys, exact types, claims, basis with citation/derivation, kind, origin and the
    digest form. Raise :class:`~arah.errors.AuthoringError` whose ``path`` names the key."""

    def fail(key: str, message: str) -> AuthoringError:
        return AuthoringError(f"{key}: {message}", code="record.invalid", path=key)

    if type(d) is not dict:
        raise fail("<record>", f"must be a JSON object, got {type(d).__name__}")
    if set(d) != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - set(d))
        extra = sorted(map(str, set(d) - _RECORD_KEYS))
        raise fail(
            "<record>",
            f"needs exactly the keys {sorted(_RECORD_KEYS)}; missing {missing}, unexpected {extra}",
        )
    if type(d["recipe"]) is not dict:
        raise fail("recipe", f"must be a JSON object, got {type(d['recipe']).__name__}")
    claims = d["claims"]
    if type(claims) is not list:
        raise fail("claims", f"must be a list, got {type(claims).__name__}")
    for i, c in enumerate(claims):
        try:
            Claim.from_json(c)
        except ArahError as e:
            raise fail(f"claims[{i}]", str(e)) from None
    for key in ("kind", "basis", "origin", "value_digest"):
        if type(d[key]) is not str:
            raise fail(key, f"must be a string, got {type(d[key]).__name__}")
    for key in ("citation", "derivation"):
        if d[key] is not None and type(d[key]) is not str:
            raise fail(key, f"must be a string or null, got {type(d[key]).__name__}")
    if d["kind"] not in _KINDS:
        raise fail("kind", f"must be one of {list(_KINDS)}, got {d['kind']!r}")
    if d["origin"] not in _ORIGINS:
        raise fail("origin", f"must be one of {list(_ORIGINS)}, got {d['origin']!r}")
    try:
        check_basis(d["basis"], d["citation"], d["derivation"])
    except ArahError as e:
        raise fail("basis", str(e)) from None
    if not HEX64_RE.fullmatch(d["value_digest"]):
        raise fail(
            "value_digest", f"must be 64 lowercase hex characters, got {d['value_digest']!r}"
        )
    return d


def _records_of(owner: nn.Module) -> dict[str, WeightRecord]:
    recs = owner.__dict__.get(_RECORDS)
    if recs is None:
        recs = {}
        object.__setattr__(owner, _RECORDS, recs)  # plain attribute, never a state_dict key
    return cast(dict[str, WeightRecord], recs)


def _slot(owner: nn.Module, local: str) -> tuple[Kind, torch.Tensor] | None:
    p = owner._parameters.get(local)
    if p is not None:
        return "parameter", p
    b = owner._buffers.get(local)
    if b is not None:
        return "buffer", b
    return None


def _make_record(
    recipe: Recipe,
    claims: Sequence[Claim],
    kind: Kind,
    basis: Basis,
    citation: str | None,
    derivation: str | None,
    t: torch.Tensor,
    value_digest: str,
) -> WeightRecord:
    return WeightRecord(
        recipe=recipe,
        claims=tuple(claims),
        kind=kind,
        basis=basis,
        citation=citation,
        derivation=derivation,
        origin=origin_of(recipe),
        value_digest=value_digest,
        _baseline=_Baseline.of(t),
    )


# ---- aliases
#
# A tensor object can sit in several slots (ties). Finding them all needs a walk of the
# whole model, and arah keeps no global or cached index (a cache would need invalidation
# hooks on torch itself and could still miss a tie written straight into ``_parameters``).
# So every author()/install_record() call walks the model once: one tensor per call costs
# O(model), and the batch form of :func:`author` authors any number of tensors in one walk.

_SlotIndex = dict[int, list[tuple[nn.Module, str]]]


def _slot_index(root: nn.Module) -> _SlotIndex:
    """``id(tensor) -> [(module, local name), ...]`` for every slot under ``root`` (one walk).

    Built and dropped within one call; the model holds every indexed tensor meanwhile, so
    ids cannot be reused.
    """
    index: _SlotIndex = {}
    for mod in root.modules():
        for name, v in [*mod._parameters.items(), *mod._buffers.items()]:
            if v is not None:
                index.setdefault(id(v), []).append((mod, name))
    return index


@dataclass
class _Plan:
    """One validated write, ready to commit."""

    owner: nn.Module
    local: str
    t: torch.Tensor
    kind: Kind
    recipe: Recipe
    claims: tuple[Claim, ...]
    basis: Basis
    citation: str | None
    derivation: str | None
    aliases: list[tuple[nn.Module, str]]
    requires_grad: bool | None = None
    values: torch.Tensor | None = None
    budget: EvalBudget | None = None
    name: str | None = None
    """The qualified name, when the caller knows it (used to name the tensor in errors)."""


def _plan(
    index: _SlotIndex,
    root: nn.Module,
    owner: nn.Module,
    local_name: str,
    recipe: Recipe,
    claims: Sequence[Claim],
    kind: Kind,
    basis: Basis,
    citation: str | None,
    derivation: str | None,
) -> _Plan:
    """Validate one write against the live tensor (nothing is mutated)."""
    slot = _slot(owner, local_name)
    if slot is None:
        raise AuthoringError(
            f"{type(owner).__name__} has no parameter or buffer {local_name!r} to write; "
            "register it first",
            code="authoring.no_slot",
            path=local_name,
        )
    have_kind, t = slot
    if kind != have_kind:
        raise AuthoringError(
            f"{local_name!r} is a {have_kind} but the record kind is {kind!r}; declare it with "
            f"{'weight' if have_kind == 'parameter' else 'buffer'}()",
            code="authoring.mismatch",
            path=local_name,
        )
    if not isinstance(recipe, Recipe):
        raise AuthoringError(f"recipe must be a Recipe, got {type(recipe).__name__}")
    spec = recipe.spec
    if tuple(t.shape) != spec.shape:
        raise AuthoringError(
            f"{local_name!r} has shape {tuple(t.shape)} but the recipe writes shape {spec.shape}",
            code="authoring.mismatch",
            path=local_name,
        )
    if t.dtype != spec.dtype:
        raise AuthoringError(
            f"{local_name!r} has dtype {t.dtype} but the recipe writes dtype {spec.dtype}",
            code="authoring.mismatch",
            path=local_name,
        )
    b, c, d = check_basis(basis, citation, derivation)
    slots = index.get(id(t), [])
    if not any(m is owner and n == local_name for m, n in slots):
        raise AuthoringError(
            f"{type(owner).__name__}.{local_name} is not a parameter or buffer under the given "
            f"root {type(root).__name__}; pass the model that contains it as root="
        )
    aliases = [(m, n) for m, n in slots if not (m is owner and n == local_name)]
    return _Plan(owner, local_name, t, kind, recipe, check_claims(claims), b, c, d, aliases)


def _write_values(t: torch.Tensor, values: torch.Tensor) -> None:
    """Copy ``values`` into ``t`` in place under ``no_grad`` (every commit and restore)."""
    with torch.no_grad():
        t.copy_(values)


def _commit(p: _Plan) -> WeightRecord:
    """Write a planned (and materialized) value in place, record it, drop alias records.

    Not atomic by itself: :func:`_atomic` undoes a partly done commit.
    """
    values = p.values if p.values is not None else p.recipe.materialize(budget=p.budget)
    _write_values(p.t, values)
    rec = _make_record(
        p.recipe, p.claims, p.kind, p.basis, p.citation, p.derivation, p.t, digest(values)
    )
    for mod, name in p.aliases:
        recs = mod.__dict__.get(_RECORDS)
        if recs:
            recs.pop(name, None)
    _records_of(p.owner)[p.local] = rec
    if p.requires_grad is not None:
        p.t.requires_grad_(p.requires_grad)
    return rec


# ---- atomic apply and rollback
#
# _apply_batch snapshots exactly the slots a batch touches, applies the batch, and on any
# failure (including KeyboardInterrupt) puts every touched slot back: values bit-exactly
# (dtype and device never change: writes are in place), the very record objects (drift
# baselines included), requires_grad, and for a delete the slot's object, its position in
# _parameters/_buffers and its non-persistent flag. Only the overwritten tensors' values
# are copied (to the CPU); untouched tensors, alias slots and deleted slots copy nothing.
# Nothing global is touched.


@dataclass
class _Snapshot:
    """The state of one slot before an apply touched it (see :func:`_apply_batch`)."""

    owner: nn.Module
    local: str
    name: str
    """How errors name the slot: the plan's qualified name, else ``Owner.local``."""
    step: int
    """The index of the step (plans first, then deletes) that touches the slot."""
    tensor: torch.Tensor
    """The object in the slot (the same object, kept so it can be put back)."""
    old_values: torch.Tensor | None
    """A CPU copy of the values the step overwrites; None when it writes no values."""
    old_record: WeightRecord | None
    had_records: bool
    """Whether ``owner`` had a records dict (a plain ``nn.Module`` may not)."""
    requires_grad: bool | None
    """The flag to restore; None when the step does not change it."""
    kind: Kind | None = None
    """For a delete: which of ``_parameters`` / ``_buffers`` held the slot."""
    order: tuple[str, ...] | None = None
    """For a delete: that dict's keys before the apply (one tuple shared per owner)."""
    record_order: tuple[str, ...] | None = None
    """When the step removes ``old_record``: the owner's record keys before the apply (one
    tuple shared per owner)."""
    non_persistent: bool = False
    """For a delete: whether the name was in ``_non_persistent_buffers_set``."""
    started: bool = False
    """Set before the step mutates anything; only started steps are rolled back."""


def _step_name(owner: nn.Module, local: str, name: str | None) -> str:
    return name if name is not None else f"{type(owner).__name__}.{local}"


def _cpu_copy(t: torch.Tensor) -> torch.Tensor | None:
    """A CPU copy of ``t``'s values (None for a meta tensor, which has none)."""
    if t.device.type == "meta":
        return None
    return t.detach().to("cpu", copy=True)


def _check_batch(plans: Sequence[_Plan], deletes: Sequence[tuple[nn.Module, str]]) -> None:
    seen: dict[int, str] = {}
    written: set[tuple[int, str]] = set()
    for p in plans:
        name = _step_name(p.owner, p.local, p.name)
        other = seen.get(id(p.t))
        if other is not None:
            raise AuthoringError(
                f"{name!r} and {other!r} reach the same tensor (the same name or a tie); write "
                "it once per batch"
            )
        seen[id(p.t)] = name
        written.add((id(p.owner), p.local))
    gone: set[tuple[int, str]] = set()
    for owner, local in deletes:
        if not isinstance(owner, nn.Module) or not isinstance(local, str):
            raise AuthoringError(
                f"a delete is a (module, local name) pair, got ({type(owner).__name__}, {local!r})"
            )
        key = (id(owner), local)
        if _slot(owner, local) is None:
            raise AuthoringError(
                f"{type(owner).__name__} has no parameter or buffer {local!r} to delete",
                path=local,
            )
        if key in gone:
            raise AuthoringError(f"{type(owner).__name__}.{local} is deleted twice", path=local)
        if key in written:
            raise AuthoringError(
                f"{type(owner).__name__}.{local} is deleted by a batch that also writes it; "
                "do one or the other",
                path=local,
            )
        gone.add(key)


def _snapshot(
    plans: Sequence[_Plan], deletes: Sequence[tuple[nn.Module, str]] = ()
) -> list[_Snapshot]:
    """Validate a batch and snapshot every slot it touches, in step order.

    Raises :class:`~arah.errors.AuthoringError`, before copying anything, if two plans reach
    one tensor, a delete names no parameter or buffer, names one slot twice, or names a
    slot a plan writes. Each plan's tensor is copied to the CPU (the snapshot's only copy
    of values); alias slots and deletes keep references, and a dict's key order is kept
    once per owner, so a snapshot is linear in the batch.
    """
    _check_batch(plans, deletes)
    record_orders: dict[int, tuple[str, ...]] = {}
    store_orders: dict[tuple[int, str], tuple[str, ...]] = {}

    def record_state(
        mod: nn.Module, local: str, removes: bool
    ) -> tuple[WeightRecord | None, bool, tuple[str, ...] | None]:
        recs: dict[str, WeightRecord] | None = mod.__dict__.get(_RECORDS)
        rec = None if recs is None else recs.get(local)
        order = None
        if removes and recs is not None and rec is not None:
            order = record_orders.get(id(mod))
            if order is None:
                order = record_orders[id(mod)] = tuple(recs)
        return rec, recs is not None, order

    snaps: list[_Snapshot] = []
    for i, p in enumerate(plans):
        name = _step_name(p.owner, p.local, p.name)
        rec, had, _ = record_state(p.owner, p.local, removes=False)  # replaced in place
        old = _cpu_copy(p.t)
        snaps.append(_Snapshot(p.owner, p.local, name, i, p.t, old, rec, had, p.t.requires_grad))
        for mod, local in p.aliases:  # _commit drops their records
            rec, had, rorder = record_state(mod, local, removes=True)
            snaps.append(
                _Snapshot(mod, local, name, i, p.t, None, rec, had, None, record_order=rorder)
            )
    for i, (owner, local) in enumerate(deletes, len(plans)):
        kind, t = cast(tuple[Kind, torch.Tensor], _slot(owner, local))
        store = owner._parameters if kind == "parameter" else owner._buffers
        order = store_orders.get((id(owner), kind))
        if order is None:
            order = store_orders[(id(owner), kind)] = tuple(store)
        rec, had, rorder = record_state(owner, local, removes=True)
        snaps.append(
            _Snapshot(
                owner,
                local,
                _step_name(owner, local, None),
                i,
                t,
                None,
                rec,
                had,
                None,
                kind=kind,
                order=order,
                record_order=rorder,
                non_persistent=local in owner._non_persistent_buffers_set,
            )
        )
    return snaps


def _delete_slot(owner: nn.Module, local: str) -> None:
    """Remove ``owner``'s parameter or buffer ``local`` and its record (one delete step)."""
    store = owner._parameters if local in owner._parameters else owner._buffers
    del store[local]
    owner._non_persistent_buffers_set.discard(local)
    recs = owner.__dict__.get(_RECORDS)
    if recs is not None:
        recs.pop(local, None)


def _reorder(d: dict[str, Any], order: tuple[str, ...]) -> None:
    """Reorder ``d`` in place to ``order`` (keys added since go last, keys gone are skipped)."""
    new = {k: d[k] for k in order if k in d}
    new.update(d)  # known keys keep their place in new; the rest are appended
    if list(new) == list(d):
        return
    try:
        d.clear()
        d.update(new)
    except BaseException:
        d.update(new)  # never leave the dict emptied
        raise


def _restore_slot(s: _Snapshot) -> None:
    """Put a deleted slot's tensor back (its position is restored by :func:`_rollback`)."""
    store: dict[str, Any] = s.owner._parameters if s.kind == "parameter" else s.owner._buffers
    store[s.local] = s.tensor
    if s.non_persistent:
        s.owner._non_persistent_buffers_set.add(s.local)


def _restore_record(s: _Snapshot) -> None:
    recs = s.owner.__dict__.get(_RECORDS)
    if s.old_record is not None:
        _records_of(s.owner)[s.local] = s.old_record  # the same object: baseline included
    elif recs is not None:
        recs.pop(s.local, None)
        if not s.had_records and not recs:  # created by the apply: remove it again
            s.owner.__dict__.pop(_RECORDS, None)


def _restore(s: _Snapshot) -> list[BaseException]:
    """Undo one snapshot's step; every part is attempted. Returns the parts' failures."""
    errors: list[BaseException] = []
    parts: list[Callable[[], object]] = []
    if s.order is not None:
        parts.append(lambda: _restore_slot(s))
    if s.old_values is not None:
        old = s.old_values
        parts.append(lambda: _write_values(s.tensor, old))
    parts.append(lambda: _restore_record(s))
    if s.requires_grad is not None:
        flag: bool = s.requires_grad

        def set_flag() -> None:
            if s.tensor.requires_grad != flag:
                s.tensor.requires_grad_(flag)

        parts.append(set_flag)
    for part in parts:
        try:
            part()
        except BaseException as e:  # collected; re-raised or reported by _rollback
            errors.append(e)
    return errors


def _rollback(
    snaps: Sequence[_Snapshot], cause: BaseException | None, *, reason: str, what: str
) -> None:
    """Undo every started step of ``snaps``, last first, then restore dict key orders.

    ``cause`` is the exception that made the rollback necessary (None for an explicit
    rollback, whose ``reason`` says why). Every slot is attempted even when another fails,
    even when a part is interrupted (``KeyboardInterrupt``): each slot's bookkeeping and each
    reorder is guarded, so the only unguarded window is the few statements between them.

    When nothing failed this returns (the caller re-raises ``cause``). When a part failed:

    * if ``cause`` is not an ``Exception`` (``KeyboardInterrupt``, ``SystemExit``), or else
      a failed part raised one, that interrupt is raised (never converted into an
      ``Exception`` an ``except Exception`` could swallow), with the
      :class:`~arah.errors.RollbackError` text added as a note and the RollbackError
      reachable from it (its ``__context__`` when the interrupt is ``cause``, else its
      ``__cause__``, itself chained to ``cause``);
    * otherwise :class:`~arah.errors.RollbackError` is raised, chained to ``cause``.

    The RollbackError's ``path`` lists the names not fully restored.
    """
    failed: list[str] = []
    notes: list[str] = []
    part_errors: list[BaseException] = []

    def fail(name: str, e: BaseException) -> None:
        part_errors.append(e)
        if name not in failed:
            failed.append(name)
        notes.append(f"{name}: {type(e).__name__}: {e}")

    orders: dict[tuple[int, str], tuple[str, dict[str, Any], tuple[str, ...]]] = {}
    for s in reversed(snaps):
        try:
            if not s.started:
                continue
            for e in _restore(s):
                fail(s.name, e)
            if s.order is not None:
                store = s.owner._parameters if s.kind == "parameter" else s.owner._buffers
                orders.setdefault((id(s.owner), str(s.kind)), (s.name, store, s.order))
            recs = s.owner.__dict__.get(_RECORDS)
            if s.record_order is not None and recs is not None:
                orders.setdefault((id(s.owner), _RECORDS), (s.name, recs, s.record_order))
        except BaseException as e:  # an interrupt in the bookkeeping: record it, go on
            fail(s.name, e)
    for name, d, order in list(orders.values()):  # once per dict: linear in the batch
        try:
            _reorder(d, order)
        except BaseException as e:  # recorded; rollback continues
            fail(name, e)
    if not failed:
        return
    why = reason if cause is None else f"{reason}: {type(cause).__name__}: {cause}"
    err = RollbackError(
        f"{what}: rolling back ({why}) failed, so {failed} may still hold new or partly "
        f"written values or records: {'; '.join(notes)}",
        path=", ".join(failed),
        hint="the model is partly modified; restore it from a checkpoint (arah.load) or a "
        "commit before using it",
    )
    first_base = cause if cause is not None and not isinstance(cause, Exception) else None
    if first_base is None:
        first_base = next((e for e in part_errors if not isinstance(e, Exception)), None)
    if first_base is None:
        raise err from cause
    first_base.add_note(f"{type(err).__name__} (path {err.path!r}): {err}")
    if first_base is cause:
        err.__context__ = cause.__context__
        cause.__context__ = err  # raised while handling cause, so Python keeps this
        raise cause
    err.__cause__ = cause
    raise first_base from err


class _Atomic:
    """One atomic apply of a batch: see :func:`_atomic`."""

    def __init__(
        self, plans: Sequence[_Plan], deletes: Sequence[tuple[nn.Module, str]], name: str
    ) -> None:
        self.name = name
        self._plans = list(plans)
        self._deletes = list(deletes)
        self._snaps: list[_Snapshot] | None = None
        self._state: Literal["new", "applied", "rolled_back", "closed"] = "new"
        self.records: list[WeightRecord] = []
        """The new records, one per plan, in order (after entering)."""

    @property
    def state(self) -> str:
        """``new``, ``applied``, ``rolled_back`` or ``closed`` (exited after success)."""
        return self._state

    def __enter__(self) -> _Atomic:
        if self._state != "new":
            raise AuthoringError(f"{self.name}: an atomic apply can be entered only once")
        snaps = _snapshot(self._plans, self._deletes)  # may raise: nothing is mutated yet
        j = 0

        def start(step: int) -> None:  # mark before the step mutates anything
            nonlocal j
            while j < len(snaps) and snaps[j].step == step:
                snaps[j].started = True
                j += 1

        try:
            for i, p in enumerate(self._plans):
                start(i)
                self.records.append(_commit(p))
            for i, (owner, local) in enumerate(self._deletes, len(self._plans)):
                start(i)
                _delete_slot(owner, local)
        except BaseException as exc:
            self._state = "rolled_back"
            self.records = []
            _rollback(snaps, exc, reason="the apply failed", what=self.name)
            raise
        self._snaps = snaps
        self._state = "applied"
        return self

    def old_values(self) -> list[torch.Tensor | None]:
        """Per plan, in order: the CPU copy of the values it overwrote (the snapshot's own
        tensor, not a new copy; None for a meta tensor). Only while applied, inside the
        with block (a transaction computes its change statistics from them)."""
        if self._state != "applied" or self._snaps is None:
            raise AuthoringError(
                f"{self.name}: the old values exist only while the batch is applied (it is "
                f"{self._state})"
            )
        out: list[torch.Tensor | None] = [None] * len(self._plans)
        for s in self._snaps:
            if s.step < len(out) and s.old_values is not None and out[s.step] is None:
                out[s.step] = s.old_values
        return out

    def keep(self) -> None:
        """Make the applied batch final: drop the snapshots and close, so leaving the with
        block never rolls back, whatever it raises (the commit point of a transaction).
        Idempotent once kept; :class:`~arah.errors.AuthoringError` if the batch was not
        applied or was rolled back."""
        if self._state == "closed":
            return
        if self._state != "applied":
            raise AuthoringError(f"{self.name}: nothing to keep (the apply is {self._state})")
        self._state = "closed"
        self._snaps = None

    def rollback(self, reason: str) -> None:
        """Undo the whole applied batch (a failed check, a lost ref update).

        Raises :class:`~arah.errors.RollbackError` (or the interrupt that stopped it; see
        :func:`_rollback`) only if the restore fails. A second call is a no-op; after a
        successful exit the snapshots are gone and this raises
        :class:`~arah.errors.AuthoringError`.
        """
        if self._state == "rolled_back":
            return
        if self._state != "applied" or self._snaps is None:
            raise AuthoringError(
                f"{self.name}: nothing to roll back (the apply is {self._state}); roll back "
                "inside the with block"
            )
        snaps, self._snaps = self._snaps, None
        self._state = "rolled_back"
        self.records = []
        _rollback(snaps, None, reason=reason, what=self.name)

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        snaps, self._snaps = self._snaps, None  # dropped on exit, whatever happens
        if self._state != "applied" or snaps is None:
            return  # already rolled back, or a repeated exit
        if exc is None:
            self._state = "closed"
            return
        self._state = "rolled_back"
        self.records = []
        _rollback(snaps, exc, reason="the with body raised", what=self.name)
        # returning None re-raises exc


def _atomic(
    plans: Sequence[_Plan], deletes: Sequence[tuple[nn.Module, str]] = (), *, name: str
) -> _Atomic:
    """The atomic apply: ``with _atomic(plans, deletes, name=...) as tx:``.

    On enter, validates the batch and snapshots every slot it touches (:func:`_snapshot`),
    then commits each validated, materialized plan in order (:func:`_commit`) and removes
    each deleted ``(module, local name)`` slot with its record; ``tx.records`` holds the
    new records. A failure while applying, an exception in the body, or
    ``tx.rollback(reason)`` rolls every started step back, last first: values bit-exactly
    (in place, so dtype and device never change), the same record objects (drift baselines
    included), ``requires_grad``, and a deleted slot's object, dict position and
    non-persistent flag. Parameter objects are never replaced, so optimizers stay valid.
    Nothing global is touched. A failed apply or body exception is re-raised after the
    rollback; if the rollback itself fails see :func:`_rollback` (a ``RollbackError``
    naming every slot not restored, or the interrupt, never masked). ``name`` names the
    operation in errors. Snapshots are dropped on exit; exiting twice is harmless.

    Peak memory: on top of the plans' materialized values (which the caller holds), one
    CPU copy of every tensor a plan overwrites, held from enter until exit, so across the
    whole body (a transaction's checks included). Untouched tensors, tied alias slots and
    deleted slots are not copied. No model walk: the cost is linear in the batch.
    """
    return _Atomic(plans, deletes, name)


def _apply_batch(
    plans: Sequence[_Plan],
    deletes: Sequence[tuple[nn.Module, str]] = (),
    *,
    name: str = "batch write",
) -> list[WeightRecord]:
    """Apply a batch atomically and return its records (``with _atomic(...)`` and an empty
    body; same guarantees and peak memory, held until it returns)."""
    with _atomic(plans, deletes, name=name) as tx:
        return tx.records


def install_record(
    owner: nn.Module,
    local_name: str,
    recipe: Recipe,
    claims: Sequence[Claim],
    kind: Kind,
    basis: Basis = Basis.author_choice,
    citation: str | None = None,
    derivation: str | None = None,
    *,
    root: nn.Module,
    budget: EvalBudget | None = None,
) -> WeightRecord:
    """Write ``recipe`` into ``owner``'s existing ``local_name`` in place and record it.

    The tensor object, its device and its ``requires_grad`` are kept (values are copied
    under ``no_grad``), so optimizers and compiled graphs holding it stay valid. Its kind,
    shape and dtype must equal ``kind`` and ``recipe.spec``. Sets the drift baseline and
    returns the new record. Raises :class:`~arah.errors.AuthoringError` on a mismatch. Atomic:
    a failure while writing (or an interrupt) leaves the tensor and every record as they
    were (it holds a CPU copy of the tensor meanwhile).

    ``root`` (required) is the model that contains ``owner``. A tied tensor gets exactly one
    record: the records of every other slot under ``root`` holding the same object are
    dropped. ``owner`` must be ``root`` or one of its submodules, else
    :class:`~arah.errors.AuthoringError`. Each call walks ``root`` once (O(model)); to
    write many tensors use the batch form of :func:`author`. ``budget`` bounds materializing
    the recipe (None: the default :class:`~arah.recipe.EvalBudget`).
    """
    root = _unwrap(root)
    p = _plan(
        _slot_index(root),
        root,
        owner,
        local_name,
        recipe,
        claims,
        kind,
        basis,
        citation,
        derivation,
    )
    p.budget = _check_budget(budget)
    p.name = f"{type(owner).__name__}.{local_name}"
    p.values = recipe.materialize(budget=p.budget)  # before anything is written
    return _apply_batch([p], name="install_record")[0]


def _unwrap(model: nn.Module) -> nn.Module:
    """The module a ``torch.compile`` wrapper (``OptimizedModule``) holds, else ``model``.

    Names then stay those of the original module (no ``_orig_mod.`` prefix). Without
    ``torch._dynamo`` imported, nothing can be such a wrapper.
    """
    if not isinstance(model, nn.Module):
        raise AuthoringError(f"expected an nn.Module, got {type(model).__name__}")
    ev = sys.modules.get("torch._dynamo.eval_frame")
    while ev is not None and isinstance(model, ev.OptimizedModule):
        model = model._orig_mod
    return model


def _resolve(module: nn.Module, name: str) -> tuple[nn.Module, str]:
    if not isinstance(name, str) or not name:
        raise AuthoringError(f"name must be a non-empty string, got {name!r}")
    path, _, local = name.rpartition(".")
    if not path:
        return module, local
    owner: nn.Module = module
    for part in path.split("."):
        child = owner._modules.get(part)
        if child is None:
            raise AuthoringError(
                f"{type(module).__name__} has no submodule {path!r} (missing {part!r})"
            )
        owner = child
    return owner, local


def _plan_decl(
    index: _SlotIndex, module: nn.Module, name: str, decl: WeightDecl | BufferDecl
) -> _Plan:
    if not isinstance(decl, WeightDecl | BufferDecl):
        raise AuthoringError(
            f"author() takes a WeightDecl or BufferDecl (from weight() or buffer()) for "
            f"{name!r}, got {type(decl).__name__}"
        )
    owner, local = _resolve(module, name)
    slot = _slot(owner, local)
    if slot is None:
        raise AuthoringError(
            f"{type(owner).__name__} has no parameter or buffer {local!r}; assign a "
            "declaration to an arah.Module attribute to create one"
        )
    kind, t = slot
    want = "parameter" if isinstance(decl, WeightDecl) else "buffer"
    if kind != want:
        raise AuthoringError(
            f"{name!r} is a {kind}, so declare it with "
            f"{'weight' if kind == 'parameter' else 'buffer'}(), not {want}"
        )
    if isinstance(decl, BufferDecl):
        persistent = local not in owner._non_persistent_buffers_set
        if decl.persistent != persistent:
            raise AuthoringError(
                f"buffer {name!r} has persistent={persistent} but the declaration says "
                f"persistent={decl.persistent}"
            )
    recipe = decl.recipe
    if tuple(t.shape) != recipe.spec.shape:
        raise AuthoringError(
            f"{name!r} has shape {tuple(t.shape)} but the declaration writes shape "
            f"{recipe.spec.shape}"
        )
    if t.dtype != recipe.spec.dtype:
        if decl.dtype is not None:
            raise AuthoringError(
                f"{name!r} has dtype {t.dtype} but the declaration explicitly writes dtype "
                f"{recipe.spec.dtype}; drop dtype= to take the existing tensor's dtype"
            )
        recipe = replace(recipe, spec=TensorSpec(recipe.spec.shape, t.dtype))
    if isinstance(decl, WeightDecl) and decl.requires_grad and not t.dtype.is_floating_point:
        raise AuthoringError(f"{name!r} is {t.dtype}; pass requires_grad=False")
    p = _plan(
        index,
        module,
        owner,
        local,
        recipe,
        decl.claims,
        kind,
        decl.basis,
        decl.citation,
        decl.derivation,
    )
    if isinstance(decl, WeightDecl):
        p.requires_grad = decl.requires_grad
    p.budget = decl.budget
    return p


def author(
    module: nn.Module,
    name: str | Mapping[str, WeightDecl | BufferDecl],
    decl: WeightDecl | BufferDecl | None = None,
) -> None:
    """Bind declarations to existing parameters or buffers of ``module``.

    Two forms:

    * ``author(module, "lin.weight", weight(...))``: one tensor;
    * ``author(module, {"lin.weight": weight(...), "lin.bias": weight(...)})``: a batch.

    Names may be qualified; each record lives on the owning submodule. The shape must
    match. The dtype is the existing tensor's, unless a declaration was given an explicit,
    different dtype (or is a Recipe of another dtype), which raises. Values are overwritten
    in place under ``no_grad``; a :class:`WeightDecl` also sets ``requires_grad``. This is
    also the way to re-write an already authored name. A tied tensor ends with exactly one
    record (other aliases' records are dropped).

    Every call walks the model once to find ties, so authoring tensor by tensor costs
    O(model) per call. **Use the batch form to author a large model**: it walks once,
    validates and materializes every entry before writing anything, then writes them all
    (linear overall). It is atomic, also if a write fails mid-batch; it holds a CPU copy of
    every overwritten tensor until the batch completes. Any error, including a failed
    ``copy_`` or a ``KeyboardInterrupt`` during the writes, leaves the model as it was:
    values bit-exact, the same parameter objects (so optimizers stay valid), records and
    ``requires_grad``; if that restore itself fails, :class:`~arah.errors.RollbackError`
    names what could not be restored. Atomicity holds all the batch's new values and the
    CPU copies in memory at once; split a batch to bound that. Two entries of one batch
    that reach the same tensor (one name twice, or two tied names) raise.
    """
    module = _unwrap(module)
    if isinstance(name, Mapping):
        if decl is not None:
            raise AuthoringError(
                "the batch form author(module, {name: decl}) takes no third argument"
            )
        entries = list(name.items())
    elif isinstance(name, str):
        if decl is None:
            raise AuthoringError(f"author(module, {name!r}, decl) needs a declaration")
        entries = [(name, decl)]
    else:
        raise AuthoringError(
            f"author() takes a name and a declaration, or a mapping of names to declarations; "
            f"got {type(name).__name__}"
        )
    index = _slot_index(module)
    plans: list[_Plan] = []
    names: list[str] = []
    seen: dict[int, str] = {}
    for n, d in entries:
        if not isinstance(n, str):
            raise AuthoringError(f"author() names must be strings, got {n!r}")
        p = _plan_decl(index, module, n, d)
        other = seen.get(id(p.t))
        if other is not None:
            raise AuthoringError(
                f"{n!r} and {other!r} reach the same tensor (the same name or a tie); author it "
                "once"
            )
        seen[id(p.t)] = n
        p.name = n
        plans.append(p)
        names.append(n)
    for n, p in zip(names, plans, strict=True):  # every budget before any evaluation
        p.recipe.check_budget(p.budget, what=f"records[{n!r}].recipe")
    user = any("user_code" in p.recipe.flags for p in plans)
    with exact_fp(user_code=user):  # one FTZ probe on entry and one on exit for the batch
        for p in plans:  # may raise (a value the dtype cannot hold): still nothing written
            p.values = p.recipe.materialize(budget=p.budget)
    _apply_batch(plans, name="author")


# --------------------------------------------------------------------------- Module


class Module(nn.Module):
    """An ``nn.Module`` whose weights are written by recipes.

    Assigning a :func:`weight` or :func:`buffer` declaration to an attribute materializes it
    (on the CPU) and registers an ``nn.Parameter`` or buffer with its :class:`WeightRecord`.
    Re-declaring a name replaces the record; ``del`` removes it. Assigning anything else to
    an authored name raises :class:`~arah.errors.AuthoringError`: re-write it with
    :func:`author` or delete it first.

    ``load_state_dict(..., assign=True)`` replaces tensors through ``setattr`` and is
    therefore refused on authored names (torch reports it as a ``RuntimeError`` carrying
    this message). Use the default ``load_state_dict`` (an in-place copy, which
    :func:`arah.drift.drift` then checks) or arah's checkpoint loader, which re-installs
    records.

    "Zero training" is measured, not asserted, for the state arah can see:
    ``audit(model).ok`` (every parameter and buffer is authored and no other tensor state
    sits on the modules) and ``drift(model) == []`` (every value is still what its recipe
    wrote). arah cannot see numbers written into ``forward`` code, tensors nested deeper
    than one container level, or state kept outside the modules, so this is evidence of
    zero training, not a proof.
    """

    _arah_records: dict[str, WeightRecord]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, _RECORDS, {})

    def edit(self, why: str, **kw: Any) -> Transaction:
        """Open a transaction on this tracked model: ``with model.edit("why") as tx:``.

        Exactly :func:`arah.edit.transaction.edit` with this model (see it for the keyword
        arguments, the staging methods and the checks a commit passes)."""
        from arah.edit.transaction import edit

        return edit(self, why, **kw)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, WeightDecl | BufferDecl):
            self._arah_declare(name, value)
            return
        recs = self.__dict__.get(_RECORDS)
        if recs is not None and name in recs:
            raise AuthoringError(
                f"{name!r} is authored by a recipe; assigning {type(value).__name__} would drop "
                f"its record. Re-write it with arah.author(module, {name!r}, weight(...)), "
                f"re-declare it, or `del` it first",
                code="authoring.overwrite",
                path=name,
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        recs = self.__dict__.get(_RECORDS)
        if recs is not None:
            recs.pop(name, None)

    def register_parameter(self, name: str, param: nn.Parameter | None) -> None:
        """As ``nn.Module.register_parameter``, but refuses to overwrite an authored name."""
        self._arah_refuse_overwrite(name)
        super().register_parameter(name, param)

    def register_buffer(
        self, name: str, tensor: torch.Tensor | None, persistent: bool = True
    ) -> None:
        """As ``nn.Module.register_buffer``, but refuses to overwrite an authored name."""
        self._arah_refuse_overwrite(name)
        super().register_buffer(name, tensor, persistent)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        """As ``nn.Module._apply``, cooperating with PyTorch's
        ``torch.__future__.set_swap_module_params_on_conversion(True)`` mode.

        ``torch.utils.swap_tensors`` refuses parameters that carry live weak references and
        swaps in a fresh C++ TensorImpl whose AutogradMeta has no registered hook dicts.
        When swap mode is active, release drift-baseline weak references across the
        converted subtree (forcing a digest check and fresh baseline on the next
        :func:`arah.drift`), detach any live tracker covering this subtree (including on an
        ancestor or descendant module), preserve any user-registered parameter hook dicts
        across the swap so both user and arah hooks fire on the swapped TensorImpl, and
        re-sync the trackers afterwards.
        """
        if not torch.__future__.get_swap_module_params_on_conversion():
            return cast(Self, super()._apply(fn, recurse=recurse))  # type: ignore[no-untyped-call]
        active_mods: set[int] | None = getattr(_SWAP_TLS, "active_modules", None)
        if active_mods is None:
            active_mods = set()
            _SWAP_TLS.active_modules = active_mods
        if id(self) in active_mods:
            return cast(Self, super()._apply(fn, recurse=recurse))  # type: ignore[no-untyped-call]
        mods: list[nn.Module] = list(self.modules()) if recurse else [self]
        mod_ids = {id(m) for m in mods}
        added = mod_ids - active_mods
        active_mods.update(added)
        active_trackers: list[tuple[Any, nn.Module]] = []
        saved_hooks: list[tuple[torch.Tensor, Any, Any]] = []
        try:
            for mod in mods:
                recs = mod.__dict__.get(_RECORDS)
                if recs:
                    for rec in recs.values():
                        base = rec._baseline
                        if base is not None and base.ref is not None:
                            object.__setattr__(base, "ref", None)
            params: list[torch.Tensor] = []
            seen_pids: set[int] = set()
            for mod in mods:
                for param in mod._parameters.values():
                    if param is not None and id(param) not in seen_pids:
                        seen_pids.add(id(param))
                        params.append(param)
            tracking_mod = sys.modules.get("arah.edit.tracking")
            if tracking_mod is not None:
                for t in list(tracking_mod._LIVE):
                    root = t._covers(mod_ids, seen_pids)
                    if root is not None:
                        active_trackers.append((t, root))
            for t, _ in active_trackers:
                t._detach_for_swap()
            for tensor in params:
                bw = getattr(tensor, "_backward_hooks", None)
                pa = getattr(tensor, "_post_accumulate_grad_hooks", None)
                saved_bw = bw if bw else None
                saved_pa = pa if pa else None
                if bw is not None:
                    tensor._backward_hooks = None
                if pa is not None:
                    tensor._post_accumulate_grad_hooks = None  # type: ignore[assignment]
                if saved_bw is not None or saved_pa is not None:
                    saved_hooks.append((tensor, saved_bw, saved_pa))
            return cast(Self, super()._apply(fn, recurse=recurse))  # type: ignore[no-untyped-call]
        finally:
            for tensor, saved_bw, saved_pa in saved_hooks:
                if saved_bw is not None:
                    tensor._backward_hooks = saved_bw
                    if tensor.grad_fn is not None:
                        tensor.grad_fn._register_hook_dict(tensor)
                if saved_pa is not None:
                    tensor._post_accumulate_grad_hooks = saved_pa
            for t, root in active_trackers:
                t.sync_hooks(root)
            active_mods.difference_update(added)

    def _arah_refuse_overwrite(self, name: str) -> None:
        recs = self.__dict__.get(_RECORDS)
        if recs is not None and name in recs:
            raise AuthoringError(
                f"{name!r} is authored by a recipe; re-write it with arah.author() or `del` it "
                "first"
            )

    def _arah_declare(self, name: str, decl: WeightDecl | BufferDecl) -> None:
        recs = self.__dict__.get(_RECORDS)
        if recs is None:
            raise AuthoringError(
                f"cannot declare {name!r} before Module.__init__ ran; call super().__init__() first"
            )
        decl.recipe.check_budget(decl.budget, what=f"records[{name!r}].recipe")
        values = decl.recipe.materialize(budget=decl.budget)
        value_digest = digest(values)
        # Free the name the way nn.Module does for a new parameter (drop any old parameter,
        # buffer, submodule or plain attribute), then register.
        recs.pop(name, None)
        for store in (self._parameters, self._buffers, self._modules):
            store.pop(name, None)
        self._non_persistent_buffers_set.discard(name)
        self.__dict__.pop(name, None)
        tensor: torch.Tensor
        if isinstance(decl, WeightDecl):
            kind: Kind = "parameter"
            tensor = nn.Parameter(values, requires_grad=decl.requires_grad)
            super().register_parameter(name, tensor)
        else:
            kind = "buffer"
            tensor = values
            super().register_buffer(name, tensor, persistent=decl.persistent)
        recs[name] = _make_record(
            decl.recipe,
            decl.claims,
            kind,
            decl.basis,
            decl.citation,
            decl.derivation,
            tensor,
            value_digest,
        )


# --------------------------------------------------------------------------- reading back


@dataclass(frozen=True)
class _Entry:
    """One registered tensor slot of a model (qualified name, owner, local name)."""

    name: str
    owner: nn.Module
    local: str
    kind: Kind
    tensor: torch.Tensor


def _slots(model: nn.Module) -> Iterator[_Entry]:
    """Every parameter then every buffer slot, duplicates included, in torch's order."""
    model = _unwrap(model)
    for prefix, owner in model.named_modules(remove_duplicate=False):
        for local, p in owner._parameters.items():
            if p is not None:
                yield _Entry(_qual(prefix, local), owner, local, "parameter", p)
    for prefix, owner in model.named_modules(remove_duplicate=False):
        for local, b in owner._buffers.items():
            if b is not None:
                yield _Entry(_qual(prefix, local), owner, local, "buffer", b)


def _qual(prefix: str, local: str) -> str:
    return f"{prefix}.{local}" if prefix else local


@dataclass
class _Group:
    names: list[str]
    first: _Entry
    record: WeightRecord | None


def _groups(model: nn.Module) -> list[_Group]:
    """Registered tensors grouped by identity (ties), in first-seen order."""
    by_id: dict[int, _Group] = {}
    order: list[_Group] = []
    for e in _slots(model):
        g = by_id.get(id(e.tensor))
        if g is None:
            g = _Group([], e, None)
            by_id[id(e.tensor)] = g
            order.append(g)
        if e.name not in g.names:
            g.names.append(e.name)
        rec = e.owner.__dict__.get(_RECORDS, {}).get(e.local)
        if g.record is None and rec is not None and rec.kind == e.kind:
            g.record = rec
    return order


def records(model: nn.Module) -> dict[str, WeightRecord]:
    """Every authored tensor's record keyed by qualified name.

    Parameters come first, then buffers, in ``named_parameters(remove_duplicate=False)`` /
    ``named_buffers`` order. A tied tensor (one object under several names) is listed once,
    under its first name; :func:`aliases` gives the others.
    """
    return {g.names[0]: g.record for g in _groups(model) if g.record is not None}


def aliases(model: nn.Module) -> dict[str, tuple[str, ...]]:
    """For every tied tensor, its first name mapped to the other names it is registered under."""
    return {g.names[0]: tuple(g.names[1:]) for g in _groups(model) if len(g.names) > 1}


@dataclass(frozen=True)
class AuditReport:
    """What :func:`audit` found. Name lists are qualified names in model order.

    * ``unauthored``: parameters and persistent buffers with no record;
    * ``unchecked_state``: unauthored non-persistent buffers, plain tensor attributes, and
      tensors directly inside a list, tuple or dict attribute (one level deep, named
      ``attr[0]`` / ``attr['key']``; deeper nesting is not walked). They can change
      ``forward`` yet escape checkpoints;
    * ``unspecified_author``: records whose base or any overlay has the default author;
    * ``free_constants``: every authored float of each record (base then overlays);
    * ``not_portable``: records whose recipe has flags (``transcendental``, ``user_code``),
      so a rebuild is not guaranteed bit-identical everywhere;
    * ``non_finite``: floating tensors whose live values hold an inf or NaN (meta tensors,
      which have no values, are skipped);
    * ``origins``: ``authored``, ``computed`` (user code) or ``imported`` per record (see
      :func:`origin_of`);
    * ``basis_counts`` and ``author_choice``: records per :class:`Basis`, and the names of
      the ``author_choice`` ones;
    * ``overlay_basis_counts``: overlays per :class:`Basis`, over every record (each
      overlay has its own provenance; an overlay without one is ``author_choice``);
    * ``claim_status_counts``: claims per :class:`~arah.claims.Status`, over every record
      and overlay;
    * ``dead_overlays``: overlay indices fully shadowed by later overlays, per record;
    * ``dead_overlays_unknown``: records whose overlays are too complex to analyse exactly
      (:meth:`~arah.recipe.Recipe.shadowed_fully` refused); their dead overlays are unknown.

    ``ok`` is True iff nothing is unauthored and there is no unchecked state: state that
    affects ``forward`` without a record must not pass. :func:`arah.save` refuses unchecked
    state unless each name is listed in ``allow_unchecked=`` (recorded in the manifest).
    """

    unauthored: list[str]
    unchecked_state: list[str]
    unspecified_author: list[str]
    free_constants: dict[str, tuple[float, ...]]
    not_portable: list[str]
    non_finite: list[str]
    origins: dict[str, Origin]
    basis_counts: dict[str, int]
    author_choice: list[str]
    dead_overlays: dict[str, list[int]]
    dead_overlays_unknown: list[str]
    overlay_basis_counts: dict[str, int] = field(default_factory=dict)
    claim_status_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True iff every parameter and buffer is authored and nothing is unchecked."""
        return not self.unauthored and not self.unchecked_state

    def summary(self) -> str:
        """A short, stable, line-oriented text summary (for people and LLM authors).

        Every line is always present; ``-`` means none. Its size is bounded whatever the
        model: each line shows at most :data:`SUMMARY_MAX_NAMES` names (or records), each
        record at most :data:`SUMMARY_MAX_VALUES` constants or overlay indices, and the
        rest as ``...(+N)``.
        """
        n_auth = len(self.origins)
        imported = [k for k, v in self.origins.items() if v == "imported"]
        computed = [k for k, v in self.origins.items() if v == "computed"]
        consts = _cap(
            [
                f"{k}({len(v)})=[{_cap([repr(x) for x in v], SUMMARY_MAX_VALUES)}]"
                for k, v in self.free_constants.items()
            ],
            SUMMARY_MAX_NAMES,
            "; ",
        )
        dead = _cap(
            [
                f"{k}[{_cap([str(i) for i in v], SUMMARY_MAX_VALUES)}]"
                for k, v in self.dead_overlays.items()
            ],
            SUMMARY_MAX_NAMES,
            "; ",
        )
        basis = " ".join(f"{b.value}={self.basis_counts.get(b.value, 0)}" for b in Basis)
        overlay_basis = " ".join(
            f"{b.value}={self.overlay_basis_counts.get(b.value, 0)}" for b in Basis
        )
        claims = " ".join(f"{s.value}={self.claim_status_counts.get(s.value, 0)}" for s in Status)
        lines = [
            f"arah audit: {'ok' if self.ok else 'NOT OK'}",
            f"tensors: {n_auth} recorded, {len(self.unauthored)} unauthored",
            f"unauthored: {_names(self.unauthored)}",
            f"unchecked_state: {_names(self.unchecked_state)}",
            f"unspecified_author: {_names(self.unspecified_author)}",
            f"basis: {basis}",
            f"overlay_basis: {overlay_basis}",
            f"claims: {claims}",
            f"author_choice: {_names(self.author_choice)}",
            f"origins: authored={n_auth - len(imported) - len(computed)} "
            f"computed={len(computed)} imported={len(imported)}",
            f"computed: {_names(computed)}",
            f"imported: {_names(imported)}",
            f"not_portable: {_names(self.not_portable)}",
            f"non_finite: {_names(self.non_finite)}",
            f"free_constants: {consts or '-'}",
            f"dead_overlays: {dead or '-'}",
            f"dead_overlays_unknown: {_names(self.dead_overlays_unknown)}",
        ]
        return "\n".join(lines)


SUMMARY_MAX_NAMES = 10
"""Most names (or records) :meth:`AuditReport.summary` prints per line."""

SUMMARY_MAX_VALUES = 8
"""Most constants or overlay indices :meth:`AuditReport.summary` prints per record."""


def _cap(items: Sequence[str], n: int, sep: str = ", ") -> str:
    shown = list(items[:n])
    if len(items) > n:
        shown.append(f"...(+{len(items) - n})")
    return sep.join(shown)


def _names(items: Sequence[str]) -> str:
    return _cap(items, SUMMARY_MAX_NAMES) if items else "-"


def _overlay_authors(recipe: Recipe) -> Iterator[str]:
    yield recipe.author
    for o in recipe.overlays:
        yield o.author


def _has_non_finite(t: torch.Tensor) -> bool:
    """True if a floating or complex tensor holds an inf or NaN; checked in chunks."""
    if not (t.is_floating_point() or t.is_complex()) or t.device.type == "meta":
        return False
    return any(not bool(torch.isfinite(piece).all()) for piece in tensor_id.chunks(t))


_MODULE_INTERNALS = frozenset({"_parameters", "_buffers", "_modules", _RECORDS})


def _loose_tensor_items(prefix: str, mod: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """``(name, tensor)`` for the plain tensor attributes of ``mod``, and the tensors one
    level inside list/tuple/dict ones (audit's ``unchecked_state`` discovery)."""
    for k, v in vars(mod).items():
        if k in _MODULE_INTERNALS:
            continue
        name = _qual(prefix, k)
        if isinstance(v, torch.Tensor):
            yield name, v
        elif isinstance(v, list | tuple):
            for i, item in enumerate(v):
                if isinstance(item, torch.Tensor):
                    yield f"{name}[{i}]", item
        elif isinstance(v, dict):
            for key, item in v.items():
                if isinstance(item, torch.Tensor):
                    yield f"{name}[{key!r}]", item


def _loose_tensors(prefix: str, mod: nn.Module) -> Iterator[str]:
    """Plain tensor attributes of ``mod``, and tensors one level inside list/tuple/dict ones."""
    for name, _t in _loose_tensor_items(prefix, mod):
        yield name


def audit(model: nn.Module) -> AuditReport:
    """Report how ``model``'s tensors are bound to recipes (see :class:`AuditReport`)."""
    model = _unwrap(model)
    unauthored: list[str] = []
    unchecked: list[str] = []
    unspecified: list[str] = []
    free: dict[str, tuple[float, ...]] = {}
    not_portable: list[str] = []
    non_finite: list[str] = []
    origins: dict[str, Origin] = {}
    basis_counts = {b.value: 0 for b in Basis}
    choice: list[str] = []
    overlay_basis = {b.value: 0 for b in Basis}
    claim_status = {s.value: 0 for s in Status}
    dead: dict[str, list[int]] = {}
    dead_unknown: list[str] = []
    for g in _groups(model):
        name, e, rec = g.names[0], g.first, g.record
        if _has_non_finite(e.tensor):
            non_finite.append(name)
        if rec is None:
            persistent = e.kind == "parameter" or e.local not in e.owner._non_persistent_buffers_set
            (unauthored if persistent else unchecked).append(name)
            continue
        r = rec.recipe
        if UNSPECIFIED_AUTHOR in _overlay_authors(r):
            unspecified.append(name)
        consts = r.free_constants()
        if consts:
            free[name] = consts
        if r.flags:
            not_portable.append(name)
        origins[name] = rec.origin
        basis_counts[rec.basis.value] += 1
        for c in rec.claims:
            claim_status[c.status.value] += 1
        for o in r.overlays:
            overlay_basis[o.basis.value] += 1
            for c in o.claims:
                claim_status[c.status.value] += 1
        if rec.basis is Basis.author_choice:
            choice.append(name)
        try:
            shadowed = r.shadowed_fully()
        except RecipeError:  # the grid is beyond SHADOW_MAX_CELLS: unknown, and reported
            dead_unknown.append(name)
            continue
        if shadowed:
            dead[name] = shadowed
    for prefix, mod in model.named_modules():
        unchecked.extend(_loose_tensors(prefix, mod))
    return AuditReport(
        unauthored=unauthored,
        unchecked_state=unchecked,
        unspecified_author=unspecified,
        free_constants=free,
        not_portable=not_portable,
        non_finite=non_finite,
        origins=origins,
        basis_counts=basis_counts,
        author_choice=choice,
        dead_overlays=dead,
        dead_overlays_unknown=dead_unknown,
        overlay_basis_counts=overlay_basis,
        claim_status_counts=claim_status,
    )
