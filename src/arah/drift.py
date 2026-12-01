"""Drift detection and recipe-level dtype casting.

A tensor has *drifted* when its live value no longer is what its recipe wrote: an
optimizer step, a ``.data`` write, ``load_state_dict``, ``module.half()``, a replaced
parameter object, or a removed tensor. Drift is how "zero training" is measured rather than
asserted.

:func:`drift` has a fast path and an authoritative one:

* fast (``full=False``): an unchanged ``_version`` and ``data_ptr`` means clean. This
  catches in-place updates through autograd-visible ops (optimizer steps, ``copy_``), but
  not writes through ``.data``, which has its own version counter;
* full (``full=True``, the default): the content digest is always compared.

Whenever the digest is computed and matches, the baseline (version, ``data_ptr``, device)
is refreshed, so moving a module between devices or a same-value rewrite is not drift. A
dtype that differs from the recipe's is always drift.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import nn

from arah._fpenv import exact_fp
from arah.errors import AuthoringError, DriftError
from arah.module import (
    _RECORDS,
    WeightRecord,
    _groups,
    _qual,
    _slot,
    _unwrap,
)
from arah.recipe import EvalBudget, Recipe
from arah.tensor_id import TensorSpec, digest

__all__ = ["DriftEntry", "DriftReason", "cast", "drift", "drift_report"]


def _record_sites(model: nn.Module) -> Iterator[tuple[str, nn.Module, str, WeightRecord]]:
    """Every record of every (deduplicated) submodule: (name, owner, local, rec).

    ``name`` follows :func:`arah.module.records`: a tied tensor is named by its first name
    in ``named_parameters(remove_duplicate=False)`` / ``named_buffers`` order, whichever
    alias holds the record; a record whose tensor is gone keeps its own qualified name.
    """
    model = _unwrap(model)
    first = {id(g.first.tensor): g.names[0] for g in _groups(model)}
    for prefix, owner in model.named_modules():
        recs: dict[str, WeightRecord] = owner.__dict__.get(_RECORDS, {})
        for local, rec in list(recs.items()):
            t = _live(owner, local, rec)
            name = _qual(prefix, local) if t is None else first.get(id(t), _qual(prefix, local))
            yield name, owner, local, rec


def _live(owner: nn.Module, local: str, rec: WeightRecord) -> torch.Tensor | None:
    slot = _slot(owner, local)
    if slot is None or slot[0] != rec.kind:
        return None
    return slot[1]


DriftReason = Literal["value", "dtype", "missing"]


@dataclass(frozen=True)
class DriftEntry:
    """One drifted record: its qualified ``name`` and the ``reason``.

    * ``missing``: the tensor is gone (deleted, set to None, or re-registered as the other
      kind);
    * ``dtype``: its dtype differs from the recipe's (``module.half()``, ``.to(dtype)``);
    * ``value``: its content digest differs from what the recipe wrote.
    """

    name: str
    reason: DriftReason


def drift_report(model: nn.Module, *, full: bool = True) -> list[DriftEntry]:
    """Every recorded tensor whose value is not what its recipe wrote, with the reason.

    Records are checked per owning module in ``named_modules()`` order; tied tensors are
    named as :func:`arah.module.records` names them, once. A missing tensor or a changed
    kind (``missing``) or dtype (``dtype``) is always drift. Otherwise the fast path
    (``full=False``) trusts the baseline only for the very tensor object it was taken from
    (held weakly, and dropped by ``copy.deepcopy`` and pickling) with unchanged
    ``_version`` and ``data_ptr``, so a new object at a reused address is still checked.
    Any other case, and every case with ``full=True``, compares the content digest
    (``value``), refreshing the baseline when it matches.
    """
    return _drift_report(model, full=full, digests=None)


def _drift_report(
    model: nn.Module, *, full: bool, digests: Mapping[int, str] | None
) -> list[DriftEntry]:
    """:func:`drift_report`, reusing ``digests`` (``id(tensor) -> digest``) computed by the
    caller for these very tensor objects, still alive and unchanged since, instead of
    hashing them again (:func:`arah.training_free.certify_training_free`'s single pass)."""
    out: list[DriftEntry] = []
    seen: set[str] = set()

    def add(name: str, reason: DriftReason) -> None:
        if name not in seen:
            seen.add(name)
            out.append(DriftEntry(name, reason))

    for name, owner, local, rec in _record_sites(model):
        t = _live(owner, local, rec)
        if t is None:
            add(name, "missing")
            continue
        if t.dtype != rec.recipe.spec.dtype:
            add(name, "dtype")
            continue
        base = rec._baseline
        if (
            not full
            and base is not None
            and base.ref is not None
            and base.ref() is t
            and t._version == base.version
            and t.data_ptr() == base.data_ptr
            and t.device == base.device
            and t.shape == base.shape
            and t.stride() == base.stride
        ):
            continue
        known = None if digests is None else digests.get(id(t))
        d = known if known is not None else digest(t)
        if d != rec.value_digest:
            add(name, "value")
            continue
        owner.__dict__[_RECORDS][local] = rec.rebaselined(t, d)
    return out


def drift(model: nn.Module, *, full: bool = True) -> list[str]:
    """Qualified names of every recorded tensor whose value is not what its recipe wrote
    (the names of :func:`drift_report`, in its order)."""
    return [e.name for e in drift_report(model, full=full)]


def cast(model: nn.Module, dtype: torch.dtype, *, budget: EvalBudget | None = None) -> None:
    """Re-write every floating record at ``dtype``, from its recipe, keeping devices.

    Each floating record's recipe gets ``spec=TensorSpec(shape, dtype)`` and is
    re-materialized with a single correct rounding from float64 (never by casting the live
    value), then installed on the tensor's device: a parameter keeps its object (its
    ``.data`` is replaced, like ``module.half()``), a buffer is replaced in every slot that
    held it. Integer and bool records are untouched. A tensor that changed only by a
    plain dtype conversion (``module.half()``, ``.to(dtype)``: its value equals the
    recipe's value converted the same way on its device) is restored. Any other change,
    at the recipe's dtype or after a conversion, raises :class:`~arah.errors.DriftError`
    and nothing is changed: cast never discards a change silently. All values are
    computed before any tensor is touched, so a refused cast changes nothing.

    The new values are materialized with :func:`arah.recipe._cast.cast_exact` rules, so a
    recipe value that does not fit ``dtype`` raises :class:`~arah.errors.RecipeError`. That
    includes the case of a model already passed through ``module.half()`` whose values
    overflowed to inf there: the conversion check accepts it (it is exactly what ``half()``
    produces), and cast then refuses to store an overflow; re-author those weights or
    choose a wider dtype. ``budget`` bounds every re-materialization (None: the default
    :class:`~arah.recipe.EvalBudget`).
    """
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise AuthoringError(f"cast needs a floating torch.dtype, got {dtype!r}")
    TensorSpec((), dtype)  # unsupported dtypes raise RecipeError
    model = _unwrap(model)
    sites = list(_record_sites(model))
    drifted: list[str] = []
    for name, owner, local, rec in sites:
        t = _live(owner, local, rec)
        if t is None:
            ok = False
        elif t.dtype == rec.recipe.spec.dtype:
            ok = digest(t) == rec.value_digest
        else:  # reproduce the plain conversion (module.half(), .to(dtype)) on its device
            rec.recipe.check_budget(budget, what=f"records[{name!r}].recipe")
            converted = rec.recipe.materialize(budget=budget).to(device=t.device, dtype=t.dtype)
            ok = digest(t) == digest(converted)
        if not ok and name not in drifted:
            drifted.append(name)
    if drifted:
        raise DriftError(
            f"cannot cast: {drifted} drifted from their recipes; cast would discard those changes",
            code="drift",
            path=drifted[0],
            hint="re-author them (arah.author) or inspect them with arah.drift_report first",
        )
    plan: list[tuple[nn.Module, str, WeightRecord, Recipe, torch.Tensor, torch.Tensor]] = []
    targets = [
        (
            name,
            owner,
            local,
            rec,
            replace(rec.recipe, spec=TensorSpec(rec.recipe.spec.shape, dtype)),
        )
        for name, owner, local, rec in sites
        if rec.recipe.spec.dtype.is_floating_point
    ]
    for name, _, _, _, recipe in targets:  # every budget before any evaluation
        recipe.check_budget(budget, what=f"records[{name!r}].recipe")
    user = any("user_code" in recipe.flags for *_, recipe in targets)
    with exact_fp(user_code=user):  # one FTZ probe on entry and one on exit for the cast
        for _, owner, local, rec, recipe in targets:
            t = _live(owner, local, rec)
            if t is None:  # unreachable: a missing tensor raised DriftError above
                raise DriftError(f"{local!r} disappeared during cast")
            plan.append((owner, local, rec, recipe, t, recipe.materialize(budget=budget)))
    replaced: dict[int, torch.Tensor] = {}
    for owner, local, rec, recipe, t, values in plan:
        if id(t) in replaced:
            new = replaced[id(t)]
        else:
            new = values.to(t.device)
            if isinstance(t, nn.Parameter):
                with torch.no_grad():
                    t.data = new
                new = t
            else:
                _replace_buffer(model, t, new)
            replaced[id(t)] = new
        records: dict[str, WeightRecord] = owner.__dict__[_RECORDS]
        records[local] = replace(rec, recipe=recipe).rebaselined(new, digest(values))


def _replace_buffer(model: nn.Module, old: torch.Tensor, new: torch.Tensor) -> None:
    """Put ``new`` in every buffer slot of ``model`` that holds ``old`` (keeps ties)."""
    for mod in model.modules():
        for k, b in mod._buffers.items():
            if b is old:
                mod._buffers[k] = new
