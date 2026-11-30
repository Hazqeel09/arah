"""A cheap fingerprint of a tracked model, so a small commit costs little on a large model.

After every commit the tracker keeps a :class:`ModelIndex`: per module (in
``named_modules(remove_duplicate=False)`` order) its parameter and buffer names, the tensor
objects themselves, their ``_version`` counters, ``data_ptr``, ``requires_grad``, ``dtype``,
``shape``, ``device`` and ``stride``, the non-persistent buffer names, the record objects and
the names of loose tensor attributes. Checking a model against it (:meth:`ModelIndex.matches`)
is one pass of identity and tuple comparisons, with no hashing and no per-slot Python objects:
about 40 ms for 90,000 tensors.

When the model matches, nothing changed since the commit that the index describes, as far
as torch's version counters and tensor metadata can tell (see "What a match proves" below),
so a transaction may skip re-checking untouched tensors: their records are the very committed
objects, their values were not written in place, and the audit verdict of the last commit
still holds.

**What a match proves.** The same modules under the same names hold the same tensor
objects (identity, held strongly here so an id cannot be reused) and the same record
objects (held strongly by the tracker), every tensor's ``_version``, ``data_ptr``,
``requires_grad``, ``dtype``, ``shape``, ``device`` and ``stride`` are unchanged, so no
in-place torch write, ``copy_``, optimizer step, ``.data`` swap (including same-pointer
view/reshape/transpose swaps), dtype or device conversion (including on 0-element tensors)
happened, and no loose tensor attribute was added or removed. It does not see value writes
torch does not count: in-place writes through ``tensor.data`` (a ``.data`` view has its own
version counter), through a numpy array sharing the memory, or through raw pointers. Those
are what ``drift_check="full"`` (a digest of every tensor) exists for; the fast path is the
documented contract of ``drift_check="fast"``.

The index holds the tensor objects strongly (never the modules: a module is held only by a
weak reference, and the slot table stores integer indices into :attr:`ModelIndex.modules`, so
the tracker still holds the model only weakly). A tensor that left the model therefore stays
alive until the next commit replaces the index.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from operator import attrgetter, is_
from typing import cast

import torch
from torch import nn

from arah.module import _RECORDS, WeightRecord, _loose_tensors, _qual, _SlotIndex

__all__ = ["ModelIndex"]


@dataclass(frozen=True)
class _ModuleFP:
    """One module's fingerprint (see the module docstring)."""

    ref: weakref.ref[nn.Module]
    prefix: str
    params: tuple[str, ...]
    ptensors: tuple[torch.Tensor, ...]
    pversions: tuple[int, ...]
    pptrs: tuple[int, ...]
    pgrad: tuple[bool, ...]
    pdtypes: tuple[torch.dtype, ...]
    pshapes: tuple[torch.Size, ...]
    pdevices: tuple[torch.device, ...]
    pstrides: tuple[tuple[int, ...], ...]
    buffers: tuple[str, ...]
    btensors: tuple[torch.Tensor, ...]
    bversions: tuple[int, ...]
    bptrs: tuple[int, ...]
    bgrad: tuple[bool, ...]
    bdtypes: tuple[torch.dtype, ...]
    bshapes: tuple[torch.Size, ...]
    bdevices: tuple[torch.device, ...]
    bstrides: tuple[tuple[int, ...], ...]
    nonpersistent: frozenset[str]
    rec_names: tuple[str, ...]
    recs: tuple[WeightRecord, ...]
    loose: tuple[str, ...]


def _same(a: tuple[object, ...], b: tuple[object, ...]) -> bool:
    """Element-wise identity (never ``==``, which a tensor would broadcast)."""
    return len(a) == len(b) and all(map(is_, a, b))


_is_none = partial(is_, None)
_version = attrgetter("_version")
_requires_grad = attrgetter("requires_grad")
_dtype = attrgetter("dtype")
_shape = attrgetter("shape")
_device = attrgetter("device")
_data_ptr = torch.Tensor.data_ptr
_stride = torch.Tensor.stride


def _tensors(
    d: Mapping[str, torch.Tensor | None],
) -> tuple[tuple[str, ...], tuple[torch.Tensor, ...]]:
    """The names and tensors of a ``_parameters`` / ``_buffers`` dict, ``None`` slots left
    out (C-level loops: this runs once per module per check)."""
    vals = tuple(d.values())
    if any(map(_is_none, vals)):
        return tuple(k for k, v in d.items() if v is not None), tuple(
            v for v in vals if v is not None
        )
    return tuple(d), vals  # type: ignore[return-value]


def _fp(mod: nn.Module, prefix: str) -> _ModuleFP:
    pnames, ps = _tensors(mod._parameters)
    bnames, bs = _tensors(mod._buffers)
    recs: dict[str, WeightRecord] = mod.__dict__.get(_RECORDS) or {}
    return _ModuleFP(
        weakref.ref(mod),
        prefix,
        pnames,
        ps,
        tuple(map(_version, ps)) if ps else (),
        tuple(map(_data_ptr, ps)) if ps else (),
        tuple(map(_requires_grad, ps)) if ps else (),
        tuple(map(_dtype, ps)) if ps else (),
        tuple(map(_shape, ps)) if ps else (),
        tuple(map(_device, ps)) if ps else (),
        cast(tuple[tuple[int, ...], ...], tuple(map(_stride, ps))) if ps else (),
        bnames,
        bs,
        tuple(map(_version, bs)) if bs else (),
        tuple(map(_data_ptr, bs)) if bs else (),
        tuple(map(_requires_grad, bs)) if bs else (),
        tuple(map(_dtype, bs)) if bs else (),
        tuple(map(_shape, bs)) if bs else (),
        tuple(map(_device, bs)) if bs else (),
        cast(tuple[tuple[int, ...], ...], tuple(map(_stride, bs))) if bs else (),
        frozenset(mod._non_persistent_buffers_set),
        tuple(recs),
        tuple(recs.values()),
        tuple(_loose_tensors(prefix, mod)),
    )


def _matches_records(f: _ModuleFP, mod: nn.Module, prefix: str) -> bool:
    """Whether ``mod`` holds the exact same slots, tensor objects and record objects
    (proves :func:`~arah.edit.tracking.assert_matches_committed` passes without walking
    tensor metadata)."""
    if f.ref() is not mod or f.prefix != prefix:
        return False
    pnames, ps = _tensors(mod._parameters)
    if pnames != f.params or not _same(ps, f.ptensors):
        return False
    bnames, bs = _tensors(mod._buffers)
    if bnames != f.buffers or not _same(bs, f.btensors):
        return False
    recs: dict[str, WeightRecord] = mod.__dict__.get(_RECORDS) or {}
    return tuple(recs) == f.rec_names and _same(tuple(recs.values()), f.recs)


def _matches(f: _ModuleFP, mod: nn.Module, prefix: str) -> bool:
    if f.ref() is not mod or f.prefix != prefix:
        return False
    pnames, ps = _tensors(mod._parameters)
    if pnames != f.params or not _same(ps, f.ptensors):
        return False
    bnames, bs = _tensors(mod._buffers)
    if bnames != f.buffers or not _same(bs, f.btensors):
        return False
    if ps and (
        tuple(map(_version, ps)) != f.pversions
        or tuple(map(_data_ptr, ps)) != f.pptrs
        or tuple(map(_requires_grad, ps)) != f.pgrad
        or tuple(map(_dtype, ps)) != f.pdtypes
        or tuple(map(_shape, ps)) != f.pshapes
        or tuple(map(_device, ps)) != f.pdevices
        or tuple(map(_stride, ps)) != f.pstrides
    ):
        return False
    if bs and (
        tuple(map(_version, bs)) != f.bversions
        or tuple(map(_data_ptr, bs)) != f.bptrs
        or tuple(map(_requires_grad, bs)) != f.bgrad
        or tuple(map(_dtype, bs)) != f.bdtypes
        or tuple(map(_shape, bs)) != f.bshapes
        or tuple(map(_device, bs)) != f.bdevices
        or tuple(map(_stride, bs)) != f.bstrides
    ):
        return False
    if mod._non_persistent_buffers_set != f.nonpersistent:
        return False
    recs: dict[str, WeightRecord] = mod.__dict__.get(_RECORDS) or {}
    if tuple(recs) != f.rec_names or not _same(tuple(recs.values()), f.recs):
        return False
    return tuple(_loose_tensors(prefix, mod)) == f.loose


@dataclass
class _Structure:
    """Which slots hold each tensor (for ties), built on first use and shared by every
    index of the same structure. Stores indices into :attr:`ModelIndex.modules` (never strong
    ``nn.Module`` references, so tracked models are never kept alive)."""

    slot_refs: dict[int, list[tuple[int, str]]]
    """``id(tensor) -> [(module_index, local_name), ...]``."""
    names: dict[int, list[str]]
    """``id(tensor) -> qualified names``, parameters first, as :func:`arah.records` orders
    them (the first name is the one records and trees use)."""


@dataclass(frozen=True)
class ModelIndex:
    """The fingerprint of a model at a commit (see the module docstring)."""

    modules: tuple[_ModuleFP, ...]
    _structure: list[_Structure] = field(default_factory=list, compare=False, repr=False)

    @classmethod
    def build(
        cls,
        model: nn.Module,
        *,
        slots: _SlotIndex | None = None,
        names: dict[int, list[str]] | None = None,
    ) -> ModelIndex:
        """One pass over ``model``'s modules. When the caller already walked the model and
        computed ``slots`` and ``names`` (post-apply, matching :meth:`structure`), passing
        both avoids an extra walk on the next fast commit (converted to indices into
        :attr:`modules` so no strong ``nn.Module`` reference is retained)."""
        mods = tuple(model.named_modules(remove_duplicate=False))
        out = cls(tuple(_fp(m, p) for p, m in mods))
        if slots is not None and names is not None:
            mod_idx = {id(m): i for i, (_, m) in enumerate(mods)}
            slot_refs = {
                tid: [(mod_idx[id(m)], local) for m, local in lst] for tid, lst in slots.items()
            }
            out._structure.append(_Structure(slot_refs, names))
        return out

    def matches_records(self, model: nn.Module) -> bool:
        """Whether ``model`` has the exact same modules, tensor objects and record objects
        (cheap check at transaction entry; full metadata is checked by :meth:`matches`)."""
        it: Iterator[tuple[str, nn.Module]] = iter(model.named_modules(remove_duplicate=False))
        for f in self.modules:
            nxt = next(it, None)
            if nxt is None or not _matches_records(f, nxt[1], nxt[0]):
                return False
        return next(it, None) is None

    def matches(self, model: nn.Module) -> bool:
        """Whether ``model`` is exactly as fingerprinted (one pass; stops at the first
        difference)."""
        it: Iterator[tuple[str, nn.Module]] = iter(model.named_modules(remove_duplicate=False))
        for f in self.modules:
            nxt = next(it, None)
            if nxt is None or not _matches(f, nxt[1], nxt[0]):
                return False
        return next(it, None) is None

    def structure(self) -> _Structure:
        """The slot table (built once per structure; valid while :meth:`matches`)."""
        if not self._structure:
            slot_refs: dict[int, list[tuple[int, str]]] = {}
            names: dict[int, list[str]] = {}
            for attr in ("_parameters", "_buffers"):
                seen_mods: set[int] = set()
                for i, f in enumerate(self.modules):
                    mod = f.ref()
                    assert mod is not None
                    first_visit = id(mod) not in seen_mods
                    seen_mods.add(id(mod))
                    for local, t in getattr(mod, attr).items():
                        if t is None:
                            continue
                        if first_visit:
                            slot_refs.setdefault(id(t), []).append((i, local))
                        n = names.setdefault(id(t), [])
                        q = _qual(f.prefix, local)
                        if q not in n:
                            n.append(q)
            self._structure.append(_Structure(slot_refs, names))
        return self._structure[0]

    def slots_for(self, tid: int) -> list[tuple[nn.Module, str]]:
        """Resolve ``[(module, local_name), ...]`` for one tensor id on demand (O(ties))."""
        refs = self.structure().slot_refs.get(tid)
        if not refs:
            return []
        out: list[tuple[nn.Module, str]] = []
        for idx, local in refs:
            mod = self.modules[idx].ref()
            if mod is not None:
                out.append((mod, local))
        return out

    def updated(self, modules: list[nn.Module]) -> ModelIndex:
        """A new index with the fingerprints of ``modules`` re-taken (the same structure:
        only their versions, pointers, ``requires_grad`` and records changed)."""
        want = {id(m) for m in modules}
        fps = []
        for f in self.modules:
            mod = f.ref()
            fps.append(_fp(mod, f.prefix) if mod is not None and id(mod) in want else f)
        out = ModelIndex(tuple(fps))
        out._structure.extend(self._structure)
        return out
