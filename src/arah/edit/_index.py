"""A cheap fingerprint of a tracked model, so a small commit costs little on a large model.

After every commit the tracker keeps a :class:`ModelIndex`: per module (in
``named_modules(remove_duplicate=False)`` order) its parameter and buffer names, the tensor
objects themselves, their ``_version`` counters and ``data_ptr``, ``requires_grad``, the
non-persistent buffer names, the record objects and the names of loose tensor attributes.
Checking a model against it (:meth:`ModelIndex.matches`) is one pass of identity and integer
comparisons, with no hashing and no per-slot Python objects: about 10 ms for 90,000 tensors.

When the model matches, nothing changed since the commit that the index describes, as far
as torch's version counters can tell (see "What a match proves" below), so a transaction may
skip re-checking untouched tensors: their records are the very committed objects, their
values were not written in place, and the audit verdict of the last commit still holds.

**What a match proves.** The same modules under the same names hold the same tensor
objects (identity, held strongly here so an id cannot be reused) and the same record
objects (held strongly by the tracker), every tensor's ``_version`` and ``data_ptr`` are
unchanged, so no in-place torch write, ``copy_``, optimizer step, ``.data`` swap, dtype or
device conversion happened, and no loose tensor attribute was added or removed. It does not
see writes torch does not count: through ``tensor.data`` (a ``.data`` view has its own
version counter), through a numpy array sharing the memory, or through raw pointers. Those
are what ``drift_check="full"`` (a digest of every tensor) exists for; the fast path is the
documented contract of ``drift_check="fast"``.

The index holds the tensor objects strongly (never the modules: a module is held by a weak
reference, so the tracker still holds the model only weakly). A tensor that left the model
therefore stays alive until the next commit replaces the index.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from operator import attrgetter, is_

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
    buffers: tuple[str, ...]
    btensors: tuple[torch.Tensor, ...]
    bversions: tuple[int, ...]
    bptrs: tuple[int, ...]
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
_data_ptr = torch.Tensor.data_ptr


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
        tuple(map(_version, ps)),
        tuple(map(_data_ptr, ps)),
        tuple(map(_requires_grad, ps)),
        bnames,
        bs,
        tuple(map(_version, bs)),
        tuple(map(_data_ptr, bs)),
        frozenset(mod._non_persistent_buffers_set),
        tuple(recs),
        tuple(recs.values()),
        tuple(_loose_tensors(prefix, mod)),
    )


def _matches(f: _ModuleFP, mod: nn.Module, prefix: str) -> bool:
    if f.ref() is not mod or f.prefix != prefix:
        return False
    pnames, ps = _tensors(mod._parameters)
    if pnames != f.params or not _same(ps, f.ptensors):
        return False
    bnames, bs = _tensors(mod._buffers)
    if bnames != f.buffers or not _same(bs, f.btensors):
        return False
    if tuple(map(_version, ps)) != f.pversions or tuple(map(_version, bs)) != f.bversions:
        return False
    if tuple(map(_data_ptr, ps)) != f.pptrs or tuple(map(_data_ptr, bs)) != f.bptrs:
        return False
    if tuple(map(_requires_grad, ps)) != f.pgrad:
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
    index of the same structure."""

    slots: _SlotIndex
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
        both avoids an extra walk on the next fast commit."""
        out = cls(tuple(_fp(m, p) for p, m in model.named_modules(remove_duplicate=False)))
        if slots is not None and names is not None:
            out._structure.append(_Structure(slots, names))
        return out

    def matches(self, model: nn.Module) -> bool:
        """Whether ``model`` is exactly as fingerprinted (one pass; stops at the first
        difference)."""
        it: Iterator[tuple[str, nn.Module]] = iter(model.named_modules(remove_duplicate=False))
        for f in self.modules:
            nxt = next(it, None)
            if nxt is None or not _matches(f, nxt[1], nxt[0]):
                return False
        return next(it, None) is None

    def structure(self, model: nn.Module) -> _Structure:
        """The slot table (built once per structure; valid while :meth:`matches`)."""
        if not self._structure:
            slots: _SlotIndex = {}
            names: dict[int, list[str]] = {}
            for attr in ("_parameters", "_buffers"):
                for f in self.modules:
                    mod = f.ref()
                    assert mod is not None
                    for local, t in getattr(mod, attr).items():
                        if t is None:
                            continue
                        slots.setdefault(id(t), []).append((mod, local))
                        n = names.setdefault(id(t), [])
                        q = _qual(f.prefix, local)
                        if q not in n:
                            n.append(q)
            self._structure.append(_Structure(slots, names))
        return self._structure[0]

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
