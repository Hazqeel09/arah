"""Reach tracing: which weights a forward pass reads, and which of those change its output.

:func:`trace_reach` runs ``run()`` once under a scoped tracer and sorts every registered
parameter and buffer of ``model`` (tied tensors are one group, named by their first name)
into classes:

* ``never_read``: no operation read its values;
* ``reached``: read, and zeroing it or flipping every bit of it changes the output;
* ``read_without_effect``: read, but zero *and* bit-flip ablation each leave every output
  bit-identical **on these probes**. Causes include a weight multiplied by zero, a dead
  ReLU path, masked positions, and logging or a module whose output is discarded.
  **This does not make the weight safe to drop.** Other inputs may need it; dropping one
  needs a fidelity check on held-out data;
* ``pointer_only``: no value was read, but its pointer or storage was taken
  (``data_ptr()``, ``untyped_storage()``), for example an aliasing check. Whether the
  pointer escaped into a kernel cannot be decided, so it is ablated like a read. If an
  ablation changes the output it is ``reached``, otherwise it stays here and never
  becomes ``read_without_effect``;
* ``error``: an ablated forward raised, for example an index buffer out of range. This is
  evidence that the values matter, but it is not an output change;
* ``read_unablated``: read, but not ablated (``ablate=False``, outside ``groups=``, or
  the forward budget ran out). Nothing about its effect is known.

The result describes *these inputs* and *eager* semantics only. A weight that only some
inputs read (a data-dependent branch) is ``never_read`` for a probe set that does not take
that branch. Every forward runs eagerly under a dispatch mode, so a compiled graph that
would read weights differently (or not at all) is not what is measured. Every
:class:`ReachReport` therefore carries ``inputs_digest`` and a label (``"measured on these
inputs"``); it is never a universal claim. Reach is per tensor group: a group counts as
reached if any of its elements matters, so row- or slice-level reach inside an embedding
or a fused weight is hidden. Region-level reach is a 7b extension.

**The invariant.** ``trace_reach`` returns the model byte-identical to how it started, or
it raises. Before ``run``, a snapshot is taken of:

* every parameter, buffer and plain tensor attribute (audit's ``unchecked_state``
  discovery), and each parameter's ``.grad``;
* for every module: the items of ``_parameters``, ``_buffers`` and ``_modules`` (names
  and identities), the key set of ``vars(mod)`` and the identity of every value in it
  (so a new attribute, a submodule added in ``forward`` or a lazily filled cache is
  seen), the values of its scalars (``int``, ``float``, ``bool``, ``str``, ``None``) by
  equality (so ``self.n += 1`` and ``self.train()`` are seen), and the contents of its
  tensor-holding lists and dicts;
* each watched tensor's storage, offset, shape, strides, dtype, ``requires_grad`` and
  ``_version``, a CPU copy while the total stays within ``snapshot_bytes``, and a digest
  for each tensor that is large or has no copy. Small tensors with a copy are compared
  byte for byte, and on a full check all small tensors are hashed in one batch.

On any change, everything is restored first: the original objects and attributes, the
original storage after a ``.data =`` assignment, then the values from the copies. Then
``reach.mutated`` is raised, naming what changed. A change to a tensor without a copy
cannot be restored, and the error says so. Hugging Face-style lazy caches (an attribute
that is ``None`` until the first forward fills it) are therefore refused: warm them
with one forward before tracing.

*When values are compared, and why that is sound.* After each forward the cheap check
compares structure, identities, layout (``_meta``) and ``_version``. It compares bytes
only for a tensor whose ``_version`` moved, and re-baselines one whose bytes are
unchanged (arah's own ablation writes, for example). A full byte comparison of
everything runs after a forward during which a watched tensor's raw value or pointer
escaped (``.numpy()``, ``.tolist()``, ``data_ptr()``, storage), and once at the end of
``trace_reach``; that final pass is skipped when no forward has run since the last full
one. Every way a forward can change a watched tensor's bytes is covered:

1. an ATen op whose schema declares the write (``Tensor(a!)``, including ``out=``) is
   refused by ``_Guard`` *before* it runs, so it never happens;
2. ``.data =`` and object replacement change identity or ``_meta``, and the cheap check
   catches them after that same forward;
3. an ATen op that writes without declaring it is not refused and may bump no
   version counter. A write outside ATen (a ``.numpy()`` view, a raw pointer, another thread, a
   CUDA graph replay) is not refused either. Each of these is caught by the full check
   after the forward if the escape went through the traced thread, and otherwise by the
   final full check. That check restores the model and raises, so no report is returned
   from a run that changed the model.

The cost of case 3 being caught late is that the ablation forwards between the write and
the final check may have run on altered state. Those measurements are then discarded
along with the run, because the call raises.

**Mechanism.** The traced forward pushes two modes for its duration only (``with``;
nothing is installed at import and nothing global stays behind):

* a ``TorchDispatchMode`` sees every ATen operation below autograd. It therefore catches
  functional calls (``F.linear(x, self.weight)``), reads through ``.data``, ``.detach()``
  and views, buffers, tied weights, TorchScript and ``torch.compile``. Dynamo skips its
  frames while a dispatch mode is on the stack (``torch/_dynamo/convert_frame.py``,
  ``any_torch_dispatch_mode_on_stack``), so compiled code runs eagerly and is traced.
  A tensor argument is matched to a weight by the **set of bytes** each covers, not by
  object identity or span: two dense layouts are compared by span, and the strides'
  residues modulo their gcd prove most interleavings disjoint (``flat[0::2]`` versus
  ``flat[1::2]``). The rest are enumerated exactly, up to ``_ENUMERATE_BYTES`` per side;
  beyond that they count as overlapping, which is the conservative side. View
  operations (``OpOverload.is_view``) and ops that read only metadata (``zeros_like``,
  ``new_empty``, ...) are not reads, and ``.shape``, ``.size()`` and ``.dtype`` never
  reach the dispatcher.
* a companion ``TorchFunctionMode`` watches only the Tensor methods that hand out values
  or memory with no ATen op. ``.tolist()``, ``.numpy()``, ``__array__`` and
  ``__dlpack__`` are value reads; ``data_ptr()`` and the storage accessors are pointer
  uses (``pointer_only`` above).

A ``TorchFunctionMode`` alone was rejected as the main tracer, because it reports
``.shape``, ``.size()``, ``zeros_like`` and an unused ``.t()`` as reads. Module forward
hooks miss a weight that another module's forward reads, and ``torch.fx`` symbolic
tracing follows one static path and cannot trace a data-dependent branch at all.
``tests/test_reach.py`` shows each.

**Blind spots.** Some reads never pass through Python in the traced thread: reads on
another thread (both modes are thread-local), a custom kernel given a raw pointer taken
*before* ``run``, and CUDA graph replay (it reads the captured addresses with no op
dispatched). With ``ablate=True`` they are not silent. Every ``never_read`` weight is
bit-flipped at once and ``run`` is repeated; if the output moves, the trace is refused
(``reach.blind_spot``). With ``ablate=False`` there is no such check. A graph with
weights compiled in as constants (AOTInductor) reads no parameter, so its parameters are
rightly ``never_read``.

**Ablation.** ``run`` is first repeated to prove it is bit-deterministic. Then each
selected group is zeroed from its snapshot copy (groups without a copy skip this step).
If no output changes, it is also bit-flipped, an exact involution: zero alone would call
an all-zero weight ``read_without_effect``. Each step is restored in a ``finally`` and
then checked by digest. Every forward after the traced one is charged to a budget:
``max_ablations`` forwards, an optional ``time.monotonic()`` ``deadline``, and an optional
``allowance``, any object with ``spend() -> bool`` (INH's forward budget fits). When the
budget runs out, the remaining groups are reported as ``read_unablated``; they are never
dropped silently.

**Overhead** (CPU, measured by ``benchmarks/reach_overhead.py``). For 100 parameter tensors
(50 small ``Linear`` layers), tracing alone (``ablate=False``) took about 4.3 ms on a
loaded machine (one full pass, two per-tensor digests). With ablation the cost is the
forwards themselves; still one full pass, at the end.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode, is_traceable_wrapper_subclass
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakTensorKeyDictionary

from arah.errors import ReachError
from arah.module import (
    _MODULE_INTERNALS,
    WeightRecord,
    _cpu_copy,
    _groups,
    _loose_tensor_items,
    _unwrap,
    _write_values,
)
from arah.tensor_id import digest

__all__ = [
    "DEFAULT_SNAPSHOT_BYTES",
    "MEASURED_LABEL",
    "ForwardAllowance",
    "ReachRatio",
    "ReachReport",
    "authored_to_inherited",
    "trace_reach",
]

MEASURED_LABEL = "measured on these inputs"
_UNABLATED_LABEL = "read on these inputs (not ablated: read tensors are listed as read_unablated)"
_INPUTS_VERSION = b"arah-reach-inputs-v1\n"

DEFAULT_SNAPSHOT_BYTES = 1 << 30
"""Default bound on the CPU copies kept to restore the model (1 GiB)."""

_ENUMERATE_BYTES = 1 << 22
"""Above this many bytes per side, an undecided strided overlap counts as overlapping."""

# Tensor methods that hand out values or memory with no ATen op (seen by the companion
# TorchFunctionMode): value reads, and pointer uses whose escape cannot be decided.
_RAW_VALUE = frozenset({"tolist", "numpy", "__array__", "__dlpack__"})
_RAW_POINTER = frozenset({"data_ptr", "untyped_storage", "storage", "_typed_storage"})

# ATen ops that take a tensor only for its dtype, device, shape or strides.
_METADATA_ONLY = frozenset(
    {
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
        "rand_like",
        "randn_like",
        "randint_like",
        "new_empty",
        "new_empty_strided",
        "new_zeros",
        "new_ones",
        "new_full",
        "size",
        "stride",
        "storage_offset",
        "sym_size",
        "sym_stride",
        "sym_numel",
        "sym_storage_offset",
        "dim",
        "numel",
        "is_same_size",
    }
)

Output = torch.Tensor | tuple[Any, ...]
_CLASSES = (
    "reached",
    "read_without_effect",
    "never_read",
    "pointer_only",
    "read_unablated",
    "error",
)


@dataclass(frozen=True)
class ReachReport:
    """What one probe set reached (see the module docstring for each class).

    Every name is a qualified name; a tied group is listed under its first name (see
    :func:`arah.aliases`). The classes are disjoint. ``inputs_digest`` identifies the probe
    set and ``label`` says this is a measurement on these inputs, not a universal claim.
    """

    reached: tuple[str, ...]
    read_without_effect: tuple[str, ...]
    never_read: tuple[str, ...]
    inputs_digest: str
    label: str = MEASURED_LABEL
    pointer_only: tuple[str, ...] = ()
    read_unablated: tuple[str, ...] = ()
    error: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for name in _CLASSES:
            names = getattr(self, name)
            if type(names) is not tuple or any(type(n) is not str for n in names):
                raise ReachError(f"ReachReport.{name} must be a tuple of str, got {names!r}")
            for n in names:
                if n in seen:
                    raise ReachError(f"ReachReport lists {n!r} in more than one class")
                seen.add(n)
        d = self.inputs_digest
        if type(d) is not str or len(d) != 64 or any(c not in "0123456789abcdef" for c in d):
            raise ReachError(
                f"ReachReport.inputs_digest must be 64 lowercase hex characters, got {d!r}"
            )
        if type(self.label) is not str or not self.label.strip():
            raise ReachError("ReachReport.label must be a non-empty str")


@dataclass(frozen=True)
class ReachRatio:
    """The CAP.3 split of reached elements by origin (see :func:`authored_to_inherited`)."""

    authored: int
    """Elements of reached weights whose recipe is ``authored``."""
    computed: int
    """Elements of reached weights written by user code (``from_function``)."""
    inherited: int
    """Elements of reached weights whose recipe imports a donor tensor."""
    unrecorded: tuple[str, ...]
    """Reached names with no :class:`~arah.WeightRecord`: provenance unknown, not counted."""

    @property
    def ratio(self) -> Fraction | None:
        """Written (authored + computed) to inherited elements, exactly; None when nothing
        reached is inherited (undefined, not zero)."""
        if self.inherited == 0:
            return None
        return Fraction(self.authored + self.computed, self.inherited)


def authored_to_inherited(
    reached: Sequence[str],
    records: Mapping[str, WeightRecord],
    *,
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> ReachRatio:
    """The CAP.3 authored-to-inherited split of ``reached`` (``ReachReport.reached``),
    counted in elements from each record's recipe spec.

    ``records`` is :func:`arah.records` of the traced model. A tied name is looked up
    under each of its ``aliases`` (:func:`arah.aliases`) too. A reached name with no
    record (a plain ``nn.Linear`` weight, say) is listed as ``unrecorded`` and not counted.
    """
    if isinstance(reached, str) or not isinstance(reached, Sequence):
        raise ReachError(f"reached must be a sequence of names, got {type(reached).__name__}")
    if not isinstance(records, Mapping):
        raise ReachError(f"records must be a mapping (arah.records(model)), got {records!r}")
    if aliases is not None and not isinstance(aliases, Mapping):
        raise ReachError(f"aliases must be a mapping (arah.aliases(model)), got {aliases!r}")
    counts = {"authored": 0, "computed": 0, "imported": 0}
    unrecorded: list[str] = []
    for name in reached:
        if type(name) is not str:
            raise ReachError(f"reached names must be str, got {name!r}")
        rec = None
        for candidate in (name, *((aliases or {}).get(name, ()))):
            rec = records.get(candidate)
            if rec is not None:
                break
        if rec is None:
            unrecorded.append(name)
            continue
        if not isinstance(rec, WeightRecord):
            raise ReachError(f"records[{name!r}] is not a WeightRecord", path=name)
        counts[rec.origin] += math.prod(rec.recipe.spec.shape)
    return ReachRatio(counts["authored"], counts["computed"], counts["imported"], tuple(unrecorded))


@runtime_checkable
class ForwardAllowance(Protocol):
    """A forward budget shared with other work: :meth:`spend` takes one forward and returns
    False (running nothing) when none is left."""

    def spend(self) -> bool:
        """Take one forward; False when the budget is spent."""
        ...


@dataclass
class _Budget:
    limit: int
    deadline: float | None
    allowance: ForwardAllowance | None
    spent: int = 0

    def spend(self) -> bool:
        if self.spent >= self.limit:
            return False
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return False
        if self.allowance is not None and not self.allowance.spend():
            return False
        self.spent += 1
        return True


# ---- byte layouts: which bytes of a storage a tensor covers


@dataclass(frozen=True)
class _Layout:
    key: tuple[str, int]
    """(device, storage data_ptr)."""
    base: int
    """Byte offset of element 0 in the storage."""
    dims: tuple[tuple[int, int], ...]
    """(size, byte stride) of every dimension that adds bytes (size > 1, stride > 0)."""
    itemsize: int
    lo: int
    hi: int
    dense: bool
    """Whether the covered bytes are exactly ``[lo, hi)``."""


def _layout(t: torch.Tensor) -> _Layout | None:
    """The bytes ``t`` covers; None when it covers none we can name (empty, meta, sparse)."""
    if t.layout is not torch.strided or t.device.type == "meta" or t.numel() == 0:
        return None
    size = t.element_size()
    dims = [(n, s * size) for n, s in zip(t.shape, t.stride(), strict=True) if n > 1 and s != 0]
    dims.sort(key=lambda d: d[1])
    base = t.storage_offset() * size
    hi = base + sum((n - 1) * s for n, s in dims) + size
    expect, dense = size, True
    for n, s in dims:
        if s != expect:
            dense = False
            break
        expect *= n
    key = (str(t.device), t.untyped_storage().data_ptr())
    return _Layout(key, int(base), tuple(dims), size, int(base), int(hi), dense)


def _covered(lay: _Layout, lo: int, hi: int) -> torch.Tensor:
    off = torch.tensor([lay.base], dtype=torch.int64)
    for n, s in lay.dims:
        off = (off[:, None] + torch.arange(n, dtype=torch.int64) * s).reshape(-1)
    b = (off[:, None] + torch.arange(lay.itemsize, dtype=torch.int64)).reshape(-1)
    return b[(b >= lo) & (b < hi)]


def _overlaps(a: _Layout, b: _Layout) -> bool:
    """Whether ``a`` and ``b`` share a byte (exact, or True when too large to decide)."""
    if a.key != b.key:
        return False
    lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
    if lo >= hi:
        return False
    if a.dense and b.dense:
        return True
    g = 0
    for _, s in (*a.dims, *b.dims):
        g = math.gcd(g, s)
    if g > max(a.itemsize, b.itemsize):
        ra = {(a.base + j) % g for j in range(a.itemsize)}
        rb = {(b.base + j) % g for j in range(b.itemsize)}
        if not ra & rb:
            return False
    sizes = [math.prod(n for n, _ in x.dims) * x.itemsize for x in (a, b)]
    if max(sizes) > _ENUMERATE_BYTES:
        return True
    return bool(torch.isin(_covered(a, lo, hi), _covered(b, lo, hi)).any())


# ---- what is watched: the snapshot that makes the model byte-identical afterwards


@dataclass
class _Group:
    """A registered tensor (tied names are one group) and what the trace saw of it."""

    name: str
    names: tuple[str, ...]
    held: _Held
    read: bool = False
    pointer: bool = False


@dataclass
class _Held:
    """One watched tensor object, with what it takes to put it back exactly."""

    name: str
    tensor: torch.Tensor
    alias: torch.Tensor
    """``tensor.detach()`` taken before ``run``: keeps the original storage, so a
    ``.data =`` assignment can be undone."""
    layout: _Layout | None
    meta: tuple[Any, ...]
    version: int
    """``tensor._version`` when its values were last verified by digest."""
    digest: str | None
    """The tensor's digest; None for a small tensor with a copy, compared byte for byte."""
    copy: torch.Tensor | None
    small: bool
    """Hashed with the other small tensors in one batch by :meth:`_Watch.full_check`."""
    group: _Group | None = None


_SMALL_BYTES = 1 << 20
"""Tensors up to this size are hashed together in one batch on a full check."""

_SCALARS = (int, float, bool, str, type(None))


def _meta(t: torch.Tensor) -> tuple[Any, ...]:
    return (
        str(t.device),
        t.untyped_storage().data_ptr(),
        t.storage_offset(),
        tuple(t.shape),
        t.stride(),
        t.dtype,
        t.requires_grad,
    )


def _bytes(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.reshape(-1).contiguous().view(torch.uint8)


def _same(h: _Held) -> bool:
    """Whether ``h``'s tensor still has its snapshot bytes (its layout is checked apart)."""
    if h.digest is not None:
        return digest(h.tensor.detach()) == h.digest
    assert h.copy is not None
    return torch.equal(_bytes(h.tensor).cpu(), _bytes(h.copy))


def _container(v: object) -> bool:
    if isinstance(v, torch.Tensor):
        return True
    if isinstance(v, list | tuple):
        return any(isinstance(x, torch.Tensor) for x in v)
    if isinstance(v, dict):
        return any(isinstance(x, torch.Tensor) for x in v.values())
    return False


def _batch_digest(held: Sequence[_Held]) -> str:
    """One sha256 over the bytes of every small tensor (per device, in a fixed order).
    Shapes, strides and dtypes are checked separately (``_meta``), so bytes suffice."""
    h = hashlib.sha256(b"arah-reach-batch-v1\n")
    by_device: dict[str, list[torch.Tensor]] = {}
    for x in held:
        if x.small and x.tensor.numel():
            by_device.setdefault(str(x.tensor.device), []).append(_bytes(x.tensor))
    for device in sorted(by_device):
        h.update(device.encode("ascii") + b"\n")
        h.update(memoryview(torch.cat(by_device[device]).cpu().numpy()))
    return h.hexdigest()


@dataclass
class _Attr:
    """A tensor-holding attribute of a module: the object, and a shallow copy of a list or
    dict so its contents can be put back too."""

    name: str
    owner: dict[str, Any]
    key: str
    value: object
    items: list[Any] | dict[Any, Any] | None


@dataclass
class _Watch:
    groups: list[_Group] = field(default_factory=list)
    held: list[_Held] = field(default_factory=list)
    modules: list[tuple[str, dict[str, Any], dict[str, Any]]] = field(default_factory=list)
    """(label, ``vars(mod)``, a shallow copy): attribute keys, identities, scalar values."""
    dicts: list[tuple[str, dict[str, Any], list[tuple[str, Any]]]] = field(default_factory=list)
    """``_parameters`` / ``_buffers`` / ``_modules`` of every module, items in order."""
    attrs: list[_Attr] = field(default_factory=list)
    grads: list[tuple[str, torch.Tensor, torch.Tensor | None]] = field(default_factory=list)
    index: dict[tuple[str, int], list[_Held]] = field(default_factory=dict)
    cache: dict[tuple[_Layout, int], bool] = field(default_factory=dict)
    batch: str = ""
    escaped: bool = False
    """A raw value or pointer of a watched tensor was handed out since the last check."""
    dirty: bool = False
    """A forward ran since the last full check."""
    busy: bool = False
    """Set while arah's own modes inspect tensors, so :class:`_RawMode` ignores them."""

    def hits(self, t: torch.Tensor) -> list[_Held]:
        """The watched tensors sharing a byte with ``t``."""
        lay = _layout(t)
        if lay is None:
            return []
        cands = self.index.get(lay.key)
        if not cands:
            return []
        out = []
        for i, h in enumerate(cands):
            assert h.layout is not None
            k = (lay, i)
            hit = self.cache.get(k)
            if hit is None:
                hit = self.cache[k] = _overlaps(lay, h.layout)
            if hit:
                out.append(h)
        return out

    def _structure(self) -> list[str]:
        out: list[str] = []
        for label, d, snap in self.modules:
            if list(d) != list(snap):
                gone, new = set(snap) - set(d), set(d) - set(snap)
                out.extend(f"{label}{k}" for k in sorted(gone | new) or ["(attribute order)"])
            for k, v in snap.items():
                now = d.get(k, _MISSING)
                if now is v or now is _MISSING:
                    continue
                if isinstance(v, _SCALARS) and type(now) is type(v) and now == v:
                    continue
                out.append(f"{label}{k}")
        for name, d, items in self.dicts:
            now = list(d.items())
            if len(now) != len(items) or any(
                k1 != k2 or v1 is not v2 for (k1, v1), (k2, v2) in zip(now, items, strict=False)
            ):
                diff = {k for k, v in now if not any(k == k2 and v is v2 for k2, v2 in items)}
                diff |= {k for k, v in items if not any(k == k2 and v is v2 for k2, v2 in now)}
                out.extend(f"{name}{k}" for k in sorted(diff) or ["(order)"])
        for a in self.attrs:
            v = a.owner.get(a.key, _MISSING)
            if v is not a.value or (a.items is not None and not _same_items(v, a.items)):
                out.append(a.name)
        for name, p, g in self.grads:
            if p.grad is not g:
                out.append(f"{name}.grad")
        return out

    def changed(self, *, full: bool) -> list[str]:
        """Names of everything that differs from the snapshot.

        Always: structure, identities, ``_meta``, and a digest of each tensor whose
        ``_version`` moved (a moved version with equal bytes is re-baselined). With
        ``full``: also the bytes of every tensor (small ones in one batched hash)."""
        out = self._structure()
        names = set(out)
        for h in self.held:
            t = h.tensor
            if _meta(t) != h.meta:
                out.append(h.name)
            elif t._version != h.version and not (full and h.small):
                if not _same(h):
                    out.append(h.name)
                else:
                    h.version = t._version
        if full:
            for h in self.held:
                if not h.small and h.name not in names and not _same(h):
                    out.append(h.name)
            if _batch_digest(self.held) != self.batch:
                out.extend(
                    h.name for h in self.held if h.small and not _same(h) and h.name not in out
                )
            else:
                for h in self.held:
                    if h.small and h.name not in out:
                        h.version = h.tensor._version
        return list(dict.fromkeys(out))

    def restore(self) -> list[str]:
        """Put everything back; the names that could not be restored."""
        for _, d, snap in self.modules:
            if list(d) != list(snap) or any(d.get(k, _MISSING) is not v for k, v in snap.items()):
                d.clear()
                d.update(snap)
        for _, d, items in self.dicts:
            d.clear()
            d.update(items)
        for a in self.attrs:
            a.owner[a.key] = a.value
            if isinstance(a.items, list) and isinstance(a.value, list):
                a.value[:] = a.items
            elif isinstance(a.items, dict) and isinstance(a.value, dict):
                a.value.clear()
                a.value.update(a.items)
        with torch.no_grad():
            for _, p, g in self.grads:
                if p.grad is not g:
                    p.grad = g
            lost: list[str] = []
            for h in self.held:
                t = h.tensor
                if _meta(t)[:6] != h.meta[:6]:
                    t.data = h.alias
                if t.requires_grad != h.meta[6] and t.is_leaf:
                    t.requires_grad_(h.meta[6])
                if not _same(h):
                    if h.copy is None:
                        lost.append(h.name)
                        continue
                    _write_values(t, h.copy)
                if _meta(t) != h.meta or not _same(h):
                    lost.append(h.name)
                else:
                    h.version = t._version
        return lost

    def _raise(self, where: str, changed: list[str]) -> None:
        lost = self.restore()
        if lost:
            raise ReachError(
                f"{where} changed {changed}; could not restore {lost} (no snapshot copy within "
                "snapshot_bytes): the model is NOT as it was",
                code="reach.mutated",
                path=lost[0],
                hint="reload the model; raise snapshot_bytes, or trace a pure forward",
            )
        raise ReachError(
            f"{where} changed {changed}; restored, but a traced forward must leave the "
            "model unchanged",
            code="reach.mutated",
            path=changed[0],
            hint="call model.eval(), warm lazy caches before tracing, and trace a pure "
            "forward (no in-place updates, no new attributes, no backward, no optimizer step)",
        )

    def check(self, where: str) -> None:
        """After a forward: the cheap check, or a full one when a raw value or pointer of a
        watched tensor escaped during it. Restores and raises ``reach.mutated`` on change."""
        if self.escaped:
            self.full_check(where)
            return
        changed = self.changed(full=False)
        if changed:
            self._raise(where, changed)

    def full_check(self, where: str) -> None:
        """Compare every byte of every watched tensor too (see :meth:`changed`)."""
        self.escaped = False
        self.dirty = False
        changed = self.changed(full=True)
        if changed:
            self._raise(where, changed)


_MISSING = object()


def _same_items(v: object, items: list[Any] | dict[Any, Any]) -> bool:
    if isinstance(items, list):
        return (
            isinstance(v, list)
            and len(v) == len(items)
            and all(x is y for x, y in zip(v, items, strict=True))
        )
    return isinstance(v, dict) and list(v) == list(items) and all(v[k] is items[k] for k in items)


def _watch(model: nn.Module, snapshot_bytes: int) -> _Watch:
    w = _Watch()
    by_id: dict[int, _Held] = {}
    budget = [snapshot_bytes]

    def hold(name: str, t: torch.Tensor) -> _Held:
        h = by_id.get(id(t))
        if h is not None:
            return h
        if t.device.type == "meta":
            raise ReachError(
                f"{name} is on the meta device and has no values to trace; materialize the "
                "model first",
                code="reach.unsupported",
                path=name,
            )
        if t.layout is not torch.strided or t.is_quantized or is_traceable_wrapper_subclass(t):
            raise ReachError(
                f"{name} is a {t.layout} / {type(t).__name__} tensor; reach tracing supports "
                "plain strided tensors",
                code="reach.unsupported",
                path=name,
            )
        nbytes = t.numel() * t.element_size()
        small = nbytes <= _SMALL_BYTES
        copy = None
        if nbytes <= budget[0]:
            copy = _cpu_copy(t)
            budget[0] -= nbytes
        h = _Held(
            name,
            t,
            t.detach(),
            _layout(t),
            _meta(t),
            t._version,
            None if copy is not None and small else digest(t.detach()),
            copy,
            small,
        )
        by_id[id(t)] = h
        w.held.append(h)
        if h.layout is not None:
            w.index.setdefault(h.layout.key, []).append(h)
        return h

    for g in _groups(model):
        h = hold(g.names[0], g.first.tensor)
        grp = _Group(g.names[0], tuple(g.names), h)
        h.group = grp
        w.groups.append(grp)
    for prefix, mod in model.named_modules():
        label = f"{prefix}." if prefix else ""
        w.modules.append((label, mod.__dict__, dict(mod.__dict__)))
        for dname in ("_parameters", "_buffers", "_modules"):
            d = getattr(mod, dname)
            w.dicts.append((label, d, list(d.items())))
        for k, v in vars(mod).items():
            if k in _MODULE_INTERNALS or not _container(v):
                continue
            items: list[Any] | dict[Any, Any] | None = None
            if isinstance(v, list):
                items = list(v)
            elif isinstance(v, dict):
                items = dict(v)
            w.attrs.append(_Attr(f"{label}{k}", mod.__dict__, k, v, items))
        for name, t in _loose_tensor_items(prefix, mod):
            hold(name, t)
    for grp in w.groups:
        p = grp.held.tensor
        if isinstance(p, nn.Parameter):
            w.grads.append((grp.name, p, p.grad))
            if p.grad is not None:
                hold(f"{grp.name}.grad", p.grad)
    w.batch = _batch_digest(w.held)
    return w


# ---- the tracer and the write guard


@dataclass(frozen=True)
class _OpInfo:
    name: str
    reads: bool
    """False for a view op or an op that reads only metadata."""
    writes: tuple[tuple[int, str], ...]
    """(position, name) of every argument the schema marks as written (``Tensor(a!)``)."""


def _op_info(func: Any) -> _OpInfo:
    name = func._schema.name.split("::")[-1]
    writes = tuple(
        (i, a.name)
        for i, a in enumerate(func._schema.arguments)
        if a.alias_info is not None and a.alias_info.is_write
    )
    return _OpInfo(name, not func.is_view and name not in _METADATA_ONLY, writes)


class _Guard(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Refuses, before it runs, any op whose schema writes a watched tensor. While it is on
    the stack Dynamo skips compiled frames, so the forward is the eager one."""

    def __init__(self, watch: _Watch) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.watch = watch
        self.ops: dict[Any, _OpInfo] = {}

    def info(self, func: Any) -> _OpInfo:
        info = self.ops.get(func)
        if info is None:
            info = self.ops[func] = _op_info(func)
        return info

    def refuse_writes(self, func: Any, info: _OpInfo, args: Any, kwargs: Any) -> None:
        for i, arg_name in info.writes:
            value = args[i] if i < len(args) else kwargs.get(arg_name)
            for t in tree_leaves(value):
                if isinstance(t, torch.Tensor):
                    hit = self.watch.hits(t)
                    if hit:
                        raise ReachError(
                            f"run writes {hit[0].name} in place ({func}); a traced forward "
                            "must leave the model unchanged (refused before the write)",
                            code="reach.mutated",
                            path=hit[0].name,
                            hint="call model.eval() (BatchNorm running stats) or trace a "
                            "forward that does not update state",
                        )

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        info = self.info(func)
        if info.writes:
            self.watch.busy = True
            try:
                self.refuse_writes(func, info, args, kwargs)
            finally:
                self.watch.busy = False
        return func(*args, **kwargs)


class _ReachMode(_Guard):  # type: ignore[no-untyped-call]
    """The write guard, plus: marks groups whose bytes an op reads, and digests tensors that
    enter from outside the model (the probe set)."""

    def __init__(self, watch: _Watch) -> None:
        super().__init__(watch)
        self.inputs = hashlib.sha256(_INPUTS_VERSION)
        self.made: WeakTensorKeyDictionary = WeakTensorKeyDictionary()

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        info = self.info(func)
        self.watch.busy = True
        try:
            if info.writes:
                self.refuse_writes(func, info, args, kwargs)
            source = self._before(info, args, kwargs)
        finally:
            self.watch.busy = False
        out = func(*args, **kwargs)
        self.watch.busy = True
        try:
            for o in tree_leaves(out):
                if isinstance(o, torch.Tensor):
                    self.made[o] = True
                    # a factory's output enters like an input, except empty/empty_strided,
                    # whose values are undefined until written
                    if source and not info.name.startswith("empty"):
                        self._digest_input(o)
        finally:
            self.watch.busy = False
        return out

    def _before(self, info: _OpInfo, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """Mark reads, digest new inputs; True for a factory (no tensor argument)."""
        source = True
        for a in tree_leaves((args, kwargs)):
            if not isinstance(a, torch.Tensor):
                continue
            source = False
            hits = self.watch.hits(a)
            if hits:
                if info.reads:
                    for h in hits:
                        if h.group is not None:
                            h.group.read = True
            elif a not in self.made:
                self.made[a] = True
                self._digest_input(a)
        return source

    def _digest_input(self, a: torch.Tensor) -> None:
        if a.layout is not torch.strided:
            raise ReachError(
                f"run passes a {a.layout} tensor; reach tracing digests strided inputs only",
                code="reach.unsupported",
            )
        self.inputs.update(digest(a.detach()).encode("ascii") + b"\n")


class _RawMode(TorchFunctionMode):
    """Sees the Tensor methods that hand out values (``.tolist()``, ``.numpy()``, ...) or a
    pointer (``data_ptr()``, storage) with no ATen op. On a watched tensor it flags the
    forward for a full digest check; on the traced forward it also marks the group read
    (a value) or pointer-used."""

    def __init__(self, watch: _Watch, *, mark: bool) -> None:
        super().__init__()
        self.watch = watch
        self.mark = mark

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        name = getattr(func, "__name__", None)
        if not self.watch.busy and (name in _RAW_VALUE or name in _RAW_POINTER):
            for a in tree_leaves((args, kwargs)):
                if isinstance(a, torch.Tensor):
                    for h in self.watch.hits(a):
                        self.watch.escaped = True
                        if not self.mark or h.group is None:
                            continue
                        if name in _RAW_VALUE:
                            h.group.read = True
                        else:
                            h.group.pointer = True
        return func(*args, **kwargs)


# ---- outputs and ablation


def _fingerprint(out: object) -> tuple[str, ...]:
    def leaves(x: object) -> Iterator[str]:
        if isinstance(x, torch.Tensor):
            yield digest(x.detach())
        elif isinstance(x, tuple):
            for y in x:
                yield from leaves(y)
        else:
            raise ReachError(
                f"run must return a tensor or a (nested) tuple of tensors, got {type(x).__name__}",
                hint="return only the tensors whose bits define the output",
            )

    return tuple(leaves(out))


def _int_view(t: torch.Tensor) -> torch.Tensor:
    v = t.detach()
    if v.is_complex():
        v = torch.view_as_real(v)
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return v.view(ints[v.element_size()])


def _flip(t: torch.Tensor) -> None:
    """Invert every bit of ``t`` in place (its own inverse: applying it twice restores)."""
    with torch.no_grad():
        _int_view(t).bitwise_not_()  # bool too: every raw byte, not just 0/1


Outcome = Literal["changed", "same", "raised"]


def _forward(watch: _Watch, run: Callable[[], Output]) -> tuple[str, ...]:
    watch.dirty = True
    with _RawMode(watch, mark=False), _Guard(watch):
        out = run()
    return _fingerprint(out)


def _outcome(watch: _Watch, run: Callable[[], Output], base: tuple[str, ...]) -> Outcome:
    """Run under the write guard; a forward that raises (other than arah's refusals) is
    ``raised``."""
    try:
        return "changed" if _forward(watch, run) != base else "same"
    except ReachError:
        raise
    except Exception:
        return "raised"


def _ablate_zero(watch: _Watch, g: _Group, run: Callable[[], Output], base: Any) -> Outcome:
    assert g.held.copy is not None
    try:
        with torch.no_grad():
            g.held.tensor.zero_()
        return _outcome(watch, run, base)
    finally:
        _write_values(g.held.tensor, g.held.copy)


def _ablate_flip(
    watch: _Watch, groups: Sequence[_Group], run: Callable[[], Output], base: Any
) -> Outcome:
    done: list[_Group] = []
    try:
        for g in groups:
            _flip(g.held.tensor)
            done.append(g)
        return _outcome(watch, run, base)
    finally:
        for g in reversed(done):
            _flip(g.held.tensor)


def _check_args(
    model: object,
    run: object,
    ablate: object,
    max_ablations: object,
    deadline: object,
    groups: object,
    allowance: object,
    snapshot_bytes: object,
) -> None:
    if not isinstance(model, nn.Module):
        raise ReachError(f"model must be an nn.Module, got {type(model).__name__}")
    if not callable(run):
        raise ReachError(f"run must be a callable taking no arguments, got {run!r}")
    if type(ablate) is not bool:
        raise ReachError(f"ablate must be a bool, got {ablate!r}")
    if type(max_ablations) is not int or max_ablations < 0:
        raise ReachError(f"max_ablations must be an int >= 0, got {max_ablations!r}")
    if deadline is not None and type(deadline) is not float:
        raise ReachError(f"deadline must be a time.monotonic() float or None, got {deadline!r}")
    if groups is not None and (
        isinstance(groups, str)
        or not isinstance(groups, Sequence)
        or any(type(n) is not str for n in groups)
    ):
        raise ReachError(f"groups must be a sequence of names or None, got {groups!r}")
    if allowance is not None and not isinstance(allowance, ForwardAllowance):
        raise ReachError(f"allowance must have spend() -> bool, got {type(allowance).__name__}")
    if type(snapshot_bytes) is not int or snapshot_bytes < 0:
        raise ReachError(f"snapshot_bytes must be an int >= 0, got {snapshot_bytes!r}")


def trace_reach(
    model: nn.Module,
    run: Callable[[], Output],
    *,
    ablate: bool = True,
    max_ablations: int,
    deadline: float | None = None,
    groups: Sequence[str] | None = None,
    allowance: ForwardAllowance | None = None,
    snapshot_bytes: int = DEFAULT_SNAPSHOT_BYTES,
) -> ReachReport:
    """Trace which of ``model``'s parameters and buffers ``run()`` reads, and with
    ``ablate`` which of those change its output (see the module docstring).

    ``run`` takes no arguments and returns a tensor or a nested tuple of tensors; the
    probe inputs are whatever it feeds the model, digested into ``inputs_digest``. It must
    be a pure forward. ``groups`` limits ablation to these groups (any alias names one);
    the other read groups are ``read_unablated``. ``max_ablations`` caps the forwards
    after the traced one (the determinism check and the blind-spot flip take one each,
    then one or two per group), ``deadline`` is a ``time.monotonic()`` time after which
    none starts, and ``allowance`` is an outside budget consulted per forward.
    ``snapshot_bytes`` bounds the CPU copies kept to restore the model.

    The model comes back byte-identical, or :class:`~arah.errors.ReachError` is raised.
    """
    _check_args(model, run, ablate, max_ablations, deadline, groups, allowance, snapshot_bytes)
    model = _unwrap(model)
    watch = _watch(model, snapshot_bytes)
    try:
        report = _trace(watch, run, ablate, max_ablations, deadline, groups, allowance)
    except BaseException as exc:
        changed = watch.changed(full=True)
        lost = watch.restore() if changed else []
        if lost:
            raise ReachError(
                f"could not restore {lost} after an interrupted trace (no snapshot copy within "
                "snapshot_bytes): the model is NOT as it was",
                code="reach.mutated",
                path=lost[0],
                hint="reload the model",
            ) from exc
        if changed and isinstance(exc, Exception) and not isinstance(exc, ReachError):
            raise ReachError(
                f"run changed {changed} before it raised; restored",
                code="reach.mutated",
                path=changed[0],
            ) from exc
        raise
    if watch.dirty:
        watch.full_check("trace_reach")
    return report


def _trace(
    watch: _Watch,
    run: Callable[[], Output],
    ablate: bool,
    max_ablations: int,
    deadline: float | None,
    names: Sequence[str] | None,
    allowance: ForwardAllowance | None,
) -> ReachReport:
    by_alias = {n: g for g in watch.groups for n in g.names}
    if names is not None:
        unknown = [n for n in names if n not in by_alias]
        if unknown:
            raise ReachError(f"groups names {unknown}, which are not tensors of the model")
    tracer = _ReachMode(watch)
    watch.dirty = True
    with _RawMode(watch, mark=True), tracer:
        base = _fingerprint(run())  # inside the modes: reading an output view is a read
    watch.check("run")
    inputs_digest = tracer.inputs.hexdigest()
    never = [g for g in watch.groups if not g.read and not g.pointer]
    touched = [g for g in watch.groups if g.read or g.pointer]
    if not ablate:
        return ReachReport(
            (),
            (),
            tuple(g.name for g in never),
            inputs_digest,
            _UNABLATED_LABEL,
            pointer_only=tuple(g.name for g in touched if not g.read),
            read_unablated=tuple(g.name for g in touched if g.read),
        )
    chosen = {id(by_alias[n]) for n in names} if names is not None else None
    selected = [g for g in touched if chosen is None or id(g) in chosen]
    flippable = [g for g in never if g.held.tensor.numel()]
    budget = _Budget(max_ablations, deadline, allowance)
    for _ in range((1 + bool(flippable)) if selected or flippable else 0):
        if not budget.spend():
            raise ReachError(
                f"the forward budget (max_ablations={max_ablations}, deadline, allowance) "
                "does not cover the determinism check and the blind-spot flip",
                code="reach.budget",
                hint="raise max_ablations to at least 2, or pass ablate=False",
            )
    if _forward(watch, run) != base:
        raise ReachError(
            "run gave a different output when repeated; ablation needs a bit-deterministic run",
            code="reach.nondeterministic",
            hint="call model.eval() (dropout), seed any randomness inside run, and enable "
            "torch.use_deterministic_algorithms(True)",
        )
    watch.check("the repeated forward")
    if flippable:
        moved = _ablate_flip(watch, flippable, run, base)
        watch.check("the blind-spot flip")
        if moved != "same":
            raise ReachError(
                "the output depends on weights the tracer saw nothing read; the trace has a "
                "blind spot here (a read on another thread, a CUDA graph replay, or a raw "
                "pointer taken before run)",
                code="reach.blind_spot",
                hint="read weights through torch operations in the traced thread, or ablate "
                "the suspect tensors by hand",
            )
    verdict: dict[int, str] = {}
    exhausted = False
    for g in selected:
        outcomes: list[Outcome] = []
        steps = 2 if g.held.copy is not None else 1
        for step in range(steps):
            if not budget.spend():
                exhausted = True
                break
            if step == 0 and g.held.copy is not None:
                outcomes.append(_ablate_zero(watch, g, run, base))
            else:
                outcomes.append(_ablate_flip(watch, [g], run, base))
            watch.check("an ablated forward")
            if outcomes[-1] == "changed":
                break
        if "changed" in outcomes:
            verdict[id(g)] = "reached"
        elif exhausted:
            verdict[id(g)] = "read_unablated"
        elif "raised" in outcomes:
            verdict[id(g)] = "error"
        else:
            verdict[id(g)] = "read_without_effect" if g.read else "pointer_only"
        if exhausted:
            break

    def of(kind: str) -> tuple[str, ...]:
        def default(g: _Group) -> str:
            return "read_unablated" if g.read else "pointer_only"

        return tuple(g.name for g in touched if verdict.get(id(g), default(g)) == kind)

    unablated = of("read_unablated")
    label = MEASURED_LABEL
    if unablated:
        why = "the forward budget ran out" if exhausted else "outside groups="
        label = f"{MEASURED_LABEL}; {len(unablated)} read groups not ablated ({why})"
    return ReachReport(
        of("reached"),
        of("read_without_effect"),
        tuple(g.name for g in never),
        inputs_digest,
        label,
        pointer_only=of("pointer_only"),
        read_unablated=unablated,
        error=of("error"),
    )
