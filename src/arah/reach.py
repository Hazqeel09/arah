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
  equality (so ``self.n += 1`` and ``self.train()`` are seen), and every list, tuple,
  dict or set reachable from a plain attribute, by a bounded deep image: scalars,
  ``None`` and strings by value, tensors and mutable containers by identity, plus a
  shallow copy of each mutable container to restore it from. So ``self.cnt[0] += 1``,
  ``self.d["n"] = ...`` and ``self.t.append(...)`` are seen. A container holding anything
  else (an arbitrary object) is refused up front with ``reach.unsupported_state``, and so
  is one nested deeper than 16 or holding more than 100 000 items. torch's own module
  attributes (hook dicts and the like) are compared by identity only;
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
   after the forward if the escape went through the traced thread. Otherwise, after an
   ablation forward, it is caught by the per-ablation check: one batched hash of every
   small tensor, the ablated groups, and ``_LARGE_SAMPLE`` (4) large tensors drawn by a
   generator seeded with the probe digest plus the forward index, so the draw is
   reproducible (the count is recorded as ``ReachReport.large_sample``). Failing both,
   it is caught by the final full check. Each check restores the model and raises.

*Behaviour drift.* A write that reverts itself before any check runs, or state outside
the snapshot (a closure, a global, a numpy view taken before tracing), can still change
what an ablation forward computes. So the unablated baseline is re-run every
``sandwich_every`` ablation forwards (default 16, recorded in the report) and once at the
end. Its output must equal the first baseline bit for bit; the repeat forward requires
bit-identity, so the declared tolerance is zero. On a mismatch the baseline is run twice
more, because one sample can differ by luck under GPU nondeterminism. If the two
disagree with each other, or both match the first baseline, the run is nondeterministic
(``reach.nondeterministic``). Only a confirmed, stable baseline that differs from the
first raises ``reach.drift``, naming the forwards between which it happened.

*Determinism is required.* Every verdict compares outputs bit for bit, so ``run`` must be
deterministic. Use ``model.eval()``, seed any randomness inside ``run``, and pass
``deterministic=True``, which runs under ``torch.use_deterministic_algorithms(True)``
and restores the previous setting on every exit. On CUDA it also requires
``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (or ``:16:8``), which must be set before CUDA
initialises; without it the call is refused up front. **No report survives a net change or a
behaviour drift between baseline checks.**

*The remaining blind spot, exactly:*

* a write, a read and a revert of a watched tensor inside one forward, invisible to
  ATen (through a raw pointer or a view taken before tracing);
* a change that reverts within one sandwich interval without changing the baseline
  output at either end of that interval, and without being in a small tensor, an ablated
  group or the large sample at a per-ablation check;
* a real state change that reverts before the two confirmation baselines run: it looks
  exactly like nondeterminism and is reported as ``reach.nondeterministic``.

The verdicts of the ablations inside such an interval may then be wrong. When all L
watched tensors are large (above 1 MiB), a self-reverting write to one of them that is
not in the ablated group is caught by the per-ablation check after a given forward with
probability about 4/L. Otherwise it is caught only by the sandwich, and only if it
changes the baseline output. Small tensors are hashed every time, so for them the
window is a single forward.

*Plain-data containers* are compared cheaply after each forward. Each attribute's object
and each mutable container's items are checked by identity, in order (one C-level scan,
about 0.7 ms for 90 000 items). Only a container that fails that check is deep-compared.
This is exact: scalars and tuples are immutable, so a container whose items are the
same objects, recursively through its mutable children (each checked the same way),
holds the same values. An item replaced by an equal but distinct object fails the
identity scan, but the deep comparison then finds no change. Key order is part of a
dict's image, so reordering a dict's keys counts as a change; this is deliberate and
conservative.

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
forwards themselves plus one batched hash per ablation forward; still one full pass, at
the end. The baseline re-run every 16 ablation forwards added 6.6% on 300 groups. The
blind-spot flip check digests every flipped never-read group once.
"""

from __future__ import annotations

import hashlib
import math
import operator
import os
import random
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
    "SANDWICH_EVERY",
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
    sandwich_every: int = 0
    """Ablation forwards between baseline re-runs (0: no ablation ran)."""
    large_sample: int = 0
    """Large tensors re-hashed after each ablation forward (see :class:`_Sandwich`)."""
    group_depth: int | None = None
    """Hierarchical module prefix depth used for grouped ablation (None: per-tensor)."""

    def __post_init__(self) -> None:
        for name in ("sandwich_every", "large_sample"):
            v = getattr(self, name)
            if type(v) is not int or v < 0:
                raise ReachError(f"ReachReport.{name} must be an int >= 0, got {v!r}")
        if self.group_depth is not None and (
            type(self.group_depth) is not int or self.group_depth < 1
        ):
            raise ReachError(
                f"ReachReport.group_depth must be an int >= 1 or None, got {self.group_depth!r}"
            )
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

    def spend_integrity(self) -> bool:
        """Check ``deadline`` and external ``allowance`` for internal integrity forwards
        (determinism repeat & blind-spot flip) without deducting from ``max_ablations``."""
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return False
        return not (self.allowance is not None and not self.allowance.spend())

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

_LARGE_SAMPLE = 4
"""Large tensors re-hashed after each ablation forward (drawn from the probe digest)."""

SANDWICH_EVERY = 16
"""Default number of ablation forwards between two re-runs of the unablated baseline."""

_DETERMINISM_HINT = (
    "pass deterministic=True (torch.use_deterministic_algorithms(True); on CUDA also set "
    "CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialises), call model.eval() "
    "(dropout), and seed any randomness inside run"
)
_CUBLAS_CONFIGS = (":4096:8", ":16:8")

_SCALARS = (int, float, bool, str, type(None))
_CONTAINERS = (list, tuple, dict, set, frozenset)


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


_FREEZE_DEPTH = 16
_FREEZE_ITEMS = 100_000
"""Bounds on the containers reachable from one module attribute (refused beyond them)."""

Box = list[Any] | dict[Any, Any] | set[Any]


def _freeze(
    v: object,
    path: str,
    *,
    hold: Callable[[str, torch.Tensor], object] | None,
    boxes: list[tuple[Box, Box]] | None,
    budget: list[int],
    depth: int = 0,
) -> object:
    """A comparable image of ``v``: scalars by value, tensors and mutable containers by
    identity plus (recursively) their contents. Snapshotting (``boxes`` given) records each
    mutable container with a shallow copy so it can be restored; anything that is not a
    scalar, ``None``, a string, a tensor or a list/tuple/dict/set of those is refused."""
    budget[0] -= 1
    if budget[0] < 0 or depth > _FREEZE_DEPTH:
        raise ReachError(
            f"{path} holds more than {_FREEZE_ITEMS} items or nests deeper than "
            f"{_FREEZE_DEPTH}; reach tracing cannot snapshot it",
            code="reach.unsupported_state",
            path=path,
            hint="move large Python state off the model, or trace a model without it",
        )
    if v is None or isinstance(v, bool | int | str):
        return (type(v).__name__, v)
    if isinstance(v, float):
        return ("float", v.hex())
    if isinstance(v, torch.Tensor):
        if hold is not None:
            hold(path, v)
        return ("tensor", id(v))

    def sub(x: object, p: str) -> object:
        return _freeze(x, p, hold=hold, boxes=boxes, budget=budget, depth=depth + 1)

    if isinstance(v, list):
        if boxes is not None:
            boxes.append((v, list(v)))
        return ("list", id(v), tuple(sub(x, f"{path}[{i}]") for i, x in enumerate(v)))
    if isinstance(v, tuple):
        return ("tuple", tuple(sub(x, f"{path}[{i}]") for i, x in enumerate(v)))
    if isinstance(v, dict):
        if boxes is not None:
            boxes.append((v, dict(v)))
        return (
            "dict",
            id(v),
            tuple((sub(k, f"{path} key"), sub(x, f"{path}[{k!r}]")) for k, x in v.items()),
        )
    if isinstance(v, set | frozenset):
        if isinstance(v, set) and boxes is not None:
            boxes.append((v, set(v)))
        items = sorted((sub(x, f"{path} item") for x in v), key=repr)
        return ("set", id(v) if isinstance(v, set) else 0, tuple(items))
    raise ReachError(
        f"{path} is a container holding a {type(v).__name__}; reach tracing snapshots only "
        "scalars, None, strings, tensors and lists, tuples, dicts and sets of them",
        code="reach.unsupported_state",
        path=path,
        hint="keep helper objects off the module (or in a registered submodule), or trace "
        "a model whose Python state is plain data",
    )


def _same_box(box: Box, copy: Box) -> bool:
    """Whether a mutable container still holds exactly the objects of its copy (identity,
    in order). Sets are not ordered, so they always take the slow path."""
    if isinstance(box, list) and isinstance(copy, list):
        return len(box) == len(copy) and all(map(operator.is_, box, copy))
    if isinstance(box, dict) and isinstance(copy, dict):
        return (
            len(box) == len(copy)
            and all(map(operator.is_, box.keys(), copy.keys()))
            and all(map(operator.is_, box.values(), copy.values()))
        )
    return False


@dataclass
class _Frozen:
    """A plain-data attribute of a module (list/tuple/dict/set) and its frozen image."""

    name: str
    owner: dict[str, Any]
    key: str
    value: object
    """The attribute's object when the snapshot was taken."""
    image: object


@dataclass
class _Watch:
    groups: list[_Group] = field(default_factory=list)
    held: list[_Held] = field(default_factory=list)
    modules: list[tuple[str, dict[str, Any], dict[str, Any]]] = field(default_factory=list)
    """(label, ``vars(mod)``, a shallow copy): attribute keys, identities, scalar values."""
    dicts: list[tuple[str, dict[str, Any], list[tuple[str, Any]]]] = field(default_factory=list)
    """``_parameters`` / ``_buffers`` / ``_modules`` of every module, items in order."""
    frozen: list[_Frozen] = field(default_factory=list)
    """Plain-data containers reachable from module attributes, compared by image."""
    boxes: list[tuple[int, Box, Box]] = field(default_factory=list)
    """Every mutable container among them: the index of its ``frozen`` entry, the
    container, and a shallow copy to compare and restore it from."""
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
        suspect = {
            i for i, f in enumerate(self.frozen) if f.owner.get(f.key, _MISSING) is not f.value
        }
        suspect.update(i for i, box, copy in self.boxes if not _same_box(box, copy))
        for i in sorted(suspect):
            f = self.frozen[i]
            v = f.owner.get(f.key, _MISSING)
            if v is _MISSING:
                continue  # reported with the module's attributes
            try:
                image = _freeze(v, f.name, hold=None, boxes=None, budget=[_FREEZE_ITEMS])
            except ReachError:
                image = _MISSING  # now holds something unsupported: changed
            if image != f.image:
                out.append(f.name)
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
        for _, d, entries in self.dicts:
            d.clear()
            d.update(entries)
        for _, box, copy in self.boxes:
            if isinstance(box, list) and isinstance(copy, list):
                box[:] = copy
            elif isinstance(box, dict | set):
                box.clear()
                box.update(copy)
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

    def ablation_check(self, where: str, ablated: Sequence[_Group], seed: str) -> None:
        """After an ablation forward (its groups already restored): the cheap check, then one
        batched hash of every small tensor, the ablated groups, and a sample of
        ``_LARGE_SAMPLE`` large tensors drawn reproducibly from ``seed`` (the probe digest plus
        the forward index). A write that the
        forward made and a later forward reverts is caught here, one forward later at most
        for small tensors."""
        self.check(where)
        large = [h for h in self.held if not h.small]
        sample = random.Random(seed).sample(large, min(_LARGE_SAMPLE, len(large)))
        suspects = [g.held for g in ablated if not g.held.small] + sample
        if _batch_digest(self.held) != self.batch or not all(_same(h) for h in suspects):
            changed = self.changed(full=True)
            self._raise(where, changed or [h.name for h in suspects])


_MISSING = object()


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

    internals = frozenset(vars(nn.Module())) | _MODULE_INTERNALS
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
            if k in internals or k.startswith("_arah") or not isinstance(v, _CONTAINERS):
                continue
            found: list[tuple[Box, Box]] = []
            image = _freeze(v, f"{label}{k}", hold=hold, boxes=found, budget=[_FREEZE_ITEMS])
            w.boxes.extend((len(w.frozen), box, copy) for box, copy in found)
            w.frozen.append(_Frozen(f"{label}{k}", mod.__dict__, k, v, image))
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


def _ablate_zero_many(
    watch: _Watch, groups: Sequence[_Group], run: Callable[[], Output], base: Any
) -> Outcome:
    done: list[_Group] = []
    try:
        with torch.no_grad():
            for g in groups:
                assert g.held.copy is not None
                g.held.tensor.zero_()
                done.append(g)
        return _outcome(watch, run, base)
    finally:
        for g in reversed(done):
            assert g.held.copy is not None
            _write_values(g.held.tensor, g.held.copy)


def _module_bucket_key(name: str, group_depth: int) -> str:
    """Group canonical tensor name under its module prefix up to ``group_depth`` components."""
    parts = name.split(".")
    if len(parts) <= 1:
        return name
    return ".".join(parts[: min(group_depth, len(parts) - 1)])


def _is_covered_by(sub: _Layout, sup: _Layout) -> bool:
    """Whether every byte covered by ``sub`` is already contained in ``sup``."""
    if sub.key != sup.key:
        return False
    if sup.dense and sup.lo <= sub.lo and sub.hi <= sup.hi:
        return True
    return sub.base == sup.base and sub.dims == sup.dims and sub.itemsize == sup.itemsize


def _flip_batches(groups: Sequence[_Group]) -> list[list[_Group]]:
    """Deduplicate covered view aliases and partition ``groups`` into minimal storage-disjoint
    batches so no two simultaneously bit-flipped tensors share storage bytes and cancel out."""
    nonempty = [g for g in groups if g.held.tensor.numel() > 0]
    if not nonempty:
        return []
    # Process dense / larger-span views first so superset tensors cover subset/reshaped views
    ordered = sorted(
        enumerate(nonempty),
        key=lambda item: (
            -(1 if (item[1].held.layout is not None and item[1].held.layout.dense) else 0),
            -(
                (item[1].held.layout.hi - item[1].held.layout.lo)
                if item[1].held.layout is not None
                else 0
            ),
            item[0],
        ),
    )
    accepted: list[_Group] = []
    for _, g in ordered:
        lay = g.held.layout
        if lay is not None and any(
            a.held.layout is not None and _is_covered_by(lay, a.held.layout) for a in accepted
        ):
            continue
        accepted.append(g)

    batches: list[list[_Group]] = []
    for g in accepted:
        lay = g.held.layout
        placed = False
        for batch in batches:
            if lay is None or not any(
                b.held.layout is not None and _overlaps(lay, b.held.layout) for b in batch
            ):
                batch.append(g)
                placed = True
                break
        if not placed:
            batches.append([g])
    return batches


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
    sandwich_every: object,
    group_depth: object,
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
    if type(sandwich_every) is not int or sandwich_every < 1:
        raise ReachError(f"sandwich_every must be an int >= 1, got {sandwich_every!r}")
    if group_depth is not None and (type(group_depth) is not int or group_depth < 1):
        raise ReachError(f"group_depth must be an int >= 1 or None, got {group_depth!r}")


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
    sandwich_every: int = SANDWICH_EVERY,
    deterministic: bool = False,
    group_depth: int | None = None,
) -> ReachReport:
    """Trace which of ``model``'s parameters and buffers ``run()`` reads, and with
    ``ablate`` which of those change its output (see the module docstring).

    ``run`` takes no arguments and returns a tensor or a nested tuple of tensors; the
    probe inputs are whatever it feeds the model, digested into ``inputs_digest``. It must
    be a pure forward. ``groups`` limits ablation to these groups (any alias names one);
    the other read groups are ``read_unablated``. ``max_ablations`` caps the group ablation
    forwards (the internal determinism check, blind-spot flip, and sandwich baseline re-runs
    are integrity checks NOT deducted from ``max_ablations``; ``deadline`` and ``allowance``
    still bound all post-trace forwards). ``group_depth`` optionally groups tensors by their
    dotted module prefix up to depth ``group_depth`` so large multi-thousand-tensor models
    can be ablated hierarchically at the block/module level. ``snapshot_bytes`` bounds the
    CPU copies kept to restore the model. ``sandwich_every`` is the number of ablation
    forwards between re-runs of the unablated baseline (also re-run once at the end).

    **Determinism.** Ablation compares outputs bit for bit, so ``run`` must be
    deterministic: the repeat forward and every baseline re-run check it, and a mismatch
    is ``reach.nondeterministic`` (``reach.drift`` only when a confirmed, stable baseline
    differs from the first). ``deterministic=True`` runs everything under
    ``torch.use_deterministic_algorithms(True)`` and restores the previous setting on every
    exit. When a watched tensor is on CUDA it also requires ``CUBLAS_WORKSPACE_CONFIG`` to
    be ``:4096:8`` or ``:16:8``, which must be set before CUDA initialises, and refuses
    up front otherwise.

    The model comes back byte-identical, or :class:`~arah.errors.ReachError` is raised.
    """
    _check_args(
        model,
        run,
        ablate,
        max_ablations,
        deadline,
        groups,
        allowance,
        snapshot_bytes,
        sandwich_every,
        group_depth,
    )
    if type(deterministic) is not bool:
        raise ReachError(f"deterministic must be a bool, got {deterministic!r}")
    model = _unwrap(model)
    watch = _watch(model, snapshot_bytes)
    if deterministic:
        _check_cublas(watch)
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    if deterministic:
        torch.use_deterministic_algorithms(True)
    try:
        return _trace_restoring(
            watch,
            run,
            ablate,
            max_ablations,
            deadline,
            groups,
            allowance,
            sandwich_every,
            group_depth,
        )
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def _check_cublas(watch: _Watch) -> None:
    if not any(h.tensor.device.type == "cuda" for h in watch.held):
        return
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value not in _CUBLAS_CONFIGS:
        raise ReachError(
            f"deterministic=True on CUDA needs CUBLAS_WORKSPACE_CONFIG set to one of "
            f"{list(_CUBLAS_CONFIGS)}, got {value!r}",
            code="reach.nondeterministic",
            hint="set CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA "
            "initialises (before the first CUDA call of the process)",
        )


def _trace_restoring(
    watch: _Watch,
    run: Callable[[], Output],
    ablate: bool,
    max_ablations: int,
    deadline: float | None,
    groups: Sequence[str] | None,
    allowance: ForwardAllowance | None,
    sandwich_every: int,
    group_depth: int | None,
) -> ReachReport:
    try:
        report = _trace(
            watch,
            run,
            ablate,
            max_ablations,
            deadline,
            groups,
            allowance,
            sandwich_every,
            group_depth,
        )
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
    sandwich_every: int,
    group_depth: int | None,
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
            group_depth=group_depth,
        )
    chosen = {id(by_alias[n]) for n in names} if names is not None else None
    selected = [g for g in touched if chosen is None or id(g) in chosen]
    flippable = [g for g in never if g.held.tensor.numel()]
    flippable_batches = _flip_batches(flippable)
    budget = _Budget(max_ablations, deadline, allowance)
    # Determinism repeat & blind-spot flip are internal integrity checks: bound them by
    # deadline and external allowance without deducting them from max_ablations.
    for _ in range((1 + len(flippable_batches)) if selected or flippable_batches else 0):
        if not budget.spend_integrity():
            raise ReachError(
                "the forward budget (deadline, allowance) does not cover the determinism "
                "check and the blind-spot flip",
                code="reach.budget",
                hint="raise allowance / extend deadline, or pass ablate=False",
            )
    if _forward(watch, run) != base:
        raise ReachError(
            "run gave a different output when repeated; ablation needs a bit-deterministic run",
            code="reach.nondeterministic",
            hint=_DETERMINISM_HINT,
        )
    watch.check("the repeated forward")
    sandwich = _Sandwich(watch, run, base, sandwich_every, inputs_digest)
    for f_batch in flippable_batches:
        moved = _ablate_flip(watch, f_batch, run, base)
        sandwich.after("the blind-spot flip", flippable)
        if moved != "same":
            raise ReachError(
                "the output depends on weights the tracer saw nothing read; the trace has a "
                "blind spot here (a read on another thread, a CUDA graph replay, or a raw "
                "pointer taken before run)",
                code="reach.blind_spot",
                hint="read weights through torch operations in the traced thread, or ablate "
                "the suspect tensors by hand",
            )

    if group_depth is None:
        buckets: list[tuple[str, list[_Group]]] = [(g.name, [g]) for g in selected]
    else:
        grouped: dict[str, list[_Group]] = {}
        for g in selected:
            bkey = _module_bucket_key(g.name, group_depth)
            grouped.setdefault(bkey, []).append(g)
        buckets = list(grouped.items())

    verdict: dict[int, str] = {}
    exhausted = False
    for label_key, members in buckets:
        outcomes: list[Outcome] = []
        all_have_copy = all(g.held.copy is not None for g in members)
        if all_have_copy:
            if not budget.spend():
                exhausted = True
            else:
                outcomes.append(_ablate_zero_many(watch, members, run, base))
                sandwich.after(f"the ablation of {label_key}", members)
        if not exhausted and "changed" not in outcomes:
            # Partition members into storage-disjoint flip batches so view aliases never cancel out
            member_flip_batches = _flip_batches(members)
            if not member_flip_batches:
                # All members are empty tensors: keep single no-op flip flow
                if not budget.spend():
                    exhausted = True
                else:
                    outcomes.append(_ablate_flip(watch, members, run, base))
                    sandwich.after(f"the ablation of {label_key}", members)
            else:
                for flip_batch in member_flip_batches:
                    if not budget.spend():
                        exhausted = True
                        break
                    outcomes.append(_ablate_flip(watch, flip_batch, run, base))
                    sandwich.after(f"the ablation of {label_key}", members)
                    if outcomes[-1] == "changed":
                        break
        for g in members:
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
    sandwich.finish()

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
        sandwich_every=sandwich_every,
        large_sample=min(_LARGE_SAMPLE, sum(not h.small for h in watch.held)),
        group_depth=group_depth,
    )


@dataclass
class _Sandwich:
    """Checks after every ablation forward, and re-runs of the unablated baseline.

    Each ablation forward is followed by :meth:`_Watch.ablation_check`. Every ``every``
    ablation forwards, and once at the end, the unablated forward is run again. Its output
    must equal the first baseline bit for bit (the tolerance the repeat forward measured
    is zero), or ``reach.drift`` names the forwards between which behaviour changed.
    """

    watch: _Watch
    run: Callable[[], Output]
    base: tuple[str, ...]
    every: int
    seed: str
    forward: int = 2
    """Forwards run so far: the traced one and the repeat."""
    last_good: int = 2
    since: int = 0

    def after(self, where: str, ablated: Sequence[_Group]) -> None:
        self.forward += 1
        self.watch.ablation_check(where, ablated, f"{self.seed}:{self.forward}")
        self.since += 1
        if self.since >= self.every:
            self.baseline()

    def baseline(self) -> None:
        self.forward += 1
        out = _forward(self.watch, self.run)
        self.watch.check("a baseline re-run")
        if out != self.base:
            again = []
            for _ in range(2):  # one sample can match or miss by luck: confirm it
                self.forward += 1
                again.append(_forward(self.watch, self.run))
                self.watch.check("a baseline confirmation")
            if again[0] != again[1] or again[0] == self.base:
                raise ReachError(
                    f"the unablated output varied between re-runs (forwards "
                    f"{self.forward - 2} to {self.forward}): run is not deterministic, so "
                    "ablation verdicts cannot be trusted",
                    code="reach.nondeterministic",
                    hint=_DETERMINISM_HINT,
                )
            raise ReachError(
                f"the unablated output drifted between forward {self.last_good} (its last "
                f"match) and forward {self.forward}: state outside the snapshot (a closure, "
                "a global, a view taken before tracing) changed behaviour, so every verdict "
                "in that interval is untrustworthy",
                code="reach.drift",
                hint="make run and the model stateless across calls, then trace again",
            )
        self.last_good = self.forward
        self.since = 0

    def finish(self) -> None:
        if self.since:
            self.baseline()
