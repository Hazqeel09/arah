"""Reach tracing: which weights a forward pass reads, and which of those change its output.

:func:`trace_reach` runs ``run()`` once under a scoped tracer and sorts every registered
parameter and buffer of ``model`` (tied tensors are one group, named by their first name)
into three classes:

* ``never_read``: no operation read its values;
* ``diagnostic_only``: read, but zeroing it *and* flipping every bit of it each leave the
  output bit-identical (a logging-only buffer, a module whose output is discarded);
* ``reached``: read, and some ablation changes the output (or makes ``run`` raise).

The result is about *these inputs* only: a weight read only under some inputs (a
data-dependent branch) is ``never_read`` for a probe set that does not take that branch.
So every :class:`ReachReport` carries ``inputs_digest``, the digest of the probe set, and
the label ``"measured on these inputs"``; it is never a universal claim.

**Mechanism.** Two modes are pushed for the traced call only (``with``; nothing is
installed at import and nothing global stays behind):

* a ``TorchDispatchMode`` sees every ATen operation below autograd, so it catches
  functional calls (``F.linear(x, self.weight)``), reads through ``.data``, ``.detach()``
  and views, buffers, tied weights, TorchScript, and ``torch.compile``: Dynamo skips its
  frames while a dispatch mode is on the stack (``torch/_dynamo/convert_frame.py``,
  ``any_torch_dispatch_mode_on_stack``), so compiled code runs eagerly and is traced. A
  tensor argument is matched to a weight by *storage and byte range*, not object
  identity, so a view, an alias and a weight packed into a shared flat buffer resolve to
  exactly the weights whose bytes they cover. View operations (``OpOverload.is_view``)
  and ops that read only metadata (``zeros_like``, ``new_empty``, ...) are not reads;
  ``.shape``, ``.size()`` and ``.dtype`` never reach the dispatcher. An op that writes a
  weight (its schema marks the argument ``Tensor(a!)``) is refused.
* a companion ``TorchFunctionMode`` that looks only at the Tensor methods that hand out
  raw values or memory with no ATen op: ``.tolist()``, ``.numpy()``, ``__array__``,
  ``__dlpack__``, ``data_ptr()`` and the storage accessors. Any of these on a weight's
  bytes counts as a read (conservatively: ablation then tells whether it matters).

A ``TorchFunctionMode`` alone was rejected as the main tracer: it reports ``.shape``,
``.size()``, ``zeros_like`` and an unused ``.t()`` as reads. Module forward hooks miss a weight
that another module's forward reads; ``torch.fx`` symbolic tracing follows one static
path and cannot trace a data-dependent branch at all. ``tests/test_reach.py`` shows each.

**Blind spots.** Reads that never pass through Python in the traced thread: reads on
another thread (both modes are thread-local), a custom C++ kernel that takes a raw pointer
obtained *before* the traced call, and CUDA graph replay (it reads captured addresses
with no op dispatched). A graph with the weights compiled in as constants (AOTInductor)
reads no parameter at all, so its parameters are rightly ``never_read``. With
``ablate=True`` the blind spots are not silent: every ``never_read`` weight is bit-flipped
at once and ``run`` is repeated; if the output moves, the trace is refused
(``reach.blind_spot``). With ``ablate=False`` there is no such
check. A weight whose values were copied into a Python object before ``run`` (and are
used from there) is honestly ``never_read``: this forward does not read it.

**Ablation.** With ``ablate`` (the default), ``run`` is first repeated to prove it is
bit-deterministic. Every forward after the traced one runs under a pass-through
dispatch mode, so Dynamo again runs the eager code the tracer saw: a compiled graph with
frozen weights (Inductor ``freezing``) would otherwise ignore the ablation and call every
weight diagnostic-only. Then each read group in turn is zeroed under ``no_grad`` from a CPU
snapshot, as :func:`arah.module._atomic` does, and if the output stays bit-identical it is
also bit-flipped (an involution, so no snapshot is needed): zeroing alone would call an
all-zero weight "diagnostic-only". Values are restored bit-exactly in ``finally`` (also on
``KeyboardInterrupt``); :func:`arah.drift` then reports nothing. ``max_ablations`` bounds
the groups ablated; more read groups than that is refused, never silently truncated.

**Refused.** A ``run`` that writes a parameter or buffer in place (a ``BatchNorm`` in
training mode), replaces one, or is not deterministic (dropout in training mode); meta,
sparse and wrapper-subclass weights. A write the op schema declares (``Tensor(a!)``) is
refused before it happens; one it does not declare is caught after the traced forward by
the tensor version counter, and that one forward's write is not undone.

**Overhead** (CPU, measured; see the task report). On a model with 100 parameter tensors
(50 ``Linear`` layers) tracing alone adds about 2.6 ms, roughly 26 us per traced op pair
(13x a 16-wide forward, 3x a 256-wide one). Ablation costs 3 + (1 or 2 per read group)
extra forwards plus a CPU copy of each read group in turn.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Any

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode, is_traceable_wrapper_subclass
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakTensorKeyDictionary

from arah.errors import ReachError
from arah.module import WeightRecord, _cpu_copy, _groups, _unwrap, _write_values
from arah.tensor_id import digest

__all__ = ["MEASURED_LABEL", "ReachRatio", "ReachReport", "authored_to_inherited", "trace_reach"]

MEASURED_LABEL = "measured on these inputs"
_UNABLATED_LABEL = "read on these inputs (not ablated: every read tensor is listed as reached)"
_INPUTS_VERSION = b"arah-reach-inputs-v1\n"

# Tensor methods that hand out raw values or memory without an ATen op. The companion
# TorchFunctionMode sees them; any of them on a weight's bytes counts as a read.
_RAW_ACCESS = frozenset(
    {
        "tolist",
        "numpy",
        "__array__",
        "__dlpack__",
        "data_ptr",
        "untyped_storage",
        "storage",
        "_typed_storage",
    }
)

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


@dataclass(frozen=True)
class ReachReport:
    """What one probe set reached: three disjoint tuples of qualified names (a tied group
    under its first name, see :func:`arah.aliases`), the probe-set digest and a label that
    says this is a measurement on these inputs, not a universal claim."""

    reached: tuple[str, ...]
    diagnostic_only: tuple[str, ...]
    never_read: tuple[str, ...]
    inputs_digest: str
    label: str = MEASURED_LABEL

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for field in ("reached", "diagnostic_only", "never_read"):
            names = getattr(self, field)
            if type(names) is not tuple or any(type(n) is not str for n in names):
                raise ReachError(f"ReachReport.{field} must be a tuple of str, got {names!r}")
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
    reached: Sequence[str], records: Mapping[str, WeightRecord]
) -> ReachRatio:
    """The CAP.3 authored-to-inherited split of ``reached`` (``ReachReport.reached``),
    counted in elements from each record's recipe spec. ``records`` is
    :func:`arah.records` of the traced model; a reached name it lacks (a plain
    ``nn.Linear`` weight, say) is listed as ``unrecorded`` and not counted."""
    if isinstance(reached, str) or not isinstance(reached, Sequence):
        raise ReachError(f"reached must be a sequence of names, got {type(reached).__name__}")
    if not isinstance(records, Mapping):
        raise ReachError(f"records must be a mapping (arah.records(model)), got {records!r}")
    counts = {"authored": 0, "computed": 0, "imported": 0}
    unrecorded: list[str] = []
    for name in reached:
        if type(name) is not str:
            raise ReachError(f"reached names must be str, got {name!r}")
        rec = records.get(name)
        if rec is None:
            unrecorded.append(name)
            continue
        if not isinstance(rec, WeightRecord):
            raise ReachError(f"records[{name!r}] is not a WeightRecord", path=name)
        counts[rec.origin] += prod(rec.recipe.spec.shape)
    return ReachRatio(counts["authored"], counts["computed"], counts["imported"], tuple(unrecorded))


# ---- the tracer


@dataclass
class _Weight:
    name: str
    tensor: torch.Tensor
    start: int
    end: int
    read: bool = False


def _byte_range(t: torch.Tensor) -> tuple[int, int]:
    size = t.element_size()
    extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
    start = t.storage_offset() * size
    return int(start), int(start + extent * size)


def _storage_key(t: torch.Tensor) -> tuple[str, int]:
    return (str(t.device), t.untyped_storage().data_ptr())


class _ReachMode(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Marks weights whose bytes an ATen op reads; digests tensors that enter from outside."""

    def __init__(self, index: dict[tuple[str, int], list[_Weight]]) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.index = index
        self.inputs = hashlib.sha256(_INPUTS_VERSION)
        self.made: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
        self.ops: dict[Any, _OpInfo] = {}
        self.busy = False
        """Set while this tracer inspects tensors, so :class:`_RawMode` ignores it."""

    def weights(self, t: torch.Tensor) -> list[_Weight]:
        """The weights whose bytes ``t`` covers (by storage and byte range)."""
        if t.layout is not torch.strided or t.device.type == "meta" or t.numel() == 0:
            return []
        hits = self.index.get(_storage_key(t))
        if not hits:
            return []
        start, end = _byte_range(t)
        return [w for w in hits if w.start < end and start < w.end]

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        info = self.ops.get(func)
        if info is None:
            info = self.ops[func] = _op_info(func)
        name = info.name
        self.busy = True
        try:
            source = self._before(func, info, args, kwargs)
        finally:
            self.busy = False
        out = func(*args, **kwargs)
        self.busy = True
        try:
            for o in tree_leaves(out):
                if isinstance(o, torch.Tensor):
                    self.made[o] = True
                    # a factory's output enters like an input, except empty/empty_strided,
                    # whose values are undefined until written
                    if source and not name.startswith("empty"):
                        self._digest_input(o)
        finally:
            self.busy = False
        return out

    def _before(
        self, func: Any, info: _OpInfo, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> bool:
        """Mark reads and writes of weights, digest new inputs; True for a factory (an op
        with no tensor argument)."""
        written = _written(info, args, kwargs)
        reads = info.reads
        source = True
        for a in tree_leaves((args, kwargs)):
            if not isinstance(a, torch.Tensor):
                continue
            source = False
            hits = self.weights(a)
            if hits:
                for w in hits:
                    if any(a is t for t in written):
                        raise ReachError(
                            f"run writes {w.name} in place ({func}); a traced forward must "
                            "leave the weights unchanged (refused before the write)",
                            code="reach.mutates",
                            path=w.name,
                            hint="call model.eval() (BatchNorm running stats) or trace a "
                            "forward that does not update state",
                        )
                    elif reads:
                        w.read = True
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
    """Marks weights handed out raw (``.tolist()``, ``.numpy()``, ``data_ptr()``, ...),
    which never become an ATen op the dispatch tracer could see."""

    def __init__(self, tracer: _ReachMode) -> None:
        super().__init__()
        self.tracer = tracer

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if not self.tracer.busy and getattr(func, "__name__", None) in _RAW_ACCESS:
            for a in tree_leaves((args, kwargs)):
                if isinstance(a, torch.Tensor):
                    for w in self.tracer.weights(a):
                        w.read = True
        return func(*args, **kwargs)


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


def _written(info: _OpInfo, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for i, arg_name in info.writes:
        value = args[i] if i < len(args) else kwargs.get(arg_name)
        out.extend(t for t in tree_leaves(value) if isinstance(t, torch.Tensor))
    return out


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
        if t.dtype is torch.bool:
            t.detach().logical_not_()
        else:
            _int_view(t).bitwise_not_()


class _Eager(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """A pass-through dispatch mode: while it is on the stack Dynamo skips compiled frames,
    so every ablation forward runs the same eager code the tracer saw (a compiled graph
    with weights frozen into it would otherwise ignore the ablation)."""

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        return func(*args, **(kwargs or {}))


def _eager(run: Callable[[], Output]) -> tuple[str, ...]:
    with _Eager():  # type: ignore[no-untyped-call]
        out = run()
    return _fingerprint(out)


def _changes(run: Callable[[], Output], base: tuple[str, ...]) -> bool:
    """Whether ``run`` now gives another output; a forward that raises counts as changed."""
    try:
        return _eager(run) != base
    except ReachError:
        raise  # a malformed output is the caller's error, not an effect of the ablation
    except Exception:  # an ablated weight that breaks the forward is reached
        return True


def _ablate_zero(w: _Weight, run: Callable[[], Output], base: tuple[str, ...]) -> bool:
    snap = _cpu_copy(w.tensor)
    assert snap is not None  # meta weights are refused up front
    try:
        with torch.no_grad():
            w.tensor.zero_()
        return _changes(run, base)
    finally:
        _write_values(w.tensor, snap)


def _ablate_flip(ws: Sequence[_Weight], run: Callable[[], Output], base: tuple[str, ...]) -> bool:
    done: list[_Weight] = []
    try:
        for w in ws:
            _flip(w.tensor)
            done.append(w)
        return _changes(run, base)
    finally:
        for w in reversed(done):
            _flip(w.tensor)


def _index(model: nn.Module) -> tuple[list[_Weight], dict[tuple[str, int], list[_Weight]]]:
    weights: list[_Weight] = []
    index: dict[tuple[str, int], list[_Weight]] = {}
    for g in _groups(model):
        t, name = g.first.tensor, g.names[0]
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
        start, end = _byte_range(t) if t.numel() else (0, 0)
        w = _Weight(name, t, start, end)
        weights.append(w)
        if t.numel():
            index.setdefault(_storage_key(t), []).append(w)
    return weights, index


def _state(weights: Sequence[_Weight]) -> list[tuple[int, int, int, int]]:
    """Identity and version of each weight and of its ``.grad``: a traced forward must
    change neither (no in-place write, no backward into the weights)."""
    out = []
    for w in weights:
        g = w.tensor.grad if isinstance(w.tensor, nn.Parameter) else None
        out.append((id(w.tensor), w.tensor._version, id(g), -1 if g is None else g._version))
    return out


def trace_reach(
    model: nn.Module,
    run: Callable[[], Output],
    *,
    ablate: bool = True,
    max_ablations: int,
) -> ReachReport:
    """Trace which of ``model``'s parameters and buffers ``run()`` reads, and with
    ``ablate`` which of those change its output (see the module docstring).

    ``run`` takes no arguments and returns a tensor or a nested tuple of tensors; the
    probe inputs are whatever it feeds the model, digested into ``inputs_digest``.
    ``run`` must be a pure forward: no in-place update of the model's weights and no
    backward into them. ``max_ablations`` caps the read groups ablated (each costs one or
    two forwards).
    Weights are restored bit-exactly. Raises :class:`~arah.errors.ReachError`.
    """
    if not isinstance(model, nn.Module):
        raise ReachError(f"model must be an nn.Module, got {type(model).__name__}")
    if not callable(run):
        raise ReachError(f"run must be a callable taking no arguments, got {run!r}")
    if type(ablate) is not bool:
        raise ReachError(f"ablate must be a bool, got {ablate!r}")
    if type(max_ablations) is not int or max_ablations < 0:
        raise ReachError(f"max_ablations must be an int >= 0, got {max_ablations!r}")
    model = _unwrap(model)
    weights, index = _index(model)
    before = _state(weights)

    mode = _ReachMode(index)
    with _RawMode(mode), mode:
        out = run()
    base = _fingerprint(out)
    del out
    if _state(weights) != before or [id(w.tensor) for w in _index(model)[0]] != [
        id(w.tensor) for w in weights
    ]:
        raise ReachError(
            "run changed a parameter or buffer (in place or by replacing it) or a parameter's "
            ".grad; a traced forward must leave the weights and their gradients unchanged",
            code="reach.mutates",
            hint="call model.eval() and trace a pure forward (no backward, no optimizer step)",
        )
    read = [w for w in weights if w.read]
    never = [w for w in weights if not w.read]
    inputs_digest = mode.inputs.hexdigest()
    if not ablate:
        return ReachReport(
            tuple(w.name for w in read),
            (),
            tuple(w.name for w in never),
            inputs_digest,
            _UNABLATED_LABEL,
        )
    if len(read) > max_ablations:
        raise ReachError(
            f"{len(read)} tensor groups were read but max_ablations={max_ablations}",
            code="reach.budget",
            hint="raise max_ablations, or pass ablate=False to list every read tensor as reached",
        )
    if _eager(run) != base:
        raise ReachError(
            "run gave a different output when repeated; ablation needs a bit-deterministic run",
            code="reach.nondeterministic",
            hint="call model.eval() (dropout), seed any randomness inside run, and enable "
            "torch.use_deterministic_algorithms(True)",
        )
    flippable = [w for w in never if w.tensor.numel()]
    if flippable and _ablate_flip(flippable, run, base):
        raise ReachError(
            "the output depends on weights the tracer saw nothing read; the trace has a blind "
            "spot here (a read on another thread, a CUDA graph replay, or a raw pointer taken "
            "before run)",
            code="reach.blind_spot",
            hint="read weights through torch operations in the traced thread, or ablate the "
            "suspect tensors by hand",
        )
    reached: list[str] = []
    diagnostic: list[str] = []
    for w in read:
        hit = _ablate_zero(w, run, base) or _ablate_flip([w], run, base)
        (reached if hit else diagnostic).append(w.name)
    return ReachReport(
        tuple(reached), tuple(diagnostic), tuple(w.name for w in never), inputs_digest
    )
