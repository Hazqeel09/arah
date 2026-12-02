"""A restricted pickle walker for donor checkpoints: it interprets opcodes, it never
unpickles.

Why arah has its own walker
---------------------------
``torch.load(weights_only=True)`` is a restricted *unpickler*: it resolves allow-listed
globals to the real functions and calls them. GitHub advisory GHSA-53q9-r3pm-6pq6
(CVE-2025-32434, "torch.load with weights_only=True RCE") reports that loading a model
with ``weights_only=True`` could still reach remote code execution in torch <= 2.5.1; it
was fixed in 2.6.0. Hugging Face's pickle-scanning notes also record custom
``Unpickler`` allow-lists being bypassed. arah therefore never calls ``pickle``,
``torch.load`` or any ``find_class`` on donor data. This module reads the opcode stream
with :func:`pickletools.genops` (which parses arguments and runs nothing) and interprets a
fixed opcode subset itself:

* ``GLOBAL``/``STACK_GLOBAL``/``INST``/``OBJ`` never import: a name on the allow-list maps
  to one of arah's own pure-Python *descriptor builders* (or to an inert data tag), and
  every other name becomes an :class:`Opaque` placeholder;
* ``REDUCE``/``NEWOBJ``/``NEWOBJ_EX`` on a placeholder give an inert
  :class:`OpaqueObject`; a builder only checks its arguments and returns a description
  (:class:`TensorRef`), it never builds a tensor or touches torch's own rebuild code;
* opcodes outside the subset (``EXT*``, text ``PERSID``, out-of-band buffers, unknown
  bytes) raise :class:`~arah.errors.UnsafeFormatError`.

The allow-list compared with torch's
------------------------------------
torch 2.15's ``torch/_weights_only_unpickler.py`` (``_get_allowed_globals``) allows
``collections.OrderedDict``/``Counter``, ``torch.nn.parameter.Parameter``,
``torch.serialization._get_layout``, ``torch.Size``, ``torch.Tensor``, ``torch.device``,
``_codecs.encode``, ``builtins.bytearray``/``set``/``complex``, every dtype, tensor class
and storage class, the quantization schemes, eleven ``torch._utils._rebuild_*`` functions
(including sparse, quantized, meta, wrapper-subclass and numpy rebuilds) and
``torch._tensor._rebuild_from_type_v2``, and calls them. arah resolves far fewer names,
and to its own builders, never to those objects: the dense rebuilds
``_rebuild_tensor_v2``/``_v3``, ``_rebuild_parameter``/``_with_state``,
``collections.OrderedDict``, ``builtins.set``/``frozenset``, and the byte forms
``_codecs.encode``/``builtins.bytes``/``builtins.bytearray`` (how protocols 0-4 pickle
``bytes``/``bytearray``); the dense storage classes and ``torch.storage.UntypedStorage``
are dtype tags and dense dtype names are values, neither callable. Everything else torch
allows (sparse, quantized, meta, subclass, numpy rebuilds, ``Counter``, ``complex``,
``Tensor``/``Parameter``/``Size``/``device`` constructors) is an :class:`Opaque` here:
reported, never run.

Resource accounting
-------------------
One :class:`WalkBudget` bounds a walk. Every opcode, every container slot created or
filled, every memo entry, every builder or placeholder call (charged by the size of its
arguments, each time: a large value reached again through the memo is charged again),
every ``BUILD`` state and every node :func:`iter_tree` visits costs *work units*; every
string or bytes payload and builder output costs *bytes*. Going over either limit raises
:class:`~arah.errors.UnsafeFormatError` with code ``donor.budget``. Memo reads share
objects by reference and never copy. A second ``BUILD`` on one object (torch never writes
one) is refused. Dict keys and set members must be scalars or small tuples of scalars
(at most :attr:`WalkBudget.max_key_chars` characters in all), so nothing deep is hashed.
The finished object graph must be acyclic and at most :attr:`WalkBudget.max_depth` deep.
The interpreter and the tree walk are iterative; paths are parent-linked
(:class:`PathNode`) and rendered only on request.
"""

from __future__ import annotations

import codecs
import enum
import io
import pickletools
import struct
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Literal, cast

import torch

from arah.errors import DonorError, UnsafeFormatError
from arah.recipe.base import MAX_RANK

__all__ = [
    "DEFAULT_BUDGET",
    "Opaque",
    "OpaqueObject",
    "PathNode",
    "PickledOrderedDict",
    "StorageRef",
    "StorageTag",
    "TensorRef",
    "WalkBudget",
    "iter_tree",
    "opaque_names",
    "render_path",
    "show",
    "walk_pickle",
]

MAX_INT_BITS = 1024
MAX_NAME = 1024
MAX_KEY_LEAVES = 64
MAX_KEY_DEPTH = 4
MAX_INDEX = 2**63 - 1

HINT = (
    "the donor pickle uses a construct arah does not read; convert the checkpoint to "
    "safetensors in a sandbox with a trusted torch>=2.6"
)


BASE_UNITS = 8_000_000
"""The work-unit limit before scaling by the archive's entry count."""
UNITS_PER_ENTRY = 100
"""Work units allowed per zip entry a torch archive declares (about one entry per
storage). Work is time only: opcodes, items iterated and tree visits. Measured with one
meter across every phase of a read on checkpoint structures from a 586-entry GPT state
dict to a 60-layer, 160-expert MoE with Adam state (116,894 entries): 63.4 to 64.5 units
per entry. 100 leaves 55% margin. Memory is the separate, fixed ``max_alloc_units``."""
UNITS_PER_PICKLE_BYTE = 1.0
"""Work units per ``data.pkl`` byte walked, for suggesting a budget when one runs out:
measured 0.57 to 0.75 (suggestions add a further 25%)."""
BYTES_PER_PICKLE_BYTE = 0.7
"""Bytes (strings, rendered paths) per ``data.pkl`` byte, for suggestions: measured 0.56
to 0.64."""


def _round_up(n: float) -> int:
    """``n`` rounded up to two significant digits, for suggested budget values."""
    n = max(1, int(n + 0.999999))
    scale = 10 ** max(0, len(str(n)) - 2)
    return int(-(-n // scale) * scale)


@dataclass(frozen=True, slots=True)
class WalkBudget:
    """The resources one donor read may use; pass a larger one explicitly to read a file
    you trust to be bigger. One budget covers every phase of one archive (``data.pkl``,
    ``constants.pkl`` and the tree passes share one meter).

    ``max_units=None`` (the default) means ``max(BASE_UNITS, UNITS_PER_ENTRY x entries)``
    for a torch archive declaring ``entries`` zip entries, and ``BASE_UNITS`` for a bare
    pickle: the budget scales with what the archive declares up front, and a hostile
    pickle cannot raise the entry count without also growing the file (each entry costs
    at least 46 bytes of central directory and 30 of local header).

    Measured charge, one meter per read (structure only; tensor sizes do not matter):

    =============================================  ========  ==========  ==========
    checkpoint structure                           entries   work        alloc
    =============================================  ========  ==========  ==========
    500M GPT-style state dict (48 layers)          586       37 k        2.0 MiB
    the same with Adam state                       2,329     150 k       7.5 MiB
    200-layer model with Adam state                9,625     621 k       30.9 MiB
    60-layer, 160-expert MoE with Adam state       116,894   7.54 M      374 MiB
    =============================================  ========  ==========  ==========

    ``alloc`` charges each object by its measured size, rounded up (the MoE's real
    traced peak is 234 MiB), so the 512 MiB default bounds the walker's own memory on
    hostile input whatever the file declares, and reads the largest measured structure
    with 27% to spare. A larger checkpoint (a Kimi-K2-shaped one with Adam state has
    about 281 thousand entries, roughly 0.9 GiB of alloc) needs an explicit
    ``max_alloc_units`` from a caller who trusts it.
    """

    max_pickle_bytes: int = 64 * 1024 * 1024
    """Largest pickle accepted (``data.pkl`` holds structure only)."""
    max_units: int | None = None
    """Work units (time): opcodes, items iterated (container items, call arguments, each
    call; ``BUILD`` state) and tree nodes visited. ``None``: scaled by entries."""
    max_bytes: int = 128 * 1024 * 1024
    """Bytes materialised: string and bytes payloads, builder outputs, rendered paths."""
    max_memo: int = 1_000_000
    """Most memo entries."""
    max_depth: int = 100
    """Deepest ``MARK`` nesting and deepest object graph."""
    max_key_chars: int = 4096
    """Most characters in one dict key or set member (all its strings together)."""
    max_int_bits: int = MAX_INT_BITS
    """Largest integer, in bits, any number opcode may push."""
    max_entries: int = 2_097_152
    """Most zip entries in a torch archive. A Kimi-K2-shaped checkpoint with Adam state
    has about 281 thousand; this allows 2M (7x)."""
    max_central_directory_bytes: int = 256 * 1024 * 1024
    """Largest zip central directory. torch writes about 70 bytes per entry; 2M entries
    with 128-byte records fit."""
    max_alloc_units: int = 8_388_608
    """Live structure a read may build, in 64-byte units (8,388,608 = 512 MiB): pickle
    objects, memo, tensor descriptors and paths, and zip directory records. Fixed: it does
    not scale with the entry count."""
    max_paths_per_tensor: int = 8
    """Most object-tree paths one tensor may be reached by (tied weights use 2 or 3)."""
    cycles: Literal["opaque", "error"] = "error"
    """How object-graph cycles in non-tensor metadata are handled: ``"error"`` refuses all
    cycles; ``"opaque"`` records non-tensor cyclic back-edges as :class:`OpaqueObject`
    entries while still strictly refusing cycles inside tensor storage/metadata."""

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            v = getattr(self, name)
            if name == "max_units" and v is None:
                continue
            if name == "cycles":
                if type(v) is not str or v not in ("opaque", "error"):
                    raise DonorError(
                        f"WalkBudget.cycles must be 'opaque' or 'error', got {v!r}",
                        code="donor.invalid",
                    )
                continue
            if type(v) is not int or v < 1:
                raise DonorError(f"WalkBudget.{name} must be a positive int, got {v!r}")

    def units_for(self, entries: int) -> int:
        """The work-unit limit for an archive declaring ``entries`` zip entries."""
        if self.max_units is not None:
            return self.max_units
        return max(BASE_UNITS, UNITS_PER_ENTRY * entries)


DEFAULT_BUDGET = WalkBudget()


def show(v: object) -> str:
    """A short, bounded description of a pickle value for error messages: scalars by a
    truncated ``repr``, everything else by type (a hostile value's ``repr`` could be huge
    or recurse too deep)."""
    if isinstance(v, str | bytes):
        return repr(v[:80]) + ("..." if len(v) > 80 else "")
    if isinstance(v, bool | float | type(None)) or (
        type(v) is int and v.bit_length() <= MAX_INT_BITS
    ):
        r = repr(v)
        return r if len(r) <= 80 else f"{r[:77]}..."
    if isinstance(v, Opaque | StorageTag | torch.dtype):
        return repr(v)[:120]
    return f"<{type(v).__name__}>"


def _unsafe(message: str) -> UnsafeFormatError:
    return UnsafeFormatError(message, code="donor.unsafe_format", hint=HINT)


# Bytes charged to ``alloc`` per allocation, so the alloc budget bounds the live memory a
# walk builds. Measured with tracemalloc on CPython 3.13 (64-bit), each rounded up:
# slotted Opaque 56, StorageRef 64, TensorRef 96, OpaqueObject (+ 3 empty containers) 280,
# empty PickledOrderedDict 144 (1-item 400, ~101/entry thereafter), empty dict 64 (1-item
# 224, ~47-61/entry), empty list 56 (1-item 88, ~9/slot), empty set 216 (5-item 728,
# ~84/member), tuple 40 + 8/slot. Strings and bytes use exact ``sys.getsizeof`` (+16 B
# allocator alignment headroom) so UCS-2/UCS-4 strings are never undercharged.
A_SLOT = 8  # a stack or tuple slot (stack slots are refunded when popped)
A_LIST = 64
A_LIST_FIRST = 48  # initial list buffer allocation on first append/extend
A_LIST_SLOT = 10  # list slot plus ~12.5% CPython overallocation
A_TUPLE = 64  # tuple header (40 B) + alignment/GC headroom
A_DICT = 72
A_DICT_FIRST = 160  # initial 8-slot hash table on first insert into an empty dict
A_DICT_ENTRY = 80
A_ODICT = 192  # empty slotted PickledOrderedDict (144 B measured)
A_ODICT_FIRST = 256  # initial hash table + sentinel + first linked node (+256 B measured)
A_ODICT_ENTRY = 128  # OrderedDict entry + linked-list node (~101 B measured)
A_SET = 232
A_SET_MEMBER = 128  # two units: sets keep their table at most 60% full
A_OPAQUE = 80  # slotted Opaque (56 B measured; qualname charged via _buf_alloc)
A_OBJECT = 384  # slotted OpaqueObject + three empty containers (280 B measured)
A_TENSORREF = 128  # slotted TensorRef (96 B measured)
A_STORAGEREF = 96  # slotted StorageRef (64 B measured)
A_NUMBER = 32
ALLOC_UNIT = 64
"""Bytes per alloc unit."""


def _buf_alloc(v: str | bytes) -> int:
    """In-memory size of a ``str`` or ``bytes`` object (O(1) via PEP 393) plus allocator
    alignment headroom."""
    return sys.getsizeof(v) + 16


class _Meter:
    """Charges one read against a :class:`WalkBudget`: ``work`` (time: opcodes, tree
    visits, items iterated), ``alloc`` (live memory built, in bytes) and ``bytes``
    (string payloads and rendered paths)."""

    __slots__ = ("alloc_bytes", "budget", "bytes", "max_units", "units", "walked")

    def __init__(self, budget: WalkBudget, entries: int = 0) -> None:
        self.budget = budget
        self.max_units = budget.units_for(entries)
        self.units = 0
        self.bytes = 0
        self.alloc_bytes = 0
        self.walked = 0  # pickle bytes walked so far (all pickles of this read)

    def work(self, n: int) -> None:
        self.units += n
        if self.units > self.max_units:
            raise self._over("units", self.max_units, UNITS_PER_PICKLE_BYTE)

    def data(self, n: int) -> None:
        self.bytes += n
        if self.bytes > self.budget.max_bytes:
            raise self._over("bytes", self.budget.max_bytes, BYTES_PER_PICKLE_BYTE)

    def alloc(self, nbytes: int) -> None:
        self.alloc_bytes += nbytes
        limit = self.budget.max_alloc_units * ALLOC_UNIT
        if self.alloc_bytes > limit:
            # Never suggest a numeric max_alloc_units: live structure is memory.
            raise UnsafeFormatError(
                f"the donor read builds more than {self.budget.max_alloc_units} alloc units "
                f"({limit} bytes) of live structure after {self.walked} bytes of pickle",
                code="donor.budget",
                hint=(
                    "do not raise max_alloc_units for untrusted files; for a trusted very "
                    "large checkpoint, pass WalkBudget(max_alloc_units=...)"
                ),
            )

    def _over(self, what: str, limit: int, rate: float) -> UnsafeFormatError:
        noun = "work units (opcodes, items iterated, tree nodes)"
        if what == "bytes":
            noun = "bytes of strings and paths"
        message = f"the donor read needs more than {limit} {noun}"
        if self.walked == 0:
            return UnsafeFormatError(
                message,
                code="donor.budget",
                hint=(
                    f"do not raise max_{what} for untrusted files; for a trusted very large "
                    f"checkpoint, pass WalkBudget(max_{what}=...)"
                ),
            )
        # What a real checkpoint needs for the pickle bytes walked so far, from the
        # measured rate (never from the declared pickle size, which padding inflates).
        need = _round_up(max(rate * self.walked * 1.25, 1))
        if need > limit:
            return UnsafeFormatError(
                f"{message}; real checkpoints with {self.walked} bytes of pickle need up to {need}",
                code="donor.budget",
                hint=f"if you trust this file, pass WalkBudget(max_{what}={need:_})",
            )
        return UnsafeFormatError(
            f"{message}, more than real checkpoints with {self.walked} bytes of pickle "
            f"need (up to {need}, measured): the pickle multiplies work, as hostile files do",
            code="donor.budget",
            hint="do not raise the budget for this file unless you know why it is so costly",
        )

    def value(self, v: object) -> None:
        """Charge the time to look at one argument: its slot plus its shallow size."""
        if isinstance(v, str | bytes):
            self.work(1)
        elif isinstance(v, list | tuple | dict | set | frozenset):
            self.work(1 + len(v))
        elif isinstance(v, OpaqueObject):
            self.work(1 + len(v.args) + len(v.items) + len(v.listitems))
        else:
            self.work(1)


# --------------------------------------------------------------------------- values


@dataclass(frozen=True, slots=True)
class Opaque:
    """A global the pickle names that arah does not resolve: never imported or called."""

    module: str
    name: str
    qualname: str = field(default="", compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.qualname:
            object.__setattr__(self, "qualname", f"{self.module}.{self.name}")


@dataclass(eq=False, slots=True)
class OpaqueObject:
    """What a pickle would have built by calling an :class:`Opaque` (or another
    :class:`OpaqueObject`); an inert record of the call. ``state`` is what ``BUILD`` gave
    it (``None`` if nothing), ``items``/``listitems`` what ``SETITEM(S)``/``APPEND(S)``
    added (dict and list subclasses pickle their contents that way)."""

    name: str
    args: tuple[Any, ...]
    kwargs: dict[Any, Any] = field(default_factory=dict)
    state: Any = None
    items: dict[Any, Any] = field(default_factory=dict)
    listitems: list[Any] = field(default_factory=list)
    built: bool = field(default=False, repr=False)
    _called_name: str | None = field(default=None, init=False, repr=False)


class PickledOrderedDict(OrderedDict[Any, Any]):
    """A ``collections.OrderedDict`` from the pickle; ``pickle_state`` holds what ``BUILD``
    gave it (a state dict's ``_metadata``, for example), ``None`` if nothing."""

    __slots__ = ("built", "pickle_state")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pickle_state: Any = None
        self.built: bool = False


@dataclass(frozen=True, slots=True)
class StorageTag:
    """A storage class named in a persistent id (``torch.FloatStorage``...): data only.
    ``dtype`` is ``None`` for ``torch.storage.UntypedStorage`` (a byte storage)."""

    name: str
    dtype: torch.dtype | None


@dataclass(frozen=True, slots=True)
class StorageRef:
    """A storage the ``persistent_load`` callback resolved: its key, element dtype (``None``
    for a byte storage), the device it was saved from (metadata only) and its size."""

    key: str
    dtype: torch.dtype | None
    location: str
    nbytes: int


@dataclass(frozen=True, eq=False, slots=True)
class TensorRef:
    """A tensor the pickle describes: a strided view into a storage. Built by arah's
    descriptor builders in place of ``torch._utils._rebuild_*``; holds no data."""

    storage: StorageRef
    dtype: torch.dtype
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    requires_grad: bool
    parameter: bool = False
    param_state: Any = None

    @property
    def numel(self) -> int:
        """Number of elements."""
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def extent_bytes(self) -> int:
        """Bytes of the storage the view touches, from its first element to the end of its
        last (strides are non-negative): ``0`` for an empty tensor."""
        return _extent(self.shape, self.stride, self.dtype.itemsize)


def _extent(shape: tuple[int, ...], stride: tuple[int, ...], item: int) -> int:
    span = 0
    for d, s in zip(shape, stride, strict=True):
        if d == 0:
            return 0
        span += (d - 1) * s
    return (span + 1) * item


class _Builder(enum.Enum):
    REBUILD_V2 = "torch._utils._rebuild_tensor_v2"
    REBUILD_V3 = "torch._utils._rebuild_tensor_v3"
    PARAMETER = "torch._utils._rebuild_parameter"
    PARAMETER_STATE = "torch._utils._rebuild_parameter_with_state"
    ORDERED_DICT = "collections.OrderedDict"
    SET = "builtins.set"
    FROZENSET = "builtins.frozenset"
    BYTES = "_codecs.encode"
    BYTES_TYPE = "builtins.bytes"
    BYTEARRAY = "builtins.bytearray"


_TENSOR_BUILDERS = frozenset(
    {
        _Builder.REBUILD_V2,
        _Builder.REBUILD_V3,
        _Builder.PARAMETER,
        _Builder.PARAMETER_STATE,
    }
)


_DTYPES: dict[str, torch.dtype] = {
    str(d): d
    for d in (
        torch.float64,
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
        torch.complex64,
        torch.complex128,
    )
}

_STORAGES: dict[str, torch.dtype | None] = {
    "torch.DoubleStorage": torch.float64,
    "torch.FloatStorage": torch.float32,
    "torch.HalfStorage": torch.float16,
    "torch.BFloat16Storage": torch.bfloat16,
    "torch.LongStorage": torch.int64,
    "torch.IntStorage": torch.int32,
    "torch.ShortStorage": torch.int16,
    "torch.CharStorage": torch.int8,
    "torch.ByteStorage": torch.uint8,
    "torch.BoolStorage": torch.bool,
    "torch.ComplexFloatStorage": torch.complex64,
    "torch.ComplexDoubleStorage": torch.complex128,
    "torch.storage.UntypedStorage": None,
}

_ALLOWED: dict[str, object] = {b.value: b for b in _Builder}
_ALLOWED.update({k: StorageTag(k.rsplit(".", 1)[1], v) for k, v in _STORAGES.items()})
_ALLOWED.update(_DTYPES)

# What a protocol 0-2 pickle written by Python 3 calls the modules (``_compat_pickle``);
# only the modules an allowed global lives in matter.
_PY2_MODULES = {"__builtin__": "builtins", "copy_reg": "copyreg"}

_SCALARS = (str, int, float, bool, type(None), bytes)

# pickletools decodes text opcodes with these codecs; looking them up here loads their
# stdlib modules once, so reading a donor never imports anything.
for _codec in ("raw-unicode-escape", "latin-1", "utf-8", "ascii"):
    codecs.lookup(_codec)

_REFUSED = frozenset({"EXT1", "EXT2", "EXT4", "PERSID", "NEXT_BUFFER", "READONLY_BUFFER"})


def _resolve(
    module: object, name: object, proto: int, meter: _Meter, *, own_parts: bool = False
) -> object:
    for part in (module, name):
        if type(part) is not str or not 0 < len(part) <= MAX_NAME or any(c.isspace() for c in part):
            raise _unsafe(f"a global names {show(part)}, which is not a module or attribute name")
    assert type(module) is str
    assert type(name) is str
    if proto < 3:
        module = _PY2_MODULES.get(module, module)
    qualname = f"{module}.{name}"
    found = _ALLOWED.get(qualname)
    if found is not None:
        return found
    data_bytes = sys.getsizeof(qualname)
    alloc_bytes = A_OPAQUE + _buf_alloc(qualname)
    if own_parts:
        data_bytes += sys.getsizeof(module) + sys.getsizeof(name)
        alloc_bytes += _buf_alloc(module) + _buf_alloc(name)
    meter.data(data_bytes)
    meter.alloc(alloc_bytes)
    return Opaque(module, name, qualname)


def _check_key(key: object, max_chars: int) -> None:
    """Dict keys and set members: scalars, dtypes, or small tuples of those."""
    todo: list[tuple[object, int]] = [(key, 0)]
    leaves = 0
    chars = 0
    while todo:
        k, depth = todo.pop()
        leaves += 1
        if leaves > MAX_KEY_LEAVES:
            raise _unsafe(f"a dict key or set member has more than {MAX_KEY_LEAVES} parts")
        if isinstance(k, str | bytes):
            chars += len(k)
            if chars > max_chars:
                raise _unsafe(f"a dict key or set member is longer than {max_chars} characters")
            continue
        if isinstance(k, (_SCALARS, torch.dtype)):
            continue
        if type(k) is tuple and depth < MAX_KEY_DEPTH and len(k) <= MAX_KEY_LEAVES:
            todo.extend((x, depth + 1) for x in k)
            continue
        raise _unsafe(
            f"a dict key or set member of type {type(k).__name__} (or a tuple nested deeper "
            f"than {MAX_KEY_DEPTH}) is refused: only scalars and small tuples of them are hashed"
        )


def _int(v: object, what: str, *, lo: int = 0) -> int:
    if type(v) is not int or not lo <= v <= MAX_INDEX:
        raise _unsafe(f"a tensor's {what} must be an int in [{lo}, 2**63), got {show(v)}")
    return v


def _ints(v: object, what: str) -> tuple[int, ...]:
    if type(v) is not tuple or len(v) > MAX_RANK:
        raise _unsafe(
            f"a tensor's {what} must be a tuple of at most {MAX_RANK} ints, got {show(v)}"
        )
    for x in v:
        _int(x, what)
    return cast("tuple[int, ...]", v)


def _hooks(v: object) -> None:
    if not isinstance(v, dict) or v:
        raise _unsafe(
            "a tensor's backward hooks must be an empty dict; hooks are code and are not read"
        )


def _metadata(v: object) -> None:
    if v is None:
        return
    if type(v) is not dict:
        raise _unsafe(f"a tensor's metadata must be a dict, got {type(v).__name__}")
    for k, flag in v.items():
        if k not in ("conj", "neg") or type(flag) is not bool:
            raise _unsafe(f"unknown tensor metadata {show(k)}: {show(flag)}")
        if flag:
            raise DonorError(
                f"a tensor has its {k} bit set: its stored bytes are not its values",
                code="donor.unsupported",
                hint="resolve the view (tensor.resolve_conj().resolve_neg()) before saving",
            )


def _tensor(args: tuple[Any, ...], v3: bool) -> TensorRef:
    lo, hi = (7, 8) if v3 else (6, 7)
    if not lo <= len(args) <= hi:
        raise _unsafe(f"a tensor rebuild got {len(args)} arguments, expected {lo} or {hi}")
    storage = args[0]
    if not isinstance(storage, StorageRef):
        raise _unsafe(
            "a tensor rebuild's storage is not a storage from a persistent id; "
            f"got {type(storage).__name__}"
        )
    offset = _int(args[1], "storage offset")
    shape = _ints(args[2], "size")
    stride = _ints(args[3], "stride")
    if len(shape) != len(stride):
        raise _unsafe(f"a tensor's size {shape} and stride {stride} differ in rank")
    if type(args[4]) is not bool:
        raise _unsafe(f"a tensor's requires_grad must be a bool, got {show(args[4])}")
    _hooks(args[5])
    if v3:
        dtype = args[6]
        if not isinstance(dtype, torch.dtype) or str(dtype) not in _DTYPES:
            raise _unsafe(f"a tensor's dtype {show(dtype)} is not a supported dtype")
        if storage.dtype is not None and storage.dtype != dtype:
            raise _unsafe(f"a {dtype} tensor views a {storage.dtype} storage")
        _metadata(args[7] if len(args) == 8 else None)
    else:
        if storage.dtype is None:
            raise _unsafe("a _rebuild_tensor_v2 tensor views an untyped storage")
        dtype = storage.dtype
        _metadata(args[6] if len(args) == 7 else None)
    item = dtype.itemsize
    numel = 1
    for d in shape:
        numel *= d
    if numel * item > MAX_INDEX:
        raise _unsafe(f"a tensor's size {shape} is larger than any file")
    extent = _extent(shape, stride, item)
    if offset * item + extent > storage.nbytes:
        raise _unsafe(
            f"a tensor (offset {offset}, size {shape}, stride {stride}) reaches outside its "
            f"storage {show(storage.key)} of {storage.nbytes} bytes"
        )
    return TensorRef(storage, dtype, offset, shape, stride, args[4])


def _parameter(args: tuple[Any, ...], with_state: bool) -> TensorRef:
    n = 4 if with_state else 3
    if len(args) != n:
        raise _unsafe(f"a parameter rebuild got {len(args)} arguments, expected {n}")
    data = args[0]
    if not isinstance(data, TensorRef):
        raise _unsafe(f"a parameter wraps {type(data).__name__}, not a tensor")
    if type(args[1]) is not bool:
        raise _unsafe(f"a parameter's requires_grad must be a bool, got {show(args[1])}")
    _hooks(args[2])
    return TensorRef(
        data.storage,
        data.dtype,
        data.storage_offset,
        data.shape,
        data.stride,
        args[1],
        parameter=True,
        param_state=args[3] if with_state else None,
    )


def _members(args: tuple[Any, ...], what: str) -> list[Any]:
    if args == ():
        return []
    if len(args) != 1 or type(args[0]) is not list:
        raise _unsafe(f"{what} must be called with () or (list,), got {len(args)} arguments")
    items: list[Any] = args[0]
    return items


class _Machine:
    """The interpreter state: the stack, the ``MARK`` metastack, the memo and the meter."""

    def __init__(self, persistent_load: Callable[[object], object], meter: _Meter) -> None:
        self.stack: list[Any] = []
        self.marks: list[list[Any]] = []
        self.memo: dict[int, Any] = {}
        self.proto = 0
        self.persistent_load = persistent_load
        self.budget = meter.budget
        self.meter = meter

    # ----------------------------------------------------------------- stack and memo

    def pop(self) -> Any:
        if not self.stack:
            raise _unsafe("the pickle pops an empty stack")
        self.meter.alloc(-A_SLOT)
        return self.stack.pop()

    def top(self) -> Any:
        if not self.stack:
            raise _unsafe("the pickle reads an empty stack")
        return self.stack[-1]

    def pop_mark(self) -> list[Any]:
        if not self.marks:
            raise _unsafe("the pickle closes a MARK it never opened")
        items = self.stack
        self.stack = self.marks.pop()
        self.meter.alloc(-A_SLOT * len(items))  # the items now belong to their consumer
        return items

    def put(self, index: object, value: Any) -> None:
        if type(index) is not int or index < 0:
            raise _unsafe(f"a memo index must be a non-negative int, got {show(index)}")
        if index not in self.memo:
            if len(self.memo) >= self.budget.max_memo:
                raise _unsafe(f"the pickle stores more than {self.budget.max_memo} memo entries")
            self.meter.alloc((A_DICT_FIRST if not self.memo else 0) + A_DICT_ENTRY + A_NUMBER)
        self.memo[index] = value

    def get(self, index: object) -> Any:
        if type(index) is not int or index not in self.memo:
            raise _unsafe(f"the pickle reads memo entry {show(index)}, which it never stored")
        return self.memo[index]

    def key(self, k: object) -> None:
        _check_key(k, self.budget.max_key_chars)

    # ----------------------------------------------------------------- object ops

    def call(self, func: object, args: object, kwargs: dict[Any, Any] | None = None) -> object:
        if type(args) is not tuple:
            raise _unsafe(f"call arguments must be a tuple, got {type(args).__name__}")
        # Every call is charged for its arguments, every time: a large value reached again
        # through the memo costs again (work). Each result is charged by its size (alloc).
        self.meter.work(1)
        for a in args:
            self.meter.value(a)
        if kwargs:
            self.meter.value(kwargs)
        if isinstance(func, Opaque):
            self.meter.alloc(A_OBJECT)
            return OpaqueObject(func.qualname, args, kwargs or {})
        if isinstance(func, OpaqueObject):
            # Calling a call result: "name()" marks it once, however long the chain, and
            # caches the suffixed string on the callee so repeated calls reuse it.
            if func.name.endswith("()"):
                name = func.name
            else:
                called = func._called_name
                if called is None:
                    called = f"{func.name}()"
                    func._called_name = called
                    self.meter.data(sys.getsizeof(called))
                    self.meter.alloc(_buf_alloc(called))
                name = called
            self.meter.alloc(A_OBJECT)
            return OpaqueObject(name, args, kwargs or {})
        if not isinstance(func, _Builder):
            raise _unsafe(
                f"the pickle tries to call {type(func).__name__} {show(func)}, not a function"
            )
        if kwargs:
            raise _unsafe(f"{func.value} does not take keyword arguments here")
        if func in _TENSOR_BUILDERS:
            self.meter.alloc(A_TENSORREF)
        if func is _Builder.REBUILD_V2 or func is _Builder.REBUILD_V3:
            return _tensor(args, func is _Builder.REBUILD_V3)
        if func is _Builder.PARAMETER or func is _Builder.PARAMETER_STATE:
            return _parameter(args, func is _Builder.PARAMETER_STATE)
        if func is _Builder.ORDERED_DICT:
            pairs = _members(args, "OrderedDict")
            self.meter.work(len(pairs))
            self.meter.alloc(A_ODICT + (A_ODICT_FIRST if pairs else 0) + A_ODICT_ENTRY * len(pairs))
            d = PickledOrderedDict()
            for pair in pairs:
                if type(pair) not in (tuple, list) or len(pair) != 2:
                    raise _unsafe("OrderedDict items must be (key, value) pairs")
                self.key(pair[0])
                d[pair[0]] = pair[1]
            return d
        if func is _Builder.SET or func is _Builder.FROZENSET:
            items = _members(args, func.value)
            self.meter.work(len(items))
            self.meter.alloc(A_SET + A_SET_MEMBER * len(items))
            for x in items:
                self.key(x)
            return set(items) if func is _Builder.SET else frozenset(items)
        if func is _Builder.BYTES_TYPE or func is _Builder.BYTEARRAY:
            # bytes() / bytearray(b) / bytearray(text, "latin-1"): how protocols 0-4 pickle
            # empty bytes and bytearrays; a bytearray is read as (immutable) bytes.
            if args == ():
                return b""
            if func is _Builder.BYTEARRAY and len(args) == 1 and type(args[0]) is bytes:
                return args[0]
            if func is _Builder.BYTES_TYPE:
                raise _unsafe("builtins.bytes is read only as bytes()")
        # _codecs.encode(text, "latin1"): how protocol 0-2 pickles carry bytes.
        if len(args) != 2 or type(args[0]) is not str or args[1] not in ("latin1", "latin-1"):
            raise _unsafe(f"{func.value} is read only as {func.value}(str, 'latin1')")
        out_size = 33 + len(args[0])  # bytes header (33 B on 64-bit) + 1 B per latin-1 char
        self.meter.data(out_size)
        self.meter.alloc(out_size + 16)
        try:
            return args[0].encode("latin-1")
        except UnicodeEncodeError:
            raise _unsafe(f"{func.value} got text that is not latin-1") from None

    def build(self, inst: object, state: object) -> None:
        # torch never BUILDs one object twice; a second BUILD would merge states (work
        # quadratic in repeats), so it is refused.
        if isinstance(inst, OpaqueObject):
            if inst.built:
                raise _unsafe(f"the pickle BUILDs {show(inst.name)} twice")
            self.meter.value(state)
            inst.built = True
            inst.state = state
        elif isinstance(inst, PickledOrderedDict):
            if inst.built:
                raise _unsafe("the pickle BUILDs an OrderedDict twice")
            if type(state) is not dict:
                raise _unsafe("BUILD on an OrderedDict needs a dict state")
            self.meter.value(state)
            inst.built = True
            inst.pickle_state = state
        else:
            raise _unsafe(f"BUILD on {type(inst).__name__} is refused")

    def setitems(self, target: object, pairs: list[Any]) -> None:
        if len(pairs) % 2:
            raise _unsafe("SETITEMS needs key/value pairs")
        odict = isinstance(target, PickledOrderedDict)
        if isinstance(target, dict):
            d: dict[Any, Any] = target
        elif isinstance(target, OpaqueObject):
            d = target.items
        else:
            raise _unsafe(f"SETITEM on {type(target).__name__} is refused")
        self.meter.work(len(pairs))
        first = (A_ODICT_FIRST if odict else A_DICT_FIRST) if (not d and pairs) else 0
        self.meter.alloc(first + len(pairs) // 2 * (A_ODICT_ENTRY if odict else A_DICT_ENTRY))
        for i in range(0, len(pairs), 2):
            self.key(pairs[i])
            d[pairs[i]] = pairs[i + 1]

    def appends(self, target: object, items: list[Any]) -> None:
        if type(target) is list:
            lst: list[Any] = target
        elif isinstance(target, OpaqueObject):
            lst = target.listitems
        else:
            raise _unsafe(f"APPEND on {type(target).__name__} is refused")
        self.meter.work(len(items))
        first = A_LIST_FIRST if (not lst and items) else 0
        self.meter.alloc(first + A_LIST_SLOT * len(items))
        lst.extend(items)

    def push_text(self, v: str | bytes) -> None:
        self.meter.data(sys.getsizeof(v))
        self.meter.alloc(_buf_alloc(v))
        self.stack.append(v)

    def number(self, v: object) -> None:
        if type(v) is int and v.bit_length() > self.budget.max_int_bits:
            raise _unsafe(
                f"an integer has {v.bit_length()} bits, more than {self.budget.max_int_bits}"
            )
        self.meter.alloc(max(A_NUMBER, sys.getsizeof(v) + 8))
        self.stack.append(v)

    def step(self, name: str, arg: Any) -> None:
        s = self.stack
        if name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"):
            self.number(arg)
        elif name in ("FLOAT", "BINFLOAT"):
            self.meter.alloc(A_NUMBER)
            s.append(float(arg))
        elif name in (
            "STRING", "BINSTRING", "SHORT_BINSTRING",
            "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
        ):  # fmt: skip
            self.push_text(arg)
        elif name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
            self.push_text(bytes(arg))
        elif name == "NONE":
            s.append(None)
        elif name == "NEWTRUE":
            s.append(True)
        elif name == "NEWFALSE":
            s.append(False)
        elif name == "PROTO":
            if type(arg) is not int or not 0 <= arg <= 5:
                raise _unsafe(f"pickle protocol {show(arg)} is not supported (0 to 5 are)")
            self.proto = arg
        elif name == "FRAME":
            pass
        elif name == "MARK":
            if len(self.marks) >= self.budget.max_depth:
                raise _unsafe(f"MARK nesting is deeper than {self.budget.max_depth}")
            self.marks.append(s)
            self.stack = []
        elif name == "POP":
            if s:
                self.pop()
            else:
                self.pop_mark()
        elif name == "POP_MARK":
            self.pop_mark()
        elif name == "DUP":
            s.append(self.top())
        elif name == "EMPTY_LIST":
            self.meter.alloc(A_LIST)
            s.append([])
        elif name == "EMPTY_DICT":
            self.meter.alloc(A_DICT)
            s.append({})
        elif name == "EMPTY_TUPLE":
            s.append(())
        elif name == "EMPTY_SET":
            self.meter.alloc(A_SET)
            s.append(set())
        elif name == "LIST":
            items = self.pop_mark()
            self.meter.work(len(items))
            self.meter.alloc(A_LIST + (A_LIST_FIRST if items else 0) + A_LIST_SLOT * len(items))
            self.stack.append(items)
        elif name == "TUPLE":
            items = self.pop_mark()
            self.meter.work(len(items))
            if items:
                self.meter.alloc(A_TUPLE + A_SLOT * len(items))
            self.stack.append(tuple(items))
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            if len(s) < n:
                raise _unsafe(f"{name} needs {n} stack items")
            items = s[-n:]
            del s[-n:]
            self.meter.alloc(-A_SLOT * n)
            self.meter.work(n)
            self.meter.alloc(A_TUPLE + A_SLOT * n)
            s.append(tuple(items))
        elif name == "DICT":
            items = self.pop_mark()
            self.meter.alloc(A_DICT)
            d: dict[Any, Any] = {}
            self.setitems(d, items)
            self.stack.append(d)
        elif name == "APPEND":
            v = self.pop()
            self.appends(self.top(), [v])
        elif name == "APPENDS":
            items = self.pop_mark()
            self.appends(self.top(), items)
        elif name == "SETITEM":
            v = self.pop()
            k = self.pop()
            self.setitems(self.top(), [k, v])
        elif name == "SETITEMS":
            items = self.pop_mark()
            self.setitems(self.top(), items)
        elif name == "ADDITEMS":
            items = self.pop_mark()
            target = self.top()
            if type(target) is not set:
                raise _unsafe(f"ADDITEMS on {type(target).__name__} is refused")
            self.meter.work(len(items))
            self.meter.alloc(A_SET_MEMBER * len(items))
            for x in items:
                self.key(x)
            target.update(items)
        elif name == "FROZENSET":
            items = self.pop_mark()
            self.meter.work(len(items))
            self.meter.alloc(A_SET + A_SET_MEMBER * len(items))
            for x in items:
                self.key(x)
            self.stack.append(frozenset(items))
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            self.put(arg, self.top())
        elif name == "MEMOIZE":
            self.put(len(self.memo), self.top())
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            s.append(self.get(arg))  # by reference, never copied
        elif name == "GLOBAL":
            if type(arg) is not str or arg.count(" ") != 1:
                raise _unsafe(f"GLOBAL {show(arg)} is not 'module name'")
            module, attr = arg.split(" ")
            s.append(_resolve(module, attr, self.proto, self.meter, own_parts=True))
        elif name == "STACK_GLOBAL":
            attr = self.pop()
            module = self.pop()
            self.stack.append(_resolve(module, attr, self.proto, self.meter))
        elif name == "REDUCE":
            args = self.pop()
            func = self.pop()
            self.stack.append(self.call(func, args))
        elif name == "NEWOBJ":
            args = self.pop()
            cls = self.pop()
            self.stack.append(self.call(cls, args))
        elif name == "NEWOBJ_EX":
            kwargs = self.pop()
            args = self.pop()
            cls = self.pop()
            if type(kwargs) is not dict:
                raise _unsafe("NEWOBJ_EX keyword arguments must be a dict")
            self.stack.append(self.call(cls, args, kwargs))
        elif name == "INST":
            if type(arg) is not str or arg.count(" ") != 1:
                raise _unsafe(f"INST {show(arg)} is not 'module name'")
            module, attr = arg.split(" ")
            items = self.pop_mark()
            if items:
                self.meter.alloc(A_TUPLE + A_SLOT * len(items))
            self.stack.append(
                self.call(
                    _resolve(module, attr, self.proto, self.meter, own_parts=True), tuple(items)
                )
            )
        elif name == "OBJ":
            items = self.pop_mark()
            if not items:
                raise _unsafe("OBJ needs a class")
            if len(items) > 1:
                self.meter.alloc(A_TUPLE + A_SLOT * (len(items) - 1))
            self.stack.append(self.call(items[0], tuple(items[1:])))
        elif name == "BUILD":
            state = self.pop()
            self.build(self.top(), state)
        elif name == "BINPERSID":
            pid = self.pop()
            self.meter.value(pid)
            self.meter.alloc(A_STORAGEREF)
            self.stack.append(self.persistent_load(pid))
        else:
            # EXT1/2/4 resolve classes through copyreg's registry, PERSID is a text
            # persistent id torch never writes, NEXT_BUFFER/READONLY_BUFFER read
            # out-of-band buffers: all refused, as is anything genops adds later.
            raise _unsafe(f"the pickle opcode {name} is not read by arah")


MAX_DECIMAL_CHARS = 320
"""Longest decimal text a protocol-0 number opcode (``INT``, ``LONG``, ``PUT``, ``GET``)
or ``FLOAT`` may carry: a 1024-bit integer has 309 digits. The length is checked before
any conversion, so ``sys.int_max_str_digits`` (which a process may turn off) is never
relied on, and a huge digit string costs only its scan."""

_CODE2OP = {op.code.encode("latin-1"): op for op in pickletools.opcodes}
_DECIMAL_ARGS = (pickletools.decimalnl_short, pickletools.decimalnl_long)


def _decimal_line(f: io.BytesIO, name: str) -> bytes:
    line = f.readline(MAX_DECIMAL_CHARS + 2)
    if not line.endswith(b"\n"):
        raise _unsafe(
            f"the {name} opcode's number is longer than {MAX_DECIMAL_CHARS} characters "
            "or not newline-terminated"
        )
    return line[:-1]


def _decimal(f: io.BytesIO, name: str, long: bool) -> int | bool:
    s = _decimal_line(f, name)
    if long and s.endswith(b"L"):
        s = s[:-1]
    if name == "INT" and s in (b"00", b"01"):
        return s == b"01"  # protocol 0's INT spelling of False/True
    body = s[1:] if s[:1] in (b"-", b"+") else s
    if not body or not body.isdigit():
        raise _unsafe(f"the {name} opcode's argument {show(s)} is not a decimal integer")
    if len(body) > 1 and body[:1] == b"0":
        # CPython rejects leading zeros (int(x, 0)); so does arah
        raise _unsafe(f"the {name} opcode's argument {show(s)} has leading zeros")
    return int(s)


def _ops(data: bytes) -> Iterator[tuple[str, Any, int]]:
    """The opcodes of ``data`` as (name, argument, position), parsed with pickletools'
    argument readers except for decimal-text numbers, which are length-checked first."""
    f = io.BytesIO(data)
    while True:
        pos = f.tell()
        code = f.read(1)
        if not code:
            raise _unsafe("the pickle ends without STOP")
        op = _CODE2OP.get(code)
        if op is None:
            raise _unsafe(f"the pickle has an unknown opcode {code!r} at byte {pos}")
        arg: Any
        try:
            if op.arg is None:
                arg = None
            elif op.arg in _DECIMAL_ARGS:
                arg = _decimal(f, op.name, op.arg is pickletools.decimalnl_long)
            elif op.arg is pickletools.floatnl:
                line = _decimal_line(f, op.name)
                if b"_" in line:
                    raise _unsafe(f"the {op.name} opcode's argument {show(line)} contains '_'")
                arg = float(line)
            else:
                arg = op.arg.reader(f)
        except (ValueError, OverflowError, EOFError, struct.error, UnicodeError) as exc:
            raise _unsafe(f"the pickle is malformed at byte {pos}: {str(exc)[:200]}") from None
        yield op.name, arg, pos
        if op.name == "STOP":
            return


def walk_pickle(
    data: bytes,
    *,
    persistent_load: Callable[[object], object],
    budget: WalkBudget = DEFAULT_BUDGET,
    _meter: _Meter | None = None,
) -> object:
    """Interpret the pickle ``data`` without executing it and return the object tree.

    ``persistent_load`` receives each ``BINPERSID`` id (a walker-built value: for torch, a
    ``("storage", StorageTag, key, location, numel)`` tuple) and returns what to push; the
    tensor builders require a :class:`StorageRef` there. ``budget`` bounds the work and
    memory (see :class:`WalkBudget`). Refusals raise
    :class:`~arah.errors.UnsafeFormatError` (code ``donor.unsafe_format``, or
    ``donor.budget`` when a budget runs out); see the module docstring. (``_meter`` lets
    an archive reader charge every phase of one file to one meter.)
    """
    if type(data) is not bytes:
        raise TypeError(f"walk_pickle needs bytes, got {type(data).__name__}")
    meter = _Meter(budget) if _meter is None else _meter
    if len(data) > meter.budget.max_pickle_bytes:
        raise _unsafe(
            f"the pickle is {len(data)} bytes, more than the {meter.budget.max_pickle_bytes} "
            f"read; if you trust this file, pass WalkBudget(max_pickle_bytes={len(data):_})"
        )
    meter.alloc(_buf_alloc(data))  # the pickle itself is live while it is walked
    base = meter.walked
    m = _Machine(persistent_load, meter)
    for name, arg, pos in _ops(data):
        meter.walked = base + pos + 1
        meter.work(1)
        meter.alloc(A_SLOT)  # a stack slot
        if name in _REFUSED:
            raise _unsafe(f"the pickle opcode {name} is not read by arah")
        if name == "STOP":
            result = m.pop()
            if m.stack or m.marks:
                raise _unsafe("the pickle leaves items on its stack at STOP")
            if pos + 1 != len(data):
                raise _unsafe(f"{len(data) - pos - 1} bytes follow the pickle's STOP")
            for _ in _iter_tree(result, m.meter):
                pass
            return result
        m.step(name, arg)
    raise _unsafe("the pickle ends without STOP")  # genops raises first; kept for safety


# --------------------------------------------------------------------------- tree walk


@dataclass(frozen=True, slots=True)
class PathNode:
    """A path in a walked object tree, as a link to its parent plus one segment (a dict
    key, a sequence index, or ``__args__``/``__kwargs__``/``__state__``). Render it with
    :func:`render_path`; nothing is joined until then."""

    parent: PathNode | None
    segment: object


def _segment(seg: object) -> str:
    return seg if type(seg) is str else repr(seg)


def render_path(path: PathNode | None) -> str:
    """The ``"."``-joined form of ``path`` (``""`` for the root). Its length is bounded by
    the graph depth times the key-length limit of the walk that produced it."""
    parts: list[str] = []
    while path is not None:
        parts.append(_segment(path.segment))
        path = path.parent
    return ".".join(reversed(parts))


def _children(obj: object) -> Iterator[tuple[object, object]] | None:
    if type(obj) is list or type(obj) is tuple:
        return enumerate(obj)
    if isinstance(obj, dict):
        it: Iterator[tuple[object, object]] = iter(obj.items())
        if isinstance(obj, PickledOrderedDict) and obj.pickle_state is not None:
            return chain(it, [("__state__", obj.pickle_state)])
        return it
    if isinstance(obj, OpaqueObject):
        parts: list[Iterator[tuple[object, object]]] = []
        if obj.args:
            parts.append(iter([("__args__", obj.args)]))
        if obj.kwargs:
            parts.append(iter([("__kwargs__", obj.kwargs)]))
        if type(obj.state) is dict:
            parts.append(iter(obj.state.items()))
        elif obj.state is not None:
            parts.append(iter([("__state__", obj.state)]))
        parts.append(iter(obj.items.items()))
        parts.append(enumerate(obj.listitems))
        return chain.from_iterable(parts)
    if isinstance(obj, TensorRef):
        return iter([("__state__", obj.param_state)] if obj.param_state is not None else [])
    return None


_END = object()


def _count_path(paths: dict[int, int], ref: TensorRef, meter: _Meter) -> None:
    n = paths.get(id(ref), 0) + 1
    if n == 1:
        meter.alloc((A_DICT_FIRST if not paths else 0) + A_DICT_ENTRY)
    if n > meter.budget.max_paths_per_tensor:
        raise UnsafeFormatError(
            f"tensor aliased by {n} paths, more than the "
            f"{meter.budget.max_paths_per_tensor} read (tied weights use 2 or 3)",
            code="donor.unsafe_format",
            hint=(
                "do not raise max_paths_per_tensor for untrusted files; for a trusted "
                "model with heavily tied weights, pass WalkBudget(max_paths_per_tensor=...)"
            ),
        )
    paths[id(ref)] = n


def _iter_tree(root: object, meter: _Meter) -> Iterator[tuple[PathNode | None, object]]:
    max_depth = meter.budget.max_depth
    cycles_mode = meter.budget.cycles
    paths: dict[int, int] = {}
    meter.work(1)
    root_in_tensor = isinstance(root, TensorRef)
    if isinstance(root, TensorRef):
        _count_path(paths, root, meter)
    yield None, root
    kids = _children(root)
    if kids is None:
        return
    on_path = {id(root)}
    stack: list[tuple[Iterator[tuple[object, object]], PathNode | None, int, object, bool]] = [
        (kids, None, 0, root, root_in_tensor)
    ]
    while stack:
        it, path, depth, parent, in_tensor = stack[-1]
        nxt = next(it, _END)
        if nxt is _END:
            stack.pop()
            on_path.discard(id(parent))
            continue
        assert isinstance(nxt, tuple)
        seg, child = nxt
        meter.work(1)  # counted before anything is built for the child
        if depth + 1 > max_depth:
            raise _unsafe(f"the pickle's objects nest too deep (more than {max_depth} levels)")
        child_in_tensor = in_tensor or isinstance(child, TensorRef)
        cpath = PathNode(path, seg)
        if id(child) in on_path:
            if child_in_tensor:
                raise _unsafe(f"the pickle's objects form a cycle at {show(render_path(cpath))}")
            if cycles_mode == "error":
                raise UnsafeFormatError(
                    f"the pickle's objects form a cycle at {show(render_path(cpath))}",
                    code="donor.unsafe_format",
                    hint="pass cycles='opaque' to quarantine non-tensor metadata cycles",
                )
            # Non-tensor metadata cycle (e.g. OmegaConf / Lightning hparams _parent back-edge):
            # quarantine as an inert OpaqueObject without descending into the cycle.
            target_name = (
                child.name.removesuffix("()")
                if isinstance(child, OpaqueObject)
                else type(child).__name__
            )
            cycle_label = f"<cycle:{target_name}>"
            meter.data(sys.getsizeof(cycle_label))
            meter.alloc(A_OBJECT + _buf_alloc(cycle_label))
            yield cpath, OpaqueObject(cycle_label, ())
            continue
        if isinstance(child, TensorRef):
            _count_path(paths, child, meter)
        yield cpath, child
        ck = _children(child)
        if ck is None:
            continue
        on_path.add(id(child))
        stack.append((ck, cpath, depth + 1, child, child_in_tensor))


def iter_tree(
    root: object, budget: WalkBudget = DEFAULT_BUDGET
) -> Iterator[tuple[PathNode | None, object]]:
    """Yield ``(path, node)`` for every node reachable from ``root``, depth first in
    insertion order, iteratively; the root's path is ``None``. Segments are dict keys,
    sequence indices, attribute names of :class:`OpaqueObject` states, ``__args__``,
    ``__kwargs__`` and ``__state__``.

    A node shared by several parents is yielded once per path, each visit charged to
    ``budget``. A cycle, a graph deeper than ``budget.max_depth`` or more visits than
    ``budget.max_units`` raises :class:`~arah.errors.UnsafeFormatError`.
    """
    return _iter_tree(root, _Meter(budget))


def opaque_names(root: object, budget: WalkBudget = DEFAULT_BUDGET) -> tuple[str, ...]:
    """The sorted names of every :class:`Opaque` and :class:`OpaqueObject` in the tree."""
    meter = _Meter(budget)
    names: set[str] = set()
    for _, node in _iter_tree(root, meter):
        oname: str | None = None
        if isinstance(node, Opaque):
            oname = node.qualname
        elif isinstance(node, OpaqueObject):
            oname = node.name.removesuffix("()")
        if oname is not None and oname not in names:
            meter.alloc(A_SET_MEMBER + _buf_alloc(oname))
            names.add(oname)
    return tuple(sorted(names))
