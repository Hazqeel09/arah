"""A restricted pickle walker for donor checkpoints: it interprets opcodes, it never
unpickles.

Why arah has its own walker
---------------------------
``torch.load(weights_only=True)`` is a restricted *unpickler*: it resolves allow-listed
globals to the real functions and calls them. CVE-2025-32434 (fixed in torch 2.6.0)
showed that ``weights_only=True`` could still be driven to remote code execution in torch
<= 2.5.1 (GitHub advisory GHSA-53q9-r3pm-6pq6, "torch.load with weights_only=True RCE"),
and Hugging Face's pickle-scanning notes record custom ``Unpickler`` allow-lists
being bypassed. arah therefore never calls ``pickle``, ``torch.load`` or any
``find_class`` on donor data. This module reads the opcode stream with
:func:`pickletools.genops` (which parses arguments and runs nothing) and interprets a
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

Bounds
------
The pickle is at most :data:`MAX_PICKLE_BYTES`; at most :data:`MAX_ELEMENTS` opcodes are
interpreted; the memo holds at most :data:`MAX_MEMO` entries; ``MARK`` nesting is at most
:data:`MAX_DEPTH`; integers have at most :data:`MAX_INT_BITS` bits. Dict keys and set
members must be scalars or small tuples of scalars, so nothing deep is ever hashed. The
finished object graph must be acyclic, at most :data:`MAX_DEPTH` deep, and expand to at
most :data:`MAX_ELEMENTS` nodes as a tree (shared subobjects counted once per path), so
recursive consumers and path enumeration stay bounded. The interpreter itself is
iterative.
"""

from __future__ import annotations

import codecs
import enum
import pickletools
import struct
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch

from arah.errors import DonorError, UnsafeFormatError
from arah.recipe.base import MAX_RANK

__all__ = [
    "MAX_DEPTH",
    "MAX_ELEMENTS",
    "MAX_INT_BITS",
    "MAX_MEMO",
    "MAX_PICKLE_BYTES",
    "Opaque",
    "OpaqueObject",
    "PickledOrderedDict",
    "StorageRef",
    "StorageTag",
    "TensorRef",
    "iter_tree",
    "opaque_names",
    "show",
    "walk_pickle",
]

MAX_PICKLE_BYTES: int = 256 * 1024 * 1024
"""Largest pickle accepted (``data.pkl`` holds structure only; tensor bytes live apart)."""
MAX_ELEMENTS: int = 5_000_000
"""Most opcodes interpreted, and most nodes the object graph may expand to as a tree."""
MAX_MEMO: int = 1_000_000
"""Most memo entries."""
MAX_DEPTH: int = 100
"""Deepest ``MARK`` nesting and deepest object graph."""
MAX_INT_BITS: int = 1024
"""Largest integer (in bits) any number opcode may push."""
MAX_NAME = 1024
MAX_KEY_LEAVES = 64
MAX_KEY_DEPTH = 4
MAX_INDEX = 2**63 - 1

HINT = (
    "the donor pickle uses a construct arah does not read; convert the checkpoint to "
    "safetensors in a sandbox with a trusted torch>=2.6"
)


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


# --------------------------------------------------------------------------- values


@dataclass(frozen=True)
class Opaque:
    """A global the pickle names that arah does not resolve: never imported or called."""

    module: str
    name: str

    @property
    def qualname(self) -> str:
        """``module.name``."""
        return f"{self.module}.{self.name}"


@dataclass(eq=False)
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


class PickledOrderedDict(OrderedDict[Any, Any]):
    """A ``collections.OrderedDict`` from the pickle; ``pickle_state`` holds what ``BUILD``
    gave it (a state dict's ``_metadata``, for example), ``None`` if nothing."""

    pickle_state: Any = None


@dataclass(frozen=True)
class StorageTag:
    """A storage class named in a persistent id (``torch.FloatStorage``...): data only.
    ``dtype`` is ``None`` for ``torch.storage.UntypedStorage`` (a byte storage)."""

    name: str
    dtype: torch.dtype | None


@dataclass(frozen=True)
class StorageRef:
    """A storage the ``persistent_load`` callback resolved: its key, element dtype (``None``
    for a byte storage), the device it was saved from (metadata only) and its size."""

    key: str
    dtype: torch.dtype | None
    location: str
    nbytes: int


@dataclass(frozen=True, eq=False)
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


def _resolve(module: object, name: object, proto: int) -> object:
    for part in (module, name):
        if type(part) is not str or not 0 < len(part) <= MAX_NAME or any(c.isspace() for c in part):
            raise _unsafe(f"a global names {show(part)}, which is not a module or attribute name")
    assert type(module) is str
    assert type(name) is str
    if proto < 3:
        module = _PY2_MODULES.get(module, module)
    found = _ALLOWED.get(f"{module}.{name}")
    return Opaque(module, name) if found is None else found


def _check_key(key: object) -> None:
    """Dict keys and set members: scalars, dtypes, or small tuples of those."""
    todo: list[tuple[object, int]] = [(key, 0)]
    leaves = 0
    while todo:
        k, depth = todo.pop()
        leaves += 1
        if leaves > MAX_KEY_LEAVES:
            raise _unsafe(f"a dict key or set member has more than {MAX_KEY_LEAVES} parts")
        if isinstance(k, (_SCALARS, torch.dtype)):
            continue
        if type(k) is tuple and depth < MAX_KEY_DEPTH:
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
    return tuple(_int(x, what) for x in v)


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
    numel = 1
    last = offset
    for d, s in zip(shape, stride, strict=True):
        numel *= d
        last += (d - 1) * s if d else 0
    item = dtype.itemsize
    if numel * item > MAX_INDEX:
        raise _unsafe(f"a tensor's size {shape} is larger than any file")
    if numel and (last + 1) * item > storage.nbytes:
        raise _unsafe(
            f"a tensor (offset {offset}, size {shape}, stride {stride}) reaches outside its "
            f"storage {storage.key!r} of {storage.nbytes} bytes"
        )
    if not numel and offset * item > storage.nbytes:
        raise _unsafe(f"a tensor's storage offset {offset} is past its storage {storage.key!r}")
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
    return list(args[0])


def _call(func: object, args: object, kwargs: dict[Any, Any] | None = None) -> object:
    if type(args) is not tuple:
        raise _unsafe(f"call arguments must be a tuple, got {type(args).__name__}")
    if isinstance(func, Opaque):
        return OpaqueObject(func.qualname, args, kwargs or {})
    if isinstance(func, OpaqueObject):
        return OpaqueObject(f"{func.name}()", args, kwargs or {})
    if not isinstance(func, _Builder):
        raise _unsafe(
            f"the pickle tries to call {type(func).__name__} {show(func)}, not a function"
        )
    if kwargs:
        raise _unsafe(f"{func.value} does not take keyword arguments here")
    if func is _Builder.REBUILD_V2 or func is _Builder.REBUILD_V3:
        return _tensor(args, func is _Builder.REBUILD_V3)
    if func is _Builder.PARAMETER or func is _Builder.PARAMETER_STATE:
        return _parameter(args, func is _Builder.PARAMETER_STATE)
    if func is _Builder.ORDERED_DICT:
        d = PickledOrderedDict()
        for pair in _members(args, "OrderedDict"):
            if type(pair) not in (tuple, list) or len(pair) != 2:
                raise _unsafe("OrderedDict items must be (key, value) pairs")
            _check_key(pair[0])
            d[pair[0]] = pair[1]
        return d
    if func is _Builder.SET or func is _Builder.FROZENSET:
        items = _members(args, func.value)
        for x in items:
            _check_key(x)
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
    try:
        return args[0].encode("latin-1")
    except UnicodeEncodeError:
        raise _unsafe("_codecs.encode got text that is not latin-1") from None


def _build(inst: object, state: object) -> None:
    if isinstance(inst, OpaqueObject):
        if inst.state is None:
            inst.state = state
        elif type(inst.state) is dict and type(state) is dict:
            inst.state = {**inst.state, **state}
        else:
            inst.state = state
    elif isinstance(inst, PickledOrderedDict):
        if type(state) is not dict:
            raise _unsafe("BUILD on an OrderedDict needs a dict state")
        inst.pickle_state = state
    else:
        raise _unsafe(f"BUILD on {type(inst).__name__} is refused")


def _setitems(target: object, pairs: list[Any]) -> None:
    if len(pairs) % 2:
        raise _unsafe("SETITEMS needs key/value pairs")
    if isinstance(target, dict):
        d: dict[Any, Any] = target
    elif isinstance(target, OpaqueObject):
        d = target.items
    else:
        raise _unsafe(f"SETITEM on {type(target).__name__} is refused")
    for i in range(0, len(pairs), 2):
        _check_key(pairs[i])
        d[pairs[i]] = pairs[i + 1]


def _appends(target: object, items: list[Any]) -> None:
    if type(target) is list:
        target.extend(items)
    elif isinstance(target, OpaqueObject):
        target.listitems.extend(items)
    else:
        raise _unsafe(f"APPEND on {type(target).__name__} is refused")


def _ops(data: bytes) -> Iterator[tuple[str, Any, int]]:
    it = pickletools.genops(data)
    while True:
        try:
            op, arg, pos = next(it)
        except StopIteration:
            return
        except (ValueError, OverflowError, EOFError, struct.error, UnicodeError) as exc:
            raise _unsafe(f"the pickle is malformed: {exc}") from None
        yield op.name, arg, pos if pos is not None else 0


class _Machine:
    """The interpreter state: the stack, the ``MARK`` metastack and the memo."""

    def __init__(self, persistent_load: Callable[[object], object]) -> None:
        self.stack: list[Any] = []
        self.marks: list[list[Any]] = []
        self.memo: dict[int, Any] = {}
        self.proto = 0
        self.persistent_load = persistent_load

    def pop(self) -> Any:
        if not self.stack:
            raise _unsafe("the pickle pops an empty stack")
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
        return items

    def put(self, index: object, value: Any) -> None:
        if type(index) is not int or index < 0:
            raise _unsafe(f"a memo index must be a non-negative int, got {show(index)}")
        if index not in self.memo and len(self.memo) >= MAX_MEMO:
            raise _unsafe(f"the pickle stores more than {MAX_MEMO} memo entries")
        self.memo[index] = value

    def get(self, index: object) -> Any:
        if type(index) is not int or index not in self.memo:
            raise _unsafe(f"the pickle reads memo entry {show(index)}, which it never stored")
        return self.memo[index]

    def number(self, v: object) -> None:
        if type(v) is int and v.bit_length() > MAX_INT_BITS:
            raise _unsafe(f"an integer has {v.bit_length()} bits, more than {MAX_INT_BITS}")
        self.stack.append(v)

    def step(self, name: str, arg: Any) -> None:
        s = self.stack
        if name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"):
            self.number(arg)
        elif name in ("FLOAT", "BINFLOAT"):
            s.append(float(arg))
        elif name in (
            "STRING", "BINSTRING", "SHORT_BINSTRING",
            "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
        ):  # fmt: skip
            s.append(arg)
        elif name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
            s.append(bytes(arg))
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
            if len(self.marks) >= MAX_DEPTH:
                raise _unsafe(f"MARK nesting is deeper than {MAX_DEPTH}")
            self.marks.append(s)
            self.stack = []
        elif name == "POP":
            if s:
                s.pop()
            else:
                self.pop_mark()
        elif name == "POP_MARK":
            self.pop_mark()
        elif name == "DUP":
            s.append(self.top())
        elif name == "EMPTY_LIST":
            s.append([])
        elif name == "EMPTY_DICT":
            s.append({})
        elif name == "EMPTY_TUPLE":
            s.append(())
        elif name == "EMPTY_SET":
            s.append(set())
        elif name == "LIST":
            items = self.pop_mark()
            self.stack.append(items)
        elif name == "TUPLE":
            items = self.pop_mark()
            self.stack.append(tuple(items))
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            if len(s) < n:
                raise _unsafe(f"{name} needs {n} stack items")
            items = s[-n:]
            del s[-n:]
            s.append(tuple(items))
        elif name == "DICT":
            items = self.pop_mark()
            d: dict[Any, Any] = {}
            _setitems(d, items)
            self.stack.append(d)
        elif name == "APPEND":
            v = self.pop()
            _appends(self.top(), [v])
        elif name == "APPENDS":
            items = self.pop_mark()
            _appends(self.top(), items)
        elif name == "SETITEM":
            v = self.pop()
            k = self.pop()
            _setitems(self.top(), [k, v])
        elif name == "SETITEMS":
            items = self.pop_mark()
            _setitems(self.top(), items)
        elif name == "ADDITEMS":
            items = self.pop_mark()
            target = self.top()
            if type(target) is not set:
                raise _unsafe(f"ADDITEMS on {type(target).__name__} is refused")
            for x in items:
                _check_key(x)
            target.update(items)
        elif name == "FROZENSET":
            items = self.pop_mark()
            for x in items:
                _check_key(x)
            self.stack.append(frozenset(items))
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            self.put(arg, self.top())
        elif name == "MEMOIZE":
            self.put(len(self.memo), self.top())
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            s.append(self.get(arg))
        elif name == "GLOBAL":
            if type(arg) is not str or arg.count(" ") != 1:
                raise _unsafe(f"GLOBAL {show(arg)} is not 'module name'")
            module, attr = arg.split(" ")
            s.append(_resolve(module, attr, self.proto))
        elif name == "STACK_GLOBAL":
            attr = self.pop()
            module = self.pop()
            self.stack.append(_resolve(module, attr, self.proto))
        elif name == "REDUCE":
            args = self.pop()
            func = self.pop()
            self.stack.append(_call(func, args))
        elif name == "NEWOBJ":
            args = self.pop()
            cls = self.pop()
            self.stack.append(_call(cls, args))
        elif name == "NEWOBJ_EX":
            kwargs = self.pop()
            args = self.pop()
            cls = self.pop()
            if type(kwargs) is not dict:
                raise _unsafe("NEWOBJ_EX keyword arguments must be a dict")
            self.stack.append(_call(cls, args, kwargs))
        elif name == "INST":
            if type(arg) is not str or arg.count(" ") != 1:
                raise _unsafe(f"INST {show(arg)} is not 'module name'")
            module, attr = arg.split(" ")
            items = self.pop_mark()
            self.stack.append(_call(_resolve(module, attr, self.proto), tuple(items)))
        elif name == "OBJ":
            items = self.pop_mark()
            if not items:
                raise _unsafe("OBJ needs a class")
            self.stack.append(_call(items[0], tuple(items[1:])))
        elif name == "BUILD":
            state = self.pop()
            _build(self.top(), state)
        elif name == "BINPERSID":
            pid = self.pop()
            self.stack.append(self.persistent_load(pid))
        else:
            # EXT1/2/4 resolve classes through copyreg's registry, PERSID is a text
            # persistent id torch never writes, NEXT_BUFFER/READONLY_BUFFER read
            # out-of-band buffers: all refused, as is anything genops adds later.
            raise _unsafe(f"the pickle opcode {name} is not read by arah")


def walk_pickle(data: bytes, *, persistent_load: Callable[[object], object]) -> object:
    """Interpret the pickle ``data`` without executing it and return the object tree.

    ``persistent_load`` receives each ``BINPERSID`` id (a walker-built value: for torch, a
    ``("storage", StorageTag, key, location, numel)`` tuple) and returns what to push; the
    tensor builders require a :class:`StorageRef` there. Refusals raise
    :class:`~arah.errors.UnsafeFormatError` (code ``donor.unsafe_format``); see the module
    docstring for what is read, what becomes an :class:`Opaque`, and the bounds.
    """
    if type(data) is not bytes:
        raise TypeError(f"walk_pickle needs bytes, got {type(data).__name__}")
    if len(data) > MAX_PICKLE_BYTES:
        raise _unsafe(f"the pickle is {len(data)} bytes, more than the {MAX_PICKLE_BYTES} read")
    m = _Machine(persistent_load)
    for count, (name, arg, pos) in enumerate(_ops(data), 1):
        if count > MAX_ELEMENTS:
            raise _unsafe(f"the pickle has more than {MAX_ELEMENTS} elements (opcodes)")
        if name in _REFUSED:
            raise _unsafe(f"the pickle opcode {name} is not read by arah")
        if name == "STOP":
            result = m.pop()
            if m.stack or m.marks:
                raise _unsafe("the pickle leaves items on its stack at STOP")
            if pos + 1 != len(data):
                raise _unsafe(f"{len(data) - pos - 1} bytes follow the pickle's STOP")
            for _ in iter_tree(result):
                pass
            return result
        m.step(name, arg)
    raise _unsafe("the pickle ends without STOP")  # genops raises first; kept for safety


# --------------------------------------------------------------------------- tree walk


def _children(obj: object) -> list[tuple[str, object]] | None:
    if type(obj) is list or type(obj) is tuple:
        return [(str(i), v) for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        kids = [(_segment(k), v) for k, v in obj.items()]
        if isinstance(obj, PickledOrderedDict) and obj.pickle_state is not None:
            kids.append(("__state__", obj.pickle_state))
        return kids
    if isinstance(obj, OpaqueObject):
        kids = [("__args__", obj.args)] if obj.args else []
        if obj.kwargs:
            kids.append(("__kwargs__", obj.kwargs))
        if type(obj.state) is dict:
            kids.extend((_segment(k), v) for k, v in obj.state.items())
        elif obj.state is not None:
            kids.append(("__state__", obj.state))
        kids.extend((_segment(k), v) for k, v in obj.items.items())
        kids.extend((str(i), v) for i, v in enumerate(obj.listitems))
        return kids
    if isinstance(obj, TensorRef):
        return [("__state__", obj.param_state)] if obj.param_state is not None else []
    return None


def _segment(key: object) -> str:
    return key if type(key) is str else repr(key)


_EXIT = object()


def iter_tree(root: object) -> Iterator[tuple[str, object]]:
    """Yield ``(path, node)`` for every node reachable from ``root``, depth first in
    insertion order, iteratively. Path segments are dict keys (``repr`` for non-strings),
    sequence indices, attribute names of :class:`OpaqueObject` states, ``__args__``,
    ``__kwargs__`` and ``__state__``, joined with ``"."``; the root's path is ``""``.

    A node shared by several parents is yielded once per path. A cycle, a graph deeper
    than :data:`MAX_DEPTH`, or more than :data:`MAX_ELEMENTS` yielded nodes raises
    :class:`~arah.errors.UnsafeFormatError`.
    """
    stack: list[tuple[object, object, str, int]] = [(None, root, "", 0)]
    on_path: set[int] = set()
    visits = 0
    while stack:
        tag, obj, path, depth = stack.pop()
        if tag is _EXIT:
            on_path.discard(id(obj))
            continue
        visits += 1
        if visits > MAX_ELEMENTS:
            raise _unsafe(
                f"the pickle's objects expand to more than {MAX_ELEMENTS} elements "
                "(shared objects count once per path)"
            )
        if depth > MAX_DEPTH:
            raise _unsafe(f"the pickle's objects nest too deep (more than {MAX_DEPTH} levels)")
        yield path, obj
        kids = _children(obj)
        if kids is None:
            continue
        if id(obj) in on_path:
            raise _unsafe(f"the pickle's objects form a cycle at {path or '<root>'!r}")
        on_path.add(id(obj))
        stack.append((_EXIT, obj, path, depth))
        for seg, child in reversed(kids):
            stack.append((None, child, f"{path}.{seg}" if path else seg, depth + 1))


def opaque_names(root: object) -> tuple[str, ...]:
    """The sorted names of every :class:`Opaque` and :class:`OpaqueObject` in the tree."""
    names: set[str] = set()
    for _, node in iter_tree(root):
        if isinstance(node, Opaque):
            names.add(node.qualname)
        elif isinstance(node, OpaqueObject):
            name = node.name
            while name.endswith("()"):
                name = name[:-2]
            names.add(name)
    return tuple(sorted(names))
