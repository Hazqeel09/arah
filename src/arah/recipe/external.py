"""External constructions: values produced by user code or imported from outside arah.

* :func:`from_function` calls a module-level function the user registered with
  :func:`weight_function`, identified by ``module:qualname`` and pinned by the SHA-256 of
  its source. Nothing executable is ever stored, and deserialization is default-deny: it
  looks the name up in this process's registry only and never imports or runs anything a
  JSON document names.
* :func:`imported` pins an existing tensor by its digest. Serialization stores only the
  digest, spec and a provenance string; the bytes come back through ``resolve_import``.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import KW_ONLY, InitVar, dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah._nan import canonicalize_nan
from arah._util import HEX64_RE, safe_repr
from arah.basis import text_problem
from arah.errors import ArahError, CanonicalFormError, CanonicalTypeError, RecipeError
from arah.recipe.base import (
    Construction,
    FieldError,
    ParamReader,
    Shape,
    check_float,
    check_shape,
    register,
)
from arah.recipe.cost import EvalCost
from arah.tensor_id import TensorSpec

__all__ = [
    "FromFunction",
    "ImportCache",
    "Imported",
    "from_function",
    "imported",
    "registered_functions",
    "weight_function",
]

_KWARGS_MAX_DEPTH = 32
_EXACT_INT_LIMIT = 2**53
# 64-bit integer dtypes can hold values float64 cannot represent; narrower ones cannot.
_WIDE_INTS = (torch.int64, torch.uint64)


# --------------------------------------------------------------------------- from_function


def _kwarg_value(v: object, field: str, strict: bool, depth: int) -> Any:
    """Normalize one kwargs value to canonical-JSON data (``strict``: exact JSON types)."""
    if depth > _KWARGS_MAX_DEPTH:
        raise FieldError(field, f"{field} nests deeper than {_KWARGS_MAX_DEPTH} levels")
    if type(v) is str:
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            raise FieldError(field, f"{field} contains a lone surrogate") from None
        return v
    if v is None or type(v) is bool or type(v) is int:
        return v
    if type(v) is float:
        return math.nan if math.isnan(v) else v
    if type(v) is list or (not strict and type(v) is tuple):
        return [_kwarg_value(x, f"{field}[{i}]", strict, depth + 1) for i, x in enumerate(v)]
    if type(v) is dict:
        out: dict[str, Any] = {}
        for k, x in v.items():
            if type(k) is not str:
                raise FieldError(field, f"{field} keys must be strings, got {k!r}")
            out[k] = _kwarg_value(x, f"{field}.{k}", strict, depth + 1)
        return out
    if not strict:
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return check_float(v, field)
    raise FieldError(
        field,
        f"{field} must be canonical-JSON data (None, bool, int, float, str, list, dict with "
        f"str keys), got {type(v).__name__} {safe_repr(v)}",
    )


def _check_kwargs(kwargs: object, strict: bool) -> dict[str, Any]:
    if type(kwargs) is not dict:
        raise FieldError("kwargs", f"kwargs must be a dict, got {type(kwargs).__name__}")
    out = _kwarg_value(kwargs, "kwargs", strict, 0)
    if "shape" in out:
        raise FieldError("kwargs", "kwargs cannot contain 'shape': it is passed positionally")
    try:
        canonical_dumps(out)
    except (CanonicalFormError, CanonicalTypeError) as e:
        raise FieldError("kwargs", f"kwargs are not canonical-JSON-able: {e}") from None
    result: dict[str, Any] = out
    return result


def _floats(v: Any, out: list[float]) -> None:
    if type(v) is float:
        out.append(v)
    elif type(v) is list:
        for x in v:
            _floats(x, out)
    elif type(v) is dict:
        for k in sorted(v):
            _floats(v[k], out)


def _source_sha256(fn: Callable[..., Any], name: str) -> str:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError) as e:
        raise RecipeError(f"cannot read the source of {name}: {e}") from None
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


# key "module:qualname" -> (function, source_sha256). Process-wide and default-deny: the
# only functions a recipe can name are ones this process registered by importing them.
_FUNCTIONS: dict[str, tuple[Callable[..., Any], str]] = {}
_FUNCTIONS_LOCK = threading.Lock()


def _before_fork() -> None:
    _FUNCTIONS_LOCK.acquire()


def _after_fork_in_parent() -> None:
    _FUNCTIONS_LOCK.release()


def _after_fork_in_child() -> None:
    global _FUNCTIONS_LOCK
    _FUNCTIONS_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )


def _check_dotted(value: str, what: str) -> None:
    """Raise unless ``value`` is a dotted Python identifier (``a.b_c``; no ``:``)."""
    if not (value and all(part.isidentifier() for part in value.split("."))):
        raise RecipeError(f"{what} {value!r} must be a dotted Python identifier (like pkg.mod)")


def _check_pinnable(fn: object) -> tuple[str, str]:
    """Return ``(module, qualname)`` of a plain module-level function, or raise RecipeError.

    Checks the code object, not just the (rewritable) ``__name__``/``__qualname__``.
    """
    if not inspect.isfunction(fn):
        raise RecipeError(
            f"weight functions must be plain Python functions defined at module level; "
            f"{safe_repr(fn)} is a {type(fn).__name__} with no readable source"
        )
    module, qualname = fn.__module__, fn.__qualname__
    code = fn.__code__
    name = f"{module}:{qualname}"
    if code.co_name == "<lambda>":
        raise RecipeError(f"cannot pin a lambda ({name}) as a weight function; use a def")
    if "<locals>" in code.co_qualname or "<locals>" in qualname:
        raise RecipeError(
            f"cannot pin {name}: it is defined inside a function (<locals>); move it to "
            "module level"
        )
    if fn.__closure__ is not None:
        raise RecipeError(f"cannot pin {name}: it is a closure over enclosing variables")
    if qualname != code.co_qualname:
        raise RecipeError(
            f"cannot pin {name}: its __qualname__ was rewritten (the code says "
            f"{code.co_qualname!r}); register the function under its real name"
        )
    if module in (None, "__main__"):
        raise RecipeError(
            f"cannot pin {name}: functions in __main__ are not part of an importable module; "
            "move it into a module"
        )
    if fn.__globals__.get("__name__") != module:
        raise RecipeError(
            f"cannot pin {name}: its __module__ was rewritten (it was defined in module "
            f"{fn.__globals__.get('__name__')!r}); register the function where it is defined"
        )
    _check_dotted(module, "module")
    _check_dotted(qualname, "qualname")
    return module, qualname


def weight_function[F: Callable[..., Any]](fn: F) -> F:
    """Decorator registering ``fn`` so :func:`from_function` recipes may name it.

    Records ``fn`` under ``"module:qualname"`` with the SHA-256 of its source, hashed now,
    at decoration time, in a process-wide registry (thread-safe). Re-registration is
    latest-wins: the same object again is a no-op, and a new object under the same key
    (for example after ``importlib.reload``) replaces the entry, even if its source hash
    changed. Constructions built from the replaced object then refuse to be rebuilt from it
    (stale reference), and recipes recording the old hash fail the drift check on load.
    Loading a recipe only ever looks names up in this registry, so the module defining
    ``fn`` must be imported first.
    """
    module, qualname = _check_pinnable(fn)
    key = f"{module}:{qualname}"
    with _FUNCTIONS_LOCK:
        existing = _FUNCTIONS.get(key)
        if existing is not None and existing[0] is fn:
            return fn
        _FUNCTIONS[key] = (fn, _source_sha256(fn, key))
    return fn


def registered_functions() -> tuple[str, ...]:
    """Every registered weight function key (``"module:qualname"``), sorted."""
    with _FUNCTIONS_LOCK:
        return tuple(sorted(_FUNCTIONS))


def _lookup(key: str) -> tuple[Callable[..., Any], str] | None:
    with _FUNCTIONS_LOCK:
        return _FUNCTIONS.get(key)


# Thread-local depth counter enabling pinned-record deserialization of FromFunction nodes
# whose function is unregistered or whose source hash changed (used only by checkout of
# pinned records and verify_commit; public from_json stays strict default-deny).
_PINNED_LOAD = threading.local()


def _is_pinned_load() -> bool:
    return bool(getattr(_PINNED_LOAD, "depth", 0))


@contextmanager
def _allow_unverified_functions() -> Iterator[None]:
    """Internal: allow :class:`FromFunction` deserialization to keep metadata when a
    function is missing or its source hash changed (the resulting node refuses evaluation)."""
    depth = getattr(_PINNED_LOAD, "depth", 0)
    _PINNED_LOAD.depth = depth + 1
    try:
        yield
    finally:
        _PINNED_LOAD.depth = depth


@register
@dataclass(frozen=True, eq=False)
class FromFunction(Construction):
    """The tensor returned by a registered user function ``fn(shape, **kwargs)``.

    ``fn`` must be decorated with :func:`weight_function` (a plain module-level function:
    no lambdas, closures, ``__main__`` functions or builtins). Functions wrapped by any other
    decorator are rejected on purpose: the wrapper's code says ``<locals>`` and it closes over
    the wrapped function, and the decorator's body would escape the source hash. Put
    ``@weight_function`` on an undecorated ``def``. ``kwargs`` must be
    canonical-JSON data. ``fn`` must return a float64 CPU tensor of exactly ``shape``
    without grad; it is copied (contiguous) and its NaNs canonicalized.
    JSON: ``{"module", "qualname", "source_sha256", "shape", "kwargs"}``.

    Loading is default-deny: :func:`~arah.recipe.base.from_json` resolves
    ``module:qualname`` in the process registry only, never by import, and refuses a
    registered function whose source hash differs from the recorded one.

    The source hash is taken when ``fn`` is decorated. It is a drift guard, not a proof of
    identical values. It covers only the
    text ``inspect.getsource`` returns for ``fn`` itself: it does not cover helpers or
    globals ``fn`` calls or reads, the bodies of decorators wrapping it, or the versions of
    libraries it depends on (torch included), and it hashes the file on disk, which can
    differ from the code actually running if the file was edited after import. That is why
    the kind is ``user_code``: rebuilds of trees containing it carry no bit-exactness
    guarantee.
    """

    kind: ClassVar[str] = "from_function"
    user_code: ClassVar[bool] = True
    fn: Callable[..., Any] | None
    fixed_shape: Shape
    kwargs: dict[str, Any] = field(default_factory=dict)
    _: KW_ONLY
    _pinned: InitVar[tuple[str, str, str, Literal["missing", "changed"], str] | None] = None

    def __post_init__(
        self,
        _pinned: tuple[str, str, str, Literal["missing", "changed"], str] | None,
    ) -> None:
        if _pinned is not None:
            if not _is_pinned_load() or self.fn is not None:
                raise FieldError("fn", "from_function._pinned is internal; use from_function()")
            module, qualname, sha, status, reason = _pinned
            shape = check_shape(self.fixed_shape, "shape")
            kwargs = _check_kwargs(self.kwargs, strict=True)
            object.__setattr__(self, "fixed_shape", shape)
            object.__setattr__(self, "kwargs", kwargs)
            object.__setattr__(self, "_fn_identity", (module, qualname, sha))
            object.__setattr__(self, "_pinned_status", status)
            object.__setattr__(self, "_pinned_reason", reason)
            return
        fn = self.fn
        try:
            module, qualname = _check_pinnable(fn)
        except RecipeError as e:
            raise FieldError("fn", f"from_function: {e}") from None
        assert fn is not None
        name = f"{module}:{qualname}"
        entry = _lookup(name)
        if entry is None:
            raise FieldError(
                "fn",
                f"from_function needs a registered weight function; {name} is not registered: "
                "decorate it with @arah.recipe.weight_function",
            )
        if entry[0] is not fn:
            raise FieldError(
                "fn",
                f"stale reference: {name} was re-registered (module reloaded?); use the "
                "current function",
            )
        sha = entry[1]
        shape = check_shape(self.fixed_shape, "shape")
        kwargs = _check_kwargs(self.kwargs, strict=False)
        try:
            inspect.signature(fn).bind(shape, **kwargs)
        except TypeError as e:
            raise FieldError(
                "kwargs", f"kwargs do not match the signature of {name}: {e}"
            ) from None
        object.__setattr__(self, "fixed_shape", shape)
        object.__setattr__(self, "kwargs", kwargs)
        object.__setattr__(self, "_fn_identity", (module, qualname, sha))
        object.__setattr__(self, "_pinned_status", None)

    @property
    def source_sha256(self) -> str:
        """SHA-256 (hex) of ``inspect.getsource(fn)`` encoded as UTF-8."""
        sha: str = self.__dict__["_fn_identity"][2]
        return sha

    def _name(self) -> str:
        module, qualname, _ = self.__dict__["_fn_identity"]
        return f"{module}:{qualname}"

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.fixed_shape

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        if self.fn is None:
            reason: str = self.__dict__.get(
                "_pinned_reason",
                f"from_function {self._name()} is pinned and cannot be rebuilt",
            )
            raise RecipeError(reason)
        try:
            out = self.fn(tuple(shape), **copy.deepcopy(self.kwargs))
        except ArahError:
            raise
        except Exception as e:  # user code: report it against the function, keep the cause
            raise RecipeError(
                f"from_function {self._name()} raised {type(e).__name__}: {e}; fix the "
                "function or its kwargs"
            ) from e
        if not (
            type(out) is torch.Tensor
            and out.dtype == torch.float64
            and out.device.type == "cpu"
            and tuple(out.shape) == shape
            and not out.requires_grad
        ):
            desc = (
                f"{out.dtype} {out.device} tensor of shape {tuple(out.shape)} "
                f"(requires_grad={out.requires_grad})"
                if isinstance(out, torch.Tensor)
                else type(out).__name__
            )
            del out
            raise RecipeError(
                f"from_function {self._name()} must return a plain float64 cpu tensor of "
                f"shape {shape} without grad, got {desc}"
            )
        return out.clone(memory_format=torch.contiguous_format)

    def _cost(self, shape: Shape) -> EvalCost:
        # The function's output and arah's copy of it. What the function does inside is
        # user code and is not counted.
        n = math.prod(shape)
        return EvalCost(16 * n, 2 * n)

    def params(self) -> dict[str, Any]:
        module, qualname, sha = self.__dict__["_fn_identity"]
        return {
            "module": module,
            "qualname": qualname,
            "source_sha256": sha,
            "shape": list(self.fixed_shape),
            "kwargs": copy.deepcopy(self.kwargs),
        }

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        strs: dict[str, str] = {}
        for key in ("module", "qualname", "source_sha256"):
            v = r.raw(key)
            if type(v) is not str or not v:
                raise r.error(key, f"must be a non-empty string, got {type(v).__name__} {v!r}")
            strs[key] = v
        if not HEX64_RE.fullmatch(strs["source_sha256"]):
            raise r.error("source_sha256", "must be 64 lowercase hex characters")
        shape = r.get_int_list("shape")
        try:
            kwargs = _check_kwargs(r.raw("kwargs"), strict=True)
        except FieldError as e:
            raise r.error(e.field, str(e)) from None
        for key in ("module", "qualname"):
            try:
                _check_dotted(strs[key], key)
            except RecipeError as e:
                raise r.error(key, str(e)) from None
        name = f"{strs['module']}:{strs['qualname']}"
        expected = strs["source_sha256"]
        entry = _lookup(name)  # registry only: never import what a document names
        if entry is None:
            msg = (
                f"function {name} is not registered in this process; import the module that "
                "defines it (decorated with @weight_function) before loading"
            )
            if _is_pinned_load():
                return {
                    "fn": None,
                    "fixed_shape": tuple(shape),
                    "kwargs": kwargs,
                    "_pinned": (strs["module"], strs["qualname"], expected, "missing", msg),
                }
            raise r.error("qualname", msg)
        fn, actual = entry
        if actual != expected:
            msg = (
                f"source of {name} changed: the recipe pins source_sha256 {expected} but the "
                f"registered function hashes to {actual}; restore the original function or "
                "re-author the recipe"
            )
            if _is_pinned_load():
                return {
                    "fn": None,
                    "fixed_shape": tuple(shape),
                    "kwargs": kwargs,
                    "_pinned": (strs["module"], strs["qualname"], expected, "changed", msg),
                }
            raise r.error("source_sha256", msg)
        if _is_pinned_load():
            try:
                inspect.signature(fn).bind(tuple(shape), **kwargs)
            except TypeError as e:
                msg = f"kwargs do not match the signature of {name}: {e}"
                return {
                    "fn": None,
                    "fixed_shape": tuple(shape),
                    "kwargs": kwargs,
                    "_pinned": (strs["module"], strs["qualname"], expected, "changed", msg),
                }
        return {"fn": fn, "fixed_shape": tuple(shape), "kwargs": kwargs}

    def _own_constants(self) -> tuple[float, ...]:
        out: list[float] = []
        _floats(self.kwargs, out)
        return tuple(out)


# --------------------------------------------------------------------------- imported


def _check_source(source: object) -> str:
    problem = text_problem(source)
    if problem is not None:
        raise FieldError("source", f"imported source {problem}")
    return str(source)


def _check_exact(t: torch.Tensor, what: str) -> None:
    """Raise unless every value of ``t`` converts to float64 exactly."""
    dtype = t.dtype
    if t.is_complex():
        del t
        raise RecipeError(
            f"{what} is {dtype}: complex tensors cannot be recipe values (recipes are "
            "real-valued); import the real and imaginary parts separately"
        )
    if dtype in _WIDE_INTS:
        x = t.view(torch.int64)
        big = (x >= _EXACT_INT_LIMIT) | (x <= -_EXACT_INT_LIMIT)
        if dtype != torch.int64:  # uint64 above 2**63 views as negative
            big = big | (x < 0)
        bad = bool(big.any())
        del big, x, t
        if bad:
            raise RecipeError(
                f"{what} is {dtype} with values |v| >= 2**53, which float64 cannot "
                "represent exactly; rescale or split it first"
            )


def _stored_copy(tensor: object) -> torch.Tensor:
    """A private canonical copy: detached, CPU, contiguous, exact-checked, canonical NaNs."""
    if not isinstance(tensor, torch.Tensor):
        got_type = type(tensor).__name__
        del tensor
        raise RecipeError(f"imported needs a torch.Tensor, got {got_type}")
    if tensor.layout != torch.strided:
        layout = tensor.layout
        del tensor
        raise RecipeError(f"cannot import a {layout} tensor; use .to_dense()")
    if tensor.device.type == "meta":
        del tensor
        raise RecipeError("cannot import a meta tensor: it has no data")
    if tensor.is_quantized:
        del tensor
        raise RecipeError("cannot import a quantized tensor; dequantize it first")
    # One copy whatever the device (a CUDA blob is not copied to CPU and then cloned again).
    t = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
    del tensor
    t = t.resolve_conj().resolve_neg()
    try:
        tensor_id.dtype_name(t.dtype)  # supported dtypes only
        _check_exact(t, "imported tensor")
        # The copy is ours; a NaN-free one is returned as is.
        return canonicalize_nan(t).contiguous()
    except BaseException:
        del t
        raise


class ImportCache:
    """A memoizing ``resolve_import`` for loading many recipes that share imported blobs.

    Wrap a resolver (``digest -> torch.Tensor``) and pass the cache as ``resolve_import``
    to every ``from_json`` of one load. The first ``imported`` construction of a digest
    calls the resolver and makes the canonical copy; every later one with that digest
    (in any recipe parsed with this cache) shares that copy, so N recipes using one blob
    hold it once and the resolver runs once per digest. The shared copy is private and
    never written, so sharing it is safe. Keep a cache for one load only: it holds every
    blob it has seen.
    """

    def __init__(self, resolver: Callable[[str], torch.Tensor]) -> None:
        if not callable(resolver):
            raise RecipeError(
                f"ImportCache needs a callable resolver, got {type(resolver).__name__}"
            )
        self._resolver = resolver
        self._canonical: dict[str, torch.Tensor] = {}

    def __call__(self, digest: str) -> torch.Tensor:
        """Resolve ``digest``: a clone of the shared canonical copy when one exists (the
        shared copy stays private, so a caller cannot corrupt it), else the resolver's
        tensor."""
        hit = self._canonical.get(digest)
        return hit.clone() if hit is not None else self._resolver(digest)

    def __len__(self) -> int:
        """Number of distinct blobs held."""
        return len(self._canonical)


@register
@dataclass(frozen=True, eq=False)
class Imported(Construction):
    """An existing tensor pinned by digest, held privately as a detached CPU copy.

    The constructor takes the tensor as ``data`` (an init-only argument, not a field) and
    keeps its own copy; :attr:`tensor` returns a fresh clone, so neither the caller's
    original nor any returned tensor can change the construction.

    The copy is canonical: every NaN becomes the pinned canonical NaN of its dtype
    (:data:`arah._nan.CANONICAL_NAN_BITS`), matching the arah NaN rule, and the digest
    identifies that canonicalized tensor (so a tensor with NaN payloads imports under the
    digest of its canonical form). Complex tensors and 64-bit integers with any
    ``|v| >= 2**53`` are rejected at construction because they cannot be evaluated exactly.

    JSON: ``{"digest", "spec", "source"}`` only; :func:`~arah.recipe.base.from_json` needs
    ``resolve_import`` to fetch the bytes, checks their spec, then makes the one canonical
    copy and digest and compares it with the recorded digest (``expect_digest``). Equality
    and hashing follow the digest. :meth:`evaluate` converts exactly to float64;
    :attr:`spec` keeps the original dtype for the final cast.

    ``dataclasses.replace`` and ``copy.replace`` are unsupported (they cannot carry the
    private tensor) and raise :class:`~arah.errors.RecipeError`; build a new one with
    :func:`imported`.

    Loading through an :class:`ImportCache` (``from_json(..., resolve_import=cache)``)
    shares one canonical copy between every imported construction of the same digest:
    the resolver is called once per digest and the bytes are copied and hashed once.
    """

    kind: ClassVar[str] = "imported"
    data: InitVar[torch.Tensor | None] = None
    source: str = ""
    _: KW_ONLY
    expect_digest: InitVar[str | None] = None
    import_cache: InitVar[ImportCache | None] = None

    def __post_init__(
        self,
        data: torch.Tensor | None,
        expect_digest: str | None,
        import_cache: ImportCache | None,
    ) -> None:
        loading = expect_digest is not None
        where = "digest" if loading else "tensor"
        shared = None
        if import_cache is not None and expect_digest is not None:
            shared = import_cache._canonical.get(expect_digest)
        if shared is not None:  # already copied, hashed and checked under this digest
            t, dg, spec = shared, expect_digest, TensorSpec(tuple(shared.shape), shared.dtype)
        else:
            if data is None:
                raise FieldError(
                    "tensor",
                    "Imported needs its tensor (data); dataclasses.replace is unsupported on "
                    "imported constructions, build a new one with imported(tensor, source)",
                )
            try:
                t = _stored_copy(data)
                spec = TensorSpec(tuple(t.shape), t.dtype)
                dg = tensor_id.digest(t)
            except RecipeError as e:
                raise FieldError(where, str(e)) from None
            if loading and dg != expect_digest:
                raise FieldError(
                    "digest",
                    f"resolve_import returned a tensor with digest {dg} (after NaN "
                    f"canonicalization) but the recipe pins digest {expect_digest}; the blob "
                    "is wrong or corrupted",
                )
            if import_cache is not None and loading:
                import_cache._canonical[dg] = t
        object.__setattr__(self, "source", _check_source(self.source))
        object.__setattr__(self, "_imported_tensor", t)
        object.__setattr__(self, "_imported_pin", (dg, spec))

    def __repr__(self) -> str:
        spec = self.spec
        return (
            f"Imported(digest={self.tensor_digest!r}, spec=TensorSpec(shape={spec.shape}, "
            f"dtype={spec.dtype}), source={self.source!r})"
        )

    def __replace__(self, **changes: Any) -> Imported:
        raise RecipeError(
            "replace() is unsupported on imported constructions (the tensor is private); "
            "build a new one with imported(tensor, source)"
        )

    def _stored(self) -> torch.Tensor:
        t: torch.Tensor = self.__dict__["_imported_tensor"]
        return t

    @property
    def tensor(self) -> torch.Tensor:
        """A clone of the stored (canonical) tensor in its original dtype."""
        return self._stored().clone()

    @property
    def spec(self) -> TensorSpec:
        """Shape and original dtype of the imported tensor."""
        spec: TensorSpec = self.__dict__["_imported_pin"][1]
        return spec

    @property
    def tensor_digest(self) -> str:
        """:func:`arah.tensor_id.digest` of the canonicalized imported tensor."""
        dg: str = self.__dict__["_imported_pin"][0]
        return dg

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.spec.shape

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        t = self._stored()
        _check_exact(t, f"imported tensor ({self.source})")  # backstop; checked at construction
        return t.to(torch.float64, copy=True)

    def _cost(self, shape: Shape) -> EvalCost:
        n = math.prod(shape)  # the float64 copy, and the exactness masks of 64-bit ints
        return EvalCost(8 * n + 3 * n, 4 * n)

    def params(self) -> dict[str, Any]:
        return {"digest": self.tensor_digest, "spec": self.spec.to_json(), "source": self.source}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        dg = r.raw("digest")
        if type(dg) is not str or not HEX64_RE.fullmatch(dg):
            raise r.error("digest", f"must be 64 lowercase hex characters, got {dg!r}")
        raw_spec = r.raw("spec")
        if type(raw_spec) is not dict:
            raise r.error("spec", f"must be an object, got {type(raw_spec).__name__}")
        try:
            spec = TensorSpec.from_json(raw_spec)
        except RecipeError as e:
            raise r.error("spec", str(e)) from None
        source = r.raw("source")
        if type(source) is not str:
            raise r.error("source", f"must be a string, got {type(source).__name__}")
        if r.resolve_import is None:
            raise r.error(
                "digest",
                f"imported tensor {dg} needs tensor blob bytes to load; pass "
                "resolve_import (digest -> torch.Tensor) to from_json",
            )
        cache = r.resolve_import if isinstance(r.resolve_import, ImportCache) else None
        if cache is not None:
            hit = cache._canonical.get(dg)
            if hit is not None:
                got = TensorSpec(tuple(hit.shape), hit.dtype)
                if got != spec:
                    raise r.error(
                        "spec",
                        f"imported tensor {dg} has spec {got.to_json()} but the recipe pins "
                        f"{spec.to_json()}",
                    )
                return {"source": source, "expect_digest": dg, "import_cache": cache}
        try:
            raw = r.resolve_import(dg)
        except ArahError:
            raise
        except Exception as e:  # the resolver is caller code; report it against the digest
            raise r.error(
                "digest",
                f"resolve_import failed for imported tensor {dg}: {type(e).__name__}: {e}",
            ) from e
        if not isinstance(raw, torch.Tensor):
            got_type = type(raw).__name__
            del raw
            raise r.error("digest", f"resolve_import returned {got_type}, not a torch.Tensor")
        try:
            got = TensorSpec(tuple(raw.shape), raw.dtype)  # cheap: no copy, no hashing
        except RecipeError as e:
            del raw
            raise r.error("digest", f"resolve_import returned an unusable tensor: {e}") from None
        if got != spec:
            del raw
            raise r.error(
                "spec",
                f"resolve_import returned a tensor with spec {got.to_json()} but the recipe "
                f"pins {spec.to_json()}",
            )
        # The constructor makes the single canonical copy and digest, and compares.
        return {"data": raw, "source": source, "expect_digest": dg, "import_cache": cache}


# --------------------------------------------------------------------------- factories


def from_function(
    fn: Callable[..., torch.Tensor], shape: Sequence[int], **kwargs: Any
) -> FromFunction:
    """``fn(shape, **kwargs)`` from a module-level function pinned by its source hash."""
    return FromFunction(fn, check_shape(shape, "shape"), kwargs)


def imported(tensor: torch.Tensor, source: str) -> Imported:
    """Pin ``tensor`` (copied, detached, on CPU) by digest; ``source`` says where it came from."""
    return Imported(tensor, source)
