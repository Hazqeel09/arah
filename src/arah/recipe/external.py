"""External constructions: values produced by user code or imported from outside arah.

* :func:`from_function` calls a module-level function the user installed, identified by
  ``module`` + ``qualname`` and pinned by the SHA-256 of its source. Nothing executable is
  ever stored: deserialization re-imports the function and refuses it if its source changed.
* :func:`imported` pins an existing tensor by its digest. Serialization stores only the
  digest, spec and a provenance string; the bytes come back through ``resolve_import``.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah.errors import CanonicalFormError, CanonicalTypeError, RecipeError
from arah.recipe.base import (
    Construction,
    FieldError,
    ParamReader,
    Shape,
    check_float,
    check_shape,
    register,
)
from arah.tensor_id import TensorSpec

__all__ = [
    "FromFunction",
    "Imported",
    "from_function",
    "imported",
]

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_KWARGS_MAX_DEPTH = 32
_EXACT_INT_LIMIT = 2**53
# 64-bit integer dtypes can hold values float64 cannot represent; narrower ones cannot.
_WIDE_INTS = tuple(d for d in (torch.int64, getattr(torch, "uint64", None)) if d is not None)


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
        f"str keys), got {type(v).__name__} {v!r}",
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


def _resolve(module: str, qualname: str) -> Any:
    """Import ``module`` and walk ``qualname``; raise RecipeError if anything is missing."""
    try:
        obj: Any = importlib.import_module(module)
    except ImportError as e:
        raise RecipeError(
            f"cannot import module {module!r} for from_function: {e}; install it so it is "
            "importable"
        ) from None
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise RecipeError(
                f"module {module!r} has no attribute path {qualname!r} (missing {part!r})"
            ) from None
    return obj


@register
@dataclass(frozen=True, eq=False)
class FromFunction(Construction):
    """The tensor returned by a user's module-level function ``fn(shape, **kwargs)``.

    ``fn`` must be a plain Python function reachable by import as ``fn.__module__`` +
    ``fn.__qualname__`` (no lambdas, closures, ``__main__`` functions or builtins), and its
    source is pinned by SHA-256. ``kwargs`` must be canonical-JSON data. ``fn`` must return
    a float64 CPU tensor of exactly ``shape`` without grad; it is copied (contiguous) and its
    NaNs canonicalized. JSON: ``{"module", "qualname", "source_sha256", "shape", "kwargs"}``.

    ``user_code`` marks constructions that run user code when evaluated, so reports can
    flag them; arah never stores or executes anything but the installed function.
    """

    kind: ClassVar[str] = "from_function"
    user_code: ClassVar[bool] = True
    fn: Callable[..., Any]
    fixed_shape: Shape
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fn = self.fn
        if not inspect.isfunction(fn):
            raise FieldError(
                "fn",
                f"from_function needs a plain Python function defined at module level; "
                f"{fn!r} is a {type(fn).__name__} with no importable source",
            )
        module, qualname = fn.__module__, fn.__qualname__
        name = f"{module}.{qualname}"
        if fn.__name__ == "<lambda>":
            raise FieldError("fn", f"from_function cannot pin a lambda ({name}); use a def")
        if "<locals>" in qualname:
            raise FieldError(
                "fn",
                f"from_function cannot pin {name}: it is defined inside a function "
                "(<locals>), so it cannot be re-imported; move it to module level",
            )
        if module in (None, "__main__"):
            raise FieldError(
                "fn",
                f"from_function cannot pin {name}: functions in __main__ cannot be "
                "re-imported; move it into an installed module",
            )
        try:
            resolved = _resolve(module, qualname)
        except RecipeError as e:
            raise FieldError("fn", str(e)) from None
        if resolved is not fn:
            raise FieldError(
                "fn",
                f"{name} does not resolve back to this function by import; "
                "pass the module-level function itself",
            )
        try:
            sha = _source_sha256(fn, name)
        except RecipeError as e:
            raise FieldError("fn", str(e)) from None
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

    @property
    def source_sha256(self) -> str:
        """SHA-256 (hex) of ``inspect.getsource(fn)`` encoded as UTF-8."""
        sha: str = self.__dict__["_fn_identity"][2]
        return sha

    def _name(self) -> str:
        module, qualname, _ = self.__dict__["_fn_identity"]
        return f"{module}.{qualname}"

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.fixed_shape

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        out = self.fn(tuple(shape), **copy.deepcopy(self.kwargs))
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
            raise RecipeError(
                f"from_function {self._name()} must return a plain float64 cpu tensor of "
                f"shape {shape} without grad, got {desc}"
            )
        return out.clone(memory_format=torch.contiguous_format)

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
        if not _SHA256_RE.fullmatch(strs["source_sha256"]):
            raise r.error("source_sha256", "must be 64 lowercase hex characters")
        shape = r.get_int_list("shape")
        try:
            kwargs = _check_kwargs(r.raw("kwargs"), strict=True)
        except FieldError as e:
            raise r.error(e.field, str(e)) from None
        module, qualname = strs["module"], strs["qualname"]
        name = f"{module}.{qualname}"
        try:
            fn = _resolve(module, qualname)
        except RecipeError as e:
            raise r.error("qualname", str(e)) from None
        if not inspect.isfunction(fn):
            raise r.error("qualname", f"{name} is a {type(fn).__name__}, not a function")
        try:
            actual = _source_sha256(fn, name)
        except RecipeError as e:
            raise r.error("qualname", str(e)) from None
        expected = strs["source_sha256"]
        if actual != expected:
            raise r.error(
                "source_sha256",
                f"source of {name} changed: the recipe pins source_sha256 {expected} but the "
                f"installed function hashes to {actual}; restore the original function or "
                "re-author the recipe",
            )
        return {"fn": fn, "fixed_shape": tuple(shape), "kwargs": kwargs}

    def _own_constants(self) -> tuple[float, ...]:
        out: list[float] = []
        _floats(self.kwargs, out)
        return tuple(out)


# --------------------------------------------------------------------------- imported


def _check_source(source: object) -> str:
    if type(source) is not str or not source:
        raise FieldError("source", f"imported source must be a non-empty string, got {source!r}")
    try:
        source.encode("utf-8")
    except UnicodeEncodeError:
        raise FieldError("source", "imported source contains a lone surrogate") from None
    return source


def _stored_copy(tensor: object) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise FieldError("tensor", f"imported needs a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout != torch.strided:
        raise FieldError("tensor", f"cannot import a {tensor.layout} tensor; use .to_dense()")
    if tensor.device.type == "meta":
        raise FieldError("tensor", "cannot import a meta tensor: it has no data")
    if tensor.is_quantized:
        raise FieldError("tensor", "cannot import a quantized tensor; dequantize it first")
    t = tensor.detach().cpu().clone(memory_format=torch.contiguous_format)
    return t.resolve_conj().resolve_neg()


@register
@dataclass(frozen=True, eq=False)
class Imported(Construction):
    """An existing tensor pinned by digest (held in memory as a detached CPU copy).

    JSON: ``{"digest", "spec", "source"}`` only; :func:`~arah.recipe.base.from_json` needs
    ``resolve_import`` to fetch the bytes and verifies their digest and spec. Equality and
    hashing follow the digest. :meth:`evaluate` converts exactly to float64: every float dtype
    (float8 through float64) and bool always; integers only when every ``|v| < 2**53``;
    complex raises. :attr:`spec` keeps the original dtype for the final cast.
    ``tensor`` is the stored copy: never mutate it.
    """

    kind: ClassVar[str] = "imported"
    tensor: torch.Tensor = field(repr=False)
    source: str

    def __post_init__(self) -> None:
        t = _stored_copy(self.tensor)
        source = _check_source(self.source)
        try:
            spec = TensorSpec(tuple(t.shape), t.dtype)
            dg = tensor_id.digest(t)
        except RecipeError as e:
            raise FieldError("tensor", str(e)) from None
        object.__setattr__(self, "tensor", t)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "_imported_pin", (dg, spec))

    @property
    def spec(self) -> TensorSpec:
        """Shape and original dtype of the imported tensor."""
        spec: TensorSpec = self.__dict__["_imported_pin"][1]
        return spec

    @property
    def tensor_digest(self) -> str:
        """:func:`arah.tensor_id.digest` of the imported tensor."""
        dg: str = self.__dict__["_imported_pin"][0]
        return dg

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.spec.shape

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        t = self.tensor
        if t.is_complex():
            raise RecipeError(
                f"imported tensor ({self.source}) is {t.dtype}: complex tensors cannot be "
                "recipe values (recipes are real-valued); import the real and imaginary "
                "parts separately"
            )
        if t.dtype in _WIDE_INTS:
            x = t.view(torch.int64)
            big = (x >= _EXACT_INT_LIMIT) | (x <= -_EXACT_INT_LIMIT)
            if t.dtype != torch.int64:  # uint64 above 2**63 views as negative
                big = big | (x < 0)
            if bool(big.any()):
                raise RecipeError(
                    f"imported {t.dtype} tensor ({self.source}) has values with |v| >= 2**53, "
                    "which float64 cannot represent exactly; rescale or split it first"
                )
        return t.to(torch.float64, copy=True)

    def params(self) -> dict[str, Any]:
        return {"digest": self.tensor_digest, "spec": self.spec.to_json(), "source": self.source}

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        dg = r.raw("digest")
        if type(dg) is not str or not _SHA256_RE.fullmatch(dg):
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
        t = r.resolve_import(dg)
        if not isinstance(t, torch.Tensor):
            raise r.error(
                "digest", f"resolve_import returned {type(t).__name__}, not a torch.Tensor"
            )
        try:
            got = TensorSpec(tuple(t.shape), t.dtype)
        except RecipeError as e:
            raise r.error("digest", f"resolve_import returned an unsupported tensor: {e}") from None
        if got != spec:
            raise r.error(
                "spec",
                f"resolve_import returned a tensor with spec {got.to_json()} but the recipe "
                f"pins {spec.to_json()}",
            )
        try:
            actual = tensor_id.digest(t)
        except RecipeError as e:
            raise r.error(
                "digest", f"resolve_import returned an undigestable tensor: {e}"
            ) from None
        if actual != dg:
            raise r.error(
                "digest",
                f"resolve_import returned a tensor with digest {actual} but the recipe pins "
                f"digest {dg}; the blob is wrong or corrupted",
            )
        return {"tensor": t, "source": source}


# --------------------------------------------------------------------------- factories


def from_function(
    fn: Callable[..., torch.Tensor], shape: Sequence[int], **kwargs: Any
) -> FromFunction:
    """``fn(shape, **kwargs)`` from a module-level function pinned by its source hash."""
    return FromFunction(fn, check_shape(shape, "shape"), kwargs)


def imported(tensor: torch.Tensor, source: str) -> Imported:
    """Pin ``tensor`` (copied, detached, on CPU) by digest; ``source`` says where it came from."""
    return Imported(tensor, source)
