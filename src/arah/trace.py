"""Lightweight, zero-overhead-when-inactive diagnostic call tracer (``arah.trace``).

Provides :func:`trace_calls`, :class:`TraceSession`, :class:`TraceEvent`, and :func:`read_trace`
for thread-safe JSONL performance and error telemetry across selected ``arah`` entrypoints.

Design invariants:
* **Zero overhead when inactive:** importing :mod:`arah.trace` installs zero hooks, performs
  zero monkeypatching, and eagerly imports neither ``torch`` nor ``arah.store``.
* **Clean restoration & nestability:** active hooks are reference-counted per ``(object, attr)``
  under an ``RLock`` so nested and concurrent :func:`trace_calls` blocks share one wrapper and
  always restore the exact original callable (including PEP 562 lazy-export caches) in ``finally``.
* **No data/holdout leakage:** optional ``input_shapes`` records ONLY structural types, shapes,
  dtypes, and container lengths — NEVER raw tensor values, scalar values, or holdout scores.
* **Strict JSON & off-POSIX safe:** emits ``allow_nan=False`` UTF-8 JSONL with zero ``fcntl``
  or POSIX-only dependencies.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import math
import os
import sys
import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TextIO

from arah.errors import ArahError

__all__ = [
    "DEFAULT_TRACE_TARGETS",
    "TraceEvent",
    "TraceSession",
    "read_trace",
    "trace_calls",
]

TraceStatus = Literal["ok", "error"]

DEFAULT_TRACE_TARGETS: tuple[tuple[str, str], ...] = (
    ("arah.fb.solvers", "ridge_fit"),
    ("arah.fb.solvers", "stream_ridge_fit"),
    ("arah.fb.solvers", "null_space_fit"),
    ("arah.fb.solvers", "rlda_fit"),
    ("arah.fb.solvers", "multinomial_irls_fit"),
    ("arah.fb.construct", "solve_residual_block"),
    ("arah.fb.failure_analysis", "analyze_failures"),
    ("arah.fb.epistasis", "walsh_hadamard_epistasis"),
    ("arah.eval.panels", "summarize_panel"),
    ("arah.eval.panels", "summarize_calibration"),
    ("arah.eval.sequential", "grapa_eprocess"),
    ("arah.eval.sequential", "paired_eb_eprocess"),
    ("arah.eval.controls", "stress_test_regimes"),
    ("arah.xfer.procrustes", "fit_procrustes_map"),
    ("arah.xfer.geometry", "audit_geometric_cleanliness"),
    ("arah.src_comp.circuits", "compile_lqr_circuit"),
)

_MAX_CAPTURED_ARGS = 8
_MAX_CAPTURED_KWARGS = 8
_MAX_SHAPE_DEPTH = 64

_PATCH_LOCK = threading.RLock()
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[str, threading.Lock] = {}


def _get_file_lock(resolved_path: str) -> threading.Lock:
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved_path)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[resolved_path] = lock
        return lock


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_utf8_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise ArahError(
            f"{name} must be a str, got {type(value).__name__}",
            code="trace.invalid",
        )
    if not allow_empty and not value.strip():
        raise ArahError(f"{name} must be a non-empty str", code="trace.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ArahError(
            f"{name} contains a lone UTF-16 surrogate and cannot be UTF-8 encoded",
            code="trace.invalid",
        ) from exc
    return value


def _check_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ArahError(
            f"{name} must be a bool, got {type(value).__name__}",
            code="trace.invalid",
        )
    return value


def _check_nonneg_finite(value: object, name: str) -> float:
    if isinstance(value, bool | complex) or not isinstance(value, int | float):
        raise ArahError(
            f"{name} must be a finite non-negative number, got {type(value).__name__}",
            code="trace.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise ArahError(
            f"{name} overflows float64, got {value!r}",
            code="trace.invalid",
        ) from exc
    if not math.isfinite(out) or out < 0.0:
        raise ArahError(
            f"{name} must be finite and >= 0, got {value!r}",
            code="trace.invalid",
        )
    return _canon_zero(out)


def _freeze_shape_tree(
    obj: Any,
    path: str = "TraceEvent.input_shapes",
    seen: frozenset[int] = frozenset(),
    *,
    _depth: int = 0,
) -> Any:
    if _depth > _MAX_SHAPE_DEPTH:
        raise ArahError(
            f"{path} exceeds maximum nesting depth ({_MAX_SHAPE_DEPTH})",
            code="trace.invalid",
        )
    if obj is None or type(obj) is bool:
        return obj
    if type(obj) is int:
        try:
            str(obj)
        except ValueError as exc:
            raise ArahError(
                f"{path} exceeds integer serialization limit",
                code="trace.invalid",
            ) from exc
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise ArahError(
                f"{path} must be finite (no NaN/Inf), got {obj!r}",
                code="trace.invalid",
            )
        return _canon_zero(obj)
    if type(obj) is str:
        return _check_utf8_str(obj, path, allow_empty=True)
    if isinstance(obj, Mapping):
        if id(obj) in seen:
            raise ArahError(f"{path} contains a cyclic structure", code="trace.invalid")
        inner = seen | {id(obj)}
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            k_str = _check_utf8_str(k, f"{path} key", allow_empty=True)
            clean[k_str] = _freeze_shape_tree(v, f"{path}.{k_str}", inner, _depth=_depth + 1)
        return MappingProxyType(clean)
    if isinstance(obj, list | tuple):
        if id(obj) in seen:
            raise ArahError(f"{path} contains a cyclic structure", code="trace.invalid")
        inner = seen | {id(obj)}
        return tuple(
            _freeze_shape_tree(v, f"{path}[{i}]", inner, _depth=_depth + 1)
            for i, v in enumerate(obj)
        )
    raise ArahError(
        f"{path} has unsupported JSON value type {type(obj).__name__}",
        code="trace.invalid",
    )


def _thaw_shape_tree(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _thaw_shape_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_thaw_shape_tree(v) for v in obj]
    return obj


def _describe_value_shape(val: Any) -> dict[str, Any]:
    """Extract ONLY lightweight structural metadata (type/shape/dtype/len) without ever
    reading or exposing tensor/array/scalar data values."""
    tname = type(val).__name__.encode("utf-8", errors="replace").decode("utf-8")
    try:
        shape_attr = getattr(val, "shape", None)
    except Exception:
        shape_attr = None
    if shape_attr is not None:
        try:
            if isinstance(shape_attr, tuple | list) and all(
                type(d) is int and d >= 0 for d in shape_attr
            ):
                info: dict[str, Any] = {"shape": list(shape_attr), "type": tname}
                try:
                    dtype_attr = getattr(val, "dtype", None)
                    if dtype_attr is not None:
                        dt_s = str(dtype_attr).encode("utf-8", errors="replace").decode("utf-8")
                        info["dtype"] = dt_s
                except Exception:
                    pass
                return info
        except Exception:
            pass
    if isinstance(val, str | bytes | bytearray):
        try:
            return {"len": len(val), "type": tname}
        except Exception:
            return {"type": tname}
    if isinstance(val, Mapping):
        try:
            return {"len": len(val), "type": tname}
        except Exception:
            return {"type": tname}
    if isinstance(val, list | tuple):
        try:
            n0 = len(val)
            info = {"len": n0, "type": tname}
            if n0 > 0 and isinstance(val[0], list | tuple):
                n1 = len(val[0])
                if all(isinstance(row, list | tuple) and len(row) == n1 for row in val[:16]):
                    info["shape"] = [n0, n1]
            return info
        except Exception:
            return {"type": tname}
    return {"type": tname}


def _extract_input_shapes(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    arg_shapes = [_describe_value_shape(a) for a in args[:_MAX_CAPTURED_ARGS]]
    kw_shapes: dict[str, Any] = {}
    for idx, (k, v) in enumerate(kwargs.items()):
        if idx >= _MAX_CAPTURED_KWARGS:
            break
        k_safe = str(k).encode("utf-8", errors="replace").decode("utf-8")
        kw_shapes[k_safe] = _describe_value_shape(v)
    out: dict[str, Any] = {"args": arg_shapes, "kwargs": kw_shapes}
    if len(args) > _MAX_CAPTURED_ARGS:
        out["n_args_total"] = len(args)
    if len(kwargs) > _MAX_CAPTURED_KWARGS:
        out["n_kwargs_total"] = len(kwargs)
    return out


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- TraceEvent


_EVENT_REQUIRED_KEYS = frozenset(
    {
        "ts_utc",
        "call_id",
        "function",
        "elapsed_ms",
        "status",
        "error_type",
        "error_code",
    }
)
_EVENT_OPTIONAL_KEYS = frozenset({"input_shapes"})


@dataclass(frozen=True)
class TraceEvent:
    """Single structured diagnostic trace record emitted by :func:`trace_calls`."""

    ts_utc: str
    call_id: str
    function: str
    elapsed_ms: float
    status: TraceStatus
    error_type: str | None = None
    error_code: str | None = None
    input_shapes: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        ts = _check_utf8_str(self.ts_utc, "TraceEvent.ts_utc")
        cid = _check_utf8_str(self.call_id, "TraceEvent.call_id")
        fn = _check_utf8_str(self.function, "TraceEvent.function")
        ms = _check_nonneg_finite(self.elapsed_ms, "TraceEvent.elapsed_ms")
        if self.status not in ("ok", "error"):
            raise ArahError(
                f"TraceEvent.status must be 'ok' or 'error', got {self.status!r}",
                code="trace.invalid",
            )
        et = (
            None
            if self.error_type is None
            else _check_utf8_str(self.error_type, "TraceEvent.error_type")
        )
        ec = (
            None
            if self.error_code is None
            else _check_utf8_str(self.error_code, "TraceEvent.error_code")
        )
        shapes = None
        if self.input_shapes is not None:
            if not isinstance(self.input_shapes, Mapping):
                raise ArahError(
                    "TraceEvent.input_shapes must be a mapping or None",
                    code="trace.invalid",
                )
            shapes = _freeze_shape_tree(self.input_shapes)
        object.__setattr__(self, "ts_utc", ts)
        object.__setattr__(self, "call_id", cid)
        object.__setattr__(self, "function", fn)
        object.__setattr__(self, "elapsed_ms", ms)
        object.__setattr__(self, "error_type", et)
        object.__setattr__(self, "error_code", ec)
        object.__setattr__(self, "input_shapes", shapes)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "call_id": self.call_id,
            "elapsed_ms": _canon_zero(self.elapsed_ms),
            "error_code": self.error_code,
            "error_type": self.error_type,
            "function": self.function,
            "status": self.status,
            "ts_utc": self.ts_utc,
        }
        if self.input_shapes is not None:
            out["input_shapes"] = _thaw_shape_tree(self.input_shapes)
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TraceEvent:
        if not isinstance(data, Mapping):
            raise ArahError("TraceEvent JSON must be a mapping", code="trace.invalid")
        keys = set(data)
        if not _EVENT_REQUIRED_KEYS.issubset(keys) or not keys.issubset(
            _EVENT_REQUIRED_KEYS | _EVENT_OPTIONAL_KEYS
        ):
            raise ArahError(
                f"TraceEvent JSON keys invalid: got {sorted(keys)}",
                code="trace.invalid",
            )
        return cls(
            ts_utc=data["ts_utc"],
            call_id=data["call_id"],
            function=data["function"],
            elapsed_ms=data["elapsed_ms"],
            status=data["status"],
            error_type=data["error_type"],
            error_code=data["error_code"],
            input_shapes=data.get("input_shapes"),
        )


# --------------------------------------------------------------------------- Hook registry


class _HookSlot:
    """Reference-counted wrapper installed on a single ``(obj, attr_name)`` target."""

    def __init__(
        self,
        obj: Any,
        attr_name: str,
        qual_name: str,
        *,
        original_attr: Any,
        raw_descriptor: Any,
        had_own_attr: bool,
        wrapper_attr: Any,
        is_class: bool,
    ) -> None:
        self.obj = obj
        self.attr_name = attr_name
        self.qual_name = qual_name
        self.original_attr = original_attr
        self.raw_descriptor = raw_descriptor
        self.had_own_attr = had_own_attr
        self.wrapper_attr = wrapper_attr
        self.is_class = is_class
        self.sessions: list[TraceSession] = []
        self.session_qual_names: dict[int, str] = {}
        self.alias_bindings: list[tuple[Any, str]] = []
        self.child_module_name: str | None = (
            obj.__name__ if isinstance(obj, types.ModuleType) else None
        )


_ACTIVE_HOOKS: dict[tuple[int, str], _HookSlot] = {}


def _get_trace_slot(candidate: Any) -> _HookSlot | None:
    if candidate is None:
        return None
    slot = getattr(candidate, "_arah_trace_slot", None)
    if isinstance(slot, _HookSlot):
        return slot
    if isinstance(candidate, staticmethod | classmethod | types.MethodType):
        slot = getattr(candidate.__func__, "_arah_trace_slot", None)
        if isinstance(slot, _HookSlot):
            return slot
    return None


def _unwrap_original(candidate: Any) -> Any:
    cur = candidate
    seen: set[int] = set()
    while id(cur) not in seen:
        slot = _get_trace_slot(cur)
        if slot is None:
            return cur
        seen.add(id(cur))
        cur = slot.original_attr
    return cur


def _read_static_attr(obj: Any, attr_name: str) -> tuple[bool, Any, Any]:
    """Return ``(had_own_attr, own_descriptor, static_descriptor)`` without invoking descriptors."""
    if isinstance(obj, type):
        had_own = attr_name in obj.__dict__
        own_desc = obj.__dict__.get(attr_name)
        try:
            static_desc = inspect.getattr_static(obj, attr_name)
        except AttributeError:
            static_desc = own_desc
        return had_own, own_desc, static_desc
    if isinstance(obj, types.ModuleType):
        had_own = attr_name in obj.__dict__
        own_desc = obj.__dict__.get(attr_name)
        return had_own, own_desc, own_desc
    obj_dict = getattr(obj, "__dict__", None)
    had_own = isinstance(obj_dict, dict) and attr_name in obj_dict
    own_desc = obj_dict.get(attr_name) if isinstance(obj_dict, dict) else None
    return had_own, own_desc, own_desc


def _ancestor_modules(mod_name: str) -> list[types.ModuleType]:
    parts = mod_name.split(".")
    out: list[types.ModuleType] = []
    for i in range(len(parts) - 1, 0, -1):
        pname = ".".join(parts[:i])
        pmod = sys.modules.get(pname)
        if isinstance(pmod, types.ModuleType):
            out.append(pmod)
    return out


def _build_slot(obj: Any, attr_name: str, qual_name: str) -> _HookSlot:
    is_cls = isinstance(obj, type)
    had_own, own_desc, static_desc = _read_static_attr(obj, attr_name)

    orig_callable = getattr(obj, attr_name)
    # Never wrap an existing trace wrapper inside a second _HookSlot (even if stale)
    stale_static = _get_trace_slot(static_desc)
    if stale_static is not None:
        static_desc = (
            stale_static.raw_descriptor
            if stale_static.raw_descriptor is not None
            else stale_static.original_attr
        )
    stale_own = _get_trace_slot(own_desc)
    if stale_own is not None:
        own_desc = (
            stale_own.raw_descriptor
            if stale_own.raw_descriptor is not None
            else stale_own.original_attr
        )
    orig_callable = _unwrap_original(orig_callable)

    if not callable(orig_callable):
        raise ArahError(
            f"trace target {qual_name!r} is not callable (got {type(orig_callable).__name__})",
            code="trace.invalid",
        )

    slot_holder: list[_HookSlot] = []

    def _invoke(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        slot = slot_holder[0]
        with _PATCH_LOCK:
            active_pairs = tuple(
                (s, slot.session_qual_names.get(id(s), slot.qual_name)) for s in slot.sessions
            )
        if not active_pairs:
            return fn(*args, **kwargs)
        want_shapes = any(s.include_shapes for s, _ in active_pairs)
        shapes = _extract_input_shapes(args, kwargs) if want_shapes else None
        t0 = time.perf_counter()
        err_type: str | None = None
        err_code: str | None = None
        status: TraceStatus = "ok"
        try:
            return fn(*args, **kwargs)
        except BaseException as exc:
            status = "error"
            err_type = type(exc).__name__
            if isinstance(exc, ArahError) and isinstance(exc.code, str) and exc.code.strip():
                err_code = exc.code
            raise
        finally:
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            ts = _utc_now_iso()
            for sess, fn_name in active_pairs:
                sess._record(
                    ts_utc=ts,
                    function=fn_name,
                    elapsed_ms=elapsed_ms,
                    status=status,
                    error_type=err_type,
                    error_code=err_code,
                    input_shapes=shapes if sess.include_shapes else None,
                )

    marker_target: Any
    if is_cls and isinstance(static_desc, staticmethod):
        inner_fn = _unwrap_original(static_desc.__func__)

        @functools.wraps(inner_fn)
        def _static_wrapped(*args: Any, **kwargs: Any) -> Any:
            return _invoke(inner_fn, args, kwargs)

        wrapper_attr: Any = staticmethod(_static_wrapped)
        marker_target = _static_wrapped
    elif is_cls and isinstance(static_desc, classmethod):
        inner_fn = _unwrap_original(static_desc.__func__)

        @functools.wraps(inner_fn)
        def _cls_wrapped(cls_arg: Any, *args: Any, **kwargs: Any) -> Any:
            return _invoke(inner_fn, (cls_arg, *args), kwargs)

        wrapper_attr = classmethod(_cls_wrapped)
        marker_target = _cls_wrapped
    else:
        inner_fn = orig_callable

        @functools.wraps(inner_fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            return _invoke(inner_fn, args, kwargs)

        wrapper_attr = _wrapped
        marker_target = _wrapped

    slot = _HookSlot(
        obj,
        attr_name,
        qual_name,
        original_attr=orig_callable,
        raw_descriptor=own_desc,
        had_own_attr=had_own,
        wrapper_attr=wrapper_attr,
        is_class=is_cls,
    )
    slot_holder.append(slot)
    marker_target._arah_trace_slot = slot
    return slot


def _install_session_on_target(
    session: TraceSession,
    obj: Any,
    attr_name: str,
    qual_name: str,
) -> tuple[int, str]:
    key = (id(obj), attr_name)
    slot = _ACTIVE_HOOKS.get(key)
    if slot is not None:
        if session not in slot.sessions:
            slot.sessions.append(session)
            slot.session_qual_names[id(session)] = qual_name
        return key

    # Check if target attribute already holds an active trace wrapper (e.g., PEP 562 lazy cache,
    # alias binding, or inherited hooked descriptor) — link directly without double-wrapping!
    had_own, _, static_desc = _read_static_attr(obj, attr_name)
    existing_slot = _get_trace_slot(static_desc)
    if existing_slot is None:
        existing_slot = _get_trace_slot(getattr(obj, attr_name))
    if existing_slot is not None:
        existing_key = (id(existing_slot.obj), existing_slot.attr_name)
        if _ACTIVE_HOOKS.get(existing_key) is existing_slot:
            is_distinct = not (existing_slot.obj is obj and existing_slot.attr_name == attr_name)
            if (
                is_distinct
                and (not isinstance(obj, type) or had_own)
                and not any(o is obj and a == attr_name for o, a in existing_slot.alias_bindings)
            ):
                existing_slot.alias_bindings.append((obj, attr_name))
            if session not in existing_slot.sessions:
                existing_slot.sessions.append(session)
                existing_slot.session_qual_names[id(session)] = qual_name
            return existing_key

    slot = _build_slot(obj, attr_name, qual_name)
    setattr(obj, attr_name, slot.wrapper_attr)
    _ACTIVE_HOOKS[key] = slot
    slot.sessions.append(session)
    slot.session_qual_names[id(session)] = qual_name

    # Share this exact wrapper with any already-populated ancestor PEP 562 lazy-export caches
    if isinstance(obj, types.ModuleType):
        for pmod in _ancestor_modules(obj.__name__):
            if pmod.__dict__.get(attr_name) is slot.original_attr:
                pmod.__dict__[attr_name] = slot.wrapper_attr
                if not any(o is pmod and a == attr_name for o, a in slot.alias_bindings):
                    slot.alias_bindings.append((pmod, attr_name))
    return key


def _uninstall_session_from_key(session: TraceSession, key: tuple[int, str]) -> None:
    slot = _ACTIVE_HOOKS.get(key)
    if slot is None:
        return
    if session in slot.sessions:
        slot.sessions.remove(session)
    slot.session_qual_names.pop(id(session), None)
    if slot.sessions:
        return

    # Last session exited: restore original attribute cleanly
    obj = slot.obj
    attr_name = slot.attr_name
    try:
        if slot.is_class:
            if slot.had_own_attr:
                if obj.__dict__.get(attr_name) is slot.wrapper_attr:
                    setattr(obj, attr_name, slot.raw_descriptor)
            elif obj.__dict__.get(attr_name) is slot.wrapper_attr:
                delattr(obj, attr_name)
        elif isinstance(obj, types.ModuleType):
            if obj.__dict__.get(attr_name) is slot.wrapper_attr:
                setattr(obj, attr_name, slot.original_attr)
        else:
            obj_dict = getattr(obj, "__dict__", None)
            if isinstance(obj_dict, dict) and obj_dict.get(attr_name) is slot.wrapper_attr:
                if slot.had_own_attr:
                    setattr(obj, attr_name, slot.raw_descriptor)
                else:
                    delattr(obj, attr_name)
    finally:
        # Restore every recorded alias binding (e.g., PEP 562 lazy-export caches & explicit aliases)
        for alias_obj, alias_attr in slot.alias_bindings:
            if isinstance(alias_obj, types.ModuleType):
                if alias_obj.__dict__.get(alias_attr) is slot.wrapper_attr:
                    alias_obj.__dict__[alias_attr] = slot.original_attr
            else:
                a_dict = getattr(alias_obj, "__dict__", None)
                if isinstance(a_dict, dict) and a_dict.get(alias_attr) is slot.wrapper_attr:
                    setattr(alias_obj, alias_attr, slot.original_attr)
        # Also clean any ancestor PEP 562 lazy-export cache populated dynamically during tracing
        if slot.child_module_name is not None:
            for pmod in _ancestor_modules(slot.child_module_name):
                if pmod.__dict__.get(attr_name) is slot.wrapper_attr:
                    pmod.__dict__[attr_name] = slot.original_attr
        _ACTIVE_HOOKS.pop(key, None)


# --------------------------------------------------------------------------- TraceSession


class TraceSession:
    """Active/completed context-managed call tracing session writing strict JSONL."""

    def __init__(
        self,
        jsonl_path: str | os.PathLike[str],
        *,
        targets: Sequence[tuple[Any, str]] | None = None,
        include_shapes: bool = True,
        flush: bool = True,
        append: bool = True,
    ) -> None:
        if not isinstance(jsonl_path, str | os.PathLike):
            raise ArahError(
                f"jsonl_path must be a str or PathLike, got {type(jsonl_path).__name__}",
                code="trace.invalid",
            )
        path_str = os.fspath(jsonl_path)
        _check_utf8_str(path_str, "jsonl_path")
        self._path = Path(path_str)
        self._resolved_path = str(self._path.resolve())
        self._include_shapes = _check_bool(include_shapes, "include_shapes")
        self._flush = _check_bool(flush, "flush")
        self._append = _check_bool(append, "append")
        self._explicit_targets = self._validate_targets(targets)
        self._active = False
        self._fh: TextIO | None = None
        self._hook_keys: list[tuple[int, str]] = []
        self._wrapped_names: tuple[str, ...] = ()
        self._events: list[TraceEvent] = []
        self._counter = 0
        self._state_lock = threading.Lock()
        self._file_lock = _get_file_lock(self._resolved_path)

    @staticmethod
    def _validate_targets(
        targets: Sequence[tuple[Any, str]] | None,
    ) -> tuple[tuple[Any, str], ...] | None:
        if targets is None:
            return None
        if isinstance(targets, str | bytes) or not isinstance(targets, Sequence):
            raise ArahError(
                "targets must be a sequence of (module_or_obj, attr_name) pairs or None",
                code="trace.invalid",
            )
        parsed: list[tuple[Any, str]] = []
        for idx, item in enumerate(targets):
            if not isinstance(item, tuple | list) or len(item) != 2:
                raise ArahError(
                    f"targets[{idx}] must be a 2-tuple (module_or_obj, attr_name)",
                    code="trace.invalid",
                )
            target_obj, attr_name = item
            attr_clean = _check_utf8_str(attr_name, f"targets[{idx}][1]")
            if isinstance(target_obj, str):
                _check_utf8_str(target_obj, f"targets[{idx}][0]")
            elif target_obj is None:
                raise ArahError(f"targets[{idx}][0] must not be None", code="trace.invalid")
            parsed.append((target_obj, attr_clean))
        return tuple(parsed)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def include_shapes(self) -> bool:
        return self._include_shapes

    @property
    def active(self) -> bool:
        with self._state_lock:
            return self._active

    @property
    def wrapped_functions(self) -> tuple[str, ...]:
        with self._state_lock:
            return self._wrapped_names

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        with self._state_lock:
            return tuple(self._events)

    def _preimport_targets(self) -> list[tuple[Any, str, str]]:
        """Import target modules outside ``_PATCH_LOCK`` to prevent import-lock inversions."""
        imported: list[tuple[Any, str, str]] = []
        if self._explicit_targets is None:
            for mod_name, attr_name in DEFAULT_TRACE_TARGETS:
                try:
                    mod = importlib.import_module(mod_name)
                except ImportError:
                    continue
                imported.append((mod, attr_name, f"{mod_name}.{attr_name}"))
            return imported

        for target_obj, attr_name in self._explicit_targets:
            if isinstance(target_obj, str):
                try:
                    obj: Any = importlib.import_module(target_obj)
                except ImportError as exc:
                    raise ArahError(
                        f"failed to import trace target module {target_obj!r}: {exc}",
                        code="trace.invalid",
                    ) from exc
            else:
                obj = target_obj
            if isinstance(obj, types.ModuleType):
                qual = f"{obj.__name__}.{attr_name}"
            elif isinstance(obj, type):
                qual = f"{obj.__module__}.{obj.__qualname__}.{attr_name}"
            else:
                qual = f"{type(obj).__module__}.{type(obj).__qualname__}.{attr_name}"
            imported.append((obj, attr_name, qual))
        return imported

    def _resolve_target_specs_locked(
        self, preimported: Sequence[tuple[Any, str, str]]
    ) -> list[tuple[Any, str, str]]:
        """Resolve targets and ancestor PEP 562 caches while holding ``_PATCH_LOCK``."""
        resolved: list[tuple[Any, str, str]] = []
        seen_keys: set[tuple[int, str]] = set()
        is_default = self._explicit_targets is None

        for obj, attr_name, qual in preimported:
            if not hasattr(obj, attr_name):
                if is_default:
                    continue
                raise ArahError(
                    f"trace target {obj!r} has no attribute {attr_name!r}",
                    code="trace.invalid",
                )
            cur_val = getattr(obj, attr_name)
            orig_real = _unwrap_original(cur_val)
            if not callable(orig_real):
                if is_default:
                    continue
                raise ArahError(
                    f"trace target {qual!r} is not callable",
                    code="trace.invalid",
                )
            key = (id(obj), attr_name)
            if key not in seen_keys:
                resolved.append((obj, attr_name, qual))
                seen_keys.add(key)
            if isinstance(obj, types.ModuleType):
                for pmod in _ancestor_modules(obj.__name__):
                    pval = pmod.__dict__.get(attr_name)
                    if pval is not None and _unwrap_original(pval) is orig_real:
                        pkey = (id(pmod), attr_name)
                        if pkey not in seen_keys:
                            resolved.append((pmod, attr_name, qual))
                            seen_keys.add(pkey)
        return resolved

    def _record(
        self,
        *,
        ts_utc: str,
        function: str,
        elapsed_ms: float,
        status: TraceStatus,
        error_type: str | None,
        error_code: str | None,
        input_shapes: Mapping[str, Any] | None,
    ) -> None:
        with self._state_lock:
            if not self._active or self._fh is None:
                return
            next_counter = self._counter + 1
            call_id = f"call-{next_counter:06d}"
            ev = TraceEvent(
                ts_utc=ts_utc,
                call_id=call_id,
                function=function,
                elapsed_ms=elapsed_ms,
                status=status,
                error_type=error_type,
                error_code=error_code,
                input_shapes=input_shapes,
            )
            line = json.dumps(ev.to_json(), sort_keys=True, separators=(",", ":"), allow_nan=False)
            with self._file_lock:
                if self._fh.closed:
                    return
                self._fh.write(line + "\n")
                if self._flush:
                    self._fh.flush()
            self._counter = next_counter
            self._events.append(ev)

    def __enter__(self) -> TraceSession:
        preimported = self._preimport_targets()
        with self._state_lock:
            if self._active:
                raise ArahError("TraceSession is already active", code="trace.invalid")
            with _PATCH_LOCK:
                specs = self._resolve_target_specs_locked(preimported)

            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._file_lock:
                    if self._append:
                        fh = self._path.open("a", encoding="utf-8")
                    else:
                        fh = self._path.open("w", encoding="utf-8")
            except OSError as exc:
                raise ArahError(
                    f"failed to open trace output {str(self._path)!r}: {exc}",
                    code="trace.io",
                ) from exc

            installed: list[tuple[int, str]] = []
            wrapped_qual: list[str] = []
            try:
                with _PATCH_LOCK:
                    # Re-resolve atomically right before installing hooks
                    specs = self._resolve_target_specs_locked(preimported)
                    for obj, attr_name, qual_name in specs:
                        key = _install_session_on_target(self, obj, attr_name, qual_name)
                        if key not in installed:
                            installed.append(key)
                        if qual_name not in wrapped_qual:
                            wrapped_qual.append(qual_name)
            except Exception:
                with _PATCH_LOCK:
                    for key in reversed(installed):
                        _uninstall_session_from_key(self, key)
                with self._file_lock:
                    fh.close()
                raise

            if not self._append:
                self._events = []
                self._counter = 0
            self._fh = fh
            self._hook_keys = installed
            self._wrapped_names = tuple(wrapped_qual)
            self._active = True
            return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        with self._state_lock:
            self._active = False
            try:
                with _PATCH_LOCK:
                    for key in reversed(self._hook_keys):
                        _uninstall_session_from_key(self, key)
                    self._hook_keys = []
            finally:
                with self._file_lock:
                    if self._fh is not None:
                        try:
                            self._fh.flush()
                        finally:
                            self._fh.close()
                            self._fh = None

    def summary(self) -> dict[str, Any]:
        """Return per-function call counts, latency stats (total/max/mean ms), and error counts."""
        with self._state_lock:
            snapshot = tuple(self._events)

        per_fn: dict[str, dict[str, Any]] = {}
        total_calls = len(snapshot)
        total_errors = 0
        total_ms = 0.0
        for ev in snapshot:
            if ev.status == "error":
                total_errors += 1
            total_ms += ev.elapsed_ms
            bucket = per_fn.get(ev.function)
            if bucket is None:
                per_fn[ev.function] = {
                    "calls": 1,
                    "errors": 1 if ev.status == "error" else 0,
                    "max_ms": ev.elapsed_ms,
                    "total_ms": ev.elapsed_ms,
                }
            else:
                bucket["calls"] += 1
                if ev.status == "error":
                    bucket["errors"] += 1
                bucket["total_ms"] += ev.elapsed_ms
                if ev.elapsed_ms > bucket["max_ms"]:
                    bucket["max_ms"] = ev.elapsed_ms

        functions_out: dict[str, dict[str, Any]] = {}
        for fn_name in sorted(per_fn):
            b = per_fn[fn_name]
            calls = int(b["calls"])
            t_ms = _canon_zero(float(b["total_ms"]))
            m_ms = _canon_zero(float(b["max_ms"]))
            functions_out[fn_name] = {
                "calls": calls,
                "errors": int(b["errors"]),
                "max_ms": m_ms,
                "mean_ms": _canon_zero(t_ms / float(calls)),
                "total_ms": t_ms,
            }

        return {
            "functions": functions_out,
            "total_calls": total_calls,
            "total_elapsed_ms": _canon_zero(total_ms),
            "total_errors": total_errors,
        }


def trace_calls(
    jsonl_path: str | os.PathLike[str],
    *,
    targets: Sequence[tuple[Any, str]] | None = None,
    include_shapes: bool = True,
    flush: bool = True,
    append: bool = True,
) -> TraceSession:
    """Create a context manager tracing selected ``arah`` calls to a strict-JSON JSONL file.

    Usage::

        with trace_calls("run_trace.jsonl") as session:
            arah.fb.solvers.ridge_fit(X, Y)
        stats = session.summary()
        events = read_trace("run_trace.jsonl")
    """
    return TraceSession(
        jsonl_path,
        targets=targets,
        include_shapes=include_shapes,
        flush=flush,
        append=append,
    )


def read_trace(jsonl_path: str | os.PathLike[str]) -> tuple[TraceEvent, ...]:
    """Read and strictly validate a JSONL trace file produced by :func:`trace_calls`."""
    if not isinstance(jsonl_path, str | os.PathLike):
        raise ArahError(
            f"jsonl_path must be a str or PathLike, got {type(jsonl_path).__name__}",
            code="trace.invalid",
        )
    path_str = os.fspath(jsonl_path)
    _check_utf8_str(path_str, "jsonl_path")
    p = Path(path_str)
    if not p.is_file():
        raise ArahError(f"trace file not found: {str(p)!r}", code="trace.io")

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"non-finite JSON constant {tok!r} is forbidden")

    events: list[TraceEvent] = []
    try:
        with p.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped, parse_constant=_reject_const)
                except (ValueError, RecursionError) as exc:
                    raise ArahError(
                        f"malformed JSON on line {line_no} of {str(p)!r}: {exc}",
                        code="trace.invalid",
                    ) from exc
                events.append(TraceEvent.from_json(parsed))
    except UnicodeDecodeError as exc:
        raise ArahError(
            f"trace file {str(p)!r} is not valid UTF-8: {exc}",
            code="trace.invalid",
        ) from exc
    except RecursionError as exc:
        raise ArahError(
            f"trace file {str(p)!r} exceeded maximum nesting depth: {exc}",
            code="trace.invalid",
        ) from exc
    except OSError as exc:
        raise ArahError(f"failed to read trace file {str(p)!r}: {exc}", code="trace.io") from exc
    return tuple(events)
