"""Exact canonical JSON.

Every Python ``float`` is encoded as ``{"$f": float.hex(x)}`` so values (including nan and inf)
round-trip bit-exactly. Output has sorted keys, no whitespace, and UTF-8 (not ASCII-escaped).
"""

import hashlib
import json
from typing import Any

_FLOAT_KEY = "$f"


def _encode(obj: Any) -> Any:
    # bool is an int subclass: handle it before int/float.
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, float):
        return {_FLOAT_KEY: obj.hex()}
    if isinstance(obj, list | tuple):
        return [_encode(v) for v in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"canonical JSON keys must be str, got {type(k).__name__}: {k!r}")
            if k == _FLOAT_KEY:
                raise ValueError(f"dict key {_FLOAT_KEY!r} is reserved for exact float encoding")
            out[k] = _encode(v)
        return out
    raise TypeError(f"cannot canonically encode object of type {type(obj).__name__}")


def _decode_hook(d: dict[str, Any]) -> Any:
    if _FLOAT_KEY in d:
        if len(d) != 1:
            raise ValueError(
                f"object with reserved key {_FLOAT_KEY!r} must have no other keys, got {sorted(d)}"
            )
        value = d[_FLOAT_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{_FLOAT_KEY!r} value must be a hex string, got {value!r}")
        return float.fromhex(value)
    return d


def canonical_dumps(obj: Any) -> str:
    """Serialize ``obj`` to canonical JSON (floats exact, keys sorted, no whitespace)."""
    return json.dumps(
        _encode(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_loads(s: str) -> Any:
    """Inverse of :func:`canonical_dumps`; ``{"$f": hex}`` objects become floats."""
    return json.loads(s, object_hook=_decode_hook)


def canonical_digest(obj: Any) -> str:
    """Return the sha256 hex digest of the UTF-8 canonical JSON of ``obj``."""
    return hashlib.sha256(canonical_dumps(obj).encode("utf-8")).hexdigest()
