"""Exact canonical JSON.

Every Python ``float`` is encoded as ``{"$f": float.hex(x)}`` so values (including inf)
round-trip bit-exactly. Output has sorted keys, no whitespace, and UTF-8 (not ASCII-escaped).

NaN policy: ``float.hex`` collapses every NaN (any sign, any payload) to ``"nan"``, so in
canonical JSON all NaNs are one value. Round-tripping a NaN yields the default quiet NaN.

Decoding is strict: :func:`canonical_loads` accepts exactly the text :func:`canonical_dumps`
could have produced and nothing else.
"""

import hashlib
import json
import sys
from typing import Any

from arah.errors import CanonicalFormError, CanonicalTypeError

_FLOAT_KEY = "$f"


def _check_str(s: str) -> None:
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        raise CanonicalFormError(
            f"string {s!r} contains a lone surrogate and cannot be encoded as UTF-8; "
            "remove or replace the unpaired surrogate code point"
        ) from None


def _encode(obj: Any, path: frozenset[int] = frozenset()) -> Any:
    # bool is an int subclass: handle it before int/float.
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        try:
            str(obj)  # enforces the interpreter's int-digit limit (0 means unlimited)
        except ValueError:
            raise CanonicalFormError(
                f"integer has more than {sys.get_int_max_str_digits()} decimal digits "
                "(sys.get_int_max_str_digits()); store huge integers as strings or raise the limit"
            ) from None
        return obj
    if isinstance(obj, str):
        _check_str(obj)
        return obj
    if isinstance(obj, float):
        return {_FLOAT_KEY: obj.hex()}
    if isinstance(obj, list | tuple | dict):
        if id(obj) in path:
            raise CanonicalFormError("cyclic structure cannot be canonically encoded")
        inner = path | {id(obj)}
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if not isinstance(k, str):
                    raise CanonicalTypeError(
                        f"canonical JSON keys must be str, got {type(k).__name__}: {k!r}"
                    )
                if k == _FLOAT_KEY:
                    raise CanonicalFormError(
                        f"dict key {_FLOAT_KEY!r} is reserved for exact float encoding; rename it"
                    )
                _check_str(k)
                out[k] = _encode(v, inner)
            return out
        return [_encode(v, inner) for v in obj]
    raise CanonicalTypeError(f"cannot canonically encode object of type {type(obj).__name__}")


def _decode_float(value: object) -> float:
    if not isinstance(value, str):
        raise CanonicalFormError(
            f"{_FLOAT_KEY!r} value must be a float.hex() string, got {value!r}"
        )
    try:
        x = float.fromhex(value)
    except (ValueError, OverflowError):
        raise CanonicalFormError(
            f"{_FLOAT_KEY!r} value {value!r} is not a valid float.hex() string"
        ) from None
    if x.hex() != value:
        raise CanonicalFormError(
            f"{_FLOAT_KEY!r} value {value!r} is not canonical; float.hex() would give "
            f"{x.hex()!r} (note: all NaNs canonicalize to 'nan')"
        )
    return x


def _decode_hook(d: dict[str, Any]) -> Any:
    if _FLOAT_KEY in d:
        if len(d) != 1:
            raise CanonicalFormError(
                f"object with reserved key {_FLOAT_KEY!r} must have no other keys, got {sorted(d)}"
            )
        return _decode_float(d[_FLOAT_KEY])
    return d


def _pairs_hook(pairs: list[tuple[str, Any]]) -> Any:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise CanonicalFormError(f"duplicate object key {k!r}")
        d[k] = v
    return _decode_hook(d)


def _reject_float(text: str) -> Any:
    raise CanonicalFormError(
        f"bare JSON float {text} is not canonical; floats must be {{{_FLOAT_KEY!r}: hex}} objects"
    )


def _reject_constant(text: str) -> Any:
    raise CanonicalFormError(
        f"JSON constant {text} is not canonical; use {{{_FLOAT_KEY!r}: 'nan'|'inf'|'-inf'}}"
    )


def canonical_dumps(obj: Any) -> str:
    """Serialize ``obj`` to canonical JSON (floats exact, keys sorted, no whitespace)."""
    try:
        return json.dumps(
            _encode(obj),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except RecursionError:
        raise CanonicalFormError(
            "nesting too deep to canonically encode; flatten the structure"
        ) from None


def canonical_loads(s: str) -> Any:
    """Strict inverse of :func:`canonical_dumps`; ``{"$f": hex}`` objects become floats.

    Raises :class:`~arah.errors.CanonicalFormError` for anything that is not exactly canonical
    output (bare floats, NaN/Infinity constants, non-canonical ``$f`` strings, unsorted keys,
    whitespace, duplicate keys, escapes, etc.).
    """
    if not isinstance(s, str):
        raise CanonicalTypeError(f"canonical_loads needs str, got {type(s).__name__}")
    try:
        obj = json.loads(
            s,
            object_pairs_hook=_pairs_hook,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
        again = canonical_dumps(obj)
    except CanonicalFormError:
        raise
    except (ValueError, RecursionError) as e:
        raise CanonicalFormError(f"invalid canonical JSON: {e}") from None
    if again != s:
        raise CanonicalFormError(
            "JSON text is valid but not in canonical form (sorted keys, no whitespace, "
            "unescaped UTF-8); re-serialize with canonical_dumps"
        )
    return obj


def canonical_digest(obj: Any) -> str:
    """Return the sha256 hex digest of the UTF-8 canonical JSON of ``obj``."""
    return hashlib.sha256(canonical_dumps(obj).encode("utf-8")).hexdigest()
