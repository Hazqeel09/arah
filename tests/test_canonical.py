import math
import struct

import pytest
from hypothesis import given
from hypothesis import strategies as st

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.errors import (
    ArahError,
    AuthoringError,
    CheckpointError,
    ClaimError,
    DriftError,
    RecipeError,
    RegionError,
    UnsupportedPlatformError,
)


def _bits(x: float) -> bytes:
    return struct.pack(">d", x)


@given(st.floats(allow_nan=True))
def test_float_exact_roundtrip(x: float) -> None:
    y = canonical_loads(canonical_dumps(x))
    assert isinstance(y, float)
    if math.isnan(x):
        assert math.isnan(y)
    else:
        assert _bits(x) == _bits(y)


def test_nested_floats_roundtrip() -> None:
    obj = {"a": [1.5, (2.25, {"b": float("inf")})], "c": -0.0}
    out = canonical_loads(canonical_dumps(obj))
    assert out == {"a": [1.5, [2.25, {"b": float("inf")}]], "c": -0.0}
    assert math.copysign(1.0, out["c"]) == -1.0


def test_key_order_irrelevant() -> None:
    assert canonical_dumps({"b": 1, "a": 2}) == canonical_dumps({"a": 2, "b": 1})
    assert canonical_dumps({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_rejects_unknown_types() -> None:
    with pytest.raises(TypeError):
        canonical_dumps({1, 2})
    with pytest.raises(TypeError):
        canonical_dumps(object())


def test_rejects_non_str_keys() -> None:
    with pytest.raises(TypeError):
        canonical_dumps({1: "x"})


def test_int_not_float() -> None:
    assert canonical_dumps(1) != canonical_dumps(1.0)
    assert canonical_dumps(1) == "1"


def test_bool_stays_bool() -> None:
    assert canonical_dumps(True) == "true"
    assert canonical_dumps([False, None]) == "[false,null]"
    assert canonical_loads("true") is True


def test_reserved_key_collision() -> None:
    with pytest.raises(ValueError, match=r"\$f"):
        canonical_dumps({"$f": "0x1p+0"})


def test_decode_rejects_extra_keys_with_f() -> None:
    with pytest.raises(ValueError, match=r"\$f"):
        canonical_loads('{"$f":"0x1.0p+0","x":1}')


def test_utf8_not_escaped() -> None:
    assert canonical_dumps("é") == '"é"'


def test_digest_stable_and_hex() -> None:
    d = canonical_digest({"a": 1.0})
    assert d == canonical_digest({"a": 1.0})
    assert len(d) == 64
    assert d != canonical_digest({"a": 1})


def test_tuple_encodes_as_list() -> None:
    assert canonical_dumps((1, 2)) == canonical_dumps([1, 2])


def test_error_hierarchy() -> None:
    for cls in (
        RecipeError,
        RegionError,
        ClaimError,
        AuthoringError,
        DriftError,
        CheckpointError,
        UnsupportedPlatformError,
    ):
        assert issubclass(cls, ArahError)
    assert issubclass(ArahError, Exception)
