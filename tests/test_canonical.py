import math
import struct

import pytest
from hypothesis import given
from hypothesis import strategies as st

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.errors import (
    ArahError,
    AuthoringError,
    CanonicalFormError,
    CanonicalTypeError,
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


@pytest.mark.parametrize(
    "bad",
    [
        '{"$f":"0X1.0P+0"}',  # non-canonical hex spelling
        '{"$f":"1.0"}',  # decimal, not float.hex form
        '{"$f":" 0x1.0000000000000p+0"}',  # whitespace
        '{"$f":"0x1p+0"}',  # float.hex always emits 13 hex digits
        '{"$f":"infinity"}',
        '{"$f":"-nan"}',
        '{"$f":"NaN"}',
        '{"$f":"zzz"}',
        '{"$f":"0x1.fffffffffffffp+1024"}',
        '{"$f":1}',
        '{"$f":null}',
        "1.5",
        "[1.5]",
        "1e3",
        "NaN",
        "Infinity",
        "-Infinity",
        '{"b":1,"a":2}',  # unsorted keys
        '{"a": 1}',  # whitespace
        '"\\u00e9"',  # escaped non-ascii
        '{"a":1,"a":1}',  # duplicate keys
        "01",
        "",
        "[",
        '"\\ud800"',  # lone surrogate
        "1" * 5000,  # int too large for json
        "[" * 100000 + "]" * 100000,
    ],
)
def test_loads_rejects_non_canonical(bad: str) -> None:
    with pytest.raises(CanonicalFormError):
        canonical_loads(bad)


def test_loads_rejects_non_str() -> None:
    with pytest.raises(CanonicalTypeError):
        canonical_loads(b"1")  # type: ignore[arg-type]


def test_loads_accepts_canonical_forms() -> None:
    for x in (0.0, -0.0, 1.5, float("inf"), float("-inf"), 5e-324, 1.7976931348623157e308):
        assert canonical_loads(canonical_dumps(x)) == x


def test_negative_nan_is_same_canonical_value() -> None:
    neg = struct.unpack(">d", bytes.fromhex("fff8000000000000"))[0]
    assert math.isnan(neg)
    assert canonical_dumps(neg) == canonical_dumps(float("nan")) == '{"$f":"nan"}'
    assert math.isnan(canonical_loads(canonical_dumps(neg)))


def test_lone_surrogate_rejected_at_encode() -> None:
    with pytest.raises(CanonicalFormError, match="surrogate"):
        canonical_dumps("\ud800")
    with pytest.raises(CanonicalFormError):
        canonical_dumps({"\ud800": 1})
    with pytest.raises(CanonicalFormError):
        canonical_digest(["ok", "\udfff"])


def test_error_classes_are_arah_and_builtin() -> None:
    assert issubclass(CanonicalFormError, ArahError)
    assert issubclass(CanonicalFormError, ValueError)
    assert issubclass(CanonicalTypeError, ArahError)
    assert issubclass(CanonicalTypeError, TypeError)
    with pytest.raises(CanonicalTypeError):
        canonical_dumps({1, 2})
    with pytest.raises(CanonicalTypeError):
        canonical_dumps({1: "x"})
    with pytest.raises(CanonicalFormError):
        canonical_dumps({"$f": "x"})


def test_huge_int_rejected_not_raw_valueerror() -> None:
    with pytest.raises(CanonicalFormError, match="digits"):
        canonical_dumps(10**5000)
    with pytest.raises(CanonicalFormError, match="digits"):
        canonical_dumps([-(10**5000)])
    assert canonical_dumps(10**100) == "1" + "0" * 100


def test_deep_nesting_rejected_not_recursionerror() -> None:
    deep: list[object] = []
    for _ in range(3000):
        deep = [deep]
    with pytest.raises(CanonicalFormError, match="too deep"):
        canonical_dumps(deep)


def test_cycles_rejected() -> None:
    a: list[object] = []
    a.append(a)
    with pytest.raises(CanonicalFormError, match="cyclic"):
        canonical_dumps(a)
    d: dict[str, object] = {}
    d["x"] = [d]
    with pytest.raises(CanonicalFormError, match="cyclic"):
        canonical_dumps(d)
    shared = [1]
    assert canonical_dumps([shared, shared]) == "[[1],[1]]"  # sharing is not a cycle
