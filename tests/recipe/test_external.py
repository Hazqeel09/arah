"""Tests for arah.recipe.external: from_function and imported."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import sys
import types

import pytest
import torch

from arah import tensor_id
from arah.errors import RecipeError
from arah.recipe import (
    FromFunction,
    Imported,
    eye,
    from_function,
    from_json,
    imported,
    register_function,
    registered_functions,
    to_json,
    weight_function,
)
from arah.recipe import external as ext
from arah.tensor_id import TensorSpec

from . import _funcs


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int64)


def _ff_json(module: str, qualname: str) -> dict[str, object]:
    return {
        "kind": "from_function",
        "params": {
            "module": module,
            "qualname": qualname,
            "source_sha256": "0" * 64,
            "shape": [1],
            "kwargs": {},
        },
    }


# --------------------------------------------------------------------------- from_function


def test_from_function_roundtrip_and_hash_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    c = from_function(_funcs.ramp, (2, 3), start=1.5, step=0.5)
    assert isinstance(c, FromFunction)
    v = c.evaluate((2, 3))
    assert torch.equal(v, torch.arange(6, dtype=torch.float64).reshape(2, 3) * 0.5 + 1.5)
    d = to_json(c)
    sha = hashlib.sha256(inspect.getsource(_funcs.ramp).encode("utf-8")).hexdigest()
    assert d["params"] == {
        "module": _funcs.__name__,
        "qualname": "ramp",
        "source_sha256": sha,
        "shape": [2, 3],
        "kwargs": {"start": 1.5, "step": 0.5},
    }
    back = from_json(d)
    assert back == c
    assert torch.equal(back.evaluate((2, 3)), v)
    assert c.free_constants() == (1.5, 0.5)
    assert c.shape(None) == (2, 3)
    assert c.source_sha256 == sha

    # Drift guard: the registered function's hash differs from the one the recipe recorded.
    key = f"{_funcs.__name__}:ramp"
    changed = hashlib.sha256(b"def ramp(shape): return 0\n").hexdigest()
    monkeypatch.setitem(ext._FUNCTIONS, key, (_funcs.ramp, changed))
    with pytest.raises(RecipeError, match=f"source_sha256.*{sha}") as e:
        from_json(d)
    assert changed in str(e.value)


def test_from_function_json_strict() -> None:
    d = to_json(from_function(_funcs.constant, (2,), value=2.0))
    bad = {**d, "params": {**d["params"], "qualname": "missing_fn"}}
    with pytest.raises(RecipeError, match="missing_fn is not registered"):
        from_json(bad)
    bad = {**d, "params": {**d["params"], "kwargs": [2.0]}}
    with pytest.raises(RecipeError, match=r"params\.kwargs: kwargs must be a dict"):
        from_json(bad)
    bad = {**d, "params": {**d["params"], "kwargs": {"value": (2.0,)}}}
    with pytest.raises(RecipeError, match=r"params\.kwargs\.value"):
        from_json(bad)
    bad = {**d, "params": {**d["params"], "source_sha256": "ABC"}}
    with pytest.raises(RecipeError, match=r"params\.source_sha256"):
        from_json(bad)
    bad = {**d, "params": {**d["params"], "source_sha256": "1" * 64}}
    with pytest.raises(RecipeError, match="changed"):
        from_json(bad)
    for key, value in [("module", 3), ("qualname", None), ("module", "")]:
        bad = {**d, "params": {**d["params"], key: value}}
        with pytest.raises(RecipeError, match=rf"params\.{key}"):
            from_json(bad)
    # An int kwarg is valid JSON data, but a different construction than the float one.
    as_int = {**d, "params": {**d["params"], "kwargs": {"value": 2}}}
    assert from_json(as_int) != from_json(d)
    bad = {**d, "params": {**d["params"], "extra": 1}}
    with pytest.raises(RecipeError, match="unexpected"):
        from_json(bad)
    m = from_function(_funcs.Holder.method, (1,))
    assert from_json(to_json(m)) == m


@pytest.mark.parametrize(
    ("module", "qualname"),
    [
        ("this", "s"),
        ("os", "system"),
        ("shutil", "rmtree"),
        ("arah_never_imported_zq81", "f"),
        ("arah_never_imported_zq81.sub", "a.b.c"),
        ("..", ".."),
        ("os:path", "join"),
    ],
)
def test_from_json_never_imports_named_modules(module: str, qualname: str) -> None:
    before = set(sys.modules)
    with pytest.raises(RecipeError, match="is not registered in this process"):
        from_json(_ff_json(module, qualname))
    assert set(sys.modules) == before
    assert "arah_never_imported_zq81" not in sys.modules


def test_from_json_rejects_unregistered_real_function() -> None:
    before = set(sys.modules)
    with pytest.raises(RecipeError, match="weight_function"):
        from_json(_ff_json(_funcs.__name__, "unregistered"))
    assert set(sys.modules) == before
    # The correct hash of a real, importable, unregistered function does not help either.
    import shutil

    d = _ff_json("shutil", "rmtree")
    d["params"]["source_sha256"] = hashlib.sha256(  # type: ignore[index]
        inspect.getsource(shutil.rmtree).encode("utf-8")
    ).hexdigest()
    with pytest.raises(RecipeError, match="not registered"):
        from_json(d)


def test_from_function_requires_registration() -> None:
    with pytest.raises(RecipeError, match=r"decorate it with @arah\.recipe\.weight_function"):
        from_function(_funcs.unregistered, (1,))
    assert f"{_funcs.__name__}:ramp" in registered_functions()
    assert f"{_funcs.__name__}:unregistered" not in registered_functions()
    assert register_function is weight_function


def test_weight_function_reregistration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ext, "_FUNCTIONS", dict(ext._FUNCTIONS))
    assert weight_function(_funcs.ramp) is _funcs.ramp  # idempotent
    # A different function object under the same key raises.
    clone = types.FunctionType(_funcs.ramp.__code__, _funcs.ramp.__globals__, "ramp")
    clone.__qualname__ = "ramp"
    clone.__module__ = _funcs.__name__
    with pytest.raises(RecipeError, match="already registered"):
        weight_function(clone)
    # The same object with a different source hash raises.
    monkeypatch.setattr(inspect, "getsource", lambda fn: "changed\n")
    with pytest.raises(RecipeError, match="already registered"):
        weight_function(_funcs.ramp)


def test_from_function_rejects_lambda_and_closure() -> None:
    with pytest.raises(RecipeError, match="lambda"):
        weight_function(_funcs.square)
    with pytest.raises(RecipeError, match="lambda"):
        from_function(_funcs.square, (1,))
    with pytest.raises(RecipeError, match="<locals>"):
        weight_function(_funcs.make_closure())  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="<locals>"):
        from_function(_funcs.make_closure(), (1,))  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="source"):
        weight_function(math.cos)
    with pytest.raises(RecipeError, match="source"):
        from_function(math.cos, (1,))  # type: ignore[arg-type]
    ns: dict[str, object] = {"__name__": "__main__"}
    exec("import torch\ndef f(shape):\n    return torch.zeros(shape, dtype=torch.float64)\n", ns)
    with pytest.raises(RecipeError, match="__main__"):
        weight_function(ns["f"])
    with pytest.raises(RecipeError, match="__main__"):
        from_function(ns["f"], (1,))  # type: ignore[arg-type]


def test_from_function_kwargs_validated() -> None:
    with pytest.raises(RecipeError, match="kwargs"):
        from_function(_funcs.constant, (1,), value=object())
    with pytest.raises(RecipeError, match="kwargs"):
        from_function(_funcs.constant, (1,), value={1: 2})
    with pytest.raises(RecipeError, match="signature"):
        from_function(_funcs.constant, (1,), nope=1.0)
    c = from_function(_funcs.constant, (1,), value=math.nan)
    assert math.isnan(c.free_constants()[0])
    nested = from_function(_funcs.ramp, (2,), start=1.0, step=2.0)
    assert from_json(to_json(nested)) == nested


def test_from_function_wrong_dtype_or_shape_raises() -> None:
    for fn in (_funcs.wrong_dtype, _funcs.wrong_shape, _funcs.not_a_tensor, _funcs.needs_grad):
        c = from_function(fn, (2, 2))  # type: ignore[arg-type]
        with pytest.raises(RecipeError, match=fn.__name__):
            c.evaluate((2, 2))
    s = from_function(_funcs.strided, (2, 3)).evaluate((2, 3))
    assert s.is_contiguous()
    assert torch.equal(s, torch.arange(6, dtype=torch.float64).reshape(3, 2).T)
    nan = from_function(_funcs.nan_payload, (3,)).evaluate((3,))
    assert torch.equal(_bits(nan), torch.full((3,), 0x7FF8000000000000, dtype=torch.int64))


def test_from_function_user_code_flag() -> None:
    from arah.recipe import Construction, dft

    assert FromFunction.user_code is True
    assert FromFunction.transcendental is False
    assert Construction.user_code is False
    plain = eye(2) + imported(torch.ones(2, 2), "x")
    assert not plain.contains_user_code
    assert not plain.contains_transcendental
    assert plain.rebuild_bit_exact
    user = eye(2) + from_function(_funcs.constant, (2, 2), value=1.0)
    assert user.contains_user_code
    assert not user.contains_transcendental
    assert not user.rebuild_bit_exact
    trans = 2.0 * (eye(3) + dft(3, "real"))
    assert trans.contains_transcendental
    assert not trans.contains_user_code
    assert not trans.rebuild_bit_exact


# --------------------------------------------------------------------------- imported


def test_imported_roundtrip_with_resolver() -> None:
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    c = imported(t, "unit-test")
    assert isinstance(c, Imported)
    assert c.spec == TensorSpec((2, 3), torch.float32)
    d = to_json(c)
    assert d["params"] == {
        "digest": tensor_id.digest(t),
        "spec": {"shape": [2, 3], "dtype": "float32"},
        "source": "unit-test",
    }
    store = {tensor_id.digest(t): t.clone()}
    back = from_json(d, resolve_import=store.__getitem__)
    assert back == c
    assert hash(back) == hash(c)
    assert torch.equal(back.evaluate((2, 3)), t.double())
    assert c.free_constants() == ()
    assert imported(t.clone(), "unit-test") == c
    assert imported(t, "other") != c


def test_imported_requires_resolver() -> None:
    d = to_json(imported(torch.ones(2), "x"))
    with pytest.raises(RecipeError, match=r"needs tensor blob.*resolve_import"):
        from_json(d)
    nested = to_json(eye(2) + imported(torch.ones(2, 2), "x"))
    with pytest.raises(RecipeError, match=r"terms\[1\].*needs tensor blob"):
        from_json(nested)


def test_imported_resolver_digest_mismatch_raises() -> None:
    t = torch.ones(3, dtype=torch.float64)
    d = to_json(imported(t, "x"))
    with pytest.raises(RecipeError, match="digest"):
        from_json(d, resolve_import=lambda k: torch.zeros(3, dtype=torch.float64))
    with pytest.raises(RecipeError, match="Tensor"):
        from_json(d, resolve_import=lambda k: [1.0, 1.0, 1.0])  # type: ignore[arg-type,return-value]
    # Spec mismatch with a forged digest field: the spec is checked too.
    bad = {**d, "params": {**d["params"], "spec": {"shape": [3], "dtype": "float32"}}}
    with pytest.raises(RecipeError, match=r"spec|digest"):
        from_json(bad, resolve_import=lambda k: t)
    bad = {**d, "params": {**d["params"], "digest": "zz"}}
    with pytest.raises(RecipeError, match="digest"):
        from_json(bad, resolve_import=lambda k: t)


def test_imported_resolver_exceptions_wrapped() -> None:
    t = torch.ones(2, dtype=torch.float64)
    d = to_json(imported(t, "x"))
    dg = tensor_id.digest(t)

    def missing(key: str) -> torch.Tensor:
        raise KeyError(key)

    with pytest.raises(RecipeError, match=f"resolve_import failed for imported tensor {dg}"):
        from_json(d, resolve_import=missing)

    def arah_error(key: str) -> torch.Tensor:
        raise RecipeError("blob store offline")

    with pytest.raises(RecipeError, match=r"^blob store offline$"):
        from_json(d, resolve_import=arah_error)


def _int_view(t: torch.Tensor) -> torch.Tensor:
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return t.contiguous().view(ints[t.element_size()])


def test_imported_nan_canonicalized_at_construction_and_load() -> None:
    payload = torch.tensor([1.0, 0.0, 3.0], dtype=torch.float64)
    payload.view(torch.int64)[1] = 0x7FF0000000000001  # a NaN with a payload
    canon = payload.clone()
    canon.view(torch.int64)[1] = 0x7FF8000000000000
    c = imported(payload, "x")
    assert torch.equal(_bits(c.tensor), _bits(canon))
    assert c.tensor_digest == tensor_id.digest(canon)
    assert c == imported(canon, "x")
    # The loader canonicalizes the resolved blob before verifying it.
    back = from_json(to_json(c), resolve_import=lambda k: payload.clone())
    assert back == c
    assert torch.equal(_bits(back.tensor), _bits(canon))
    # Lower-precision floats: every NaN becomes the cast of the canonical float64 NaN.
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.tensor([math.nan, -math.nan, 1.0], dtype=dt)
        stored = imported(t, "x").tensor
        ref = torch.tensor(math.nan, dtype=torch.float64).to(dt).reshape(1)
        assert torch.equal(_int_view(stored[:2]), _int_view(ref.expand(2)))
    nan16 = torch.tensor([0x7E01], dtype=torch.int16).view(torch.float16)
    out = imported(nan16, "x").evaluate((1,))
    assert torch.equal(_bits(out), torch.tensor([0x7FF8000000000000]))


def test_imported_int64_large_raises() -> None:
    big = torch.tensor([2**53, 1], dtype=torch.int64)
    with pytest.raises(RecipeError, match=r"2\*\*53"):
        imported(big, "x")
    neg = torch.tensor([-(2**53)], dtype=torch.int64)
    with pytest.raises(RecipeError, match=r"2\*\*53"):
        imported(neg, "x")
    ok = torch.tensor([2**53 - 1, -(2**53 - 1), 0], dtype=torch.int64)
    c = imported(ok, "x")
    assert c.evaluate((3,)).tolist() == [float(2**53 - 1), float(-(2**53 - 1)), 0.0]
    if hasattr(torch, "uint64"):
        u = torch.tensor([2**63 + 5], dtype=torch.uint64)
        with pytest.raises(RecipeError, match=r"2\*\*53"):
            imported(u, "x")
        u_ok = torch.tensor([7], dtype=torch.uint64)
        assert imported(u_ok, "x").evaluate((1,)).tolist() == [7.0]
    # Backstop: evaluate re-checks even if the stored copy were somehow out of range.
    c.__dict__["_imported_tensor"] = big[:1].repeat(3)
    with pytest.raises(RecipeError, match=r"2\*\*53"):
        c.evaluate((3,))


def test_imported_dtype_conversions() -> None:
    vals = [1.5, -2.0, 0.25, 0.0]
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        t = torch.tensor(vals, dtype=dt)
        assert imported(t, "x").evaluate((4,)).tolist() == vals
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        if hasattr(torch, name):
            t = torch.tensor([*vals, math.nan]).to(getattr(torch, name))
            out = imported(t, "x").evaluate((5,))
            assert out[:4].tolist() == vals
            assert out[4].view(torch.int64).item() == 0x7FF8000000000000
    b = torch.tensor([True, False])
    assert imported(b, "x").evaluate((2,)).tolist() == [1.0, 0.0]
    for dt in (torch.int8, torch.uint8, torch.int16, torch.int32):
        t = torch.tensor([1, 2, 3], dtype=dt)
        assert imported(t, "x").evaluate((3,)).tolist() == [1.0, 2.0, 3.0]
    for dt in (torch.complex64, torch.complex128):
        with pytest.raises(RecipeError, match="complex"):
            imported(torch.ones(2, dtype=dt), "x")


def test_imported_tensor_is_private() -> None:
    orig = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    c = imported(orig, "x")
    assert [f.name for f in dataclasses.fields(c)] == ["source"]
    assert "tensor" not in repr(c)
    expected = c.evaluate((3,)).clone()
    got = c.tensor
    got.fill_(9.0)  # mutating the returned clone does not touch the construction
    assert c.tensor is not c.tensor
    assert torch.equal(c.evaluate((3,)), expected)
    orig.fill_(0.0)  # nor does mutating the caller's original afterwards
    assert torch.equal(c.evaluate((3,)), expected)
    out = c.evaluate((3,))
    out.fill_(7.0)  # nor does mutating an evaluate result
    assert torch.equal(c.evaluate((3,)), expected)


def test_imported_validation() -> None:
    with pytest.raises(RecipeError, match="source"):
        imported(torch.ones(1), "")
    with pytest.raises(RecipeError, match="source"):
        imported(torch.ones(1), 3)  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="Tensor"):
        imported([1.0], "x")  # type: ignore[arg-type]
    t = torch.ones(2, 3, requires_grad=True)
    c = imported(t, "x")
    assert not c.tensor.requires_grad
    nc = torch.arange(6.0).reshape(2, 3).T
    assert imported(nc, "x").evaluate((3, 2)).tolist() == nc.tolist()
    with pytest.raises(RecipeError, match="expected"):
        c.evaluate((3, 2))
    assert c.shape(None) == (2, 3)
