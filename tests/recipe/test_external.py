"""Tests for arah.recipe.external: from_function and imported."""

from __future__ import annotations

import hashlib
import inspect
import math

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
    to_json,
)
from arah.tensor_id import TensorSpec

from . import _funcs


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int64)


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

    monkeypatch.setattr(inspect, "getsource", lambda fn: "def ramp(shape): return 0\n")
    with pytest.raises(RecipeError, match=f"source_sha256.*{sha}") as e:
        from_json(d)
    changed = hashlib.sha256(b"def ramp(shape): return 0\n").hexdigest()
    assert changed in str(e.value)


def test_from_function_json_strict() -> None:
    d = to_json(from_function(_funcs.constant, (2,), value=2.0))
    bad = {**d, "params": {**d["params"], "module": "no_such_module_arah"}}
    with pytest.raises(RecipeError, match="import"):
        from_json(bad)
    bad = {**d, "params": {**d["params"], "qualname": "missing_fn"}}
    with pytest.raises(RecipeError, match="missing_fn"):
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
    # An int kwarg is valid JSON data, but a different construction than the float one.
    as_int = {**d, "params": {**d["params"], "kwargs": {"value": 2}}}
    assert from_json(as_int) != from_json(d)
    bad = {**d, "params": {**d["params"], "extra": 1}}
    with pytest.raises(RecipeError, match="unexpected"):
        from_json(bad)
    # A method reached by an attribute walk is fine.
    m = from_function(_funcs.Holder.method, (1,))
    assert from_json(to_json(m)) == m


def test_from_function_rejects_lambda_and_closure() -> None:
    with pytest.raises(RecipeError, match="lambda"):
        from_function(_funcs.square, (1,))
    with pytest.raises(RecipeError, match="<locals>"):
        from_function(_funcs.make_closure(), (1,))  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="source"):
        from_function(math.cos, (1,))  # type: ignore[arg-type]
    ns: dict[str, object] = {"__name__": "__main__"}
    exec("import torch\ndef f(shape):\n    return torch.zeros(shape, dtype=torch.float64)\n", ns)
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
    assert FromFunction.user_code is True
    assert FromFunction.transcendental is False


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


def test_imported_int64_large_raises() -> None:
    big = torch.tensor([2**53, 1], dtype=torch.int64)
    with pytest.raises(RecipeError, match="2\\*\\*53"):
        imported(big, "x").evaluate((2,))
    neg = torch.tensor([-(2**53)], dtype=torch.int64)
    with pytest.raises(RecipeError, match="2\\*\\*53"):
        imported(neg, "x").evaluate((1,))
    ok = torch.tensor([2**53 - 1, -(2**53 - 1), 0], dtype=torch.int64)
    v = imported(ok, "x").evaluate((3,))
    assert v.tolist() == [float(2**53 - 1), float(-(2**53 - 1)), 0.0]
    if hasattr(torch, "uint64"):
        u = torch.tensor([2**63 + 5], dtype=torch.uint64)
        with pytest.raises(RecipeError, match="2\\*\\*53"):
            imported(u, "x").evaluate((1,))
        u_ok = torch.tensor([7], dtype=torch.uint64)
        assert imported(u_ok, "x").evaluate((1,)).tolist() == [7.0]


def test_imported_dtype_conversions() -> None:
    vals = [1.5, -2.0, 0.25, 0.0]
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        t = torch.tensor(vals, dtype=dt)
        assert imported(t, "x").evaluate((4,)).tolist() == vals
    for name in ("float8_e4m3fn", "float8_e5m2"):
        if hasattr(torch, name):
            t = torch.tensor(vals).to(getattr(torch, name))
            assert imported(t, "x").evaluate((4,)).tolist() == vals
    b = torch.tensor([True, False])
    assert imported(b, "x").evaluate((2,)).tolist() == [1.0, 0.0]
    for dt in (torch.int8, torch.uint8, torch.int16, torch.int32):
        t = torch.tensor([1, 2, 3], dtype=dt)
        assert imported(t, "x").evaluate((3,)).tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(RecipeError, match="complex"):
        imported(torch.ones(2, dtype=torch.complex64), "x").evaluate((2,))
    nan16 = torch.tensor([0x7E01], dtype=torch.int16).view(torch.float16)
    out = imported(nan16, "x").evaluate((1,))
    assert torch.equal(_bits(out), torch.tensor([0x7FF8000000000000]))


def test_imported_never_mutated() -> None:
    orig = torch.tensor([1.0, math.nan, 3.0], dtype=torch.float64)
    orig.view(torch.int64)[1] = 0x7FF0000000000001  # a NaN with a payload
    before = orig.clone()
    c = imported(orig, "x")
    stored = c.tensor
    stored_bits = _bits(stored).clone()
    out = c.evaluate((3,))
    assert torch.equal(_bits(stored), stored_bits)  # payload NaN untouched
    assert out.view(torch.int64)[1].item() == 0x7FF8000000000000
    out.fill_(7.0)  # mutating the result does not touch the construction
    assert torch.equal(_bits(c.tensor), stored_bits)
    orig.fill_(0.0)  # mutating the caller's tensor afterwards does not either
    assert torch.equal(_bits(c.tensor), _bits(before))
    assert c.evaluate((3,))[0].item() == 1.0
    # float64 non-NaN path: evaluate returns a new tensor, not the stored one.
    f = imported(torch.tensor([1.0, 2.0], dtype=torch.float64), "y")
    v = f.evaluate((2,))
    v.fill_(0.0)
    assert f.evaluate((2,)).tolist() == [1.0, 2.0]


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
