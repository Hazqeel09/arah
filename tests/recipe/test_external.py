"""Tests for arah.recipe.external: from_function and imported."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import math
import sys
import types
from pathlib import Path
from typing import ClassVar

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
    with pytest.raises(
        RecipeError, match=r"not registered in this process|dotted Python identifier"
    ):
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


def test_weight_function_reregistration_latest_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ext, "_FUNCTIONS", dict(ext._FUNCTIONS))
    key = f"{_funcs.__name__}:ramp"
    old_node = from_function(_funcs.ramp, (2,))
    assert weight_function(_funcs.ramp) is _funcs.ramp  # same object: no-op
    # A different function object under the same key replaces the entry.
    clone = types.FunctionType(
        _funcs.ramp.__code__, _funcs.ramp.__globals__, "ramp", _funcs.ramp.__defaults__
    )
    clone.__module__ = _funcs.__name__
    assert weight_function(clone) is clone
    assert ext._FUNCTIONS[key][0] is clone
    with pytest.raises(RecipeError, match=f"stale reference: {key} was re-registered"):
        from_function(_funcs.ramp, (2,))
    assert from_function(clone, (2,)).evaluate((2,)).tolist() == [0.0, 1.0]
    assert old_node.evaluate((2,)).tolist() == [0.0, 1.0]  # built nodes keep working
    # Even a changed source hash replaces (latest wins).
    monkeypatch.setattr(inspect, "getsource", lambda fn: "changed\n")
    weight_function(_funcs.ramp)
    assert ext._FUNCTIONS[key] == (_funcs.ramp, hashlib.sha256(b"changed\n").hexdigest())
    with pytest.raises(RecipeError, match="source_sha256"):
        from_json(to_json(old_node))


_RELOAD_SRC = """
import torch
from arah.recipe import weight_function


@weight_function
def made(shape):
    return torch.full(shape, {value}, dtype=torch.float64)
"""


def test_reload_fixture_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "arah_reload_fixture_k27"
    path = tmp_path / f"{name}.py"
    path.write_text(_RELOAD_SRC.format(value="1.0"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(ext, "_FUNCTIONS", dict(ext._FUNCTIONS))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    try:
        mod = importlib.import_module(name)
        old = from_function(mod.made, (2,))
        old_json = to_json(old)
        # A plain reload works: a new object replaces the entry, same hash.
        mod = importlib.reload(mod)
        assert from_json(old_json) == old
        with pytest.raises(RecipeError, match="stale reference"):
            from_function(old.fn, (2,))
        # Edit and reload: old nodes keep the old hash; old JSON fails the drift check.
        path.write_text(_RELOAD_SRC.format(value="2.50"))
        mod = importlib.reload(mod)
        assert old.source_sha256 == old_json["params"]["source_sha256"]
        assert old.evaluate((2,)).tolist() == [1.0, 1.0]
        with pytest.raises(RecipeError, match="changed"):
            from_json(old_json)
        fresh = from_function(mod.made, (2,))
        assert fresh.source_sha256 != old.source_sha256
        assert fresh.evaluate((2,)).tolist() == [2.5, 2.5]
        assert from_json(to_json(fresh)) == fresh
    finally:
        sys.modules.pop(name, None)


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
    # A lambda renamed to look like a def is still a lambda (checked on the code object).
    renamed = lambda shape: torch.zeros(shape, dtype=torch.float64)  # noqa: E731
    renamed.__name__ = renamed.__qualname__ = "renamed"
    with pytest.raises(RecipeError, match="lambda"):
        weight_function(renamed)
    # A rewritten __qualname__ is refused.
    fake = types.FunctionType(_funcs.unregistered.__code__, _funcs.__dict__, "unregistered")
    fake.__qualname__ = "other_name"
    with pytest.raises(RecipeError, match="__qualname__ was rewritten"):
        weight_function(fake)
    # A closure disguised with a module-level qualname is refused.
    inner = _funcs.make_real_closure()
    assert isinstance(inner, types.FunctionType)
    code = inner.__code__.replace(co_qualname="inner")
    disguised = types.FunctionType(code, _funcs.__dict__, "inner", None, inner.__closure__)
    assert "<locals>" not in disguised.__qualname__
    assert disguised.__closure__ is not None
    with pytest.raises(RecipeError, match="closure"):
        weight_function(disguised)
    # Any other decorator's wrapper is refused (its body would escape the source hash).
    wrapped = _funcs.passthrough(_funcs.unregistered)
    assert wrapped.__qualname__ == "unregistered"  # functools.wraps disguises the name
    with pytest.raises(RecipeError, match="<locals>"):
        weight_function(wrapped)
    # A rewritten __module__ (globals say otherwise) is refused.
    moved = types.FunctionType(_funcs.unregistered.__code__, _funcs.__dict__, "unregistered")
    moved.__module__ = "somewhere.else"
    with pytest.raises(RecipeError, match="__module__ was rewritten"):
        weight_function(moved)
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
    from arah.recipe import Construction

    @dataclasses.dataclass(frozen=True, eq=False)
    class Libm(Construction):  # not registered: a stand-in for a platform-libm kind
        kind: ClassVar[str] = "libm_probe"
        transcendental: ClassVar[bool] = True

        def _shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...] | None:
            return (3, 3)

        def _evaluate(self, shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64)

        def params(self) -> dict[str, object]:
            return {}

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
    trans = 2.0 * (eye(3) + Libm())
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


def test_imported_repr_and_replace_guard() -> None:
    import copy

    t = torch.ones(2, 3, dtype=torch.float32)
    c = imported(t, "blob:a")
    r = repr(c)
    assert c.tensor_digest in r
    assert "shape=(2, 3)" in r
    assert "torch.float32" in r
    assert "blob:a" in r
    with pytest.raises(RecipeError, match=r"dataclasses\.replace is unsupported"):
        dataclasses.replace(c, source="other")
    with pytest.raises(RecipeError, match=r"dataclasses\.replace is unsupported"):
        dataclasses.replace(c)
    if hasattr(copy, "replace"):
        with pytest.raises(RecipeError, match="unsupported"):
            copy.replace(c, source="other")


def test_pretty_printing_uses_repr() -> None:
    from hypothesis.vendor.pretty import pretty

    c = eye(2) + imported(torch.ones(2, 2), "x")
    assert pretty(c) == repr(c)
    i = imported(torch.ones(2), "y")
    assert pretty(i) == repr(i)


def test_imported_load_copies_and_digests_once(monkeypatch: pytest.MonkeyPatch) -> None:
    t = torch.arange(4, dtype=torch.float64)
    d = to_json(imported(t, "x"))
    calls: list[int] = []
    real_digest = tensor_id.digest
    real_to = torch.Tensor.to

    def counting_digest(x: torch.Tensor) -> str:
        calls.append(0)
        return real_digest(x)

    copies: list[int] = []

    def counting_to(self: torch.Tensor, *a: object, **k: object) -> torch.Tensor:
        copies.append(0)
        return real_to(self, *a, **k)  # type: ignore[call-overload]

    monkeypatch.setattr(tensor_id, "digest", counting_digest)
    blob = t.clone()
    monkeypatch.setattr(torch.Tensor, "to", counting_to)  # the stored copy is one .to(copy=True)
    back = from_json(d, resolve_import=lambda k: blob)
    monkeypatch.undo()
    assert len(calls) == 1
    assert len(copies) == 1
    assert torch.equal(back.evaluate((4,)), t)
    # A corrupted blob is caught by that single digest, reported at params.digest.
    bad = t.clone()
    bad[0] = 9.0
    with pytest.raises(RecipeError, match=r"params\.digest: .*recipe pins digest"):
        from_json(d, resolve_import=lambda k: bad)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_imported_from_cuda_tensor() -> None:
    t = torch.tensor([1.0, math.nan, 3.0], dtype=torch.float16, device="cuda")
    c = imported(t, "gpu")
    assert c.tensor.device.type == "cpu"
    assert c.tensor_digest == tensor_id.digest(c.tensor)
    out = c.evaluate((3,))
    assert out[1].view(torch.int64).item() == 0x7FF8000000000000
    back = from_json(to_json(c), resolve_import=lambda k: t)  # a CUDA blob loads too
    assert back == c


def test_from_function_user_exception_becomes_recipe_error() -> None:
    c = from_function(_funcs.ramp, (2,), step="x")  # binds, then fails inside the function
    with pytest.raises(RecipeError, match=r"from_function .*:ramp raised TypeError") as info:
        c.evaluate((2,))
    assert isinstance(info.value.__cause__, TypeError)
