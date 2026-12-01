"""arah.Module, weight/buffer declarations, author(), records(), aliases() and audit()."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from torch import nn

import arah
from arah.claims import exact
from arah.errors import ArahError, AuthoringError, RecipeError
from arah.module import (
    AuditReport,
    Basis,
    BufferDecl,
    WeightDecl,
    WeightRecord,
    aliases,
    audit,
    author,
    buffer,
    install_record,
    records,
    weight,
)
from arah.recipe import (
    Overlay,
    Recipe,
    block,
    eye,
    from_function,
    full,
    givens,
    imported,
    literal,
    zeros,
)
from arah.region import Region
from arah.tensor_id import digest
from recipe.strategies import shaped_constructions


class Router(arah.Module):
    """The design doc's Router, with the read-out written as a 2-D block."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = arah.weight(
            # slot 4 of the output reads input 4 + 2 (token class 2): eye(4, 1, -2) is a 4x1
            # column with a single 1 in row 2.
            block([[eye(4), 0], [0, eye(4, 1, -2)]]),
            why="route features 0-3 straight through; slot 4 reads token class 2",
            claims=[exact("proj restricted to x[:4] is the identity")],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.proj


def test_spec_example_router() -> None:
    m = Router()
    assert isinstance(m.proj, nn.Parameter)
    assert m.proj.shape == (8, 5)
    assert m.proj.dtype == torch.float32
    x = torch.arange(8, dtype=torch.float32)
    y = m(x)
    assert y.tolist() == [0.0, 1.0, 2.0, 3.0, 6.0]
    y.sum().backward()
    assert m.proj.grad is not None
    assert m.proj.grad.shape == (8, 5)
    rec = records(m)["proj"]
    assert isinstance(rec, WeightRecord)
    assert rec.recipe.base == block([[eye(4), 0], [0, eye(4, 1, -2)]])
    assert rec.recipe.why.startswith("route features")
    assert rec.claims == (exact("proj restricted to x[:4] is the identity"),)
    assert rec.kind == "parameter"
    assert rec.origin == "authored"
    assert rec.basis is Basis.author_choice
    assert rec.citation is None
    assert rec.derivation is None
    assert rec.value_digest == digest(m.proj)
    assert rec._baseline.device == torch.device("cpu")
    assert audit(m).ok


def test_weight_declaration_defaults() -> None:
    d = weight(eye(3), why="identity")
    assert isinstance(d, WeightDecl)
    assert d.recipe.spec.dtype == torch.float32
    assert d.recipe.author == "unspecified"
    assert d.requires_grad is True
    assert d.dtype is None
    assert d.basis is Basis.author_choice
    t = torch.ones(2, 3, dtype=torch.float16)
    di = weight(imported(t, "hub:demo"), why="pinned")
    assert di.recipe.spec.dtype == torch.float16
    b = buffer(zeros(), why="scratch", shape=(2,), dtype=torch.int64)
    assert isinstance(b, BufferDecl)
    assert b.persistent is True
    assert b.recipe.spec == arah.module.TensorSpec((2,), torch.int64)


def test_weight_needs_why() -> None:
    with pytest.raises(AuthoringError):
        weight(eye(2), why="  ")


def test_weight_int_requires_grad_raises() -> None:
    with pytest.raises(AuthoringError, match="requires_grad"):
        weight(eye(2), why="x", dtype=torch.int64)
    d = weight(eye(2), why="x", dtype=torch.int64, requires_grad=False)
    assert d.recipe.spec.dtype == torch.int64


def test_weight_from_recipe() -> None:
    r = Recipe.of(eye(2), why="identity", author="alice", dtype=torch.float64)
    d = weight(r, why="identity", author="alice")
    assert d.recipe == r
    # a Recipe carries its own rationale and dtype: conflicting arguments are refused
    with pytest.raises(AuthoringError, match="why"):
        weight(r, why="something else")
    with pytest.raises(AuthoringError, match="author"):
        weight(r, why="identity", author="bob")
    with pytest.raises(AuthoringError, match="dtype"):
        weight(r, why="identity", dtype=torch.float32)
    with pytest.raises(AuthoringError, match="shape"):
        weight(r, why="identity", shape=(3, 3))
    # the default author is accepted and keeps the recipe's own
    assert weight(r, why="identity").recipe.author == "alice"


def test_weight_rejects_non_claims() -> None:
    with pytest.raises(AuthoringError, match="Claim"):
        weight(eye(2), why="x", claims=["not a claim"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("basis", "citation", "derivation", "ok"),
    [
        (Basis.author_choice, None, None, True),
        (Basis.author_choice, "Knuth 1997", None, False),
        (Basis.author_choice, None, "from a", False),
        (Basis.author_choice, "Knuth 1997", "from a", False),
        (Basis.published_constant, "Knuth 1997, p. 12", None, True),
        (Basis.published_constant, None, None, False),
        (Basis.published_constant, "   ", None, False),
        (Basis.published_constant, "Knuth 1997", "from a", False),
        (Basis.published_constant, None, "from a", False),
        (Basis.derived, None, "inverse of claim c1", True),
        (Basis.derived, None, None, False),
        (Basis.derived, None, "", False),
        (Basis.derived, "Knuth 1997", "from a", False),
        (Basis.derived, "Knuth 1997", None, False),
        ("derived", None, "from a", True),
        ("fitted", None, None, False),
        (7, None, None, False),
    ],
)
def test_basis_validation_matrix(
    basis: object, citation: str | None, derivation: str | None, ok: bool
) -> None:
    kwargs = {"basis": basis, "citation": citation, "derivation": derivation}
    if ok:
        d = weight(eye(2), why="x", **kwargs)  # type: ignore[arg-type]
        assert isinstance(d.basis, Basis)
        assert d.basis == Basis(str(basis))
        assert buffer(eye(2), why="x", **kwargs).basis == d.basis  # type: ignore[arg-type]
    else:
        with pytest.raises(AuthoringError):
            weight(eye(2), why="x", **kwargs)  # type: ignore[arg-type]
        with pytest.raises(AuthoringError):
            buffer(eye(2), why="x", **kwargs)  # type: ignore[arg-type]


def test_basis_has_exactly_three_members() -> None:
    assert [b.value for b in Basis] == ["published_constant", "derived", "author_choice"]


class Plain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2, 2))
        self.register_buffer("b", torch.zeros(2))


class Twin(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(2), why="identity", author="alice")
        self.b = buffer(zeros(), why="offset", author="alice", shape=(2,))


def test_plain_parameter_is_unauthored_in_audit() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = weight(eye(2), why="identity", author="alice")
            self.raw = nn.Parameter(torch.ones(2))
            self.register_buffer("rb", torch.ones(2))

    rep = audit(M())
    assert isinstance(rep, AuditReport)
    assert rep.unauthored == ["raw", "rb"]
    assert not rep.ok


def test_state_dict_unchanged_by_arah() -> None:
    a, p = Twin(), Plain()
    assert list(a.state_dict()) == list(p.state_dict()) == ["w", "b"]
    assert [n for n, _ in a.named_parameters()] == ["w"]
    assert [n for n, _ in a.named_buffers()] == ["b"]


def test_non_persistent_buffer_not_in_state_dict() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = buffer(eye(2), why="cache", author="alice", persistent=False)

    m = M()
    assert list(m.state_dict()) == []
    assert records(m)["c"].kind == "buffer"
    rep = audit(m)
    assert rep.ok
    assert rep.unchecked_state == []


def test_author_on_nn_linear() -> None:
    class Net(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 3, dtype=torch.float64)
            author(self, "lin.weight", weight(eye(3), why="identity map", author="alice"))
            author(self.lin, "bias", weight(zeros(), why="no offset", author="alice", shape=(3,)))

    net = Net()
    w = net.lin.weight
    assert w.dtype == torch.float64  # the dtype comes from the existing tensor
    assert torch.equal(w, torch.eye(3, dtype=torch.float64))
    assert torch.equal(net.lin.bias, torch.zeros(3, dtype=torch.float64))
    recs = records(net)
    assert set(recs) == {"lin.weight", "lin.bias"}
    assert recs["lin.weight"].recipe.spec.dtype == torch.float64
    assert "weight" in net.lin._arah_records  # the record lives on the owning module
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert torch.equal(net.lin(x), x)
    assert audit(net).ok


def test_author_keeps_parameter_object_and_device() -> None:
    lin = nn.Linear(2, 2)
    before = lin.weight
    author(lin, "weight", weight(eye(2), why="identity"))
    assert lin.weight is before
    assert records(lin)["weight"].value_digest == digest(lin.weight)


def test_author_shape_mismatch_raises() -> None:
    lin = nn.Linear(3, 2)
    with pytest.raises(AuthoringError, match="shape"):
        author(lin, "weight", weight(eye(3), why="identity"))
    assert records(lin) == {}


def test_author_explicit_dtype_mismatch_raises() -> None:
    lin = nn.Linear(2, 2)
    with pytest.raises(AuthoringError, match="dtype"):
        author(lin, "weight", weight(eye(2), why="identity", dtype=torch.float64))
    author(lin, "weight", weight(eye(2), why="identity", dtype=torch.float32))


def test_author_errors() -> None:
    lin = nn.Linear(2, 2)
    with pytest.raises(AuthoringError, match="no parameter or buffer"):
        author(lin, "nope", weight(eye(2), why="x"))
    with pytest.raises(AuthoringError, match="no submodule"):
        author(lin, "x.weight", weight(eye(2), why="x"))
    with pytest.raises(AuthoringError, match="buffer"):
        author(lin, "weight", buffer(eye(2), why="x"))
    m = Plain()
    with pytest.raises(AuthoringError, match="parameter"):
        author(m, "b", weight(zeros(), why="x", shape=(2,)))
    with pytest.raises(AuthoringError, match="persistent"):
        author(m, "b", buffer(zeros(), why="x", shape=(2,), persistent=False))
    with pytest.raises(AuthoringError, match="WeightDecl"):
        author(m, "w", eye(2))  # type: ignore[arg-type]


def test_author_requires_grad_applied() -> None:
    lin = nn.Linear(2, 2)
    author(lin, "weight", weight(eye(2), why="fixed", requires_grad=False))
    assert lin.weight.requires_grad is False


def test_install_record_in_place() -> None:
    lin = nn.Linear(2, 2)
    p = lin.weight
    r = Recipe.of(full(0.5), why="half", author="alice", dtype=torch.float32, shape=(2, 2))
    rec = install_record(
        lin, "weight", r, (), "parameter", Basis.author_choice, None, None, root=lin
    )
    assert lin.weight is p
    assert torch.equal(p, torch.full((2, 2), 0.5))
    assert lin._arah_records["weight"] is rec
    assert rec.value_digest == digest(p)
    assert rec._baseline.version == p._version
    assert rec._baseline.data_ptr == p.data_ptr()
    with pytest.raises(AuthoringError, match="kind"):
        install_record(lin, "weight", r, (), "buffer", Basis.author_choice, None, None, root=lin)
    r64 = Recipe.of(full(0.5), why="half", author="alice", dtype=torch.float64, shape=(2, 2))
    with pytest.raises(AuthoringError, match="dtype"):
        install_record(
            lin, "weight", r64, (), "parameter", Basis.author_choice, None, None, root=lin
        )


def test_nested_modules_qualified_names() -> None:
    class Inner(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(2), why="identity", author="alice")

    class Outer(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = Inner()
            self.seq = nn.Sequential(Inner(), nn.Linear(2, 2))
            self.top = weight(full(2.0), why="scale", author="alice", shape=(2,))

    m = Outer()
    assert list(records(m)) == ["top", "a.w", "seq.0.w"]
    rep = audit(m)
    assert rep.unauthored == ["seq.1.weight", "seq.1.bias"]


def test_tied_parameters_aliases() -> None:
    class Tied(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = weight(eye(3), why="embed", author="alice")
            self.dec = self.enc  # a plain Parameter assigned under a new name: a tie

    m = Tied()
    assert m.dec is m.enc
    assert list(records(m)) == ["enc"]
    assert aliases(m) == {"enc": ("dec",)}
    assert audit(m).ok
    assert list(m.state_dict()) == ["enc", "dec"]


def test_tied_parameters_across_nn_modules() -> None:
    class LM(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(4, 4)
            self.head = nn.Linear(4, 4, bias=False)
            self.head.weight = self.emb.weight
            author(self, "head.weight", weight(eye(4), why="tied identity", author="alice"))

    m = LM()
    # the first name in named_parameters(remove_duplicate=False) order wins
    assert list(records(m)) == ["emb.weight"]
    assert aliases(m) == {"emb.weight": ("head.weight",)}
    assert audit(m).ok


def test_deepcopy_keeps_records() -> None:
    m = Router()
    c = copy.deepcopy(m)
    assert records(c)["proj"].recipe == records(m)["proj"].recipe
    assert c._arah_records is not m._arah_records
    assert torch.equal(c.proj, m.proj)
    from arah.drift import drift

    assert drift(c) == []
    with pytest.raises(AuthoringError):
        c.proj = nn.Parameter(torch.zeros(8, 5))


def test_deepcopy_imported_record() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(imported(torch.ones(2, 2), "hub:x"), why="pinned", author="alice")

    c = copy.deepcopy(M())
    assert records(c)["w"].origin == "imported"


def test_imported_origin() -> None:
    t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = weight(imported(t, "hub:demo"), why="pretrained", author="alice")
            self.nested = weight(
                block([[imported(t, "hub:demo"), eye(2)]]), why="padded", author="alice"
            )
            r = Recipe.of(eye(2), why="identity", author="alice", dtype=torch.float32)
            r = r.with_overlay(
                Overlay(
                    Region.parse((0, slice(None)), (2, 2)),
                    imported(t[0:1], "hub:row"),
                    "row",
                    "alice",
                )
            )
            self.over = weight(r, why="identity", author="alice")
            self.mine = weight(eye(2), why="identity", author="alice")

    m = M()
    recs = records(m)
    assert {k: r.origin for k, r in recs.items()} == {
        "base": "imported",
        "nested": "imported",
        "over": "imported",
        "mine": "authored",
    }
    assert audit(m).origins == {
        "base": "imported",
        "nested": "imported",
        "over": "imported",
        "mine": "authored",
    }


def test_redeclare_replaces_record() -> None:
    m = Twin()
    old = m.w
    m.w = weight(full(3.0), why="scaled", author="bob", shape=(2, 2))
    assert m.w is not old
    rec = records(m)["w"]
    assert rec.recipe.why == "scaled"
    assert rec.recipe.author == "bob"
    assert torch.equal(m.w, torch.full((2, 2), 3.0))
    # redeclaring a parameter as a buffer moves it, as plain nn.Module assignment does
    m.w = buffer(eye(2), why="now a buffer", author="bob")
    assert "w" in dict(m.named_buffers())
    assert "w" not in dict(m.named_parameters())
    assert records(m)["w"].kind == "buffer"


def test_deleting_attribute_removes_record() -> None:
    m = Twin()
    del m.w
    assert "w" not in records(m)
    assert not hasattr(m, "w")
    m.w = nn.Parameter(torch.zeros(2))  # the name is free again: a plain parameter
    assert audit(m).unauthored == ["w"]
    with pytest.raises(AttributeError):
        del m.nothing
    assert "b" in records(m)


def test_assign_raw_tensor_over_authored_name_raises() -> None:
    m = Twin()
    with pytest.raises(AuthoringError, match="author"):
        m.w = nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(AuthoringError):
        m.b = torch.zeros(2)
    with pytest.raises(AuthoringError):
        m.w = None  # type: ignore[assignment]
    with pytest.raises(AuthoringError):
        m.register_parameter("w", nn.Parameter(torch.zeros(2, 2)))
    with pytest.raises(AuthoringError):
        m.register_buffer("b", torch.zeros(2))
    assert records(m)["w"].value_digest == digest(m.w)  # the record was never dropped
    # author() is the sanctioned path to re-write an authored name
    author(m, "w", weight(full(2.0), why="doubled", author="alice", shape=(2, 2)))
    assert records(m)["w"].recipe.why == "doubled"


def test_decl_before_init_raises() -> None:
    class Bad(arah.Module):
        def __init__(self) -> None:
            self.w = weight(eye(2), why="x")

    with pytest.raises(AuthoringError, match="super"):
        Bad()


def test_module_to_keeps_records() -> None:
    m = Twin()
    rec = records(m)["w"]
    m.to(torch.float32)
    assert records(m)["w"] is rec


def test_unchecked_state_detection() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(2), why="identity", author="alice")
            self.register_buffer("cache", torch.zeros(2), persistent=False)
            self.mask = torch.ones(2)  # plain tensor attribute: unregistered
            self.note = "not a tensor"
            self.sub = nn.Module()
            self.sub.table = torch.arange(3)

    rep = audit(M())
    assert rep.unchecked_state == ["cache", "mask", "sub.table"]
    assert rep.unauthored == []
    assert not rep.ok  # state that affects forward without a record must not pass
    assert "arah audit: NOT OK" in rep.summary()


def test_audit_fields() -> None:
    def theta() -> float:
        return 0.5

    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            r = Recipe.of(full(0.25), why="base", author="alice", dtype=torch.float32, shape=(4,))
            r = r.with_overlay(
                Overlay(Region.parse((slice(0, 2),), (4,)), full(1.5), "first", "alice")
            )
            r = r.with_overlay(
                Overlay(Region.parse((slice(0, 3),), (4,)), full(-2.0), "second", "bob")
            )
            self.a = weight(r, why="base", author="alice")
            self.rot = weight(
                givens(2, 0, 1, 0.5),
                why="rotate",
                author="alice",
                basis=Basis.derived,
                derivation="angle from claim c1",
            )
            self.anon = weight(eye(2), why="sketch")
            self.pi = buffer(
                full(3.0),
                why="pi-ish",
                author="alice",
                shape=(1,),
                basis=Basis.published_constant,
                citation="Archimedes, Measurement of a Circle",
            )
            self.bad = weight(full(float("inf")), why="sentinel", author="alice", shape=(1,))

    rep = audit(M())
    assert rep.ok
    assert rep.unauthored == []
    assert rep.unspecified_author == ["anon"]
    assert rep.free_constants == {
        "a": (0.25, 1.5, -2.0),
        "rot": (0.5,),
        "pi": (3.0,),
        "bad": (float("inf"),),
    }
    assert rep.not_portable == []  # givens is correctly rounded in pure Python: portable
    assert rep.non_finite == ["bad"]
    assert rep.basis_counts == {"published_constant": 1, "derived": 1, "author_choice": 3}
    assert rep.author_choice == ["a", "anon", "bad"]
    assert rep.dead_overlays == {"a": [0]}
    assert set(rep.origins.values()) == {"authored"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.unauthored = []  # type: ignore[misc]


def test_unspecified_author_in_overlay() -> None:
    r = Recipe.of(zeros(), why="base", author="alice", dtype=torch.float32, shape=(2,))
    r = r.with_overlay(Overlay(Region.parse((0,), (2,)), full(1.0), "poke", "unspecified"))
    lin = nn.Module()
    lin.register_buffer("b", torch.zeros(2))
    author(lin, "b", buffer(r, why="base", author="alice"))
    assert audit(lin).unspecified_author == ["b"]


def test_user_code_not_portable() -> None:
    from recipe._funcs import ramp  # registered @weight_function

    lin = nn.Module()
    lin.w = nn.Parameter(torch.zeros(3))
    author(lin, "w", weight(from_function(ramp, shape=(3,)), why="ramp", author="alice"))
    assert audit(lin).not_portable == ["w"]


AUDIT_SUMMARY = """\
arah audit: NOT OK
tensors: 6 recorded, 2 unauthored
unauthored: raw, lin.bias
unchecked_state: mask
unspecified_author: anon
basis: published_constant=1 derived=0 author_choice=5
overlay_basis: published_constant=0 derived=0 author_choice=0
claims: speculative=0 heuristic=0 checked=0 formal=0 withdrawn=0
author_choice: anon, lit, imp, z, lin.weight
origins: authored=5 computed=0 imported=1
computed: -
imported: imp
not_portable: -
non_finite: -
free_constants: lit(10)=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, ...(+2)]; pi(1)=[3.0]
dead_overlays: -
dead_overlays_unknown: -"""


def test_audit_summary_is_stable() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anon = weight(eye(2), why="sketch")
            self.lit = weight(
                literal([float(i) for i in range(1, 11)]), why="table", author="alice"
            )
            self.imp = weight(imported(torch.ones(2), "hub:x"), why="pinned", author="alice")
            self.pi = buffer(
                full(3.0),
                why="pi-ish",
                author="alice",
                shape=(1,),
                basis=Basis.published_constant,
                citation="Archimedes",
            )
            self.raw = nn.Parameter(torch.ones(1))
            self.mask = torch.ones(1)
            self.lin = nn.Linear(2, 2)
            author(self, "lin.weight", weight(eye(2), why="identity", author="alice"))
            self.z = weight(zeros(), why="zero", author="alice", shape=(2,))

    rep = audit(M())
    s = rep.summary()
    assert s == AUDIT_SUMMARY
    assert audit(M()).summary() == s  # deterministic across builds


def test_audit_summary_ok_and_long_lists() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            for i in range(30):
                setattr(self, f"w{i:02d}", nn.Parameter(torch.zeros(1)))

    s = audit(M()).summary()
    assert s.splitlines()[0] == "arah audit: NOT OK"
    line = next(x for x in s.splitlines() if x.startswith("unauthored:"))
    assert line.endswith("...(+20)")
    assert "w09" in line
    assert "w10" not in line
    assert audit(Router()).summary().splitlines()[0] == "arah audit: ok"


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(shaped_constructions(max_depth=2))
def test_any_construction_binds_and_round_trips(pair: tuple[object, tuple[int, ...]]) -> None:
    c, shape = pair
    try:
        r = Recipe.of(c, why="drawn", author="hypothesis", dtype=torch.float64, shape=shape)  # type: ignore[arg-type]
    except RecipeError:
        return  # the drawn tree may be refused by Recipe (for example complex); not our concern
    m = arah.Module()
    m.w = buffer(r, why="drawn", author="hypothesis")
    rec = records(m)["w"]
    assert rec.value_digest == digest(r.materialize()) == digest(m.w)
    from arah.drift import drift

    assert drift(m) == []
    assert list(m.state_dict()) == ["w"]
    c2 = copy.deepcopy(m)
    assert drift(c2) == []
    assert records(c2)["w"].recipe == r


def test_author_through_tied_alias_keeps_one_record() -> None:
    class LM(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(3, 3)
            self.head = nn.Linear(3, 3, bias=False)
            self.head.weight = self.emb.weight

    m = LM()
    author(m, "emb.weight", weight(eye(3), why="identity", author="alice"))
    author(m, "head.weight", weight(full(2.0), why="doubled", author="alice", shape=(3, 3)))
    assert "weight" not in m.emb._arah_records  # the stale alias record was dropped
    recs = records(m)
    assert list(recs) == ["emb.weight"]
    assert recs["emb.weight"].recipe.why == "doubled"
    assert torch.equal(m.emb.weight, torch.full((3, 3), 2.0))
    from arah.drift import drift

    assert drift(m) == []
    # and back again through the first name
    author(m, "emb.weight", weight(eye(3), why="identity again", author="alice"))
    assert "weight" not in m.head._arah_records
    assert records(m)["emb.weight"].recipe.why == "identity again"
    assert drift(m) == []


def test_install_record_drops_alias_records_under_owner() -> None:
    m = arah.Module()
    m.a = weight(eye(2), why="identity", author="alice")
    m.b = m.a
    r = Recipe.of(full(0.5), why="half", author="alice", dtype=torch.float32, shape=(2, 2))
    install_record(m, "b", r, (), "parameter", root=m)
    assert list(m._arah_records) == ["b"]
    assert records(m)["a"].recipe == r


def test_audit_summary_bounded_for_large_models() -> None:
    m = arah.Module()
    for i in range(1000):
        r = Recipe.of(full(float(i)), why="base", author="alice", dtype=torch.float32, shape=(2,))
        for j in range(12):  # each later overlay fully shadows the earlier ones
            r = r.with_overlay(
                Overlay(Region.parse((slice(None),), (2,)), full(float(j)), "poke", "alice")
            )
        setattr(m, f"w{i:04d}", weight(r, why="base", author="alice"))
    rep = audit(m)
    assert len(rep.dead_overlays) == 1000
    assert rep.dead_overlays["w0000"] == list(range(11))
    s = rep.summary()
    lines = s.splitlines()
    assert len(lines) == 17
    assert len(s) < 2500
    fc = next(x for x in lines if x.startswith("free_constants:"))
    assert fc.endswith("...(+990)")
    assert fc.count("w0") == 10
    assert "w0000(13)=[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, ...(+5)]" in fc
    do = next(x for x in lines if x.startswith("dead_overlays:"))
    assert do.startswith("dead_overlays: w0000[0, 1, 2, 3, 4, 5, 6, 7, ...(+3)]; w0001[")
    assert do.endswith("...(+990)")


def test_dead_overlays_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import arah.recipe.recipe as recipe_mod

    r = Recipe.of(zeros(), why="base", author="alice", dtype=torch.float32, shape=(8,))
    r = r.with_overlay(Overlay(Region.parse((slice(0, 5),), (8,)), full(1.0), "a", "alice"))
    r = r.with_overlay(Overlay(Region.parse((slice(3, 8),), (8,)), full(2.0), "b", "alice"))
    m = arah.Module()
    m.w = weight(r, why="base", author="alice")
    m.v = weight(eye(2), why="identity", author="alice")
    monkeypatch.setattr(recipe_mod, "SHADOW_MAX_CELLS", 1)
    with pytest.raises(RecipeError):
        r.shadowed_fully()
    rep = audit(m)
    assert rep.dead_overlays_unknown == ["w"]
    assert rep.dead_overlays == {}
    assert rep.ok
    assert "dead_overlays_unknown: w" in rep.summary().splitlines()


def test_unchecked_state_walks_containers_one_level() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lst = [torch.ones(1), 3, [torch.ones(1)]]  # the nested list is not walked
            self.tup = (torch.ones(1),)
            self.dct = {"k": torch.ones(1), "n": 1}

    assert audit(M()).unchecked_state == ["lst[0]", "tup[0]", "dct['k']"]


def test_load_state_dict_assign_refused_on_authored_names() -> None:
    m = Twin()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    with pytest.raises(RuntimeError, match="authored by a recipe"):
        m.load_state_dict(sd, assign=True)
    assert records(m)["w"].value_digest == digest(m.w)
    m.load_state_dict(sd)  # the in-place default is allowed; drift checks the values
    from arah.drift import drift

    assert drift(m) == []


def test_non_finite_skips_meta_and_checks_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    import arah.tensor_id as tid

    meta = nn.Linear(2, 2, device="meta")
    assert audit(meta).non_finite == []
    monkeypatch.setattr(tid, "CHUNK_BYTES", 8)
    m = nn.Module()
    t = torch.zeros(4, 5)
    t[3, 4] = float("nan")
    m.register_buffer("late", t.t())  # non-contiguous, the NaN in the last chunk
    m.register_buffer("clean", torch.zeros(7))
    assert audit(m).non_finite == ["late"]


def test_compiled_module_names_are_unwrapped() -> None:
    m = Router()
    c = torch.compile(m)
    assert list(records(c)) == ["proj"]
    assert audit(c).ok
    from arah.drift import drift

    assert drift(c) == []
    author(c, "proj", weight(zeros(), why="off", author="alice", shape=(8, 5)))
    assert records(m)["proj"].recipe.why == "off"


def test_install_record_requires_root_containing_owner() -> None:
    lin = nn.Linear(2, 2)
    r = Recipe.of(eye(2), why="identity", author="alice", dtype=torch.float32)
    with pytest.raises(TypeError):
        install_record(lin, "weight", r, (), "parameter")  # type: ignore[call-arg]
    with pytest.raises(AuthoringError, match="root"):
        install_record(lin, "weight", r, (), "parameter", root=nn.Linear(2, 2))
    assert records(lin) == {}


def test_batch_authoring_is_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    """One batch walks the model once and materializes each entry once, whatever its size
    (operation counts, not wall-clock time)."""
    from arah import module as module_mod

    walks = [0]
    real_index = module_mod._slot_index

    def counting_index(root: nn.Module) -> module_mod._SlotIndex:
        walks[0] += 1
        return real_index(root)

    monkeypatch.setattr(module_mod, "_slot_index", counting_index)
    for n in (500, 5_000):
        m = nn.Module()
        for i in range(n):
            m.register_parameter(f"p{i}", nn.Parameter(torch.zeros(1)))
        decl = weight(zeros(), why="off", author="alice", shape=(1,))
        calls = [0]
        real = Recipe.materialize

        def counting(
            self: Recipe, *, budget: object = None, _real: Any = real, _calls: list[int] = calls
        ) -> torch.Tensor:
            _calls[0] += 1
            return _real(self, budget=budget)  # type: ignore[no-any-return]

        monkeypatch.setattr(Recipe, "materialize", counting)
        walks[0] = 0
        author(m, {f"p{i}": decl for i in range(n)})
        monkeypatch.setattr(Recipe, "materialize", real)
        assert walks[0] == 1
        assert calls[0] == n
        assert len(records(m)) == n


def test_tie_correctness_after_structural_changes() -> None:
    class LM(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(3, 3)
            self.head = nn.Linear(3, 3, bias=False)
            self.head.weight = self.emb.weight

    m = LM()
    author(m, "head.weight", weight(eye(3), why="one", author="alice"))  # builds the index
    # a new tie added after the index was built (registration hooks invalidate it)
    m.extra = nn.Linear(3, 3, bias=False)
    m.extra.weight = m.emb.weight
    author(m, "extra.weight", weight(full(2.0), why="two", author="alice", shape=(3, 3)))
    assert "weight" not in m.head._arah_records
    assert list(records(m)) == ["emb.weight"]
    assert aliases(m) == {"emb.weight": ("head.weight", "extra.weight")}
    # a removed submodule (no hook fires) keeps its own record: it is no longer under m
    head = m.head
    author(m, "head.weight", weight(full(3.0), why="three", author="alice", shape=(3, 3)))
    del m.head
    author(m, "emb.weight", weight(full(4.0), why="four", author="alice", shape=(3, 3)))
    assert head._arah_records["weight"].recipe.why == "three"
    assert "weight" not in m.extra._arah_records
    assert records(m)["emb.weight"].recipe.why == "four"
    # a moved submodule is found at its new path
    m.moved = nn.Module()
    m.moved.inner = head
    author(m, "extra.weight", weight(eye(3), why="five", author="alice"))
    assert "weight" not in head._arah_records
    assert "weight" not in m.emb._arah_records
    # a buffer replaced without a hook (module.to) is re-indexed
    m.register_buffer("buf", torch.zeros(2))
    author(m, "buf", buffer(zeros(), why="zero", author="alice", shape=(2,)))
    m.to(torch.float64)
    author(m, "buf", buffer(full(1.0), why="one", author="alice", shape=(2,)))
    assert records(m)["buf"].recipe.spec.dtype == torch.float64
    from arah.drift import drift

    assert drift(m) == ["emb.weight"]  # .to(float64) changed its dtype; buf was re-authored


def _two_linears() -> nn.Module:
    m = nn.Module()
    m.emb = nn.Linear(3, 3, bias=False)
    m.head = nn.Linear(3, 3, bias=False)
    return m


def _w(v: float, why: str) -> WeightDecl:
    return weight(full(v), why=why, author="alice", shape=(3, 3))


@pytest.mark.parametrize("value", [1.0, 2.0])
def test_hookless_tie_then_author_through_old_slot(value: float) -> None:
    # Probe A: a tie written straight into _parameters (no torch hook fires), then the
    # tensor is re-authored through the slot that already had a record.
    m = _two_linears()
    author(m, "head.weight", _w(1.0, "h-old"))
    author(m, "emb.weight", _w(1.0, "e-stale"))
    m.emb._parameters["weight"] = m.head.weight
    author(m, "head.weight", _w(value, "h-new"))
    on_modules = [
        (k, r.recipe.why)
        for mod in m.modules()
        for k, r in mod.__dict__.get("_arah_records", {}).items()
    ]
    assert on_modules == [("weight", "h-new")]
    assert {k: r.recipe.why for k, r in records(m).items()} == {"emb.weight": "h-new"}
    from arah.drift import drift

    assert drift(m) == []


def test_batch_author_is_atomic() -> None:
    m = _two_linears()
    m.register_buffer("idx", torch.zeros(2, dtype=torch.int64))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    bad_entries: list[dict[str, WeightDecl | BufferDecl]] = [
        {"emb.weight": _w(1.0, "ok"), "head.weight": weight(eye(2), why="wrong shape")},
        {"emb.weight": _w(1.0, "ok"), "nope.weight": _w(1.0, "missing")},
        {"emb.weight": _w(1.0, "ok"), "head.weight": buffer(eye(3), why="kind")},
        # validation passes but the value cannot be stored: refused at materialization
        {"emb.weight": _w(1.0, "ok"), "idx": buffer(full(0.5), why="half", shape=(2,))},
        {"emb.weight": _w(1.0, "ok"), "head.weight": "not a decl"},  # type: ignore[dict-item]
    ]
    for entries in bad_entries:
        with pytest.raises(ArahError):
            author(m, entries)
        assert records(m) == {}
        after = m.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)


def test_batch_author_refuses_two_entries_on_one_tensor() -> None:
    m = _two_linears()
    m.head.weight = m.emb.weight
    with pytest.raises(AuthoringError, match="same tensor"):
        author(m, {"emb.weight": _w(1.0, "a"), "head.weight": _w(2.0, "b")})
    assert records(m) == {}


def test_author_argument_forms() -> None:
    m = _two_linears()
    with pytest.raises(AuthoringError, match="third"):
        author(m, {"emb.weight": _w(1.0, "a")}, _w(1.0, "a"))
    with pytest.raises(AuthoringError, match="needs a declaration"):
        author(m, "emb.weight")
    with pytest.raises(AuthoringError, match="mapping"):
        author(m, 3, _w(1.0, "a"))  # type: ignore[arg-type]
    author(m, {})  # an empty batch writes nothing
    assert records(m) == {}


def test_interleaved_build_and_batch_author() -> None:
    m = nn.Module()
    for i in range(50):
        block_ = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        setattr(m, f"b{i}", block_)
        if i:  # tie each block's first weight to the previous block's second
            block_[0].weight = getattr(m, f"b{i - 1}")[1].weight
        author(
            m,
            {
                f"b{i}.0.weight": weight(eye(2), why="identity", author="alice"),
                f"b{i}.0.bias": weight(zeros(), why="none", author="alice", shape=(2,)),
                f"b{i}.1.bias": weight(zeros(), why="none", author="alice", shape=(2,)),
            },
        )
    author(m, {"b49.1.weight": weight(eye(2), why="identity", author="alice")})
    recs = records(m)
    assert len(recs) == 50 * 3 + 1
    assert audit(m).ok
    assert aliases(m)["b0.1.weight"] == ("b1.0.weight",)
    n_records = sum(len(mod.__dict__.get("_arah_records", {})) for mod in m.modules())
    assert n_records == len(recs)  # exactly one record per tensor, ties included
    from arah.drift import drift

    assert drift(m) == []


def test_import_installs_no_torch_hooks() -> None:
    import subprocess
    import sys

    code = (
        "import torch.nn.modules.module as M\n"
        "names = [n for n in dir(M) if n.startswith('_global_') and n.endswith('_hooks')]\n"
        "before = {n: len(getattr(M, n)) for n in names}\n"
        "import arah, arah.module, arah.drift\n"
        "after = {n: len(getattr(M, n)) for n in names}\n"
        "assert names and before == after, (before, after)\n"
        "print('ok', len(names))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("ok")


def test_module_to_with_swap_module_params_on_conversion(tmp_path: Path) -> None:
    """arah.Module.to() succeeds under torch.__future__.set_swap_module_params_on_conversion(True)
    for both untracked and tracked modules, preserving records, drift checks, cast and hooks."""
    from arah.drift import DriftEntry, cast, drift_report
    from arah.edit.tracking import track
    from arah.store.repo import Store

    class Net(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.5, [2, 2]), why="w", author="alice")
            self.b = buffer(full(0.5, [2]), why="b", author="alice")
            self.lin = nn.Linear(2, 2, bias=False)
            author(self, "lin.weight", weight(eye(2), why="lin", author="alice"))

    old_flag = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        # 1. Untracked arah.Module (even with a caller-held WeightRecord reference)
        m = Net()
        held_rec = records(m)["w"]
        m.to(torch.float32)  # same dtype: values intact
        assert m.w.dtype == torch.float32
        assert m.lin.weight.dtype == torch.float32
        assert audit(m).ok
        assert drift_report(m, full=False) == []
        assert records(m)["w"]._baseline is not None
        assert records(m)["w"]._baseline.ref is not None
        assert records(m)["w"]._baseline.ref() is m.w
        assert held_rec == records(m)["w"]

        # Dtype conversion under swap mode succeeds and reports dtype drift cleanly
        m.to(torch.float64)
        assert m.w.dtype == torch.float64
        assert m.b.dtype == torch.float64
        assert m.lin.weight.dtype == torch.float64
        assert set(records(m)) == {"w", "b", "lin.weight"}
        assert audit(m).ok
        expected_drift = [
            DriftEntry("w", "dtype"),
            DriftEntry("b", "dtype"),
            DriftEntry("lin.weight", "dtype"),
        ]
        assert drift_report(m, full=False) == expected_drift
        assert drift_report(m, full=True) == expected_drift
        cast(m, torch.float64)
        assert drift_report(m, full=False) == []

        # 2. Tracked arah.Module under swap mode preserves records and gradient hooks
        proj = tmp_path / "proj"
        proj.mkdir()
        with Store.init(proj) as s:
            tm = Net()
            t = track(tm, s)
            assert t.hooked == 2
            tm.to(torch.float64)
            assert tm.w.dtype == torch.float64
            assert tm.lin.weight.dtype == torch.float64
            assert set(records(tm)) == {"w", "b", "lin.weight"}
            assert t.hooked == 2
            x = torch.ones(1, 2, dtype=torch.float64)
            (tm.lin(x @ tm.w + tm.b)).sum().backward()
            assert t.hook_events == 2
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old_flag)


def test_swap_mode_preserves_user_and_arah_hooks(tmp_path: Path) -> None:
    """Under swap mode, converting a module whose parameters carry user-registered hooks
    preserves both user hooks (with working RemovableHandle.remove()) and arah's gradient
    tracking hooks for both autograd.grad() and backward()."""
    from arah.edit.tracking import gradient_info, track
    from arah.store.repo import Store

    class Single(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.5, [2, 2]), why="w", author="alice")

    old_flag = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        # 1. Tracked arah.Module with both user register_hook & register_post_accumulate_grad_hook
        proj = tmp_path / "proj"
        proj.mkdir()
        with Store.init(proj) as s:
            m = Single()
            t = track(m, s)

            user_bw_calls: list[torch.Tensor] = []
            user_pa_calls: list[torch.Tensor] = []
            user_handle = m.w.register_hook(lambda g: user_bw_calls.append(g.detach().clone()))
            user_pa_handle = m.w.register_post_accumulate_grad_hook(
                lambda p: user_pa_calls.append(p.detach().clone())
            )

            m.to(torch.float64)
            assert m.w.dtype == torch.float64
            assert t.hooked == 1

            # autograd.grad fires BOTH user_hook and arah tensor hook
            torch.autograd.grad((m.w * 3.0).sum(), (m.w,))
            assert len(user_bw_calls) == 1
            assert t.hook_events > 0
            assert gradient_info(t, m, declared_note=None).label == "detected"

            # backward() fires BOTH user_pa_hook and arah accumulate hook
            bw_before = len(user_bw_calls)
            events_before = t.hook_events
            (m.w * 2.0).sum().backward()
            assert len(user_bw_calls) == bw_before + 1
            assert len(user_pa_calls) == 1
            assert t.hook_events > events_before
            assert t.accumulate_events > 0

            # Removing user handles stops user hooks while arah hooks STILL fire
            user_handle.remove()
            user_pa_handle.remove()
            user_bw_calls.clear()
            user_pa_calls.clear()
            events_after_rm = t.hook_events
            acc_after_rm = t.accumulate_events

            torch.autograd.grad((m.w * 4.0).sum(), (m.w,))
            assert user_bw_calls == []
            assert t.hook_events == events_after_rm + 1

            (m.w * 5.0).sum().backward()
            assert user_bw_calls == []
            assert user_pa_calls == []
            assert t.hook_events == events_after_rm + 2
            assert t.accumulate_events == acc_after_rm + 1

            # Converting again with a user hook registered BEFORE track() also works
            proj2 = tmp_path / "proj2"
            proj2.mkdir()
            with Store.init(proj2) as s2:
                m2 = Single()
                pre_bw: list[int] = []
                pre_h = m2.w.register_hook(lambda _g: pre_bw.append(1))
                t2 = track(m2, s2)
                m2.to(torch.float64)
                m2.to(torch.float32)
                torch.autograd.grad((m2.w * 2.0).sum(), (m2.w,))
                assert pre_bw == [1]
                assert t2.hook_events == 1
                pre_h.remove()
                torch.autograd.grad((m2.w * 2.0).sum(), (m2.w,))
                assert pre_bw == [1]
                assert t2.hook_events == 2

        # 2. Untracked arah.Module with user hooks also preserves hooks across swap
        u = Single()
        u_bw: list[int] = []
        u_pa: list[int] = []
        uh1 = u.w.register_hook(lambda _g: u_bw.append(1))
        uh2 = u.w.register_post_accumulate_grad_hook(lambda _p: u_pa.append(1))
        u.to(torch.float64)
        (u.w * 2.0).sum().backward()
        assert u_bw == [1]
        assert u_pa == [1]
        uh1.remove()
        uh2.remove()
        (u.w * 2.0).sum().backward()
        assert u_bw == [1]
        assert u_pa == [1]
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old_flag)


def test_swap_mode_after_edit_commits_with_tx_alive(tmp_path: Path) -> None:
    """arah.Module.to() under swap mode succeeds after root, follow-up (full & fast), and
    aborted transactions even while the Transaction objects remain live in local scope."""
    from arah.edit.tracking import track
    from arah.store.repo import Store

    class Single(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.0, [2, 2]), why="w", author="a")

    old_flag = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        proj = tmp_path / "proj"
        proj.mkdir()
        with Store.init(proj) as s:
            m = Single()
            t = track(m, s)

            # Root commit: keep tx alive in local scope, then convert under swap mode
            with m.edit("init", author="a") as tx:
                pass
            assert tx.state == "committed"
            m.to(torch.float64)
            assert m.w.dtype == torch.float64
            assert t.hooked == 1

            # Convert back to float32, make a second commit, keep tx & tx2 alive, then convert
            m.to(torch.float32)
            with m.edit("step 2", author="a") as tx2:
                tx2.overlay("w", (0, 0), full(2.0), why="bump")
            assert tx2.state == "committed"
            m.to(torch.float64)
            assert m.w.dtype == torch.float64
            m.to(torch.float32)
            assert m.w.dtype == torch.float32
            assert t.hooked == 1

            # Fast-path commit right after full commit: keep tx..tx4 alive, then convert
            with m.edit("step 3", author="a") as tx3:
                tx3.overlay("w", (1, 1), full(3.0), why="bump 2")
            with m.edit("step 4 fast", author="a", drift_check="fast") as tx4:
                tx4.overlay("w", (0, 1), full(4.0), why="bump 3")
            m.to(torch.float64)
            assert m.w.dtype == torch.float64
            m.to(torch.float32)
            assert m.w.dtype == torch.float32

            # Aborted transaction kept alive in local scope also releases transient refs
            with pytest.raises(RuntimeError, match="abort"), m.edit("aborted", author="a") as tx5:
                raise RuntimeError("abort")
            assert tx5.state == "failed"
            m.to(torch.float64)
            assert m.w.dtype == torch.float64

            # Post-exit public Transaction properties still work on kept transactions
            assert tx.commit_id
            assert tx2.commit_id
            assert tx3.commit_id
            assert tx4.commit_id
            assert "w" in tx2.changes
            assert isinstance(tx2.change_parts, tuple)
            assert tx2.notes == ()
            assert len(tx2.staged) == 1
            assert tx2.extensions == {}
            assert "step 2" in tx2.preview()

            # Hooks still fire after all conversions
            torch.autograd.grad((m.w * 2.0).sum(), (m.w,))
            assert t.hook_events > 0
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old_flag)


def test_swap_mode_submodule_conversion_under_tracked_parent(tmp_path: Path) -> None:
    """Converting a child arah.Module (m.child.to(...)) and converting a nested parent
    arah.Module (m.to(...)) both succeed under swap mode when the parent is tracked,
    preserving both arah and user hooks."""
    from arah.edit.tracking import gradient_info, track
    from arah.store.repo import Store

    class Child(arah.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.w = weight(full(val, [2, 2]), why="child w", author="a")

    class Parent(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(1.0, [2, 2]), why="parent w", author="a")
            self.child = Child(2.0)
            self.child2 = Child(3.0)

    old_flag = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        proj = tmp_path / "proj"
        proj.mkdir()
        with Store.init(proj) as s:
            m = Parent()
            t = track(m, s)
            with m.edit("init", author="a") as tx:
                pass
            assert tx.commit_id

            child_user_calls: list[int] = []
            parent_user_calls: list[int] = []
            hc = m.child.w.register_hook(lambda _g: child_user_calls.append(1))
            hp = m.w.register_hook(lambda _g: parent_user_calls.append(1))

            # Submodule conversion under tracked parent
            m.child.to(torch.float64)
            assert m.child.w.dtype == torch.float64
            assert m.w.dtype == torch.float32
            assert m.child2.w.dtype == torch.float32
            assert t.hooked == 3

            torch.autograd.grad((m.child.w * 2.0).sum(), (m.child.w,))
            assert child_user_calls == [1]
            assert t.hook_events == 1
            assert gradient_info(t, m, declared_note=None).label == "detected"

            torch.autograd.grad((m.w * 2.0).sum(), (m.w,))
            assert parent_user_calls == [1]
            assert t.hook_events == 2

            # Full nested parent conversion (exercises re-entrancy guard on nested arah.Modules)
            m.to(torch.float64)
            assert m.w.dtype == torch.float64
            assert m.child.w.dtype == torch.float64
            assert m.child2.w.dtype == torch.float64
            assert t.hooked == 3

            torch.autograd.grad((m.child.w * 2.0).sum(), (m.child.w,))
            torch.autograd.grad((m.w * 2.0).sum(), (m.w,))
            torch.autograd.grad((m.child2.w * 2.0).sum(), (m.child2.w,))
            assert child_user_calls == [1, 1]
            assert parent_user_calls == [1, 1]
            assert t.hook_events == 5

            hc.remove()
            hp.remove()
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old_flag)

    # Untracked swap-mode conversion does not eagerly import arah.edit.tracking
    import subprocess
    import sys

    code = (
        "import sys, torch, arah\n"
        "from arah.module import weight\n"
        "from arah.recipe import full\n"
        "torch.__future__.set_swap_module_params_on_conversion(True)\n"
        "class M(arah.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.w = weight(full(1.0, [2, 2]), why='w', author='a')\n"
        "m = M()\n"
        "m.to(torch.float64)\n"
        "assert 'arah.edit.tracking' not in sys.modules\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr


def test_swap_mode_cross_model_frozen_tied_param(tmp_path: Path) -> None:
    """Converting an untracked arah.Module that shares a frozen (requires_grad=False)
    parameter with a separately tracked model succeeds under swap_module_params_on_conversion."""
    from arah.edit.tracking import track
    from arah.store.repo import Store

    class Holder(arah.Module):
        def __init__(self, shared: nn.Parameter | None = None) -> None:
            super().__init__()
            if shared is None:
                self.w = weight(full(2.0, [2, 2]), why="frozen shared w", author="a")
                self.w.requires_grad_(False)
            else:
                self.w = shared

    old_flag = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        proj = tmp_path / "proj_frozen_tie"
        proj.mkdir()
        with Store.init(proj) as s:
            model_a = Holder()
            t = track(model_a, s)
            assert t.hooked == 0  # frozen param is not hooked, only weakly held in _seen
            model_b = Holder(shared=model_a.w)
            assert model_b.w is model_a.w

            model_b.to(torch.float64)
            assert model_b.w.dtype == torch.float64
            assert model_a.w is model_b.w
            assert model_a.w.dtype == torch.float64
            assert t.hooked == 0
    finally:
        torch.__future__.set_swap_module_params_on_conversion(old_flag)
