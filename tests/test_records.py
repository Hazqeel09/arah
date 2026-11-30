"""WeightRecord as provenance (JSON, equality), weight(recipe), drift_report, error fields."""

from __future__ import annotations

import copy
import pickle

import pytest
import torch
from torch import nn

import arah
from arah import Basis, DriftEntry, WeightRecord, audit, drift, drift_report, records, weight
from arah.claims import exact, speculative
from arah.errors import ArahError, AuthoringError, CheckpointError, DriftError
from arah.module import check_record_json
from arah.recipe import Recipe, eye, from_function, full, imported, zeros
from recipe import _funcs


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a", claims=[exact("is I")])
        self.b = arah.buffer(
            full(2.0),
            why="two",
            author="a",
            shape=(2,),
            basis=Basis.published_constant,
            citation="a table",
        )


# --------------------------------------------------------------------------- records


def test_record_equality_ignores_the_drift_baseline() -> None:
    """The review probe: records of a deep copy compared unequal (data_ptr was a field)."""
    m = Net()
    mm = copy.deepcopy(m)
    r1, r2 = records(m)["w"], records(mm)["w"]
    assert r1 == r2
    assert r1._baseline is not None
    assert r2._baseline is not None
    assert mm.w.data_ptr() != m.w.data_ptr()
    assert r2._baseline.ref is None  # a copy is never trusted on the fast path
    assert "_baseline" not in repr(r1)
    assert "data_ptr" not in repr(r1)
    p = pickle.loads(pickle.dumps(r1))
    assert p == r1
    assert p._baseline is not None
    assert p._baseline.ref is None


def test_record_json_round_trip() -> None:
    m = Net()
    for rec in records(m).values():
        d = rec.to_json()
        assert set(d) == {
            "recipe",
            "claims",
            "kind",
            "basis",
            "citation",
            "derivation",
            "origin",
            "value_digest",
        }
        back = WeightRecord.from_json(d)
        assert back == rec
        assert back._baseline is None
    imp = weight(imported(torch.ones(2), "donor"), why="copied")
    m.i = imp
    d = records(m)["i"].to_json()
    with pytest.raises(AuthoringError, match="recipe"):
        WeightRecord.from_json(d)  # an imported blob needs resolve_import
    back = WeightRecord.from_json(d, resolve_import=lambda dg: torch.ones(2))
    assert back.origin == "imported"


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (lambda d: d.update(extra=1), "<record>"),
        (lambda d: d.pop("kind"), "<record>"),
        (lambda d: d.update(kind="weight"), "kind"),
        (lambda d: d.update(origin="trained"), "origin"),
        (lambda d: d.update(origin="imported"), "origin"),  # disagrees with the recipe
        (lambda d: d.update(value_digest="0" * 63), "value_digest"),
        (lambda d: d.update(basis="fitted"), "basis"),
        (lambda d: d.update(citation="x"), "basis"),
        (lambda d: d.update(claims=[{"statement": "s"}]), "claims[0]"),
        (lambda d: d.update(claims="x"), "claims"),
        (lambda d: d.update(recipe=[]), "recipe"),
        (lambda d: d.update(citation=True), "citation"),
    ],
)
def test_record_from_json_is_strict(change: object, path: str) -> None:
    d = records(Net())["w"].to_json()
    change(d)  # type: ignore[operator]
    with pytest.raises(AuthoringError) as info:
        WeightRecord.from_json(d)
    assert info.value.path == path
    assert info.value.code == "record.invalid"


def test_check_record_json_does_not_parse_the_recipe() -> None:
    d = records(Net())["w"].to_json()
    d["recipe"] = {"not": "parsed here"}
    assert check_record_json(d) is d


def test_record_origin_must_match_the_recipe() -> None:
    rec = records(Net())["w"]
    with pytest.raises(AuthoringError, match="origin"):
        WeightRecord(
            rec.recipe, (), "parameter", Basis.author_choice, None, None, "computed", "0" * 64
        )
    computed = Recipe.of(from_function(_funcs.ramp, (3,)), why="r", author="a")
    ok = WeightRecord(computed, (), "buffer", Basis.author_choice, None, None, "computed", "a" * 64)
    assert ok.origin == "computed"


# --------------------------------------------------------------------------- weight(recipe)


def test_weight_takes_why_and_author_from_a_recipe() -> None:
    r = Recipe.of(eye(2), why="identity", author="alice")
    m = arah.Module()
    m.w = weight(r)
    m.v = weight(r, why="identity", author="alice")  # the same values: fine
    assert records(m)["w"].recipe == r
    with pytest.raises(AuthoringError, match="why") as info:
        weight(r, why="other")
    assert info.value.code == "authoring.conflict"
    assert info.value.path == "why"
    with pytest.raises(AuthoringError, match="author") as info:
        weight(r, author="unspecified")
    assert info.value.path == "author"


def test_weight_needs_why_for_a_construction() -> None:
    with pytest.raises(AuthoringError, match="why= is required") as info:
        weight(eye(2))
    assert info.value.code == "authoring.missing_why"
    assert records(_one(weight(eye(2), why="x")))["w"].recipe.author == "unspecified"


def _one(decl: arah.WeightDecl) -> arah.Module:
    m = arah.Module()
    m.w = decl
    return m


# --------------------------------------------------------------------------- drift_report


def test_drift_report_reasons() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = weight(eye(2), why="a")
            self.b = weight(eye(2), why="b")
            self.c = weight(eye(2), why="c")
            self.d = weight(eye(2), why="d")

    m = M()
    assert drift_report(m) == []
    with torch.no_grad():
        m.a.add_(1)
    m.b.data = m.b.data.half()
    del m._parameters["c"]
    rep = drift_report(m)
    assert rep == [DriftEntry("a", "value"), DriftEntry("b", "dtype"), DriftEntry("c", "missing")]
    assert drift(m) == ["a", "b", "c"]
    assert [e.reason for e in drift_report(m, full=False)] == ["value", "dtype", "missing"]


def test_drift_report_fast_path_trusts_untouched_tensors() -> None:
    m = Net()
    assert drift_report(m, full=False) == []
    m.w.data.add_(1)  # .data writes do not bump the version: invisible to the fast path
    assert drift_report(m, full=False) == []
    assert drift_report(m) == [DriftEntry("w", "value")]


# --------------------------------------------------------------------------- errors


def test_error_fields_and_text() -> None:
    e = ArahError("it broke", code="x.y", path="records['w']", hint="do this")
    assert (e.code, e.path, e.hint) == ("x.y", "records['w']", "do this")
    assert str(e) == "it broke; do this"
    assert str(ArahError("it broke; do this", hint="do this")) == "it broke; do this"
    plain = CheckpointError("plain")
    assert (plain.code, plain.path, plain.hint, str(plain)) == (None, None, None, "plain")
    assert str(ArahError(hint="only a hint")) == "only a hint"


def test_main_raise_sites_carry_codes(tmp_path: object) -> None:
    from pathlib import Path

    m = Net()
    m.w.data.add_(1)
    with pytest.raises(DriftError) as info:
        arah.save(m, Path(str(tmp_path)) / "c")
    assert info.value.code == "drift"
    assert info.value.path == "w"
    m2 = Net()
    arah.save(m2, Path(str(tmp_path)) / "d")
    (Path(str(tmp_path)) / "d" / "manifest.json").write_text("{}", "utf-8")
    with pytest.raises(CheckpointError) as cinfo:
        arah.load(Net(), Path(str(tmp_path)) / "d")
    assert cinfo.value.code == "checkpoint.invalid"
    assert cinfo.value.path == "manifest"


# --------------------------------------------------------------------------- audit counts


def test_audit_counts_claims_and_overlay_basis() -> None:
    r = Recipe.of(zeros(), why="base", author="a", shape=(4,))
    r = r.overlay(
        (0,),
        full(1.0),
        why="cited",
        author="b",
        basis=Basis.published_constant,
        citation="paper",
        claims=[speculative("maybe", "exact")],
    )
    r = r.overlay(
        (1,), full(2.0), why="derived", author="b", basis=Basis.derived, derivation="from c1"
    )
    r = r.overlay((2,), full(3.0), why="choice", author="b")
    m = Net()
    m.r = weight(r, claims=[exact("e1"), exact("e2").withdraw("wrong")])
    rep = audit(m)
    assert rep.overlay_basis_counts == {
        "published_constant": 1,
        "derived": 1,
        "author_choice": 1,
    }
    assert rep.claim_status_counts == {
        "speculative": 1,
        "heuristic": 2,
        "checked": 0,
        "formal": 0,
        "withdrawn": 1,
    }
    lines = rep.summary().splitlines()
    assert "overlay_basis: published_constant=1 derived=1 author_choice=1" in lines
    assert "claims: speculative=1 heuristic=2 checked=0 formal=0 withdrawn=1" in lines
    assert rep.free_constants["r"] == (1.0, 2.0, 3.0)  # base zeros(), then each overlay


def test_authoring_errors_carry_codes() -> None:
    lin = nn.Linear(2, 2)
    with pytest.raises(AuthoringError) as info:
        arah.module.install_record(
            lin, "weight", Recipe.of(eye(3), why="w", author="a"), (), "parameter", root=lin
        )
    assert (info.value.code, info.value.path) == ("authoring.mismatch", "weight")
    m = Net()
    with pytest.raises(AuthoringError) as info:
        m.w = nn.Parameter(torch.zeros(3, 3))
    assert (info.value.code, info.value.path) == ("authoring.overwrite", "w")


def test_budget_paths_and_more_codes(tmp_path: object) -> None:
    from pathlib import Path

    from arah.errors import BudgetError
    from arah.recipe import EvalBudget

    m = Net()
    with pytest.raises(BudgetError) as binfo:
        arah.cast(m, torch.float16, budget=EvalBudget(peak_bytes=1))
    assert binfo.value.path == "records['w'].recipe"
    with pytest.raises(AuthoringError) as ainfo:
        weight(Recipe.of(eye(2), why="w", author="a"), dtype=torch.float64)
    assert (ainfo.value.code, ainfo.value.path) == ("authoring.conflict", "dtype")
    with pytest.raises(AuthoringError) as ainfo:
        weight(Recipe.of(eye(2), why="w", author="a"), shape=(3, 3))
    assert (ainfo.value.code, ainfo.value.path) == ("authoring.conflict", "shape")
    root = Path(str(tmp_path))
    arah.save(Net(), root / "c")

    class Other(arah.Module):
        pass

    with pytest.raises(CheckpointError) as cinfo:
        arah.load(Other(), root / "c")
    assert (cinfo.value.code, cinfo.value.path) == ("checkpoint.mismatch", "model_class")
    stale = Net()
    del stale._parameters["w"]
    with pytest.raises(CheckpointError) as cinfo:
        arah.load(stale, root / "c")
    assert cinfo.value.code in ("checkpoint.mismatch", "checkpoint.stale_records")
