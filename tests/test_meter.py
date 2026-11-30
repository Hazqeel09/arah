"""Forward budgets, dataset roles, the exposure ledger and the degrees-of-freedom ledger."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import ArahError, BudgetError, ForwardBudgetError, RoleError
from arah.meter import (
    DatasetRef,
    DoFLedger,
    ExposureLedger,
    ForwardMeter,
    check_roles,
    item_digest,
    items_digest,
    with_budget,
)


class _Counting(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)
        self.ran = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.ran += 1
        return self.lin(x)


@dataclass(frozen=True)
class _Exposure:
    """Structurally what arah.donor.DonorExposure provides."""

    exposed: str = "unknown"
    training_cutoff: str | None = None
    claimed_sources: tuple[str, ...] = ()
    evidence: str | None = None


def _items(*texts: str) -> list[str]:
    return [item_digest(t.encode()) for t in texts]


def _ref(name: str, role: str, ids: list[str]) -> DatasetRef:
    return DatasetRef.of(name, role, ids)  # type: ignore[arg-type]


# --- forward budgets ---------------------------------------------------------------------


def test_forward_budget_raises_before_call() -> None:
    m = _Counting()
    x = torch.zeros(1, 3)
    with with_budget(m, forward=2) as meter:
        assert isinstance(meter, ForwardMeter)
        m(x)
        m(x)
        with pytest.raises(ForwardBudgetError) as ei:
            m(x)
        assert ei.value.code == "budget.forward"
        assert isinstance(ei.value, BudgetError)
        assert "nothing was run" in str(ei.value)
        assert m.ran == 2  # the refused forward never ran
        assert meter.count == 2
        assert meter.refused == 1
        assert [(e.index, e.allowed) for e in meter.events] == [(0, True), (1, True), (2, False)]


def test_zero_forward_budget_refuses_first_call() -> None:
    m = _Counting()
    with with_budget(m, forward=0) as meter, pytest.raises(ForwardBudgetError):
        m(torch.zeros(1, 3))
    assert m.ran == 0
    assert meter.count == 0


def test_submodule_calls_are_not_root_forwards() -> None:
    m = _Counting()
    with with_budget(m, forward=1) as meter:
        m.lin(torch.zeros(1, 3))
        m.lin(torch.zeros(1, 3))
        m(torch.zeros(1, 3))
    assert meter.count == 1


def test_hooks_removed_on_exit_and_on_error() -> None:
    m = _Counting()
    before = dict(m._forward_pre_hooks)
    with with_budget(m, forward=1):
        assert len(m._forward_pre_hooks) == len(before) + 1
        m(torch.zeros(1, 3))
    assert dict(m._forward_pre_hooks) == before
    m(torch.zeros(1, 3))  # no budget after exit

    with pytest.raises(RuntimeError, match="boom"), with_budget(m, forward=5):
        raise RuntimeError("boom")
    assert dict(m._forward_pre_hooks) == before

    with pytest.raises(ForwardBudgetError), with_budget(m, forward=0):
        m(torch.zeros(1, 3))
    assert dict(m._forward_pre_hooks) == before


@pytest.mark.parametrize("bad", [-1, True, 1.0, "2", None])
def test_forward_budget_argument_checked(bad: object) -> None:
    with pytest.raises(BudgetError), with_budget(_Counting(), forward=bad):  # type: ignore[arg-type]
        pass


def test_with_budget_needs_a_module() -> None:
    with pytest.raises(BudgetError), with_budget(object(), forward=1):  # type: ignore[arg-type]
        pass


def test_forward_meter_threads_never_exceed_budget() -> None:
    m = _Counting()
    refused = []
    with with_budget(m, forward=50) as meter:

        def run() -> None:
            for _ in range(20):
                try:
                    m(torch.zeros(1, 3))
                except ForwardBudgetError:
                    refused.append(1)

        threads = [threading.Thread(target=run) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert meter.count == 50
    assert m.ran == 50
    assert len(refused) == 50 == meter.refused


# --- dataset refs and roles --------------------------------------------------------------


def test_dataset_ref_of_and_json_roundtrip() -> None:
    ids = _items("a", "b", "c")
    ref = DatasetRef.of("probe", "selection", ids)
    assert ref.n == 3
    assert ref.items_digest == items_digest(reversed(ids))  # order-free
    assert DatasetRef.from_json(canonical_loads(canonical_dumps(ref.to_json()))) == ref
    with pytest.raises(RoleError):
        DatasetRef.from_json({**ref.to_json(), "extra": 1})
    with pytest.raises(RoleError):
        DatasetRef.from_json({**ref.to_json(), "n": True})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"role": "training"},
        {"name": ""},
        {"n": -1},
        {"n": True},
        {"items_digest": "abc"},
        {"groups_digest": "XYZ"},
    ],
)
def test_dataset_ref_validated(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "name": "p",
        "role": "evaluation",
        "items_digest": items_digest(_items("a")),
        "n": 1,
        "groups_digest": None,
    }
    base.update(kwargs)
    with pytest.raises(RoleError):
        DatasetRef(**base)  # type: ignore[arg-type]


def test_item_ids_must_be_content_digests() -> None:
    with pytest.raises(RoleError, match="content digest"):
        items_digest(["item-1"])
    with pytest.raises(RoleError, match="duplicate"):
        DatasetRef.of("p", "evaluation", _items("a", "a"))


def test_role_overlaps_refused() -> None:
    cal_ids, sel_ids, ev_ids, ho_ids = (
        _items("c1", "c2"),
        _items("s1", "s2"),
        _items("e1", "e2"),
        _items("h1", "h2"),
    )
    cal, sel = _ref("cal", "calibration", cal_ids), _ref("sel", "selection", sel_ids)
    ev, ho = _ref("ev", "evaluation", ev_ids), _ref("ho", "holdout", ho_ids)
    ids = {"cal": frozenset(cal_ids), "sel": frozenset(sel_ids)}
    ids |= {"ev": frozenset(ev_ids), "ho": frozenset(ho_ids)}
    check_roles(cal, sel, ev, ho, item_ids=ids)  # disjoint: fine

    def refused(code: str, *refs: DatasetRef, **extra: list[str]) -> None:
        item_ids = {
            r.name: frozenset(extra[r.name] if r.name in extra else ids[r.name]) for r in refs
        }
        with pytest.raises(RoleError) as ei:
            check_roles(*refs, item_ids=item_ids)
        assert ei.value.code == code, str(ei.value)

    # selection overlapping evaluation
    refused(
        "role.overlap",
        sel,
        _ref("ev", "evaluation", [*ev_ids, sel_ids[0]]),
        ev=[*ev_ids, sel_ids[0]],
    )
    # evaluation overlapping calibration
    refused(
        "role.overlap",
        cal,
        _ref("ev", "evaluation", [*ev_ids, cal_ids[1]]),
        ev=[*ev_ids, cal_ids[1]],
    )
    # holdout used as calibration or as selection
    refused(
        "role.holdout", _ref("ho", "holdout", [*ho_ids, cal_ids[0]]), cal, ho=[*ho_ids, cal_ids[0]]
    )
    refused(
        "role.holdout", _ref("ho", "holdout", [*ho_ids, sel_ids[0]]), sel, ho=[*ho_ids, sel_ids[0]]
    )
    # one dataset registered under two roles
    refused("role.conflict", _ref("x", "holdout", ho_ids), _ref("x", "selection", ho_ids), x=ho_ids)


def test_check_roles_item_ids_must_match_refs() -> None:
    ids = _items("a", "b")
    ref = _ref("p", "evaluation", ids)
    with pytest.raises(RoleError, match="item_ids"):
        check_roles(ref, item_ids={})
    with pytest.raises(RoleError, match="do not match"):
        check_roles(ref, item_ids={"p": frozenset(_items("a", "z"))})


# --- exposure ledger ---------------------------------------------------------------------


def test_ledger_counts_per_decision() -> None:
    ids = _items("a", "b", "c", "d")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    led.query(sel, "pick-format", 4)
    led.query(sel, "pick-format", 4)
    led.query(sel, "tune-scale", 2, kind="tuning", items=ids[:2])
    led.query(sel, "arch", 4, kind="design")
    assert led.counts(sel) == {"arch": 1, "pick-format": 2, "tune-scale": 1}
    exp = led.exposure(sel)
    assert exp.exposed_items == 4
    assert exp.queries == 4
    assert exp.max_item_queries == 4  # items a and b fed every decision
    assert exp.decisions == ("arch", "pick-format", "tune-scale")
    q = led.queries[2]
    assert (q.decision, q.kind, q.panel, q.items) == (
        "tune-scale",
        "tuning",
        "sel",
        frozenset(ids[:2]),
    )


def test_query_must_name_the_items_it_read() -> None:
    ids = _items("a", "b", "c")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    with pytest.raises(RoleError, match="items="):
        led.query(sel, "d", 2)  # a subset, but which?
    with pytest.raises(RoleError, match="n_items"):
        led.query(sel, "d", 1, items=ids[:2])
    with pytest.raises(RoleError, match="not in panel"):
        led.query(sel, "d", 1, items=_items("zz"))
    with pytest.raises(RoleError, match="kind"):
        led.query(sel, "d", 3, kind="report")  # type: ignore[arg-type]
    with pytest.raises(RoleError, match="register"):
        led.query(_ref("other", "selection", ids[:1]), "d", 1)
    with pytest.raises(RoleError, match="decision"):
        led.query(sel, "", 3)
    assert led.queries == ()


def test_register_checks_items_and_names() -> None:
    ids = _items("a", "b")
    led = ExposureLedger()
    with pytest.raises(RoleError, match="do not match"):
        led.register(_ref("p", "evaluation", ids), _items("a", "c"))
    led.register(_ref("p", "evaluation", ids), ids)
    led.register(_ref("p", "evaluation", ids), ids)  # idempotent
    with pytest.raises(RoleError) as ei:
        led.register(_ref("p", "evaluation", _items("a")), _items("a"))
    assert ei.value.code == "role.conflict"


def test_unknown_exposure_never_held_out() -> None:
    ids = _items("e1", "e2", "e3")
    ev = _ref("ev", "evaluation", ids)
    led = ExposureLedger()
    led.register(ev, ids)
    late = "2026-06-01"
    assert led.label(ev) == "fresh-to-author"  # no donor information: unknown
    assert led.label(ev, _Exposure(), earliest_item_date=late) == "fresh-to-author"
    assert (
        led.label(
            ev, _Exposure("claimed-overlap", "2025-01-01", evidence="card"), earliest_item_date=late
        )
        == "fresh-to-author"
    )
    # claimed-none without evidence, without a cutoff, without dates, or with old items
    assert led.label(ev, _Exposure("claimed-none", "2025-01-01"), earliest_item_date=late) == (
        "fresh-to-author"
    )
    assert (
        led.label(ev, _Exposure("claimed-none", None, evidence="card"), earliest_item_date=late)
        == "fresh-to-author"
    )
    none = _Exposure("claimed-none", "2025-01-01", evidence="model card section 4")
    assert led.label(ev, none) == "fresh-to-author"
    assert led.label(ev, none, earliest_item_date="2024-12-31") == "fresh-to-author"
    assert led.label(ev, none, earliest_item_date="2025-01-01") == "fresh-to-author"
    assert led.label(ev, none, earliest_item_date="2025-01-02") == "held-out"
    with pytest.raises(RoleError, match="date"):
        led.label(ev, none, earliest_item_date="June 2026")
    with pytest.raises(RoleError, match="exposed"):
        led.label(ev, _Exposure("maybe"))


def test_case_study_rebundled_tuning_items_refused() -> None:
    """A 5-item tuning panel queried 39 times; 4 of its items reappear inside a
    'generalization' panel. The new panel inherits their exposure and cannot be labelled."""
    tune_ids = _items("t1", "t2", "t3", "t4", "t5")
    tune = _ref("tuning-panel", "selection", tune_ids)
    led = ExposureLedger()
    led.register(tune, tune_ids)
    for i in range(39):
        led.query(tune, f"tune-constant-{i % 3}", 5, kind="tuning")

    gen_ids = [*tune_ids[:4], *_items("g1", "g2", "g3", "g4", "g5", "g6")]
    gen = _ref("generalization", "evaluation", gen_ids)
    led.register(gen, gen_ids)
    exp = led.exposure(gen)
    assert exp.exposed_items == 4
    assert exp.queries == 39
    assert exp.max_item_queries == 39
    assert led.counts(gen) == {"tune-constant-0": 13, "tune-constant-1": 13, "tune-constant-2": 13}

    best_case = _Exposure("claimed-none", "2020-01-01", evidence="audited data card")
    for donor in (None, best_case):
        with pytest.raises(RoleError) as ei:
            led.label(gen, donor, earliest_item_date="2026-01-01")
        assert ei.value.code == "role.exposed"
        assert "4 of 10 items" in str(ei.value)
        assert "tune-constant-0" in str(ei.value)

    # check_roles refuses the same reuse statically
    with pytest.raises(RoleError) as ei2:
        check_roles(
            tune,
            gen,
            item_ids={"tuning-panel": frozenset(tune_ids), "generalization": frozenset(gen_ids)},
        )
    assert ei2.value.code == "role.overlap"

    # the fresh remainder is labellable
    fresh = _ref("fresh-only", "evaluation", gen_ids[4:])
    led.register(fresh, gen_ids[4:])
    assert led.label(fresh, best_case, earliest_item_date="2026-01-01") == "held-out"


def test_renamed_item_keeps_exposure() -> None:
    contents = {"q-001.txt": b"what is 2+2", "q-002.txt": b"name a prime"}
    ids = [item_digest(v) for v in contents.values()]
    sel = _ref("dev", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    led.query(sel, "pick", 2, kind="selection")

    renamed = {"eval/item_A.txt": contents["q-001.txt"], "eval/item_B.txt": b"brand new"}
    new_ids = [item_digest(v) for v in renamed.values()]
    ev = _ref("dev-renamed-as-eval", "evaluation", new_ids)
    led.register(ev, new_ids)
    assert led.exposure(ev).exposed_items == 1
    with pytest.raises(RoleError) as ei:
        led.label(ev)
    assert ei.value.code == "role.exposed"


def test_selection_panels_are_never_labelled() -> None:
    ids = _items("a")
    for role in ("selection", "calibration"):
        ref = _ref(f"p-{role}", role, ids)
        led = ExposureLedger()
        led.register(ref, ids)
        with pytest.raises(RoleError) as ei:
            led.label(ref)
        assert ei.value.code == "role.label"


def test_ledger_json_roundtrip_strict() -> None:
    ids = _items("a", "b", "c")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    led.query(sel, "d1", 3)
    led.query(sel, "d2", 1, kind="design", items=ids[:1])
    d = canonical_loads(canonical_dumps(led.to_json()))
    back = ExposureLedger.from_json(d)
    assert back.to_json() == led.to_json()
    assert back.counts(sel) == led.counts(sel)
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "extra": 1})
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "version": "arah-exposure-v0"})
    bad_query = {**d["queries"][0], "items": [*d["queries"][0]["items"], item_digest(b"zz")]}
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "queries": [bad_query]})
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "queries": [{**d["queries"][0], "kind": "report"}]})


def test_ledger_concurrent_queries_counted_exactly() -> None:
    ids = _items(*(f"i{k}" for k in range(16)))
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    start = threading.Barrier(8)

    def run(t: int) -> None:
        start.wait()
        for _ in range(250):
            led.query(sel, f"d{t}", 16)

    threads = [threading.Thread(target=run, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert led.counts(sel) == {f"d{t}": 250 for t in range(8)}
    assert led.exposure(sel).max_item_queries == 2000
    assert len(led.to_json()["queries"]) == 2000


# --- degrees-of-freedom ledger -----------------------------------------------------------


def test_dof_underdetermined() -> None:
    led = DoFLedger()
    for i in range(20):
        led.author_choice(f"c{i}", 0.5 + i, "picked by hand on the tuning panel")
    led.fitted("scale")
    assert led.dof == 21
    assert led.verdict(4.0) == "underdetermined"
    assert led.verdict(21) == "determined"
    assert led.verdict(20.5) == "underdetermined"
    assert DoFLedger().verdict(0) == "determined"


def test_dof_ledger_refuses_bad_entries() -> None:
    led = DoFLedger()
    led.author_choice("k", 3, "rounded from the paper")
    with pytest.raises(ArahError, match="already"):
        led.fitted("k")
    with pytest.raises(ArahError, match="why"):
        led.author_choice("j", 1.0, "")
    with pytest.raises(ArahError, match="n_eff"):
        led.verdict(-1.0)
    with pytest.raises(ArahError, match="n_eff"):
        led.verdict(float("nan"))
    d = canonical_loads(canonical_dumps(led.to_json()))
    assert d["author_choices"][0]["value"] == 3
    led.author_choice("x", 0.1, "default of the reference code")
    assert led.to_json()["author_choices"][1]["value"] == 0.1


def test_dof_numpy_values_coerced_and_odd_types_refused() -> None:
    import numpy as np

    led = DoFLedger()
    led.author_choice("a", np.float64(0.25), "from the reference")
    led.author_choice("b", np.int64(7), "from the reference")
    vals = [c["value"] for c in led.to_json()["author_choices"]]
    assert [type(v) for v in vals] == [float, int]
    with pytest.raises(RoleError):
        led.author_choice("c", [1, 2], "a list is not a constant")  # type: ignore[arg-type]


def test_label_refuses_impossible_dates() -> None:
    ids = _items("a")
    ev = _ref("ev", "evaluation", ids)
    led = ExposureLedger()
    led.register(ev, ids)
    with pytest.raises(RoleError, match="date"):
        led.label(ev, earliest_item_date="2026-13-40")
    with pytest.raises(RoleError, match="date"):
        led.label(ev, _Exposure("claimed-none", "20250101", evidence="card"))
