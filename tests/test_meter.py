"""Forward budgets, dataset roles, the exposure ledger and the degrees-of-freedom ledger."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import ArahError, BudgetError, ForwardBudgetError, RoleError
from arah.meter import (
    Canonicalizer,
    DatasetRef,
    DoFLedger,
    ExposureLedger,
    ForwardMeter,
    RoleLabel,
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
    # holdout shared with evaluation
    refused(
        "role.holdout", _ref("ho", "holdout", [*ho_ids, ev_ids[0]]), ev, ho=[*ho_ids, ev_ids[0]]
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


def _durable(led: ExposureLedger, path: Path, *, anchor: bool = True) -> ExposureLedger:
    """Save ``led`` to ``path`` and read it back: the only way to a ``loaded`` ledger.
    With ``anchor`` the saved head is passed as the anchor (as if recorded in a manifest)."""
    head = led.save(path)
    return ExposureLedger.load(
        path, canonicalize=led.canonicalizer, digest=head if anchor else None
    )


def test_ledger_counts_per_decision() -> None:
    ids = _items("a", "b", "c", "d")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    led.query(sel, "pick-format", 4)
    led.query(sel, "pick-format", 4)
    led.query(sel, "tune-scale", 2, kind="tuning", items=ids[:2])
    led.query(sel, "arch", 4, kind="design")
    led.query(sel, "fit-scale", 1, kind="calibration", items=ids[3:])
    assert led.counts(sel) == {"arch": 1, "fit-scale": 1, "pick-format": 2, "tune-scale": 1}
    exp = led.exposure(sel)
    assert exp.exposed_items == 4
    assert exp.queries == 5
    assert exp.max_item_queries == 4  # items a and b fed four queries
    assert exp.decisions == ("arch", "fit-scale", "pick-format", "tune-scale")
    q = led.queries[2]
    assert (q.decision, q.kind, q.panel, q.items, q.unseal) == (
        "tune-scale",
        "tuning",
        "sel",
        frozenset(ids[:2]),
        None,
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
    with pytest.raises(RoleError, match="unseal"):
        led.query(sel, "d", 3, unseal="")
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
    assert [e["op"] for e in led.to_json()["events"]] == ["items", "register"]


def test_sealed_panels_refuse_decision_queries(tmp_path: Path) -> None:
    ev_ids, ho_ids = _items("e1", "e2"), _items("h1", "h2")
    ev, ho = _ref("ev", "evaluation", ev_ids), _ref("ho", "holdout", ho_ids)
    led = ExposureLedger()
    led.register(ev, ev_ids)
    led.register(ho, ho_ids)
    for ref in (ev, ho):
        for kind in ("selection", "tuning", "design", "calibration"):
            with pytest.raises(RoleError) as ei:
                led.query(ref, "peek", 2, kind=kind)  # type: ignore[arg-type]
            assert ei.value.code == "role.sealed"
    # re-bundling sealed items into a selection panel does not get around the seal
    sneaky = _ref("sneaky", "selection", [ho_ids[0], *_items("s1")])
    led.register(sneaky, [ho_ids[0], *_items("s1")])
    with pytest.raises(RoleError) as ei2:
        led.query(sneaky, "tune", 2, kind="tuning")
    assert ei2.value.code == "role.sealed"
    assert "'ho'" in str(ei2.value)
    assert led.queries == ()
    # an explicit reason unseals, is recorded, and exposes the items
    led.query(ho, "final-check", 2, kind="selection", unseal="one-off audit requested by owner")
    assert led.queries[0].unseal == "one-off audit requested by owner"
    assert led.exposure(ho).exposed_items == 2
    back = _durable(led, tmp_path / "l.json")
    assert back.queries[0].unseal == "one-off audit requested by owner"


def test_session_ledger_never_issues_held_out_or_fresh(tmp_path: Path) -> None:
    """A fresh in-memory ledger knows nothing of earlier decisions, so it cannot vouch."""
    ids = _items("e1", "e2")
    ev = _ref("ev", "evaluation", ids)
    led = ExposureLedger()
    led.register(ev, ids)
    best = _Exposure("claimed-none", "2020-01-01", evidence="audited data card")
    lab = led.label(ev, best, earliest_item_date="2026-01-01")
    assert isinstance(lab, RoleLabel)
    assert (lab.label, lab.provenance, lab.role) == ("session-unverified", "session", "evaluation")
    # from_json is not a durable load either
    assert ExposureLedger.from_json(led.to_json()).provenance == "session"
    loaded = _durable(led, tmp_path / "l.json")
    assert loaded.provenance == "loaded"
    head_before = loaded.head
    lab2 = loaded.label(ev, best, earliest_item_date="2026-01-01")
    assert (lab2.label, lab2.provenance) == ("held-out", "loaded")
    assert (lab2.queries_total, lab2.exposed_items, lab2.anchored) == (0, 0, True)
    assert lab2.ledger_digest == head_before == loaded.labels()[-1].ledger_digest
    assert lab2.ledger_digest != loaded.head  # the head moved on by the label event


def test_unknown_exposure_never_held_out(tmp_path: Path) -> None:
    ids = _items("e1", "e2", "e3")
    ev = _ref("ev", "evaluation", ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    led = _durable(seed, tmp_path / "l.json")

    def lab(*a: object, **k: str) -> str:
        return led.label(ev, *a, **k).label  # type: ignore[arg-type]

    late = "2026-06-01"
    assert lab() == "fresh-to-author"  # no donor information: unknown
    assert lab(_Exposure(), earliest_item_date=late) == "fresh-to-author"
    overlap = _Exposure("claimed-overlap", "2025-01-01", evidence="card")
    assert lab(overlap, earliest_item_date=late) == "fresh-to-author"
    # claimed-none without evidence, without a cutoff, without dates, or with old items
    assert lab(_Exposure("claimed-none", "2025-01-01"), earliest_item_date=late) == (
        "fresh-to-author"
    )
    assert lab(_Exposure("claimed-none", None, evidence="card"), earliest_item_date=late) == (
        "fresh-to-author"
    )
    none = _Exposure("claimed-none", "2025-01-01", evidence="model card section 4")
    assert lab(none) == "fresh-to-author"
    assert lab(none, earliest_item_date="2024-12-31") == "fresh-to-author"
    assert lab(none, earliest_item_date="2025-01-01") == "fresh-to-author"
    assert lab(none, earliest_item_date="2025-01-02") == "held-out"
    with pytest.raises(RoleError, match="date"):
        led.label(ev, none, earliest_item_date="June 2026")
    with pytest.raises(RoleError, match="exposed"):
        led.label(ev, _Exposure("maybe"))


def test_case_study_rebundled_tuning_items_refused(tmp_path: Path) -> None:
    """A 5-item tuning panel queried 39 times; 4 of its items reappear inside a
    'generalization' panel. The new panel inherits their exposure and cannot be labelled."""
    tune_ids = _items("t1", "t2", "t3", "t4", "t5")
    tune = _ref("tuning-panel", "selection", tune_ids)
    seed = ExposureLedger()
    seed.register(tune, tune_ids)
    for i in range(39):
        seed.query(tune, f"tune-constant-{i % 3}", 5, kind="tuning")
    path = tmp_path / "ledger.json"
    seed.save(path)

    # a later session (new process, new object) loads the durable history
    led = ExposureLedger.load(path)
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
    # the generalization panel now seals its items: more tuning on them is refused
    with pytest.raises(RoleError) as sealed:
        led.query(tune, "tune-constant-0", 5, kind="tuning")
    assert sealed.value.code == "role.sealed"

    # check_roles refuses the same reuse statically
    with pytest.raises(RoleError) as ei2:
        check_roles(
            tune,
            gen,
            item_ids={"tuning-panel": frozenset(tune_ids), "generalization": frozenset(gen_ids)},
        )
    assert ei2.value.code == "role.overlap"

    # the fresh remainder is labellable, but registered after the decisions it is at best
    # fresh-to-author: a panel picked after seeing results is not a held-out panel
    fresh = _ref("fresh-only", "evaluation", gen_ids[4:])
    led.register(fresh, gen_ids[4:])
    lab = led.label(fresh, best_case, earliest_item_date="2026-01-01")
    assert (lab.label, lab.anchored) == ("fresh-to-author", False)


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


def canonical_json_item(content: bytes) -> bytes:
    """Test canonicalizer: JSON items re-serialized with sorted keys and no whitespace."""
    return json.dumps(json.loads(content), sort_keys=True, separators=(",", ":")).encode()


def test_reordered_json_escapes_raw_identity_but_not_a_canonicalizer(tmp_path: Path) -> None:
    seen = json.dumps({"q": "2+2", "a": "4"}).encode()
    reordered = json.dumps({"a": "4", "q": "2+2"}).encode()
    best = _Exposure("claimed-none", "2020-01-01", evidence="card")

    def run(led: ExposureLedger, path: Path) -> ExposureLedger:
        tid = [led.item_digest(seen)]
        tune = _ref("tune", "selection", tid)
        led.register(tune, tid)
        led.query(tune, "tune", 1, kind="tuning")
        led = _durable(led, path)
        eid = [led.item_digest(reordered)]
        led.register(_ref("eval", "evaluation", eid), eid)
        return led

    raw = run(ExposureLedger(), tmp_path / "raw.json")
    ev = _ref("eval", "evaluation", [raw.item_digest(reordered)])
    assert raw.exposure(ev).exposed_items == 0  # escaped: raw bytes differ
    assert raw.label(ev, best, earliest_item_date="2026-01-01").label == "fresh-to-author"

    canon = run(ExposureLedger(canonicalize=canonical_json_item), tmp_path / "canon.json")
    ev2 = _ref("eval", "evaluation", [canon.item_digest(reordered)])
    with pytest.raises(RoleError) as ei:
        canon.label(ev2, best, earliest_item_date="2026-01-01")
    assert ei.value.code == "role.exposed"

    spec = canon.to_json()["canonicalize"]
    assert spec["name"] == f"{__name__}.canonical_json_item"
    assert len(spec["digest"]) == 64
    for wrong in (None, canonical_json_item_other):
        with pytest.raises(RoleError) as ei2:
            ExposureLedger.load(tmp_path / "canon.json", canonicalize=wrong)
        assert ei2.value.code == "role.canonicalize"
    with pytest.raises(RoleError) as ei3:
        ExposureLedger(canonicalize=lambda b: b)
    assert ei3.value.code == "role.canonicalize"
    with pytest.raises(RoleError) as ei4:
        ExposureLedger(similarity=object())  # type: ignore[arg-type]
    assert ei4.value.code == "role.similarity"


def canonical_json_item_other(content: bytes) -> bytes:
    """A different canonicalizer (different name and source)."""
    return content.strip()


def test_labels_recorded_and_retracted_by_later_queries(tmp_path: Path) -> None:
    ids = _items("e1", "e2")
    ev = _ref("ev", "evaluation", ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    led = _durable(seed, tmp_path / "l.json")
    first = led.label(ev)
    assert (first.label, first.retracted) == ("fresh-to-author", False)
    assert led.labels(ev) == (first,)
    led.query(ev, "late-tune", 1, kind="tuning", items=ids[:1], unseal="owner asked to tune")
    (after,) = led.labels(ev)
    assert (after.retracted, after.retracted_by) == (True, ("late-tune",))
    assert (after.label, after.panel) == (first.label, first.panel)
    # recorded durably, and the retraction is re-derived after a reload
    led.save(tmp_path / "l.json")
    again = ExposureLedger.load(tmp_path / "l.json")
    assert again.labels() == (after,)
    with pytest.raises(RoleError) as ei:
        again.label(ev)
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
    ev_ids = _items("e")
    led = ExposureLedger()
    led.register(sel, ids)
    led.query(sel, "d1", 3)
    led.query(sel, "d2", 1, kind="design", items=ids[:1])
    led.register(_ref("ev", "evaluation", ev_ids), ev_ids)
    led.label(_ref("ev", "evaluation", ev_ids))
    d = canonical_loads(canonical_dumps(led.to_json()))
    back = ExposureLedger.from_json(d)
    assert back.to_json() == led.to_json()
    assert back.counts(sel) == led.counts(sel)
    assert back.labels() == led.labels()
    events = d["events"]
    ops = [e["op"] for e in events]
    assert ops == ["items", "register", "query", "items", "query", "items", "register", "label"]
    assert events[2]["items"] == "all"  # a whole-panel query stores no item list
    assert events[4]["items"] == events[3]["digest"]  # a partial read names an interned list
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "extra": 1})
    with pytest.raises(RoleError):
        ExposureLedger.from_json({**d, "version": "arah-exposure-v0"})
    for i, bad in (
        (2, {**events[2], "items": events[0]["digest"]}),  # whole panel must say "all"
        (2, {**events[2], "items": item_digest(b"zz")}),
        (2, {**events[2], "kind": "report"}),
        (2, {**events[2], "extra": 1}),
        (3, {**events[3], "items": events[0]["items"]}),
        (1, {"op": "forget"}),
        (7, {**events[7], "exposed_items": 2}),
        (7, {**events[7], "label": "held_out"}),
        (7, {**events[7], "queries_total": 7}),
        (7, {**events[7], "ledger_digest": "0" * 64}),
        (7, {**events[7], "anchored": 1}),
    ):
        with pytest.raises(RoleError):
            ExposureLedger.from_json({**d, "events": [*events[:i], bad, *events[i + 1 :]]})


def test_load_refuses_tampering_and_pins_digest(tmp_path: Path) -> None:
    ids = _items("a")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    path = tmp_path / "l.json"
    pinned = led.save(path)
    assert pinned == led.head
    assert ExposureLedger.load(path, digest=pinned).provenance == "loaded"
    # a wrong anchor
    with pytest.raises(RoleError) as ei:
        ExposureLedger.load(path, digest="0" * 64)
    assert ei.value.code == "role.corrupt"
    text = path.read_bytes()
    for broken in (
        text.replace(b'["r",', b'["r", '),  # not canonical
        text[:-1],  # incomplete last line
        text + b'{"event":{"op":"forget"},"prev":"' + pinned.encode() + b'"}\n',
    ):
        path.write_bytes(broken)
        with pytest.raises(RoleError) as ei2:
            ExposureLedger.load(path)
        assert ei2.value.code == "role.corrupt"
    with pytest.raises(RoleError) as ei3:
        ExposureLedger.load(tmp_path / "missing.json")
    assert ei3.value.code == "role.io"
    # a fresh session ledger cannot overwrite an existing durable file
    led.save(tmp_path / "other.json")
    with pytest.raises(RoleError) as ei4:
        ExposureLedger().save(tmp_path / "other.json")
    assert ei4.value.code == "role.conflict"


_BEST = _Exposure("claimed-none", "2020-01-01", evidence="audited data card")
_LATE = "2026-01-01"


def test_empty_save_load_trick_never_held_out(tmp_path: Path) -> None:
    """Save an empty ledger, load it (even anchored to its head), register a panel: the
    panel is not in the anchored prefix, so the best label is fresh-to-author."""
    path = tmp_path / "l.jsonl"
    head = ExposureLedger().save(path)
    ids = _items("e1")
    ev = _ref("ev", "evaluation", ids)
    for digest in (None, head):
        led = ExposureLedger.load(path, digest=digest)
        led.register(ev, ids)
        lab = led.label(ev, _BEST, earliest_item_date=_LATE)
        assert (lab.label, lab.anchored) == ("fresh-to-author", False)


def test_anchor_must_cover_a_preregistered_panel(tmp_path: Path) -> None:
    ev_ids, sel_ids = _items("e1", "e2"), _items("s1", "s2")
    ev, sel = _ref("ev", "evaluation", ev_ids), _ref("sel", "selection", sel_ids)
    seed = ExposureLedger()
    seed.register(ev, ev_ids)
    seed.register(sel, sel_ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)  # recorded in a manifest before the first decision
    with ExposureLedger.locked(path) as led:
        for k in range(3):
            led.query(sel, f"pick-{k}", 2)
    # the anchor is a prefix head: decisions appended later keep it valid
    led = ExposureLedger.load(path, digest=anchor)
    assert led.label(ev, _BEST, earliest_item_date=_LATE).label == "held-out"
    # without an anchor the best label is fresh-to-author; anchored to the current head it
    # is held-out too, because the panel was still registered before every decision
    assert ExposureLedger.load(path).label(ev, _BEST, earliest_item_date=_LATE).label == (
        "fresh-to-author"
    )
    head = ExposureLedger.load(path).head
    lab = ExposureLedger.load(path, digest=head).label(ev, _BEST, earliest_item_date=_LATE)
    assert lab.label == "held-out"


def test_register_after_decisions_is_not_held_out(tmp_path: Path) -> None:
    sel_ids, ev_ids = _items("s1"), _items("e1")
    sel, ev = _ref("sel", "selection", sel_ids), _ref("late-ev", "evaluation", ev_ids)
    seed = ExposureLedger()
    seed.register(sel, sel_ids)
    seed.query(sel, "pick", 1)
    seed.register(ev, ev_ids)  # chosen after a decision had been taken
    path = tmp_path / "l.jsonl"
    head = seed.save(path)
    led = ExposureLedger.load(path, digest=head)
    lab = led.label(ev, _BEST, earliest_item_date=_LATE)
    assert (lab.label, lab.anchored) == ("fresh-to-author", False)


def test_tampered_chain_refused(tmp_path: Path) -> None:
    ids = _items("s1", "s2")
    sel = _ref("sel", "selection", ids)
    seed = ExposureLedger()
    seed.register(sel, ids)
    path = tmp_path / "l.jsonl"
    seed.save(path)
    for k in range(4):
        seed.query(sel, f"d{k}", 2)
        anchor = seed.save(path)  # one appended block per decision
    lines = path.read_bytes().splitlines(keepends=True)
    assert len(lines) == 6  # header, register block, four decision blocks
    # erase one decision block from the middle: the next block's prev no longer matches
    path.write_bytes(b"".join(lines[:3] + lines[4:]))
    with pytest.raises(RoleError, match="hash chain") as ei:
        ExposureLedger.load(path)
    assert ei.value.code == "role.corrupt"
    # edit a middle decision in place (still canonical JSON): the chain breaks after it
    path.write_bytes(b"".join([*lines[:3], lines[3].replace(b'"d1"', b'"d0"'), *lines[4:]]))
    with pytest.raises(RoleError, match="chain") as ei1:
        ExposureLedger.load(path)
    assert ei1.value.code == "role.corrupt"
    # rewrite a middle decision and re-chain everything after it: the chain is consistent
    # again, but the recorded anchor is no longer in it
    led = ExposureLedger()
    led.register(sel, ids)
    for k in range(4):
        led.query(sel, "d0" if k == 2 else f"d{k}", 2)
    path.unlink()
    led.save(path)
    assert ExposureLedger.load(path).counts(sel) == {"d0": 2, "d1": 1, "d3": 1}
    with pytest.raises(RoleError, match="anchor") as ei2:
        ExposureLedger.load(path, digest=anchor)
    assert ei2.value.code == "role.corrupt"


def test_log_grows_by_a_constant_per_whole_panel_query(tmp_path: Path) -> None:
    ids = [item_digest(str(i).encode()) for i in range(500)]
    sel = DatasetRef.of("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    path = tmp_path / "l.jsonl"
    led.save(path)
    base = path.stat().st_size
    for i in range(2000):
        led.query(sel, f"d{i % 50}", 500)
    led.save(path)
    per_query = (path.stat().st_size - base) / 2000
    assert per_query < 200, per_query
    # save appends only the new events: earlier bytes are untouched
    before = path.read_bytes()
    led.query(sel, "one-more", 500)
    led.save(path)
    after = path.read_bytes()
    assert after.startswith(before)
    assert len(after) - len(before) < 300  # one block: the event plus two digests
    back = ExposureLedger.load(path)
    assert back.exposure(sel).max_item_queries == 2001
    assert back.head == led.head


def test_lock_and_base_follow_the_real_path(tmp_path: Path) -> None:
    ids = _items("s1")
    sel = _ref("sel", "selection", ids)
    real = tmp_path / "real.jsonl"
    alias = tmp_path / "alias.jsonl"
    seed = ExposureLedger()
    seed.register(sel, ids)
    seed.save(real)
    alias.symlink_to(real)
    with ExposureLedger.locked(alias) as led:
        led.query(sel, "via-alias", 1)
    assert (tmp_path / "real.jsonl.lock").exists()
    assert not (tmp_path / "alias.jsonl.lock").exists()
    led2 = ExposureLedger.load(alias)
    led2.query(sel, "saved-via-real", 1)
    led2.save(real)  # the base read through the alias is the real file's base
    assert ExposureLedger.load(real).counts(sel) == {"saved-via-real": 1, "via-alias": 1}


def _helper_upper(content: bytes) -> bytes:
    return content.upper()


def _helper_lower(content: bytes) -> bytes:
    return content.lower()


_HELPER = _helper_upper


def canon_via_helper(content: bytes) -> bytes:
    """Calls a helper through a module global; the global's binding is in the digest."""
    return _HELPER(content)


def test_canonicalizer_digest_covers_referenced_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    first = Canonicalizer(canon_via_helper).digest
    assert Canonicalizer(canon_via_helper).digest == first
    monkeypatch.setattr(sys.modules[__name__], "_HELPER", _helper_lower)
    assert Canonicalizer(canon_via_helper).digest != first
    assert Canonicalizer(canonical_json_item).digest != Canonicalizer(canon_via_helper).digest


def test_concurrent_writers_without_lock_conflict(tmp_path: Path) -> None:
    ids = _items("a", "b")
    sel = _ref("sel", "selection", ids)
    seed = ExposureLedger()
    seed.register(sel, ids)
    path = tmp_path / "l.json"
    seed.save(path)
    a, b = ExposureLedger.load(path), ExposureLedger.load(path)
    a.query(sel, "a", 2)
    a.save(path)
    b.query(sel, "b", 2)
    with pytest.raises(RoleError) as ei:
        b.save(path)
    assert ei.value.code == "role.conflict"
    assert ExposureLedger.load(path).counts(sel) == {"a": 1}


def test_locked_cycle_saves_only_on_success(tmp_path: Path) -> None:
    ids = _items("a")
    sel = _ref("sel", "selection", ids)
    seed = ExposureLedger()
    seed.register(sel, ids)
    path = tmp_path / "l.json"
    seed.save(path)
    with ExposureLedger.locked(path) as led:
        assert led.provenance == "loaded"
        led.query(sel, "kept", 1)
        led.save(path)  # re-entrant: does not deadlock on the held lock
        led.query(sel, "kept-too", 1)

    def aborted() -> None:
        with ExposureLedger.locked(path) as led2:
            led2.query(sel, "dropped", 1)
            raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        aborted()
    assert ExposureLedger.load(path).counts(sel) == {"kept": 1, "kept-too": 1}


_WORKER = """
import sys
from arah.meter import DatasetRef, ExposureLedger, item_digest
path, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = [item_digest(f"i{k}".encode()) for k in range(4)]
sel = DatasetRef.of("sel", "selection", ids)
for _ in range(n):
    with ExposureLedger.locked(path) as led:
        led.query(sel, tag, 4)
"""


def test_locked_cycle_across_processes(tmp_path: Path) -> None:
    ids = _items(*(f"i{k}" for k in range(4)))
    sel = _ref("sel", "selection", ids)
    seed = ExposureLedger()
    seed.register(sel, ids)
    path = tmp_path / "l.json"
    seed.save(path)
    procs = [
        subprocess.Popen([sys.executable, "-c", _WORKER, str(path), f"p{t}", "15"])
        for t in range(4)
    ]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0, 0]
    led = ExposureLedger.load(path)
    assert led.counts(sel) == {f"p{t}": 15 for t in range(4)}
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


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
    assert len(led.to_json()["events"]) == 2002


def test_label_refuses_impossible_dates() -> None:
    ids = _items("a")
    ev = _ref("ev", "evaluation", ids)
    led = ExposureLedger()
    led.register(ev, ids)
    with pytest.raises(RoleError, match="date"):
        led.label(ev, earliest_item_date="2026-13-40")
    with pytest.raises(RoleError, match="date"):
        led.label(ev, _Exposure("claimed-none", "20250101", evidence="card"))


# --- degrees-of-freedom ledger -----------------------------------------------------------


def test_dof_underdetermined() -> None:
    led = DoFLedger()
    for i in range(20):
        led.author_choice(f"c{i}", 0.5 + i, "picked by hand on the tuning panel")
    led.fitted("scale")
    assert led.dof == 21
    assert led.verdict(4.0) == "underdetermined"
    assert led.verdict(21) == "underdetermined"  # interpolation is not determination
    assert led.verdict(20.5) == "underdetermined"
    assert led.verdict(21.5) == "determined"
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
    led = DoFLedger()
    led.author_choice("a", np.float64(0.25), "from the reference")
    led.author_choice("b", np.int64(7), "from the reference")
    vals = [c["value"] for c in led.to_json()["author_choices"]]
    assert [type(v) for v in vals] == [float, int]
    with pytest.raises(RoleError):
        led.author_choice("c", [1, 2], "a list is not a constant")  # type: ignore[arg-type]


def test_dof_json_roundtrip_strict() -> None:
    led = DoFLedger()
    led.author_choice("nan-default", float("nan"), "upstream default")
    led.author_choice("tiny", 1e-300, "upstream default")
    led.author_choice("flag", True, "upstream default")
    led.fitted("scale")
    d = canonical_loads(canonical_dumps(led.to_json()))
    back = DoFLedger.from_json(d)
    assert canonical_dumps(back.to_json()) == canonical_dumps(led.to_json())
    assert back.dof == 4
    for bad in (
        {**d, "extra": 1},
        {**d, "version": "v0"},
        {**d, "fitted": ["scale", "scale"]},
        {**d, "author_choices": [{"name": "x", "value": 1}]},
        {**d, "author_choices": [{"name": "x", "value": [1], "why": "w"}]},
        [],
    ):
        with pytest.raises(RoleError):
            DoFLedger.from_json(bad)


# --- fix round 3: forged labels, truncation, repair, shared lock, canonicalizer values -----


def _forge(led: ExposureLedger, **fields: object) -> None:
    """Append a label event the way a forger would: straight into the log."""
    base: dict[str, object] = {
        "panel": "ev",
        "label": "held-out",
        "role": "evaluation",
        "ledger_digest": led.head,
        "queries_total": len(led.queries),
        "exposed_items": 0,
        "provenance": "loaded",
        "anchored": True,
        "anchor": None,
    }
    base.update(fields)
    led._record_label(RoleLabel(**base))  # type: ignore[arg-type]


def test_forged_labels_refused_on_replay(tmp_path: Path) -> None:
    ids = _items("e1", "e2")
    ev = _ref("ev", "evaluation", ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    path = tmp_path / "l.jsonl"
    seed.save(path)
    header_head = ExposureLedger().head
    for forged in (
        {},  # held-out claiming an anchor it does not name
        {"anchor": header_head},  # an anchor that precedes the panel's register
        {"anchor": "0" * 64},  # an anchor that is not in the chain
        {"anchored": False},  # held-out without an anchor
        {"label": "session-unverified", "anchored": False},  # session label, loaded ledger
        {"label": "fresh-to-author", "provenance": "session", "anchored": False},
    ):
        path.unlink()
        ExposureLedger.from_json(seed.to_json()).save(path)
        led = ExposureLedger.load(path)
        _forge(led, **forged)
        led.save(path)
        with pytest.raises(RoleError) as ei:
            ExposureLedger.load(path)
        assert ei.value.code == "role.corrupt", forged
        assert "inconsistent" in str(ei.value)


def test_genuine_anchored_label_survives_replay(tmp_path: Path) -> None:
    ids = _items("e1")
    ev = _ref("ev", "evaluation", ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)
    led = ExposureLedger.load(path, digest=anchor)
    lab = led.label(ev, _BEST, earliest_item_date=_LATE)
    assert (lab.label, lab.anchored, lab.anchor) == ("held-out", True, anchor)
    led.save(path)
    assert ExposureLedger.load(path).labels() == (lab,)


def test_truncation_needs_the_latest_anchor(tmp_path: Path) -> None:
    ids = _items("e1", "e2")
    ev = _ref("ev", "evaluation", ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)
    old_size = path.stat().st_size
    seed.query(ev, "peek", 2, unseal="audit")
    latest = seed.save(path)
    with open(path, "r+b") as f:
        f.truncate(old_size)  # cut back to the old block: the decision is gone
    # the prefix anchor alone cannot see it (an anchor proves a prefix, not completeness)
    cut = ExposureLedger.load(path, digest=anchor)
    assert cut.label(ev, _BEST, earliest_item_date=_LATE).label == "held-out"
    with pytest.raises(RoleError, match="truncated") as ei:
        ExposureLedger.load(path, digest=anchor, latest=latest)
    assert ei.value.code == "role.corrupt"
    # an untruncated log passes with the same anchors
    path.unlink()
    ExposureLedger.from_json(seed.to_json()).save(path)
    full = ExposureLedger.load(path, digest=anchor, latest=latest)
    with pytest.raises(RoleError) as ei2:
        full.label(ev)
    assert ei2.value.code == "role.exposed"


def test_repair_drops_only_a_torn_last_line(tmp_path: Path) -> None:
    ids, sel_ids = _items("e1"), _items("s1")
    ev, sel = _ref("ev", "evaluation", ids), _ref("sel", "selection", sel_ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    seed.register(sel, sel_ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)
    with pytest.raises(RoleError) as clean:
        ExposureLedger.repair(path)
    assert clean.value.code == "role.repair"
    seed.query(sel, "pick", 1)
    seed.save(path)
    good = path.read_bytes()
    torn = b'{"events":[["q","pick-2","selection","sel","all",null,'
    path.write_bytes(good + torn)  # a crash in the middle of an append
    with pytest.raises(RoleError) as ei:
        ExposureLedger.load(path)
    assert ei.value.code == "role.corrupt"
    with pytest.raises(RoleError) as ei2:
        ExposureLedger.load(path).save(path)
    assert ei2.value.code == "role.corrupt"
    head = ExposureLedger.repair(path)
    led = ExposureLedger.load(path, digest=anchor, latest=head)
    assert path.read_bytes().startswith(good)
    assert led.repairs == ((len(torn), hashlib.sha256(torn).hexdigest()),)
    assert led.counts(sel) == {"pick": 1}
    # the repair does not disturb the anchor: the pre-registered panel is still held-out
    assert led.label(ev, _BEST, earliest_item_date=_LATE).label == "held-out"
    led.query(sel, "pick-2", 1)  # the lost decision is recorded again
    led.save(path)
    assert ExposureLedger.load(path).counts(sel) == {"pick": 1, "pick-2": 1}
    # damage that is not a single torn last line is refused
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + lines[1][:-5] + b"\n" + b"".join(lines[2:]) + b"{")
    with pytest.raises(RoleError):
        ExposureLedger.repair(path)


_APPENDER = """
import sys
from arah.meter import DatasetRef, ExposureLedger, item_digest
path, n = sys.argv[1], int(sys.argv[2])
ids = [item_digest(f"i{k}".encode()) for k in range(4)]
sel = DatasetRef.of("sel", "selection", ids)
for r in range(n):
    with ExposureLedger.locked(path) as led:
        for j in range(3000):
            led.query(sel, f"r{r}-{j % 7}", 4)
"""


def test_load_never_sees_a_half_written_append(tmp_path: Path) -> None:
    ids = _items(*(f"i{k}" for k in range(4)))
    sel = _ref("sel", "selection", ids)
    seed = ExposureLedger()
    seed.register(sel, ids)
    path = tmp_path / "l.jsonl"
    seed.save(path)
    writer = subprocess.Popen([sys.executable, "-c", _APPENDER, str(path), "12"])
    loads = 0
    try:
        while writer.poll() is None:
            ExposureLedger.load(path)  # raises role.corrupt if it saw a partial block
            loads += 1
    finally:
        assert writer.wait(timeout=300) == 0
    assert loads > 0
    assert len(ExposureLedger.load(path).queries) == 12 * 3000


FORM = "NFC"


def canon_form(content: bytes) -> bytes:
    """Unicode-normalizes with the module-level FORM."""
    return unicodedata.normalize(FORM, content.decode()).encode()


_TABLE: dict[str, str] = {}


def canon_table(content: bytes) -> bytes:
    """References a mutable global: refused."""
    return content.translate(None) if _TABLE else content


def canon_default(content: bytes, form: str = "NFC") -> bytes:
    """Normalizes with a default argument."""
    return unicodedata.normalize(form, content.decode()).encode()


def canon_mutable_default(content: bytes, seen: list[bytes] | None = None) -> bytes:
    """A default that is None is fine; the body is self-contained."""
    return content


def test_canonicalizer_digest_covers_global_values_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nfc = Canonicalizer(canon_form).digest
    monkeypatch.setattr(sys.modules[__name__], "FORM", "NFKC")
    assert Canonicalizer(canon_form).digest != nfc
    with pytest.raises(RoleError, match="dict") as ei:
        Canonicalizer(canon_table)
    assert ei.value.code == "role.canonicalize"
    before = Canonicalizer(canon_default).digest
    monkeypatch.setattr(canon_default, "__defaults__", ("NFKC",))
    assert Canonicalizer(canon_default).digest != before
    monkeypatch.setattr(canon_default, "__defaults__", ([],))
    with pytest.raises(RoleError, match="list"):
        Canonicalizer(canon_default)
    Canonicalizer(canon_mutable_default)  # None default: fine


def test_dof_fractional_df_exact() -> None:
    led = DoFLedger()
    led.author_choice("k", 3, "by hand")
    led.fitted("ridge", 2.5)  # a ridge fit's effective df(lambda)
    led.fitted("bias")
    assert led.dof == 4.5
    assert led.verdict(4.5) == "underdetermined"
    assert led.verdict(4.500000000000001) == "determined"
    for bad in (-0.5, float("inf"), float("nan"), True, "2"):
        with pytest.raises(RoleError, match="df"):
            led.fitted("bad", bad)  # type: ignore[arg-type]
    d = canonical_loads(canonical_dumps(led.to_json()))
    assert d["fitted"] == [{"name": "ridge", "df": 2.5}, {"name": "bias", "df": 1}]
    assert DoFLedger.from_json(d).dof == 4.5
    tiny = DoFLedger()
    tiny.fitted("a", 0.1)
    tiny.fitted("b", 0.2)
    assert tiny.verdict(0.30000000000000004) == "determined"  # exact sum is below it
    assert tiny.verdict(0.3) == "underdetermined"


def test_panel_selection_k() -> None:
    ids = _items("s1", "s2")
    sel = _ref("sel", "selection", ids)
    led = ExposureLedger()
    led.register(sel, ids)
    assert (led.exposure(sel).selection_k, led.exposure(sel).selection_k_complete) == (0, True)
    led.query(sel, "pick-format", 2, candidates=12)
    led.query(sel, "pick-seed", 1, items=ids[:1], candidates=5)
    exp = led.exposure(sel)
    assert (exp.selection_k, exp.selection_k_complete) == (17, True)
    led.query(sel, "unstated", 2)
    exp = led.exposure(sel)
    assert (exp.selection_k, exp.selection_k_complete) == (18, False)
    with pytest.raises(RoleError, match="candidates"):
        led.query(sel, "bad", 2, candidates=0)
    assert ExposureLedger.from_json(led.to_json()).exposure(sel) == exp


# --- fix round 4: lossless newline repair, repair blocks held-out, LOAD_GLOBAL names ------


def _anchored_with_decision(tmp_path: Path) -> tuple[Path, str, DatasetRef, DatasetRef]:
    ids, sel_ids = _items("e1"), _items("s1")
    ev, sel = _ref("ev", "evaluation", ids), _ref("sel", "selection", sel_ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    seed.register(sel, sel_ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)
    seed.query(ev, "peek", 1, unseal="audit")  # a decision that exposes the panel
    seed.save(path)
    return path, anchor, ev, sel


def test_repair_restores_a_missing_newline_without_dropping(tmp_path: Path) -> None:
    path, anchor, ev, _ = _anchored_with_decision(tmp_path)
    good = path.read_bytes()
    path.write_bytes(good[:-1])  # the decision block lost only its final newline
    head = ExposureLedger.repair(path)
    assert path.read_bytes().startswith(good)
    led = ExposureLedger.load(path, digest=anchor, latest=head)
    assert led.repairs == ((0, hashlib.sha256(b"").hexdigest()),)
    with pytest.raises(RoleError) as ei:  # the decision survived: the panel stays exposed
        led.label(ev, _BEST, earliest_item_date=_LATE)
    assert ei.value.code == "role.exposed"


def test_repair_refuses_a_complete_line_that_is_not_the_next_block(tmp_path: Path) -> None:
    path, _, _, _ = _anchored_with_decision(tmp_path)
    lines = path.read_bytes().splitlines(keepends=True)
    bad = lines[-1][:-1].replace(b'"peek"', b'"poke"')  # complete JSON, wrong chain head
    damaged = b"".join(lines[:-1]) + bad
    path.write_bytes(damaged)
    with pytest.raises(RoleError) as ei:
        ExposureLedger.repair(path)
    assert ei.value.code == "role.corrupt"
    assert path.read_bytes() == damaged  # nothing changed


def test_lossy_repair_after_the_anchor_blocks_held_out_without_latest(tmp_path: Path) -> None:
    ids, sel_ids = _items("e1"), _items("s1")
    ev, sel = _ref("ev", "evaluation", ids), _ref("sel", "selection", sel_ids)
    seed = ExposureLedger()
    seed.register(ev, ids)
    seed.register(sel, sel_ids)
    path = tmp_path / "l.jsonl"
    anchor = seed.save(path)
    good = path.read_bytes()
    path.write_bytes(good + b'{"events":[["q","peek","selection","ev","all","audit",')  # torn
    head = ExposureLedger.repair(path)
    without = ExposureLedger.load(path, digest=anchor)
    lab = without.label(ev, _BEST, earliest_item_date=_LATE)
    assert (lab.label, lab.anchored) == ("fresh-to-author", True)
    assert lab.note is not None
    assert "repair" in lab.note
    with_latest = ExposureLedger.load(path, digest=anchor, latest=head)
    lab2 = with_latest.label(ev, _BEST, earliest_item_date=_LATE)
    assert (lab2.label, lab2.latest, lab2.note) == ("held-out", head, None)
    # a latest head from before the repair does not cover it
    old = ExposureLedger.load(path, digest=anchor, latest=anchor)
    assert old.label(ev, _BEST, earliest_item_date=_LATE).label == "fresh-to-author"
    # both labels replay; a forged held-out after the unvouched repair does not
    with_latest.save(path)
    assert [x.label for x in ExposureLedger.load(path).labels()] == ["held-out"]
    forger = ExposureLedger.load(path)
    _forge(forger, anchor=anchor, label="held-out")
    forger.save(path)
    with pytest.raises(RoleError, match="unvouched repair") as ei:
        ExposureLedger.load(path)
    assert ei.value.code == "role.corrupt"


strip: dict[str, int] = {}  # a mutable module global that shares a name with str.strip


def canon_strip(content: bytes) -> bytes:
    """Only calls the .strip() method; never reads the module global ``strip``."""
    return content.strip()


def test_attribute_names_are_not_globals() -> None:
    Canonicalizer(canon_strip)  # not blocked by the mutable global named strip
    assert len(Canonicalizer(canon_strip).digest) == 64
