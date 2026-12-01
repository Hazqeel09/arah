"""Tests for ReportGuard, unlinked-number audit, overstatement audit & WSP-12 (CLAIM.2)."""

from __future__ import annotations

import pytest

from arah.claim.registry import CapabilityRegistry, CapabilityState, PromotionRecord
from arah.claim.report import (
    WSP12_REQUIRED_ITEMS,
    LedgerRecord,
    RenderedReport,
    ReportGuard,
    wsp12_checklist,
)
from arah.claims import Status
from arah.errors import ClaimError
from arah.reach import ReachReport

ART_DIG = "a" * 64
CFG_1 = "1" * 64
CTRL_1 = "2" * 64
FREEZE_1 = "3" * 64
INPUTS_DIG = "4" * 64


def _full_wsp12_metadata() -> dict[str, object]:
    return {
        "donor_provenance": "sha256:" + "a" * 64,
        "dataset_tier_isolation": "Tier 0/1/2 disjoint splits verified",
        "matched_random_controls": "Matched-budget random allocation control passed",
        "inference_only_baseline": "Compared against inference-only baseline (WSP-12 C8)",
        "mechanical_baseline": "Compared against mechanical baseline (WSP-12 C7)",
        "compute_budget": "128 forward passes on CPU",
        "training_free_verdict": "Certified training-free (zero optimizer steps)",
        "multiplicity_correction": "Wang-Ramdas e-BH at alpha=0.05",
    }


def test_report_guard_renders_bound_placeholders() -> None:
    rec = LedgerRecord(
        record_id="run1",
        artifact_digest=ART_DIG,
        values={"metrics": {"capture_fraction": 0.9125, "speedup": 2.5}},
        status=Status.checked,
        exposure_label="held-out",
        capability_state=CapabilityState.competitive,
    )
    guard = ReportGuard([rec])
    report = guard.render(
        "Section 1: Verified on held-out data, competitive capture is "
        "{{record:run1.metrics.capture_fraction}} with speedup {{record:run1.metrics.speedup}}x.",
        declared_claims=[
            "Capture fraction is {{record:run1.metrics.capture_fraction}} on held-out probes."
        ],
        require_wsp12=True,
        wsp12_metadata=_full_wsp12_metadata(),
    )
    assert isinstance(report, RenderedReport)
    assert "0.9125" in report.text
    assert "2.5x" in report.text
    assert report.cited_record_ids == ("run1",)
    assert report.rendered_bindings["run1.metrics.capture_fraction"] == 0.9125
    assert len(report.report_digest) == 64
    assert report.wsp12 is not None
    assert report.wsp12.passed is True


def test_report_guard_missing_record_or_field_refused() -> None:
    rec = LedgerRecord(
        record_id="r1",
        artifact_digest=ART_DIG,
        values={"score": 0.8},
        status=Status.heuristic,
        exposure_label="dev",
    )
    guard = ReportGuard([rec])

    with pytest.raises(ClaimError) as exc1:
        guard.render("Value: {{record:unknown.score}}")
    assert exc1.value.code == "claim.report_missing_record"

    with pytest.raises(ClaimError) as exc2:
        guard.render("Value: {{record:r1.missing_field}}")
    assert exc2.value.code == "claim.report_missing_record"


@pytest.mark.parametrize(
    "bad_text",
    [
        "Capture fraction reached 94.2% on probes.",
        "Observed score was 0.873 without binding.",
        "Model achieved 5.2x speedup.",
        "Error dropped to 1e-4 on test set.",
        "Accuracy = 95 on benchmark.",
    ],
)
def test_report_guard_refuses_unlinked_hand_typed_numbers(bad_text: str) -> None:
    rec = LedgerRecord(
        record_id="r1",
        artifact_digest=ART_DIG,
        values={"score": 0.873},
        status=Status.checked,
        exposure_label="dev",
    )
    guard = ReportGuard([rec])
    with pytest.raises(ClaimError) as exc_info:
        guard.render(bad_text)
    assert exc_info.value.code == "claim.report_unlinked"

    # Also caught inside declared_claims even if template itself is clean
    with pytest.raises(ClaimError) as exc_info2:
        guard.render("Bound score: {{record:r1.score}}", declared_claims=[bad_text])
    assert exc_info2.value.code == "claim.report_unlinked"


def test_report_guard_allows_benign_identifiers_like_wsp12_fp16_c7_c8() -> None:
    rec = LedgerRecord(
        record_id="r1",
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        status=Status.checked,
        exposure_label="dev",
    )
    guard = ReportGuard([rec])
    rendered = guard.render(
        "Section 1 (WSP-12 C7/C8, fp16, bf16, int4, top-1): score is {{record:r1.score}}."
    )
    assert "0.9" in rendered.text


def test_report_guard_refuses_overstatement_on_exposure_status_and_capability() -> None:
    # 1. Writing "held-out" when record is "fresh-to-author"
    rec_fresh = LedgerRecord(
        record_id="fresh1",
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        status=Status.checked,
        exposure_label="fresh-to-author",
    )
    with pytest.raises(ClaimError) as exc1:
        ReportGuard([rec_fresh]).render("Held-out result: {{record:fresh1.score}}")
    assert exc1.value.code == "claim.report_overstated"

    # 2. Writing "sealed holdout" when record is only "held-out"
    rec_ho = LedgerRecord(
        record_id="ho1",
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        status=Status.checked,
        exposure_label="held-out",
    )
    with pytest.raises(ClaimError) as exc2:
        ReportGuard([rec_ho]).render("Sealed holdout result: {{record:ho1.score}}")
    assert exc2.value.code == "claim.report_overstated"

    # 3. Writing "verified" when record is heuristic
    rec_h = LedgerRecord(
        record_id="h1",
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        status=Status.heuristic,
        exposure_label="dev",
    )
    with pytest.raises(ClaimError) as exc3:
        ReportGuard([rec_h]).render("Verified score: {{record:h1.score}}")
    assert exc3.value.code == "claim.report_overstated"

    # 4. Writing "formal" when record is only checked
    with pytest.raises(ClaimError) as exc4:
        ReportGuard([rec_ho]).render("Formal proof gives {{record:ho1.score}}")
    assert exc4.value.code == "claim.report_overstated"

    # 5. Writing "superior" when registry state is dev_validated or decayed
    reg = CapabilityRegistry()
    reg.register("my_cap", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="my_cap",
            target_state=CapabilityState.superior,
            config_digest=CFG_1,
            artifact_digests=(ART_DIG,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=40.0,
        )
    )
    rec_cap = LedgerRecord(
        record_id="c1",
        artifact_digest=ART_DIG,
        values={"score": 0.95},
        status=Status.checked,
        exposure_label="sealed-holdout",
        capability="my_cap",
        capability_state=CapabilityState.superior,
    )
    # Valid before decay
    ok = ReportGuard([rec_cap], registry=reg).render(
        "Superior sealed holdout verified score: {{record:c1.score}}"
    )
    assert "0.95" in ok.text

    # After decay, stale LedgerRecord cannot bypass decayed registry!
    reg.decay_on_change("my_cap", new_config_digest="9" * 64)
    with pytest.raises(ClaimError) as exc5:
        ReportGuard([rec_cap], registry=reg).render(
            "Superior score after edit: {{record:c1.score}}"
        )
    assert exc5.value.code == "claim.report_overstated"


def test_report_guard_refuses_withdrawn_and_unreached_weights() -> None:
    rec_w = LedgerRecord(
        record_id="w1",
        artifact_digest=ART_DIG,
        values={"score": 0.8},
        status=Status.withdrawn,
        exposure_label="dev",
    )
    with pytest.raises(ClaimError) as exc1:
        ReportGuard([rec_w]).render("Result: {{record:w1.score}}")
    assert exc1.value.code == "claim.report_overstated"

    rec_dead = LedgerRecord(
        record_id="d1",
        artifact_digest=ART_DIG,
        values={"score": 0.8},
        status=Status.checked,
        exposure_label="dev",
        cited_weights=("dead.weight",),
    )
    reach = ReachReport(
        reached=("live.weight",),
        read_without_effect=(),
        never_read=("dead.weight",),
        inputs_digest=INPUTS_DIG,
    )
    with pytest.raises(ClaimError) as exc2:
        ReportGuard([rec_dead], reach_report=reach).render("Result: {{record:d1.score}}")
    assert exc2.value.code == "claim.unreached"


def test_wsp12_checklist_and_require_wsp12_gate() -> None:
    full = _full_wsp12_metadata()
    res = wsp12_checklist(full)
    assert res.passed is True
    assert set(res.present_items) == set(WSP12_REQUIRED_ITEMS)
    assert res.missing_items == ()

    incomplete = dict(full)
    del incomplete["inference_only_baseline"]
    incomplete["mechanical_baseline"] = ""
    res_bad = wsp12_checklist(incomplete)
    assert res_bad.passed is False
    assert "inference_only_baseline" in res_bad.missing_items
    assert "mechanical_baseline" in res_bad.missing_items

    rec = LedgerRecord(
        record_id="r1",
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        status=Status.checked,
        exposure_label="dev",
    )
    guard = ReportGuard([rec])
    with pytest.raises(ClaimError) as exc_info:
        guard.render(
            "Bound score: {{record:r1.score}}",
            require_wsp12=True,
            wsp12_metadata=incomplete,
        )
    assert exc_info.value.code == "claim.report_wsp12"

    with pytest.raises(ClaimError) as exc_none:
        guard.render("Bound score: {{record:r1.score}}", require_wsp12=True)
    assert exc_none.value.code == "claim.report_wsp12"


def test_report_guard_blocks_unverified_loaded_registry_and_demoted_ledger() -> None:
    from arah._canonical import canonical_dumps, canonical_loads
    from arah.claim.artifact import bind_artifact_claim

    # End-to-end ArtifactClaim -> LedgerRecord.from_artifact_claim -> ReportGuard
    payload = {"metrics": {"capture": 0.925}}
    ac = bind_artifact_claim(
        "ac1",
        "Capture bound to artifact",
        payload,
        "metrics.capture",
        config_digest=CFG_1,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    rec = LedgerRecord.from_artifact_claim(
        "ac_rec",
        ac,
        exposure_label="held-out",
        capability="cap_s",
        capability_state=CapabilityState.superior,
    )

    reg = CapabilityRegistry()
    reg.register("cap_s", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_s",
            target_state=CapabilityState.superior,
            config_digest=CFG_1,
            artifact_digests=(ART_DIG,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=50.0,
        )
    )
    loaded_reg = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg.to_json())))
    # Loaded (unverified) registry cannot back a "superior" claim
    with pytest.raises(ClaimError) as exc1:
        ReportGuard([rec], registry=loaded_reg).render(
            "Superior held-out capture: {{record:ac_rec.metrics.capture}}"
        )
    assert exc1.value.code == "claim.report_overstated"

    # Once reverified, rendering succeeds
    loaded_reg.reverify()
    ok = ReportGuard([rec], registry=loaded_reg).render(
        "Superior verified held-out capture: {{record:ac_rec.metrics.capture}}"
    )
    assert "0.925" in ok.text

    # Deserialized LedgerRecord demotes Status.checked -> Status.heuristic
    demoted_rec = LedgerRecord.from_json(canonical_loads(canonical_dumps(rec.to_json())))
    assert demoted_rec.status is Status.heuristic
    with pytest.raises(ClaimError) as exc2:
        ReportGuard([demoted_rec]).render("Verified capture: {{record:ac_rec.metrics.capture}}")
    assert exc2.value.code == "claim.report_overstated"

    # Malformed placeholder refused
    with pytest.raises(ClaimError) as exc3:
        ReportGuard([rec]).render("Malformed: {{record:ac_rec}}")
    assert exc3.value.code == "claim.report_missing_record"
