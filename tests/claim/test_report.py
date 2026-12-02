"""Tests for ReportGuard, unlinked-number audit, overstatement audit & WSP-12 (CLAIM.2)."""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
from pathlib import Path

import pytest

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claim.artifact import bind_artifact_claim
from arah.claim.certify import FamilyCertItem, certify_claim_family
from arah.claim.registry import CapabilityRegistry, CapabilityState, PromotionRecord
from arah.claim.report import (
    WSP12_REQUIRED_ITEMS,
    LedgerRecord,
    RenderedReport,
    ReportGuard,
    wsp12_checklist,
)
from arah.claim.two_layer import FloatLayer, TwoLayerClaim, certify_real_layer
from arah.claims import Claim, Status
from arah.errors import ClaimError
from arah.eval.contracts import HardwareEnv
from arah.reach import ReachReport

ART_DIG = "a" * 64
CFG_1 = "1" * 64
CTRL_1 = "2" * 64
FREEZE_1 = "3" * 64
INPUTS_DIG = "4" * 64
RECEIPT_OK = "c" * 64


def _passing_receipts() -> dict[str, dict[str, object]]:
    return {
        "matched_random": {
            "passed": True,
            "receipt_digest": RECEIPT_OK,
            "config_digest": CFG_1,
        }
    }


def _verified_checked_claim(statement: str = "Verified claim") -> Claim:
    res = certify_claim_family([FamilyCertItem("c_v", statement, e_value=100.0)], alpha=0.05)
    c = res.claims["c_v"]
    assert c.status is Status.checked
    return c


def _verified_formal_two_layer(claim_id: str = "tlc_f") -> TwoLayerClaim:
    artifact = {
        "theorem_ref": "Formal.Stats.WeightPerturb.schur_spectral_bound",
        "checker": "lean4",
        "passed": True,
        "source_digest": ART_DIG,
    }
    rl = certify_real_layer(
        "Formal spectral bound over R",
        "Formal.Stats.WeightPerturb.schur_spectral_bound",
        artifact,
    )
    fl = FloatLayer(
        bounded_quantity="logit_drift",
        norm="linf",
        input_domain="||x||_2 <= 1",
        method="schur_spectral_upper",
        dtype="float64",
        hardware_env=HardwareEnv.capture("cpu"),
    )
    return TwoLayerClaim(claim_id=claim_id, real_layer=rl, float_layer=fl)


def _registry_with_state(
    capability: str,
    target_state: CapabilityState,
) -> CapabilityRegistry:
    reg = CapabilityRegistry()
    reg.register(capability, CFG_1)
    if target_state.rank >= CapabilityState.dev_validated.rank:
        reg.promote(
            PromotionRecord(
                capability=capability,
                target_state=target_state,
                config_digest=CFG_1,
                artifact_digests=(ART_DIG,),
                control_receipt_digests=(CTRL_1,),
                benchmark_freeze_digest=(
                    FREEZE_1
                    if target_state.rank >= CapabilityState.independently_validated.rank
                    else None
                ),
                benchmark_name=(
                    "bench-v1" if target_state.rank >= CapabilityState.competitive.rank else None
                ),
                e_value=40.0 if target_state.rank >= CapabilityState.competitive.rank else None,
            )
        )
    return reg


def _checked_record(
    record_id: str,
    values: dict[str, object],
    *,
    exposure_label: str = "dev",
    capability: str | None = None,
    capability_state: CapabilityState | None = None,
    registry: CapabilityRegistry | None = None,
    cited_weights: tuple[str, ...] = (),
) -> LedgerRecord:
    return LedgerRecord.from_verified_claim(
        record_id,
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values=values,
        exposure_label=exposure_label,
        capability=capability,
        capability_state=capability_state,
        registry=registry,
        cited_weights=cited_weights,
    )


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
    reg = _registry_with_state("cap_comp", CapabilityState.competitive)
    rec = _checked_record(
        "run1",
        {"metrics": {"capture_fraction": 0.9125, "speedup": 2.5}},
        exposure_label="held-out",
        capability="cap_comp",
        capability_state=CapabilityState.competitive,
        registry=reg,
    )
    guard = ReportGuard([rec], registry=reg)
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
        # HIGH #7 hardened unlinked number patterns:
        "Leading-dot score was .942 on test.",
        "Trailing-dot accuracy was 95. overall.",
        "Metric accuracy-0.95 without binding.",
        "Signed Unicode delta was \u22120.05 on probes.",
        "Latency was 0.42s on CPU.",
        "Peak memory was 3.2GiB during eval.",
        "Signal gain was 0.05dB over baseline.",
        "Improvement was 12.3pp on benchmark.",
        "Frequency reached 100Hz in trace.",
        "Step took 50us or 10ns per op.",
        "Disk footprint 1.5TB / 256MiB / 64KiB.",
        "Passed 9/10 tasks on eval.",
        "Accuracy: 95 on dev split.",
        "Error \u2264 5 and score \u2265 90 with speedup \u2248 3.",
        # MEDIUM-2: whitespace before %, SI-prefixed FLOPS/Hz, Unicode μs/µs
        "Accuracy reached 95 % on probes.",
        "Accuracy reached 95\u2009% on probes.",
        "Clock rate was 3.5GHz during run.",
        "Throughput reached 42.5TFLOPS on GPU.",
        "Sustained compute was 120GFLOPS on host.",
        "Sampling rate was 500MHz in profiler.",
        "Kernel latency was 15\u03bcs on average.",
        "Kernel latency was 15\u00b5s on average.",
    ],
)
def test_report_guard_refuses_unlinked_hand_typed_numbers(bad_text: str) -> None:
    rec = _checked_record("r1", {"score": 0.873})
    guard = ReportGuard([rec])
    with pytest.raises(ClaimError) as exc_info:
        guard.render(bad_text)
    assert exc_info.value.code == "claim.report_unlinked"

    # Also caught inside declared_claims even if template itself is clean
    with pytest.raises(ClaimError) as exc_info2:
        guard.render("Bound score: {{record:r1.score}}", declared_claims=[bad_text])
    assert exc_info2.value.code == "claim.report_unlinked"


def test_report_guard_allows_benign_identifiers_like_wsp12_fp16_c7_c8() -> None:
    rec = _checked_record("r1", {"score": 0.9})
    guard = ReportGuard([rec])
    rendered = guard.render(
        "Section 1 (WSP-12 C7/C8, fp16, bf16, int4, top-1): score is {{record:r1.score}}."
    )
    assert "0.9" in rendered.text


def test_report_guard_refuses_overstatement_on_exposure_status_and_capability() -> None:
    # 1. Writing "held-out" / "holdout" (and separator variants) on "fresh-to-author" and "dev"
    rec_fresh = _checked_record("fresh1", {"score": 0.9}, exposure_label="fresh-to-author")
    rec_dev_exp = _checked_record("dev1", {"score": 0.9}, exposure_label="dev")
    for prose in (
        "Held-out result: {{record:fresh1.score}}",
        "Held_out result: {{record:fresh1.score}}",
        "Held\u2013out result: {{record:fresh1.score}}",
        "Held\u2014out result: {{record:fresh1.score}}",
        "Heldout result: {{record:fresh1.score}}",
        "Holdout result: {{record:fresh1.score}}",
        "Hold-out result: {{record:fresh1.score}}",
        "Hold out result: {{record:fresh1.score}}",
        "Hold_out result: {{record:fresh1.score}}",
        "Hold\u2013out result: {{record:fresh1.score}}",
    ):
        with pytest.raises(ClaimError) as exc1:
            ReportGuard([rec_fresh]).render(prose)
        assert exc1.value.code == "claim.report_overstated"

    for prose in (
        "Holdout result: {{record:dev1.score}}",
        "Hold-out result: {{record:dev1.score}}",
        "Hold out result: {{record:dev1.score}}",
        "Hold_out result: {{record:dev1.score}}",
        "Hold\u2013out result: {{record:dev1.score}}",
    ):
        with pytest.raises(ClaimError) as exc1_dev:
            ReportGuard([rec_dev_exp]).render(prose)
        assert exc1_dev.value.code == "claim.report_overstated"

    # 2. Writing "sealed holdout" (and variants) when record is only "held-out"
    rec_ho = _checked_record("ho1", {"score": 0.9}, exposure_label="held-out")
    for prose in (
        "Sealed holdout result: {{record:ho1.score}}",
        "Sealed_hold_out result: {{record:ho1.score}}",
        "Sealed\u2013held\u2013out result: {{record:ho1.score}}",
    ):
        with pytest.raises(ClaimError) as exc2:
            ReportGuard([rec_ho]).render(prose)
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

    # 4. Writing "formal" / "proved" / "proven" / "proves" when record is only checked
    for prose in (
        "Formal proof gives {{record:ho1.score}}",
        "We proved the bound {{record:ho1.score}}",
        "This is proven with {{record:ho1.score}}",
        "Evidence proves {{record:ho1.score}}",
    ):
        with pytest.raises(ClaimError) as exc4:
            ReportGuard([rec_ho]).render(prose)
        assert exc4.value.code == "claim.report_overstated"

    # Formal TwoLayerClaim via from_verified_claim CAN back "formal" / "proven"
    formal_rec = LedgerRecord.from_verified_claim(
        "f1",
        _verified_formal_two_layer(),
        values={"bound": 0.01},
        exposure_label="held-out",
    )
    assert formal_rec.status is Status.formal
    ok_formal = ReportGuard([formal_rec]).render(
        "Formal theorem proven with bound {{record:f1.bound}}"
    )
    assert "0.01" in ok_formal.text

    # 5. "superiority", "competitiveness", "independently validated" variants
    reg_dev = _registry_with_state("cap_dev", CapabilityState.dev_validated)
    rec_dev = _checked_record("d_rec", {"score": 0.9}, capability="cap_dev", registry=reg_dev)
    for kw_prose in (
        "Independently validated score: {{record:d_rec.score}}",
        "Competitiveness shown by {{record:d_rec.score}}",
        "Superiority shown by {{record:d_rec.score}}",
    ):
        with pytest.raises(ClaimError) as exc_kw:
            ReportGuard([rec_dev], registry=reg_dev).render(kw_prose)
        assert exc_kw.value.code == "claim.report_overstated"

    # 6. Writing "superior" before and after registry decay
    reg = _registry_with_state("my_cap", CapabilityState.superior)
    rec_cap = _checked_record(
        "c1",
        {"score": 0.95},
        exposure_label="sealed-holdout",
        capability="my_cap",
        capability_state=CapabilityState.superior,
        registry=reg,
    )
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


def test_report_guard_no_capability_none_privilege_escalation() -> None:
    # HIGH #7: record with capability=None MUST NOT inherit unrelated superior state from registry
    reg = _registry_with_state("unrelated_cap", CapabilityState.superior)
    rec_unbound = _checked_record("u1", {"score": 0.5}, exposure_label="held-out")
    assert rec_unbound.capability is None
    assert rec_unbound.capability_state is None

    for prose in (
        "Superior result: {{record:u1.score}}",
        "Competitive result: {{record:u1.score}}",
        "Independently validated result: {{record:u1.score}}",
    ):
        with pytest.raises(ClaimError) as exc_esc:
            ReportGuard([rec_unbound], registry=reg).render(prose)
        assert exc_esc.value.code == "claim.report_overstated"

    # Empty cited records also cannot claim superior/competitive even with superior registry entry
    with pytest.raises(ClaimError) as exc_empty:
        ReportGuard([], registry=reg).render("Our method achieves superiority.")
    assert exc_empty.value.code == "claim.report_overstated"


def test_ledger_record_sealing_deep_freeze_and_finite_validation() -> None:
    # HIGH #4: direct construction cannot mint checked/formal or validated capability_state
    for bad_status in (Status.checked, Status.formal):
        with pytest.raises(ClaimError) as exc_st:
            LedgerRecord(
                record_id="forged",
                artifact_digest=ART_DIG,
                values={"score": 0.99},
                status=bad_status,
                exposure_label="held-out",
            )
        assert exc_st.value.code == "claim.unverified_record"

    for bad_cap_state in (
        CapabilityState.dev_validated,
        CapabilityState.independently_validated,
        CapabilityState.competitive,
        CapabilityState.superior,
    ):
        with pytest.raises(ClaimError) as exc_cs:
            LedgerRecord(
                record_id="forged_cap",
                artifact_digest=ART_DIG,
                values={"score": 0.99},
                status=Status.heuristic,
                exposure_label="dev",
                capability_state=bad_cap_state,
            )
        assert exc_cs.value.code == "claim.registry_unverified"

    # Verified record cannot be mutated via dataclasses.replace
    rec = _checked_record("r_ok", {"metrics": {"acc": 0.9, "per_seed": [0.89, 0.91]}})
    with pytest.raises(ClaimError) as exc_rep:
        dataclasses.replace(rec, values={"metrics": {"acc": 100.0}})
    assert exc_rep.value.code == "claim.unverified_record"

    # Deep-frozen values: nested dict/list mutation is impossible
    with pytest.raises(TypeError):
        rec.values["metrics"]["acc"] = 100.0
    with pytest.raises(AttributeError):
        rec.values["metrics"]["per_seed"].append(1.0)

    # Nested NaN/Inf rejected in LedgerRecord.__post_init__ and from_json
    for bad_vals in (
        {"metrics": {"acc": float("nan")}},
        {"metrics": {"per_seed": [0.9, float("inf")]}},
    ):
        with pytest.raises(ClaimError) as exc_nf:
            LedgerRecord(
                record_id="nf1",
                artifact_digest=ART_DIG,
                values=bad_vals,
                status=Status.heuristic,
                exposure_label="dev",
            )
        assert exc_nf.value.code == "claim.nonfinite"

    # MEDIUM #13: LedgerRecord.from_json rejects non-list cited_weights and demotes cap_state
    bad_json = rec.to_json()
    bad_json["cited_weights"] = "not-a-list"
    with pytest.raises(ClaimError) as exc_list:
        LedgerRecord.from_json(bad_json)
    assert exc_list.value.code == "claim.invalid"


def test_report_guard_refuses_withdrawn_and_unreached_weights_with_aliases() -> None:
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

    rec_dead = _checked_record("d1", {"score": 0.8}, cited_weights=("dead.weight",))
    reach = ReachReport(
        reached=("live.weight",),
        read_without_effect=(),
        never_read=("dead.weight",),
        inputs_digest=INPUTS_DIG,
    )
    with pytest.raises(ClaimError) as exc2:
        ReportGuard([rec_dead], reach_report=reach).render("Result: {{record:d1.score}}")
    assert exc2.value.code == "claim.unreached"

    # MEDIUM #9: ReportGuard expands never_read across tied aliases
    rec_alias = _checked_record("d2", {"score": 0.8}, cited_weights=("tied_dead.weight",))
    with pytest.raises(ClaimError) as exc3:
        ReportGuard(
            [rec_alias],
            reach_report=reach,
            aliases={"dead.weight": ("tied_dead.weight",)},
        ).render("Result: {{record:d2.score}}")
    assert exc3.value.code == "claim.unreached"


def test_wsp12_checklist_recursive_and_require_wsp12_gate() -> None:
    full = _full_wsp12_metadata()
    res = wsp12_checklist(full)
    assert res.passed is True
    assert set(res.present_items) == set(WSP12_REQUIRED_ITEMS)
    assert res.missing_items == ()

    # MEDIUM #14: empty/blank nested containers and bytes/bytearray count as missing
    for empty_val in (
        "",
        "   ",
        [""],
        [None, False],
        {"note": ""},
        {"inner": [None, "   ", float("nan")]},
        b"nonempty-bytes",
        bytearray(b"nonempty-bytes"),
        memoryview(b"   "),
        memoryview(b"nonempty-view"),
    ):
        bad_meta = dict(full)
        bad_meta["mechanical_baseline"] = empty_val
        r_bad = wsp12_checklist(bad_meta)
        assert r_bad.passed is False
        assert "mechanical_baseline" in r_bad.missing_items

    # Non-empty nested disclosures are accepted
    nested_ok = dict(full)
    nested_ok["mechanical_baseline"] = {"detail": ["", "WSP-12 C7 verified"]}
    assert wsp12_checklist(nested_ok).passed is True

    incomplete = dict(full)
    del incomplete["inference_only_baseline"]
    incomplete["mechanical_baseline"] = ""
    res_bad = wsp12_checklist(incomplete)
    assert res_bad.passed is False
    assert "inference_only_baseline" in res_bad.missing_items
    assert "mechanical_baseline" in res_bad.missing_items

    rec = _checked_record("r1", {"score": 0.9})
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
        control_receipts=_passing_receipts(),
    )
    reg = _registry_with_state("cap_s", CapabilityState.superior)

    # Without registry, from_artifact_claim refuses validated capability_state
    with pytest.raises(ClaimError) as exc_no_reg:
        LedgerRecord.from_artifact_claim(
            "ac_rec_bad",
            ac,
            exposure_label="held-out",
            capability="cap_s",
            capability_state=CapabilityState.superior,
        )
    assert exc_no_reg.value.code == "claim.registry_unverified"

    rec = LedgerRecord.from_artifact_claim(
        "ac_rec",
        ac,
        exposure_label="held-out",
        capability="cap_s",
        capability_state=CapabilityState.superior,
        registry=reg,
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

    # Deserialized LedgerRecord demotes Status.checked -> heuristic and capability_state -> unval
    demoted_rec = LedgerRecord.from_json(canonical_loads(canonical_dumps(rec.to_json())))
    assert demoted_rec.status is Status.heuristic
    assert demoted_rec.capability_state is CapabilityState.implemented_unvalidated
    with pytest.raises(ClaimError) as exc2:
        ReportGuard([demoted_rec]).render("Verified capture: {{record:ac_rec.metrics.capture}}")
    assert exc2.value.code == "claim.report_overstated"

    # Malformed placeholder refused
    with pytest.raises(ClaimError) as exc3:
        ReportGuard([rec]).render("Malformed: {{record:ac_rec}}")
    assert exc3.value.code == "claim.report_missing_record"


def test_ledger_record_exposure_receipt_verification_and_sealing(tmp_path: Path) -> None:
    from arah.donor import DonorExposure
    from arah.eval.panels import summarize_panel
    from arah.eval.tiers import HoldoutGuard
    from arah.meter import DatasetRef, ExposureLedger, item_digest

    # 1. Self-declared strong exposure labels WITHOUT receipt -> exposure_verified is False,
    #    while backwards-compatible exposure_label string is preserved!
    for strong in ("held-out", "fresh-to-author", "one-shot-sealed", "sealed-holdout"):
        rec = LedgerRecord.from_verified_claim(
            f"self_{strong}",
            _verified_checked_claim(),
            artifact_digest=ART_DIG,
            values={"score": 0.9},
            exposure_label=strong,
        )
        assert rec.exposure_label == strong
        assert rec.exposure_verified is False

    # Same on from_artifact_claim without receipt
    payload = {"metrics": {"acc": 0.91}}
    ac = bind_artifact_claim(
        "ac_exp",
        "Bound acc",
        payload,
        "metrics.acc",
        config_digest=CFG_1,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=_passing_receipts(),
    )
    rec_ac_unver = LedgerRecord.from_artifact_claim("ac_u", ac, exposure_label="held-out")
    assert rec_ac_unver.exposure_label == "held-out"
    assert rec_ac_unver.exposure_verified is False

    # 2. Direct construction cannot forge exposure_verified=True
    with pytest.raises(ClaimError) as exc_forge:
        LedgerRecord(
            record_id="forged_exp",
            artifact_digest=ART_DIG,
            values={"score": 0.9},
            status=Status.heuristic,
            exposure_label="held-out",
            exposure_verified=True,
        )
    assert exc_forge.value.code == "claim.unverified_record"

    # 3. Anchored HoldoutGuard (loaded ledger + donor provenance) substantiates held-out/sealed
    ho_items = [item_digest(f"ho-{i}".encode()) for i in range(10)]
    ho_ref = DatasetRef.of("ho_panel", "holdout", ho_items)
    ledger_path = tmp_path / "holdout.ledger.json"
    seed_led = ExposureLedger()
    seed_led.register(ho_ref, ho_items)
    anchor = seed_led.save(ledger_path)

    # 3a. Anchored without donor_exposure -> "fresh-to-author" (not held-out)
    loaded_fresh_only = ExposureLedger.load(ledger_path, digest=anchor)
    guard_fresh_only = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=loaded_fresh_only,
        higher_is_better=True,
        max_queries=1,
    )
    dec_fresh_only = guard_fresh_only.evaluate(0.91, config_digest=CFG_1)
    assert dec_fresh_only.exposure_label == "fresh-to-author"
    assert (
        LedgerRecord.from_artifact_claim(
            "ac_f_ok", ac, exposure_label="fresh-to-author", exposure_receipt=dec_fresh_only
        ).exposure_verified
        is True
    )
    assert (
        LedgerRecord.from_artifact_claim(
            "ac_f_too_high", ac, exposure_label="held-out", exposure_receipt=dec_fresh_only
        ).exposure_verified
        is False
    )

    # 3b. Fully anchored with donor provenance -> "held-out" (verifies held-out & sealed-holdout)
    loaded_led = ExposureLedger.load(ledger_path, digest=anchor)
    guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=loaded_led,
        ledger_target=ledger_path,
        higher_is_better=True,
        max_queries=1,
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    decision = guard.evaluate(0.91, config_digest=CFG_1)
    assert decision.exposure_label == "held-out"

    rec_verified = LedgerRecord.from_artifact_claim(
        "ac_v",
        ac,
        exposure_label="sealed-holdout",
        exposure_receipt=decision,
    )
    assert rec_verified.exposure_verified is True

    # Audit-mode HoldoutReceipt does NOT verify exposure
    audit_path = tmp_path / "audit.ledger.json"
    audit_seed = ExposureLedger()
    audit_seed.register(ho_ref, ho_items)
    audit_anchor = audit_seed.save(audit_path)
    audit_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger.load(audit_path, digest=audit_anchor),
        higher_is_better=True,
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    audit_guard.evaluate(0.91, config_digest=CFG_1, audit=True)
    rec_from_audit = LedgerRecord.from_verified_claim(
        "aud",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=audit_guard.history[0],
    )
    assert rec_from_audit.exposure_verified is False

    # Unanchored in-memory HoldoutGuard emits session-unverified -> does NOT verify held-out
    mem_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger(),
        higher_is_better=True,
    )
    mem_dec = mem_guard.evaluate(0.91, config_digest=CFG_1)
    rec_mem = LedgerRecord.from_verified_claim(
        "mem",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=mem_dec,
    )
    assert rec_mem.exposure_verified is False

    # 4. Loaded ExposureLedger & PanelSummary receipts
    eval_items = [item_digest(f"ev-{i}".encode()) for i in range(40)]
    eval_ref = DatasetRef.of("eval_fresh", "evaluation", eval_items)
    eval_path = tmp_path / "eval.ledger.json"
    ev_seed = ExposureLedger()
    ev_seed.register(eval_ref, eval_items)
    ev_anchor = ev_seed.save(eval_path)
    ev_loaded = ExposureLedger.load(eval_path, digest=ev_anchor)

    # Fresh-to-author verified by loaded ExposureLedger WITH explicit exposure_panel;
    # held-out is NOT substantiated by eval-only, and unbound ledger (exposure_panel=None) is False!
    rec_fresh_led_unbound = LedgerRecord.from_verified_claim(
        "f_led_unbound",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="fresh-to-author",
        exposure_receipt=ev_loaded,
    )
    assert rec_fresh_led_unbound.exposure_verified is False

    rec_fresh_led = LedgerRecord.from_verified_claim(
        "f_led",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="fresh-to-author",
        exposure_receipt=ev_loaded,
        exposure_panel=eval_ref,
    )
    assert rec_fresh_led.exposure_verified is True

    rec_ho_insufficient = LedgerRecord.from_verified_claim(
        "ho_insuff",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="held-out",
        exposure_receipt=ev_loaded,
        exposure_panel=eval_ref,
    )
    assert rec_ho_insufficient.exposure_verified is False

    # PanelSummary from loaded evaluation ledger substantiates fresh-to-author
    panel_sum = summarize_panel(
        [0.0] * 40,
        [1.0] * 40,
        dataset_ref=eval_ref,
        exposure_ledger=ev_loaded,
        min_power_n=10,
    )
    assert panel_sum.exposure_allows_generalization is True
    rec_panel = LedgerRecord.from_verified_claim(
        "p_rec",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="fresh-to-author",
        exposure_receipt=panel_sum,
    )
    assert rec_panel.exposure_verified is True

    # 5. ReportGuard(require_verified_exposure=True) refuses self-declared strong labels
    with pytest.raises(ClaimError) as exc_req:
        ReportGuard([rec_ac_unver]).render(
            "Held-out accuracy: {{record:ac_u.metrics.acc}}",
            require_verified_exposure=True,
        )
    assert exc_req.value.code == "claim.report_overstated"

    ok_ver = ReportGuard([rec_verified]).render(
        "Sealed holdout accuracy: {{record:ac_v.metrics.acc}}",
        require_verified_exposure=True,
    )
    assert "0.91" in ok_ver.text

    # 6. JSON round-trip accepts both 9-key and legacy 8-key payloads and ALWAYS demotes
    #    exposure_verified -> False
    raw9 = canonical_loads(canonical_dumps(rec_verified.to_json()))
    assert raw9["exposure_verified"] is True
    loaded9 = LedgerRecord.from_json(raw9)
    assert loaded9.exposure_verified is False

    # LOW 1: HoldoutDecision carries _panel_name, validates string exposure_panel, and
    # LedgerRecord.from_verified_claim requires matching config_digest or artifact_digest
    assert decision._panel_name == "ho_panel"
    # Unbound from_verified_claim (no config_digest, decision.artifact_digest is None) -> False!
    rec_unbound_dec = LedgerRecord.from_verified_claim(
        "ho_unbound_dec",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=decision,
    )
    assert rec_unbound_dec.exposure_verified is False

    # Bound via matching config_digest -> True!
    rec_cfg_bound = LedgerRecord.from_verified_claim(
        "ho_cfg_bound",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        config_digest=CFG_1,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=decision,
        exposure_panel="ho_panel",
    )
    assert rec_cfg_bound.exposure_verified is True

    # Mismatched string exposure_panel against HoldoutDecision._panel_name -> False!
    rec_wrong_panel = LedgerRecord.from_verified_claim(
        "ho_wrong_panel",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        config_digest=CFG_1,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=decision,
        exposure_panel="other_panel",
    )
    assert rec_wrong_panel.exposure_verified is False

    # Bound via matching artifact_digest on HoldoutDecision (even without config_digest) -> True!
    art_ok_path = tmp_path / "art_ok.jsonl"
    ao_seed = ExposureLedger()
    ao_seed.register(ho_ref, ho_items)
    ao_anchor = ao_seed.save(art_ok_path)
    ao_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger.load(art_ok_path, digest=ao_anchor),
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    dec_art_bound = ao_guard.evaluate(0.91, config_digest=CFG_1, artifact_digest=ART_DIG)
    rec_art_bound = LedgerRecord.from_verified_claim(
        "ho_art_bound",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.91},
        exposure_label="held-out",
        exposure_receipt=dec_art_bound,
        exposure_panel="ho_panel",
    )
    assert rec_art_bound.exposure_verified is True

    raw8 = dict(raw9)
    del raw8["exposure_verified"]
    loaded8 = LedgerRecord.from_json(raw8)
    assert loaded8.exposure_verified is False

    # Unsupported exposure_receipt type raises claim.invalid
    with pytest.raises(ClaimError) as exc_bad_rcpt:
        LedgerRecord.from_verified_claim(
            "bad_rcpt",
            _verified_checked_claim(),
            artifact_digest=ART_DIG,
            values={"score": 0.9},
            exposure_label="held-out",
            exposure_receipt={"fake": True},
        )
    assert exc_bad_rcpt.value.code == "claim.invalid"

    # H3: Forged / unsealed / mismatched receipts can NEVER stamp exposure_verified=True!
    from arah.eval.panels import PanelSummary
    from arah.eval.tiers import HoldoutDecision, HoldoutReceipt, certification_power
    from arah.meter import RoleLabel

    forged_decision = HoldoutDecision(
        passed=True,
        verdict="pass",
        threshold=0.8,
        n_items=10,
        power=certification_power(10),
        exposure_label="held-out",
        holdout_digest=ho_ref.items_digest,
        config_digest=CFG_1,
        receipt_digest="d" * 64,
        artifact_digest=ac.artifact_digest,
    )
    forged_receipt = HoldoutReceipt(
        query_index=0,
        decision=forged_decision,
        score_digest="e" * 64,
        ledger_head="f" * 64,
        role_label="held-out",
        panel_name="ho_panel",
        audit_mode=False,
    )
    forged_panel = PanelSummary(
        n_items=40,
        mean_baseline=0.0,
        mean_candidate=1.0,
        mean_delta=1.0,
        median_delta=1.0,
        deltas=(1.0,) * 40,
        item_ids=tuple(eval_items),
        n_positive=40,
        n_negative=0,
        n_zero=0,
        mean_driven_by=None,
        top_contributor_share=0.025,
        loo_sign_stable=True,
        loo_min_mean=1.0,
        loo_max_mean=1.0,
        floor=None,
        floor_violations=(),
        deflated_mean_delta_dist_free=None,
        deflated_mean_delta_subgaussian=None,
        exposure_label="held-out",
        can_claim_generalization=True,
        verdict="improved",
        min_power_n=10,
        exposed_items=0,
        effective_selection_k=1,
        exposure_allows_generalization=True,
        claimability_reason="claimable",
    )
    forged_role_label = RoleLabel(
        panel="ho_panel",
        label="held-out",
        role="holdout",
        ledger_digest="0" * 64,
        queries_total=0,
        exposed_items=0,
        provenance="loaded",
        anchored=True,
        anchor="0" * 64,
    )
    # Cloned/pickled/replaced copies of REAL sealed decision/receipt/panel also lose seal
    for lbl, bad_rcpt in (
        ("forged_decision", forged_decision),
        ("forged_receipt", forged_receipt),
        ("forged_panel", forged_panel),
        ("forged_role_label", forged_role_label),
        ("pickled_decision", pickle.loads(pickle.dumps(decision))),
        ("deepcopied_decision", copy.deepcopy(decision)),
        ("replaced_decision", dataclasses.replace(decision, threshold=0.80)),
        ("pickled_panel", pickle.loads(pickle.dumps(panel_sum))),
    ):
        rec_f = LedgerRecord.from_artifact_claim(
            f"f_{lbl}",
            ac,
            exposure_label="held-out" if "panel" not in lbl else "fresh-to-author",
            exposure_receipt=bad_rcpt,
        )
        assert rec_f.exposure_verified is False, f"accepted unsealed receipt: {lbl}"

    # H3 cryptographic claim binding: mismatched config_digest, mismatched artifact_digest,
    # or failed HoldoutDecision must NOT stamp exposure_verified=True!
    mismatch_path = tmp_path / "mismatch.jsonl"
    m_seed = ExposureLedger()
    m_seed.register(ho_ref, ho_items)
    m_anchor = m_seed.save(mismatch_path)
    m_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger.load(mismatch_path, digest=m_anchor),
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    dec_wrong_cfg = m_guard.evaluate(0.91, config_digest="9" * 64)
    assert (
        LedgerRecord.from_artifact_claim(
            "cfg_mis", ac, exposure_label="held-out", exposure_receipt=dec_wrong_cfg
        ).exposure_verified
        is False
    )

    art_path = tmp_path / "art_bind.jsonl"
    a_seed = ExposureLedger()
    a_seed.register(ho_ref, ho_items)
    a_anchor = a_seed.save(art_path)
    a_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger.load(art_path, digest=a_anchor),
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    dec_wrong_art = a_guard.evaluate(0.91, config_digest=CFG_1, artifact_digest="9" * 64)
    assert (
        LedgerRecord.from_artifact_claim(
            "art_mis", ac, exposure_label="held-out", exposure_receipt=dec_wrong_art
        ).exposure_verified
        is False
    )

    fail_path = tmp_path / "fail_bind.jsonl"
    f_seed = ExposureLedger()
    f_seed.register(ho_ref, ho_items)
    f_anchor = f_seed.save(fail_path)
    f_guard = HoldoutGuard(
        holdout_ref=ho_ref,
        item_ids=ho_items,
        threshold=0.80,
        ledger=ExposureLedger.load(fail_path, digest=f_anchor),
        donor_exposure=DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    dec_failed = f_guard.evaluate(0.40, config_digest=CFG_1, artifact_digest=ac.artifact_digest)
    assert dec_failed.passed is False
    assert (
        LedgerRecord.from_artifact_claim(
            "fail_ho", ac, exposure_label="held-out", exposure_receipt=dec_failed
        ).exposure_verified
        is False
    )

    # Tainted ledger with an unrelated unexposed dummy panel cannot verify tainted panel!
    taint_path = tmp_path / "tainted_dummy.jsonl"
    dummy_items = [item_digest(f"dum-{i}".encode()) for i in range(4)]
    dummy_ref = DatasetRef.of("dummy_ho", "holdout", dummy_items)
    t_seed = ExposureLedger()
    t_seed.register(eval_ref, eval_items)
    t_seed.register(dummy_ref, dummy_items)
    t_seed.query(eval_ref, "peek", len(eval_items), kind="selection", unseal="test")
    t_seed.save(taint_path)
    t_loaded = ExposureLedger.load(taint_path)
    assert (
        LedgerRecord.from_verified_claim(
            "t_unbound",
            _verified_checked_claim(),
            artifact_digest=ART_DIG,
            values={"score": 0.9},
            exposure_label="fresh-to-author",
            exposure_receipt=t_loaded,
        ).exposure_verified
        is False
    )
    assert (
        LedgerRecord.from_verified_claim(
            "t_bound_tainted",
            _verified_checked_claim(),
            artifact_digest=ART_DIG,
            values={"score": 0.9},
            exposure_label="fresh-to-author",
            exposure_receipt=t_loaded,
            exposure_panel=eval_ref,
        ).exposure_verified
        is False
    )
    json.dumps(rec_verified.to_json(), allow_nan=False)


def test_report_guard_unlinked_number_exemptions_and_strict_enforcement() -> None:
    rec = _checked_record("r1", {"score": 0.925, "delta": 0.04})
    guard_default = ReportGuard([rec])

    # H2-1: Default allow_literal_escapes=False REJECTS {{literal:...}} escapes!
    with pytest.raises(ClaimError) as exc_lit_off:
        guard_default.render("At {{literal:alpha=0.05}}, score is {{record:r1.score}}.")
    assert exc_lit_off.value.code == "claim.report_unlinked"

    # Without {{literal:...}}, strict semver, doc refs, integer IDs & safe inline code work
    rendered_def = guard_default.render(
        "In v1.0, v0.1.0, Section 2.1, Table 3.2, Fig. 4.1 (Model-2, Arm 6, Stage 1, Wave 3, "
        "Task 4), using `lr=1e-4`, ``eps=0.01``, `--alpha=0.05`, `learning_rate=1e-4`, "
        "`src/arah/claim/report.py`, score is {{record:r1.score}} (delta {{record:r1.delta}})."
    )
    assert "0.925" in rendered_def.text
    assert rendered_def.literal_escapes == ()
    # M2-R2: exact v1 JSON keys & v1 report_digest preserved when zero literal escapes used
    def_json = rendered_def.to_json()
    assert "literal_escapes" not in def_json
    assert set(def_json) == {
        "text",
        "rendered_bindings",
        "cited_record_ids",
        "report_digest",
        "wsp12",
    }
    expected_v1_digest = canonical_digest(
        {
            "text": rendered_def.text,
            "declared_claims": [],
            "rendered_bindings": def_json["rendered_bindings"],
            "cited_record_ids": list(rendered_def.cited_record_ids),
            "wsp12": None,
        }
    )
    assert rendered_def.report_digest == expected_v1_digest
    json.dumps(def_json, allow_nan=False)

    # Opt-in allow_literal_escapes=True permits audited hyperparameter tokens and records them!
    guard = ReportGuard([rec], allow_literal_escapes=True)
    rendered = guard.render(
        "In v1.0 and v1.1 (Model-2, Arm 6, Stage 1, Wave 3), using `lr=1e-4` and "
        "``eps=0.01`` at {{literal:alpha=0.05}}, score is {{record:r1.score}} "
        "(delta {{record:r1.delta}}).",
        declared_claims=[
            "Model-2 in Wave 3 (v1.1) achieved {{record:r1.score}} at {{literal:seed=42}}."
        ],
    )
    assert "0.925" in rendered.text
    assert "alpha=0.05" in rendered.text
    assert "{{literal:" not in rendered.text
    assert rendered.literal_escapes == ("alpha=0.05", "seed=42")
    assert rendered.to_json()["literal_escapes"] == ["alpha=0.05", "seed=42"]
    json.dumps(rendered.to_json(), allow_nan=False)

    # Overstatement words CANNOT hide inside {{literal:...}} even with allow_literal_escapes=True
    with pytest.raises(ClaimError) as exc_hide:
        guard.render("Score on {{literal:held-out}} split: {{record:r1.score}}")
    assert exc_hide.value.code == "claim.report_overstated"

    # H2-1: Disallowed content inside {{literal:...}} rejected even with allow_literal_escapes=True
    for bad_lit in (
        "{{literal:99.4%}} score: {{record:r1.score}}",
        "{{literal:99.4% accuracy}} score: {{record:r1.score}}",
        "{{literal:accuracy=0.994}} score: {{record:r1.score}}",
        "{{literal:auroc=0.998}} score: {{record:r1.score}}",
        "{{literal:f1=0.95}} score: {{record:r1.score}}",
        "{{literal:loss=0.12}} score: {{record:r1.score}}",
        "{{literal:rmse=0.04}} score: {{record:r1.score}}",
        "{{literal:12.5x}} score: {{record:r1.score}}",
        "{{literal:4.2ms}} score: {{record:r1.score}}",
        "{{literal:16gb}} score: {{record:r1.score}}",
        "{{literal:0.998}} score: {{record:r1.score}}",
        "{{literal:foo=12.5x}} score: {{record:r1.score}}",
        "{{literal:v0.994}} score: {{record:r1.score}}",
        "{{literal:multi word prose}} score: {{record:r1.score}}",
        # H3-R2: underscore compound & newly added metric words rejected inside {{literal:...}}
        "{{literal:pass_rate=99.4}} score: {{record:r1.score}}",
        "{{literal:win_rate=99.4}} score: {{record:r1.score}}",
        "{{literal:eval_pass_rate=99.4}} score: {{record:r1.score}}",
        "{{literal:exact_match=99.4}} score: {{record:r1.score}}",
        "{{literal:bleu=42.5}} score: {{record:r1.score}}",
        "{{literal:rouge=55.1}} score: {{record:r1.score}}",
        "{{literal:rouge1=55.1}} score: {{record:r1.score}}",
        "{{literal:mrr=0.88}} score: {{record:r1.score}}",
        "{{literal:ndcg=0.91}} score: {{record:r1.score}}",
        "{{literal:top1=99.4}} score: {{record:r1.score}}",
        "{{literal:top5=99.8}} score: {{record:r1.score}}",
        "{{literal:pts=99.4}} score: {{record:r1.score}}",
    ):
        with pytest.raises(ClaimError) as exc_bl:
            guard.render(bad_lit)
        assert exc_bl.value.code == "claim.report_unlinked", (
            f"Failed to reject literal: {bad_lit!r}"
        )

    # H2-2, H2-3, H2-4, H3-R2, M3-R2: Inline code smuggling, compound metric words,
    # identifier-prefixed decimals, letter-dot-decimals, & unit/metric suffixes caught!
    for leaky in (
        "Model-2 achieved 94.2% on probes.",
        "Arm 6: 0.95 without binding.",
        "Stage 1% regression observed.",
        "Model 0.95 without binding.",
        "Model 99.4 achieved strong gain.",
        "Task 95.2 outperformed baseline.",
        "Version 1.0% improvement over baseline.",
        "Version 0.994 improvement over baseline.",
        "v1.0 achieved 95% on benchmark.",
        "v0.994 achieved improvement.",
        "v99.4% accuracy on benchmark.",
        "v1.0% gain over baseline.",
        "v1.5x speedup over baseline.",
        "t4.2ms latency observed.",
        "Wave 3 = 95 on benchmark.",
        "Model-2 achieved 1.5x speedup.",
        "{{literal:alpha=0.05}} and unlinked 0.95 here.",
        "We achieved `99.4% accuracy` on eval.",
        "We achieved ``99.4% accuracy`` on eval.",
        "Score was `0.998 AUROC` on benchmark.",
        "Observed `12.5x speedup` on CPU.",
        "Reported `accuracy=0.994` without binding.",
        "Reported `auroc=0.998` without binding.",
        "Reported `v0.994` without binding.",
        # H3-R2: underscore compound metric names in inline code
        "Reported `pass_rate=99.4` without binding.",
        "Reported `win_rate=99.4` without binding.",
        "Reported `eval_pass_rate=99.4` without binding.",
        "Reported `exact_match=99.4` without binding.",
        "Reported `bleu=42.5` without binding.",
        "Reported `rouge=55.1` without binding.",
        "Reported `mrr=0.88` without binding.",
        "Reported `ndcg=0.91` without binding.",
        "Reported `top1=99.4` without binding.",
        "Reported `top5=99.8` without binding.",
        "Reported `pts=99.4` without binding.",
        # M3-R2: identifier-prefixed decimals, letter-dot-decimals, unit/metric suffixes
        "Observed f1_0.994 on test.",
        "Observed `top1_99.4` on test.",
        "Observed top1_99.4 on test.",
        "Observed r2_0.985 on test.",
        "Observed acc1_0.994 on test.",
        "Observed v0.994a on test.",
        "Observed acc.994 on test.",
        "Observed a.994 on test.",
        "Observed `a.994` on test.",
        "Observed 0.994auc on test.",
        "Observed 0.994f1 on test.",
        "Observed 99.4pts on test.",
        "Observed 95pts on test.",
        "Observed 95auc on test.",
    ):
        with pytest.raises(ClaimError) as exc_leak:
            guard.render(leaky)
        assert exc_leak.value.code == "claim.report_unlinked", f"Failed to catch: {leaky!r}"
