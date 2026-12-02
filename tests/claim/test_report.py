"""Tests for ReportGuard, unlinked-number audit, overstatement audit & WSP-12 (CLAIM.2)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from arah._canonical import canonical_dumps, canonical_loads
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

    # Fresh-to-author verified by loaded ExposureLedger; held-out is NOT substantiated by eval-only
    rec_fresh_led = LedgerRecord.from_verified_claim(
        "f_led",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="fresh-to-author",
        exposure_receipt=ev_loaded,
    )
    assert rec_fresh_led.exposure_verified is True

    rec_ho_insufficient = LedgerRecord.from_verified_claim(
        "ho_insuff",
        _verified_checked_claim(),
        artifact_digest=ART_DIG,
        values={"score": 0.9},
        exposure_label="held-out",
        exposure_receipt=ev_loaded,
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


def test_report_guard_unlinked_number_exemptions_and_strict_enforcement() -> None:
    rec = _checked_record("r1", {"score": 0.925, "delta": 0.04})
    guard = ReportGuard([rec])

    # (a) Inline code spans, (b) {{literal:...}} escapes, and (c) version/arm/model/stage/wave IDs
    rendered = guard.render(
        "In v1.0 and v1.1 (Model-2, Arm 6, Stage 1, Wave 3), using `lr=1e-4` and "
        "``eps=0.01`` at {{literal:alpha=0.05}}, score is {{record:r1.score}} "
        "(delta {{record:r1.delta}}).",
        declared_claims=[
            "Model-2 in Wave 3 (v1.1) achieved {{record:r1.score}} at {{literal:alpha=0.05}}."
        ],
    )
    assert "0.925" in rendered.text
    assert "alpha=0.05" in rendered.text
    assert "{{literal:" not in rendered.text
    assert "`lr=1e-4`" in rendered.text
    assert "v1.0" in rendered.text
    assert "Model-2" in rendered.text
    assert "Arm 6" in rendered.text
    assert "Stage 1" in rendered.text
    assert "Wave 3" in rendered.text

    # Overstatement words CANNOT hide inside {{literal:...}}
    with pytest.raises(ClaimError) as exc_hide:
        guard.render("Score on {{literal:held-out}} split: {{record:r1.score}}")
    assert exc_hide.value.code == "claim.report_overstated"

    # Unlinked metrics next to exempted identifiers MUST STILL be caught!
    for leaky in (
        "Model-2 achieved 94.2% on probes.",
        "Arm 6: 0.95 without binding.",
        "Stage 1% regression observed.",
        "Model 0.95 without binding.",
        "Version 1.0% improvement over baseline.",
        "v1.0 achieved 95% on benchmark.",
        "Wave 3 = 95 on benchmark.",
        "Model-2 achieved 1.5x speedup.",
        "{{literal:alpha=0.05}} and unlinked 0.95 here.",
    ):
        with pytest.raises(ClaimError) as exc_leak:
            guard.render(leaky)
        assert exc_leak.value.code == "claim.report_unlinked", f"Failed to catch: {leaky!r}"
