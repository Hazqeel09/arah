"""Tests for the evidence-gated capability registry & assumption revalidation (CLAIM.1)."""

from __future__ import annotations

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.claim.registry import (
    AssumptionSpec,
    CapabilityEntry,
    CapabilityRegistry,
    CapabilityState,
    PromotionRecord,
    plan_revalidation,
)
from arah.errors import ClaimError

CFG_1 = "1" * 64
CFG_2 = "2" * 64
ART_1 = "a" * 64
CTRL_1 = "b" * 64
FREEZE_1 = "c" * 64
ACT_DIG = "d" * 64
DOM_DIG = "e" * 64
HW_DIG = "f" * 64


def test_register_refuses_prevalidated_states() -> None:
    reg = CapabilityRegistry()
    entry = reg.register("quant_int4", CFG_1, CapabilityState.prototype)
    assert isinstance(entry, CapabilityEntry)
    assert entry.state is CapabilityState.prototype

    for forbidden in (
        CapabilityState.dev_validated,
        CapabilityState.independently_validated,
        CapabilityState.competitive,
        CapabilityState.superior,
    ):
        with pytest.raises(ClaimError) as exc_info:
            reg.register(f"bad_{forbidden.value}", CFG_1, forbidden)
        assert exc_info.value.code == "claim.registry_unverified"


def test_promotion_ladder_enforces_strict_evidence_gates() -> None:
    reg = CapabilityRegistry()
    reg.register("cap_a", CFG_1, CapabilityState.implemented_unvalidated)

    # dev_validated missing control_receipt_digests -> refused
    with pytest.raises(ClaimError) as exc1:
        reg.promote(
            PromotionRecord(
                capability="cap_a",
                target_state=CapabilityState.dev_validated,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(),
            )
        )
    assert exc1.value.code == "claim.registry_unverified"

    # dev_validated with artifact + control receipt -> succeeds
    e_dev = reg.promote(
        PromotionRecord(
            capability="cap_a",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    assert e_dev.state is CapabilityState.dev_validated

    # independently_validated missing benchmark_freeze_digest -> refused
    with pytest.raises(ClaimError) as exc2:
        reg.promote(
            PromotionRecord(
                capability="cap_a",
                target_state=CapabilityState.independently_validated,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
                benchmark_freeze_digest=None,
            )
        )
    assert exc2.value.code == "claim.registry_unverified"

    # independently_validated with freeze digest -> succeeds
    e_ind = reg.promote(
        PromotionRecord(
            capability="cap_a",
            target_state=CapabilityState.independently_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
        )
    )
    assert e_ind.state is CapabilityState.independently_validated

    # competitive with e_value below threshold (19.9 < 20.0) -> refused
    with pytest.raises(ClaimError) as exc3:
        reg.promote(
            PromotionRecord(
                capability="cap_a",
                target_state=CapabilityState.competitive,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
                benchmark_freeze_digest=FREEZE_1,
                benchmark_name="wsp12-bench-v1",
                e_value=19.9,
            )
        )
    assert exc3.value.code == "claim.registry_unverified"

    # superior missing benchmark_name -> refused
    with pytest.raises(ClaimError) as exc4:
        reg.promote(
            PromotionRecord(
                capability="cap_a",
                target_state=CapabilityState.superior,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
                benchmark_freeze_digest=FREEZE_1,
                benchmark_name=None,
                e_value=50.0,
            )
        )
    assert exc4.value.code == "claim.registry_unverified"

    # superior with full evidence -> succeeds
    e_sup = reg.promote(
        PromotionRecord(
            capability="cap_a",
            target_state=CapabilityState.superior,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="wsp12-bench-v1",
            e_value=50.0,
        )
    )
    assert e_sup.state is CapabilityState.superior
    assert len(e_sup.history) == 3


def test_promote_refuses_config_digest_mismatch() -> None:
    reg = CapabilityRegistry()
    reg.register("cap_cfg", CFG_1)
    with pytest.raises(ClaimError) as exc_info:
        reg.promote(
            PromotionRecord(
                capability="cap_cfg",
                target_state=CapabilityState.dev_validated,
                config_digest=CFG_2,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
            )
        )
    assert exc_info.value.code == "claim.config_mismatch"


def test_decay_on_config_change_and_evidence_invalidation() -> None:
    reg = CapabilityRegistry()
    reg.register("cap_decay", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_decay",
            target_state=CapabilityState.superior,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=30.0,
        )
    )

    # Config change decays superior -> implemented_unvalidated and records decayed_from
    decayed = reg.decay_on_change("cap_decay", new_config_digest=CFG_2)
    assert decayed.state is CapabilityState.implemented_unvalidated
    assert decayed.decayed_from is CapabilityState.superior
    assert decayed.config_digest == CFG_2

    # Evidence invalidation decays dev_validated -> implemented_unvalidated
    reg.register("cap_ev", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_ev",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    decayed_ev = reg.decay_on_change("cap_ev", invalidated_digests=(CTRL_1,))
    assert decayed_ev.state is CapabilityState.implemented_unvalidated
    assert decayed_ev.decayed_from is CapabilityState.dev_validated


def test_executable_assumptions_and_plan_revalidation() -> None:
    reg = CapabilityRegistry()
    a_act = AssumptionSpec(
        name="relu_activation",
        kind="activation_digest",
        digest=ACT_DIG,
        evidence_digests=(ART_1,),
    )
    a_dom = AssumptionSpec(
        name="unit_ball_domain",
        kind="input_domain_digest",
        digest=DOM_DIG,
        evidence_digests=(CTRL_1,),
    )
    a_hw = AssumptionSpec(
        name="bf16_cpu_env",
        kind="dtype_hardware_digest",
        digest=HW_DIG,
        evidence_digests=(FREEZE_1,),
    )
    reg.register("cap_x", CFG_1, assumptions=(a_act, a_dom))
    reg.register("cap_y", CFG_1, assumptions=(a_hw,))

    plan = reg.plan_revalidation([ACT_DIG])
    assert plan == plan_revalidation(reg, [ACT_DIG])
    assert plan.capabilities_to_revalidate == ("cap_x",)
    assert plan.capabilities_reusable == ("cap_y",)

    rx = plan.per_capability["cap_x"]
    assert rx.needs_revalidation is True
    assert rx.broken_assumptions == (a_act,)
    assert rx.valid_assumptions == (a_dom,)
    assert rx.invalidated_evidence_digests == (ART_1,)
    assert rx.reusable_evidence_digests == (CTRL_1,)

    ry = plan.per_capability["cap_y"]
    assert ry.needs_revalidation is False
    assert ry.valid_assumptions == (a_hw,)
    assert ry.broken_assumptions == ()


def test_registry_json_roundtrip_requires_reverify() -> None:
    reg = CapabilityRegistry()
    reg.register("cap_json", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_json",
            target_state=CapabilityState.competitive,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=25.0,
        )
    )
    payload = canonical_loads(canonical_dumps(reg.to_json()))
    loaded = CapabilityRegistry.from_json(payload)
    assert loaded.loaded_unverified is True
    assert loaded.get("cap_json").loaded_unverified is True

    # Reverify checks every historical gate
    assert loaded.reverify() is True
    assert loaded.loaded_unverified is False
    assert loaded.get("cap_json").loaded_unverified is False

    # Tampered JSON claiming superior with empty history fails reverify!
    tampered = canonical_loads(canonical_dumps(reg.to_json()))
    tampered["entries"]["cap_json"]["state"] = "superior"
    tampered["entries"]["cap_json"]["history"] = []
    loaded_bad = CapabilityRegistry.from_json(tampered)
    with pytest.raises(ClaimError) as exc_info:
        loaded_bad.reverify()
    assert exc_info.value.code == "claim.registry_unverified"


def test_registry_loaded_blocks_promote_and_checks_valid_digests() -> None:
    reg = CapabilityRegistry()
    reg.register("cap_v", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_v",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    loaded = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg.to_json())))
    # Promoting before reverify() must fail
    with pytest.raises(ClaimError) as exc1:
        loaded.promote(
            PromotionRecord(
                capability="cap_v",
                target_state=CapabilityState.independently_validated,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
                benchmark_freeze_digest=FREEZE_1,
            )
        )
    assert exc1.value.code == "claim.registry_unverified"

    # Reverify with missing valid_digests fails
    with pytest.raises(ClaimError) as exc2:
        loaded.reverify(valid_digests={ART_1})
    assert exc2.value.code == "claim.registry_unverified"

    # Reverify with full digest set passes
    assert loaded.reverify(valid_digests={ART_1, CTRL_1}) is True

    # Demotion / non-advancing promotion refused
    with pytest.raises(ClaimError) as exc3:
        loaded.promote(
            PromotionRecord(
                capability="cap_v",
                target_state=CapabilityState.dev_validated,
                config_digest=CFG_1,
                artifact_digests=(ART_1,),
                control_receipt_digests=(CTRL_1,),
            )
        )
    assert exc3.value.code == "claim.invalid_transition"


def test_decay_on_assumption_digest_invalidation_and_shared_evidence() -> None:
    reg = CapabilityRegistry()
    a1 = AssumptionSpec("act", "activation_digest", ACT_DIG, evidence_digests=(ART_1,))
    a2 = AssumptionSpec("dom", "input_domain_digest", DOM_DIG, evidence_digests=(ART_1, CTRL_1))
    reg.register("cap_shared", CFG_1, assumptions=(a1, a2))
    reg.promote(
        PromotionRecord(
            capability="cap_shared",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    # Shared evidence ART_1 tied to broken assumption a1 is invalidated, not reusable
    plan = reg.plan_revalidation([ACT_DIG])
    r = plan.per_capability["cap_shared"]
    assert ART_1 in r.invalidated_evidence_digests
    assert ART_1 not in r.reusable_evidence_digests
    assert CTRL_1 in r.reusable_evidence_digests

    decayed = reg.decay_on_change("cap_shared", invalidated_digests=(ACT_DIG,))
    assert decayed.state is CapabilityState.implemented_unvalidated
    assert decayed.decayed_from is CapabilityState.dev_validated
