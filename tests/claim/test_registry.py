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


def test_reverify_catches_tampered_evidence_benchmark_decayed_and_transitions() -> None:
    # HIGH #6: hardened reverify() checks
    reg = CapabilityRegistry()
    reg.register("cap_t", CFG_1)
    reg.promote(
        PromotionRecord(
            capability="cap_t",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    reg.promote(
        PromotionRecord(
            capability="cap_t",
            target_state=CapabilityState.competitive,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=30.0,
        )
    )
    base_json = canonical_loads(canonical_dumps(reg.to_json()))

    # 1. Emptied evidence_digests
    t1 = canonical_loads(canonical_dumps(base_json))
    t1["entries"]["cap_t"]["evidence_digests"] = []
    with pytest.raises(ClaimError) as e1:
        CapabilityRegistry.from_json(t1).reverify()
    assert e1.value.code == "claim.registry_unverified"

    # 2. Bogus benchmark_name
    t2 = canonical_loads(canonical_dumps(base_json))
    t2["entries"]["cap_t"]["benchmark_name"] = "forged-bench"
    with pytest.raises(ClaimError) as e2:
        CapabilityRegistry.from_json(t2).reverify()
    assert e2.value.code == "claim.registry_unverified"

    # 3. Bogus benchmark_freeze_digest
    t3 = canonical_loads(canonical_dumps(base_json))
    t3["entries"]["cap_t"]["benchmark_freeze_digest"] = "9" * 64
    with pytest.raises(ClaimError) as e3:
        CapabilityRegistry.from_json(t3).reverify()
    assert e3.value.code == "claim.registry_unverified"

    # 4. Non-None decayed_from on validated entry
    t4 = canonical_loads(canonical_dumps(base_json))
    t4["entries"]["cap_t"]["decayed_from"] = "superior"
    with pytest.raises(ClaimError) as e4:
        CapabilityRegistry.from_json(t4).reverify()
    assert e4.value.code == "claim.registry_unverified"

    # 5. Non-advancing history transitions under current config_digest
    t5 = canonical_loads(canonical_dumps(base_json))
    t5["entries"]["cap_t"]["history"] = [
        t5["entries"]["cap_t"]["history"][1],
        t5["entries"]["cap_t"]["history"][1],
    ]
    with pytest.raises(ClaimError) as e5:
        CapabilityRegistry.from_json(t5).reverify()
    assert e5.value.code == "claim.registry_unverified"

    # 6. Extra unverified digest in evidence_digests caught when valid_digests provided
    t6 = canonical_loads(canonical_dumps(base_json))
    t6["entries"]["cap_t"]["evidence_digests"].append("8" * 64)
    with pytest.raises(ClaimError) as e6:
        CapabilityRegistry.from_json(t6).reverify(valid_digests={ART_1, CTRL_1, FREEZE_1})
    assert e6.value.code == "claim.registry_unverified"


def test_assumption_evidence_digests_and_attach_assumption_hardening() -> None:
    # MEDIUM #12: invalidating spec.evidence_digests breaks assumption in both decay & plan
    extra_ev = "7" * 64
    reg = CapabilityRegistry()
    spec = AssumptionSpec(
        name="act_spec",
        kind="activation_digest",
        digest=ACT_DIG,
        evidence_digests=(extra_ev,),
    )
    reg.register("cap_a", CFG_1, assumptions=(spec,))
    reg.promote(
        PromotionRecord(
            capability="cap_a",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )

    plan = reg.plan_revalidation([extra_ev])
    assert plan.capabilities_to_revalidate == ("cap_a",)
    assert plan.per_capability["cap_a"].broken_assumptions == (spec,)
    assert extra_ev in plan.per_capability["cap_a"].invalidated_evidence_digests

    decayed = reg.decay_on_change("cap_a", invalidated_digests=(extra_ev,))
    assert decayed.state is CapabilityState.implemented_unvalidated
    assert decayed.decayed_from is CapabilityState.dev_validated

    # attach_assumption: refuses loaded_unverified and decays validated entries on add/change
    reg2 = CapabilityRegistry()
    reg2.register("cap_b", CFG_1, assumptions=(spec,))
    reg2.promote(
        PromotionRecord(
            capability="cap_b",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    loaded = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg2.to_json())))
    with pytest.raises(ClaimError) as exc_unv:
        loaded.attach_assumption("cap_b", AssumptionSpec("new_a", "kind", DOM_DIG))
    assert exc_unv.value.code == "claim.registry_unverified"

    # Adding a new assumption decays a validated entry
    after_add = reg2.attach_assumption("cap_b", AssumptionSpec("new_a", "kind", DOM_DIG))
    assert after_add.state is CapabilityState.implemented_unvalidated
    assert after_add.decayed_from is CapabilityState.dev_validated

    # Replacing an assumption with a different digest decays a validated entry
    reg2.promote(
        PromotionRecord(
            capability="cap_b",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    after_chg = reg2.attach_assumption("cap_b", AssumptionSpec("new_a", "kind", HW_DIG))
    assert after_chg.state is CapabilityState.implemented_unvalidated
    assert after_chg.decayed_from is CapabilityState.dev_validated


def test_registry_from_json_rejects_non_list_and_duplicate_assumptions() -> None:
    # MEDIUM #13
    with pytest.raises(ClaimError) as e1:
        AssumptionSpec.from_json(
            {
                "name": "a",
                "kind": "k",
                "digest": ACT_DIG,
                "description": "",
                "evidence_digests": "not-a-list",
            }
        )
    assert e1.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as e2:
        PromotionRecord.from_json(
            {
                "capability": "c",
                "target_state": "dev_validated",
                "config_digest": CFG_1,
                "artifact_digests": "not-a-list",
                "control_receipt_digests": [],
                "benchmark_freeze_digest": None,
                "benchmark_name": None,
                "e_value": None,
            }
        )
    assert e2.value.code == "claim.invalid"

    a_json = AssumptionSpec("dup", "kind", ACT_DIG).to_json()
    with pytest.raises(ClaimError) as e3:
        CapabilityEntry.from_json(
            {
                "capability": "c",
                "state": "prototype",
                "config_digest": CFG_1,
                "evidence_digests": "not-a-list",
                "benchmark_name": None,
                "benchmark_freeze_digest": None,
                "history": [],
                "decayed_from": None,
                "assumptions": [],
                "active_history_start": 0,
            }
        )
    assert e3.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as e4:
        CapabilityEntry.from_json(
            {
                "capability": "c",
                "state": "prototype",
                "config_digest": CFG_1,
                "evidence_digests": [],
                "benchmark_name": None,
                "benchmark_freeze_digest": None,
                "history": [],
                "decayed_from": None,
                "assumptions": [a_json, a_json],
                "active_history_start": 0,
            }
        )
    assert e4.value.code == "claim.invalid"


def test_same_config_decay_and_repromote_roundtrip_reverify() -> None:
    art_2 = "9" * 64
    ctrl_2 = "8" * 64

    # Flow 1: dev_validated(CFG_1, ART_1) -> decay_on_change(ART_1) -> dev_validated(CFG_1, art_2)
    reg1 = CapabilityRegistry()
    reg1.register("cap1", CFG_1)
    reg1.promote(
        PromotionRecord(
            capability="cap1",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    dec1 = reg1.decay_on_change("cap1", invalidated_digests=(ART_1,))
    assert dec1.state is CapabilityState.implemented_unvalidated
    assert dec1.active_history_start == 1
    rep1 = reg1.promote(
        PromotionRecord(
            capability="cap1",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(art_2,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    assert rep1.active_history_start == 1
    assert len(rep1.history) == 2
    loaded1 = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg1.to_json())))
    assert loaded1.reverify() is True
    assert loaded1.get("cap1").state is CapabilityState.dev_validated
    assert loaded1.get("cap1").active_history_start == 1

    # Flow 2: dev_validated(CFG_1) -> attach_assumption(new_spec) -> dev_validated(CFG_1)
    reg2 = CapabilityRegistry()
    reg2.register("cap2", CFG_1)
    reg2.promote(
        PromotionRecord(
            capability="cap2",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    dec2 = reg2.attach_assumption("cap2", AssumptionSpec("new_spec", "activation_digest", ACT_DIG))
    assert dec2.state is CapabilityState.implemented_unvalidated
    assert dec2.active_history_start == 1
    reg2.promote(
        PromotionRecord(
            capability="cap2",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(art_2,),
            control_receipt_digests=(ctrl_2,),
        )
    )
    loaded2 = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg2.to_json())))
    assert loaded2.reverify() is True
    assert loaded2.get("cap2").state is CapabilityState.dev_validated

    # Flow 3: independently_validated(CFG_1, FREEZE_1) -> decay_on_change(FREEZE_1) -> dev_validated
    reg3 = CapabilityRegistry()
    reg3.register("cap3", CFG_1)
    reg3.promote(
        PromotionRecord(
            capability="cap3",
            target_state=CapabilityState.independently_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
        )
    )
    dec3 = reg3.decay_on_change("cap3", invalidated_digests=(FREEZE_1,))
    assert dec3.state is CapabilityState.implemented_unvalidated
    assert dec3.benchmark_freeze_digest is None
    assert dec3.benchmark_name is None
    assert dec3.active_history_start == 1
    reg3.promote(
        PromotionRecord(
            capability="cap3",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
        )
    )
    loaded3 = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg3.to_json())))
    assert loaded3.reverify() is True
    assert loaded3.get("cap3").state is CapabilityState.dev_validated
    assert loaded3.get("cap3").benchmark_freeze_digest is None

    # Flow 4: attach_assumption decay on superior clears benchmark_name & benchmark_freeze_digest
    reg4 = CapabilityRegistry()
    reg4.register("cap4", CFG_1)
    reg4.promote(
        PromotionRecord(
            capability="cap4",
            target_state=CapabilityState.superior,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=50.0,
        )
    )
    dec4 = reg4.attach_assumption("cap4", AssumptionSpec("dom", "input_domain_digest", DOM_DIG))
    assert dec4.state is CapabilityState.implemented_unvalidated
    assert dec4.decayed_from is CapabilityState.superior
    assert dec4.benchmark_name is None
    assert dec4.benchmark_freeze_digest is None
    assert dec4.active_history_start == 1
    reg4.promote(
        PromotionRecord(
            capability="cap4",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_1,
            artifact_digests=(art_2,),
            control_receipt_digests=(ctrl_2,),
        )
    )
    loaded4 = CapabilityRegistry.from_json(canonical_loads(canonical_dumps(reg4.to_json())))
    assert loaded4.reverify() is True
    assert loaded4.get("cap4").benchmark_name is None
    assert loaded4.get("cap4").benchmark_freeze_digest is None

    # Tampered active_history_start cases must be rejected
    base_json = canonical_loads(canonical_dumps(reg1.to_json()))

    # a) active_history_start == len(history) -> empty active run on validated entry
    t_empty = canonical_loads(canonical_dumps(base_json))
    t_empty["entries"]["cap1"]["active_history_start"] = 2
    with pytest.raises(ClaimError) as e_empty:
        CapabilityRegistry.from_json(t_empty).reverify()
    assert e_empty.value.code == "claim.registry_unverified"

    # b) active_history_start rewound to 0 -> non-advancing (dev_validated -> dev_validated)
    t_rewind = canonical_loads(canonical_dumps(base_json))
    t_rewind["entries"]["cap1"]["active_history_start"] = 0
    with pytest.raises(ClaimError) as e_rewind:
        CapabilityRegistry.from_json(t_rewind).reverify()
    assert e_rewind.value.code == "claim.registry_unverified"

    # c) out-of-range or bool active_history_start rejected on from_json
    for bad_start in (-1, 3, True):
        t_oob = canonical_loads(canonical_dumps(base_json))
        t_oob["entries"]["cap1"]["active_history_start"] = bad_start
        with pytest.raises(ClaimError) as e_oob:
            CapabilityRegistry.from_json(t_oob)
        assert e_oob.value.code == "claim.invalid"


def test_registry_float_validators_huge_int_overflow() -> None:
    # LOW-2: huge Python int (10**400) raises ClaimError(code="claim.overflow"), not OverflowError
    with pytest.raises(ClaimError) as e1:
        PromotionRecord(
            capability="cap_ov",
            target_state=CapabilityState.competitive,
            config_digest=CFG_1,
            artifact_digests=(ART_1,),
            control_receipt_digests=(CTRL_1,),
            benchmark_freeze_digest=FREEZE_1,
            benchmark_name="bench-v1",
            e_value=10**400,  # type: ignore[arg-type]
        )
    assert e1.value.code == "claim.overflow"

    with pytest.raises(ClaimError) as e2:
        CapabilityRegistry(min_e_value=10**400)  # type: ignore[arg-type]
    assert e2.value.code == "claim.overflow"
