"""Tests for artifact-bound claims (CLAIM.3 & EVAL.21)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claim.artifact import (
    ArtifactClaim,
    bind_artifact_claim,
    verify_artifact_claim,
)
from arah.claims import Claim, Exactness, Status
from arah.errors import ClaimError
from arah.reach import ReachReport

CFG_A = "a" * 64
CFG_B = "b" * 64
INPUTS_DIGEST = "1" * 64
RECEIPT_OK = "c" * 64
RECEIPT_ALT = "d" * 64


def _passing_receipts(
    controls: tuple[str, ...] = ("matched_random",),
    *,
    config_digest: str = CFG_A,
    receipt_digest: str = RECEIPT_OK,
) -> dict[str, dict[str, object]]:
    return {
        ctrl: {
            "passed": True,
            "receipt_digest": receipt_digest,
            "config_digest": config_digest,
        }
        for ctrl in controls
    }


def _sample_artifact() -> dict[str, object]:
    return {
        "metrics": {
            "capture_fraction": 0.9125,
            "latency_ms": 4.5,
            "arms": [
                {"name": "candidate", "score": 0.875},
                {"name": "matched_random", "score": 0.5},
            ],
        },
        "meta": {"tier": "dev"},
    }


def _sample_reach() -> ReachReport:
    return ReachReport(
        reached=("layer1.weight", "layer2.weight"),
        read_without_effect=("layer3.bias",),
        never_read=("unused.weight", "dead_head.weight"),
        inputs_digest=INPUTS_DIGEST,
    )


def test_bind_extracts_value_and_digest_strictly() -> None:
    payload = _sample_artifact()
    receipts = _passing_receipts()
    ac = bind_artifact_claim(
        "c1",
        "Capture fraction exceeds baseline",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
        reach_report=_sample_reach(),
        shipped_config_digest=CFG_A,
        control_receipts=receipts,
    )
    assert ac.claim_id == "c1"
    assert ac.observed_value == 0.9125
    assert ac.artifact_digest == canonical_digest(payload)
    assert ac.field_path == "metrics.capture_fraction"
    assert ac.config_digest == CFG_A
    assert ac.claim.status is Status.checked
    assert verify_artifact_claim(
        ac,
        payload,
        shipped_config_digest=CFG_A,
        reach_report=_sample_reach(),
        control_receipts=receipts,
    )


def test_bind_supports_list_index_in_field_path() -> None:
    payload = _sample_artifact()
    receipts = _passing_receipts()
    ac = bind_artifact_claim(
        "c_arm0",
        "Candidate arm score",
        payload,
        "metrics.arms.0.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=receipts,
    )
    assert ac.observed_value == 0.875
    assert ac.claim.status is Status.checked
    assert verify_artifact_claim(ac, payload, control_receipts=receipts)


def test_bind_missing_field_refused() -> None:
    payload = _sample_artifact()
    with pytest.raises(ClaimError) as exc_info:
        bind_artifact_claim(
            "c_missing",
            "Missing metric",
            payload,
            "metrics.nonexistent",
            config_digest=CFG_A,
        )
    assert exc_info.value.code == "claim.missing_field"

    with pytest.raises(ClaimError) as exc_info2:
        bind_artifact_claim(
            "c_oob",
            "Out of bounds index",
            payload,
            "metrics.arms.9.score",
            config_digest=CFG_A,
        )
    assert exc_info2.value.code == "claim.missing_field"


def test_bind_unreached_weight_refused() -> None:
    payload = _sample_artifact()
    with pytest.raises(ClaimError) as exc_info:
        bind_artifact_claim(
            "c_dead",
            "Cites never-read weight",
            payload,
            "metrics.capture_fraction",
            config_digest=CFG_A,
            cited_weights=("layer1.weight", "unused.weight"),
            reach_report=_sample_reach(),
        )
    assert exc_info.value.code == "claim.unreached"


def test_bind_config_mismatch_refuses_carryover() -> None:
    payload = _sample_artifact()
    with pytest.raises(ClaimError) as exc_info:
        bind_artifact_claim(
            "c_cfg",
            "Carryover from old config",
            payload,
            "metrics.capture_fraction",
            config_digest=CFG_A,
            shipped_config_digest=CFG_B,
        )
    assert exc_info.value.code == "claim.config_mismatch"


def test_bind_missing_required_controls_stays_heuristic() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_heur",
        "Missing oracle arm control",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random", "oracle_arm"),
        controls_present=("matched_random",),
    )
    assert ac.claim.status is Status.heuristic
    assert verify_artifact_claim(ac, payload)


def test_bind_empty_required_controls_cannot_promote_to_checked() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_noctrl",
        "No required controls specified",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=(),
        controls_present=(),
    )
    assert ac.claim.status is Status.heuristic


def test_bind_failing_control_receipt_prevents_promotion() -> None:
    payload = _sample_artifact()
    ac_fail = bind_artifact_claim(
        "c_fail_rcpt",
        "Control receipt failed",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts={"matched_random": {"passed": False, "receipt_digest": RECEIPT_OK}},
    )
    assert ac_fail.claim.status is Status.heuristic

    ac_pass = bind_artifact_claim(
        "c_pass_rcpt",
        "Control receipt passed",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts={
            "matched_random": {
                "passed": True,
                "receipt_digest": RECEIPT_OK,
                "config_digest": CFG_A,
            }
        },
    )
    assert ac_pass.claim.status is Status.checked


def test_bind_control_receipt_config_mismatch_blocks_promotion() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_rcpt_cfg",
        "Receipt from wrong config",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts={
            "matched_random": {
                "passed": True,
                "receipt_digest": RECEIPT_OK,
                "config_digest": CFG_B,
            }
        },
    )
    assert ac.claim.status is Status.heuristic


def test_bind_approximate_requires_positive_error_bound() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_approx",
        "Approximate capture",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        exactness=Exactness.approximate,
        error_bound=0.01,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=_passing_receipts(),
    )
    assert ac.claim.exactness is Exactness.approximate
    assert ac.claim.error_bound == 0.01
    assert ac.claim.status is Status.checked

    with pytest.raises(ClaimError):
        bind_artifact_claim(
            "c_approx_bad",
            "Missing error bound",
            payload,
            "metrics.capture_fraction",
            config_digest=CFG_A,
            exactness=Exactness.approximate,
        )


def test_adversarial_cannot_directly_construct_or_replace_artifact_claim() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_real",
        "Bound claim",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    # Direct construction with hand-typed observed_value must fail
    with pytest.raises(ClaimError) as exc_info:
        ArtifactClaim(
            claim_id="forged",
            statement="Hand-typed metric",
            artifact_digest=canonical_digest(payload),
            field_path="metrics.capture_fraction",
            observed_value=0.9999,
            config_digest=CFG_A,
            controls_present=("matched_random",),
            required_controls=("matched_random",),
            cited_weights=(),
            claim=Claim("Hand-typed metric", Exactness.empirical, Status.heuristic, None),
        )
    assert exc_info.value.code == "claim.direct_construction"

    # dataclasses.replace tampering must also fail
    with pytest.raises(ClaimError) as exc_info2:
        dataclasses.replace(ac, observed_value=0.9999)
    assert exc_info2.value.code == "claim.direct_construction"


def test_verify_detects_payload_tampering_and_config_or_reach_violation() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_ver",
        "Bound capture",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
    )

    # Mutate payload after binding -> verify must detect digest mismatch
    tampered = _sample_artifact()
    assert isinstance(tampered["metrics"], dict)
    tampered["metrics"]["capture_fraction"] = 0.9999
    with pytest.raises(ClaimError) as exc_info:
        verify_artifact_claim(ac, tampered)
    assert exc_info.value.code == "claim.digest_mismatch"

    # Config mismatch on verification
    with pytest.raises(ClaimError) as exc_info2:
        verify_artifact_claim(ac, payload, shipped_config_digest=CFG_B)
    assert exc_info2.value.code == "claim.config_mismatch"

    # Reach violation on verification
    bad_reach = ReachReport(
        reached=(),
        read_without_effect=(),
        never_read=("layer1.weight",),
        inputs_digest=INPUTS_DIGEST,
    )
    with pytest.raises(ClaimError) as exc_info3:
        verify_artifact_claim(ac, payload, reach_report=bad_reach)
    assert exc_info3.value.code == "claim.unreached"


def test_artifact_claim_json_roundtrip_demotes_checked_status() -> None:
    payload = _sample_artifact()
    receipts = _passing_receipts()
    ac = bind_artifact_claim(
        "c_json",
        "Bound capture",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
        control_receipts=receipts,
    )
    assert ac.claim.status is Status.checked
    text = canonical_dumps(ac.to_json())
    loaded = ArtifactClaim.from_json(canonical_loads(text))
    assert loaded.claim_id == ac.claim_id
    assert loaded.observed_value == ac.observed_value
    assert loaded.artifact_digest == ac.artifact_digest
    # Loaded claim must NEVER trust serialized checked status
    assert loaded.claim.status is Status.heuristic
    # Re-verification against original payload still succeeds
    assert verify_artifact_claim(
        loaded, payload, shipped_config_digest=CFG_A, control_receipts=receipts
    )


def test_bind_refuses_nonfinite_metric_and_invalid_inputs() -> None:
    with pytest.raises(ClaimError) as exc_info:
        bind_artifact_claim(
            "c_nan",
            "NaN metric",
            {"metrics": {"val": float("nan")}},
            "metrics.val",
            config_digest=CFG_A,
        )
    assert exc_info.value.code == "claim.nonfinite"

    with pytest.raises(ClaimError):
        bind_artifact_claim(
            "c_bad_cfg",
            "Bad config digest",
            _sample_artifact(),
            "metrics.capture_fraction",
            config_digest="not-hex",
        )

    with pytest.raises(ClaimError):
        bind_artifact_claim(
            "c_bad_path",
            "Empty segment path",
            _sample_artifact(),
            "metrics..capture_fraction",
            config_digest=CFG_A,
        )


def test_off_posix_lazy_import_and_no_eager_store() -> None:
    code = """
import sys
sys.modules["fcntl"] = None
import arah.claim as claim
assert "arah.store" not in sys.modules
assert "arah.claim.artifact" not in sys.modules
assert "arah.claim.two_layer" not in sys.modules
_ = claim.bind_artifact_claim
_ = claim.certify_claim_family
_ = claim.CapabilityRegistry
_ = claim.ReportGuard
_ = claim.TwoLayerClaim
assert "arah.store" not in sys.modules
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "OK"


def test_observed_container_is_deeply_immutable() -> None:
    payload: dict[str, object] = {"metrics": {"per_class": [0.9, 0.8], "nested": {"k": 1.0}}}
    ac = bind_artifact_claim(
        "c_list",
        "Per-class capture",
        payload,
        "metrics",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=_passing_receipts(),
    )
    # Mutating original payload does not mutate ac.observed_value
    assert isinstance(payload["metrics"], dict)
    payload["metrics"]["per_class"].append(0.99)  # type: ignore[union-attr]
    assert ac.observed_value["per_class"] == (0.9, 0.8)

    # Post-bind in-place mutation of ac.observed_value is impossible
    with pytest.raises(TypeError):
        ac.observed_value["nested"]["k"] = 999.0
    with pytest.raises(AttributeError):
        ac.observed_value["per_class"].append(999.0)


def test_embedded_control_receipts_and_verify_control_mismatch() -> None:
    payload = {
        "metrics": {"score": 0.9},
        "control_receipts": {"matched_random": {"passed": False}},
    }
    ac = bind_artifact_claim(
        "c_emb_fail",
        "Embedded failing receipt",
        payload,
        "metrics.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    assert ac.claim.status is Status.heuristic

    # Missing receipts (control_receipts=None and no embedded mapping) must stay heuristic
    no_rcpt_payload = {"metrics": {"score": 0.9}}
    ac_no_rcpt = bind_artifact_claim(
        "c_no_rcpt",
        "No receipt provided",
        no_rcpt_payload,
        "metrics.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    assert ac_no_rcpt.claim.status is Status.heuristic

    # Non-mapping embedded control_receipts must raise claim.invalid_receipts (never fall back!)
    for bad_rcpt in ("passed", ["matched_random"], True, None):
        with pytest.raises(ClaimError) as exc_bad:
            bind_artifact_claim(
                "c_bad_emb",
                "Malformed embedded receipts",
                {"metrics": {"score": 0.9}, "control_receipts": bad_rcpt},
                "metrics.score",
                config_digest=CFG_A,
                required_controls=("matched_random",),
                controls_present=("matched_random",),
            )
        assert exc_bad.value.code == "claim.invalid_receipts"

    # Passing receipts promote to checked, and verify checks receipt_digests against binding_ev
    receipts = _passing_receipts()
    ac_ok = bind_artifact_claim(
        "c_ok",
        "Passing claim",
        no_rcpt_payload,
        "metrics.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=receipts,
    )
    assert ac_ok.claim.status is Status.checked
    assert verify_artifact_claim(ac_ok, no_rcpt_payload, control_receipts=receipts)

    # Failing receipt at verify time -> claim.control_mismatch
    with pytest.raises(ClaimError) as exc_fail:
        verify_artifact_claim(
            ac_ok,
            no_rcpt_payload,
            control_receipts={"matched_random": {"passed": False}},
        )
    assert exc_fail.value.code == "claim.control_mismatch"

    # Swapped passing receipt with different digest -> claim.control_mismatch
    with pytest.raises(ClaimError) as exc_swap:
        verify_artifact_claim(
            ac_ok,
            no_rcpt_payload,
            control_receipts=_passing_receipts(receipt_digest=RECEIPT_ALT),
        )
    assert exc_swap.value.code == "claim.control_mismatch"

    # Embedded passing receipt verified automatically when control_receipts=None
    emb_ok_payload = {
        "metrics": {"score": 0.9},
        "control_receipts": _passing_receipts(),
    }
    ac_emb_ok = bind_artifact_claim(
        "c_emb_ok",
        "Embedded passing receipt",
        emb_ok_payload,
        "metrics.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    assert ac_emb_ok.claim.status is Status.checked
    assert verify_artifact_claim(ac_emb_ok, emb_ok_payload)


def test_from_json_rejects_nonfinite_and_verify_checks_binding_fields() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_f",
        "Bound claim",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
        control_receipts=_passing_receipts(),
    )
    # Tamper observed_value to NaN/Inf in JSON -> from_json must reject with claim.nonfinite
    for bad_float in (float("nan"), float("inf")):
        bad_json = ac.to_json()
        bad_json["observed_value"] = bad_float
        with pytest.raises(ClaimError) as exc_nf:
            ArtifactClaim.from_json(bad_json)
        assert exc_nf.value.code == "claim.nonfinite"

    # Tamper claim_id / cited_weights / controls_present / required_controls vs binding_ev
    for field_name, tampered_val in (
        ("claim_id", "other_id"),
        ("cited_weights", ["other.weight"]),
        ("controls_present", ["other_ctrl"]),
        ("required_controls", ["other_ctrl"]),
    ):
        tampered = ac.to_json()
        tampered[field_name] = tampered_val
        loaded = ArtifactClaim.from_json(tampered)
        with pytest.raises(ClaimError) as exc_tm:
            verify_artifact_claim(loaded, payload)
        assert exc_tm.value.code == "claim.value_mismatch"


def test_unicode_superscript_index_and_tied_weight_aliases() -> None:
    # MEDIUM #8: Unicode superscript '²' must raise claim.missing_field, not ValueError
    payload = _sample_artifact()
    with pytest.raises(ClaimError) as exc_u:
        bind_artifact_claim(
            "c_sup",
            "Unicode digit index",
            payload,
            "metrics.arms.².score",
            config_digest=CFG_A,
        )
    assert exc_u.value.code == "claim.missing_field"

    # MEDIUM #9: tied weight alias of a never_read weight is refused at bind and verify
    reach = ReachReport(
        reached=("layer1.weight",),
        read_without_effect=(),
        never_read=("embed.weight",),
        inputs_digest=INPUTS_DIGEST,
    )
    aliases = {"embed.weight": ("lm_head.weight",)}
    with pytest.raises(ClaimError) as exc_bind:
        bind_artifact_claim(
            "c_alias_bind",
            "Cites tied alias of never_read weight",
            payload,
            "metrics.capture_fraction",
            config_digest=CFG_A,
            cited_weights=("lm_head.weight",),
            reach_report=reach,
            aliases=aliases,
        )
    assert exc_bind.value.code == "claim.unreached"

    ac = bind_artifact_claim(
        "c_alias_ver",
        "Bound without reach then verified with aliases",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        cited_weights=("lm_head.weight",),
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=_passing_receipts(),
    )
    with pytest.raises(ClaimError) as exc_ver:
        verify_artifact_claim(ac, payload, reach_report=reach, aliases=aliases)
    assert exc_ver.value.code == "claim.unreached"


def test_claim_package_dir_returns_public_all_only() -> None:
    import arah.claim as claim_pkg

    assert dir(claim_pkg) == sorted(claim_pkg.__all__)
    assert "_LAZY_EXPORTS" not in dir(claim_pkg)
    assert "importlib" not in dir(claim_pkg)


def test_verify_loaded_claim_validates_control_receipt_digests_structure_without_receipts() -> None:
    # MEDIUM-3: tampered control_receipt_digests caught even when claim.status is demoted
    # to heuristic on from_json() and control_receipts=None.
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_tamper_rcpt",
        "Bound capture",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        control_receipts=_passing_receipts(),
    )
    assert ac.claim.status is Status.checked

    for bad_digests in (
        "not-a-mapping",
        None,
        {},
        {"wrong_control": RECEIPT_OK},
        {"matched_random": "not-hex64"},
        {"matched_random": "A" * 64},
        {"matched_random": RECEIPT_OK, "extra": RECEIPT_ALT},
    ):
        raw = canonical_loads(canonical_dumps(ac.to_json()))
        raw["claim"]["evidence"][0]["control_receipt_digests"] = bad_digests
        loaded = ArtifactClaim.from_json(raw)
        assert loaded.claim.status is Status.heuristic
        with pytest.raises(ClaimError) as exc_info:
            verify_artifact_claim(loaded, payload, control_receipts=None)
        assert exc_info.value.code == "claim.control_mismatch"
