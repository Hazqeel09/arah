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
    )
    assert ac.claim_id == "c1"
    assert ac.observed_value == 0.9125
    assert ac.artifact_digest == canonical_digest(payload)
    assert ac.field_path == "metrics.capture_fraction"
    assert ac.config_digest == CFG_A
    assert ac.claim.status is Status.checked
    assert verify_artifact_claim(
        ac, payload, shipped_config_digest=CFG_A, reach_report=_sample_reach()
    )


def test_bind_supports_list_index_in_field_path() -> None:
    payload = _sample_artifact()
    ac = bind_artifact_claim(
        "c_arm0",
        "Candidate arm score",
        payload,
        "metrics.arms.0.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    assert ac.observed_value == 0.875
    assert ac.claim.status is Status.checked
    assert verify_artifact_claim(ac, payload)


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
    ac = bind_artifact_claim(
        "c_json",
        "Bound capture",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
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
    assert verify_artifact_claim(loaded, payload, shipped_config_digest=CFG_A)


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


def test_mutating_observed_container_detected_on_verify() -> None:
    payload = {"metrics": {"per_class": [0.9, 0.8]}}
    ac = bind_artifact_claim(
        "c_list",
        "Per-class capture",
        payload,
        "metrics.per_class",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    # Mutating original payload does not mutate ac.observed_value
    payload["metrics"]["per_class"].append(0.99)
    assert ac.observed_value == [0.9, 0.8]

    # Mutating ac.observed_value in place is caught by verify_artifact_claim
    fresh_payload = {"metrics": {"per_class": [0.9, 0.8]}}
    ac.observed_value.append(999.0)
    with pytest.raises(ClaimError) as exc_info:
        verify_artifact_claim(ac, fresh_payload)
    assert exc_info.value.code == "claim.value_mismatch"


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

    ok_payload = {"metrics": {"score": 0.9}}
    ac_ok = bind_artifact_claim(
        "c_ok",
        "Passing claim",
        ok_payload,
        "metrics.score",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
    )
    assert ac_ok.claim.status is Status.checked
    with pytest.raises(ClaimError) as exc_info:
        verify_artifact_claim(
            ac_ok,
            ok_payload,
            control_receipts={"matched_random": {"passed": False}},
        )
    assert exc_info.value.code == "claim.control_mismatch"
