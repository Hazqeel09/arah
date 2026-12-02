"""Tests for boolean check_artifact_claim helper alongside strict verify_artifact_claim."""

from __future__ import annotations

import pytest

from arah.claim.artifact import (
    bind_artifact_claim,
    check_artifact_claim,
    verify_artifact_claim,
)
from arah.errors import ClaimError
from arah.reach import ReachReport

CFG_A = "a" * 64
CFG_B = "b" * 64
INPUTS_DIGEST = "1" * 64
RECEIPT_OK = "c" * 64
RECEIPT_ALT = "d" * 64


def _passing_receipts(receipt_digest: str = RECEIPT_OK) -> dict[str, dict[str, object]]:
    return {
        "matched_random": {
            "passed": True,
            "receipt_digest": receipt_digest,
            "config_digest": CFG_A,
        }
    }


def _sample_payload() -> dict[str, object]:
    return {
        "metrics": {
            "capture_fraction": 0.9125,
            "latency_ms": 4.25,
        }
    }


def test_check_artifact_claim_returns_bool_without_raising_on_tamper_or_mismatch() -> None:
    payload = _sample_payload()
    receipts = _passing_receipts()
    ac = bind_artifact_claim(
        "c_check_ok",
        "Capture fraction bound to artifact",
        payload,
        "metrics.capture_fraction",
        config_digest=CFG_A,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("layer1.weight",),
        control_receipts=receipts,
    )

    assert (
        check_artifact_claim(
            ac,
            payload,
            shipped_config_digest=CFG_A,
            control_receipts=receipts,
        )
        is True
    )

    # Tampered payload -> False (never raises) while verify_artifact_claim still raises ClaimError
    tampered = {"metrics": {"capture_fraction": 0.9999, "latency_ms": 4.25}}
    assert check_artifact_claim(ac, tampered) is False
    with pytest.raises(ClaimError) as exc_tamper:
        verify_artifact_claim(ac, tampered)
    assert exc_tamper.value.code == "claim.digest_mismatch"

    # Config carryover mismatch -> False
    assert check_artifact_claim(ac, payload, shipped_config_digest=CFG_B) is False

    # Unreached cited weight (including via tied alias) -> False
    reach = ReachReport(
        reached=(),
        read_without_effect=(),
        never_read=("tied_dead.weight",),
        inputs_digest=INPUTS_DIGEST,
    )
    assert (
        check_artifact_claim(
            ac,
            payload,
            reach_report=reach,
            aliases={"tied_dead.weight": ("layer1.weight",)},
        )
        is False
    )

    # Failing or swapped control receipt -> False
    assert (
        check_artifact_claim(
            ac,
            payload,
            control_receipts={"matched_random": {"passed": False, "receipt_digest": RECEIPT_OK}},
        )
        is False
    )
    assert (
        check_artifact_claim(
            ac,
            payload,
            control_receipts=_passing_receipts(receipt_digest=RECEIPT_ALT),
        )
        is False
    )

    # Non-canonical payload -> False
    assert check_artifact_claim(ac, {"bad": float("nan")}) is False

    # M6: Bad caller arguments STILL raise ClaimError (claim.invalid / claim.invalid_receipts)
    with pytest.raises(ClaimError) as exc_type:
        check_artifact_claim("not-a-claim", payload)  # type: ignore[arg-type]
    assert exc_type.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as exc_cfg:
        check_artifact_claim(ac, payload, shipped_config_digest="not-hex64")
    assert exc_cfg.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as exc_reach:
        check_artifact_claim(ac, payload, reach_report="not-a-reach-report")  # type: ignore[arg-type]
    assert exc_reach.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as exc_alias:
        check_artifact_claim(ac, payload, aliases="not-a-mapping")  # type: ignore[arg-type]
    assert exc_alias.value.code == "claim.invalid"

    with pytest.raises(ClaimError) as exc_rcpt:
        check_artifact_claim(ac, payload, control_receipts="not-a-mapping")  # type: ignore[arg-type]
    assert exc_rcpt.value.code == "claim.invalid_receipts"
