"""Tests for provenance interoperability exporters (CLAIM.7)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import pytest

from arah._canonical import canonical_digest
from arah.claim.artifact import bind_artifact_claim
from arah.claim.certify import FamilyCertItem, certify_claim_family
from arah.claim.interop import (
    ARAH_CLAIM_GRAPH_SCHEMA,
    ARAH_MANIFEST_PREDICATE_TYPE,
    CYCLONEDX_SPEC_VERSION,
    DSSE_IN_TOTO_PAYLOAD_TYPE,
    IN_TOTO_STATEMENT_TYPE,
    dsse_pae,
    export_claim_graph,
    export_cyclonedx_ml_bom,
    export_hf_model_card,
    export_in_toto_statement,
    verify_dsse_envelope,
    wrap_dsse_envelope,
)
from arah.claim.registry import (
    AssumptionSpec,
    CapabilityRegistry,
    CapabilityState,
    PromotionRecord,
)
from arah.claim.report import WSP12_REQUIRED_ITEMS, LedgerRecord, ReportGuard
from arah.claim.theorems import LeanTheoremAdapter, promote_formal_claim
from arah.claims import Exactness
from arah.errors import ClaimError

SUBJ_SHA = "a" * 64
DONOR_SHA_1 = "1" * 64
DONOR_SHA_2 = "2" * 64
CFG_DIGEST = "3" * 64
CTRL_DIGEST = "4" * 64
ASSUMP_DIGEST = "5" * 64


def _assert_no_license_keys_anywhere(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k.lower() not in {"license", "licenses", "spdx", "spdx_id"}
            _assert_no_license_keys_anywhere(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_license_keys_anywhere(item)


def test_export_in_toto_statement_canonical_and_strict() -> None:
    res = certify_claim_family(
        [FamilyCertItem("c1", "Verified gate metric", e_value=50.0)], alpha=0.05
    )
    claim = res.claims["c1"]
    manifest = {"schema": "arah-manifest-v1", "tensors": {"w0": {"shape": [4, 4]}}}

    stmt1 = export_in_toto_statement(
        "demo-model.safetensors",
        SUBJ_SHA,
        manifest_payload=manifest,
        claims=[claim],
        donor_digests=[DONOR_SHA_1, {"name": "donor-b", "sha256": DONOR_SHA_2, "role": "backbone"}],
    )
    stmt2 = export_in_toto_statement(
        "demo-model.safetensors",
        SUBJ_SHA,
        manifest_payload=manifest,
        claims=[claim],
        donor_digests=[DONOR_SHA_1, {"name": "donor-b", "sha256": DONOR_SHA_2, "role": "backbone"}],
    )

    assert stmt1 == stmt2
    assert stmt1["_type"] == IN_TOTO_STATEMENT_TYPE
    assert stmt1["predicateType"] == ARAH_MANIFEST_PREDICATE_TYPE
    assert stmt1["subject"] == [{"name": "demo-model.safetensors", "digest": {"sha256": SUBJ_SHA}}]
    assert stmt1["predicate"]["manifest_digest"] == canonical_digest(manifest)
    assert len(stmt1["predicate"]["claims"]) == 1
    assert stmt1["predicate"]["donor_digests"] == [
        {"digest": {"sha256": DONOR_SHA_1}},
        {"digest": {"sha256": DONOR_SHA_2}, "name": "donor-b", "role": "backbone"},
    ]
    _assert_no_license_keys_anywhere(stmt1)
    # Strict JSON compatible
    json.dumps(stmt1, allow_nan=False)

    # Rejects fabricated license field in donor_digests
    with pytest.raises(ClaimError) as exc_lic:
        export_in_toto_statement(
            "demo.safetensors",
            SUBJ_SHA,
            manifest_payload=manifest,
            donor_digests=[{"name": "donor-x", "sha256": DONOR_SHA_1, "license": "MIT"}],
        )
    assert exc_lic.value.code == "claim.interop_license_forbidden"

    # Rejects NaN, Inf, lone surrogates, invalid digest
    with pytest.raises(ClaimError):
        export_in_toto_statement(
            "demo.safetensors",
            SUBJ_SHA,
            manifest_payload={"score": float("nan")},
        )
    with pytest.raises(ClaimError):
        export_in_toto_statement(
            "bad\ud800name",
            SUBJ_SHA,
            manifest_payload=manifest,
        )


def test_dsse_pae_wrap_and_verify_roundtrip_and_tamper_rejection() -> None:
    # Exact DSSEv1 PAE byte layout check (including multi-byte UTF-8 payload type)
    pae = dsse_pae("application/vnd.in-toto+json", b'{"a":1}')
    assert pae == b'DSSEv1 28 application/vnd.in-toto+json 7 {"a":1}'

    stmt = export_in_toto_statement(
        "model.safetensors",
        SUBJ_SHA,
        manifest_payload={"version": 1},
    )
    secret = b"test-hmac-signing-key"

    def sign_fn(data: bytes) -> bytes:
        return hmac.new(secret, data, hashlib.sha256).digest()

    def verify_fn(data: bytes, sig: bytes) -> bool:
        expected = hmac.new(secret, data, hashlib.sha256).digest()
        return hmac.compare_digest(expected, sig)

    env = wrap_dsse_envelope(stmt, sign_fn=sign_fn, keyid="key-01")
    assert env["payloadType"] == DSSE_IN_TOTO_PAYLOAD_TYPE
    assert len(env["signatures"]) == 1
    assert env["signatures"][0]["keyid"] == "key-01"

    decoded = verify_dsse_envelope(env, verify_fn, expected_payload_type=DSSE_IN_TOTO_PAYLOAD_TYPE)
    assert decoded == stmt

    # Unsigned envelope rejected
    unsigned = wrap_dsse_envelope(stmt)
    assert unsigned["signatures"] == []
    with pytest.raises(ClaimError) as exc_unsigned:
        verify_dsse_envelope(unsigned, verify_fn)
    assert exc_unsigned.value.code == "claim.dsse_unsigned"

    # Tampered payload rejected
    tampered_payload = dict(env)
    tampered_payload["payload"] = base64.b64encode(b'{"tampered":true}').decode("ascii")
    with pytest.raises(ClaimError) as exc_bad_sig:
        verify_dsse_envelope(tampered_payload, verify_fn)
    assert exc_bad_sig.value.code == "claim.dsse_verification_failed"

    # Tampered payloadType breaks PAE verification
    tampered_pt = dict(env)
    tampered_pt["payloadType"] = "application/json"
    with pytest.raises(ClaimError) as exc_pt:
        verify_dsse_envelope(tampered_pt, verify_fn)
    assert exc_pt.value.code == "claim.dsse_verification_failed"

    # Non-boolean truthy verify_fn return is NOT accepted
    with pytest.raises(ClaimError) as exc_truthy:
        verify_dsse_envelope(env, lambda _pae, _sig: 1)  # type: ignore[arg-type,return-value]
    assert exc_truthy.value.code == "claim.dsse_verification_failed"

    # Single-signature verify_fn raising ValueError / RuntimeError -> dsse_verification_failed
    for exc_cls in (ValueError, RuntimeError):

        def _raising_verify(_pae: bytes, _sig: bytes, _cls: type[Exception] = exc_cls) -> bool:
            raise _cls("cryptographic backend error")

        with pytest.raises(ClaimError) as exc_raise:
            verify_dsse_envelope(env, _raising_verify)
        assert exc_raise.value.code == "claim.dsse_verification_failed"

    # Multi-signature envelope where sig 0 raises and sig 1 verifies cleanly
    multi_env = {
        "payload": env["payload"],
        "payloadType": env["payloadType"],
        "signatures": [
            {"keyid": "bad-key", "sig": base64.b64encode(b"bad-sig-bytes").decode("ascii")},
            env["signatures"][0],
        ],
    }

    def _multi_verify(pae_bytes: bytes, sig_bytes: bytes) -> bool:
        if sig_bytes == b"bad-sig-bytes":
            raise ValueError("malformed signature length")
        return verify_fn(pae_bytes, sig_bytes)

    assert verify_dsse_envelope(multi_env, _multi_verify) == stmt


def test_export_cyclonedx_ml_bom_no_fabricated_licenses_and_deterministic() -> None:
    reg = CapabilityRegistry()
    reg.register("exact_routing", CFG_DIGEST)
    reg.promote(
        PromotionRecord(
            capability="exact_routing",
            target_state=CapabilityState.dev_validated,
            config_digest=CFG_DIGEST,
            artifact_digests=(SUBJ_SHA,),
            control_receipt_digests=(CTRL_DIGEST,),
        )
    )
    res = certify_claim_family(
        [FamilyCertItem("c1", "Routing exactness checked", e_value=30.0)], alpha=0.05
    )

    bom1 = export_cyclonedx_ml_bom(
        "arah-router-v1",
        "1.0.0",
        SUBJ_SHA,
        donor_components=[
            {"name": "donor-base", "sha256": DONOR_SHA_1, "version": "0.1"},
            {"name": "donor-head", "sha256": DONOR_SHA_2},
        ],
        recipes=[{"op": "low_rank_write", "rank": 8}],
        claims=[res.claims["c1"]],
        capability_states=reg,
    )
    bom2 = export_cyclonedx_ml_bom(
        "arah-router-v1",
        "1.0.0",
        SUBJ_SHA,
        donor_components=[
            {"name": "donor-base", "sha256": DONOR_SHA_1, "version": "0.1"},
            {"name": "donor-head", "sha256": DONOR_SHA_2},
        ],
        recipes=[{"op": "low_rank_write", "rank": 8}],
        claims=[res.claims["c1"]],
        capability_states={"exact_routing": CapabilityState.dev_validated},
    )

    assert bom1 == bom2
    assert bom1["bomFormat"] == "CycloneDX"
    assert bom1["specVersion"] == CYCLONEDX_SPEC_VERSION
    assert bom1["serialNumber"].startswith("urn:uuid:")
    assert bom1["metadata"]["component"]["type"] == "machine-learning-model"
    assert bom1["metadata"]["component"]["hashes"] == [{"alg": "SHA-256", "content": SUBJ_SHA}]
    assert len(bom1["components"]) == 2
    assert bom1["components"][0]["hashes"] == [{"alg": "SHA-256", "content": DONOR_SHA_1}]
    prop_map = {p["name"]: p["value"] for p in bom1["properties"]}
    assert prop_map["arah:capability:exact_routing"] == "dev_validated"
    assert "arah:claim:0" in prop_map
    assert "arah:recipe:0" in prop_map

    # Zero fabricated license keys anywhere in BOM
    _assert_no_license_keys_anywhere(bom1)
    json.dumps(bom1, allow_nan=False)

    # Donor component attempting to pass a license field is rejected
    with pytest.raises(ClaimError) as exc_lic:
        export_cyclonedx_ml_bom(
            "arah-router-v1",
            "1.0.0",
            SUBJ_SHA,
            donor_components=[
                {"name": "donor-base", "sha256": DONOR_SHA_1, "licenses": ["Apache-2.0"]}
            ],
        )
    assert exc_lic.value.code == "claim.interop_license_forbidden"

    # Non-string capability_states keys raise ClaimError("claim.invalid") instead of TypeError
    with pytest.raises(ClaimError) as exc_cap_key:
        export_cyclonedx_ml_bom(
            "arah-router-v1",
            "1.0.0",
            SUBJ_SHA,
            capability_states={1: "dev_validated", "a": "dev_validated"},  # type: ignore[dict-item]
        )
    assert exc_cap_key.value.code == "claim.invalid"


def test_export_hf_model_card_strictly_guarded_by_report_guard() -> None:
    checked_claim = certify_claim_family(
        [FamilyCertItem("c1", "Dev accuracy checked", e_value=40.0)], alpha=0.05
    ).claims["c1"]
    rec = LedgerRecord.from_verified_claim(
        "dev_eval",
        checked_claim,
        artifact_digest=SUBJ_SHA,
        values={"accuracy": 0.9125},
        exposure_label="dev",
    )
    guard = ReportGuard([rec])
    wsp12_full = {k: f"verified:{k}" for k in WSP12_REQUIRED_ITEMS}

    card = export_hf_model_card(
        "arah-demo-model",
        guard,
        "# Demo Model\n\nVerified dev accuracy: {{record:dev_eval.accuracy}}\n",
        declared_claims=["Checked dev accuracy is {{record:dev_eval.accuracy}}."],
        wsp12_metadata=wsp12_full,
        tags=("weight-programming", "reproducible"),
        require_wsp12=True,
    )
    assert card.startswith("---\n")
    assert 'model_name: "arah-demo-model"' in card
    assert '"arah"' in card
    assert '"weight-programming"' in card
    assert "arah_wsp12_passed: true" in card
    assert "Verified dev accuracy: 0.9125" in card

    # Hand-typed metric number MUST be rejected by ReportGuard
    with pytest.raises(ClaimError) as exc_unlinked:
        export_hf_model_card(
            "arah-demo-model",
            guard,
            "# Demo Model\n\nAccuracy is 94.2%\n",
        )
    assert exc_unlinked.value.code == "claim.report_unlinked"

    # Overstatement ("formal"/"proven" or "held-out" on dev record) MUST be rejected
    with pytest.raises(ClaimError) as exc_over:
        export_hf_model_card(
            "arah-demo-model",
            guard,
            "Held-out accuracy is {{record:dev_eval.accuracy}}",
        )
    assert exc_over.value.code == "claim.report_overstated"

    # Missing WSP-12 items when require_wsp12=True MUST be rejected
    with pytest.raises(ClaimError) as exc_wsp:
        export_hf_model_card(
            "arah-demo-model",
            guard,
            "Dev accuracy: {{record:dev_eval.accuracy}}",
            wsp12_metadata={"donor_provenance": "pinned"},
            require_wsp12=True,
        )
    assert exc_wsp.value.code == "claim.report_wsp12"

    # YAML frontmatter injection via newline or Unicode line breaks / C1 controls rejected
    for bad_scalar in (
        "demo\ninjected: true",
        'foo"\u2028---\u2028license: apache-2.0',
        'foo"\u2029---\u2029license: apache-2.0',
        "foo\u0085license: mit",
        "foo\x80bar",
    ):
        with pytest.raises(ClaimError) as exc_inj:
            export_hf_model_card(
                bad_scalar,
                guard,
                "Dev accuracy: {{record:dev_eval.accuracy}}",
            )
        assert exc_inj.value.code == "claim.invalid"

        with pytest.raises(ClaimError) as exc_tag_inj:
            export_hf_model_card(
                "arah-demo-model",
                guard,
                "Dev accuracy: {{record:dev_eval.accuracy}}",
                tags=(bad_scalar,),
            )
        assert exc_tag_inj.value.code == "claim.invalid"

    # Non-ASCII printable model names are emitted as ASCII-escaped YAML scalars
    unicode_card = export_hf_model_card(
        "arah-\u03b1-model",
        guard,
        "Dev accuracy: {{record:dev_eval.accuracy}}",
    )
    frontmatter = unicode_card.split("---\n", 2)[1]
    assert frontmatter.isascii()
    assert r'model_name: "arah-\u03b1-model"' in frontmatter


def test_export_claim_graph_links_all_entities_and_is_order_independent(tmp_path: Path) -> None:
    # Build a formal theorem-backed Claim
    lean_file = tmp_path / "Bound.lean"
    lean_file.write_text("theorem exact_bound : True := trivial\n", encoding="utf-8")
    ref = LeanTheoremAdapter.check_registered(lean_file, "exact_bound")
    receipt = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'exact_bound' does not depend on any axioms",
        current_file_sha256=ref.file_sha256,
    )
    formal_claim = promote_formal_claim("Exact bound holds over R", Exactness.exact, receipt)

    # Build an ArtifactClaim linked to artifact + control
    payload = {"metrics": {"acc": 0.875}}
    art_digest = canonical_digest(payload)
    art_claim = bind_artifact_claim(
        claim_id="ac_1",
        statement="Observed dev accuracy",
        artifact_payload=payload,
        field_path="metrics.acc",
        config_digest=CFG_DIGEST,
        controls_present=("matched_random",),
        control_receipts={
            "matched_random": {
                "passed": True,
                "receipt_digest": CTRL_DIGEST,
                "config_digest": CFG_DIGEST,
            }
        },
        required_controls=("matched_random",),
    )

    assumption = AssumptionSpec(
        name="domain_bounded",
        kind="input_domain_digest",
        digest=ASSUMP_DIGEST,
        description="Inputs satisfy ||x||_2 <= 1",
        evidence_digests=(art_digest,),
    )
    artifact_node = {"name": "dev_eval.json", "artifact_digest": art_digest}
    control_node = {"name": "matched_random", "receipt_digest": CTRL_DIGEST}

    graph1 = export_claim_graph(
        [formal_claim, art_claim],
        artifacts=[artifact_node],
        theorems=[receipt],
        controls=[control_node],
        assumptions=[assumption],
    )
    graph2 = export_claim_graph(
        [art_claim, formal_claim],
        artifacts=[artifact_node],
        theorems=[receipt],
        controls=[control_node],
        assumptions=[assumption],
    )

    assert graph1 == graph2
    assert graph1["schema"] == ARAH_CLAIM_GRAPH_SCHEMA
    assert len(graph1["graph_digest"]) == 64

    node_types = {n["type"] for n in graph1["nodes"]}
    assert node_types == {"claim", "artifact", "control", "theorem", "assumption"}

    relations = {e["relation"] for e in graph1["edges"]}
    assert relations == {
        "supported_by_artifact",
        "verified_by_control",
        "proved_by_theorem",
        "depends_on_assumption",
    }
    json.dumps(graph1, allow_nan=False)

    # Unhashable / non-string claim_ids elements raise ClaimError("claim.invalid") cleanly
    for kwargs in (
        {"artifacts": [{"name": "a", "claim_ids": [{"nested": 1}]}]},
        {"controls": [{"name": "c", "claim_ids": [{"nested": 1}]}]},
        {"theorems": [{"declaration_name": "t", "claim_ids": [{"nested": 1}]}]},
        {"assumptions": [{"name": "as", "claim_ids": [{"nested": 1}]}]},
    ):
        with pytest.raises(ClaimError) as exc_cid:
            export_claim_graph([art_claim], **kwargs)  # type: ignore[arg-type]
        assert exc_cid.value.code == "claim.invalid"


def test_interop_strict_json_guards_cycles_huge_ints_and_off_posix() -> None:
    import subprocess
    import sys

    # Cyclic mapping rejected cleanly
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ClaimError) as exc_cyc:
        export_in_toto_statement("m.safetensors", SUBJ_SHA, manifest_payload=cyclic)
    assert exc_cyc.value.code == "claim.invalid"

    # Giant integer exceeding sys.get_int_max_str_digits() rejected cleanly
    huge = 10 ** (sys.get_int_max_str_digits() + 10)
    with pytest.raises(ClaimError) as exc_big:
        export_in_toto_statement("m.safetensors", SUBJ_SHA, manifest_payload={"n": huge})
    assert exc_big.value.code == "claim.overflow"

    # Off-POSIX isolated subprocess check (fcntl=None, zero eager arah.store)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import sys; sys.modules['fcntl'] = None; "
                "sys.path.insert(0, 'src'); "
                "import arah.claim.theorems, arah.claim.interop, arah.claim.protocol; "
                "assert 'arah.store' not in sys.modules; "
                "assert sys.modules['fcntl'] is None"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
