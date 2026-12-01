"""Provenance interoperability exporters (CLAIM.7).

Provides deterministic, strict-JSON exporters with zero hand-typed metrics and zero
fabricated license metadata:

* :func:`export_in_toto_statement`: in-toto v1 Statement compatible with Sigstore / OpenSSF
  model signing;
* :func:`dsse_pae`, :func:`wrap_dsse_envelope`, and :func:`verify_dsse_envelope`: DSSE v1
  envelopes using canonical Pre-Authentication Encoding (PAE);
* :func:`export_cyclonedx_ml_bom`: CycloneDX 1.7 ML-BOM recording SHA-256 provenance digests
  only (refusing fabricated license fields);
* :func:`export_hf_model_card`: Hugging Face Model Card with YAML frontmatter and body
  rendered strictly through :class:`~arah.claim.report.ReportGuard`;
* :func:`export_claim_graph`: content-addressed ``arah-claim-graph-v1`` directed graph
  linking claims to artifacts, controls, theorems, and assumptions.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from arah._canonical import canonical_digest
from arah.claim.artifact import ArtifactClaim
from arah.claim.registry import AssumptionSpec, CapabilityRegistry, CapabilityState
from arah.claim.report import ReportGuard
from arah.claim.theorems import TheoremAuditReceipt, TheoremRef
from arah.claims import Claim
from arah.errors import ClaimError

__all__ = [
    "ARAH_CLAIM_GRAPH_SCHEMA",
    "ARAH_MANIFEST_PREDICATE_TYPE",
    "CYCLONEDX_SPEC_VERSION",
    "DSSE_IN_TOTO_PAYLOAD_TYPE",
    "IN_TOTO_STATEMENT_TYPE",
    "dsse_pae",
    "export_claim_graph",
    "export_cyclonedx_ml_bom",
    "export_hf_model_card",
    "export_in_toto_statement",
    "verify_dsse_envelope",
    "wrap_dsse_envelope",
]

IN_TOTO_STATEMENT_TYPE: str = "https://in-toto.io/Statement/v1"
ARAH_MANIFEST_PREDICATE_TYPE: str = "https://arah.dev/attestation/manifest/v1"
DSSE_IN_TOTO_PAYLOAD_TYPE: str = "application/vnd.in-toto+json"
CYCLONEDX_SPEC_VERSION: str = "1.7"
ARAH_CLAIM_GRAPH_SCHEMA: str = "arah-claim-graph-v1"

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_DSSE_ENVELOPE_KEYS = frozenset({"payload", "payloadType", "signatures"})
_DSSE_SIG_KEYS = frozenset({"keyid", "sig"})
_FORBIDDEN_LICENSE_KEYS = frozenset({"license", "licenses", "spdx", "spdx_id", "license_id"})


def _check_utf8(value: str, what: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ClaimError(
            f"{what} contains invalid UTF-8 surrogate code points",
            code="claim.invalid",
        ) from None
    return value


def _req_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(
            f"{what} must be a non-empty str, got {value!r}",
            code="claim.invalid",
        )
    return _check_utf8(value, what)


def _req_str_allow_empty(value: object, what: str) -> str:
    if type(value) is not str:
        raise ClaimError(
            f"{what} must be a str, got {type(value).__name__}",
            code="claim.invalid",
        )
    return _check_utf8(value, what)


def _req_hex64(value: object, what: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="claim.invalid",
        )
    return value


def _sanitize_strict_json(
    value: Any,
    what: str,
    *,
    _seen: frozenset[int] = frozenset(),
) -> Any:
    """Validate and copy ``value`` into strict finite UTF-8 JSON primitives."""
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        try:
            str(value)
        except ValueError:
            raise ClaimError(
                f"{what} integer exceeds max string digits ({sys.get_int_max_str_digits()})",
                code="claim.overflow",
            ) from None
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ClaimError(
                f"{what} contains non-finite float {value!r}",
                code="claim.nonfinite",
            )
        return value + 0.0
    if type(value) is str:
        return _check_utf8(value, what)
    if isinstance(value, Mapping):
        oid = id(value)
        if oid in _seen:
            raise ClaimError(f"{what} contains cyclic reference", code="claim.invalid")
        nxt = _seen | {oid}
        out: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str:
                raise ClaimError(
                    f"{what} mapping keys must be str, got {type(k).__name__}",
                    code="claim.invalid",
                )
            _check_utf8(k, f"{what} key")
            out[k] = _sanitize_strict_json(v, f"{what}.{k}", _seen=nxt)
        return out
    if isinstance(value, list | tuple):
        oid = id(value)
        if oid in _seen:
            raise ClaimError(f"{what} contains cyclic reference", code="claim.invalid")
        nxt = _seen | {oid}
        return [
            _sanitize_strict_json(item, f"{what}[{idx}]", _seen=nxt)
            for idx, item in enumerate(value)
        ]
    raise ClaimError(
        f"{what} contains unsupported JSON type {type(value).__name__}",
        code="claim.invalid",
    )


def _strict_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ClaimError(
            f"object could not be serialized to strict JSON: {exc}",
            code="claim.invalid",
        ) from None


def _reject_json_constant(token: str) -> Any:
    raise ClaimError(
        f"non-standard JSON constant {token!r} is forbidden",
        code="claim.nonfinite",
    )


def _normalize_claim_object(item: Any, idx: int) -> dict[str, Any]:
    if isinstance(item, Claim | ArtifactClaim):
        return _sanitize_strict_json(item.to_json(), f"claims[{idx}]")  # type: ignore[no-any-return]
    # Support TwoLayerClaim without eagerly importing torch.
    if (
        hasattr(item, "to_json")
        and callable(item.to_json)
        and type(item).__name__ == "TwoLayerClaim"
    ):
        return _sanitize_strict_json(item.to_json(), f"claims[{idx}]")  # type: ignore[no-any-return]
    if isinstance(item, Mapping):
        return _sanitize_strict_json(item, f"claims[{idx}]")  # type: ignore[no-any-return]
    raise ClaimError(
        f"claims[{idx}] must be a Claim, ArtifactClaim, TwoLayerClaim, or mapping, "
        f"got {type(item).__name__}",
        code="claim.invalid",
    )


def _assert_no_license_keys(mapping: Mapping[str, Any], what: str) -> None:
    for key in mapping:
        if isinstance(key, str) and key.strip().lower() in _FORBIDDEN_LICENSE_KEYS:
            raise ClaimError(
                f"{what} must not contain fabricated license field {key!r}; "
                "record cryptographic SHA-256 donor digests only",
                code="claim.interop_license_forbidden",
            )


def _normalize_donor_digest_entry(entry: Any, idx: int) -> dict[str, Any]:
    if type(entry) is str:
        dig = _req_hex64(entry, f"donor_digests[{idx}]")
        return {"digest": {"sha256": dig}}
    if isinstance(entry, Mapping):
        _assert_no_license_keys(entry, f"donor_digests[{idx}]")
        clean = _sanitize_strict_json(entry, f"donor_digests[{idx}]")
        sha = clean.get("sha256")
        if sha is None and isinstance(clean.get("digest"), Mapping):
            sha = clean["digest"].get("sha256")
        dig = _req_hex64(sha, f"donor_digests[{idx}].sha256")
        out: dict[str, Any] = {"digest": {"sha256": dig}}
        if "name" in clean and clean["name"] is not None:
            out["name"] = _req_str(clean["name"], f"donor_digests[{idx}].name")
        if "role" in clean and clean["role"] is not None:
            out["role"] = _req_str(clean["role"], f"donor_digests[{idx}].role")
        return out
    raise ClaimError(
        f"donor_digests[{idx}] must be a 64-hex str or mapping, got {type(entry).__name__}",
        code="claim.invalid",
    )


def _coerce_cap_state_value(value: object, what: str) -> str:
    if isinstance(value, CapabilityState):
        return value.value
    if type(value) is str:
        try:
            return CapabilityState(value).value
        except ValueError:
            pass
    raise ClaimError(
        f"{what} must be a valid CapabilityState, got {value!r}",
        code="claim.invalid",
    )


# --------------------------------------------------------------------------- in-toto v1


def export_in_toto_statement(
    subject_name: str,
    subject_sha256: str,
    *,
    manifest_payload: Mapping[str, Any],
    claims: Sequence[Any] = (),
    donor_digests: Sequence[str | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Emit a deterministic in-toto v1 Statement for Sigstore / OpenSSF model signing."""
    subj_name = _req_str(subject_name, "subject_name")
    subj_sha = _req_hex64(subject_sha256, "subject_sha256")
    if not isinstance(manifest_payload, Mapping):
        raise ClaimError(
            f"manifest_payload must be a mapping, got {type(manifest_payload).__name__}",
            code="claim.invalid",
        )
    if isinstance(claims, str | bytes) or not isinstance(claims, Sequence):
        raise ClaimError("claims must be a sequence", code="claim.invalid")
    if isinstance(donor_digests, str | bytes) or not isinstance(donor_digests, Sequence):
        raise ClaimError("donor_digests must be a sequence", code="claim.invalid")

    clean_manifest = _sanitize_strict_json(manifest_payload, "manifest_payload")
    manifest_digest = canonical_digest(clean_manifest)
    norm_claims = [_normalize_claim_object(c, idx) for idx, c in enumerate(claims)]
    norm_donors = [_normalize_donor_digest_entry(d, idx) for idx, d in enumerate(donor_digests)]

    statement: dict[str, Any] = {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": [
            {
                "name": subj_name,
                "digest": {"sha256": subj_sha},
            }
        ],
        "predicateType": ARAH_MANIFEST_PREDICATE_TYPE,
        "predicate": {
            "manifest_digest": manifest_digest,
            "manifest": clean_manifest,
            "claims": norm_claims,
            "donor_digests": norm_donors,
        },
    }
    _strict_json_dumps(statement)
    return statement


# --------------------------------------------------------------------------- DSSE v1


def dsse_pae(payload_type: str, payload_bytes: bytes) -> bytes:
    """Compute DSSE v1 Pre-Authentication Encoding (PAE).

    ``PAE(type, body) = "DSSEv1 " + len(type) + " " + type + " " + len(body) + " " + body``.
    """
    pt = _req_str(payload_type, "payload_type")
    if not isinstance(payload_bytes, bytes):
        raise ClaimError(
            f"payload_bytes must be bytes, got {type(payload_bytes).__name__}",
            code="claim.invalid",
        )
    pt_bytes = pt.encode("utf-8")
    return (
        b"DSSEv1 "
        + str(len(pt_bytes)).encode("ascii")
        + b" "
        + pt_bytes
        + b" "
        + str(len(payload_bytes)).encode("ascii")
        + b" "
        + payload_bytes
    )


def wrap_dsse_envelope(
    statement_dict: Mapping[str, Any],
    *,
    payload_type: str = DSSE_IN_TOTO_PAYLOAD_TYPE,
    sign_fn: Callable[[bytes], bytes] | None = None,
    keyid: str = "",
) -> dict[str, Any]:
    """Wrap ``statement_dict`` into a canonical DSSE v1 envelope (optionally signed via PAE)."""
    if not isinstance(statement_dict, Mapping):
        raise ClaimError(
            f"statement_dict must be a mapping, got {type(statement_dict).__name__}",
            code="claim.invalid",
        )
    pt = _req_str(payload_type, "payload_type")
    kid = _req_str_allow_empty(keyid, "keyid")
    if sign_fn is not None and not callable(sign_fn):
        raise ClaimError("sign_fn must be callable or None", code="claim.invalid")

    clean_stmt = _sanitize_strict_json(statement_dict, "statement_dict")
    payload_bytes = _strict_json_dumps(clean_stmt).encode("utf-8")
    payload_b64 = base64.b64encode(payload_bytes).decode("ascii")

    signatures: list[dict[str, str]] = []
    if sign_fn is not None:
        pae = dsse_pae(pt, payload_bytes)
        sig_bytes = sign_fn(pae)
        if not isinstance(sig_bytes, bytes) or len(sig_bytes) == 0:
            raise ClaimError(
                "sign_fn must return non-empty bytes",
                code="claim.dsse_invalid",
            )
        signatures.append(
            {
                "keyid": kid,
                "sig": base64.b64encode(sig_bytes).decode("ascii"),
            }
        )

    envelope: dict[str, Any] = {
        "payload": payload_b64,
        "payloadType": pt,
        "signatures": signatures,
    }
    _strict_json_dumps(envelope)
    return envelope


def verify_dsse_envelope(
    envelope: Mapping[str, Any],
    verify_fn: Callable[[bytes, bytes], bool],
    *,
    expected_payload_type: str | None = None,
) -> dict[str, Any]:
    """Verify a DSSE v1 envelope's PAE signature(s) and return the decoded statement dict."""
    if not isinstance(envelope, Mapping) or set(envelope) != _DSSE_ENVELOPE_KEYS:
        raise ClaimError(
            f"DSSE envelope must be a mapping with exact keys {sorted(_DSSE_ENVELOPE_KEYS)}",
            code="claim.dsse_invalid",
        )
    if not callable(verify_fn):
        raise ClaimError("verify_fn must be callable", code="claim.invalid")

    pt = _req_str(envelope["payloadType"], "envelope.payloadType")
    if expected_payload_type is not None:
        exp_pt = _req_str(expected_payload_type, "expected_payload_type")
        if pt != exp_pt:
            raise ClaimError(
                f"DSSE payloadType {pt!r} does not match expected {exp_pt!r}",
                code="claim.dsse_invalid",
            )

    payload_b64 = _req_str(envelope["payload"], "envelope.payload")
    try:
        payload_bytes = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raise ClaimError(
            "DSSE envelope payload is not valid base64",
            code="claim.dsse_invalid",
        ) from None

    sigs = envelope["signatures"]
    if isinstance(sigs, str | bytes) or not isinstance(sigs, Sequence):
        raise ClaimError("DSSE envelope signatures must be a sequence", code="claim.dsse_invalid")
    if len(sigs) == 0:
        raise ClaimError("DSSE envelope has no signatures", code="claim.dsse_unsigned")

    pae = dsse_pae(pt, payload_bytes)
    verified_any = False
    for idx, entry in enumerate(sigs):
        if not isinstance(entry, Mapping) or set(entry) != _DSSE_SIG_KEYS:
            raise ClaimError(
                f"DSSE signatures[{idx}] must have exact keys {sorted(_DSSE_SIG_KEYS)}",
                code="claim.dsse_invalid",
            )
        _req_str_allow_empty(entry["keyid"], f"DSSE signatures[{idx}].keyid")
        sig_b64 = _req_str(entry["sig"], f"DSSE signatures[{idx}].sig")
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError):
            raise ClaimError(
                f"DSSE signatures[{idx}].sig is not valid base64",
                code="claim.dsse_invalid",
            ) from None
        if len(sig_bytes) == 0:
            raise ClaimError(
                f"DSSE signatures[{idx}].sig decoded to empty bytes",
                code="claim.dsse_invalid",
            )
        try:
            ok = verify_fn(pae, sig_bytes)
        except Exception:
            ok = False
        if ok is True:
            verified_any = True

    if not verified_any:
        raise ClaimError(
            "DSSE envelope signature verification failed",
            code="claim.dsse_verification_failed",
        )

    try:
        payload_text = payload_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ClaimError(
            "DSSE envelope payload is not valid UTF-8",
            code="claim.dsse_invalid",
        ) from None

    try:
        decoded = json.loads(payload_text, parse_constant=_reject_json_constant)
    except ClaimError:
        raise
    except ValueError as exc:
        raise ClaimError(
            f"DSSE envelope payload is not valid JSON: {exc}",
            code="claim.dsse_invalid",
        ) from None

    if not isinstance(decoded, dict):
        raise ClaimError(
            "DSSE envelope payload must decode to a JSON object",
            code="claim.dsse_invalid",
        )
    return _sanitize_strict_json(decoded, "dsse_payload")  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- CycloneDX 1.7 ML-BOM


def export_cyclonedx_ml_bom(
    model_name: str,
    model_version: str,
    model_sha256: str,
    *,
    donor_components: Sequence[Mapping[str, Any]] = (),
    recipes: Sequence[Mapping[str, Any]] = (),
    claims: Sequence[Any] = (),
    capability_states: Mapping[str, CapabilityState | str] | CapabilityRegistry | None = None,
) -> dict[str, Any]:
    """Emit a deterministic CycloneDX 1.7 ML-BOM (donor SHA-256 digests only, no licenses)."""
    m_name = _req_str(model_name, "model_name")
    m_ver = _req_str(model_version, "model_version")
    m_sha = _req_hex64(model_sha256, "model_sha256")

    if isinstance(donor_components, str | bytes) or not isinstance(donor_components, Sequence):
        raise ClaimError("donor_components must be a sequence of mappings", code="claim.invalid")
    if isinstance(recipes, str | bytes) or not isinstance(recipes, Sequence):
        raise ClaimError("recipes must be a sequence of mappings", code="claim.invalid")
    if isinstance(claims, str | bytes) or not isinstance(claims, Sequence):
        raise ClaimError("claims must be a sequence", code="claim.invalid")

    components: list[dict[str, Any]] = []
    for idx, comp in enumerate(donor_components):
        if not isinstance(comp, Mapping):
            raise ClaimError(
                f"donor_components[{idx}] must be a mapping, got {type(comp).__name__}",
                code="claim.invalid",
            )
        _assert_no_license_keys(comp, f"donor_components[{idx}]")
        c_name = _req_str(comp.get("name"), f"donor_components[{idx}].name")
        c_sha = _req_hex64(comp.get("sha256"), f"donor_components[{idx}].sha256")
        c_type = (
            "machine-learning-model"
            if comp.get("type") is None
            else _req_str(comp.get("type"), f"donor_components[{idx}].type")
        )
        bom_ref = (
            f"donor:{c_name}:{c_sha[:12]}"
            if comp.get("bom_ref") is None
            else _req_str(comp.get("bom_ref"), f"donor_components[{idx}].bom_ref")
        )
        entry: dict[str, Any] = {
            "type": c_type,
            "bom-ref": bom_ref,
            "name": c_name,
            "hashes": [{"alg": "SHA-256", "content": c_sha}],
        }
        if comp.get("version") is not None:
            entry["version"] = _req_str(comp.get("version"), f"donor_components[{idx}].version")
        components.append(entry)

    properties: list[dict[str, str]] = []
    for idx, recipe in enumerate(recipes):
        if not isinstance(recipe, Mapping):
            raise ClaimError(
                f"recipes[{idx}] must be a mapping, got {type(recipe).__name__}",
                code="claim.invalid",
            )
        clean_recipe = _sanitize_strict_json(recipe, f"recipes[{idx}]")
        properties.append(
            {
                "name": f"arah:recipe:{idx}",
                "value": _strict_json_dumps(clean_recipe),
            }
        )

    for idx, cl in enumerate(claims):
        clean_cl = _normalize_claim_object(cl, idx)
        properties.append(
            {
                "name": f"arah:claim:{idx}",
                "value": _strict_json_dumps(clean_cl),
            }
        )

    if capability_states is not None:
        cap_pairs: list[tuple[str, str]] = []
        if isinstance(capability_states, CapabilityRegistry):
            for cap_name in sorted(capability_states.entries):
                cap_entry = capability_states.entries[cap_name]
                cap_pairs.append((cap_name, cap_entry.state.value))
        elif isinstance(capability_states, Mapping):
            validated_caps: list[tuple[str, str]] = []
            for raw_name, raw_val in capability_states.items():
                cn = _req_str(raw_name, "capability_states key")
                cv = _coerce_cap_state_value(
                    raw_val,
                    f"capability_states[{cn!r}]",
                )
                validated_caps.append((cn, cv))
            validated_caps.sort(key=lambda pair: pair[0])
            cap_pairs.extend(validated_caps)
        else:
            raise ClaimError(
                f"capability_states must be a mapping, CapabilityRegistry, or None, "
                f"got {type(capability_states).__name__}",
                code="claim.invalid",
            )
        for cap_name, cap_val in cap_pairs:
            properties.append(
                {
                    "name": f"arah:capability:{cap_name}",
                    "value": cap_val,
                }
            )

    bom_body: dict[str, Any] = {
        "bomFormat": "CycloneDX",
        "specVersion": CYCLONEDX_SPEC_VERSION,
        "version": 1,
        "metadata": {
            "component": {
                "type": "machine-learning-model",
                "bom-ref": f"model:{m_name}@{m_ver}",
                "name": m_name,
                "version": m_ver,
                "hashes": [{"alg": "SHA-256", "content": m_sha}],
            }
        },
        "components": components,
        "properties": properties,
    }
    serial_digest = hashlib.sha256(_strict_json_dumps(bom_body).encode("utf-8")).digest()
    deterministic_uuid = uuid.UUID(bytes=serial_digest[:16], version=4)
    bom: dict[str, Any] = {
        "bomFormat": bom_body["bomFormat"],
        "specVersion": bom_body["specVersion"],
        "serialNumber": f"urn:uuid:{deterministic_uuid}",
        "version": bom_body["version"],
        "metadata": bom_body["metadata"],
        "components": bom_body["components"],
        "properties": bom_body["properties"],
    }
    _strict_json_dumps(bom)
    return bom


# ------------------------------------------------------------------------- Hugging Face Model Card


def _req_yaml_scalar_str(value: object, what: str) -> str:
    s = _req_str(value, what)
    if _CONTROL_CHAR_RE.search(s) is not None:
        raise ClaimError(
            f"{what} must not contain control characters or line breaks",
            code="claim.invalid",
        )
    return s


def export_hf_model_card(
    model_name: str,
    guard: ReportGuard,
    template: str,
    *,
    declared_claims: Sequence[str] = (),
    wsp12_metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
    require_wsp12: bool = False,
) -> str:
    """Render a Hugging Face Model Card with YAML frontmatter via :class:`ReportGuard`."""
    m_name = _req_yaml_scalar_str(model_name, "model_name")
    if not isinstance(guard, ReportGuard):
        raise ClaimError(
            f"guard must be a ReportGuard, got {type(guard).__name__}",
            code="claim.invalid",
        )
    if isinstance(tags, str | bytes) or not isinstance(tags, Sequence):
        raise ClaimError("tags must be a sequence of non-empty strings", code="claim.invalid")
    clean_tags: list[str] = []
    for idx, t in enumerate(tags):
        ts = _req_yaml_scalar_str(t, f"tags[{idx}]")
        if ts not in clean_tags:
            clean_tags.append(ts)
    if "arah" not in clean_tags:
        clean_tags.insert(0, "arah")

    rendered = guard.render(
        template,
        declared_claims=declared_claims,
        require_wsp12=require_wsp12,
        wsp12_metadata=wsp12_metadata,
    )

    frontmatter_lines: list[str] = [
        "---",
        f"model_name: {json.dumps(m_name, ensure_ascii=True)}",
        "tags:",
        *(f"  - {json.dumps(t, ensure_ascii=True)}" for t in clean_tags),
        f"arah_report_digest: {json.dumps(rendered.report_digest, ensure_ascii=True)}",
    ]
    if rendered.cited_record_ids:
        frontmatter_lines.append("arah_cited_records:")
        for rid in rendered.cited_record_ids:
            frontmatter_lines.append(f"  - {json.dumps(rid, ensure_ascii=True)}")
    if rendered.wsp12 is not None:
        frontmatter_lines.append(
            f"arah_wsp12_passed: {'true' if rendered.wsp12.passed else 'false'}"
        )
    frontmatter_lines.append("---")

    body = rendered.text
    return "\n".join(frontmatter_lines) + "\n\n" + body


# --------------------------------------------------------------------------- Claim Graph (v1)


def _extract_claim_ids(mapping: Mapping[str, Any], what: str) -> set[str]:
    raw = mapping.get("claim_ids")
    if raw is None:
        return set()
    if not isinstance(raw, list):
        raise ClaimError(
            f"{what}.claim_ids must be a list of non-empty strings",
            code="claim.invalid",
        )
    out: set[str] = set()
    for i, item in enumerate(raw):
        out.add(_req_str(item, f"{what}.claim_ids[{i}]"))
    return out


def _node_entry(node_type: str, data: dict[str, Any]) -> dict[str, Any]:
    digest = canonical_digest({"type": node_type, "data": data})
    return {
        "id": f"{node_type}:{digest[:16]}",
        "type": node_type,
        "digest": digest,
        "data": data,
    }


def _collect_claim_links(
    claim_data: dict[str, Any],
) -> tuple[
    str | None,
    set[str],
    set[str],
    set[str],
    set[str],
]:
    """Extract claim_id and linkage keys (artifacts, controls, theorems, assumptions)."""
    claim_id: str | None = None
    if isinstance(claim_data.get("claim_id"), str):
        claim_id = claim_data["claim_id"]

    art_digests: set[str] = set()
    ctrl_keys: set[str] = set()
    thm_keys: set[str] = set()
    assump_keys: set[str] = set()

    if isinstance(claim_data.get("artifact_digest"), str):
        art_digests.add(claim_data["artifact_digest"])
    for key in ("artifact_digests",):
        vals = claim_data.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str):
                    art_digests.add(v)

    for key in ("controls_present",):
        vals = claim_data.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str):
                    ctrl_keys.add(v)

    if isinstance(claim_data.get("theorem_receipt_digest"), str):
        thm_keys.add(claim_data["theorem_receipt_digest"])
    if isinstance(claim_data.get("theorem_ref"), str):
        thm_keys.add(claim_data["theorem_ref"])
    real_layer = claim_data.get("real_layer")
    if isinstance(real_layer, dict):
        if isinstance(real_layer.get("theorem_receipt_digest"), str):
            thm_keys.add(real_layer["theorem_receipt_digest"])
        if isinstance(real_layer.get("theorem_ref"), str):
            thm_keys.add(real_layer["theorem_ref"])

    assumps = claim_data.get("assumptions")
    if isinstance(assumps, list):
        for a in assumps:
            if isinstance(a, str):
                assump_keys.add(a)
            elif isinstance(a, dict):
                for ak in ("digest", "name"):
                    if isinstance(a.get(ak), str):
                        assump_keys.add(a[ak])

    # Inspect evidence entries on Claim or nested ArtifactClaim.claim.
    ev_lists: list[list[Any]] = []
    if isinstance(claim_data.get("evidence"), list):
        ev_lists.append(claim_data["evidence"])
    inner_claim = claim_data.get("claim")
    if isinstance(inner_claim, dict) and isinstance(inner_claim.get("evidence"), list):
        ev_lists.append(inner_claim["evidence"])

    for ev_list in ev_lists:
        for ev in ev_list:
            if not isinstance(ev, dict):
                continue
            if isinstance(ev.get("artifact_digest"), str):
                art_digests.add(ev["artifact_digest"])
            if isinstance(ev.get("receipt_digest"), str):
                thm_keys.add(ev["receipt_digest"])
                ctrl_keys.add(ev["receipt_digest"])
            if isinstance(ev.get("declaration_name"), str):
                thm_keys.add(ev["declaration_name"])
            if isinstance(ev.get("control_id"), str):
                ctrl_keys.add(ev["control_id"])
            ctrl_digs = ev.get("control_receipt_digests")
            if isinstance(ctrl_digs, dict):
                for cname, cdig in ctrl_digs.items():
                    if isinstance(cname, str):
                        ctrl_keys.add(cname)
                    if isinstance(cdig, str):
                        ctrl_keys.add(cdig)
            if isinstance(ev.get("assumption_digest"), str):
                assump_keys.add(ev["assumption_digest"])
            if isinstance(ev.get("assumption_name"), str):
                assump_keys.add(ev["assumption_name"])

    return claim_id, art_digests, ctrl_keys, thm_keys, assump_keys


def export_claim_graph(
    claims: Sequence[Any],
    *,
    artifacts: Sequence[Mapping[str, Any]] = (),
    theorems: Sequence[Any] = (),
    controls: Sequence[Mapping[str, Any]] = (),
    assumptions: Sequence[Any] = (),
) -> dict[str, Any]:
    """Export a content-addressed ``arah-claim-graph-v1`` directed graph.

    Links ``claim -> artifact``, ``claim -> control``, ``claim -> theorem``, and
    ``claim -> assumption`` deterministically by content digest and explicit references.
    """
    if isinstance(claims, str | bytes) or not isinstance(claims, Sequence):
        raise ClaimError("claims must be a sequence", code="claim.invalid")
    if isinstance(artifacts, str | bytes) or not isinstance(artifacts, Sequence):
        raise ClaimError("artifacts must be a sequence", code="claim.invalid")
    if isinstance(theorems, str | bytes) or not isinstance(theorems, Sequence):
        raise ClaimError("theorems must be a sequence", code="claim.invalid")
    if isinstance(controls, str | bytes) or not isinstance(controls, Sequence):
        raise ClaimError("controls must be a sequence", code="claim.invalid")
    if isinstance(assumptions, str | bytes) or not isinstance(assumptions, Sequence):
        raise ClaimError("assumptions must be a sequence", code="claim.invalid")

    nodes_by_id: dict[str, dict[str, Any]] = {}
    edge_set: set[tuple[str, str, str]] = set()

    # 1. Normalize claim nodes and capture their lookup keys.
    claim_records: list[tuple[str, str | None, set[str], set[str], set[str], set[str]]] = []
    for idx, cl in enumerate(claims):
        clean_cl = _normalize_claim_object(cl, idx)
        node = _node_entry("claim", clean_cl)
        nodes_by_id[node["id"]] = node
        cid, art_d, ctrl_k, thm_k, assump_k = _collect_claim_links(clean_cl)
        claim_records.append((node["id"], cid, art_d, ctrl_k, thm_k, assump_k))

    # 2. Artifacts
    for idx, art in enumerate(artifacts):
        if not isinstance(art, Mapping):
            raise ClaimError(
                f"artifacts[{idx}] must be a mapping, got {type(art).__name__}",
                code="claim.invalid",
            )
        clean_art = _sanitize_strict_json(art, f"artifacts[{idx}]")
        node = _node_entry("artifact", clean_art)
        nodes_by_id[node["id"]] = node
        art_keys: set[str] = {node["digest"]}
        for k in ("digest", "artifact_digest", "sha256"):
            if isinstance(clean_art.get(k), str):
                art_keys.add(clean_art[k])
        explicit_cids = _extract_claim_ids(clean_art, f"artifacts[{idx}]")
        for cl_node_id, cid, cl_art_digs, _, _, _ in claim_records:
            if (cl_art_digs & art_keys) or (cid is not None and cid in explicit_cids):
                edge_set.add((cl_node_id, "supported_by_artifact", node["id"]))

    # 3. Controls
    for idx, ctrl in enumerate(controls):
        if not isinstance(ctrl, Mapping):
            raise ClaimError(
                f"controls[{idx}] must be a mapping, got {type(ctrl).__name__}",
                code="claim.invalid",
            )
        clean_ctrl = _sanitize_strict_json(ctrl, f"controls[{idx}]")
        node = _node_entry("control", clean_ctrl)
        nodes_by_id[node["id"]] = node
        ctrl_match_keys: set[str] = {node["digest"]}
        for k in ("name", "control_id", "receipt_digest", "digest"):
            if isinstance(clean_ctrl.get(k), str):
                ctrl_match_keys.add(clean_ctrl[k])
        explicit_cids = _extract_claim_ids(clean_ctrl, f"controls[{idx}]")
        for cl_node_id, cid, _, cl_ctrl_keys, _, _ in claim_records:
            if (cl_ctrl_keys & ctrl_match_keys) or (cid is not None and cid in explicit_cids):
                edge_set.add((cl_node_id, "verified_by_control", node["id"]))

    # 4. Theorems
    for idx, thm in enumerate(theorems):
        if isinstance(thm, TheoremAuditReceipt | TheoremRef):
            clean_thm: dict[str, Any] = _sanitize_strict_json(thm.to_json(), f"theorems[{idx}]")
        elif isinstance(thm, Mapping):
            clean_thm = _sanitize_strict_json(thm, f"theorems[{idx}]")
        else:
            raise ClaimError(
                f"theorems[{idx}] must be TheoremAuditReceipt, TheoremRef, or mapping, "
                f"got {type(thm).__name__}",
                code="claim.invalid",
            )
        node = _node_entry("theorem", clean_thm)
        nodes_by_id[node["id"]] = node
        thm_match_keys: set[str] = {node["digest"]}
        for k in ("receipt_digest", "declaration_name", "theorem_ref"):
            if isinstance(clean_thm.get(k), str):
                thm_match_keys.add(clean_thm[k])
        nested_ref = clean_thm.get("theorem_ref")
        if isinstance(nested_ref, dict):
            if isinstance(nested_ref.get("declaration_name"), str):
                thm_match_keys.add(nested_ref["declaration_name"])
            if isinstance(nested_ref.get("file_sha256"), str):
                thm_match_keys.add(nested_ref["file_sha256"])
        explicit_cids = _extract_claim_ids(clean_thm, f"theorems[{idx}]")
        for cl_node_id, cid, _, _, cl_thm_keys, _ in claim_records:
            if (cl_thm_keys & thm_match_keys) or (cid is not None and cid in explicit_cids):
                edge_set.add((cl_node_id, "proved_by_theorem", node["id"]))

    # 5. Assumptions (including CapabilityRegistry AssumptionSpec)
    for idx, assump in enumerate(assumptions):
        if isinstance(assump, AssumptionSpec):
            clean_assump: dict[str, Any] = _sanitize_strict_json(
                assump.to_json(), f"assumptions[{idx}]"
            )
        elif isinstance(assump, Mapping):
            clean_assump = _sanitize_strict_json(assump, f"assumptions[{idx}]")
        else:
            raise ClaimError(
                f"assumptions[{idx}] must be AssumptionSpec or mapping, "
                f"got {type(assump).__name__}",
                code="claim.invalid",
            )
        node = _node_entry("assumption", clean_assump)
        nodes_by_id[node["id"]] = node
        assump_match_keys: set[str] = {node["digest"]}
        for k in ("digest", "name"):
            if isinstance(clean_assump.get(k), str):
                assump_match_keys.add(clean_assump[k])
        ev_digs = (
            {v for v in clean_assump.get("evidence_digests", ()) if isinstance(v, str)}
            if isinstance(clean_assump.get("evidence_digests"), list)
            else set()
        )
        explicit_cids = _extract_claim_ids(clean_assump, f"assumptions[{idx}]")
        for cl_node_id, cid, cl_art_digs, _, _, cl_assump_keys in claim_records:
            if (
                (cl_assump_keys & assump_match_keys)
                or (cl_art_digs & ev_digs)
                or (cid is not None and cid in explicit_cids)
            ):
                edge_set.add((cl_node_id, "depends_on_assumption", node["id"]))

    sorted_nodes = [nodes_by_id[nid] for nid in sorted(nodes_by_id)]
    sorted_edges = [
        {"source": src, "relation": rel, "target": dst} for src, rel, dst in sorted(edge_set)
    ]
    graph_digest = canonical_digest(
        {
            "schema": ARAH_CLAIM_GRAPH_SCHEMA,
            "nodes": sorted_nodes,
            "edges": sorted_edges,
        }
    )
    graph: dict[str, Any] = {
        "schema": ARAH_CLAIM_GRAPH_SCHEMA,
        "graph_digest": graph_digest,
        "nodes": sorted_nodes,
        "edges": sorted_edges,
    }
    _strict_json_dumps(graph)
    return graph
