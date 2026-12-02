"""Artifact-bound claims: bind metric claims strictly to canonical artifacts (CLAIM.3, EVAL.21).

Numbers in claims are never typed by hand: :func:`bind_artifact_claim` computes the canonical
SHA-256 digest of ``artifact_payload``, extracts ``observed_value`` strictly by walking
``field_path``, enforces config-digest carryover checks and :class:`~arah.reach.ReachReport`
reachability checks, and derives the underlying :class:`~arah.claims.Claim` status strictly
from controls on file.
"""

from __future__ import annotations

import contextvars
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claims import (
    _VERIFIER_TOKEN,
    Claim,
    Exactness,
    Status,
    _encode_evidence,
    _enum,
)
from arah.errors import ArahError, ClaimError

if TYPE_CHECKING:
    from arah.reach import ReachReport

__all__ = [
    "ArtifactClaim",
    "bind_artifact_claim",
    "check_artifact_claim",
    "verify_artifact_claim",
]

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_BIND_TOKEN = object()
_ALLOW_BIND: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_artifact_claim_allow_bind", default=None
)
_ARTIFACT_CLAIM_KEYS = frozenset(
    {
        "claim_id",
        "statement",
        "artifact_digest",
        "field_path",
        "observed_value",
        "config_digest",
        "controls_present",
        "required_controls",
        "cited_weights",
        "claim",
    }
)


def _require_non_empty_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(f"{what} must be a non-empty str, got {value!r}", code="claim.invalid")
    return value


def _require_hex64(value: object, what: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="claim.invalid",
        )
    return value


def _require_str_tuple(value: object, what: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ClaimError(
            f"{what} must be a sequence of non-empty strings, got {type(value).__name__}",
            code="claim.invalid",
        )
    out: list[str] = []
    for idx, item in enumerate(value):
        if type(item) is not str or not item.strip():
            raise ClaimError(
                f"{what}[{idx}] must be a non-empty str, got {item!r}",
                code="claim.invalid",
            )
        out.append(item)
    return tuple(out)


def _split_field_path(field_path: object) -> tuple[str, ...]:
    path = _require_non_empty_str(field_path, "field_path")
    parts = path.split(".")
    if any(not p or not p.strip() for p in parts):
        raise ClaimError(
            f"field_path must be a dotted path with non-empty segments, got {field_path!r}",
            code="claim.invalid",
            path=path,
        )
    return tuple(parts)


def _extract_field_path(payload: Any, field_path: str) -> Any:
    """Strictly walk ``field_path`` inside ``payload``; raise ``claim.missing_field`` if absent."""
    segments = _split_field_path(field_path)
    cur: Any = payload
    walked: list[str] = []
    for seg in segments:
        walked.append(seg)
        if isinstance(cur, Mapping):
            if seg not in cur:
                raise ClaimError(
                    f"field_path {field_path!r} missing key {seg!r} at {'.'.join(walked)!r}",
                    code="claim.missing_field",
                    path=field_path,
                )
            cur = cur[seg]
        elif isinstance(cur, list | tuple):
            if not (seg.isascii() and seg.isdigit()):
                raise ClaimError(
                    f"field_path {field_path!r} expects integer index at {'.'.join(walked)!r}, "
                    f"got {seg!r}",
                    code="claim.missing_field",
                    path=field_path,
                )
            idx = int(seg)
            if idx < 0 or idx >= len(cur):
                raise ClaimError(
                    f"field_path {field_path!r} index {idx} out of range (len={len(cur)})",
                    code="claim.missing_field",
                    path=field_path,
                )
            cur = cur[idx]
        else:
            raise ClaimError(
                f"field_path {field_path!r} cannot descend into {type(cur).__name__} "
                f"at {'.'.join(walked)!r}",
                code="claim.missing_field",
                path=field_path,
            )
    return cur


def _freeze_json_value(value: Any) -> Any:
    """Recursively freeze canonical JSON containers into ``MappingProxyType`` and ``tuple``."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_json_value(v) for v in value)
    return value


def _thaw_json_value(value: Any, _seen: frozenset[int] = frozenset()) -> Any:
    """Recursively convert ``Mapping``/``tuple`` containers to plain ``dict``/``list``."""
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in _seen:
            raise ClaimError("cyclic mapping cannot be canonically encoded", code="claim.invalid")
        nxt = _seen | {obj_id}
        return {k: _thaw_json_value(v, nxt) for k, v in value.items()}
    if isinstance(value, list | tuple):
        obj_id = id(value)
        if obj_id in _seen:
            raise ClaimError("cyclic sequence cannot be canonically encoded", code="claim.invalid")
        nxt = _seen | {obj_id}
        return [_thaw_json_value(v, nxt) for v in value]
    return value


def _assert_finite_json_value(value: Any, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ClaimError(
            f"observed value at {path!r} contains non-finite float {value!r}",
            code="claim.nonfinite",
            path=path,
        )
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            _assert_finite_json_value(item, f"{path}[{i}]")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_json_value(v, f"{path}.{k}")


def _validate_aliases(
    aliases: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    if aliases is None:
        return {}
    if not isinstance(aliases, Mapping):
        raise ClaimError(
            f"aliases must be a mapping or None, got {type(aliases).__name__}",
            code="claim.invalid",
        )
    out: dict[str, tuple[str, ...]] = {}
    for k, v in aliases.items():
        canon = _require_non_empty_str(k, "aliases key")
        out[canon] = _require_str_tuple(v, f"aliases[{canon!r}]")
    return out


def _expanded_never_read(
    reach_report: ReachReport,
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> set[str]:
    never_read = set(reach_report.never_read)
    alias_map = _validate_aliases(aliases)
    if not alias_map:
        return never_read
    changed = True
    while changed:
        changed = False
        for canon, names in alias_map.items():
            group = {canon, *names}
            if (never_read & group) and not group.issubset(never_read):
                never_read |= group
                changed = True
    return never_read


def _check_reach(
    reach_report: object,
    cited_weights: tuple[str, ...],
    *,
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> str | None:
    alias_map = _validate_aliases(aliases)
    if reach_report is None:
        return None
    from arah.reach import ReachReport

    if not isinstance(reach_report, ReachReport):
        raise ClaimError(
            f"reach_report must be a ReachReport or None, got {type(reach_report).__name__}",
            code="claim.invalid",
        )
    never_read = _expanded_never_read(reach_report, alias_map)
    for w in cited_weights:
        if w in never_read:
            raise ClaimError(
                f"cited weight {w!r} appears in reach_report.never_read; "
                "cannot bind a claim to an unreached weight",
                code="claim.unreached",
                path=w,
            )
    return reach_report.inputs_digest


def _resolve_control_receipts(
    artifact_payload: Any,
    control_receipts: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if control_receipts is not None:
        if not isinstance(control_receipts, Mapping):
            raise ClaimError(
                f"control_receipts must be a mapping or None, "
                f"got {type(control_receipts).__name__}",
                code="claim.invalid_receipts",
            )
        return control_receipts
    if isinstance(artifact_payload, Mapping) and "control_receipts" in artifact_payload:
        embedded = artifact_payload["control_receipts"]
        if not isinstance(embedded, Mapping):
            raise ClaimError(
                f"artifact_payload['control_receipts'] must be a mapping, "
                f"got {type(embedded).__name__}",
                code="claim.invalid_receipts",
            )
        return embedded
    return None


def _verify_control_receipts(
    required_controls: tuple[str, ...],
    controls_present: tuple[str, ...],
    config_digest: str,
    control_receipts: Mapping[str, Any] | None,
) -> tuple[bool, dict[str, str]]:
    """Return ``(all_verified, receipt_digests)`` for ``required_controls``."""
    if not required_controls:
        return False, {}
    present_set = set(controls_present)
    if not set(required_controls).issubset(present_set):
        return False, {}
    if control_receipts is None:
        return False, {}
    if not isinstance(control_receipts, Mapping):
        raise ClaimError(
            f"control_receipts must be a mapping or None, got {type(control_receipts).__name__}",
            code="claim.invalid_receipts",
        )
    receipt_digests: dict[str, str] = {}
    for ctrl in required_controls:
        rcpt = control_receipts.get(ctrl)
        if not isinstance(rcpt, Mapping):
            return False, {}
        if rcpt.get("passed") is not True:
            return False, {}
        rcpt_cfg = rcpt.get("config_digest")
        if rcpt_cfg is not None and rcpt_cfg != config_digest:
            return False, {}
        raw_dig = rcpt.get("receipt_digest", rcpt.get("digest"))
        if raw_dig is not None:
            if type(raw_dig) is not str or _HEX64_RE.fullmatch(raw_dig) is None:
                return False, {}
            receipt_digests[ctrl] = raw_dig
        else:
            try:
                receipt_digests[ctrl] = canonical_digest(_thaw_json_value(rcpt))
            except ArahError:
                return False, {}
    return True, receipt_digests


@dataclass(frozen=True)
class ArtifactClaim:
    """A claim cryptographically bound to a field inside a canonical artifact payload.

    Direct construction (and :func:`dataclasses.replace`) is refused so callers cannot hand-type
    ``observed_value`` or forge a binding; build instances via :func:`bind_artifact_claim` or
    deserialize unverified snapshots via :meth:`from_json`.
    """

    claim_id: str
    statement: str
    artifact_digest: str
    field_path: str
    observed_value: Any
    config_digest: str
    controls_present: tuple[str, ...]
    required_controls: tuple[str, ...]
    cited_weights: tuple[str, ...]
    claim: Claim

    def __post_init__(self) -> None:
        if _ALLOW_BIND.get() is not _BIND_TOKEN:
            raise ClaimError(
                "ArtifactClaim cannot be constructed or mutated directly; "
                "use bind_artifact_claim(artifact_payload, field_path, ...) so observed_value "
                "and artifact_digest are extracted strictly from the artifact",
                code="claim.direct_construction",
            )
        _require_non_empty_str(self.claim_id, "ArtifactClaim.claim_id")
        _require_non_empty_str(self.statement, "ArtifactClaim.statement")
        _require_hex64(self.artifact_digest, "ArtifactClaim.artifact_digest")
        _split_field_path(self.field_path)
        _require_hex64(self.config_digest, "ArtifactClaim.config_digest")
        if not isinstance(self.controls_present, tuple) or any(
            type(c) is not str or not c.strip() for c in self.controls_present
        ):
            raise ClaimError(
                "ArtifactClaim.controls_present must be a tuple of non-empty strings",
                code="claim.invalid",
            )
        if not isinstance(self.required_controls, tuple) or any(
            type(c) is not str or not c.strip() for c in self.required_controls
        ):
            raise ClaimError(
                "ArtifactClaim.required_controls must be a tuple of non-empty strings",
                code="claim.invalid",
            )
        if not isinstance(self.cited_weights, tuple) or any(
            type(w) is not str or not w.strip() for w in self.cited_weights
        ):
            raise ClaimError(
                "ArtifactClaim.cited_weights must be a tuple of non-empty strings",
                code="claim.invalid",
            )
        if not isinstance(self.claim, Claim):
            raise ClaimError(
                f"ArtifactClaim.claim must be a Claim, got {type(self.claim).__name__}",
                code="claim.invalid",
            )
        if self.claim.statement != self.statement:
            raise ClaimError(
                "ArtifactClaim.statement must match underlying Claim.statement",
                code="claim.invalid",
            )
        thawed_obs = _thaw_json_value(self.observed_value)
        _assert_finite_json_value(thawed_obs, self.field_path)
        try:
            obs_copy = canonical_loads(canonical_dumps(thawed_obs))
        except ArahError as exc:
            raise ClaimError(
                f"ArtifactClaim.observed_value is not canonical-JSON representable: {exc}",
                code="claim.invalid",
            ) from None
        object.__setattr__(self, "observed_value", _freeze_json_value(obs_copy))

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "artifact_digest": self.artifact_digest,
            "field_path": self.field_path,
            "observed_value": canonical_loads(
                canonical_dumps(_thaw_json_value(self.observed_value))
            ),
            "config_digest": self.config_digest,
            "controls_present": list(self.controls_present),
            "required_controls": list(self.required_controls),
            "cited_weights": list(self.cited_weights),
            "claim": self.claim.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ArtifactClaim:
        """Strictly deserialize an :class:`ArtifactClaim`.

        The underlying :class:`~arah.claims.Claim` is loaded via :meth:`Claim.from_json`,
        which automatically demotes any serialized ``checked``/``formal`` status to
        ``heuristic`` until re-verified.
        """
        if not isinstance(data, Mapping) or set(data) != _ARTIFACT_CLAIM_KEYS:
            raise ClaimError(
                f"ArtifactClaim JSON must have exact keys {sorted(_ARTIFACT_CLAIM_KEYS)}",
                code="claim.invalid",
            )
        claim = Claim.from_json(data["claim"])
        for list_field in ("controls_present", "required_controls", "cited_weights"):
            if not isinstance(data[list_field], list):
                raise ClaimError(
                    f"ArtifactClaim.{list_field} must be a list in JSON",
                    code="claim.invalid",
                )
        controls_present = _require_str_tuple(
            data["controls_present"], "ArtifactClaim.controls_present"
        )
        required_controls = _require_str_tuple(
            data["required_controls"], "ArtifactClaim.required_controls"
        )
        cited_weights = _require_str_tuple(data["cited_weights"], "ArtifactClaim.cited_weights")
        try:
            obs_copy = canonical_loads(canonical_dumps(data["observed_value"]))
        except ArahError as exc:
            raise ClaimError(
                f"ArtifactClaim.observed_value is not canonical JSON: {exc}",
                code="claim.invalid",
            ) from None
        reset = _ALLOW_BIND.set(_BIND_TOKEN)
        try:
            return cls(
                claim_id=data["claim_id"],
                statement=data["statement"],
                artifact_digest=data["artifact_digest"],
                field_path=data["field_path"],
                observed_value=obs_copy,
                config_digest=data["config_digest"],
                controls_present=controls_present,
                required_controls=required_controls,
                cited_weights=cited_weights,
                claim=claim,
            )
        finally:
            _ALLOW_BIND.reset(reset)


def bind_artifact_claim(
    claim_id: str,
    statement: str,
    artifact_payload: Any,
    field_path: str,
    *,
    config_digest: str,
    exactness: Exactness | str = Exactness.empirical,
    required_controls: Sequence[str] = ("matched_random",),
    controls_present: Sequence[str] = (),
    cited_weights: Sequence[str] = (),
    reach_report: ReachReport | None = None,
    aliases: Mapping[str, Sequence[str]] | None = None,
    shipped_config_digest: str | None = None,
    error_bound: float | None = None,
    control_receipts: Mapping[str, Any] | None = None,
) -> ArtifactClaim:
    """Bind a claim strictly to ``field_path`` inside ``artifact_payload``.

    Never accepts a caller-typed metric number: ``observed_value`` is extracted directly by
    walking ``field_path`` in ``artifact_payload`` and bound to its canonical SHA-256 digest.
    Refuses missing fields (``claim.missing_field``), non-finite observed metrics
    (``claim.nonfinite``), unreached weights in ``reach_report.never_read``
    (``claim.unreached``, expanding across tied ``aliases`` when supplied), and config carryover
    mismatches (``claim.config_mismatch``). Promotes to ``Status.checked`` strictly when all
    ``required_controls`` are present with verified passing receipts; otherwise keeps
    ``Status.heuristic``.
    """
    cid = _require_non_empty_str(claim_id, "claim_id")
    stmt = _require_non_empty_str(statement, "statement")
    cfg = _require_hex64(config_digest, "config_digest")
    ex: Exactness = _enum(Exactness, exactness, "exactness")
    req_ctrls = _require_str_tuple(required_controls, "required_controls")
    pres_ctrls = _require_str_tuple(controls_present, "controls_present")
    weights = _require_str_tuple(cited_weights, "cited_weights")

    if shipped_config_digest is not None:
        shipped = _require_hex64(shipped_config_digest, "shipped_config_digest")
        if shipped != cfg:
            raise ClaimError(
                f"config carryover refused: claim config_digest {cfg!r} != "
                f"shipped_config_digest {shipped!r}",
                code="claim.config_mismatch",
            )

    reach_inputs_digest = _check_reach(reach_report, weights, aliases=aliases)

    try:
        art_digest = canonical_digest(artifact_payload)
    except ArahError as exc:
        raise ClaimError(
            f"artifact_payload is not canonical-JSON representable: {exc}",
            code="claim.invalid",
        ) from None

    raw_val = _extract_field_path(artifact_payload, field_path)
    _assert_finite_json_value(raw_val, field_path)
    obs_val = canonical_loads(canonical_dumps(raw_val))
    obs_digest = canonical_digest(obs_val)

    effective_receipts = _resolve_control_receipts(artifact_payload, control_receipts)
    controls_ok, receipt_digests = _verify_control_receipts(
        req_ctrls, pres_ctrls, cfg, effective_receipts
    )

    binding_evidence: dict[str, Any] = {
        "kind": "artifact_binding",
        "claim_id": cid,
        "artifact_digest": art_digest,
        "field_path": field_path,
        "observed_value_digest": obs_digest,
        "config_digest": cfg,
        "controls_present": list(pres_ctrls),
        "required_controls": list(req_ctrls),
        "cited_weights": list(weights),
    }
    if reach_inputs_digest is not None:
        binding_evidence["reach_inputs_digest"] = reach_inputs_digest
    if receipt_digests:
        binding_evidence["control_receipt_digests"] = receipt_digests

    if controls_ok:
        claim = Claim._from_verified(
            stmt,
            ex,
            Status.checked,
            [binding_evidence],
            error_bound,
            _VERIFIER_TOKEN,
        )
    else:
        claim = Claim(
            stmt,
            ex,
            Status.heuristic,
            error_bound,
            _encode_evidence([binding_evidence]),
        )

    reset = _ALLOW_BIND.set(_BIND_TOKEN)
    try:
        return ArtifactClaim(
            claim_id=cid,
            statement=stmt,
            artifact_digest=art_digest,
            field_path=field_path,
            observed_value=obs_val,
            config_digest=cfg,
            controls_present=pres_ctrls,
            required_controls=req_ctrls,
            cited_weights=weights,
            claim=claim,
        )
    finally:
        _ALLOW_BIND.reset(reset)


def _find_binding_evidence(claim: Claim) -> Mapping[str, Any] | None:
    for entry in claim.evidence:
        if entry.get("kind") == "artifact_binding":
            return entry
        unver = entry.get("unverified_since_load")
        if isinstance(unver, Mapping):
            inner = unver.get("evidence")
            if isinstance(inner, list):
                for item in inner:
                    if isinstance(item, Mapping) and item.get("kind") == "artifact_binding":
                        return item
    return None


def verify_artifact_claim(
    artifact_claim: ArtifactClaim,
    artifact_payload: Any,
    *,
    shipped_config_digest: str | None = None,
    reach_report: ReachReport | None = None,
    aliases: Mapping[str, Sequence[str]] | None = None,
    control_receipts: Mapping[str, Any] | None = None,
) -> bool:
    """Re-verify an :class:`ArtifactClaim` against ``artifact_payload`` and runtime constraints.

    Raises :class:`~arah.errors.ClaimError` on digest mismatch, missing field, value mismatch,
    internal evidence tampering, config mismatch, unreached cited weight, or failing control
    receipts. Returns ``True`` when every check passes.
    """
    if not isinstance(artifact_claim, ArtifactClaim):
        raise ClaimError(
            f"artifact_claim must be an ArtifactClaim, got {type(artifact_claim).__name__}",
            code="claim.invalid",
        )
    if shipped_config_digest is not None:
        shipped = _require_hex64(shipped_config_digest, "shipped_config_digest")
        if shipped != artifact_claim.config_digest:
            raise ClaimError(
                f"config mismatch: claim config_digest {artifact_claim.config_digest!r} != "
                f"shipped_config_digest {shipped!r}",
                code="claim.config_mismatch",
            )

    _check_reach(reach_report, artifact_claim.cited_weights, aliases=aliases)

    try:
        actual_digest = canonical_digest(artifact_payload)
    except ArahError as exc:
        raise ClaimError(
            f"artifact_payload is not canonical-JSON representable: {exc}",
            code="claim.invalid",
        ) from None

    if actual_digest != artifact_claim.artifact_digest:
        raise ClaimError(
            f"artifact digest mismatch: expected {artifact_claim.artifact_digest!r}, "
            f"got {actual_digest!r}",
            code="claim.digest_mismatch",
        )

    extracted = _extract_field_path(artifact_payload, artifact_claim.field_path)
    _assert_finite_json_value(extracted, artifact_claim.field_path)

    extracted_canon = canonical_dumps(extracted)
    claimed_canon = canonical_dumps(_thaw_json_value(artifact_claim.observed_value))
    if extracted_canon != claimed_canon:
        raise ClaimError(
            f"observed_value mismatch at {artifact_claim.field_path!r}: "
            f"claim has {claimed_canon}, artifact has {extracted_canon}",
            code="claim.value_mismatch",
            path=artifact_claim.field_path,
        )

    binding_ev = _find_binding_evidence(artifact_claim.claim)
    if binding_ev is None:
        raise ClaimError(
            "underlying Claim is missing artifact_binding evidence",
            code="claim.digest_mismatch",
        )
    if (
        binding_ev.get("claim_id") != artifact_claim.claim_id
        or binding_ev.get("artifact_digest") != artifact_claim.artifact_digest
        or binding_ev.get("field_path") != artifact_claim.field_path
        or binding_ev.get("config_digest") != artifact_claim.config_digest
        or binding_ev.get("observed_value_digest") != canonical_digest(extracted)
        or binding_ev.get("cited_weights") != list(artifact_claim.cited_weights)
        or binding_ev.get("controls_present") != list(artifact_claim.controls_present)
        or binding_ev.get("required_controls") != list(artifact_claim.required_controls)
    ):
        raise ClaimError(
            "underlying Claim artifact_binding evidence does not match ArtifactClaim fields",
            code="claim.value_mismatch",
            path=artifact_claim.field_path,
        )

    effective_receipts = _resolve_control_receipts(artifact_payload, control_receipts)
    has_recorded_receipts = "control_receipt_digests" in binding_ev
    recorded_receipts = binding_ev.get("control_receipt_digests")

    if artifact_claim.claim.status is Status.checked and not has_recorded_receipts:
        raise ClaimError(
            "checked ArtifactClaim is missing control_receipt_digests in binding evidence",
            code="claim.control_mismatch",
        )

    if has_recorded_receipts and (
        not artifact_claim.required_controls
        or not isinstance(recorded_receipts, Mapping)
        or set(recorded_receipts) != set(artifact_claim.required_controls)
        or any(
            type(v) is not str or _HEX64_RE.fullmatch(v) is None for v in recorded_receipts.values()
        )
    ):
        raise ClaimError(
            "ArtifactClaim has invalid control_receipt_digests in binding evidence",
            code="claim.control_mismatch",
        )

    if effective_receipts is not None and (
        artifact_claim.claim.status is Status.checked or has_recorded_receipts
    ):
        ok, receipt_digests = _verify_control_receipts(
            artifact_claim.required_controls,
            artifact_claim.controls_present,
            artifact_claim.config_digest,
            effective_receipts,
        )
        if not ok:
            raise ClaimError(
                "ArtifactClaim failed control_receipts verification",
                code="claim.control_mismatch",
            )
        if not isinstance(recorded_receipts, Mapping) or dict(recorded_receipts) != receipt_digests:
            raise ClaimError(
                "control_receipt_digests do not match artifact_binding evidence",
                code="claim.control_mismatch",
            )

    return True


_CHECK_FAILURE_CODES = frozenset(
    {
        "claim.digest_mismatch",
        "claim.missing_field",
        "claim.nonfinite",
        "claim.value_mismatch",
        "claim.config_mismatch",
        "claim.unreached",
        "claim.control_mismatch",
    }
)


def check_artifact_claim(
    artifact_claim: ArtifactClaim,
    artifact_payload: Any,
    *,
    shipped_config_digest: str | None = None,
    reach_report: ReachReport | None = None,
    aliases: Mapping[str, Sequence[str]] | None = None,
    control_receipts: Mapping[str, Any] | None = None,
) -> bool:
    """Boolean companion to :func:`verify_artifact_claim` returning ``False`` on verification
    or integrity failures (including malformed non-canonical ``artifact_payload``) instead of
    raising :class:`~arah.errors.ClaimError`.

    Re-raises :class:`~arah.errors.ClaimError` (``claim.invalid`` / ``claim.invalid_receipts``)
    when caller arguments are malformed (e.g. non-``ArtifactClaim``, invalid hex64
    ``shipped_config_digest``, invalid ``reach_report``/``aliases``, or non-mapping
    ``control_receipts``).
    """
    if not isinstance(artifact_claim, ArtifactClaim):
        raise ClaimError(
            f"artifact_claim must be an ArtifactClaim, got {type(artifact_claim).__name__}",
            code="claim.invalid",
        )
    if shipped_config_digest is not None:
        _require_hex64(shipped_config_digest, "shipped_config_digest")
    _validate_aliases(aliases)
    if reach_report is not None:
        from arah.reach import ReachReport

        if not isinstance(reach_report, ReachReport):
            raise ClaimError(
                f"reach_report must be a ReachReport or None, got {type(reach_report).__name__}",
                code="claim.invalid",
            )
    if control_receipts is not None and not isinstance(control_receipts, Mapping):
        raise ClaimError(
            f"control_receipts must be a mapping or None, got {type(control_receipts).__name__}",
            code="claim.invalid_receipts",
        )
    try:
        canonical_digest(artifact_payload)
    except ArahError:
        return False

    try:
        return verify_artifact_claim(
            artifact_claim,
            artifact_payload,
            shipped_config_digest=shipped_config_digest,
            reach_report=reach_report,
            aliases=aliases,
            control_receipts=control_receipts,
        )
    except ClaimError as exc:
        if exc.code in _CHECK_FAILURE_CODES:
            return False
        raise
