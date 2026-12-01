"""Multiplicity-controlled claim family certification via arbitrary-dependence e-BH (CLAIM.4).

Reuses :func:`arah.eval.sequential.e_bh` (Wang-Ramdas 2022) and promotes strictly the rejected
family members to ``Status.checked`` via :meth:`arah.claims.Claim._from_verified`; all
non-rejected members stay ``Status.heuristic``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from arah._canonical import canonical_dumps, canonical_loads
from arah.claims import (
    _VERIFIER_TOKEN,
    Claim,
    Exactness,
    Status,
    _encode_evidence,
    _enum,
)
from arah.errors import ArahError, ClaimError, EvalError
from arah.eval.sequential import e_bh

__all__ = [
    "FamilyCertItem",
    "FamilyCertificationResult",
    "certify_claim_family",
]


def _check_non_empty_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(f"{what} must be a non-empty str, got {value!r}", code="claim.invalid")
    return value


def _check_nonneg_finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real number >= 0 (not bool), got {value!r}",
            code="claim.invalid",
        )
    try:
        out = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}", code="claim.overflow"
        ) from None
    if not math.isfinite(out) or out < 0.0:
        raise ClaimError(f"{what} must be finite and >= 0, got {value!r}", code="claim.invalid")
    return out + 0.0


def _check_open_unit(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real number in (0, 1) (not bool), got {value!r}",
            code="claim.invalid",
        )
    try:
        out = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}", code="claim.overflow"
        ) from None
    if not math.isfinite(out) or not (0.0 < out < 1.0):
        raise ClaimError(f"{what} must lie strictly in (0, 1), got {value!r}", code="claim.invalid")
    return out + 0.0


@dataclass(frozen=True)
class FamilyCertItem:
    """One candidate claim and its nonnegative e-value inside a multiplicity-controlled family."""

    claim_id: str
    statement: str
    e_value: float
    exactness: Exactness = Exactness.empirical
    evidence: tuple[dict[str, Any], ...] = ()
    error_bound: float | None = None

    def __post_init__(self) -> None:
        _check_non_empty_str(self.claim_id, "FamilyCertItem.claim_id")
        _check_non_empty_str(self.statement, "FamilyCertItem.statement")
        ev_val = _check_nonneg_finite(self.e_value, "FamilyCertItem.e_value")
        ex: Exactness = _enum(Exactness, self.exactness, "FamilyCertItem.exactness")

        if isinstance(self.evidence, str | bytes) or not isinstance(self.evidence, Sequence):
            raise ClaimError(
                f"FamilyCertItem.evidence must be a sequence of dicts, "
                f"got {type(self.evidence).__name__}",
                code="claim.invalid",
            )
        copied: list[dict[str, Any]] = []
        for idx, item in enumerate(self.evidence):
            if not isinstance(item, Mapping):
                raise ClaimError(
                    f"FamilyCertItem.evidence[{idx}] must be a mapping, got {type(item).__name__}",
                    code="claim.invalid",
                )
            try:
                copied.append(canonical_loads(canonical_dumps(dict(item))))
            except ArahError as exc:
                raise ClaimError(
                    f"FamilyCertItem.evidence[{idx}] is not canonical JSON: {exc}",
                    code="claim.invalid",
                ) from None

        if ex is Exactness.approximate:
            if isinstance(self.error_bound, bool) or not isinstance(self.error_bound, numbers.Real):
                raise ClaimError(
                    f"FamilyCertItem with exactness='approximate' needs error_bound > 0, "
                    f"got {self.error_bound!r}",
                    code="claim.invalid",
                )
            try:
                eb_val = float(self.error_bound)
            except OverflowError:
                raise ClaimError(
                    f"FamilyCertItem.error_bound overflows float64, got {self.error_bound!r}",
                    code="claim.overflow",
                ) from None
            if not math.isfinite(eb_val) or eb_val <= 0.0:
                raise ClaimError(
                    f"FamilyCertItem with exactness='approximate' needs error_bound > 0, "
                    f"got {self.error_bound!r}",
                    code="claim.invalid",
                )
            bound: float | None = eb_val + 0.0
        else:
            if self.error_bound is not None:
                raise ClaimError(
                    f"FamilyCertItem.error_bound is only allowed for approximate claims, "
                    f"got {self.error_bound!r} for {ex.value}",
                    code="claim.invalid",
                )
            bound = None

        object.__setattr__(self, "e_value", ev_val)
        object.__setattr__(self, "exactness", ex)
        object.__setattr__(self, "evidence", tuple(copied))
        object.__setattr__(self, "error_bound", bound)


@dataclass(frozen=True)
class FamilyCertificationResult:
    """Outcome of arbitrary-dependence e-BH certification across a claim family."""

    alpha: float
    n_tested: int
    certified_ids: tuple[str, ...]
    uncertified_ids: tuple[str, ...]
    claims: Mapping[str, Claim]
    ebh_threshold: float
    fdr_bound: float
    k_star: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.claims, Mapping):
            raise ClaimError(
                f"FamilyCertificationResult.claims must be a mapping, "
                f"got {type(self.claims).__name__}",
                code="claim.invalid",
            )
        object.__setattr__(self, "claims", MappingProxyType(dict(self.claims)))

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "alpha": self.alpha,
            "n_tested": self.n_tested,
            "k_star": self.k_star,
            "certified_ids": list(self.certified_ids),
            "uncertified_ids": list(self.uncertified_ids),
            "claims": {cid: c.to_json() for cid, c in self.claims.items()},
            "ebh_threshold": self.ebh_threshold,
            "fdr_bound": self.fdr_bound,
        }


def certify_claim_family(
    items: Sequence[FamilyCertItem],
    *,
    alpha: float = 0.05,
) -> FamilyCertificationResult:
    """Certify a family of claims under arbitrary dependence via Wang-Ramdas e-BH.

    Refuses empty families, duplicate ``claim_id``s, non-``FamilyCertItem`` entries, or invalid
    ``alpha``/e-values with :class:`~arah.errors.ClaimError`. Items selected by
    :func:`~arah.eval.sequential.e_bh` are promoted to ``Status.checked`` with full multiplicity
    evidence; non-selected items remain strictly at ``Status.heuristic``.
    """
    if isinstance(items, str | bytes) or not isinstance(items, Sequence):
        raise ClaimError(
            f"items must be a non-empty sequence of FamilyCertItem, got {type(items).__name__}",
            code="claim.invalid",
        )
    if len(items) == 0:
        raise ClaimError("items must be non-empty", code="claim.invalid")

    a = _check_open_unit(alpha, "alpha")

    seen_ids: set[str] = set()
    e_values: list[float] = []
    for idx, item in enumerate(items):
        if not isinstance(item, FamilyCertItem):
            raise ClaimError(
                f"items[{idx}] must be a FamilyCertItem, got {type(item).__name__}",
                code="claim.invalid",
            )
        if item.claim_id in seen_ids:
            raise ClaimError(
                f"duplicate claim_id {item.claim_id!r} in claim family",
                code="claim.duplicate_id",
            )
        seen_ids.add(item.claim_id)
        e_values.append(item.e_value)

    try:
        ebh = e_bh(e_values, alpha=a)
    except EvalError as exc:
        raise ClaimError(str(exc), code="claim.invalid") from None

    rejected_set = set(ebh.rejected_indices)
    certified_ids: list[str] = []
    uncertified_ids: list[str] = []
    claims_map: dict[str, Claim] = {}

    for idx, item in enumerate(items):
        is_rejected = idx in rejected_set
        ebh_evidence: dict[str, Any] = {
            "kind": "e_bh_certification",
            "claim_id": item.claim_id,
            "family_size": ebh.n_hypotheses,
            "alpha": ebh.alpha,
            "e_value": item.e_value,
            "ebh_threshold": ebh.threshold,
            "k_star": ebh.k_star,
            "fdr_bound": ebh.fdr_bound,
            "dependence": ebh.dependence,
            "rejected": is_rejected,
        }
        combined_ev: list[Mapping[str, Any]] = [*item.evidence, ebh_evidence]
        if is_rejected:
            claim = Claim._from_verified(
                item.statement,
                item.exactness,
                Status.checked,
                combined_ev,
                item.error_bound,
                _VERIFIER_TOKEN,
            )
            certified_ids.append(item.claim_id)
        else:
            claim = Claim(
                item.statement,
                item.exactness,
                Status.heuristic,
                item.error_bound,
                _encode_evidence(combined_ev),
            )
            uncertified_ids.append(item.claim_id)
        claims_map[item.claim_id] = claim

    return FamilyCertificationResult(
        alpha=ebh.alpha,
        n_tested=ebh.n_hypotheses,
        certified_ids=tuple(certified_ids),
        uncertified_ids=tuple(uncertified_ids),
        claims=MappingProxyType(claims_map),
        ebh_threshold=ebh.threshold,
        fdr_bound=ebh.fdr_bound,
        k_star=ebh.k_star,
    )
