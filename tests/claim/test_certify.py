"""Tests for e-BH multiplicity-controlled family certification (CLAIM.4)."""

from __future__ import annotations

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.claim.certify import (
    FamilyCertificationResult,
    FamilyCertItem,
    certify_claim_family,
)
from arah.claims import Exactness, Status
from arah.errors import ClaimError
from arah.eval.sequential import e_bh


def test_certify_claim_family_promotes_only_ebh_rejected() -> None:
    # K = 4, alpha = 0.05 -> thresholds K/(alpha*k):
    # k=4: 20, k=3: 26.67, k=2: 40, k=1: 80
    # e-values [100.0, 45.0, 10.0, 1.0] -> k_star = 2 (threshold = 40.0)
    items = [
        FamilyCertItem("c1", "Arm 1 beats matched random", e_value=100.0),
        FamilyCertItem("c2", "Arm 2 beats matched random", e_value=45.0),
        FamilyCertItem("c3", "Arm 3 marginal", e_value=10.0),
        FamilyCertItem("c4", "Arm 4 null", e_value=1.0),
    ]
    res = certify_claim_family(items, alpha=0.05)
    assert isinstance(res, FamilyCertificationResult)
    ebh_ref = e_bh([100.0, 45.0, 10.0, 1.0], alpha=0.05)

    assert res.alpha == 0.05
    assert res.n_tested == 4
    assert res.k_star == ebh_ref.k_star == 2
    assert res.ebh_threshold == ebh_ref.threshold == 40.0
    assert res.fdr_bound == 0.05
    assert res.certified_ids == ("c1", "c2")
    assert res.uncertified_ids == ("c3", "c4")

    assert res.claims["c1"].status is Status.checked
    assert res.claims["c2"].status is Status.checked
    assert res.claims["c3"].status is Status.heuristic
    assert res.claims["c4"].status is Status.heuristic

    # Evidence carries full e-BH multiplicity metadata
    ev1 = res.claims["c1"].evidence[-1]
    assert ev1["family_size"] == 4
    assert ev1["alpha"] == 0.05
    assert ev1["e_value"] == 100.0
    assert ev1["ebh_threshold"] == 40.0
    assert ev1["k_star"] == 2
    assert ev1["dependence"] == "arbitrary"
    assert ev1["rejected"] is True

    # Claims mapping is immutable
    with pytest.raises(TypeError):
        res.claims["c5"] = res.claims["c1"]  # type: ignore[index]

    # Canonical JSON serializable
    text = canonical_dumps(res.to_json())
    parsed = canonical_loads(text)
    assert parsed["certified_ids"] == ["c1", "c2"]


def test_certify_claim_family_none_rejected_all_stay_heuristic() -> None:
    items = [
        FamilyCertItem("a", "Weak claim A", e_value=5.0),
        FamilyCertItem("b", "Weak claim B", e_value=19.9),
    ]
    res = certify_claim_family(items, alpha=0.05)
    assert res.certified_ids == ()
    assert res.uncertified_ids == ("a", "b")
    assert res.k_star == 0
    assert res.claims["a"].status is Status.heuristic
    assert res.claims["b"].status is Status.heuristic


def test_certify_claim_family_preserves_item_evidence_and_approximate_bound() -> None:
    items = [
        FamilyCertItem(
            "approx1",
            "Bounded approximation holds",
            e_value=50.0,
            exactness=Exactness.approximate,
            error_bound=0.02,
            evidence=({"source": "probe_v1"},),
        )
    ]
    res = certify_claim_family(items, alpha=0.05)
    assert res.certified_ids == ("approx1",)
    c = res.claims["approx1"]
    assert c.status is Status.checked
    assert c.exactness is Exactness.approximate
    assert c.error_bound == 0.02
    assert len(c.evidence) == 2
    assert c.evidence[0] == {"source": "probe_v1"}


def test_certify_claim_family_refuses_duplicates_empty_and_invalid_inputs() -> None:
    with pytest.raises(ClaimError):
        certify_claim_family([])

    with pytest.raises(ClaimError) as exc_dup:
        certify_claim_family(
            [
                FamilyCertItem("dup", "First", e_value=30.0),
                FamilyCertItem("dup", "Second", e_value=40.0),
            ]
        )
    assert exc_dup.value.code == "claim.duplicate_id"

    with pytest.raises(ClaimError):
        FamilyCertItem("bad_e", "Negative e", e_value=-1.0)

    with pytest.raises(ClaimError):
        FamilyCertItem("bad_nan", "NaN e", e_value=float("nan"))

    with pytest.raises(ClaimError):
        FamilyCertItem("bad_bool", "Bool e", e_value=True)  # type: ignore[arg-type]

    with pytest.raises(ClaimError):
        certify_claim_family([FamilyCertItem("ok", "Valid", e_value=25.0)], alpha=0.0)

    with pytest.raises(ClaimError):
        certify_claim_family([FamilyCertItem("ok", "Valid", e_value=25.0)], alpha=1.0)


def test_family_certification_result_freezes_claims_on_direct_construction() -> None:
    from arah.claims import empirical

    raw_claims = {"c1": empirical("Heuristic claim")}
    res = FamilyCertificationResult(
        alpha=0.05,
        n_tested=1,
        certified_ids=(),
        uncertified_ids=("c1",),
        claims=raw_claims,
        ebh_threshold=20.0,
        fdr_bound=0.05,
        k_star=0,
    )
    # Mutating caller dict does not mutate res.claims
    raw_claims["c2"] = empirical("Injected")
    assert "c2" not in res.claims
    with pytest.raises(TypeError):
        res.claims["c2"] = empirical("Injected")  # type: ignore[index]


def test_certify_huge_int_raises_claim_overflow() -> None:
    # LOW-2: 10**400 in float validators raises ClaimError(code="claim.overflow")
    with pytest.raises(ClaimError) as e1:
        FamilyCertItem("big_e", "Huge e-value", e_value=10**400)  # type: ignore[arg-type]
    assert e1.value.code == "claim.overflow"

    with pytest.raises(ClaimError) as e2:
        FamilyCertItem(
            "big_eb",
            "Huge error bound",
            e_value=30.0,
            exactness=Exactness.approximate,
            error_bound=10**400,  # type: ignore[arg-type]
        )
    assert e2.value.code == "claim.overflow"

    with pytest.raises(ClaimError) as e3:
        certify_claim_family(
            [FamilyCertItem("ok", "Valid", e_value=25.0)],
            alpha=10**400,  # type: ignore[arg-type]
        )
    assert e3.value.code == "claim.overflow"
