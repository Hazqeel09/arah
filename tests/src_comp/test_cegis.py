"""Tests for arah.src_comp.cegis (statistical & exhaustive CEGIS loop)."""

from __future__ import annotations

import json

import pytest
import torch

from arah.claims import Status
from arah.errors import SourceError
from arah.eval.contracts import ContractVerdict, EvidenceKind, FiniteDomain, IdentityContract
from arah.src_comp.cegis import CounterexampleRegion, run_cegis


def test_cegis_exhaustive_converges_and_seals_exhaustive_claim() -> None:
    p = 5
    domain_inputs = [torch.tensor([a, b], dtype=torch.int64) for a in range(p) for b in range(p)]
    exact_domain = FiniteDomain(
        name="Z5xZ5",
        size=p * p,
        domain_digest=FiniteDomain.digest_of(domain_inputs),
    )

    # Start with a buggy table that gets 2 entries wrong; proposer repairs one entry per round
    table: dict[tuple[int, int], int] = {(a, b): (a + b) % p for a in range(p) for b in range(p)}
    table[(1, 2)] = 0  # should be 3
    table[(4, 4)] = 1  # should be 3

    def _model(x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(table[(int(x[0].item()), int(x[1].item()))], dtype=torch.int64)

    def _proposer(verdict: ContractVerdict, region: CounterexampleRegion) -> None:
        assert verdict.passed is False
        assert verdict.counterexample is not None
        a_i = round(region.center[0])
        b_i = round(region.center[1])
        table[(a_i, b_i)] = (a_i + b_i) % p

    contract = IdentityContract(
        name="z5_mod_add",
        reference=lambda x: (x[0] + x[1]) % p,
        exact=True,
    )

    result = run_cegis(
        _model,
        contract,
        _proposer,
        domain_inputs,
        max_rounds=6,
        exact_domain=exact_domain,
        lipschitz=2.0,
        claim_statement="Table matches (a + b) mod 5 exhaustively",
    )

    assert result.converged is True
    assert result.n_rounds == 3  # 2 repair rounds + 1 passing verification round
    assert result.evidence_kind == "exhaustive"
    assert result.final_verdict.passed is True
    assert result.final_verdict.evidence_kind is EvidenceKind.exhaustive
    assert len(result.failing_regions) == 2
    assert all(r.radius > 0.0 for r in result.failing_regions)
    assert result.claim is not None
    assert result.claim.status is Status.checked
    assert result.eprocess_result is None
    assert json.dumps(result.to_json(), allow_nan=False)


def test_cegis_sampled_with_mcshane_whitney_and_grapa_eprocess() -> None:
    # Linear model f(x) = w * x trying to match 2.0 * x over sampled continuous probes
    probes = [torch.tensor([float(i) * 0.25], dtype=torch.float64) for i in range(-10, 11)]
    contract = IdentityContract(
        name="linear_scale_2x",
        reference=lambda x: 2.0 * x,
        atol=1e-6,
        rtol=0.0,
    )

    state = {"w": 1.0}

    def _make_model(w_val: float):
        return lambda x: w_val * x

    seen_regions: list[CounterexampleRegion] = []

    def _proposer(verdict: ContractVerdict, region: CounterexampleRegion):
        seen_regions.append(region)
        state["w"] = 2.0
        return _make_model(state["w"])

    # Provide Lipschitz-consistent training error anchors near the failing region
    train_anchors = [
        torch.tensor([-2.5], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    ]
    train_errors = [2.5, 0.0]

    result = run_cegis(
        _make_model(state["w"]),
        contract,
        _proposer,
        probes,
        max_rounds=5,
        exact_domain=None,
        lipschitz=1.5,
        alpha=0.05,
        train_anchors=train_anchors,
        train_errors=train_errors,
    )

    assert result.converged is True
    assert result.n_rounds == 2
    assert result.evidence_kind == "sampled"
    assert len(seen_regions) == 1
    assert seen_regions[0].radius > 0.0
    assert seen_regions[0].n_train_anchors >= 2
    assert seen_regions[0].lower_bound <= seen_regions[0].upper_bound
    assert result.eprocess_result is not None
    assert result.eprocess_result.n_obs == len(probes)
    assert result.eprocess_result.e_value > 1.0
    assert result.claim is not None
    assert result.claim.status is Status.checked
    assert json.dumps(result.to_json(), allow_nan=False)


def test_cegis_non_converging_hits_max_rounds_cleanly() -> None:
    probes = [torch.tensor([1.0], dtype=torch.float64)]
    contract = IdentityContract(
        name="always_mismatch",
        reference=lambda x: x + 10.0,
        atol=1e-6,
        rtol=0.0,
    )

    result = run_cegis(
        lambda x: x,
        contract,
        lambda verdict, region: None,
        probes,
        max_rounds=3,
        lipschitz=2.0,
    )
    assert result.converged is False
    assert result.n_rounds == 3
    assert result.claim is None
    assert result.final_verdict.passed is False
    assert len(result.failing_regions) == 3


def test_cegis_strict_validation() -> None:
    probes = [torch.tensor([1.0], dtype=torch.float64)]
    contract = IdentityContract(name="id", reference=lambda x: x, atol=1e-6, rtol=0.0)

    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, max_rounds=True)  # type: ignore[arg-type]
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, alpha=1.0)
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, alpha=float("nan"))
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, lipschitz=-1.0)
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, lipschitz=10**400)
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, lipschitz=1 + 2j)  # type: ignore[arg-type]
    with pytest.raises(SourceError):
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, claim_statement="bad\ud800str")
    with pytest.raises(SourceError):
        CounterexampleRegion(
            center=(0.0,),
            radius=0.1,
            lipschitz=1.0,
            lower_bound=2.0,
            upper_bound=1.0,
            n_train_anchors=1,
        )
