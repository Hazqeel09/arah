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
    # Use 101 probes so GRAPA anytime-valid e-process genuinely rejects H0: E[pass] <= 0.95
    probes = [torch.tensor([float(i) * 0.05], dtype=torch.float64) for i in range(-50, 51)]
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
    assert result.eprocess_result.rejected is True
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


def test_cegis_no_stale_anchor_poisoning_across_repair_rounds() -> None:
    # Round 1: error = 10.0 at x=0 -> Round 2: error = 0.5 at x=0 -> Round 3: error = 0.0
    probe = [torch.tensor([0.0], dtype=torch.float64)]
    dom = FiniteDomain(name="singleton_0", size=1, domain_digest=FiniteDomain.digest_of(probe))
    contract = IdentityContract(
        name="target_zero",
        reference=lambda x: torch.zeros_like(x),
        atol=0.0,
        rtol=0.0,
    )
    errors_by_round = [10.0, 0.5, 0.0]
    state = {"idx": 0}

    def _model(x: torch.Tensor) -> torch.Tensor:
        return x + errors_by_round[state["idx"]]

    def _proposer(_verdict: ContractVerdict, _region: CounterexampleRegion) -> None:
        state["idx"] += 1

    res = run_cegis(
        _model,
        contract,
        _proposer,
        probe,
        max_rounds=5,
        exact_domain=dom,
        lipschitz=2.0,
    )
    assert res.converged is True
    assert len(res.failing_regions) == 2
    assert res.failing_regions[0].lower_bound == pytest.approx(10.0)
    assert res.failing_regions[0].radius == pytest.approx(5.0)
    # Round 2 MUST report freshly observed err=0.5 and radius=0.25 (NOT stale 10.0!)
    assert res.failing_regions[1].lower_bound == pytest.approx(0.5)
    assert res.failing_regions[1].upper_bound == pytest.approx(0.5)
    assert res.failing_regions[1].radius == pytest.approx(0.25)


def test_cegis_lipschitz_strict_positive_and_subnormal_overflow() -> None:
    probes = [torch.tensor([1.0], dtype=torch.float64)]
    contract = IdentityContract(name="mismatch", reference=lambda x: x + 1.0, atol=0.0, rtol=0.0)

    # lipschitz == 0.0 must be rejected with src.invalid
    with pytest.raises(SourceError) as exc_zero:
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, lipschitz=0.0)
    assert exc_zero.value.code == "src.invalid"

    # Subnormal lipschitz=1e-320 causing margin / lipschitz overflow must raise src.overflow
    with pytest.raises(SourceError) as exc_ovf:
        run_cegis(lambda x: x, contract, lambda v, r: None, probes, lipschitz=1e-320)
    assert exc_ovf.value.code == "src.overflow"


def test_cegis_contract_type_and_strict_train_anchors() -> None:
    probes = [torch.tensor([1.0], dtype=torch.float64)]
    contract = IdentityContract(name="id", reference=lambda x: x, atol=1e-6, rtol=0.0)

    # Invalid contract type raises SourceError(code="src.invalid"), never AttributeError
    for bad_contract in (None, "not_a_contract", 42):
        with pytest.raises(SourceError) as exc_c:
            run_cegis(lambda x: x, bad_contract, lambda v, r: None, probes)  # type: ignore[arg-type]
        assert exc_c.value.code == "src.invalid"

    # Non-finite train_anchors raise SourceError(code="src.nonfinite") instead of silently coercing
    for bad_anchor in (
        [torch.tensor([float("nan")], dtype=torch.float64)],
        [[float("inf")]],
        [float("nan")],
    ):
        with pytest.raises(SourceError) as exc_nf:
            run_cegis(
                lambda x: x,
                contract,
                lambda v, r: None,
                probes,
                train_anchors=bad_anchor,
                train_errors=[0.0],
            )
        assert exc_nf.value.code == "src.nonfinite"

    with pytest.raises(SourceError) as exc_inv:
        run_cegis(
            lambda x: x,
            contract,
            lambda v, r: None,
            probes,
            train_anchors=["not_numeric"],
            train_errors=[0.0],
        )
    assert exc_inv.value.code == "src.invalid"


def test_cegis_sampled_n1_does_not_seal_checked_claim() -> None:
    # With n=1 sample at alpha=0.05, grapa_eprocess has e_value=1.0, rejected=False
    # -> MUST NOT set converged=True or seal a Status.checked claim!
    probes = [torch.tensor([1.0], dtype=torch.float64)]
    contract = IdentityContract(name="id_1", reference=lambda x: x, atol=1e-6, rtol=0.0)
    res = run_cegis(
        lambda x: x,
        contract,
        lambda v, r: None,
        probes,
        exact_domain=None,
        alpha=0.05,
    )
    assert res.final_verdict.passed is True
    assert res.eprocess_result is not None
    assert res.eprocess_result.rejected is False
    assert res.converged is False
    assert res.claim is None
