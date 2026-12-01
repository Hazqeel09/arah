"""Tests for two-layer exact/float claims and finite-precision barrier helpers (CLAIM.5)."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.claim.two_layer import (
    FloatLayer,
    MarginCertificate,
    RealLayer,
    SubULPReport,
    TwoLayerClaim,
    WeightGapCertificate,
    certify_real_layer,
    certify_topk_margin,
    check_sub_ulp_stagnation,
    double_rounding_bound,
    higham_gamma,
    hybrid_precision_drift,
    verify_weight_gap,
)
from arah.claims import Status
from arah.errors import ClaimError
from arah.eval.contracts import HardwareEnv


def test_real_layer_refuses_direct_formal_or_checked() -> None:
    rl = RealLayer("For all x in R^n, f(x) = Wx", theorem_ref="Thm. 1")
    assert rl.status is Status.speculative

    rl_h = RealLayer("Heuristic real statement", theorem_ref=None, status=Status.heuristic)
    assert rl_h.status is Status.heuristic

    with pytest.raises(ClaimError) as exc_info:
        RealLayer("Forged formal claim", theorem_ref="Thm. 1", status=Status.formal)
    assert exc_info.value.code == "claim.unverified_formal"

    with pytest.raises(ClaimError) as exc_info2:
        RealLayer("Forged checked claim", theorem_ref="Thm. 1", status=Status.checked)
    assert exc_info2.value.code == "claim.unverified_formal"


def test_certify_real_layer_and_json_demotion() -> None:
    artifact = {
        "theorem_ref": "Formal.Stats.WeightPerturb.schur_spectral_bound",
        "checker": "lean4",
        "passed": True,
        "source_digest": "a" * 64,
    }
    rl = certify_real_layer(
        "Schur spectral bound holds over R",
        "Formal.Stats.WeightPerturb.schur_spectral_bound",
        artifact,
    )
    assert rl.status is Status.formal
    assert rl.theorem_receipt_digest == canonical_digest(artifact)

    # Round-trip through JSON must demote formal -> heuristic
    loaded = RealLayer.from_json(canonical_loads(canonical_dumps(rl.to_json())))
    assert loaded.status is Status.heuristic

    # Failing theorem receipt must be refused
    bad_artifact = {**artifact, "passed": False}
    with pytest.raises(ClaimError) as exc_info:
        certify_real_layer(
            "Failed theorem",
            "Formal.Stats.WeightPerturb.schur_spectral_bound",
            bad_artifact,
        )
    assert exc_info.value.code == "claim.unverified_formal"


def test_verify_weight_gap_exact_dyadic_and_schur_ceiling() -> None:
    ideal = torch.tensor([[1.0, 2.0, -3.0], [0.5, -1.5, 4.0]], dtype=torch.float64)
    realized = ideal.to(torch.bfloat16)
    cert = verify_weight_gap(ideal, realized)
    assert isinstance(cert, WeightGapCertificate)

    # Exact Fraction verification of diff norms
    diff = [
        [
            Fraction(float(realized[i, j].to(torch.float64))) - Fraction(float(ideal[i, j]))
            for j in range(3)
        ]
        for i in range(2)
    ]
    exact_fro_sq = sum(d * d for row in diff for d in row)
    exact_max = max(abs(d) for row in diff for d in row)
    exact_linf = max(sum(abs(d) for d in row) for row in diff)
    exact_l1 = max(sum(abs(diff[i][j]) for i in range(2)) for j in range(3))

    assert cert.exact_norms.fro_sq.to_fraction() == exact_fro_sq
    assert cert.exact_norms.max_abs.to_fraction() == exact_max
    assert cert.exact_norms.l1.to_fraction() == exact_l1
    assert cert.exact_norms.linf.to_fraction() == exact_linf
    assert cert.frobenius >= math.sqrt(float(exact_fro_sq))
    assert cert.schur_spectral_upper >= min(
        math.sqrt(float(exact_l1 * exact_linf)),
        math.sqrt(float(exact_fro_sq)),
    )
    # Spectral norm of actual difference matrix is <= schur_spectral_upper
    diff_f64 = realized.to(torch.float64) - ideal
    actual_spectral = float(torch.linalg.matrix_norm(diff_f64, ord=2))
    assert actual_spectral <= cert.schur_spectral_upper + 1e-15

    # JSON round-trip
    loaded = WeightGapCertificate.from_json(canonical_loads(canonical_dumps(cert.to_json())))
    assert loaded == cert


def test_verify_weight_gap_identical_and_nonfinite() -> None:
    w = torch.tensor([[1.25, -0.5]], dtype=torch.float32)
    cert = verify_weight_gap(w, w.clone())
    assert cert.frobenius == 0.0
    assert cert.max_abs == 0.0
    assert cert.schur_spectral_upper == 0.0

    bad = torch.tensor([[float("nan"), 0.0]], dtype=torch.float32)
    with pytest.raises(ClaimError) as exc_info:
        verify_weight_gap(w, bad)
    assert exc_info.value.code == "claim.nonfinite"


def test_certify_topk_margin_exact_sharpness_at_2_delta() -> None:
    # Lean Theorem 5(b) exact sharpness: logits (2*delta, 0) have margin == 2*delta -> NOT stable!
    delta = 0.25
    sharp = torch.tensor([2.0 * delta, 0.0], dtype=torch.float64)
    cert_sharp = certify_topk_margin(sharp, delta, k=1)
    assert isinstance(cert_sharp, MarginCertificate)
    assert not cert_sharp.stable
    assert cert_sharp.min_margin == 0.5
    assert cert_sharp.required_margin == 0.5
    assert cert_sharp.headroom == 0.0
    assert cert_sharp.uncertified_indices == (0,)

    # Strictly above 2*delta -> certified stable!
    above = torch.tensor([math.nextafter(2.0 * delta, math.inf), 0.0], dtype=torch.float64)
    cert_ok = certify_topk_margin(above, delta, k=1)
    assert cert_ok.stable
    assert cert_ok.headroom > 0.0
    assert cert_ok.uncertified_indices == ()


def test_certify_topk_margin_batch_and_topk() -> None:
    logits = np.array(
        [
            [5.0, 4.0, 1.0, 0.0],  # top-2 gap: 4.0 - 1.0 = 3.0 > 1.0 (stable)
            [5.0, 2.0, 1.5, 0.0],  # top-2 gap: 2.0 - 1.5 = 0.5 <= 1.0 (unstable)
            [9.0, 8.0, 6.0, 1.0],  # top-2 gap: 8.0 - 6.0 = 2.0 > 1.0 (stable)
        ],
        dtype=np.float64,
    )
    cert = certify_topk_margin(logits, delta_inf=0.5, k=2)
    assert cert.k == 2
    assert cert.n_rows == 3
    assert not cert.stable
    assert cert.uncertified_indices == (1,)
    assert cert.min_margin == 0.5
    assert cert.required_margin == 1.0
    assert cert.headroom == -0.5

    # JSON round-trip
    loaded = MarginCertificate.from_json(canonical_loads(canonical_dumps(cert.to_json())))
    assert loaded == cert


def test_certify_topk_margin_validation() -> None:
    with pytest.raises(ClaimError):
        certify_topk_margin(torch.tensor([1.0, 2.0]), -0.1)
    with pytest.raises(ClaimError):
        certify_topk_margin(torch.tensor([1.0, 2.0]), 0.1, k=2)
    with pytest.raises(ClaimError):
        certify_topk_margin(torch.tensor([1.0, float("nan")]), 0.1)
    with pytest.raises(ClaimError):
        certify_topk_margin(torch.tensor([1.0]), 0.1)


def test_two_layer_claim_separates_real_and_float_layers() -> None:
    ideal = torch.tensor([[1.0, 0.5], [-0.25, 2.0]], dtype=torch.float64)
    realized = ideal.to(torch.float16)
    wg = verify_weight_gap(ideal, realized)
    mc = certify_topk_margin(torch.tensor([3.0, 1.0, 0.0]), delta_inf=0.25, k=1)
    hw = HardwareEnv.capture("cpu", dtype=torch.float16)

    tlc = TwoLayerClaim(
        claim_id="tlc-1",
        real_layer=RealLayer(
            statement="Exact linear operator preserves subspace",
            theorem_ref="Prop. 2",
            status=Status.heuristic,
        ),
        float_layer=FloatLayer(
            bounded_quantity="output_logit_drift",
            norm="linf",
            input_domain="||x||_2 <= 1",
            method="schur_spectral_upper",
            dtype="float16",
            hardware_env=hw,
            weight_gap=wg,
            margin_cert=mc,
        ),
    )
    assert tlc.real_layer.status is Status.heuristic
    assert tlc.float_layer.weight_gap == wg
    assert tlc.float_layer.margin_cert == mc
    assert len(tlc.canonical_digest()) == 64

    loaded = TwoLayerClaim.from_json(canonical_loads(canonical_dumps(tlc.to_json())))
    assert loaded == tlc


def test_higham_gamma_exact_and_divergence_refusal() -> None:
    u = 2.0**-24  # float32 unit roundoff
    g0 = higham_gamma(0, u)
    assert g0 == 0.0

    k = 100
    exact = Fraction(k) * Fraction(u) / (1 - Fraction(k) * Fraction(u))
    g = higham_gamma(k, u)
    assert Fraction(g) >= exact
    assert abs(g - float(exact)) <= 2 * math.ulp(float(exact))

    # ku == 1 and ku > 1 must raise ClaimError
    with pytest.raises(ClaimError) as exc_info:
        higham_gamma(10, 0.1)
    assert exc_info.value.code == "claim.gamma_divergent"

    with pytest.raises(ClaimError) as exc_info2:
        higham_gamma(11, 0.1)
    assert exc_info2.value.code == "claim.gamma_divergent"


def test_hybrid_precision_drift_matches_exact_telescoping_formula() -> None:
    eps1 = 0.01
    L = [1.5, 0.8, 2.0]
    M = [0.5, 1.0, 0.25]
    u2 = 1e-4
    # Exact recurrence: e0 = eps1; e_{s+1} = L[s]*e_s + u2*M[s]
    e = eps1
    for li, mi in zip(L, M, strict=True):
        e = li * e + u2 * mi
    got = hybrid_precision_drift(eps1, L, M, u2)
    assert math.isclose(got, e, rel_tol=1e-14, abs_tol=0.0)

    # Empty steps -> returns stage1_err
    assert hybrid_precision_drift(0.25, [], [], 1e-4) == 0.25

    # Mismatched lengths or negative values refused
    with pytest.raises(ClaimError):
        hybrid_precision_drift(0.1, [1.0, 2.0], [1.0], 1e-4)
    with pytest.raises(ClaimError):
        hybrid_precision_drift(-0.1, [1.0], [1.0], 1e-4)


def test_check_sub_ulp_stagnation_bf16_and_fp32() -> None:
    # For bfloat16 w = 1.0: ulp(1.0) = 2^-7 = 1/128, half_ulp = 2^-8 = 1/256 = 0.00390625
    w = torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.bfloat16)
    # Updates:
    # 0: 0.003 < 1/256 -> stagnates identically to 0 in bf16
    # 1: 0.004 > 1/256 -> moves w
    # 2: 0.0   < 1/256 -> stagnates (zero update)
    # 3: 0.007 < ulp(2.0)/2 = 2^-7 = 0.0078125 -> stagnates identically to 0 in bf16
    delta = torch.tensor([0.003, 0.004, 0.0, 0.007], dtype=torch.float32)
    rep = check_sub_ulp_stagnation(w, delta)
    assert isinstance(rep, SubULPReport)
    assert rep.total_elements == 4
    assert rep.stagnated_count == 3
    assert rep.stagnated_fraction == 0.75
    assert rep.nonzero_stagnated_count == 2
    assert rep.nonzero_stagnated_fraction == 0.5
    assert rep.any_stagnated is True

    # Confirm actual round-to-nearest absorption in bf16 for the two nonzero sub-ULP entries!
    updated = (w.to(torch.float32) + delta).to(torch.bfloat16)
    assert updated[0].item() == w[0].item()
    assert updated[1].item() != w[1].item()
    assert updated[3].item() == w[3].item()


def test_double_rounding_bound_and_sharpness() -> None:
    coarse = 1.0 / 16.0  # Delta
    fine = 1.0 / 256.0  # delta
    bound = double_rounding_bound(coarse, fine)
    expected = (coarse + fine) / 2.0
    assert bound == expected
    assert bound > coarse / 2.0  # strictly worse than single rounding

    # Exact witness from PROOF.md Theorem 5: x = (Delta - delta)/2 -> x1 = Delta/2 -> x2 = Delta
    x = (coarse - fine) / 2.0
    x1 = coarse / 2.0
    x2 = coarse
    assert abs(x1 - x) <= fine / 2.0 + 1e-18
    assert abs(x2 - x1) <= coarse / 2.0 + 1e-18
    assert math.isclose(abs(x2 - x), bound, rel_tol=1e-15)

    with pytest.raises(ClaimError):
        double_rounding_bound(0.0, 0.1)
    with pytest.raises(ClaimError):
        double_rounding_bound(0.1, -0.01)


def test_weight_gap_refuses_tampered_bounds_and_handles_schur_vs_frobenius() -> None:
    # Identity perturbation of size 4x4: ||I||_1 = 1, ||I||_inf = 1 -> Schur = 1, Frobenius = 2
    ideal = torch.zeros((4, 4), dtype=torch.float64)
    realized = torch.eye(4, dtype=torch.float64)
    cert = verify_weight_gap(ideal, realized)
    assert cert.spectral_bound == "schur"
    assert cert.schur_spectral_upper == 1.0
    assert cert.frobenius == 2.0

    # Tampering with schur_spectral_upper independently of exact_norms must fail
    with pytest.raises(ClaimError):
        WeightGapCertificate(
            frobenius=cert.frobenius,
            max_abs=cert.max_abs,
            l1_induced=cert.l1_induced,
            linf_induced=cert.linf_induced,
            schur_spectral_upper=0.5,
            spectral_bound=cert.spectral_bound,
            exact_norms=cert.exact_norms,
            shape=cert.shape,
            reference_dtype=cert.reference_dtype,
            realized_dtype=cert.realized_dtype,
        )


def test_margin_zero_delta_tie_and_subnormal_sub_ulp() -> None:
    # Exact tie at delta_inf=0 is NOT strictly stable (margin == 0 == 2*0)
    tie_cert = certify_topk_margin([1.0, 1.0, 0.0], delta_inf=0.0, k=1)
    assert not tie_cert.stable
    assert tie_cert.headroom == 0.0

    # Subnormal float32 weight w=2^-149: half_ulp = 2^-150
    w_sub = torch.tensor([2.0**-149, 2.0**-149], dtype=torch.float32)
    d_f64 = torch.tensor([2.0**-151, 2.0**-150], dtype=torch.float64)
    rep = check_sub_ulp_stagnation(w_sub, d_f64)
    assert rep.stagnated_count == 1
    assert rep.nonzero_stagnated_count == 1
    assert rep.stagnated_fraction == 0.5

    # Contractive fixed-point drift identity (PROOF.md Theorem 4)
    rho = 0.5
    eta = 0.25
    steps = 6
    got = hybrid_precision_drift(1.0, [rho] * steps, [eta] * steps, 1.0)
    expected = (rho**steps) * 1.0 + ((1.0 - rho**steps) / (1.0 - rho)) * eta
    assert math.isclose(got, expected, rel_tol=1e-15)
