"""Tests for arah.compress.error quantization argmax margin certificates."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
import torch

from arah.compress.error import ArgmaxMarginReport, quantization_argmax_margin_certificate
from arah.errors import CompressionError


def test_argmax_margin_2delta_theorem_tight_boundary_and_adversarial_check() -> None:
    """Certify exact m_i > 2 * delta_i sufficiency and tightness under worst-case perturbations."""
    # Sample 0: margin = 1.0 > 2 * 0.4 = 0.8 (certified)
    # Sample 1: margin = 0.8 == 2 * 0.4 (exact tie boundary -> NOT certified)
    # Sample 2: margin = 0.6 < 2 * 0.4 (at risk)
    logits = np.array(
        [
            [3.0, 2.0, -1.0],
            [2.8, 2.0, 0.0],
            [2.6, 2.0, 0.5],
        ],
        dtype=np.float64,
    )
    rep = quantization_argmax_margin_certificate(logits, 0.4)
    assert isinstance(rep, ArgmaxMarginReport)
    assert rep.n_samples == 3
    assert rep.n_classes == 3
    assert rep.n_certified == 1
    assert rep.n_at_risk == 2
    assert rep.at_risk_indices == (1, 2)
    assert rep.at_risk_indices_truncated is False
    assert rep.all_certified is False
    assert rep.certified_fraction == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep.min_margin == pytest.approx(0.6, abs=1e-12)
    assert rep.median_margin == pytest.approx(0.8, abs=1e-12)
    assert rep.critical_flip_budget == pytest.approx(0.3, abs=1e-12)
    assert rep.min_safety_ratio == pytest.approx(0.6 / 0.8, abs=1e-12)
    assert json.dumps(rep.to_json(), allow_nan=False)
    assert rep.digest == rep.canonical_digest()

    # Worst-case adversarial l_inf perturbation of magnitude delta = 0.4:
    # decreases winner by 0.4 and increases runner-up by 0.4.
    # Sample 0 MUST keep argmax == 0; Sample 2 flips to argmax == 1!
    adv = logits.copy()
    adv[:, 0] -= 0.4
    adv[:, 1] += 0.4
    rep_adv = quantization_argmax_margin_certificate(logits, 0.4, reference_logits=adv)
    assert rep_adv.bound_respected is True
    assert rep_adv.empirical_max_error_inf == pytest.approx(0.4, abs=1e-12)
    assert rep_adv.empirical_flip_count == 1
    assert rep_adv.empirical_flip_rate == pytest.approx(1.0 / 3.0, abs=1e-12)

    # Fully certified subset (sample 0 alone, 1-D input) NEVER flips under any ||eps||_inf <= 0.4
    rep_1d = quantization_argmax_margin_certificate(logits[0], 0.4, reference_logits=adv[0])
    assert rep_1d.all_certified is True
    assert rep_1d.n_samples == 1
    assert rep_1d.empirical_flip_count == 0
    assert rep_1d.bound_respected is True


def test_argmax_margin_per_sample_error_quant_step_and_torch_input() -> None:
    """Supports per-sample error vectors, quant_step derivation, and torch.Tensor inputs."""
    logits = torch.tensor([[5.0, 4.0, 1.0], [2.0, 1.2, 0.0]], dtype=torch.float64)

    # Derive delta = quant_step / 2 = 0.3 -> margins (1.0, 0.8) > 2 * 0.3 = 0.6 -> all certified
    rep_qs = quantization_argmax_margin_certificate(logits, quant_step=0.6)
    assert rep_qs.all_certified is True
    assert rep_qs.max_logit_error_inf == pytest.approx(0.3, abs=1e-12)
    assert rep_qs.quant_step == pytest.approx(0.6, abs=1e-12)
    assert rep_qs.quant_half_step_ceiling == pytest.approx(0.3, abs=1e-12)
    assert rep_qs.half_ulp_rounding_ceiling == pytest.approx(0.3 + 0.5 * math.ulp(5.0), rel=1e-15)

    # Per-sample delta vector: sample 0 delta=0.1 (certified), sample 1 delta=0.5 (at risk)
    rep_vec = quantization_argmax_margin_certificate(logits, [0.1, 0.5], quant_step=0.2)
    assert rep_vec.n_certified == 1
    assert rep_vec.at_risk_indices == (1,)
    assert rep_vec.max_logit_error_inf == pytest.approx(0.5, abs=1e-12)
    assert rep_vec.quant_half_step_ceiling == pytest.approx(0.1, abs=1e-12)

    # Reference logits exceeding declared bound sets bound_respected=False
    bad_ref = logits.numpy() + 0.8
    rep_viol = quantization_argmax_margin_certificate(logits, 0.2, reference_logits=bad_ref)
    assert rep_viol.bound_respected is False
    assert rep_viol.empirical_max_error_inf == pytest.approx(0.8, abs=1e-12)


def test_sterbenz_exact_subtraction_boundaries_and_subnormals() -> None:
    """Verifies bit-exact Sterbenz Lemma check at 0.5, 2.0, opposite signs, and extreme scales."""
    # Exact boundary cases where Sterbenz holds (both > 0 or both < 0 and 0.5 <= |z2|/|z1| <= 2):
    exact_pairs = [
        [2.0, 1.0],  # ratio 0.5 (positive)
        [-1.0, -2.0],  # ratio 2.0 (negative: z1=-1, z2=-2)
        [1.5, 1.0],  # interior positive
        [-1.2, -1.8],  # interior negative
        [1e-300, 0.5e-300],  # extreme tiny normal
        [1e308, 0.5e308],  # extreme huge normal
        [math.ldexp(1.0, -1073), math.ldexp(1.0, -1074)],  # smallest IEEE-754 subnormals
    ]
    rep_exact = quantization_argmax_margin_certificate(exact_pairs, 0.0)
    assert rep_exact.sterbenz_exact_fraction == 1.0
    assert rep_exact.all_certified is True
    assert rep_exact.min_safety_ratio is None

    # Non-Sterbenz cases: outside [0.5, 2.0], opposite signs, or zero
    non_exact_pairs = [
        [2.0 + math.ulp(2.0), 1.0],  # ratio just below 0.5
        [-1.0, -2.0 - math.ulp(2.0)],  # ratio just above 2.0
        [1.0, -1.0],  # opposite signs
        [1.0, 0.0],  # zero runner-up
        [0.0, -1.0],  # zero winner
        [0.0, 0.0],  # both zero
    ]
    rep_non = quantization_argmax_margin_certificate(non_exact_pairs, 0.0)
    assert rep_non.sterbenz_exact_fraction == 0.0
    assert json.dumps(rep_non.to_json(), allow_nan=False)


def test_cancellation_condition_non_dyadic_01_extreme_scales_and_capping() -> None:
    """Verifies half-ULP, cancellation risk, non-dyadic 0.1 ties, extreme scales, and index cap."""
    # Constant non-dyadic 0.1 -> zero margin, max_cancellation_cond is None, risk fraction == 1.0
    const_01 = np.full((4, 3), 0.1, dtype=np.float64)
    rep_01 = quantization_argmax_margin_certificate(const_01, 0.0)
    assert rep_01.min_margin == 0.0
    assert rep_01.all_certified is False
    assert rep_01.max_cancellation_cond is None
    assert rep_01.cancellation_risk_fraction == 1.0
    assert rep_01.sterbenz_exact_fraction == 1.0
    assert rep_01.fp_half_ulp_ceiling == pytest.approx(0.5 * math.ulp(0.1), rel=1e-15)

    # Near-tie with kappa_sub > 1e6 triggers cancellation risk while remaining finite
    near_tie = np.array([[10.0, 10.0 - 1e-7], [5.0, 1.0]], dtype=np.float64)
    rep_nt = quantization_argmax_margin_certificate(near_tie, 1e-9)
    assert rep_nt.all_certified is True
    assert rep_nt.max_cancellation_cond is not None
    assert rep_nt.max_cancellation_cond > 1e6
    assert rep_nt.cancellation_risk_fraction == pytest.approx(0.5, abs=1e-12)

    # Extreme scales 1e-200 and 1e200 preserve scale-invariant safety ratio and kappa_sub
    for scale in (1e-200, 1e200):
        z_sc = np.array([[2.0 * scale, 1.0 * scale], [3.0 * scale, 1.0 * scale]], dtype=np.float64)
        rep_sc = quantization_argmax_margin_certificate(
            z_sc,
            0.25 * scale,
            reference_logits=z_sc + np.array([[-0.2 * scale, 0.2 * scale], [0.0, 0.0]]),
        )
        assert rep_sc.all_certified is True
        assert rep_sc.min_safety_ratio == pytest.approx(2.0, rel=1e-12)
        assert rep_sc.max_cancellation_cond == pytest.approx(3.0, rel=1e-12)
        assert rep_sc.empirical_flip_count == 0
        assert rep_sc.bound_respected is True
        assert json.dumps(rep_sc.to_json(), allow_nan=False)

    # At-risk index list capped at 256 for JSON safety
    many_ties = np.ones((300, 2), dtype=np.float64)
    rep_cap = quantization_argmax_margin_certificate(many_ties, 0.1)
    assert rep_cap.n_at_risk == 300
    assert len(rep_cap.at_risk_indices) == 256
    assert rep_cap.at_risk_indices_truncated is True


def test_argmax_margin_overflow_and_invalid_inputs() -> None:
    """Explicit compress.overflow on true float64 overflow and compress.invalid on bad args."""
    # Top-2 difference 1e308 - (-1e308) genuinely overflows float64
    with pytest.raises(CompressionError) as exc_ov:
        quantization_argmax_margin_certificate([[1e308, -1e308]], 1.0)
    assert exc_ov.value.code == "compress.overflow"

    # Reference difference overflow
    with pytest.raises(CompressionError) as exc_ref_ov:
        quantization_argmax_margin_certificate(
            [[1e308, 0.5e308]], 1.0, reference_logits=[[-1e308, 0.5e308]]
        )
    assert exc_ref_ov.value.code == "compress.overflow"

    # Invalid arguments
    for logits_arg, kwargs in (
        ([[1.0]], {"max_logit_error_inf": 0.1}),  # C < 2
        ([[1.0, 2.0]], {}),  # neither error nor quant_step
        ([[1.0, float("nan")]], {"max_logit_error_inf": 0.1}),
        ([[1.0, 2.0]], {"max_logit_error_inf": -0.1}),
        ([[1.0, 2.0]], {"max_logit_error_inf": [0.1, 0.2]}),  # length mismatch
        ([[True, False]], {"max_logit_error_inf": 0.1}),
        ([[1.0, 2.0]], {"quant_step": 0.0}),
        ([[1.0, 2.0]], {"max_logit_error_inf": 0.1, "reference_logits": [1.0, 2.0]}),
    ):
        with pytest.raises(CompressionError) as exc_inv:
            quantization_argmax_margin_certificate(logits_arg, **kwargs)  # type: ignore[arg-type]
        assert exc_inv.value.code == "compress.invalid"


def test_argmax_margin_safety_ratio_boundary_overflow_and_exact_bound_check() -> None:
    """Verify scale-safe safety ratio overflow handling and exact rational bound checking."""
    # 1. Float64 boundary overflow in m / (2 * delta) must yield min_safety_ratio=None (finite JSON)
    rep_ov = quantization_argmax_margin_certificate(
        [sys.float_info.max, 0.0],
        0.5 * (1.0 - 1e-15),
    )
    assert rep_ov.all_certified is True
    assert rep_ov.min_safety_ratio is None
    assert json.dumps(rep_ov.to_json(), allow_nan=False)

    # Exact representable float64 max ratio remains finite without spurious None
    rep_max = quantization_argmax_margin_certificate([sys.float_info.max, 0.0], 0.5)
    assert rep_max.min_safety_ratio == sys.float_info.max
    assert json.dumps(rep_max.to_json(), allow_nan=False)

    # Wide exponent separation preserves full mantissa precision without subnormal loss
    rep_wide = quantization_argmax_margin_certificate([1e250, 0.0], 1e-50)
    assert rep_wide.min_safety_ratio == pytest.approx(0.5e300, rel=1e-15)

    # Mixed batch with one overflowing sample and one finite sample reports the finite minimum
    rep_mix = quantization_argmax_margin_certificate(
        [[sys.float_info.max, 0.0], [3.0, 1.0]],
        [0.5 * (1.0 - 1e-15), 0.25],
    )
    assert rep_mix.min_safety_ratio == pytest.approx(4.0, rel=1e-12)
    assert json.dumps(rep_mix.to_json(), allow_nan=False)

    # 2. Exact bound_respected verification without row-scale slack tolerance
    violating_cases = [
        ([1e16, 1e16 - 4.0], 1.0, [1e16 - 4.0, 1e16]),
        ([1.0, 0.0], 0.0, [1.0 + 1e-15, 0.0]),
        ([100.0, 0.0], 1e-14, [100.0 + 1e-13, 0.0]),
        ([1.0, 0.0], 1.0, [-1e-17, 0.0]),
    ]
    for z_arg, delta_arg, ref_arg in violating_cases:
        rep_bad = quantization_argmax_margin_certificate(
            z_arg,
            delta_arg,
            reference_logits=ref_arg,
        )
        assert rep_bad.bound_respected is False, (
            f"expected bound_respected=False for z={z_arg}, delta={delta_arg}, ref={ref_arg}"
        )
        assert json.dumps(rep_bad.to_json(), allow_nan=False)

    # Exact in-bound boundary cases still pass
    rep_in = quantization_argmax_margin_certificate([1.0, 0.0], 1.0, reference_logits=[1e-17, 0.0])
    assert rep_in.bound_respected is True
    rep_zero = quantization_argmax_margin_certificate([1.0, 0.0], 0.0, reference_logits=[1.0, 0.0])
    assert rep_zero.bound_respected is True
