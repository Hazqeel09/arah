"""Tests for 3rd-axis measurement-noise scaling law (src/arah/cap/noise_scaling.py)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from arah._canonical import canonical_loads
from arah.cap.noise_scaling import (
    ComputeMultiplierReport,
    NoiseRegime,
    NoiseRobustnessComparison,
    NoiseScalingFit,
    NoiseScalingPoint,
    PowerLawLossFit,
    StochasticSamplingDiagnosis,
    ThreeAxisDiagnosis,
    ThreeAxisMallowsReport,
    compare_architecture_noise_robustness,
    compute_multiplier_report,
    diagnose_stochastic_sampling,
    diagnose_three_axis_bottleneck,
    fit_noise_scaling_law,
    probe_noise_scaling,
    three_axis_mallows_audit,
)
from arah.cap.scaling import ScalingPoint, analyze_scaling
from arah.errors import CapacityError

_E_MINUS_1 = math.expm1(1.0)


def _true_mi(snr: float, i_max: float, eta_bar: float) -> float:
    u = math.log1p(_E_MINUS_1 * (snr / eta_bar))
    return i_max * (u / (u + 1.0))


def _make_synthetic_points(
    snrs: list[float],
    i_max: float,
    eta_bar: float,
) -> list[NoiseScalingPoint]:
    return [
        NoiseScalingPoint(
            snr=s,
            mutual_info_nats=_true_mi(s, i_max, eta_bar),
            label=f"snr={s:g}",
        )
        for s in snrs
    ]


class TestFitNoiseScalingLaw:
    @pytest.mark.parametrize(
        ("i_max_true", "eta_bar_true", "snrs"),
        [
            (3.5, 2.2, [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0]),
            (0.05, 50.0, [1.0, 5.0, 20.0, 50.0, 200.0, 1000.0]),
            (12.0, 0.02, [0.002, 0.01, 0.05, 0.2, 1.0, 5.0]),
        ],
    )
    def test_exact_noiseless_recovery_and_half_saturation_identity(
        self,
        i_max_true: float,
        eta_bar_true: float,
        snrs: list[float],
    ) -> None:
        pts = _make_synthetic_points(snrs, i_max_true, eta_bar_true)
        fit = fit_noise_scaling_law(pts, operating_snr=eta_bar_true)
        assert isinstance(fit, NoiseScalingFit)
        assert fit.i_max == pytest.approx(i_max_true, rel=1e-7)
        assert fit.eta_bar == pytest.approx(eta_bar_true, rel=1e-7)
        assert fit.fit_r2 == pytest.approx(1.0, abs=1e-12)
        assert fit.loo_cv_r2 is not None
        assert fit.loo_cv_r2 == pytest.approx(1.0, abs=1e-11)
        assert fit.n_points == len(snrs)
        assert len(fit.fit_digest) == 64

        # Exact half-capacity identity I(eta_bar) == i_max / 2
        assert fit.predict(fit.eta_bar) == pytest.approx(0.5 * fit.i_max, rel=1e-15)
        assert fit.marginal_gain_per_2x_snr == pytest.approx(
            fit.predict(2.0 * eta_bar_true) - fit.predict(eta_bar_true),
            rel=1e-12,
        )

    def test_three_distinct_snrs_leaves_loo_cv_r2_none(self) -> None:
        pts = _make_synthetic_points([0.5, 2.0, 16.0], i_max=2.0, eta_bar=1.5)
        fit = fit_noise_scaling_law(pts)
        assert fit.i_max == pytest.approx(2.0, rel=1e-7)
        assert fit.eta_bar == pytest.approx(1.5, rel=1e-7)
        assert fit.loo_cv_r2 is None
        assert fit.operating_snr is None
        assert fit.operating_regime is None
        assert fit.marginal_gain_per_2x_snr is None

    def test_duplicate_snr_replicates_handled_in_fit_and_loo(self) -> None:
        base_snrs = [0.25, 1.0, 4.0, 16.0]
        pts: list[NoiseScalingPoint] = []
        for s in base_snrs:
            mi = _true_mi(s, i_max=4.0, eta_bar=2.0)
            pts.append(NoiseScalingPoint(snr=s, mutual_info_nats=mi * 0.99, label=f"r1_{s}"))
            pts.append(NoiseScalingPoint(snr=s, mutual_info_nats=mi * 1.01, label=f"r2_{s}"))

        fit = fit_noise_scaling_law(pts, operating_snr=1.0)
        assert fit.n_points == 8
        assert fit.i_max == pytest.approx(4.0, rel=1e-3)
        assert fit.eta_bar == pytest.approx(2.0, rel=1e-3)
        assert fit.fit_r2 > 0.999
        assert fit.loo_cv_r2 is not None
        assert fit.loo_cv_r2 > 0.99

        # 6 points across only 3 distinct SNRs -> loo_cv_r2 must be None
        pts_3 = [p for p in pts if p.snr in {0.25, 1.0, 4.0}]
        fit_3 = fit_noise_scaling_law(pts_3)
        assert fit_3.loo_cv_r2 is None

    def test_regime_boundaries(self) -> None:
        pts = _make_synthetic_points([0.25, 1.0, 4.0, 16.0, 64.0], i_max=3.0, eta_bar=2.0)
        fit = fit_noise_scaling_law(pts)
        eta_bar = fit.eta_bar

        assert fit.classify_regime(0.5 * eta_bar) is NoiseRegime.NOISE_LIMITED
        assert fit.classify_regime(0.9999 * eta_bar) is NoiseRegime.NOISE_LIMITED
        assert fit.classify_regime(eta_bar) is NoiseRegime.KNEE_TRANSITION
        assert fit.classify_regime(3.9999 * eta_bar) is NoiseRegime.KNEE_TRANSITION
        assert fit.classify_regime(4.0 * eta_bar) is NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR
        assert fit.classify_regime(20.0 * eta_bar) is NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR

        # Monotonicity and concavity in SNR
        s1, s2, s3 = 0.5 * eta_bar, 2.0 * eta_bar, 8.0 * eta_bar
        assert 0.0 < fit.predict(s1) < fit.predict(s2) < fit.predict(s3) < fit.i_max
        assert fit.marginal_gain_2x(s1) > fit.marginal_gain_2x(s3) > 0.0

    def test_determinism_and_canonical_json_roundtrip(self) -> None:
        pts = [
            NoiseScalingPoint(snr=0.25, mutual_info_nats=-0.0, loo_r2=-0.0, label="low"),
            NoiseScalingPoint(snr=1.0, mutual_info_nats=0.8, loo_r2=0.5, label="mid"),
            NoiseScalingPoint(snr=4.0, mutual_info_nats=1.5, loo_r2=0.8, label="high"),
            NoiseScalingPoint(snr=16.0, mutual_info_nats=2.1, loo_r2=0.92, label="vhigh"),
        ]
        fit1 = fit_noise_scaling_law(pts, operating_snr=2.0)
        fit2 = fit_noise_scaling_law(pts, operating_snr=2.0)
        assert fit1 == fit2
        assert fit1.fit_digest == fit2.fit_digest

        text = fit1.canonical_json()
        assert "-0x0.0p+0" not in text
        loaded = canonical_loads(text)
        assert loaded["fit_digest"] == fit1.fit_digest
        assert fit1.operating_regime is not None
        assert loaded["operating_regime"] == fit1.operating_regime.value
        assert len(fit1.digest()) == 64

    def test_extreme_scales_no_overflow_or_underflow(self) -> None:
        # Huge MI scale (~1e200) and wide SNR range
        pts_big = _make_synthetic_points(
            [1e-60, 1e-20, 1e20, 1e60],
            i_max=1e200,
            eta_bar=1.0,
        )
        fit_big = fit_noise_scaling_law(pts_big, operating_snr=1e308)
        assert math.isfinite(fit_big.i_max)
        assert fit_big.i_max == pytest.approx(1e200, rel=1e-4)
        assert fit_big.operating_regime is NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR
        assert fit_big.marginal_gain_per_2x_snr is not None
        assert math.isfinite(fit_big.marginal_gain_per_2x_snr)

        # Tiny MI scale (~1e-200)
        pts_small = _make_synthetic_points(
            [0.25, 1.0, 4.0, 16.0],
            i_max=1e-200,
            eta_bar=2.0,
        )
        fit_small = fit_noise_scaling_law(pts_small, operating_snr=2.0)
        assert fit_small.i_max == pytest.approx(1e-200, rel=1e-6)
        assert fit_small.eta_bar == pytest.approx(2.0, rel=1e-6)

    def test_predict_and_marginal_gain_log_space_no_false_underflow(self) -> None:
        pts = _make_synthetic_points([0.5, 2.0, 8.0], i_max=2.0, eta_bar=1.0)
        fit = NoiseScalingFit(
            i_max=1e300,
            eta_bar=1e200,
            fit_r2=1.0,
            loo_cv_r2=None,
            operating_snr=None,
            operating_regime=None,
            marginal_gain_per_2x_snr=None,
            n_points=len(pts),
            points=tuple(pts),
        )
        expected = _E_MINUS_1 * 1e-100
        assert fit.predict(1e-200) == pytest.approx(expected, rel=1e-12)
        assert fit.marginal_gain_2x(1e-200) == pytest.approx(expected, rel=1e-12)

    def test_subnormal_and_near_max_snr_brackets(self) -> None:
        # Subnormal SNR range (~1e-320 .. 1e-316) with eta_bar = 1e-318
        pts_sub = _make_synthetic_points(
            [1e-320, 1e-318, 1e-316],
            i_max=3.0,
            eta_bar=1e-318,
        )
        fit_sub = fit_noise_scaling_law(pts_sub, operating_snr=1e-318)
        assert fit_sub.i_max == pytest.approx(3.0, rel=1e-4)
        assert fit_sub.eta_bar == pytest.approx(1e-318, rel=1e-4)
        assert fit_sub.fit_r2 == pytest.approx(1.0, abs=1e-10)

        # Near-float64-max SNR range (~1e304 .. 1e308) with eta_bar = 1e306
        pts_max = _make_synthetic_points(
            [1e304, 1e306, 1e308],
            i_max=3.0,
            eta_bar=1e306,
        )
        fit_max = fit_noise_scaling_law(pts_max, operating_snr=1e306)
        assert fit_max.i_max == pytest.approx(3.0, rel=1e-6)
        assert fit_max.eta_bar == pytest.approx(1e306, rel=1e-6)
        assert fit_max.fit_r2 == pytest.approx(1.0, abs=1e-12)

    def test_loo_cv_fold_overflow_falls_back_to_none_preserving_valid_fit(self) -> None:
        pts = [
            NoiseScalingPoint(snr=1.0, mutual_info_nats=1e307),
            NoiseScalingPoint(snr=2.0, mutual_info_nats=1.5e307),
            NoiseScalingPoint(snr=4.0, mutual_info_nats=1e308),
            NoiseScalingPoint(snr=1e10, mutual_info_nats=1.1e308),
        ]
        fit = fit_noise_scaling_law(pts, operating_snr=4.0)
        assert math.isfinite(fit.i_max)
        assert fit.i_max > 0.0
        assert math.isfinite(fit.eta_bar)
        assert fit.eta_bar > 0.0
        assert 0.0 <= fit.fit_r2 <= 1.0
        assert fit.loo_cv_r2 is None


class TestProbeNoiseScaling:
    @pytest.mark.parametrize("noise_kind", ["gaussian", "multiplicative", "feature_dropout"])
    def test_probe_numpy_representation_all_noise_kinds(
        self,
        noise_kind: str,
    ) -> None:
        rng = np.random.default_rng(123)
        n, d = 120, 8
        x = rng.normal(0.0, 1.0, size=(n, d))
        true_w = rng.normal(0.0, 1.0, size=(d,))
        y = x @ true_w

        fit = probe_noise_scaling(
            lambda x_in: x_in,
            x,
            y,
            snr_grid=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0),
            noise_kind=noise_kind,  # type: ignore[arg-type]
            operating_snr=2.0,
            n_repeats=2,
            seed=7,
        )
        assert isinstance(fit, NoiseScalingFit)
        assert fit.i_max > 1.0
        assert fit.eta_bar > 0.0
        assert fit.fit_r2 > 0.85
        assert fit.loo_cv_r2 is not None
        assert fit.loo_cv_r2 > 0.75
        assert fit.operating_snr == 2.0
        assert fit.operating_regime is not None
        assert fit.points[-1].mutual_info_nats > fit.points[0].mutual_info_nats
        for pt in fit.points:
            assert pt.loo_r2 is not None
            assert 0.0 <= pt.loo_r2 < 1.0

        # Exact determinism for identical seed
        fit_again = probe_noise_scaling(
            lambda x_in: x_in,
            x,
            y,
            snr_grid=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0),
            noise_kind=noise_kind,  # type: ignore[arg-type]
            operating_snr=2.0,
            n_repeats=2,
            seed=7,
        )
        assert fit.fit_digest == fit_again.fit_digest

    def test_probe_torch_tensor_inputs_and_multi_target(self) -> None:
        gen = torch.Generator().manual_seed(42)
        n, d, k = 100, 6, 3
        x_t = torch.randn((n, d), generator=gen, dtype=torch.float64)
        w_t = torch.randn((d, k), generator=gen, dtype=torch.float64)
        y_t = x_t @ w_t

        proj = torch.randn((d, 10), generator=gen, dtype=torch.float64)

        def rep_fn(inp: torch.Tensor) -> torch.Tensor:
            assert isinstance(inp, torch.Tensor)
            return torch.tanh(inp @ proj)

        fit = probe_noise_scaling(
            rep_fn,
            x_t,
            y_t,
            snr_grid=(0.25, 1.0, 4.0, 16.0, 64.0),
            noise_kind="gaussian",
            operating_snr=4.0,
            n_repeats=2,
            seed=11,
        )
        assert fit.i_max > 0.5
        assert fit.fit_r2 > 0.85
        assert fit.points[-1].mutual_info_nats > fit.points[0].mutual_info_nats

    def test_probe_flattens_multidim_features_and_is_target_scale_invariant(self) -> None:
        rng = np.random.default_rng(99)
        x = rng.normal(0.0, 1.0, size=(80, 2, 3))
        y = 2.0 * x[:, 0, 0] - 1.5 * x[:, 1, 2] + 0.5 * x[:, 0, 1]

        fit_unit = probe_noise_scaling(
            lambda z: z,
            x,
            y,
            snr_grid=(0.5, 2.0, 8.0, 32.0),
            seed=3,
        )
        fit_pow2 = probe_noise_scaling(
            lambda z: z,
            x,
            y * math.ldexp(1.0, 660),
            snr_grid=(0.5, 2.0, 8.0, 32.0),
            seed=3,
        )
        assert fit_pow2.fit_digest == fit_unit.fit_digest

        fit_huge = probe_noise_scaling(
            lambda z: z,
            x,
            y * 1e200,
            snr_grid=(0.5, 2.0, 8.0, 32.0),
            seed=3,
        )
        assert fit_huge.i_max == pytest.approx(fit_unit.i_max, rel=1e-7)
        assert fit_huge.eta_bar == pytest.approx(fit_unit.eta_bar, rel=1e-7)

    def test_probe_separates_noise_robust_vs_high_ceiling_representations(self) -> None:
        # 16 redundant noisy channels encoding 2 true latent factors + 2 fine high-SNR details
        rng = np.random.default_rng(2026)
        n = 160
        z_coarse = rng.normal(0.0, 1.0, size=(n, 2))
        z_fine = rng.normal(0.0, 0.25, size=(n, 2))
        # Repeat coarse signal across 8 channels each, plus 2 fine channels
        x = np.hstack([np.repeat(z_coarse, 8, axis=1), z_fine])
        y = 1.5 * z_coarse[:, 0] - 1.2 * z_coarse[:, 1] + 1.0 * z_fine[:, 0] + 0.8 * z_fine[:, 1]

        # Robust architecture: averages redundant coarse channels (drops fine channels -> lower
        # clean ceiling i_max, much lower eta_bar because averaging boosts SNR by 8x!)
        def robust_rep(inp: np.ndarray) -> np.ndarray:
            return np.column_stack([inp[:, :8].mean(axis=1), inp[:, 8:16].mean(axis=1)])

        # Raw high-ceiling architecture: keeps all 18 channels unpooled
        def raw_rep(inp: np.ndarray) -> np.ndarray:
            return inp

        grid = (0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 60.0, 250.0)
        fit_robust = probe_noise_scaling(robust_rep, x, y, snr_grid=grid, n_repeats=3, seed=5)
        fit_raw = probe_noise_scaling(raw_rep, x, y, snr_grid=grid, n_repeats=3, seed=5)

        assert fit_raw.i_max > fit_robust.i_max
        assert fit_robust.eta_bar < fit_raw.eta_bar

    def test_inject_calibrated_noise_extreme_overflows_clean_without_warnings(self) -> None:
        from arah.cap.noise_scaling import _inject_calibrated_noise, _safe_rms_f64

        rng = np.random.default_rng(0)

        # feature_dropout at snr=1e-310: must raise CapacityError, not ZeroDivisionError
        x_unit = np.ones((8, 4), dtype=np.float64)
        with pytest.raises(CapacityError) as exc_sub:
            _inject_calibrated_noise(
                x_unit, rms_signal=1.0, snr=1e-310, noise_kind="feature_dropout", rng=rng
            )
        assert exc_sub.value.code == "cap.noise_overflow"

        # feature_dropout at x ~ 1e200, snr = 1e-200: zero RuntimeWarnings under -W error
        x_200 = np.full((8, 4), 1e200, dtype=np.float64)
        noisy_200 = _inject_calibrated_noise(
            x_200,
            rms_signal=_safe_rms_f64(x_200),
            snr=1e-200,
            noise_kind="feature_dropout",
            rng=np.random.default_rng(1),
        )
        assert noisy_200.shape == x_200.shape
        assert bool(np.all(np.isfinite(noisy_200)))

        # feature_dropout at x ~ 1e308, snr = 1.0: overflow raises CapacityError, zero warnings
        x_308 = np.full((16, 4), 1e308, dtype=np.float64)
        with pytest.raises(CapacityError) as exc_drop_308:
            _inject_calibrated_noise(
                x_308,
                rms_signal=_safe_rms_f64(x_308),
                snr=1.0,
                noise_kind="feature_dropout",
                rng=np.random.default_rng(2),
            )
        assert exc_drop_308.value.code == "cap.noise_overflow"

        # multiplicative at x ~ 1e308, snr = 0.01: overflow raises CapacityError, zero warnings
        with pytest.raises(CapacityError) as exc_mult_308:
            _inject_calibrated_noise(
                x_308,
                rms_signal=_safe_rms_f64(x_308),
                snr=0.01,
                noise_kind="multiplicative",
                rng=np.random.default_rng(3),
            )
        assert exc_mult_308.value.code == "cap.noise_overflow"

        # gaussian at x ~ 1e308, snr = 1.0: overflow raises CapacityError cleanly, zero warnings
        with pytest.raises(CapacityError) as exc_gauss_308:
            _inject_calibrated_noise(
                x_308,
                rms_signal=_safe_rms_f64(x_308),
                snr=1.0,
                noise_kind="gaussian",
                rng=np.random.default_rng(4),
            )
        assert exc_gauss_308.value.code == "cap.noise_overflow"

    def test_probe_extreme_target_and_representation_scales_zero_warnings(self) -> None:
        rng = np.random.default_rng(77)
        n, d = 80, 4
        x = rng.normal(0.0, 1.0, size=(n, d))
        y_base = x @ np.array([1.5, -1.0, 0.8, -0.4])
        grid = (0.5, 2.0, 8.0, 32.0)

        fit_ref = probe_noise_scaling(lambda z: z, x, y_base, snr_grid=grid, seed=5)

        # z ~ 1e-310 (subnormal representations): must not overflow ridge weights
        fit_tiny_z = probe_noise_scaling(
            lambda z: z * 1e-310,
            x,
            y_base,
            snr_grid=grid,
            seed=5,
        )
        assert fit_tiny_z.i_max == pytest.approx(fit_ref.i_max, rel=1e-4)
        assert fit_tiny_z.eta_bar == pytest.approx(fit_ref.eta_bar, rel=1e-4)

        # z ~ +-1.5e308: must not overflow centering inside ridge_fit
        def huge_z(z: np.ndarray) -> np.ndarray:
            scale = 1.5e308 / float(np.max(np.abs(z)))
            return z * scale

        fit_huge_z = probe_noise_scaling(huge_z, x, y_base, snr_grid=grid, seed=5)
        assert fit_huge_z.i_max == pytest.approx(fit_ref.i_max, rel=1e-5)
        assert fit_huge_z.eta_bar == pytest.approx(fit_ref.eta_bar, rel=1e-5)

        # y ~ +-1.5e308 with non-zero mean (so naive y - mean would overflow float64)
        y_shifted = y_base + 0.5 * float(np.max(np.abs(y_base)))
        y_huge = y_shifted * (1.5e308 / float(np.max(np.abs(y_shifted))))
        fit_huge_y = probe_noise_scaling(lambda z: z, x, y_huge, snr_grid=grid, seed=5)
        assert fit_huge_y.i_max == pytest.approx(fit_ref.i_max, rel=1e-6)
        assert fit_huge_y.eta_bar == pytest.approx(fit_ref.eta_bar, rel=1e-6)

    def test_probe_integer_torch_inputs_keep_float64_continuous_noise(self) -> None:
        rng = np.random.default_rng(19)
        x_int_np = rng.integers(-5, 6, size=(80, 4), dtype=np.int64)
        y_np = x_int_np.astype(np.float64) @ np.array([2.0, -1.5, 1.0, 0.5])
        x_int_t = torch.from_numpy(x_int_np.copy())
        y_t = torch.from_numpy(y_np.copy())

        seen_dtypes: list[torch.dtype] = []

        def rep_torch(inp: torch.Tensor) -> torch.Tensor:
            seen_dtypes.append(inp.dtype)
            return inp

        grid = (0.5, 2.0, 8.0, 32.0)
        fit_np = probe_noise_scaling(lambda z: z, x_int_np, y_np, snr_grid=grid, seed=9)
        fit_t = probe_noise_scaling(rep_torch, x_int_t, y_t, snr_grid=grid, seed=9)

        assert seen_dtypes
        assert all(dt == torch.float64 for dt in seen_dtypes)
        assert fit_t.fit_digest == fit_np.fit_digest


class TestCompareArchitectureNoiseRobustness:
    def test_tradeoff_crossover_detected_and_exact(self) -> None:
        # Arch A: higher clean ceiling (i_max=4.0), more noise-sensitive (eta_bar=4.0)
        # Arch B: lower ceiling (i_max=2.5), more noise-robust (eta_bar=0.5)
        # Check low-SNR slopes: A has 4/4=1.0 < B has 2.5/0.5=5.0 -> exact crossover!
        fit_a = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0, 64.0], i_max=4.0, eta_bar=4.0)
        )
        fit_b = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0, 64.0], i_max=2.5, eta_bar=0.5)
        )

        cmp_low = compare_architecture_noise_robustness(
            "transformer", fit_a, "conv_denoiser", fit_b, operating_snr=1.0
        )
        assert isinstance(cmp_low, NoiseRobustnessComparison)
        assert cmp_low.has_tradeoff_crossover is True
        assert cmp_low.crossover_snr is not None
        assert cmp_low.higher_ceiling_arch == "transformer"
        assert cmp_low.more_noise_robust_arch == "conv_denoiser"
        assert cmp_low.winner_at_operating_snr == "conv_denoiser"
        assert cmp_low.predicted_b > cmp_low.predicted_a

        # Verify exact equality at crossover_snr
        cross = cmp_low.crossover_snr
        assert fit_a.predict(cross) == pytest.approx(fit_b.predict(cross), rel=1e-12)

        # Operating above crossover -> transformer wins
        cmp_high = compare_architecture_noise_robustness(
            "transformer", fit_a, "conv_denoiser", fit_b, operating_snr=cross * 4.0
        )
        assert cmp_high.winner_at_operating_snr == "transformer"
        assert cmp_high.predicted_a > cmp_high.predicted_b

        # Operating right at crossover -> tie
        cmp_at = compare_architecture_noise_robustness(
            "transformer", fit_a, "conv_denoiser", fit_b, operating_snr=cross
        )
        assert cmp_at.winner_at_operating_snr == "tie"

        # Canonical JSON roundtrip
        loaded = canonical_loads(cmp_low.canonical_json())
        assert loaded["crossover_snr"] == pytest.approx(cross, rel=1e-12)
        assert len(cmp_low.digest()) == 64

    def test_strict_dominance_has_no_crossover(self) -> None:
        # Case 1: A has both higher i_max AND lower eta_bar
        fit_a = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=4.0, eta_bar=1.0)
        )
        fit_b = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=2.0, eta_bar=2.0)
        )
        cmp1 = compare_architecture_noise_robustness(
            "arch_a", fit_a, "arch_b", fit_b, operating_snr=1.0
        )
        assert cmp1.has_tradeoff_crossover is False
        assert cmp1.crossover_snr is None
        assert cmp1.winner_at_operating_snr == "arch_a"
        assert cmp1.higher_ceiling_arch == "arch_a"
        assert cmp1.more_noise_robust_arch == "arch_a"

        # Case 2: B has lower eta_bar, but A's i_max is so large that I_A/eta_A > I_B/eta_B
        # so A STILL beats B at every SNR > 0 (no crossover!)
        fit_c = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=10.0, eta_bar=2.0)
        )
        fit_d = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=1.0, eta_bar=1.0)
        )
        cmp2 = compare_architecture_noise_robustness(
            "arch_c", fit_c, "arch_d", fit_d, operating_snr=0.01
        )
        assert cmp2.has_tradeoff_crossover is False
        assert cmp2.crossover_snr is None
        assert cmp2.winner_at_operating_snr == "arch_c"
        assert cmp2.higher_ceiling_arch == "arch_c"
        assert cmp2.more_noise_robust_arch == "arch_d"

    def test_identical_architectures_tie(self) -> None:
        fit = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=3.0, eta_bar=2.0)
        )
        cmp = compare_architecture_noise_robustness("a", fit, "b", fit, operating_snr=2.0)
        assert cmp.winner_at_operating_snr == "tie"
        assert cmp.higher_ceiling_arch == "tie"
        assert cmp.more_noise_robust_arch == "tie"
        assert cmp.has_tradeoff_crossover is False
        assert cmp.crossover_snr is None

    def test_small_scale_parameters_never_produce_spurious_ties(self) -> None:
        # Reproducer 1: tiny eta_bar (4e-50 vs 0.5e-50)
        fit_a1 = fit_noise_scaling_law(
            _make_synthetic_points(
                [0.25e-50, 1e-50, 4e-50, 16e-50, 64e-50], i_max=4.0, eta_bar=4e-50
            )
        )
        fit_b1 = fit_noise_scaling_law(
            _make_synthetic_points(
                [0.25e-50, 1e-50, 4e-50, 16e-50, 64e-50], i_max=2.5, eta_bar=0.5e-50
            )
        )
        cmp1 = compare_architecture_noise_robustness(
            "arch_a", fit_a1, "arch_b", fit_b1, operating_snr=1e-50
        )
        assert cmp1.higher_ceiling_arch == "arch_a"
        assert cmp1.more_noise_robust_arch == "arch_b"
        assert cmp1.has_tradeoff_crossover is True
        assert cmp1.crossover_snr is not None
        assert cmp1.winner_at_operating_snr == "arch_b"
        assert "(arch_b wins below, arch_a wins above)" in cmp1.recommendation

        # Reproducer 2: tiny i_max and tiny eta_bar (4e-13 vs 2.5e-13, 4e-13 vs 0.5e-13)
        fit_a2 = fit_noise_scaling_law(
            _make_synthetic_points(
                [0.25e-13, 1e-13, 4e-13, 16e-13, 64e-13], i_max=4e-13, eta_bar=4e-13
            )
        )
        fit_b2 = fit_noise_scaling_law(
            _make_synthetic_points(
                [0.25e-13, 1e-13, 4e-13, 16e-13, 64e-13], i_max=2.5e-13, eta_bar=0.5e-13
            )
        )
        cmp2_low = compare_architecture_noise_robustness(
            "arch_a", fit_a2, "arch_b", fit_b2, operating_snr=1e-13
        )
        assert cmp2_low.higher_ceiling_arch == "arch_a"
        assert cmp2_low.more_noise_robust_arch == "arch_b"
        assert cmp2_low.has_tradeoff_crossover is True
        assert cmp2_low.crossover_snr is not None
        assert cmp2_low.winner_at_operating_snr == "arch_b"
        assert "(arch_b wins below, arch_a wins above)" in cmp2_low.recommendation

        cmp2_at = compare_architecture_noise_robustness(
            "arch_a", fit_a2, "arch_b", fit_b2, operating_snr=cmp2_low.crossover_snr
        )
        assert cmp2_at.winner_at_operating_snr == "tie"
        assert "use arch_b below" in cmp2_at.recommendation
        assert "and arch_a above it" in cmp2_at.recommendation

    def test_extreme_scale_crossover_solved_accurately_in_log_space(self) -> None:
        pts = tuple(_make_synthetic_points([0.5, 2.0, 8.0], i_max=2.0, eta_bar=1.0))
        fit_a = NoiseScalingFit(
            i_max=1e308,
            eta_bar=1e200,
            fit_r2=1.0,
            loo_cv_r2=None,
            operating_snr=None,
            operating_regime=None,
            marginal_gain_per_2x_snr=None,
            n_points=len(pts),
            points=pts,
        )
        fit_b = NoiseScalingFit(
            i_max=1e-100,
            eta_bar=1e-300,
            fit_r2=1.0,
            loo_cv_r2=None,
            operating_snr=None,
            operating_regime=None,
            marginal_gain_per_2x_snr=None,
            n_points=len(pts),
            points=pts,
        )
        cmp = compare_architecture_noise_robustness(
            "giant", fit_a, "robust", fit_b, operating_snr=1e-209
        )
        assert cmp.has_tradeoff_crossover is True
        assert cmp.crossover_snr is not None
        # True crossover is ~5.79e-209 (not the old float64 underflow cliff ~1.64e-124)
        assert 5e-209 < cmp.crossover_snr < 7e-209
        assert fit_a.predict(cmp.crossover_snr) == pytest.approx(
            fit_b.predict(cmp.crossover_snr), rel=1e-12
        )
        assert cmp.winner_at_operating_snr == "robust"
        cmp_above = compare_architecture_noise_robustness(
            "giant", fit_a, "robust", fit_b, operating_snr=cmp.crossover_snr * 10.0
        )
        assert cmp_above.winner_at_operating_snr == "giant"


class TestDiagnoseThreeAxisBottleneck:
    def _base_fit(self) -> NoiseScalingFit:
        return fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0, 64.0], i_max=4.0, eta_bar=2.0)
        )

    def test_severe_and_moderate_noise_limited_regimes(self) -> None:
        fit = self._base_fit()

        # Severe noise wall: operating_snr = 0.2 < 0.25 * eta_bar (0.5)
        diag_severe = diagnose_three_axis_bottleneck(fit, operating_snr=0.2)
        assert isinstance(diag_severe, ThreeAxisDiagnosis)
        assert diag_severe.noise_regime is NoiseRegime.NOISE_LIMITED
        assert diag_severe.bottleneck == "noise_limited"
        assert diag_severe.recommended_action == "switch_to_noise_robust_architecture"
        assert diag_severe.fraction_of_ceiling < 0.25

        # Moderate noise wall: operating_snr = 1.0 in [0.25 * eta_bar, eta_bar)
        diag_mod = diagnose_three_axis_bottleneck(
            fit,
            operating_snr=1.0,
            capacity_gain_per_2x=0.05,
            data_gain_per_2x=0.04,
        )
        assert diag_mod.noise_regime is NoiseRegime.NOISE_LIMITED
        assert diag_mod.bottleneck == "noise_limited"
        assert diag_mod.recommended_action == "denoise_or_increase_snr"

    def test_knee_transition_compares_all_three_axes(self) -> None:
        fit = self._base_fit()
        op_snr = 3.0  # in [eta_bar=2.0, 4*eta_bar=8.0)
        ng = fit.marginal_gain_2x(op_snr)

        # Noise dominates
        d_noise = diagnose_three_axis_bottleneck(
            fit, operating_snr=op_snr, capacity_gain_per_2x=0.01, data_gain_per_2x=0.01
        )
        assert d_noise.noise_regime is NoiseRegime.KNEE_TRANSITION
        assert d_noise.bottleneck == "noise_limited"
        assert d_noise.recommended_action == "denoise_or_increase_snr"

        # Capacity dominates
        d_cap = diagnose_three_axis_bottleneck(
            fit, operating_snr=op_snr, capacity_gain_per_2x=ng + 0.5, data_gain_per_2x=0.01
        )
        assert d_cap.bottleneck == "capacity_limited"
        assert d_cap.recommended_action == "scale_capacity"

        # Data dominates
        d_data = diagnose_three_axis_bottleneck(
            fit, operating_snr=op_snr, capacity_gain_per_2x=0.01, data_gain_per_2x=ng + 0.5
        )
        assert d_data.bottleneck == "data_limited"
        assert d_data.recommended_action == "acquire_more_data"

        # Balanced tie
        d_bal = diagnose_three_axis_bottleneck(
            fit, operating_snr=op_snr, capacity_gain_per_2x=ng, data_gain_per_2x=ng
        )
        assert d_bal.bottleneck == "balanced_or_saturated"
        assert d_bal.recommended_action == "refine_representation"

    def test_saturated_above_noise_floor_integrates_scaling_report(self) -> None:
        fit = self._base_fit()
        op_snr = 20.0  # >= 4 * eta_bar (8.0)

        # Capacity-limited ScalingReport
        cap_report = analyze_scaling(
            [
                ScalingPoint("base", 1000, 100, 100.0, 0.7, 0.6),
                ScalingPoint("wide", 2000, 100, 100.0, 0.9, 0.8),
                ScalingPoint("more_data", 1000, 200, 200.0, 0.7, 0.6),
            ]
        )
        d_cap = diagnose_three_axis_bottleneck(fit, operating_snr=op_snr, scaling_report=cap_report)
        assert d_cap.noise_regime is NoiseRegime.SATURATED_ABOVE_NOISE_FLOOR
        assert d_cap.bottleneck == "capacity_limited"
        assert d_cap.recommended_action == "scale_capacity"
        assert d_cap.scaling_bottleneck == "capacity"
        assert d_cap.capacity_gain_per_2x == pytest.approx(0.2)

        # Data-limited ScalingReport
        data_report = analyze_scaling(
            [
                ScalingPoint("base", 1000, 100, 100.0, 0.8, 0.5),
                ScalingPoint("wide", 2000, 100, 100.0, 0.9, 0.45),
                ScalingPoint("more_data", 1000, 200, 200.0, 0.8, 0.75),
            ]
        )
        d_data = diagnose_three_axis_bottleneck(
            fit, operating_snr=op_snr, scaling_report=data_report
        )
        assert d_data.bottleneck == "data_limited"
        assert d_data.recommended_action == "acquire_more_data"
        assert d_data.scaling_bottleneck == "data_or_memory"
        assert d_data.capacity_gain_per_2x == pytest.approx(-0.05)
        assert d_data.data_gain_per_2x == pytest.approx(0.25)

        # Saturated ScalingReport
        sat_report = analyze_scaling(
            [
                ScalingPoint("base", 1000, 100, 100.0, 0.99, 0.95),
                ScalingPoint("wide", 2000, 100, 100.0, 0.99, 0.95),
                ScalingPoint("more_data", 1000, 200, 200.0, 0.99, 0.95),
            ]
        )
        d_sat = diagnose_three_axis_bottleneck(fit, operating_snr=op_snr, scaling_report=sat_report)
        assert d_sat.bottleneck == "balanced_or_saturated"
        assert d_sat.recommended_action == "refine_representation"
        assert d_sat.scaling_bottleneck == "saturated"

        # Canonical JSON roundtrip
        loaded = canonical_loads(d_cap.canonical_json())
        assert loaded["bottleneck"] == "capacity_limited"
        assert loaded["noise_regime"] == "saturated_above_noise_floor"
        assert len(d_cap.digest()) == 64

    def test_small_scale_i_max_diagnosis_has_no_unit_floor_bias(self) -> None:
        fit_tiny = fit_noise_scaling_law(
            _make_synthetic_points([0.25, 1.0, 4.0, 16.0], i_max=1e-200, eta_bar=2.0)
        )
        # Saturated regime: capacity gain 1e-200 must strictly beat data gain 1e-201
        d_sat = diagnose_three_axis_bottleneck(
            fit_tiny,
            operating_snr=20.0,
            capacity_gain_per_2x=1e-200,
            data_gain_per_2x=1e-201,
        )
        assert d_sat.bottleneck == "capacity_limited"
        assert d_sat.recommended_action == "scale_capacity"

        # Knee transition regime: data gain 1e-200 beats noise_gain (~1.4e-201) and capacity
        d_knee = diagnose_three_axis_bottleneck(
            fit_tiny,
            operating_snr=3.0,
            capacity_gain_per_2x=1e-202,
            data_gain_per_2x=1e-200,
        )
        assert d_knee.bottleneck == "data_limited"
        assert d_knee.recommended_action == "acquire_more_data"

        # Noise-limited regime: capacity gain 1e-200 beats noise_gain and data
        d_nl = diagnose_three_axis_bottleneck(
            fit_tiny,
            operating_snr=1.0,
            capacity_gain_per_2x=1e-200,
            data_gain_per_2x=1e-202,
        )
        assert d_nl.bottleneck == "capacity_limited"
        assert d_nl.recommended_action == "scale_capacity"

    def test_noise_limited_cap_data_tie_above_noise_gain_is_balanced(self) -> None:
        fit = self._base_fit()
        op_snr = 1.0  # < eta_bar (2.0) -> NOISE_LIMITED
        ng = fit.marginal_gain_2x(op_snr)
        d_tie = diagnose_three_axis_bottleneck(
            fit,
            operating_snr=op_snr,
            capacity_gain_per_2x=ng + 1.0,
            data_gain_per_2x=ng + 1.0,
        )
        assert d_tie.noise_regime is NoiseRegime.NOISE_LIMITED
        assert d_tie.bottleneck == "balanced_or_saturated"
        assert d_tie.recommended_action == "refine_representation"


class TestValidationAndOffPosix:
    @pytest.mark.parametrize(
        "bad",
        [True, False, np.bool_(True), float("nan"), float("inf"), -1.0, 0.0, 1 + 2j, 10**400, "1"],
    )
    def test_noise_scaling_point_rejects_bad_snr(self, bad: object) -> None:
        with pytest.raises(CapacityError) as exc_info:
            NoiseScalingPoint(snr=bad, mutual_info_nats=1.0)  # type: ignore[arg-type]
        assert exc_info.value.code == "cap.invalid"

    def test_noise_scaling_point_rejects_bad_mi_loo_r2_and_surrogates(self) -> None:
        for bad_mi in (-0.1, float("nan"), float("inf"), True, 10**400, 1 + 0j):
            with pytest.raises(CapacityError):
                NoiseScalingPoint(snr=1.0, mutual_info_nats=bad_mi)  # type: ignore[arg-type]
        for bad_r2 in (-0.01, 1.0, 1.1, float("nan"), True, 10**400):
            with pytest.raises(CapacityError):
                NoiseScalingPoint(snr=1.0, mutual_info_nats=0.5, loo_r2=bad_r2)
        with pytest.raises(CapacityError):
            NoiseScalingPoint(snr=1.0, mutual_info_nats=0.5, label="bad\ud800surrogate")
        with pytest.raises(CapacityError):
            NoiseScalingPoint(snr=1.0, mutual_info_nats=0.5, label="   ")

    def test_fit_error_codes_insufficient_and_degenerate(self) -> None:
        pts_2 = _make_synthetic_points([1.0, 2.0], i_max=2.0, eta_bar=1.0)
        with pytest.raises(CapacityError) as exc_2:
            fit_noise_scaling_law(pts_2)
        assert exc_2.value.code == "cap.noise_insufficient_points"

        # 4 points but only 2 distinct SNRs
        pts_dup = [
            NoiseScalingPoint(snr=1.0, mutual_info_nats=0.5),
            NoiseScalingPoint(snr=1.0, mutual_info_nats=0.6),
            NoiseScalingPoint(snr=4.0, mutual_info_nats=1.2),
            NoiseScalingPoint(snr=4.0, mutual_info_nats=1.3),
        ]
        with pytest.raises(CapacityError) as exc_dup:
            fit_noise_scaling_law(pts_dup)
        assert exc_dup.value.code == "cap.noise_insufficient_points"

        # All-zero MI -> degenerate signal
        pts_zero = [
            NoiseScalingPoint(snr=0.5, mutual_info_nats=0.0),
            NoiseScalingPoint(snr=2.0, mutual_info_nats=0.0),
            NoiseScalingPoint(snr=8.0, mutual_info_nats=0.0),
        ]
        with pytest.raises(CapacityError) as exc_zero:
            fit_noise_scaling_law(pts_zero)
        assert exc_zero.value.code == "cap.noise_degenerate_signal"

    def test_probe_validation_errors(self) -> None:
        x = np.ones((10, 3))
        y = np.arange(10, dtype=np.float64)

        with pytest.raises(CapacityError):
            probe_noise_scaling("not_callable", x, y)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            probe_noise_scaling(lambda z: z, x, y, noise_kind="poisson")  # type: ignore[arg-type]
        with pytest.raises(CapacityError) as exc_grid:
            probe_noise_scaling(lambda z: z, x, y, snr_grid=(1.0, 2.0))
        assert exc_grid.value.code == "cap.noise_insufficient_points"
        with pytest.raises(CapacityError) as exc_zero_x:
            probe_noise_scaling(lambda z: z, np.zeros((10, 3)), y)
        assert exc_zero_x.value.code == "cap.noise_degenerate_signal"
        with pytest.raises(CapacityError) as exc_const_y:
            probe_noise_scaling(lambda z: z, x, np.ones(10))
        assert exc_const_y.value.code == "cap.noise_degenerate_targets"
        with pytest.raises(CapacityError):
            probe_noise_scaling(lambda z: z, np.array([[True, False]] * 5), np.arange(5.0))
        with pytest.raises(CapacityError):
            probe_noise_scaling(lambda z: z, x, y, n_repeats=True)
        with pytest.raises(CapacityError):
            probe_noise_scaling(lambda z: z, x, y, seed=-1)

    def test_compare_and_diagnose_validation(self) -> None:
        fit = fit_noise_scaling_law(_make_synthetic_points([0.5, 2.0, 8.0], i_max=2.0, eta_bar=1.0))
        with pytest.raises(CapacityError):
            compare_architecture_noise_robustness("same", fit, " same ", fit, operating_snr=1.0)
        with pytest.raises(CapacityError):
            compare_architecture_noise_robustness("a", fit, "b", fit, operating_snr=0.0)
        with pytest.raises(CapacityError):
            compare_architecture_noise_robustness("bad\ud800", fit, "b", fit, operating_snr=1.0)
        with pytest.raises(CapacityError):
            diagnose_three_axis_bottleneck("not_a_fit", operating_snr=1.0)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            diagnose_three_axis_bottleneck(
                fit,
                operating_snr=1.0,
                scaling_report="not_report",  # type: ignore[arg-type]
            )
        with pytest.raises(CapacityError):
            diagnose_three_axis_bottleneck(fit, operating_snr=float("nan"))

    def test_ast_zero_top_level_torch_store_meter_fb_fcntl_imports(self) -> None:
        import ast
        from pathlib import Path

        src_path = Path(__file__).resolve().parents[2] / "src" / "arah" / "cap" / "noise_scaling.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden_exact = {"fcntl", "torch", "arah.store", "arah.meter", "arah.fb"}
        forbidden_prefixes = ("torch.", "arah.store.", "arah.meter.", "arah.fb.")
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_exact, (
                        f"noise_scaling.py eagerly imports {alias.name}"
                    )
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"noise_scaling.py eagerly imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_exact, f"noise_scaling.py eagerly imports from {mod}"
                assert not mod.startswith(forbidden_prefixes), (
                    f"noise_scaling.py eagerly imports from {mod}"
                )

    def test_off_posix_zero_eager_store_meter_fb_fcntl_imports(self) -> None:
        script = """
import sys
sys.modules["fcntl"] = None
import arah.cap.noise_scaling as ns

forbidden = ("arah.store", "arah.store.repo", "arah.meter", "arah.fb", "arah.fb.solvers")
for mod in forbidden:
    assert mod not in sys.modules, f"unexpected eager import: {mod}"
assert sys.modules["fcntl"] is None

pts = [
    ns.NoiseScalingPoint(0.25, 0.5),
    ns.NoiseScalingPoint(1.0, 1.2),
    ns.NoiseScalingPoint(4.0, 2.0),
    ns.NoiseScalingPoint(16.0, 2.6),
]
fit = ns.fit_noise_scaling_law(pts, operating_snr=2.0)
cmp = ns.compare_architecture_noise_robustness("a", fit, "b", fit, operating_snr=2.0)
diag = ns.diagnose_three_axis_bottleneck(fit, operating_snr=2.0, capacity_gain_per_2x=0.5)
assert fit.fit_r2 > 0.9
assert cmp.winner_at_operating_snr == "tie"
assert diag.bottleneck == "capacity_limited"
for mod in forbidden:
    assert mod not in sys.modules, f"unexpected import during fit/compare/diagnose: {mod}"
assert sys.modules["fcntl"] is None

# Also verify probe_noise_scaling runs cleanly off-POSIX (fcntl=None, zero arah.store import)
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(size=(80, 4))
y = x @ np.array([1.0, -0.5, 0.25, 0.75]) + rng.normal(0.0, 0.2, size=80)
probe_fit = ns.probe_noise_scaling(
    lambda z: z,
    x,
    y,
    snr_grid=(0.5, 2.0, 8.0, 32.0),
    operating_snr=2.0,
    n_repeats=2,
    seed=0,
)
assert probe_fit.fit_r2 > 0.9
assert "arah.store" not in sys.modules
assert sys.modules["fcntl"] is None

# Also verify stochastic sampling diagnosis and iso-loss compute multiplier off-POSIX
samp = ns.diagnose_stochastic_sampling({"c1": [0.0, 1.0, 0.0, 1.0], "c2": [0.2, 0.8, 0.2, 0.8]})
assert samp.worth_sampling is True
mult = ns.compute_multiplier_report(
    [(10.0, 2.5), (100.0, 1.8), (1000.0, 1.5)],
    [(5.0, 2.5), (50.0, 1.8), (500.0, 1.5)],
    amortization_overhead=10.0,
)
assert mult.raw_compute_multiplier > 1.9
assert "arah.store" not in sys.modules
assert sys.modules["fcntl"] is None
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


class TestStochasticSamplingDiagnosis:
    def test_exact_anova_unbalanced_icc_and_best_of_k_concavity(self) -> None:
        # Hand-verifiable balanced case: 3 cases x 4 seeds
        samples = {
            "case_a": [0.0, 0.0, 1.0, 1.0],  # mean 0.5, ss_w = 1.0
            "case_b": [0.0, 1.0, 1.0, 1.0],  # mean 0.75, ss_w = 0.75
            "case_c": [0.0, 0.0, 0.0, 1.0],  # mean 0.25, ss_w = 0.75
        }
        diag = diagnose_stochastic_sampling(samples, higher_is_better=True, max_k=12)
        assert isinstance(diag, StochasticSamplingDiagnosis)
        assert diag.n_cases == 3
        assert diag.total_samples == 12
        assert diag.min_replicates == 4
        assert diag.max_replicates == 4

        # Exact ANOVA numbers: grand mean = 0.5
        # SS_B = 4*(0^2 + 0.25^2 + (-0.25)^2) = 0.5 -> MS_B = 0.25
        # SS_W = 1.0 + 0.75 + 0.75 = 2.5 -> MS_W = 2.5 / 9
        # MS_B < MS_W -> between_case_variance clamped cleanly at 0.0
        assert diag.within_case_variance == pytest.approx(2.5 / 9.0, rel=1e-12)
        assert diag.between_case_variance == 0.0
        assert diag.sampling_snr == 0.0
        assert diag.icc == 0.0
        assert diag.worth_sampling is True
        assert diag.verdict == "worth_sampling"
        assert 2 <= diag.recommended_k <= 12

        # Exact Best-of-k expectations for these binary cases:
        # case_a: 1 - (2/4)^k; case_b: 1 - (1/4)^k; case_c: 1 - (3/4)^k
        for k in range(1, 13):
            expected_score = ((1.0 - 0.5**k) + (1.0 - 0.25**k) + (1.0 - 0.75**k)) / 3.0
            assert diag.best_of_k_scores[k - 1] == pytest.approx(expected_score, rel=1e-12)
            assert diag.best_of_k_gains[k - 1] == pytest.approx(expected_score - 0.5, rel=1e-12)

        # Strict diminishing returns (concavity): delta(k+1) <= delta(k)
        deltas = [
            diag.best_of_k_gains[i + 1] - diag.best_of_k_gains[i]
            for i in range(len(diag.best_of_k_gains) - 1)
        ]
        assert all(d >= 0.0 for d in deltas)
        assert all(deltas[i + 1] <= deltas[i] + 1e-15 for i in range(len(deltas) - 1))

        # Order independence & canonical JSON round-trip
        diag_rev = diagnose_stochastic_sampling(
            {"case_c": samples["case_c"], "case_b": samples["case_b"], "case_a": samples["case_a"]},
            higher_is_better=True,
            max_k=12,
        )
        assert diag_rev.digest() == diag.digest()
        assert canonical_loads(diag.canonical_json())["recommended_k"] == diag.recommended_k

    def test_unbalanced_anova_positive_snr_and_lower_is_better(self) -> None:
        # Clear between-case signal + moderate within-case noise, unbalanced replicates (m=2, 4, 6)
        samples = {
            "easy": [0.10, 0.14],
            "med": [0.50, 0.54, 0.46, 0.50],
            "hard": [0.90, 0.94, 0.86, 0.92, 0.88, 0.90],
        }
        diag_low = diagnose_stochastic_sampling(samples, higher_is_better=False, max_k=8)
        assert diag_low.min_replicates == 2
        assert diag_low.max_replicates == 6
        assert diag_low.between_case_variance > 0.0
        assert diag_low.within_case_variance > 0.0
        assert diag_low.sampling_snr == pytest.approx(
            diag_low.between_case_variance / diag_low.within_case_variance, rel=1e-12
        )
        assert diag_low.icc == pytest.approx(
            diag_low.sampling_snr / (1.0 + diag_low.sampling_snr), rel=1e-12
        )
        # For lower-is-better, Best-of-k scores strictly decrease while gains increase
        assert diag_low.best_of_k_scores[-1] < diag_low.best_of_k_scores[0]
        assert diag_low.best_of_k_gains[-1] > 0.0
        assert diag_low.best_of_k_scores[0] - diag_low.best_of_k_scores[-1] == pytest.approx(
            diag_low.best_of_k_gains[-1], rel=1e-12
        )
        # Huge ICC (~0.99+) -> noise_saturated!
        assert diag_low.icc > 0.95
        assert diag_low.worth_sampling is False
        assert diag_low.verdict == "noise_saturated"
        assert diag_low.recommended_k == 1

    def test_deterministic_and_constant_samples_are_noise_saturated(self) -> None:
        det = diagnose_stochastic_sampling({"a": [0.2, 0.2, 0.2], "b": [0.8, 0.8, 0.8]}, max_k=8)
        assert det.within_case_variance == 0.0
        assert det.between_case_variance > 0.0
        assert det.sampling_snr is None
        assert det.icc == 1.0
        assert det.worth_sampling is False
        assert det.verdict == "noise_saturated"
        assert det.recommended_k == 1
        assert all(g == 0.0 for g in det.best_of_k_gains)
        assert json.loads(json.dumps(det.to_json(), allow_nan=False))["sampling_snr"] is None

        const = diagnose_stochastic_sampling({"a": [0.5, 0.5], "b": [0.5, 0.5]}, max_k=4)
        assert const.within_case_variance == 0.0
        assert const.between_case_variance == 0.0
        assert const.sampling_snr is None
        assert const.icc == 0.0
        assert const.worth_sampling is False
        assert const.recommended_k == 1
        assert json.loads(json.dumps(const.to_json(), allow_nan=False))["sampling_snr"] is None

        # Direct construction rejects non-finite sampling_snr
        with pytest.raises(CapacityError):
            StochasticSamplingDiagnosis(
                n_cases=2,
                total_samples=4,
                min_replicates=2,
                max_replicates=2,
                higher_is_better=True,
                max_k=2,
                between_case_variance=1.0,
                within_case_variance=0.0,
                sampling_snr=math.inf,
                icc=1.0,
                best_of_k_scores=(0.5, 0.5),
                best_of_k_gains=(0.0, 0.0),
                marginal_gain_2x=0.0,
                recommended_k=1,
                worth_sampling=False,
                verdict="noise_saturated",
                recommendation="deterministic",
            )

    def test_stochastic_sampling_strict_affine_scale_and_shift_invariance(self) -> None:
        base = {
            "case_a": [0.0, 0.0, 1.0, 1.0],
            "case_b": [0.0, 1.0, 1.0, 1.0],
            "case_c": [0.0, 0.0, 0.0, 1.0],
        }
        ref = diagnose_stochastic_sampling(base, higher_is_better=True, max_k=12)
        assert ref.worth_sampling is True
        assert ref.verdict == "worth_sampling"
        assert ref.recommended_k >= 2

        transforms = [
            ("scale_1e-13", lambda x: x * 1e-13),
            ("scale_1e-100", lambda x: x * 1e-100),
            ("scale_1e100", lambda x: x * 1e100),
            ("shift_+1e8", lambda x: x + 1e8),
            ("affine_1e8+1e-4", lambda x: 1e8 + 1e-4 * x),
        ]
        for label, fn in transforms:
            transformed = {k: [fn(v) for v in vs] for k, vs in base.items()}
            diag = diagnose_stochastic_sampling(transformed, higher_is_better=True, max_k=12)
            assert diag.worth_sampling == ref.worth_sampling, label
            assert diag.verdict == ref.verdict, label
            assert diag.recommended_k == ref.recommended_k, label
            json.dumps(diag.to_json(), allow_nan=False)

    def test_stochastic_sampling_validation(self) -> None:
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling("not_a_mapping")  # type: ignore[arg-type]
        with pytest.raises(CapacityError) as exc_1case:
            diagnose_stochastic_sampling({"only_one": [0.1, 0.2]})
        assert exc_1case.value.code == "cap.noise_insufficient_points"
        with pytest.raises(CapacityError) as exc_1rep:
            diagnose_stochastic_sampling({"a": [0.1], "b": [0.2, 0.3]})
        assert exc_1rep.value.code == "cap.noise_insufficient_points"
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling({"a": [True, False], "b": [0.1, 0.2]})
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling({"a": [0.1, float("nan")], "b": [0.1, 0.2]})
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling({"a": [0.1, 0.2], " a ": [0.3, 0.4]})
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling(
                {"a": [0.1, 0.2], "b": [0.3, 0.4]},
                higher_is_better=1,  # type: ignore[arg-type]
            )
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling({"a": [0.1, 0.2], "b": [0.3, 0.4]}, max_k=0)
        with pytest.raises(CapacityError):
            diagnose_stochastic_sampling({"a": [0.1, 0.2], "b": [0.3, 0.4]}, max_k=True)

    def test_stochastic_sampling_opposite_sign_float_max_and_subnormal_safety(self) -> None:
        # Opposite-sign near-float_max scores must raise CapacityError(cap.noise_overflow),
        # NEVER raw OverflowError from x - grand_mean overflowing before _power_of_two_scale
        with pytest.raises(CapacityError) as exc_within:
            diagnose_stochastic_sampling({"a": [1.5e308, 1.5e308], "b": [1.5e308, -1.5e308]})
        assert exc_within.value.code == "cap.noise_overflow"

        with pytest.raises(CapacityError) as exc_between:
            diagnose_stochastic_sampling({"a": [1.5e308, 1.5e308], "b": [-1.5e308, -1.5e308]})
        assert exc_between.value.code == "cap.noise_overflow"

        # Constant near-float_max scores stay finite and noise-saturated
        const_huge = diagnose_stochastic_sampling(
            {"a": [1.5e308, 1.5e308], "b": [1.5e308, 1.5e308]}, max_k=4
        )
        assert const_huge.within_case_variance == 0.0
        assert const_huge.between_case_variance == 0.0
        assert const_huge.verdict == "noise_saturated"
        assert const_huge.best_of_k_scores[0] == 1.5e308
        json.dumps(const_huge.to_json(), allow_nan=False)

        # Extreme subnormal scores stay finite without underflow crash
        sub_diag = diagnose_stochastic_sampling(
            {"a": [5e-324, 5e-324], "b": [5e-324, 0.0]}, max_k=4
        )
        assert sub_diag.within_case_variance == 0.0
        assert sub_diag.between_case_variance == 0.0
        json.dumps(sub_diag.to_json(), allow_nan=False)


class TestComputeMultiplierReport:
    def test_exact_power_law_with_and_without_irreducible_floor_and_amortization(self) -> None:
        # Pure power law (E = 0): L_base(C) = 10 * C^-0.5, L_cand(C) = L_base(2 * C)
        cs = [10.0, 40.0, 160.0, 640.0]
        base_pure = [(c, 10.0 * (c**-0.5)) for c in cs]
        cand_pure = [(c, 10.0 * ((2.0 * c) ** -0.5)) for c in cs]

        rep_pure = compute_multiplier_report(base_pure, cand_pure)
        assert isinstance(rep_pure, ComputeMultiplierReport)
        assert isinstance(rep_pure.baseline_fit, PowerLawLossFit)
        assert rep_pure.baseline_fit.irreducible_loss_e == pytest.approx(0.0, abs=1e-9)
        assert rep_pure.baseline_fit.exponent_gamma == pytest.approx(0.5, rel=1e-6)
        assert rep_pure.baseline_fit.scale_a == pytest.approx(10.0, rel=1e-6)
        assert rep_pure.raw_compute_multiplier == pytest.approx(2.0, rel=1e-6)
        assert rep_pure.compute_multiplier == pytest.approx(2.0, rel=1e-6)
        assert rep_pure.is_extrapolated is False
        assert rep_pure.warning is None

        # Power law with irreducible floor E = 1.5 and true 4x compute speedup
        e_true, a_true, gamma_true = 1.5, 8.0, 0.4
        base_e = [(c, e_true + a_true * (c**-gamma_true)) for c in (10.0, 50.0, 250.0, 1250.0)]
        cand_e = [
            (c, e_true + a_true * ((4.0 * c) ** -gamma_true)) for c in (10.0, 50.0, 250.0, 1250.0)
        ]
        # Target loss inside overlap: L(250) on baseline = 1.5 + 8 * 250^-0.4
        l_star = e_true + a_true * (250.0**-gamma_true)
        rep_e = compute_multiplier_report(base_e, cand_e, target_loss=l_star)
        assert rep_e.baseline_fit.irreducible_loss_e == pytest.approx(e_true, rel=1e-4)
        assert rep_e.candidate_fit.irreducible_loss_e == pytest.approx(e_true, rel=1e-4)
        assert rep_e.baseline_compute_at_target == pytest.approx(250.0, rel=1e-4)
        assert rep_e.candidate_compute_at_target == pytest.approx(62.5, rel=1e-4)
        assert rep_e.raw_compute_multiplier == pytest.approx(4.0, rel=1e-4)
        assert rep_e.compute_multiplier == pytest.approx(4.0, rel=1e-4)
        assert rep_e.net_compute_saved == pytest.approx(187.5, rel=1e-4)
        assert rep_e.is_extrapolated is False

        # Honest amortization overhead: C_amort = 62.5 -> eff cand = 125 -> m = 250 / 125 = 2.0
        rep_amort = compute_multiplier_report(
            base_e, cand_e, target_loss=l_star, amortization_overhead=62.5
        )
        assert rep_amort.raw_compute_multiplier == pytest.approx(4.0, rel=1e-4)
        assert rep_amort.effective_candidate_compute == pytest.approx(125.0, rel=1e-4)
        assert rep_amort.compute_multiplier == pytest.approx(2.0, rel=1e-4)
        assert rep_amort.net_compute_saved == pytest.approx(125.0, rel=1e-4)

        # Heavy amortization overhead exceeding savings -> m < 1.0, net_compute_saved < 0!
        rep_heavy = compute_multiplier_report(
            base_e, cand_e, target_loss=l_star, amortization_overhead=300.0
        )
        assert rep_heavy.compute_multiplier < 1.0
        assert rep_heavy.net_compute_saved < 0.0

        # Canonical JSON round-trip & order invariance
        rep_shuffled = compute_multiplier_report(
            list(reversed(base_e)), list(reversed(cand_e)), target_loss=l_star
        )
        assert rep_shuffled.digest() == rep_e.digest()
        assert canonical_loads(rep_e.canonical_json())["target_loss"] == pytest.approx(
            l_star, rel=1e-12
        )

    def test_two_point_curve_extrapolation_warning_and_validation(self) -> None:
        base_2 = [(10.0, 4.0), (40.0, 2.0)]  # L = 4 * (C/10)^-0.5
        cand_2 = [(5.0, 4.0), (20.0, 2.0)]  # exact 2x faster
        rep = compute_multiplier_report(base_2, cand_2, target_loss=1.0)
        assert rep.compute_multiplier == pytest.approx(2.0, rel=1e-12)
        assert rep.is_extrapolated is True
        assert rep.warning is not None
        assert "extrapolation" in rep.warning.lower()

        # Target loss at or below irreducible floor E raises CapacityError
        base_e = [(c, 2.0 + 5.0 * (c**-0.5)) for c in (10.0, 40.0, 160.0, 640.0)]
        cand_e = [(c, 2.0 + 3.0 * (c**-0.5)) for c in (10.0, 40.0, 160.0, 640.0)]
        with pytest.raises(CapacityError):
            compute_multiplier_report(base_e, cand_e, target_loss=1.5)

        # Non-decreasing curve rejected with degenerate signal
        with pytest.raises(CapacityError) as exc_inc:
            compute_multiplier_report([(10.0, 1.0), (100.0, 2.0)], cand_2)
        assert exc_inc.value.code == "cap.noise_degenerate_signal"

        # Validation errors
        with pytest.raises(CapacityError):
            compute_multiplier_report([(10.0, 2.0)], cand_2)
        with pytest.raises(CapacityError):
            compute_multiplier_report([(10.0, 2.0), (10.0, 1.5)], cand_2)
        with pytest.raises(CapacityError):
            compute_multiplier_report([(0.0, 2.0), (10.0, 1.0)], cand_2)
        with pytest.raises(CapacityError):
            compute_multiplier_report([(True, 2.0), (10.0, 1.0)], cand_2)  # type: ignore[list-item]
        with pytest.raises(CapacityError):
            compute_multiplier_report(base_2, cand_2, amortization_overhead=-1.0)
        with pytest.raises(CapacityError):
            compute_multiplier_report(base_2, cand_2, target_loss=0.0)

    def test_constant_multipt_curves_rejected_and_llm_scale_compute_invariance(self) -> None:
        valid_cand = [(10.0, 4.0), (100.0, 2.0), (1000.0, 1.5)]
        # Constant 3-point and 5-point curves MUST be rejected with cap.noise_degenerate_signal
        for const_curve in (
            [(10.0, 2.0), (100.0, 2.0), (1000.0, 2.0)],
            [(1.0, 1.7), (2.0, 1.7), (4.0, 1.7), (8.0, 1.7), (16.0, 1.7)],
            [(10.0, 0.3), (100.0, 0.3), (1000.0, 0.3)],
            # Tiny 1e-15 floating-point wobble on flat curve
            [(10.0, 2.0), (100.0, 2.0 - 1e-15), (1000.0, 2.0 - 2e-15)],
            # Symmetric non-decreasing U-shaped curve
            [(10.0, 2.0), (100.0, 1.0), (1000.0, 2.0)],
        ):
            with pytest.raises(CapacityError) as exc_c:
                compute_multiplier_report(const_curve, valid_cand)
            assert exc_c.value.code == "cap.noise_degenerate_signal"

        # LLM-scale compute C ~ 1e20 with steep gamma = 16 where uncentered a = exp(log_a) > 1e308
        cs_unit = [1.0, 1.05, 1.10, 1.15, 1.20]
        e_true, gamma_true = 1.5, 16.0
        base_unit = [(c, e_true + 2.0 * (c**-gamma_true)) for c in cs_unit]
        cand_unit = [(c, e_true + 2.0 * ((1.10 * c) ** -gamma_true)) for c in cs_unit]
        rep_unit = compute_multiplier_report(base_unit, cand_unit)

        scale = 1e20
        base_llm = [(scale * c, loss) for c, loss in base_unit]
        cand_llm = [(scale * c, loss) for c, loss in cand_unit]
        rep_llm = compute_multiplier_report(base_llm, cand_llm)

        # Uncentered scale_a exceeds float64 -> None, while log_scale_a, gamma, E stay exact!
        assert rep_llm.baseline_fit.scale_a is None
        assert math.isfinite(rep_llm.baseline_fit.log_scale_a)
        assert rep_llm.baseline_fit.log_scale_a > 709.78
        assert rep_llm.baseline_fit.exponent_gamma == pytest.approx(gamma_true, rel=1e-5)
        assert rep_llm.baseline_fit.irreducible_loss_e == pytest.approx(e_true, rel=1e-5)
        assert rep_llm.candidate_fit.scale_a is None
        assert rep_llm.compute_multiplier == pytest.approx(rep_unit.compute_multiplier, rel=1e-6)
        assert rep_llm.raw_compute_multiplier == pytest.approx(1.10, rel=1e-6)
        assert rep_llm.baseline_fit.predict_loss(1.10 * scale) == pytest.approx(
            e_true + 2.0 * (1.10**-gamma_true), rel=1e-6
        )
        assert rep_llm.baseline_fit.invert_compute(
            e_true + 2.0 * (1.10**-gamma_true)
        ) == pytest.approx(1.10 * scale, rel=1e-6)

        # Strict RFC-8259 JSON serialization
        json.dumps(rep_llm.to_json(), allow_nan=False)
        json.dumps(rep_unit.to_json(), allow_nan=False)


class TestThreeAxisMallowsAudit:
    def test_ridge_df_rank_cap_mallows_cp_and_extreme_scales(self) -> None:
        sv = np.array([10.0, 4.0, 2.0, 0.5, 0.0], dtype=np.float64)
        lam = 4.0
        rss = 12.5
        sigma2 = 0.25
        n = 50

        rep = three_axis_mallows_audit(sv, rss, sigma2, n, ridge_lam=lam)
        assert isinstance(rep, ThreeAxisMallowsReport)
        expected_h = [s * s / (s * s + lam) if s > 0 else 0.0 for s in sv]
        expected_df = sum(expected_h)
        expected_df_sq = sum(h * h for h in expected_h)

        assert rep.effective_df == pytest.approx(expected_df, rel=1e-12)
        assert rep.effective_df_sq == pytest.approx(expected_df_sq, rel=1e-12)
        assert rep.rank_cap == min(n, len(sv))
        assert rep.rank_cap_satisfied is True
        assert rep.effective_df <= rep.rank_cap
        assert rep.mallows_cp == pytest.approx(rss + 2.0 * sigma2 * expected_df, rel=1e-12)
        assert rep.mallows_cp_standardized == pytest.approx(
            rss / sigma2 + 2.0 * expected_df - n, rel=1e-12
        )
        assert rep.noise_overfitting_variance_risk == pytest.approx(
            sigma2 * expected_df_sq / n, rel=1e-12
        )
        assert rep.overfitting_alarm is False
        assert rep.compute_flops is None
        json.dumps(rep.to_json(), allow_nan=False)

        # OLS limit (ridge_lam == 0) with high df triggers overfitting_alarm
        rep_ols = three_axis_mallows_audit(
            [3.0, 2.0, 1.0, 0.5], rss=1.0, noise_variance=0.1, n_samples=6, ridge_lam=0.0
        )
        assert rep_ols.effective_df == pytest.approx(4.0, abs=1e-12)
        assert rep_ols.effective_df_sq == pytest.approx(4.0, abs=1e-12)
        assert rep_ols.overfitting_alarm is True

        # Extreme singular-value scales (1e-200 and 1e200) with matching ridge_lam
        rep_tiny = three_axis_mallows_audit(
            [1e-150, 2e-150], rss=1.0, noise_variance=0.5, n_samples=10, ridge_lam=1e-300
        )
        rep_huge = three_axis_mallows_audit(
            [1e150, 2e150], rss=1.0, noise_variance=0.5, n_samples=10, ridge_lam=1e300
        )
        assert rep_tiny.effective_df == pytest.approx(rep_huge.effective_df, rel=1e-12)
        assert rep_tiny.effective_df == pytest.approx(0.5 + 0.8, rel=1e-12)
        json.dumps(rep_tiny.to_json(), allow_nan=False)
        json.dumps(rep_huge.to_json(), allow_nan=False)

    def test_chinchilla_am_gm_global_optimality_and_inefficiency_multiplier(self) -> None:
        compute = 5.76e23
        a_c, b_c, alpha, beta, e_c = 406.4, 410.7, 0.34, 0.28, 1.69
        rep_opt = three_axis_mallows_audit(
            [5.0, 2.0],
            rss=2.0,
            noise_variance=0.1,
            n_samples=100,
            ridge_lam=0.5,
            compute_flops=compute,
            chinchilla_a=a_c,
            chinchilla_b=b_c,
            chinchilla_alpha=alpha,
            chinchilla_beta=beta,
            irreducible_loss=e_c,
        )
        assert rep_opt.optimal_params is not None
        assert rep_opt.optimal_tokens is not None
        assert rep_opt.optimal_min_loss is not None
        n_star = rep_opt.optimal_params
        d_star = rep_opt.optimal_tokens

        # Exact compute constraint 6*N*D = C and AM-GM equality alpha*A*N^-alpha = beta*B*D^-beta
        assert 6.0 * n_star * d_star == pytest.approx(compute, rel=1e-12)
        lhs = alpha * a_c * (n_star ** (-alpha))
        rhs = beta * b_c * (d_star ** (-beta))
        assert lhs == pytest.approx(rhs, rel=1e-12)
        assert rep_opt.optimal_tokens_per_param == pytest.approx(d_star / n_star, rel=1e-12)

        # Exact frontier allocation gives excess_loss == 0 and inefficiency == 1.0
        rep_exact = three_axis_mallows_audit(
            [5.0, 2.0],
            rss=2.0,
            noise_variance=0.1,
            n_samples=100,
            compute_flops=compute,
            actual_params=n_star,
            actual_tokens=d_star,
        )
        assert rep_exact.excess_loss_over_frontier == pytest.approx(0.0, abs=1e-12)
        assert rep_exact.compute_inefficiency_multiplier == pytest.approx(1.0, rel=1e-12)
        json.dumps(rep_exact.to_json(), allow_nan=False)

        # Any iso-FLOP perturbation (k * N*, D* / k) for k != 1 strictly increases loss
        for k in (0.1, 0.5, 0.9, 1.1, 2.0, 10.0):
            rep_pert = three_axis_mallows_audit(
                [5.0, 2.0],
                rss=2.0,
                noise_variance=0.1,
                n_samples=100,
                compute_flops=compute,
                actual_params=k * n_star,
                actual_tokens=d_star / k,
            )
            assert rep_pert.actual_predicted_loss is not None
            assert rep_pert.excess_loss_over_frontier is not None
            assert rep_pert.compute_inefficiency_multiplier is not None
            assert rep_pert.actual_predicted_loss > rep_opt.optimal_min_loss
            assert rep_pert.excess_loss_over_frontier > 0.0
            assert rep_pert.compute_inefficiency_multiplier > 1.0
            json.dumps(rep_pert.to_json(), allow_nan=False)

        # Inferred compute when only actual_params & actual_tokens are given
        rep_inf = three_axis_mallows_audit(
            [1.0],
            rss=0.5,
            noise_variance=0.1,
            n_samples=10,
            actual_params=n_star,
            actual_tokens=d_star,
        )
        assert rep_inf.compute_flops == pytest.approx(compute, rel=1e-12)
        assert rep_inf.compute_inefficiency_multiplier == pytest.approx(1.0, rel=1e-12)

    def test_mallows_audit_strict_validation(self) -> None:
        with pytest.raises(CapacityError):
            three_axis_mallows_audit([-1.0, 2.0], 1.0, 0.5, 10)
        with pytest.raises(CapacityError):
            three_axis_mallows_audit([1.0, 2.0, 3.0], 1.0, 0.5, 2)  # rank > n_samples
        with pytest.raises(CapacityError):
            three_axis_mallows_audit([1.0], 1.0, 0.0, 10)
        with pytest.raises(CapacityError):
            three_axis_mallows_audit([1.0], 1.0, 0.5, 10, actual_params=1e9)  # missing tokens

    def test_mallows_audit_inferred_compute_underflow_and_extreme_exponents(self) -> None:
        # Inferred 6 * N * D underflow and overflow must raise typed CapacityError
        with pytest.raises(CapacityError) as exc_under:
            three_axis_mallows_audit(
                [2.0, 1.0], 1.0, 0.25, 10, actual_params=1e-165, actual_tokens=1e-165
            )
        assert exc_under.value.code == "cap.noise_overflow"

        with pytest.raises(CapacityError) as exc_over:
            three_axis_mallows_audit(
                [2.0, 1.0], 1.0, 0.25, 10, actual_params=1e165, actual_tokens=1e165
            )
        assert exc_over.value.code == "cap.noise_overflow"

        # Tiny exponents (1e-200) where naive alpha*beta underflows to 0 must not ZeroDivisionError
        rep_tiny_eq = three_axis_mallows_audit(
            [2.0, 1.0],
            1.0,
            0.25,
            10,
            compute_flops=6e20,
            actual_params=1e10,
            actual_tokens=1e10,
            chinchilla_a=400.0,
            chinchilla_b=400.0,
            chinchilla_alpha=1e-200,
            chinchilla_beta=1e-200,
        )
        assert rep_tiny_eq.compute_inefficiency_multiplier == pytest.approx(1.0, rel=1e-12)
        json.dumps(rep_tiny_eq.to_json(), allow_nan=False)

        with pytest.raises(CapacityError) as exc_tiny_diff:
            three_axis_mallows_audit(
                [2.0, 1.0],
                1.0,
                0.25,
                10,
                compute_flops=6e20,
                actual_params=1e10,
                actual_tokens=1e10,
                chinchilla_alpha=1e-200,
                chinchilla_beta=1e-200,
            )
        assert exc_tiny_diff.value.code == "cap.noise_overflow"

        # Subnormal exponents whose harmonic gamma underflows float64 raise typed CapacityError
        with pytest.raises(CapacityError) as exc_sub:
            three_axis_mallows_audit(
                [2.0, 1.0],
                1.0,
                0.25,
                10,
                compute_flops=6e20,
                actual_params=1e10,
                actual_tokens=1e10,
                chinchilla_a=400.0,
                chinchilla_b=400.0,
                chinchilla_alpha=5e-324,
                chinchilla_beta=5e-324,
            )
        assert exc_sub.value.code == "cap.noise_overflow"

        # Huge exponents (1e200 and 1e308) must return finite JSON without overflow/NaN
        for exp_val in (1e200, 1e308):
            rep_huge = three_axis_mallows_audit(
                [2.0, 1.0],
                1.0,
                0.25,
                10,
                compute_flops=6e20,
                actual_params=1e10,
                actual_tokens=1e10,
                chinchilla_alpha=exp_val,
                chinchilla_beta=exp_val,
            )
            assert rep_huge.compute_inefficiency_multiplier == pytest.approx(1.0, rel=1e-12)
            json.dumps(rep_huge.to_json(), allow_nan=False)
