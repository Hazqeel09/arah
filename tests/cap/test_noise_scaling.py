"""Tests for 3rd-axis measurement-noise scaling law (src/arah/cap/noise_scaling.py)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from arah._canonical import canonical_loads
from arah.cap.noise_scaling import (
    NoiseRegime,
    NoiseRobustnessComparison,
    NoiseScalingFit,
    NoiseScalingPoint,
    ThreeAxisDiagnosis,
    compare_architecture_noise_robustness,
    diagnose_three_axis_bottleneck,
    fit_noise_scaling_law,
    probe_noise_scaling,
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
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
