"""Tests for controlled capacity-vs-data scaling & DoF freezing (src/arah/cap/scaling.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from arah._canonical import canonical_loads
from arah.cap import (
    PowerLawFit,
    ScalingPoint,
    ScalingReport,
    analyze_scaling,
    power_law_extrapolation,
)
from arah.errors import CapacityError
from arah.meter import DoFLedger


class TestAnalyzeScaling:
    def test_separates_width_and_data_elasticity_higher_is_better(self) -> None:
        # 2x2 controlled grid:
        # Width doubling at N=100: 0.60 -> 0.70 (+0.10 per log2 P)
        # Width doubling at N=200: 0.80 -> 0.90 (+0.10 per log2 P)
        # Data doubling at P=1000: 0.60 -> 0.80 (+0.20 per log2 N)
        # Data doubling at P=2000: 0.70 -> 0.90 (+0.20 per log2 N)
        points = [
            ScalingPoint("p1_n1", 1000, 100, 100.0, 0.75, 0.60, dof_count=5),
            ScalingPoint("p2_n1", 2000, 100, 100.0, 0.85, 0.70, dof_count=10),
            ScalingPoint("p1_n2", 1000, 200, 200.0, 0.85, 0.80, dof_count=5),
            ScalingPoint("p2_n2", 2000, 200, 200.0, 0.92, 0.90, dof_count=10),
        ]
        report = analyze_scaling(points, higher_is_better=True)
        assert isinstance(report, ScalingReport)
        assert report.width_elasticity == pytest.approx(0.10)
        assert report.data_elasticity == pytest.approx(0.20)
        assert report.widening_helps is True
        assert report.more_data_helps is True
        assert report.bottleneck == "both"
        assert report.freeze_undetermined_constants is False
        assert report.dof_vs_neff_ratio == pytest.approx(10.0 / 200.0)

    def test_loss_metric_lower_is_better_data_or_memory_bottleneck(self) -> None:
        # Widening increases val loss (bad -> negative elasticity)
        # More data decreases val loss (good -> positive elasticity)
        points = [
            ScalingPoint("base", 1000, 100, 100.0, 0.15, 0.30, dof_count=8),
            ScalingPoint("wide", 2000, 100, 100.0, 0.05, 0.38, dof_count=16),
            ScalingPoint("more_data", 1000, 200, 200.0, 0.14, 0.20, dof_count=8),
        ]
        report = analyze_scaling(points, higher_is_better=False)
        assert report.width_elasticity == pytest.approx(-0.08)
        assert report.data_elasticity == pytest.approx(0.10)
        assert report.widening_helps is False
        assert report.more_data_helps is True
        assert report.bottleneck == "data_or_memory"

    def test_capacity_bottleneck_and_saturated_bottleneck(self) -> None:
        cap_points = [
            ScalingPoint("base", 1000, 100, 100.0, 0.65, 0.60, dof_count=4),
            ScalingPoint("wide", 2000, 100, 100.0, 0.85, 0.78, dof_count=8),
            ScalingPoint("more_data", 1000, 200, 200.0, 0.64, 0.60, dof_count=4),
        ]
        cap_report = analyze_scaling(cap_points, higher_is_better=True)
        assert cap_report.widening_helps is True
        assert cap_report.more_data_helps is False
        assert cap_report.bottleneck == "capacity"

        sat_points = [
            ScalingPoint("base", 1000, 100, 100.0, 0.99, 0.95, dof_count=4),
            ScalingPoint("wide", 2000, 100, 100.0, 0.99, 0.95, dof_count=8),
            ScalingPoint("more_data", 1000, 200, 200.0, 0.99, 0.95, dof_count=4),
        ]
        sat_report = analyze_scaling(sat_points, higher_is_better=True)
        assert sat_report.widening_helps is False
        assert sat_report.more_data_helps is False
        assert sat_report.bottleneck == "saturated"

    def test_confounded_diagonal_sweep_returns_insufficient_points(self) -> None:
        points = [
            ScalingPoint("s1", 1000, 100, 100.0, 0.6, 0.5),
            ScalingPoint("s2", 2000, 200, 200.0, 0.8, 0.7),
            ScalingPoint("s3", 4000, 400, 400.0, 0.9, 0.85),
        ]
        report = analyze_scaling(points)
        assert report.width_elasticity is None
        assert report.data_elasticity is None
        assert report.widening_helps is None
        assert report.more_data_helps is None
        assert report.bottleneck == "insufficient_points"

    def test_dof_ledger_and_saturation_discounting_freeze_constants(self) -> None:
        ledger = DoFLedger()
        for i in range(30):
            ledger.fitted(f"c{i}", 1)
        points = [
            ScalingPoint("a", 1000, 100, 50.0, 0.8, 0.7),
            ScalingPoint("b", 2000, 100, 50.0, 0.9, 0.8),
        ]
        # Without saturation: n_eff_adj = 50 > 30 -> determined
        r_det = analyze_scaling(points, dof_ledger=ledger, saturated_fraction=0.0)
        assert r_det.freeze_undetermined_constants is False
        assert r_det.dof_vs_neff_ratio == pytest.approx(30.0 / 50.0)

        # With 50% saturation: n_eff_adj = 25 <= 30 -> underdetermined -> freeze!
        r_freeze = analyze_scaling(points, dof_ledger=ledger, saturated_fraction=0.5)
        assert r_freeze.freeze_undetermined_constants is True
        assert r_freeze.dof_vs_neff_ratio == pytest.approx(30.0 / 25.0)

        # Exact boundary: saturated_fraction = 0.4 -> n_eff_adj = 30.0 == dof -> underdetermined!
        r_boundary = analyze_scaling(points, dof_ledger=ledger, saturated_fraction=0.4)
        assert r_boundary.freeze_undetermined_constants is True
        assert r_boundary.dof_vs_neff_ratio == pytest.approx(1.0)

        # Full saturation: saturated_fraction = 1.0 -> n_eff_adj = 0.0 -> freeze, no ZeroDivision
        r_full_sat = analyze_scaling(points, dof_ledger=ledger, saturated_fraction=1.0)
        assert r_full_sat.freeze_undetermined_constants is True
        assert math.isinf(r_full_sat.dof_vs_neff_ratio)

    def test_canonical_json_roundtrip(self) -> None:
        points = [
            ScalingPoint("a", 1000, 100, 100.0, -0.0, -0.0, loo_metric=-0.0, dof_count=0),
            ScalingPoint("b", 2000, 100, 100.0, 0.1, 0.1, dof_count=0),
        ]
        report = analyze_scaling(points)
        text = report.canonical_json()
        assert "-0x0.0p+0" not in text
        loaded = canonical_loads(text)
        assert loaded["bottleneck"] == "capacity"
        assert len(report.digest()) == 64


class TestPowerLawExtrapolation:
    def test_exact_power_law_recovery(self) -> None:
        sizes = [10.0, 100.0, 1000.0, 10000.0]
        c_true = 3.2
        alpha_true = 0.45
        losses = [c_true * (x ** (-alpha_true)) for x in sizes]
        fit = power_law_extrapolation(sizes, losses)
        assert isinstance(fit, PowerLawFit)
        assert fit.alpha == pytest.approx(alpha_true, rel=1e-12)
        assert fit.scale_c == pytest.approx(c_true, rel=1e-12)
        assert fit.r2 == pytest.approx(1.0, abs=1e-12)
        assert fit.reliable is True
        assert fit.warning is None
        assert fit.n_points == 4
        assert fit.predict(1e5) == pytest.approx(c_true * (1e5 ** (-alpha_true)), rel=1e-12)
        assert canonical_loads(fit.canonical_json())["n_points"] == 4

    def test_noisy_non_power_law_warns_when_r2_below_0_7(self) -> None:
        sizes = [10, 100, 1000, 10000]
        losses = [1.0, 0.15, 0.95, 0.25]
        fit = power_law_extrapolation(sizes, losses)
        assert fit.r2 < 0.7
        assert fit.reliable is False
        assert fit.warning is not None
        assert "0.7" in fit.warning

    def test_constant_losses_clean_zero_alpha(self) -> None:
        fit = power_law_extrapolation([10, 100, 1000], [0.5, 0.5, 0.5])
        assert fit.alpha == 0.0
        assert fit.scale_c == pytest.approx(0.5)
        assert fit.r2 == pytest.approx(1.0)
        assert fit.reliable is True


class TestScalingValidation:
    @pytest.mark.parametrize(
        "bad",
        [True, False, np.bool_(True), float("nan"), float("inf"), 1 + 2j, 10**400, 0, -5, "10"],
    )
    def test_scaling_point_rejects_bad_counts(self, bad: object) -> None:
        with pytest.raises(CapacityError):
            ScalingPoint("x", bad, 10, 10.0, 0.5, 0.5)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            ScalingPoint("x", 10, bad, 10.0, 0.5, 0.5)  # type: ignore[arg-type]

    def test_analyze_scaling_validation(self) -> None:
        pt = ScalingPoint("a", 100, 10, 10.0, 0.5, 0.5)
        with pytest.raises(CapacityError):
            analyze_scaling([])
        with pytest.raises(CapacityError):
            analyze_scaling("not-points")  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            analyze_scaling([pt], higher_is_better=1)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            analyze_scaling([pt], saturated_fraction=-0.1)
        with pytest.raises(CapacityError):
            analyze_scaling([pt], saturated_fraction=1.1)
        with pytest.raises(CapacityError):
            analyze_scaling([pt], saturated_fraction=True)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            analyze_scaling([pt], dof_ledger="not-a-ledger")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("sizes", "losses"),
        [
            ([], []),
            ([10, 100], [1.0, 0.5]),  # len < 3
            ([10, 10, 10], [1.0, 0.5, 0.25]),  # identical sizes
            ([10, 100, 1000], [1.0, 0.5]),  # mismatched lengths
            ([0, 10, 100], [1.0, 0.5, 0.25]),  # non-positive size
            ([10, 100, 1000], [1.0, 0.0, 0.25]),  # non-positive loss
            ([True, 10, 100], [1.0, 0.5, 0.25]),  # bool
            ([10, float("nan"), 100], [1.0, 0.5, 0.25]),
            ([10, float("inf"), 100], [1.0, 0.5, 0.25]),
            ([10, 1 + 0j, 100], [1.0, 0.5, 0.25]),
            ([10, 10**400, 100], [1.0, 0.5, 0.25]),
            (np.array(10.0), np.array([1.0, 0.5, 0.25])),  # 0-d array
            (np.array([[10, 100, 1000]]), np.array([1.0, 0.5, 0.25])),  # 2-d array
        ],
    )
    def test_power_law_rejects_invalid_inputs(self, sizes: object, losses: object) -> None:
        with pytest.raises(CapacityError):
            power_law_extrapolation(sizes, losses)  # type: ignore[arg-type]

    def test_power_law_predict_rejects_bad_size(self) -> None:
        fit = power_law_extrapolation(
            np.array([10.0, 100.0, 1000.0]),
            np.array([1.0, 0.5, 0.25]),
        )
        for bad in (0.0, -1.0, True, float("nan"), float("inf"), 10**400, 1 + 2j):
            with pytest.raises(CapacityError):
                fit.predict(bad)  # type: ignore[arg-type]

    def test_fractional_dof_and_report_overflow_guard(self) -> None:
        ledger = DoFLedger()
        ledger.fitted("ridge_head", 12.5)
        pts = [
            ScalingPoint("p1", 100, 50, 20.0, 0.8, 0.7, dof_count=4.5),
            ScalingPoint("p2", 200, 50, 20.0, 0.9, 0.8, dof_count=4.5),
        ]
        rep = analyze_scaling(pts, dof_ledger=ledger, saturated_fraction=0.5)
        # n_eff_adj = 10.0 < 12.5 -> underdetermined
        assert rep.freeze_undetermined_constants is True
        assert rep.dof_vs_neff_ratio == pytest.approx(1.25)

        with pytest.raises(CapacityError):
            ScalingReport(
                points=tuple(pts),
                width_elasticity=0.1,
                data_elasticity=None,
                widening_helps=True,
                more_data_helps=None,
                bottleneck="capacity",
                freeze_undetermined_constants=False,
                dof_vs_neff_ratio=10**400,  # type: ignore[arg-type]
            )

    def test_within_group_slope_rescaling_reproducers(self) -> None:
        # Reproducer 1: constant 1e308 / 1e308 must yield exact 0.0 without fsum overflow
        r_const = analyze_scaling(
            [
                ScalingPoint("a", 1, 10, 10.0, 1e308, 1e308),
                ScalingPoint("b", 2, 10, 10.0, 1e308, 1e308),
            ],
            higher_is_better=True,
        )
        assert r_const.width_elasticity == 0.0
        assert r_const.widening_helps is False
        assert canonical_loads(r_const.canonical_json())["width_elasticity"] == 0.0

        # Reproducer 2: 0 / 1.5e308 across doubling must yield exact 1.5e308
        r_jump = analyze_scaling(
            [
                ScalingPoint("a", 1, 10, 10.0, 0.0, 0.0),
                ScalingPoint("b", 2, 10, 10.0, 1.5e308, 1.5e308),
            ],
            higher_is_better=True,
        )
        assert r_jump.width_elasticity == pytest.approx(1.5e308, rel=1e-12)
        assert r_jump.widening_helps is True

        # Reproducer 3: param_count 1 vs (1 << 1000) with val_metric 0 vs 1e308 -> 1e305
        r_wide_x = analyze_scaling(
            [
                ScalingPoint("a", 1, 10, 10.0, 0.0, 0.0),
                ScalingPoint("b", 1 << 1000, 10, 10.0, 1e308, 1e308),
            ],
            higher_is_better=True,
        )
        assert r_wide_x.width_elasticity == pytest.approx(1e305, rel=1e-12)
        assert r_wide_x.widening_helps is True

        # True slope overflow (> F64_MAX) still raises CapacityError
        with pytest.raises(CapacityError):
            analyze_scaling(
                [
                    ScalingPoint("a", 1, 10, 10.0, -1.5e308, -1.5e308),
                    ScalingPoint("b", 2, 10, 10.0, 1.5e308, 1.5e308),
                ],
                higher_is_better=True,
            )

    def test_dof_ledger_exact_rational_summation_no_premature_float_overflow(self) -> None:
        ledger = DoFLedger()
        ledger.author_choice("seed", 42, "fixed seed")
        ledger.fitted("a", 1e308)
        ledger.fitted("b", 1e308)
        ledger.fitted("c", 0.5)

        # True ratio > F64_MAX -> +inf, freeze=True, no OverflowError from ledger.dof
        rep_inf = analyze_scaling(
            [
                ScalingPoint("p1", 100, 50, 1.0, 0.8, 0.7),
                ScalingPoint("p2", 200, 50, 1.0, 0.9, 0.8),
            ],
            dof_ledger=ledger,
        )
        assert rep_inf.freeze_undetermined_constants is True
        assert math.isinf(rep_inf.dof_vs_neff_ratio)
        assert math.isinf(canonical_loads(rep_inf.canonical_json())["dof_vs_neff_ratio"])

        # Exact rational division keeps finite ratio (2e308 + 1.5) / 100.0 == 2e306
        rep_mid = analyze_scaling(
            [
                ScalingPoint("p1", 100, 50, 100.0, 0.8, 0.7),
                ScalingPoint("p2", 200, 50, 100.0, 0.9, 0.8),
            ],
            dof_ledger=ledger,
        )
        assert rep_mid.freeze_undetermined_constants is True
        assert rep_mid.dof_vs_neff_ratio == pytest.approx(2e306, rel=1e-12)

        # Exact rational division keeps finite ratio (2e308 + 1.5) / 1e308 == 2.0
        rep_fin = analyze_scaling(
            [
                ScalingPoint("p1", 100, 50, 1e308, 0.8, 0.7),
                ScalingPoint("p2", 200, 50, 1e308, 0.9, 0.8),
            ],
            dof_ledger=ledger,
        )
        assert rep_fin.freeze_undetermined_constants is True
        assert rep_fin.dof_vs_neff_ratio == pytest.approx(2.0, rel=1e-12)

    def test_rejects_duplicate_scaling_point_labels(self) -> None:
        p1 = ScalingPoint("dup", 100, 50, 50.0, 0.8, 0.7)
        p2 = ScalingPoint(" dup ", 200, 50, 50.0, 0.9, 0.8)
        with pytest.raises(CapacityError):
            analyze_scaling([p1, p2])
        with pytest.raises(CapacityError):
            ScalingReport(
                points=(p1, p2),
                width_elasticity=0.1,
                data_elasticity=None,
                widening_helps=True,
                more_data_helps=None,
                bottleneck="capacity",
                freeze_undetermined_constants=False,
                dof_vs_neff_ratio=0.0,
            )

    def test_rejects_lone_utf16_surrogates(self) -> None:
        surrogate = "bad\ud800str"
        with pytest.raises(CapacityError):
            ScalingPoint(surrogate, 100, 50, 50.0, 0.8, 0.7)
        with pytest.raises(CapacityError):
            PowerLawFit(
                scale_c=1.0,
                alpha=0.5,
                r2=0.5,
                n_points=3,
                reliable=False,
                warning=surrogate,
            )
