"""Tests for automated failure analysis, preflight anti-cheating screen, and serializable
failure-slice discovery (src/arah/fb/failure_analysis.py)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps
from arah.errors import FeedbackError
from arah.fb.failure_analysis import (
    CheatingScreenReport,
    FailureAnalysisReport,
    FailureDetector,
    FailureMode,
    FailureSlice,
    analyze_failures,
    preflight_cheating_screen,
)


def test_failure_analysis_module_is_pure_numpy_and_off_posix_safe() -> None:
    src_path = Path(__file__).resolve().parents[2] / "src" / "arah" / "fb" / "failure_analysis.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module)
    assert "torch" not in imported
    assert "fcntl" not in imported
    assert "arah.store" not in imported


def test_preflight_cheating_screen_all_flags_and_clean_pass() -> None:
    rng = np.random.default_rng(10)
    n = 60
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] > 0).astype(np.int64)
    p_good = y.copy()
    p_good[:3] = 1 - p_good[:3]

    clean = preflight_cheating_screen(
        p_good, y, features=x, sample_ids=[f"id_{i}" for i in range(n)]
    )
    assert isinstance(clean, CheatingScreenReport)
    assert clean.passed is True
    assert clean.flags == ()
    assert clean.has_non_finite_outputs is False
    assert clean.has_constant_predictions is False
    assert clean.leaked_feature_indices == ()
    assert clean.duplicate_id_count == 0
    assert canonical_dumps(clean.to_json())

    # 1. Non-finite predictions (NaN / Inf)
    p_nan = p_good.astype(np.float64)
    p_nan[5] = float("nan")
    rep_nan = preflight_cheating_screen(p_nan, y)
    assert rep_nan.passed is False
    assert rep_nan.has_non_finite_outputs is True
    assert "non_finite_predictions" in rep_nan.flags

    # 2. Constant 1-D predictions AND collapsed 2-D classification logits
    rep_const = preflight_cheating_screen(np.ones(n), y)
    assert rep_const.passed is False
    assert rep_const.has_constant_predictions is True
    assert "constant_predictions" in rep_const.flags

    logits_collapsed = np.column_stack([np.full(n, 2.0), rng.uniform(-1.0, 0.5, size=n)])
    rep_collapse = preflight_cheating_screen(logits_collapsed, y)
    assert rep_collapse.has_constant_predictions is True
    assert "constant_predictions" in rep_collapse.flags

    # 3. Single-feature target leakage (|corr| > 0.999)
    y_reg = rng.normal(size=(n,))
    x_leak = np.column_stack([rng.normal(size=(n, 2)), 3.0 * y_reg - 1.5])
    rep_leak = preflight_cheating_screen(y_reg + 0.1 * rng.normal(size=n), y_reg, features=x_leak)
    assert rep_leak.passed is False
    assert "feature_target_leakage" in rep_leak.flags
    assert rep_leak.leaked_feature_indices == (2,)
    assert rep_leak.max_feature_target_abs_corr is not None
    assert rep_leak.max_feature_target_abs_corr > 0.999

    # 4. Duplicate / memorized sample IDs
    dup_ids = [f"s_{i % 40}" for i in range(n)]
    rep_dup = preflight_cheating_screen(p_good, y, sample_ids=dup_ids)
    assert rep_dup.passed is False
    assert "duplicate_sample_ids" in rep_dup.flags
    assert rep_dup.duplicate_id_count == 20
    assert rep_dup.duplicate_id_fraction == pytest.approx(20.0 / 60.0)

    # Works seamlessly on PyTorch tensors without importing torch inside failure_analysis.py
    rep_pt = preflight_cheating_screen(torch.from_numpy(p_good), torch.from_numpy(y))
    assert rep_pt.passed is True


def test_analyze_failures_all_six_failure_modes_and_prescribed_levers() -> None:
    rng = np.random.default_rng(2026)
    n = 200
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] > 0.0).astype(np.int64)

    # 1. CLEAN
    rep_clean = analyze_failures(y, y, features=x, confidences=np.full(n, 0.99))
    assert isinstance(rep_clean, FailureAnalysisReport)
    assert rep_clean.primary_mode == FailureMode.CLEAN
    assert rep_clean.detected_modes == (FailureMode.CLEAN,)
    assert rep_clean.prescribed_levers == ()
    assert canonical_dumps(rep_clean.to_json())

    # 2. SOLVER_OR_HARNESS_FAULT (harness_errors + NaN)
    rep_harness = analyze_failures(
        y, y, features=x, harness_errors=("OOM on batch 4", "nan_grad_detected")
    )
    assert rep_harness.primary_mode == FailureMode.SOLVER_OR_HARNESS_FAULT
    assert any("OOM on batch 4" in ev for ev in rep_harness.evidence)

    # 3. DATA_OR_LABEL_FAULT (feature leakage / duplicate IDs)
    y_reg = rng.normal(size=(n,))
    x_leak = np.column_stack([x[:, :2], y_reg * 2.0 + 0.001])
    rep_data = analyze_failures(y_reg + 0.05 * rng.normal(size=n), y_reg, features=x_leak)
    assert rep_data.primary_mode == FailureMode.DATA_OR_LABEL_FAULT
    assert "audit_data_and_label_integrity" in rep_data.prescribed_levers

    # 4. CALIBRATION_FAULT (88% accuracy uniformly, but 0.995 confidence everywhere -> ECE ~ 0.115)
    preds_cal = y.copy()
    err_idx = np.arange(0, n, 8)  # 25/200 = 12.5% uniform errors
    preds_cal[err_idx] = 1 - preds_cal[err_idx]
    confs_over = np.full(n, 0.995)
    rep_cal = analyze_failures(preds_cal, y, confidences=confs_over)
    assert rep_cal.primary_mode == FailureMode.CALIBRATION_FAULT
    assert rep_cal.ece is not None
    assert rep_cal.ece >= 0.10
    assert "fit_temperature_oof" in rep_cal.prescribed_levers

    # 5. NOISE_FLOOR_FAULT (uninformative noise: independent features, ~50% uniform error)
    x_noise = rng.normal(size=(n, 3))
    y_noise = rng.integers(0, 2, size=(n,))
    p_noise = rng.integers(0, 2, size=(n,))
    rep_noise = analyze_failures(p_noise, y_noise, features=x_noise, min_slice_size=15)
    assert rep_noise.primary_mode == FailureMode.NOISE_FLOOR_FAULT
    assert "denoise_or_increase_snr" in rep_noise.prescribed_levers

    # 6. MODEL_FAULT with concentrated failure slice on x[:, 0] high tail
    preds_slice = y.copy()
    high_tail = x[:, 0] > np.quantile(x[:, 0], 0.75)
    preds_slice[high_tail] = 1 - preds_slice[high_tail]
    rep_model = analyze_failures(
        preds_slice,
        y,
        features=x,
        feature_names=["snr_proxy", "density", "angle"],
        min_slice_size=10,
        top_k_slices=5,
    )
    assert rep_model.primary_mode == FailureMode.MODEL_FAULT
    assert len(rep_model.slices) >= 1
    top_slice = rep_model.slices[0]
    assert isinstance(top_slice, FailureSlice)
    assert top_slice.detector.field_name == "snr_proxy"
    assert top_slice.slice_error_rate > 0.85
    assert top_slice.error_lift > 3.0
    assert 0.2 <= top_slice.coverage <= 0.3
    assert "add_gated_specialist" in rep_model.prescribed_levers


def test_failure_slice_discovery_all_detector_kinds_roundtrip_and_regression() -> None:
    rng = np.random.default_rng(999)
    n = 160
    x = rng.normal(size=(n, 2))
    groups = ["hospital_a" if i < 120 else "hospital_b" for i in range(n)]

    # Regression with concentrated residual error on hospital_b AND high x[:, 1]
    y_true = 2.0 * x[:, 0] - x[:, 1]
    y_pred = y_true.copy() + 0.05 * rng.normal(size=n)
    # Inject large model error specifically on hospital_b
    y_pred[120:] += 3.0

    rep = analyze_failures(
        y_pred,
        y_true,
        features=x,
        feature_names=["age", "dose"],
        group_labels=groups,
        min_slice_size=10,
        top_k_slices=5,
    )
    assert rep.task_type == "regression"
    assert rep.primary_mode == FailureMode.MODEL_FAULT
    assert rep.overall_mse is not None
    assert rep.overall_mse > 1.0
    assert "solve_residual_block" in rep.prescribed_levers

    # Group detector must be discovered with ~4x lift and exact coverage 40/160 = 0.25
    grp_slices = [s for s in rep.slices if s.detector.kind == "group_label"]
    assert len(grp_slices) >= 1
    g_slice = grp_slices[0]
    assert g_slice.detector.category_value == "hospital_b"
    assert g_slice.coverage == pytest.approx(0.25)
    assert g_slice.error_lift > 3.5

    # Serializable FailureDetector JSON round-trip & deterministic evaluation on new data
    for sl in rep.slices:
        det = sl.detector
        js = det.to_json()
        rebuilt = FailureDetector.from_json(js)
        assert rebuilt == det
        assert canonical_dumps(js) == canonical_dumps(rebuilt.to_json())
        mask = rebuilt.evaluate(features=x, group_labels=groups)
        assert int(np.sum(mask)) == sl.slice_size

    # Determinism: identical digest across repeated calls
    rep2 = analyze_failures(
        y_pred,
        y_true,
        features=x,
        feature_names=["age", "dose"],
        group_labels=groups,
        min_slice_size=10,
        top_k_slices=5,
    )
    assert rep.report_digest == rep2.report_digest
    assert canonical_dumps(rep.to_json()) == canonical_dumps(rep2.to_json())

    # Classification target_class + confidence_bucket detectors from 2-D logits
    y_cls = np.array([0] * 60 + [1] * 60 + [2] * 40, dtype=np.int64)
    logits = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if y_cls[i] == 2:
            # Class 2 systematically misclassified with very high confidence (>0.95)!
            logits[i] = [4.0, 0.0, 0.0]
        else:
            # Classes 0 & 1 classified accurately with moderate confidence (~0.69 in [0.5, 0.75))
            logits[i, y_cls[i]] = 1.5
    rep_cls = analyze_failures(logits, y_cls, min_slice_size=10, top_k_slices=6)
    kinds = {s.detector.kind for s in rep_cls.slices}
    assert "target_class" in kinds
    assert "confidence_bucket" in kinds
    cls2_det = next(s.detector for s in rep_cls.slices if s.detector.kind == "target_class")
    assert cls2_det.category_value == 2
    assert int(np.sum(cls2_det.evaluate(targets=y_cls))) == 40
    conf_det = next(s.detector for s in rep_cls.slices if s.detector.kind == "confidence_bucket")
    assert int(np.sum(conf_det.evaluate(confidences=np.full(n, 0.95)))) > 0

    # Strict validation errors
    with pytest.raises(FeedbackError):
        analyze_failures(y_pred, y_true, top_k_slices=0)
    with pytest.raises(FeedbackError):
        analyze_failures(y_pred, y_true, min_slice_size=0)
    with pytest.raises(FeedbackError):
        analyze_failures(y_pred, y_true, features=x, feature_names=["only_one"])
    with pytest.raises(FeedbackError):
        analyze_failures(y_pred, y_true, group_labels=["short"])
    with pytest.raises(FeedbackError):
        FailureDetector.from_json({"bad": 1})
