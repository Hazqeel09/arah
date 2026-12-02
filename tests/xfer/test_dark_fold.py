"""Tests for arah.xfer.dark_fold: readout diagnosis, linear probe transfer, and permanent
self-gated rank-1 weight folding (XFER.5)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.edit.algebra import Rank1UpdateOp, apply_edit_op
from arah.errors import XferError
from arah.xfer.dark_fold import (
    FoldedAmplificationResult,
    ReadoutDiagnosis,
    ReadoutVerdict,
    TransferredProbeResult,
    _safe_scalar_mul,
    compute_auroc,
    diagnose_readout_vs_reasoning,
    fold_self_gated_amplification,
    transfer_linear_probe,
)
from arah.xfer.procrustes import apply_procrustes_map, fit_procrustes_map


def _brute_force_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _rand_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q


# --------------------------------------------------------------------------- 1. AUROC tests


def test_compute_auroc_exact_tie_handling_matches_pairwise_definition() -> None:
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5

    # Exact mixed tie groups
    scores = [1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    expected = _brute_force_auroc(scores, labels)
    assert compute_auroc(scores, labels) == pytest.approx(expected, abs=1e-15)

    # Random tie-heavy vectors compared to exact pairwise formula
    rng = np.random.default_rng(501)
    for _ in range(15):
        s_vec = rng.integers(-3, 4, size=24).astype(np.float64)
        y_vec = rng.integers(0, 2, size=24)
        if np.all(y_vec == 0) or np.all(y_vec == 1):
            y_vec[0] = 0
            y_vec[1] = 1
        got = compute_auroc(s_vec, y_vec)
        ref = _brute_force_auroc(s_vec.tolist(), y_vec.tolist())
        assert got == pytest.approx(ref, abs=1e-15)

    # Torch tensor inputs and bool binary labels work cleanly
    assert compute_auroc(torch.tensor([0.1, 0.9, 0.2, 0.8]), torch.tensor([0, 1, 0, 1])) == 1.0
    assert compute_auroc([0.1, 0.9, 0.2, 0.8], [False, True, False, True]) == 1.0


def test_compute_auroc_n2_and_signed_zero_ties() -> None:
    # Minimal N=2 cases (1 positive, 1 negative)
    assert compute_auroc([0.0, 1.0], [0, 1]) == 1.0
    assert compute_auroc([1.0, 0.0], [0, 1]) == 0.0
    assert compute_auroc([0.5, 0.5], [0, 1]) == 0.5

    # Signed zero (-0.0 vs +0.0) must be treated as exact ties
    assert compute_auroc([-0.0, 0.0], [0, 1]) == 0.5
    assert compute_auroc([0.0, -0.0], [0, 1]) == 0.5
    assert compute_auroc([-0.0, 0.0, -0.0, 0.0], [0, 1, 1, 0]) == 0.5
    mixed_scores = [-1.0, -0.0, 0.0, 1.0]
    mixed_labels = [0, 1, 0, 1]
    assert compute_auroc(mixed_scores, mixed_labels) == pytest.approx(
        _brute_force_auroc(mixed_scores, mixed_labels),
        abs=1e-15,
    )


@pytest.mark.parametrize("scale", [1e-308, 1e-200, 1e200, 1e308])
def test_compute_auroc_rank_invariant_at_extreme_scales(scale: float) -> None:
    base = np.array([-0.5, -0.2, 0.0, 0.0, 0.2, 0.5], dtype=np.float64)
    labels = np.array([0, 0, 1, 0, 1, 1], dtype=np.int64)
    ref = compute_auroc(base, labels)
    assert compute_auroc(base * scale, labels) == pytest.approx(ref, abs=1e-15)


def test_compute_auroc_validation_errors() -> None:
    # Single-class labels
    with pytest.raises(XferError) as e_all0:
        compute_auroc([0.1, 0.2, 0.3], [0, 0, 0])
    assert e_all0.value.code == "xfer.dark_invalid_labels"

    with pytest.raises(XferError) as e_all1:
        compute_auroc([0.1, 0.2, 0.3], [1, 1, 1])
    assert e_all1.value.code == "xfer.dark_invalid_labels"

    # Non-binary labels
    for bad_labels in ([0, 1, 2], [0, -1], [0.0, 0.5, 1.0], [0.0, math.nan], "01"):
        with pytest.raises(XferError) as exc:
            compute_auroc([0.1, 0.2, 0.3][: len(bad_labels)], bad_labels)
        assert exc.value.code == "xfer.dark_invalid_labels"

    # Bool rejected for numeric scores
    for bad_scores in (
        [True, False, True, False],
        np.array([True, False, True, False]),
        torch.tensor([True, False, True, False]),
    ):
        with pytest.raises(XferError) as exc_b:
            compute_auroc(bad_scores, [1, 0, 1, 0])
        assert exc_b.value.code == "xfer.invalid"

    # NaN / Inf in scores
    with pytest.raises(XferError) as e_nan:
        compute_auroc([0.1, math.nan, 0.9], [0, 1, 1])
    assert e_nan.value.code == "xfer.nonfinite"

    with pytest.raises(XferError) as e_inf:
        compute_auroc([0.1, math.inf, 0.9], [0, 1, 1])
    assert e_inf.value.code == "xfer.nonfinite"

    # Length mismatch & non-1D
    with pytest.raises(XferError) as e_len:
        compute_auroc([0.1, 0.2], [0, 1, 0])
    assert e_len.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError):
        compute_auroc([[0.1, 0.2]], [0, 1])


# --------------------------------------------------------------------------- 2. Diagnosis tests


def test_diagnose_readout_vs_reasoning_all_four_verdicts() -> None:
    labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    strong = [0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]  # AUROC = 1.0
    weak = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]  # AUROC = 0.5

    # 1. already_solved
    d_solved = diagnose_readout_vs_reasoning(strong, strong, labels)
    assert isinstance(d_solved, ReadoutDiagnosis)
    assert d_solved.verdict is ReadoutVerdict.ALREADY_SOLVED
    assert d_solved.verdict == "already_solved"
    assert d_solved.output_auroc == 1.0
    assert d_solved.inference_only_recovers is False
    assert len(d_solved.digest()) == 64
    assert json.dumps(d_solved.to_json(), allow_nan=False)
    assert canonical_dumps(d_solved.to_json())

    # 2. readout_failure_recoverable (with aligned transferred probe)
    d_rec = diagnose_readout_vs_reasoning(
        weak,
        strong,
        labels,
        transferred_probe_scores=strong,
    )
    assert d_rec.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert d_rec.verdict == "readout_failure_recoverable"
    assert d_rec.output_auroc == 0.5
    assert d_rec.native_probe_auroc == 1.0
    assert d_rec.transferred_probe_auroc == 1.0
    assert d_rec.native_probe_lift == 0.5
    assert d_rec.transferred_probe_lift == 0.5
    assert d_rec.cross_model_transfer_aligned is True
    assert "fold" in d_rec.recommended_action

    # 2b. readout_failure_recoverable (without donor / transferred probe)
    d_rec_single = diagnose_readout_vs_reasoning(weak, strong, labels)
    assert d_rec_single.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert d_rec_single.transferred_probe_auroc is None
    assert d_rec_single.cross_model_transfer_aligned is None

    # 3. native_only_representation (native probe works, transferred fails)
    d_native = diagnose_readout_vs_reasoning(
        weak,
        strong,
        labels,
        transferred_probe_scores=weak,
    )
    assert d_native.verdict is ReadoutVerdict.NATIVE_ONLY_REPRESENTATION
    assert d_native.verdict == "native_only_representation"
    assert d_native.cross_model_transfer_aligned is False
    assert "native" in d_native.recommended_action

    # 4. reasoning_absence (both output and native probe fail)
    d_abs = diagnose_readout_vs_reasoning(
        weak,
        weak,
        labels,
        transferred_probe_scores=weak,
    )
    assert d_abs.verdict is ReadoutVerdict.REASONING_ABSENCE
    assert d_abs.verdict == "reasoning_absence"
    assert "structural" in d_abs.recommended_action

    # 4b. Insufficient probe lift over output (< min_probe_lift) -> reasoning_absence
    # out AUROC = 0.80, native AUROC = 0.80 (lift = 0.0 < 0.05)
    out_80 = [0.0, 0.1, 0.2, 0.3, 0.9, 0.4, 0.5, 0.6, 0.7, 0.8]  # 20/25 = 0.80
    d_nolift = diagnose_readout_vs_reasoning(out_80, out_80, labels)
    assert d_nolift.output_auroc == pytest.approx(0.80)
    assert d_nolift.native_probe_auroc == pytest.approx(0.80)
    assert d_nolift.verdict is ReadoutVerdict.REASONING_ABSENCE


def test_diagnose_regression_small_lift_transferred_only_and_already_solved() -> None:
    # 1. output_auroc=0.72, native_probe_auroc=0.74 (both >= probe_threshold=0.70,
    #    but lift=0.02 < min_probe_lift=0.05) -> REASONING_ABSENCE
    labels_15 = [0] * 10 + [1] * 5  # 50 pairs
    neg_scores = [float(i) for i in range(10)]
    out_72 = [*neg_scores, 10.5, 10.6, 10.7, 4.5, 0.5]  # 10+10+10+5+1 = 36/50 = 0.72
    nat_74 = [*neg_scores, 10.5, 10.6, 10.7, 5.5, 0.5]  # 10+10+10+6+1 = 37/50 = 0.74
    d_small_lift = diagnose_readout_vs_reasoning(out_72, nat_74, labels_15)
    assert d_small_lift.output_auroc == pytest.approx(0.72, abs=1e-15)
    assert d_small_lift.native_probe_auroc == pytest.approx(0.74, abs=1e-15)
    assert d_small_lift.native_probe_lift == pytest.approx(0.02, abs=1e-15)
    assert d_small_lift.verdict is ReadoutVerdict.REASONING_ABSENCE

    # 2. Transferred probe recovers even when native probe fails (out=0.5, nat=0.5, xfer=1.0)
    labels_8 = [0, 0, 0, 0, 1, 1, 1, 1]
    weak = [0.5] * 8
    strong = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    d_xfer_only = diagnose_readout_vs_reasoning(
        weak,
        weak,
        labels_8,
        transferred_probe_scores=strong,
    )
    assert d_xfer_only.output_auroc == 0.5
    assert d_xfer_only.native_probe_auroc == 0.5
    assert d_xfer_only.transferred_probe_auroc == 1.0
    assert d_xfer_only.cross_model_transfer_aligned is True
    assert d_xfer_only.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert "transferred" in d_xfer_only.recommended_action
    assert "fold" in d_xfer_only.recommended_action

    # Same case with inference-only recovery recommends trying inference/prompt first
    d_xfer_inf = diagnose_readout_vs_reasoning(
        weak,
        weak,
        labels_8,
        transferred_probe_scores=strong,
        inference_only_scores=strong,
    )
    assert d_xfer_inf.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert d_xfer_inf.inference_only_recovers is True
    assert "inference" in d_xfer_inf.recommended_action
    assert "transferred" in d_xfer_inf.recommended_action

    # 3. ALREADY_SOLVED with strong transferred probe marks cross_model_transfer_aligned=True
    #    without requiring min_probe_lift when output AUROC is already near 1.0
    d_solved_aligned = diagnose_readout_vs_reasoning(
        strong,
        strong,
        labels_8,
        transferred_probe_scores=strong,
    )
    assert d_solved_aligned.verdict is ReadoutVerdict.ALREADY_SOLVED
    assert d_solved_aligned.output_auroc == 1.0
    assert d_solved_aligned.transferred_probe_auroc == 1.0
    assert d_solved_aligned.transferred_probe_lift == 0.0
    assert d_solved_aligned.cross_model_transfer_aligned is True

    # ALREADY_SOLVED with weak transferred probe marks cross_model_transfer_aligned=False
    d_solved_unaligned = diagnose_readout_vs_reasoning(
        strong,
        strong,
        labels_8,
        transferred_probe_scores=weak,
    )
    assert d_solved_unaligned.verdict is ReadoutVerdict.ALREADY_SOLVED
    assert d_solved_unaligned.cross_model_transfer_aligned is False


def test_diagnose_inference_only_recovery_flag_and_validation() -> None:
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    weak = [0.5] * 8
    strong = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]

    diag = diagnose_readout_vs_reasoning(
        weak,
        strong,
        labels,
        transferred_probe_scores=strong,
        inference_only_scores=strong,
    )
    assert diag.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert diag.inference_only_auroc == 1.0
    assert diag.inference_only_lift == 0.5
    assert diag.inference_only_recovers is True
    assert "inference" in diag.recommended_action or "prompt" in diag.recommended_action
    assert json.dumps(diag.to_json(), allow_nan=False)

    # Weak inference-only intervention does not set inference_only_recovers
    diag_no_inf = diagnose_readout_vs_reasoning(
        weak,
        strong,
        labels,
        inference_only_scores=weak,
    )
    assert diag_no_inf.inference_only_recovers is False

    # Threshold validation (bool / out-of-range / NaN)
    with pytest.raises(XferError):
        diagnose_readout_vs_reasoning(weak, strong, labels, solved_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        diagnose_readout_vs_reasoning(weak, strong, labels, probe_threshold=1.5)
    with pytest.raises(XferError):
        diagnose_readout_vs_reasoning(weak, strong, labels, min_probe_lift=-0.1)
    with pytest.raises(XferError) as e_xfer_len:
        diagnose_readout_vs_reasoning(weak, strong, labels, transferred_probe_scores=[0.1, 0.2])
    assert e_xfer_len.value.code == "xfer.shape_mismatch"
    with pytest.raises(XferError) as e_inf_bool:
        diagnose_readout_vs_reasoning(
            weak,
            strong,
            labels,
            inference_only_scores=[True, False] * 4,
        )
    assert e_inf_bool.value.code == "xfer.invalid"


# --------------------------------------------------------------------------- 3. Probe transfer


def test_transfer_linear_probe_matches_apply_procrustes_map_exactly() -> None:
    rng = np.random.default_rng(502)
    n, d_src, d_tgt = 40, 8, 12
    x_src = rng.normal(size=(n, d_src)) + 2.5
    r_orth = _rand_orth(rng, d_tgt)[:, :d_src].T  # (d_src, d_tgt) with R R^T = I
    scale = 2.3
    mu_shift = rng.normal(scale=1.5, size=(d_tgt,))
    y_tgt = (x_src - x_src.mean(axis=0)) @ (scale * r_orth) + mu_shift

    pmap = fit_procrustes_map(x_src, y_tgt)

    # Difference vector transport must match apply_procrustes_map(h+) - apply_procrustes_map(h-)
    h_pos = rng.normal(size=(d_src,)) + 1.0
    h_neg = rng.normal(size=(d_src,)) - 1.0
    w_a = h_pos - h_neg

    res = transfer_linear_probe(w_a, pmap)
    assert isinstance(res, TransferredProbeResult)
    expected_raw = apply_procrustes_map(h_pos, pmap) - apply_procrustes_map(h_neg, pmap)
    assert np.allclose(res.raw_direction, expected_raw, atol=1e-12, rtol=1e-12)
    assert np.linalg.norm(res.unit_direction_u) == pytest.approx(1.0, abs=1e-14)
    assert res.norm_preservation_ratio == pytest.approx(scale, rel=1e-10)
    assert res.source_dim == d_src
    assert res.target_dim == d_tgt
    assert res.map_digest == pmap.map_digest
    assert len(res.digest()) == 64

    # Cross-model linear probe AUROC preservation
    y_cls = np.array([0] * (n // 2) + [1] * (n // 2))
    donor_dir = rng.normal(size=(d_src,))
    donor_dir /= np.linalg.norm(donor_dir)
    x_sep = rng.normal(scale=0.1, size=(n, d_src)) + (2.0 * y_cls[:, None] - 1.0) * donor_dir
    y_sep = (x_sep - x_sep.mean(axis=0)) @ (scale * r_orth) + mu_shift
    pmap_sep = fit_procrustes_map(x_sep, y_sep)
    xfer = transfer_linear_probe(donor_dir, pmap_sep)
    assert compute_auroc(x_sep @ donor_dir, y_cls) == 1.0
    assert compute_auroc(y_sep @ xfer.unit_direction_u, y_cls) == 1.0

    # Read-only frozen arrays and canonical JSON
    with pytest.raises(ValueError, match="read-only"):
        res.unit_direction_u[0] = 0.0
    assert json.dumps(res.to_json(), allow_nan=False)
    assert canonical_dumps(res.to_json())


@pytest.mark.parametrize("vec_scale", [1e-200, 1e200])
def test_transfer_linear_probe_extreme_scales_and_errors(vec_scale: float) -> None:
    rng = np.random.default_rng(503)
    x = rng.normal(size=(20, 6))
    q = _rand_orth(rng, 6)
    pmap = fit_procrustes_map(x, x @ q)

    w_a = rng.normal(size=(6,)) * vec_scale
    res = transfer_linear_probe(w_a, pmap)
    assert np.linalg.norm(res.unit_direction_u) == pytest.approx(1.0, abs=1e-14)
    assert res.norm_preservation_ratio == pytest.approx(1.0, rel=1e-10)
    assert json.dumps(res.to_json(), allow_nan=False)

    # Zero source direction -> xfer.dark_zero_direction
    with pytest.raises(XferError) as e_zero:
        transfer_linear_probe(np.zeros(6), pmap)
    assert e_zero.value.code == "xfer.dark_zero_direction"

    # Zero-mapped direction (degenerate constant target -> matrix_m == 0)
    pmap_zero = fit_procrustes_map(x, np.ones((20, 6)))
    with pytest.raises(XferError) as e_null:
        transfer_linear_probe(np.ones(6), pmap_zero)
    assert e_null.value.code == "xfer.dark_zero_direction"

    # Shape mismatch & invalid types
    with pytest.raises(XferError) as e_shape:
        transfer_linear_probe(np.ones(5), pmap)
    assert e_shape.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError):
        transfer_linear_probe(np.ones(6), "not-a-map")  # type: ignore[arg-type]
    with pytest.raises(XferError):
        transfer_linear_probe([True] * 6, pmap)


def test_transfer_linear_probe_shrinking_dim_and_rank_deficient_orthogonal() -> None:
    rng = np.random.default_rng(511)
    # 1. d_A > d_B (12 -> 6)
    n, d_src, d_tgt = 40, 12, 6
    x_src = rng.normal(size=(n, d_src)) + 1.0
    proj = _rand_orth(rng, d_src)[:, :d_tgt]  # (12, 6)
    y_tgt = (x_src - x_src.mean(axis=0)) @ (1.7 * proj) - 0.4
    pmap = fit_procrustes_map(x_src, y_tgt)

    h_pos = rng.normal(size=(d_src,)) + 0.5
    h_neg = rng.normal(size=(d_src,)) - 0.5
    res = transfer_linear_probe(h_pos - h_neg, pmap)
    expected_raw = apply_procrustes_map(h_pos, pmap) - apply_procrustes_map(h_neg, pmap)
    assert res.source_dim == d_src
    assert res.target_dim == d_tgt
    assert np.allclose(res.raw_direction, expected_raw, atol=1e-12, rtol=1e-12)
    assert np.linalg.norm(res.unit_direction_u) == pytest.approx(1.0, abs=1e-14)
    assert json.dumps(res.to_json(), allow_nan=False)

    # 2. Exact orthogonal vector in the null space of a rank-deficient ProcrustesMap
    #    Columns 3..5 of x_rd are zero with d_tgt=3, so rows 3..5 of matrix_m are identically zero.
    x_rd = np.zeros((24, 6), dtype=np.float64)
    x_rd[:, :3] = rng.normal(size=(24, 3))
    y_rd = x_rd[:, :3] @ _rand_orth(rng, 3)
    pmap_rd = fit_procrustes_map(x_rd, y_rd)
    assert np.all(pmap_rd.matrix_m[3:, :] == 0.0)
    # Non-null direction transfers cleanly
    res_active = transfer_linear_probe([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], pmap_rd)
    assert np.linalg.norm(res_active.unit_direction_u) == pytest.approx(1.0, abs=1e-14)
    # Exact orthogonal direction in null space raises xfer.dark_zero_direction
    with pytest.raises(XferError) as e_orth:
        transfer_linear_probe([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], pmap_rd)
    assert e_orth.value.code == "xfer.dark_zero_direction"


# --------------------------------------------------------------------------- 4. Permanent folding


@pytest.mark.parametrize("gamma", [0.2, 1.5, 0.0, -0.5, -1.0])
@pytest.mark.parametrize("tau", [0.0, 0.75, -1.25])
def test_fold_self_gated_amplification_exact_affine_identity(gamma: float, tau: float) -> None:
    rng = np.random.default_rng(504)
    d_out, d_in, n_batch = 10, 7, 16
    w = rng.normal(scale=0.5, size=(d_out, d_in))
    b = rng.normal(scale=0.3, size=(d_out,))
    # Pass a non-unit direction to verify safe normalization to unit u_hat
    raw_u = rng.normal(size=(d_out,)) * 3.7
    u_unit = raw_u / np.linalg.norm(raw_u)
    x_batch = rng.normal(size=(d_in, n_batch))

    w_copy = w.copy()
    b_copy = b.copy()
    res = fold_self_gated_amplification(
        w,
        raw_u,
        bias=b,
        anchor_mean_tau=tau,
        gamma=gamma,
        param_name="blocks.4.mlp.down_proj.weight",
    )

    assert isinstance(res, FoldedAmplificationResult)
    # Caller inputs never mutated
    assert np.array_equal(w, w_copy)
    assert np.array_equal(b, b_copy)
    assert res.requires_runtime_hooks is False
    assert res.requires_donor_at_inference is False
    assert res.used_null_space_projection is False
    assert res.preserve_drift_fro is None
    assert np.allclose(res.unit_direction_u, u_unit, atol=1e-14)

    # Exact identity: W_new @ x + b_new == h + gamma * (u^T h - tau) * u for EVERY x
    h = w @ x_batch + b[:, None]
    proj = u_unit @ h - tau  # shape (n_batch,)
    h_hook = h + gamma * np.outer(u_unit, proj)
    assert res.new_bias is not None
    h_folded = res.new_weight @ x_batch + res.new_bias[:, None]
    assert np.allclose(h_folded, h_hook, atol=1e-12, rtol=1e-12)

    # Special case gamma == -1.0, tau == 0.0 completely zeroes u^T h'
    if gamma == -1.0 and tau == 0.0:
        assert np.allclose(u_unit @ h_folded, 0.0, atol=1e-12)

    # Rebuildable Rank1UpdateOp reproduces exact weight delta & exact inverse rollback
    assert isinstance(res.rank1_op, Rank1UpdateOp)
    assert res.rank1_op.param_name == "blocks.4.mlp.down_proj.weight"
    rebuilt_op = Rank1UpdateOp.from_json(res.rank1_op.to_json())
    assert rebuilt_op == res.rank1_op
    w_rebuilt = apply_edit_op(torch.from_numpy(w), rebuilt_op).numpy()
    assert np.allclose(w_rebuilt, res.new_weight, atol=1e-13, rtol=1e-13)
    w_rolled_back = apply_edit_op(torch.from_numpy(w_rebuilt), rebuilt_op.inverse()).numpy()
    assert np.allclose(w_rolled_back, w, atol=1e-13, rtol=1e-13)

    # Certified weight gap matches exact dyadic verify_weight_gap
    assert isinstance(res.weight_gap, WeightGapCertificate)
    expected_gap = verify_weight_gap(torch.from_numpy(w), torch.from_numpy(res.new_weight.copy()))
    assert res.weight_gap == expected_gap
    assert json.dumps(res.to_json(), allow_nan=False)
    assert canonical_dumps(res.to_json())
    assert len(res.digest()) == 64


def test_fold_self_gated_amplification_bias_none_cases() -> None:
    rng = np.random.default_rng(505)
    d_out, d_in = 8, 6
    w = rng.normal(size=(d_out, d_in))
    u = rng.normal(size=(d_out,))
    u /= np.linalg.norm(u)
    x = rng.normal(size=(d_in, 10))

    # bias=None and anchor_mean_tau=0.0 -> new_bias is None
    res0 = fold_self_gated_amplification(w, u, bias=None, anchor_mean_tau=0.0, gamma=0.3)
    assert res0.new_bias is None
    assert res0.delta_bias is None
    h = w @ x
    assert np.allclose(res0.new_weight @ x, h + 0.3 * np.outer(u, u @ h), atol=1e-12)

    # bias=None and anchor_mean_tau != 0.0 -> synthesizes exact new_bias = -gamma * tau * u
    tau = 1.4
    res_tau = fold_self_gated_amplification(w, u, bias=None, anchor_mean_tau=tau, gamma=0.3)
    assert res_tau.new_bias is not None
    assert isinstance(res_tau.new_bias, np.ndarray)
    assert np.allclose(res_tau.new_bias, -0.3 * tau * u, atol=1e-14)
    h_hook = h + 0.3 * np.outer(u, u @ h - tau)
    assert np.allclose(res_tau.new_weight @ x + res_tau.new_bias[:, None], h_hook, atol=1e-12)
    assert json.dumps(res_tau.to_json(), allow_nan=False)


def test_fold_self_gated_amplification_null_space_preservation() -> None:
    rng = np.random.default_rng(506)
    d_out, d_in, m_anchor = 10, 12, 5
    w = rng.normal(scale=0.5, size=(d_out, d_in))
    u = rng.normal(size=(d_out,))
    u /= np.linalg.norm(u)
    k_preserve = rng.normal(size=(d_in, m_anchor))

    res = fold_self_gated_amplification(
        w,
        u,
        gamma=0.4,
        preserve_keys=k_preserve,
        lam=1.0,
    )
    assert res.used_null_space_projection is True
    assert res.used_exact_null_projection is True
    assert res.null_projection_rank == d_in - m_anchor
    assert res.n_preserve_keys == m_anchor
    assert res.preserve_drift_fro is not None
    assert res.preserve_drift_fro < 1e-10
    assert res.preserve_drift_max is not None
    assert res.preserve_drift_max < 1e-10

    # Zero drift on clean anchor keys
    actual_drift = np.linalg.norm((res.new_weight - w) @ k_preserve, ord="fro")
    assert actual_drift < 1e-10

    # Out-of-null inputs receive exact self-gated amplification
    u_svd, _, _ = np.linalg.svd(k_preserve, full_matrices=True)
    u_null = u_svd[:, m_anchor:]
    x_null = u_null @ rng.normal(size=(d_in - m_anchor, 8))
    h_null = w @ x_null
    expected_null = h_null + 0.4 * np.outer(u, u @ h_null)
    assert np.allclose(res.new_weight @ x_null, expected_null, atol=1e-10, rtol=1e-10)

    # Null-space-projected delta_W is STILL strictly rank-1 and rebuilt identically by rank1_op!
    assert np.linalg.matrix_rank(res.delta_weight) == 1
    w_rebuilt = apply_edit_op(torch.from_numpy(w), res.rank1_op).numpy()
    assert np.allclose(w_rebuilt, res.new_weight, atol=1e-12, rtol=1e-12)
    assert json.dumps(res.to_json(), allow_nan=False)

    # Full-rank preserve_keys falls back smoothly to Tikhonov damping and remains rank-1
    k_full = rng.normal(size=(d_in, d_in + 4))
    res_lo = fold_self_gated_amplification(w, u, gamma=0.4, preserve_keys=k_full, lam=0.1)
    res_hi = fold_self_gated_amplification(w, u, gamma=0.4, preserve_keys=k_full, lam=100.0)
    assert res_lo.used_exact_null_projection is False
    assert res_hi.used_exact_null_projection is False
    assert res_lo.preserve_drift_fro is not None
    assert res_hi.preserve_drift_fro is not None
    assert res_hi.preserve_drift_fro < res_lo.preserve_drift_fro
    w_rebuilt_hi = apply_edit_op(torch.from_numpy(w), res_hi.rank1_op).numpy()
    assert np.allclose(w_rebuilt_hi, res_hi.new_weight, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("np_dtype", [np.float64, np.float32, np.float16])
def test_fold_preserves_numpy_type_and_dtype_without_mutation(np_dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(507)
    w = rng.normal(scale=0.3, size=(6, 5)).astype(np_dtype)
    b = rng.normal(scale=0.2, size=(6,)).astype(np_dtype)
    u = rng.normal(size=(6,))
    w_orig = w.copy()
    b_orig = b.copy()

    res = fold_self_gated_amplification(w, u, bias=b, anchor_mean_tau=0.2, gamma=0.25)
    assert isinstance(res.new_weight, np.ndarray)
    assert isinstance(res.new_bias, np.ndarray)
    assert res.new_weight.dtype == np.dtype(np_dtype)
    assert res.delta_weight.dtype == np.dtype(np_dtype)
    assert res.new_bias.dtype == np.dtype(np_dtype)
    assert np.array_equal(w, w_orig)
    assert np.array_equal(b, b_orig)
    with pytest.raises(ValueError, match="read-only"):
        res.new_weight[0, 0] = 0.0
    assert json.dumps(res.to_json(), allow_nan=False)


@pytest.mark.parametrize(
    "torch_dtype",
    [torch.float64, torch.float32, torch.bfloat16, torch.float16],
)
def test_fold_preserves_torch_type_and_dtype_without_mutation(torch_dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(508)
    w = torch.randn((6, 5), generator=gen, dtype=torch.float64).to(torch_dtype)
    b = torch.randn((6,), generator=gen, dtype=torch.float64).to(torch_dtype)
    u = torch.randn((6,), generator=gen, dtype=torch.float64)
    w_orig = w.clone()
    b_orig = b.clone()

    res = fold_self_gated_amplification(w, u, bias=b, anchor_mean_tau=0.1, gamma=0.2)
    assert isinstance(res.new_weight, torch.Tensor)
    assert isinstance(res.new_bias, torch.Tensor)
    assert res.new_weight.dtype == torch_dtype
    assert res.delta_weight.dtype == torch_dtype
    assert res.new_bias.dtype == torch_dtype
    assert res.new_weight.device == w.device
    assert torch.equal(w, w_orig)
    assert torch.equal(b, b_orig)
    assert res.weight_gap.reference_dtype == res.weight_gap.realized_dtype
    assert json.dumps(res.to_json(), allow_nan=False)


def test_fold_end_to_end_diagnose_transfer_and_fold() -> None:
    rng = np.random.default_rng(509)
    n, d_src, d_tgt, d_in = 60, 8, 10, 12
    labels = np.array([0] * (n // 2) + [1] * (n // 2))

    # Build a synthetic recipient linear layer h = W x + b with weak default readout
    # and clean anchor keys orthogonal to the dark-concept input subspace.
    k_anchors = rng.normal(size=(d_in, 4))
    u_svd, _, _ = np.linalg.svd(k_anchors, full_matrices=True)
    null_basis = u_svd[:, 4:]  # (d_in, 8)
    x_task = (null_basis @ rng.normal(scale=0.25, size=(8, n))).T  # (n, d_in)
    concept_in = null_basis[:, 0]
    x_task = x_task + (2.0 * labels[:, None] - 1.0) * 1.5 * concept_in[None, :]

    w_layer = rng.normal(scale=0.3, size=(d_tgt, d_in))
    b_layer = rng.normal(scale=0.1, size=(d_tgt,))
    h_recip = x_task @ w_layer.T + b_layer[None, :]

    # True internal concept direction in recipient space (difference of class means)
    native_dir = h_recip[labels == 1].mean(axis=0) - h_recip[labels == 0].mean(axis=0)
    native_dir /= np.linalg.norm(native_dir)

    # Donor states linearly aligned to recipient via orthogonal map + shift
    r_orth = _rand_orth(rng, d_tgt)[:, :d_src]  # (d_tgt, d_src)
    h_donor = (h_recip - h_recip.mean(axis=0)) @ r_orth + 0.5
    donor_dir = h_donor[labels == 1].mean(axis=0) - h_donor[labels == 0].mean(axis=0)

    pmap = fit_procrustes_map(h_donor, h_recip)
    xfer = transfer_linear_probe(donor_dir, pmap)

    # Corrupt default readout scores (pure noise -> AUROC ~ 0.5), strong native & transferred probes
    bad_output = rng.normal(scale=0.1, size=n)
    # Ensure bad_output is genuinely poor
    if compute_auroc(bad_output, labels) > 0.65:
        bad_output = -bad_output
    diag = diagnose_readout_vs_reasoning(
        bad_output,
        h_recip @ native_dir,
        labels,
        transferred_probe_scores=h_recip @ xfer.unit_direction_u,
    )
    assert diag.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
    assert diag.cross_model_transfer_aligned is True

    # Fold transferred direction permanently into W_layer while preserving k_anchors!
    tau_anchor = float(np.mean((w_layer @ k_anchors + b_layer[:, None]).T @ xfer.unit_direction_u))
    folded = fold_self_gated_amplification(
        w_layer,
        xfer.unit_direction_u,
        bias=b_layer,
        anchor_mean_tau=tau_anchor,
        gamma=1.0,
        preserve_keys=k_anchors,
    )
    assert folded.requires_runtime_hooks is False
    assert folded.requires_donor_at_inference is False
    assert folded.preserve_drift_fro is not None
    assert folded.preserve_drift_fro < 1e-10

    # Class separation along transferred direction doubles (1 + gamma = 2x) after folding!
    h_after = x_task @ folded.new_weight.T + folded.new_bias[None, :]
    sep_before = float(
        (h_recip[labels == 1] @ xfer.unit_direction_u).mean()
        - (h_recip[labels == 0] @ xfer.unit_direction_u).mean()
    )
    sep_after = float(
        (h_after[labels == 1] @ xfer.unit_direction_u).mean()
        - (h_after[labels == 0] @ xfer.unit_direction_u).mean()
    )
    assert sep_after == pytest.approx(2.0 * sep_before, rel=1e-6)


def test_fold_extreme_scales_and_strict_validation() -> None:
    rng = np.random.default_rng(510)
    w_small = rng.normal(scale=0.2, size=(5, 4)) * 1e-200
    u = rng.normal(size=(5,))
    res_small = fold_self_gated_amplification(w_small, u, gamma=0.5)
    assert np.all(np.isfinite(res_small.new_weight))
    assert json.dumps(res_small.to_json(), allow_nan=False)

    # Overflow when casting to float16 raises xfer.overflow
    w_f16 = np.full((3, 3), 50000.0, dtype=np.float16)
    with pytest.raises(XferError) as e_ovf:
        fold_self_gated_amplification(w_f16, np.ones(3), gamma=2.0)
    assert e_ovf.value.code == "xfer.overflow"

    # Zero direction
    with pytest.raises(XferError) as e_zero:
        fold_self_gated_amplification(np.eye(4), np.zeros(4))
    assert e_zero.value.code == "xfer.dark_zero_direction"

    # Shape mismatches & bad params
    with pytest.raises(XferError) as e_u:
        fold_self_gated_amplification(np.eye(4), np.ones(3))
    assert e_u.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError) as e_b:
        fold_self_gated_amplification(np.eye(4), np.ones(4), bias=np.ones(3))
    assert e_b.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError) as e_pk:
        fold_self_gated_amplification(np.eye(4), np.ones(4), preserve_keys=np.ones((3, 2)))
    assert e_pk.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError):
        fold_self_gated_amplification(np.eye(4), np.ones(4), gamma=True)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        fold_self_gated_amplification(np.eye(4), np.ones(4), anchor_mean_tau=math.nan)
    with pytest.raises(XferError):
        fold_self_gated_amplification(np.eye(4), np.ones(4), lam=-1.0)
    with pytest.raises(XferError):
        fold_self_gated_amplification(np.eye(4), np.ones(4), param_name="   ")


def test_fold_regression_overflow_extreme_preserve_subnormal_and_longdouble() -> None:
    # 1. Exact normal-range scalar multiplication (no log/exp ULP drift)
    assert _safe_scalar_mul(10.0, 0.1, "exact") == 1.0
    assert _safe_scalar_mul(-0.0, 5.0, "zero") == 0.0
    assert math.copysign(1.0, _safe_scalar_mul(-0.0, 5.0, "zero")) == 1.0

    # 2. Float64 overflow at 1e200 and 1e308 raises xfer.overflow cleanly (zero warnings)
    with pytest.raises(XferError) as e_ovf_200:
        fold_self_gated_amplification(np.full((3, 3), 1e200), [1.0, 1.0, 1.0], gamma=1e200)
    assert e_ovf_200.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_ovf_308:
        fold_self_gated_amplification(np.full((3, 3), 1e308), [1.0, 1.0, 1.0], gamma=1.0)
    assert e_ovf_308.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_ovf_308b:
        fold_self_gated_amplification(np.full((3, 3), 1.5e308), [1.0, 1.0, 1.0], gamma=0.5)
    assert e_ovf_308b.value.code == "xfer.overflow"

    # 3. Extreme-scale preserve_keys (1e200 and 1e-200)
    rng = np.random.default_rng(512)
    w_norm = rng.normal(scale=0.5, size=(4, 5))
    u_norm = rng.normal(size=(4,))
    k_base = rng.normal(size=(5, 2))
    for k_scale in (1e200, 1e-200):
        res_k = fold_self_gated_amplification(
            w_norm,
            u_norm,
            gamma=0.3,
            preserve_keys=k_base * k_scale,
        )
        assert res_k.used_null_space_projection is True
        assert res_k.used_exact_null_projection is True
        assert np.all(np.isfinite(res_k.new_weight))
        # Relative drift on k_base is near zero
        assert np.linalg.norm(res_k.delta_weight @ k_base, ord="fro") < 1e-10
        w_rebuilt = apply_edit_op(torch.from_numpy(w_norm), res_k.rank1_op).numpy()
        assert np.allclose(w_rebuilt, res_k.new_weight, atol=1e-12, rtol=1e-12)
        assert json.dumps(res_k.to_json(), allow_nan=False)

    # 4. preserve_keys + tiny gamma + huge weight (no spurious overflow in Rank1UpdateOp extraction)
    w_huge = np.array([[1.5e308, 1.5e308, 1.5e308], [0.0, 0.0, 0.0]], dtype=np.float64)
    k_skew = np.array([[1.0], [-0.5], [0.5]], dtype=np.float64)
    res_small_g = fold_self_gated_amplification(
        w_huge,
        [1.0, 0.0],
        gamma=1e-250,
        preserve_keys=k_skew,
    )
    assert np.all(np.isfinite(res_small_g.delta_weight))
    assert np.all(np.isfinite(res_small_g.new_weight))
    op_delta = np.outer(np.asarray(res_small_g.rank1_op.u), np.asarray(res_small_g.rank1_op.v))
    assert np.allclose(op_delta, res_small_g.delta_weight, rtol=1e-12, atol=0.0)
    assert Rank1UpdateOp.from_json(res_small_g.rank1_op.to_json()) == res_small_g.rank1_op
    assert json.dumps(res_small_g.to_json(), allow_nan=False)
    assert canonical_dumps(res_small_g.to_json())

    # 5. Subnormal gamma=5e-324 * W=1e200 recovers ~1e-124 instead of premature underflow to 0
    w_200 = np.eye(3, dtype=np.float64) * 1e200
    subnormal_g = 5e-324  # smallest positive float64 subnormal (2**-1074)
    res_sub_axis = fold_self_gated_amplification(w_200, [1.0, 0.0, 0.0], gamma=subnormal_g)
    expected_prod = math.ldexp(1e200, -1074)  # exact 2**-1074 * 1e200 ~ 4.9406564584124654e-124
    assert res_sub_axis.delta_weight[0, 0] == pytest.approx(expected_prod, rel=1e-14)
    assert res_sub_axis.delta_weight[0, 0] > 0.0

    res_sub_diag = fold_self_gated_amplification(w_200, [1.0, 1.0, 1.0], gamma=subnormal_g)
    assert np.allclose(res_sub_diag.delta_weight, expected_prod / 3.0, rtol=1e-14, atol=0.0)
    op_delta_sub = np.outer(
        np.asarray(res_sub_diag.rank1_op.u),
        np.asarray(res_sub_diag.rank1_op.v),
    )
    assert np.allclose(op_delta_sub, res_sub_diag.delta_weight, rtol=1e-14, atol=0.0)
    assert json.dumps(res_sub_diag.to_json(), allow_nan=False)

    # 6. np.longdouble handling: succeeds cleanly, passes JSON + canonical JSON without crash
    w_ld = np.eye(3, dtype=np.longdouble)
    b_ld = np.zeros(3, dtype=np.longdouble)
    res_ld = fold_self_gated_amplification(
        w_ld,
        [1.0, 0.0, 0.0],
        bias=b_ld,
        anchor_mean_tau=0.5,
        gamma=0.2,
    )
    assert isinstance(res_ld.new_weight, np.ndarray)
    assert res_ld.new_weight.dtype == np.dtype(np.longdouble)
    assert isinstance(res_ld.new_bias, np.ndarray)
    assert res_ld.new_bias.dtype == np.dtype(np.longdouble)
    assert json.dumps(res_ld.to_json(), allow_nan=False)
    assert canonical_dumps(res_ld.to_json())
    assert len(res_ld.digest()) == 64

    # np.longdouble value exceeding float64 range raises clean xfer.overflow (no RuntimeWarning)
    if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
        w_ld_huge = np.array([[np.longdouble("1e400")]], dtype=np.longdouble)
        with pytest.raises(XferError) as e_ld_ovf:
            fold_self_gated_amplification(w_ld_huge, [1.0], gamma=0.1)
        assert e_ld_ovf.value.code == "xfer.overflow"


# --------------------------------------------------------------------------- 5. Off-POSIX check


def test_dark_fold_ast_no_eager_torch_store_or_fcntl() -> None:
    """Verify AST-level off-POSIX and zero eager torch/store/fcntl hygiene."""
    dark_fold_path = Path(__file__).resolve().parents[2] / "src" / "arah" / "xfer" / "dark_fold.py"
    tree = ast.parse(dark_fold_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("fcntl", "torch", "arah.store"), (
                    f"dark_fold.py eagerly imports {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            forbidden = mod in ("fcntl", "torch", "arah.store") or mod.startswith(
                ("torch.", "arah.store.")
            )
            assert not forbidden, f"dark_fold.py eagerly imports from {mod}"


def test_dark_fold_off_posix_and_zero_eager_imports() -> None:
    src_path = str(Path(__file__).resolve().parents[2] / "src")

    # 1. Off-POSIX subprocess check: fcntl blocked, arah.store never loaded across full workflow
    code_off_posix = f"""
import sys
sys.path.insert(0, {src_path!r})
sys.modules["fcntl"] = None

import numpy as np
from arah.xfer.procrustes import fit_procrustes_map
from arah.xfer.dark_fold import (
    ReadoutVerdict,
    diagnose_readout_vs_reasoning,
    fold_self_gated_amplification,
    transfer_linear_probe,
)

assert "arah.store" not in sys.modules
assert sys.modules["fcntl"] is None

diag = diagnose_readout_vs_reasoning([0.5, 0.5, 0.5, 0.5], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
assert diag.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
x = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
pmap = fit_procrustes_map(x, x)
xfer = transfer_linear_probe([1.0, 0.0], pmap)

res = fold_self_gated_amplification(
    np.eye(2),
    xfer.unit_direction_u,
    gamma=0.2,
    preserve_keys=np.array([[0.0], [1.0]]),
)
assert res.requires_runtime_hooks is False
assert res.requires_donor_at_inference is False
assert res.preserve_drift_fro is not None
assert res.preserve_drift_fro < 1e-10
assert "arah.store" not in sys.modules
assert sys.modules["fcntl"] is None
print("OK_OFF_POSIX")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code_off_posix],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "OK_OFF_POSIX"

    # 2. Pure-NumPy check with torch AND fcntl completely blocked: dark_fold import, diagnosis,
    #    and probe transfer never touch torch, arah.store, or fcntl.
    code_no_torch = f"""
import sys
import types
from pathlib import Path

src_root = Path({src_path!r})
sys.path.insert(0, str(src_root))
sys.modules["fcntl"] = None
sys.modules["torch"] = None

# Stub top-level arah package namespace so arah/__init__.py is bypassed while loading submodules
arah_pkg = types.ModuleType("arah")
arah_pkg.__path__ = [str(src_root / "arah")]
sys.modules["arah"] = arah_pkg

import numpy as np
from arah.xfer.procrustes import fit_procrustes_map
from arah.xfer.dark_fold import (
    ReadoutVerdict,
    diagnose_readout_vs_reasoning,
    transfer_linear_probe,
)

diag = diagnose_readout_vs_reasoning([0.5, 0.5, 0.5, 0.5], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
assert diag.verdict is ReadoutVerdict.READOUT_FAILURE_RECOVERABLE
x = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
pmap = fit_procrustes_map(x, x)
xfer = transfer_linear_probe([1.0, 0.0], pmap)
assert sys.modules.get("torch") is None
assert sys.modules.get("fcntl") is None
assert "arah.store" not in sys.modules
print("OK_NO_TORCH")
"""
    proc2 = subprocess.run(
        [sys.executable, "-I", "-c", code_no_torch],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stdout={proc2.stdout}\nstderr={proc2.stderr}"
    assert proc2.stdout.strip() == "OK_NO_TORCH"


def test_folded_amplification_to_torch_writable_no_warning() -> None:
    """FoldedAmplificationResult.to_torch returns writable tensors with zero UserWarning."""
    rng = np.random.default_rng(771)
    w_np = rng.normal(size=(6, 4))
    b_np = rng.normal(size=(6,))
    u_np = rng.normal(size=(6,))

    # 1. NumPy-folded with bias (read-only frozen ndarrays internally)
    res_np = fold_self_gated_amplification(w_np, u_np, bias=b_np, anchor_mean_tau=0.25, gamma=0.3)
    assert res_np.new_weight.flags.writeable is False
    assert res_np.new_bias is not None
    assert res_np.new_bias.flags.writeable is False

    tensors = res_np.to_torch()
    assert set(tensors.keys()) == {
        "new_weight",
        "new_bias",
        "delta_weight",
        "delta_bias",
        "unit_direction_u",
    }
    w_t = tensors["new_weight"]
    b_t = tensors["new_bias"]
    dw_t = tensors["delta_weight"]
    db_t = tensors["delta_bias"]
    u_t = tensors["unit_direction_u"]
    assert w_t is not None
    assert b_t is not None
    assert dw_t is not None
    assert db_t is not None
    assert u_t is not None
    assert w_t.dtype == torch.float64
    assert np.allclose(w_t.numpy(), res_np.new_weight)
    assert np.allclose(b_t.numpy(), res_np.new_bias)
    assert np.allclose(dw_t.numpy(), res_np.delta_weight)
    assert np.allclose(db_t.numpy(), res_np.delta_bias)
    assert np.allclose(u_t.numpy(), res_np.unit_direction_u)

    # Writable: in-place mutation succeeds and does NOT mutate frozen NumPy arrays
    orig_val = float(res_np.new_weight[0, 0])
    w_t[0, 0] += 5.0
    assert float(res_np.new_weight[0, 0]) == orig_val

    # 2. Explicit dtype/device cast and bias=None case
    res_nobias = fold_self_gated_amplification(w_np, u_np, gamma=0.2)
    t_f32 = res_nobias.to_torch(dtype=torch.float32, device="cpu")
    assert t_f32["new_weight"] is not None
    assert t_f32["new_weight"].dtype == torch.float32
    assert t_f32["new_weight"].device.type == "cpu"
    assert t_f32["new_bias"] is None
    assert t_f32["delta_bias"] is None

    # 3. Torch-folded input and np.longdouble input both convert cleanly
    res_torch = fold_self_gated_amplification(
        torch.tensor(w_np, dtype=torch.float32),
        torch.tensor(u_np, dtype=torch.float32),
        gamma=0.2,
    )
    t_from_torch = res_torch.to_torch(dtype=torch.float64)
    assert t_from_torch["new_weight"] is not None
    assert t_from_torch["new_weight"].dtype == torch.float64
    t_from_torch["new_weight"][0, 0] += 1.0  # writable independent clone

    res_ld = fold_self_gated_amplification(
        np.eye(3, dtype=np.longdouble),
        [1.0, 0.0, 0.0],
        gamma=0.1,
    )
    t_ld = res_ld.to_torch(dtype=torch.float32)
    assert t_ld["new_weight"] is not None
    assert t_ld["new_weight"].dtype == torch.float32

    # 4. Invalid dtype and dtype overflow raise clean XferError
    with pytest.raises(XferError) as exc_dt:
        res_np.to_torch(dtype="float32")
    assert exc_dt.value.code == "xfer.invalid"

    res_big = fold_self_gated_amplification(np.eye(3) * 1e50, [1.0, 0.0, 0.0], gamma=0.1)
    with pytest.raises(XferError) as exc_ovf:
        res_big.to_torch(dtype=torch.float16)
    assert exc_ovf.value.code == "xfer.overflow"

    # 5. M4 regression: reject non-floating dtypes and handle device="meta" cleanly
    for bad_dt in (torch.int32, torch.int64, torch.bool, torch.complex64, torch.complex128):
        with pytest.raises(XferError) as exc_bad_dt:
            res_np.to_torch(dtype=bad_dt)
        assert exc_bad_dt.value.code == "xfer.invalid"

    t_meta = res_np.to_torch(dtype=torch.float32, device="meta")
    assert t_meta["new_weight"] is not None
    assert t_meta["new_weight"].device.type == "meta"
    assert t_meta["new_weight"].dtype == torch.float32
    assert tuple(t_meta["new_weight"].shape) == (6, 4)
    assert t_meta["new_bias"] is not None
    assert t_meta["new_bias"].device.type == "meta"

    t_meta_nobias = res_nobias.to_torch(device="meta")
    assert t_meta_nobias["new_weight"] is not None
    assert t_meta_nobias["new_weight"].device.type == "meta"
    assert t_meta_nobias["new_bias"] is None

    # Cast overflow still detected on CPU even when target device="meta"
    with pytest.raises(XferError) as exc_meta_ovf:
        res_big.to_torch(dtype=torch.float16, device="meta")
    assert exc_meta_ovf.value.code == "xfer.overflow"

    # Invalid device raises clean XferError(code="xfer.invalid")
    with pytest.raises(XferError) as exc_dev:
        res_np.to_torch(device="notadevice")
    assert exc_dev.value.code == "xfer.invalid"


def test_transfer_linear_probe_supports_subspace_procrustes_map() -> None:
    from arah.xfer.procrustes import fit_trajectory_maps

    rng = np.random.default_rng(772)
    n, d, k = 32, 64, 8
    u, _ = np.linalg.qr(rng.normal(size=(n, k)))
    v_a, _ = np.linalg.qr(rng.normal(size=(d, k)))
    v_b, _ = np.linalg.qr(rng.normal(size=(d, k)))
    q_k, _ = np.linalg.qr(rng.normal(size=(k, k)))
    x = u @ v_a.T
    y = (u @ q_k) @ v_b.T

    traj = fit_trajectory_maps([x], [y], subspace_dim=k, subspace_oversample=4)
    pmap = traj.entries[0].procrustes_map
    assert pmap.is_subspace_factored is True

    h_pos = x[0]
    h_neg = x[1]
    w_a = h_pos - h_neg
    xfer_res = transfer_linear_probe(w_a, pmap)
    expected = apply_procrustes_map(h_pos, pmap) - apply_procrustes_map(h_neg, pmap)
    assert np.allclose(xfer_res.raw_direction, expected, atol=1e-12)
    assert np.linalg.norm(xfer_res.unit_direction_u) == pytest.approx(1.0, abs=1e-13)
