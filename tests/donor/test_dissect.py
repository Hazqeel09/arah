"""Tests for zero-forward static circuit geometry, multi-donor grounding, cross-tokenizer
alignment, and cross-family comparative dissection."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors.torch
import torch

import arah.donor as donor_mod
from arah._canonical import canonical_dumps
from arah.donor.dissect import (
    AlignedAnchor,
    CheegerReport,
    ComparativeDissectionReport,
    CrossTokenizerAlignment,
    GroundingReport,
    MoEGeometrySpec,
    StaticDissectionReport,
    VirtualCircuitSpec,
    _safe_fro_norm,
    _safe_mean_sq,
    align_cross_tokenizer_anchors,
    cheeger_spectral_conductance,
    compare_donors,
    dissect_static_circuits,
    ground_donors,
)
from arah.errors import DonorError
from arah.eval.shift import multi_target_bayes_conflict


def _write_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


# --------------------------------------------------------------------------- Off-POSIX import check


def test_dissect_off_posix_no_eager_store_or_handle() -> None:
    code = """
import sys
sys.modules["fcntl"] = None
import arah.donor.dissect as ds
assert "arah.store" not in sys.modules
assert not any(k.startswith("arah.store.") for k in sys.modules)
assert "arah.donor.handle" not in sys.modules
assert "arah.donor.inspect" not in sys.modules
assert hasattr(ds, "dissect_static_circuits")
assert hasattr(ds, "ground_donors")
assert hasattr(ds, "compare_donors")
assert hasattr(ds, "align_cross_tokenizer_anchors")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# --------------------------------------------------------------------------- Cheeger spectral graph


class TestCheegerSpectralConductance:
    def test_two_weakly_connected_cliques_satisfy_cheeger_inequalities(self) -> None:
        # Two 4-cliques (weight 10 inside, single weak bridge of weight 0.2 between 0 and 4)
        adj = np.zeros((8, 8), dtype=np.float64)
        for i in range(4):
            for j in range(4):
                if i != j:
                    adj[i, j] = 10.0
                    adj[i + 4, j + 4] = 10.0
        adj[0, 4] = adj[4, 0] = 0.2

        res = cheeger_spectral_conductance(adj)
        assert isinstance(res, CheegerReport)
        assert res.n_nodes == 8
        assert res.n_connected_components == 1
        assert 0.0 < res.lambda_2 < 0.05
        assert 0.0 <= res.lambda_max <= 2.0 + 1e-12
        # Exact Cheeger sandwich from spectral-graph-barriers PROOF.md Theorems 2 & 5:
        # phi^2 / 2 <= lambda_2 <= easy_cheeger_rayleigh <= 2 * phi
        phi = res.sweep_conductance
        assert 0.5 * phi * phi <= res.lambda_2 + 1e-12
        assert res.lambda_2 <= res.easy_cheeger_rayleigh + 1e-12
        assert res.easy_cheeger_rayleigh <= 2.0 * phi + 1e-12
        assert res.is_modular is True
        c0, c1 = res.sweep_partition
        assert {frozenset(c0), frozenset(c1)} == {frozenset({0, 1, 2, 3}), frozenset({4, 5, 6, 7})}
        assert canonical_dumps(res.to_json())

    def test_complete_graph_is_not_modular(self) -> None:
        adj = np.ones((8, 8), dtype=np.float64) - np.eye(8, dtype=np.float64)
        res = cheeger_spectral_conductance(adj)
        assert res.is_modular is False
        assert res.lambda_2 > 1.0
        phi = res.sweep_conductance
        assert 0.5 * phi * phi <= res.lambda_2 + 1e-12
        assert res.lambda_2 <= res.easy_cheeger_rayleigh + 1e-12
        assert res.easy_cheeger_rayleigh <= 2.0 * phi + 1e-12

    def test_disconnected_cliques_zero_conductance(self) -> None:
        adj = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                if i != j:
                    adj[i, j] = 1.0
                    adj[i + 3, j + 3] = 1.0
        res = cheeger_spectral_conductance(adj)
        assert res.n_connected_components == 2
        assert res.lambda_2 <= 1e-12
        assert res.sweep_conductance <= 1e-12
        assert res.is_modular is True

    def test_cheeger_rejects_hostile_inputs(self) -> None:
        # Asymmetric
        with pytest.raises(DonorError):
            cheeger_spectral_conductance(np.array([[0.0, 1.0], [2.0, 0.0]]))
        # Negative weight
        with pytest.raises(DonorError):
            cheeger_spectral_conductance(np.array([[0.0, -1.0], [-1.0, 0.0]]))
        # NaN / Inf / bool / empty / non-square
        for bad in (
            np.array([[0.0, float("nan")], [float("nan"), 0.0]]),
            np.array([[0.0, float("inf")], [float("inf"), 0.0]]),
            np.array([[False, True], [True, False]]),
            np.zeros((0, 0)),
            np.zeros((2, 3)),
            [[10**400, 0], [0, 1]],
        ):
            with pytest.raises(DonorError):
                cheeger_spectral_conductance(bad)


# ------------------------------------------------------------------ dissect_static_circuits


class TestDissectStaticCircuits:
    def test_virtual_qk_ov_mla_schur_and_moe_geometry(self, tmp_path: Path) -> None:
        gen = torch.Generator(device="cpu").manual_seed(17)
        d_model, d_head, d_latent = 48, 8, 6

        w_q = torch.randn((d_head, d_model), generator=gen, dtype=torch.float64)
        w_k = torch.randn((d_head, d_model), generator=gen, dtype=torch.float64)
        w_o = torch.randn((d_model, d_head), generator=gen, dtype=torch.float64)
        w_v = torch.randn((d_head, d_model), generator=gen, dtype=torch.float64)
        w_dkv = torch.randn((d_latent, d_model), generator=gen, dtype=torch.float64)
        w_uk = torch.randn((d_head, d_latent), generator=gen, dtype=torch.float64)

        # MoE experts: 0 & 1 near-duplicates (scaled), 2 orthogonal, 3 dead (zero)
        q_orth, _ = torch.linalg.qr(torch.randn((24, 12), generator=gen, dtype=torch.float64))
        e0 = q_orth[:, :4] @ torch.randn((4, 12), generator=gen, dtype=torch.float64)
        e1 = 2.5 * e0  # exact same subspace -> principal angles 0, near-duplicate!
        e2 = q_orth[:, 4:8] @ torch.randn((4, 12), generator=gen, dtype=torch.float64)
        e3 = torch.zeros((24, 12), dtype=torch.float64)

        router = torch.zeros((4, 12), dtype=torch.float64)
        router[0, 0] = 1.0
        router[1, 0] = 0.999
        router[1, 1] = 0.01  # nearly collinear with row 0
        router[2, 2] = 1.0
        # router[3] is all zeros -> dead router row

        tensors = {
            "attn.wq": w_q,
            "attn.wk": w_k,
            "attn.wo": w_o,
            "attn.wv": w_v,
            "mla.w_dkv": w_dkv,
            "mla.w_uk": w_uk,
            "moe.router": router,
            "moe.e0": e0,
            "moe.e1": e1,
            "moe.e2": e2,
            "moe.e3": e3,
        }
        p = _write_st(tmp_path / "static.safetensors", tensors)

        # Tight budget: large enough for ONE largest tensor (48*8*8 = 3072 bytes),
        # SMALLER than holding two attention matrices simultaneously (6144 bytes)!
        max_single = max(t.nbytes for t in tensors.values())
        assert max_single == 48 * 8 * 8

        coact = np.array(
            [
                [0.0, 5.0, 0.1, 0.0],
                [5.0, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 4.0],
                [0.0, 0.0, 4.0, 0.0],
            ],
            dtype=np.float64,
        )

        with donor_mod.open(p, budget_bytes=max_single) as donor:
            report = dissect_static_circuits(
                donor,
                circuits=(
                    VirtualCircuitSpec(
                        name="L0.QK",
                        kind="qk",
                        left_tensor="attn.wq",
                        right_tensor="attn.wk",
                        transpose_left=True,
                        transpose_right=False,
                    ),
                    VirtualCircuitSpec(
                        name="L0.OV",
                        kind="ov",
                        left_tensor="attn.wo",
                        right_tensor="attn.wv",
                    ),
                    VirtualCircuitSpec(
                        name="L0.MLA_KV",
                        kind="mla",
                        left_tensor="mla.w_uk",
                        right_tensor="mla.w_dkv",
                    ),
                ),
                schur_tensors=("attn.wq", "attn.wo"),
                moe_specs=(
                    MoEGeometrySpec(
                        name="L0.MoE",
                        router_name="moe.router",
                        expert_tensors={0: "moe.e0", 1: "moe.e1", 2: "moe.e2", 3: "moe.e3"},
                        subspace_rank=4,
                    ),
                ),
                coactivation_matrix=coact,
                seed=0,
            )
            assert isinstance(report, StaticDissectionReport)
            assert donor.resident_bytes() == 0

        assert report.epistemic_tag == "static-weight-only"
        assert report.forward_passes_used == 0

        # Verify exact match of QR-compressed virtual QK, OV, and MLA spectra against naive product
        qk_ref_sv = torch.linalg.svdvals(w_q.T @ w_k)[:d_head].numpy()
        ov_ref_sv = torch.linalg.svdvals(w_o @ w_v)[:d_head].numpy()
        mla_ref_sv = torch.linalg.svdvals(w_uk @ w_dkv)[:d_latent].numpy()

        by_name = {c.name: c for c in report.circuits}
        np.testing.assert_allclose(
            by_name["L0.QK"].singular_values, qk_ref_sv, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            by_name["L0.OV"].singular_values, ov_ref_sv, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            by_name["L0.MLA_KV"].singular_values, mla_ref_sv, rtol=1e-10, atol=1e-12
        )
        # Check participation ratio exactness: (sum s^2)^2 / sum s^4
        expected_pr = float((np.sum(qk_ref_sv**2) ** 2) / np.sum(qk_ref_sv**4))
        assert math.isclose(by_name["L0.QK"].participation_ratio, expected_pr, rel_tol=1e-10)
        assert by_name["L0.QK"].effective_rank is not None
        assert 1.0 <= by_name["L0.QK"].effective_rank <= d_head

        # Verify Schur spectral-norm ceilings & residual amplification upper bound
        schur_by_name = {s.name: s for s in report.schur_bounds}
        for name, mat in (("attn.wq", w_q), ("attn.wo", w_o)):
            l1 = float(torch.abs(mat).sum(dim=0).max())
            linf = float(torch.abs(mat).sum(dim=1).max())
            s1 = float(torch.linalg.svdvals(mat)[0])
            expected_schur = math.sqrt(l1 * linf)
            sb = schur_by_name[name]
            assert math.isclose(sb.schur_spectral_upper, expected_schur, rel_tol=1e-12)
            assert sb.schur_spectral_upper >= s1 - 1e-12
            assert sb.spectral_upper <= sb.schur_spectral_upper + 1e-12

        expected_amp = math.prod(1.0 + s.spectral_upper for s in report.schur_bounds)
        assert math.isclose(report.residual_amplification_upper, expected_amp, rel_tol=1e-12)

        # Verify MoE geometry detection
        moe = report.moe_geometry[0]
        assert 3 in moe.dead_experts
        assert 3 in moe.dead_router_rows
        assert (0, 1) in moe.near_duplicate_router_pairs
        assert (0, 1) in moe.near_duplicate_expert_pairs
        assert (0, 2) not in moe.near_duplicate_expert_pairs
        # Orthogonal experts 0 & 2 should have principal angle ~ pi/2
        pair_02 = next(p for p in moe.expert_pair_angles if p.pair == (0, 2))
        assert math.isclose(pair_02.min_principal_angle, math.pi / 2.0, abs_tol=1e-10)
        pair_01 = next(p for p in moe.expert_pair_angles if p.pair == (0, 1))
        assert pair_01.min_principal_angle < 1e-10

        # Cheeger attached and modular
        assert report.cheeger is not None
        assert report.cheeger.is_modular is True

        # Canonical JSON & bounded sanitized Markdown
        assert canonical_dumps(report.to_json())
        md = report.to_markdown(max_chars=500)
        assert len(md) <= 500
        assert "static-weight-only" in md

    def test_randomized_svd_branch_and_layer_groups_and_stream_moe_integration(
        self, tmp_path: Path
    ) -> None:
        from arah.donor.stream import MoEBlockSpec, StreamBudget, stream_moe_block

        gen = torch.Generator(device="cpu").manual_seed(31)
        # 80x80 core triggers lazy _randomized_svdvals branch (> max(4*8, 64) == 64)
        big = torch.randn((80, 80), generator=gen, dtype=torch.float64)
        # Extreme scale 1e180 tests power-of-2 scaling in Schur bounds
        scaled_w = torch.randn((8, 8), generator=gen, dtype=torch.float64) * 1e180
        router = torch.full((4, 8), -5.0, dtype=torch.float32)
        router[0, 0] = 10.0
        router[1, 0] = 9.0
        router[2, 1] = 10.0
        router[3, 1] = 9.0
        tensors: dict[str, torch.Tensor] = {
            "big.w": big,
            "scaled.w": scaled_w,
            "moe.r": router,
        }
        emap: dict[int, tuple[str, ...]] = {}
        for e in range(4):
            tensors[f"moe.e{e}"] = torch.eye(8, dtype=torch.float32) * (e + 1.0)
            emap[e] = (f"moe.e{e}",)
        p = _write_st(tmp_path / "integ.safetensors", tensors)

        x = torch.zeros((4, 8), dtype=torch.float32)
        x[0:2, 0] = 1.0
        x[2:4, 1] = 1.0
        mspec = MoEBlockSpec(
            block_index=0,
            router_name="moe.r",
            expert_tensor_map=emap,
            top_k=2,
            expert_forward_fn=lambda inp, w: inp @ next(iter(w.values())).T,
        )
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            moe_res = stream_moe_block(
                donor,
                mspec,
                x,
                budget=StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024),
            )
            rep = dissect_static_circuits(
                donor,
                circuits=(VirtualCircuitSpec(name="big", kind="linear", left_tensor="big.w"),),
                schur_tensors=("big.w", "scaled.w"),
                layer_groups=(("big.w",),),
                coactivation_matrix=moe_res.coactivation_matrix,
                top_k=8,
                seed=7,
            )
            assert donor.resident_bytes() == 0

        assert rep.circuits[0].svd_kind == "randomized"
        assert rep.circuits[0].effective_rank is None
        assert len(rep.circuits[0].singular_values) == 8
        exact_s1 = float(torch.linalg.svdvals(big)[0])
        assert math.isclose(rep.circuits[0].spectral_norm, exact_s1, rel_tol=1e-2)
        # Schur bound on 1e180 matrix stayed finite!
        sb_scaled = next(s for s in rep.schur_bounds if s.name == "scaled.w")
        assert math.isfinite(sb_scaled.schur_spectral_upper)
        assert sb_scaled.schur_spectral_upper > 1e180
        # Coactivation graph has two disconnected specialist pairs {0,1} and {2,3}
        assert rep.cheeger is not None
        assert rep.cheeger.n_connected_components == 2
        assert rep.cheeger.is_modular is True


def _assert_no_neg_zero(obj: Any) -> None:
    if isinstance(obj, float):
        if obj == 0.0:
            assert math.copysign(1.0, obj) > 0.0, "found -0.0 in JSON output"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_neg_zero(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_neg_zero(v)


def test_constant_targets_neg_zero_and_explicit_pred_conflict() -> None:
    rng = np.random.default_rng(77)
    x = rng.standard_normal((24, 6))
    y_const = np.full((24,), -0.0, dtype=np.float64)
    g = ground_donors({"a": {"l0": x}}, y_const, seed=0, min_improvement=-0.0)
    assert g.verdict == "no_donor_carries_signal"
    _assert_no_neg_zero(g.to_json())

    # Shared target + opposing explicit donor predictions -> conflicting_route_via_moe_or_branch
    y_sig = x[:, 0]
    c = compare_donors(
        {"a": x, "b": x},
        probe_targets={"shared_cap": y_sig},
        donor_predictions={"shared_cap": {"a": y_sig, "b": -y_sig}},
    )
    assert c.capabilities[0].classification == "conflicting_route_via_moe_or_branch"
    _assert_no_neg_zero(c.to_json())

    # Sum and last pooling on multi-byte UTF-8 spans
    spans_a = [(0, 4), (4, 8)]
    spans_b = [(0, 8)]
    ra = np.array([[1.0, 2.0], [3.0, 4.0]])
    rb = np.array([[5.0, 6.0]])
    al_sum = align_cross_tokenizer_anchors(
        spans_a, spans_b, donor_a_reprs=ra, donor_b_reprs=rb, pooling="sum"
    )
    assert al_sum.aligned_a is not None
    np.testing.assert_allclose(al_sum.aligned_a, [[4.0, 6.0]])
    al_last = align_cross_tokenizer_anchors(
        spans_a, spans_b, donor_a_reprs=ra, donor_b_reprs=rb, pooling="last"
    )
    assert al_last.aligned_a is not None
    np.testing.assert_allclose(al_last.aligned_a, [[3.0, 4.0]])


# --------------------------------------------------------------------------- ground_donors


class TestGroundDonors:
    def test_ranks_true_signal_donor_above_noise_and_random_control(self) -> None:
        rng = np.random.default_rng(7)
        n = 60
        h_signal = rng.standard_normal((n, 10))
        true_w = rng.standard_normal((10, 2))
        y = h_signal @ true_w + 0.05 * rng.standard_normal((n, 2))

        h_noise_1 = rng.standard_normal((n, 10))
        h_noise_2 = rng.standard_normal((n, 80))  # d > N Woodbury dual branch

        res = ground_donors(
            {
                "donor_a": {"layer_0": h_noise_1, "layer_2": h_signal},
                "donor_b": {"layer_0": h_noise_2},
            },
            y,
            seed=42,
        )
        assert isinstance(res, GroundingReport)
        assert res.verdict == "signal_grounded"
        assert res.best_donor == "donor_a"
        assert res.best_layer == "layer_2"
        assert res.epistemic_tag == "local-slice-activated"

        top = res.rankings[0]
        assert top.donor_name == "donor_a"
        assert top.layer_name == "layer_2"
        assert top.beats_random_control is True
        assert top.loo_r2 > 0.9
        assert top.loo_r2_improvement > 0.8
        assert top.null_r2_floor >= 0.0
        for other in res.rankings[1:]:
            assert other.beats_random_control is False

        # Determinism
        res2 = ground_donors(
            {
                "donor_a": {"layer_0": h_noise_1, "layer_2": h_signal},
                "donor_b": {"layer_0": h_noise_2},
            },
            y,
            seed=42,
        )
        assert res.digest == res2.digest
        assert canonical_dumps(res.to_json())

    def test_flags_no_donor_carries_signal_on_pure_noise(self) -> None:
        rng = np.random.default_rng(101)
        n = 50
        y = rng.standard_normal((n,))
        res = ground_donors(
            {
                "donor_a": {"l0": rng.standard_normal((n, 12))},
                "donor_b": {"l0": rng.standard_normal((n, 40))},
            },
            y,
            seed=11,
        )
        assert res.verdict == "no_donor_carries_signal"
        assert res.best_donor is None
        assert res.best_layer is None
        assert all(not r.beats_random_control for r in res.rankings)

    def test_ground_donors_rejects_hostile_inputs(self) -> None:
        x = np.ones((10, 4), dtype=np.float64)
        y = np.arange(10, dtype=np.float64)
        with pytest.raises(DonorError):
            ground_donors({}, y)
        with pytest.raises(DonorError):
            ground_donors({"a": {}}, y)
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": np.ones((10, 4), dtype=bool)}}, y)
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": np.full((10, 4), np.nan)}}, y)
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": np.full((10, 4), np.inf)}}, y)
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": x}}, np.array([10**400] * 10, dtype=object))
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": x}}, y, seed=True)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            ground_donors({"a": {"l0": x}}, np.ones((8,)))  # row mismatch


# ------------------------------------------------------------- align_cross_tokenizer_anchors


class TestCrossTokenizerAlignment:
    def test_minimal_shared_byte_span_anchors_and_pooling(self) -> None:
        # Subword split: A splits [0,13) into [0,5)+[5,13), B keeps [0,13)
        # Staggered split: A has [14,18)+[18,24), B has [14,20)+[20,24) -> shared [14,24)
        spans_a = [(0, 5), (5, 13), (14, 18), (18, 24)]
        spans_b = [(0, 13), (14, 20), (20, 24)]
        repr_a = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0], [20.0, 4.0]], dtype=np.float64)
        repr_b = np.array([[5.0, 6.0, 7.0], [1.0, 1.0, 1.0], [3.0, 5.0, 7.0]], dtype=np.float64)

        aligned = align_cross_tokenizer_anchors(
            spans_a,
            spans_b,
            donor_a_reprs=repr_a,
            donor_b_reprs=repr_b,
            pooling="mean",
        )
        assert isinstance(aligned, CrossTokenizerAlignment)
        assert len(aligned.anchors) == 2
        assert aligned.anchors[0].byte_span == (0, 13)
        assert aligned.anchors[0].donor_a_indices == (0, 1)
        assert aligned.anchors[0].donor_b_indices == (0,)
        assert aligned.anchors[1].byte_span == (14, 24)
        assert aligned.anchors[1].donor_a_indices == (2, 3)
        assert aligned.anchors[1].donor_b_indices == (1, 2)

        assert aligned.aligned_a is not None
        assert aligned.aligned_b is not None
        np.testing.assert_allclose(aligned.aligned_a, [[2.0, 3.0], [15.0, 2.0]])
        np.testing.assert_allclose(aligned.aligned_b, [[5.0, 6.0, 7.0], [2.0, 3.0, 4.0]])

    def test_explicit_word_boundaries_alignment(self) -> None:
        spans_a = [(0, 2), (2, 5), (6, 10)]
        spans_b = [(0, 5), (6, 8), (8, 10)]
        plan = align_cross_tokenizer_anchors(spans_a, spans_b, word_boundaries=[(0, 5), (6, 10)])
        assert [a.byte_span for a in plan.anchors] == [(0, 5), (6, 10)]
        assert plan.anchors[0].donor_a_indices == (0, 1)
        assert plan.anchors[0].donor_b_indices == (0,)
        assert plan.anchors[1].donor_a_indices == (2,)
        assert plan.anchors[1].donor_b_indices == (1, 2)

    def test_alignment_rejects_invalid_spans(self) -> None:
        with pytest.raises(DonorError):
            align_cross_tokenizer_anchors([], [(0, 5)])
        with pytest.raises(DonorError):
            align_cross_tokenizer_anchors([(5, 2)], [(0, 5)])
        with pytest.raises(DonorError):
            align_cross_tokenizer_anchors([(0, 5), (3, 7)], [(0, 7)])  # overlapping
        with pytest.raises(DonorError):
            align_cross_tokenizer_anchors([(False, True)], [(0, 1)])  # type: ignore[list-item]
        with pytest.raises(DonorError):
            align_cross_tokenizer_anchors([(0, 3)], [(5, 8)])  # no shared anchor


# --------------------------------------------------------------------------- compare_donors


class TestCompareDonors:
    def test_cka_vs_direct_transfer_decoupling_theorem5(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.standard_normal((40, 8))

        # 1. Isotropic scaling: Y = 10 * X -> CKA == 1.0, unaligned direct MSE huge!
        rep_scale = compare_donors({"a": x, "b": 10.0 * x})
        assert isinstance(rep_scale, ComparativeDissectionReport)
        pw = rep_scale.pairwise[0]
        assert math.isclose(pw.debiased_cka, 1.0, abs_tol=1e-10)
        assert pw.direct_transfer_mse > 10.0
        assert pw.cka_direct_transfer_decoupling_warning is True
        assert math.isclose(pw.scaled_procrustes_scale, 10.0, rel_tol=1e-10)
        assert pw.scaled_procrustes_mse < 1e-20
        assert rep_scale.warnings

        # 2. Sign flip: Y = -X -> CKA == 1.0, direct_rel_error == 2.0, Procrustes MSE == 0!
        rep_flip = compare_donors({"a": x, "b": -x})
        pw_flip = rep_flip.pairwise[0]
        assert math.isclose(pw_flip.debiased_cka, 1.0, abs_tol=1e-10)
        assert math.isclose(pw_flip.direct_transfer_rel_error, 2.0, rel_tol=1e-10)
        assert pw_flip.cka_direct_transfer_decoupling_warning is True
        assert pw_flip.procrustes_residual_mse < 1e-20

        # 3. Identical: Y = X -> CKA == 1.0, direct MSE == 0, NO decoupling warning!
        rep_id = compare_donors({"a": x, "b": x})
        pw_id = rep_id.pairwise[0]
        assert math.isclose(pw_id.debiased_cka, 1.0, abs_tol=1e-10)
        assert pw_id.direct_transfer_mse == 0.0
        assert pw_id.cka_direct_transfer_decoupling_warning is False

    def test_complementary_redundant_and_conflicting_capabilities(self) -> None:
        rng = np.random.default_rng(2026)
        n = 80
        z1 = rng.standard_normal((n, 6))
        z2 = rng.standard_normal((n, 6))
        q, _ = np.linalg.qr(rng.standard_normal((6, 6)))

        # Donor A sees z1 + shared s; Donor B sees z2 + rotated s
        s = rng.standard_normal((n, 6))
        h_a = np.concatenate([z1, s], axis=1)  # (80, 12)
        h_b = np.concatenate([z2, s @ q], axis=1)  # (80, 12)

        w1 = rng.standard_normal((6,))
        w2 = rng.standard_normal((6,))
        ws = rng.standard_normal((6,))

        y_comp = z1 @ w1 + z2 @ w2  # needs BOTH donors -> complementary_safe_to_graft
        y_red = s @ ws  # present in BOTH donors -> redundant
        y_conf_a = s @ ws  # opposing per-donor targets -> conflicting_route_via_moe_or_branch
        y_conf_b = -(s @ ws)

        rep = compare_donors(
            {"donor_a": h_a, "donor_b": h_b},
            probe_targets={
                "cap_complementary": y_comp,
                "cap_redundant": y_red,
                "cap_conflicting": {"donor_a": y_conf_a, "donor_b": y_conf_b},
            },
        )
        assert rep.epistemic_tag == "local-slice-activated"
        assert "end-to-end-verified" not in rep.to_json().values()

        caps = {c.name: c for c in rep.capabilities}
        assert caps["cap_complementary"].classification == "complementary_safe_to_graft"
        assert caps["cap_complementary"].marginal_info_gain["donor_a"] > 0.2
        assert caps["cap_complementary"].marginal_info_gain["donor_b"] > 0.2

        assert caps["cap_redundant"].classification == "redundant"
        assert caps["cap_redundant"].marginal_info_gain["donor_a"] < 0.05
        assert caps["cap_redundant"].marginal_info_gain["donor_b"] < 0.05

        assert caps["cap_conflicting"].classification == "conflicting_route_via_moe_or_branch"
        expected_conflict = multi_target_bayes_conflict([0.5, 0.5], np.stack([y_conf_a, y_conf_b]))
        assert math.isclose(
            caps["cap_conflicting"].bayes_conflict_floor, expected_conflict, rel_tol=1e-12
        )

    def test_markdown_sanitization_and_bounds(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.standard_normal((20, 4))
        hostile_a = "donor\x1b[31m|evil`\n\u202e"
        hostile_b = "donor_b"
        rep = compare_donors(
            {hostile_a: x, hostile_b: 5.0 * x},
            probe_targets={"cap|1\n`": x[:, 0]},
        )
        md = rep.to_markdown(max_chars=400)
        assert len(md) <= 400
        assert "\x1b" not in md
        assert "\u202e" not in md
        assert "local-slice-activated" in md
        assert "end-to-end-verified" not in md
        assert canonical_dumps(rep.to_json())
        # Zero-char bound
        assert rep.to_markdown(max_chars=0) == ""

    def test_compare_donors_handles_different_dims_and_rejects_bad_inputs(self) -> None:
        rng = np.random.default_rng(9)
        a = rng.standard_normal((24, 4))
        b = rng.standard_normal((24, 10))
        rep = compare_donors({"a": a, "b": b})
        assert len(rep.pairwise) == 1
        assert len(rep.pairwise[0].principal_angles) == 4

        with pytest.raises(DonorError):
            compare_donors({"only_one": a})
        with pytest.raises(DonorError):
            compare_donors({"a": rng.standard_normal((3, 4)), "b": rng.standard_normal((3, 4))})
        with pytest.raises(DonorError):
            compare_donors({"a": a, "b": rng.standard_normal((20, 4))})
        with pytest.raises(DonorError):
            compare_donors({"a": a, "b": np.full((24, 4), np.nan)})
        with pytest.raises(DonorError):
            compare_donors({"a": a, "b": np.ones((24, 4), dtype=bool)})
        with pytest.raises(DonorError):
            compare_donors({"a": a, "b": a + 1j * a})


# ------------------------------------------------------------------ Adversarial regression suite


class TestDissectRegressions:
    def test_virtual_circuit_extreme_scale_overflow_underflow_and_cancellation(
        self, tmp_path: Path
    ) -> None:
        """Finding 4: integer exponent tracking prevents 0*inf=NaN, overflow inf, & underflow."""
        # 1. Rank-1 1e200*1e200 -> sv[0] overflows to None (not inf), sv[1] == 0.0 (not NaN)
        r1 = torch.zeros((4, 4), dtype=torch.float64)
        r1[0, 0] = 1e200
        # 2. Cancelling extreme scales: 1e200 * 1e-200 -> exact O(1) singular values!
        a_hi = torch.eye(4, dtype=torch.float64) * 1e200
        b_lo = torch.eye(4, dtype=torch.float64) * 1e-200
        # 3. Underflowing extreme scales: 1e-200 * 1e-200 -> clean 0.0, exact erank/PR
        u_lo = torch.eye(4, dtype=torch.float64) * 1e-200

        p = _write_st(
            tmp_path / "vc_extreme.safetensors",
            {"r1": r1, "a_hi": a_hi, "b_lo": b_lo, "u_lo": u_lo},
        )
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            rep = dissect_static_circuits(
                donor,
                circuits=(
                    VirtualCircuitSpec(
                        name="overflow_rank1", kind="qk", left_tensor="r1", right_tensor="r1"
                    ),
                    VirtualCircuitSpec(
                        name="cancel", kind="ov", left_tensor="a_hi", right_tensor="b_lo"
                    ),
                    VirtualCircuitSpec(
                        name="underflow", kind="mla", left_tensor="u_lo", right_tensor="u_lo"
                    ),
                ),
                schur_tensors=(),
            )
            assert donor.resident_bytes() == 0

        by_name = {c.name: c for c in rep.circuits}

        ovf = by_name["overflow_rank1"]
        assert ovf.spectral_norm is None
        assert ovf.singular_values[0] is None
        assert all(v == 0.0 for v in ovf.singular_values[1:])
        assert ovf.effective_rank is not None
        assert math.isclose(ovf.effective_rank, 1.0, abs_tol=1e-9)
        assert ovf.participation_ratio is not None
        assert math.isclose(ovf.participation_ratio, 1.0, abs_tol=1e-9)

        can = by_name["cancel"]
        assert can.spectral_norm is not None
        assert math.isclose(can.spectral_norm, 1.0, rel_tol=1e-12)
        np.testing.assert_allclose(can.singular_values, [1.0, 1.0, 1.0, 1.0], rtol=1e-12)

        und = by_name["underflow"]
        assert und.spectral_norm == 0.0
        assert all(v == 0.0 for v in und.singular_values)
        assert und.effective_rank is not None
        assert math.isclose(und.effective_rank, 4.0, rel_tol=1e-9)
        assert und.participation_ratio is not None
        assert math.isclose(und.participation_ratio, 4.0, rel_tol=1e-9)

        # Strict JSON compliance (no NaN or Infinity anywhere)
        payload = json.dumps(rep.to_json(), allow_nan=False)
        assert payload
        assert canonical_dumps(rep.to_json())
        assert "overflow" in rep.to_markdown()

    def test_cheeger_extreme_1e308_and_1e_minus_308_weights(self) -> None:
        """Finding 5: cheeger_spectral_conductance stays finite at 1e308 and 1e-308."""
        for scale in (1e308, 1e-308):
            adj = np.zeros((6, 6), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    if i != j:
                        adj[i, j] = scale
                        adj[i + 3, j + 3] = scale
            adj[0, 3] = adj[3, 0] = 0.02 * scale

            res = cheeger_spectral_conductance(adj)
            assert math.isfinite(res.lambda_2)
            assert math.isfinite(res.lambda_max)
            assert math.isfinite(res.sweep_conductance)
            assert 0.0 < res.lambda_2 < 0.05
            phi = res.sweep_conductance
            assert 0.5 * phi * phi <= res.lambda_2 + 1e-12
            assert res.lambda_2 <= res.easy_cheeger_rayleigh + 1e-12
            assert res.easy_cheeger_rayleigh <= 2.0 * phi + 1e-12
            assert res.is_modular is True
            assert json.dumps(res.to_json(), allow_nan=False)

    def test_moe_geometry_extreme_scales_and_antiparallel_router_rows(self, tmp_path: Path) -> None:
        """Finding 6: extreme-scale routers aren't dead; anti-parallel rows aren't duplicates."""
        base_r = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],  # anti-parallel to row 0 (cos = -1.0) -> NOT duplicate!
                [2.0, 0.0, 0.0, 0.0],  # parallel to row 0 (cos = +1.0) -> IS duplicate!
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        p = _write_st(
            tmp_path / "moe_ext.safetensors",
            {
                "r_hi": base_r * 1e200,
                "r_lo": base_r * 1e-200,
                "e0": torch.eye(4, dtype=torch.float64) * 1e308,
                "e1": torch.eye(4, dtype=torch.float64) * 1e308,
            },
        )
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            rep = dissect_static_circuits(
                donor,
                schur_tensors=(),
                moe_specs=(
                    MoEGeometrySpec(
                        name="hi", router_name="r_hi", expert_tensors={0: "e0", 1: "e1"}
                    ),
                    MoEGeometrySpec(name="lo", router_name="r_lo"),
                ),
            )
            assert donor.resident_bytes() == 0

        for m in rep.moe_geometry:
            assert m.dead_router_rows == ()
            assert (0, 2) in m.near_duplicate_router_pairs
            assert (0, 1) not in m.near_duplicate_router_pairs
            assert (1, 2) not in m.near_duplicate_router_pairs
        assert rep.moe_geometry[0].dead_experts == ()
        assert json.dumps(rep.to_json(), allow_nan=False)

    def test_scaled_procrustes_extreme_scales_and_safe_norm_guards(self) -> None:
        """Finding 7: scaled Procrustes stays exact at 1e200 and 1e-200; safe norm guards inf."""
        assert _safe_fro_norm(np.array([np.inf, 1.0])) == math.inf
        assert _safe_mean_sq(np.array([np.inf, 1.0])) == math.inf

        rng = np.random.default_rng(12)
        x = rng.standard_normal((24, 6))
        q, _ = np.linalg.qr(rng.standard_normal((6, 6)))

        for scale in (1e200, 1e-200):
            a = x * scale
            b = (x @ q) * (10.0 * scale)
            rep = compare_donors({"a": a, "b": b})
            pw = rep.pairwise[0]
            assert math.isfinite(pw.scaled_procrustes_scale)
            assert math.isclose(pw.scaled_procrustes_scale, 10.0, rel_tol=1e-10)
            assert math.isfinite(pw.scaled_procrustes_rel_error)
            assert pw.scaled_procrustes_rel_error < 1e-12
            assert math.isclose(pw.debiased_cka, 1.0, abs_tol=1e-10)
            assert canonical_dumps(rep.to_json())

    def test_compare_donors_donor_predictions_shape_and_key_validation(self) -> None:
        """Findings 8 & 15: strict shape and key validation on donor_predictions."""
        rng = np.random.default_rng(19)
        x = rng.standard_normal((20, 4))
        y1 = rng.standard_normal((20, 1))
        y2 = rng.standard_normal((20, 2))

        # donor_predictions provided when probe_targets is None -> DonorError
        with pytest.raises(DonorError) as exc1:
            compare_donors(
                {"a": x, "b": x}, probe_targets=None, donor_predictions={"c": {"a": y1, "b": y1}}
            )
        assert exc1.value.code == "donor.invalid"

        # Unknown capability key in donor_predictions -> DonorError
        with pytest.raises(DonorError) as exc2:
            compare_donors(
                {"a": x, "b": x},
                probe_targets={"cap_real": y1},
                donor_predictions={"cap_typo": {"a": y1, "b": y1}},
            )
        assert exc2.value.code == "donor.invalid"

        # Unknown donor name in donor_predictions -> DonorError
        with pytest.raises(DonorError) as exc3:
            compare_donors(
                {"a": x, "b": x},
                probe_targets={"cap_real": y1},
                donor_predictions={"cap_real": {"a": y1, "ghost": y1}},
            )
        assert exc3.value.code == "donor.invalid"

        # Mismatched prediction column count between donors -> DonorError (not ValueError)
        with pytest.raises(DonorError) as exc4:
            compare_donors(
                {"a": x, "b": x},
                probe_targets={"cap_real": y1},
                donor_predictions={"cap_real": {"a": y1, "b": y2}},
            )
        assert exc4.value.code == "donor.invalid"

        # Predictions both (N, 2) while target is (N, 1) -> DonorError
        with pytest.raises(DonorError) as exc5:
            compare_donors(
                {"a": x, "b": x},
                probe_targets={"cap_real": y1},
                donor_predictions={"cap_real": {"a": y2, "b": y2}},
            )
        assert exc5.value.code == "donor.invalid"

    def test_static_dissection_finite_log_amplification_and_json_allow_nan_false(
        self, tmp_path: Path
    ) -> None:
        """Finding 9: finite log_residual_amplification_bound & None overflow for JSON safety."""
        p = _write_st(
            tmp_path / "amp_overflow.safetensors",
            {
                "w0": torch.eye(4, dtype=torch.float64) * 1e200,
                "w1": torch.eye(4, dtype=torch.float64) * 1e200,
                "huge": torch.full((4, 4), 1e308, dtype=torch.float64),
            },
        )
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            rep = dissect_static_circuits(
                donor,
                schur_tensors=("w0", "w1", "huge"),
                layer_groups=(("w0", "w1"), ("huge",)),
            )
            assert donor.resident_bytes() == 0

        # Group 0: w0*w1 ~ 1e400 (log_beta ~ 921); Group 1: huge ~ 4e308 (log_beta ~ 710)
        assert math.isfinite(rep.log_residual_amplification_bound)
        assert rep.log_residual_amplification_bound > 1600.0
        assert rep.residual_amplification_upper is None

        sb_huge = next(s for s in rep.schur_bounds if s.name == "huge")
        assert sb_huge.l1_induced is None
        assert sb_huge.schur_spectral_upper is None
        assert sb_huge.spectral_upper is None

        # Must serialize cleanly with strict RFC 8259 allow_nan=False!
        raw_json = json.dumps(rep.to_json(), allow_nan=False)
        parsed = json.loads(raw_json)
        assert parsed["residual_amplification_upper"] is None
        assert math.isfinite(parsed["log_residual_amplification_bound"])
        assert canonical_dumps(rep.to_json())
        assert "overflow" in rep.to_markdown()

    def test_multicolumn_per_donor_targets_normalized_bayes_conflict(self) -> None:
        """Finding 10: per-column centering prevents column offsets from masking conflict."""
        rng = np.random.default_rng(33)
        n = 40
        x = rng.standard_normal((n, 6))
        sig = x[:, :2]
        # Huge per-column offsets (+1e4, -1e4), opposing zero-mean signals (+sig vs -sig)
        offsets = np.array([[1e4, -1e4]], dtype=np.float64)
        y_a = offsets + sig
        y_b = offsets - sig

        rep = compare_donors(
            {"a": x, "b": x},
            probe_targets={"multi_conf": {"a": y_a, "b": y_b}},
        )
        cap = rep.capabilities[0]
        assert cap.classification == "conflicting_route_via_moe_or_branch"
        assert cap.normalized_bayes_conflict > 0.9

    def test_scalar_0d_donor_tensor_rejected_cleanly(self, tmp_path: Path) -> None:
        """Finding 12: 0-D scalar donor tensor raises DonorError(shape_mismatch), not IndexError."""
        p = _write_st(
            tmp_path / "scalar.safetensors", {"s": torch.tensor(3.14, dtype=torch.float64)}
        )
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            with pytest.raises(DonorError) as exc1:
                dissect_static_circuits(donor, schur_tensors=("s",))
            assert exc1.value.code == "donor.shape_mismatch"
            assert donor.resident_bytes() == 0

            with pytest.raises(DonorError) as exc2:
                dissect_static_circuits(
                    donor,
                    circuits=(VirtualCircuitSpec(name="sc", kind="linear", left_tensor="s"),),
                    schur_tensors=(),
                )
            assert exc2.value.code == "donor.shape_mismatch"
            assert donor.resident_bytes() == 0

    def test_three_donors_with_duplicate_still_complementary(self) -> None:
        """Finding 13: duplicating one complementary donor must not flip verdict to redundant."""
        rng = np.random.default_rng(2027)
        n = 80
        z1 = rng.standard_normal((n, 5))
        z2 = rng.standard_normal((n, 5))
        w1 = rng.standard_normal((5,))
        w2 = rng.standard_normal((5,))
        y = z1 @ w1 + z2 @ w2

        rep = compare_donors(
            {"a": z1, "a_dup": z1.copy(), "b": z2},
            probe_targets={
                "shared_comp": y,
                "per_donor_comp": {"a": y, "a_dup": y, "b": y},
            },
        )
        caps = {c.name: c for c in rep.capabilities}
        assert caps["shared_comp"].classification == "complementary_safe_to_graft"
        assert caps["shared_comp"].marginal_info_gain["a"] < 0.05
        assert caps["shared_comp"].marginal_info_gain["a_dup"] < 0.05
        assert caps["shared_comp"].marginal_info_gain["b"] > 0.2
        assert caps["per_donor_comp"].classification == "complementary_safe_to_graft"

    def test_overflow_safe_means_on_1e308_arrays(self) -> None:
        """Finding 14: 1e308 arrays must not overflow np.mean in CKA, grounding, or pooling."""
        rng = np.random.default_rng(51)
        x_base = rng.choice([-1.0, 1.0], size=(24, 4))
        x_huge = x_base * 1e308
        rep = compare_donors({"a": x_huge, "b": -x_huge})
        pw = rep.pairwise[0]
        assert math.isclose(pw.debiased_cka, 1.0, abs_tol=1e-10)
        assert math.isclose(pw.direct_transfer_rel_error, 2.0, rel_tol=1e-10)
        assert pw.procrustes_rel_error < 1e-12

        # Grounding on constant 1e308 target -> target_variance == 0.0, zero RuntimeWarning
        g = ground_donors({"a": {"l0": rng.standard_normal((24, 4))}}, np.full((24,), 1e308))
        assert g.target_variance == 0.0
        assert g.verdict == "no_donor_carries_signal"

        # Cross-tokenizer mean pooling on 1e308 token representations
        ra = np.full((2, 3), 1e308, dtype=np.float64)
        rb = np.full((1, 3), 1e308, dtype=np.float64)
        al = align_cross_tokenizer_anchors(
            [(0, 4), (4, 8)], [(0, 8)], donor_a_reprs=ra, donor_b_reprs=rb, pooling="mean"
        )
        assert al.aligned_a is not None
        assert bool(np.all(np.isfinite(al.aligned_a)))
        np.testing.assert_allclose(al.aligned_a, np.full((1, 3), 1e308), rtol=1e-12)

    def test_cross_tokenizer_alignment_post_init_validation(self) -> None:
        """Finding 19: CrossTokenizerAlignment and AlignedAnchor reject empty/invalid fields."""
        anc = AlignedAnchor(byte_span=(0, 4), donor_a_indices=(0,), donor_b_indices=(0,))

        with pytest.raises(DonorError):
            CrossTokenizerAlignment(anchors=(), pooling="mean")
        with pytest.raises(DonorError):
            CrossTokenizerAlignment(anchors=(anc,), pooling="median")  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            CrossTokenizerAlignment(anchors=("not-an-anchor",), pooling="mean")  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            CrossTokenizerAlignment(
                anchors=(anc,), pooling="mean", aligned_a=np.ones((1, 2)), aligned_b=None
            )
        with pytest.raises(DonorError):
            CrossTokenizerAlignment(
                anchors=(anc,),
                pooling="mean",
                aligned_a=np.ones((2, 2)),
                aligned_b=np.ones((1, 2)),
            )
        with pytest.raises(DonorError):
            AlignedAnchor(byte_span=(5, 2), donor_a_indices=(0,), donor_b_indices=(0,))
        with pytest.raises(DonorError):
            AlignedAnchor(byte_span=(0, 4), donor_a_indices=(), donor_b_indices=(0,))


class TestRound2OverflowAndGeometryRegressions:
    def test_compare_donors_pairwise_extreme_scales_strict_json_and_markdown(self) -> None:
        """Round 2 HIGH 1: pairwise metrics use _ldexp_or_none, never emit inf."""
        rng = np.random.default_rng(2028)
        base = rng.standard_normal((24, 4))
        cases = [
            ("tiny_vs_huge", base * 1e-200, base * 1e200),
            ("huge_vs_tiny", base * 1e200, base * 1e-200),
            ("huge_vs_10x_huge", base * 1e200, base * 1e201),
            ("zero_vs_huge", np.zeros_like(base), base * 1e200),
        ]
        for label, xa, xb in cases:
            rep = compare_donors({"a": xa, "b": xb})
            pw = rep.pairwise[0]
            raw_json = json.dumps(rep.to_json(), allow_nan=False)
            assert json.loads(raw_json)["pairwise"][0]["donor_a"] == "a"
            assert canonical_dumps(rep.to_json())
            md = rep.to_markdown()
            assert "# Cross-Family Comparative Dissection" in md

            assert pw.direct_transfer_mse is None, label
            assert pw.procrustes_residual_mse is None, label
            assert math.isfinite(pw.direct_transfer_rel_error), label
            assert math.isfinite(pw.procrustes_rel_error), label
            assert math.isfinite(pw.scaled_procrustes_rel_error), label

            if label == "tiny_vs_huge":
                assert pw.scaled_procrustes_scale is None
                assert pw.cka_direct_transfer_decoupling_warning is True
                assert pw.decoupling_note is not None
                assert "optimal_scale=overflow" in pw.decoupling_note
                assert "overflow" in md
                assert pw.scaled_procrustes_rel_error < 1e-12
            elif label == "huge_vs_tiny":
                assert pw.scaled_procrustes_scale == 0.0
                assert pw.scaled_procrustes_mse == 0.0
                assert pw.scaled_procrustes_rel_error < 1e-12
            elif label == "huge_vs_10x_huge":
                assert pw.scaled_procrustes_scale is not None
                assert math.isclose(pw.scaled_procrustes_scale, 10.0, rel_tol=1e-10)
                assert pw.scaled_procrustes_rel_error < 1e-12
                assert pw.cka_direct_transfer_decoupling_warning is True
            elif label == "zero_vs_huge":
                assert pw.scaled_procrustes_scale == 1.0
                assert pw.scaled_procrustes_mse is None
                assert math.isclose(pw.direct_transfer_rel_error, 1.0, rel_tol=1e-12)
                assert math.isclose(pw.scaled_procrustes_rel_error, 1.0, rel_tol=1e-12)

    def test_compare_donors_bayes_conflict_extreme_scales_strict_json(self) -> None:
        """Round 2 HIGH 2: power-of-2 rescaled Bayes conflict stays warning-free and strict-JSON."""
        rng = np.random.default_rng(2029)
        n = 40
        x = rng.standard_normal((n, 5))
        sig = x[:, 0] - float(np.mean(x[:, 0]))

        # 1. Opposing +-1e200 per-donor targets (equal weights AND unequal weights)
        for weights in (None, [0.7, 0.3]):
            rep = compare_donors(
                {"a": x, "b": x},
                probe_targets={"opposing_huge": {"a": sig * 1e200, "b": -sig * 1e200}},
                conflict_weights=weights,
            )
            cap = rep.capabilities[0]
            assert cap.classification == "conflicting_route_via_moe_or_branch"
            assert cap.bayes_conflict_floor is None
            assert cap.normalized_bayes_conflict is not None
            assert math.isfinite(cap.normalized_bayes_conflict)
            assert cap.normalized_bayes_conflict > 0.8
            raw = json.dumps(rep.to_json(), allow_nan=False)
            parsed = json.loads(raw)
            assert parsed["capabilities"][0]["bayes_conflict_floor"] is None
            assert canonical_dumps(rep.to_json())
            md = rep.to_markdown()
            assert "overflow" in md

        # 2. Shared O(1) target with +-1e200 explicit donor_predictions
        rep_shared = compare_donors(
            {"a": x, "b": x},
            probe_targets={"shared_o1": sig},
            donor_predictions={"shared_o1": {"a": sig * 1e200, "b": -sig * 1e200}},
        )
        cap_s = rep_shared.capabilities[0]
        assert cap_s.classification == "conflicting_route_via_moe_or_branch"
        assert cap_s.bayes_conflict_floor is None
        assert cap_s.normalized_bayes_conflict is None
        raw_s = json.dumps(rep_shared.to_json(), allow_nan=False)
        parsed_s = json.loads(raw_s)
        assert parsed_s["capabilities"][0]["bayes_conflict_floor"] is None
        assert parsed_s["capabilities"][0]["normalized_bayes_conflict"] is None
        assert canonical_dumps(rep_shared.to_json())
        assert "overflow" in rep_shared.to_markdown()

    def test_moe_geometry_outlier_1e200_vs_four_1e_200_log_norm_and_cosines(
        self, tmp_path: Path
    ) -> None:
        """Round 2 MEDIUM 3: 1 outlier at 1e200 + 4 at 1e-200 stay alive with valid cosines."""
        # 5 orthonormal basis directions in R^6: row 0 scaled by 1e200, rows 1..4 scaled by 1e-200.
        eye5 = torch.eye(5, 6, dtype=torch.float64)
        router = eye5.clone()
        router[0] *= 1e200
        router[1:] *= 1e-200
        # Make rows 3 and 4 parallel (cosine == 1.0) at 1e-200 scale to verify cosine accuracy!
        router[4] = router[3].clone()

        tensors: dict[str, torch.Tensor] = {"moe.router": router}
        for eid in range(5):
            scale = 1e200 if eid == 0 else 1e-200
            mat = torch.zeros((6, 4), dtype=torch.float64)
            mat[eid, 0] = scale
            mat[(eid + 1) % 6, 1] = scale
            tensors[f"moe.e{eid}"] = mat

        p = _write_st(tmp_path / "moe_outlier.safetensors", tensors)
        with donor_mod.open(p, budget_bytes=1024 * 1024) as donor:
            rep = dissect_static_circuits(
                donor,
                schur_tensors=(),
                moe_specs=(
                    MoEGeometrySpec(
                        name="moe_outlier",
                        router_name="moe.router",
                        expert_tensors={eid: f"moe.e{eid}" for eid in range(5)},
                        duplicate_cosine_threshold=0.98,
                        dead_norm_ratio=1e-3,
                    ),
                ),
            )
            assert donor.resident_bytes() == 0

        moe = rep.moe_geometry[0]
        assert moe.dead_experts == ()
        assert moe.dead_router_rows == ()
        assert moe.near_duplicate_router_pairs == ((3, 4),)
        assert moe.max_off_diag_router_cosine is not None
        assert math.isclose(moe.max_off_diag_router_cosine, 1.0, rel_tol=1e-12)
        assert moe.mean_off_diag_router_cosine is not None
        # 10 off-diagonal pairs: (3, 4) has cosine 1.0, the other 9 are orthogonal (0.0) -> mean 0.1
        assert math.isclose(moe.mean_off_diag_router_cosine, 0.1, abs_tol=1e-12)
        assert len(moe.expert_pair_angles) == 10
        assert json.dumps(rep.to_json(), allow_nan=False)
        assert rep.to_markdown()

    def test_cross_tokenizer_sum_pooling_overflow_raises_donor_error(self) -> None:
        """Round 2 LOW 4: pooling='sum' on 1e308 tokens raises DonorError(donor.overflow)."""
        ra = np.full((2, 3), 1e308, dtype=np.float64)
        rb = np.full((1, 3), 1.0, dtype=np.float64)
        with pytest.raises(DonorError) as exc_pos:
            align_cross_tokenizer_anchors(
                [(0, 4), (4, 8)],
                [(0, 8)],
                donor_a_reprs=ra,
                donor_b_reprs=rb,
                pooling="sum",
            )
        assert exc_pos.value.code == "donor.overflow"

        # Mixed signs that hit inf - inf -> nan must also raise cleanly without RuntimeWarning
        ra_mix = np.array(
            [[1e308, 1.0], [1e308, 1.0], [-1e308, 1.0], [-1e308, 1.0]], dtype=np.float64
        )
        rb_mix = np.ones((1, 2), dtype=np.float64)
        with pytest.raises(DonorError) as exc_mix:
            align_cross_tokenizer_anchors(
                [(0, 1), (1, 2), (2, 3), (3, 4)],
                [(0, 4)],
                donor_a_reprs=ra_mix,
                donor_b_reprs=rb_mix,
                pooling="sum",
            )
        assert exc_mix.value.code == "donor.overflow"

    def test_ground_donors_overflowed_target_variance_is_none_and_strict_json(self) -> None:
        """Audit check: GroundingReport never emits inf on overflowed variance or 1e155 targets."""
        rng = np.random.default_rng(2030)
        x = rng.standard_normal((24, 3))
        y_huge = (x[:, 0] * 2.0 - x[:, 1]) * 1e155
        with pytest.raises(DonorError) as exc:
            ground_donors({"d0": {"l0": x}}, y_huge, lambdas=[1e-6])
        assert exc.value.code == "donor.ground_failed"

        # If target_variance overflows while fits stay finite, None preserves strict JSON.
        rep = GroundingReport(
            verdict="no_donor_carries_signal",
            best_donor=None,
            best_layer=None,
            n_samples=24,
            n_targets=1,
            target_variance=None,
            rankings=(),
        )
        raw = json.dumps(rep.to_json(), allow_nan=False)
        assert json.loads(raw)["target_variance"] is None
        assert canonical_dumps(rep.to_json())
