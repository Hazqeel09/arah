"""Comprehensive tests for v11-5: SSM, TRMP, stability, loop self-correction, carving,
lossless speculative decoding, active bottleneck diagnosis, and general mutation synthesis.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from arah.arch.diagnostics import (
    ArchitectureBottleneckReport,
    LoopSelfCorrectionReport,
    SSMStabilityReport,
    audit_loop_self_correction,
    diagnose_architecture_bottlenecks,
    ssm_stability_diagnostic,
)
from arah.arch.ops import (
    ArchitectureProposal,
    CarvingResult,
    LosslessSpeculativeDecoder,
    SpeculativeDecodeResult,
    TRMPBlock,
    TRMPTrace,
    carve_sublayers,
    propose_architecture_mutations,
)
from arah.arch.shootout import make_bert_encoder_spec, propose_better_bert_spec
from arah.arch.spec import ArchSpec, BlockSpec, DAGModule, ModalitySpec, build_module
from arah.errors import ArchError
from arah.eval.contracts import EquivarianceContract, check_contract
from arah.fb.failure_analysis import analyze_failures
from arah.tgt.profile import TargetProfile
from arah.tgt.roofline import speculative_decoding_plan
from arah.xfer.dark_fold import diagnose_readout_vs_reasoning


def _make_multimodal_dag_spec() -> ArchSpec:
    return ArchSpec(
        name="robot_dag_v11",
        modalities=(
            ModalitySpec(name="vision", input_dim=12, kind="vision"),
            ModalitySpec(name="proprio", input_dim=4, kind="proprioception"),
        ),
        nodes=(
            BlockSpec("vis_enc", "linear", ("vision",), 12, 8),
            BlockSpec("prop_enc", "linear", ("proprio",), 4, 8),
            BlockSpec("fused", "concat", ("vis_enc", "prop_enc"), 16, 16),
            BlockSpec("trunk_norm", "rmsnorm", ("fused",), 16, 16),
            BlockSpec(
                "trunk_mlp",
                "mlp",
                ("trunk_norm",),
                16,
                16,
                config={"hidden_dim": 24, "activation": "gelu"},
            ),
            BlockSpec("trunk_add", "add", ("trunk_norm", "trunk_mlp"), 16, 16),
            BlockSpec("head", "linear", ("trunk_add",), 16, 4),
        ),
        output_node="head",
    )


class TestTRMPBlock:
    def test_direct_module_and_act_halting_mechanics(self) -> None:
        torch.manual_seed(777)
        rng_before = torch.get_rng_state()
        block = TRMPBlock(
            d_model=8,
            hidden_dim=12,
            max_steps=6,
            halt_eps=1e-2,
            bias=True,
            seed=5,
            dtype=torch.float64,
        )
        rng_after = torch.get_rng_state()
        assert torch.equal(rng_before, rng_after)
        assert isinstance(block, TRMPBlock)
        assert isinstance(block, torch.nn.Module)

        # Parameter count matches analytical BlockSpec formula and is independent of max_steps
        spec_small = ArchSpec(
            name="trmp_small",
            modalities=(ModalitySpec("x", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    "t",
                    "trmp",
                    ("x",),
                    8,
                    8,
                    config={"hidden_dim": 12, "max_steps": 2, "halt_eps": 1e-2, "bias": True},
                ),
            ),
            output_node="t",
        )
        spec_deep = ArchSpec(
            name="trmp_deep",
            modalities=(ModalitySpec("x", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    "t",
                    "trmp",
                    ("x",),
                    8,
                    8,
                    config={"hidden_dim": 12, "max_steps": 12, "halt_eps": 1e-2, "bias": True},
                ),
            ),
            output_node="t",
        )
        assert spec_small.total_params() == spec_deep.total_params()
        assert sum(p.numel() for p in block.parameters()) == spec_small.total_params()

        # DAGModule builds genuine TRMPBlock and composes cleanly via forward()
        dag_mod = build_module(spec_small, seed=5, dtype=torch.float64)
        assert isinstance(dag_mod.blocks["t"], TRMPBlock)

        gen = torch.Generator().manual_seed(11)
        x3 = torch.randn((2, 5, 8), generator=gen, dtype=torch.float64)
        x2 = torch.randn((2, 8), generator=gen, dtype=torch.float64)
        y3, trace3 = block.forward_with_trace(x3)
        y2, trace2 = block.forward_with_trace(x2)
        assert y3.shape == (2, 5, 8)
        assert y2.shape == (2, 8)
        assert torch.equal(block(x3), y3)
        assert isinstance(trace3, TRMPTrace)
        assert 1 <= trace3.steps_executed <= 6
        assert len(trace3.halting_probs) == trace3.steps_executed
        assert 1.0 <= trace3.mean_steps <= float(trace3.steps_executed)
        json.dumps(trace3.to_json(), allow_nan=False)
        json.dumps(trace2.to_json(), allow_nan=False)

        # Force immediate early halting (high positive halt bias)
        with torch.no_grad():
            block.halt_proj.weight.zero_()
            block.halt_proj.bias.fill_(10.0)
        _, tr_early = block.forward_with_trace(x3)
        assert tr_early.steps_executed == 1
        assert tr_early.mean_steps == pytest.approx(1.0)
        assert tr_early.halted_early is True

        # Force full max_steps execution (strong negative halt bias)
        with torch.no_grad():
            block.halt_proj.bias.fill_(-20.0)
        _, tr_full = block.forward_with_trace(x3)
        assert tr_full.steps_executed == 6
        assert tr_full.mean_steps == pytest.approx(6.0)
        assert tr_full.halted_early is False

        # Exact ACT convex-combination weight-sum-to-1 invariant:
        # When out_proj == 0, state stays equal to x at every step, so output == x identically!
        with torch.no_grad():
            block.out_proj.weight.zero_()
            block.out_proj.bias.zero_()
            block.halt_proj.bias.fill_(-0.7)
        y_id, tr_id = block.forward_with_trace(x3)
        assert tr_id.steps_executed >= 2
        assert torch.allclose(y_id, x3, atol=1e-13, rtol=1e-13)

    def test_trmp_permutation_equivariance_with_contract(self) -> None:
        block = TRMPBlock(
            d_model=6,
            hidden_dim=10,
            max_steps=5,
            halt_eps=1e-2,
            bias=True,
            seed=23,
            dtype=torch.float64,
        )
        gen = torch.Generator().manual_seed(31)
        n_nodes = 5

        # 1. Explicit symmetric adjacency matrix: block(P X, P A P^T) == P block(X, A)
        perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
        samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(4):
            x = torch.randn((2, n_nodes, 6), generator=gen, dtype=torch.float64)
            raw_a = torch.rand((n_nodes, n_nodes), generator=gen, dtype=torch.float64)
            adj = 0.5 * (raw_a + raw_a.T)
            samples.append((x, adj))

        def _permute_in(
            pair: tuple[torch.Tensor, torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x_in, a_in = pair
            return (x_in[:, perm, :], a_in[perm][:, perm])

        def _permute_out(y_out: torch.Tensor) -> torch.Tensor:
            return y_out[:, perm, :]

        contract_adj = EquivarianceContract(
            name="trmp_node_permutation_with_adj",
            input_transform=_permute_in,
            output_transform=_permute_out,
            atol=1e-12,
            rtol=1e-12,
        )
        verdict_adj = check_contract(
            lambda pair: block(pair[0], adj=pair[1]),
            contract_adj,
            samples,
        )
        assert verdict_adj.passed is True
        assert verdict_adj.max_abs_err < 1e-12

        # 2. Mean-field all-to-all (adj=None): block(P X) == P block(X)
        x_only = [pair[0] for pair in samples]
        contract_mf = EquivarianceContract(
            name="trmp_node_permutation_mean_field",
            input_transform=lambda x_in: x_in[:, perm, :],
            output_transform=_permute_out,
            atol=1e-12,
            rtol=1e-12,
        )
        verdict_mf = check_contract(block, contract_mf, x_only)
        assert verdict_mf.passed is True
        assert verdict_mf.max_abs_err < 1e-12

    def test_trmp_validation_errors(self) -> None:
        blk = TRMPBlock(4, hidden_dim=6, max_steps=3)
        x = torch.randn(2, 3, 4)
        with pytest.raises(ArchError) as exc_adj_shape:
            blk(x, adj=torch.eye(4))
        assert exc_adj_shape.value.code == "arch.dim_mismatch"
        with pytest.raises(ArchError):
            blk(x, adj=torch.ones(3, 3, dtype=torch.bool))
        with pytest.raises(ArchError):
            blk(x, adj=torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        with pytest.raises(ArchError):
            blk(torch.randn(2, 3, 5))
        with pytest.raises(ArchError):
            TRMPBlock(0)
        with pytest.raises(ArchError):
            TRMPBlock(4, max_steps=0)
        with pytest.raises(ArchError):
            TRMPBlock(4, halt_eps=1.0)
        # LOW-15: non-finite x rejected with arch.nonfinite
        x_nan = x.clone()
        x_nan[0, 0, 0] = float("nan")
        with pytest.raises(ArchError) as exc_nan:
            blk.forward_with_trace(x_nan)
        assert exc_nan.value.code == "arch.nonfinite"
        x_inf = x.clone()
        x_inf[0, 1, 2] = float("inf")
        with pytest.raises(ArchError) as exc_inf:
            blk.forward_with_trace(x_inf)
        assert exc_inf.value.code == "arch.nonfinite"

    def test_trmp_adj_scale_invariance_extreme_magnitudes(self) -> None:
        # MEDIUM-12: adj normalization must be scale-invariant across 1e-20, 1e-200, 2e38, 1e308
        blk64 = TRMPBlock(6, hidden_dim=8, max_steps=4, seed=9, dtype=torch.float64)
        gen = torch.Generator().manual_seed(13)
        x64 = torch.randn((2, 4, 6), generator=gen, dtype=torch.float64)
        adj_base = torch.tensor(
            [
                [0.0, 1.0, 2.0, 0.0],
                [1.0, 0.0, 1.0, 1.0],
                [2.0, 1.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 0.0],  # isolated zero row
            ],
            dtype=torch.float64,
        )
        y_base = blk64(x64, adj=adj_base)
        for scale in (1e-20, 1e-200, 1e200, 1e307):
            y_scaled = blk64(x64, adj=adj_base * scale)
            assert bool(torch.isfinite(y_scaled).all().item())
            assert torch.allclose(y_scaled, y_base, atol=1e-12, rtol=1e-12)

        # Also fp32 with 2e38 (raw row sum 6e38 would overflow float32 without row_max scaling)
        blk32 = TRMPBlock(6, hidden_dim=8, max_steps=4, seed=9, dtype=torch.float32)
        x32 = x64.to(torch.float32)
        adj_f32 = torch.full((4, 4), 1.0, dtype=torch.float32)
        y32_base = blk32(x32, adj=adj_f32)
        y32_huge = blk32(x32, adj=adj_f32 * 2e38)
        y32_tiny = blk32(x32, adj=adj_f32 * 1e-20)
        assert bool(torch.isfinite(y32_huge).all().item())
        assert bool(torch.isfinite(y32_tiny).all().item())
        assert torch.allclose(y32_huge, y32_base, atol=1e-6, rtol=1e-6)
        assert torch.allclose(y32_tiny, y32_base, atol=1e-6, rtol=1e-6)

    def test_trmp_deepcopy_and_carve_sublayers_in_sequential_and_modulelist(self) -> None:
        orig = TRMPBlock(d_model=4, hidden_dim=8)
        cloned = copy.deepcopy(orig)
        assert cloned is not orig
        assert isinstance(cloned, TRMPBlock)
        assert isinstance(cloned, torch.nn.Module)
        assert cloned.d_model == 4
        assert cloned.hidden_dim == 8
        assert cloned.max_steps == orig.max_steps
        assert cloned.halt_eps == orig.halt_eps
        assert cloned.bias == orig.bias

        x32 = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(17))
        y_orig = orig(x32)
        assert torch.equal(cloned(x32), y_orig)
        with torch.no_grad():
            for p in cloned.parameters():
                p.add_(1.0)
        assert torch.equal(orig(x32), y_orig)

        trmp_zero = TRMPBlock(d_model=4, hidden_dim=8, max_steps=3, seed=1, dtype=torch.float64)
        with torch.no_grad():
            trmp_zero.out_proj.weight.zero_()
            trmp_zero.out_proj.bias.zero_()
        trmp_active = TRMPBlock(d_model=4, hidden_dim=8, max_steps=3, seed=2, dtype=torch.float64)
        x64 = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(29), dtype=torch.float64)

        seq = torch.nn.Sequential(
            OrderedDict(
                [
                    ("trmp_zero", trmp_zero),
                    ("trmp_active", trmp_active),
                ]
            )
        )
        res_seq = carve_sublayers(seq, x64, max_carve_count=1, max_output_drift=0.05)
        assert res_seq.carved_nodes == ("trmp_zero",)
        assert isinstance(res_seq.pruned_model, torch.nn.Sequential)
        assert len(res_seq.pruned_model) == 1
        assert isinstance(res_seq.pruned_model[0], TRMPBlock)
        assert res_seq.params_after < res_seq.params_before
        assert res_seq.flops_after < res_seq.flops_before
        assert res_seq.measured_output_drift <= 1e-12
        assert torch.allclose(res_seq.pruned_model(x64), seq(x64), atol=1e-12, rtol=1e-12)
        json.dumps(res_seq.to_json(), allow_nan=False)

        class _TRMPListNet(torch.nn.Module):
            def __init__(self, blocks: list[Any]) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList(blocks)

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                h = inp
                for blk in self.blocks:
                    h = blk(h)
                return h

        list_net = _TRMPListNet([copy.deepcopy(trmp_zero), copy.deepcopy(trmp_active)])
        res_list = carve_sublayers(list_net, x64, max_carve_count=1, max_output_drift=0.05)
        assert res_list.carved_nodes == ("blocks.0",)
        assert len(res_list.pruned_model.blocks) == 1
        assert isinstance(res_list.pruned_model.blocks[0], TRMPBlock)
        assert res_list.params_after < res_list.params_before
        assert res_list.flops_after < res_list.flops_before
        assert res_list.measured_output_drift <= 1e-12
        assert torch.allclose(res_list.pruned_model(x64), list_net(x64), atol=1e-12, rtol=1e-12)
        json.dumps(res_list.to_json(), allow_nan=False)


class TestSSMStabilityDiagnostic:
    def test_euler_blowup_vs_zoh_and_bilinear_unconditional_stability(self) -> None:
        # Damped harmonic oscillator: eigenvalues = -0.5 +/- i * sqrt(15)/2, |lam|^2 = 4.0
        # Exact Euler stability ceiling: -2 * (-0.5) / 4.0 = 0.25
        a_mat = np.array([[0.0, 1.0], [-4.0, -1.0]], dtype=np.float64)

        rep_euler_safe = ssm_stability_diagnostic(a_matrix=a_mat, dt=0.20, discretization="euler")
        assert isinstance(rep_euler_safe, SSMStabilityReport)
        assert rep_euler_safe.continuous_hurwitz_stable is True
        assert rep_euler_safe.euler_max_stable_dt == pytest.approx(0.25, rel=1e-12)
        assert rep_euler_safe.is_schur_stable is True
        assert rep_euler_safe.discretization_safe is True
        assert rep_euler_safe.discrete_spectral_radius == pytest.approx(math.sqrt(0.96), rel=1e-12)
        assert rep_euler_safe.bibo_l1_gain_bound is not None
        assert rep_euler_safe.memory_horizon_steps is not None

        # Step size above 0.25 blows up Euler while ZOH and Bilinear remain strictly Schur stable!
        rep_euler_bad = ssm_stability_diagnostic(a_matrix=a_mat, dt=0.35, discretization="euler")
        assert rep_euler_bad.continuous_hurwitz_stable is True
        assert rep_euler_bad.is_schur_stable is False
        assert rep_euler_bad.discretization_safe is False
        assert rep_euler_bad.bibo_l1_gain_bound is None
        assert rep_euler_bad.memory_horizon_steps is None
        assert rep_euler_bad.recommendation == "switch_to_zoh_or_bilinear"
        json.dumps(rep_euler_bad.to_json(), allow_nan=False)

        rep_zoh = ssm_stability_diagnostic(a_matrix=a_mat, dt=0.35, discretization="zoh")
        assert rep_zoh.is_normal_operator is False
        assert rep_zoh.is_schur_stable is True
        assert rep_zoh.discretization_safe is True
        expected_zoh_rho = math.exp(-0.5 * 0.35)
        assert rep_zoh.discrete_spectral_radius == pytest.approx(expected_zoh_rho, rel=1e-12)
        # Non-normal damped oscillator: exact exp(dt*A) has empirical sum > 1 / (1 - rho)
        w = math.sqrt(15.0) / 2.0
        a_bar_zoh = math.exp(-0.5 * 0.35) * (
            math.cos(w * 0.35) * np.eye(2) + (math.sin(w * 0.35) / w) * (a_mat + 0.5 * np.eye(2))
        )
        emp_sum_zoh = 0.0
        p_cur = np.eye(2, dtype=np.float64)
        zoh_norms: list[float] = []
        for _ in range(400):
            nk = float(np.linalg.norm(p_cur, ord=2))
            zoh_norms.append(nk)
            emp_sum_zoh += nk
            p_cur = p_cur @ a_bar_zoh
        assert rep_zoh.bibo_l1_gain_bound is not None
        assert rep_zoh.bibo_l1_gain_bound >= emp_sum_zoh - 1e-9
        assert rep_zoh.bibo_l1_gain_bound > 1.0 / (1.0 - expected_zoh_rho)
        assert rep_zoh.memory_horizon_steps is not None
        assert all(nk <= 1e-2 + 1e-12 for nk in zoh_norms[rep_zoh.memory_horizon_steps + 1 :])
        json.dumps(rep_zoh.to_json(), allow_nan=False)

        rep_bil = ssm_stability_diagnostic(a_matrix=a_mat, dt=0.35, discretization="bilinear")
        assert rep_bil.is_normal_operator is False
        assert rep_bil.is_schur_stable is True
        assert rep_bil.discretization_safe is True
        assert rep_bil.discrete_spectral_radius is not None
        assert rep_bil.discrete_spectral_radius < 1.0
        assert rep_bil.bibo_l1_gain_bound is not None
        assert rep_bil.memory_horizon_steps is not None
        json.dumps(rep_bil.to_json(), allow_nan=False)

        # Normal/diagonal operators retain exact 1/(1-rho) and floor(log(eps)/log(rho))
        rep_norm_eigs = ssm_stability_diagnostic(
            [-0.5 + 1j * w, -0.5 - 1j * w], dt=0.35, discretization="zoh"
        )
        assert rep_norm_eigs.is_normal_operator is True
        assert rep_norm_eigs.bibo_l1_gain_bound == pytest.approx(
            1.0 / (1.0 - expected_zoh_rho), rel=1e-12
        )
        assert rep_norm_eigs.memory_horizon_steps == math.floor(
            math.log(1e-2) / math.log(expected_zoh_rho)
        )
        rep_diag_mat = ssm_stability_diagnostic(
            a_matrix=np.diag([-0.5, -2.0]), dt=0.35, discretization="zoh"
        )
        assert rep_diag_mat.is_normal_operator is True
        assert rep_diag_mat.bibo_l1_gain_bound == pytest.approx(
            1.0 / (1.0 - expected_zoh_rho), rel=1e-12
        )
        assert rep_diag_mat.memory_horizon_steps == math.floor(
            math.log(1e-2) / math.log(expected_zoh_rho)
        )

    def test_non_normal_jordan_bibo_schur_gating_and_skew_symmetric_tolerance(self) -> None:
        # HIGH-6: Defective Jordan block [[-1, 100], [0, -1]] has massive transient amplification
        j_mat = np.array([[-1.0, 100.0], [0.0, -1.0]], dtype=np.float64)
        dt = 0.5
        for disc, a_bar_exact in (
            ("euler", np.eye(2) + dt * j_mat),
            ("zoh", math.exp(-dt) * np.array([[1.0, 100.0 * dt], [0.0, 1.0]], dtype=np.float64)),
            (
                "bilinear",
                np.linalg.solve(np.eye(2) - 0.5 * dt * j_mat, np.eye(2) + 0.5 * dt * j_mat),
            ),
        ):
            rep = ssm_stability_diagnostic(a_matrix=j_mat, dt=dt, discretization=disc)  # type: ignore[arg-type]
            assert rep.is_normal_operator is False
            assert rep.continuous_hurwitz_stable is True
            assert rep.is_schur_stable is True
            assert rep.bibo_l1_gain_bound is not None
            assert rep.memory_horizon_steps is not None

            p_cur = np.eye(2, dtype=np.float64)
            emp_sum = 0.0
            emp_norms: list[float] = []
            for _ in range(400):
                nk = float(np.linalg.norm(p_cur, ord=2))
                emp_norms.append(nk)
                emp_sum += nk
                p_cur = p_cur @ a_bar_exact
            assert rep.discrete_spectral_radius is not None
            naive = 1.0 / (1.0 - rep.discrete_spectral_radius)
            assert emp_sum > 20.0 * naive
            assert rep.bibo_l1_gain_bound >= emp_sum - 1e-9
            assert all(nk <= 1e-2 + 1e-12 for nk in emp_norms[rep.memory_horizon_steps + 1 :])
            payload = rep.to_json()
            assert payload["is_normal_operator"] is False
            json.dumps(payload, allow_nan=False)

        # HIGH-6: Strict schur_stable gating fixes [-1e-13] contradiction
        for disc in ("euler", "zoh", "bilinear"):
            rep_border = ssm_stability_diagnostic([-1e-13], dt=1.0, discretization=disc)  # type: ignore[arg-type]
            assert rep_border.is_schur_stable is False
            assert rep_border.bibo_l1_gain_bound is None
            assert rep_border.memory_horizon_steps is None
            json.dumps(rep_border.to_json(), allow_nan=False)

        # MEDIUM-11: Skew-symmetric matrices must NEVER be flagged Hurwitz stable
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        s_raw = np.array(
            [
                [0.0, 2.0, 0.0, 0.0],
                [-2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, -5.0, 0.0],
            ],
            dtype=np.float64,
        )
        for scale in (1.0, 1e100, 1e-100):
            rot_skew = (q @ s_raw @ q.T) * scale
            rep_skew = ssm_stability_diagnostic(a_matrix=rot_skew, dt=0.1, discretization="zoh")
            assert rep_skew.continuous_hurwitz_stable is False
            assert rep_skew.euler_max_stable_dt == 0.0
            assert rep_skew.is_schur_stable is False
            assert rep_skew.bibo_l1_gain_bound is None
            assert rep_skew.memory_horizon_steps is None
            json.dumps(rep_skew.to_json(), allow_nan=False)

        # Block-diagonal with a rotated skew block + Hurwitz block (not globally skew-symmetric)
        q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        mixed_mat = q3 @ np.array([[0.0, 3.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, -2.0]]) @ q3.T
        rep_mixed = ssm_stability_diagnostic(a_matrix=mixed_mat, dt=0.1, discretization="euler")
        assert rep_mixed.continuous_hurwitz_stable is False
        assert rep_mixed.euler_max_stable_dt == 0.0

    def test_skew_symmetric_exact_imaginary_and_non_normal_hurwitz_schur_consistency(self) -> None:
        rng = np.random.default_rng(2026)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for idx in range(100):
                n = 2 + (idx % 5)
                m = rng.standard_normal((n, n))
                skew = m - m.T
                for mat, dt in (
                    (skew, 0.5),
                    (skew, 1e6),
                    (skew, 1e18),
                    (1e20 * skew, 0.5),
                ):
                    for disc in ("zoh", "bilinear"):
                        rep = ssm_stability_diagnostic(
                            a_matrix=mat,
                            dt=dt,
                            discretization=disc,  # type: ignore[arg-type]
                        )
                        assert rep.max_continuous_real_part == 0.0
                        assert rep.discrete_spectral_radius == 1.0
                        assert rep.spectral_radius_unbounded is False
                        assert rep.continuous_hurwitz_stable is False
                        assert rep.is_schur_stable is False
                        assert rep.discretization_safe is False
                        assert rep.bibo_l1_gain_bound is None
                        assert rep.memory_horizon_steps is None

            # Non-normal purely imaginary similarity transforms scaled by 1e20 under ZOH
            for idx in range(50):
                n = 2 + (idx % 4)
                m = rng.standard_normal((n, n))
                skew = m - m.T
                u, _, vt = np.linalg.svd(rng.standard_normal((n, n)))
                s_vals = np.geomspace(1.0, 100.0, n)
                t_mat = (u * s_vals[None, :]) @ vt
                non_normal = (t_mat @ skew @ np.linalg.inv(t_mat)) * 1e20
                rep_nn = ssm_stability_diagnostic(a_matrix=non_normal, dt=0.5, discretization="zoh")
                if not rep_nn.continuous_hurwitz_stable:
                    assert rep_nn.is_schur_stable is False
                    assert rep_nn.discretization_safe is False
                    assert rep_nn.bibo_l1_gain_bound is None
                    assert rep_nn.memory_horizon_steps is None
                json.dumps(rep_nn.to_json(), allow_nan=False)

            # Explicit non-normal sub-tolerance perturbation where naive rho==0 while hurwitz==False
            t_shear = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.float64)
            near_imag = np.array([[-1e-15, 1.0], [-1.0, -1e-15]], dtype=np.float64)
            non_normal_edge = (t_shear @ near_imag @ np.linalg.inv(t_shear)) * 1e20
            rep_edge = ssm_stability_diagnostic(
                a_matrix=non_normal_edge, dt=0.5, discretization="zoh"
            )
            assert rep_edge.continuous_hurwitz_stable is False
            assert rep_edge.is_schur_stable is False
            assert rep_edge.discretization_safe is False
            assert rep_edge.bibo_l1_gain_bound is None
            assert rep_edge.memory_horizon_steps is None
            json.dumps(rep_edge.to_json(), allow_nan=False)

    def test_bilinear_pole_zero_radius_and_extreme_scales(self) -> None:
        # Exact Bilinear pole: 1 - 0.5 * dt * lam == 0 at lam = +2.0, dt = 1.0
        rep_pole = ssm_stability_diagnostic([2.0, -1.0], dt=1.0, discretization="bilinear")
        assert rep_pole.has_pole is True
        assert rep_pole.spectral_radius_unbounded is True
        assert rep_pole.discrete_spectral_radius is None
        assert rep_pole.is_schur_stable is False
        assert rep_pole.continuous_hurwitz_stable is False
        assert rep_pole.euler_max_stable_dt == 0.0
        assert rep_pole.bibo_l1_gain_bound is None
        assert rep_pole.memory_horizon_steps is None
        assert rep_pole.discretization_safe is False
        json.dumps(rep_pole.to_json(), allow_nan=False)

        # Exact rho == 0.0 under ZOH (fast decay): memory_horizon_steps == 0, bibo == 1.0
        rep_zero = ssm_stability_diagnostic([-1000.0], dt=1.0, discretization="zoh")
        assert rep_zero.discrete_spectral_radius == 0.0
        assert rep_zero.memory_horizon_steps == 0
        assert rep_zero.bibo_l1_gain_bound == pytest.approx(1.0)
        assert rep_zero.is_schur_stable is True

        # Extreme scales (1e-100, 1e100, 1e-200, 1e200, 1e308) with ZERO RuntimeWarnings!
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_cancel = ssm_stability_diagnostic(
                a_matrix=-1e200 * np.eye(3), dt=1e-200, discretization="zoh"
            )
            assert r_cancel.discrete_spectral_radius == pytest.approx(math.exp(-1.0), rel=1e-12)
            assert r_cancel.is_schur_stable is True
            json.dumps(r_cancel.to_json(), allow_nan=False)

            r_huge_pos = ssm_stability_diagnostic([1e100], dt=1.0, discretization="zoh")
            assert r_huge_pos.discrete_spectral_radius is None
            assert r_huge_pos.is_schur_stable is False
            json.dumps(r_huge_pos.to_json(), allow_nan=False)

            r_tiny = ssm_stability_diagnostic([-1e-100], dt=1.0, discretization="euler")
            assert r_tiny.continuous_hurwitz_stable is True
            assert r_tiny.euler_max_stable_dt == pytest.approx(2e100, rel=1e-12)
            json.dumps(r_tiny.to_json(), allow_nan=False)

            r_308 = ssm_stability_diagnostic(
                a_matrix=np.array([[1e308, 0.0], [0.0, -1e308]]), dt=1.0, discretization="euler"
            )
            assert r_308.is_schur_stable is False
            json.dumps(r_308.to_json(), allow_nan=False)

    def test_ssm_stability_validation_errors(self) -> None:
        with pytest.raises(ArchError):
            ssm_stability_diagnostic()
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], a_matrix=-np.eye(1))
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], dt=0.0)
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], dt=float("nan"))
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], discretization="rk4")  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], horizon_eps=0.0)
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([-1.0], horizon_eps=1.0)
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([True, False])
        with pytest.raises(ArchError):
            ssm_stability_diagnostic([complex(float("nan"), 1.0)])
        with pytest.raises(ArchError) as exc_ns:
            ssm_stability_diagnostic(a_matrix=np.ones((2, 3)))
        assert exc_ns.value.code == "arch.dim_mismatch"


class TestAuditLoopSelfCorrection:
    def test_contractive_persistent_noop_and_metric_fn(self) -> None:
        x0 = np.array([2.0, -1.0, 0.5, 1.5], dtype=np.float64)
        edit_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # 1. Contractive loop (rho = 0.5) undoes additive edit across 4 extra clean loops
        rep_undo = audit_loop_self_correction(
            lambda x: 0.5 * x,
            lambda x: 0.5 * x + edit_vec,
            x0,
            base_loops=3,
            extra_clean_loops=4,
            undo_threshold=0.5,
        )
        assert isinstance(rep_undo, LoopSelfCorrectionReport)
        assert rep_undo.immediate_edit_effect == pytest.approx(1.0, rel=1e-12)
        assert rep_undo.single_loop_retained_effect == pytest.approx(0.25, rel=1e-12)
        assert rep_undo.all_loop_effect == pytest.approx(1.75, rel=1e-12)
        assert rep_undo.extra_clean_loop_effect == pytest.approx(1.75 * (0.5**4), rel=1e-12)
        assert rep_undo.retention_ratio == pytest.approx(0.5**4, rel=1e-12)
        assert rep_undo.self_correction_rate == pytest.approx(1.0 - 0.5**4, rel=1e-12)
        assert rep_undo.edit_undone is True
        assert len(rep_undo.decay_trajectory) == 5
        assert rep_undo.decay_trajectory[0] > rep_undo.decay_trajectory[-1]
        json.dumps(rep_undo.to_json(), allow_nan=False)

        # 2. Persistent identity loop preserves edit completely
        rep_persist = audit_loop_self_correction(
            lambda x: x,
            lambda x: x + edit_vec,
            x0,
            base_loops=3,
            extra_clean_loops=4,
        )
        assert rep_persist.retention_ratio == pytest.approx(1.0, rel=1e-12)
        assert rep_persist.self_correction_rate == pytest.approx(0.0, abs=1e-12)
        assert rep_persist.edit_undone is False

        # 3. No-op edit (all_loop_effect == 0.0) -> retention_ratio is None, edit_undone is False
        rep_noop = audit_loop_self_correction(
            lambda x: 0.5 * x,
            lambda x: 0.5 * x,
            x0,
            base_loops=3,
            extra_clean_loops=4,
        )
        assert rep_noop.all_loop_effect == 0.0
        assert rep_noop.retention_ratio is None
        assert rep_noop.self_correction_rate is None
        assert rep_noop.edit_undone is False
        json.dumps(rep_noop.to_json(), allow_nan=False)

        # 4. Torch tensors under no_grad() + custom metric_fn
        t0 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        delta_t = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        rep_torch = audit_loop_self_correction(
            lambda s: 0.5 * s,
            lambda s: 0.5 * s + delta_t,
            t0,
            base_loops=2,
            extra_clean_loops=3,
            metric_fn=lambda s: float(s[1].item()),
        )
        assert rep_torch.retention_ratio == pytest.approx(0.5**3, rel=1e-12)
        assert rep_torch.edit_undone is True
        assert t0.grad is None

    def test_loop_self_correction_scale_invariance_and_validation(self) -> None:
        base_x = np.array([1.0, -2.0, 3.0], dtype=np.float64)
        base_e = np.array([0.5, 0.5, -0.5], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_hi = audit_loop_self_correction(
                lambda x: 0.5 * x,
                lambda x: 0.5 * x + base_e * 1e100,
                base_x * 1e100,
                base_loops=3,
                extra_clean_loops=2,
            )
            r_lo = audit_loop_self_correction(
                lambda x: 0.5 * x,
                lambda x: 0.5 * x + base_e * 1e-100,
                base_x * 1e-100,
                base_loops=3,
                extra_clean_loops=2,
            )
        assert r_hi.retention_ratio == pytest.approx(0.25, rel=1e-12)
        assert r_lo.retention_ratio == pytest.approx(0.25, rel=1e-12)
        json.dumps(r_hi.to_json(), allow_nan=False)
        json.dumps(r_lo.to_json(), allow_nan=False)

        # HIGH-5: In-place mutating base_step_fn / edited_step_fn (NumPy and PyTorch)
        x0_np = np.array([2.0, -1.0, 0.5, 1.5], dtype=np.float64)
        x0_np_orig = x0_np.copy()
        edit_np_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def base_inplace_np(x: np.ndarray[Any, np.dtype[np.float64]]) -> Any:
            x *= 0.5
            return x

        def edit_inplace_np(x: np.ndarray[Any, np.dtype[np.float64]]) -> Any:
            x *= 0.5
            x += edit_np_vec
            return x

        rep_oop_np = audit_loop_self_correction(
            lambda x: 0.5 * x,
            lambda x: 0.5 * x + edit_np_vec,
            x0_np,
            base_loops=3,
            extra_clean_loops=4,
        )
        rep_inp_np = audit_loop_self_correction(
            base_inplace_np,
            edit_inplace_np,
            x0_np,
            base_loops=3,
            extra_clean_loops=4,
        )
        assert np.array_equal(x0_np, x0_np_orig)
        assert rep_inp_np.immediate_edit_effect == pytest.approx(
            rep_oop_np.immediate_edit_effect, rel=1e-12
        )
        assert rep_inp_np.single_loop_retained_effect == pytest.approx(
            rep_oop_np.single_loop_retained_effect, rel=1e-12
        )
        assert rep_inp_np.all_loop_effect == pytest.approx(rep_oop_np.all_loop_effect, rel=1e-12)
        assert rep_inp_np.retention_ratio == pytest.approx(rep_oop_np.retention_ratio, rel=1e-12)
        assert rep_inp_np.decay_trajectory == pytest.approx(rep_oop_np.decay_trajectory, rel=1e-12)

        t0_pt = torch.tensor([2.0, -1.0, 0.5, 1.5], dtype=torch.float64)
        t0_pt_orig = t0_pt.clone()
        edit_pt_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

        def base_inplace_pt(s: torch.Tensor) -> torch.Tensor:
            s.mul_(0.5)
            return s

        def edit_inplace_pt(s: torch.Tensor) -> torch.Tensor:
            s.mul_(0.5).add_(edit_pt_vec)
            return s

        rep_inp_pt = audit_loop_self_correction(
            base_inplace_pt,
            edit_inplace_pt,
            t0_pt,
            base_loops=3,
            extra_clean_loops=4,
        )
        assert torch.equal(t0_pt, t0_pt_orig)
        assert rep_inp_pt.immediate_edit_effect == pytest.approx(
            rep_oop_np.immediate_edit_effect, rel=1e-12
        )
        assert rep_inp_pt.retention_ratio == pytest.approx(rep_oop_np.retention_ratio, rel=1e-12)
        assert rep_inp_pt.decay_trajectory == pytest.approx(rep_oop_np.decay_trajectory, rel=1e-12)

        with pytest.raises(ArchError):
            audit_loop_self_correction("bad", lambda x: x, base_x, base_loops=2)  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            audit_loop_self_correction(lambda x: x, lambda x: x, base_x, base_loops=0)
        with pytest.raises(ArchError):
            audit_loop_self_correction(
                lambda x: x, lambda x: x, base_x, base_loops=2, extra_clean_loops=-1
            )
        with pytest.raises(ArchError):
            audit_loop_self_correction(
                lambda x: x, lambda x: x, base_x, base_loops=2, undo_threshold=0.0
            )
        with pytest.raises(ArchError):
            audit_loop_self_correction(
                lambda x: x, lambda x: np.array([float("nan"), 0.0, 0.0]), base_x, base_loops=2
            )


class TestCarveSublayers:
    def test_dag_module_carving_removes_redundant_sublayers_and_preserves_weights(self) -> None:
        spec = make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=4, d_ff=32)
        mod = build_module(spec, seed=11)
        # Make l0_ffn near-zero so it is genuinely redundant while l1_ffn stays active
        with torch.no_grad():
            mod.blocks["l0_ffn"].fc2.weight.mul_(1e-4)
            mod.blocks["l0_ffn"].fc2.bias.zero_()

        x = torch.randn(4, 6, 16, generator=torch.Generator().manual_seed(3))
        res = carve_sublayers(mod, x, spec=spec, max_carve_count=1, max_output_drift=0.05)
        assert isinstance(res, CarvingResult)
        assert res.carved_nodes == ("l0_ffn",)
        assert res.carved_spec is not None
        assert res.params_after < res.params_before
        assert res.flops_after < res.flops_before
        assert res.flops_reduction_fraction > 0.0
        assert res.measured_output_drift <= 0.05
        assert isinstance(res.pruned_model, DAGModule)
        assert sum(p.numel() for p in res.pruned_model.parameters()) == res.params_after
        assert res.carved_spec.total_params() == res.params_after
        # Rebuilding carved_spec independently succeeds and runs cleanly
        rebuilt = build_module(res.carved_spec, seed=0)
        assert rebuilt(x).shape == (4, 6, 16)
        # Zero gradients created anywhere
        assert all(p.grad is None for p in mod.parameters())
        assert all(p.grad is None for p in res.pruned_model.parameters())
        json.dumps(res.to_json(), allow_nan=False)

    def test_compute_normalized_ordering_and_true_joint_drift_gate(self) -> None:
        class _ResidualShiftBlock(torch.nn.Module):
            def __init__(self, dim: int, hidden: int, shift_scale: float) -> None:
                super().__init__()
                self.fc1 = torch.nn.Linear(dim, hidden, bias=False)
                self.fc2 = torch.nn.Linear(hidden, dim, bias=False)
                with torch.no_grad():
                    self.fc1.weight.zero_()
                    self.fc2.weight.zero_()
                    self.fc1.weight[0, 0] = 1.0
                    self.fc2.weight[0, 0] = shift_scale

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.fc2(self.fc1(x))

        # Test 1: Compute-normalized ordering carves expensive low-efficiency layer BEFORE cheap one
        # Layer 'expensive': hidden=256 (32x FLOPs), drift ~ 0.02 -> lower importance_per_flop
        # Layer 'cheap': hidden=4 (1x FLOPs), drift ~ 0.01 -> MUCH higher importance_per_flop
        x = torch.zeros(4, 8)
        x[:, 0] = 1.0
        seq_norm = torch.nn.Sequential(
            OrderedDict(
                [
                    ("cheap", _ResidualShiftBlock(8, 4, 0.01)),
                    ("expensive", _ResidualShiftBlock(8, 256, 0.02)),
                ]
            )
        )
        res_norm = carve_sublayers(seq_norm, x, max_carve_count=1)
        assert res_norm.carved_nodes == ("expensive",)
        assert isinstance(res_norm.pruned_model, torch.nn.Sequential)
        assert len(res_norm.pruned_model) == 1
        assert res_norm.params_after < res_norm.params_before

        # Test 2: True joint cumulative drift gate rejects second sublayer when joint > threshold
        # Each block contributes +0.04 drift individually (<= 0.05), but jointly ~0.08 (> 0.05)!
        seq_joint = torch.nn.Sequential(
            OrderedDict(
                [
                    ("b0", _ResidualShiftBlock(8, 16, 0.04)),
                    ("b1", _ResidualShiftBlock(8, 16, 0.04)),
                ]
            )
        )
        res_joint = carve_sublayers(seq_joint, x, max_output_drift=0.05)
        assert len(res_joint.carved_nodes) == 1
        assert res_joint.measured_output_drift <= 0.05
        assert len(res_joint.pruned_model) == 1
        json.dumps(res_joint.to_json(), allow_nan=False)

    def test_carve_sublayers_validation(self) -> None:
        seq = torch.nn.Sequential(torch.nn.Linear(4, 4))
        x = torch.randn(2, 4)
        with pytest.raises(ArchError):
            carve_sublayers("not_a_module", x)
        with pytest.raises(ArchError):
            carve_sublayers(seq, x, target_flops_reduction=1.5)
        with pytest.raises(ArchError):
            carve_sublayers(seq, x, max_carve_count=-1)
        with pytest.raises(ArchError):
            carve_sublayers(seq, x, max_output_drift=-0.01)
        with pytest.raises(ArchError):
            carve_sublayers(seq, x, sublayer_names=["missing_layer"])
        # LOW-13: duplicate sublayer_names rejected with arch.invalid
        with pytest.raises(ArchError) as exc_dup:
            carve_sublayers(seq, x, sublayer_names=["0", "0"])
        assert exc_dup.value.code == "arch.invalid"

    def test_dag_zero_carved_copy_extreme_drift_and_modulelist_external_skip(self) -> None:
        from arah.arch.ops import _normalized_l2_drift

        # HIGH-1: DAGModule 0-carved cases succeed without MappingProxyType pickle crash or mutation
        spec = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=4, d_ff=24)
        dag = build_module(spec, seed=5, dtype=torch.float64)
        dag.eval()
        x = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        y_orig = dag(x).detach().clone()

        for kwargs in (
            {"max_carve_count": 0},
            {"target_flops_reduction": 0.0},
            {"max_output_drift": 0.0},
        ):
            res0 = carve_sublayers(dag, x, **kwargs)  # type: ignore[arg-type]
            assert res0.carved_nodes == ()
            assert res0.measured_output_drift == 0.0
            assert isinstance(res0.pruned_model, DAGModule)
            assert res0.pruned_model is not dag
            assert res0.pruned_model.training is False
            assert torch.allclose(res0.pruned_model(x), y_orig, atol=1e-12, rtol=1e-12)
            # Mutating pruned_model must NOT mutate original dag
            with torch.no_grad():
                for p in res0.pruned_model.parameters():
                    p.add_(1.0)
            assert torch.equal(dag(x), y_orig)
            json.dumps(res0.to_json(), allow_nan=False)

        # 0-carvable DAGModule (non-shape-preserving single linear)
        spec_uncarvable = ArchSpec(
            name="uncarvable",
            modalities=(ModalitySpec("x", 8),),
            nodes=(BlockSpec("lin", "linear", ("x",), 8, 4),),
            output_node="lin",
        )
        dag_unc = build_module(spec_uncarvable, seed=2)
        res_unc = carve_sublayers(dag_unc, torch.randn(2, 8), max_carve_count=1)
        assert res_unc.carved_nodes == ()
        assert res_unc.measured_output_drift == 0.0
        assert isinstance(res_unc.pruned_model, DAGModule)
        assert res_unc.pruned_model is not dag_unc

        # LOW-13 on DAGModule
        with pytest.raises(ArchError) as exc_dag_dup:
            carve_sublayers(dag, x, sublayer_names=["l0_ffn", "l0_ffn"])
        assert exc_dag_dup.value.code == "arch.invalid"

        # HIGH-2: _normalized_l2_drift extreme ratios raise arch.overflow, never 0.0 or inf
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ArchError) as exc_ov1:
                _normalized_l2_drift(
                    torch.tensor([1e-200], dtype=torch.float64),
                    torch.tensor([1e200], dtype=torch.float64),
                    torch,
                )
            assert exc_ov1.value.code == "arch.overflow"

            with pytest.raises(ArchError) as exc_ov2:
                _normalized_l2_drift(
                    torch.tensor([1e-200], dtype=torch.float64),
                    torch.tensor([1e115], dtype=torch.float64),
                    torch,
                )
            assert exc_ov2.value.code == "arch.overflow"

            # Strictly > 0.0 even when ratio underflows float64
            tiny_drift = _normalized_l2_drift(
                torch.tensor([1e200, 0.0], dtype=torch.float64),
                torch.tensor([1e200, 1e-200], dtype=torch.float64),
                torch,
            )
            assert tiny_drift > 0.0
            assert math.isfinite(tiny_drift)
            json.dumps({"d": tiny_drift}, allow_nan=False)

            # Opposite-signed 1e308 without overflow warning -> exact 2.0
            d_308 = _normalized_l2_drift(
                torch.tensor([1e308], dtype=torch.float64),
                torch.tensor([-1e308], dtype=torch.float64),
                torch,
            )
            assert d_308 == pytest.approx(2.0, rel=1e-12)

        # MEDIUM-7: nn.ModuleList with external residual skips x = x + b(x)
        class _ExternalSkipNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                b_zero = torch.nn.Linear(8, 8, bias=False)
                b_active = torch.nn.Linear(8, 8, bias=False)
                with torch.no_grad():
                    b_zero.weight.zero_()
                    b_active.weight.copy_(torch.eye(8) * 0.5)
                self.blocks = torch.nn.ModuleList([b_zero, b_active])

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                h = inp
                for b in self.blocks:
                    h = h + b(h)
                return h

        ext_net = _ExternalSkipNet()
        x_ext = torch.randn(4, 8, generator=torch.Generator().manual_seed(7))
        res_ext = carve_sublayers(ext_net, x_ext, max_carve_count=1, max_output_drift=0.05)
        assert res_ext.carved_nodes == ("blocks.0",)
        imp_by_id = {s.node_id: s for s in res_ext.sublayer_importances}
        assert imp_by_id["blocks.0"].individual_drift == 0.0
        assert res_ext.measured_output_drift == 0.0
        assert len(res_ext.pruned_model.blocks) == 1
        assert res_ext.params_after < res_ext.params_before
        json.dumps(res_ext.to_json(), allow_nan=False)


class TestLosslessSpeculativeDecoder:
    def test_statistical_exactness_over_20000_samples_drastically_mismatched_q_and_p(self) -> None:
        # Target p and draft q disagree dramatically (TV(p, q) = 0.65!)
        p_target = np.array([0.55, 0.25, 0.12, 0.05, 0.03], dtype=np.float64)
        q_draft = np.array([0.05, 0.10, 0.45, 0.30, 0.10], dtype=np.float64)
        true_tv = 0.5 * float(np.sum(np.abs(p_target - q_draft)))
        assert true_tv == pytest.approx(0.65, abs=1e-12)

        decoder = LosslessSpeculativeDecoder(
            draft_probs_fn=lambda _pref: q_draft,
            target_probs_fn=lambda _pref: p_target,
            gamma=4,
            seed=42,
        )
        n_samples = 20_000
        res = decoder.decode(max_new_tokens=n_samples)
        assert isinstance(res, SpeculativeDecodeResult)
        assert len(res.tokens) == n_samples
        assert res.distribution_exact is True
        assert res.theoretical_tv_distance == pytest.approx(true_tv, abs=1e-12)

        counts = np.bincount(np.asarray(res.tokens, dtype=np.int64), minlength=len(p_target))
        emp_probs = counts.astype(np.float64) / float(n_samples)
        emp_tv = 0.5 * float(np.sum(np.abs(emp_probs - p_target)))
        assert emp_tv < 0.01

        # Pearson chi-squared goodness-of-fit statistic (df = 4; 99.9% critical value is 18.47)
        expected = p_target * float(n_samples)
        chi2 = float(np.sum(((counts - expected) ** 2) / expected))
        assert chi2 < 18.47

        # Deterministic reproducibility with same seed
        res_repeat = decoder.decode(max_new_tokens=64, seed=99)
        assert res_repeat == decoder.decode(max_new_tokens=64, seed=99)
        json.dumps(res.to_json(), allow_nan=False)

    def test_markov_two_token_joint_exactness_and_roofline_plan_integration(self) -> None:
        # 3-state Markov chain where target depends on previous token, verifying bonus & multi-step
        p_init = np.array([0.6, 0.3, 0.1], dtype=np.float64)
        p_trans = np.array(
            [
                [0.2, 0.5, 0.3],
                [0.7, 0.2, 0.1],
                [0.1, 0.3, 0.6],
            ],
            dtype=np.float64,
        )
        q_unif = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        def target_fn(pref: tuple[int, ...]) -> np.ndarray[Any, np.dtype[np.float64]]:
            return p_init if len(pref) == 0 else p_trans[pref[-1]]

        dec = LosslessSpeculativeDecoder(
            draft_probs_fn=lambda _pref: q_unif,
            target_probs_fn=target_fn,
            gamma=2,
            seed=7,
        )
        n_draws = 25_000
        joint_counts = np.zeros((3, 3), dtype=np.int64)
        for i in range(n_draws):
            out = dec.decode(max_new_tokens=2, seed=i)
            joint_counts[out.tokens[0], out.tokens[1]] += 1
        emp_joint = joint_counts.astype(np.float64) / float(n_draws)
        true_joint = p_init[:, None] * p_trans
        joint_tv = 0.5 * float(np.sum(np.abs(emp_joint - true_joint)))
        assert joint_tv < 0.015

        # Pairing with arah.tgt.roofline.speculative_decoding_plan (auto optimal_gamma)
        plan_fast = speculative_decoding_plan(0.85, draft_latency_ms=1.0, target_latency_ms=10.0)
        dec_auto = LosslessSpeculativeDecoder(
            draft_probs_fn=lambda _p: p_init,
            target_probs_fn=lambda _p: p_init,
            draft_latency_ms=1.0,
            target_latency_ms=10.0,
            estimated_alpha=0.85,
            seed=0,
        )
        assert dec_auto.gamma_used == plan_fast.optimal_gamma
        res_auto = dec_auto.decode(max_new_tokens=20)
        assert res_auto.plan == plan_fast
        assert res_auto.empirical_acceptance_rate == pytest.approx(1.0)
        assert res_auto.mean_tokens_per_step > 1.0
        json.dumps(res_auto.to_json(), allow_nan=False)

        # When c >= alpha, plan selects optimal_gamma == 0 (pure autoregressive fallback)
        dec_zero = LosslessSpeculativeDecoder(
            draft_probs_fn=lambda _p: q_unif,
            target_probs_fn=lambda _p: p_init,
            draft_latency_ms=9.0,
            target_latency_ms=10.0,
            estimated_alpha=0.5,
            seed=3,
        )
        assert dec_zero.gamma_used == 0
        res_zero = dec_zero.decode(max_new_tokens=10)
        assert len(res_zero.tokens) == 10
        assert res_zero.total_draft_tokens == 0
        assert res_zero.distribution_exact is True

    def test_speculative_decoder_validation_errors(self) -> None:
        good = np.array([0.5, 0.5], dtype=np.float64)
        with pytest.raises(ArchError):
            LosslessSpeculativeDecoder(lambda _p: good, lambda _p: good, draft_latency_ms=1.0)
        bad_neg = LosslessSpeculativeDecoder(
            lambda _p: np.array([-0.1, 1.1]), lambda _p: good, gamma=2
        )
        with pytest.raises(ArchError) as exc_neg:
            bad_neg.decode(max_new_tokens=2)
        assert exc_neg.value.code == "arch.invalid_distribution"

        bad_sum = LosslessSpeculativeDecoder(
            lambda _p: np.array([0.4, 0.4]), lambda _p: good, gamma=2
        )
        with pytest.raises(ArchError) as exc_sum:
            bad_sum.decode(max_new_tokens=2)
        assert exc_sum.value.code == "arch.invalid_distribution"

        bad_vocab = LosslessSpeculativeDecoder(
            lambda _p: np.array([0.5, 0.5]), lambda _p: np.array([0.5, 0.25, 0.25]), gamma=2
        )
        with pytest.raises(ArchError) as exc_v:
            bad_vocab.decode(max_new_tokens=2)
        assert exc_v.value.code == "arch.dim_mismatch"

        # LOW-15: max_gamma validated unconditionally (int >= 0, not bool)
        with pytest.raises(ArchError) as exc_mg_neg:
            LosslessSpeculativeDecoder(lambda _p: good, lambda _p: good, max_gamma=-1)
        assert exc_mg_neg.value.code == "arch.invalid"
        with pytest.raises(ArchError) as exc_mg_bool:
            LosslessSpeculativeDecoder(lambda _p: good, lambda _p: good, max_gamma=True)
        assert exc_mg_bool.value.code == "arch.invalid"


class TestActiveBottleneckDiagnosisAndSynthesis:
    def test_all_seven_bottleneck_detectors_and_noise_specificity(self) -> None:
        rng = np.random.default_rng(123)
        bert_spec = make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=4, d_ff=32)

        # 1. Nonlinear residual predictability triggers capacity_rank_starved
        x_feat = rng.standard_normal((120, 6))
        e_nl = np.sin(2.0 * x_feat[:, :2]) + np.maximum(0.0, x_feat[:, 2:4] - 0.3) ** 2
        rep_starved = diagnose_architecture_bottlenecks(
            bert_spec,
            features=x_feat,
            residuals=e_nl,
            seed=0,
        )
        assert isinstance(rep_starved, ArchitectureBottleneckReport)
        kinds_starved = {f.kind for f in rep_starved.bottlenecks}
        assert "capacity_rank_starved" in kinds_starved
        assert "attention_efficiency" in kinds_starved
        assert rep_starved.metrics["residual_nonlinear_r2"] > 0.4
        assert rep_starved.recommended_width_multiplier is not None
        assert rep_starved.recommended_width_multiplier >= 1.25
        json.dumps(rep_starved.to_json(), allow_nan=False)

        # Pure random noise residuals MUST NOT trigger capacity_rank_starved (LOO R^2 ~ 0)
        clean_spec = ArchSpec(
            name="clean_glu",
            modalities=(ModalitySpec("x", 8),),
            nodes=(BlockSpec("g", "glu", ("x",), 8, 8, config={"hidden_dim": 16}),),
            output_node="g",
        )
        e_noise = rng.standard_normal((120, 2))
        rep_noise = diagnose_architecture_bottlenecks(
            clean_spec, features=x_feat, residuals=e_noise, seed=0
        )
        assert "capacity_rank_starved" not in {f.kind for f in rep_noise.bottlenecks}
        assert rep_noise.primary_bottleneck == "none"

        # 2. Anisotropy + redundant depth (near-identical consecutive layers)
        cone_base = rng.standard_normal((40, 1)) @ np.ones((1, 16))
        cone_act = cone_base + 1e-4 * rng.standard_normal((40, 16))
        rep_aniso = diagnose_architecture_bottlenecks(
            bert_spec,
            activations={
                "l0_attn": cone_act,
                "l0_ffn": cone_act + 1e-5 * rng.standard_normal((40, 16)),
            },
        )
        kinds_aniso = {f.kind for f in rep_aniso.bottlenecks}
        assert "representation_anisotropy" in kinds_aniso
        assert "redundant_depth" in kinds_aniso

        # 3. Recurrence instability + ReadoutDiagnosis + FailureAnalysisReport + Hardware budget
        ssm_bad = ssm_stability_diagnostic([-5.0, -4.0], dt=0.5, discretization="euler")
        labels = np.array([0] * 30 + [1] * 30, dtype=np.int64)
        out_scores = rng.uniform(0.45, 0.55, size=60)
        probe_scores = np.where(labels == 1, 0.9, 0.1) + 0.05 * rng.standard_normal(60)
        readout_diag = diagnose_readout_vs_reasoning(out_scores, probe_scores, labels)
        fa_rep = analyze_failures(
            predictions=np.where(rng.random(60) > 0.2, labels, 1 - labels),
            targets=labels,
            confidences=np.full(60, 0.99),
        )
        tiny_target = TargetProfile(
            name="tiny_mcu",
            peak_flops_fp32=1e9,
            peak_flops_bf16=1e9,
            peak_flops_int8=2e9,
            memory_bandwidth_bytes_s=1e9,
            pcie_bandwidth_bytes_s=1e9,
            vram_bytes=1024,
            host_ram_bytes=4096,
            native_dtypes=("fp32",),
        )
        rep_all = diagnose_architecture_bottlenecks(
            bert_spec,
            ssm_report=ssm_bad,
            readout_diagnosis=readout_diag,
            failure_report=fa_rep,
            target=tiny_target,
        )
        kinds_all = {f.kind for f in rep_all.bottlenecks}
        assert "recurrence_instability" in kinds_all
        assert "readout_limited" in kinds_all
        assert "hardware_budget_exceeded" in kinds_all
        assert "attention_efficiency" in kinds_all
        json.dumps(rep_all.to_json(), allow_nan=False)

    def test_diagnosis_scale_invariance_and_zero_constant_safety(self) -> None:
        rng = np.random.default_rng(55)
        spec = ArchSpec(
            name="scale_net",
            modalities=(ModalitySpec("x", 6),),
            nodes=(BlockSpec("g", "glu", ("x",), 6, 4, config={"hidden_dim": 12}),),
            output_node="g",
        )
        x = rng.standard_normal((80, 6))
        e = np.sin(2.0 * x[:, :2]) + 0.5 * (x[:, 2:4] ** 2)
        act = rng.standard_normal((40, 8))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_base = diagnose_architecture_bottlenecks(
                spec, activations=act, features=x, residuals=e, seed=0
            )
            r_hi = diagnose_architecture_bottlenecks(
                spec, activations=act * 1e100, features=x * 1e100, residuals=e * 1e100, seed=0
            )
            r_lo = diagnose_architecture_bottlenecks(
                spec, activations=act * 1e-100, features=x * 1e-100, residuals=e * 1e-100, seed=0
            )
            r_shift = diagnose_architecture_bottlenecks(
                spec,
                activations=1e8 + 1e-4 * act,
                features=1e8 + 1e-4 * x,
                residuals=1e8 + 1e-4 * e,
                seed=0,
            )
            r_zero = diagnose_architecture_bottlenecks(
                spec,
                activations=np.zeros((20, 8)),
                features=np.zeros((20, 6)),
                residuals=np.zeros((20, 2)),
                seed=0,
            )

        assert r_hi.metrics["residual_nonlinear_r2"] == pytest.approx(
            r_base.metrics["residual_nonlinear_r2"], rel=1e-9, abs=1e-9
        )
        assert r_lo.metrics["residual_nonlinear_r2"] == pytest.approx(
            r_base.metrics["residual_nonlinear_r2"], rel=1e-9, abs=1e-9
        )
        assert r_shift.metrics["residual_nonlinear_r2"] == pytest.approx(
            r_base.metrics["residual_nonlinear_r2"], rel=1e-4, abs=1e-4
        )
        assert r_hi.metrics["max_top1_energy_ratio"] == pytest.approx(
            r_base.metrics["max_top1_energy_ratio"], rel=1e-9, abs=1e-9
        )
        assert r_lo.metrics["max_top1_energy_ratio"] == pytest.approx(
            r_base.metrics["max_top1_energy_ratio"], rel=1e-9, abs=1e-9
        )
        assert r_zero.metrics["residual_nonlinear_r2"] == 0.0
        for rep in (r_base, r_hi, r_lo, r_shift, r_zero):
            json.dumps(rep.to_json(), allow_nan=False)

        # HIGH-3: Constant non-binary values (0.1, 0.3, 1/3, 1e300) must yield r2 == 0.0, erank == 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for const_val in (0.1, 0.3, 1.0 / 3.0, 1e300):
                r_const = diagnose_architecture_bottlenecks(
                    spec,
                    activations=np.full((40, 8), const_val, dtype=np.float64),
                    features=np.full((40, 6), const_val, dtype=np.float64),
                    residuals=np.full((40, 2), const_val, dtype=np.float64),
                    seed=0,
                )
                assert r_const.metrics["residual_nonlinear_r2"] == 0.0
                assert r_const.metrics["max_top1_energy_ratio"] == 1.0
                assert r_const.metrics["min_effective_rank_ratio"] == 0.0
                assert "capacity_rank_starved" not in {f.kind for f in r_const.bottlenecks}
                json.dumps(r_const.to_json(), allow_nan=False)

            # MEDIUM-10: Mixed-scale cols (1e200 constant + 1e-200 active) must never underflow
            x_mixed = np.hstack([np.full((80, 1), 1e200, dtype=np.float64), x[:, :5] * 1e-200])
            e_mixed = np.hstack([np.full((80, 1), 1e200, dtype=np.float64), e[:, :1] * 1e-200])
            act_mixed = np.hstack([np.full((40, 1), 1e200, dtype=np.float64), act[:, :7] * 1e-200])
            r_mixed_ref = diagnose_architecture_bottlenecks(
                spec,
                activations=np.hstack([np.zeros((40, 1)), act[:, :7]]),
                features=np.hstack([np.zeros((80, 1)), x[:, :5]]),
                residuals=np.hstack([np.zeros((80, 1)), e[:, :1]]),
                seed=0,
            )
            r_mixed = diagnose_architecture_bottlenecks(
                spec,
                activations=act_mixed,
                features=x_mixed,
                residuals=e_mixed,
                seed=0,
            )
            assert r_mixed.metrics["residual_nonlinear_r2"] > 0.5
            assert r_mixed.metrics["residual_nonlinear_r2"] == pytest.approx(
                r_mixed_ref.metrics["residual_nonlinear_r2"], rel=1e-9, abs=1e-9
            )
            assert r_mixed.metrics["max_top1_energy_ratio"] == pytest.approx(
                r_mixed_ref.metrics["max_top1_energy_ratio"], rel=1e-9, abs=1e-9
            )
            json.dumps(r_mixed.to_json(), allow_nan=False)

    def test_propose_architecture_mutations_all_seven_kinds_build_and_run(self) -> None:
        rng = np.random.default_rng(71)
        x_feat = rng.standard_normal((90, 6))
        e_nl = np.sin(2.0 * x_feat[:, :2]) + np.maximum(0.0, x_feat[:, 2:4]) ** 2
        ssm_bad = ssm_stability_diagnostic([-5.0], dt=0.5, discretization="euler")
        labels = np.array([0] * 25 + [1] * 25, dtype=np.int64)
        readout_diag = diagnose_readout_vs_reasoning(
            rng.uniform(0.45, 0.55, size=50),
            np.where(labels == 1, 0.9, 0.1),
            labels,
        )

        # Test across 4 diverse ArchSpecs: BERT, multimodal robot DAG, pure linear chain, SSM spec
        bert = make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=4, d_ff=32)
        robot = _make_multimodal_dag_spec()
        linear_chain = ArchSpec(
            name="lin_chain",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("l0", "linear", ("x",), 8, 8),
                BlockSpec("l1", "linear", ("l0",), 8, 4),
            ),
            output_node="l1",
        )
        ssm_spec = ArchSpec(
            name="ssm_net",
            modalities=(ModalitySpec("seq", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    "s0",
                    "ssm",
                    ("seq",),
                    8,
                    8,
                    config={"state_dim": 6, "dt": 0.5, "discretization": "bilinear"},
                ),
            ),
            output_node="s0",
        )

        spec_inputs: list[tuple[ArchSpec, Any, tuple[int, ...]]] = [
            (bert, torch.randn(2, 5, 16), (2, 5, 16)),
            (robot, {"vision": torch.randn(2, 12), "proprio": torch.randn(2, 4)}, (2, 4)),
            (linear_chain, torch.randn(2, 8), (2, 4)),
            (ssm_spec, torch.randn(2, 5, 8), (2, 5, 8)),
        ]

        seen_mutation_kinds: set[str] = set()
        for spec, sample_in, expected_shape in spec_inputs:
            # Trigger all bottlenecks so every mutation synthesizer is exercised
            imp_entries = [
                {"node_id": n.node_id, "importance_per_flop": 1e-12, "individual_drift": 0.001}
                for n in spec.nodes
                if n.param_count() > 0
            ][:1]
            report = diagnose_architecture_bottlenecks(
                spec,
                features=x_feat,
                residuals=e_nl,
                layer_importances=imp_entries,
                ssm_report=ssm_bad,
                readout_diagnosis=readout_diag,
                seed=0,
            )
            proposals = propose_architecture_mutations(spec, report, max_proposals=10)
            assert len(proposals) >= 4
            for prop in proposals:
                assert isinstance(prop, ArchitectureProposal)
                seen_mutation_kinds.add(prop.mutation_kind)
                mod = build_module(prop.candidate_spec, seed=0)
                assert sum(p.numel() for p in mod.parameters()) == prop.params_after
                assert prop.delta_params == prop.params_after - prop.params_before
                out = mod(sample_in)
                assert tuple(out.shape) == expected_shape
                json.dumps(prop.to_json(), allow_nan=False)

                # Verify upgrade_attention_mla_glu delegates directly to propose_better_bert_spec
                if prop.mutation_kind == "upgrade_attention_mla_glu":
                    assert prop.candidate_spec.digest == propose_better_bert_spec(spec).digest

        assert seen_mutation_kinds == {
            "widen_bottleneck",
            "insert_solved_residual",
            "carve_and_reinvest",
            "upgrade_attention_mla_glu",
            "replace_with_ssm",
            "insert_trmp_recurrence",
            "swap_readout_solver",
        }

    def test_synthesis_noop_rejection_bpp_threading_anchor_and_digest_mismatch(self) -> None:
        rng = np.random.default_rng(19)
        # MEDIUM-8: Already-modern MLA+GLU+RMSNorm spec never emits fake upgrade_attention_mla_glu
        bert_legacy = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=4, d_ff=24)
        modern_spec = propose_better_bert_spec(bert_legacy)
        cone_act = rng.standard_normal((30, 1)) @ np.ones((1, 16))
        rep_modern = diagnose_architecture_bottlenecks(modern_spec, activations=cone_act)
        props_modern = propose_architecture_mutations(modern_spec, rep_modern, max_proposals=10)
        assert all(p.mutation_kind != "upgrade_attention_mla_glu" for p in props_modern)
        for p in props_modern:
            if p.mutation_kind != "swap_readout_solver":
                assert p.candidate_spec.nodes != modern_spec.nodes

        # MEDIUM-8: Already-ZOH safe-dt SSM spec never emits fake replace_with_ssm no-op
        zoh_ssm_spec = ArchSpec(
            name="already_zoh_ssm",
            modalities=(ModalitySpec("seq", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    "s0",
                    "ssm",
                    ("seq",),
                    8,
                    8,
                    config={"state_dim": 16, "dt": 0.05, "discretization": "zoh"},
                ),
            ),
            output_node="s0",
        )
        ssm_bad = ssm_stability_diagnostic([-5.0], dt=0.5, discretization="euler")
        rep_zoh = diagnose_architecture_bottlenecks(zoh_ssm_spec, ssm_report=ssm_bad)
        props_zoh = propose_architecture_mutations(zoh_ssm_spec, rep_zoh, max_proposals=10)
        assert all(p.mutation_kind != "replace_with_ssm" for p in props_zoh)

        # MEDIUM-8: Single non-carvable linear never emits fake carve_and_reinvest no-op
        tiny_target = TargetProfile(
            name="tiny",
            peak_flops_fp32=1e9,
            peak_flops_bf16=1e9,
            peak_flops_int8=1e9,
            memory_bandwidth_bytes_s=1e9,
            pcie_bandwidth_bytes_s=1e9,
            vram_bytes=16,
            host_ram_bytes=64,
            native_dtypes=("fp32",),
        )
        single_lin = ArchSpec(
            name="single_lin",
            modalities=(ModalitySpec("x", 8),),
            nodes=(BlockSpec("l0", "linear", ("x",), 8, 4),),
            output_node="l0",
        )
        rep_lin = diagnose_architecture_bottlenecks(single_lin, target=tiny_target)
        props_lin = propose_architecture_mutations(single_lin, rep_lin, target=tiny_target)
        assert all(p.mutation_kind != "carve_and_reinvest" for p in props_lin)

        # MEDIUM-9: bytes_per_param is threaded into _synth_carve_and_reinvest
        two_res_spec = ArchSpec(
            name="two_res",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("r0", "mlp", ("x",), 8, 8, config={"hidden_dim": 16}),
                BlockSpec("a0", "add", ("x", "r0"), 8, 8),
                BlockSpec("r1", "mlp", ("a0",), 8, 8, config={"hidden_dim": 16}),
                BlockSpec("a1", "add", ("a0", "r1"), 8, 8),
                BlockSpec("head", "linear", ("a1",), 8, 4),
            ),
            output_node="head",
        )
        # params: r0=280, r1=280, head=36 -> total=596; carving 1 -> 316; carving 2 -> 36
        # With bpp=8 and vram_bytes=2000: 316*4=1264 <= 2000 (wrong if hardcoded 4!),
        # whereas 316*8=2528 > 2000 so bpp=8 MUST carve both blocks (36*8=288 <= 2000)!
        target_bpp8 = TargetProfile(
            name="fp64_budget",
            peak_flops_fp32=1e9,
            peak_flops_bf16=1e9,
            peak_flops_int8=1e9,
            memory_bandwidth_bytes_s=1e9,
            pcie_bandwidth_bytes_s=1e9,
            vram_bytes=2000,
            host_ram_bytes=4096,
            native_dtypes=("fp32",),
        )
        rep_bpp8 = diagnose_architecture_bottlenecks(
            two_res_spec, target=target_bpp8, bytes_per_param=8
        )
        props_bpp8 = propose_architecture_mutations(
            two_res_spec, rep_bpp8, target=target_bpp8, bytes_per_param=8
        )
        carve_prop = next(p for p in props_bpp8 if p.mutation_kind == "carve_and_reinvest")
        assert carve_prop.params_after * 8 <= target_bpp8.vram_bytes
        assert carve_prop.preserves_budget is True

        # LOW-14: _synth_widen_bottleneck fallback anchors to spec.output_node (not dead tail)
        branch_spec = ArchSpec(
            name="dead_tail_branch",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("out_norm", "rmsnorm", ("x",), 8, 8),
                BlockSpec("dead_branch", "rmsnorm", ("out_norm",), 8, 8),
            ),
            output_node="out_norm",
        )
        assert branch_spec.topological_order[-1] == "dead_branch"
        x_f = rng.standard_normal((60, 4))
        e_f = np.sin(2.0 * x_f[:, :2])
        rep_branch = diagnose_architecture_bottlenecks(branch_spec, features=x_f, residuals=e_f)
        props_branch = propose_architecture_mutations(branch_spec, rep_branch, max_proposals=5)
        widen_prop = next(p for p in props_branch if p.mutation_kind == "widen_bottleneck")
        assert widen_prop.candidate_spec.output_node != "out_norm"
        assert widen_prop.candidate_spec.node_map()[
            widen_prop.candidate_spec.output_node
        ].inputs == ("out_norm",)

        # LOW-15: mismatched bottleneck_report.spec_digest rejected with arch.spec_mismatch
        with pytest.raises(ArchError) as exc_mm:
            propose_architecture_mutations(single_lin, rep_modern)
        assert exc_mm.value.code == "arch.spec_mismatch"

        # H3: Huge ArchSpec param count or byte footprint raises arch.overflow (not OverflowError)
        huge_params_spec = ArchSpec(
            name="huge_params",
            modalities=(ModalitySpec("x", 10**200),),
            nodes=(BlockSpec("lin", "linear", ("x",), 10**200, 10**200),),
            output_node="lin",
        )
        with pytest.raises(ArchError) as exc_ov_p:
            diagnose_architecture_bottlenecks(huge_params_spec)
        assert exc_ov_p.value.code == "arch.overflow"

        # total_params() fits in float64 (1e308), but total_params() * bytes_per_param overflows
        huge_bytes_spec = ArchSpec(
            name="huge_bytes",
            modalities=(ModalitySpec("x", 10**154),),
            nodes=(BlockSpec("lin", "linear", ("x",), 10**154, 10**154, config={"bias": False}),),
            output_node="lin",
        )
        with pytest.raises(ArchError) as exc_ov_b:
            diagnose_architecture_bottlenecks(huge_bytes_spec, bytes_per_param=4)
        assert exc_ov_b.value.code == "arch.overflow"


class TestOffPosixLazyImportsV11:
    def test_v11_pure_numpy_paths_zero_eager_torch_store_or_fcntl(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src_path = str(repo_root / "src")
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {src_path!r})\n"
            "sys.modules['fcntl'] = None\n"
            "import numpy as np\n"
            "from arah.arch.spec import ArchSpec, BlockSpec, ModalitySpec\n"
            "from arah.arch.diagnostics import (\n"
            "    ssm_stability_diagnostic,\n"
            "    audit_loop_self_correction,\n"
            "    diagnose_architecture_bottlenecks,\n"
            ")\n"
            "from arah.arch.ops import (\n"
            "    LosslessSpeculativeDecoder,\n"
            "    propose_architecture_mutations,\n"
            ")\n"
            "ssm_rep = ssm_stability_diagnostic([-5.0, -2.0], dt=0.5, discretization='euler')\n"
            "json.dumps(ssm_rep.to_json(), allow_nan=False)\n"
            "loop_rep = audit_loop_self_correction(\n"
            "    lambda x: 0.5 * x, lambda x: 0.5 * x + np.ones(4),\n"
            "    np.zeros(4), base_loops=2, extra_clean_loops=3,\n"
            ")\n"
            "json.dumps(loop_rep.to_json(), allow_nan=False)\n"
            "spec = ArchSpec('s', (ModalitySpec('x', 8),), (\n"
            "    BlockSpec('m', 'mlp', ('x',), 8, 8, config={'hidden_dim': 12}),\n"
            "    BlockSpec('n', 'layernorm', ('m',), 8, 8),\n"
            "), 'n')\n"
            "diag = diagnose_architecture_bottlenecks(spec, ssm_report=ssm_rep)\n"
            "json.dumps(diag.to_json(), allow_nan=False)\n"
            "props = propose_architecture_mutations(spec, diag, max_proposals=5)\n"
            "assert len(props) >= 2\n"
            "for p in props: json.dumps(p.to_json(), allow_nan=False)\n"
            "dec = LosslessSpeculativeDecoder(\n"
            "    lambda _: [0.5, 0.5], lambda _: [0.8, 0.2], gamma=2\n"
            ")\n"
            "res = dec.decode(max_new_tokens=16)\n"
            "json.dumps(res.to_json(), allow_nan=False)\n"
            "assert 'arah.store' not in sys.modules, 'arah.store eagerly imported!'\n"
            "assert sys.modules.get('fcntl') is None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

        # Verify diagnostics.py contains ZERO torch/fcntl/arah.store imports anywhere in its AST
        import ast

        diag_src = (repo_root / "src" / "arah" / "arch" / "diagnostics.py").read_text(
            encoding="utf-8"
        )
        diag_tree = ast.parse(diag_src)
        for node in ast.walk(diag_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("torch", "fcntl", "arah.store")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in ("torch", "fcntl", "arah.store")
                assert not mod.startswith(("torch.", "arah.store."))
