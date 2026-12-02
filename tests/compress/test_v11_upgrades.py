"""Tests for v11-1 compression/runtime performance, Hessian/GPTQ/water-filling, and
composite artifact upgrades."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch
from torch import nn

import arah
from arah._canonical import canonical_dumps, canonical_loads
from arah.compress import artifact as artifact_mod
from arah.compress.artifact import (
    ArtifactWeightsHandle,
    CompositeCompiledArtifact,
    build_composite_runtime,
    export_plain_safetensors,
    read_compiled,
    read_composite,
    write_compiled,
    write_composite,
)
from arah.compress.certificate import certify
from arah.compress.error import (
    DiagonalHessianQuantBound,
    OutlierInflationResult,
    codebook_pigeonhole_floor,
    diagonal_hessian_quant_ceiling,
    outlier_mse_inflation_wall,
)
from arah.compress.formats import (
    AliasOf,
    Cast,
    Drop,
    GPTQBlockResult,
    Int8Channel,
    Int8Group,
    Keep,
    gptq_compensate_block,
    pack,
    unpack,
)
from arah.compress.pareto import WaterFillingResult, water_filling_bit_allocation
from arah.compress.plan import CompressionPlan
from arah.compress.runtime import (
    BF16Linear,
    FP16Linear,
    Int4GroupLinear,
    Int8ChannelLinear,
    Int8GroupLinear,
    LowRankLinear,
    _inf_pair,
    _round_to_odd_f32_device,
    build_runtime,
    verify_runtime_effective,
)
from arah.donor import open as open_donor
from arah.errors import CheckpointError, CompressionError
from arah.tensor_id import TensorSpec


def _save_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


class _TinyNet(nn.Module):
    def __init__(self, n_layers: int = 8, dim: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=True) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class _SmallModel(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


class _AuthoredHead(arah.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        from arah.recipe import full

        self.scale = arah.weight(
            arah.Recipe.of(full(1.0, (dim,)), why="test head scale", author="tester")
        )


# ------------------------------------------------------------------ Item 1: O(T) open_weights


class TestOpenWeightsAndVerifyRuntimeEffective:
    def test_open_weights_parses_header_once_and_verify_runs_under_no_grad(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(0)
        n_layers = 12
        dim = 16
        ref_model = _TinyNet(n_layers=n_layers, dim=dim)
        donor_path = _save_st(tmp_path / "donor.safetensors", ref_model.state_dict())

        with open_donor(donor_path, budget_bytes=64 * 1024 * 1024) as d:
            plan = CompressionPlan(d)
            for i in range(n_layers):
                w_name = f"layers.{i}.weight"
                b_name = f"layers.{i}.bias"
                if i % 3 == 0:
                    plan.assign(w_name, Cast("bfloat16", compute_dtype="bfloat16"), why="bf16")
                elif i % 3 == 1:
                    plan.assign(
                        w_name,
                        Int8Channel(axis=0, scale_dtype="float16", compute_dtype="float32"),
                        why="int8",
                    )
                else:
                    plan.assign(w_name, Keep(), why="keep")
                plan.assign(b_name, Keep(), why="keep bias")
            plan.assign("norm.weight", Keep(), why="keep norm")
            plan.assign("norm.bias", Keep(), why="keep norm")

            cert, packed = certify(plan, keep_packed=True)
            art = write_compiled(plan, cert, tmp_path / "art", packed=packed)

        # Count safetensors header parses during open_weights() batch read across all tensors.
        header_calls = 0
        orig_read_header = artifact_mod.read_safetensors_header

        def _counting_header(*args: Any, **kwargs: Any) -> Any:
            nonlocal header_calls
            header_calls += 1
            return orig_read_header(*args, **kwargs)

        monkeypatch.setattr(artifact_mod, "read_safetensors_header", _counting_header)

        with art.open_weights() as handle:
            assert isinstance(handle, ArtifactWeightsHandle)
            assert not handle.closed
            for name in art.packed_tensors:
                pt = art.load_packed_from_handle(handle, name, verify_digest=True)
                assert len(pt) >= 1
        assert handle.closed
        assert header_calls == 1, f"expected 1 header parse across all tensors, got {header_calls}"

        # Build runtime model and verify O(T) single header parse + torch.no_grad() enforcement.
        rt_model = build_runtime(lambda: _TinyNet(n_layers=n_layers, dim=dim), art)
        header_calls = 0
        grad_states: list[bool] = []
        orig_dequant = Int8ChannelLinear.dequant_block

        def _spying_dequant(self: Int8ChannelLinear, r0: int, r1: int) -> torch.Tensor:
            grad_states.append(torch.is_grad_enabled())
            return orig_dequant(self, r0, r1)

        monkeypatch.setattr(Int8ChannelLinear, "dequant_block", _spying_dequant)

        with torch.enable_grad():
            assert verify_runtime_effective(rt_model, art) is True

        assert header_calls == 1, f"verify_runtime_effective parsed header {header_calls} times"
        assert grad_states
        assert all(not g for g in grad_states)

        # Tampering with a Keep tensor or a native BF16Linear tensor is still caught immediately.
        with torch.no_grad():
            rt_model.norm.weight[0] += 1e-4
        assert verify_runtime_effective(rt_model, art, raise_on_mismatch=False) is False
        with pytest.raises(CompressionError):
            verify_runtime_effective(rt_model, art, raise_on_mismatch=True)

        # Restore norm and tamper a BF16Linear weight instead.
        rt_model2 = build_runtime(lambda: _TinyNet(n_layers=n_layers, dim=dim), art)
        with torch.no_grad():
            bf16_layer = rt_model2.layers[0]
            assert isinstance(bf16_layer, BF16Linear)
            bf16_layer.weight[0, 0] = -bf16_layer.weight[0, 0] + 1.0
        assert verify_runtime_effective(rt_model2, art, raise_on_mismatch=False) is False


# ------------------------------------------------------------------ Item 2: Int8Channel FP32


class TestInt8ChannelFastPathAndModuleDtype:
    @pytest.mark.parametrize("scale_dtype", ["float16", "bfloat16"])
    @pytest.mark.parametrize("compute_dtype", ["float16", "bfloat16", "float32"])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_int8_channel_fp32_fast_path_exhaustive_bit_identical_to_fp64(
        self,
        scale_dtype: str,
        compute_dtype: str,
        axis: int,
    ) -> None:
        # Test a comprehensive grid including +0.0, subnormals, extremes, and random finite scales.
        q_vals = torch.arange(-127, 128, dtype=torch.int8)
        n_q = int(q_vals.numel())
        sd = torch.float16 if scale_dtype == "float16" else torch.bfloat16
        cd = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
            compute_dtype
        ]
        # Non-negative finite scales whose max product (127 * scale) fits in compute_dtype
        # (unpack strictly refuses overflow).
        max_scale = float(torch.finfo(cd).max) / 127.0
        all_bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16).view(sd)
        finite_scales = all_bits[
            torch.isfinite(all_bits)
            & (~torch.signbit(all_bits))
            & (all_bits.to(torch.float64) <= max_scale)
        ]
        # Pick ~512 scales spanning +0.0, smallest subnormals, normal boundary, and largest finites.
        edge = torch.cat(
            [
                finite_scales[:128],
                finite_scales[-128:],
                finite_scales[:: max(1, finite_scales.numel() // 256)],
            ]
        )
        n_s = int(edge.numel())
        if axis == 0:
            q_mat = q_vals.unsqueeze(0).expand(n_s, n_q).contiguous()
            layer = Int8ChannelLinear(
                n_q,
                n_s,
                axis=0,
                scale_dtype=scale_dtype,
                compute_dtype=compute_dtype,
                bias=False,  # type: ignore[arg-type]
            )
            layer.qweight.copy_(q_mat)
            layer.scale.copy_(edge)
            got = layer.dequant_block(0, n_s)
            ref = unpack(
                Int8Channel(axis=0, scale_dtype=scale_dtype, compute_dtype=compute_dtype),  # type: ignore[arg-type]
                pack_like := type(pack(Keep(), torch.zeros(1)))({"q": q_mat, "scale": edge}),
                TensorSpec((n_s, n_q), torch.float32),
            )
            del pack_like
        else:
            q_mat = q_vals.unsqueeze(1).expand(n_q, n_s).contiguous()
            layer = Int8ChannelLinear(
                n_s,
                n_q,
                axis=1,
                scale_dtype=scale_dtype,
                compute_dtype=compute_dtype,
                bias=False,  # type: ignore[arg-type]
            )
            layer.qweight.copy_(q_mat)
            layer.scale.copy_(edge)
            got = layer.dequant_block(0, n_q)
            ref = unpack(
                Int8Channel(axis=1, scale_dtype=scale_dtype, compute_dtype=compute_dtype),  # type: ignore[arg-type]
                type(pack(Keep(), torch.zeros(1)))({"q": q_mat, "scale": edge}),
                TensorSpec((n_q, n_s), torch.float32),
            )

        assert got.dtype == ref.dtype
        assert torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))

    def test_round_to_odd_f32_caches_inf_pair_and_survives_inference_mode(self) -> None:
        with torch.inference_mode():
            p1 = _inf_pair(torch.device("cpu"), torch.float32)
            out1 = _round_to_odd_f32_device(
                torch.tensor([1.0 + 2**-24, -1.0 - 2**-24], dtype=torch.float64)
            )
        p2 = _inf_pair(torch.device("cpu"), torch.float32)
        assert p1[0] is p2[0]
        assert p1[1] is p2[1]
        assert not p1[0].is_inference()
        out2 = _round_to_odd_f32_device(
            torch.tensor([1.0 + 2**-24, -1.0 - 2**-24], dtype=torch.float64)
        )
        assert torch.equal(out1.view(torch.int32), out2.view(torch.int32))

    def test_compressed_linear_readonly_dtype_property(self) -> None:
        layers = [
            (BF16Linear(8, 4), torch.bfloat16),
            (FP16Linear(8, 4), torch.float16),
            (Int8ChannelLinear(8, 4, scale_dtype="float16"), torch.float16),
            (
                Int8ChannelLinear(8, 4, scale_dtype="float16", compute_dtype="bfloat16"),
                torch.bfloat16,
            ),
            (Int8GroupLinear(8, 4, runtime_dtype=torch.float32), torch.float32),
            (Int4GroupLinear(8, 4, compute_dtype="float16"), torch.float16),
            (LowRankLinear(8, 4, rank=2, factor_dtype="bfloat16"), torch.bfloat16),
        ]
        for layer, expected_dt in layers:
            assert layer.dtype == expected_dt
            with pytest.raises(AttributeError):
                layer.dtype = torch.float64  # type: ignore[misc]


# ------------------------------------------------------------------ Item 3: Hessian & GPTQ


class TestHessianGPTQAndWaterFilling:
    def test_diagonal_hessian_quant_ceiling_and_quarter_per_bit_scaling(self) -> None:
        h = [2.0, 8.0, 4.0]
        s = [0.5, 0.25, 1.0]
        res = diagonal_hessian_quant_ceiling(h, s)
        assert isinstance(res, DiagonalHessianQuantBound)
        expected = 0.125 * (2.0 * 0.25 + 8.0 * 0.0625 + 4.0 * 1.0)
        assert res.worst_case_loss_ceiling == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert res.uniform_expected_loss == pytest.approx(expected / 3.0, rel=1e-12, abs=1e-15)
        assert res.per_bit_scaling_factor == 0.25
        assert res.ceiling_at_delta_bits(1) == pytest.approx(expected * 0.25)
        assert res.ceiling_at_delta_bits(2) == pytest.approx(expected / 16.0)
        assert res.n_coords == 3
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()
        json.dumps(res.to_json(), allow_nan=False)

        # Tensor input matches sequence input identically.
        res_t = diagonal_hessian_quant_ceiling(torch.tensor(h), torch.tensor(s))
        assert res_t == res

        # M4: OverflowError from 0.25 ** -600.0 or 10**400 wrapped cleanly as CompressionError!
        with pytest.raises(CompressionError) as ei_db:
            res.ceiling_at_delta_bits(-600.0)
        assert ei_db.value.code == "compress.overflow"
        with pytest.raises(CompressionError) as ei_big:
            res.ceiling_at_delta_bits(10**400)
        assert ei_big.value.code == "compress.overflow"

        with pytest.raises(CompressionError):
            diagonal_hessian_quant_ceiling([-1.0], [0.1])
        with pytest.raises(CompressionError):
            diagonal_hessian_quant_ceiling([1.0, 2.0], [0.1])

    def test_outlier_mse_inflation_wall_and_codebook_pigeonhole_floor(self) -> None:
        wall = outlier_mse_inflation_wall(10.0, 0.5)
        assert isinstance(wall, OutlierInflationResult)
        assert wall.amplitude_ratio == pytest.approx(20.0)
        assert wall.mse_inflation_factor == pytest.approx(400.0)
        assert wall.wasted_bits == pytest.approx(math.log2(20.0))
        assert canonical_loads(canonical_dumps(wall.to_json())) == wall.to_json()
        json.dumps(wall.to_json(), allow_nan=False)

        assert codebook_pigeonhole_floor(0.6, n_points=10, n_codewords=4) == pytest.approx(0.3)
        assert codebook_pigeonhole_floor(0.6, n_points=10, n_codewords=10) == 0.0
        assert codebook_pigeonhole_floor(0.6, n_points=10, n_codewords=16) == 0.0

        # M4: Huge Python ints (10**400) raise CompressionError, never raw OverflowError.
        with pytest.raises(CompressionError) as ei_om:
            outlier_mse_inflation_wall(10**400, 1.0)
        assert ei_om.value.code == "compress.overflow"
        with pytest.raises(CompressionError) as ei_cp:
            codebook_pigeonhole_floor(10**400, 4, 2)
        assert ei_cp.value.code == "compress.overflow"

        with pytest.raises(CompressionError):
            outlier_mse_inflation_wall(1.0, 0.0)
        with pytest.raises(CompressionError):
            codebook_pigeonhole_floor(-0.1, 4, 2)
        with pytest.raises(CompressionError):
            codebook_pigeonhole_floor(0.5, 4, 0)

    def test_gptq_compensate_block_exact_2x2_and_correlated_loss_reduction(self) -> None:
        # Exact analytical 2x2 verification: H = [[2, 1], [1, 2]]
        h_mat = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        h_inv = torch.linalg.inv(h_mat)
        u_chol = torch.linalg.cholesky(h_inv, upper=True)
        l_chol = torch.linalg.cholesky(h_inv, upper=False)

        w = torch.tensor([[1.3, 0.0]], dtype=torch.float64)
        # Quantize col 0 with step 1.0 (q0=1.0, err=0.3), keep col 1 continuous (step=0.0):
        # exact OBQ compensation shifts w1 to +0.15, cutting loss from 0.09 -> 0.0675!
        res_u = gptq_compensate_block(w, u_chol, torch.tensor([[1.0, 0.0]]), block_size=2)
        res_l = gptq_compensate_block(w, l_chol, torch.tensor([[1.0, 0.0]]), block_size=2)
        assert isinstance(res_u, GPTQBlockResult)
        assert res_u.quantized_weight[0, 0].item() == pytest.approx(1.0)
        assert res_u.quantized_weight[0, 1].item() == pytest.approx(0.15, abs=1e-12)
        assert res_u.rtn_quadratic_loss == pytest.approx(0.09, abs=1e-12)
        assert res_u.gptq_quadratic_loss == pytest.approx(0.0675, abs=1e-12)
        assert res_u.loss_reduction == pytest.approx(0.0225, abs=1e-12)
        assert res_u.obq_certificate_residual < 1e-14
        assert torch.allclose(res_u.quantized_weight, res_l.quantized_weight, atol=1e-14)
        assert canonical_loads(canonical_dumps(res_u.to_json())) == res_u.to_json()
        json.dumps(res_u.to_json(), allow_nan=False)

        # H5: When rtn_loss == 0.0 and gptq_loss > 0.0 (or ratio overflows float64),
        # loss_ratio is None (never math.inf) so allow_nan=False JSON always succeeds!
        u_skew = torch.tensor(
            [
                [4e169, -6e169, -9.3e169],
                [0.0, 2e169, 3e169],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        w_skew = torch.tensor([[0.4, 0.02, 0.0]], dtype=torch.float64)
        res_skew = gptq_compensate_block(w_skew, u_skew, 1.0, block_size=3)
        assert res_skew.rtn_quadratic_loss == 0.0
        assert res_skew.gptq_quadratic_loss > 0.0
        assert res_skew.loss_ratio is None
        json.dumps(res_skew.to_json(), allow_nan=False)

        # M4: Huge Python ints (10**400) for step_sizes raise CompressionError, never OverflowError.
        with pytest.raises(CompressionError) as ei_st1:
            gptq_compensate_block(w, u_chol, 10**400)
        assert ei_st1.value.code == "compress.overflow"
        with pytest.raises(CompressionError) as ei_st2:
            gptq_compensate_block(w, u_chol, [10**400, 1.0])
        assert ei_st2.value.code == "compress.overflow"

        # Strongly correlated 32-col SPD Hessian: GPTQ beats RTN and is block-size invariant!
        torch.manual_seed(42)
        a = torch.randn(32, 8, dtype=torch.float64)
        h_big = a @ a.T + 0.05 * torch.eye(32, dtype=torch.float64)
        u_big = torch.linalg.cholesky(torch.linalg.inv(h_big), upper=True)
        w_big = torch.randn(12, 32, dtype=torch.float64)

        r_blk8 = gptq_compensate_block(w_big, u_big, 0.25, block_size=8)
        r_blk1 = gptq_compensate_block(w_big, u_big, 0.25, block_size=1)
        assert torch.allclose(r_blk8.quantized_weight, r_blk1.quantized_weight, atol=1e-12)
        assert r_blk8.gptq_quadratic_loss < r_blk8.rtn_quadratic_loss
        assert r_blk8.loss_reduction > 0.0
        assert r_blk8.obq_certificate_residual < 1e-10

        # Non-triangular matrix rejected
        with pytest.raises(CompressionError):
            gptq_compensate_block(w, h_inv, 0.5)

    def test_water_filling_bit_allocation_exact_am_gm_and_box_kkt(self) -> None:
        # Interior unconstrained case: hits exact AM-GM distortion floor!
        weights = {"attn": 16.0, "mlp": 4.0, "norm": 1.0, "embed": 4.0}
        res = water_filling_bit_allocation(weights, avg_bits=6.0, min_bits=2.0, max_bits=16.0)
        assert isinstance(res, WaterFillingResult)
        assert res.clipped is False
        assert sum(res.bits) / len(res.bits) == pytest.approx(6.0, abs=1e-12)
        # Equal per-layer distortion w_i * 4^{-b_i*}!
        per_layer_dist = [
            w * (4.0 ** (-b)) for w, b in zip(weights.values(), res.bits, strict=True)
        ]
        assert max(per_layer_dist) - min(per_layer_dist) < 1e-12
        assert res.allocated_distortion == pytest.approx(res.am_gm_distortion_floor, rel=1e-12)
        assert res.distortion_ratio_vs_uniform == pytest.approx(
            res.geometric_mean_weight / res.arithmetic_mean_weight, rel=1e-12
        )
        assert res.allocated_distortion < res.uniform_distortion
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()
        json.dumps(res.to_json(), allow_nan=False)

        # M4: Huge Python ints (10**400) raise CompressionError, never OverflowError.
        with pytest.raises(CompressionError) as ei_wf1:
            water_filling_bit_allocation([10**400, 1.0], avg_bits=4.0)
        assert ei_wf1.value.code == "compress.overflow"
        with pytest.raises(CompressionError) as ei_wf2:
            water_filling_bit_allocation([1.0, 2.0], avg_bits=10**400, max_bits=10**400)
        assert ei_wf2.value.code == "compress.overflow"

        # Box-constrained case (extreme weight span forces clamping at min_bits and max_bits).
        extreme = [1e6, 100.0, 1.0, 1e-6]
        res_c = water_filling_bit_allocation(extreme, avg_bits=4.0, min_bits=2.0, max_bits=8.0)
        assert res_c.clipped is True
        assert sum(res_c.bits) / len(res_c.bits) == pytest.approx(4.0, abs=1e-12)
        assert all(2.0 - 1e-12 <= b <= 8.0 + 1e-12 for b in res_c.bits)
        assert res_c.allocated_distortion >= res_c.am_gm_distortion_floor - 1e-12
        assert res_c.allocated_distortion < res_c.uniform_distortion
        # Interior free coordinates must share equal marginal distortion w_i * 4^{-b_i}
        free_dists = [
            w * (4.0 ** (-b))
            for w, b in zip(extreme, res_c.bits, strict=True)
            if 2.0 + 1e-9 < b < 8.0 - 1e-9
        ]
        if len(free_dists) >= 2:
            assert max(free_dists) - min(free_dists) < 1e-9

        with pytest.raises(CompressionError):
            water_filling_bit_allocation([1.0, 0.0], avg_bits=4.0)
        with pytest.raises(CompressionError):
            water_filling_bit_allocation([1.0, 2.0], avg_bits=1.0, min_bits=2.0)


# ------------------------------------------------------------------ Item 4: Composite & API


class TestPlanCertArtifactErgonomicsAndComposite:
    def test_plan_no_mutable_default_and_cert_active_dropped_properties(
        self, tmp_path: Path
    ) -> None:
        sig = inspect.signature(CompressionPlan.__init__)
        assert sig.parameters["exclude"].default is None

        donor_path = _save_st(
            tmp_path / "m.safetensors",
            {
                "a.weight": torch.randn(4, 4),
                "b.weight": torch.randn(4, 4),
                "dead.weight": torch.randn(4, 4),
            },
        )
        with open_donor(donor_path, budget_bytes=16 * 1024 * 1024) as d:
            plan = CompressionPlan(d)
            plan.assign("a.weight", Keep(), why="keep a")
            plan.assign("b.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="cast b")
            plan.assign("dead.weight", Drop("unreached"), why="drop dead")
            cert, _ = certify(plan, keep_packed=False)
            assert cert.active_tensors == ("a.weight", "b.weight")
            assert cert.dropped_tensors == ("dead.weight",)

    def test_write_compiled_overwrite_read_allow_extra_and_export_plain_safetensors(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(1)
        m = _SmallModel(dim=8)
        sd = m.state_dict()
        # Tie fc2.weight equal to fc1.weight to test AliasOf export as well!
        sd["fc2.weight"] = sd["fc1.weight"].clone()
        donor_path = _save_st(tmp_path / "d.safetensors", sd)
        art_dir = tmp_path / "compiled"

        with open_donor(donor_path, budget_bytes=16 * 1024 * 1024) as d:
            plan = CompressionPlan(d)
            plan.assign("fc1.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16")
            plan.assign("fc1.bias", Keep(), why="keep bias")
            plan.assign("fc2.weight", AliasOf("fc1.weight"), why="tied")
            plan.embed(_AuthoredHead(8), "head")
            cert, packed = certify(plan, keep_packed=True)
            art1 = write_compiled(plan, cert, art_dir, packed=packed)

            # Default overwrite=False refuses existing directory.
            with pytest.raises(CompressionError):
                write_compiled(plan, cert, art_dir, packed=packed, overwrite=False)

            # overwrite=True atomically replaces an existing compiled artifact directory.
            art2 = write_compiled(plan, cert, art_dir, packed=packed, overwrite=True)
            assert art2.manifest_digest == art1.manifest_digest

            # overwrite=True refuses arbitrary non-artifact directories and symlinks.
            unrelated = tmp_path / "unrelated"
            unrelated.mkdir()
            (unrelated / "notes.txt").write_text("do not delete", encoding="utf-8")
            with pytest.raises(CompressionError):
                write_compiled(plan, cert, unrelated, packed=packed, overwrite=True)
            assert (unrelated / "notes.txt").exists()

            # M1: overwrite=True refuses decoy directories whose manifest.json lacks
            # format="arah-compiled-v1" (never deleting unrelated user files!).
            decoy_art = tmp_path / "decoy_art"
            decoy_art.mkdir()
            (decoy_art / "manifest.json").write_text('{"format": "not-arah"}', encoding="utf-8")
            (decoy_art / "weights.safetensors").write_text("user data", encoding="utf-8")
            with pytest.raises(CompressionError) as ei_decoy:
                write_compiled(plan, cert, decoy_art, packed=packed, overwrite=True)
            assert ei_decoy.value.code == "compress.exists"
            assert (decoy_art / "weights.safetensors").read_text(encoding="utf-8") == "user data"

            link = tmp_path / "art_link"
            link.symlink_to(art_dir)
            with pytest.raises(CompressionError):
                write_compiled(plan, cert, link, packed=packed, overwrite=True)

        # Sidecar files: refused by default, accepted with allow_extra_files.
        (art_dir / "config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(CheckpointError):
            read_compiled(art_dir)
        reloaded = read_compiled(art_dir, allow_extra_files=("config.json",))
        assert reloaded.manifest_digest == art2.manifest_digest

        # Export Keep/Cast/AliasOf + embedded artifact to plain safetensors!
        exported_path = export_plain_safetensors(reloaded, tmp_path / "plain.safetensors")
        loaded_plain = safetensors.torch.load_file(str(exported_path))
        assert set(loaded_plain) == {"fc1.weight", "fc1.bias", "fc2.weight", "head.scale"}
        assert loaded_plain["fc1.weight"].dtype == torch.bfloat16
        assert torch.equal(loaded_plain["fc1.weight"], loaded_plain["fc2.weight"])
        assert torch.equal(loaded_plain["fc1.bias"], sd["fc1.bias"])
        assert torch.equal(loaded_plain["head.scale"], torch.ones(8))

        # M1: export_plain_safetensors(..., overwrite=True) re-checks target right before
        # os.replace, refusing if target was concurrently swapped for a symlink!
        victim = tmp_path / "victim.txt"
        victim.write_text("precious", encoding="utf-8")
        race_target = tmp_path / "race.safetensors"
        race_target.write_bytes(b"old")
        orig_write_st = artifact_mod._io.write_safetensors

        def _swap_during_write(*args: Any, **kwargs: Any) -> str:
            res_sha = orig_write_st(*args, **kwargs)
            race_target.unlink()
            race_target.symlink_to(victim)
            return res_sha

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(artifact_mod._io, "write_safetensors", _swap_during_write)
            with pytest.raises(CompressionError) as ei_race:
                export_plain_safetensors(reloaded, race_target, overwrite=True)
            assert ei_race.value.code == "compress.unsafe_path"
        assert victim.read_text(encoding="utf-8") == "precious"

        # Quantized artifacts are strictly refused by export_plain_safetensors.
        with open_donor(donor_path, budget_bytes=16 * 1024 * 1024) as d:
            q_plan = CompressionPlan(d)
            q_plan.assign("fc1.weight", Int8Channel(), why="q")
            q_plan.assign("fc1.bias", Keep(), why="k")
            q_plan.assign("fc2.weight", Keep(), why="k")
            q_cert, q_packed = certify(q_plan, keep_packed=True)
            q_art = write_compiled(q_plan, q_cert, tmp_path / "q_art", packed=q_packed)
        with pytest.raises(CompressionError) as ei:
            export_plain_safetensors(q_art, tmp_path / "bad.safetensors")
        assert ei.value.code == "compress.export_unsupported"

    def test_composite_compiled_artifact_write_read_verify_and_runtime(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(7)
        m_a = _SmallModel(dim=8)
        m_b = _SmallModel(dim=8)
        d_a_path = _save_st(tmp_path / "donor_a.safetensors", m_a.state_dict())
        d_b_path = _save_st(tmp_path / "donor_b.safetensors", m_b.state_dict())

        with (
            open_donor(d_a_path, budget_bytes=16 * 1024 * 1024) as da,
            open_donor(d_b_path, budget_bytes=16 * 1024 * 1024) as db,
        ):
            plan_a = CompressionPlan(da)
            plan_a.assign("fc1.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16")
            plan_a.assign("fc1.bias", Keep(), why="keep")
            plan_a.assign("fc2.weight", Int8Channel(compute_dtype="float32"), why="int8")
            cert_a, packed_a = certify(plan_a, keep_packed=True)
            art_a = write_compiled(plan_a, cert_a, tmp_path / "art_a", packed=packed_a)

            plan_b = CompressionPlan(db)
            plan_b.assign("fc1.weight", Int8Group(group=32, compute_dtype="float32"), why="int8g")
            plan_b.assign("fc1.bias", Keep(), why="keep")
            plan_b.assign("fc2.weight", Cast("float16", compute_dtype="float16"), why="fp16")
            cert_b, _ = certify(plan_b, keep_packed=False)

            comp_dir = tmp_path / "composite"
            # Bundle one pre-written CompiledArtifact and one (plan, cert) tuple!
            comp = write_composite(
                {"encoder": art_a, "decoder": (plan_b, cert_b)},
                comp_dir,
            )
            assert isinstance(comp, CompositeCompiledArtifact)
            assert len(comp.components) == 2
            assert len(comp.donor_digests) == 2
            assert comp.partition_exact is True
            assert comp.accounted_params == (cert_a.accounted_params + cert_b.accounted_params)
            assert comp.total_donor_params == comp.accounted_params
            assert len(comp.composite_digest) == 64
            assert comp.digest == comp.composite_digest

            # Refuses < 2 components and refuses duplicate donors by default.
            with pytest.raises(CompressionError):
                write_composite({"only_one": art_a}, tmp_path / "comp_bad1")
            with pytest.raises(CompressionError):
                write_composite({"c1": art_a, "c2": art_a}, tmp_path / "comp_dup")

            # M1: write_composite(overwrite=True) succeeds on genuine composite artifact,
            # and strictly refuses decoy composites (wrong format, extra files in components/,
            # or symlink inside components/) without deleting anything!
            comp_ov = write_composite(
                {"encoder": art_a, "decoder": (plan_b, cert_b)},
                comp_dir,
                overwrite=True,
            )
            assert comp_ov.composite_digest == comp.composite_digest

            decoy_comp = tmp_path / "decoy_comp"
            (decoy_comp / "components" / "c1").mkdir(parents=True)
            (decoy_comp / "components" / "c2").mkdir(parents=True)
            (decoy_comp / "composite_manifest.json").write_text(
                '{"format":"arah-composite-v1"}', encoding="utf-8"
            )
            for cname in ("c1", "c2"):
                (decoy_comp / "components" / cname / "manifest.json").write_text(
                    '{"format":"arah-compiled-v1"}', encoding="utf-8"
                )
                (decoy_comp / "components" / cname / "weights.safetensors").write_text(
                    "ok", encoding="utf-8"
                )
            # Sneak an extra user file inside components/c1 -> MUST REFUSE!
            extra_user = decoy_comp / "components" / "c1" / "precious.txt"
            extra_user.write_text("keep me", encoding="utf-8")
            with pytest.raises(CompressionError) as ei_dc:
                write_composite(
                    {"encoder": art_a, "decoder": (plan_b, cert_b)},
                    decoy_comp,
                    overwrite=True,
                )
            assert ei_dc.value.code == "compress.exists"
            assert extra_user.read_text(encoding="utf-8") == "keep me"

            # Remove extra file, replace c2's manifest with wrong format -> MUST REFUSE!
            extra_user.unlink()
            (decoy_comp / "components" / "c2" / "manifest.json").write_text(
                '{"format":"other"}', encoding="utf-8"
            )
            with pytest.raises(CompressionError) as ei_dc2:
                write_composite(
                    {"encoder": art_a, "decoder": (plan_b, cert_b)},
                    decoy_comp,
                    overwrite=True,
                )
            assert ei_dc2.value.code == "compress.exists"

            # Replace c2 dir with a symlink -> MUST REFUSE with compress.unsafe_path!
            (decoy_comp / "components" / "c2" / "manifest.json").unlink()
            (decoy_comp / "components" / "c2" / "weights.safetensors").unlink()
            (decoy_comp / "components" / "c2").rmdir()
            assert art_a.path is not None
            (decoy_comp / "components" / "c2").symlink_to(art_a.path)
            with pytest.raises(CompressionError) as ei_dc3:
                write_composite(
                    {"encoder": art_a, "decoder": (plan_b, cert_b)},
                    decoy_comp,
                    overwrite=True,
                )
            assert ei_dc3.value.code == "compress.unsafe_path"

        # Read back and verify full integrity.
        reloaded = read_composite(comp_dir, verify="full")
        assert reloaded.composite_digest == comp.composite_digest
        assert reloaded.accounted_params == comp.accounted_params

        # Build composite runtime and verify every component bit-for-bit!
        models = build_composite_runtime(
            {"encoder": lambda: _SmallModel(8), "decoder": lambda: _SmallModel(8)},
            reloaded,
        )
        assert set(models) == {"encoder", "decoder"}
        assert verify_runtime_effective(models["encoder"], reloaded.components["encoder"]) is True
        assert verify_runtime_effective(models["decoder"], reloaded.components["decoder"]) is True

        # Tampering with one component's weights.safetensors is caught by read_composite.
        w_file = comp_dir / "components" / "encoder" / "weights.safetensors"
        raw = bytearray(w_file.read_bytes())
        raw[-1] ^= 0xFF
        w_file.write_bytes(bytes(raw))
        with pytest.raises(CheckpointError):
            read_composite(comp_dir, verify="full")
