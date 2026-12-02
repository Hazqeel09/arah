"""Tests for ``arah.tgt.profile`` and PEP 562 lazy off-POSIX ``arah.tgt`` exports."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types

import pytest
import torch
from torch import nn

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import TargetError
from arah.tgt import (
    TARGET_PRESETS,
    ModelProfileReport,
    ModuleProfile,
    TargetProfile,
    get_target_preset,
    profile_model_on_target,
)
from arah.tgt.profile import (
    PreflightBudgetReport,
    _capture_cuda_vram_multi,
    _check_device_target_match,
    _extract_gpu_skus,
    _is_oom_exception,
    _unique_tensor_bytes,
    preflight_budget,
)


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.norm = nn.LayerNorm(32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.norm(self.fc1(x))))


class _ConvEmbedAttnNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, 16)
        self.conv1 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
        self.attn = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
        self.proj = nn.Linear(16, 4)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens)  # (B, L, D)
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        attn_out, _ = self.attn(h, h, h)
        return self.proj(attn_out)


class _Conv2dRMSNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.rms = nn.RMSNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)  # (B, 8, H, W)
        return self.rms(y.permute(0, 2, 3, 1))


class _FailingModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.lin(x)
        raise RuntimeError("boom during forward")


class TestLazyOffPosixImport:
    def test_lazy_import_off_posix_no_eager_submodules_or_store(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['fcntl'] = None\n"
            "import arah.tgt as tgt\n"
            "for mod in (\n"
            "    'arah.store',\n"
            "    'arah.store.repo',\n"
            "    'arah.tgt.profile',\n"
            "    'arah.tgt.roofline',\n"
            "    'arah.tgt.schedule',\n"
            "):\n"
            "    assert mod not in sys.modules, f'unexpected eager import: {mod}'\n"
            "assert tgt.__dir__() == list(tgt.__all__)\n"
            "assert set(dir(tgt)) == set(tgt.__all__)\n"
            "p = tgt.get_target_preset('rtx_5060_8gb_16gb_ram')\n"
            "assert p.vram_bytes == 8 * 1024**3\n"
            "assert 'arah.store' not in sys.modules\n"
            "b = tgt.amdahl_speedup_bound(0.2, 4.0)\n"
            "assert b.speedup > 1.0\n"
            "r = tgt.minimum_live_buffer_schedule((), {'a': 4}, ('a',))\n"
            "assert r.peak_live_bytes == 4\n"
            "spec = tgt.StepPrecisionSpec((1.0, 1.0), (1.0, 1.0), 0.0, 1.0)\n"
            "sched = tgt.plan_step_aware_precision(spec, target=p)\n"
            "assert sched.feasible is True\n"
            "assert 'arah.store' not in sys.modules\n"
            "assert sys.modules.get('fcntl') is None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_ast_no_top_level_store_fcntl_or_torch_imports(self) -> None:
        import ast
        from pathlib import Path

        tgt_dir = Path(__file__).resolve().parents[2] / "src" / "arah" / "tgt"
        for filename in ("__init__.py", "profile.py", "roofline.py", "schedule.py"):
            tree = ast.parse((tgt_dir / filename).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name not in ("fcntl", "torch", "arah.store"), (
                            f"{filename} eagerly imports {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    forbidden = mod in ("fcntl", "torch", "arah.store") or mod.startswith(
                        ("torch.", "arah.store.")
                    )
                    assert not forbidden, f"{filename} eagerly imports from {mod}"

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import arah.tgt as tgt

        with pytest.raises(AttributeError):
            _ = tgt.does_not_exist  # type: ignore[attr-defined]


class TestTargetPresetsAndProfile:
    @pytest.mark.parametrize(
        "preset_name",
        [
            "rtx_5060_8gb_16gb_ram",
            "rtx_3090_24gb",
            "edge_cpu_4gb",
            "datacenter_h100_80gb",
        ],
    )
    def test_builtin_presets_exist_and_roundtrip_canonical_json(self, preset_name: str) -> None:
        profile = get_target_preset(preset_name)
        assert preset_name in TARGET_PRESETS
        assert profile.name == preset_name
        assert profile.peak_flops_fp32 > 0.0
        assert profile.peak_flops_bf16 > 0.0
        assert profile.peak_flops_int8 > 0.0
        assert profile.memory_bandwidth_bytes_s > 0.0
        assert profile.pcie_bandwidth_bytes_s > 0.0
        assert profile.vram_bytes > 0
        assert profile.host_ram_bytes > 0
        assert len(profile.native_dtypes) >= 1

        payload = profile.to_json()
        assert canonical_dumps(payload) == profile.canonical_json()
        assert canonical_digest(payload) == profile.canonical_digest()
        restored = TargetProfile.from_json(payload)
        assert restored == profile

    def test_rtx_5060_memory_capacities(self) -> None:
        p = get_target_preset("rtx_5060_8gb_16gb_ram")
        assert p.vram_bytes == 8 * 1024**3
        assert p.host_ram_bytes == 16 * 1024**3

    def test_target_presets_mapping_is_immutable(self) -> None:
        with pytest.raises(TypeError):
            TARGET_PRESETS["custom"] = get_target_preset("edge_cpu_4gb")  # type: ignore[index]

    def test_unknown_preset_raises_target_error(self) -> None:
        with pytest.raises(TargetError) as exc_info:
            get_target_preset("nonexistent_gpu")
        assert exc_info.value.code == "tgt.unknown_preset"

    @pytest.mark.parametrize("bad_name", ["", "   ", 123, None, True])
    def test_invalid_preset_name_raises_target_error(self, bad_name: object) -> None:
        with pytest.raises(TargetError) as exc_info:
            get_target_preset(bad_name)  # type: ignore[arg-type]
        assert exc_info.value.code == "tgt.invalid"

    @pytest.mark.parametrize(
        ("field", "bad_val"),
        [
            ("name", ""),
            ("name", 42),
            ("peak_flops_fp32", 0.0),
            ("peak_flops_fp32", -1.0),
            ("peak_flops_fp32", float("nan")),
            ("peak_flops_fp32", float("inf")),
            ("peak_flops_fp32", True),
            ("peak_flops_fp32", 1 + 2j),
            ("peak_flops_fp32", 10**400),
            ("peak_flops_bf16", -5.0),
            ("peak_flops_int8", float("nan")),
            ("memory_bandwidth_bytes_s", 0.0),
            ("pcie_bandwidth_bytes_s", -10.0),
            ("vram_bytes", -1),
            ("vram_bytes", True),
            ("vram_bytes", 1.5),
            ("host_ram_bytes", 0),
            ("host_ram_bytes", False),
            ("native_dtypes", ()),
            ("native_dtypes", ("",)),
        ],
    )
    def test_target_profile_strict_validation(self, field: str, bad_val: object) -> None:
        base: dict[str, object] = {
            "name": "test_target",
            "peak_flops_fp32": 1e12,
            "peak_flops_bf16": 2e12,
            "peak_flops_int8": 4e12,
            "memory_bandwidth_bytes_s": 100e9,
            "pcie_bandwidth_bytes_s": 16e9,
            "vram_bytes": 1024**3,
            "host_ram_bytes": 2 * 1024**3,
            "native_dtypes": ("fp32", "bf16"),
        }
        base[field] = bad_val
        with pytest.raises(TargetError):
            TargetProfile(**base)  # type: ignore[arg-type]

    def test_negative_zero_canonicalization_in_module_profile(self) -> None:
        mp = ModuleProfile(
            module_name="fc",
            param_bytes=64,
            activation_bytes=32,
            flops=0,
            latency_ms=-0.0,
            arithmetic_intensity=-0.0,
            bottleneck="memory_bound",
        )
        assert math.copysign(1.0, mp.latency_ms) == 1.0
        assert math.copysign(1.0, mp.arithmetic_intensity) == 1.0
        assert ModuleProfile.from_json(mp.to_json()) == mp


class TestProfileModelOnTarget:
    def test_profile_tiny_net_exact_params_activations_flops_and_hook_cleanup(self) -> None:
        model = _TinyNet().eval()
        x = torch.randn(4, 16)
        target = get_target_preset("rtx_5060_8gb_16gb_ram")

        report = profile_model_on_target(
            model,
            x,
            target=target,
            measure_wall_ms=True,
            n_warmup=1,
            n_runs=2,
        )
        assert isinstance(report, ModelProfileReport)
        assert report.target_name == target.name
        assert report.fits_in_vram is True
        assert report.fits_in_ram is True
        assert report.streaming_recommended is False
        assert report.streaming_recommendation is None
        assert report.measured_wall_ms is not None
        assert report.measured_wall_ms >= 0.0
        assert report.roofline_floor_ms >= 0.0

        # Exact parameter bytes check
        expected_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        assert report.weight_bytes == expected_param_bytes
        assert report.total_vram_bytes == report.weight_bytes + report.activation_bytes

        # Check per-module breakdown
        by_name = {m.module_name: m for m in report.modules}
        assert set(by_name) == {"fc1", "norm", "act", "fc2"}
        # fc1: (4, 16) -> (4, 32), 2*4*16*32 + 4*32 = 4224 FLOPs
        assert by_name["fc1"].flops == 2 * 4 * 16 * 32 + 4 * 32
        assert by_name["fc1"].activation_bytes == 4 * 32 * 4
        assert by_name["fc1"].param_bytes == (16 * 32 + 32) * 4
        # fc2: (4, 32) -> (4, 8), 2*4*32*8 + 4*8 = 2080 FLOPs
        assert by_name["fc2"].flops == 2 * 4 * 32 * 8 + 4 * 8
        assert by_name["norm"].flops > 0

        # Verify ZERO hooks left behind on any module
        for mod in model.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0

        # Round-trip canonical JSON
        restored = ModelProfileReport.from_json(report.to_json())
        assert restored == report
        assert canonical_digest(report.to_json()) == report.canonical_digest()

    def test_profile_conv_embedding_attention_and_rmsnorm(self) -> None:
        target = get_target_preset("edge_cpu_4gb")

        net1 = _ConvEmbedAttnNet().eval()
        tokens = torch.randint(0, 32, (2, 6))
        rep1 = profile_model_on_target(net1, tokens, target=target, measure_wall_ms=False)
        assert rep1.measured_wall_ms is None
        by_name1 = {m.module_name: m for m in rep1.modules}
        assert by_name1["emb"].flops == 0
        assert by_name1["emb"].bottleneck == "memory_bound"
        assert by_name1["conv1"].flops > 0
        assert by_name1["attn"].flops > 0
        assert by_name1["proj"].flops > 0
        # Ensure MultiheadAttention's internal out_proj is not double-counted
        assert "attn.out_proj" not in by_name1

        net2 = _Conv2dRMSNet().eval()
        img = torch.randn(2, 3, 8, 8)
        rep2 = profile_model_on_target(net2, img, target=target, measure_wall_ms=False)
        by_name2 = {m.module_name: m for m in rep2.modules}
        assert by_name2["conv"].flops == 2 * 8 * 8 * 8 * (2 * 3 * 3 * 3 + 1)
        assert by_name2["rms"].flops == 4 * (2 * 8 * 8 * 8)

    def test_streaming_recommendation_when_weights_exceed_vram(self) -> None:
        model = _TinyNet().eval()
        x = torch.randn(2, 16)
        tiny_vram_target = TargetProfile(
            name="tiny_vram_card",
            peak_flops_fp32=1e12,
            peak_flops_bf16=2e12,
            peak_flops_int8=4e12,
            memory_bandwidth_bytes_s=200e9,
            pcie_bandwidth_bytes_s=16e9,
            vram_bytes=256,  # smaller than _TinyNet weights
            host_ram_bytes=16 * 1024**3,
            native_dtypes=("fp32",),
        )
        report = profile_model_on_target(model, x, target=tiny_vram_target, measure_wall_ms=False)
        assert report.weight_bytes > tiny_vram_target.vram_bytes
        assert report.fits_in_vram is False
        assert report.fits_in_ram is True
        assert report.streaming_recommended is True
        assert report.streaming_recommendation is not None
        assert "stream" in report.streaming_recommendation.lower()

    def test_hooks_cleaned_up_unconditionally_on_forward_exception(self) -> None:
        model = _FailingModule().eval()
        x = torch.randn(2, 4)
        target = get_target_preset("rtx_5060_8gb_16gb_ram")

        with pytest.raises(RuntimeError, match="boom during forward"):
            profile_model_on_target(model, x, target=target, measure_wall_ms=False)

        for mod in model.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0

    def test_profile_input_validation_rejects_bad_args(self) -> None:
        model = _TinyNet().eval()
        x = torch.randn(2, 16)
        target = get_target_preset("rtx_5060_8gb_16gb_ram")

        with pytest.raises(TargetError):
            profile_model_on_target("not_a_model", x, target=target)  # type: ignore[arg-type]
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target="not_a_target")  # type: ignore[arg-type]
        with pytest.raises(TargetError):
            profile_model_on_target(model, None, target=target)  # type: ignore[arg-type]
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target=target, measure_wall_ms=1)  # type: ignore[arg-type]
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target=target, n_warmup=-1)
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target=target, n_warmup=True)
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target=target, n_runs=0)
        with pytest.raises(TargetError):
            profile_model_on_target(model, x, target=target, n_runs=False)
        with pytest.raises(TargetError):
            profile_model_on_target(model, (), target=target)
        with pytest.raises(TargetError):
            profile_model_on_target(model, {}, target=target)

    def test_profile_tied_weights_and_tuple_dict_inputs(self) -> None:
        class _TiedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(8, 8, bias=False)
                self.b = nn.Linear(8, 8, bias=False)
                self.b.weight = self.a.weight  # tied weight
                self.act = nn.ReLU()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.act(self.b(self.act(self.a(x))))

        net = _TiedNet().eval()
        x = torch.randn(2, 8)
        target = get_target_preset("rtx_3090_24gb")
        rep_tuple = profile_model_on_target(net, (x,), target=target, measure_wall_ms=False)
        rep_dict = profile_model_on_target(net, {"x": x}, target=target, measure_wall_ms=False)
        # Tied weight counted only once (8 * 8 * 4 = 256 bytes)
        assert rep_tuple.weight_bytes == 8 * 8 * 4
        assert rep_dict.weight_bytes == 8 * 8 * 4
        # Shared ReLU called twice -> accumulated FLOPs = 2 * 2 * 8 = 32
        by_name = {m.module_name: m for m in rep_tuple.modules}
        assert by_name["act"].flops == 2 * 2 * 8
        # Single-call peak activation bytes is 64B (2*8*4), not cumulative 128B
        assert by_name["act"].activation_bytes == 2 * (2 * 8 * 4)
        assert rep_tuple.peak_activation_bytes == 2 * 8 * 4
        assert rep_tuple == rep_dict

    @pytest.mark.parametrize("measure_wall_ms", [False, True])
    def test_profile_sibling_shared_module_hooked_once_and_nonneg_latency(
        self, measure_wall_ms: bool
    ) -> None:
        class _SiblingSharedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                shared = nn.Linear(8, 8)
                self.left = nn.Sequential(shared)
                self.right = nn.Sequential(shared)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.left(x) + self.right(x)

        net = _SiblingSharedNet().eval()
        x = torch.randn(3, 8)
        target = get_target_preset("rtx_5060_8gb_16gb_ram")

        report = profile_model_on_target(
            net,
            x,
            target=target,
            measure_wall_ms=measure_wall_ms,
            n_warmup=0,
            n_runs=2,
        )
        # Shared module hooked only once, invoked twice
        assert len(report.modules) == 1
        mp = report.modules[0]
        single_flops = 2 * 3 * 8 * 8 + 3 * 8
        single_act = 3 * 8 * 4
        assert mp.flops == 2 * single_flops
        assert mp.activation_bytes == 2 * single_act
        assert mp.latency_ms >= 0.0
        assert report.peak_activation_bytes == single_act
        assert report.weight_bytes == (8 * 8 + 8) * 4

        # Zero leftover hooks
        for mod in net.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0

    @pytest.mark.parametrize("measure_wall_ms", [False, True])
    def test_profile_reentrant_leaf_module_uses_timing_stack(self, measure_wall_ms: bool) -> None:
        class _ReentrantLeaf(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.eye(4))

            def forward(self, x: torch.Tensor, depth: int = 2) -> torch.Tensor:
                y = x @ self.weight
                if depth > 0:
                    return self(y, depth=depth - 1)
                return y

        class _Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.leaf = _ReentrantLeaf()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.leaf(x, depth=2)

        net = _Wrapper().eval()
        x = torch.randn(2, 4)
        target = get_target_preset("edge_cpu_4gb")
        report = profile_model_on_target(
            net,
            x,
            target=target,
            measure_wall_ms=measure_wall_ms,
            n_warmup=0,
            n_runs=2,
        )
        assert len(report.modules) == 1
        mp = report.modules[0]
        assert mp.latency_ms >= 0.0
        # 3 nested calls of (2, 4) fp32 -> 32B each
        assert mp.activation_bytes == 3 * (2 * 4 * 4)
        assert report.peak_activation_bytes == 2 * 4 * 4
        for mod in net.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0

    def test_profile_kwargs_attention_and_kwargs_leaf_input_bytes(self) -> None:
        class _PosAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                out, _ = self.attn(h, h, h)
                return out

        class _KwargsAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                out, _ = self.attn(query=h, key=h, value=h)
                return out

        class _KwargsLeaf(nn.Module):
            def forward(self, *, inp: torch.Tensor) -> torch.Tensor:
                return inp * 2.0

        class _KwargsNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.leaf = _KwargsLeaf()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.leaf(inp=x)

        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        h = torch.randn(2, 5, 16)
        rep_pos = profile_model_on_target(
            _PosAttn().eval(), h, target=target, measure_wall_ms=False
        )
        rep_kw = profile_model_on_target(
            _KwargsAttn().eval(), h, target=target, measure_wall_ms=False
        )
        assert rep_kw.modules[0].flops > 0
        assert rep_kw.modules[0].flops == rep_pos.modules[0].flops
        assert rep_kw.modules[0].arithmetic_intensity == rep_pos.modules[0].arithmetic_intensity

        # Leaf with only kwargs input accounts for input bytes in roofline traffic
        x = torch.randn(4, 16)
        rep_leaf = profile_model_on_target(
            _KwargsNet().eval(), x, target=target, measure_wall_ms=False
        )
        # Input (256B) + Output (256B) = 512B traffic -> roofline_floor_ms > 0
        expected_floor_ms = (512 / target.memory_bandwidth_bytes_s) * 1000.0
        assert rep_leaf.roofline_floor_ms == pytest.approx(expected_floor_ms, rel=1e-12)

    def test_profile_peak_activation_bytes_tracks_single_call_peak_and_dtype_case(self) -> None:
        class _MultiCallActNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc_small = nn.Linear(8, 4)
                self.fc_big = nn.Linear(4, 12)
                self.act = nn.ReLU()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.act(self.fc_small(x))  # (2, 4) -> 32B
                return self.act(self.fc_big(h))  # (2, 12) -> 96B

        net = _MultiCallActNet().eval()
        x = torch.randn(2, 8)
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        report = profile_model_on_target(net, x, target=target, dtype="BF16", measure_wall_ms=False)
        assert report.dtype == "bf16"
        by_name = {m.module_name: m for m in report.modules}
        # Cumulative activation bytes for act = 32 + 96 = 128B, single-call peak = 96B
        assert by_name["act"].activation_bytes == 128
        assert report.peak_activation_bytes == 96

    def test_lone_utf16_surrogates_rejected_in_profile_types(self) -> None:
        surrogate = "\ud800"
        with pytest.raises(TargetError) as exc1:
            TargetProfile(
                name=surrogate,
                peak_flops_fp32=1e12,
                peak_flops_bf16=2e12,
                peak_flops_int8=4e12,
                memory_bandwidth_bytes_s=100e9,
                pcie_bandwidth_bytes_s=16e9,
                vram_bytes=1024,
                host_ram_bytes=2048,
                native_dtypes=("fp32",),
            )
        assert exc1.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc2:
            TargetProfile(
                name="ok",
                peak_flops_fp32=1e12,
                peak_flops_bf16=2e12,
                peak_flops_int8=4e12,
                memory_bandwidth_bytes_s=100e9,
                pcie_bandwidth_bytes_s=16e9,
                vram_bytes=1024,
                host_ram_bytes=2048,
                native_dtypes=(surrogate,),
            )
        assert exc2.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc3:
            get_target_preset(surrogate)
        assert exc3.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc4:
            ModuleProfile(
                module_name=surrogate,
                param_bytes=0,
                activation_bytes=0,
                flops=0,
                latency_ms=0.0,
                arithmetic_intensity=0.0,
                bottleneck="memory_bound",
            )
        assert exc4.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc5:
            ModelProfileReport(
                target_name="ok",
                dtype="fp32",
                modules=(),
                weight_bytes=0,
                activation_bytes=0,
                peak_activation_bytes=0,
                total_vram_bytes=0,
                weight_vram_fraction=0.0,
                activation_vram_fraction=0.0,
                total_flops=0,
                measured_wall_ms=None,
                roofline_floor_ms=0.0,
                fits_in_vram=True,
                fits_in_ram=True,
                streaming_recommended=False,
                streaming_recommendation=surrogate,
                bottleneck="memory_bound",
            )
        assert exc5.value.code == "tgt.invalid"


class TestDeviceHonestyCudaVramAndPreflight:
    def test_cpu_model_on_gpu_target_flags_device_mismatch_honestly(self) -> None:
        model = _TinyNet().eval()
        x = torch.randn(4, 16)

        rep_gpu = profile_model_on_target(
            model, x, target=get_target_preset("rtx_3090_24gb"), measure_wall_ms=True, n_runs=2
        )
        assert rep_gpu.measured_device == "cpu"
        assert rep_gpu.device_matches_target is False
        assert rep_gpu.device_mismatch_warning is not None
        assert "cpu" in rep_gpu.device_mismatch_warning.lower()
        assert "rtx_3090_24gb" in rep_gpu.device_mismatch_warning
        assert rep_gpu.measured_peak_vram_bytes is None
        assert rep_gpu.measured_reserved_vram_bytes is None
        assert rep_gpu.usable_device_vram_bytes is None

        rep_cpu = profile_model_on_target(
            model, x, target=get_target_preset("edge_cpu_4gb"), measure_wall_ms=True, n_runs=2
        )
        assert rep_cpu.measured_device == "cpu"
        assert rep_cpu.device_matches_target is True
        assert rep_cpu.device_mismatch_warning is None

        # Round-trip full JSON and legacy 17-key JSON backwards compatibility
        full_json = rep_gpu.to_json()
        assert ModelProfileReport.from_json(full_json) == rep_gpu
        legacy_json = {
            k: v
            for k, v in full_json.items()
            if k
            not in {
                "measured_device",
                "device_matches_target",
                "device_mismatch_warning",
                "measured_peak_vram_bytes",
                "measured_reserved_vram_bytes",
                "usable_device_vram_bytes",
            }
        }
        legacy_restored = ModelProfileReport.from_json(legacy_json)
        assert legacy_restored.target_name == rep_gpu.target_name
        assert legacy_restored.total_vram_bytes == rep_gpu.total_vram_bytes
        assert legacy_restored.measured_device == "unknown"

        with pytest.raises(TargetError):
            profile_model_on_target(
                model,
                x,
                target=get_target_preset("edge_cpu_4gb"),
                measure_vram=1,  # type: ignore[arg-type]
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
    def test_cuda_real_vram_and_device_match_on_gpu(self) -> None:
        model = _TinyNet().eval().to("cuda:0")
        x = torch.randn(32, 16, device="cuda:0")
        gpu_name = torch.cuda.get_device_name(0)

        rep_vram = profile_model_on_target(
            model,
            x,
            target=get_target_preset("rtx_3090_24gb"),
            measure_wall_ms=True,
            measure_vram=True,
            n_warmup=1,
            n_runs=2,
        )
        assert rep_vram.measured_device == "cuda:0"
        assert rep_vram.measured_peak_vram_bytes is not None
        assert rep_vram.measured_peak_vram_bytes >= rep_vram.weight_bytes
        assert rep_vram.measured_reserved_vram_bytes is not None
        assert rep_vram.measured_reserved_vram_bytes >= rep_vram.measured_peak_vram_bytes
        assert rep_vram.usable_device_vram_bytes is not None
        assert rep_vram.usable_device_vram_bytes > 0
        # Static estimate remains distinct from allocator peak measurement
        assert rep_vram.total_vram_bytes == rep_vram.weight_bytes + rep_vram.activation_bytes
        if "3090" in gpu_name:
            assert rep_vram.device_matches_target is True
            assert rep_vram.device_mismatch_warning is None

        # measure_vram=False leaves CUDA VRAM telemetry as None
        rep_no_vram = profile_model_on_target(
            model,
            x,
            target=get_target_preset("rtx_3090_24gb"),
            measure_wall_ms=False,
            measure_vram=False,
        )
        assert rep_no_vram.measured_device == "cuda:0"
        assert rep_no_vram.measured_peak_vram_bytes is None
        assert rep_no_vram.measured_reserved_vram_bytes is None
        assert rep_no_vram.usable_device_vram_bytes is None

        # CUDA model profiled against CPU target or mismatched GPU target flags mismatch
        rep_wrong_cpu = profile_model_on_target(
            model, x, target=get_target_preset("edge_cpu_4gb"), measure_wall_ms=False
        )
        assert rep_wrong_cpu.device_matches_target is False
        assert rep_wrong_cpu.device_mismatch_warning is not None
        assert rep_wrong_cpu.measured_peak_vram_bytes is not None

        if "h100" not in gpu_name.lower():
            rep_wrong_gpu = profile_model_on_target(
                model, x, target=get_target_preset("datacenter_h100_80gb"), measure_wall_ms=False
            )
            assert rep_wrong_gpu.device_matches_target is False
            assert rep_wrong_gpu.device_mismatch_warning is not None
            assert "datacenter_h100_80gb" in rep_wrong_gpu.device_mismatch_warning

    def test_preflight_budget_fits_exceeds_jitter_and_oom(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Deterministic synthetic clock: 3 probe steps with durations [0.10, 0.20, 0.30]
        calls = 0

        def _step() -> None:
            nonlocal calls
            calls += 1

        clock_vals = iter([10.0, 10.10, 20.0, 20.20, 30.0, 30.30])
        monkeypatch.setattr("arah.tgt.profile.time.perf_counter", lambda: next(clock_vals))

        rep_fit = preflight_budget(
            _step,
            total_steps=10,
            time_budget_s=5.0,
            warmup_steps=2,
            probe_steps=3,
        )
        assert isinstance(rep_fit, PreflightBudgetReport)
        assert calls == 5
        assert len(rep_fit.step_times_s) == 3
        assert rep_fit.median_step_s == pytest.approx(0.20, rel=1e-12)
        assert rep_fit.p95_step_s == pytest.approx(0.29, rel=1e-12)
        assert rep_fit.projected_total_s == pytest.approx(2.0, rel=1e-12)
        assert rep_fit.projected_p95_total_s == pytest.approx(2.9, rel=1e-12)
        assert rep_fit.fits_time_budget is True
        assert rep_fit.fits_vram_budget is True
        assert rep_fit.fits_budget is True
        assert rep_fit.recommended_max_steps == 10
        assert rep_fit.oom_detected is False
        assert rep_fit.oom_message is None
        assert PreflightBudgetReport.from_json(rep_fit.to_json()) == rep_fit
        assert canonical_digest(rep_fit.to_json()) == rep_fit.canonical_digest()

        # Exceeds time budget + severe tail jitter (> 2x median)
        clock_slow = iter([0.0, 0.5, 1.0, 1.5, 2.0, 4.0])
        monkeypatch.setattr("arah.tgt.profile.time.perf_counter", lambda: next(clock_slow))
        rep_slow = preflight_budget(
            _step,
            total_steps=100,
            time_budget_s=12.5,
            warmup_steps=0,
            probe_steps=3,
        )
        assert rep_slow.median_step_s == pytest.approx(0.5, rel=1e-12)
        assert rep_slow.projected_total_s == pytest.approx(50.0, rel=1e-12)
        assert rep_slow.fits_time_budget is False
        assert rep_slow.fits_budget is False
        assert rep_slow.recommended_max_steps == 25
        assert any("exceeds time_budget_s" in w for w in rep_slow.warnings)
        assert any("jitter" in w.lower() for w in rep_slow.warnings)

        monkeypatch.undo()

        # Catches MemoryError and CUDA OOM RuntimeError cleanly
        def _oom_mem() -> None:
            raise MemoryError("host RAM exhausted")

        rep_oom1 = preflight_budget(_oom_mem, total_steps=50, time_budget_s=10.0)
        assert rep_oom1.oom_detected is True
        assert rep_oom1.oom_message is not None
        assert "host RAM" in rep_oom1.oom_message
        assert rep_oom1.fits_budget is False
        assert rep_oom1.fits_vram_budget is False
        assert rep_oom1.fits_time_budget is False
        assert rep_oom1.recommended_max_steps == 0

        def _oom_cuda() -> None:
            raise RuntimeError("CUDA out of memory. Tried to allocate 12.00 GiB")

        rep_oom2 = preflight_budget(_oom_cuda, total_steps=50, time_budget_s=10.0, warmup_steps=0)
        assert rep_oom2.oom_detected is True
        assert rep_oom2.fits_budget is False
        assert rep_oom2.recommended_max_steps == 0

        # Non-OOM bugs still propagate
        def _buggy_step() -> None:
            raise ValueError("unexpected bug in user step")

        with pytest.raises(ValueError, match="unexpected bug"):
            preflight_budget(_buggy_step, total_steps=10, time_budget_s=5.0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
    def test_preflight_budget_cuda_vram_limit(self) -> None:
        buf = torch.empty((1024, 1024), dtype=torch.float32, device="cuda:0")

        def _cuda_step() -> None:
            _ = buf * 2.0 + 1.0

        rep_tight = preflight_budget(
            _cuda_step,
            total_steps=5,
            time_budget_s=60.0,
            vram_budget_bytes=1024,  # tiny budget -> guaranteed exceed
            warmup_steps=1,
            probe_steps=2,
        )
        assert rep_tight.measured_peak_vram_bytes is not None
        assert rep_tight.measured_peak_vram_bytes >= 4 * 1024 * 1024
        assert rep_tight.usable_device_vram_bytes is not None
        assert rep_tight.fits_vram_budget is False
        assert rep_tight.fits_budget is False
        assert rep_tight.recommended_max_steps == 0

        rep_ok = preflight_budget(
            _cuda_step,
            total_steps=5,
            time_budget_s=60.0,
            vram_budget_bytes=rep_tight.measured_peak_vram_bytes * 2,
            warmup_steps=1,
            probe_steps=2,
        )
        assert rep_ok.fits_vram_budget is True
        assert rep_ok.fits_budget is True

    def test_preflight_budget_validation_and_off_posix_no_torch_import(self) -> None:
        with pytest.raises(TargetError):
            preflight_budget("not_callable", total_steps=10, time_budget_s=1.0)  # type: ignore[arg-type]
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=0, time_budget_s=1.0)
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=True, time_budget_s=1.0)
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=10, time_budget_s=0.0)
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=10, time_budget_s=float("nan"))
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=10, time_budget_s=1.0, vram_budget_bytes=0)
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=10, time_budget_s=1.0, warmup_steps=-1)
        with pytest.raises(TargetError):
            preflight_budget(lambda: None, total_steps=10, time_budget_s=1.0, probe_steps=0)

        code = (
            "import sys\n"
            "sys.modules['fcntl'] = None\n"
            "from arah.tgt.profile import preflight_budget\n"
            "rep = preflight_budget(lambda: 1 + 1, total_steps=10, time_budget_s=10.0)\n"
            "assert rep.fits_budget is True\n"
            "assert rep.measured_peak_vram_bytes is None\n"
            "assert 'arah.store' not in sys.modules\n"
            "assert sys.modules['fcntl'] is None\n"
            "import torch\n"
            "assert not torch.cuda.is_initialized()\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_gpu_sku_structured_collision_matrix(self) -> None:
        base_kw = {
            "peak_flops_fp32": 1e12,
            "peak_flops_bf16": 2e12,
            "peak_flops_int8": 4e12,
            "memory_bandwidth_bytes_s": 500e9,
            "pcie_bandwidth_bytes_s": 32e9,
            "vram_bytes": 16 * 1024**3,
            "host_ram_bytes": 64 * 1024**3,
            "native_dtypes": ("fp32", "bf16"),
        }

        matrix = [
            ("rtx_5060_8gb_16gb_ram", "NVIDIA GeForce RTX 5060", True),
            ("rtx_5060_8gb_16gb_ram", "NVIDIA GeForce RTX 5060 Ti", False),
            ("rtx_5060_8gb_16gb_ram", "NVIDIA GeForce RTX 5060 Laptop GPU", False),
            ("rtx_5060_8gb_laptop", "NVIDIA GeForce RTX 5060 Laptop GPU", True),
            ("rtx_3090_24gb", "NVIDIA GeForce RTX 3090", True),
            ("rtx_3090_24gb", "NVIDIA GeForce RTX 3090 Ti", False),
            ("rtx_4070_ti_12gb", "NVIDIA GeForce RTX 4070 Ti SUPER", False),
            ("rtx_4070_ti_super_16gb", "NVIDIA GeForce RTX 4070 Ti SUPER", True),
            ("rtx_4080_16gb", "NVIDIA GeForce RTX 4080 SUPER", False),
            ("datacenter_h100_80gb", "NVIDIA H100 80GB HBM3", True),
            ("datacenter_h100_80gb", "NVIDIA GH100", False),
            ("datacenter_gh100_96gb", "NVIDIA H100 80GB HBM3", False),
            ("datacenter_gh100_96gb", "NVIDIA GH100", True),
            ("a40_48gb", "NVIDIA RTX A4000", False),
            ("a40_48gb", "NVIDIA A40", True),
            ("rtx_a4000_16gb", "NVIDIA RTX A4000", True),
            ("rtx_a4000_16gb", "NVIDIA RTX A4000 Ada Generation", False),
            ("rtx_4000_ada_20gb", "NVIDIA RTX 4000 Ada Generation", True),
            ("rtx_4000_ada_20gb", "NVIDIA RTX 4000", False),
            ("l4_24gb", "NVIDIA L40S", False),
            ("l40_48gb", "NVIDIA L40S", False),
            ("l40s_48gb", "NVIDIA L40S", True),
            ("l4_24gb", "NVIDIA L4", True),
            ("a10_24gb", "NVIDIA A100-SXM4-80GB", False),
            ("a10_24gb", "NVIDIA A10G", False),
            ("a100_80gb", "NVIDIA A100-SXM4-80GB", True),
            ("mi300_192gb", "AMD Instinct MI300X", False),
            ("mi300x_192gb", "AMD Instinct MI300X", True),
            ("rtx_6000_pro", "NVIDIA RTX PRO 6000", True),
            ("rtx_6000", "NVIDIA RTX PRO 6000", False),
            ("rtx_5090_ultra", "NVIDIA GeForce RTX 5090", False),
            ("rtx_5090_max", "NVIDIA GeForce RTX 5090", False),
            ("rtx_5060_8gb_16gb_ram", "cuda:0", False),
        ]
        dev = torch.device("cuda:0")
        for target_name, gpu_name, expected in matrix:
            assert (_extract_gpu_skus(target_name) == _extract_gpu_skus(gpu_name)) is expected, (
                f"SKU mismatch for {target_name!r} vs {gpu_name!r}"
            )
            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _d, _n=gpu_name: _n,
            )
            fake_torch = types.SimpleNamespace(cuda=fake_cuda)
            target = TargetProfile(name=target_name, **base_kw)  # type: ignore[arg-type]
            matched, warn = _check_device_target_match(dev, "cuda:0", target, fake_torch)
            assert matched is expected, f"{target_name!r} vs {gpu_name!r}: matched={matched}"
            if expected:
                assert warn is None
            else:
                assert warn is not None

    def test_multi_device_detection_meta_dedup_and_multi_cuda_aggregation(self) -> None:
        # Distinct meta tensors (data_ptr() == 0) must NEVER be falsely deduplicated
        m1 = torch.empty((4, 4), dtype=torch.float32, device="meta")
        m2 = torch.empty((4, 4), dtype=torch.float32, device="meta")
        assert m1.data_ptr() == 0
        assert m2.data_ptr() == 0
        assert _unique_tensor_bytes([m1, m2]) == 2 * (4 * 4 * 4)
        # Tied meta tensor reference is still deduplicated
        assert _unique_tensor_bytes([m1, m1]) == 4 * 4 * 4

        # Model spanning CPU parameters and a meta buffer -> detected as multi(cpu,meta)
        class _MultiDeviceNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(8, 4)
                self.register_buffer("meta_marker", torch.empty((2, 2), device="meta"))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        rep = profile_model_on_target(
            _MultiDeviceNet().eval(),
            torch.randn(2, 8),
            target=get_target_preset("edge_cpu_4gb"),
            measure_wall_ms=False,
        )
        assert rep.measured_device == "multi(cpu,meta)"
        assert rep.device_matches_target is False
        assert rep.device_mismatch_warning is not None
        assert "multi(cpu,meta)" in rep.device_mismatch_warning
        # Strict RFC-8259 JSON serialization
        json.dumps(rep.to_json(), allow_nan=False)

        # Multi-CUDA VRAM aggregation helper sums across all active CUDA devices
        dev0 = torch.device("cuda:0")
        dev1 = torch.device("cuda:1")
        fake_cuda = types.SimpleNamespace(
            max_memory_allocated=lambda d: 1000 if d.index == 0 else 2500,
            max_memory_reserved=lambda d: 2000 if d.index == 0 else 4000,
            mem_get_info=lambda d: (5000, 10000) if d.index == 0 else (6000, 12000),
            memory_reserved=lambda d: 1500 if d.index == 0 else 3000,
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        peak, res, usable = _capture_cuda_vram_multi(fake_torch, (dev0, dev1))
        assert peak == 3500
        assert res == 6000
        assert usable == (5000 + 1500) + (6000 + 3000)

        if torch.cuda.is_available():

            class _CpuToCudaNet(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.cpu_fc = nn.Linear(8, 8)
                    self.gpu_fc = nn.Linear(8, 4).to("cuda:0")

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.gpu_fc(self.cpu_fc(x).to("cuda:0"))

            rep_cc = profile_model_on_target(
                _CpuToCudaNet().eval(),
                torch.randn(4, 8),
                target=get_target_preset("rtx_3090_24gb"),
                measure_wall_ms=True,
                n_warmup=0,
                n_runs=2,
            )
            assert rep_cc.measured_device == "multi(cpu,cuda:0)"
            assert rep_cc.device_matches_target is False
            assert rep_cc.device_mismatch_warning is not None
            assert rep_cc.measured_peak_vram_bytes is not None
            assert rep_cc.measured_peak_vram_bytes > 0
            json.dumps(rep_cc.to_json(), allow_nan=False)

    def test_preflight_float_boundary_cpu_oom_sticky_cuda_and_cpu_vram_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Exact IEEE-754 boundary: 0.411764705882353 * 17 == 7.000000000000001 > 7.0
        # while 7.0 / 0.411764705882353 == 17.0
        s = 0.411764705882353
        assert s * 17.0 > 7.0
        assert 7.0 / s == 17.0
        t_seq = iter([0.0, s, 10.0, 10.0 + s])
        monkeypatch.setattr("arah.tgt.profile.time.perf_counter", lambda: next(t_seq))

        rep_b = preflight_budget(
            lambda: None,
            total_steps=17,
            time_budget_s=7.0,
            warmup_steps=0,
            probe_steps=2,
        )
        assert rep_b.fits_time_budget is False
        assert rep_b.recommended_max_steps < 17
        assert rep_b.median_step_s * float(rep_b.recommended_max_steps) <= rep_b.time_budget_s
        json.dumps(rep_b.to_json(), allow_nan=False)
        monkeypatch.undo()

        # PyTorch CPU allocator OOM message ("not enough memory") is caught cleanly
        def _cpu_alloc_oom() -> None:
            raise RuntimeError(
                "DefaultCPUAllocator: not enough memory: you tried to allocate 64000000000 bytes."
            )

        rep_cpu_oom = preflight_budget(
            _cpu_alloc_oom, total_steps=10, time_budget_s=5.0, warmup_steps=0
        )
        assert rep_cpu_oom.oom_detected is True
        assert rep_cpu_oom.fits_budget is False
        assert rep_cpu_oom.recommended_max_steps == 0
        json.dumps(rep_cpu_oom.to_json(), allow_nan=False)

        # Sticky post-OOM CUDA sync failure must never mask oom_detected=True
        oom_raised = False

        def _sticky_sync(_dev: object = None) -> None:
            if oom_raised:
                raise RuntimeError("CUDA error: unspecified launch failure")

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            current_device=lambda: 0,
            synchronize=_sticky_sync,
            reset_peak_memory_stats=lambda _dev: None,
            memory_stats=lambda _dev: {"allocation.all.allocated": 1},
            memory_allocated=lambda _dev: 0,
            memory_reserved=lambda _dev: 0,
            max_memory_allocated=lambda _dev: 0,
            max_memory_reserved=lambda _dev: 0,
            mem_get_info=lambda _dev: (1024, 2048),
        )
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=fake_cuda))

        def _cuda_oom() -> None:
            nonlocal oom_raised
            oom_raised = True
            raise RuntimeError("CUDA out of memory. Tried to allocate 16.00 GiB")

        rep_sticky = preflight_budget(_cuda_oom, total_steps=10, time_budget_s=5.0, warmup_steps=0)
        assert rep_sticky.oom_detected is True
        assert rep_sticky.fits_budget is False
        assert rep_sticky.recommended_max_steps == 0
        assert any("telemetry unavailable" in w.lower() for w in rep_sticky.warnings)
        json.dumps(rep_sticky.to_json(), allow_nan=False)
        monkeypatch.undo()

        # CPU-only step_fn with vram_budget_bytes emits clear warning and does NOT attribute
        # pre-existing idle CUDA allocations (even if CUDA is already initialized!)
        pre_existing_gpu_tensor = (
            torch.empty((1024, 1024), dtype=torch.float32, device="cuda:0")
            if torch.cuda.is_available()
            else None
        )
        rep_cpu_vram = preflight_budget(
            lambda: sum(range(100)),
            total_steps=10,
            time_budget_s=10.0,
            vram_budget_bytes=1024,
            warmup_steps=1,
            probe_steps=2,
        )
        assert rep_cpu_vram.measured_peak_vram_bytes is None
        assert rep_cpu_vram.fits_vram_budget is True
        assert any("cpu-only" in w.lower() for w in rep_cpu_vram.warnings)
        json.dumps(rep_cpu_vram.to_json(), allow_nan=False)
        del pre_existing_gpu_tensor

    def test_is_oom_exception_guards_non_type_torch_oom_attrs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_torch = types.SimpleNamespace(
            OutOfMemoryError="not_a_type",
            cuda=types.SimpleNamespace(OutOfMemoryError=123),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        assert _is_oom_exception(ValueError("unrelated")) is False
        assert _is_oom_exception(MemoryError("host ram")) is True
        assert _is_oom_exception(RuntimeError("CUDA out of memory")) is True

        class _FakeCudaOOM(Exception):
            pass

        fake_torch_valid = types.SimpleNamespace(
            OutOfMemoryError=None,
            cuda=types.SimpleNamespace(OutOfMemoryError=_FakeCudaOOM),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch_valid)
        assert _is_oom_exception(_FakeCudaOOM("boom")) is True
        assert _is_oom_exception(ValueError("other")) is False
