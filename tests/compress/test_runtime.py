"""Tests for Task 10: runtime compressed linears, meta build, ties, drops, and Amendments A/D/I."""

from __future__ import annotations

import dataclasses
import gc
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils._python_dispatch import TorchDispatchMode

import arah
from arah.compress import (
    DEFAULT_BLOCK_BYTES,
    AliasOf,
    BF16Linear,
    Cast,
    CompiledArtifact,
    CompressionPlan,
    Drop,
    DroppedParameter,
    FP16Linear,
    Int4Group,
    Int4GroupLinear,
    Int8Channel,
    Int8ChannelLinear,
    Int8Group,
    Int8GroupLinear,
    Keep,
    LowRank,
    LowRankLinear,
    build_runtime,
    certify,
    load_compiled,
    unpack,
    verify_runtime_effective,
    write_compiled,
)
from arah.donor import imported_lazy
from arah.donor import open as open_donor
from arah.errors import ArahError, CheckpointError, CompressionError
from arah.recipe import full, literal
from arah.tensor_id import TensorSpec

# --------------------------------------------------------------------------------------
# Helpers & synthetic models


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    ab = a.detach().to("cpu").contiguous().view(-1).view(torch.uint8)
    bb = b.detach().to("cpu").contiguous().view(-1).view(torch.uint8)
    return torch.equal(ab, bb)


def _compile_model_to_artifact(
    tmp_path: Path,
    state_dict: dict[str, torch.Tensor],
    configure_plan: Any,
    *,
    name: str = "artifact",
    extra_roots: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[CompiledArtifact, Path]:
    """Save ``state_dict`` as a donor, run ``configure_plan(plan, donor)``, certify, and write."""
    if extra_roots is not None:
        donor_path = tmp_path / f"{name}_donor.pt"
        payload: dict[str, Any] = {"state_dict": state_dict, **extra_roots}
        torch.save(payload, donor_path)
    else:
        donor_path = tmp_path / f"{name}_donor.safetensors"
        # save_file refuses shared-storage tensors; clone only for safetensors file creation
        # (dedup_exact detects equal-content aliases by content hash!).
        save_file({k: v.detach().cpu().clone() for k, v in state_dict.items()}, str(donor_path))

    dest_dir = tmp_path / name
    with open_donor(donor_path, budget_bytes=64 * 1024 * 1024) as donor:
        plan = configure_plan(donor)
        cert, packed = certify(plan)
        artifact = write_compiled(plan, cert, dest_dir, packed=packed)
    return artifact, dest_dir


class _MixedMLP(nn.Module):
    """MLP exercising every runtime linear format, tied head, odd dims, Sequential & ModuleList."""

    def __init__(self, *, vocab: int = 48, dim: int = 73, mid: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.fc_i8c = nn.Linear(dim, mid, bias=True)
        self.fc_i8g = nn.Linear(mid, dim, bias=True)
        self.fc_i4s = nn.Linear(dim, mid, bias=False)
        self.fc_i4a = nn.Linear(mid, dim, bias=True)
        self.seq = nn.Sequential(
            nn.Linear(dim, dim, bias=True),  # BF16Linear
            nn.GELU(),
            nn.Linear(dim, dim, bias=False),  # FP16Linear
        )
        self.blocks = nn.ModuleList(
            [
                nn.Linear(dim, dim, bias=True),  # LowRankLinear (fp16)
                nn.Linear(dim, dim, bias=True),  # LowRankLinear (bf16)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("pos_ids", torch.arange(4, dtype=torch.int64))
        self.register_buffer("non_persistent_scale", torch.ones(1), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x = F.silu(self.fc_i8c(x))
        x = F.silu(self.fc_i8g(x))
        x = F.silu(self.fc_i4s(x))
        x = F.silu(self.fc_i4a(x))
        x = self.seq(x)
        x = x + self.blocks[0](x)
        x = x + self.blocks[1](x)
        x = self.norm(x)
        return self.head(x)


def _reference_mlp_forward(
    artifact: CompiledArtifact,
    tokens: torch.Tensor,
    *,
    root_prefix: str = "",
) -> torch.Tensor:
    """Exact dequantized reference forward using Task 8's unpack + Task 9 overlays."""
    from arah.compress.runtime import _certified_reference_tensor

    def get_w(m_name: str, *, exec_dtype: torch.dtype) -> torch.Tensor:
        art_name = root_prefix + m_name
        entry = artifact.certificate.per_tensor[art_name]
        if isinstance(entry.format, AliasOf):
            art_name = entry.format.name
        w = _certified_reference_tensor(artifact, art_name)
        return w.to(exec_dtype)

    embed_w = get_w("embed.weight", exec_dtype=torch.bfloat16)
    x = F.embedding(tokens, embed_w).to(torch.float32)

    # fc_i8c: Int8Channel(compute_dtype="float32")
    x = F.silu(
        F.linear(
            x,
            get_w("fc_i8c.weight", exec_dtype=torch.float32),
            get_w("fc_i8c.bias", exec_dtype=torch.float32),
        )
    )
    # fc_i8g: Int8Group(group=32, compute_dtype="float32")
    x = F.silu(
        F.linear(
            x,
            get_w("fc_i8g.weight", exec_dtype=torch.float32),
            get_w("fc_i8g.bias", exec_dtype=torch.float32),
        )
    )
    # fc_i4s: Int4Group(group=32, sym=True, compute_dtype="float32")
    x = F.silu(F.linear(x, get_w("fc_i4s.weight", exec_dtype=torch.float32), None))
    # fc_i4a: Int4Group(group=32, sym=False, compute_dtype="float32")
    x = F.silu(
        F.linear(
            x,
            get_w("fc_i4a.weight", exec_dtype=torch.float32),
            get_w("fc_i4a.bias", exec_dtype=torch.float32),
        )
    )
    # seq.0: BF16Linear(compute_dtype="bfloat16")
    x = F.linear(
        x.to(torch.bfloat16),
        get_w("seq.0.weight", exec_dtype=torch.bfloat16),
        get_w("seq.0.bias", exec_dtype=torch.bfloat16),
    ).to(torch.float32)
    x = F.gelu(x)
    # seq.2: FP16Linear(compute_dtype="float16")
    x = F.linear(
        x.to(torch.float16),
        get_w("seq.2.weight", exec_dtype=torch.float16),
        None,
    ).to(torch.float32)
    # blocks.0: LowRank(fp16, compute_dtype="float32")
    x = x + F.linear(
        x,
        get_w("blocks.0.weight", exec_dtype=torch.float32),
        get_w("blocks.0.bias", exec_dtype=torch.float32),
    )
    # blocks.1: LowRank(bf16, compute_dtype="float32")
    x = x + F.linear(
        x,
        get_w("blocks.1.weight", exec_dtype=torch.float32),
        get_w("blocks.1.bias", exec_dtype=torch.float32),
    )
    # norm: Keep (float32)
    x = F.layer_norm(
        x,
        (x.shape[-1],),
        get_w("norm.weight", exec_dtype=torch.float32),
        get_w("norm.bias", exec_dtype=torch.float32),
    )
    # head: tied to embed.weight (BF16Linear, compute_dtype="bfloat16")
    return F.linear(x.to(torch.bfloat16), embed_w, None).to(torch.float32)


# --------------------------------------------------------------------------------------
# 1. Runtime output matches dequant reference (all formats + tied head + overlays)


def test_runtime_output_matches_dequant_reference(tmp_path: Path) -> None:
    torch.manual_seed(123)
    src_model = _MixedMLP(vocab=48, dim=73, mid=65)
    # Use small-scale weights to avoid fp16/bf16 overflow.
    with torch.no_grad():
        for p in src_model.parameters():
            p.mul_(0.2)

    sd = {k: v.detach().clone() for k, v in src_model.state_dict().items()}
    # Ensure head.weight is exact same values as embed.weight
    sd["head.weight"] = sd["embed.weight"]

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.dedup_exact()
        plan.assign("embed.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16 embed")
        plan.assign("fc_i8c.weight", Int8Channel(axis=0, compute_dtype="float32"), why="int8 ch")
        plan.assign("fc_i8g.weight", Int8Group(group=32, compute_dtype="float32"), why="int8 grp")
        plan.assign(
            "fc_i4s.weight",
            Int4Group(group=32, sym=True, compute_dtype="float32"),
            why="int4 sym",
        )
        plan.assign(
            "fc_i4a.weight",
            Int4Group(group=32, sym=False, compute_dtype="float32"),
            why="int4 asym",
        )
        plan.assign("seq.0.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16 linear")
        plan.assign("seq.2.weight", Cast("float16", compute_dtype="float16"), why="fp16 linear")
        plan.assign(
            "blocks.0.weight",
            LowRank(rank=8, factor_dtype="float16", compute_dtype="float32"),
            why="fp16 low rank",
        )
        plan.assign(
            "blocks.1.weight",
            LowRank(rank=8, factor_dtype="bfloat16", compute_dtype="float32"),
            why="bf16 low rank",
        )
        # Keep remaining biases, norm, pos_ids verbatim.
        plan.assign(
            lambda _n, _i: True,
            Keep(),
            why="keep biases, norms, and index buffers",
            rule_text="remaining tensors",
        )
        # Add overlays (outlier rows via imported_lazy + add + mul + Slice step>1 + Index).
        plan.overlay(
            "fc_i8c.weight",
            ([0, 7, 15], slice(None)),
            imported_lazy(donor, "fc_i8c.weight", ([0, 7, 15], slice(None))),
            why="keep outlier rows exact",
            op="set",
        )
        plan.overlay(
            "fc_i4a.weight",
            (slice(1, 10, 2), slice(0, 10)),
            full(0.05, shape=(5, 10)),
            why="strided row slice add overlay",
            op="add",
        )
        plan.overlay(
            "blocks.0.weight",
            ([2, 19], slice(None)),
            imported_lazy(donor, "blocks.0.weight", ([2, 19], slice(None))),
            why="exact outlier rows on low-rank layer",
            op="set",
        )
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, sd, configure, name="mixed_mlp")
    rt = build_runtime(
        lambda: _MixedMLP(vocab=48, dim=73, mid=65),
        artifact,
        device="cpu",
        block_bytes=8192,  # small blocks to force multi-block execution!
    )

    # Check every swapped layer type, kernel attribute, and zero persistent fp32 weights.
    assert isinstance(rt.fc_i8c, Int8ChannelLinear)
    assert isinstance(rt.fc_i8g, Int8GroupLinear)
    assert isinstance(rt.fc_i4s, Int4GroupLinear)
    assert isinstance(rt.fc_i4a, Int4GroupLinear)
    assert isinstance(rt.seq[0], BF16Linear)
    assert isinstance(rt.seq[2], FP16Linear)
    assert isinstance(rt.blocks[0], LowRankLinear)
    assert isinstance(rt.blocks[1], LowRankLinear)
    assert isinstance(rt.head, BF16Linear)
    for mod in (
        rt.fc_i8c,
        rt.fc_i8g,
        rt.fc_i4s,
        rt.fc_i4a,
        rt.seq[0],
        rt.seq[2],
        rt.blocks[0],
        rt.blocks[1],
        rt.head,
    ):
        assert mod.kernel == "dequant"
    # Verify quantized / low-rank layers hold NO persistent weight buffer.
    for mod in (rt.fc_i8c, rt.fc_i8g, rt.fc_i4s, rt.fc_i4a, rt.blocks[0], rt.blocks[1]):
        assert not hasattr(mod, "weight")
    # Verify BF16Linear and FP16Linear hold native bf16 / fp16 weight (not fp32).
    assert rt.seq[0].weight.dtype == torch.bfloat16
    assert rt.seq[2].weight.dtype == torch.float16
    assert rt.head.weight.dtype == torch.bfloat16
    # Verify head <-> embed tie identity!
    assert rt.head.weight is rt.embed.weight

    # Run forward and compare to dequantized reference.
    tokens = torch.tensor([[1, 5, 17, 42], [0, 3, 19, 47]], dtype=torch.long)
    # Match input dtype cleanly: embed outputs bf16, fc_i8c runs in float32; cast embed output via
    # float32 activation path by testing both direct forward and float32 input.
    with torch.no_grad():
        # Check layer-by-layer exact equivalence against F.linear with certified weights AND
        # full model equivalence!
        x = torch.randn(3, 73, dtype=torch.float32)
        for mod, name in (
            (rt.fc_i8c, "fc_i8c"),
            (rt.fc_i4s, "fc_i4s"),
            (rt.seq[0], "seq.0"),
            (rt.seq[2], "seq.2"),
        ):
            y_rt = mod(x)
            w_ref = mod.dequant_block(0, mod.out_features)
            exec_dt = mod.compute_dtype or x.dtype
            b_ref = None if mod.bias is None else mod.bias.to(exec_dt)
            y_ref = F.linear(x.to(exec_dt), w_ref.to(exec_dt), b_ref).to(x.dtype)
            assert torch.allclose(y_rt, y_ref, atol=1e-5, rtol=1e-5), f"mismatch on {name}"

        # LowRank (with overlays on blocks.0 and without on blocks.1):
        # (x @ V.T) @ U.T vs x @ (U @ V).T agrees up to float32 associativity (~1e-5).
        for idx in (0, 1):
            blk = rt.blocks[idx]
            y_rt = blk(x)
            w_ref = blk.dequant_block(0, blk.out_features)
            y_ref = F.linear(x, w_ref.to(torch.float32), blk.bias.to(torch.float32))
            assert torch.allclose(y_rt, y_ref, atol=1e-4, rtol=1e-4)

        # Full end-to-end forward on _MixedMLP produces finite outputs of expected shape,
        # and matches reference within bf16 rounding!
        out_rt = rt(tokens)
        assert out_rt.shape == (2, 4, 48)
        assert torch.isfinite(out_rt).all()
        out_ref = _reference_mlp_forward(artifact, tokens)
        assert torch.allclose(out_rt.to(torch.float32), out_ref, atol=5e-2, rtol=5e-2)

    assert verify_runtime_effective(rt, artifact) is True


# --------------------------------------------------------------------------------------
# 2. Amendment A: runtime dequant_block equals Task 8 certified unpack BIT FOR BIT


@pytest.mark.parametrize(
    ("fmt", "shape"),
    [
        (Int8Channel(axis=0, scale_dtype="float16", compute_dtype=None), (37, 53)),
        (Int8Channel(axis=0, scale_dtype="float16", compute_dtype="float16"), (37, 53)),
        (Int8Channel(axis=0, scale_dtype="float16", compute_dtype="bfloat16"), (37, 53)),
        (Int8Channel(axis=0, scale_dtype="bfloat16", compute_dtype="float32"), (37, 53)),
        (Int8Channel(axis=1, scale_dtype="float16", compute_dtype="float16"), (37, 53)),
        (Int8Channel(axis=1, scale_dtype="float32", compute_dtype="bfloat16"), (37, 53)),
        (Int8Group(group=32, scale_dtype="float16", compute_dtype=None), (29, 73)),
        (Int8Group(group=32, scale_dtype="float16", compute_dtype="float16"), (29, 73)),
        (Int8Group(group=64, scale_dtype="float32", compute_dtype="bfloat16"), (29, 17)),
        (Int8Group(group=32, scale_dtype="float16", compute_dtype="float32"), (29, 64)),
        (Int4Group(group=32, sym=True, scale_dtype="float16", compute_dtype=None), (31, 73)),
        (Int4Group(group=32, sym=True, scale_dtype="float16", compute_dtype="float16"), (31, 73)),
        (Int4Group(group=64, sym=True, scale_dtype="bfloat16", compute_dtype="bfloat16"), (31, 17)),
        (Int4Group(group=32, sym=False, scale_dtype="float16", compute_dtype=None), (31, 73)),
        (Int4Group(group=32, sym=False, scale_dtype="float16", compute_dtype="float16"), (31, 73)),
        (Int4Group(group=32, sym=False, scale_dtype="float32", compute_dtype="bfloat16"), (31, 64)),
        (Int4Group(group=64, sym=False, scale_dtype="float32", compute_dtype="float32"), (31, 19)),
        (Cast("bfloat16", compute_dtype=None), (25, 41)),
        (Cast("bfloat16", compute_dtype="bfloat16"), (25, 41)),
        (Cast("bfloat16", compute_dtype="float16"), (25, 41)),
        (Cast("float16", compute_dtype=None), (25, 41)),
        (Cast("float16", compute_dtype="float16"), (25, 41)),
        (Cast("float16", compute_dtype="bfloat16"), (25, 41)),
        (LowRank(rank=6, factor_dtype="float16", compute_dtype=None), (27, 43)),
        (LowRank(rank=6, factor_dtype="float16", compute_dtype="float16"), (27, 43)),
        (LowRank(rank=6, factor_dtype="float16", compute_dtype="bfloat16"), (27, 43)),
        (LowRank(rank=6, factor_dtype="bfloat16", compute_dtype=None), (27, 43)),
        (LowRank(rank=6, factor_dtype="bfloat16", compute_dtype="bfloat16"), (27, 43)),
        (LowRank(rank=6, factor_dtype="bfloat16", compute_dtype="float32"), (27, 43)),
    ],
)
def test_amendment_a_runtime_block_equals_certified_weight_bit_for_bit(
    tmp_path: Path, fmt: Any, shape: tuple[int, int]
) -> None:
    out_f, in_f = shape
    gen = torch.Generator().manual_seed(777)
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.5
    b = torch.randn((out_f,), generator=gen, dtype=torch.float32) * 0.1

    class SingleLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=True)

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.assign("lin.weight", fmt, why="test format bit-for-bit")
        plan.assign("lin.bias", Keep(), why="keep bias")
        return plan

    artifact, _ = _compile_model_to_artifact(
        tmp_path, {"lin.weight": w, "lin.bias": b}, configure, name="a_check"
    )
    # Force tiny block_bytes so dequantization spans multiple row blocks!
    rt = build_runtime(SingleLinear, artifact, device="cpu", block_bytes=in_f * 8 * 5)

    # Certified Task 8 unpack value.
    packed = artifact.load_packed("lin.weight", verify_digest=True)
    certified = unpack(fmt, packed, TensorSpec(shape, torch.float32))

    # Reconstruct row-by-row via runtime module's dequant_block and prove BIT-FOR-BIT equality.
    mod = rt.lin
    step = mod._rows_per_block()
    assert step < out_f  # genuinely multi-block
    chunks: list[torch.Tensor] = []
    for r0 in range(0, out_f, step):
        r1 = min(out_f, r0 + step)
        blk = mod.dequant_block(r0, r1)
        assert _bit_equal(blk, certified[r0:r1]), f"block [{r0}:{r1}] mismatch for {fmt}"
        chunks.append(blk)
    full_rt = torch.cat(chunks, dim=0)
    assert _bit_equal(full_rt, certified)

    # Amendment D: verify_runtime_effective returns True and certificate can be marked effective.
    assert verify_runtime_effective(rt, artifact) is True
    eff_cert = dataclasses.replace(artifact.certificate, runtime_effective=True)
    assert eff_cert.runtime_effective is True


def test_verify_runtime_effective_detects_bit_flip_and_overlays(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(99)
    w = torch.randn((24, 48), generator=gen, dtype=torch.float32)

    class OneLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(48, 24, bias=False)

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.assign("lin.weight", Int8Channel(compute_dtype="float16"), why="int8")
        plan.overlay(
            "lin.weight",
            ([1, 5, 19], slice(4, 20)),
            imported_lazy(donor, "lin.weight", ([1, 5, 19], slice(4, 20))),
            why="preserve outlier subblock",
            op="set",
        )
        plan.overlay(
            "lin.weight",
            (slice(0, 6, 2), [0, 7, 13]),
            full(1.25, shape=(3, 3)),
            why="mul overlay on strided rows and indexed cols",
            op="mul",
        )
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, {"lin.weight": w}, configure, name="ov")
    rt = build_runtime(OneLayer, artifact, device="cpu", block_bytes=48 * 8 * 4)
    assert verify_runtime_effective(rt, artifact) is True

    # Flip one value in qweight -> verify_runtime_effective must catch it!
    rt.lin.qweight[0, 0] = (rt.lin.qweight[0, 0].to(torch.int16) ^ 1).to(torch.int8)
    assert verify_runtime_effective(rt, artifact, raise_on_mismatch=False) is False
    with pytest.raises(CompressionError) as exc_info:
        verify_runtime_effective(rt, artifact, raise_on_mismatch=True)
    assert exc_info.value.code == "compress.runtime_mismatch"
    assert exc_info.value.path == "lin.weight"


# --------------------------------------------------------------------------------------
# 3. Tie identity restored or raises compress.tie


def test_tie_identity_restored_or_raises(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(11)
    shared_embed = torch.randn((32, 40), generator=gen, dtype=torch.float32) * 0.25
    shared_lin = torch.randn((32, 40), generator=gen, dtype=torch.float32) * 0.25

    class TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 40)
            self.a_head = nn.Linear(40, 32, bias=False)  # lexicographically BEFORE embed!
            self.z_head = nn.Linear(40, 32, bias=False)  # lexicographically AFTER embed!
            self.fc1 = nn.Linear(40, 32, bias=False)
            self.fc2 = nn.Linear(40, 32, bias=False)
            self.fc3 = nn.Linear(40, 32, bias=False)

    sd = {
        "embed.weight": shared_embed,
        "a_head.weight": shared_embed,
        "z_head.weight": shared_embed,
        "fc1.weight": shared_lin,
        "fc2.weight": shared_lin,
        "fc3.weight": shared_lin,
    }

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.dedup_exact()
        # a_head.weight is lexicographically first -> canonical for {a_head, embed, z_head}!
        plan.assign("a_head.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16 tied")
        # fc1.weight is canonical for {fc1, fc2, fc3} (quantized multi-buffer tie!).
        plan.assign("fc1.weight", Int8Channel(compute_dtype="float16"), why="int8 tied linears")
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, sd, configure, name="tied")
    rt = build_runtime(TiedModel, artifact, device="cpu")

    # Verify exact `is` identity across both parameter-buffer and quantized-linear tie groups.
    assert isinstance(rt.a_head, BF16Linear)
    assert isinstance(rt.z_head, BF16Linear)
    assert rt.a_head.weight is rt.embed.weight
    assert rt.z_head.weight is rt.embed.weight
    assert isinstance(rt.fc1, Int8ChannelLinear)
    assert isinstance(rt.fc2, Int8ChannelLinear)
    assert isinstance(rt.fc3, Int8ChannelLinear)
    assert rt.fc2.qweight is rt.fc1.qweight
    assert rt.fc2.scale is rt.fc1.scale
    assert rt.fc3.qweight is rt.fc1.qweight
    assert rt.fc3.scale is rt.fc1.scale
    assert verify_runtime_effective(rt, artifact) is True

    # Sabotage 1: post-build tie break caught by verify_runtime_effective with code="compress.tie".
    rt.z_head.weight = nn.Parameter(rt.z_head.weight.clone(), requires_grad=False)
    assert verify_runtime_effective(rt, artifact, raise_on_mismatch=False) is False
    with pytest.raises(CompressionError) as exc_info:
        verify_runtime_effective(rt, artifact)
    assert exc_info.value.code == "compress.tie"

    # Sabotage 2: custom module in factory() that clones on load_state_dict instead of preserving
    # tie identity -> build_runtime itself MUST raise CompressionError(code="compress.tie")!
    class SabotagedEmbedding(nn.Embedding):
        def _load_from_state_dict(
            self,
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: dict[str, Any],
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            key = prefix + "weight"
            if key in state_dict:
                # Clone breaks object identity!
                self.weight = nn.Parameter(state_dict[key].detach().clone(), requires_grad=False)

    class SabotagedModel(TiedModel):
        def __init__(self) -> None:
            super().__init__()
            self.embed = SabotagedEmbedding(32, 40)

    with pytest.raises(CompressionError) as exc_info2:
        build_runtime(SabotagedModel, artifact, device="cpu")
    assert exc_info2.value.code == "compress.tie"


# --------------------------------------------------------------------------------------
# 4. Dropped tensor read raises compress.dropped_read


def test_dropped_tensor_read_raises(tmp_path: Path) -> None:
    torch.manual_seed(21)

    class ModelWithDrops(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.used = nn.Linear(16, 8, bias=True)
            self.unused_lin = nn.Linear(16, 8, bias=False)
            self.register_buffer("unused_buf", torch.zeros(8))

        def forward(self, x: torch.Tensor, *, touch: str | None = None) -> torch.Tensor:
            y = self.used(x)
            if touch == "lin":
                return y + self.unused_lin(x)
            if touch == "buf":
                return y + self.unused_buf
            return y

    src = ModelWithDrops()
    sd = {k: v.detach().clone() for k, v in src.state_dict().items()}

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.assign("used.weight", Int8Channel(compute_dtype="float32"), why="used layer")
        plan.assign("used.bias", Keep(), why="used bias")
        plan.assign("unused_lin.weight", Drop("unreached"), why="dead branch linear")
        plan.assign("unused_buf", Drop("unreached"), why="dead branch buffer")
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, sd, configure, name="drops")
    rt = build_runtime(ModelWithDrops, artifact, device="cpu")

    # Dropped tensors stay on meta (zero RAM) and are DroppedParameter instances.
    assert isinstance(rt.unused_lin.weight, DroppedParameter)
    assert rt.unused_lin.weight.device.type == "meta"
    assert rt.unused_lin.weight.dropped_name == "unused_lin.weight"
    assert rt.unused_lin.weight.shape == (8, 16)
    assert isinstance(rt.unused_buf, DroppedParameter)
    assert rt.unused_buf.device.type == "meta"
    assert rt.unused_buf.dropped_name == "unused_buf"
    assert verify_runtime_effective(rt, artifact) is True

    # Normal forward that skips dropped tensors succeeds.
    x = torch.randn(2, 16)
    y = rt(x)
    assert y.shape == (2, 8)
    assert torch.isfinite(y).all()

    # Forward touching dropped linear raises compress.dropped_read with exact path.
    with pytest.raises(CompressionError) as exc_lin:
        rt(x, touch="lin")
    assert exc_lin.value.code == "compress.dropped_read"
    assert exc_lin.value.path == "unused_lin.weight"

    # Forward touching dropped buffer raises compress.dropped_read with exact path.
    with pytest.raises(CompressionError) as exc_buf:
        rt(x, touch="buf")
    assert exc_buf.value.code == "compress.dropped_read"
    assert exc_buf.value.path == "unused_buf"

    # Direct reads (.data, indexing, clone, to, cat) all raise compress.dropped_read.
    for bad_op in (
        lambda: rt.unused_lin.weight.data,
        lambda: rt.unused_lin.weight[0],
        lambda: rt.unused_lin.weight.clone(),
        lambda: rt.unused_lin.weight.to("cpu"),
        lambda: torch.cat([rt.unused_buf]),
    ):
        with pytest.raises(CompressionError) as exc_op:
            bad_op()
        assert exc_op.value.code == "compress.dropped_read"


# --------------------------------------------------------------------------------------
# 5. Missing / extra / mismatched params raise CompressionError


def test_missing_param_raises(tmp_path: Path) -> None:
    class SmallModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 8, bias=False)

    class BiggerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 8, bias=False)
            self.fc2 = nn.Linear(8, 4, bias=False)

    class EmptyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()

    class WrongShapeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 12, bias=False)

    class EmbedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Embedding(8, 16)

    sd = {"fc1.weight": torch.randn(8, 16)}

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.assign("fc1.weight", Int8Channel(), why="quant")
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, sd, configure, name="missing_test")

    # Missing param in artifact (BiggerModel has fc2.weight not in artifact).
    with pytest.raises(CompressionError) as exc_miss:
        build_runtime(BiggerModel, artifact, device="cpu")
    assert exc_miss.value.code == "compress.missing"
    assert exc_miss.value.path == "fc2.weight"

    # Extra tensor in artifact (EmptyModel lacks fc1.weight).
    with pytest.raises(CompressionError) as exc_extra:
        build_runtime(EmptyModel, artifact, device="cpu")
    assert exc_extra.value.code == "compress.extra"
    assert exc_extra.value.path == "fc1.weight"

    # Shape mismatch.
    with pytest.raises(CompressionError) as exc_shape:
        build_runtime(WrongShapeModel, artifact, device="cpu")
    assert exc_shape.value.code == "compress.shape_mismatch"
    assert exc_shape.value.path == "fc1.weight"

    # Quantized format on non-Linear module (nn.Embedding) refused with no silent fallback.
    with pytest.raises(CompressionError) as exc_unsup:
        build_runtime(EmbedModel, artifact, device="cpu")
    assert exc_unsup.value.code == "compress.unsupported_layer"
    assert exc_unsup.value.path == "fc1.weight"


# --------------------------------------------------------------------------------------
# 6. Block-bound peak transient allocation on CPU (TorchDispatchMode)


class _MaxAllocMode(TorchDispatchMode):
    """Records the largest tensor (in bytes) produced by any aten op during forward."""

    def __init__(self) -> None:
        super().__init__()
        self.max_tensor_bytes = 0
        self.op_count = 0

    def _record(self, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            nbytes = obj.numel() * obj.element_size()
            if nbytes > self.max_tensor_bytes:
                self.max_tensor_bytes = nbytes
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._record(item)

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        self.op_count += 1
        out = func(*args, **(kwargs or {}))
        # Skip view-only slicing ops (e.g. aten.slice / aten.alias) whose storage is already
        # held by the module's packed buffer; count every materialized tensor output.
        if func not in (
            torch.ops.aten.slice.Tensor,
            torch.ops.aten.alias.default,
            torch.ops.aten.view.default,
            torch.ops.aten.t.default,
            torch.ops.aten.transpose.int,
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.select.int,
            torch.ops.aten.detach.default,
        ):
            self._record(out)
        return out


@pytest.mark.parametrize(
    "fmt",
    [
        Int8Channel(axis=0, compute_dtype="float32"),
        Int8Group(group=64, compute_dtype="float32"),
        Int4Group(group=64, sym=True, compute_dtype="float32"),
        Int4Group(group=64, sym=False, compute_dtype="float32"),
        LowRank(rank=8, factor_dtype="float16", compute_dtype="float32"),
    ],
)
def test_block_bound_peak_cpu(tmp_path: Path, fmt: Any) -> None:
    out_f, in_f = 512, 512
    full_fp32_bytes = out_f * in_f * 4  # 1 MiB
    block_bytes = 32 * 1024  # 32 KiB (32x smaller than full FP32 weight!)

    gen = torch.Generator().manual_seed(303)
    w = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.2

    class BigLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.assign("lin.weight", fmt, why="block bound test")
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, {"lin.weight": w}, configure, name="peak")
    rt = build_runtime(BigLinear, artifact, device="cpu", block_bytes=block_bytes)

    x = torch.randn(4, in_f, dtype=torch.float32)
    with torch.no_grad(), _MaxAllocMode() as mode:
        y = rt(x)

    assert y.shape == (4, out_f)
    assert torch.isfinite(y).all()
    assert mode.op_count > 0
    # Largest transient tensor allocated during forward must stay strictly within block_bytes
    # (and far below the 1 MiB full FP32 matrix!).
    assert mode.max_tensor_bytes <= block_bytes, (
        f"transient tensor {mode.max_tensor_bytes} exceeded block_bytes={block_bytes} "
        f"(full_fp32={full_fp32_bytes}) for {fmt}"
    )
    assert mode.max_tensor_bytes < full_fp32_bytes // 16


# --------------------------------------------------------------------------------------
# 7. CUDA weight bytes equal packed bytes (no FP32 spike) + CUDA Amendment A


@pytest.mark.cuda
def test_cuda_weight_bytes_equal_packed(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    class CudaBenchNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l_i8c = nn.Linear(1024, 1024, bias=False)
            self.l_i8g = nn.Linear(1024, 1024, bias=False)
            self.l_i4s = nn.Linear(1024, 1024, bias=False)
            self.l_i4a = nn.Linear(1024, 1024, bias=False)
            self.l_bf16 = nn.Linear(1024, 1024, bias=False)
            self.l_fp16 = nn.Linear(1024, 1024, bias=False)
            self.l_lr = nn.Linear(1024, 1024, bias=False)
            self.l_tied = nn.Linear(1024, 1024, bias=False)
            self.l_drop = nn.Linear(1024, 1024, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.l_i8c(x)
            h = self.l_i8g(h)
            h = self.l_i4s(h)
            h = self.l_i4a(h)
            h = self.l_bf16(h)
            h = self.l_fp16(h)
            h = self.l_lr(h)
            return self.l_tied(h)

    gen = torch.Generator().manual_seed(55)
    w_shared = torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05
    sd = {
        "l_i8c.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_i8g.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_i4s.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_i4a.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_bf16.weight": w_shared,
        "l_fp16.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_lr.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
        "l_tied.weight": w_shared,
        "l_drop.weight": torch.randn((1024, 1024), generator=gen, dtype=torch.float32) * 0.05,
    }

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor)
        plan.dedup_exact()
        plan.assign("l_i8c.weight", Int8Channel(compute_dtype="bfloat16"), why="i8c")
        plan.assign("l_i8g.weight", Int8Group(group=64, compute_dtype="bfloat16"), why="i8g")
        plan.assign(
            "l_i4s.weight", Int4Group(group=64, sym=True, compute_dtype="float16"), why="i4s"
        )
        plan.assign(
            "l_i4a.weight", Int4Group(group=64, sym=False, compute_dtype="bfloat16"), why="i4a"
        )
        plan.assign("l_bf16.weight", Cast("bfloat16", compute_dtype="bfloat16"), why="bf16")
        plan.assign("l_fp16.weight", Cast("float16", compute_dtype="float16"), why="fp16")
        plan.assign(
            "l_lr.weight",
            LowRank(rank=32, factor_dtype="float16", compute_dtype="float16"),
            why="lr",
        )
        plan.assign("l_drop.weight", Drop("unreached"), why="drop")
        return plan

    artifact, _ = _compile_model_to_artifact(tmp_path, sd, configure, name="cuda_net")
    expected_packed_bytes = sum(e.packed_bytes for e in artifact.certificate.per_tensor.values())
    full_fp32_bytes = 9 * 1024 * 1024 * 4  # 36 MiB

    # Warm up CUDA context cleanly before measuring.
    _ = torch.empty(1, device="cuda")
    del _
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    rt = build_runtime(CudaBenchNet, artifact, device="cuda", block_bytes=2 * 1024 * 1024)
    torch.cuda.synchronize()
    after_alloc = torch.cuda.memory_allocated()
    peak_alloc = torch.cuda.max_memory_allocated()

    delta_bytes = after_alloc - base_alloc
    peak_delta = peak_alloc - base_alloc
    # PyTorch CUDA caching allocator rounds each tensor allocation up to a 512-byte boundary.
    n_blobs = sum(len(b) for b in artifact.packed_tensors.values())
    allocator_margin = n_blobs * 512

    assert expected_packed_bytes <= delta_bytes <= expected_packed_bytes + allocator_margin, (
        f"CUDA resident delta {delta_bytes} != packed {expected_packed_bytes} "
        f"(margin {allocator_margin})"
    )
    # Zero FP32 spike during build_runtime!
    assert peak_delta <= expected_packed_bytes + allocator_margin + 4096
    assert delta_bytes < full_fp32_bytes // 3

    # Verify tie, drop, CUDA forward, AND Amendment A bit-for-bit equality directly on CUDA!
    assert rt.l_tied.weight is rt.l_bf16.weight
    assert isinstance(rt.l_drop.weight, DroppedParameter)
    assert rt.l_drop.weight.device.type == "meta"
    assert verify_runtime_effective(rt, artifact) is True

    with torch.no_grad():
        x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
        y = rt(x)
        assert y.device.type == "cuda"
        assert y.dtype == torch.bfloat16
        assert y.shape == (4, 1024)
        assert torch.isfinite(y).all()

    with pytest.raises(CompressionError) as exc_drop:
        rt.l_drop(x)
    assert exc_drop.value.code == "compress.dropped_read"
    assert exc_drop.value.path == "l_drop.weight"

    del rt, x, y
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# 8. End-to-end load_compiled (root=, exclude=, embedded arah.Module, verify header/full)


class _EmbeddedAdapter(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = arah.weight(
            full(0.5, shape=(8, 8)),
            why="authored residual gain",
            author="tester",
            dtype=torch.float32,
        )
        self.offset = arah.weight(
            literal([0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4]),
            why="authored offset",
            author="tester",
            dtype=torch.float32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.gain, self.offset)


class _HostWithAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 8, bias=True)
        self.adapter = _EmbeddedAdapter()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.fc(x))


def test_load_compiled_end_to_end(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(404)
    state_dict = {
        "fc.weight": torch.randn((8, 16), generator=gen, dtype=torch.float32),
        "fc.bias": torch.randn((8,), generator=gen, dtype=torch.float32),
    }
    ema = {"fc.weight": torch.randn((8, 16), generator=gen, dtype=torch.float32)}
    adapter = _EmbeddedAdapter()

    def configure(donor: Any) -> CompressionPlan:
        plan = CompressionPlan(donor, root="state_dict", exclude={"ema": "training-only EMA"})
        plan.assign("state_dict.fc.weight", Int8Channel(compute_dtype="float32"), why="int8 fc")
        plan.assign("state_dict.fc.bias", Keep(), why="keep bias")
        plan.embed(adapter, prefix="adapter")
        return plan

    artifact, dest_dir = _compile_model_to_artifact(
        tmp_path, state_dict, configure, name="e2e_compiled", extra_roots={"ema": ema}
    )

    for mode in ("full", "header"):
        rt = load_compiled(dest_dir, _HostWithAdapter, device="cpu", verify=mode)  # type: ignore[arg-type]
        assert isinstance(rt.fc, Int8ChannelLinear)
        assert verify_runtime_effective(rt, artifact) is True
        x = torch.randn(3, 16)
        with torch.no_grad():
            y = rt(x)
        assert y.shape == (3, 8)
        assert torch.isfinite(y).all()
        # Embedded module weights equal original authored values bit-for-bit AND remain
        # audited and drift-free as an arah.Module!
        assert _bit_equal(rt.adapter.gain, adapter.gain)
        assert _bit_equal(rt.adapter.offset, adapter.offset)
        assert arah.audit(rt.adapter).ok is True
        assert arah.drift_report(rt.adapter, full=True) == []


def test_root_linear_and_edge_shapes_and_error_hygiene(tmp_path: Path) -> None:
    # Root module is directly an nn.Linear (mod_path == "").
    gen = torch.Generator().manual_seed(808)
    w = torch.randn((12, 19), generator=gen, dtype=torch.float32)

    artifact, dest_dir = _compile_model_to_artifact(
        tmp_path,
        {"weight": w},
        lambda d: CompressionPlan(d).assign("weight", Int4Group(group=32, sym=False), why="root"),
        name="root_lin",
    )
    rt = load_compiled(dest_dir, lambda: nn.Linear(19, 12, bias=False), device="cpu")
    assert isinstance(rt, Int4GroupLinear)
    assert verify_runtime_effective(rt, artifact) is True
    assert rt(torch.randn(2, 19)).shape == (2, 12)

    # Zero-dimension edge case on dequant_block & forward.
    empty_lin = Int8ChannelLinear(8, 0, bias=False)
    assert empty_lin.dequant_block(0, 0).shape == (0, 8)
    assert empty_lin(torch.randn(2, 8)).shape == (2, 0)

    # Invalid arguments raise ArahError subclasses only (never raw ValueError/TypeError).
    for bad_call in (
        lambda: build_runtime("not_callable", artifact),  # type: ignore[arg-type]
        lambda: build_runtime(lambda: nn.Linear(19, 12, bias=False), "not_artifact"),  # type: ignore[arg-type]
        lambda: build_runtime(lambda: nn.Linear(19, 12, bias=False), artifact, device="meta"),
        lambda: build_runtime(lambda: nn.Linear(19, 12, bias=False), artifact, dtype=torch.int8),
        lambda: build_runtime(lambda: nn.Linear(19, 12, bias=False), artifact, block_bytes=0),
        lambda: build_runtime(lambda: "not_a_module", artifact),  # type: ignore[arg-type, return-value]
        lambda: Int8ChannelLinear(8, 8, axis=2),
        lambda: Int8GroupLinear(8, 8, group_size=16),  # type: ignore[arg-type]
        lambda: Int4GroupLinear(8, 8, sym="yes"),  # type: ignore[arg-type]
        lambda: LowRankLinear(8, 8, rank=16),
        lambda: DroppedParameter("", (2, 2), torch.float32),
        lambda: verify_runtime_effective("not_a_module", artifact),  # type: ignore[arg-type]
        lambda: verify_runtime_effective(rt, "not_artifact"),  # type: ignore[arg-type]
        lambda: verify_runtime_effective(rt, artifact, raise_on_mismatch="yes"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ArahError):
            bad_call()

    # Invalid verify mode on load_compiled raises CheckpointError (ArahError subclass).
    with pytest.raises(CheckpointError):
        load_compiled(dest_dir, lambda: nn.Linear(19, 12, bias=False), verify="bogus")  # type: ignore[arg-type]


def test_lazy_exports_preserve_non_posix_import_safety() -> None:
    """Importing arah.compress must NOT eagerly import arah.compress.runtime or artifact."""
    code = (
        "import sys, arah.compress; "
        "assert 'arah.compress.artifact' not in sys.modules; "
        "assert 'arah.compress.runtime' not in sys.modules; "
        "assert arah.compress.DEFAULT_BLOCK_BYTES == 64 * 1024 * 1024; "
        "assert 'arah.compress.runtime' in sys.modules; "
        "assert 'arah.compress.artifact' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert DEFAULT_BLOCK_BYTES == 64 * 1024 * 1024
